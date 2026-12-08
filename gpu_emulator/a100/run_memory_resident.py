#!/usr/bin/env python3
"""On the A100 host, measure direct/BaM ports and original native frameworks serially.

Uses existing builds and locked fixtures. Never launches a simulator or overwrites
published case results. native.sh runs in an isolated copy, with host PID visibility.
Raw logs stay in gpu_emulator/results; compact records are exported under snapshot/.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from datetime import datetime, timezone

ROOT = Path(__file__).resolve().parents[2]
BENCH = ROOT / "benchmarks"
sys.path.insert(0, str(BENCH / "bam"))
import bundle


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def capture(cmd):
    return subprocess.check_output([str(x) for x in cmd], text=True).strip()


def write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2) + "\n")


def gpu_state(uuid):
    # Query failures propagate: they must never be interpreted as an idle GPU.
    apps = capture(["nvidia-smi", "-i", uuid, "--query-compute-apps=pid,process_name", "--format=csv,noheader"])
    if apps:
        raise RuntimeError(f"GPU {uuid} occupied: {apps}")
    return {"utc": datetime.now(timezone.utc).isoformat(), "compute_apps": apps,
            "gpu": capture(["nvidia-smi", "-i", uuid,
                            "--query-gpu=uuid,name,driver_version,memory.used,pstate,clocks.sm,clocks.mem,temperature.gpu,power.draw",
                            "--format=csv"])}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--gpu", default="2")
    p.add_argument("--run", required=True)
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--passes", type=int, default=6, help="first pass + five warm passes by default")
    p.add_argument("--binary", default="benchmarks/build_no_stats/ubench/bam_workloads")
    args = p.parse_args()
    if args.repeats < 1 or args.passes < 2:
        p.error("need repeats >= 1 and passes >= 2")
    uuid = capture(["nvidia-smi", "-i", args.gpu, "--query-gpu=uuid", "--format=csv,noheader"])
    out = ROOT / "gpu_emulator/results" / args.run
    snap = out / "snapshot"
    binary = (ROOT / args.binary).resolve()
    build = json.loads(Path(str(binary) + ".build.json").read_text())
    if sha(binary) != build["binary_sha256"]:
        raise RuntimeError("binary does not match build provenance")
    mismatches = [name for name, digest in build["sources"].items()
                  if sha(BENCH / "bam" / name) != digest]
    if mismatches:
        raise RuntimeError(f"built workload sources differ: {mismatches}")
    build_config = json.loads((binary.parent / "build_config.json").read_text())
    if "bam_emu/patches/experiments/no_stats.patch" not in build_config["settings"]["BAM_PATCHES"].split():
        raise RuntimeError("use the no-stats build for the memory comparison")
    out.mkdir(parents=True, exist_ok=False)
    cases = sorted(bundle.CASES)
    manifest = {"run": args.run, "options": vars(args), "gpu_uuid": uuid,
                "source_commit": capture(["git", "-C", ROOT, "rev-parse", "HEAD"]),
                "source_status": capture(["git", "-C", ROOT, "status", "--porcelain", "--", "benchmarks", "gpu_emulator/a100"]),
                "runner_sha256": sha(__file__), "build": build, "build_config": build_config, "cases": cases,
                "variants": bundle.CASES, "gpu_before": gpu_state(uuid), "steps": [], "status": "RUNNING"}
    # Inputs remain fixed for all port repeats; native-derived outputs are isolated.
    write(snap / "inputs.json", {str(f.relative_to(BENCH)): {"sha256": sha(f), "bytes": f.stat().st_size}
                                for folder in ("data/generated", "data/derived")
                                for f in sorted((BENCH / folder).rglob("*")) if f.is_file()})
    write(snap / "source_hashes.json", {str(f.relative_to(BENCH)): sha(f)
                                       for case in cases for f in sorted((BENCH / case / "native").glob("*.py"))} |
          {"scripts/native_common.py": sha(BENCH / "scripts/native_common.py"),
           "bam/run_ubench.py": sha(BENCH / "bam/run_ubench.py")})
    for source in (Path(__file__), BENCH / "bam/run_ubench.py", ROOT / "gpu_emulator/a100/native.sh", BENCH / "bam/build.sh"):
        target = snap / "execution_sources" / source.relative_to(ROOT)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, target)
    write(snap / "manifest.json", manifest)
    env = dict(os.environ, A100_GPU=uuid)
    work = Path(os.environ.get("A100_WORK", str(Path.home() / "gids-a100")))

    def step(name, cmd):
        record = {"name": name, "command": [str(x) for x in cmd], "before": gpu_state(uuid)}
        manifest["steps"].append(record)
        write(snap / "manifest.json", manifest)
        print(f"START {name}", flush=True)
        with (out / (name + ".log")).open("w") as log:
            result = subprocess.run(record["command"], cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT)
        record["returncode"] = result.returncode
        record["after"] = gpu_state(uuid)
        write(snap / "manifest.json", manifest)
        if result.returncode:
            raise RuntimeError(f"{name} failed with {result.returncode}; see {out / (name + '.log')}")
        print(f"DONE {name}", flush=True)

    try:
        for rep in range(1, args.repeats + 1):
            label = f"{args.run}_port_r{rep}"
            for case in cases:
                step(f"port_r{rep}_{case}", [sys.executable, BENCH / "bam/run_ubench.py", case,
                     "--gpu", uuid, "--modes", "direct,bam" if rep % 2 else "bam,direct",
                     "--passes", str(args.passes), "--grid-sms", "106", "--binary", binary,
                     "--no-current", "--label", label])
                matches = list((BENCH / "results" / case / "ubench").glob(f"*_{label}/result.json"))
                if len(matches) != 1:
                    raise RuntimeError(f"expected one result for {case}/{label}: {matches}")
                data = json.loads(matches[0].read_text())
                data["bundles"] = {d.name[7:]: json.loads((d / "bundle.json").read_text())
                                   for d in matches[0].parent.glob("bundle_*")}
                write(snap / "port" / f"r{rep}" / f"{case}.json", data)
        for rep in range(1, args.repeats + 1):
            label = f"{args.run}_native_r{rep}"
            step(f"native_r{rep}", [ROOT / "gpu_emulator/a100/native.sh", label, *cases])
            logs = ROOT / "gpu_emulator/results" / label
            for case in cases:
                # native.sh currently exits zero even when a step failed; check every step.
                done = logs / (case + ".done")
                if not done.is_file() or done.read_text().strip() != "0":
                    raise RuntimeError(f"native step failed: {label}/{case}")
                src = work / "native" / label / "benchmarks" / case / "native/result.json"
                data = json.loads(src.read_text())
                if data["status"] != "PASS":
                    raise RuntimeError(f"native result failed: {label}/{case}")
                write(snap / "native" / f"r{rep}" / f"{case}.json", data)
            shutil.copyfile(logs / "provenance.txt", snap / "native" / f"r{rep}" / "provenance.txt")
        manifest["gpu_after"] = gpu_state(uuid)
        manifest["status"] = "PASS"
    except Exception as exc:
        manifest["status"] = "FAIL"
        manifest["error"] = str(exc)
        raise
    finally:
        write(snap / "manifest.json", manifest)
    print(f"PASS {snap}", flush=True)


if __name__ == "__main__":
    main()
