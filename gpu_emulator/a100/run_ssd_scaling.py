#!/usr/bin/env python3
"""A100 SSD bandwidth+IOPS sweep using existing emulator knobs and binaries only.

Frameworks reuse frozen bundles from run_memory_resident. BaM runs all 30 suite
and 10 artifact rows, preserving each row's SSD profile and latency model.
No PCIe setting or emulator implementation is changed.
"""
import argparse
import copy
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

import run_memory_resident as common

ROOT, BENCH = common.ROOT, common.BENCH
sys.path.insert(0, str(ROOT / "gpu_emulator"))
from ubench.bam import rows as bam_rows
import bundle

FACTORS = (1, 2, 4, 8)
PROFILES = {"optane": {"miops": 5.1, "ps_per_byte": 163, "lat_ns": 11000},
            "samsung980": {"miops": 0.8, "ps_per_byte": 305, "lat_ns": 324000}}


def envelope(profile, factor):
    base = PROFILES[profile]
    # Nearest representable integer ps/B, ties rounded up. Do not silently
    # claim exact multiples: both the requested and actual rate are exported.
    byte = (base["ps_per_byte"] + factor // 2) // factor
    miops = base["miops"] * factor
    cmd = int(1e6 / miops + 0.5)
    return {"profile": profile, "nominal_factor": factor, "miops_option": miops,
            "ps_per_cmd": cmd, "ps_per_byte": byte, "latency_ns": base["lat_ns"], "lat_model": "max",
            "actual_iops_factor": int(1e6 / base["miops"] + 0.5) / cmd,
            "actual_bandwidth_factor": base["ps_per_byte"] / byte,
            "bandwidth_GBps": 1000 / byte, "miops_4k": 1e6 / max(cmd, 4096 * byte)}


def check_envelope(record, expected):
    for key in ("ps_per_cmd", "ps_per_byte", "latency_ns", "lat_model"):
        if record.get(key) != expected[key]:
            raise RuntimeError(f"wrong service envelope {key}: {record.get(key)} != {expected[key]}")
    for key, read in (("write_ps_per_cmd", "ps_per_cmd"), ("write_ps_per_byte", "ps_per_byte"),
                      ("write_latency_ns", "latency_ns")):
        if record.get(key) != expected[read]:
            raise RuntimeError(f"unexpected write envelope: {key}")


def bam_builds(plan, build):
    build = Path(build)
    if not build.is_absolute():
        build = ROOT / "gpu_emulator" / build
    result = {}
    for bench in sorted({r["bench"] for r in plan}):
        binary = build / "bam" / bench
        config = json.loads(Path(str(binary) + ".build.json").read_text())
        if "bam_emu/patches/experiments/no_stats.patch" not in config["settings"]["BAM_PATCHES"].split():
            raise RuntimeError(f"BaM build must disable statistics: {bench}")
        result[bench] = {"binary": str(binary), "sha256": common.sha(binary), "config": config}
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--gpu", default="2")
    p.add_argument("--run", required=True)
    p.add_argument("--baseline", type=Path, required=True, help="memory-resident campaign snapshot")
    p.add_argument("--after-manifest", type=Path, help="wait for this campaign to PASS before using GPU")
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--passes", type=int, default=6)
    p.add_argument("--bam-build", default="build/exp_no_stats", help="existing emulator build with bam/ binaries")
    p.add_argument("--resume", action="store_true", help="resume a stopped run, retaining checked rows and interruption evidence")
    args = p.parse_args()
    if args.repeats < 1 or args.passes < 2:
        p.error("repeats >= 1 and passes >= 2 required")
    baseline = args.baseline.resolve()
    base = json.loads((baseline / "manifest.json").read_text())
    uuid = common.capture(["nvidia-smi", "-i", args.gpu, "--query-gpu=uuid", "--format=csv,noheader"])
    binary = None
    frozen = []
    for case in base["cases"]:
        record = json.loads((baseline / "port/r1" / f"{case}.json").read_text())
        for row in record["rows"]:
            if row["mode"] != "bam":
                continue
            candidate = Path(row["command"][0])
            if binary is not None and candidate != binary:
                raise RuntimeError("mixed framework binaries in the baseline")
            binary = candidate
            bdir = Path(next(c.split("=", 1)[1] for c in row["command"] if c.startswith("--bundle=")))
            meta = json.loads((bdir / "bundle.json").read_text())
            if common.sha(bdir / "image.bin") != meta["image_sha256"]:
                raise RuntimeError(f"changed bundle image: {bdir}")
            frozen.append({"case": case, "variant": row["variant"], "bundle": str(bdir), "meta": meta,
                           "files": {f.name: common.sha(f) for f in sorted(bdir.iterdir()) if f.is_file()}})
    if common.sha(binary) != base["build"]["binary_sha256"]:
        raise RuntimeError("framework binary changed since memory baseline")
    plan = bam_rows.select(make=False)
    builds = bam_builds(plan, args.bam_build)
    if len(frozen) != 47 or len(plan) != 40:
        raise RuntimeError(f"expected 47 framework variants / 40 BaM rows, got {len(frozen)}/{len(plan)}")
    out = ROOT / "gpu_emulator/results" / args.run
    out.mkdir(parents=True, exist_ok=args.resume)
    snap = out / "snapshot"
    options = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
    manifest = {"run": args.run, "options": options, "gpu_uuid": uuid, "status": "WAITING",
                "factors": FACTORS, "framework_build": base["build"], "baseline_snapshot": str(baseline),
                "envelopes": {profile: {str(f): envelope(profile, f) for f in FACTORS} for profile in PROFILES},
                "framework_count": len(frozen), "bam_count": len(plan), "pcie": "unchanged; no new limiter",
                "source_commit": common.capture(["git", "-C", ROOT, "rev-parse", "HEAD"]),
                "runner_sha256": common.sha(__file__), "steps": []}
    source = snap / "execution_sources"
    if args.resume:
        previous = json.loads((snap / "manifest.json").read_text())
        if previous["status"] != "FAIL" or previous["gpu_uuid"] != uuid:
            raise RuntimeError("resume requires a failed campaign on the same GPU")
        if any(options.get(k) != v for k, v in previous["options"].items() if k != "resume"):
            raise RuntimeError("resume options differ from the original campaign")
        for filename, expected in (("framework_inputs.json", frozen), ("bam_plan.json", plan), ("bam_builds.json", builds)):
            if json.loads((snap / filename).read_text()) != expected:
                raise RuntimeError(f"resume inputs/build changed: {filename}")
        resume_idle = common.gpu_state(uuid)
        manifest = previous
        attempt = len(manifest.get("resume_attempts", [])) + 1
        archive = snap / "interruptions" / f"attempt{attempt}"
        common.write(archive / "manifest.json", manifest)
        for step in manifest["steps"]:
            if "after" not in step:
                logfile = out / (step["name"] + ".log")
                if logfile.exists():
                    shutil.copyfile(logfile, archive / logfile.name)
                dest = out / "outputs" / step["name"]
                if dest.exists():
                    shutil.move(dest, out / f"{step['name']}.interrupted{attempt}")
                step["accepted"] = False
        manifest.setdefault("resume_attempts", []).append({"runner_sha256": common.sha(__file__),
                                                           "previous_error": manifest.pop("error", None),
                                                           "gpu_before": resume_idle})
        source = source / f"resume{attempt}"
    else:
        common.write(snap / "framework_inputs.json", frozen)
        common.write(snap / "bam_plan.json", plan)
        common.write(snap / "bam_builds.json", builds)
    common.write(snap / "manifest.json", manifest)
    source.mkdir(parents=True)
    shutil.copyfile(__file__, source / Path(__file__).name)
    shutil.copyfile(Path(common.__file__), source / Path(common.__file__).name)
    if args.after_manifest:
        print(f"WAIT for {args.after_manifest}", flush=True)
        while True:
            previous = json.loads(args.after_manifest.read_text())
            if previous["status"] == "PASS":
                break
            if previous["status"] == "FAIL":
                manifest.update(status="FAIL", error="preceding campaign failed")
                common.write(snap / "manifest.json", manifest)
                raise RuntimeError("preceding campaign failed; refusing to overlap or continue silently")
            time.sleep(10)
    env = {k: v for k, v in os.environ.items() if not k.startswith("GPU_UBENCH_")}
    env.update(CUDA_DEVICE_ORDER="PCI_BUS_ID", CUDA_VISIBLE_DEVICES=uuid)
    idle = common.gpu_state(uuid)
    manifest["status"] = "RUNNING"
    manifest.setdefault("gpu_before", idle)

    def run(name, cmd, cwd=ROOT, timeout=7200):
        if args.resume:
            for old in manifest["steps"]:
                if old["name"] == name:
                    old["accepted"] = False
            logfile = out / (name + ".log")
            if logfile.exists():
                shutil.copyfile(logfile, snap / "interruptions" / f"attempt{attempt}" / logfile.name)
        item = {"name": name, "command": list(map(str, cmd)), "before": common.gpu_state(uuid)}
        manifest["steps"].append(item)
        common.write(snap / "manifest.json", manifest)
        proc = subprocess.run(item["command"], cwd=cwd, env=env, capture_output=True, text=True, timeout=timeout)
        (out / (name + ".log")).write_text(proc.stdout + "\n--- stderr ---\n" + proc.stderr)
        item.update(returncode=proc.returncode, after=common.gpu_state(uuid))
        common.write(snap / "manifest.json", manifest)
        if proc.returncode:
            raise RuntimeError(f"failed {name}: rc={proc.returncode}; see raw log")
        return proc

    try:
        orders = ((1, 2, 4, 8), (8, 4, 2, 1), (2, 8, 1, 4))
        for rep in range(1, args.repeats + 1):
            for factor in orders[(rep - 1) % len(orders)]:
                print(f"START framework r{rep} x{factor}", flush=True)
                target = envelope("optane", factor)
                resultfile = snap / "framework" / f"r{rep}_x{factor}.json"
                results = json.loads(resultfile.read_text()) if args.resume and resultfile.exists() else []
                done = {(r["case"], r["variant"]) for r in results}
                if len(done) != len(results) or not done.issubset({(r["case"], r["variant"]) for r in frozen}):
                    raise RuntimeError("unexpected or duplicate saved framework results")
                for row in results:
                    if row["status"] != "PASS" or row["factor"] != factor or row["rep"] != rep:
                        raise RuntimeError("invalid saved framework result")
                    check_envelope(row["record"]["emu"], target)
                for frozen_row in frozen:
                    case, variant = frozen_row["case"], frozen_row["variant"]
                    if (case, variant) in done:
                        continue
                    name = f"fw_r{rep}_x{factor}_{case}_{variant}"
                    dest = out / "outputs" / name
                    if dest.exists() and args.resume:
                        shutil.move(dest, out / f"{name}.interrupted{attempt}")
                    dest.mkdir(parents=True)
                    cmd = [binary, f"--bundle={frozen_row['bundle']}", f"--out={dest}", "--mode=bam",
                           f"--passes={args.passes}", "--page=4096", "--cache=67108864", "--queues=16",
                           "--qdepth=1024", "--block=128", "--grid-sms=106", "--timeout=120", "--ssd=optane",
                           "--emu-sms=2", f"--miops={target['miops_option']}", f"--ps-per-byte={target['ps_per_byte']}"]
                    proc = run(name, cmd)
                    data = [json.loads(line[10:]) for line in proc.stdout.splitlines() if line.startswith("BW_RECORD ")]
                    if len(data) != 1:
                        raise RuntimeError(f"expected one BW_RECORD: {name}")
                    record = data[0]
                    check_envelope(record["emu"], target)
                    ok, checks = bundle.verify(frozen_row["bundle"], dest, args.passes)
                    if not ok:
                        raise RuntimeError(f"output verification failed: {name}")
                    results.append({"case": case, "variant": variant, "factor": factor, "rep": rep,
                                    "status": "PASS", "verification": checks, "record": record})
                    common.write(resultfile, results)
                print(f"DONE framework r{rep} x{factor}: {len(results)} PASS", flush=True)
        for rep in range(1, args.repeats + 1):
            for factor in orders[(rep - 1) % len(orders)]:
                name = f"bam_r{rep}_x{factor}"
                resultfile = snap / "bam" / f"r{rep}_x{factor}.json"
                if args.resume and resultfile.exists():
                    print(f"KEEP {name}", flush=True)
                    continue
                print(f"START {name}", flush=True)
                scaled = copy.deepcopy(plan)
                for row in scaled:
                    target = envelope(row["ssd"], factor)
                    row["env"] = {**row.get("env", {}), "GPU_UBENCH_SSD_MIOPS": str(target["miops_option"]),
                                  "GPU_UBENCH_SSD_PS_PER_BYTE": str(target["ps_per_byte"])}
                planfile = out / (name + ".jsonl")
                planfile.write_text("".join(json.dumps(r) + "\n" for r in scaled))
                dest = out / name
                if dest.exists():
                    shutil.move(dest, out / f"{name}.interrupted{len(manifest['resume_attempts'])}")
                run(name, [sys.executable, ROOT / "gpu_emulator/scripts/run_bam_suite.py", "--gpu", uuid,
                           "--out", dest, "--build", args.bam_build, "--only", "custom", "--extra-rows", planfile],
                    cwd=ROOT / "gpu_emulator")
                records = [json.loads(line) for line in (dest / "rows.jsonl").read_text().splitlines()]
                if len(records) != len(plan) or any(r["verdict"] not in ("VERIFIED", "RAN") for r in records):
                    raise RuntimeError(f"missing or failed BaM rows: {name}")
                for record in records:
                    check_envelope(record["emu"], envelope(record["ssd"], factor))
                common.write(resultfile, records)
                print(f"DONE {name}: {len(records)} rows", flush=True)
        for row in frozen:
            if any(common.sha(Path(row["bundle"]) / name) != digest for name, digest in row["files"].items()):
                raise RuntimeError("frozen framework inputs changed during campaign")
        if common.sha(binary) != base["build"]["binary_sha256"] or bam_builds(plan, args.bam_build) != builds:
            raise RuntimeError("benchmark binaries changed during campaign")
        manifest.update(status="PASS", gpu_after=common.gpu_state(uuid))
    except Exception as exc:
        manifest.update(status="FAIL", error=str(exc))
        raise
    finally:
        common.write(snap / "manifest.json", manifest)
    print(f"PASS {snap}", flush=True)


if __name__ == "__main__":
    main()
