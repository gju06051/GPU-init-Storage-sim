#!/usr/bin/env python3
"""Run the ports with BaM device code on simulated SMs (the default baseline).

Use --execution legacy only to reproduce the retired abstract backend.
Device-code results live under results/<case>/simdev and do not overwrite
historical per-case gids results. Outputs must match the bundle references;
timing comes from simulated kernel cycles, never CUDA event wall time.
"""
import argparse
import csv
import json
import os
import re
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

import bundle

BENCH = bundle.BENCH
BINARY = BENCH / "build/gids/bam_workloads"
TREE = Path(os.environ.get("GIDS_TREE", str(BENCH.parent))).resolve()
CANONICAL = "AccelSim2-GIDS/gids/configs/accelsim/canonical/a100_hbm2e_1stack_8ch.gpgpusim.config"


def canonical_config(tree):
    """The tree's A100 config at 22 SMs (the campaigns' one-wave config). main's has the SHFL
    latency 24/4, the memory-ordering costs and non-blocking reds; bench-sim's lacked the SHFL
    entries (bam/configs/*.shfl24.* is that file with them added, for bench-sim only)."""
    return str(Path(tree) / CANONICAL)
# Not anchored: the simulator's PTX-parse and statistics threads can share a line.
KERNEL_RE = re.compile(r"kernel_name = (\S+)\s*\nkernel_launch_uid = ([\d ]+)\s*\n(?:.*\n){0,12}?gpu_sim_cycle = (\d+)")


def load_launcher(tree):
    sys.path.insert(0, str(tree / "AccelSim2-GIDS/gids/scripts"))
    import run_bam_benchmark as rbb  # noqa: E402
    return rbb


def kernel_cycles(text):
    return [{"kernel": name, "uid": uid.strip(), "cycles": int(cyc)} for name, uid, cyc in KERNEL_RE.findall(text)]


def simulate(rbb, name, program, out_dir, args, tree, ssd_image="", note=""):
    """Runs `program` (argv) as one manifest row through the launcher's runner command."""
    page, cache = args.page, args.cache
    mapping = rbb.Mapping(
        benchmark=name, family="custom", page_size=page, n_pages=cache // page, cache_capacity_bytes=cache,
        queue_depth=args.qdepth, num_queues_per_controller=args.queues, n_ctrls=1, total_queue_pairs=args.queues,
        threads=0, block_threads=args.block, memalloc=None, impl_type=None, ssd_image=ssd_image, bam_args=[],
        resolved_bam_settings={}, max_cycle=args.max_cycle, notes=[])
    bench = SimpleNamespace(name=name, raw_queue=False)
    device = rbb.load_device_profile(args.device_profile) if args.device_profile else None
    manifest = out_dir / f"{name}_manifest.tsv"
    command = rbb.runner_command(bench, mapping, manifest, name, out_dir, args.profile, args.timeout,
                                 dict(e.split("=", 1) for e in args.gids_env), device)
    if args.gpgpusim_config:
        rbb.set_option(command, "--gpgpusim-config", str(Path(args.gpgpusim_config).resolve()))
    rbb.apply_accessor_pin_model(command, "seq_read", "auto", mapping.notes)  # Bam<T> reads use seq_read
    row = {"name": name, "suite": "bam-compat", "class": "Streaming", "workdir": ".", "command": " ".join(program),
           "note": f"{note}; page_size={page} pages={cache // page} queue_depth={args.qdepth} "
                   f"queue_pairs={args.queues} max_cycle={args.max_cycle}"}
    with manifest.open("w", newline="") as sink:
        w = csv.DictWriter(sink, fieldnames=rbb.MANIFEST_FIELDS, delimiter="\t", lineterminator="\n")
        w.writeheader()
        w.writerow(row)
    env = {k: v for k, v in os.environ.items() if not k.startswith("GIDS_")}
    env["GIDS_GPGPU_BUILD"] = str(GPGPU_BUILD or tree / "AccelSim2-GIDS/gpu-simulator/build/release/gpgpu-sim")
    (out_dir / "mapping.json").write_text(json.dumps({"runner_command": command, "manifest_row": row,
                                                      "notes": mapping.notes}, indent=2) + "\n")
    start = time.monotonic()
    with (out_dir / "runner.log").open("w") as log:
        proc = subprocess.run(command, cwd=rbb.GIDS, env=env, stdout=log, stderr=subprocess.STDOUT, check=False)
    wall = time.monotonic() - start
    summary = rbb.native.read_row(out_dir / "raw/summary.csv")
    text = Path(summary["stdout"]).read_text(errors="replace")
    return proc.returncode, wall, summary, text


def run_variant(rbb, case, variant, mode, args, run_dir, tree):
    bdir = run_dir / f"bundle_{variant}"
    name = f"bw_{case[:2]}_{variant}_{mode}"
    out_dir = (run_dir / f"{variant}_{mode}").resolve()
    out_dir.mkdir(parents=True, exist_ok=False)
    prog_out = out_dir / "program_out"
    prog_out.mkdir()
    program = [str(BINARY), f"--bundle={bdir.resolve()}", f"--out={prog_out}", f"--mode={mode}",
               f"--passes={args.passes}", f"--page={args.page}", f"--cache={args.cache}", f"--queues={args.queues}",
               f"--qdepth={args.qdepth}", f"--block={args.block}"]
    if getattr(args, "grid_sms", 0):
        program.append(f"--grid-sms={args.grid_sms}")
    result = {"case": case, "variant": variant, "mode": mode, "out_dir": str(out_dir)}
    try:
        rc, wall, summary, text = simulate(rbb, name, program, out_dir, args, tree,
                                           f"0={bdir.resolve()}/image.bin:0" if mode == "bam" else "",
                                           f"benchmarks/bam port {case} {variant} {mode}")
        result.update(runner_exit=rc, wall_s=round(wall, 1))
        errors = rbb.validate_run(summary, text, writes_storage=False)
        if mode == "direct":
            # no storage range exists in the native control: routing evidence cannot appear
            errors = [e for e in errors if e != "missing_explicit_routing_capability"]
        result["simulator_errors"] = errors
        result["summary"] = {k: summary.get(k) for k in rbb.RESULT_FIELDS}
        result["kernels"] = kernel_cycles(text)
        result["pass_cycles"] = pass_cycles(result["kernels"], args.passes)
        ok, verification = bundle.verify(bdir, prog_out, args.passes)
        result["verification"] = verification
        result["status"] = "PASS" if ok and not errors and rc == 0 else "FAIL"
    except (OSError, ValueError, KeyError) as exc:
        result["status"] = "FAIL"
        result["simulator_errors"] = [f"missing_or_invalid_result:{exc}"]
    return result


def run_variant_device(_launcher, case, variant, mode, args, run_dir, tree):
    import run_simulator
    bdir = (run_dir / f"bundle_{variant}").resolve()
    out_dir = (run_dir / f"{variant}_{mode}").resolve()
    prog_out = out_dir / "program_out"
    prog_out.mkdir(parents=True, exist_ok=False)
    program = [str(BINARY), f"--bundle={bdir}", f"--out={prog_out}", f"--mode={mode}"]
    for key in ("passes", "page", "cache", "queues", "qdepth", "block", "grid_sms"):
        program.append(f"--{key.replace('_', '-')}={getattr(args, key)}")
    result = {"case": case, "variant": variant, "mode": mode, "out_dir": str(out_dir),
              "execution": "bam_device_code"}
    try:
        record = run_simulator.run(
            program, out_dir / "sim", build=GPGPU_BUILD or tree / "AccelSim2-GIDS/gpu-simulator/build/release/gpgpu-sim",
            config=args.gpgpusim_config, timeout=args.timeout, max_cycles=args.max_cycle,
            fetch_ns=args.fetch_ns, post_ns=args.post_ns,
            storage=mode == "bam", ssd_env={"GPU_UBENCH_SSD_PROFILE": args.ssd_profile,
                "GPU_UBENCH_SSD_DATA": "copy", "GPU_UBENCH_SSD_IMAGE": f"0={bdir}/image.bin:0"})
        ok, verification = bundle.verify(bdir, prog_out, args.passes)
        workload_record = json.loads((prog_out / "record.json").read_text())
        errors = list(record["errors"])
        if workload_record.get("backend") != "simdev":
            errors.append("wrong_binary_backend")
        cycles = pass_cycles(record["kernels"], args.passes)
        if cycles is None:
            errors.append("cannot_identify_pass_cycles")
        result.update(runner_exit=record["returncode"], wall_s=record["wall_s"],
                      kernels=record["kernels"], pass_cycles=cycles, simulator_errors=errors,
                      summary={"tot_sim_cycles": record["kernel_cycles"]}, verification=verification,
                      status="PASS" if ok and not errors else "FAIL")
    except (OSError, ValueError, KeyError) as exc:
        result.update(status="FAIL", simulator_errors=[f"missing_or_invalid_result:{exc}"])
    return result


def pass_cycles(kernels, passes):
    """Cycles per pass: split at the repeats of the first launch's kernel when it starts each pass and nowhere
    else (16 components, bam: 4 propagation rounds in one pass, 5 in the next), else evenly."""
    if not kernels:
        return None
    starts = [i for i, k in enumerate(kernels) if k["kernel"] == kernels[0]["kernel"]]
    if len(starts) == passes:
        return [sum(k["cycles"] for k in kernels[a:b]) for a, b in zip(starts, starts[1:] + [len(kernels)])]
    if len(kernels) % passes:
        return None
    per_pass = len(kernels) // passes
    return [sum(k["cycles"] for k in kernels[p * per_pass:(p + 1) * per_pass]) for p in range(passes)]


def rescan(result_path):
    """Re-parses the stdout logs of a finished batch (kernel cycles) and rewrites its result files."""
    record = json.loads(Path(result_path).read_text())
    passes = int(record["options"]["passes"])
    for row in record["rows"]:
        logs = list(Path(row["out_dir"]).rglob("stdout.log"))
        if logs:
            row["kernels"] = kernel_cycles(logs[0].read_text(errors="replace"))
            row["pass_cycles"] = pass_cycles(row["kernels"], passes)
    Path(result_path).write_text(json.dumps(record, indent=2) + "\n")
    slim = {**record, "rows": [{k: v for k, v in r.items() if k != "kernels"} for r in record["rows"]]}
    (BENCH / record["case"] / "gids" / "result.json").write_text(json.dumps(slim, indent=2) + "\n")
    return record


GPGPU_BUILD = None  # --gpgpu-build


def main():
    global BINARY, GPGPU_BUILD  # --binary, --gpgpu-build
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--execution", choices=("device-code", "legacy"), default="device-code")
    p.add_argument("--ssd-profile", default="optane", help="device-code SSD service profile")
    p.add_argument("--fetch-ns", type=int, default=900)
    p.add_argument("--post-ns", type=int, default=1700)
    p.add_argument("cases", nargs="*", default=list(bundle.CASES))
    p.add_argument("--tree", type=Path, default=TREE,
                   help="simulator tree (built libcudart + gids scripts)")
    p.add_argument("--modes", default="bam,direct")
    p.add_argument("--variants", default="", help="comma list; default all of a case")
    p.add_argument("--passes", type=int, default=2)
    p.add_argument("--page", type=int, default=4096)
    p.add_argument("--cache", type=int, default=64 << 20)
    p.add_argument("--queues", type=int, default=16)
    p.add_argument("--qdepth", type=int, default=1024)
    p.add_argument("--block", type=int, default=128)
    p.add_argument("--profile", default=None, help="legacy backend only")
    p.add_argument("--device-profile", default=None, help="legacy backend only")
    p.add_argument("--gpgpusim-config", default=None,
                   help="default: full 108-SM A100 for device code; 22-SM historical config for legacy")
    p.add_argument("--gids-env", action="append", default=[], metavar="GIDS_NAME=VALUE")
    p.add_argument("--grid-sms", type=int, default=None,
                   help="SMs bam_workloads' grid cap counts (0: the config's SMs); fixes the grid across GPUs")
    p.add_argument("--max-cycle", type=int, default=200_000_000)
    p.add_argument("--timeout", type=int, default=7200, help="wall seconds per run")
    p.add_argument("--jobs", type=int, default=4, help="concurrent simulator runs")
    p.add_argument("--max-queries", type=int, default=None, help="first N queries only (01-03)")
    p.add_argument("--label", default="")
    p.add_argument("--no-current", action="store_true",
                   help="keep the run directory only; leave <case>/gids/result.json alone")
    p.add_argument("--binary", type=Path, default=None,
                   help="default build/simdev/bam_workloads; build/gids only with --execution legacy")
    p.add_argument("--gpgpu-build", type=Path, default=None, metavar="DIR",
                   help="simulator build whose libcudart.so the runs load (default the tree's build/release/gpgpu-sim); "
                        "lets a second build run next to one still in use")
    args = p.parse_args()
    legacy = args.execution == "legacy"
    if not legacy and (args.profile or args.device_profile or args.gids_env):
        p.error("--profile, --device-profile and --gids-env require --execution legacy")
    if any(c not in bundle.CASES for c in args.cases):
        p.error("unknown case")
    if args.modes not in ("bam", "direct", "bam,direct", "direct,bam"):
        p.error("--modes must select bam, direct, or both")
    if args.variants and any(not set(args.variants.split(",")).issubset(bundle.CASES[c]) for c in args.cases):
        p.error("a selected variant is not present in every selected case")
    if min(args.passes, args.jobs, args.page, args.cache, args.queues, args.qdepth, args.block) <= 0:
        p.error("run sizes and --jobs must be positive")
    args.grid_sms = args.grid_sms if args.grid_sms is not None else (0 if legacy else 106)
    args.profile = args.profile or "bam_artifact_calibrated"
    args.device_profile = args.device_profile or "bam_a100_pcie4:gids_optane_4kb_read"
    stage = "gids" if legacy else "simdev"
    BINARY = (args.binary or BENCH / "build" / stage / "bam_workloads").resolve()
    GPGPU_BUILD = args.gpgpu_build.resolve() if args.gpgpu_build else None
    args.gpgpusim_config = args.gpgpusim_config or (canonical_config(args.tree) if legacy else
        str(args.tree / "AccelSim2-GIDS/gids/configs/accelsim/canonical/a100_hbm2e_full_40ch.gpgpusim.config"))
    if not BINARY.is_file():
        sys.exit(f"missing {BINARY}: run benchmarks/bam/build.sh {'legacy' if legacy else 'simdev'}")
    if legacy:
        print("Using the retired abstract backend for historical reproduction.", file=sys.stderr)
        rbb = load_launcher(args.tree)
    else:
        sys.path.insert(0, str(args.tree / "scripts"))
        rbb = None
    build = json.loads(Path(str(BINARY) + ".build.json").read_text())
    if build.get("target") != stage:
        p.error(f"binary metadata target must be {stage}")
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + (f"_{args.label}" if args.label else "")
    jobs = []
    for case in args.cases:
        run_dir = BENCH / "results" / case / stage / stamp
        run_dir.mkdir(parents=True, exist_ok=False)
        variants = [v for v in bundle.CASES[case] if not args.variants or v in args.variants.split(",")]
        for variant in variants:
            bundle.build(case, variant, args.max_queries).write(run_dir / f"bundle_{variant}")
            for mode in args.modes.split(","):
                jobs.append((case, variant, mode, run_dir))
    from concurrent.futures import ThreadPoolExecutor
    results = {}
    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        runner = run_variant if legacy else run_variant_device
        futures = {pool.submit(runner, rbb, c, v, m, args, d, args.tree): (c, v, m, d) for c, v, m, d in jobs}
        for f in futures:
            c, v, m, d = futures[f]
            r = f.result()
            results.setdefault((c, d), []).append(r)
            print(f"{r['status']} {c} {v} {m} cycles={r.get('summary', {}).get('tot_sim_cycles')} "
                  f"pass_cycles={r.get('pass_cycles')} errors={r.get('simulator_errors')} wall={r.get('wall_s')}s",
                  flush=True)
    failed = 0
    for (case, run_dir), rows in results.items():
        status = "PASS" if all(r["status"] == "PASS" for r in rows) else "FAIL"
        failed += status != "PASS"
        record = {"case": case, "stage": stage, "run_id": run_dir.name, "status": status,
                  "evidence_class": "legacy_abstract_backend" if legacy else "bam_device_code",
                  "simulator_tree": str(args.tree),
                  "simulator_revision": subprocess.run(["git", "-C", str(args.tree), "rev-parse", "HEAD"],
                                                       capture_output=True, text=True).stdout.strip(),
                  "build": build, "options": {k: str(v) for k, v in vars(args).items()}, "rows": rows}
        (run_dir / "result.json").write_text(json.dumps(record, indent=2) + "\n")
        slim = {**record, "rows": [{k: v for k, v in r.items() if k != "kernels"} for r in rows]}
        if legacy and not args.no_current:
            (BENCH / case / "gids" / "result.json").write_text(json.dumps(slim, indent=2) + "\n")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
