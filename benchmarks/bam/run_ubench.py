#!/usr/bin/env python3
"""Stage 2: run the BaM ports on a real GPU against gpu_ubench's emulated SSD and check them.

Each variant runs twice: --mode=bam (BaM page cache + emulated NVMe; pass 0 starts cold,
later passes are warm) and --mode=direct (the same kernels over plain device memory).
Outputs of every pass must equal the bit-exact CPU references in the bundle.
"""
import argparse
import json
import os
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import bundle

BENCH = bundle.BENCH
BINARY = BENCH / "build/ubench/bam_workloads"
UBENCH_ENV_PREFIXES = ("GPU_UBENCH_",)


def gpu_uuid(gpu):
    out = subprocess.run(["nvidia-smi", "-i", str(gpu), "--query-gpu=uuid", "--format=csv,noheader"],
                         capture_output=True, text=True, check=True).stdout.strip()
    busy = subprocess.run(["nvidia-smi", "-i", out, "--query-compute-apps=pid", "--format=csv,noheader"],
                          capture_output=True, text=True, check=True).stdout.strip()
    if busy:
        raise RuntimeError(f"GPU {out} busy: {busy}")
    return out


def per_pass(cumulative):
    """BaM's range counters accumulate over passes; report each pass on its own."""
    rows, prev = [], {}
    for snap in cumulative:
        rows.append({n: {k: v - prev.get(n, {}).get(k, 0) for k, v in c.items()} for n, c in snap.items()})
        prev = snap
    return rows


def run_variant(case, variant, mode, args, run_dir, uuid):
    b = bundle.build(case, variant)
    bdir = run_dir / f"bundle_{variant}"
    if not bdir.exists():
        b.write(bdir)
    out = run_dir / f"{variant}_{mode}"
    out.mkdir(parents=True, exist_ok=False)
    cmd = [str(BINARY), f"--bundle={bdir}", f"--out={out}", f"--mode={mode}", f"--passes={args.passes}",
           f"--page={args.page}", f"--cache={args.cache}", f"--queues={args.queues}", f"--qdepth={args.qdepth}",
           f"--block={args.block}", f"--timeout={args.timeout}"]
    if getattr(args, "grid_sms", 0):
        cmd.append(f"--grid-sms={args.grid_sms}")
    if mode == "bam":
        cmd += [f"--ssd={args.ssd}", f"--emu-sms={args.emu_sms}"] + args.emu_arg
    env = {k: v for k, v in os.environ.items() if not k.startswith(UBENCH_ENV_PREFIXES)}
    env.update(CUDA_DEVICE_ORDER="PCI_BUS_ID", CUDA_VISIBLE_DEVICES=uuid)
    gpu_uuid(uuid)  # Recheck the shared GPU before every new process.
    start = time.monotonic()
    proc = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=args.timeout * (args.passes + 2))
    wall = time.monotonic() - start
    (out / "stdout.log").write_text(proc.stdout)
    (out / "stderr.log").write_text(proc.stderr)
    gpu_uuid(uuid)  # Refuse to accept a run if another process remains on the GPU.
    record = None
    for line in proc.stdout.splitlines():
        if line.startswith("BW_RECORD "):
            record = json.loads(line[len("BW_RECORD "):])
    ok, verification = (bundle.verify(bdir, out, args.passes) if proc.returncode == 0 else (False, {}))
    row = {"case": case, "variant": variant, "mode": mode, "returncode": proc.returncode, "wall_s": round(wall, 3),
           "evidence_class": "bam_port_real_gpu_device_memory" if mode == "direct" else "bam_port_real_gpu_emulated_ssd",
           "timing_clock": "cuda_event_workload_stream",
           "timing_scope": "workload run: includes launch gaps and in-run resets; excludes pre-run setup/H2D and output saving",
           "status": "PASS" if ok and record else "FAIL", "verification": verification, "command": cmd,
           "stderr_tail": proc.stderr[-2000:]}
    if record:
        row["pass_ms"] = record["pass_ms"]
        row["launch"] = {k: record[k] for k in ("block", "max_blocks", "device_sms", "workload_sms")}
        if "emu" in record:
            emu = record["emu"]
            row["emu"] = {k: emu.get(k) for k in ("profile", "lat_model", "lat_ns", "fetched", "completed",
                                                  "write_commands", "bytes", "post_lag_mean_ns", "post_lag_max_ns",
                                                  "cq_full", "inflight_at_stop", "emu_ctas", "n_queues",
                                                  "queues_used", "device_miops", "sm_cycles_per_ns",
                                                  "image_loaded_bytes") if k in emu}
            row["emu_raw"] = emu
            row["range_counts_per_pass"] = per_pass(record.get("range_counts") or [])
        row["record"] = {k: v for k, v in record.items() if k not in ("emu", "env", "range_counts")}
    return row


def main():
    global BINARY  # --binary
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cases", nargs="*", default=list(bundle.CASES))
    p.add_argument("--gpu", default="0")
    p.add_argument("--modes", default="bam,direct")
    p.add_argument("--passes", type=int, default=2)
    p.add_argument("--page", type=int, default=4096)
    p.add_argument("--cache", type=int, default=64 << 20)
    p.add_argument("--queues", type=int, default=16)
    p.add_argument("--qdepth", type=int, default=1024)
    p.add_argument("--block", type=int, default=128)
    p.add_argument("--ssd", default="optane", help="emulated SSD profile")
    p.add_argument("--emu-sms", type=int, default=2)
    p.add_argument("--emu-arg", action="append", default=[], help="extra emulator option, e.g. --lat-model=sum")
    p.add_argument("--grid-sms", type=int, default=0,
                   help="SMs bam_workloads' grid cap counts (0: its workload SMs); fixes the grid across GPUs")
    p.add_argument("--timeout", type=float, default=120)
    p.add_argument("--label", default="")
    p.add_argument("--binary", default=str(BINARY), help="bam_workloads to run (build.sh honours BUILD_DIR)")
    p.add_argument("--no-current", action="store_true",
                   help="keep the run directory only; leave <case>/ubench/result.json alone")
    args = p.parse_args()
    BINARY = Path(args.binary).resolve()
    if not BINARY.is_file():
        sys.exit(f"missing {BINARY}: run benchmarks/bam/build.sh ubench")
    uuid = gpu_uuid(args.gpu)
    build = json.loads(Path(str(BINARY) + ".build.json").read_text())
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    failed = 0
    for case in args.cases:
        run_dir = BENCH / "results" / case / "ubench" / (stamp + (f"_{args.label}" if args.label else ""))
        run_dir.mkdir(parents=True, exist_ok=False)
        rows = []
        for variant in bundle.CASES[case]:
            for mode in args.modes.split(","):
                row = run_variant(case, variant, mode, args, run_dir, uuid)
                rows.append(row)
                print(f"{row['status']} {case} {variant} {mode} pass_ms={row.get('pass_ms')} "
                      f"rc={row['returncode']}", flush=True)
        status = "PASS" if all(r["status"] == "PASS" for r in rows) else "FAIL"
        failed += status != "PASS"
        result = {"case": case, "stage": "ubench", "run_id": run_dir.name, "status": status,
                  "evidence_class": ("bam_port_real_gpu_device_memory" if args.modes == "direct"
                                     else "bam_port_real_gpu_emulated_ssd"),
                  "gpu_uuid": uuid, "build": build, "options": vars(args), "rows": rows}
        text = json.dumps(result, indent=2) + "\n"
        (run_dir / "result.json").write_text(text)
        summary = {**result, "rows": [{k: v for k, v in r.items() if k not in ("emu_raw", "command", "stderr_tail")}
                                      for r in rows]}
        if not args.no_current:
            (BENCH / case / "ubench" / "result.json").write_text(json.dumps(summary, indent=2) + "\n")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
