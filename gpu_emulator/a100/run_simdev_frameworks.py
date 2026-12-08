#!/usr/bin/env python3
"""The framework workloads in bam mode with BaM's own device code on the simulator (simdev), set up as the
A100's runs without BaM's statistics counters (a100_20261009_bd4_optane_r*: page 4 KiB, cache 64 MiB,
16 queues of 1,024, blocks of 128, the grid over 106 SMs, the emulator's Optane profile).

  python3 a100/run_simdev_frameworks.py --label simdev_its_20261011 --build BUILD/gpgpu-sim --config CFG \
      [--opts "-gpgpu_simt_its 1;..."] [--variants 01_cuvs_refine/refine,...] [--jobs 8] [--timeout 86400] \
      [--mode direct --binary benchmarks/build_validation/gids/bam_workloads]
  python3 a100/run_simdev_frameworks.py --label simdev_its_20261011 --summary

Each variant runs benchmarks/build_simdev/simdev/bam_workloads (bam/build.sh simdev, no_stats.patch) under
gids/ubench/run_sim_probe.sh in results/<label>/<case>__<variant>/; outputs are checked against the bundle's
references (bam/bundle.py), the kernels' cycles split into passes as run_gids.py does. --summary compares the
warm pass with the A100's (the median of its eight runs). --mode direct runs the variants' direct kernels the
same way (no BaM), against the A100's direct rows.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import re
import statistics
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

HERE = Path(__file__).resolve().parent
TREE = HERE.parent.parent
BENCH = TREE / "benchmarks"
RESULTS = HERE.parent / "results"
BINARY = BENCH / "build_simdev" / "simdev" / "bam_workloads"
PROBE = TREE / "AccelSim2-GIDS" / "gids" / "ubench" / "run_sim_probe.sh"
A100_LABEL = "a100_20261009_bd4_optane_r"
SM_GHZ = 1.41
KERNEL_RE = re.compile(r"kernel_name = (\S+)\s*\nkernel_launch_uid = ([\d ]+)\s*\n(?:.*\n){0,12}?gpu_sim_cycle = (\d+)")
PARAMS = dict(passes=2, page=4096, cache=64 << 20, queues=16, qdepth=1024, block=128, grid_sms=106)
ENV = {"GPU_UBENCH_SSD_PROFILE": "optane", "GPU_UBENCH_SSD_QUEUES": "1024"}

sys.path.insert(0, str(BENCH / "bam"))


def a100_rows(mode="bam"):
    """(case, variant) -> warm-pass ms of each of the A100's eight runs in that mode."""
    out = {}
    for path in sorted(glob.glob(str(BENCH / "results" / "*" / "ubench" / f"*_{A100_LABEL}*" / "result.json"))):
        case = Path(path).parts[-4]
        for r in json.load(open(path)).get("rows", []):
            rec = r.get("record") or {}
            if r.get("mode") != mode or r.get("status") != "PASS" or not rec.get("pass_ms"):
                continue
            out.setdefault((case, r["variant"]), []).append(rec["pass_ms"][-1])
    return out


def bundle_dir(case, variant):
    hits = sorted(glob.glob(str(BENCH / "results" / case / "gids" / "*" / f"bundle_{variant}" / "image.bin")))
    return Path(hits[-1]).parent if hits else None


def kernel_cycles(text):
    return [{"kernel": n, "uid": u.strip(), "cycles": int(c)} for n, u, c in KERNEL_RE.findall(text)]


def pass_cycles(kernels, passes):
    """run_gids.py's split: at the repeats of the first kernel when it starts each pass, else evenly."""
    if not kernels:
        return None
    starts = [i for i, k in enumerate(kernels) if k["kernel"] == kernels[0]["kernel"]]
    if len(starts) == passes:
        return [sum(k["cycles"] for k in kernels[a:b]) for a, b in zip(starts, starts[1:] + [len(kernels)])]
    if len(kernels) % passes:
        return None
    n = len(kernels) // passes
    return [sum(k["cycles"] for k in kernels[p * n:(p + 1) * n]) for p in range(passes)]


def run_one(case, variant, a):
    run = RESULTS / a.label / f"{case}__{variant}"
    if (run / "record.json").exists():
        return json.loads((run / "record.json").read_text())
    bdir = bundle_dir(case, variant)
    rec = {"case": case, "variant": variant, "mode": a.mode, "status": "FAIL"}
    if not bdir:
        rec["error"] = "no bundle"
        return rec
    run.mkdir(parents=True, exist_ok=True)
    out = run / "out"
    out.mkdir(exist_ok=True)
    prog = [str(a.binary), f"--bundle={bdir}", f"--out={out}", f"--mode={a.mode}"] + \
           [f"--{k.replace('_', '-')}={v}" for k, v in PARAMS.items()]
    cmd = ["bash", str(PROBE), a.build, a.config, str(run)] + (["-o", a.opts] if a.opts else []) + ["--"] + prog
    env = dict(os.environ, **ENV)
    t0 = time.monotonic()
    try:
        proc = subprocess.run(cmd, env=env, timeout=a.timeout, capture_output=True, text=True)
        rc = proc.returncode
    except subprocess.TimeoutExpired:
        rc = "timeout"
    rec["wall_s"] = round(time.monotonic() - t0, 1)
    rec["rc"] = rc
    text = (run / "stdout.log").read_text(errors="replace") if (run / "stdout.log").exists() else ""
    rec["kernels"] = kernel_cycles(text)
    rec["pass_cycles"] = pass_cycles(rec["kernels"], PARAMS["passes"])
    rec["its"] = (re.findall(r"its_simt_stack: (.*)", text) or [None])[-1]
    rec["nvme"] = (re.findall(r"gids_nvme_device\[\d+\] (.*)", text) or [None])[-1]
    try:
        import bundle  # benchmarks/bam/bundle.py
        ok, ver = bundle.verify(bdir, out, PARAMS["passes"])
    except Exception as exc:  # noqa: BLE001 - recorded, not raised
        ok, ver = False, {"error": str(exc)}
    rec["verified"] = bool(ok)
    rec["verification"] = ver
    rec["status"] = "PASS" if rc == 0 and ok and rec["pass_cycles"] else "FAIL"
    (run / "record.json").write_text(json.dumps(rec, indent=1, default=str) + "\n")
    return rec


def summary(label):
    a100 = {m: a100_rows(m) for m in ("bam", "direct")}
    rows = []
    for path in sorted(glob.glob(str(RESULTS / label / "*" / "record.json"))):
        r = json.loads(Path(path).read_text())
        key = (r["case"], r["variant"])
        ref = a100[r.get("mode", "bam")].get(key)
        warm = r.get("pass_cycles")[-1] if r.get("pass_cycles") else None
        sim_us = warm / (SM_GHZ * 1e3) if warm else None
        a_us = statistics.median(ref) * 1e3 if ref else None
        rows.append((key, r["status"], sim_us, a_us, r.get("wall_s")))
    print(f"{'case/variant':52s} {'status':6s} {'sim warm us':>12s} {'A100 us':>10s} {'ratio':>7s} {'wall s':>8s}")
    ratios = []
    for key, st, s, x, w in rows:
        ratio = s / x if s and x else None
        if ratio and st == "PASS":
            ratios.append(ratio)
        print(f"{key[0] + '/' + key[1]:52s} {st:6s} {s or 0:12.1f} {x or 0:10.1f} {ratio or 0:7.2f} {w or 0:8.0f}")
    if ratios:
        print(f"\n{len(ratios)} variants: median {statistics.median(ratios):.2f}, "
              f"geomean {statistics.geometric_mean(ratios):.2f}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--label", required=True)
    ap.add_argument("--build", help="simulator build dir holding libcudart.so")
    ap.add_argument("--config", help="gpgpusim.config")
    ap.add_argument("--opts", default="", help="extra config lines, ';'-separated (run_sim_probe.sh -o)")
    ap.add_argument("--mode", default="bam", choices=("bam", "direct"), help="bam_workloads --mode")
    ap.add_argument("--binary", type=Path, default=BINARY, help="bam_workloads to run")
    ap.add_argument("--variants", default="", help="case/variant,...; default every variant the A100 ran")
    ap.add_argument("--grid-sms", type=int, default=PARAMS["grid_sms"],
                    help="the grid's SM count (default 106, the A100 less its two emulator SMs)")
    ap.add_argument("--jobs", type=int, default=8)
    ap.add_argument("--timeout", type=float, default=86400)
    ap.add_argument("--summary", action="store_true")
    a = ap.parse_args()
    PARAMS["grid_sms"] = a.grid_sms
    if a.summary:
        summary(a.label)
        return
    if not (a.build and a.config):
        ap.error("--build and --config are required to run")
    keys = sorted(a100_rows(a.mode))
    if a.variants:  # in the order given (longest first keeps the pool busy)
        have = set(keys)
        keys = [k for k in (tuple(v.split("/", 1)) for v in a.variants.split(",")) if k in have]
    (RESULTS / a.label).mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(a.jobs) as pool:
        futs = {pool.submit(run_one, c, v, a): (c, v) for c, v in keys}
        for f in as_completed(futs):
            r = f.result()
            print(f"{r['status']} {r['case']}/{r['variant']} pass_cycles={r.get('pass_cycles')} "
                  f"wall={r.get('wall_s')}s", flush=True)
    summary(a.label)


if __name__ == "__main__":
    main()
