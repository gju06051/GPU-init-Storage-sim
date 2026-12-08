#!/usr/bin/env python3
"""Contended global atomics: the A100 (gpu_emulator/src/atomic_probe.cu, campaign step 3: data/a100_20261009/atomic,
atomic64) against the simulator running the same probe (build/sim/simprobe/atomic_probe under
gids/ubench/run_sim_probe.sh, one run directory per target). The simulator's time of a measured launch is its
kernel's gpu_sim_cycle (CUDA events there time the host); throughput = warps x lanes x iters / cycles, in ops per
SM cycle and per ns at 1,410 MHz.

  python3 a100/analyze_atomic.py RUN_DIR[=label] ... [--md FILE] [--export DIR] [--per-op]

A RUN may also be a JSON file that --export wrote (DIR/<label>.json: "target|op|lanes|warps" -> ops per SM cycle),
as the simulator's results kept under docs/data/a100_20261009/atomic_sim/.

--per-op leaves out each launch's fixed time: the simulator's measured launch less its one-atomic warm-up launch of
the same cell (the kernel start, the blocks' issue and the last atomics' drain are in both), the A100's CUDA event
time less the shortest launch it measured (one warp, one lane, 128 reductions: its launch, start and drain). Whole
launches compare unequal fixed times: the A100's events take ~5 us around a launch the simulator starts in 1,690
cycles (1.2 us), and the simulator runs 2-8x fewer atomics a thread than the A100's 128.
"""
import argparse
import glob
import json
import os
import re
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.normpath(os.path.join(HERE, "../docs/data/a100_20261009"))
MHZ = 1410.0
KERNEL_RE = re.compile(r"kernel_name = (\S+)\s*\nkernel_launch_uid = ([\d ]+)\s*\n(?:.*\n){0,12}?gpu_sim_cycle = (\d+)")


def a100_records(files=("atomic/atomic.jsonl", "atomic64/atomic.jsonl")):
    return [r for f in files for r in map(json.loads, open(os.path.join(DATA, f))) if r.get("bench") == "atomic_probe"]


def launch_floor_us(records):
    """The A100's shortest measured launch: one warp, one lane, reductions (5.12 us in campaign step 3)."""
    return min(r["ms"] * 1e3 for r in records if r["warps"] == 1 and r["lanes_per_warp"] == 1 and r["op"] == "red")


def a100(per_op=False):
    records = a100_records()
    floor = launch_floor_us(records) if per_op else 0.0
    out = {}
    for r in records:
        key = (r["target"], r["op"], r["lanes_per_warp"], r["warps"])
        if not per_op:
            out[key] = r["ops_per_ns"] / (MHZ / 1e3)
        elif r["ms"] * 1e3 > floor:
            out[key] = r["warps"] * r["lanes_per_warp"] * r["iters"] / ((r["ms"] * 1e3 - floor) * MHZ)
    return out


def sim(run, per_op=False):
    """(target, op, lanes, warps) -> ops per SM cycle from a run directory's records and kernels: each record's
    measured launch is the second atomic_kernel launch after the previous record's (a warm-up launch of one
    atomic a thread precedes it; a clock_kernel may follow). per_op: the measured launch less the warm-up. A .json
    file: an --export of such a run."""
    if run.endswith(".json"):
        out = {}
        for k, v in json.load(open(run)).items():
            t, o, l, w = k.split("|")
            out[(t, o, int(l), int(w))] = v
        return out
    out = {}
    for d in sorted(glob.glob(os.path.join(run, "*"))):
        log, recs = os.path.join(d, "stdout.log"), os.path.join(d, "atomic.jsonl")
        if not (os.path.exists(log) and os.path.exists(recs)):
            continue
        ks = [int(c) for n, _, c in KERNEL_RE.findall(open(log, errors="replace").read()) if "atomic_kernel" in n]
        rows = [json.loads(l) for l in open(recs) if l.strip()]
        for i, r in enumerate(rows):
            if 2 * i + 1 < len(ks):
                warm, measured = ks[2 * i], ks[2 * i + 1]
                ops = r["warps"] * r["lanes_per_warp"] * (r["iters"] - 1 if per_op else r["iters"])
                cycles = measured - warm if per_op else measured
                if cycles > 0:
                    out[(r["target"], r["op"], r["lanes_per_warp"], r["warps"])] = ops / cycles
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="+", help="RUN_DIR[=label]")
    ap.add_argument("--md", default=None)
    ap.add_argument("--export", default=None, help="write each run's ops per cycle to DIR/<label>.json")
    ap.add_argument("--per-op", action="store_true", help="both sides without their launches' fixed time")
    a = ap.parse_args()
    hw = a100(a.per_op)
    label = lambda r: r.split("=")[1] if "=" in r else os.path.splitext(os.path.basename(r.rstrip("/")))[0]
    sims = [(label(r), sim(r.split("=")[0], a.per_op)) for r in a.runs]
    if a.export:
        os.makedirs(a.export, exist_ok=True)
        for l, s in sims:
            with open(os.path.join(a.export, f"{l}.json"), "w") as f:
                json.dump({"|".join(map(str, k)): round(v, 6) for k, v in sorted(s.items())}, f, indent=0)
    keys = sorted(set().union(*(s.keys() for _, s in sims)))
    head = ["target / op / lanes / warps", "A100 ops/cycle"] + [f"{l} ops/cycle" for l, _ in sims] + \
           [f"{l} / A100" for l, _ in sims]
    lines = ["| " + " | ".join(head) + " |", "| --- |" + " ---: |" * (len(head) - 1)]
    for k in keys:
        h = hw.get(k)
        vals = [s.get(k) for _, s in sims]
        lines.append("| " + " | ".join([f"{k[0]} / {k[1]} / {k[2]} / {k[3]}", f"{h:.3f}" if h else "–"] +
                                       [f"{v:.3f}" if v else "–" for v in vals] +
                                       [f"{v / h:.2f}" if v and h else "–" for v in vals]) + " |")
    text = "\n".join(lines) + "\n"
    print(text)
    if a.md:
        open(a.md, "w").write(text)


if __name__ == "__main__":
    main()
