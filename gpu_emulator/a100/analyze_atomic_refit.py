#!/usr/bin/env python3
"""The 2026-11-03 refit behind docs/validation/atomic_units_20261103.md: the atomic units' costs from atomic_probe
per operation (both sides without their launches' fixed time, analyze_atomic.py --per-op), and the refitted model
against 66d8a40's on the probe cells and on the 40 atomic conditions of docs/a100_gaps_20261013.md.

  python3 gpu_emulator/a100/analyze_atomic_refit.py --m13 RUN --base RUN --run DIR [--json OUT.json] \
      [--export DIR]

--m13 and --base are the 2026-10-11/12 runs (results/atomic_20261011/{m13,base}: 66d8a40's costs, and the model
before the units). --run is this round's results/atomfit_20261103: miss/s<S>_i<N> (the 4,096-line target with the
miss costs scaled by S, N atomics a thread), sat/w<W>_i<N> (that target at W warps with the refitted costs),
cells/ (the contended targets with the refitted costs) and gap/<model>/ (the 40 conditions: the refitted config
alone, and with gap3's -gpgpu_atom_nonblocking 1 and -gpgpu_atomic_cost_load 1 or 1.5). --export writes the
per-operation values in analyze_atomic.py's export format (DIR/<label>_per_op.json).
"""
import argparse
import glob
import json
import math
import os
import re
import statistics
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import analyze_atomic as aa  # noqa: E402

UNITS, HIT_BEFORE = 80, 1.25  # -gpgpu_atomic_units; 66d8a40's -gpgpu_atomic_cost_hit
TARGETS = ("same", "sector", "line", "lines8", "lines32")
SHAPES = ((1, 1024), (1, 6912), (32, 1024))  # (lanes, warps) of the contended cells
LONG_US = 100.0  # A100 launches at least this long: the 5 us floor is under 5 % of them
GAP_OPS = ("red", "red_ld", "red_ldsec", "red_ldline", "red_ldfar", "add_ldsec", "cas", "cas_chain", "pair_acqrel",
           "pair_relaxed")
GAP_A100 = os.path.join(aa.DATA, "gap3_20261014/a100_round1/atomic.jsonl")
GAP_SUMMARY = os.path.join(aa.DATA, "gap3_20261014/summary.json")


def launches(d):
    """op -> (warm-up cycles, measured cycles, record) of one run directory."""
    log = open(os.path.join(d, "stdout.log"), errors="replace").read()
    ks = [int(c) for n, _, c in aa.KERNEL_RE.findall(log) if "atomic_kernel" in n]
    rows = [json.loads(l) for l in open(os.path.join(d, "atomic.jsonl")) if l.strip()]
    return {r["op"]: (ks[2 * i], ks[2 * i + 1], r) for i, r in enumerate(rows) if 2 * i + 1 < len(ks)}


def two_lengths(lo, hi):
    """op -> ops per cycle from two runs of one cell at different lengths: the difference of their launches."""
    a, b = launches(lo), launches(hi)
    out = {}
    for op in a.keys() & b.keys():
        ra, rb = a[op][2], b[op][2]
        ops = rb["warps"] * rb["lanes_per_warp"] * (rb["iters"] - ra["iters"])
        out[op] = ops / (b[op][1] - a[op][1])
    return out


def mean_log(pairs):
    return statistics.mean(math.log(s / h) for s, h in pairs)


def hit_fit(hw, hw_us, m13, refit):
    """The hit cost on the cells whose atomics all find a line their unit keeps (the units are the limit): the
    simulator's rate at cost c is k / c, k the units the cell keeps busy (m13's rate x 1.25)."""
    cells = []
    for t in TARGETS:
        for op in ("red", "add"):
            for lanes, warps in SHAPES:
                key = (t, op, lanes, warps)
                if key in hw and key in m13:
                    us = hw_us[key]
                    cells.append({"cell": "|".join(map(str, key)), "a100_us": round(us, 2), "a100": hw[key],
                                  "m13": m13[key], "units_busy": m13[key] * HIT_BEFORE, "refit": refit.get(key),
                                  "long": us >= LONG_US})
    used = [c for c in cells if c["long"] and c["units_busy"] > 0.9]
    scan = []
    for i in range(120, 141):
        cost = i / 100
        e = [math.log(c["units_busy"] / cost / c["a100"]) for c in used]
        scan.append({"cost": cost, "mean_log_error": statistics.mean(e),
                     "median_abs_error": statistics.median(abs(x) for x in e)})
    best = min(scan, key=lambda s: abs(s["mean_log_error"]))
    return {"cells": cells, "fit_cells": len(used), "scan": scan, "best_cost": best["cost"],
            "m13_mean_log_error": mean_log([(c["m13"], c["a100"]) for c in used]),
            "refit_mean_log_error": mean_log([(c["refit"], c["a100"]) for c in used if c["refit"]])}


def miss_sweep(run, hw):
    out = []
    for lo in sorted(glob.glob(os.path.join(run, "miss", "s*_i16"))):
        s = os.path.basename(lo)[1:-4]
        hi = lo[:-3] + "i32"
        if not os.path.isdir(hi):
            continue
        for op, v in sorted(two_lengths(lo, hi).items()):
            h = hw[("spread", op, 32, 1024)]
            out.append({"scale": float(s), "op": op, "sim": v, "a100": h, "ratio": v / h})
    return out


def saturation(run, hw):
    out = []
    for lo in sorted(glob.glob(os.path.join(run, "sat", "w*_i*"))):
        w, n = re.match(r"w(\d+)_i(\d+)$", os.path.basename(lo)).groups()
        hi = os.path.join(run, "sat", f"w{w}_i{2 * int(n)}")
        if not os.path.isdir(hi):
            continue
        for op, v in sorted(two_lengths(lo, hi).items()):
            h = hw[("spread", op, 32, int(w))]
            out.append({"warps": int(w), "op": op, "sim": v, "a100": h, "ratio": v / h, "a100_slice_cycles": UNITS / h})
    return out


def gap_a100(floor):
    """The 40 conditions' A100 rates per operation (gap3's first round), with campaign step 3's launch floor."""
    out = {}
    for r in map(json.loads, open(GAP_A100)):
        if r.get("bench") == "atomic_probe" and r["warps"] == 1024 and r["ms"] * 1e3 > floor:
            out[(r["target"], r["op"], r["lanes_per_warp"])] = \
                r["warps"] * r["lanes_per_warp"] * r["iters"] / ((r["ms"] * 1e3 - floor) * aa.MHZ)
    return out


def gap_rerun(run, floor):
    hw = gap_a100(floor)
    out = {"a100_floor_us": floor, "models": {}}
    for model_dir in sorted(glob.glob(os.path.join(run, "gap", "*"))):
        if not os.path.isdir(model_dir):
            continue
        rows = []
        for d in sorted(glob.glob(os.path.join(model_dir, "*"))):
            if not os.path.isfile(os.path.join(d, "atomic.jsonl")):
                continue
            for op, (warm, measured, r) in launches(d).items():
                key = (r["target"], op, r["lanes_per_warp"])
                if op in GAP_OPS and key in hw and measured > warm:
                    v = r["warps"] * r["lanes_per_warp"] * (r["iters"] - 1) / (measured - warm)
                    rows.append({"target": key[0], "op": op, "lanes": key[2], "sim": v, "a100": hw[key],
                                 "ratio": v / hw[key]})
        if rows:
            out["models"][os.path.basename(model_dir)] = {
                "cells": len(rows), "median_abs_error": statistics.median(abs(r["ratio"] - 1) for r in rows),
                "rows": sorted(rows, key=lambda r: (r["target"], r["lanes"], r["op"]))}
    if os.path.exists(GAP_SUMMARY):  # the published whole-launch errors (launch latency 5,000, 66d8a40's costs)
        s = json.load(open(GAP_SUMMARY))["atomic"]
        out["whole_launch_20261014"] = {
            label: statistics.median(abs(r["ratio"] - 1) for r in s[label] if r["ratio"] and r["op"] in GAP_OPS and
                                     r["target"] in ("pages64", "lines32"))
            for label in ("m13", "load1", "load1.5") if label in s}
    return out


def panel(hw, sims):
    """The README's two atomics checks (analyze_design_gaps.py): simulator / A100 time an operation at 1,024 warps,
    reductions and returning adds, one lane and 32 lanes, median of the eight cells, for each model."""
    out = []
    for label, targets in (("one word or line", ("same", "line")), ("8-32 adjacent lines", ("lines8", "lines32"))):
        keys = [(t, op, lanes, 1024) for t in targets for op in ("red", "add") for lanes in (1, 32)]
        row = {"check": label, "cells": {}}
        for model, s in sims.items():
            if all(k in s for k in keys):
                ratios = {"|".join(map(str, k)): hw[k] / s[k] for k in keys}
                row["cells"][model] = ratios
                row[model] = statistics.median(ratios.values())
        out.append(row)
    return out


def markdown(out):
    h = out["hit"]
    lines = ["Hit cost (unit-bound cells, A100 launch >= 100 us):", "",
             "| Hit cost | Mean error of the rate | Median absolute error |", "| --- | ---: | ---: |"]
    lines += [f"| {s['cost']:.2f} | {100 * s['mean_log_error']:+.1f} % | {100 * s['median_abs_error']:.1f} % |"
              for s in h["scan"] if s["cost"] in (1.25, 1.3, 1.35)]
    lines += ["", "The 4,096-line target, 32 lanes, refitted costs (simulator / A100 per operation):", "",
              "| Warps | Reductions | Returning adds | Compare-and-swap |", "| ---: | ---: | ---: | ---: |"]
    sat = {(r["warps"], r["op"]): r for r in out["saturation"]}
    for w in sorted({r["warps"] for r in out["saturation"]}):
        lines.append(f"| {w:,} | " + " | ".join(f"{sat[(w, op)]['ratio']:.3f}" if (w, op) in sat else "–"
                                                 for op in ("red", "add", "cas")) + " |")
    lines += ["", "The README's checks, simulator / A100 time an operation (median of eight cells):", "",
              "| Check | 2026-10-11 model | 66d8a40 | Refitted |", "| --- | ---: | ---: | ---: |"]
    for r in out["panel"]:
        lines.append(f"| {r['check']} | " + " | ".join(f"{r[m]:.3f}" if m in r else "–"
                                                      for m in ("base", "m13", "atomfit_20261103")) + " |")
    g = out["gap"]
    lines += ["", f"The 40 conditions, median absolute error of the rate an operation (A100 floor {g['a100_floor_us']:.2f} us):",
              "", "| Model | Conditions | Median absolute error |", "| --- | ---: | ---: |"]
    lines += [f"| {m} | {v['cells']} | {100 * v['median_abs_error']:.1f} % |" for m, v in g["models"].items()]
    lines += [f"| whole launches, 2026-10-14: {m} | 40 | {100 * v:.1f} % |"
              for m, v in g.get("whole_launch_20261014", {}).items()]
    return "\n".join(lines) + "\n"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--m13", required=True)
    ap.add_argument("--base", required=True)
    ap.add_argument("--run", required=True)
    ap.add_argument("--json", default=None)
    ap.add_argument("--md", default=None)
    ap.add_argument("--export", default=None)
    a = ap.parse_args()
    records = aa.a100_records()
    floor = aa.launch_floor_us(records)
    hw = aa.a100(per_op=True)
    hw_us = {(r["target"], r["op"], r["lanes_per_warp"], r["warps"]): r["ms"] * 1e3 for r in records}
    sims = {"base": aa.sim(a.base, True), "m13": aa.sim(a.m13, True),
            "atomfit_20261103": aa.sim(os.path.join(a.run, "cells"), True)}
    out = {"a100_floor_us": floor,
           "hit": hit_fit(hw, hw_us, sims["m13"], sims["atomfit_20261103"]),
           "miss_sweep": miss_sweep(a.run, hw), "saturation": saturation(a.run, hw),
           "panel": panel(hw, sims), "gap": gap_rerun(a.run, floor)}
    h = out["hit"]
    print(f"A100 launch floor {floor:.2f} us; hit cost on {h['fit_cells']} cells: best {h['best_cost']:.2f}, mean log "
          f"error m13 {100 * h['m13_mean_log_error']:+.1f} %, refit {100 * h['refit_mean_log_error']:+.1f} %")
    for r in out["saturation"]:
        print(f"spread {r['op']:4s} {r['warps']:5d} warps: sim / A100 {r['ratio']:.3f} (A100 {r['a100_slice_cycles']:.2f} "
              f"cycles a slice)")
    for m, g in out["gap"]["models"].items():
        print(f"gap {m}: {g['cells']} cells, median |error| {100 * g['median_abs_error']:.1f} %")
    text = markdown(out)
    print(text)
    if a.md:
        open(a.md, "w").write(text)
    if a.json:
        with open(a.json, "w") as f:
            json.dump(out, f, indent=1)
    if a.export:
        os.makedirs(a.export, exist_ok=True)
        for label, s in sims.items():
            with open(os.path.join(a.export, f"{label}_per_op.json"), "w") as f:
                json.dump({"|".join(map(str, k)): round(v, 6) for k, v in sorted(s.items())}, f, indent=0)


if __name__ == "__main__":
    main()
