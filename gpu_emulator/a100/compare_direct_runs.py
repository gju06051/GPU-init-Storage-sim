#!/usr/bin/env python3
"""Per-variant and per-kernel cycles of two direct-mode simulator runs (benchmarks/bam/run_gids.py labels).

  python3 a100/compare_direct_runs.py BASE_LABEL NEW_LABEL [--cases 28_cugraph_triangle_jaccard,...]

Reads benchmarks/results/<case>/gids/*_<label>/result.json; prints each variant's total
cycles under both labels and their ratio, the kernels whose cycles moved by more than
--threshold, and the geometric mean and median of the variant ratios.
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import os
import statistics

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "benchmarks", "results")


def rows(label: str, cases: set[str] | None):
    out = {}
    for path in sorted(glob.glob(os.path.join(ROOT, "*", "gids", f"*_{label}", "result.json"))):
        case = path.split(os.sep)[-4]
        if cases and case not in cases:
            continue
        for r in json.load(open(path)).get("rows", []):
            if r.get("mode") != "direct" or r.get("status") != "PASS":
                continue
            out[(case, r["variant"])] = r
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("base")
    ap.add_argument("new")
    ap.add_argument("--cases", default="")
    ap.add_argument("--threshold", type=float, default=0.05, help="report kernels that moved by more (fraction)")
    a = ap.parse_args()
    cases = set(c for c in a.cases.split(",") if c) or None
    base, new = rows(a.base, cases), rows(a.new, cases)
    ratios = []
    print(f"{'case':34s} {'variant':22s} {a.base:>14s} {a.new:>14s} {'ratio':>7s}")
    for key in sorted(set(base) & set(new)):
        b = int(base[key]["summary"]["tot_sim_cycles"])
        n = int(new[key]["summary"]["tot_sim_cycles"])
        ratios.append(n / b)
        print(f"{key[0]:34s} {key[1]:22s} {b:14d} {n:14d} {n / b:7.3f}")
        bk, nk = base[key].get("kernels", []), new[key].get("kernels", [])
        for x, y in zip(bk, nk):
            if x["kernel"] != y["kernel"] or not x["cycles"]:
                continue
            r = y["cycles"] / x["cycles"]
            if abs(r - 1) > a.threshold:
                print(f"{'':34s}   kernel {x['uid']:>3s} {x['kernel'][:48]:48s} {x['cycles']:>10d} -> {y['cycles']:>10d} ({r:.2f})")
    if ratios:
        gm = math.exp(sum(math.log(r) for r in ratios) / len(ratios))
        print(f"\n{len(ratios)} variants: median {statistics.median(ratios):.3f}, geomean {gm:.3f}, "
              f"min {min(ratios):.3f}, max {max(ratios):.3f}")
    missing = sorted(set(base) - set(new))
    if missing:
        print(f"not in {a.new}: {len(missing)} ({', '.join(f'{c}/{v}' for c, v in missing[:8])}{' ...' if len(missing) > 8 else ''})")


if __name__ == "__main__":
    main()
