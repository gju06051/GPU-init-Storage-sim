#!/usr/bin/env python3
"""Summarise its_probe outputs side by side (an A100's and the simulator's).

  python3 analyze_its.py A100=its_a100.txt,its_a100_2.txt ipdom=sim/off_*/stdout.log its=run3/probe_*/stdout.log

Each argument is LABEL=FILE[,FILE...] (shell globs are expanded); a test found in
several files of one label takes the last. Cycles are SM cycles (%clock64).
"""
from __future__ import annotations

import glob
import re
import statistics
import sys


def parse(files):
    tests = {}
    for f in files:
        mine = {}  # a test in a later file replaces the earlier file's rows
        for line in open(f):
            if not line.startswith("ITS "):
                continue
            parts = line.split()
            kv = dict(p.split("=", 1) for p in parts[2:] if "=" in p)
            key = (parts[1],) + tuple(f"{k}={v}" for k, v in kv.items() if k not in ("lanes", "rep", "min", "med", "max",
                                                                                   "loop_heads", "active_lanes_sum",
                                                                                   "active_per_head", "cycles",
                                                                                   "per_round"))
            if "lanes" in kv:
                kv["lanes"] = [None if x == "x" else int(x) for x in kv["lanes"].split(",")]
            mine.setdefault(key, []).append(kv)
        tests.update(mine)
    return tests


def med(xs):
    xs = [x for x in xs if x is not None]
    return statistics.median(xs) if xs else None


def summary(t):
    out = {}
    for ns in (8, 256, 512, 1024, 4096):
        r = t.get(("sleep", "threads=1", f"ns={ns}"))
        if r:
            out[f"sleep {ns} ns (cycles)"] = int(r[-1]["med"])
    for mode in ("sleep", "spin"):
        lanes = [r["lanes"] for r in t.get(("release", f"mode={mode}"), [])]
        lane0 = [r["lanes"] for r in t.get(("release_lane0", f"mode={mode}"), [])]
        if lanes:
            out[f"release {mode}: lane 0 done"] = med([l[0] for l in lanes])
            out[f"release {mode}: last waiter out"] = med([max(x for x in l[1:] if x is not None) for l in lanes])
            out[f"release {mode}: first waiter out"] = med([min(x for x in l[1:] if x is not None) for l in lanes])
        if lane0:
            out[f"release {mode}: lane 0 cycles/flag"] = med([(l[-1] - l[0]) / (len(l) - 1) for l in lane0])
    for work in ("atom", "fence_atom"):
        for k in (0, 4, 8):
            seen = [r["lanes"] for r in t.get(("scan_seen", f"work={work}", f"k={k}"), [])]
            done = [r["lanes"] for r in t.get(("scan_done", f"work={work}", f"k={k}"), [])]
            if not seen:  # the first A100 run printed no work= field
                seen = [r["lanes"] for r in t.get(("scan_seen", f"k={k}"), [])] if work == "atom" else []
                done = [r["lanes"] for r in t.get(("scan_done", f"k={k}"), [])] if work == "atom" else []
            if seen:
                out[f"scan {work} k={k}: cycles/lane seen"] = med([(s[-1] - s[1]) / 30 for s in seen])
                out[f"scan {work} k={k}: last done"] = med([max(d) for d in done])
    for mode in ("alone", "load", "sleep"):
        r = t.get(("chains", f"mode={mode}", "n=256"))
        if r:
            out[f"chains {mode}: lanes 0-15"] = med([x["lanes"][0] for x in r])
            out[f"chains {mode}: lanes 16-31"] = med([x["lanes"][16] for x in r])
    r = t.get(("merge", "n=256"))
    if r:
        out["merge: active lanes per loop head"] = float(r[-1]["active_per_head"])
    for atom in (0, 1):
        for match in (0, 1):
            for groups in (1, 2, 4, 8, 16, 32):
                r = t.get(("masks", f"groups={groups}", f"match={match}", f"atom={atom}"))
                if r:
                    out[f"masks {'atom ' if atom else ''}{'match ' if match else ''}groups={groups}: cycles/round"] = \
                        float(r[-1]["per_round"])
    return out


def main(argv):
    cols = []
    for arg in argv:
        label, _, spec = arg.partition("=")
        files = [f for pat in spec.split(",") for f in sorted(glob.glob(pat))]
        cols.append((label, summary(parse(files))))
    keys = []
    for _, s in cols:
        for k in s:
            if k not in keys:
                keys.append(k)
    print(f"{'':44s}" + "".join(f"{label:>12s}" for label, _ in cols))
    for k in keys:
        cells = []
        for _, s in cols:
            v = s.get(k)
            cells.append(f"{'-':>12s}" if v is None else f"{v:12.1f}" if isinstance(v, float) else f"{v:12d}")
        print(f"{k:44s}" + "".join(cells))


if __name__ == "__main__":
    main(sys.argv[1:])
