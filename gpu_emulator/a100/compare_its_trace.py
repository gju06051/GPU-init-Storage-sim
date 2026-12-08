#!/usr/bin/env python3
"""Lane-by-lane timelines of one warp's BaM queue protocol, A100 against the simulator.

queue_bench --path=raw --trace-every=1 --trace-csv=... writes one row per command
(slot = tid * reqs + iteration, so rows come grouped by lane); this prints, per
iteration, every lane's submit end, completion detection and dequeue end in us from
the warp's first start, side by side for each CSV given, and the per-phase means.

  python3 a100/compare_its_trace.py A100.csv[:label] SIM.csv[:label] ... [--iters 0,1] [--reqs 8]
"""
from __future__ import annotations

import argparse
import csv
import statistics


def load(path: str, reqs: int):
    rows = list(csv.DictReader(open(path)))
    out = {}
    for i, r in enumerate(rows):
        lane, it = divmod(i, reqs)
        out[(int(r["it"]), lane)] = {k: int(v) for k, v in r.items() if k.startswith("t_")}
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("csv", nargs="+", help="trace CSV[:label]")
    ap.add_argument("--iters", default="0,1", help="iterations to print lane by lane")
    ap.add_argument("--reqs", type=int, default=8, help="commands per lane (queue_bench --reqs)")
    a = ap.parse_args()
    runs = []
    for spec in a.csv:
        path, _, label = spec.partition(":")
        runs.append((label or path, load(path, a.reqs)))
    for it in [int(x) for x in a.iters.split(",") if x]:
        print(f"iteration {it}: us from the warp's first start, submitted / seen / dequeued")
        heads = "  ".join(f"{label[:22]:>22}" for label, _ in runs)
        print(f"lane  {heads}")
        lanes = sorted({ln for _, d in runs for (i, ln) in d if i == it})
        t0 = {label: min(v["t_start"] for (i, _), v in d.items() if i == it) for label, d in runs}
        for ln in lanes:
            cells = []
            for label, d in runs:
                v = d.get((it, ln))
                if not v:
                    cells.append(f"{'-':>22}")
                    continue
                f = lambda k: (v[k] - t0[label]) / 1000
                cells.append(f"{f('t_submitted'):6.1f} {f('t_seen'):7.1f} {f('t_dequeued'):7.1f}")
            print(f"{ln:4d}  " + "  ".join(cells))
    print("\nmean us per command: submit, poll+detect (post to seen), dequeue, total")
    for label, d in runs:
        sub = [(v["t_submitted"] - v["t_cid"]) / 1000 for v in d.values()]
        det = [(v["t_seen"] - v["t_post"]) / 1000 for v in d.values()]
        deq = [(v["t_dequeued"] - v["t_seen"]) / 1000 for v in d.values()]
        tot = [(v["t_end"] - v["t_start"]) / 1000 for v in d.values()]
        print(f"  {label:24s} {statistics.mean(sub):7.1f} {statistics.mean(det):7.1f} "
              f"{statistics.mean(deq):7.1f} {statistics.mean(tot):7.1f}")


if __name__ == "__main__":
    main()
