"""GPU 2 SQ-stage runs: attempt rate of a slot-searching lane inside and outside the windows in which another lane of
its warp is between 'slot acquired' and 'own doorbell' (the YIELD-heavy part of the I/O path).
attempts = r_out * t_out + r_in * t_in, least squares per bucket of searching lanes (itself included)."""
from pathlib import Path as _P
ROOT = str(_P(__file__).resolve().parents[4])
import gzip, csv, collections, statistics as st
import numpy as np
def overlap(a0, a1, b0, b1): return max(0.0, min(a1, b1) - max(a0, b0))
def union_len(iv, a0, a1):
    iv = sorted((max(a0, x), min(a1, y)) for x, y in iv if min(a1, y) > max(a0, x))
    tot, c0, c1 = 0.0, None, None
    for x, y in iv:
        if c1 is None or x > c1:
            if c1 is not None: tot += c1 - c0
            c0, c1 = x, y
        else: c1 = max(c1, y)
    if c1 is not None: tot += c1 - c0
    return tot
D = ROOT + "/docs/data/bam_array4x_slotlife_20261124/native/sqstage/owners.csv.gz"
R = [r for r in csv.DictReader(gzip.open(D, "rt")) if r["kept"] == "1" and r["stage"] == "measured"]
names = ["1", "2", "3-4", "5-8", "9-16", "17-24", "25+"]
def kb(k): return 0 if k < 1.5 else 1 if k < 2.5 else 2 if k < 4.5 else 3 if k < 8.5 else 4 if k < 16.5 else 5 if k < 24.5 else 6
for ssds in ("1", "4"):
    rows = collections.defaultdict(list)
    for rep in sorted({r["rep"] for r in R if r["ssds"] == ssds}):
        rs = [r for r in R if r["ssds"] == ssds and r["rep"] == rep]
        byw = collections.defaultdict(list)
        for r in rs: byw[int(r["owner_tid"]) // 32].append(r)
        for r in rs:
            a0, a1, n = int(r["slot_enter"]), int(r["slot_exit"]), int(r["slot_attempts"])
            if n < 30 or a1 <= a0: continue
            mates = [o for o in byw[int(r["owner_tid"]) // 32] if o is not r]
            k = 1 + sum(overlap(a0, a1, int(o["slot_enter"]), int(o["slot_exit"])) for o in mates) / (a1 - a0)
            tin = union_len([(int(o["slot_exit"]), int(o["pub_pre"])) for o in mates if o["pub_pre"] != ""], a0, a1)
            rows[kb(k)].append((n, (a1 - a0 - tin) / 1000, tin / 1000))
    print(f"--- GPU2 ssd{ssds} (sqstage runs): searching lanes (incl. itself): lanes | share of search time inside a warp-mate's slot->doorbell window | us/attempt outside | us/attempt inside")
    for b in range(7):
        v = rows[b]
        if len(v) < 20: continue
        y = np.array([x[0] for x in v], float); X = np.array([[x[1], x[2]] for x in v], float)
        coef, *_ = np.linalg.lstsq(X, y, rcond=None)
        share = X[:, 1].sum() / X.sum()
        print(f"  {names[b]:>5}: {len(v):5d} | {share:5.3f} | {1/coef[0]:5.2f} | {(1/coef[1] if coef[1] > 0 else float('inf')):6.2f}   (rate inside / outside = {coef[1]/coef[0]:.2f})")
