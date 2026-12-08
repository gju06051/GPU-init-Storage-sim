"""GPU 2 SQ-stage runs: the wait at an owner's YIELDs against BOTH the number of searching lanes k and the number of
lanes of the warp still waiting for a page w (non-owner lanes whose page is not VALID yet), stretches with constant k and
no other I/O-phase owner. 3-YIELD stretch: sqe_ready -> own doorbell (batch 1)."""
from pathlib import Path as _P
ROOT = str(_P(__file__).resolve().parents[4])
import gzip, csv, collections, statistics as st
import numpy as np
def overlap(a0, a1, b0, b1): return max(0.0, min(a1, b1) - max(a0, b0))
A = np.fromfile(ROOT + "/AccelSim2-GIDS/gids/results/bam_array4x_slotlife_20261124/hw/runs/4/1/02/assignment.bin", dtype=np.uint64)
page_of = (A // 512).astype(int)
D = ROOT + "/docs/data/bam_array4x_slotlife_20261124/native/sqstage/owners.csv.gz"
R = [r for r in csv.DictReader(gzip.open(D, "rt")) if r["kept"] == "1" and r["stage"] == "measured"]
rows = []
for key in sorted({(r["ssds"], r["rep"]) for r in R}):
    rs = [r for r in R if (r["ssds"], r["rep"]) == key]
    valid = {int(r["page"]): int(r["valid"]) for r in rs}
    owner = {int(r["page"]): int(r["owner_tid"]) for r in rs}
    ok = sum(1 for r in rs if page_of[int(r["owner_tid"])] == int(r["page"]))
    if ok < len(rs) * 0.99: print("assignment mismatch", key, ok, len(rs)); continue
    byw = collections.defaultdict(list)
    for r in rs: byw[int(r["owner_tid"]) // 32].append(r)
    for r in rs:
        if not (int(r["pub_tail_end"]) - int(r["pub_tail_begin"]) == 1 and r["publisher_tid"] == r["owner_tid"]): continue
        a0, a1 = int(r["sqe_ready"]), int(r["pub_pre"])
        if a1 <= a0: continue
        warp = int(r["owner_tid"]) // 32
        others = [o for o in byw[warp] if o is not r]
        if sum(overlap(a0, a1, int(o["slot_exit"]), int(o["valid"])) for o in others) > 0: continue
        full = sum(1 for o in others if int(o["slot_enter"]) <= a0 and int(o["slot_exit"]) >= a1)
        part = sum(1 for o in others if overlap(a0, a1, int(o["slot_enter"]), int(o["slot_exit"])) > 0)
        if full != part: continue
        # waiters: lanes of the warp that are not owners and whose page is not valid during the whole stretch
        w = 0; wpart = 0
        for l in range(32):
            tid = warp * 32 + l; p = page_of[tid]
            if owner.get(p) == tid: continue
            if valid[p] >= a1: w += 1
            elif valid[p] > a0: wpart += 1
        if wpart: continue
        rows.append(((a1 - a0) / 1000, full, w))
base = st.mean(x[0] for x in rows if x[1] == 0 and x[2] == 0) if any(x[1] == 0 and x[2] == 0 for x in rows) else float("nan")
print(f"stretches {len(rows)}; k=0 & w=0: mean {base:.2f} us (n={sum(1 for x in rows if x[1]==0 and x[2]==0)})")
print("mean 3-YIELD stretch (us) by k (rows) and waiting lanes w (columns 0, 1-4, 5-12, 13-20, 21+), n in brackets")
wb = lambda w: 0 if w == 0 else 1 if w <= 4 else 2 if w <= 12 else 3 if w <= 20 else 4
for k in (0, 1, 2, 3, 4, 6, 8, 12):
    cells = collections.defaultdict(list)
    for x in rows:
        if x[1] == k: cells[wb(x[2])].append(x[0])
    print(f"  k={k:2d}: " + "  ".join((f"{st.mean(cells[b]):6.2f}[{len(cells[b]):3d}]" if len(cells[b]) >= 4 else "      -     ") for b in range(5)))
sub = [x for x in rows if x[1] <= 8]
y = np.array([x[0] for x in sub]); X = np.array([[1, x[1], x[2], x[1] * x[2]] for x in sub], float)
c, *_ = np.linalg.lstsq(X, y, rcond=None)
print(f"k<=8 fit: stretch = {c[0]:.2f} + {c[1]:.2f} k + {c[2]:.3f} w + {c[3]:.4f} k w   (us; 3 YIELDs)")
X2 = np.array([[1, x[1], x[2]] for x in sub], float); c2, *_ = np.linalg.lstsq(X2, y, rcond=None)
print(f"          stretch = {c2[0]:.2f} + {c2[1]:.2f} k + {c2[2]:.3f} w")
print("distribution of w:", sorted(collections.Counter(wb(x[2]) for x in rows).items()))
