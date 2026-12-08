"""GPU 2 SQ-stage runs: the 3-YIELD stretch of an owner (sqe_ready -> own doorbell, batch 1) against the state of the other
lanes of its warp: k still searching, d owners already done (page VALID before the stretch), w waiters still waiting,
r non-owner lanes whose page is already VALID (finished). Stretches with no other owner in its I/O phase."""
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
    valid = {int(r["page"]): int(r["valid"]) for r in rs}; owner = {int(r["page"]): int(r["owner_tid"]) for r in rs}
    byw = collections.defaultdict(list)
    for r in rs: byw[int(r["owner_tid"]) // 32].append(r)
    for r in rs:
        if not (int(r["pub_tail_end"]) - int(r["pub_tail_begin"]) == 1 and r["publisher_tid"] == r["owner_tid"]): continue
        a0, a1 = int(r["sqe_ready"]), int(r["pub_pre"])
        if a1 <= a0: continue
        warp = int(r["owner_tid"]) // 32
        others = [o for o in byw[warp] if o is not r]
        if sum(overlap(a0, a1, int(o["slot_exit"]), int(o["valid"])) for o in others) > 0: continue
        k = sum(1 for o in others if int(o["slot_enter"]) <= a0 and int(o["slot_exit"]) >= a1)
        part = sum(1 for o in others if overlap(a0, a1, int(o["slot_enter"]), int(o["slot_exit"])) > 0)
        if k != part: continue
        d = sum(1 for o in others if int(o["valid"]) <= a0)
        w = rdone = 0; bad = False
        for l in range(32):
            tid = warp * 32 + l; p = page_of[tid]
            if owner.get(p) == tid: continue
            if valid[p] >= a1: w += 1
            elif valid[p] <= a0: rdone += 1
            else: bad = True
        if bad: continue
        rows.append(((a1 - a0) / 1000, k, d, w, rdone, int(r["owner_tid"]) % 32))
y = np.array([x[0] for x in rows]); K = np.array([x[1] for x in rows], float); Dn = np.array([x[2] for x in rows], float); W = np.array([x[3] for x in rows], float); Rd = np.array([x[4] for x in rows], float)
sel = K <= 8
print(f"stretches {len(rows)} (k <= 8: {sel.sum()}); corr(k, done owners) {np.corrcoef(K[sel], Dn[sel])[0,1]:.2f}, corr(k, waiters) {np.corrcoef(K[sel], W[sel])[0,1]:.2f}, corr(k, finished non-owners) {np.corrcoef(K[sel], Rd[sel])[0,1]:.2f}")
def fit(label, cols):
    X = np.column_stack([np.ones(sel.sum())] + [c[sel] for c in cols]); c, res, *_ = np.linalg.lstsq(X, y[sel], rcond=None)
    print(f"  {label:44s}: " + " ".join(f"{v:7.3f}" for v in c) + f"   R2 {1 - res[0] / ((y[sel] - y[sel].mean()) ** 2).sum():.3f}")
fit("k", [K]); fit("done owners d", [Dn]); fit("k + d", [K, Dn]); fit("k + d + waiters w + finished non-owners", [K, Dn, W, Rd]); fit("owners in the warp (k + d + 1)", [K + Dn + 1])
fit("k, w, k*w", [K, W, K * W])
print("mean stretch (us) by k (rows) and done owners d (columns 0, 1-2, 3-5, 6-10, 11+) [n]")
db = lambda d: 0 if d == 0 else 1 if d <= 2 else 2 if d <= 5 else 3 if d <= 10 else 4
for k in (0, 1, 2, 3, 4, 6, 8):
    cells = collections.defaultdict(list)
    for x in rows:
        if x[1] == k: cells[db(x[2])].append(x[0])
    print(f"   k={k}: " + "  ".join((f"{st.mean(cells[b]):6.2f}[{len(cells[b]):3d}]" if len(cells[b]) >= 4 else "      -     ") for b in range(5)))
