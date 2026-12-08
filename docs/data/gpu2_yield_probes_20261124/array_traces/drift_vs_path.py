"""GPU 2 diagnostic runs (4x array): lanes of one warp that leave find_slot at the same instant entered it together.
If the warp's searching lanes were one group they would have the same number of attempts. Do the differences follow the
lanes' path history (attempts that saw the slot LOCKED = short path; the others took the lock = long path)?"""
from pathlib import Path as _P
ROOT = str(_P(__file__).resolve().parents[4])
import csv, collections, statistics as st
import numpy as np
HW = ROOT + "/AccelSim2-GIDS/gids/results/bam_array4x_slotlife_20261124/hw/runs/4"
pairs = []; groups = collections.Counter(); eq = [0, 0]
allrows = []
for ssds in ("1", "4"):
    for rep in ("02", "03", "04", "05", "07", "09"):
        run = f"{HW}/{ssds}/{rep}"
        try:
            T = {int(r["tid"]): r for r in csv.DictReader(open(f"{run}/slot_times.csv")) if float(r["slot_exit"]) > 0}
            A = {int(r["tid"]): r for r in csv.DictReader(open(f"{run}/slot_reasons.csv"))}
        except FileNotFoundError: continue
        byw = collections.defaultdict(list)
        for tid in T:
            if tid in A: byw[tid // 32].append(tid)
        for w, L in byw.items():
            ent = {int(T[t]["slot_enter"]) for t in L}
            # same-instant leavers
            byexit = collections.defaultdict(list)
            for t in L: byexit[int(T[t]["slot_exit"]) // 200].append(t)
            for e, g in byexit.items():
                if len(g) < 2: continue
                groups[len(g)] += 1
                att = [int(A[t]["attempts"]) for t in g]; lk = [int(A[t]["locked"]) for t in g]
                eq[len(set(att)) == 1] += 1
                for i in range(len(g)):
                    for j in range(i + 1, len(g)):
                        pairs.append((att[i] - att[j], (att[i] - lk[i]) - (att[j] - lk[j]), lk[i] - lk[j], max(att[i], att[j])))
            # every lane: attempts vs long-path attempts, relative to the warp's lanes with a similar search time
            for t in L:
                a = int(A[t]["attempts"]); dur = (int(T[t]["slot_exit"]) - int(T[t]["slot_enter"])) / 1000
                if a >= 50: allrows.append((dur, a, a - int(A[t]["locked"])))
print(f"groups of lanes leaving at the same instant: {sum(groups.values())}; all lanes of a group with equal attempts: {eq[1]} ({100*eq[1]/sum(eq):.0f} %)")
d = np.array(pairs, float)
print(f"pairs: {len(d)}; attempts differ in {100*(d[:,0]!=0).mean():.0f} %; |difference| mean {np.abs(d[:,0]).mean():.2f}, p90 {np.percentile(np.abs(d[:,0]),90):.0f}, max {np.abs(d[:,0]).max():.0f}")
nz = d[d[:, 0] != 0]
print(f"   corr(difference in attempts, difference in long-path attempts) = {np.corrcoef(d[:,0], d[:,1])[0,1]:.2f}; with short-path (LOCKED) attempts {np.corrcoef(d[:,0], d[:,2])[0,1]:.2f}")
X = np.column_stack([d[:, 1], d[:, 2]]); c, *_ = np.linalg.lstsq(X, d[:, 0], rcond=None)
print(f"   (identity: attempts = long + short, so the split itself says nothing; instead:) relative difference |d|/attempts: mean {100*(np.abs(d[:,0])/d[:,3]).mean():.2f} %")
r = np.array(allrows, float)
# time per lane = a_short * T_L + a_long * T_U  -> least squares over all lanes
X = np.column_stack([r[:, 1] - r[:, 2], r[:, 2]]); c, *_ = np.linalg.lstsq(X, r[:, 0], rcond=None)
print(f"every lane: search time = {c[0]:.2f} us x (attempts that saw LOCKED) + {c[1]:.2f} us x (attempts that took the lock)   [n={len(r)}]")
