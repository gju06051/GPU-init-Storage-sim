"""GPU 2 SQ-stage runs: does the wait at an owner's YIELDs depend on WHERE the searching lanes sit relative to the
owner's lane?  3-YIELD stretch (sqe_ready -> own doorbell, batch 1) and 1-YIELD stretch (slot -> ticket_pre), stretches
with a constant set of searching lanes and no other I/O-phase owner."""
from pathlib import Path as _P
ROOT = str(_P(__file__).resolve().parents[4])
import gzip, csv, collections, statistics as st
import numpy as np

def overlap(a0, a1, b0, b1): return max(0.0, min(a1, b1) - max(a0, b0))
D = ROOT + "/docs/data/bam_array4x_slotlife_20261124/native/sqstage/owners.csv.gz"
R = [r for r in csv.DictReader(gzip.open(D, "rt")) if r["kept"] == "1" and r["stage"] == "measured"]
SEG = (("3Y sqe_ready->own doorbell", "sqe_ready", "pub_pre", 3), ("1Y slot->ticket_pre", "slot_exit", "ticket_pre", 1))
data = {s[0]: [] for s in SEG}
for key in sorted({(r["ssds"], r["rep"]) for r in R}):
    rs = [r for r in R if (r["ssds"], r["rep"]) == key]
    byw = collections.defaultdict(list)
    for r in rs: byw[int(r["owner_tid"]) // 32].append(r)
    for r in rs:
        v = int(r["owner_tid"]) % 32
        others = [o for o in byw[int(r["owner_tid"]) // 32] if o is not r]
        for name, a, b, ny in SEG:
            if r[a] == "" or r[b] == "": continue
            if ny == 3 and not (int(r["pub_tail_end"]) - int(r["pub_tail_begin"]) == 1 and r["publisher_tid"] == r["owner_tid"]): continue
            a0, a1 = int(r[a]), int(r[b])
            if a1 <= a0: continue
            if sum(overlap(a0, a1, int(o["slot_exit"]), int(o["valid"])) for o in others) > 0: continue
            S = [int(o["owner_tid"]) % 32 for o in others if int(o["slot_enter"]) <= a0 and int(o["slot_exit"]) >= a1]
            part = sum(1 for o in others if overlap(a0, a1, int(o["slot_enter"]), int(o["slot_exit"])) > 0)
            if len(S) != part: continue
            above = sum(1 for s in S if s > v); below = len(S) - above
            # contiguous runs of searching lanes in cyclic lane order (other lanes ignored)
            occ = sorted(S)
            data[name].append(((a1 - a0) / 1000, len(S), above, below, v))
for name, a, b, ny in SEG:
    d = data[name]
    base = st.mean(x[0] for x in d if x[1] == 0)
    print(f"--- {name}: base (k=0) {base:.2f} us, n={len(d)}")
    for kmax in (8, 6):
        sub = [x for x in d if 1 <= x[1] <= kmax]
        y = np.array([(x[0] - base) / ny for x in sub]); X = np.array([[x[2], x[3]] for x in sub], float)
        coef, res, *_ = np.linalg.lstsq(X, y, rcond=None)
        X1 = np.array([[x[1]] for x in sub], float); c1, r1, *_ = np.linalg.lstsq(X1, y, rcond=None)
        print(f"  k<={kmax}: n={len(sub)}  wait per YIELD = {coef[0]:.2f} us x (searching lanes ABOVE the owner) + {coef[1]:.2f} us x (BELOW);  single slope {c1[0]:.2f}; rss {res[0]:.0f} vs {r1[0]:.0f}")
    # table: k = 4 only, by 'above'
    for k in (2, 4, 6):
        cell = collections.defaultdict(list)
        for x in d:
            if x[1] == k: cell[x[2]].append((x[0] - base) / ny)
        print(f"  k={k}: mean wait per YIELD by number of searching lanes above the owner: " + "  ".join(f"{a}:{st.mean(v):.2f}({len(v)})" for a, v in sorted(cell.items()) if len(v) >= 5))
    # by the owner's own lane index (thirds)
    for k in (2, 4):
        cell = collections.defaultdict(list)
        for x in d:
            if x[1] == k: cell[x[4] // 8].append((x[0] - base) / ny)
        print(f"  k={k}: by owner's lane index //8: " + "  ".join(f"{a}:{st.mean(v):.2f}({len(v)})" for a, v in sorted(cell.items()) if len(v) >= 5))
