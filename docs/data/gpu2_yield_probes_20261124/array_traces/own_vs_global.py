"""GPU 2 SQ-stage runs: is an owner's YIELD-stretch time tied to the searching lanes of ITS OWN warp, or to the number
of searching lanes elsewhere (the sibling warp of its 64-thread block, the whole GPU)?  3-YIELD stretch (sqe_ready ->
own doorbell, batch 1) and 1-YIELD stretch (slot -> ticket_pre); stretches with no other I/O-phase owner in the warp."""
from pathlib import Path as _P
ROOT = str(_P(__file__).resolve().parents[4])
import gzip, csv, collections, statistics as st, bisect
import numpy as np
def overlap(a0, a1, b0, b1): return max(0.0, min(a1, b1) - max(a0, b0))
D = ROOT + "/docs/data/bam_array4x_slotlife_20261124/native/sqstage/owners.csv.gz"
R = [r for r in csv.DictReader(gzip.open(D, "rt")) if r["kept"] == "1" and r["stage"] == "measured"]
SEG = (("3Y", "sqe_ready", "pub_pre", 3), ("1Y", "slot_exit", "ticket_pre", 1))
rows = {s[0]: [] for s in SEG}
for key in sorted({(r["ssds"], r["rep"]) for r in R}):
    rs = [r for r in R if (r["ssds"], r["rep"]) == key]
    byw = collections.defaultdict(list)
    for r in rs: byw[int(r["owner_tid"]) // 32].append(r)
    ent = sorted(int(r["slot_enter"]) for r in rs); ext = sorted(int(r["slot_exit"]) for r in rs)
    def nsearch(t): return bisect.bisect_right(ent, t) - bisect.bisect_right(ext, t)     # lanes searching on the whole GPU at t
    t_first = ent[0]
    for r in rs:
        warp = int(r["owner_tid"]) // 32
        others = [o for o in byw[warp] if o is not r]
        sib = byw[warp ^ 1]
        for name, a, b, ny in SEG:
            if r[a] == "" or r[b] == "": continue
            if ny == 3 and not (int(r["pub_tail_end"]) - int(r["pub_tail_begin"]) == 1 and r["publisher_tid"] == r["owner_tid"]): continue
            a0, a1 = int(r[a]), int(r[b])
            if a1 <= a0: continue
            if sum(overlap(a0, a1, int(o["slot_exit"]), int(o["valid"])) for o in others) > 0: continue
            k = sum(overlap(a0, a1, int(o["slot_enter"]), int(o["slot_exit"])) for o in others) / (a1 - a0)
            ks = sum(overlap(a0, a1, int(o["slot_enter"]), int(o["slot_exit"])) for o in sib) / (a1 - a0)
            n = nsearch((a0 + a1) // 2)
            rows[name].append(((a1 - a0) / 1000, k, ks, n - k - ks, (a0 - t_first) / 1e6, key[0]))
for name, a, b, ny in SEG:
    d = rows[name]
    y = np.array([x[0] for x in d]); K = np.array([x[1] for x in d]); KS = np.array([x[2] for x in d]); N = np.array([x[3] for x in d]); T = np.array([x[4] for x in d])
    print(f"--- {name}: n={len(d)}; corr(own k, sibling-warp k) {np.corrcoef(K, KS)[0,1]:.2f}, corr(own k, searching lanes elsewhere) {np.corrcoef(K, N)[0,1]:.2f}, corr(own k, time) {np.corrcoef(K, T)[0,1]:.2f}")
    sel = K <= 8
    for label, cols in (("own k only", [K]), ("own k + sibling warp", [K, KS]), ("own k + sibling + rest of the GPU", [K, KS, N]), ("rest of the GPU only", [N]), ("own k + time (ms)", [K, T])):
        X = np.column_stack([np.ones(sel.sum())] + [c[sel] for c in cols]); c, res, *_ = np.linalg.lstsq(X, y[sel], rcond=None)
        r2 = 1 - res[0] / ((y[sel] - y[sel].mean()) ** 2).sum()
        print(f"   {label:36s}: " + " ".join(f"{v:8.4f}" for v in c) + f"   R2 {r2:.3f}")
    # table: own k (rows) x searching lanes elsewhere on the GPU (columns)
    nb = lambda n: 0 if n < 100 else 1 if n < 300 else 2 if n < 500 else 3 if n < 700 else 4
    print("   mean stretch (us) by own k (rows) and searching lanes elsewhere on the GPU (<100, 100-299, 300-499, 500-699, 700+) [n]")
    for k in (0, 1, 2, 3, 4, 6, 8):
        cells = collections.defaultdict(list)
        for x in d:
            if abs(x[1] - k) < 0.01: cells[nb(x[3])].append(x[0])
        print(f"     k={k}: " + "  ".join((f"{st.mean(cells[b]):6.2f}[{len(cells[b]):3d}]" if len(cells[b]) >= 4 else "      -     ") for b in range(5)))
