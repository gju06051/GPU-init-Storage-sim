"""GPU 2 SQ-stage runs: stretches of an owner's I/O path by the exact number k of other lanes of its warp that search
for a slot during the WHOLE stretch (stretches where k changes, or where another owner of the warp is in its I/O phase,
are dropped). 1 YIELD: slot_exit -> ticket_pre. 0 YIELD: ticket_post -> sqe_ready. 3 YIELD: sqe_ready -> pub_pre (own
doorbell, batch 1)."""
from pathlib import Path as _P
ROOT = str(_P(__file__).resolve().parents[4])
import gzip, csv, collections, statistics as st, sys

def overlap(a0, a1, b0, b1): return max(0.0, min(a1, b1) - max(a0, b0))
D = ROOT + "/docs/data/bam_array4x_slotlife_20261124/native/sqstage/owners.csv.gz"
R = [r for r in csv.DictReader(gzip.open(D, "rt")) if r["kept"] == "1" and r["stage"] == "measured"]
SEG = (("1Y slot->ticket_pre", "slot_exit", "ticket_pre", 1), ("0Y ticket_post->sqe_ready", "ticket_post", "sqe_ready", 0),
       ("3Y sqe_ready->own doorbell (batch 1)", "sqe_ready", "pub_pre", 3))
allow_io = len(sys.argv) > 1 and sys.argv[1] == "io"
vals = {s[0]: collections.defaultdict(list) for s in SEG}
for key in sorted({(r["ssds"], r["rep"]) for r in R}):
    rs = [r for r in R if (r["ssds"], r["rep"]) == key]
    byw = collections.defaultdict(list)
    for r in rs: byw[int(r["owner_tid"]) // 32].append(r)
    for r in rs:
        others = [o for o in byw[int(r["owner_tid"]) // 32] if o is not r]
        for name, a, b, ny in SEG:
            if r[a] == "" or r[b] == "": continue
            if ny == 3 and not (int(r["pub_tail_end"]) - int(r["pub_tail_begin"]) == 1 and r["publisher_tid"] == r["owner_tid"]): continue
            a0, a1 = int(r[a]), int(r[b])
            if a1 <= a0: continue
            io = sum(overlap(a0, a1, int(o["slot_exit"]), int(o["valid"])) for o in others)
            if io > 0 and not allow_io: continue
            full = sum(1 for o in others if int(o["slot_enter"]) <= a0 and int(o["slot_exit"]) >= a1)
            part = sum(1 for o in others if overlap(a0, a1, int(o["slot_enter"]), int(o["slot_exit"])) > 0)
            if full != part: continue
            vals[name][full].append((a1 - a0) / 1000)
for name, a, b, ny in SEG:
    print(f"--- {name}: k: n, mean | p10 p25 p50 p75 p90 | (mean - mean(k=0)) per YIELD")
    base = st.mean(vals[name][0]) if vals[name][0] else float("nan")
    for k in sorted(vals[name]):
        v = sorted(vals[name][k])
        if len(v) < 10: continue
        q = lambda p: v[min(len(v) - 1, int(p * len(v)))]
        per = (st.mean(v) - base) / ny if ny else float("nan")
        print(f"  k={k:2d}: n={len(v):4d} mean {st.mean(v):6.2f} | {q(.1):6.2f} {q(.25):6.2f} {q(.5):6.2f} {q(.75):6.2f} {q(.9):6.2f} | {per:6.2f}")
