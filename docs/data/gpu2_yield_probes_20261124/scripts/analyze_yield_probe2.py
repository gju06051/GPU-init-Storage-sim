"""Summarize yield_probe2 output: victim pass (cycles), spinner iterations per victim pass for loop A and loop B."""
import gzip as _gz
def _open(p):
    p = str(p)
    return _gz.open(p, "rt") if p.endswith(".gz") else open(p, errors="replace")
import csv, sys, collections, statistics as st
path = sys.argv[1]; div = float(sys.argv[2]) if len(sys.argv) > 2 else 1.0
P, L, order = collections.defaultdict(list), collections.defaultdict(list), []
for r in csv.DictReader(_open(path)):
    if r["cfg"] not in order: order.append(r["cfg"])
    (P if r["kind"] == "pass" else L)[r["cfg"]].append(r)
q = lambda v, p: sorted(v)[min(len(v) - 1, int(p * len(v)))]
print(f"{'cfg':10s} order kA kB    gap    alu | pass p50   mean    p10    p90 | period/pass | A iters per pass/lane  B iters per pass/lane | A cyc/iter")
for c in order:
    v = [int(r["b"]) / div for r in P[c] if int(r["a"]) >= 8]
    vic = [r for r in L[c] if r["role"] == "1"]
    ka, kb, gap, alu = int(L[c][0]["k_a"]), int(L[c][0]["k_b"]), int(L[c][0]["gap"]), int(L[c][0]["alu"])
    ia = st.mean((int(r["d"]) - int(r["c"])) / 64 / max(1, ka) for r in vic) if ka else float("nan")
    ib = st.mean((int(r["f"]) - int(r["e"])) / 64 / max(1, kb) for r in vic) if kb else float("nan")
    per = st.mean((int(r["h"]) - int(r["g"])) / div / 64 for r in vic)
    sa = [r for r in L[c] if r["role"] == "2"]
    ca = st.mean(int(r["b"]) / div / max(1, int(r["a"])) for r in sa) if sa else float("nan")
    print(f"{c:10s} {L[c][0]['order']:>5s} {ka:2d} {kb:2d} {gap:6d} {alu:6d} | {st.median(v):8.0f} {st.mean(v):6.0f} {q(v,.1):6.0f} {q(v,.9):6.0f} | {per:11.0f} | {ia:21.2f} {ib:22.2f} | {ca:10.0f}")
