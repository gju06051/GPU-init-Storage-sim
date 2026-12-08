"""Summarize slot_probe output. Per configuration: the victim's pass (cycles from before the loop-header YIELD to after
get_cid's two atomics), the pass period, the searchers' attempts per victim pass and lane, the waiters' poll period.
usage: analyze_slot.py <out.csv|stdout.log> [clock divisor: 4 for GPGPU-Sim]"""
import gzip as _gz
def _open(p):
    p = str(p)
    return _gz.open(p, "rt") if p.endswith(".gz") else open(p, errors="replace")
import sys, collections, statistics as st
path = sys.argv[1]; div = float(sys.argv[2]) if len(sys.argv) > 2 else 1.0
rows = [l.rstrip("\n").split(",") for l in _open(path) if l.startswith(("victim,", "lane,", "pass,"))]
order, vic, lanes, passes = [], collections.defaultdict(list), collections.defaultdict(list), collections.defaultdict(list)
meta = {}
for r in rows:
    kind, cfg = r[0], r[1]
    if cfg not in order: order.append(cfg); meta[cfg] = dict(variant=int(r[3]), mode=int(r[4]), k=int(r[5]), w=int(r[6]), warps=int(r[7]))
    (vic if kind == "victim" else lanes if kind == "lane" else passes)[cfg].append(r)
q = lambda v, p: sorted(v)[min(len(v) - 1, int(p * len(v)))]
base = None
print(f"{'cfg':10s} {'k':>2s} {'w':>2s} {'warps':>5s} | {'pass p50':>8s} {'mean':>7s} {'p10':>6s} {'p90':>6s} | {'period':>7s} | {'wait/YIELD':>10s} | {'att/pass/lane':>13s} {'cyc/att':>8s} | {'srch att':>8s} {'cyc/att(own)':>12s} | {'poll cyc':>8s}")
for c in order:
    m = meta[c]; k, w, warps = m["k"], m["w"], m["warps"]
    P = collections.defaultdict(list)      # (rep, warp) -> [(m, start, dur, tk)]
    for r in passes[c]: P[(r[2], r[8])].append((int(r[11]), int(r[12]) / div, int(r[13]) / div, int(r[14])))
    dur, per, att = [], [], []
    for key, v in P.items():
        v.sort()
        dur += [x[2] for x in v if x[0] >= 8]
        per += [(v[-1][1] - v[8][1]) / (len(v) - 9)]
        if k: att += [(v[-1][3] - v[7][3]) / (len(v) - 8) / (k * warps)]
    if not dur:   # only summary rows (should not happen: the first warps always have pass rows)
        continue
    # all victims' summary rows: median pass of every victim
    vm = [int(r[15]) / div for r in vic[c]]
    S = [r for r in lanes[c] if r[10] == "2"]; W = [r for r in lanes[c] if r[10] == "3"]
    s_att = st.mean(int(r[12]) for r in S) if S else float("nan")
    s_cyc = st.mean(int(r[14]) / div / max(1, int(r[12])) for r in S) if S else float("nan")
    w_cyc = st.mean(int(r[15]) / div / max(1, int(r[13])) for r in W) if W else float("nan")
    p50 = st.median(dur)
    if base is None: base = p50
    a = st.mean(att) if att else float("nan")
    cyc_att = st.mean(per) / a if att and a > 0 else float("nan")
    print(f"{c:10s} {k:2d} {w:2d} {warps:5d} | {p50:8.0f} {st.mean(dur):7.0f} {q(dur,.1):6.0f} {q(dur,.9):6.0f} | {st.mean(per):7.0f} | {p50 - base:10.0f} | {a:13.2f} {cyc_att:8.0f} | {s_att:8.0f} {s_cyc:12.0f} | {w_cyc:8.0f}" + (f"   victims {len(vm)}: median pass p10/p50/p90 {q(vm,.1):.0f}/{q(vm,.5):.0f}/{q(vm,.9):.0f}" if warps > 1 else ""))
