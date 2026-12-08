"""Summarize yield_probe output: per configuration, the victim's pass time (cycles) and the spinners' progress."""
import gzip as _gz
def _open(p):
    p = str(p)
    return _gz.open(p, "rt") if p.endswith(".gz") else open(p, errors="replace")
import csv, sys, collections, statistics as st

path = sys.argv[1]
div = float(sys.argv[2]) if len(sys.argv) > 2 else 1.0     # 4 for GPGPU-Sim's %clock64
passes = collections.defaultdict(list)      # cfg -> [cycles] (all victims, passes >= 8)
first = collections.defaultdict(list)
lanes = collections.defaultdict(list)
order = []
for r in csv.DictReader(_open(path)):
    if r["cfg"] not in order: order.append(r["cfg"])
    if r["kind"] == "pass":
        (passes if int(r["a"]) >= 8 else first)[r["cfg"]].append(int(r["b"]) / div)
    else:
        lanes[r["cfg"]].append(r)
q = lambda v, p: sorted(v)[min(len(v) - 1, int(p * len(v)))]
print(f"{'cfg':10s} {'k':>2s} {'vic':>3s} {'pass mean':>9s} {'p10':>7s} {'p50':>7s} {'p90':>7s} {'max':>8s} | spin iters/lane  cyc/iter(lane)  window: spin iters per victim pass, cyc per spin iter/lane | sleepers cyc/poll")
for c in order:
    L = lanes[c]
    k = int(L[0]["k_spin"]); nv = int(L[0]["n_victims"])
    v = passes.get(c, [])
    spin = [r for r in L if r["role"] == "2"]; vic = [r for r in L if r["role"] == "1"]; slp = [r for r in L if r["role"] == "3"]
    s1 = s2 = s3 = s4 = ""
    if spin:
        its = [int(r["a"]) for r in spin]; cyc = [int(r["b"]) / div for r in spin]
        s1 = f"{st.mean(its):9.0f}"; s2 = f"{st.mean(c_ / max(1, i) for c_, i in zip(cyc, its)):8.0f}"
    if vic and spin:
        # counter advance during the victims' window, per rep (take the first victim lane of each rep)
        byrep = {}
        for r in vic: byrep.setdefault(r["rep"], r)
        dc = [int(r["d"]) - int(r["c"]) for r in byrep.values()]; dt = [(int(r["f"]) - int(r["e"])) / div for r in byrep.values()]
        s3 = f"{st.mean(dc) / 64:7.2f}"; s4 = f"{st.mean(t / max(1, d) * k for t, d in zip(dt, dc)):8.0f}"
    s5 = f"{st.mean(int(r['b']) / div / max(1, int(r['a'])) for r in slp):8.0f}" if slp else ""
    if v:
        print(f"{c:10s} {k:2d} {nv:3d} {st.mean(v):9.0f} {q(v,.1):7.0f} {q(v,.5):7.0f} {q(v,.9):7.0f} {max(v):8.0f} | {s1:>9s} {s2:>8s}   {s3:>7s} {s4:>8s} | {s5}")
    else:
        print(f"{c:10s} {k:2d} {nv:3d} {'-':>9s} {'':7s} {'':7s} {'':7s} {'':8s} | {s1:>9s} {s2:>8s}   {s3:>7s} {s4:>8s} | {s5}")
