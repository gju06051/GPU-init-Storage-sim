"""slot_probe TM*/TMW* configurations: the searchers' iteration start times against the victim's passes.
For each victim pass (start of pass m to start of pass m+1): which searching lanes started an iteration, and how the
iteration starts group in time (lanes starting within `tol` cycles of each other count as one group turn).
usage: trace_view.py <out.csv|stdout.log> <cfg> [clock divisor] [rep]"""
import gzip as _gz
def _open(p):
    p = str(p)
    return _gz.open(p, "rt") if p.endswith(".gz") else open(p, errors="replace")
import sys, collections, statistics as st
path, cfg = sys.argv[1], sys.argv[2]
div = float(sys.argv[3]) if len(sys.argv) > 3 else 1.0
rep = sys.argv[4] if len(sys.argv) > 4 else "0"
tol = 60
P, I = [], collections.defaultdict(list)
for l in _open(path):
    r = l.rstrip("\n").split(",")
    if len(r) < 14 or r[1] != cfg or r[2] != rep: continue
    if r[0] == "pass": P.append((int(r[11]), int(r[12]) / div, int(r[13]) / div))
    elif r[0] == "iter": I[int(r[9])].append(int(r[12]) / div)
P.sort()
if not P: sys.exit("no rows for " + cfg)
lanes = sorted(I)
ev = sorted((t, l) for l in lanes for t in I[l])
t0 = P[0][1]
print(f"{cfg} rep {rep}: {len(lanes)} searching lanes, {len(ev)} traced iterations; times in cycles from the victim's first pass")
turns_per_pass, lanes_per_turn, iters_per_lane_pass = [], [], []
for m in range(8, len(P) - 1):
    a, b = P[m][1], P[m + 1][1]
    e = [(t, l) for t, l in ev if a <= t < b]
    groups = []
    for t, l in e:
        if groups and t - groups[-1][-1][0] <= tol: groups[-1].append((t, l))
        else: groups.append([(t, l)])
    turns_per_pass.append(len(groups)); lanes_per_turn += [len(g) for g in groups]
    iters_per_lane_pass.append(len(e) / max(1, len(lanes)))
    if m < 14:
        desc = "  ".join(f"@{g[0][0] - a:.0f}:{len(g)} lanes" for g in groups)
        print(f"  pass {m:2d}: start {a - t0:8.0f}, YIELD+atomics {P[m][2]:6.0f}, period {b - a:6.0f} | searcher turns: {desc}")
if turns_per_pass:
    print(f"  passes 8..: searcher turns per victim pass mean {st.mean(turns_per_pass):.2f} (min {min(turns_per_pass)}, max {max(turns_per_pass)}); "
          f"lanes per turn mean {st.mean(lanes_per_turn) if lanes_per_turn else 0:.2f}; iterations per lane per pass {st.mean(iters_per_lane_pass):.2f}")
