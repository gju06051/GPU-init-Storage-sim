"""A100 GPU 2, local_probe (../gpu2/out*.csv): the cost of one loop iteration of each kind by warps an SM.
Per configuration and size: median over repetitions 1.. of the in-kernel time (%globaltimer, 1.024 us steps; --event for
the cudaEvent time); one iteration of the whole launch = (T(512) - T(128)) / 384, which drops the launch and the frame
set-up.  Table B subtracts the 'none' kernel of the same shape and converts to SM cycles (1.41 a ns); table C divides by
the warps resident on an SM: the SM time one warp's iteration costs when the SM is full of them."""
import csv, collections, statistics as st, sys
from pathlib import Path
D = Path(__file__).resolve().parent.parent / "gpu2"
CYC = 1.41
rows = []
for f in ["out.csv", "out_442k.csv", "out_1m.csv"]:
    rows += list(csv.DictReader(open(D / f)))
T = collections.defaultdict(list); E = collections.defaultdict(list)
for r in rows:
    if int(r["rep"]) == 0: continue
    k = (r["config"], int(r["threads"]), int(r["iters"]))
    T[k].append(float(r["timer_us"])); E[k].append(float(r["event_us"]))
configs = list(dict.fromkeys(r["config"] for r in rows)); sizes = sorted({int(r["threads"]) for r in rows})
which = E if "--event" in sys.argv else T
def per_iter(c, n):
    a, b = which.get((c, n, 128)), which.get((c, n, 512))
    return (st.median(b) - st.median(a)) / 384 if a and b else None
hdr = f"{'config':10s}" + "".join(f"{n:>9d}" for n in sizes) + "\n" + f"{'warps/SM':10s}" + "".join(f"{round(n / 32 / 108):>9d}" for n in sizes)
print("A. one loop iteration of the whole launch, ns (" + ("event" if which is E else "in-kernel timer") + ")"); print(hdr)
P = {}
for c in configs:
    line = f"{c:10s}"
    for n in sizes:
        p = per_iter(c, n); P[(c, n)] = p
        line += f"{p * 1000:9.1f}" if p is not None else f"{'':9s}"
    print(line)
base = lambda c: "none_acq" if c.endswith("_acq") else ("none_l8" if c.endswith("_l8") else "none")
print("\nB. the same minus the 'none' kernel of the same shape, SM cycles an iteration"); print(hdr)
Q = {}
for c in configs:
    if c.startswith("none"): continue
    line = f"{c:10s}"
    for n in sizes:
        p, b = P.get((c, n)), P.get((base(c), n))
        if p is not None and b is not None: Q[(c, n)] = (p - b) * 1000 * CYC; line += f"{Q[(c, n)]:9.0f}"
        else: line += f"{'':9s}"
    print(line)
print("\nC. B divided by the warps on an SM: SM cycles one warp's iteration costs"); print(hdr)
for c in configs:
    if c.startswith("none"): continue
    print(f"{c:10s}" + "".join(f"{Q[(c, n)] / (n / 32 / 108):9.1f}" if (c, n) in Q else f"{'':9s}" for n in sizes))
