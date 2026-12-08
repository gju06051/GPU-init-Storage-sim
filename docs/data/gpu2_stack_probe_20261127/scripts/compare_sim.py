"""This folder's simulator tables (Markdown), from ../sim/*.csv, ../gpu2/out*.csv and ../a100_october/cache_hit_pass.csv.
usage: compare_sim.py

Probe: SM cycles of one loop iteration of the whole launch, minus the 'none' kernel of the same shape.
  A100: in-kernel timer, (median T(512 iterations) - median T(128)) / 384 x 1.41 cycles a ns, repetitions 1 and up.
  Simulator: (cycles at the larger iteration count - at the smaller) / their difference, from launches that are not
  their process's first (the first carries a cold start of about 2,000 cycles); of several, the last repetition.
BaM cache: the second launch (every page a hit); 1 us = 1,410 cycles. The A100's time is its cudaEvent time, which
  holds 5.1-8.2 us outside the kernel that the simulator's cycles do not, so the simulator is set against the range net
  of them."""
import csv, collections, statistics as st, sys
from pathlib import Path
D = Path(__file__).resolve().parent.parent
CYC, FLOOR = 1.41, (5.1, 8.2)
base = lambda c: "none_acq" if c.endswith("_acq") else ("none_l8" if c.endswith("_l8") else "none")
warps = lambda n: round(n / 32 / 108)


def gpu():
    T = collections.defaultdict(list)
    for f in ("out.csv", "out_442k.csv", "out_1m.csv"):
        for r in csv.DictReader(open(D / "gpu2" / f)):
            if int(r["rep"]): T[(r["config"], int(r["threads"]), int(r["iters"]))].append(float(r["timer_us"]))
    return {(c, n): (st.median(T[(c, n, 512)]) - st.median(T[(c, n, 128)])) / 384 * 1000 * CYC
            for (c, n, i) in T if i == 128 and (c, n, 512) in T}


def sim(model):
    seen = collections.defaultdict(list)
    for r in csv.DictReader(open(D / "sim/probe_cycles.csv")):
        if r["model"] == model and int(r["launch"]) > 0:
            seen[(r["config"], int(r["threads"]), int(r["iters"]))].append((int(r["rep"]), int(r["kernel_cycles"]), r["run"]))
    by = collections.defaultdict(dict)
    for (c, n, it), found in seen.items():
        by[(c, n)][it] = max(found)[1]
        lo, hi = min(x[1] for x in found), max(x[1] for x in found)
        if hi > 1.005 * lo: print(f"note: {model} {c} {n} x{it}: warm launches differ, {sorted(found)}", file=sys.stderr)
    return {k: (d[max(d)] - d[min(d)]) / (max(d) - min(d)) for k, d in by.items() if len(d) >= 2}


def net(P, c, n):
    return P[(c, n)] - P[(base(c), n)] if (c, n) in P and (base(c), n) in P else None


G, B, A = gpu(), sim("before"), sim("after")
cell = lambda s, g: f"{s:,.0f} ({s / g:.2f})" if s is not None and g else "–"
print("### probe, SM이 가득 찬 조건: launch 전체의 루프 한 바퀴 사이클, 괄호는 A100 대비 비율\n")
sizes = [n for n in (110592, 221184) if net(A, "stl", n) is not None]
print("| 종류 | " + " | ".join(f"A100, SM당 {warps(n)}워프 | 변경 전 | 변경 후" for n in sizes) + " |")
print("| --- |" + " ---: | ---: | ---: |" * len(sizes))
for c in ("stl", "mix"):
    print(f"| `{c}` | " + " | ".join(f"{net(G, c, n):,.0f} | {cell(net(B, c, n), net(G, c, n))} | {cell(net(A, c, n), net(G, c, n))}" for n in sizes) + " |")
print("\n빼기 전의 빈 루프(`none`) 한 바퀴: " + "; ".join(
    f"SM당 {warps(n)}워프에서 A100 {G[('none', n)]:.0f}, 변경 전 {B.get(('none', n), float('nan')):.0f}, 변경 후 {A.get(('none', n), float('nan')):.0f}사이클" for n in sizes))

n = 6912
kinds = [c for c in dict.fromkeys(c for c, m in G if m == n) if not c.startswith("none") and net(A, c, n) is not None]
if kinds:
    print(f"\n### probe, SM당 {warps(n)}워프: 루프 한 바퀴 사이클, 괄호는 A100 대비 비율\n")
    print("| 종류 | A100 | 변경 전 | 변경 후 |\n| --- | ---: | ---: | ---: |")
    for c in kinds: print(f"| `{c}` | {net(G, c, n):,.0f} | {cell(net(B, c, n), net(G, c, n))} | {cell(net(A, c, n), net(G, c, n))} |")

rows = list(csv.DictReader(open(D / "sim/cache_hit_pass.csv")))
a100, pages = collections.defaultdict(list), {}
for r in csv.DictReader(open(D / "a100_october/cache_hit_pass.csv")):
    a100[int(r["threads"])].append(float(r["hit_pass_us"])); pages[int(r["threads"])] = r["cache_pages"]
S = sorted(a100)


def pick(model):
    """The simulator's hit pass for each size, run with the A100's command (its -p); several runs of a cell must agree."""
    out = {}
    for t in S:
        found = {int(r["hit_pass_cycles"]) for r in rows if r["model"] == model and int(r["threads"]) == t and r["cache_pages"] == pages[t]}
        if len(found) > 1: print(f"note: {model} {t}: runs differ {sorted(found)}", file=sys.stderr)
        if found: out[t] = max(found)
    return out


before, after = pick("before"), pick("after")
print("\n### BaM cache, 전부-hit 구간 (us)\n")
print("| 스레드 | " + " | ".join(f"{t:,d}" for t in S) + " |\n| --- |" + " ---: |" * len(S))
print("| SM당 워프 | " + " | ".join(str(warps(t)) for t in S) + " |")
print("| A100 (cudaEvent) | " + " | ".join(f"{st.median(a100[t]):.1f}" for t in S) + " |")
print("| A100, 커널 밖 5.1~8.2 us 제외 | " + " | ".join(f"{st.median(a100[t]) - FLOOR[1]:.0f}~{st.median(a100[t]) - FLOOR[0]:.0f}" for t in S) + " |")
for label, cyc in (("변경 전", before), ("변경 후", after)):
    print(f"| {label} | " + " | ".join(f"{cyc[t] / 1410:.1f}" if t in cyc else "–" for t in S) + " |")
    def against(t):
        lo, hi = (f"{100 * (cyc[t] / 1410 / (st.median(a100[t]) - f) - 1):+.0f}" for f in FLOOR)
        return (lo if lo == hi else f"{lo}~{hi}") + " %"
    print(f"| {label}, A100 대비 | " + " | ".join(against(t) if t in cyc else "–" for t in S) + " |")
print()
for t in S:
    if t in after: print(f"{t:,d} threads: A100 runs {', '.join(f'{x:.1f}' for x in sorted(a100[t]))} us (-p {pages[t]})")
for r in rows:
    if r["cache_pages"] != pages.get(int(r["threads"])):
        print(f"{r['model']}, {int(r['threads']):,d} threads with -p {r['cache_pages']} ({r['run']}): hit pass {int(r['hit_pass_cycles']) / 1410:.1f} us")
for r in rows:
    w = int(r["threads"]) // 32
    if r["model"] == "after" and (int(r["threads"]), r["cache_pages"]) in ((1048576, pages[1048576]), (221184, pages[221184])):
        print(f"{r['run']}: per warp {int(r['hit_pass_cycles']) * 108 / w:,.0f} SM cycles; stack load sectors {int(r['hit_local_read_sectors']) / w:,.1f} "
              f"({100 * int(r['hit_local_read_hits']) / int(r['hit_local_read_sectors']):.1f} % hits), stack store sectors "
              f"{int(r['hit_local_write_sectors']) / w:,.1f}, global load sectors {int(r['hit_global_read_sectors']) / w:,.1f}")
same = collections.defaultdict(list)
for r in rows: same[(r["model"], r["threads"], r["cache_pages"])].append((r["run"], r["cold_pass_cycles"], r["hit_pass_cycles"]))
for (model, t, p), found in same.items():
    if len(found) > 1: print(f"{model}, {int(t):,d} threads, -p {p}: " + "; ".join(f"{run} {cold} + {hit} cycles" for run, cold, hit in found))

art = list(csv.DictReader(open(D / "sim/artifact_runs.csv")))
us = lambda r: " / ".join(f"{int(c) / 1410:,.1f}" for c in r["kernel_cycles"].split(";"))
print("\n### BaM artifact 명령, SSD가 병목인 실행 (커널 시간 us, 두 커널이면 첫 번째 / 두 번째)\n")
print("| 실행 | 변경 전 | 변경 후 | 변화 |\n| --- | ---: | ---: | ---: |")
for key in dict.fromkeys((r["case"], r["variant"]) for r in art):
    group = {r["model"]: r for r in art if (r["case"], r["variant"]) == key}
    b = group.get("before")
    for model, r in group.items():
        if model == "before" or b is None: continue
        tb, ta = sum(map(int, b["kernel_cycles"].split(";"))), sum(map(int, r["kernel_cycles"].split(";")))
        label = f"`{key[0]}` {key[1]}" + ("" if model == "after" else f", {model}")
        print(f"| {label} | {us(b)} | {us(r)} | {100 * (ta / tb - 1):+.1f} % |")
