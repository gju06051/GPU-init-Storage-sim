#!/usr/bin/env python3
"""Can a short detailed simulation predict a full one? Offline checks on finished runs
(docs/sampled_simulation_20261121.md). Nothing is simulated.

    python3 analyze_sampling_feasibility.py [--label bottleneck_20261119] [--jobs 4] [--skip-intra]

From the label's runs (stdout.log, perf_counter.csv.gz, gpgpu_inst_stats.txt) and the A100's scaled tiers:
  iterations  kernel level: one detailed instance per kernel name (its IPC applied to the others'
              instruction counts, as PKA / Sieve do), and a two-term model cycles = insn / IPC + reads * t
              fitted on the instances with the fewest and most storage reads, per (name, pass)
  passes      A100 (gpu_emulator/docs/data/scaled_tiers_20261026/runs.csv, bam x1): pass 1 / pass 0
  intra       inside each kernel of >= 200k cycles (500-cycle samples): when half / 90 % / 99 % of the
              instructions are done, the share of cycles and wall time after 90 % of the CTAs finish, and the
              error of predicting the kernel's cycles from a prefix of x % of its time:
                P1  prefix-average IPC, the kernel's instruction count known
                P2  the rate over the prefix's second half for the remaining instructions
                P3  CTAs: x * N / C(x)
  insn        dynamic instructions by BaM software step (analyze_bottleneck_breakdown.category()); the
              steps that wait in loops run as many iterations as timing makes them
Writes <label>/sampling/{iterations,passes,intra,insn}.json and TABLES.md.
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import statistics
import sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import analyze_bottleneck_breakdown as abd  # noqa: E402

RESULTS = HERE.parent / "results"
ROOT = HERE.parent.parent.parent
A100_RUNS = ROOT / "gpu_emulator/docs/data/scaled_tiers_20261026/runs.csv"
WAIT_STEPS = ("queue: completion", "queue: second-read barrier", "cache: acquire page", "queue: submit")
XS = (0.01, 0.02, 0.05, 0.1, 0.2, 0.3)


def runs_of(label):
    for cfg in ("4k", "512"):
        d = RESULTS / label / cfg
        if d.is_dir():
            for run in sorted(d.iterdir()):
                if (run / "stdout.log").exists():
                    yield cfg, run


def kernels(run: Path):
    """Per kernel in order: name, uid, cycles, instructions, storage reads (summed over the SSDs), pass."""
    text = (run / "stdout.log").read_text(errors="replace")
    ks = abd.parse_kernels(text)
    insn = {}
    for b in re.split(r"(?m)^kernel_name = ", text)[1:]:
        uid = re.search(r"kernel_launch_uid = (\d+)", b)
        ins = re.search(r"(?m)^gpu_sim_insn = (\d+)", b)
        if uid and ins:
            insn[int(uid.group(1))] = int(ins.group(1))
    io = abd.io_deltas(ks)
    kind = "framework" if "__" in run.name else "bam"
    out = []
    for k, d, p in zip(ks, io, abd.passes_of(ks, kind)):
        if k["uid"] in insn:
            out.append({"name": k["name"], "uid": k["uid"], "cycles": k["cycles"], "insn": insn[k["uid"]],
                        "reads": d.get("reads", 0), "pass": p})
    return out


def ipc_transfer(ks, key):
    """The first instance of each group is simulated; the others take insn / its IPC."""
    groups = defaultdict(list)
    for k in ks:
        groups[key(k)].append(k)
    pred = det = 0.0
    for g in groups.values():
        rep = min(g, key=lambda k: k["uid"])
        ipc = rep["insn"] / rep["cycles"] if rep["cycles"] else 0
        for k in g:
            if k is rep:
                pred += k["cycles"]
                det += k["cycles"]
            else:
                pred += k["insn"] / ipc if ipc else k["cycles"]
    return pred, det


def two_term(ks):
    """Per (name, pass): cycles = a * insn + b * reads through the instances with the fewest and most reads."""
    groups = defaultdict(list)
    for k in ks:
        groups[(k["name"], k["pass"])].append(k)
    pred = det = 0.0
    for g in groups.values():
        s = sorted(g, key=lambda k: (k["reads"], k["insn"]))
        if len(s) <= 2:
            c = sum(k["cycles"] for k in s)
            pred += c
            det += c
            continue
        reps = [s[0], s[-1]]
        A = np.array([[r["insn"], r["reads"]] for r in reps], float)
        y = np.array([r["cycles"] for r in reps], float)
        try:
            x = np.linalg.solve(A, y)
            if (x < 0).any():
                raise np.linalg.LinAlgError
        except np.linalg.LinAlgError:  # one term: the representatives' IPC
            x = np.array([y.sum() / A[:, 0].sum(), 0.0])
        det += y.sum()
        pred += y.sum() + sum(x[0] * k["insn"] + x[1] * k["reads"] for k in s[1:-1])
    return pred, det


def iterations(label):
    rows = []
    for cfg, run in runs_of(label):
        ks = kernels(run)
        if not ks:
            continue
        tot = sum(k["cycles"] for k in ks)
        rec = run / "record.json"
        status = json.loads(rec.read_text()).get("status") if rec.exists() else "partial (no record)"
        r = {"config": cfg, "run": run.name, "status": status, "kernels": len(ks), "cycles": tot,
             "names": len({k["name"] for k in ks})}
        for tag, (p, d) in (("by_name", ipc_transfer(ks, lambda k: k["name"])),
                            ("by_name_pass", ipc_transfer(ks, lambda k: (k["name"], k["pass"]))),
                            ("two_term", two_term(ks))):
            r[tag] = {"error": p / tot - 1, "detailed": d / tot}
        rows.append(r)
    return rows


def passes():
    """A100: pass 1 / pass 0 per variant and tier (bam mode, cache x1)."""
    out = defaultdict(dict)
    if not A100_RUNS.exists():
        return {}
    for r in csv.DictReader(open(A100_RUNS)):
        if r["mode"] != "bam" or r["factor"] != "1":
            continue
        p = [float(x) for x in r["pass_ms"].split(";") if x]
        if len(p) >= 2 and p[0] > 0:
            out[f"{r['case']}/{r['variant']}"].setdefault(r["tier"], {"pass0_ms": p[0], "ratio": p[1] / p[0]})
    return dict(out)


def _intra_run(args):
    import pandas as pd
    cfg, run = args
    f = Path(run) / "perf_counter.csv.gz"
    if not f.exists():
        return []
    df = pd.read_csv(f, usecols=["gpu_sim_cycle", "gpu_sim_insn", "gpu_completed_cta", "wall_clock_ms"])
    cyc = df.gpu_sim_cycle.values
    starts = [0] + list(np.where(np.diff(cyc) < 0)[0] + 1) + [len(df)]
    out = []
    for kidx, (a, b) in enumerate(zip(starts, starts[1:])):
        seg = df.iloc[a:b]
        t = seg.gpu_sim_cycle.values.astype(float)
        I = seg.gpu_sim_insn.values.astype(float)
        C = seg.gpu_completed_cta.values.astype(float)
        w = seg.wall_clock_ms.values.astype(float) / 1000.0
        if len(t) < 3 or t[-1] < 200000 or I[-1] <= 0:
            continue
        T, IT, N = t[-1], I[-1], C[-1]
        r = {"config": cfg, "run": Path(run).name, "kernel": kidx, "cycles": T, "insn": IT, "ctas_done": N,
             "wall_s": w[-1] - w[0]}
        for p in (0.5, 0.9, 0.99):
            r[f"t_insn{int(p * 100)}"] = float(np.interp(p * IT, I, t) / T)
        i90 = int(np.argmax(C >= 0.9 * N)) if N >= 10 else len(t) - 1
        r["tail_cycles"] = float((T - t[i90]) / T)
        r["tail_wall"] = float((w[-1] - w[i90]) / (w[-1] - w[0])) if w[-1] > w[0] else None
        for x in XS:
            tx = x * T
            Ix, Ih, Cx = np.interp(tx, t, I), np.interp(tx / 2, t, I), np.interp(tx, t, C)
            rate = (Ix - Ih) / (tx / 2)
            r[f"P1_{x}"] = float((tx * IT / Ix) / T - 1) if Ix > 0 else None
            r[f"P2_{x}"] = float((tx + (IT - Ix) / rate) / T - 1) if rate > 0 else None
            r[f"P3_{x}"] = float((tx * N / Cx) / T - 1) if Cx >= 1 else None
        out.append(r)
    return out


def kernel_class(r):
    if r["t_insn50"] < 0.3:
        return "front-loaded"  # half the instructions in the first 30 % of the time
    p2, p3 = r.get("P2_0.2"), r.get("P2_0.3")
    if p2 is not None and p3 is not None and abs(p2) <= 0.05 and abs(p3) <= 0.05:
        return "uniform"
    if p2 is not None and p2 > 0.15:
        return "slow start"
    return "other"


def intra(label, jobs):
    todo = [(cfg, str(run)) for cfg, run in runs_of(label)]
    with ProcessPoolExecutor(jobs) as pool:
        rows = [r for rs in pool.map(_intra_run, todo) for r in rs]
    for r in rows:
        r["class"] = kernel_class(r)
    return rows


def insn(label):
    resolver = abd.Resolver(RESULTS / label / "lineinfo")
    rows = []
    for cfg, run in runs_of(label):
        f = run / "gpgpu_inst_stats.txt"
        if not f.exists():
            continue
        kind = "framework" if "__" in run.name else "bam"
        prog = "bam_workloads" if kind == "framework" else run.name[len("bam_"):].split("_")[0]
        c = defaultdict(int)
        for line in f.read_text(errors="replace").splitlines()[1:]:
            parts = line.split()
            if len(parts) < 4 or parts[2] != ":":
                continue
            try:
                name, src, _ln, callers = resolver.frame(prog, parts[0], int(parts[1]))
                cat = abd.category(name, src, callers)
            except Exception:  # noqa: BLE001 - a line the twins do not map
                cat = "unmapped"
            c[cat] += int(parts[3])
        tot = sum(c.values())
        if tot:
            shares = {k: v / tot for k, v in sorted(c.items(), key=lambda kv: -kv[1])}
            rows.append({"config": cfg, "run": run.name, "insn": tot, "shares": shares,
                         "waiting": sum(shares.get(k, 0) for k in WAIT_STEPS)})
    return rows


def pct(v, sign=True):
    return "–" if v is None else (f"{100 * v:+.1f}" if sign else f"{100 * v:.1f}")


def tables(it, ps, ia, ins):
    out = ["# Sampled simulation: offline checks", "",
           "Generated by AccelSim2-GIDS/gids/scripts/analyze_sampling_feasibility.py; "
           "see docs/sampled_simulation_20261121.md.", ""]
    out += ["## Iterations: predicted / simulated cycles - 1 (%), and the detailed share (%)", "",
            "| Config | Run | Kernels | Names | By name | Detailed | By name and pass | Detailed | Two-term | Detailed |",
            "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for r in it:
        out.append(f"| {r['config']} | {r['run']} | {r['kernels']} | {r['names']} | "
                   f"{pct(r['by_name']['error'])} | {pct(r['by_name']['detailed'], False)} | "
                   f"{pct(r['by_name_pass']['error'])} | {pct(r['by_name_pass']['detailed'], False)} | "
                   f"{pct(r['two_term']['error'])} | {pct(r['two_term']['detailed'], False)} |")
    out += ["", "## Passes on the A100: pass 1 / pass 0", "", "| Variant | middle | large | xlarge |",
            "| --- | ---: | ---: | ---: |"]
    for v, d in sorted(ps.items()):
        out.append(f"| {v} | " + " | ".join(f"{d[t]['ratio']:.2f}" if t in d else "–"
                                            for t in ("middle", "large", "xlarge")) + " |")
    out += ["", "## Inside kernels (>= 200k cycles)", ""]
    tot = sum(r["cycles"] for r in ia) or 1
    by = defaultdict(lambda: [0, 0.0])
    for r in ia:
        by[r["class"]][0] += 1
        by[r["class"]][1] += r["cycles"]
    out += ["| Class | Kernels | Cycles % |", "| --- | ---: | ---: |"]
    for c, (n, cy) in sorted(by.items(), key=lambda kv: -kv[1][1]):
        out.append(f"| {c} | {n} | {100 * cy / tot:.1f} |")
    u = [r for r in ia if r["class"] == "uniform"]
    for x in (0.1, 0.2, 0.3):
        e = [abs(r[f"P2_{x}"]) for r in u if r.get(f"P2_{x}") is not None]
        if e:
            out.append(f"\nUniform kernels, P2 at {int(x * 100)} %: median |error| {100 * statistics.median(e):.1f} %, "
                       f"max {100 * max(e):.1f} % (n = {len(e)})")
    out += ["", "| Config | Run | Kernel | Mcycles | Class | t(50 % insn) | t(90 %) | Tail cycles % | Tail wall % | "
            "P1 10 % | P1 20 % | P2 10 % | P2 20 % | P2 30 % | P3 20 % |",
            "| --- | --- | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for r in sorted(ia, key=lambda r: (r["config"], r["run"], r["kernel"])):
        out.append(f"| {r['config']} | {r['run']} | {r['kernel']} | {r['cycles'] / 1e6:.2f} | {r['class']} | "
                   f"{r['t_insn50']:.2f} | {r['t_insn90']:.2f} | {pct(r['tail_cycles'], False)} | "
                   f"{pct(r['tail_wall'], False)} | {pct(r['P1_0.1'])} | {pct(r['P1_0.2'])} | {pct(r['P2_0.1'])} | "
                   f"{pct(r['P2_0.2'])} | {pct(r['P2_0.3'])} | {pct(r['P3_0.2'])} |")
    out += ["", "## Instructions in waiting loops (%)", "", "| Config | Run | Instructions | Waiting steps | Top steps |",
            "| --- | --- | ---: | ---: | --- |"]
    for r in ins:
        top = ", ".join(f"{k} {100 * v:.1f}" for k, v in list(r["shares"].items())[:3])
        out.append(f"| {r['config']} | {r['run']} | {r['insn']:,} | {100 * r['waiting']:.1f} | {top} |")
    return "\n".join(out) + "\n"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--label", default="bottleneck_20261119")
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--skip-intra", action="store_true", help="reuse <label>/sampling/intra.json")
    a = ap.parse_args()
    out = RESULTS / a.label / "sampling"
    out.mkdir(parents=True, exist_ok=True)
    it, ps, ins = iterations(a.label), passes(), insn(a.label)
    if a.skip_intra and (out / "intra.json").exists():
        ia = json.loads((out / "intra.json").read_text())
    else:
        ia = intra(a.label, a.jobs)
    for name, data in (("iterations", it), ("passes", ps), ("intra", ia), ("insn", ins)):
        (out / f"{name}.json").write_text(json.dumps(data, indent=1) + "\n")
    (out / "TABLES.md").write_text(tables(it, ps, ia, ins))
    print(f"-> {out}")


if __name__ == "__main__":
    main()
