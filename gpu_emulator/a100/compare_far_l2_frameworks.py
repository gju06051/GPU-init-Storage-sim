#!/usr/bin/env python3
"""The framework workloads with the far-L2 model on and off (docs/a100_far_l2_20261026.md).

  python3 a100/compare_far_l2_frameworks.py \
      --bam off=fwcheck_off_20261026,simdev_off_20261026 --bam l1=simdev_l1only_20261026 \
      --bam on=simdev_far80_20261026 --bam snapshot=simdev_m13_20261012 \
      --direct off=m13d_20261012,fwcheck_direct_20261026,direct_off_20261026 --direct on=direct_far80_20261026 \
      --direct snapshot=m13d_20261012 [--json OUT.json] [--md OUT.md]

Each --bam / --direct names a set of runs, NAME=LABEL[,LABEL...]; a mode's first set is the reference the
others are compared with. A label is a run_simdev_frameworks.py label (results/<label>/) or, failing that, a
run_gids.py direct-mode label (benchmarks/results/<case>/gids/*_<label>/result.json, its kernels split into
passes the same way); a later label's variants replace an earlier one's. Per variant and set: the kernel time
against the A100's as the validation pairs them (Nsight Systems, both passes, the emulator's kernels left out,
kernels matched by name: analyze_validation.py), and against the reference: all kernels, the warm pass, and
whether every kernel's cycles are the same, and the model's counters at the end of the run (stdout.log; copy
turns taken and shared, replies held behind turns and their cycles, misses an acquire's L1 invalidation
orphaned). Per mode and set: the variants' median and geometric mean of sim / A100, relative MSE (mean of
(sim / A100 - 1)^2) and MAPE over the variants every set has, and the median and extremes against the reference.
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import os
import statistics
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from run_simdev_frameworks import BENCH, RESULTS, SM_GHZ, pass_cycles  # noqa: E402

COUNTERS = {"L2_numa_copy_turns": "turns", "L2_numa_copy_shared": "shared", "L2_numa_copy_holds": "holds",
            "L2_numa_copy_hold_cycles": "hold_cycles", "L1D_total_cache_ivall_orphans": "orphans"}


def run(kernels):
    """A run's warm-pass cycles, its kernels' microseconds by base name (both passes) and their cycles in order."""
    import analyze_validation as av
    p = pass_cycles(kernels, 2)
    by = {}
    for k in kernels:
        by[av.kernel_base(k["kernel"])] = by.get(av.kernel_base(k["kernel"]), 0) + k["cycles"] / (SM_GHZ * 1e3)
    return {"warm": p[-1] if p else None, "kernel_us": by, "cycles": [k["cycles"] for k in kernels]}


def counters(stdout):
    """The model's counters as a run's statistics last print them (they count from the start of the run)."""
    out = {}
    if os.path.exists(stdout):
        for line in open(stdout, errors="replace"):
            name, eq, value = line.strip().partition(" = ")
            if eq and name in COUNTERS and value.isdigit():
                out[COUNTERS[name]] = int(value)
    return out


def device_runs(label):
    """(case, variant) -> run() of a run_simdev_frameworks.py label (PASS only)."""
    out = {}
    for path in glob.glob(str(RESULTS / label / "*" / "record.json")):
        r = json.load(open(path))
        if r.get("status") == "PASS" and r.get("pass_cycles"):
            x = out[(r["case"], r["variant"])] = run(r.get("kernels") or [])
            x["warm"] = r["pass_cycles"][-1]
            x["counters"] = counters(os.path.join(os.path.dirname(path), "stdout.log"))
    return out


def gids_direct_runs(label):
    """(case, variant) -> run() of a run_gids.py direct-mode label."""
    out = {}
    for path in glob.glob(str(BENCH / "results" / "*" / "gids" / f"*_{label}" / "result.json")):
        for r in json.load(open(path)).get("rows", []):
            if r.get("mode") != "direct" or r.get("status") != "PASS":
                continue
            x = run([{"kernel": k["kernel"], "cycles": int(k["cycles"])} for k in r.get("kernels", [])])
            if x["warm"]:
                out[(r["case"], r["variant"])] = x
    return out


def runs(labels):
    """(case, variant) -> run() over a set's labels, a later label's variants replacing an earlier one's."""
    out = {}
    for label in labels.split(","):
        out.update(device_runs(label) if (RESULTS / label).is_dir() else gids_direct_runs(label))
    return out


def a100_kernel_us(mode):
    """(case, variant) -> {kernel base name: us}: the A100's kernel time without BaM's counters (Nsight Systems,
    both passes, the emulator's kernels left out), as analyze_validation.py pairs them."""
    import analyze_validation as av
    out = {}
    path = os.path.join(av.EMU, "results", "a100_20261009", av.NOSTATS_NSYS.format(mode=mode), "profile.jsonl")
    if not os.path.exists(path):
        return out
    for line in open(path):
        rec = json.loads(line) if line.strip() else {}
        if rec.get("rc") != 0 or not rec.get("name", "").endswith("_" + mode):
            continue
        ks = {}
        for name, k in ((rec.get("summary") or {}).get("kernels") or {}).items():
            if not k.get("emulator"):
                ks[av.kernel_base(name)] = ks.get(av.kernel_base(name), 0) + k["total_ms"] * 1e3
        out[rec["name"][:-len(mode) - 1]] = ks
    return out


def group(ratios):
    if not ratios:
        return {"n": 0}
    return {"n": len(ratios), "median": statistics.median(ratios),
            "geomean": math.exp(statistics.mean(math.log(x) for x in ratios)),
            "rel_mse": statistics.mean((x - 1) ** 2 for x in ratios),
            "mape": 100 * statistics.mean(abs(x - 1) for x in ratios)}


def spread(xs):
    xs = sorted(xs)
    return {"n": len(xs), "median": statistics.median(xs) if xs else None, "min": xs[0] if xs else None,
            "max": xs[-1] if xs else None, "moved_1pct": sum(1 for x in xs if abs(x - 1) > 0.01)}


def compare(sides, a100_kernels):
    """sides: [(name, runs), ...], the first the reference; rows for the reference's variants."""
    ref_name, ref = sides[0]
    rows = []
    for key in sorted(ref):
        emu = a100_kernels.get(f"{key[0]}_{key[1]}", {})
        r = {"case": key[0], "variant": key[1]}
        for name, rs in sides:
            x = rs.get(key)
            if not x:
                continue
            both = emu.keys() & x["kernel_us"].keys()
            s = {"warm": x["warm"], "kernel_us": sum(x["kernel_us"].values()), "counters": x.get("counters") or {}}
            if both:
                s["a100_kernel_us"] = sum(emu[b] for b in both)
                s["ratio"] = sum(x["kernel_us"][b] for b in both) / s["a100_kernel_us"]
            if name != ref_name:
                y = ref[key]
                y_us = sum(y["kernel_us"].values())
                s["kernels_vs_ref"] = s["kernel_us"] / y_us if y_us else None
                s["warm_vs_ref"] = x["warm"] / y["warm"] if x["warm"] and y["warm"] else None
                s["same_cycles"] = x["cycles"] == y["cycles"]
            r[name] = s
        rows.append(r)
    common = [r for r in rows if all(r.get(n, {}).get("ratio") for n, _ in sides)]
    summary = {}
    for name, _ in sides:
        s = {"validation": group([r[name]["ratio"] for r in common])}
        if name != ref_name:
            got = [r[name] for r in rows if name in r]
            s["kernels_vs_ref"] = spread([x["kernels_vs_ref"] for x in got if x["kernels_vs_ref"]])
            s["warm_vs_ref"] = spread([x["warm_vs_ref"] for x in got if x["warm_vs_ref"]])
            s["same_cycles"] = sum(1 for x in got if x["same_cycles"])
        summary[name] = s
    return rows, summary


def fmt(v, f="{:.2f}"):
    return "–" if v is None else f.format(v)


def markdown(results):
    out = []
    for mode, (sides, rows, s) in results.items():
        ref, others = sides[0], sides[1:]
        out += [f"### {mode}", "", f"Reference `{ref}`; against it: all kernels (both passes) and the warm pass.", "",
                "| Runs | Variants | Kernels sim/A100: median / geomean | Rel. MSE | MAPE % "
                "| Kernels vs ref: median (min–max) | Moved > 1 % | Warm pass vs ref: median (min–max) | Moved > 1 % "
                "| Same cycles |",
                "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
        for name in sides:
            v, k, w = s[name]["validation"], s[name].get("kernels_vs_ref"), s[name].get("warm_vs_ref")
            cells = [f"`{name}`", str(v["n"]), f"{fmt(v.get('median'))} / {fmt(v.get('geomean'))}",
                     fmt(v.get("rel_mse"), "{:.3f}"), fmt(v.get("mape"), "{:.1f}")]
            for x in (k, w):
                cells += ["–", "–"] if not x else [
                    f"{fmt(x['median'], '{:.3f}')} ({fmt(x['min'], '{:.3f}')}–{fmt(x['max'], '{:.3f}')})",
                    str(x["moved_1pct"])]
            cells.append(f"{s[name]['same_cycles']} / {k['n']}" if k else "–")
            out.append("| " + " | ".join(cells) + " |")
        out += ["", "| Case / variant | A100 kernels µs | " + " | ".join(f"`{n}` sim/A100" for n in sides)
                + " | " + " | ".join(f"`{n}` kernels / warm vs ref" for n in others) + " |",
                "| --- | ---: | " + " | ".join("---:" for _ in sides) + " | " + " | ".join("---:" for _ in others) + " |"]
        key = "on" if "on" in others else others[-1]
        for r in sorted(rows, key=lambda r: -abs((r.get(key, {}).get("kernels_vs_ref") or 1) - 1)):
            a100 = next((r[n]["a100_kernel_us"] for n in sides if "a100_kernel_us" in r.get(n, {})), None)
            cells = [f"{r['case']}/{r['variant']}", fmt(a100, "{:,.0f}")]
            cells += [fmt(r.get(n, {}).get("ratio")) for n in sides]
            for n in others:
                x = r.get(n)
                cells.append("–" if not x else
                             f"{fmt(x['kernels_vs_ref'], '{:.3f}')} / {fmt(x['warm_vs_ref'], '{:.3f}')}"
                             + (" =" if x["same_cycles"] else ""))
            out.append("| " + " | ".join(cells) + " |")
        out += ["", "`=`: every kernel's cycles the same as the reference's.", ""]
        counted = [n for n in others if any(r.get(n, {}).get("counters") for r in rows)]
        if counted:
            out += ["Model counters: copy turns taken / shared, replies held behind turns (their cycles, thousands), "
                    "misses orphaned by an acquire's L1 invalidation.", "",
                    "| Case / variant | " + " | ".join(f"`{n}` turns / shared | `{n}` held (kcycles) | `{n}` orphaned"
                                                      for n in counted) + " |",
                    "| --- | " + " | ".join("---: | ---: | ---:" for _ in counted) + " |"]
            for r in sorted(rows, key=lambda r: (r["case"], r["variant"])):
                cells = [f"{r['case']}/{r['variant']}"]
                for n in counted:
                    c = r.get(n, {}).get("counters") or {}
                    cells += [f"{c.get('turns', 0):,} / {c.get('shared', 0):,}",
                              f"{c.get('holds', 0):,} ({c.get('hold_cycles', 0) / 1e3:,.0f})", f"{c.get('orphans', 0):,}"]
                out.append("| " + " | ".join(cells) + " |")
            out.append("")
    return "\n".join(out)


def sets(specs):
    out = []
    for spec in specs or []:
        name, _, labels = spec.partition("=")
        if not labels:
            raise SystemExit(f"expected NAME=LABEL[,LABEL...], got {spec!r}")
        out.append((name, labels, runs(labels)))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bam", action="append", help="NAME=LABEL[,LABEL...]; the first is the reference")
    ap.add_argument("--direct", action="append", help="NAME=LABEL[,LABEL...]; the first is the reference")
    ap.add_argument("--json")
    ap.add_argument("--md")
    a = ap.parse_args()
    results, labels = {}, {}
    for mode, specs in (("bam", a.bam), ("direct", a.direct)):
        got = sets(specs)
        if len(got) > 1:
            rows, s = compare([(n, r) for n, _, r in got], a100_kernel_us(mode))
            results[mode] = ([n for n, _, _ in got], rows, s)
            labels[mode] = {n: l for n, l, _ in got}
    md = markdown(results)
    if a.json:
        with open(a.json, "w") as f:
            json.dump({m: {"runs": labels[m], "summary": s, "rows": rows} for m, (_, rows, s) in results.items()},
                      f, indent=1)
    if a.md:
        with open(a.md, "w") as f:
            f.write(md)
    if not a.json and not a.md:
        sys.stdout.write(md)


if __name__ == "__main__":
    main()
