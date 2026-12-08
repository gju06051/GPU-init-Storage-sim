#!/usr/bin/env python3
"""Render the README calibration chain from tracked evidence, all on the A100.

(a) Direct and BaM device-code pairs from the latest completed validation.
(b) Final core-operation calibration values; no intermediate model revisions.
(c) The A100 emulator against BaM's physical-SSD artifact logs, with the artifact's BaM and this repository's.

python3 docs/scripts/render_readme_comparison.py [--check] [--preview PATH]
No simulator, GPU, network, or untracked experiment directory is required.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import math
from pathlib import Path
import statistics

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.transforms import blended_transform_factory

ROOT = Path(__file__).resolve().parents[2]
A100 = "gpu_emulator/docs/data/a100_20261009"
SOURCES = {
    "artifact": "docs/data/bam_artifact_references_20260916.json",
    # One emulator configuration for every artifact command: the queueing ("sum") latency model, Samsung
    # unloaded latency 70 us; the BaM this repository runs (SwarmIO's copy) and the artifact's own (72e11cb7).
    # The emulator of 2026-10-11 (posts what is due before fetching, docs/a100_followups_20261011.md), three
    # runs of each row (median).
    "emulator_artifact": f"{A100}/bam_sum_emu20261011/rows.jsonl",
    "emulator_artifact_upstream": f"{A100}/artifact_upstream_sum_emu20261011/rows.jsonl",
    # Select only direct and device-code observations from the original measurement source; the direct and
    # device-code runs on the A100 configs with the store path and stack lines (docs/validation/storepath_20261130.md;
    # before that the atomic units refitted per operation, docs/validation/atomic_units_20261103.md).
    "validation": f"{A100}/validation_storepath_20261130/points.json",
    # Simulator / A100 per component (gpu_emulator/a100/analyze_design_gaps.py --json) on the same model: the probes
    # that run fences repeat the group-fence fix's values (docs/validation/group_fence_20261102.md), the atomics per
    # operation the refit's
    "components": f"{A100}/component_ratios_20261130.json",
}
# Chart surface and ink, and the first three categorical slots, which stay apart in every pair (also under colour
# vision deficiency); aqua sits under 3:1 on the surface, so each group also has its own marker shape.
SURFACE, INK, INK2, MUTED, GRID, AXIS, BAND = ("#fcfcfb", "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7",
                                               "#efeee9")
GROUPS = {  # Explicit allowlist: published execution modes and their original source groups; colour, marker.
    "Frameworks, direct": ("frameworks, direct, kernels only (nsys, both passes)", "#2a78d6", "o"),
    "Frameworks, BaM device code": ("frameworks, bam, BaM's own code, kernels only (nsys, both passes)",
                                    "#eb6834", "s"),
    "Raw queues, BaM device code": ("block, low load, BaM's own code", "#1baf7a", "D"),
}
CLOCK_MHZ = 1410.0  # the A100 configs' core clock
# Emulator-vs-artifact cases: label, bound, artifact log, artifact selector, emulator metric.
ARTIFACT_CASES = (
    ("Raw queue, 512 B, 1 Optane", "SSD rate", "nvm_block_bench_1_intel.log", ("elapsed", 0), "elapsed_us"),
    ("Raw queue, 4 KiB, 1 Samsung", "SSD rate", "nvm_block_bench_1_sam.log", ("elapsed", 0), "elapsed_us"),
    ("Raw queue, 4 KiB, 2 Samsung", "SSD rate", "nvm_block_bench_2_sam.log", ("elapsed", 0), "elapsed_us"),
    ("Array, 1 Optane, 1 M threads", "SSD rate", "nvm_array_bench_1_intel.log", ("elapsed", 0), "elapsed_us"),
    ("Cache, first iteration", "SSD rate", "nvm_cache_bench.log", ("elapsed", 0), "itr0_us"),
    ("Pattern, first pass", "SSD rate", "nvm_pattern_bench.log", ("pattern", 0), "p0_us"),
    ("Array, 128 M threads, 1 Samsung", "SSD latency", "nvm_array_bench_1_sam.log", ("elapsed", 0), "elapsed_us"),
    ("Array, 128 M threads, 2 Samsung", "SSD latency", "nvm_array_bench_2_sam.log", ("elapsed", 0), "elapsed_us"),
    ("Cache, warm iteration", "GPU hit path", "nvm_cache_bench.log", ("elapsed", 1), "itr1_us"),
    ("Pattern, warm pass", "GPU hit path", "nvm_pattern_bench.log", ("pattern", 1), "p1_us"),
)
ARTIFACT_LOG_ROW = {"nvm_block_bench_1_intel.log": "artifact_block_1_intel",
                    "nvm_block_bench_1_sam.log": "artifact_block_1_sam",
                    "nvm_block_bench_2_sam.log": "artifact_block_2_sam",
                    "nvm_array_bench_1_intel.log": "artifact_array_1_intel",
                    "nvm_array_bench_1_sam.log": "artifact_array_1_sam",
                    "nvm_array_bench_2_sam.log": "artifact_array_2_sam",
                    "nvm_cache_bench.log": "artifact_cache", "nvm_pattern_bench.log": "artifact_pattern"}


def relative_mse(pairs):
    """Equal-weight MSE after dividing each observation by its reference."""
    if not pairs:
        raise ValueError("MSE requires observations")
    errors = []
    for reference, observed in pairs:
        if not (math.isfinite(reference) and reference > 0
                and math.isfinite(observed) and observed >= 0):
            raise ValueError("Expected finite positive reference and nonnegative observation")
        errors.append((observed / reference - 1.0) ** 2)
    return math.fsum(errors) / len(errors)


def log_correlation(pairs):
    xs, ys = [math.log(r) for r, _ in pairs], [math.log(o) for _, o in pairs]
    return statistics.correlation(xs, ys) if len(pairs) > 2 else None


def artifact_us(ref, selector):
    kind, index = selector
    if kind == "elapsed":
        return float(ref["elapsed"][index]["elapsed_us"])
    row = next(r for r in ref["pattern_rows"] if int(r["p"]) == index)
    return float(row["ios"]) / float(row["iops"]) * 1e6


def rows_by_name(text):
    """The emulator's rows by name; a row run several times (run_bam_suite.py --repeat) gets the median of each
    numeric metric over its runs, and fails if any run failed."""
    runs = {}
    for r in map(json.loads, text.splitlines()):
        runs.setdefault(r["name"], []).append(r)
    out = {}
    for name, rs in runs.items():
        row = dict(rs[0])
        row["metrics"] = {k: (statistics.median(float(x["metrics"][k]) for x in rs)
                              if all(isinstance(x["metrics"].get(k), (int, float)) for x in rs) else v)
                          for k, v in rs[0]["metrics"].items()}
        row["rc"] = max(x["rc"] for x in rs)
        row["runs"] = len(rs)
        out[name] = row
    return out


def emulator_vs_artifact(refs, emus, upstream):
    rows = []
    for label, bound, log, selector, metric in ARTIFACT_CASES:
        emu, up = emus[ARTIFACT_LOG_ROW[log]], upstream[ARTIFACT_LOG_ROW[log]]
        for e in (emu, up):
            assert e["rc"] == 0 and e["artifact_log"] == log and e["lat_model"] == "sum"
        rows.append({"case": label, "bound": bound, "unit": "us", "artifact": artifact_us(refs[log], selector),
                     "emulator": float(emu["metrics"][metric]), "emulator_artifact_bam": float(up["metrics"][metric]),
                     "reference_log": log, "emulator_row": emu["name"], "emulator_lat0_ns": emu["emu"]["lat0_ns"],
                     "emulator_runs": emu["runs"], "emulator_artifact_bam_runs": up["runs"]})
    metrics = {}
    for key in ("emulator", "emulator_artifact_bam"):
        metrics[key] = {}
        for group in ("SSD rate", "SSD latency", "GPU hit path", "All cases"):
            selected = [r for r in rows if group == "All cases" or r["bound"] == group]
            metrics[key][group] = {"n": len(selected),
                                   "relative_mse": relative_mse([(r["artifact"], r[key]) for r in selected])}
    return rows, metrics


def parity(validation):
    points, groups = [], {}
    for group, (source, *_ ) in GROUPS.items():
        selected = [p for p in validation["time"] if p["group"] == source]
        assert selected, source
        for p in selected:
            points.append({"group": group, "row": p["row"], "emulator_us": p["emu_us"], "simulator_us": p["sim_us"]})
        pairs = [(p["emu_us"], p["sim_us"]) for p in selected]
        groups[group] = {"n": len(pairs), "relative_mse": relative_mse(pairs),
                         "median_ratio": statistics.median(s / e for e, s in pairs),
                         "r_log": log_correlation(pairs)}
    return points, groups


def final_components(rows):
    out = []
    for r in rows:
        if r["section"] == "calibrated" and not (r["label"].startswith("Framework") or
                                                  r["label"].startswith("Share of")):
            out.append({"label": r["label"], "ratio": r["after"], "unit": r["unit"],
                        **({"simulator": r["sim_after"], "a100": r["a100"]} if "a100" in r else {})})
        elif r["section"] == "design" and r["label"].startswith(("One NVMe", "One cached", "Divergent")):
            out.append({"label": r["label"], "ratio": r["device"], "unit": r["unit"],
                        "simulator": r["device_sim"], "a100": r["device_a100"],
                        "mode": r["device_note"]})
    return out


def build_snapshot():
    def read(key):
        return (ROOT / SOURCES[key]).read_text()

    refs = {r["file"]: r for r in json.loads(read("artifact"))["rows"]}
    emus = rows_by_name(read("emulator_artifact"))
    upstream = rows_by_name(read("emulator_artifact_upstream"))
    artifact_rows, artifact_metrics = emulator_vs_artifact(refs, emus, upstream)
    validation = json.loads(read("validation"))
    points, groups = parity(validation)
    components = final_components(json.loads(read("components"))["rows"])
    sources = {key: {"path": path, "sha256": hashlib.sha256((ROOT/path).read_bytes()).hexdigest()}
               for key, path in SOURCES.items()}
    return {
        "schema_version": 9,
        "scope": "A100 emulator (measurement-host GPU 2), simulator on the 108-SM A100 config; dated snapshots",
        "mse_definition": "mean((observed / reference - 1)^2) over elapsed times; unitless; equal weight per point",
        "emulator_vs_artifact": {"reference": "BaM artifact logs (A100, real SSDs)", "emulator_gpu": "A100 80GB PCIe",
                                 "rows": artifact_rows, "relative_mse": artifact_metrics},
        "simulator_vs_emulator": {"reference": "emulator (A100)", "clock_mhz": CLOCK_MHZ,
                                  "time": "kernel time (nsys) for frameworks; whole timed run for low-load device-code raw queues",
                                  "points": points, "groups": groups},
        "components": components,
        "sources": sources,
    }


def figure(data):
    """One row of three panels: (a) every simulator/emulator pair, (b) the core-operation ratios, (c) the emulator
    against BaM's physical-SSD logs, with the artifact's own BaM and this repository's copy."""
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 9.5, "axes.spines.top": False, "axes.spines.right": False,
        "axes.edgecolor": AXIS, "text.color": INK, "axes.labelcolor": INK2, "xtick.color": AXIS,
        "ytick.color": AXIS, "xtick.labelcolor": INK2, "ytick.labelcolor": INK2,
        "svg.fonttype": "none", "svg.hashsalt": "gids-readme-comparison-v11",
        "figure.facecolor": SURFACE, "axes.facecolor": SURFACE,
    })
    width, height = 18.0, 6.75  # inches; every panel's plot shares one baseline and height
    fig = plt.figure(figsize=(width, height))

    def panel(x, w):
        return fig.add_axes((x / width, 1.05 / height, w / width, 4.75 / height))

    def head(x, title, sub):
        fig.text(x / width, 6.45 / height, title, fontsize=14, fontweight="bold")
        fig.text(x / width, 6.14 / height, sub, fontsize=9.5, color=INK2)

    def note(x, text):
        fig.text(x / width, .5 / height, text, fontsize=8.8, color=MUTED, va="top", linespacing=1.45)

    def ratio_axis(ax, lo, hi, ticks, label):
        ax.axvspan(.9, 1.1, color=BAND, zorder=0, linewidth=0)
        ax.axvline(1, color=MUTED, linewidth=1, zorder=1)
        ax.set_xlim(lo, hi)
        ax.set_xticks(ticks)
        ax.set_xticklabels([f"{t:g}×" for t in ticks])
        ax.set_xlabel(label)
        ax.grid(axis="x", color=GRID, linewidth=.8, zorder=0)
        ax.tick_params(axis="y", length=0)
        ax.spines["left"].set_visible(False)

    def value(ax, x, y, text, color=INK2):  # x in the axes' width, y in its data
        ax.text(x, y, text, transform=blended_transform_factory(ax.transAxes, ax.transData), va="center",
                fontsize=8.8, color=color)

    a, b, c = panel(1.15, 4.75), panel(8.75, 2.1), panel(14.3, 2.2)  # a: the first axes (test_readme_comparison)

    # (a) every simulator/emulator pair on log axes, the diagonal equal time
    points = data["simulator_vs_emulator"]["points"]
    names = {"Frameworks, direct": "Frameworks, direct", "Frameworks, BaM device code": "Frameworks, BaM device code",
             "Raw queues, BaM device code": "Raw queues, BaM device code"}
    lo, hi = 1, 1e6
    for factor in (4, .25):
        a.plot([lo, hi], [lo * factor, hi * factor], color=GRID, linewidth=1, zorder=1)
    a.plot([lo, hi], [lo, hi], color=MUTED, linewidth=1.2, zorder=2)
    for ratio, label, x in ((4, "4×", 4e4), (1, "1×", 2.5e5), (.25, "¼×", 3e5)):
        a.text(x, x * ratio * 1.45, label, fontsize=8.8, color=MUTED, ha="center")
    for group, (_, color, marker) in GROUPS.items():
        selected = [p for p in points if p["group"] == group]
        a.scatter([p["emulator_us"] for p in selected], [p["simulator_us"] for p in selected], s=34,
                  marker=marker, color=color, edgecolor=SURFACE, linewidth=.9, zorder=4,
                  label=f"{names[group]} ({len(selected)})")
    a.set_xscale("log")
    a.set_yscale("log")
    a.set_xlim(lo, hi)
    a.set_ylim(lo, hi)
    a.set_aspect("equal")
    a.set_xlabel("A100 emulator time (µs)")
    a.set_ylabel("Simulator time, 108-SM A100 (µs)")
    a.grid(which="major", color=GRID, linewidth=.8, zorder=0)
    a.tick_params(which="minor", left=False, bottom=False)
    a.legend(loc="upper left", frameon=False, fontsize=9, borderaxespad=.3, handletextpad=.2, labelcolor=INK)
    head(.45, "(a) Simulator against the A100 emulator",
         f"{len(points)} workload pairs · 108 simulated SMs · equal time on the diagonal")
    note(.45, "Frameworks: kernel time; raw queues: low-load timed runs.\n"
              "Below the diagonal the simulator is faster than the A100; the light lines are 4× and ¼×.")

    # (b) each core operation's simulator / A100 ratio, a band of ±10 %
    rows = data["components"]
    labels = {
        "One SM's chase, 32 MB over 4 MB": "L2 capacity: 32 MB / 4 MB chase",
        "Atomics on one word or line (atomic_probe, 8 cells)": "Atomics: one word / line",
        "Atomics on 8–32 adjacent lines (atomic_probe, 8 cells)": "Atomics: 8–32 adjacent lines",
        "Fence before each atomic (its_probe scan)": "Fence before each atomic (ITS)",
        "One cached hit, one warp (BaM without counters)": "BaM cached hit: one warp",
        "Divergent merge loop (Jaccard kernel)": "Divergent merge loop (ITS)",
        "FP64 reduction kernels (median of 5)": "FP64 reductions (5 kernels)",
    }
    lo = .7
    for i, r in enumerate(rows):
        # a ratio below the axis sits at its left edge as an arrowhead; the value beside the plot keeps it
        x = max(r["ratio"], lo + .012)
        b.plot([1, x], [i, i], color=AXIS, linewidth=1.5, zorder=2)
        b.scatter([x], [i], s=30, marker="o" if x == r["ratio"] else "<", color=INK2, edgecolor=SURFACE,
                  linewidth=.9, zorder=3)
        value(b, 1.04, i, f"{r['ratio']:.3f}")
    b.set_yticks(range(len(rows)))
    b.set_yticklabels([labels.get(r["label"], r["label"]) for r in rows], fontsize=9)
    b.set_ylim(len(rows) - .4, -.7)
    ratio_axis(b, lo, 1.15, [.75, .9, 1, 1.1], "Simulator / A100")
    within = sum(.9 <= r["ratio"] <= 1.1 for r in rows)
    head(6.45, "(b) Core-operation checks", f"{len(rows)} checks · {within} within ±10 % (the band) of the A100")
    off = any(r["ratio"] < lo + .012 for r in rows)  # drawn as an arrowhead above
    note(6.45, "Each probe's simulated latency or throughput over its A100 value;\n"
               "BaM's queue and cache probes run its device code." + (" Arrowhead: off the axis." if off else ""))

    # (c) the emulator against BaM's own A100 logs, grouped by what bounds each case
    art = data["emulator_vs_artifact"]
    mse = {k: art["relative_mse"][k]["All cases"]["relative_mse"] for k in ("emulator_artifact_bam", "emulator")}
    groups = {"SSD rate": "Bound by the SSD's rate", "SSD latency": "Bound by the SSD's latency",
              "GPU hit path": "Warm passes: GPU hit path"}
    y, ticks, cases, previous = 0., [], [], None
    for r in art["rows"]:
        if r["bound"] != previous:
            y += .9 if previous else 0
            c.text(.86, y - .55, groups[r["bound"]], fontsize=8.8, color=INK2, fontweight="bold", va="center")
            previous = r["bound"]
        own, copy = r["emulator_artifact_bam"] / r["artifact"], r["emulator"] / r["artifact"]
        c.plot([own, copy], [y, y], color=AXIS, linewidth=1.5, zorder=2)
        c.scatter([copy], [y], s=30, color=SURFACE, edgecolor=INK2, linewidth=1.2, zorder=3)
        c.scatter([own], [y], s=30, color=INK2, edgecolor=SURFACE, linewidth=.9, zorder=4)
        value(c, 1.05, y, f"{own:.2f}")
        value(c, 1.27, y, f"{copy:.2f}", MUTED)
        ticks.append(y)
        cases.append(r["case"])
        y += 1
    value(c, 1.05, -1.25, "own", INK2)
    value(c, 1.27, -1.25, "copy", MUTED)
    c.set_yticks(ticks)
    c.set_yticklabels(cases, fontsize=9)
    c.set_ylim(y - .4, -1.6)
    ratio_axis(c, .85, 1.55, [1, 1.2, 1.4], "Emulator / BaM's log")
    head(12.0, "(c) A100 emulator against BaM's SSD logs",
         f"{len(art['rows'])} artifact commands · relative MSE {mse['emulator_artifact_bam']:.3f} "
         f"(this repository's BaM: {mse['emulator']:.3f})")
    marker = dict(linestyle="none", marker="o", markersize=6.5, markeredgecolor=INK2)
    fig.legend([plt.Line2D([], [], color=INK2, **marker),
                plt.Line2D([], [], markerfacecolor=SURFACE, markeredgewidth=1.2, **marker)],
               ["own: the artifact's BaM (72e11cb7)", "copy: this repository's BaM, the simulator's"],
               loc="upper left", bbox_to_anchor=(12.0 / width, .52 / height), frameon=False, fontsize=8.8,
               borderaxespad=0, handletextpad=.3, labelspacing=.35, labelcolor=MUTED)
    return fig

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--preview", type=Path)
    args = parser.parse_args()
    data = build_snapshot()
    fig = figure(data)
    buf = io.BytesIO()
    fig.savefig(buf, format="svg", metadata={"Date": None, "Creator": "GPU-init-Storage-sim render_readme_comparison.py"})
    outputs = {
        ROOT/"docs/data/readme_comparison.json": (json.dumps(data, indent=2)+"\n").encode(),
        ROOT/"docs/figures/readme_comparison.svg": b"\n".join(s.rstrip() for s in buf.getvalue().splitlines())+b"\n",
    }
    for path, content in outputs.items():
        if args.check:
            if not path.exists() or path.read_bytes() != content:
                parser.exit(1, f"Stale generated file: {path.relative_to(ROOT)}\n")
        else:
            path.write_bytes(content)
    if args.preview:
        fig.savefig(args.preview, dpi=150)
    plt.close(fig)
    verb = "verified" if args.check else "written"
    print(f"PASS: {len(data['emulator_vs_artifact']['rows'])} emulator/artifact cases, "
          f"{len(data['simulator_vs_emulator']['points'])} simulator/emulator points, "
          f"{len(data['components'])} components; snapshot and figure {verb}")


if __name__ == "__main__":
    main()
