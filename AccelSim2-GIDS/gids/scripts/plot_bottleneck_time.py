#!/usr/bin/env python3
"""Execution time of each workload's first (cold) pass, split by where the warps are.

    python3 plot_bottleneck_time.py SUMMARY_JSON OUT.svg [OUT.png ...] [--csv OUT.csv]

One column per page size (4 KiB on four SSDs, 512 B on ten). Runs longer than
--split-us (2 ms) and shorter runs get separate rows of panels, each with its own
linear time axis, shared by the two page sizes. A bar is the pass's kernel time;
its segments split that time by the share of warp PC samples in each step of
BaM's software path, with the groups and colors of plot_bottleneck_breakdown.py.
Runs still in progress (no record.json; analyze with analysis_partial) show the
kernels finished so far and say so at the bar's end. The one-thread and
two-warp block probes stay in the report's tables.
"""
import argparse
import csv
import json
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.ticker import FuncFormatter, MaxNLocator  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from plot_bottleneck_breakdown import GROUPS, INK, INK2, SURFACE, group_shares  # noqa: E402

NAMES = {  # the report's names
    "01_cuvs_refine__refine": "refine",
    "02_cuvs_ivf_flat__ivf_flat": "IVF-Flat",
    "03_cuvs_cagra__graph_search": "CAGRA",
    "04_cudf_filter_gather__filter_gather": "filter gather",
    "05_cudf_join_gather__join_gather": "join gather",
    "06_cugraph_sample_gather__online": "sample gather, online",
    "06_cugraph_sample_gather__replay": "sample gather, replay",
    "11_faiss_ivfpq__ivf_pq": "IVF-PQ",
    "12_cudf_sort__sort_gather": "sort gather",
    "15_cugraph_bfs__bfs": "BFS",
    "25_cuvs_ivf_build__ivf_build": "IVF build",
    "28_cugraph_triangle_jaccard__jaccard": "Jaccard",
    "28_cugraph_triangle_jaccard__triangles": "triangles",
    "bam_bfs": "BaM bfs",
    "bam_cc": "BaM cc",
    "bam_sssp": "BaM sssp",
    "bam_pagerank": "BaM pagerank",
    "bam_block": "BaM block",
}
# Kernels in a whole run, for the bars of runs still in progress: cc runs its algorithm twice
# (3 + 3 kernels); pagerank stops at its 100-iteration cap (1 + 2 x 100, CPU replay of the input).
TOTAL_KERNELS = {"bam_cc": 6, "bam_pagerank": 201}
CONFIGS = [("4k", "4 KiB pages, 4 SSDs"), ("512", "512 B pages, 10 SSDs")]


def fmt_time(us):
    return f"{us / 1000:.1f} ms" if us >= 1000 else f"{us:.0f} µs"


def bar_parts(r):
    shares = group_shares(r["categories"])
    total = sum(shares) or 1.0
    return [r["time_us"] * s / total for s in shares], [s / total for s in shares]


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("summary")
    ap.add_argument("out", nargs="+", help="figure files (.svg, .png)")
    ap.add_argument("--csv", help="also write the bars' numbers here")
    ap.add_argument("--split-us", type=float, default=2000.0)
    a = ap.parse_args()

    rows = [r for r in json.load(open(a.summary)) if r["pass"] == 0 and r.get("samples") and r["run"] in NAMES]
    by = {(r["config"], r["run"]): r for r in rows}
    longest = {n: max(r["time_us"] for (c, m), r in by.items() if m == n) for n in {r["run"] for r in rows}}
    runs = sorted(longest, key=lambda n: -longest[n])
    groups = [([n for n in runs if longest[n] >= a.split_us], f"over {a.split_us / 1000:g} ms", "ms"),
              ([n for n in runs if longest[n] < a.split_us], f"under {a.split_us / 1000:g} ms", "µs")]

    fig, axes = plt.subplots(2, 2, figsize=(13.5, 0.36 * len(runs) + 2.6), sharey="row", sharex="row",
                             facecolor=SURFACE, gridspec_kw={"height_ratios": [max(len(g[0]), 1) for g in groups]})
    for row, (names, what, unit) in enumerate(groups):
        span = max((by[(c, n)]["time_us"] for n in names for c, _ in CONFIGS if (c, n) in by), default=1.0) * 1.42
        for col, (cfg, title) in enumerate(CONFIGS):
            ax = axes[row][col]
            ax.set_facecolor(SURFACE)
            for y, run in enumerate(names):
                r = by.get((cfg, run))
                if r is None:
                    continue
                widths, shares = bar_parts(r)
                left = 0.0
                for (label, color, tcolor, _), w, s in zip(GROUPS, widths, shares):
                    if w <= 0:
                        continue
                    ax.barh(y, w, left=left, height=0.62, color=color, edgecolor=SURFACE, linewidth=1.2)
                    if s >= 0.1 and w >= 0.075 * span:
                        ax.text(left + w / 2, y, f"{s:.0%}", ha="center", va="center", fontsize=7, color=tcolor)
                    left += w
                note = fmt_time(r["time_us"])
                if r.get("status") is None:  # still running: the kernels finished so far
                    total = TOTAL_KERNELS.get(run)
                    note += f" so far, {r['kernels']} of {total} kernels" if total else " so far"
                ax.text(r["time_us"] + span * 0.012, y, note, ha="left", va="center", fontsize=7.5,
                        color=INK2 if r.get("status") is None else INK,
                        style="italic" if r.get("status") is None else "normal")
            ax.set_title(f"{title}: runs {what}", fontsize=10, color=INK, loc="left")
            ax.set_xlim(0, span)
            ax.xaxis.set_major_locator(MaxNLocator(nbins=6, steps=[1, 2, 2.5, 5, 10]))
            scale = 1000.0 if unit == "ms" else 1.0
            ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _, s=scale: f"{v / s:g}"))
            ax.set_xlabel(f"time ({unit})", fontsize=8, color=INK2)
            ax.tick_params(axis="y", length=0)
            ax.tick_params(axis="x", colors=INK2, length=3, labelsize=8)
            for side in ("top", "right", "left"):
                ax.spines[side].set_visible(False)
            ax.spines["bottom"].set_color("#d6d5d0")
            ax.grid(axis="x", color="#ebeae6", linewidth=0.8)
            ax.set_axisbelow(True)
        axes[row][0].set_yticks(range(len(names)))
        axes[row][0].set_yticklabels([NAMES[n] for n in names], fontsize=8, color=INK)
        axes[row][0].set_ylim(len(names) - 0.5, -0.5)

    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for _, c, _, _ in GROUPS]
    fig.legend(handles, [g[0] for g in GROUPS], loc="upper center", ncol=len(GROUPS), frameon=False, fontsize=8.5,
               labelcolor=INK, bbox_to_anchor=(0.5, 1.0))
    fig.text(0.01, 0.006, "First (cold) pass of each run. A bar is the pass's kernel time; its segments split that time "
             "by the share of warp PC samples (every 64 cycles, all resident warps) in each step of BaM's software "
             "path. BaM programs run one pass. Grey italic: still running.", fontsize=7.5, color=INK2)
    fig.tight_layout(rect=(0, 0.02, 1, 0.965))
    for path in a.out:
        fig.savefig(path, facecolor=SURFACE, dpi=150)

    if a.csv:
        with open(a.csv, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["config", "run", "name", "status", "kernels", "time_us"] + [f"{g[0]} us" for g in GROUPS])
            for cfg, _ in CONFIGS:
                for run in runs:
                    r = by.get((cfg, run))
                    if r is None:
                        continue
                    widths, _ = bar_parts(r)
                    w.writerow([cfg, run, NAMES[run], r.get("status") or "running", r["kernels"],
                                f"{r['time_us']:.1f}"] + [f"{x:.1f}" for x in widths])
    return 0


if __name__ == "__main__":
    sys.exit(main())
