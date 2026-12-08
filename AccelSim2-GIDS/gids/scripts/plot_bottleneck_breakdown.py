#!/usr/bin/env python3
"""Figure for analyze_bottleneck_breakdown.py: where the warps are, by step of
BaM's software path, per workload, page size and pass.

    python3 plot_bottleneck_breakdown.py SUMMARY_JSON OUT.svg [OUT.png]

One panel per (page size, pass): a horizontal stacked bar per workload, the
share of PC samples in each group. The seven groups use slots 1-7 of the dataviz
reference palette; write-back takes slot 7 (violet) and sits between orange and
aqua, so it never touches blue. Validated in this stack order: adjacent CVD and
normal-vision checks pass; three slots are below 3:1 against the surface, so
the report carries the same numbers as a table.
"""
import json
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

SURFACE, INK, INK2 = "#fcfcfb", "#0b0b0b", "#52514e"
GROUPS = [  # (label, color, text color inside the fill, categories; None: everything else)
    ("Page acquire", "#2a78d6", "white", ["cache: acquire page"]),
    ("Other cache API", "#eb6834", "white",
     ["cache: coalesce", "cache: lookup", "cache: release", "cache: data access", "cache: other"]),
    ("Write-back", "#6250d6", "white", ["cache: write-back"]),
    ("Queue submit", "#1baf7a", INK, ["queue: submit"]),
    ("Queue completion", "#eda100", INK, ["queue: completion", "queue: command", "queue: other"]),
    ("Second-read barrier", "#e87ba4", INK, ["queue: second-read barrier"]),
    ("Application and other", "#008300", "white", None),
]


def group_shares(cats):
    out = [0.0] * len(GROUPS)
    for cat, states in cats.items():
        share = sum(states.values())
        for i, (_, _, _, members) in enumerate(GROUPS):
            if members is None or cat in members:
                out[i] += share
                break
    return out


def short(run):
    return run.replace("__", " ").replace("_", " ")


def main(argv):
    rows = json.load(open(argv[0]))
    # the workloads; the one-thread and two-warp block probes are read in the report's tables
    rows = [r for r in rows if r.get("samples") and not r["run"].endswith(("_1t", "_2w"))]
    order = lambda n: (n.startswith("bam_"), n)  # noqa: E731
    first = sorted({r["run"] for r in rows if r["pass"] == 0}, key=order)
    second = sorted({r["run"] for r in rows if r["pass"] == 1}, key=order)  # BaM programs run one pass
    panels = [[("4k", 0, "4 KiB pages, first pass (cold)"), ("512", 0, "512 B pages, first pass (cold)")],
              [("4k", 1, "4 KiB pages, second pass (warm)"), ("512", 1, "512 B pages, second pass (warm)")]]
    heights = [max(len(first), 1), max(len(second), 1)]
    fig, axes = plt.subplots(2, 2, figsize=(13, 0.34 * sum(heights) + 2.4), sharey="row", facecolor=SURFACE,
                             gridspec_kw={"height_ratios": heights})
    for row, runs in ((0, first), (1, second)):
        for col, (cfg, p, title) in enumerate(panels[row]):
            ax = axes[row][col]
            ax.set_facecolor(SURFACE)
            for y, run in enumerate(runs):
                r = next((x for x in rows if x["config"] == cfg and x["run"] == run and x["pass"] == p), None)
                if r is None:
                    continue
                left = 0.0
                for (label, color, tcolor, _), share in zip(GROUPS, group_shares(r["categories"])):
                    if share <= 0:
                        continue
                    ax.barh(y, share, left=left, height=0.62, color=color, edgecolor=SURFACE, linewidth=1.5)
                    if share >= 0.12:
                        ax.text(left + share / 2, y, f"{share:.0%}", ha="center", va="center", fontsize=7.5,
                                color=tcolor)
                    left += share
            ax.set_title(title, fontsize=10, color=INK, loc="left")
            ax.set_xlim(0, 1)
            ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0])
            ax.set_xticklabels(["0%", "25%", "50%", "75%", "100%"], color=INK2, fontsize=8)
            ax.tick_params(axis="y", length=0)
            ax.tick_params(axis="x", colors=INK2, length=3)
            for side in ("top", "right", "left"):
                ax.spines[side].set_visible(False)
            ax.spines["bottom"].set_color("#d6d5d0")
            ax.grid(axis="x", color="#ebeae6", linewidth=0.8)
            ax.set_axisbelow(True)
        axes[row][0].set_yticks(range(len(runs)))
        axes[row][0].set_yticklabels([short(r) for r in runs], fontsize=8, color=INK)
        axes[row][0].set_ylim(len(runs) - 0.5, -0.5)
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for _, c, _, _ in GROUPS]
    fig.legend(handles, [g[0] for g in GROUPS], loc="upper center", ncol=len(GROUPS), frameon=False, fontsize=8.5,
               labelcolor=INK, bbox_to_anchor=(0.5, 1.0))
    fig.text(0.01, 0.005, "Share of warp PC samples (every 64 cycles, all resident warps) by the step of BaM's "
             "software path they sit in. BaM programs run one pass.", fontsize=8, color=INK2)
    fig.tight_layout(rect=(0, 0.02, 1, 0.965))
    for path in argv[1:]:
        fig.savefig(path, facecolor=SURFACE, dpi=150)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
