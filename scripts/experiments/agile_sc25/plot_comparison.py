"""Plot the measured GPU-init-Storage-sim ratios beside the published figure readings."""
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

DATA = Path(__file__).resolve().parents[3] / "docs/validation/agile_sc25_20261201"


def load(name):
    with (DATA / name).open() as f:
        return list(csv.DictReader(f, delimiter="\t"))


def panel(ax, labels, paper, sim, title):
    x = np.arange(len(labels))
    for offset, values, color, label in ((-.19, paper, "#506681", "SC ’25"),
                                          (.19, sim, "#007a68", "GPU-init-Storage-sim (scaled)")):
        bars = ax.bar(x + offset, values, width=.36, color=color, label=label, zorder=2)
        ax.bar_label(bars, fmt="%.2f", padding=3, fontsize=8)
    ax.axhline(1, ls="--", linewidth=1, color="#292929", zorder=3)
    ax.set_ylim(0, max(2, max(paper + sim) * 1.24))
    ax.set_xticks(x, labels)
    ax.grid(axis="y", color="#e2e5e7", zorder=0)
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_title(title, loc="left", fontsize=12)
    ax.set_ylabel("Speedup over BaM (×)")


def main():
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.1), gridspec_kw={"width_ratios": [1.25, 1]})
    dlrm = load("dlrm_comparison.tsv")
    panel(axes[0], [r["batch"] + "\n" + r["mode"] for r in dlrm],
          [float(r["paper_speedup"]) for r in dlrm], [float(r["sim_speedup"]) for r in dlrm],
          "Figure 8  ·  DLRM by batch and execution mode")
    graph = load("graph_comparison.tsv")
    panel(axes[1], [r["graph"] for r in graph], [float(r["paper_total"]) for r in graph],
          [float(r["sim_total"]) for r in graph], "Figure 11  ·  Cold BFS and SpMV execution")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper center", bbox_to_anchor=(.5, 1),
               frameon=False, ncol=2)
    fig.text(.5, .025, "DLRM: published end-to-end inference vs. scaled embedding pipeline.   "
             "Graphs: published GAP graphs vs. 128-vertex GAP inputs.", ha="center", fontsize=9)
    fig.tight_layout(rect=[0, .075, 1, .91], w_pad=2)
    fig.savefig(DATA / "comparison.png", dpi=170, bbox_inches="tight", facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    main()
