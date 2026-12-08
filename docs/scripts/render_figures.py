#!/usr/bin/env python3
"""Rebuild the simulator, GPU-emulator, L2 and thread-scheduling figures and the framework-port figures.

No simulator, raw results directory, network, or /tmp inputs are required.
Use --check to verify that the committed figures match the renderer.
"""
from __future__ import annotations

import argparse
import io
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch


DOCS = Path(__file__).resolve().parents[1]
ROOT = DOCS.parent
COLORS = {"BaM": "#2463A6", "SwarmIO": "#15958B", "GIDS": "#8B61AF", "AGILE": "#D0922E"}
INK, MUTED, GRID = "#172B45", "#52657B", "#E5EBF1"
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 10, "text.color": INK,
    "axes.labelcolor": INK, "axes.edgecolor": GRID, "axes.titleweight": "bold",
    "axes.titlepad": 15, "xtick.color": MUTED, "ytick.color": MUTED,
    "axes.spines.top": False, "axes.spines.right": False,
    "figure.facecolor": "white", "axes.facecolor": "white",
    "svg.fonttype": "none", "svg.hashsalt": "gids-sim-docs-20260902",
})


def architecture():
    """Separate GPU execution from device service and functional transfers."""
    fig, ax = plt.subplots(figsize=(14.8, 6.5))
    ax.set(xlim=(0, 14.8), ylim=(0, 6.5)); ax.axis("off")
    blue, teal, amber = (COLORS[k] for k in ("BaM", "SwarmIO", "AGILE"))

    def text(x, y, value, size=11, color=INK, weight="normal", ha="left"):
        ax.text(x, y, value, fontsize=size, color=color, weight=weight,
                ha=ha, va="center")

    def box(x, y, w, h, edge=GRID, fill="white", lw=1.0):
        ax.add_patch(FancyBboxPatch(
            (x, y), w, h, boxstyle="round,pad=0,rounding_size=0.10",
            facecolor=fill, edgecolor=edge, linewidth=lw))

    def arrow(a, b, color=MUTED, style="-|>", dashed=False):
        ax.add_patch(FancyArrowPatch(
            a, b, arrowstyle=style, mutation_scale=13, color=color,
            linewidth=1.5, linestyle=(0, (4, 3)) if dashed else "solid",
            shrinkA=3, shrinkB=3))

    text(.30, 6.10, "GPU-init-Storage-sim architecture", 20, weight="bold")
    text(.30, 5.70, "BaM device code on a cycle-level GPU simulator", 12, MUTED)

    # The enclosure makes the software/hardware boundary explicit: BaM's
    # cache and queue operations execute on SMs and use ordinary GPU memory.
    box(.30, 1.23, 8.0, 4.05, edge="#C9D6E4", fill="#FAFCFE", lw=1.2)
    text(.60, 4.94, "Simulated GPU", 13, weight="bold")
    text(8.00, 4.94, "Accel-Sim / GPGPU-Sim", 10.5, MUTED, ha="right")

    box(.60, 3.39, 3.35, 1.10, edge="#A9C5E2", fill="#F1F6FC")
    text(.80, 4.20, "Workload + BaM code", 12, blue, "bold")
    text(.80, 3.85, "Page lookup · acquire / release", 10.5)
    text(.80, 3.59, "SQ/CQ updates · fences · polling", 10.5)

    box(4.80, 3.39, 3.15, 1.10, edge="#A9C5E2", fill="#F1F6FC")
    text(5.00, 4.20, "SM execution", 12, blue, "bold")
    text(5.00, 3.85, "Warp scheduling · ITS", 10.5)
    text(5.00, 3.59, "Instruction + atomic timing", 10.5)
    arrow((3.95, 3.94), (4.80, 3.94), blue)
    text(4.375, 4.16, "PTX", 9.5, blue, ha="center")

    box(.60, 1.57, 7.35, 1.15, edge="#9BCFC8", fill="#F0FAF8")
    text(.80, 2.42, "GPU memory", 12, teal, "bold")
    text(.80, 2.01, "Queues + page-cache data", 10.5)
    for x, w, label in ((4.05, 1.18, "TLB / L1"), (5.55, .86, "L2"), (6.73, .96, "HBM")):
        box(x, 2.12, w, .39, edge="#9BCFC8")
        text(x+w/2, 2.315, label, 10.5, teal, "bold", "center")
    arrow((5.23, 2.315), (5.55, 2.315), teal, style="<->")
    arrow((6.41, 2.315), (6.73, 2.315), teal, style="<->")
    text(5.87, 1.80, "Partitioned L2 · native HBM queues", 9.5, MUTED, ha="center")
    arrow((6.38, 3.39), (6.38, 2.72), teal, style="<->")
    text(6.10, 3.055, "Loads / stores / atomics", 10.5, MUTED, ha="right")

    box(10.80, 1.23, 3.70, 4.05, edge="#DFC89E", fill="#FFFCF6", lw=1.2)
    text(11.10, 4.94, "NVMe SSD model", 13, weight="bold")
    box(11.10, 3.39, 3.10, 1.10, edge="#DFC89E", fill="#FDF8EE")
    text(11.30, 4.20, "NVMe controller", 12, amber, "bold")
    text(11.30, 3.85, "SQ fetch · CID tracking", 10.5)
    text(11.30, 3.59, "CQ phase + completion", 10.5)
    arrow((12.65, 3.39), (12.65, 2.72), amber, style="<->")
    box(11.10, 1.57, 3.10, 1.15, edge="#DFC89E", fill="#FDF8EE")
    text(11.30, 2.42, "SSD service", 12, amber, "bold")
    text(11.30, 2.05, "Latency · bandwidth · IOPS", 10.5)
    text(11.30, 1.79, "Per-controller scheduling", 9.5, MUTED)

    # These device accesses do not traverse a timed PCIe/DMA fabric today.
    # Arrows stop at the endpoint boundary, not at a media-model substage.
    arrow((7.95, 3.94), (10.80, 3.94), blue)
    text(9.375, 4.18, "MMIO doorbell", 10.5, blue, ha="center")
    text(9.375, 3.055, "Functional transfers", 10, MUTED, ha="center")
    arrow((7.95, 2.42), (10.80, 2.42), teal, dashed=True)
    text(9.375, 2.64, "SQ command fetch", 10.5, teal, ha="center")
    arrow((10.80, 1.77), (7.95, 1.77), amber, dashed=True)
    text(9.375, 1.99, "Payload + CQ entry", 10.5, amber, ha="center")

    ax.plot([.30, 14.50], [.98, .98], color=GRID, linewidth=1)
    text(.30, .69, "Current model", 10.5, weight="bold")
    text(2.30, .69, "NVMe memory transfers are functional; payload writes update L2.", 11, MUTED)
    text(.30, .30, "Planned I/O timing", 10.5, weight="bold")
    text(2.30, .30, "PCIe ports / shared links and DMA contention with L2 / HBM.", 11, MUTED)
    fig.subplots_adjust(left=0, right=1, top=1, bottom=0)
    return fig


def gpu_emulator_figure():
    fig, ax = plt.subplots(figsize=(14, 5.3))
    ax.set(xlim=(0, 14), ylim=(0, 5.3)); ax.axis("off")
    ax.text(.25, 4.98, "GPU GIDS emulator: BaM's GPU code against an emulated SSD on the same GPU", fontsize=18, weight="bold")
    ax.text(.25, 4.58, "One physical GPU · workload kernels on most SMs · a persistent emulator kernel on 2–6 reserved SMs",
            color=MUTED, fontsize=11)

    def panel(x, w, title, color, fill, lines=None):
        ax.add_patch(FancyBboxPatch((x, 1.35), w, 2.7, boxstyle="round,pad=0.035,rounding_size=0.12",
                                    facecolor=fill, edgecolor=color, linewidth=1.3))
        ax.text(x+w/2, 3.72, title, ha="center", fontsize=11.5, weight="bold", color=color)
        if lines:
            ax.text(x+.22, 3.42, lines, ha="left", va="top", fontsize=9.4, color=INK, linespacing=1.6)

    def arrow(a, b, label, color=MUTED, dy=.12):
        ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=12, color=color, linewidth=1.5))
        ax.text((a[0]+b[0])/2, a[1]+dy, label, ha="center", va="bottom", fontsize=8.6, color=MUTED, linespacing=1.3)

    panel(.25, 3.7, "Workload kernels (BaM code)", COLORS["BaM"], "#F1F6FC",
          "array_d_t / page cache\n   acquire_page · find_slot\nsq_enqueue: 64 B SQE, tail lock\n"
          "st.mmio SQ tail doorbell\ncq_poll: CID + phase bit\ncq_dequeue: CQ head doorbell")
    panel(5.15, 3.7, "GPU memory", COLORS["SwarmIO"], "#F0FAF8")
    for i, (name, note) in enumerate((("SQ rings", "64 B commands"), ("Doorbells", "NVMe BAR0 layout"),
                                      ("CQ rings", "16 B completions"), ("Page cache / PRP pages", "payload target"))):
        y = 3.05 - i*.5
        ax.add_patch(FancyBboxPatch((5.42, y), 3.16, .36, boxstyle="round,pad=0.02,rounding_size=0.06",
                                    facecolor="white", edgecolor=COLORS["SwarmIO"], linewidth=.9))
        ax.text(5.55, y+.18, name, va="center", fontsize=9.4, weight="bold", color=INK)
        ax.text(8.45, y+.18, note, va="center", ha="right", fontsize=8.6, color=MUTED)
    panel(10.05, 3.7, "Emulator kernel (persistent)", COLORS["AGILE"], "#FDF8EE",
          "one lane per queue pair\npoll SQ tail doorbells\nfetch ≤ 32 SQEs per queue visit\n"
          "due = max(fetch + latency,\n           rate-limited slot)\nwrite payload, fence, post CQE")
    arrow((4.0, 3.2), (5.1, 3.2), "① SQE +\ndoorbell")
    arrow((8.9, 3.2), (10.0, 3.2), "② poll,\nfetch")
    arrow((10.0, 1.75), (8.9, 1.75), "③ payload,\nCQE", color=COLORS["AGILE"])
    arrow((5.1, 1.75), (4.0, 1.75), "④ poll CQ,\nread data")
    ax.text(.25, .78, "Replaced: host side only (bam_emu/: Controller, QueuePair and DMA buffers in cudaMalloc memory) — "
            "no SSD, kernel module or root.", color=INK, fontsize=10)
    ax.text(.25, .38, "Device envelopes match the simulator (Optane: 11 µs, 5.1 MIOPS at 512 B). Each run reports post lag, "
            "emulator warp busy fraction and SM clock.", color=MUTED, fontsize=10)
    fig.subplots_adjust(left=0, right=1, top=1, bottom=0)
    return fig


def l2_halves_figure():
    """Logical A100 topology and the copy rules of memory_sub_partition::far_latency."""
    fig, ax = plt.subplots(figsize=(14, 6.4))
    ax.set(xlim=(0, 14), ylim=(0, 6.4)); ax.axis("off")
    blue, teal, purple, amber = (COLORS[k] for k in ("BaM", "SwarmIO", "GIDS", "AGILE"))
    blue_fill, teal_fill, purple_fill, amber_fill = "#F1F6FC", "#F0FAF8", "#F7F3FA", "#FDF8EE"

    def box(x, y, w, h, color=GRID, fill="white", radius=.10, lw=1.3):
        patch = FancyBboxPatch((x, y), w, h,
                              boxstyle=f"round,pad=0.025,rounding_size={radius}",
                              facecolor=fill, edgecolor=color, linewidth=lw)
        ax.add_patch(patch)
        return patch

    def text(x, y, value, size=10, color=INK, weight="normal", ha="left", **kw):
        return ax.text(x, y, value, fontsize=size, color=color, weight=weight,
                       ha=ha, va="center", **kw)

    def arrow(a, b, color=MUTED, style="-|>", **kw):
        ax.add_patch(FancyArrowPatch(a, b, arrowstyle=style, mutation_scale=12,
                                    color=color, linewidth=1.5, **kw))

    text(.25, 6.06, "A100 L2 halves: why locality changes access cost", 18, weight="bold")
    text(.25, 5.63, "Two locality domains · one home half per line · copies trade crossing latency for cache capacity",
         11, MUTED)
    text(.25, 5.13, "Logical GPU layout", 12, weight="bold")
    text(.25, 4.84, "Schematic locality domains; placement is not a die floorplan", 9.5, MUTED)
    text(7.0, 5.13, "Reading line X from side B; its home is A", 12, weight="bold")
    text(7.0, 4.84, "L2-reaching accesses · costs below are the added crossing term", 9.5, MUTED)

    # The topology is conceptual. In this simulator, data still uses the home
    # slice; near-copy state changes latency and consumes real cache tags.
    box(.25, 1.84, 6.2, 2.75, fill="#FAFCFE", radius=.14)
    for x, side, sms in ((.55, "A", 62), (4.05, "B", 46)):
        center = x + 1.05
        box(x, 3.51, 2.1, .83, blue, blue_fill)
        text(center, 4.10, f"SMs on side {side}", 11, blue, "bold", "center")
        for i in range(6):
            box(x + .15 + i*.30, 3.78, .22, .14, blue, "white", radius=.025, lw=.8)
        text(center, 3.65, f"{sms} SMs", 9.5, MUTED, ha="center")
        arrow((center, 3.49), (center, 3.07), blue, style="<->")
        text(center+.14, 3.28, "near", 9, MUTED)

        box(x, 2.04, 2.1, 1.0, teal, teal_fill)
        text(center, 2.82, f"L2 half {side}", 11.5, teal, "bold", "center")
        text(center, 2.58, "home lines" if side == "A" else "home lines + copies", 9, MUTED, ha="center")
        tag_color = blue if side == "A" else purple
        box(x+.15, 2.20, .92, .24, tag_color, tag_color, radius=.025, lw=.8)
        text(x+.61, 2.32, "X: home" if side == "A" else "X: copy", 9, "white", "bold", "center")
        for i in range(3):
            box(x+1.19+i*.25, 2.20, .17, .24, "#B7D6D0", "white", radius=.025, lw=.8)
        arrow((center, 2.01), (center, 1.63), amber, style="<->")
        box(x+.10, 1.04, 1.9, .56, amber, amber_fill)
        text(center, 1.33, f"HBM channels · {side}", 10, amber, "bold", "center")

    arrow((2.70, 2.55), (4.0, 2.55), purple, style="<->")
    text(3.35, 2.98, "L2 fabric", 10, purple, "bold", "center")
    text(3.35, 2.22, "crossing", 9, MUTED, ha="center")
    text(.25, .74, "Home halves alternate every 8 KiB of address.", 10, MUTED)
    text(.25, .48, "A copy of X takes space in B alongside B's own home lines.", 10, MUTED)

    def access_node(x, y, w, label, color, fill):
        box(x, y, w, .38, color, fill, radius=.06, lw=1)
        text(x+w/2, y+.19, label, 9.5, color, "bold", "center")

    # Same SM and same line in each row; only access kind and copy state change.
    cases = ((3.43, "1  First weak read", "+163 cycles"),
             (2.08, "2  Weak reread with a copy", "+0 cycles"),
             (.73, "3  Strong read or atomic", "+163 cycles"))
    for i, (y, title, cost) in enumerate(cases):
        box(7.0, y, 6.7, 1.17, fill="#FAFCFE")
        text(7.18, y+.94, title, 11, weight="bold")
        text(13.5, y+.94, cost, 11, teal if i == 1 else purple, "bold", "right")
        ny = y+.35
        access_node(7.20, ny, .74, "SM B", blue, blue_fill)
        arrow((7.98, ny+.19), (8.40, ny+.19), blue)
        access_node(8.45, ny, 1.65,
                    ("B: no copy", "B: copy hit", "B: invalidate X")[i],
                    teal if i == 1 else purple, teal_fill if i == 1 else purple_fill)
        if i == 1:
            text(11.91, ny+.19, "No crossing penalty", 10.5, teal, "bold", "center")
            text(7.20, y+.13, "Reuse the local copy; it continues to occupy L2 capacity.", 9.5, MUTED)
        else:
            arrow((10.16, ny+.19), (11.47, ny+.19), purple)
            access_node(11.52, ny, 1.96, "A: home of X", blue, blue_fill)
            if i == 0:
                arrow((12.50, ny-.02), (9.27, ny-.02), purple,
                      connectionstyle="arc3,rad=-.12",
                      linestyle="--")
                text(10.88, y+.11, "64 B copy into B", 9.5, purple, ha="center",
                     bbox={"facecolor": "#FAFCFE", "edgecolor": "none", "pad": 1})
            else:
                text(7.20, y+.13, "Reach home and drop B's copy at 128 B line granularity.", 9.5, MUTED)

    text(.25, .15, "Simulator scope: data still uses the home slice; copies model latency and capacity, with a fixed crossing delay.",
         9.5, MUTED)
    fig.subplots_adjust(left=0, right=1, top=1, bottom=0)
    return fig


def port_pipeline_figure():
    """How a framework port is made and checked: the library's run, the bundle, the port's kernels, the runs."""
    fig, ax = plt.subplots(figsize=(14, 6.3))
    ax.set(xlim=(0, 14), ylim=(0, 6.3)); ax.axis("off")
    blue, teal, purple, amber = (COLORS[k] for k in ("BaM", "SwarmIO", "GIDS", "AGILE"))
    fills = {blue: "#F1F6FC", teal: "#F0FAF8", purple: "#F7F3FA", amber: "#FDF8EE", INK: "#FAFCFE"}

    def text(x, y, value, size=10, color=INK, weight="normal", ha="left", va="center", **kw):
        return ax.text(x, y, value, fontsize=size, color=color, weight=weight, ha=ha, va=va, **kw)

    def stage(x, color, title, body, note=None):
        ax.add_patch(FancyBboxPatch((x, 2.3), 3.0, 2.55, boxstyle="round,pad=0.02,rounding_size=0.10",
                                    facecolor=fills[color], edgecolor=color, linewidth=1.3))
        text(x+.18, 4.55, title, 11.5, color, "bold")
        text(x+.18, 4.2, body, 9.5, va="top", linespacing=1.45)
        if note:
            text(x+.18, 2.52, note, 8.8, MUTED)

    def arrow(a, b, color=MUTED, label=None, dy=.14, **kw):
        ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=12, color=color, linewidth=1.5,
                                     shrinkA=2, shrinkB=2, **kw))
        if label:
            text((a[0]+b[0])/2, (a[1]+b[1])/2+dy, label, 8.8, MUTED, ha="center")

    text(.25, 5.95, "Framework ports: from a library operation to a checked BaM workload", 18, weight="bold")
    text(.25, 5.55, "The library runs once, for reference; the port reproduces the operation's inputs, outputs and "
                    "storage reads in kernels BaM can serve.", 11, MUTED)

    stage(.25, purple, "1  Original library",
          "cuVS, cuDF, cuGraph, … at a\npinned version, through its\npublic API on the A100\n\n"
          "keeps its output; exports what\nthe port reuses (centroids,\nsampled IDs, partitions)",
          "fixtures only")
    stage(3.75, teal, "2  Bundle",
          "image.bin: the arrays that\nlive on storage\nin_*.bin: inputs kept in\nGPU memory\n"
          "params.txt: sizes, offsets\nexpected: the CPU reference",
          "reference: the kernels' operation order")
    stage(7.25, blue, "3  Port",
          "CUDA kernels redo the\noperation; storage arrays\nare read only through x[i]\n\n"
          "host side: declare · setup ·\npass · save, per case",
          "one source, two builds")
    stage(10.75, amber, "4  Runs",
          "A100 + GPU emulator:\nbam and direct mode\n\nSimulator: BaM's device\ncode and direct mode",
          "fixtures; 2, 8, 32 GiB on the A100")
    arrow((3.27, 3.58), (3.73, 3.58), purple)
    arrow((6.77, 3.58), (7.23, 3.58), teal)
    arrow((10.27, 3.58), (10.73, 3.58), blue)

    # the checks: every run against the CPU reference; the reference against the library's own output
    ax.add_patch(FancyBboxPatch((3.75, .55), 10.0, 1.15, boxstyle="round,pad=0.02,rounding_size=0.10",
                                facecolor=fills[INK], edgecolor="#C9D6E4", linewidth=1.2))
    text(3.95, 1.42, "Checks", 11.5, weight="bold")
    text(3.95, 1.05, "Every run: each saved pass's outputs equal the CPU reference bit for bit, at every input size.",
         9.8)
    text(3.95, .74, "Fixtures: the CPU reference agrees with the library's own output (same top-k ids, "
                    "distances within float error, …).", 9.8, MUTED)
    arrow((12.25, 2.28), (12.25, 1.72), amber)
    text(12.15, 2.0, "outputs", 8.8, MUTED, ha="right")
    ax.annotate("", xy=(3.73, .9), xytext=(1.75, 2.28),
                arrowprops={"arrowstyle": "-|>", "color": purple, "lw": 1.5, "linestyle": (0, (4, 3)),
                            "connectionstyle": "angle,angleA=-90,angleB=180,rad=8", "shrinkA": 2, "shrinkB": 2,
                            "mutation_scale": 12})
    text(1.85, 1.35, "library output", 8.8, MUTED)
    text(.25, .2, "Generated 2–32 GiB inputs have no library run: their references come from the CPU, in the "
                  "kernels' operation order.", 9.5, MUTED)
    fig.subplots_adjust(left=0, right=1, top=1, bottom=0)
    return fig


def its_figure():
    """One warp's diverged lanes over time, BaM's submission queue as the example: the post-dominator stack runs
    one path to its join, then the next; independent thread scheduling switches groups at yields and sleeps."""
    fig, ax = plt.subplots(figsize=(14, 6.6))
    ax.set(xlim=(0, 14), ylim=(0, 6.6)); ax.axis("off")
    blue, purple = COLORS["BaM"], COLORS["GIDS"]
    fills = {blue: "#DCE8F5", purple: "#ECE3F3"}
    idle = "#EEF1F4"

    def text(x, y, value, size=10, color=INK, weight="normal", ha="left", va="center", **kw):
        return ax.text(x, y, value, fontsize=size, color=color, weight=weight, ha=ha, va=va, **kw)

    def bar(x0, x1, y, color, label=None, h=.36, hatch=None):
        """A group issuing (its color), asleep (hatched) or waiting (grey) from x0 to x1 on its row."""
        face = fills.get(color, color) if not hatch else "white"
        ax.add_patch(FancyBboxPatch((x0, y-h/2), x1-x0, h, boxstyle="round,pad=0,rounding_size=0.05",
                                    facecolor=face, edgecolor=color if color in fills else "#C9D3DD",
                                    linewidth=1.1, hatch=hatch))
        if label:
            text((x0+x1)/2, y, label, 9, INK if color in fills else MUTED, ha="center")

    def yield_mark(x, y, color):
        ax.plot([x], [y+.29], marker="v", markersize=7, color=color, zorder=4)

    def barrier(x, y0, y1, label):
        ax.plot([x, x], [y0, y1], color=INK, linewidth=1.4, linestyle=(0, (4, 3)))
        text(x+.08, y1+.02, label, 9, INK, va="bottom")

    text(.25, 6.25, "Independent thread scheduling: the diverged lanes of one warp take turns", 18, weight="bold")
    text(.25, 5.85, "BaM's submission queue as the example: lane 0 holds the queue lock and moves the tail while "
                    "lanes 1–31 wait for their entries.", 11, MUTED)

    # Post-dominator stack: one path to its join, then the other; nobody overtakes
    text(.25, 5.3, "Post-dominator stack", 12, weight="bold")
    text(3.0, 5.3, "-gpgpu_simt_its 0: one path runs to the join, then the next; the lanes move together", 9.5,
         MUTED)
    ya, yb = 4.7, 4.15
    text(.25, ya, "lane 0", 10, blue, "bold")
    text(.25, yb, "lanes 1–31", 10, purple, "bold")
    bar(2.0, 7.0, ya, blue, "moves the tail over all 32 entries")
    bar(2.0, 7.0, yb, idle, "wait for lane 0's path to reach the join")
    bar(7.0, 7.9, yb, purple, "leave")
    bar(7.0, 7.9, ya, idle)
    barrier(7.9, yb-.28, ya+.28, "join")
    ax.add_patch(FancyBboxPatch((7.95, yb-.18), 5.75, ya-yb+.36, boxstyle="round,pad=0,rounding_size=0.05",
                                facecolor="#E4EBF2", edgecolor="#A9B7C6", linewidth=1.1))
    text(10.82, (ya+yb)/2, "all 32 lanes together: doorbell, completions, dequeue", 9, INK, ha="center")

    # Independent thread scheduling: groups alternate at yields; a sleeping group lets the other run
    text(.25, 3.45, "Independent thread scheduling", 12, weight="bold")
    text(4.05, 3.45, "-gpgpu_simt_its 1: one group issues until it yields, waits, sleeps or exits", 9.5, MUTED)
    ya, yb = 2.85, 2.3
    text(.25, ya, "lane 0", 10, blue, "bold")
    text(.25, yb, "lanes 1–31", 10, purple, "bold")
    bar(2.0, 2.55, yb, purple, "poll")
    yield_mark(2.55, yb, purple)
    bar(2.0, 2.55, ya, idle)
    bar(2.55, 4.15, ya, blue, "move the tail")
    yield_mark(4.15, ya, blue)
    bar(2.55, 4.15, yb, idle)
    bar(4.15, 4.7, yb, purple, "poll")
    bar(4.7, 6.75, yb, purple, "nanosleep", hatch="////")
    bar(4.15, 4.7, ya, idle)
    bar(4.7, 6.75, ya, blue, "move the tail")
    bar(6.75, 8.3, yb, purple, "entry done: go on")
    bar(6.75, 8.3, ya, idle)
    yield_mark(8.3, yb, purple)
    bar(8.3, 9.55, ya, blue, "finish, unlock")
    bar(8.3, 9.55, yb, idle)
    barrier(9.6, yb-.28, ya+.28, "convergence barrier")
    ax.add_patch(FancyBboxPatch((9.65, yb-.18), 4.05, ya-yb+.36, boxstyle="round,pad=0,rounding_size=0.05",
                                facecolor="#E4EBF2", edgecolor="#A9B7C6", linewidth=1.1))
    text(11.67, (ya+yb)/2, "merged once every member\narrived or left", 9, INK, ha="center", linespacing=1.3)
    text(2.0, 1.72, "Lanes 1–31 leave the lock loop as their own entries are done, while lane 0 is still in it: "
                    "diverged lanes can overtake each other.", 9.5, INK)

    # legend
    y = .95
    for x, color, hatch, label in ((.25, blue, None, "lane 0 issues"), (2.25, purple, None, "lanes 1–31 issue"),
                                   (4.55, purple, "////", "asleep (nanosleep): only its own group"),
                                   (8.3, idle, None, "not issuing")):
        bar(x, x+.45, y, color, h=.26, hatch=hatch)
        text(x+.55, y, label, 9.5)
    ax.plot([10.35], [y], marker="v", markersize=7, color=INK)
    text(10.5, y, "yield: a spinning loop's back edge", 9.5)
    text(.25, .38, "Schematic: real runs repeat these steps for every entry; the post-dominator stack is GPGPU-Sim's "
                   "default, independent thread scheduling the A100 configs'.", 9.5, MUTED)
    fig.subplots_adjust(left=0, right=1, top=1, bottom=0)
    return fig


def bam_direct_figure():
    """The framework ports' two modes: one kernel source, the read of a storage array behind an accessor."""
    fig, ax = plt.subplots(figsize=(14, 6.0))
    ax.set(xlim=(0, 14), ylim=(0, 6.0)); ax.axis("off")
    blue, teal, purple, amber = (COLORS[k] for k in ("BaM", "SwarmIO", "GIDS", "AGILE"))
    fills = {blue: "#F1F6FC", teal: "#F0FAF8", purple: "#F7F3FA", amber: "#FDF8EE"}

    def text(x, y, value, size=10, color=INK, weight="normal", ha="left", va="center", **kw):
        return ax.text(x, y, value, fontsize=size, color=color, weight=weight, ha=ha, va=va, **kw)

    def node(x, y, w, h, color, title, body=None):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.08",
                                    facecolor=fills[color], edgecolor=color, linewidth=1.2))
        if body:
            text(x+.15, y+h-.2, title, 10.5, color, "bold")
            text(x+.15, y+h-.4, body, 9.3, va="top", linespacing=1.35)
        else:
            text(x+w/2, y+h/2, title, 10.5, color, "bold", "center")

    def arrow(a, b, color=MUTED, label=None, dx=0, dy=.13, **kw):
        ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=12, color=color, linewidth=1.5,
                                     shrinkA=2, shrinkB=2, **kw))
        if label:
            text((a[0]+b[0])/2+dx, (a[1]+b[1])/2+dy, label, 9.3, color, ha="center")

    text(.25, 5.68, "Framework ports: one kernel, two ways to read a storage array", 18, weight="bold")
    text(.25, 5.28, "The kernel takes the accessor as a template argument, so bam and direct mode run the same code "
                    "and differ only in what x[i] does.", 11, MUTED)

    # one kernel source on the left; the accessor decides where a read goes
    ax.add_patch(FancyBboxPatch((.25, 1.05), 2.95, 3.75, boxstyle="round,pad=0.02,rounding_size=0.10",
                                facecolor="#FAFCFE", edgecolor="#C9D6E4", linewidth=1.2))
    text(.45, 4.48, "Port kernel", 12, weight="bold")
    text(.45, 4.12, "template <class A>\n__global__ void op(A x, ...) {\n  for (i in my items)\n    v = x[i];\n"
                    "  ...\n}", 9.6, va="top", family="DejaVu Sans Mono", linespacing=1.5)
    text(.45, 2.42, "A = Bam<T> or Direct<T>:\none source, both modes.\nOnly x[i] reads the array.", 9.5, MUTED,
         va="top", linespacing=1.4)
    arrow((3.22, 3.96), (3.55, 3.96), blue)
    arrow((3.22, 1.40), (3.55, 1.40), purple)

    # bam mode: the array is on the SSD and every read goes through BaM's page cache
    text(3.6, 4.62, "bam mode · Bam<T> · the array is on the SSD", 11.5, blue, "bold")
    node(3.6, 3.55, 2.7, .82, blue, "array_d_t<T>[i]", "lanes reading one 4 KiB page\nmake one request")
    node(6.75, 3.55, 2.7, .82, teal, "BaM page cache", "in GPU memory:\nlook the page up")
    node(9.9, 3.55, 3.8, .82, teal, "hit: read the cached page", "no storage access")
    arrow((6.3, 3.96), (6.75, 3.96), blue)
    arrow((9.45, 3.96), (9.9, 3.96), teal, "hit", dy=.16)
    node(6.75, 2.45, 2.7, .82, blue, "miss: an NVMe read", "the thread writes an SQ entry,\nrings the doorbell, polls the CQ")
    node(9.9, 2.45, 3.8, .82, amber, "SSD", "GPU-resident emulator on the A100,\nNVMe device model in the simulator")
    arrow((8.1, 3.55), (8.1, 3.27), blue, "miss", dx=.3, dy=0)
    arrow((9.45, 2.86), (9.9, 2.86), amber)
    arrow((11.8, 3.27), (11.8, 3.55), amber, "page into the cache, then read", dx=-1.25, dy=0)

    # direct mode: the host copied the whole array into GPU memory before the run
    text(3.6, 2.02, "direct mode · Direct<T> · the array is already in GPU memory", 11.5, purple, "bold")
    node(3.6, 1.05, 2.7, .7, purple, "p[i]", "one global load")
    node(6.75, 1.05, 6.95, .7, teal, "The whole array in GPU memory (HBM, L2)", "copied by the host before the run")
    arrow((6.3, 1.4), (6.75, 1.4), purple)

    text(.25, .55, "bam time ÷ direct time = what BaM's page cache and storage reads add to the same computation.",
         11, weight="bold")
    text(.25, .22, "BaM's cache is 64 MiB for the fixtures and 4 GiB for the 2–32 GiB inputs; direct runs need the "
                   "whole array in GPU memory.", 9.5, MUTED)
    fig.subplots_adjust(left=0, right=1, top=1, bottom=0)
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Fail if any generated SVG or MSE JSON is stale; do not write files")
    parser.add_argument("--preview-dir", type=Path, help="Optional PNG previews (not needed for GitHub)")
    args = parser.parse_args()
    outputs = {}
    figures = {
        "architecture": architecture(),
        "gpu_emulator": gpu_emulator_figure(),
        "l2_halves": l2_halves_figure(),
        "framework_port_pipeline": port_pipeline_figure(),
        "its_scheduling": its_figure(),
        "bam_direct_modes": bam_direct_figure(),
    }
    for name, fig in figures.items():
        buffer = io.BytesIO()
        fig.savefig(buffer, format="svg", metadata={"Date": None, "Creator": "GPU-init-Storage-sim docs/scripts/render_figures.py"})
        # Matplotlib emits trailing spaces in multi-line SVG path attributes.
        # Newlines preserve their token separation; trim for clean Git diffs.
        svg = b"\n".join(line.rstrip() for line in buffer.getvalue().splitlines()) + b"\n"
        outputs[DOCS / "figures" / f"{name}.svg"] = svg
        if args.preview_dir:
            args.preview_dir.mkdir(parents=True, exist_ok=True)
            fig.savefig(args.preview_dir / f"{name}.png", dpi=150)
        plt.close(fig)
    stale = []
    for path, content in outputs.items():
        if args.check:
            if not path.exists() or path.read_bytes() != content:
                stale.append(str(path.relative_to(ROOT)))
        else:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(content)
    if stale:
        parser.exit(1, "Stale generated documentation:\n" + "\n".join(stale) + "\n")
    print(f"PASS: {len(outputs)} architecture figures {'verified' if args.check else 'written'}.")


if __name__ == "__main__":
    main()
