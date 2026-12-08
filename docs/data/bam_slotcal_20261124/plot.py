"""Render verified GPU 2 and GPU-init-Storage-sim calibration measurements."""
from pathlib import Path
import csv

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

DIR = Path(__file__).resolve().parent
TEAL, VIOLET, GOLD = "#087e84", "#5144a0", "#d77824"


def read(name):
    with (DIR / name).open() as source:
        return list(csv.DictReader(source))


def main():
    errors = read("array_errors.csv")
    stages = read("page_stages.csv")
    seq = read("sequential/summary.csv")
    stock = {
        (int(r["ssds"]), int(r["slots"])): r for r in errors if r["arm"] == "current"
    }
    page = {(int(r["ssds"]), r["arm"]): r for r in stages}
    fig, axes = plt.subplots(2, 2, figsize=(11.6, 8), layout="constrained")
    for ax in axes.flat:
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", alpha=0.16)
        ax.set_axisbelow(True)
    caps = [64, 128, 256]
    x = np.arange(3)
    for n, symbol, line in [(1, "o", "-"), (4, "s", "--")]:
        for col, key, ref, label in [
            (0, "hw_us", "sim_us", "Kernel time (µs)"),
            (1, "hw_slot_attempts", "attempts", "Slot inspections per fill"),
        ]:
            ax = axes[0, col]
            for k, platform, c in [(key, "A100", TEAL), (ref, "GPU-init-Storage-sim", VIOLET)]:
                y = [float(stock[n, cap][k]) / (256 if col == 1 else 1) for cap in caps]
                ax.plot(
                    x,
                    y,
                    marker=symbol,
                    linestyle=line,
                    color=c,
                    lw=1.9,
                    ms=6,
                    label=f"{platform}, {n} SSD",
                )
            ax.set_xticks(x, caps)
            ax.set_xlabel("BaM cache slots (4 KiB per slot)")
            ax.set_ylabel(label)
    axes[0, 0].set_title("A   array · original kernel", loc="left", fontweight="bold")
    axes[0, 1].set_title(
        "B   array · 256 unique page fills", loc="left", fontweight="bold"
    )
    retained = [
        r
        for r in read("native/native_runs.csv")
        if r["arm"] == "stock" and r["retained"] == "1"
    ]
    for cap_idx, cap in enumerate(caps):
        for n in (1, 4):
            sample = [
                float(r["kernel_us"])
                for r in retained
                if int(r["slots"]) == cap and int(r["ssds"]) == n
            ]
            axes[0, 0].vlines(
                cap_idx, min(sample), max(sample), color=TEAL, alpha=0.55, lw=1.2
            )
            axes[0, 0].scatter(
                [cap_idx] * len(sample), sample, color=TEAL, alpha=0.45, s=9
            )
    axes[0, 0].legend(frameon=False, fontsize=8, ncols=2)
    axes[0, 1].set_yscale("log")
    axes[0, 1].set_yticks(
        [1, 2, 5, 10, 20, 50, 100, 200], ["1", "2", "5", "10", "20", "50", "100", "200"]
    )
    row = axes[1, 0]
    keys = [
        "search_p50_us",
        "alloc_to_first_fetch_p50_us",
        "primary_device_p50_us",
        "post_to_valid_p50_us",
        "last_group_release_p50_us",
    ]
    x = np.arange(len(keys))
    for i, (arm, name, c) in enumerate(
        [("times", "A100", TEAL), ("sim_times", "GPU-init-Storage-sim", VIOLET)]
    ):
        vals = [float(page[1, arm][k]) for k in keys]
        row.bar(x + (i - 0.5) * 0.38, vals, width=0.38, label=name, color=c)
    row.set_xticks(
        x,
        [
            "Find\nslot",
            "Slot to\nfetch",
            "Fetch to\nCQ post",
            "CQ post\nto VALID",
            "VALID to\nlast release",
        ],
        fontsize=8,
    )
    row.set_ylabel("Per-page median (µs)")
    row.set_title(
        "C   array · 1 SSD, 64 slots, matched probes",
        loc="left",
        fontweight="bold",
        fontsize=11,
    )
    row.legend(frameon=False, fontsize=8)
    ax = axes[1, 1]
    x = np.arange(2)
    for i, (model, platform, c) in enumerate(
        [
            ("current", "A100", TEAL),
            ("current", "Existing", VIOLET),
            ("phase", "COPY option", GOLD),
        ]
    ):
        vals = []
        for app in ("reduction", "scan"):
            rec = next(
                r
                for r in seq
                if r["workload"] == app and r["ssds"] == "4" and r["model"] == model
            )
            vals.append(float(rec["hardware_new_ring_us" if i == 0 else "sim_us"]))
        ax.bar(x + (i - 1) * 0.24, vals, width=0.23, color=c, label=platform)
    ax.set_xticks(x, ["reduction", "scan"])
    ax.set_ylabel("Kernel time (µs)")
    ax.set_title(
        "D   COPY workloads · 4 SSDs", loc="left", fontweight="bold", fontsize=11
    )
    ax.legend(frameon=False, fontsize=8)
    fig.savefig(DIR / "calibration.png", dpi=170)
    plt.close(fig)


if __name__ == "__main__":
    main()
