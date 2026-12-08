"""Compare full stock array kernel runs on the A100 and GPU-init-Storage-sim."""
import csv
import statistics
from pathlib import Path

HERE = Path(__file__).resolve().parent
LOOKUPS = 4096
PAGES = 256
CLOCK_MHZ = 1410


def read(path):
    with path.open() as src:
        return list(csv.DictReader(src))


def write(path, rows):
    with path.open("w") as out:
        writer = csv.DictWriter(out, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def measured(row):
    return str(row["kept"]).lower() in ("1", "true", "yes")


def command_window(rows):
    intervals = sorted((int(r["fetch_ps"]), int(r["post_ps"])) for r in rows)
    start = end = intervals[0][0]
    gaps = 0
    for fetch, post in intervals:
        if post < fetch:
            raise ValueError("NVMe completion precedes fetch")
        gaps += max(0, fetch - end)
        end = max(end, post)
    return (end - start) / 1e6, gaps / 1e6


def comparisons():
    hardware = read(HERE / "native/runs.csv")
    large = read(HERE / "simulator/results.csv")
    small = read(HERE.parent / "bam_slotcal_20261124/array_errors.csv")
    results = []
    for scale in (1, 24):
        for n in (1, 4):
            hw = [
                r
                for r in hardware
                if int(r["scale"]) == scale and int(r["ssds"]) == n and measured(r)
            ]
            if not hw:
                raise ValueError(
                    f"No retained A100 measurement for scale={scale}, SSDs={n}"
                )

            def median(key):
                return statistics.median(float(r[key]) for r in hw)

            if scale == 1:
                (r,) = [
                    r
                    for r in small
                    if r["arm"] == "current"
                    and r["slots"] == "64"
                    and int(r["ssds"]) == n
                ]
                cycles, primary, auxiliary, attempts = (
                    int(r[k]) for k in ("cycles", "primary", "secondary", "attempts")
                )
            else:
                (r,) = [r for r in large if int(r["ssds"]) == n]
                cycles, primary, auxiliary, attempts = (
                    int(r[k])
                    for k in (
                        "kernel_cycles",
                        "primary_4k",
                        "aux_512b",
                        "slot_attempts",
                    )
                )
                if (
                    int(r["unique_global_pages"]) != scale * PAGES
                    or int(r["completed_ctas"]) != 64 * scale
                ):
                    raise ValueError("Incomplete simulator run")
            model = cycles / CLOCK_MHZ
            actual = median("kernel_us")
            times = [float(r["kernel_us"]) for r in hw]
            results.append(
                dict(
                    scale=scale,
                    ssds=n,
                    lookups=scale * LOOKUPS,
                    unique_input_pages=scale * PAGES,
                    cache_slots=64,
                    grid_ctas=64 * scale,
                    gpu_kept=len(hw),
                    gpu_kernel_us=actual,
                    gpu_kept_min_us=min(times),
                    gpu_kept_max_us=max(times),
                    model_cycles=cycles,
                    model_us=model,
                    model_minus_gpu_us=model - actual,
                    error_pct=100 * (model / actual - 1),
                    gpu_primary_4k=median("primary"),
                    model_primary_4k=primary,
                    gpu_completed=median("completed"),
                    model_completed=primary + auxiliary,
                    gpu_slot_attempts=median("attempts"),
                    model_slot_attempts=attempts,
                )
            )
            row = results[-1]
            row.update(gpu_fetch_post_span_us=None, model_fetch_post_span_us=None,
                       gpu_no_live_command_us=None, model_no_live_command_us=None)
            runs = HERE.parents[2] / "AccelSim2-GIDS/gids/results"
            if scale == 1:
                traced = runs / "bam_slotcal_20261124/control/passive/stock" / str(n)
            else:
                traced = runs / HERE.name / "sim" / str(n)
            with (traced / "nvme.tsv").open() as src:
                commands = list(csv.DictReader(src, delimiter="\t"))
            if len(commands) != primary + auxiliary:
                raise ValueError(f"Incomplete NVMe timestamps for {n} SSDs")
            span, gaps = command_window(commands)
            row.update(model_fetch_post_span_us=span, model_no_live_command_us=gaps)
            if all(int(r["ring_omitted"]) == 0 for r in hw):
                row.update(gpu_fetch_post_span_us=median("first_fetch_last_post_us"),
                           gpu_no_live_command_us=median("no_live_command_us"))
    return results


def ratios(rows):
    keyed = {(r["scale"], r["ssds"]): r for r in rows}
    results = []
    for op, x, y in [
        ("size_growth_at_1ssd", (24, 1), (1, 1)),
        ("size_growth_at_4ssd", (24, 4), (1, 4)),
        ("ssd_speedup_at_1x", (1, 1), (1, 4)),
        ("ssd_speedup_at_24x", (24, 1), (24, 4)),
    ]:
        a, b = keyed[x], keyed[y]
        g = a["gpu_kernel_us"] / b["gpu_kernel_us"]
        s = a["model_cycles"] / b["model_cycles"]
        results.append(
            dict(
                comparison=op,
                gpu_time_ratio=g,
                model_time_ratio=s,
                ratio_error_pct=100 * (s / g - 1),
            )
        )
    return results


def plot(rows):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    chart, axes = plt.subplots(1, 2, figsize=(9, 4.4), layout="constrained")
    for ax, n in zip(axes, (1, 4)):
        cells = sorted((r for r in rows if r["ssds"] == n), key=lambda r: r["scale"])
        for i, r in enumerate(cells):
            ms = r["gpu_kernel_us"] / 1000
            ax.bar(
                i - 0.18,
                ms,
                0.34,
                color="#087e84",
                label="A100 emulator" if i == 0 else None,
            )
            ax.errorbar(
                i - 0.18,
                ms,
                yerr=[
                    [(r["gpu_kernel_us"] - r["gpu_kept_min_us"]) / 1000],
                    [(r["gpu_kept_max_us"] - r["gpu_kernel_us"]) / 1000],
                ],
                fmt="none",
                capsize=3,
                color="#224047",
            )
            ax.bar(
                i + 0.18,
                r["model_us"] / 1000,
                0.34,
                color="#594aa6",
                label="GPU-init-Storage-sim" if i == 0 else None,
            )
        ax.set_yscale("log")
        ax.set_xticks([0, 1], ["1×", "24×"])
        ax.set_ylabel("App kernel time (ms, log scale)")
        ax.set_title(f"{n} emulated SSD" + ("s" if n != 1 else ""))
        ax.grid(axis="y", alpha=0.16)
        ax.set_axisbelow(True)
        ax.spines[["right", "top"]].set_visible(False)
    axes[0].legend(frameon=False)
    chart.savefig(HERE / "timing.png", dpi=170)
    plt.close(chart)


if __name__ == "__main__":
    table = comparisons()
    write(HERE / "comparison.csv", table)
    write(HERE / "scaling.csv", ratios(table))
    plot(table)
