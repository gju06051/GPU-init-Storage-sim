#!/usr/bin/env python3
"""Machine-checkable Stage 1 trend gate for standalone GIDS components."""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path


REQUIRED_ROWS = {
    "serialized_random_mlp1",
    "high_mlp_random_64",
    "latency_10us_target5m",
    "latency_40us_target5m",
    "target_2p5m",
    "target_10m",
    "queue_overload_qd4_submit8",
    "repeated_working_set_fit",
    "sequential_working_set_thrash",
    "stride4_reuse",
    "uniform_random",
    "hot_cold_90_10",
}


def number(row: dict[str, str], key: str) -> float:
    value = row.get(key, "")
    if value == "":
        raise ValueError(f"{row.get('scenario', '<unknown>')}: missing {key}")
    return float(value)


def ratio(numerator: float, denominator: float) -> float:
    return numerator / denominator if denominator else 0.0


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("summary_csv", type=Path)
    args = parser.parse_args()

    with args.summary_csv.open(newline="", encoding="utf-8") as csv_file:
        rows = {row["scenario"]: row for row in csv.DictReader(csv_file)}

    failures: list[str] = []
    missing = sorted(REQUIRED_ROWS - rows.keys())
    if missing:
        failures.append(f"missing rows: {', '.join(missing)}")

    if failures:
        print("FAIL: " + "; ".join(failures))
        return 1

    for name, row in rows.items():
        if row.get("kind") == "overload":
            continue
        accepted = number(row, "accepted")
        completed = number(row, "completed")
        if accepted != completed:
            failures.append(f"{name}: accepted {accepted:g} != completed {completed:g}")

    serialized = rows["serialized_random_mlp1"]
    high_mlp = rows["high_mlp_random_64"]
    mlp_speedup = ratio(
        number(serialized, "elapsed_cycles"), number(high_mlp, "elapsed_cycles")
    )
    if mlp_speedup < 4.0:
        failures.append(f"MLP speedup {mlp_speedup:.3f} is below 4x")

    latency_10 = number(rows["latency_10us_target5m"], "completion_window_miops")
    latency_40 = number(rows["latency_40us_target5m"], "completion_window_miops")
    throughput_delta = abs(latency_10 - latency_40) / max(latency_10, latency_40)
    if throughput_delta > 0.02:
        failures.append(
            "same-IOPS rows changed steady throughput by "
            f"{throughput_delta * 100.0:.3f}%"
        )
    if number(rows["latency_40us_target5m"], "elapsed_cycles") <= number(
        rows["latency_10us_target5m"], "elapsed_cycles"
    ):
        failures.append("higher base latency did not increase whole-run time")

    target_2p5 = number(rows["target_2p5m"], "completion_window_miops")
    target_10 = number(rows["target_10m"], "completion_window_miops")
    if ratio(target_10, target_2p5) < 3.5:
        failures.append("10-MIOPS row did not scale at least 3.5x over 2.5 MIOPS")
    for target, measured, label in (
        (2.5, target_2p5, "target_2p5m"),
        (10.0, target_10, "target_10m"),
    ):
        error = abs(measured - target) / target
        if error > 0.03:
            failures.append(f"{label}: completion throughput error {error * 100:.2f}%")

    overload = rows["queue_overload_qd4_submit8"]
    if number(overload, "queue_full_rejections") <= 0:
        failures.append("overload row did not observe queue-full rejection")
    if number(overload, "sq_occupancy_max") != 4:
        failures.append("overload row did not reach, or exceeded, QD=4")

    repeated = rows["repeated_working_set_fit"]
    thrash = rows["sequential_working_set_thrash"]
    stride = rows["stride4_reuse"]
    random = rows["uniform_random"]
    hot_cold = rows["hot_cold_90_10"]
    if number(repeated, "cache_hit_rate") < 0.70:
        failures.append("repeated fitting working set did not achieve >=70% hits")
    if number(thrash, "cache_hit_rate") > 0.05:
        failures.append("sequential oversized working set did not thrash")
    if number(stride, "cache_hit_rate") <= number(random, "cache_hit_rate"):
        failures.append("stride reuse did not outperform uniform random")
    if number(hot_cold, "cache_hit_rate") < 0.75:
        failures.append("90/10 hot-cold pattern did not retain locality")

    for name in (
        "repeated_working_set_fit",
        "sequential_working_set_thrash",
        "stride4_reuse",
        "uniform_random",
        "hot_cold_90_10",
    ):
        row = rows[name]
        if number(row, "cache_misses") != number(row, "storage_requests"):
            failures.append(f"{name}: misses do not match storage traffic")

    p_rows = [row for row in rows.values() if row.get("kind") in {"stream", "overload"}]
    for row in p_rows:
        p50 = number(row, "p50_latency")
        p90 = number(row, "p90_latency")
        p99 = number(row, "p99_latency")
        if not p50 <= p90 <= p99:
            failures.append(f"{row['scenario']}: latency percentiles are not monotonic")

    print(
        "metric,value\n"
        f"serialized_vs_high_mlp_speedup,{mlp_speedup:.6f}\n"
        f"same_iops_throughput_delta_pct,{throughput_delta * 100.0:.6f}\n"
        f"target_2p5m_measured_miops,{target_2p5:.6f}\n"
        f"target_10m_measured_miops,{target_10:.6f}\n"
        f"target_scaling_ratio,{ratio(target_10, target_2p5):.6f}"
    )

    if failures:
        print("\nFAIL:")
        for failure in failures:
            print(f"- {failure}")
        return 1

    print("\nPASS: Stage 1 component trends satisfy all requirements.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
