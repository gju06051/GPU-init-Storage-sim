#!/usr/bin/env python3
"""Check relationship-level Stage 1 guards from GIDS, AGILE, and Helios."""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from pathlib import Path
from typing import Any


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--manifest",
        type=Path,
        default=Path(__file__).resolve().parents[1]
        / "calibration"
        / "stage1_research_manifest.json",
    )
    parser.add_argument("--output-csv", type=Path)
    args = parser.parse_args()

    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    guards: dict[str, Any] = manifest["research_guards"]
    calibration = manifest["calibration_rows"]
    failures: list[str] = []
    evidence: list[dict[str, str]] = []

    def record(guard: str, metric: str, observed: float, limit: str, ok: bool) -> None:
        evidence.append(
            {
                "guard": guard,
                "metric": metric,
                "observed": f"{observed:.9g}",
                "limit": limit,
                "status": "PASS" if ok else "FAIL",
            }
        )
        if not ok:
            failures.append(f"{guard}/{metric}: {observed:.9g} violates {limit}")

    saturation = guards["gids_saturation"]
    saturation_ratio = (
        saturation["measured_saturation_outstanding"]
        / saturation["paper_model_outstanding"]
    )
    record(
        "gids_saturation",
        "measured_to_paper_model_ratio",
        saturation_ratio,
        f"<= {saturation['max_measured_to_model_ratio']}",
        saturation_ratio <= saturation["max_measured_to_model_ratio"],
    )
    record(
        "gids_saturation",
        "target_fraction",
        saturation["target_fraction"],
        "== 0.95",
        math.isclose(saturation["target_fraction"], 0.95),
    )

    accumulator = guards["gids_accumulator"]
    for batch, before, after in zip(
        accumulator["batch_sizes"],
        accumulator["bam_gb_per_s"],
        accumulator["accumulator_gb_per_s"],
    ):
        speedup = after / before
        record(
            "gids_accumulator",
            f"batch_{batch}_speedup",
            speedup,
            "> 1 and <= device peak",
            speedup > 1.0 and after <= accumulator["two_ssd_peak_gb_per_s"],
        )

    window = guards["gids_window_buffer"]
    hit_gains = window["cache_hit_ratio_gain"]
    time_ratios = window["aggregation_time_ratio"]
    record(
        "gids_window_buffer",
        "hit_gain_monotonic",
        hit_gains[-1] - hit_gains[0],
        "> 0",
        all(b > a for a, b in zip(hit_gains, hit_gains[1:])),
    )
    record(
        "gids_window_buffer",
        "aggregation_cost_monotonic",
        time_ratios[-1] - time_ratios[0],
        ">= 0",
        all(b >= a for a, b in zip(time_ratios, time_ratios[1:])),
    )
    record(
        "gids_window_buffer",
        "minimum_depth16_speedup",
        min(window["depth_16_speedup"]),
        "> 1",
        min(window["depth_16_speedup"]) > 1.0,
    )

    scaling = guards["agile_storage_scaling"]
    for operation in ("read", "write"):
        bandwidths = scaling[f"{operation}_gb_per_s"]
        per_device = [
            bandwidth / devices
            for bandwidth, devices in zip(bandwidths, scaling["ssd_counts"])
        ]
        variation = (max(per_device) - min(per_device)) / min(per_device)
        record(
            "agile_storage_scaling",
            f"{operation}_per_device_variation",
            variation,
            f"<= {scaling['max_per_device_variation']}",
            variation <= scaling["max_per_device_variation"],
        )
        for devices, bandwidth in zip(scaling["ssd_counts"], bandwidths):
            row = calibration[
                f"agile_sc25_fig{'5' if operation == 'read' else '6'}_"
                f"{operation}_{devices}ssd_4kb"
            ]
            expected_miops = bandwidth * 1000.0 / row["request_bytes"]
            relative_error = abs(row["target_miops"] - expected_miops) / expected_miops
            record(
                "agile_storage_scaling",
                f"{operation}_{devices}ssd_decimal_bandwidth_conversion_error",
                relative_error,
                "<= 1e-12",
                relative_error <= 1e-12,
            )

    ctc = guards["agile_ctc"]
    ideal_overlap_speedup = 1.0 + ctc["peak_compute_to_communication_ratio"]
    record(
        "agile_ctc",
        "peak_async_speedup",
        ctc["peak_async_speedup"],
        f">= 1.8 and <= ideal {ideal_overlap_speedup}",
        1.8 <= ctc["peak_async_speedup"] <= ideal_overlap_speedup,
    )

    qp = guards["agile_qp_sensitivity"]
    speedups = qp["async_speedup_over_bam"]
    record(
        "agile_qp_sensitivity",
        "nondecreasing_speedup",
        min(b - a for a, b in zip(speedups, speedups[1:])),
        ">= 0",
        all(b >= a for a, b in zip(speedups, speedups[1:])),
    )
    plateau_delta = abs(speedups[-1] - speedups[-2])
    record(
        "agile_qp_sensitivity",
        "qp8_to_qp16_plateau_delta",
        plateau_delta,
        f"<= {qp['max_plateau_delta']}",
        plateau_delta <= qp["max_plateau_delta"],
    )

    registers = guards["agile_register_pressure"]
    for workload, bam, agile in zip(
        registers["workloads"],
        registers["bam_registers_per_thread"],
        registers["agile_registers_per_thread"],
    ):
        reduction = bam - agile
        record(
            "agile_register_pressure",
            f"{workload.lower().replace(' ', '_')}_reduction",
            reduction,
            "> 0 registers/thread",
            reduction > 0,
        )
    record(
        "agile_register_pressure",
        "service_kernel_registers_per_thread",
        registers["service_kernel_registers_per_thread"],
        "< minimum BaM application pressure",
        registers["service_kernel_registers_per_thread"]
        < min(registers["bam_registers_per_thread"]),
    )

    helios = guards["helios_io_resource_efficiency"]
    block_counts = helios["helios_thread_blocks"]
    utilizations = helios["helios_gpu_core_utilization"]
    record(
        "helios_io_resource_efficiency",
        "block_to_utilization_monotonic",
        min(b - a for a, b in zip(utilizations, utilizations[1:])),
        "> 0",
        all(b > a for a, b in zip(utilizations, utilizations[1:])),
    )
    low_resource_ratio = block_counts[0] / helios["gids_comparison_thread_blocks"]
    record(
        "helios_io_resource_efficiency",
        "low_resource_block_ratio_vs_gids",
        low_resource_ratio,
        f"<= {helios['max_low_resource_block_ratio']}",
        low_resource_ratio <= helios["max_low_resource_block_ratio"],
    )
    record(
        "helios_io_resource_efficiency",
        "gids_min_fraction_of_max_io_throughput",
        helios["gids_min_fraction_of_max_io_throughput"],
        "> 0 and <= 1",
        0.0 < helios["gids_min_fraction_of_max_io_throughput"] <= 1.0,
    )
    record(
        "helios_io_resource_efficiency",
        "pcie_saturation_ssd_count",
        helios["pcie4x16_saturation_ssds"],
        "<= maximum tested SSD count",
        helios["pcie4x16_saturation_ssds"] <= helios["maximum_tested_ssds"],
    )
    record(
        "helios_io_resource_efficiency",
        "cpu_cache_ssd_count_max_speedup",
        helios["cpu_cache_ssd_count_max_speedup"],
        "> 1",
        helios["cpu_cache_ssd_count_max_speedup"] > 1.0,
    )
    record(
        "helios_io_resource_efficiency",
        "cpu_cache_feature_dimension_max_speedup",
        helios["cpu_cache_feature_dimension_max_speedup"],
        "> 1",
        helios["cpu_cache_feature_dimension_max_speedup"] > 1.0,
    )

    if args.output_csv:
        args.output_csv.parent.mkdir(parents=True, exist_ok=True)
        with args.output_csv.open("w", newline="", encoding="utf-8") as output:
            writer = csv.DictWriter(
                output, fieldnames=("guard", "metric", "observed", "limit", "status")
            )
            writer.writeheader()
            writer.writerows(evidence)

    if failures:
        print("FAIL: Stage 1 research relationship guards")
        for failure in failures:
            print(f"- {failure}")
        return 1

    print(f"PASS: all {len(evidence)} Stage 1 research relationship guards passed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
