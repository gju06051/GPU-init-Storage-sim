#!/usr/bin/env python3
"""Validate the integrated Stage 1 GIDS resource-lifetime schema."""

from __future__ import annotations

import csv
import sys
from pathlib import Path


def as_int(row: dict[str, str], key: str) -> int:
    value = row.get(key, "")
    if value == "":
        raise AssertionError(f"missing required field: {key}")
    return int(float(value))


def as_float(row: dict[str, str], key: str) -> float:
    value = row.get(key, "")
    if value == "":
        raise AssertionError(f"missing required field: {key}")
    return float(value)


def main() -> int:
    if len(sys.argv) != 2:
        print(f"usage: {Path(sys.argv[0]).name} SUMMARY.csv", file=sys.stderr)
        return 2
    summary = Path(sys.argv[1])
    with summary.open(newline="") as source:
        rows = list(csv.DictReader(source))
    if len(rows) != 1:
        raise AssertionError(f"expected one resource smoke row, found {len(rows)}")
    row = rows[0]
    if row.get("status") != "OK":
        raise AssertionError(f"resource smoke status is {row.get('status')!r}")

    created = as_int(row, "gids_total_transactions_created")
    completed = as_int(row, "gids_total_transactions_completed")
    inflight = as_int(row, "gids_total_transactions_inflight")
    if created <= 0 or completed != created or inflight != 0:
        raise AssertionError(
            f"transaction loop is not closed: {completed}/{created}, inflight={inflight}"
        )

    final_fields = (
        "gids_global_request_table_current",
        "gids_global_ldst_outstanding_current",
        "gids_global_retained_warps_current",
        "gids_global_retained_ctas_current",
        "gids_global_scoreboard_entries_current",
        "gids_global_storage_mshr_current",
        "gids_global_sq_occupancy_current",
        "gids_global_cq_occupancy_current",
        "gids_global_cid_occupancy_current",
        "gids_global_cache_metadata_busy_current",
    )
    leaks = {field: as_int(row, field) for field in final_fields}
    leaks = {field: value for field, value in leaks.items() if value != 0}
    if leaks:
        raise AssertionError(f"resource lifetime did not drain: {leaks}")

    positive_fields = (
        "gids_global_request_table_max",
        "gids_global_request_table_entry_cycles",
        "gids_global_dependency_request_cycles",
        "gids_global_ldst_outstanding_max",
        "gids_global_ldst_outstanding_entry_cycles",
        "gids_global_retained_warps_max",
        "gids_global_retained_warp_cycles",
        "gids_global_retained_ctas_max",
        "gids_global_retained_cta_cycles",
        "gids_global_retained_register_cycles",
        "gids_global_scoreboard_entries_max",
        "gids_global_scoreboard_entry_cycles",
        "gids_global_storage_inflight_entry_cycles",
        "gids_global_sq_occupancy_entry_cycles",
        "gids_global_cq_occupancy_entry_cycles",
        "gids_global_cid_occupancy_entry_cycles",
        "gids_global_storage_mshr_max",
        "gids_global_storage_mshr_entry_cycles",
        "gids_global_cache_metadata_resident_max",
        "gids_global_cache_metadata_resident_entry_cycles",
        "gids_global_cache_metadata_busy_max",
        "gids_global_cache_metadata_busy_entry_cycles",
    )
    for field in positive_fields:
        if as_int(row, field) <= 0:
            raise AssertionError(f"expected a positive measured value: {field}")

    request_cycles = as_int(row, "gids_global_request_table_entry_cycles")
    ldst_cycles = as_int(row, "gids_global_ldst_outstanding_entry_cycles")
    dependency_cycles = as_int(row, "gids_global_dependency_request_cycles")
    if request_cycles != ldst_cycles or dependency_cycles > request_cycles:
        raise AssertionError(
            "request/LDST/dependency lifetime accounting is inconsistent: "
            f"{request_cycles}/{ldst_cycles}/{dependency_cycles}"
        )
    if as_int(row, "gids_global_request_table_max") > created:
        raise AssertionError("request-table peak exceeds the number of transactions")
    for request_field, mshr_field in (
        ("gids_global_request_table_current", "gids_global_storage_mshr_current"),
        ("gids_global_request_table_max", "gids_global_storage_mshr_max"),
        (
            "gids_global_request_table_entry_cycles",
            "gids_global_storage_mshr_entry_cycles",
        ),
    ):
        if as_int(row, request_field) != as_int(row, mshr_field):
            raise AssertionError(
                f"storage-MSHR alias disagrees with request table: "
                f"{request_field}/{mshr_field}"
            )
    resident_current = as_int(row, "gids_global_cache_metadata_resident_current")
    resident_max = as_int(row, "gids_global_cache_metadata_resident_max")
    if resident_current <= 0 or resident_current > resident_max:
        raise AssertionError(
            "cache metadata resident occupancy is invalid: "
            f"current={resident_current}, max={resident_max}"
        )
    for field in (
        "analysis_gids_avg_outstanding_io",
        "analysis_gids_avg_sq_occupancy",
        "analysis_gids_avg_cq_occupancy",
        "analysis_gids_avg_cid_occupancy",
        "analysis_gids_avg_storage_mshr_occupancy",
        "analysis_gids_avg_cache_metadata_resident",
        "analysis_gids_avg_cache_metadata_busy",
    ):
        if as_float(row, field) <= 0.0:
            raise AssertionError(f"expected positive average occupancy: {field}")

    scheduler_samples = as_int(row, "scheduler_samples")
    scheduler_active_sum = as_int(row, "scheduler_active_warp_sum")
    scheduler_eligible_sum = as_int(row, "scheduler_eligible_warp_sum")
    scheduler_no_active = as_int(row, "scheduler_no_active_samples")
    scheduler_no_eligible = as_int(
        row, "scheduler_no_eligible_active_samples"
    )
    scheduler_issue_active = as_int(row, "scheduler_issue_active_samples")
    if scheduler_samples <= 0 or scheduler_active_sum <= 0 or scheduler_eligible_sum <= 0:
        raise AssertionError(
            "scheduler activity was not sampled: "
            f"samples={scheduler_samples}, active_sum={scheduler_active_sum}, "
            f"eligible_sum={scheduler_eligible_sum}"
        )
    if scheduler_no_active + scheduler_no_eligible > scheduler_samples:
        raise AssertionError("scheduler idle classes exceed the sample count")
    if scheduler_issue_active > scheduler_samples:
        raise AssertionError("scheduler issue-active count exceeds the sample count")
    if as_int(row, "scheduler_active_warp_max") <= 0:
        raise AssertionError("scheduler active-warp peak was not observed")
    if as_int(row, "scheduler_eligible_warp_max") <= 0:
        raise AssertionError("scheduler eligible-warp peak was not observed")

    scheduler_ratios = (
        "analysis_scheduler_no_active_rate",
        "analysis_scheduler_no_eligible_active_rate",
        "analysis_scheduler_issue_active_rate",
    )
    for field in scheduler_ratios:
        value = as_float(row, field)
        if value < 0.0 or value > 1.0:
            raise AssertionError(f"scheduler rate is outside [0, 1]: {field}={value}")
    expected_active_avg = scheduler_active_sum / scheduler_samples
    expected_eligible_avg = scheduler_eligible_sum / scheduler_samples
    if abs(
        as_float(row, "analysis_avg_active_warps_per_scheduler")
        - expected_active_avg
    ) > 1e-6:
        raise AssertionError("average active-warps derivation is inconsistent")
    if abs(
        as_float(row, "analysis_avg_eligible_warps_per_scheduler")
        - expected_eligible_avg
    ) > 1e-6:
        raise AssertionError("average eligible-warps derivation is inconsistent")

    latency_samples = as_int(row, "gids_global_transaction_latency_samples")
    latency_sum = as_int(row, "gids_global_transaction_latency_sum")
    latency_order = tuple(
        as_int(row, field)
        for field in (
            "gids_global_transaction_latency_min",
            "gids_global_transaction_latency_p50",
            "gids_global_transaction_latency_p90",
            "gids_global_transaction_latency_p99",
            "gids_global_transaction_latency_max",
        )
    )
    if latency_samples != completed or latency_sum <= 0:
        raise AssertionError(
            "GIDS transaction latency samples do not cover completions: "
            f"samples={latency_samples}, completed={completed}, sum={latency_sum}"
        )
    if latency_order[0] <= 0 or tuple(sorted(latency_order)) != latency_order:
        raise AssertionError(f"GIDS transaction latency quantiles are invalid: {latency_order}")
    expected_latency_avg = latency_sum / latency_samples
    if abs(
        as_float(row, "analysis_gids_global_transaction_latency_avg")
        - expected_latency_avg
    ) > 1e-6:
        raise AssertionError("GIDS transaction-latency average is inconsistent")

    print(
        "PASS: integrated Stage 1 resource/scheduler/latency accounting is "
        "nonzero, consistent, and cleanly drained."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
