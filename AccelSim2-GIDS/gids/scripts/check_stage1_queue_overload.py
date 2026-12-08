#!/usr/bin/env python3
"""Validate the integrated Stage 1 GPU-to-GIDS queue-overload row."""

from __future__ import annotations

import csv
import sys
from pathlib import Path


BENCHMARK = "gids_scada_stage1_mlp64"
EXPECTED_REQUESTS = 64
EXPECTED_DEPTH = 4


def as_int(row: dict[str, str], key: str) -> int:
    value = row.get(key, "")
    if value == "":
        raise AssertionError(f"missing required field: {key}")
    return int(float(value))


def expect(row: dict[str, str], key: str, expected: int) -> None:
    actual = as_int(row, key)
    if actual != expected:
        raise AssertionError(f"{key}={actual}, expected {expected}")


def main() -> int:
    if len(sys.argv) != 2:
        print(f"usage: {Path(sys.argv[0]).name} SUMMARY.csv", file=sys.stderr)
        return 2
    with Path(sys.argv[1]).open(newline="") as source:
        rows = list(csv.DictReader(source))
    if len(rows) != 1 or rows[0].get("benchmark") != BENCHMARK:
        raise AssertionError(f"expected exactly one {BENCHMARK} row")
    row = rows[0]
    if row.get("status") != "OK":
        raise AssertionError(f"row status is {row.get('status')!r}")

    for field in (
        "gids_total_accesses",
        "gids_storage_window_matched_accesses",
        "gids_total_storage_read_completions",
        "gids_total_storage_unit_ops",
        "gids_total_transactions_created",
        "gids_total_transactions_completed",
    ):
        expect(row, field, EXPECTED_REQUESTS)
    for field in (
        "gids_storage_window_unmatched_accesses",
        "gids_storage_window_malformed_lines",
        "gids_total_transactions_inflight",
        "gids_global_request_table_current",
        "gids_global_ldst_outstanding_current",
        "gids_global_retained_warps_current",
        "gids_global_retained_ctas_current",
        "gids_global_scoreboard_entries_current",
    ):
        expect(row, field, 0)

    for field in (
        "gids_config_storage_queue_depth",
        "gids_config_sq_depth",
        "gids_config_cq_depth",
        "gids_max_storage_queue_depth",
        "gids_max_sq_global_occupancy",
        "gids_max_cq_global_occupancy",
        "gids_max_cid_global_occupancy",
    ):
        expect(row, field, EXPECTED_DEPTH)

    positive = (
        "gids_total_backend_full",
        "gids_total_queue_full",
        "gids_total_sq_full",
        "gids_total_cq_full",
        "gids_total_cid_full",
        "gids_total_bam_queue_admission_wait_events",
        "gids_total_bam_queue_admission_wait_cycles",
        "analysis_gids_storage_queue_wait_cycles",
        "analysis_gids_storage_queue_full_events",
        "analysis_gids_storage_request_generation_stall_cycles",
    )
    for field in positive:
        if as_int(row, field) <= 0:
            raise AssertionError(f"expected positive integrated overload evidence: {field}")

    peak_requests = as_int(row, "gids_global_request_table_max")
    if peak_requests <= EXPECTED_DEPTH:
        raise AssertionError(
            f"GPU request-table peak {peak_requests} did not exceed QD{EXPECTED_DEPTH}"
        )
    wait_cycles = as_int(row, "gids_total_bam_queue_admission_wait_cycles")
    derived_wait_cycles = as_int(row, "analysis_gids_storage_queue_wait_cycles")
    if derived_wait_cycles != wait_cycles:
        raise AssertionError(
            "derived queue-wait taxonomy disagrees with BaM admission lifetime"
        )

    print("PASS: integrated Stage 1 QD4 overload is observable and cleanly drained.")
    print(
        f"  request-table peak={peak_requests}, storage/SQ/CQ/CID depth={EXPECTED_DEPTH}"
    )
    print(
        "  admission: "
        f"events={as_int(row, 'gids_total_bam_queue_admission_wait_events')}, "
        f"cycles={wait_cycles}, backend_full={as_int(row, 'gids_total_backend_full')}"
    )
    print(
        "  full events: "
        f"SQ={as_int(row, 'gids_total_sq_full')}, "
        f"CQ={as_int(row, 'gids_total_cq_full')}, "
        f"CID={as_int(row, 'gids_total_cid_full')}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
