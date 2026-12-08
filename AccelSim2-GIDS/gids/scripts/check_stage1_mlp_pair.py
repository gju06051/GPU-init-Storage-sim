#!/usr/bin/env python3
"""Validate the integrated Stage 1 serialized-versus-MLP GPU pair."""

from __future__ import annotations

import csv
import sys
from pathlib import Path


SERIAL = "gids_scada_stage1_serial_64"
MLP = "gids_scada_stage1_mlp64"
EXPECTED_REQUESTS = 64


def as_int(row: dict[str, str], key: str) -> int:
    value = row.get(key, "")
    if value == "":
        raise AssertionError(f"{row.get('benchmark')}: missing required field {key}")
    return int(float(value))


def require_equal(row: dict[str, str], key: str, expected: int) -> None:
    actual = as_int(row, key)
    if actual != expected:
        raise AssertionError(
            f"{row.get('benchmark')}: {key}={actual}, expected {expected}"
        )


def main() -> int:
    if len(sys.argv) != 2:
        print(f"usage: {Path(sys.argv[0]).name} SUMMARY.csv", file=sys.stderr)
        return 2

    summary = Path(sys.argv[1])
    with summary.open(newline="") as source:
        rows = list(csv.DictReader(source))
    by_benchmark = {row.get("benchmark", ""): row for row in rows}
    if set(by_benchmark) != {SERIAL, MLP} or len(rows) != 2:
        raise AssertionError(
            f"expected exactly {SERIAL} and {MLP}; found {sorted(by_benchmark)}"
        )
    serial = by_benchmark[SERIAL]
    mlp = by_benchmark[MLP]

    clean_fields = (
        "gids_total_transactions_inflight",
        "gids_global_request_table_current",
        "gids_global_ldst_outstanding_current",
        "gids_global_retained_warps_current",
        "gids_global_retained_ctas_current",
        "gids_global_scoreboard_entries_current",
    )
    exact_request_fields = (
        "gids_total_accesses",
        "gids_storage_window_matched_accesses",
        "gids_total_storage_read_completions",
        "gids_total_storage_unit_ops",
        "gids_total_transactions_created",
        "gids_total_transactions_completed",
    )
    for row in (serial, mlp):
        name = row["benchmark"]
        if row.get("status") != "OK":
            raise AssertionError(f"{name}: status is {row.get('status')!r}")
        require_equal(row, "kernel_launches", 1)
        require_equal(row, "gids_storage_window_count", 1)
        require_equal(row, "gids_storage_window_unmatched_accesses", 0)
        require_equal(row, "gids_storage_window_malformed_lines", 0)
        for field in exact_request_fields:
            require_equal(row, field, EXPECTED_REQUESTS)
        for field in clean_fields:
            require_equal(row, field, 0)

    serial_peak = as_int(serial, "gids_global_request_table_max")
    mlp_peak = as_int(mlp, "gids_global_request_table_max")
    if serial_peak != 1:
        raise AssertionError(f"serialized request-table peak is {serial_peak}, expected 1")
    if mlp_peak < 32 or mlp_peak <= serial_peak:
        raise AssertionError(
            f"high-MLP request-table peak {mlp_peak} does not expose enough parallelism"
        )
    if as_int(serial, "gids_global_ldst_outstanding_max") != serial_peak:
        raise AssertionError("serialized LDST peak does not match request-table peak")
    if as_int(mlp, "gids_global_ldst_outstanding_max") != mlp_peak:
        raise AssertionError("high-MLP LDST peak does not match request-table peak")

    serial_cycles = as_int(serial, "sim_cycles")
    mlp_cycles = as_int(mlp, "sim_cycles")
    if serial_cycles <= 0 or mlp_cycles <= 0:
        raise AssertionError("simulated cycles must be positive")
    speedup = serial_cycles / mlp_cycles
    if speedup < 8.0:
        raise AssertionError(f"MLP cycle speedup is only {speedup:.3f}x")

    serial_request_lifetime = (
        as_int(serial, "gids_global_request_table_entry_cycles")
        / EXPECTED_REQUESTS
    )
    mlp_request_lifetime = (
        as_int(mlp, "gids_global_request_table_entry_cycles")
        / EXPECTED_REQUESTS
    )
    lifetime_ratio = mlp_request_lifetime / serial_request_lifetime
    if not 0.5 <= lifetime_ratio <= 2.0:
        raise AssertionError(
            "per-request lifetime changed too much between equal-work rows: "
            f"ratio={lifetime_ratio:.3f}"
        )

    serial_warp_cycles = as_int(serial, "gids_global_retained_warp_cycles")
    mlp_warp_cycles = as_int(mlp, "gids_global_retained_warp_cycles")
    if serial_warp_cycles <= mlp_warp_cycles * 8:
        raise AssertionError(
            "serialized physical-warp retention is not materially longer than MLP"
        )

    print("PASS: integrated Stage 1 serialized-versus-MLP pair is clean and causal.")
    print(
        f"  equal work: {EXPECTED_REQUESTS} registered cold accesses and completions per row"
    )
    print(f"  request-table peak: serialized={serial_peak}, mlp={mlp_peak}")
    print(
        f"  sim cycles: serialized={serial_cycles}, mlp={mlp_cycles}, "
        f"speedup={speedup:.3f}x"
    )
    print(
        "  request lifetime/access: "
        f"serialized={serial_request_lifetime:.3f}, "
        f"mlp={mlp_request_lifetime:.3f}, ratio={lifetime_ratio:.3f}"
    )
    print(
        f"  retained warp-cycles: serialized={serial_warp_cycles}, "
        f"mlp={mlp_warp_cycles}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
