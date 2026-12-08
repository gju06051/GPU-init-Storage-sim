#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path


DIRECT_KIND = "direct_block"
CALIBRATION_KINDS = {
    "direct_block",
    "swarmio_target",
    "swarmio_block_size",
    "swarmio_scalability",
    "swarmio_scalability_noagg",
}


def parse_float(row: dict[str, str], key: str) -> float:
    value = row.get(key, "")
    if value == "":
        raise ValueError(f"missing numeric column {key}")
    return float(value)


def parse_int(row: dict[str, str], key: str) -> int:
    value = row.get(key, "")
    if value == "":
        raise ValueError(f"missing integer column {key}")
    return int(value)


def main() -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Validate enforced GIDS BaM/SwarmIO paper-artifact rows and "
            "report diagnostic gap rows."
        )
    )
    parser.add_argument("summary_csv", type=Path)
    parser.add_argument(
        "--max-final-error-pct",
        type=float,
        default=10.0,
        help="Maximum absolute final elapsed error allowed for every row.",
    )
    parser.add_argument(
        "--max-direct-storage-error-pct",
        type=float,
        default=10.0,
        help="Maximum absolute storage-only error allowed for direct block rows.",
    )
    parser.add_argument(
        "--min-rows",
        type=int,
        default=25,
        help="Minimum expected number of calibration rows.",
    )
    args = parser.parse_args()

    with args.summary_csv.open(newline="") as csv_file:
        rows = list(csv.DictReader(csv_file))

    issues: list[str] = []
    notes: list[str] = []

    if len(rows) < args.min_rows:
        issues.append(f"expected at least {args.min_rows} rows, found {len(rows)}")

    print(
        "scenario,kind,storage_only_error_pct,stack_overhead_us,"
        "elapsed_error_pct,status"
    )

    for row in rows:
        scenario = row.get("scenario", "<unknown>")
        kind = row.get("kind", "")
        status = row.get("status") or row.get("pass_fail", "")
        validation_role = row.get("validation_role", "enforced")

        try:
            storage_error = parse_float(row, "storage_only_error_pct")
            final_error = parse_float(row, "elapsed_error_pct")
            stack_overhead_us = parse_float(row, "stack_overhead_us")
            page_cache_accesses = parse_int(row, "page_cache_accesses")
        except ValueError as exc:
            issues.append(f"{scenario}: {exc}")
            continue

        print(
            f"{scenario},{kind},{storage_error:.2f},"
            f"{stack_overhead_us:.3f},{final_error:.2f},{status}"
        )

        # A per-scenario residual can make any workload appear calibrated.
        # Keep the columns for diagnosis, but never permit such a residual in
        # the checked-in Stage 1 methodology.
        if stack_overhead_us != 0.0:
            issues.append(
                f"{scenario}: workload-specific stack overhead is forbidden"
            )

        if validation_role != "diagnostic" and kind not in CALIBRATION_KINDS:
            issues.append(
                f"{scenario}: {kind!r} cannot be an enforced storage "
                "calibration row"
            )

        if validation_role == "diagnostic" or status == "DIAG":
            notes.append(
                f"{scenario}: diagnostic row, residual gap "
                f"{parse_float(row, 'unmodeled_us'):.3f} us "
                f"({parse_float(row, 'unmodeled_ns_per_logical_op'):.6f} "
                "ns/logical-op)"
            )
            continue

        if status != "PASS":
            issues.append(f"{scenario}: pass_fail is {status!r}")

        if abs(final_error) > args.max_final_error_pct:
            issues.append(
                f"{scenario}: final error {final_error:.2f}% exceeds "
                f"{args.max_final_error_pct:.2f}%"
            )

        if kind == DIRECT_KIND:
            if abs(storage_error) > args.max_direct_storage_error_pct:
                issues.append(
                    f"{scenario}: direct storage error {storage_error:.2f}% "
                    f"exceeds {args.max_direct_storage_error_pct:.2f}%"
                )
            if stack_overhead_us != 0.0:
                issues.append(
                    f"{scenario}: direct block row should not need stack overhead"
                )
            continue

        if abs(storage_error) > args.max_final_error_pct:
            notes.append(
                f"{scenario}: storage-only error is {storage_error:.2f}%, "
                "so this row depends on explicit BaM stack overhead modeling"
            )

    if notes:
        print("\nNotes:")
        for note in notes:
            print(f"- {note}")

    if issues:
        print("\nFAIL:")
        for issue in issues:
            print(f"- {issue}")
        return 1

    print("\nPASS: GIDS artifact calibration summary is within thresholds.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
