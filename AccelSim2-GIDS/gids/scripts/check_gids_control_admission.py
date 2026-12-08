#!/usr/bin/env python3
"""Check finite native-control admission and clean drain in one summary row."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path


def as_int(row: dict[str, str], key: str) -> int:
    value = row.get(key, "")
    if value == "":
        raise AssertionError(f"missing required field: {key}")
    return int(float(value))


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("summary", type=Path)
    parser.add_argument("--depth", type=int, required=True)
    args = parser.parse_args()
    if args.depth <= 0:
        parser.error("--depth must be positive")

    with args.summary.open(newline="") as source:
        rows = list(csv.DictReader(source))
    if len(rows) != 1:
        raise AssertionError(f"expected exactly one row, found {len(rows)}")
    row = rows[0]
    if row.get("status") != "OK":
        raise AssertionError(f"row status is {row.get('status')!r}")

    requests = as_int(row, "gids_total_control_memory_requests")
    completions = as_int(row, "gids_total_control_native_completions")
    full = as_int(row, "gids_total_control_memory_full")
    pending = as_int(row, "gids_total_control_memory_pending")
    peak = as_int(row, "gids_max_control_memory_pending")
    if requests <= args.depth:
        raise AssertionError(
            f"test did not oversubscribe depth {args.depth}: requests={requests}"
        )
    if full <= 0:
        raise AssertionError("finite admission never reported a full event")
    if peak <= 0 or peak > args.depth:
        raise AssertionError(
            f"control occupancy escaped [1, {args.depth}]: peak={peak}"
        )
    if pending != 0:
        raise AssertionError(f"control admission did not drain: pending={pending}")
    for key in (
        "gids_total_control_admission_waiting",
        "gids_total_control_pre_admission",
        "gids_total_control_pre_admission_timed",
        "gids_total_control_live_events",
    ):
        value = as_int(row, key)
        if value != 0:
            raise AssertionError(f"control event state did not drain: {key}={value}")
    if completions != requests:
        raise AssertionError(
            f"control requests were lost or double-counted: "
            f"requests={requests}, completions={completions}"
        )

    created = as_int(row, "gids_total_transactions_created")
    completed = as_int(row, "gids_total_transactions_completed")
    inflight = as_int(row, "gids_total_transactions_inflight")
    if completed != created or inflight != 0:
        raise AssertionError(
            f"transaction drain failed: created={created}, "
            f"completed={completed}, inflight={inflight}"
        )

    print(
        "PASS: finite control admission preserved requests and cleanly drained "
        f"(depth={args.depth}, peak={peak}, waits={full}, requests={requests})."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
