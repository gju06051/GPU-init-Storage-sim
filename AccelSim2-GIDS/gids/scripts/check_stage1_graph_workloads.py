#!/usr/bin/env python3
"""Validate clean, storage-backed small BFS and connected-components rows."""

from __future__ import annotations

import csv
import re
import sys
from pathlib import Path


EXPECTED = {
    "gids_stage1_bfs_small": {
        "mode": "frontier_bfs",
        "launches": 1,
        "accesses": 4096,
        "misses": 32,
        "hits": 4064,
        "request_peak": 32,
    },
    "gids_stage1_cc_small": {
        "mode": "connected_components",
        "launches": 2,
        "accesses": 16384,
        "misses": 64,
        "hits": 16320,
        "request_peak": 64,
    },
}
EXPECTED_STORAGE_BYTES = 32768
EXPECTED_CHECKSUM = "16896.000000"


def as_int(row: dict[str, str], key: str) -> int:
    value = row.get(key, "")
    if value == "":
        raise AssertionError(f"{row.get('benchmark')}: missing required field {key}")
    return int(float(value))


def expect(row: dict[str, str], key: str, expected: int) -> None:
    actual = as_int(row, key)
    if actual != expected:
        raise AssertionError(
            f"{row.get('benchmark')}: {key}={actual}, expected {expected}"
        )


def verify_stdout(row: dict[str, str], mode: str) -> None:
    config_path = Path(row.get("gpgpusim_config_run", ""))
    if not config_path.is_file():
        raise AssertionError(f"{row.get('benchmark')}: missing run config path")
    stdout_path = config_path.parent / "stdout.log"
    text = stdout_path.read_text(encoding="utf-8", errors="replace")
    pattern = re.compile(
        rf"gids_graph_embedding_proxy mode={re.escape(mode)} "
        rf"alloc=gids pattern=sequential .*"
        rf"record_bytes=512 storage_bytes={EXPECTED_STORAGE_BYTES} .*"
        rf"checksum={re.escape(EXPECTED_CHECKSUM)}"
    )
    if not pattern.search(text):
        raise AssertionError(
            f"{row.get('benchmark')}: expected semantic result line not found in "
            f"{stdout_path}"
        )
    if "GPGPU-Sim: *** exit detected ***" not in text:
        raise AssertionError(f"{row.get('benchmark')}: simulator exit marker missing")


def main() -> int:
    if len(sys.argv) != 2:
        print(f"usage: {Path(sys.argv[0]).name} SUMMARY.csv", file=sys.stderr)
        return 2
    with Path(sys.argv[1]).open(newline="") as source:
        rows = list(csv.DictReader(source))
    by_benchmark = {row.get("benchmark", ""): row for row in rows}
    if len(rows) != 2 or set(by_benchmark) != set(EXPECTED):
        raise AssertionError(
            f"expected exactly {sorted(EXPECTED)}; found {sorted(by_benchmark)}"
        )

    clean_fields = (
        "gids_total_transactions_inflight",
        "gids_global_request_table_current",
        "gids_global_ldst_outstanding_current",
        "gids_global_retained_warps_current",
        "gids_global_retained_ctas_current",
        "gids_global_scoreboard_entries_current",
        "gids_total_queue_full",
        "gids_total_backend_full",
    )
    for name, spec in EXPECTED.items():
        row = by_benchmark[name]
        if row.get("status") != "OK":
            raise AssertionError(f"{name}: status is {row.get('status')!r}")
        accesses = spec["accesses"]
        misses = spec["misses"]
        expect(row, "kernel_launches", spec["launches"])
        expect(row, "gids_storage_window_count", 1)
        expect(row, "gids_storage_window_bytes", EXPECTED_STORAGE_BYTES)
        expect(row, "gids_storage_window_matched_accesses", accesses)
        expect(row, "gids_storage_window_unmatched_accesses", 0)
        expect(row, "gids_storage_window_malformed_lines", 0)
        expect(row, "gids_total_accesses", accesses)
        expect(row, "gids_total_hits", spec["hits"])
        expect(row, "gids_total_misses", misses)
        expect(row, "gids_total_storage_read_completions", misses)
        expect(row, "gids_total_transactions_created", accesses)
        expect(row, "gids_total_transactions_completed", accesses)
        expect(row, "gids_global_request_table_max", spec["request_peak"])
        for field in clean_fields:
            expect(row, field, 0)
        verify_stdout(row, spec["mode"])

    print("PASS: small BFS and connected-components kernels use GIDS and drain cleanly.")
    for name, spec in EXPECTED.items():
        row = by_benchmark[name]
        print(
            f"  {spec['mode']}: launches={spec['launches']}, "
            f"accesses={spec['accesses']}, misses={spec['misses']}, "
            f"request_peak={spec['request_peak']}, sim_cycles={as_int(row, 'sim_cycles')}, "
            f"checksum={EXPECTED_CHECKSUM}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
