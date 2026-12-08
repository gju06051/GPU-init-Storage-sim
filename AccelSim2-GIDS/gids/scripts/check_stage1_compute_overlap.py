#!/usr/bin/env python3
"""Validate equal-I/O baseline and compute-overlap Stage 1 GPU rows."""

from __future__ import annotations

import csv
import re
import sys
from pathlib import Path


BASE = "gids_scada_stage1_overlap_base64"
OVERLAP = "gids_scada_stage1_overlap_compute64"
REQUESTS = 64


def integer(row: dict[str, str], key: str) -> int:
    value = row.get(key, "")
    if value == "":
        raise AssertionError(f"{row.get('benchmark')}: missing {key}")
    return int(float(value))


def expect(row: dict[str, str], key: str, expected: int) -> None:
    actual = integer(row, key)
    if actual != expected:
        raise AssertionError(
            f"{row.get('benchmark')}: {key}={actual}, expected {expected}"
        )


def verify_semantic_line(row: dict[str, str], iterations: int) -> None:
    config = Path(row.get("gpgpusim_config_run", ""))
    stdout = config.parent / "stdout.log"
    text = stdout.read_text(encoding="utf-8", errors="replace")
    pattern = re.compile(
        rf"gids_scada_random_read_proxy mode=read alloc=gids .*"
        rf"threads=64 reads_per_thread=1 passes=1 burst_loads=4 "
        rf"compute_iterations={iterations} .*requests=64"
    )
    if not pattern.search(text):
        raise AssertionError(
            f"{row.get('benchmark')}: compute-overlap semantic line is missing"
        )


def main() -> int:
    if len(sys.argv) != 2:
        print(f"usage: {Path(sys.argv[0]).name} SUMMARY.csv", file=sys.stderr)
        return 2
    with Path(sys.argv[1]).open(newline="", encoding="utf-8") as source:
        rows = list(csv.DictReader(source))
    by_name = {row.get("benchmark", ""): row for row in rows}
    if len(rows) != 2 or set(by_name) != {BASE, OVERLAP}:
        raise AssertionError(f"expected exactly {BASE} and {OVERLAP}")
    base = by_name[BASE]
    overlap = by_name[OVERLAP]

    for row, iterations in ((base, 0), (overlap, 64)):
        if row.get("status") != "OK":
            raise AssertionError(f"{row['benchmark']}: status is not OK")
        for key in (
            "gids_total_accesses",
            "gids_storage_window_matched_accesses",
            "gids_total_storage_read_completions",
            "gids_total_transactions_created",
            "gids_total_transactions_completed",
        ):
            expect(row, key, REQUESTS)
        for key in (
            "gids_storage_window_unmatched_accesses",
            "gids_total_transactions_inflight",
            "gids_global_request_table_current",
            "gids_global_ldst_outstanding_current",
            "gids_global_retained_warps_current",
            "gids_global_retained_ctas_current",
            "gids_global_scoreboard_entries_current",
            "gids_global_sq_occupancy_current",
            "gids_global_cq_occupancy_current",
            "gids_global_cid_occupancy_current",
            "gids_global_cache_metadata_busy_current",
        ):
            expect(row, key, 0)
        expect(row, "gids_global_request_table_max", REQUESTS)
        verify_semantic_line(row, iterations)

    if integer(base, "sim_cycles") != integer(overlap, "sim_cycles"):
        raise AssertionError(
            "independent arithmetic did not fit under the equal-I/O latency window"
        )
    if integer(base, "gids_global_transaction_latency_sum") != integer(
        overlap, "gids_global_transaction_latency_sum"
    ):
        raise AssertionError("equal-I/O transaction lifetimes changed")
    base_insn = integer(base, "sim_insn")
    overlap_insn = integer(overlap, "sim_insn")
    base_issue = integer(base, "scheduler_issue_active_samples")
    overlap_issue = integer(overlap, "scheduler_issue_active_samples")
    base_eligible = integer(base, "scheduler_eligible_warp_sum")
    overlap_eligible = integer(overlap, "scheduler_eligible_warp_sum")
    if overlap_insn < base_insn * 4:
        raise AssertionError("overlap row did not execute enough independent work")
    if overlap_issue < base_issue * 4 or overlap_eligible < base_eligible * 4:
        raise AssertionError("independent work was not visible to warp scheduling")
    if integer(overlap, "scheduler_no_eligible_active_samples") >= integer(
        base, "scheduler_no_eligible_active_samples"
    ):
        raise AssertionError("compute overlap did not reduce no-eligible samples")

    print("PASS: integrated Stage 1 compute work overlaps the equal GIDS I/O window.")
    print(
        f"  equal I/O: {REQUESTS} accesses, "
        f"cycles={integer(base, 'sim_cycles')}, "
        f"transaction-latency-sum={integer(base, 'gids_global_transaction_latency_sum')}"
    )
    print(
        f"  instructions: base={base_insn}, overlap={overlap_insn}; "
        f"issue-active samples: base={base_issue}, overlap={overlap_issue}"
    )
    print(
        "  no-eligible-active samples: "
        f"base={integer(base, 'scheduler_no_eligible_active_samples')}, "
        f"overlap={integer(overlap, 'scheduler_no_eligible_active_samples')}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
