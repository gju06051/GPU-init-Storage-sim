#!/usr/bin/env python3
"""Run a tiny GIDS cache-slot replay redesign smoke.

This Milestone-0 smoke checks that storage-window global accesses are diverted
before the normal L1/L2 miss path, create GIDS transactions, and return through
the cache-slot replay accounting path without holding normal L2 MSHRs.
"""

from __future__ import annotations

import argparse
import csv
import subprocess
import sys
from pathlib import Path


def int_field(row: dict[str, str], key: str) -> int:
    value = row.get(key, "")
    if value == "":
        return 0
    return int(float(value))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--benchmark",
        default="gids_window_read_tiny",
        help="Small gids_malloc_array benchmark used for the semantic replay smoke.",
    )
    parser.add_argument("--max-cycle", type=int, default=100000)
    parser.add_argument("--timeout", type=int, default=120)
    parser.add_argument(
        "--out-dir",
        default="results/gids_cache_slot_replay_smoke",
        help="Output directory relative to the gids integration root unless absolute.",
    )
    parser.add_argument(
        "--skip-run",
        action="store_true",
        help="Only validate an existing summary.csv in --out-dir.",
    )
    args = parser.parse_args()

    script_dir = Path(__file__).resolve().parent
    matrix = script_dir / "run_fixed_backend_matrix.py"
    out_dir = Path(args.out_dir)
    if not out_dir.is_absolute():
        out_dir = script_dir.parent / out_dir

    if not args.skip_run:
        cmd = [
            sys.executable,
            str(matrix),
            "--backend",
            "gids",
            "--gids-base-backend",
            "native",
            "--gids-architecture-mode",
            "native",
            "--preset",
            "accelsim_gids_micro",
            "--benchmarks",
            args.benchmark,
            "--latencies",
            "20",
            "--queue-limits",
            "8",
            "--config-variant",
            "a100_1stack",
            "--a100-l2-8mb",
            "--max-cycle",
            str(args.max_cycle),
            "--timeout",
            str(args.timeout),
            "--jobs",
            "1",
            "--summary-check-mode",
            "bounded",
            "--completion-driven-gids-drain",
            "on",
            "--gids-cache-capacity",
            "16384",
            "--gids-page-size",
            "4096",
            "--gids-num-queues",
            "4",
            "--gids-storage-window-file",
            "auto",
            "--gids-dram-cache-path",
            "native",
            "--gids-dram-cache-native-req-bytes",
            "128",
            "--gids-control-path",
            "native",
            "--gids-control-native-req-bytes",
            "32",
            "--gids-target-miops",
            "40",
            "--gids-target-unit-bytes",
            "512",
            "--gids-sched-instances",
            "8",
            "--gids-swarmio-io-unit-bytes",
            "512",
            "--gids-swarmio-service-units",
            "4",
            "--gids-swarmio-workers-per-service-unit",
            "1",
            "--gids-sq-doorbell-cycles",
            "2",
            "--gids-cq-poll-cycles",
            "3",
            "--gids-intercept-path",
            "pre_l2_pseudo_op",
            "--gids-completion-path",
            "cache_slot_replay",
            "--out-dir",
            str(out_dir),
        ]
        subprocess.run(cmd, cwd=script_dir.parent, check=True)

    summary = out_dir / "summary.csv"
    if not summary.exists():
        print(f"missing summary: {summary}", file=sys.stderr)
        return 2

    with summary.open(newline="") as fp:
        rows = list(csv.DictReader(fp))
    if not rows:
        print(f"empty summary: {summary}", file=sys.stderr)
        return 2
    row = rows[0]

    checks = {
        "gids_total_transactions_created": int_field(row, "gids_total_transactions_created"),
        "gids_total_transactions_completed": int_field(row, "gids_total_transactions_completed"),
        "gids_total_transactions_legacy_l2_bridge": int_field(row, "gids_total_transactions_legacy_l2_bridge"),
        "gids_total_pre_l2_pseudo_ops": int_field(row, "gids_total_pre_l2_pseudo_ops"),
        "gids_total_cache_slot_replay_requests": int_field(row, "gids_total_cache_slot_replay_requests"),
        "gids_total_cache_slot_replay_bytes": int_field(row, "gids_total_cache_slot_replay_bytes"),
        "gids_total_cache_slot_replay_return_annotations": int_field(row, "gids_total_cache_slot_replay_return_annotations"),
        "gids_total_cache_slot_replay_return_chunks": int_field(row, "gids_total_cache_slot_replay_return_chunks"),
        "gids_total_cache_slot_replay_return_bytes": int_field(row, "gids_total_cache_slot_replay_return_bytes"),
        "gids_total_cross_page_requests": int_field(row, "gids_total_cross_page_requests"),
        "gids_total_cache_slot_replay_completions": int_field(row, "gids_total_cache_slot_replay_completions"),
        "gids_total_shader_replay_ldst_instructions": int_field(row, "gids_total_shader_replay_ldst_instructions"),
        "gids_total_dram_cache_native_read_requests": int_field(row, "gids_total_dram_cache_native_read_requests"),
        "gids_total_shader_completion_tokens": int_field(row, "gids_total_shader_completion_tokens"),
        "gids_total_original_mem_fetch_completions": int_field(row, "gids_total_original_mem_fetch_completions"),
        "gids_total_normal_l2_mshr_held_cycles_by_gids": int_field(row, "gids_total_normal_l2_mshr_held_cycles_by_gids"),
    }
    failures: list[str] = []
    if checks["gids_total_transactions_created"] <= 0:
        failures.append("no GIDS transactions were created")
    if checks["gids_total_transactions_completed"] != checks["gids_total_transactions_created"]:
        failures.append("transaction completion count does not match creation count")
    if checks["gids_total_transactions_legacy_l2_bridge"] != 0:
        failures.append("legacy L2 bridge should be bypassed in pre-L2 mode")
    if checks["gids_total_pre_l2_pseudo_ops"] <= 0:
        failures.append("pre-L2 pseudo-op accounting did not fire")
    if checks["gids_total_cache_slot_replay_requests"] <= 0:
        failures.append("cache-slot replay target accounting did not fire")
    if checks["gids_total_cache_slot_replay_return_annotations"] <= 0:
        failures.append("cache-slot replay return annotation did not fire")
    if checks["gids_total_cache_slot_replay_return_chunks"] != checks["gids_total_cache_slot_replay_requests"]:
        failures.append("cache-slot replay return chunks should match replay requests")
    if checks["gids_total_cache_slot_replay_return_bytes"] != checks["gids_total_cache_slot_replay_bytes"]:
        failures.append("cache-slot replay return bytes should match replay bytes")
    if checks["gids_total_cross_page_requests"] != 0:
        failures.append("GIDS cache-slot replay smoke should not contain cross-page requests")
    if checks["gids_total_cache_slot_replay_completions"] != checks["gids_total_cache_slot_replay_requests"]:
        failures.append("cache-slot replay completions should match replay requests")
    if checks["gids_total_shader_replay_ldst_instructions"] != checks["gids_total_cache_slot_replay_requests"]:
        failures.append("cache-slot replay should consume one modeled shader LD/ST issue per replay")
    if checks["gids_total_dram_cache_native_read_requests"] < checks["gids_total_cache_slot_replay_requests"]:
        failures.append("cache-slot replay did not issue enough native HBM reads")
    if checks["gids_total_shader_completion_tokens"] <= 0:
        failures.append("shader completion token accounting did not fire")
    if checks["gids_total_shader_completion_tokens"] != checks["gids_total_transactions_completed"]:
        failures.append("shader completion tokens should match completed GIDS transactions")
    if checks["gids_total_original_mem_fetch_completions"] != checks["gids_total_shader_completion_tokens"]:
        failures.append("legacy original mem_fetch completion alias should match shader completion tokens")
    if checks["gids_total_normal_l2_mshr_held_cycles_by_gids"] != 0:
        failures.append("GIDS still held normal L2/MSHR cycles")

    for key, value in checks.items():
        print(f"{key}={value}")
    if failures:
        for failure in failures:
            print(f"FAIL: {failure}", file=sys.stderr)
        return 1
    print("PASS: pre-L2 cache-slot replay smoke")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
