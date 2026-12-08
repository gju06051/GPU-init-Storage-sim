#!/usr/bin/env python3
"""Run tiny L2-on GIDS reuse/eviction semantic checks."""

from __future__ import annotations

import argparse
import csv
import subprocess
import sys
from pathlib import Path


def int_field(row: dict[str, str], key: str) -> int:
    value = row.get(key, "")
    if value == "" or value is None:
        return 0
    return int(float(value))


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--out-dir",
        default="results/gids_l2_reuse_smoke",
        help="Output directory relative to the gids integration root unless absolute.",
    )
    parser.add_argument("--timeout", type=int, default=120)
    parser.add_argument("--max-cycle", type=int, default=100000)
    args = parser.parse_args()

    script_dir = Path(__file__).resolve().parent
    out_dir = Path(args.out_dir)
    if not out_dir.is_absolute():
        out_dir = script_dir.parent / out_dir

    cmd = [
        sys.executable,
        str(script_dir / "run_fixed_backend_matrix.py"),
        "--backend",
        "gids",
        "--gids-base-backend",
        "native",
        "--gids-architecture-mode",
        "native",
        "--preset",
        "accelsim_gids_micro",
        "--benchmarks",
        "gids_same_page_reuse_tiny,gids_slot_reuse_eviction_tiny",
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
        "4096",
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
        rows = {row["benchmark"]: row for row in csv.DictReader(fp)}

    failures: list[str] = []
    for bench in ("gids_same_page_reuse_tiny", "gids_slot_reuse_eviction_tiny"):
        row = rows.get(bench)
        if row is None:
            failures.append(f"{bench}: missing summary row")
            continue
        if row.get("status") != "OK":
            failures.append(f"{bench}: status={row.get('status')}")
        created = int_field(row, "gids_total_transactions_created")
        completed = int_field(row, "gids_total_transactions_completed")
        replay_req = int_field(row, "gids_total_cache_slot_replay_requests")
        replay_done = int_field(row, "gids_total_cache_slot_replay_completions")
        native_reads = int_field(row, "gids_total_dram_cache_native_read_requests")
        hbm_fills = int_field(row, "gids_total_hbm_fill_requests")
        l2_inv_req = int_field(
            row, "gids_total_cache_slot_l2_invalidation_requests"
        )
        l2_inv_lines = int_field(row, "gids_total_cache_slot_l2_invalidation_lines")
        legacy = int_field(row, "gids_total_transactions_legacy_l2_bridge")
        held = int_field(row, "gids_total_normal_l2_mshr_held_cycles_by_gids")
        if created <= 0:
            failures.append(f"{bench}: no transactions")
        if completed != created:
            failures.append(f"{bench}: completed {completed} != created {created}")
        if replay_req != created or replay_done != replay_req:
            failures.append(
                f"{bench}: replay req/done {replay_req}/{replay_done} != transactions {created}"
            )
        if native_reads < replay_req:
            failures.append(f"{bench}: native HBM reads {native_reads} < replay {replay_req}")
        if l2_inv_req < hbm_fills:
            failures.append(
                f"{bench}: cache-slot L2 invalidate requests {l2_inv_req} < fills {hbm_fills}"
            )
        if hbm_fills > 0 and l2_inv_lines < l2_inv_req:
            failures.append(
                f"{bench}: cache-slot L2 invalidate lines {l2_inv_lines} < requests {l2_inv_req}"
            )
        if legacy != 0:
            failures.append(f"{bench}: legacy L2 bridge count {legacy} != 0")
        if held != 0:
            failures.append(f"{bench}: normal L2/MSHR held cycles {held} != 0")

    same = rows.get("gids_same_page_reuse_tiny")
    if same is not None:
        if int_field(same, "gids_total_hits") < 1:
            failures.append("same-page row should produce at least one software-cache hit")
        if int_field(same, "gids_total_storage_read_requests") != 1:
            failures.append("same-page row should issue exactly one storage read")

    evict = rows.get("gids_slot_reuse_eviction_tiny")
    if evict is not None:
        if int_field(evict, "gids_total_evictions") < 1:
            failures.append("one-slot reuse row should evict at least one page")
        if int_field(evict, "gids_total_storage_read_requests") < 2:
            failures.append("one-slot reuse row should issue multiple storage reads")

    for bench, row in rows.items():
        print(
            f"{bench}: status={row.get('status')} accesses={row.get('gids_total_accesses')} "
            f"hits={row.get('gids_total_hits')} misses={row.get('gids_total_misses')} "
            f"evictions={row.get('gids_total_evictions')} "
            f"storage_reads={row.get('gids_total_storage_read_requests')} "
            f"replay={row.get('gids_total_cache_slot_replay_requests')}/"
            f"{row.get('gids_total_cache_slot_replay_completions')} "
            f"l2_inv={row.get('gids_total_cache_slot_l2_invalidation_requests')}/"
            f"{row.get('gids_total_cache_slot_l2_invalidation_lines')}/"
            f"{row.get('gids_total_cache_slot_l2_invalidation_hits')} "
            f"legacy_l2={row.get('gids_total_transactions_legacy_l2_bridge')} "
            f"mshr_held={row.get('gids_total_normal_l2_mshr_held_cycles_by_gids')}"
        )

    if failures:
        for failure in failures:
            print(f"FAIL: {failure}", file=sys.stderr)
        return 1
    print("PASS: L2-on GIDS reuse/eviction smoke")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
