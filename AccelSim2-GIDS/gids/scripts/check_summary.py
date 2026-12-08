#!/usr/bin/env python3
"""Post-run quality gate for AccelSim-native GIDS summary.csv files."""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable


SEVERITY_ORDER = {"P0": 0, "P1": 1, "P2": 2, "INFO": 3}
GOOD_STATUS = {"OK"}
BOUNDED_STATUS = {"MAX_CYCLE_OK", "TIMEBOX_OK"}


@dataclass(frozen=True)
class Issue:
    severity: str
    check: str
    benchmark: str
    message: str
    value: str = ""


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Check AccelSim-native GIDS summary.csv files for failed rows, "
            "completion gaps, undrained global resources, zero-request rows, "
            "and partition imbalance."
        )
    )
    parser.add_argument(
        "paths",
        nargs="+",
        type=Path,
        help="summary.csv files or result directories containing summary.csv",
    )
    parser.add_argument(
        "--mode",
        choices=("auto", "bounded", "unbounded"),
        default="auto",
        help=(
            "How to interpret MAX_CYCLE_OK/completion gaps. In auto mode, "
            "rows with max_cycle_hit=1 or status=MAX_CYCLE_OK are treated as bounded."
        ),
    )
    parser.add_argument(
        "--expected-partitions",
        type=int,
        default=None,
        help="Expected AccelSim backend partitions for rows using a modeled backend.",
    )
    parser.add_argument(
        "--min-requests",
        type=float,
        default=1.0,
        help="Minimum total read+write backend requests before a row is nonzero.",
    )
    parser.add_argument(
        "--cv-warn",
        type=float,
        default=1.0,
        help="Warn when partition/channel coefficient of variation exceeds this value.",
    )
    parser.add_argument(
        "--cv-p0",
        type=float,
        default=3.0,
        help="Escalate partition/channel coefficient of variation to P0 at this value.",
    )
    parser.add_argument(
        "--min-cv-requests",
        type=float,
        default=100000.0,
        help="Only check CV thresholds when the row has at least this many read requests.",
    )
    parser.add_argument(
        "--max-share-warn",
        type=float,
        default=0.25,
        help="Warn when one partition receives at least this share of accepted reads.",
    )
    parser.add_argument(
        "--reject-ratio-warn",
        type=float,
        default=1.0,
        help="Warn when rejected/accepted request ratio exceeds this value.",
    )
    parser.add_argument(
        "--details",
        type=int,
        default=8,
        help="Maximum issue examples to print per severity and check.",
    )
    parser.add_argument(
        "--fail-on",
        choices=("P0", "P1", "P2", "never"),
        default="P0",
        help="Exit nonzero if any issue at or above this severity is found.",
    )
    parser.add_argument(
        "--json-out",
        type=Path,
        default=None,
        help="Optional path to write a machine-readable JSON report.",
    )
    return parser.parse_args()


def resolve_summary_paths(paths: Iterable[Path]) -> list[Path]:
    resolved: list[Path] = []
    for path in paths:
        candidate = path
        if candidate.is_dir():
            candidate = candidate / "summary.csv"
        if not candidate.exists():
            raise FileNotFoundError(f"summary.csv not found: {candidate}")
        resolved.append(candidate)
    return resolved


def read_rows(path: Path) -> tuple[list[dict[str, str]], list[str]]:
    with path.open(newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        rows = list(reader)
        fields = list(reader.fieldnames or [])
    return rows, fields


def get(row: dict[str, str], key: str) -> str:
    return (row.get(key) or "").strip()


def as_float(row: dict[str, str], key: str) -> float | None:
    text = get(row, key)
    if not text:
        return None
    try:
        value = float(text)
    except ValueError:
        return None
    if math.isnan(value) or math.isinf(value):
        return None
    return value


def as_int(row: dict[str, str], key: str) -> int | None:
    value = as_float(row, key)
    if value is None:
        return None
    return int(value)


def is_truthy(row: dict[str, str], key: str) -> bool:
    text = get(row, key).lower()
    return text in {"1", "true", "yes", "on"}


def final_sim_stats_present(row: dict[str, str]) -> bool:
    flag = get(row, "final_sim_stats_present")
    if flag:
        return is_truthy(row, "final_sim_stats_present")
    return (
        as_float(row, "gpu_sim_cycle") is not None
        or as_float(row, "sim_cycles") is not None
        or as_float(row, "tot_sim_cycles") is not None
    )


def gids_runtime_stats_present(row: dict[str, str]) -> bool:
    flag = get(row, "gids_runtime_stats_present")
    if flag:
        return is_truthy(row, "gids_runtime_stats_present")
    return any(
        get(row, key) != ""
        for key in (
            "gids_active_partitions",
            "gids_total_accesses",
            "gids_total_storage_read_requests",
            "gids_total_direct_io_read_requests",
            "gids_total_control_memory_requests",
        )
    )


def row_name(row: dict[str, str]) -> str:
    bench = get(row, "benchmark") or "<unknown>"
    latency = get(row, "latency")
    queue = get(row, "queue_limit")
    variant = get(row, "config_variant")
    suffix = []
    if variant:
        suffix.append(variant)
    if latency:
        suffix.append(f"lat{latency}")
    if queue:
        suffix.append(f"q{queue}")
    if suffix:
        return f"{bench} ({', '.join(suffix)})"
    return bench


def is_bounded(row: dict[str, str], mode: str) -> bool:
    if mode == "bounded":
        return True
    if mode == "unbounded":
        return False
    return get(row, "status") in BOUNDED_STATUS or is_truthy(row, "max_cycle_hit")


def is_wall_timeboxed(row: dict[str, str]) -> bool:
    return is_truthy(row, "timed_out") or get(row, "status") == "TIMEBOX_OK"


def completion_gap_severity(row: dict[str, str], bounded: bool) -> str:
    if is_wall_timeboxed(row):
        return "P2"
    return "P1" if bounded else "P0"


def total_requests(row: dict[str, str]) -> float:
    backend_reads = as_float(row, "backend_total_accepted_reads") or 0.0
    backend_writes = as_float(row, "backend_total_accepted_writes") or 0.0
    return backend_reads + backend_writes


def read_requests(row: dict[str, str]) -> float:
    return as_float(row, "backend_total_accepted_reads") or 0.0


def gids_path_known_inactive(row: dict[str, str]) -> bool:
    """Return true when a GIDS row explicitly reports no storage-backed traffic."""
    active = as_float(row, "analysis_gids_path_active")
    return active is not None and active <= 0.0


def add_issue(
    issues: list[Issue],
    severity: str,
    check: str,
    row: dict[str, str],
    message: str,
    value: str | float | int | None = "",
) -> None:
    value_text = "" if value is None else str(value)
    issues.append(Issue(severity, check, row_name(row), message, value_text))


def check_row(
    row: dict[str, str],
    fields: set[str],
    args: argparse.Namespace,
    issues: list[Issue],
) -> None:
    status = get(row, "status")
    backend = get(row, "backend")
    bounded = is_bounded(row, args.mode)
    has_final_stats = final_sim_stats_present(row)
    has_gids_stats = gids_runtime_stats_present(row)

    if not status:
        add_issue(issues, "P0", "status", row, "missing status")
    elif status in GOOD_STATUS:
        pass
    elif status in BOUNDED_STATUS:
        severity = "P2" if args.mode == "bounded" else "P1"
        add_issue(
            issues,
            severity,
            "bounded",
            row,
            "bounded max-cycle row; completion gaps may be stop-condition artifacts",
            status,
        )
    else:
        add_issue(issues, "P0", "status", row, "row did not complete cleanly", status)

    if backend not in {"fixed", "gids"}:
        return

    if not final_sim_stats_present(row):
        severity = "P2" if bounded else "P1"
        add_issue(
            issues,
            severity,
            "final-stats",
            row,
            "row has no final gpu_sim_cycle/gpu_tot_sim_cycle stats; do not use for throughput comparison",
            get(row, "status"),
        )

    if backend == "gids" and not gids_runtime_stats_present(row):
        severity = "P2" if bounded else "P1"
        add_issue(
            issues,
            severity,
            "gids-stats",
            row,
            "row has no GIDS runtime partition stats; GIDS counters may be empty",
            get(row, "status"),
        )

    if backend == "gids" and has_gids_stats:
        final_resource_fields = (
            (
                "gids_global_storage_inflight",
                "global NVMe storage requests are still inflight at final stats",
            ),
            (
                "gids_global_worker_occupancy",
                "global SwarmIO workers are still occupied at final stats",
            ),
            (
                "gids_global_commit_occupancy",
                "global SwarmIO committers are still occupied at final stats",
            ),
            (
                "gids_global_request_table_current",
                "GIDS backend request-table entries are still retained at final stats",
            ),
            (
                "gids_global_ldst_outstanding_current",
                "shader LD/ST outstanding entries are still retained at final stats",
            ),
            (
                "gids_global_retained_warps_current",
                "storage-dependent warps are still retained at final stats",
            ),
            (
                "gids_global_retained_ctas_current",
                "storage-dependent CTAs are still retained at final stats",
            ),
            (
                "gids_global_scoreboard_entries_current",
                "storage scoreboard entries are still retained at final stats",
            ),
            (
                "gids_native_hbm_queue_current",
                "GIDS native-HBM sidecar requests are still pending at final stats",
            ),
        )
        resource_schema_present = any(
            field in fields for field, _ in final_resource_fields
        )
        if resource_schema_present:
            for field, message in final_resource_fields:
                value = as_float(row, field)
                if value is None:
                    add_issue(
                        issues,
                        "P2" if bounded else "P0",
                        "gids-resource-final-stats-missing",
                        row,
                        f"{field} is missing from the final resource accounting",
                    )
                elif value < -0.5:
                    add_issue(
                        issues,
                        "P0",
                        "gids-resource-underflow",
                        row,
                        f"{field} is negative at final stats",
                        format_number(value),
                    )
                elif value > 0.5:
                    add_issue(
                        issues,
                        completion_gap_severity(row, bounded),
                        "gids-resource-not-drained",
                        row,
                        message,
                        f"{field}={format_number(value)}",
                    )

    if backend == "gids" and is_truthy(row, "gids_completion_drain_limit_hit"):
        add_issue(
            issues,
            "P1" if bounded else "P0",
            "gids-drain-limit-hit",
            row,
            "GIDS completion-driven drain reached its extra-cycle guard",
            get(row, "status"),
        )

    total_req = total_requests(row)
    read_req = read_requests(row)

    enabled = as_int(row, "backend_enabled_partitions")
    active = as_int(row, "backend_active_partitions")
    if args.expected_partitions is not None and enabled != args.expected_partitions:
        add_issue(
            issues,
            "P0",
            "partitions",
            row,
            "backend_enabled_partitions differs from expected",
            f"{enabled} != {args.expected_partitions}",
        )
    if enabled is None or enabled <= 0:
        add_issue(issues, "P0", "partitions", row, "no enabled backend partitions", enabled)
    elif active is not None and total_req >= args.min_requests:
        if active <= 0:
            add_issue(
                issues,
                "P0",
                "partitions",
                row,
                "backend accepted requests but no active partitions",
                active,
            )
        elif args.expected_partitions is not None and active < enabled:
            add_issue(
                issues,
                "P1",
                "partitions",
                row,
                "not all enabled partitions were active",
                f"{active}/{enabled}",
            )

    if (
        total_req < args.min_requests
        and status in GOOD_STATUS | BOUNDED_STATUS
        and not (backend == "gids" and gids_path_known_inactive(row))
    ):
        add_issue(
            issues,
            "P1",
            "zero-requests",
            row,
            "row produced no meaningful backend traffic",
            total_req,
        )

    read_gap = as_float(row, "analysis_backend_read_completion_gap")
    if read_gap is None:
        accepted_reads = as_float(row, "backend_total_accepted_reads")
        completed_reads = as_float(row, "backend_total_completed_reads")
        if accepted_reads is not None and completed_reads is not None:
            read_gap = accepted_reads - completed_reads
    if read_gap and read_gap > 0:
        severity = completion_gap_severity(row, bounded)
        add_issue(
            issues,
            severity,
            "read-gap",
            row,
            "accepted reads exceed completed reads",
            format_number(read_gap),
        )

    write_gap = as_float(row, "analysis_backend_write_completion_gap")
    if write_gap is None:
        accepted_writes = as_float(row, "backend_total_accepted_writes")
        completed_writes = as_float(row, "backend_global_completed_writes")
        if accepted_writes is not None and completed_writes is not None:
            write_gap = accepted_writes - completed_writes
    if write_gap and write_gap > 0:
        severity = "P2" if is_wall_timeboxed(row) or bounded else "P1"
        add_issue(
            issues,
            severity,
            "write-gap",
            row,
            "accepted writes exceed completed writes; check write drain semantics",
            format_number(write_gap),
        )

    if backend == "gids":
        window_file = get(row, "gids_storage_window_file")
        gids_path_active = as_float(row, "analysis_gids_path_active")
        window_matched = as_float(row, "gids_storage_window_matched_accesses")
        if (
            window_file
            and has_final_stats
            and has_gids_stats
            and gids_path_active is not None
            and gids_path_active <= 0
            and (window_matched is None or window_matched <= 0)
            and status in GOOD_STATUS | BOUNDED_STATUS
        ):
            add_issue(
                issues,
                "P1" if bounded else "P0",
                "gids-storage-window-no-match",
                row,
                "GIDS storage window file was configured but no accesses matched it",
                window_file,
            )

    if backend == "gids" and not gids_path_known_inactive(row):
        gids_read_gap = as_float(row, "analysis_gids_storage_read_completion_gap")
        if gids_read_gap is None:
            gids_reads = as_float(row, "gids_total_storage_read_requests")
            gids_read_completions = as_float(
                row, "gids_total_storage_read_completions"
            )
            if gids_reads is not None and gids_read_completions is not None:
                gids_read_gap = gids_reads - gids_read_completions
        if gids_read_gap and gids_read_gap > 0:
            add_issue(
                issues,
                completion_gap_severity(row, bounded),
                "gids-storage-read-gap",
                row,
                "GIDS storage read requests exceed storage read completions",
                format_number(gids_read_gap),
            )

        gids_writeback_gap = as_float(
            row, "analysis_gids_storage_writeback_completion_gap"
        )
        if gids_writeback_gap is None:
            gids_writebacks = as_float(row, "gids_total_storage_writeback_requests")
            gids_writeback_completions = as_float(
                row, "gids_total_storage_writeback_completions"
            )
            if (
                gids_writebacks is not None
                and gids_writeback_completions is not None
            ):
                gids_writeback_gap = gids_writebacks - gids_writeback_completions
        if gids_writeback_gap and gids_writeback_gap > 0:
            add_issue(
                issues,
                completion_gap_severity(row, bounded),
                "gids-storage-writeback-gap",
                row,
                "GIDS storage writeback requests exceed storage writeback completions",
                format_number(gids_writeback_gap),
            )

        transactions_created = as_float(row, "gids_total_transactions_created")
        transactions_completed = as_float(row, "gids_total_transactions_completed")
        transactions_inflight = as_float(row, "gids_total_transactions_inflight")
        if (
            transactions_created is not None
            and transactions_completed is not None
            and transactions_created > 0
            and transactions_created - transactions_completed > 0.5
        ):
            add_issue(
                issues,
                completion_gap_severity(row, bounded),
                "gids-transaction-gap",
                row,
                "GIDS transactions were created but not all reached shader completion",
                f"created={format_number(transactions_created)} "
                f"completed={format_number(transactions_completed)}",
            )
        if transactions_inflight and transactions_inflight > 0:
            add_issue(
                issues,
                completion_gap_severity(row, bounded),
                "gids-transaction-inflight",
                row,
                "GIDS transactions are still inflight at final stats",
                format_number(transactions_inflight),
            )

        cq_release_pending = as_float(row, "gids_total_cq_release_pending")
        if cq_release_pending and cq_release_pending > 0:
            add_issue(
                issues,
                completion_gap_severity(row, bounded),
                "gids-cq-release-pending",
                row,
                "BaM-like CQ/SQ/CID release events did not drain",
                format_number(cq_release_pending),
            )

        cache_slot_replay_requests = (
            as_float(row, "gids_total_cache_slot_replay_requests") or 0.0
        )
        cache_slot_replay_bytes = (
            as_float(row, "gids_total_cache_slot_replay_bytes") or 0.0
        )
        cache_slot_replay_completions = as_float(
            row, "gids_total_cache_slot_replay_completions"
        )
        if cache_slot_replay_completions is not None:
            replay_gap = cache_slot_replay_requests - cache_slot_replay_completions
            if abs(replay_gap) > 0.5:
                add_issue(
                    issues,
                    completion_gap_severity(row, bounded),
                    "gids-cache-slot-replay-gap"
                    if replay_gap > 0
                    else "gids-cache-slot-replay-overcomplete",
                    row,
                    "cache-slot replay request/completion counters diverged",
                    f"requests={format_number(cache_slot_replay_requests)} "
                    f"completions={format_number(cache_slot_replay_completions)}",
                )
        replay_return_annotations = as_float(
            row, "gids_total_cache_slot_replay_return_annotations"
        )
        replay_return_chunks = as_float(
            row, "gids_total_cache_slot_replay_return_chunks"
        )
        replay_return_bytes = as_float(
            row, "gids_total_cache_slot_replay_return_bytes"
        )
        if cache_slot_replay_requests > 0:
            if replay_return_annotations is not None and replay_return_annotations <= 0:
                add_issue(
                    issues,
                    "P1" if bounded else "P0",
                    "gids-cache-slot-replay-return-missing",
                    row,
                    "cache-slot replay requests completed without annotated shader return",
                    f"requests={format_number(cache_slot_replay_requests)}",
                )
            if (
                replay_return_chunks is not None
                and abs(replay_return_chunks - cache_slot_replay_requests) > 0.5
            ):
                add_issue(
                    issues,
                    "P1" if bounded else "P0",
                    "gids-cache-slot-replay-return-chunk-mismatch",
                    row,
                    "annotated shader return chunks should match cache-slot replay requests",
                    f"return_chunks={format_number(replay_return_chunks)} "
                    f"requests={format_number(cache_slot_replay_requests)}",
                )
            if (
                replay_return_bytes is not None
                and abs(replay_return_bytes - cache_slot_replay_bytes) > 0.5
            ):
                add_issue(
                    issues,
                    "P1" if bounded else "P0",
                    "gids-cache-slot-replay-return-byte-mismatch",
                    row,
                    "annotated shader return bytes should match cache-slot replay bytes",
                    f"return_bytes={format_number(replay_return_bytes)} "
                    f"replay_bytes={format_number(cache_slot_replay_bytes)}",
                )
        orphan_replay_requests = (
            as_float(row, "gids_total_cache_slot_replay_orphan_requests") or 0.0
        )
        orphan_replay_completions = (
            as_float(row, "gids_total_cache_slot_replay_orphan_completions")
            or 0.0
        )
        if orphan_replay_requests > 0 or orphan_replay_completions > 0:
            add_issue(
                issues,
                "P1" if bounded else "P0",
                "gids-cache-slot-replay-orphan",
                row,
                "cache-slot replay ran without a live GIDS transaction",
                f"requests={format_number(orphan_replay_requests)} "
                f"completions={format_number(orphan_replay_completions)}",
            )

        for resource, depth_key, max_key, global_max_key, full_key in (
            (
                "sq",
                "gids_config_sq_depth",
                "gids_max_sq_occupancy",
                "gids_max_sq_global_occupancy",
                "gids_total_sq_full",
            ),
            (
                "cq",
                "gids_config_cq_depth",
                "gids_max_cq_occupancy",
                "gids_max_cq_global_occupancy",
                "gids_total_cq_full",
            ),
            (
                "cid",
                "gids_config_cid_count",
                "gids_max_cid_occupancy",
                "gids_max_cid_global_occupancy",
                "gids_total_cid_full",
            ),
        ):
            configured_depth = as_float(row, depth_key)
            max_occupancy = as_float(row, global_max_key)
            if max_occupancy is None:
                max_occupancy = as_float(row, max_key)
            full_stalls = as_float(row, full_key)
            if configured_depth is None or max_occupancy is None:
                continue
            if configured_depth > 0 and max_occupancy > configured_depth + 0.5:
                add_issue(
                    issues,
                    "P0",
                    f"gids-{resource}-occupancy-over-depth",
                    row,
                    "GIDS queue/CID occupancy exceeded configured depth",
                    f"max={format_number(max_occupancy)} depth={format_number(configured_depth)}",
                )
            if (
                configured_depth > 0
                and full_stalls is not None
                and full_stalls > 0
                and max_occupancy < configured_depth - 0.5
            ):
                add_issue(
                    issues,
                    "P1" if bounded else "P0",
                    f"gids-{resource}-full-without-depth",
                    row,
                    "GIDS full-stall counter incremented before max occupancy reached configured depth",
                    f"full={format_number(full_stalls)} max={format_number(max_occupancy)} depth={format_number(configured_depth)}",
                )

        live_page_refs = as_float(row, "gids_total_live_page_refs")
        if live_page_refs and live_page_refs > 0:
            add_issue(
                issues,
                completion_gap_severity(row, bounded),
                "gids-live-page-refs",
                row,
                "GIDS page refs did not drain by final stats",
                format_number(live_page_refs),
            )

        refcount_acquires = as_float(row, "gids_total_bam_refcount_acquires")
        refcount_releases = as_float(row, "gids_total_bam_refcount_releases")
        if (
            refcount_acquires is not None
            and refcount_releases is not None
            and refcount_acquires > 0
            and abs(refcount_acquires - refcount_releases) > 0.5
        ):
            add_issue(
                issues,
                completion_gap_severity(row, bounded),
                "gids-refcount-balance",
                row,
                "BaM refcount acquire/release counters diverged",
                f"acquire={format_number(refcount_acquires)} release={format_number(refcount_releases)}",
            )

        slot_ref_acquires = as_float(row, "gids_total_cache_slot_ref_acquires")
        slot_ref_releases = as_float(row, "gids_total_cache_slot_ref_releases")
        if (
            slot_ref_acquires is not None
            and slot_ref_releases is not None
            and (slot_ref_acquires > 0 or slot_ref_releases > 0)
            and abs(slot_ref_acquires - slot_ref_releases) > 0.5
        ):
            add_issue(
                issues,
                completion_gap_severity(row, bounded),
                "gids-cache-slot-ref-balance",
                row,
                "GIDS cache-slot ref acquire/release counters diverged",
                f"acquire={format_number(slot_ref_acquires)} release={format_number(slot_ref_releases)}",
            )
        if (
            cache_slot_replay_requests > 0
            and slot_ref_acquires is not None
            and abs(slot_ref_acquires - cache_slot_replay_requests) > 0.5
        ):
            add_issue(
                issues,
                completion_gap_severity(row, bounded),
                "gids-cache-slot-ref-replay-mismatch",
                row,
                "GIDS cache-slot ref acquires do not match replay requests",
                f"refs={format_number(slot_ref_acquires)} replay={format_number(cache_slot_replay_requests)}",
            )

        replay_ldst_instructions = as_float(
            row, "gids_total_shader_replay_ldst_instructions"
        )
        replay_tokens_created = as_float(
            row, "gids_total_shader_replay_tokens_created"
        )
        replay_tokens_issued = as_float(
            row, "gids_total_shader_replay_tokens_issued"
        )
        replay_tokens_completed = as_float(
            row, "gids_total_shader_replay_tokens_completed"
        )
        for token_name, token_value in (
            ("created", replay_tokens_created),
            ("issued", replay_tokens_issued),
            ("completed", replay_tokens_completed),
        ):
            if (
                cache_slot_replay_requests > 0
                and token_value is not None
                and abs(token_value - cache_slot_replay_requests) > 0.5
            ):
                add_issue(
                    issues,
                    "P1" if bounded else "P0",
                    f"gids-replay-token-{token_name}-mismatch",
                    row,
                    "cache-slot replay token counter should match replay requests",
                    f"{token_name}={format_number(token_value)} "
                    f"requests={format_number(cache_slot_replay_requests)}",
                )
        if (
            cache_slot_replay_requests > 0
            and replay_ldst_instructions is not None
            and replay_ldst_instructions != cache_slot_replay_requests
        ):
            add_issue(
                issues,
                "P1" if bounded else "P0",
                "gids-replay-ldst-mismatch",
                row,
                "cache-slot replay should consume one modeled shader LD/ST issue per replay token",
                f"{format_number(replay_ldst_instructions)}/"
                f"{format_number(cache_slot_replay_requests)}",
            )

        shader_completion_tokens = as_float(
            row, "gids_total_shader_completion_tokens"
        )
        if shader_completion_tokens is None:
            shader_completion_tokens = as_float(
                row, "gids_total_original_mem_fetch_completions"
            )
        if (
            transactions_completed is not None
            and transactions_completed > 0
            and shader_completion_tokens is not None
            and abs(shader_completion_tokens - transactions_completed) > 0.5
        ):
            add_issue(
                issues,
                "P1" if bounded else "P0",
                "gids-shader-completion-token-mismatch",
                row,
                "shader completion token releases should match completed GIDS transactions",
                f"tokens={format_number(shader_completion_tokens)} completed={format_number(transactions_completed)}",
            )

        storage_requests = (
            as_float(row, "gids_total_storage_read_requests") or 0.0
        ) + (as_float(row, "gids_total_storage_writeback_requests") or 0.0)
        second_reads = as_float(row, "gids_total_bam_second_reads") or 0.0
        direct_io_requests = (
            (as_float(row, "gids_total_direct_io_read_requests") or 0.0)
            + (as_float(row, "gids_total_direct_io_write_requests") or 0.0)
        )
        direct_burst_precheck_commands = as_float(
            row, "gids_total_direct_io_burst_precheck_commands"
        )
        if (
            direct_io_requests > 0
            and direct_burst_precheck_commands is not None
            and direct_burst_precheck_commands + 0.5 < direct_io_requests
        ):
            add_issue(
                issues,
                "P1" if bounded else "P0",
                "gids-direct-io-burst-precheck-coverage",
                row,
                "direct raw NVMe commands entered without matching async-depth admission precheck coverage",
                f"precheck={format_number(direct_burst_precheck_commands)} "
                f"commands={format_number(direct_io_requests)}",
            )
        primary_commands = max(0.0, storage_requests - second_reads)
        cache_primary_commands = max(0.0, primary_commands - direct_io_requests)
        bam_cmd_headers = as_float(row, "gids_total_bam_nvm_cmd_headers")
        if (
            primary_commands > 0
            and bam_cmd_headers is not None
            and bam_cmd_headers <= 0
        ):
            severity = "P2" if bounded else "P0"
            add_issue(
                issues,
                severity,
                "gids-bam-nvm-command-build",
                row,
                "GIDS storage requests did not account BaM nvm_cmd_header construction",
                bam_cmd_headers,
            )

        bam_prp1_reads = as_float(row, "gids_total_bam_prp1_reads")
        if (
            cache_primary_commands > 0
            and bam_prp1_reads is not None
            and bam_prp1_reads <= 0
        ):
            severity = "P2" if bounded else "P0"
            add_issue(
                issues,
                severity,
                "gids-bam-prp-read",
                row,
                "GIDS storage requests did not read BaM PRP table entries",
                bam_prp1_reads,
            )

        if second_reads > 0:
            pc_q_tail_updates = as_float(
                row, "gids_total_bam_pc_q_tail_fetch_adds"
            )
            if pc_q_tail_updates is not None and pc_q_tail_updates <= 0:
                severity = "P2" if bounded else "P0"
                add_issue(
                    issues,
                    severity,
                    "gids-bam-second-read-pc-queue",
                    row,
                    "BaM second reads did not update the page-cache q_tail ordering queue",
                    pc_q_tail_updates,
                )

            cid_allocations = as_float(row, "gids_total_cid_allocations")
            cid_releases = as_float(row, "gids_total_cid_releases")
            if (
                cid_allocations is not None
                and abs(cid_allocations - primary_commands) > 0.5
            ):
                severity = "P2" if bounded else "P1"
                add_issue(
                    issues,
                    severity,
                    "gids-bam-second-read-cid-reuse",
                    row,
                    "BaM second reads should reuse the original CID rather than allocate a new one",
                    f"alloc={format_number(cid_allocations)} primary={format_number(primary_commands)}",
                )
            if (
                cid_allocations is not None
                and cid_releases is not None
                and abs(cid_allocations - cid_releases) > 0.5
            ):
                severity = "P2" if bounded else "P1"
                add_issue(
                    issues,
                    severity,
                    "gids-bam-second-read-cid-balance",
                    row,
                    "CID allocations and releases diverged in second-read mode",
                    f"alloc={format_number(cid_allocations)} release={format_number(cid_releases)}",
                )

        fill_events = as_float(row, "gids_total_dram_cache_fill_requests")
        fill_native_writes = as_float(
            row, "gids_total_dram_cache_fill_native_write_requests"
        )
        if (
            fill_events is not None
            and fill_events > 0
            and fill_native_writes is not None
            and fill_native_writes <= 0
        ):
            severity = "P2" if bounded else "P0"
            add_issue(
                issues,
                severity,
                "gids-fill-write-path",
                row,
                "GIDS storage-read fills did not issue native HBM writes",
                fill_native_writes,
            )

        writeback_events = as_float(
            row, "gids_total_dram_cache_writeback_requests"
        )
        writeback_native_reads = as_float(
            row, "gids_total_dram_cache_writeback_native_read_requests"
        )
        if (
            writeback_events is not None
            and writeback_events > 0
            and writeback_native_reads is not None
            and writeback_native_reads <= 0
        ):
            severity = "P2" if bounded else "P0"
            add_issue(
                issues,
                severity,
                "gids-writeback-read-path",
                row,
                "GIDS dirty writeback did not stage data through native HBM reads",
                writeback_native_reads,
            )

    if read_req >= args.min_cv_requests:
        cv_fields = (
            "analysis_backend_accepted_read_partition_cv",
            "backend_partition_cv",
        )
        for field in cv_fields:
            cv = as_float(row, field)
            if cv is None:
                continue
            if cv >= args.cv_p0:
                add_issue(issues, "P0", "partition-cv", row, f"{field} is extreme", cv)
            elif cv >= args.cv_warn:
                add_issue(issues, "P2", "partition-cv", row, f"{field} is high", cv)

        max_share = as_float(row, "backend_max_partition_share")
        if max_share is not None and max_share >= args.max_share_warn:
            add_issue(
                issues,
                "P2",
                "partition-share",
                row,
                "one partition received a high share of accepted reads",
                max_share,
            )

    reject_ratio = as_float(row, "analysis_backend_reject_per_accept")
    if reject_ratio is not None and reject_ratio >= args.reject_ratio_warn:
        add_issue(
            issues,
            "P2",
            "queue-pressure",
            row,
            "backend rejected/accepted request ratio is high",
            reject_ratio,
        )


def format_number(value: float) -> str:
    if abs(value - round(value)) < 1e-9:
        return str(int(round(value)))
    return f"{value:.6g}"


def make_file_report(
    path: Path, rows: list[dict[str, str]], issues: list[Issue], args: argparse.Namespace
) -> dict:
    status_counts = Counter(get(row, "status") or "<missing>" for row in rows)
    backend_counts = Counter(get(row, "backend") or "<missing>" for row in rows)
    severity_counts = Counter(issue.severity for issue in issues)
    bounded_rows = sum(1 for row in rows if is_bounded(row, args.mode))
    gids_rows = sum(1 for row in rows if get(row, "backend") == "gids")

    return {
        "path": str(path),
        "row_count": len(rows),
        "gids_rows": gids_rows,
        "bounded_rows": bounded_rows,
        "status_counts": dict(sorted(status_counts.items())),
        "backend_counts": dict(sorted(backend_counts.items())),
        "issue_counts": {
            severity: severity_counts.get(severity, 0)
            for severity in ("P0", "P1", "P2")
        },
        "issues": [
            {
                "severity": issue.severity,
                "check": issue.check,
                "benchmark": issue.benchmark,
                "message": issue.message,
                "value": issue.value,
            }
            for issue in sorted(
                issues,
                key=lambda item: (
                    SEVERITY_ORDER[item.severity],
                    item.check,
                    item.benchmark,
                ),
            )
        ],
    }


def print_file_report(report: dict, args: argparse.Namespace) -> None:
    issues = [
        Issue(
            str(issue["severity"]),
            str(issue["check"]),
            str(issue["benchmark"]),
            str(issue["message"]),
            str(issue.get("value", "")),
        )
        for issue in report["issues"]
    ]
    severity_counts = Counter(issue.severity for issue in issues)

    print(f"Summary check: {report['path']}")
    print(
        f"  rows: {report['row_count']}  "
        f"gids_rows: {report['gids_rows']}  "
        f"bounded_rows: {report['bounded_rows']}"
    )
    print(f"  status: {format_counts(Counter(report['status_counts']))}")
    print(f"  backend: {format_counts(Counter(report['backend_counts']))}")
    if severity_counts:
        print(
            "  issues: "
            + " ".join(
                f"{severity}={severity_counts.get(severity, 0)}"
                for severity in ("P0", "P1", "P2")
                if severity_counts.get(severity, 0)
            )
        )
    else:
        print("  issues: none")

    grouped: dict[tuple[str, str], list[Issue]] = defaultdict(list)
    for issue in sorted(issues, key=lambda item: (SEVERITY_ORDER[item.severity], item.check, item.benchmark)):
        grouped[(issue.severity, issue.check)].append(issue)

    for severity in ("P0", "P1", "P2"):
        severity_groups = [
            (check, group)
            for (sev, check), group in grouped.items()
            if sev == severity
        ]
        if not severity_groups:
            continue
        print(f"  {severity}:")
        for check, group in sorted(severity_groups, key=lambda item: item[0]):
            print(f"    {check}: {len(group)}")
            for issue in group[: args.details]:
                value = f" [{issue.value}]" if issue.value else ""
                print(f"      - {issue.benchmark}: {issue.message}{value}")
            remaining = len(group) - args.details
            if remaining > 0:
                print(f"      - ... {remaining} more")
    print()


def format_counts(counter: Counter[str]) -> str:
    if not counter:
        return "<none>"
    return ", ".join(f"{key}={counter[key]}" for key in sorted(counter))


def should_fail(all_issues: list[Issue], fail_on: str) -> bool:
    if fail_on == "never":
        return False
    threshold = SEVERITY_ORDER[fail_on]
    return any(SEVERITY_ORDER[issue.severity] <= threshold for issue in all_issues)


def main() -> int:
    args = parse_args()
    try:
        paths = resolve_summary_paths(args.paths)
    except FileNotFoundError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    all_issues: list[Issue] = []
    reports: list[dict] = []
    for path in paths:
        rows, fields = read_rows(path)
        field_set = set(fields)
        issues: list[Issue] = []
        if not rows:
            issues.append(Issue("P0", "schema", "<file>", "summary.csv has no rows"))
        for row in rows:
            check_row(row, field_set, args, issues)
        report = make_file_report(path, rows, issues, args)
        reports.append(report)
        print_file_report(report, args)
        all_issues.extend(issues)

    exit_code = 1 if should_fail(all_issues, args.fail_on) else 0
    if args.json_out:
        payload = {
            "exit_code": exit_code,
            "fail_on": args.fail_on,
            "mode": args.mode,
            "expected_partitions": args.expected_partitions,
            "file_count": len(reports),
            "issue_counts": {
                severity: sum(report["issue_counts"].get(severity, 0) for report in reports)
                for severity in ("P0", "P1", "P2")
            },
            "reports": reports,
        }
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    if exit_code:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
