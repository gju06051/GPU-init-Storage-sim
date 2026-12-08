#!/usr/bin/env python3
"""Run BaM nvm-block-bench-like QD saturation probes.

This wrapper focuses on the remaining direct-I/O fidelity gap: whether the
simulated GPU command producers keep the BaM SQ/CQ/CID path close to the
configured QD while sustaining the storage target. It reuses the iodepth
scenario rows from run_bam_swarmio_benchmark_matrix.py and emits a compact
CSV/Markdown report with both throughput and queue-pressure signals.
"""

from __future__ import annotations

import argparse
import csv
import math
import shlex
import subprocess
import sys
from pathlib import Path


SCRIPT_DIR = Path(__file__).resolve().parent
INTEGRATION_ROOT = SCRIPT_DIR.parent
MATRIX = SCRIPT_DIR / "run_bam_swarmio_benchmark_matrix.py"
BASE_THREADS = 1024
BASE_QUEUE_PAIRS = 128
BASE_QUEUE_DEPTH = 1024

# Keep paper/artifact configurations separate from the scaled simulator carrier
# shape.  The QD sweep compresses many logical GPU producers into a smaller
# number of AccelSim threads via producer_residency, so matching QP*QD alone is
# not sufficient evidence that a published experiment was reproduced.
BAM_ASPLOS23_THREADS = 262_144
BAM_ASPLOS23_QUEUE_PAIRS = 128
BAM_ASPLOS23_QUEUE_DEPTH = 1024
BAM_ASPLOS23_REQS_PER_THREAD = 1
SWARMIO_PAPER26_THREADS = 262_144
SWARMIO_PAPER26_QUEUE_PAIRS = 256
SWARMIO_PAPER26_QUEUE_DEPTH = 1024
SWARMIO_PAPER26_WORKER_QUEUE_SIZE = 32_768
SWARMIO_ARTIFACT_QUEUE_PAIRS = 128
SWARMIO_ARTIFACT_QUEUE_DEPTH = 1024
SWARMIO_ARTIFACT_REQS_PER_THREAD = 32


def parse_csv_ints(value: str) -> list[int]:
    out: list[int] = []
    for item in value.split(","):
        item = item.strip()
        if not item:
            continue
        parsed = int(item)
        if parsed <= 0:
            raise argparse.ArgumentTypeError("values must be positive")
        out.append(parsed)
    if not out:
        raise argparse.ArgumentTypeError("list must not be empty")
    return out


def parse_csv_nonnegative_ints(value: str) -> list[int]:
    out: list[int] = []
    for item in value.split(","):
        item = item.strip()
        if not item:
            continue
        parsed = int(item)
        if parsed < 0:
            raise argparse.ArgumentTypeError("values must be non-negative")
        out.append(parsed)
    if not out:
        raise argparse.ArgumentTypeError("list must not be empty")
    return out


def as_float(value: str | None, default: float = 0.0) -> float:
    if value is None or value == "":
        return default
    try:
        return float(value)
    except ValueError:
        return default


def as_int(value: str | None, default: int = 0) -> int:
    if value is None or value == "":
        return default
    try:
        return int(float(value))
    except ValueError:
        return default


def fmt(value: float | None) -> str:
    if value is None:
        return ""
    return f"{value:.6f}"


def ratio_text(numerator: int, denominator: int) -> str:
    if denominator <= 0:
        return ""
    return f"{numerator / denominator:.6f}"


def scaled_threads(scale_divisor: int) -> int:
    if scale_divisor > 1:
        return max(1, BASE_THREADS // scale_divisor)
    return BASE_THREADS


def scaled_queue_pairs(scale_divisor: int) -> int:
    if scale_divisor > 1:
        return max(1, BASE_QUEUE_PAIRS // scale_divisor)
    return BASE_QUEUE_PAIRS


def qd_capacity_for_scale(
    scale_divisor: int, queue_pairs_override: int = 0
) -> int:
    queue_pairs = (
        queue_pairs_override
        if queue_pairs_override > 0
        else scaled_queue_pairs(scale_divisor)
    )
    return queue_pairs * BASE_QUEUE_DEPTH


def auto_residency_for_qdepth(
    scale_divisor: int,
    async_depth: int,
    target_pressure: float,
    queue_pairs_override: int = 0,
) -> int:
    threads = scaled_threads(scale_divisor)
    async_window = max(1, async_depth)
    target_commands = (
        qd_capacity_for_scale(scale_divisor, queue_pairs_override)
        * target_pressure
    )
    return max(1, int(math.ceil(target_commands / (threads * async_window))))


def producer_model_class(producer_commands: int, async_depth: int) -> str:
    if producer_commands <= 0:
        return "bounded_async_depth_smoke"
    if producer_commands <= max(1, async_depth):
        return "single_batch_budget_guard"
    return "persistent_refill_qd_probe"


def producer_budget_status(
    producer_commands: int,
    configured: int,
    issued: int,
    completed: int,
    evaluation_class: str,
    status: str,
) -> str:
    if producer_commands <= 0:
        return "bounded_smoke_no_budget"
    if configured <= 0:
        return "missing_budget_counter"
    if completed >= configured:
        return "producer_budget_complete"
    if issued < configured:
        if status.startswith("MAX_CYCLE"):
            return "max_cycle_truncated_before_budget_issue"
        if status.startswith("TIMEBOX"):
            return "timebox_truncated_before_budget_issue"
        return "producer_budget_issue_incomplete"
    if evaluation_class != "closed_loop_complete":
        return "producer_budget_issued_not_drained"
    return "producer_budget_completed_prefix_only"


def qd_pressure_signals(row: dict[str, str]) -> tuple[float, float, str]:
    avg_sq = as_float(row.get("direct_io_avg_sq_pressure_fraction"))
    avg_cid = as_float(row.get("direct_io_avg_cid_pressure_fraction"))
    qd_capacity = as_int(row.get("artifact_qd_capacity"))
    avg_pending = as_float(row.get("direct_io_avg_pending_commands"))
    avg_producer_inflight = as_float(row.get("direct_io_avg_producer_inflight"))
    avg_pending_pressure = (
        (avg_pending + avg_producer_inflight) / float(qd_capacity)
        if qd_capacity > 0
        else 0.0
    )
    effective = max(avg_sq, avg_cid, avg_pending_pressure)
    if avg_cid >= avg_sq and avg_cid >= avg_pending_pressure:
        dominant = "cid"
    elif avg_sq >= avg_pending_pressure:
        dominant = "sq"
    else:
        dominant = "pending"
    return effective, avg_pending_pressure, dominant


def annotate_qd_pressure_signals(row: dict[str, str]) -> None:
    effective, pending_pressure, dominant = qd_pressure_signals(row)
    row["direct_io_avg_effective_qd_pressure_fraction"] = fmt(effective)
    row["direct_io_avg_pending_qd_pressure_fraction"] = fmt(pending_pressure)
    row["direct_io_qd_pressure_dominant_signal"] = dominant


def annotate_reference_coverage(row: dict[str, str]) -> None:
    """Classify paper/artifact shape coverage without conflating QD proxies.

    `threads` is the number of physical AccelSim carrier threads.  Published
    BaM/SwarmIO thread counts are compared with logical resident producers,
    which includes GIDS_DIRECT_IO_PRODUCER_RESIDENCY compression.
    """

    queue_pairs = as_int(row.get("queue_pairs"))
    queue_depth = as_int(row.get("queue_depth"))
    logical_producers = as_int(row.get("direct_io_logical_producers_started"))
    async_depth = as_int(row.get("async_depth"))
    producer_commands = as_int(row.get("producer_commands"))
    storage_backend_model = row.get("storage_backend_model", "")
    swarmio_worker_queue_size = as_int(
        row.get("gids_config_swarmio_worker_queue_size")
    )

    bam_queue_match = (
        queue_pairs == BAM_ASPLOS23_QUEUE_PAIRS
        and queue_depth == BAM_ASPLOS23_QUEUE_DEPTH
    )
    bam_thread_match = logical_producers == BAM_ASPLOS23_THREADS
    bam_order_match = (
        async_depth == 1
        and producer_commands == BAM_ASPLOS23_REQS_PER_THREAD
    )
    bam_match = bam_queue_match and bam_thread_match and bam_order_match

    swarmio_paper_queue_match = (
        queue_pairs == SWARMIO_PAPER26_QUEUE_PAIRS
        and queue_depth == SWARMIO_PAPER26_QUEUE_DEPTH
    )
    swarmio_paper_thread_match = logical_producers == SWARMIO_PAPER26_THREADS
    swarmio_paper_backend_match = storage_backend_model == "swarmio_artifact"
    swarmio_paper_worker_queue_match = (
        swarmio_worker_queue_size == SWARMIO_PAPER26_WORKER_QUEUE_SIZE
    )
    swarmio_paper_match = (
        swarmio_paper_queue_match
        and swarmio_paper_thread_match
        and swarmio_paper_backend_match
        and swarmio_paper_worker_queue_match
    )

    swarmio_artifact_queue_match = (
        queue_pairs == SWARMIO_ARTIFACT_QUEUE_PAIRS
        and queue_depth == SWARMIO_ARTIFACT_QUEUE_DEPTH
    )
    swarmio_artifact_order_match = (
        producer_commands == SWARMIO_ARTIFACT_REQS_PER_THREAD
    )
    swarmio_artifact_match = (
        swarmio_artifact_queue_match and swarmio_artifact_order_match
    )

    if bam_match:
        reference_class = "bam_asplos23_exact_shape"
    elif swarmio_paper_match:
        reference_class = "swarmio_paper26_exact_shape"
    elif swarmio_artifact_match:
        reference_class = "swarmio_checked_in_artifact_stream_shape"
    elif bam_queue_match:
        reference_class = "bam_qp_qd_shape_only"
    elif swarmio_paper_queue_match:
        reference_class = "swarmio_paper_qp_qd_shape_only"
    else:
        reference_class = "scaled_qd_proxy"

    notes: list[str] = []
    if not bam_queue_match:
        notes.append(
            f"BaM QP/QD {queue_pairs}/{queue_depth} != "
            f"{BAM_ASPLOS23_QUEUE_PAIRS}/{BAM_ASPLOS23_QUEUE_DEPTH}"
        )
    if logical_producers != BAM_ASPLOS23_THREADS:
        notes.append(
            f"logical producers {logical_producers} != BaM/SwarmIO paper "
            f"threads {BAM_ASPLOS23_THREADS}"
        )
    if not bam_order_match:
        notes.append(
            f"async/cmds {async_depth}/{producer_commands} != BaM reqs=1 order"
        )
    if not swarmio_paper_queue_match:
        notes.append(
            f"SwarmIO paper QP/QD requires "
            f"{SWARMIO_PAPER26_QUEUE_PAIRS}/{SWARMIO_PAPER26_QUEUE_DEPTH}"
        )
    if not swarmio_paper_backend_match:
        notes.append("SwarmIO paper reference requires swarmio_artifact backend")
    if not swarmio_paper_worker_queue_match:
        notes.append(
            f"SwarmIO worker queue {swarmio_worker_queue_size} != checked-in "
            f"production config {SWARMIO_PAPER26_WORKER_QUEUE_SIZE}"
        )
    if not swarmio_artifact_order_match:
        notes.append(
            f"checked-in SwarmIO runner uses reqs="
            f"{SWARMIO_ARTIFACT_REQS_PER_THREAD}"
        )

    row["reference_fidelity_class"] = reference_class
    row["bam_asplos23_qp_qd_match"] = "yes" if bam_queue_match else "no"
    row["bam_asplos23_logical_thread_ratio"] = ratio_text(
        logical_producers, BAM_ASPLOS23_THREADS
    )
    row["bam_asplos23_request_order_match"] = (
        "yes" if bam_order_match else "no"
    )
    row["bam_asplos23_reference_match"] = "yes" if bam_match else "no"
    row["swarmio_paper26_qp_qd_match"] = (
        "yes" if swarmio_paper_queue_match else "no"
    )
    row["swarmio_paper26_logical_thread_ratio"] = ratio_text(
        logical_producers, SWARMIO_PAPER26_THREADS
    )
    row["swarmio_paper26_backend_match"] = (
        "yes" if swarmio_paper_backend_match else "no"
    )
    row["swarmio_paper26_worker_queue_match"] = (
        "yes" if swarmio_paper_worker_queue_match else "no"
    )
    row["swarmio_paper26_reference_shape_match"] = (
        "yes" if swarmio_paper_match else "no"
    )
    row["swarmio_artifact_qp_qd_match"] = (
        "yes" if swarmio_artifact_queue_match else "no"
    )
    row["swarmio_artifact_request_stream_match"] = (
        "yes" if swarmio_artifact_match else "no"
    )
    row["reference_fidelity_note"] = "; ".join(notes[:7])


def direct_poll_token_accounting_complete(row: dict[str, str]) -> bool:
    direct_completions = as_int(row.get("direct_io_completions"))
    tokens_created = as_int(row.get("direct_io_poll_tokens_created"))
    tokens_completed = as_int(row.get("direct_io_poll_tokens_completed"))
    tokens_pending = as_int(row.get("direct_io_poll_tokens_pending"))
    groups_created = as_int(row.get("direct_io_poll_groups_created"))
    groups_completed = as_int(row.get("direct_io_poll_groups_completed"))
    groups_open = as_int(row.get("direct_io_poll_groups_open"))
    return (
        direct_completions > 0
        and tokens_created == direct_completions
        and tokens_completed == tokens_created
        and tokens_pending == 0
        and groups_created > 0
        and groups_completed == groups_created
        and groups_open == 0
    )


def poll_async_stage_accounting_complete(row: dict[str, str]) -> bool:
    if as_int(row.get("poll_async_explicit_stages")) != 1:
        return False
    try:
        scheduled = parse_csv_nonnegative_ints(
            row.get("poll_async_stage_scheduled", "")
        )
        completed = parse_csv_nonnegative_ints(
            row.get("poll_async_stage_completed", "")
        )
    except argparse.ArgumentTypeError:
        return False
    # Index 0 is NONE.  A paper-facing direct row must exercise every explicit
    # stage, and a drained stage graph has no scheduled/completed imbalance.
    return (
        len(scheduled) == GIDS_POLL_ASYNC_STAGE_COUNT
        and len(completed) == GIDS_POLL_ASYNC_STAGE_COUNT
        and all(value > 0 for value in scheduled[1:])
        and scheduled == completed
    )


GIDS_POLL_ASYNC_STAGE_COUNT = 7


def annotate_poll_async_stage_accounting(row: dict[str, str]) -> None:
    try:
        scheduled = parse_csv_nonnegative_ints(
            row.get("poll_async_stage_scheduled", "")
        )
        completed = parse_csv_nonnegative_ints(
            row.get("poll_async_stage_completed", "")
        )
    except argparse.ArgumentTypeError:
        scheduled = []
        completed = []
    width = max(len(scheduled), len(completed))
    pending = []
    for index in range(width):
        scheduled_value = scheduled[index] if index < len(scheduled) else 0
        completed_value = completed[index] if index < len(completed) else 0
        pending.append(max(0, scheduled_value - completed_value))
    row["poll_async_stage_pending"] = ",".join(str(value) for value in pending)
    row["poll_async_stage_accounting_complete"] = (
        "yes" if poll_async_stage_accounting_complete(row) else "no"
    )


def scenario_name(service_units: int) -> str:
    target = {4: 10, 8: 20, 16: 40}.get(service_units)
    if target is None:
        raise argparse.ArgumentTypeError("service units must be one of 4,8,16")
    return (
        f"swarmio_direct_iodepth1_su{service_units}_target_"
        f"{target}miops_512b_smoke"
    )


def read_rows(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with path.open(newline="", encoding="utf-8", errors="replace") as f:
        return list(csv.DictReader(f))


def write_rows(path: Path, rows: list[dict[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fields: list[str] = []
    seen: set[str] = set()
    for row in rows:
        for key in row:
            if key not in seen:
                seen.add(key)
                fields.append(key)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def classify(row: dict[str, str]) -> str:
    if row.get("producer_model_class") == "bounded_async_depth_smoke":
        return "bounded_smoke_not_qd_saturation"
    target_ratio = as_float(row.get("target_ratio"))
    has_window_target_ratio = (
        row.get("storage_completion_window_target_ratio", "") != ""
    )
    window_target_ratio = as_float(
        row.get("storage_completion_window_target_ratio")
    )
    effective_target_ratio = (
        window_target_ratio
        if row.get("storage_completion_window_target_ratio", "") != ""
        else target_ratio
    )
    avg_sq_pressure = as_float(row.get("direct_io_avg_sq_pressure_fraction"))
    avg_cid_pressure = as_float(row.get("direct_io_avg_cid_pressure_fraction"))
    effective_pressure = as_float(
        row.get("direct_io_avg_effective_qd_pressure_fraction")
    )
    max_pressure = as_float(row.get("queue_pressure_fraction"))
    window_per_qd = as_float(row.get("logical_producer_window_per_qd"))
    producer_commands = as_int(row.get("producer_commands"))
    completion_gap = as_int(row.get("completion_gap"))
    producer_budget_status_value = row.get("producer_budget_status", "")
    if row.get("producer_model_class") == "single_batch_budget_guard":
        if row.get("producer_budget_status") == "producer_budget_complete":
            if (
                window_per_qd >= 1.0
                and effective_target_ratio >= 0.80
                and max_pressure >= 0.80
                and direct_poll_token_accounting_complete(row)
            ):
                return "single_batch_qd_window_complete"
            return "single_batch_budget_complete"
        if effective_pressure >= 0.70 and max_pressure >= 0.80:
            return "single_batch_effective_qd_pressure_snapshot_not_drained"
        if max_pressure >= 0.80:
            return "single_batch_qd_pressure_snapshot_not_drained"
        return "single_batch_budget_incomplete"
    if (
        row.get("evaluation_class") == "closed_loop_complete"
        and 0.0 < window_per_qd < 0.80
        and max_pressure < 0.80
    ):
        return "producer_window_under_qd_capacity"
    if row.get("evaluation_class") != "closed_loop_complete":
        if (
            effective_target_ratio >= 0.80
            and min(avg_sq_pressure, avg_cid_pressure) >= 0.70
        ):
            return "sustained_qd_pressure_snapshot_not_drained"
        if (
            effective_target_ratio >= 0.80
            and effective_pressure >= 0.70
            and max_pressure >= 0.80
        ):
            return "effective_qd_pressure_snapshot_not_drained"
        if max_pressure >= 0.80:
            return "qd_pressure_snapshot_not_drained"
        return "incomplete_drain"
    if (
        producer_budget_status_value == "producer_budget_complete"
        and completion_gap == 0
        and max_pressure >= 0.80
        and target_ratio < 0.80
        and (
            (has_window_target_ratio and window_target_ratio >= 0.80)
            or (not has_window_target_ratio and 0 < producer_commands <= 4)
        )
    ):
        return "finite_drain_tail_limited_qd_pressure"
    if (
        producer_commands > 1
        and producer_budget_status_value == "producer_budget_complete"
        and completion_gap == 0
        and window_per_qd >= 1.0
        and effective_target_ratio >= 0.80
        and effective_pressure >= 0.70
        and max_pressure >= 0.80
        and direct_poll_token_accounting_complete(row)
    ):
        return "persistent_qd_window_complete"
    if (
        effective_target_ratio >= 0.80
        and min(avg_sq_pressure, avg_cid_pressure) >= 0.70
    ):
        return "sustained_qd_pressure"
    if (
        effective_target_ratio >= 0.80
        and effective_pressure >= 0.70
        and max_pressure >= 0.80
    ):
        return "throughput_ok_effective_qd_pressure"
    if effective_target_ratio >= 0.80 and max_pressure >= 0.80:
        return "throughput_ok_bursty_qd"
    if effective_target_ratio >= 0.80:
        return "throughput_ok_low_average_qd"
    if max_pressure >= 0.80:
        return "qd_pressure_without_target_throughput"
    return "producer_or_control_underfilled"


def qd_scale_class(row: dict[str, str]) -> str:
    queue_pairs = as_int(row.get("queue_pairs"))
    queue_depth = as_int(row.get("queue_depth"))
    if queue_pairs >= 256 and queue_depth >= BASE_QUEUE_DEPTH:
        return "artifact_qp256_qd1024"
    if queue_pairs >= BASE_QUEUE_PAIRS and queue_depth >= BASE_QUEUE_DEPTH:
        return "artifact_qp128_qd1024"
    if queue_pairs >= 32 and queue_depth >= BASE_QUEUE_DEPTH:
        return "large_qp_holdout"
    if queue_pairs >= 8 and queue_depth >= BASE_QUEUE_DEPTH:
        return "mid_qp_calibration"
    return "small_smoke_guard"


def qd_gap_diagnosis(row: dict[str, str]) -> str:
    issues: list[str] = []
    status = row.get("status", "")
    if status == "NO_SUMMARY":
        return "no aggregate_summary.csv was produced"
    window_per_qd = as_float(row.get("logical_producer_window_per_qd"))
    if window_per_qd < 1.0:
        issues.append(f"producer window/QD {window_per_qd:.3f} < 1")
    budget_status = row.get("producer_budget_status", "")
    if budget_status and budget_status != "producer_budget_complete":
        issues.append(f"budget {budget_status}")
    gap = as_int(row.get("completion_gap"))
    if gap > 0:
        issues.append(f"completion gap {gap}")
    if as_int(row.get("gids_completion_drain_limit_hit")) != 0:
        issues.append("completion drain limit hit")
    issue_gap = as_int(row.get("producer_budget_issue_gap"))
    if issue_gap > 0:
        issues.append(f"issue gap {issue_gap}")
    target_ratio = as_float(row.get("target_ratio"))
    window_ratio = as_float(row.get("storage_completion_window_target_ratio"))
    if window_ratio > 0.0 and window_ratio < 0.80:
        issues.append(f"window target ratio {window_ratio:.3f}")
    elif target_ratio < 0.80:
        issues.append(f"whole-run target ratio {target_ratio:.3f}")
    avg_sq = as_float(row.get("direct_io_avg_sq_pressure_fraction"))
    avg_cid = as_float(row.get("direct_io_avg_cid_pressure_fraction"))
    effective_pressure = as_float(
        row.get("direct_io_avg_effective_qd_pressure_fraction")
    )
    max_pressure = as_float(row.get("queue_pressure_fraction"))
    if min(avg_sq, avg_cid) < 0.70:
        if effective_pressure >= 0.70 and max(avg_sq, avg_cid) >= 0.70:
            dominant = row.get("direct_io_qd_pressure_dominant_signal", "")
            issues.append(
                f"SQ/CID imbalance {avg_sq:.3f}/{avg_cid:.3f}"
                f" effective {effective_pressure:.3f} via {dominant}"
            )
        else:
            issues.append(f"avg SQ/CID pressure {avg_sq:.3f}/{avg_cid:.3f}")
    if max_pressure < 0.80:
        issues.append(f"max pressure {max_pressure:.3f}")
    poll_pending = as_int(row.get("direct_io_cq_poll_wait_pending"))
    release_pending = as_int(row.get("direct_io_cq_release_pending"))
    storage_pending = as_int(row.get("storage_issue_pending"))
    if poll_pending or release_pending or storage_pending:
        issues.append(
            "pending poll/release/storage "
            f"{poll_pending}/{release_pending}/{storage_pending}"
        )
    global_storage = as_int(row.get("global_storage_inflight"))
    global_worker = as_int(row.get("global_worker_occupancy"))
    global_commit = as_int(row.get("global_commit_occupancy"))
    request_table = as_int(row.get("request_table_current"))
    ldst_outstanding = as_int(row.get("ldst_outstanding_current"))
    retained_warps = as_int(row.get("retained_warps_current"))
    retained_ctas = as_int(row.get("retained_ctas_current"))
    scoreboard_entries = as_int(row.get("scoreboard_entries_current"))
    if (global_storage or global_worker or global_commit or request_table or
            ldst_outstanding or retained_warps or retained_ctas or
            scoreboard_entries):
        issues.append(
            "global resource leak storage/worker/commit/request/ldst/warp/cta/scoreboard "
            f"{global_storage}/{global_worker}/{global_commit}/"
            f"{request_table}/{ldst_outstanding}/{retained_warps}/"
            f"{retained_ctas}/{scoreboard_entries}"
        )
    native_hbm_pending = as_int(row.get("native_hbm_queue_current"))
    if native_hbm_pending:
        issues.append(f"native HBM sidecar pending {native_hbm_pending}")
    if (
        as_int(row.get("direct_io_completions")) > 0
        and not direct_poll_token_accounting_complete(row)
    ):
        issues.append(
            "poll token accounting "
            f"{as_int(row.get('direct_io_poll_tokens_completed'))}/"
            f"{as_int(row.get('direct_io_poll_tokens_created'))}"
            f" groups {as_int(row.get('direct_io_poll_groups_completed'))}/"
            f"{as_int(row.get('direct_io_poll_groups_created'))}"
        )
    cq_release_ratio = as_float(row.get("cq_release_completion_ratio"), 1.0)
    if cq_release_ratio < 0.99:
        issues.append(f"CQ release ratio {cq_release_ratio:.3f}")
    control_reject_nonzero = as_int(row.get("control_native_target_rejection_nonzero"))
    if control_reject_nonzero > 0:
        reject_balance = as_float(
            row.get("control_native_target_rejection_balance_rel_error")
        )
        issues.append(
            f"native control rejection partitions {control_reject_nonzero}"
            f" balance {reject_balance:.3f}"
        )
    top_scoreboard = row.get("micro_op_top_scoreboard_wait", "")
    if top_scoreboard:
        first = top_scoreboard.split(";", 1)[0].strip()
        if first:
            issues.append(f"top scoreboard {first}")
    top_scoreboard_edge = row.get("micro_op_top_scoreboard_wait_edge", "")
    if top_scoreboard_edge:
        first = top_scoreboard_edge.split(";", 1)[0].strip()
        if first:
            issues.append(f"top scoreboard edge {first}")
    top_cq_dep = (
        row.get("top_cq_release_pending_dependency_not_ready", "")
        or row.get("top_cq_release_dependency_not_ready", "")
    )
    if top_cq_dep:
        issues.append(f"CQ dep {top_cq_dep.split(';', 1)[0].strip()}")
    if not issues:
        return "no immediate fidelity gap"
    return "; ".join(issues[:8])


def build_command(
    args: argparse.Namespace,
    service_units: int,
    scale_divisor: int,
    async_depth: int,
    residency: int,
    producer_commands: int,
    step_dir: Path,
) -> list[str]:
    command = [
        sys.executable,
        str(MATRIX),
        "--profile",
        "iodepth",
        "--scenarios",
        scenario_name(service_units),
        "--gids-storage-backend-model",
        args.gids_storage_backend_model,
        "--config-variant",
        args.config_variant,
        "--threads-scale-divisor",
        str(scale_divisor),
        "--scale-queue-pairs-with-threads",
        "--direct-io-async-depth",
        str(async_depth),
        "--direct-io-producer-commands",
        str(producer_commands),
        "--direct-io-producer-residency",
        str(residency),
        "--direct-io-poll-group-policy",
        args.direct_io_poll_group_policy,
        "--direct-io-drain-mode",
        args.direct_io_drain_mode,
        "--poll-async-explicit-stages",
        args.poll_async_explicit_stages,
        "--max-cycle",
        str(args.max_cycle),
        "--drain-extra-cycle",
        str(args.drain_extra_cycle),
        "--timeout",
        str(args.timeout),
        "--out-dir",
        str(step_dir),
    ]
    if args.config_overrides:
        command.extend(["--config-overrides", args.config_overrides])
    if args.queue_pairs_override > 0:
        command.extend(
            ["--queue-pairs-override", str(args.queue_pairs_override)]
        )
    if args.gids_swarmio_worker_queue_size > 0:
        command.extend(
            [
                "--gids-swarmio-worker-queue-size",
                str(args.gids_swarmio_worker_queue_size),
            ]
        )
    if args.summarize_only:
        command.append("--summarize-only")
    if args.direct_io_eager_sq:
        command.append("--direct-io-eager-sq")
    if args.direct_io_queue_policy:
        command.extend(["--direct-io-queue-policy", args.direct_io_queue_policy])
    if args.keep_l2:
        command.append("--keep-l2")
    else:
        command.append("--disable-l2")
    if args.dry_run:
        command.append("--dry-run")
    return command


def summarize_step(
    step_dir: Path,
    service_units: int,
    scale_divisor: int,
    async_depth: int,
    residency: int,
    producer_commands: int,
    command: list[str],
    returncode: int,
) -> dict[str, str]:
    rows = read_rows(step_dir / "aggregate_summary.csv")
    if not rows:
        return {
            "service_units": str(service_units),
            "threads_scale_divisor": str(scale_divisor),
            "async_depth": str(async_depth),
            "producer_commands": str(producer_commands),
            "producer_residency": str(residency),
            "runner_exit": str(returncode),
            "scenario": scenario_name(service_units),
            "status": "NO_SUMMARY",
            "qd_fidelity_class": "incomplete_drain",
            "qd_scale_class": "unknown",
            "reference_fidelity_class": "unknown",
            "qd_gap_diagnosis": "no aggregate_summary.csv was produced",
            "direct_io_completions": "",
            "direct_io_avg_effective_qd_pressure_fraction": "",
            "direct_io_avg_pending_qd_pressure_fraction": "",
            "direct_io_qd_pressure_dominant_signal": "",
            "runner_seconds": "",
            "gpgpusim_host_timing_total_s": "",
            "runner_command": shlex.join(command),
            "step_dir": str(step_dir),
        }
    row = rows[0]
    queue_pairs = as_int(row.get("queue_pairs"))
    queue_depth = as_int(row.get("queue_depth"))
    qd_capacity = queue_pairs * queue_depth
    threads = as_int(row.get("threads"))
    logical_producer_window = threads * residency * max(1, async_depth)
    configured_commands = as_int(row.get("direct_io_producer_commands_configured"))
    configured_logical_commands = as_int(row.get("direct_io_commands_configured"))
    if configured_commands <= 0:
        configured_commands = configured_logical_commands
    issued_commands = as_int(row.get("direct_io_producer_commands_issued"))
    direct_completions = as_int(row.get("direct_io_completions"))
    logical_producers_started = as_int(
        row.get("direct_io_logical_producers_started")
    )
    completed_rounds_per_resident = (
        direct_completions / logical_producers_started
        if logical_producers_started > 0
        else 0.0
    )
    issued_rounds_per_resident = (
        issued_commands / logical_producers_started
        if logical_producers_started > 0
        else 0.0
    )
    resident_round_gap = max(
        float(producer_commands) - completed_rounds_per_resident, 0.0
    )
    producer_round_completion_ratio = (
        completed_rounds_per_resident / float(producer_commands)
        if producer_commands > 0
        else 0.0
    )
    resident_full_completion_possible = (
        "yes"
        if logical_producers_started > 0
        and completed_rounds_per_resident + 1.0e-9 >= producer_commands
        else "no"
    )
    producer_budget_gap = max(configured_commands - direct_completions, 0)
    producer_issue_gap = max(configured_commands - issued_commands, 0)
    budget_status = producer_budget_status(
        producer_commands,
        configured_commands,
        issued_commands,
        direct_completions,
        row.get("evaluation_class", ""),
        row.get("status", ""),
    )
    host_timing_total_us = as_float(row.get("gpgpusim_host_timing_total_us"))
    out = {
        "service_units": str(service_units),
        "threads_scale_divisor": str(scale_divisor),
        "threads": row.get("threads", ""),
        "active_ssds": row.get("active_ssds", ""),
        "queue_pairs": row.get("queue_pairs", ""),
        "queue_pairs_per_ssd": row.get("queue_pairs_per_ssd", ""),
        "queue_depth": row.get("queue_depth", ""),
        "artifact_qd_capacity": str(qd_capacity) if qd_capacity > 0 else "",
        "logical_producer_window": str(logical_producer_window),
        "logical_producer_window_per_qd": ratio_text(
            logical_producer_window, qd_capacity
        ),
        "configured_commands_per_qd_capacity": ratio_text(
            configured_commands, qd_capacity
        ),
        "issued_commands_per_qd_capacity": ratio_text(
            issued_commands, qd_capacity
        ),
        "completed_commands_per_qd_capacity": ratio_text(
            direct_completions, qd_capacity
        ),
        "direct_io_completions": str(direct_completions),
        "issued_rounds_per_resident": fmt(issued_rounds_per_resident),
        "completed_rounds_per_resident": fmt(completed_rounds_per_resident),
        "resident_round_gap": fmt(resident_round_gap),
        "producer_round_completion_ratio": fmt(
            min(producer_round_completion_ratio, 1.0)
        ),
        "resident_full_completion_possible": resident_full_completion_possible,
        "async_depth": str(async_depth),
        "producer_commands": str(producer_commands),
        "producer_residency": str(residency),
        "producer_model_class": producer_model_class(
            producer_commands, async_depth
        ),
        "direct_io_drain_mode": row.get("direct_io_drain_mode", ""),
        "gids_control_addr_layout": row.get("gids_control_addr_layout", ""),
        "producer_budget_status": budget_status,
        "producer_budget_commands_configured": str(configured_commands),
        "producer_budget_commands_issued": str(issued_commands),
        "producer_budget_commands_completed": str(direct_completions),
        "producer_budget_issue_gap": str(producer_issue_gap),
        "producer_budget_completion_gap": str(producer_budget_gap),
        "producer_budget_issue_ratio": ratio_text(
            issued_commands, configured_commands
        ),
        "producer_budget_completion_ratio": ratio_text(
            direct_completions, configured_commands
        ),
        "runner_exit": str(returncode),
        "scenario": row.get("scenario", scenario_name(service_units)),
        "storage_backend_model": row.get("storage_backend_model", ""),
        "gids_config_swarmio_worker_queue_size": row.get(
            "gids_config_swarmio_worker_queue_size", ""
        ),
        "status": row.get("status", ""),
        "evaluation_class": row.get("evaluation_class", ""),
        "runner_seconds": row.get("runner_seconds", ""),
        "summary_recovered_from_logs": row.get(
            "summary_recovered_from_logs", ""
        ),
        "max_cycle_hit": row.get("max_cycle_hit", ""),
        "gids_completion_drain_limit_hit": row.get(
            "gids_completion_drain_limit_hit", ""
        ),
        "gpgpusim_host_timing_total_us": row.get(
            "gpgpusim_host_timing_total_us", ""
        ),
        "gpgpusim_host_timing_total_s": (
            fmt(host_timing_total_us / 1000000.0)
            if host_timing_total_us > 0.0
            else ""
        ),
        "gpgpusim_host_timing_dram_pct": row.get(
            "gpgpusim_host_timing_dram_pct", ""
        ),
        "gpgpusim_host_timing_l2_pct": row.get(
            "gpgpusim_host_timing_l2_pct", ""
        ),
        "gpgpusim_host_timing_core_pipeline_pct": row.get(
            "gpgpusim_host_timing_core_pipeline_pct", ""
        ),
        "direct_io_queue_policy": row.get("direct_io_queue_policy", ""),
        "direct_io_poll_group_policy": row.get(
            "direct_io_poll_group_policy", ""
        ),
        "direct_io_batch_poll": row.get("direct_io_batch_poll", ""),
        "direct_io_eager_sq": row.get("direct_io_eager_sq", ""),
        "target_miops": row.get("target_miops", ""),
        "storage_miops": row.get("storage_miops", ""),
        "target_ratio": row.get("target_ratio", ""),
        "storage_completion_window_miops": row.get(
            "storage_completion_window_miops", ""
        ),
        "storage_completion_window_target_ratio": row.get(
            "storage_completion_window_target_ratio", ""
        ),
        "storage_completion_window_cycles": row.get(
            "storage_completion_window_cycles", ""
        ),
        "storage_ops": row.get("storage_ops", ""),
        "storage_issue_ops": row.get("storage_issue_ops", ""),
        "global_storage_inflight": row.get(
            "gids_global_storage_inflight", ""
        ),
        "global_storage_inflight_max": row.get(
            "gids_global_storage_inflight_max", ""
        ),
        "global_storage_queue_max": row.get(
            "gids_global_storage_queue_max", ""
        ),
        "global_worker_occupancy": row.get(
            "gids_global_worker_occupancy", ""
        ),
        "global_worker_occupancy_max": row.get(
            "gids_global_worker_occupancy_max", ""
        ),
        "global_worker_queue_max": row.get(
            "gids_global_worker_queue_max", ""
        ),
        "global_commit_occupancy": row.get(
            "gids_global_commit_occupancy", ""
        ),
        "global_commit_occupancy_max": row.get(
            "gids_global_commit_occupancy_max", ""
        ),
        "global_commit_queue_max": row.get(
            "gids_global_commit_queue_max", ""
        ),
        "request_table_current": row.get(
            "gids_global_request_table_current", ""
        ),
        "request_table_max": row.get("gids_global_request_table_max", ""),
        "request_table_entry_cycles": row.get(
            "gids_global_request_table_entry_cycles", ""
        ),
        "dependency_request_cycles": row.get(
            "gids_global_dependency_request_cycles", ""
        ),
        "ldst_outstanding_current": row.get(
            "gids_global_ldst_outstanding_current", ""
        ),
        "ldst_outstanding_max": row.get(
            "gids_global_ldst_outstanding_max", ""
        ),
        "ldst_outstanding_entry_cycles": row.get(
            "gids_global_ldst_outstanding_entry_cycles", ""
        ),
        "retained_warps_current": row.get(
            "gids_global_retained_warps_current", ""
        ),
        "retained_warps_max": row.get(
            "gids_global_retained_warps_max", ""
        ),
        "retained_warp_cycles": row.get(
            "gids_global_retained_warp_cycles", ""
        ),
        "retained_ctas_current": row.get(
            "gids_global_retained_ctas_current", ""
        ),
        "retained_ctas_max": row.get(
            "gids_global_retained_ctas_max", ""
        ),
        "retained_cta_cycles": row.get(
            "gids_global_retained_cta_cycles", ""
        ),
        "retained_register_cycles": row.get(
            "gids_global_retained_register_cycles", ""
        ),
        "retained_shared_byte_cycles": row.get(
            "gids_global_retained_shared_byte_cycles", ""
        ),
        "scoreboard_entries_current": row.get(
            "gids_global_scoreboard_entries_current", ""
        ),
        "scoreboard_entries_max": row.get(
            "gids_global_scoreboard_entries_max", ""
        ),
        "scoreboard_entry_cycles": row.get(
            "gids_global_scoreboard_entry_cycles", ""
        ),
        "native_hbm_queue_current": row.get(
            "gids_native_hbm_queue_current", ""
        ),
        "native_hbm_queue_max": row.get(
            "gids_native_hbm_queue_max", ""
        ),
        "native_hbm_issue_rejections": row.get(
            "gids_native_hbm_issue_rejections", ""
        ),
        "native_hbm_capacity_rejections": row.get(
            "gids_native_hbm_capacity_rejections", ""
        ),
        "storage_request_miops": row.get("storage_request_miops", ""),
        "storage_request_target_ratio": row.get(
            "storage_request_target_ratio", ""
        ),
        "storage_completions": row.get("storage_completions", ""),
        "direct_io_completion_window_miops": row.get(
            "direct_io_completion_window_miops", ""
        ),
        "direct_io_completion_window_target_ratio": row.get(
            "direct_io_completion_window_target_ratio", ""
        ),
        "direct_io_completion_window_cycles": row.get(
            "direct_io_completion_window_cycles", ""
        ),
        "completion_gap": row.get("completion_gap", ""),
        "direct_completion_gap": row.get("direct_completion_gap", ""),
        "direct_io_producer_commands_configured": row.get(
            "direct_io_producer_commands_configured", ""
        ),
        "direct_io_producer_commands_issued": row.get(
            "direct_io_producer_commands_issued", ""
        ),
        "direct_io_logical_producers_started": row.get(
            "direct_io_logical_producers_started", ""
        ),
        "direct_io_max_producer_residency": row.get(
            "direct_io_max_producer_residency", ""
        ),
        "direct_io_resident_producers_completed": row.get(
            "direct_io_resident_producers_completed", ""
        ),
        "direct_io_resident_completion_ratio": row.get(
            "direct_io_resident_completion_ratio", ""
        ),
        "direct_io_resident_completion_cycles_per_resident": row.get(
            "direct_io_resident_completion_cycles_per_resident", ""
        ),
        "direct_io_resident_completion_max_cycles": row.get(
            "direct_io_resident_completion_max_cycles", ""
        ),
        "direct_io_producers_started": row.get(
            "direct_io_producers_started", ""
        ),
        "direct_io_inflight_commands_max": row.get(
            "direct_io_inflight_commands_max", ""
        ),
        "direct_io_pending_commands_max": row.get(
            "direct_io_pending_commands_max", ""
        ),
        "direct_io_producer_refill_attempts": row.get(
            "direct_io_producer_refill_attempts", ""
        ),
        "direct_io_producer_refill_successes": row.get(
            "direct_io_producer_refill_successes", ""
        ),
        "direct_io_producer_refill_success_ratio": row.get(
            "direct_io_producer_refill_success_ratio", ""
        ),
        "direct_io_queue_binding_events": row.get(
            "direct_io_queue_binding_events", ""
        ),
        "direct_io_queue_binding_reuses": row.get(
            "direct_io_queue_binding_reuses", ""
        ),
        "direct_io_queue_binding_reuse_ratio": row.get(
            "direct_io_queue_binding_reuse_ratio", ""
        ),
        "direct_io_queue_binding_accounting_gap": row.get(
            "direct_io_queue_binding_accounting_gap", ""
        ),
        "direct_io_refill_after_completion_events": row.get(
            "direct_io_refill_after_completion_events", ""
        ),
        "direct_io_refill_after_completion_cycles": row.get(
            "direct_io_refill_after_completion_cycles", ""
        ),
        "direct_io_refill_after_completion_cycles_per_event": row.get(
            "direct_io_refill_after_completion_cycles_per_event", ""
        ),
        "direct_io_refill_after_completion_max_cycles": row.get(
            "direct_io_refill_after_completion_max_cycles", ""
        ),
        "direct_io_sq_visibility_cycles_per_event": row.get(
            "direct_io_sq_visibility_cycles_per_event", ""
        ),
        "direct_io_sq_visibility_max_cycles": row.get(
            "direct_io_sq_visibility_max_cycles", ""
        ),
        "breakdown_control_cycles_per_storage_op": row.get(
            "breakdown_control_cycles_per_storage_op", ""
        ),
        "breakdown_control_queue_delay_per_storage_op": row.get(
            "breakdown_control_queue_delay_per_storage_op", ""
        ),
        "breakdown_storage_queue_delay_per_storage_op": row.get(
            "breakdown_storage_queue_delay_per_storage_op", ""
        ),
        "breakdown_cq_scan_entries_per_storage_op": row.get(
            "breakdown_cq_scan_entries_per_storage_op", ""
        ),
        "breakdown_cq_poll_wait_cycles_per_storage_op": row.get(
            "breakdown_cq_poll_wait_cycles_per_storage_op", ""
        ),
        "breakdown_control_event_scan_cycles_per_storage_op": row.get(
            "breakdown_control_event_scan_cycles_per_storage_op", ""
        ),
        "breakdown_control_event_scan_visits_per_storage_op": row.get(
            "breakdown_control_event_scan_visits_per_storage_op", ""
        ),
        "breakdown_control_event_issue_wait_skips_per_storage_op": row.get(
            "breakdown_control_event_issue_wait_skips_per_storage_op", ""
        ),
        "breakdown_control_event_retained_ready_per_storage_op": row.get(
            "breakdown_control_event_retained_ready_per_storage_op", ""
        ),
        "breakdown_control_event_erases_per_storage_op": row.get(
            "breakdown_control_event_erases_per_storage_op", ""
        ),
        "control_event_scan_cycles": row.get("control_event_scan_cycles", ""),
        "control_event_scan_visits": row.get("control_event_scan_visits", ""),
        "control_event_issue_wait_skips": row.get(
            "control_event_issue_wait_skips", ""
        ),
        "control_event_retained_ready": row.get(
            "control_event_retained_ready", ""
        ),
        "control_event_erases": row.get("control_event_erases", ""),
        "micro_op_top_scoreboard_wait": row.get(
            "micro_op_top_scoreboard_wait", ""
        ),
        "micro_op_scoreboard_wait_edge_by_kind": row.get(
            "micro_op_scoreboard_wait_edge_by_kind", ""
        ),
        "micro_op_top_scoreboard_wait_edge": row.get(
            "micro_op_top_scoreboard_wait_edge", ""
        ),
        "top_control_native_rejections": row.get(
            "top_control_native_rejections", ""
        ),
        "control_native_target_read_chunks": row.get(
            "control_native_target_read_chunks", ""
        ),
        "control_native_target_write_chunks": row.get(
            "control_native_target_write_chunks", ""
        ),
        "control_native_target_rejections": row.get(
            "control_native_target_rejections", ""
        ),
        "control_native_target_rejection_nonzero": row.get(
            "control_native_target_rejection_nonzero", ""
        ),
        "control_native_target_rejection_balance_rel_error": row.get(
            "control_native_target_rejection_balance_rel_error", ""
        ),
        "top_control_event_scan_visits": row.get(
            "top_control_event_scan_visits", ""
        ),
        "top_control_event_issue_wait_skips": row.get(
            "top_control_event_issue_wait_skips", ""
        ),
        "top_control_event_retained_ready": row.get(
            "top_control_event_retained_ready", ""
        ),
        "direct_io_batch_flushes": row.get("direct_io_batch_flushes", ""),
        "direct_io_batch_flush_commands_per_flush": row.get(
            "direct_io_batch_flush_commands_per_flush", ""
        ),
        "direct_io_batch_flush_max_commands": row.get(
            "direct_io_batch_flush_max_commands", ""
        ),
        "direct_io_poll_groups_created": row.get(
            "direct_io_poll_groups_created", ""
        ),
        "direct_io_poll_groups_completed": row.get(
            "direct_io_poll_groups_completed", ""
        ),
        "direct_io_poll_group_completion_ratio": row.get(
            "direct_io_poll_group_completion_ratio", ""
        ),
        "direct_io_commands_per_poll_group": row.get(
            "direct_io_commands_per_poll_group", ""
        ),
        "direct_io_poll_group_barrier_cycles_per_group": row.get(
            "direct_io_poll_group_barrier_cycles_per_group", ""
        ),
        "direct_io_poll_group_release_wait_events": row.get(
            "direct_io_poll_group_release_wait_events", ""
        ),
        "direct_io_poll_group_release_wait_cycles_per_event": row.get(
            "direct_io_poll_group_release_wait_cycles_per_event", ""
        ),
        "direct_io_poll_group_release_wait_max_cycles": row.get(
            "direct_io_poll_group_release_wait_max_cycles", ""
        ),
        "direct_io_poll_tokens_created": row.get(
            "direct_io_poll_tokens_created", ""
        ),
        "direct_io_poll_tokens_completed": row.get(
            "direct_io_poll_tokens_completed", ""
        ),
        "direct_io_poll_token_completion_ratio": row.get(
            "direct_io_poll_token_completion_ratio", ""
        ),
        "direct_io_poll_token_group_barrier_wait_cycles_per_token": row.get(
            "direct_io_poll_token_group_barrier_wait_cycles_per_token", ""
        ),
        "direct_io_poll_token_group_barrier_wait_max_cycles": row.get(
            "direct_io_poll_token_group_barrier_wait_max_cycles", ""
        ),
        "direct_io_poll_token_group_cursor_wait_cycles_per_token": row.get(
            "direct_io_poll_token_group_cursor_wait_cycles_per_token", ""
        ),
        "direct_io_poll_token_group_cursor_wait_max_cycles": row.get(
            "direct_io_poll_token_group_cursor_wait_max_cycles", ""
        ),
        "direct_io_poll_token_cq_poll_cycles_per_token": row.get(
            "direct_io_poll_token_cq_poll_cycles_per_token", ""
        ),
        "direct_io_poll_token_cq_poll_max_cycles": row.get(
            "direct_io_poll_token_cq_poll_max_cycles", ""
        ),
        "direct_io_poll_token_cq_dequeue_cycles_per_token": row.get(
            "direct_io_poll_token_cq_dequeue_cycles_per_token", ""
        ),
        "direct_io_poll_token_cq_dequeue_max_cycles": row.get(
            "direct_io_poll_token_cq_dequeue_max_cycles", ""
        ),
        "direct_io_poll_token_cid_release_cycles_per_token": row.get(
            "direct_io_poll_token_cid_release_cycles_per_token", ""
        ),
        "direct_io_poll_token_cid_release_max_cycles": row.get(
            "direct_io_poll_token_cid_release_max_cycles", ""
        ),
        "direct_io_poll_token_release_wait_events": row.get(
            "direct_io_poll_token_release_wait_events", ""
        ),
        "direct_io_poll_token_release_wait_cycles_per_event": row.get(
            "direct_io_poll_token_release_wait_cycles_per_event", ""
        ),
        "direct_io_poll_token_release_wait_max_cycles": row.get(
            "direct_io_poll_token_release_wait_max_cycles", ""
        ),
        "direct_io_poll_tokens_pending": row.get(
            "direct_io_poll_tokens_pending", ""
        ),
        "direct_io_cq_poll_wait_pending": row.get(
            "direct_io_cq_poll_wait_pending", ""
        ),
        "direct_io_cq_poll_wait_pending_native_reads": row.get(
            "direct_io_cq_poll_wait_pending_native_reads", ""
        ),
        "direct_io_cq_release_pending": row.get(
            "direct_io_cq_release_pending", ""
        ),
        "direct_io_cq_release_pending_dependencies": row.get(
            "direct_io_cq_release_pending_dependencies", ""
        ),
        "direct_io_poll_groups_open": row.get("direct_io_poll_groups_open", ""),
        "direct_io_poll_group_release_wait_open": row.get(
            "direct_io_poll_group_release_wait_open", ""
        ),
        "direct_io_cq_poll_wait_pending_per_poll_token": row.get(
            "direct_io_cq_poll_wait_pending_per_poll_token", ""
        ),
        "direct_io_cq_release_pending_per_poll_token": row.get(
            "direct_io_cq_release_pending_per_poll_token", ""
        ),
        "storage_issue_pending": row.get("storage_issue_pending", ""),
        "storage_issue_pending_deferred_sq": row.get(
            "storage_issue_pending_deferred_sq", ""
        ),
        "storage_issue_pending_sq_ticket_not_issued": row.get(
            "storage_issue_pending_sq_ticket_not_issued", ""
        ),
        "storage_issue_pending_sq_commit_wait": row.get(
            "storage_issue_pending_sq_commit_wait", ""
        ),
        "storage_issue_pending_sq_commit_done": row.get(
            "storage_issue_pending_sq_commit_done", ""
        ),
        "storage_issue_pending_with_deps": row.get(
            "storage_issue_pending_with_deps", ""
        ),
        "storage_issue_pending_ready_deps": row.get(
            "storage_issue_pending_ready_deps", ""
        ),
        "storage_issue_pending_not_ready_deps": row.get(
            "storage_issue_pending_not_ready_deps", ""
        ),
        "storage_issue_pending_future_deps": row.get(
            "storage_issue_pending_future_deps", ""
        ),
        "storage_issue_pending_max_age": row.get(
            "storage_issue_pending_max_age", ""
        ),
        "top_storage_issue_pending_dependency_not_ready": row.get(
            "top_storage_issue_pending_dependency_not_ready", ""
        ),
        "top_storage_issue_pending_dependency_unissued": row.get(
            "top_storage_issue_pending_dependency_unissued", ""
        ),
        "top_storage_issue_pending_dependency_issue_after": row.get(
            "top_storage_issue_pending_dependency_issue_after", ""
        ),
        "top_storage_issue_pending_dependency_dispatch_future": row.get(
            "top_storage_issue_pending_dependency_dispatch_future", ""
        ),
        "direct_io_queue_sample_events": row.get(
            "direct_io_queue_sample_cycles", ""
        ),
        "direct_io_avg_sq_occupancy": row.get("direct_io_avg_sq_occupancy", ""),
        "direct_io_avg_cq_occupancy": row.get("direct_io_avg_cq_occupancy", ""),
        "direct_io_avg_cid_occupancy": row.get("direct_io_avg_cid_occupancy", ""),
        "direct_io_avg_pending_commands": row.get(
            "direct_io_avg_pending_commands", ""
        ),
        "direct_io_avg_producer_inflight": row.get(
            "direct_io_avg_producer_inflight", ""
        ),
        "direct_io_avg_sq_pressure_fraction": row.get(
            "direct_io_avg_sq_pressure_fraction", ""
        ),
        "direct_io_avg_cid_pressure_fraction": row.get(
            "direct_io_avg_cid_pressure_fraction", ""
        ),
        "direct_io_avg_effective_qd_pressure_fraction": "",
        "direct_io_avg_pending_qd_pressure_fraction": "",
        "direct_io_qd_pressure_dominant_signal": "",
        "queue_pressure_fraction": row.get("queue_pressure_fraction", ""),
        "queue_pressure_max": row.get("queue_pressure_max", ""),
        "sq_occupancy_max": row.get("sq_occupancy_max", ""),
        "cq_occupancy_max": row.get("cq_occupancy_max", ""),
        "cid_occupancy_max": row.get("cid_occupancy_max", ""),
        "direct_io_queue_selection_sum": row.get(
            "direct_io_queue_selection_sum", ""
        ),
        "direct_io_queue_selection_nonzero": row.get(
            "direct_io_queue_selection_nonzero", ""
        ),
        "direct_io_queue_selection_matches_commands": row.get(
            "direct_io_queue_selection_matches_commands", ""
        ),
        "direct_io_controller_selection_sums": row.get(
            "direct_io_controller_selection_sums", ""
        ),
        "direct_io_controller_selection_nonzero": row.get(
            "direct_io_controller_selection_nonzero", ""
        ),
        "direct_io_controller_balance_rel_error": row.get(
            "direct_io_controller_balance_rel_error", ""
        ),
        "storage_issue_queue_selection_nonzero": row.get(
            "storage_issue_queue_selection_nonzero", ""
        ),
        "storage_issue_queue_selection_matches_ops": row.get(
            "storage_issue_queue_selection_matches_ops", ""
        ),
        "storage_issue_controller_selection_sums": row.get(
            "storage_issue_controller_selection_sums", ""
        ),
        "storage_issue_controller_selection_nonzero": row.get(
            "storage_issue_controller_selection_nonzero", ""
        ),
        "storage_issue_controller_balance_rel_error": row.get(
            "storage_issue_controller_balance_rel_error", ""
        ),
        "direct_io_producer_dispatch_waits": row.get(
            "direct_io_producer_dispatch_waits", ""
        ),
        "direct_io_producer_async_depth_waits": row.get(
            "direct_io_producer_async_depth_waits", ""
        ),
        "direct_io_producer_dormant_wait_events": row.get(
            "direct_io_producer_dormant_wait_events", ""
        ),
        "direct_io_producer_dormant_wakeups": row.get(
            "direct_io_producer_dormant_wakeups", ""
        ),
        "direct_io_producer_dormant_wait_cycles": row.get(
            "direct_io_producer_dormant_wait_cycles", ""
        ),
        "direct_io_producer_dormant_wait_cycles_per_event": row.get(
            "direct_io_producer_dormant_wait_cycles_per_event", ""
        ),
        "direct_io_producer_resident_hol_skips": row.get(
            "direct_io_producer_resident_hol_skips", ""
        ),
        "direct_io_dormant_producers": row.get(
            "direct_io_dormant_producers", ""
        ),
        "direct_io_max_dormant_producers": row.get(
            "direct_io_max_dormant_producers", ""
        ),
        "direct_io_producer_blocked_sq": row.get("direct_io_producer_blocked_sq", ""),
        "direct_io_producer_blocked_cq": row.get("direct_io_producer_blocked_cq", ""),
        "direct_io_producer_blocked_cid": row.get(
            "direct_io_producer_blocked_cid", ""
        ),
        "poll_async_explicit_stages": row.get(
            "poll_async_explicit_stages", ""
        ),
        "poll_async_stage_scheduled": row.get(
            "poll_async_stage_scheduled", ""
        ),
        "poll_async_stage_completed": row.get(
            "poll_async_stage_completed", ""
        ),
        "poll_async_stage_ready_wakeups": row.get(
            "poll_async_stage_ready_wakeups", ""
        ),
        "control_capture_events_elided": row.get(
            "control_capture_events_elided", ""
        ),
        "control_memory_partitions": row.get(
            "control_memory_partitions", ""
        ),
        "control_buffer_alignment": row.get(
            "control_buffer_alignment", ""
        ),
        "control_kind_target_native_chunks": row.get(
            "control_kind_target_native_chunks", ""
        ),
        "control_kind_target_native_rejections": row.get(
            "control_kind_target_native_rejections", ""
        ),
        "cq_release_scan_visits": row.get("cq_release_scan_visits", ""),
        "cq_release_dependency_wait_cycles": row.get(
            "cq_release_dependency_wait_cycles", ""
        ),
        "cq_release_completion_ratio": row.get(
            "cq_release_completion_ratio", ""
        ),
        "cq_release_scan_visits_per_release": row.get(
            "cq_release_scan_visits_per_release", ""
        ),
        "cq_release_dependency_wait_cycles_per_release": row.get(
            "cq_release_dependency_wait_cycles_per_release", ""
        ),
        "top_cq_release_dependency_blocked": row.get(
            "top_cq_release_dependency_blocked", ""
        ),
        "top_cq_release_dependency_not_ready": row.get(
            "top_cq_release_dependency_not_ready", ""
        ),
        "top_cq_release_dependency_future": row.get(
            "top_cq_release_dependency_future", ""
        ),
        "top_cq_release_pending_dependency": row.get(
            "top_cq_release_pending_dependency", ""
        ),
        "top_cq_release_pending_dependency_ready": row.get(
            "top_cq_release_pending_dependency_ready", ""
        ),
        "top_cq_release_pending_dependency_not_ready": row.get(
            "top_cq_release_pending_dependency_not_ready", ""
        ),
        "top_cq_release_pending_dependency_future": row.get(
            "top_cq_release_pending_dependency_future", ""
        ),
        "top_cq_release_pending_dependency_unissued": row.get(
            "top_cq_release_pending_dependency_unissued", ""
        ),
        "top_cq_release_pending_dependency_issued_wait": row.get(
            "top_cq_release_pending_dependency_issued_wait", ""
        ),
        "top_cq_release_pending_dependency_issue_after": row.get(
            "top_cq_release_pending_dependency_issue_after", ""
        ),
        "top_cq_release_pending_dependency_dispatch_future": row.get(
            "top_cq_release_pending_dependency_dispatch_future", ""
        ),
        "top_cq_release_pending_dependency_next_issue_future": row.get(
            "top_cq_release_pending_dependency_next_issue_future", ""
        ),
        "runner_command": shlex.join(command),
        "step_dir": str(step_dir),
    }
    annotate_qd_pressure_signals(out)
    annotate_reference_coverage(out)
    annotate_poll_async_stage_accounting(out)
    out["qd_fidelity_class"] = classify(out)
    out["qd_scale_class"] = qd_scale_class(out)
    out["qd_gap_diagnosis"] = qd_gap_diagnosis(out)
    return out


def emit_markdown(path: Path, rows: list[dict[str, str]]) -> None:
    lines = [
        "# GIDS QD Saturation Sweep",
        "",
        "This report checks the BaM nvm-block-bench-like direct raw path. "
        "The default scenario follows the artifact benchmark.sh --reqs=1 "
        "ordering: one access_data_async command followed by poll_async. "
        "`target_ratio` uses the whole simulated runtime. "
        "`Window Ratio` uses first-to-last storage completion cycles and "
        "separates steady-state QD pressure from warmup/drain tail.",
        "",
        "| SU | Scale | Threads | QPs | Async | Cmds | Residency | Window/QD | Scale Class | QD Class | Diagnosis | Drain Mode | Target Ratio | MIOPS | Window Ratio | Window MIOPS | Avg SQ Pressure | Avg CID Pressure | Effective QD Pressure | Dominant | Max Pressure | Gap | Dispatch Waits | SQ/CQ/CID Blocks | CQ Release Dependency |",
        "| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: | ---: | ---: | --- | --- |",
    ]
    for row in rows:
        blocks = "/".join(
            (
                row.get("direct_io_producer_blocked_sq", ""),
                row.get("direct_io_producer_blocked_cq", ""),
                row.get("direct_io_producer_blocked_cid", ""),
            )
        )
        lines.append(
            "| {su} | {scale} | {threads} | {qps} | {async_depth} | {cmds} | {residency} | {window_qd} | {scale_class} | {klass} | {diag} | {drain} | {ratio} | {miops} | {window_ratio} | {window_miops} | {sqavg} | {cidavg} | {effavg} | {dominant} | {maxp} | {gap} | {dispatch} | {blocks} | {cqdep} |".format(
                su=row.get("service_units", ""),
                scale=row.get("threads_scale_divisor", ""),
                threads=row.get("threads", ""),
                qps=row.get("queue_pairs", ""),
                async_depth=row.get("async_depth", ""),
                cmds=row.get("producer_commands", ""),
                residency=row.get("producer_residency", ""),
                window_qd=row.get("logical_producer_window_per_qd", ""),
                scale_class=row.get("qd_scale_class", ""),
                drain=row.get("direct_io_drain_mode", ""),
                ratio=row.get("target_ratio", ""),
                miops=row.get("storage_miops", ""),
                window_ratio=row.get(
                    "storage_completion_window_target_ratio", ""
                ),
                window_miops=row.get("storage_completion_window_miops", ""),
                sqavg=row.get("direct_io_avg_sq_pressure_fraction", ""),
                cidavg=row.get("direct_io_avg_cid_pressure_fraction", ""),
                effavg=row.get(
                    "direct_io_avg_effective_qd_pressure_fraction", ""
                ),
                dominant=row.get("direct_io_qd_pressure_dominant_signal", ""),
                maxp=row.get("queue_pressure_fraction", ""),
                klass=row.get("qd_fidelity_class", ""),
                diag=row.get("qd_gap_diagnosis", ""),
                gap=row.get("completion_gap", ""),
                dispatch=row.get("direct_io_producer_dispatch_waits", ""),
                blocks=blocks,
                cqdep=(
                    row.get("top_cq_release_pending_dependency_not_ready", "")
                    or row.get("top_cq_release_dependency_not_ready", "")
                ),
            )
        )
    lines.extend(
        [
            "",
            "## Published Reference Coverage",
            "",
            "This table is a shape guard, not an accuracy claim. BaM ASPLOS'23 "
            "uses 262,144 threads, 128 QPs, QD1024, and reqs=1. The SwarmIO "
            "paper uses 262,144 threads, 256 QPs, and QD1024, while its "
            "checked-in run_bam-block-bench.sh uses 128 QPs and reqs=32. "
            "Logical producers include producer-residency compression; "
            "carrier Threads alone must not be compared with paper threads.",
            "",
            "| SU | Scale | Reference Class | Logical Producers | BaM QP/QD | BaM Thread Ratio | BaM Order | BaM Exact | SwarmIO Paper QP/QD | SwarmIO Paper Thread Ratio | SwarmIO Paper Shape | SwarmIO Artifact Stream | Note |",
            "| ---: | ---: | --- | ---: | --- | ---: | --- | --- | --- | ---: | --- | --- | --- |",
        ]
    )
    for row in rows:
        lines.append(
            "| {su} | {scale} | {klass} | {logical} | {bam_qd} | {bam_threads} | {bam_order} | {bam_exact} | {swarmio_qd} | {swarmio_threads} | {swarmio_shape} | {artifact_stream} | {note} |".format(
                su=row.get("service_units", ""),
                scale=row.get("threads_scale_divisor", ""),
                klass=row.get("reference_fidelity_class", ""),
                logical=row.get("direct_io_logical_producers_started", ""),
                bam_qd=row.get("bam_asplos23_qp_qd_match", ""),
                bam_threads=row.get("bam_asplos23_logical_thread_ratio", ""),
                bam_order=row.get("bam_asplos23_request_order_match", ""),
                bam_exact=row.get("bam_asplos23_reference_match", ""),
                swarmio_qd=row.get("swarmio_paper26_qp_qd_match", ""),
                swarmio_threads=row.get(
                    "swarmio_paper26_logical_thread_ratio", ""
                ),
                swarmio_shape=row.get(
                    "swarmio_paper26_reference_shape_match", ""
                ),
                artifact_stream=row.get(
                    "swarmio_artifact_request_stream_match", ""
                ),
                note=row.get("reference_fidelity_note", ""),
            )
        )
    lines.extend(
        [
            "",
            "## QP / Controller Detail",
            "",
            "| SU | Scale | Layout | SSDs | QPs/SSD | QD Capacity | Configured/QD | Issued/QD | Completed/QD | Direct Q queues | Direct controller sums | Direct ctrl balance | Storage controller sums | Storage ctrl balance | SQ visibility cyc/event | Batch flush | Poll groups | Cmd/group | PG barrier cyc/group | PG release wait cyc/event | Inflight max | Pending max | CQ release completion | Scan visits/release |",
            "| ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: | --- | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for row in rows:
        batch_flush = ""
        if row.get("direct_io_batch_flushes") or row.get(
            "direct_io_batch_flush_commands_per_flush"
        ):
            batch_flush = (
                f"{row.get('direct_io_batch_flushes', '')}x"
                f"{row.get('direct_io_batch_flush_commands_per_flush', '')}"
            )
        lines.append(
            "| {su} | {scale} | {layout} | {ssds} | {qps_per_ssd} | {capacity} | {configured_qd} | {issued_qd} | {completed_qd} | {qnonzero} | {direct_ctrl} | {direct_balance} | {storage_ctrl} | {storage_balance} | {sqvis} | {batch} | {pollgroups} | {cmdgroup} | {barriergroup} | {pgwait} | {inflight} | {pending} | {cqratio} | {scanper} |".format(
                su=row.get("service_units", ""),
                scale=row.get("threads_scale_divisor", ""),
                layout=row.get("gids_control_addr_layout", ""),
                ssds=row.get("active_ssds", ""),
                qps_per_ssd=row.get("queue_pairs_per_ssd", ""),
                capacity=row.get("artifact_qd_capacity", ""),
                configured_qd=row.get("configured_commands_per_qd_capacity", ""),
                issued_qd=row.get("issued_commands_per_qd_capacity", ""),
                completed_qd=row.get("completed_commands_per_qd_capacity", ""),
                qnonzero=row.get("direct_io_queue_selection_nonzero", ""),
                direct_ctrl=row.get("direct_io_controller_selection_sums", ""),
                direct_balance=row.get(
                    "direct_io_controller_balance_rel_error", ""
                ),
                storage_ctrl=row.get("storage_issue_controller_selection_sums", ""),
                storage_balance=row.get(
                    "storage_issue_controller_balance_rel_error", ""
                ),
                sqvis=row.get("direct_io_sq_visibility_cycles_per_event", ""),
                batch=batch_flush,
                pollgroups=(
                    f"{row.get('direct_io_poll_groups_completed', '')}/"
                    f"{row.get('direct_io_poll_groups_created', '')}"
                ),
                cmdgroup=row.get("direct_io_commands_per_poll_group", ""),
                barriergroup=row.get(
                    "direct_io_poll_group_barrier_cycles_per_group", ""
                ),
                pgwait=row.get(
                    "direct_io_poll_group_release_wait_cycles_per_event", ""
                ),
                inflight=row.get("direct_io_inflight_commands_max", ""),
                pending=row.get("direct_io_pending_commands_max", ""),
                cqratio=row.get("cq_release_completion_ratio", ""),
                scanper=row.get("cq_release_scan_visits_per_release", ""),
            )
        )
    lines.extend(
        [
            "",
            "## Poll Token Stage Detail",
            "",
            "| SU | Scale | Tokens | Pending | Wait/Release/Open groups | Token completion | Group barrier wait/token | Group barrier max | Group cursor wait/token | Group cursor max | CQ poll cyc/token | CQ poll max | CQ dequeue cyc/token | CQ dequeue max | CID release cyc/token | CID release max | Release waits | Release wait cyc/event | Release wait max |",
            "| ---: | ---: | --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for row in rows:
        lines.append(
            "| {su} | {scale} | {tokens_done}/{tokens_created} | {pending} | {wait_pending}/{release_pending}/{open_groups} | {token_ratio} | {barrier_wait} | {barrier_max} | {cursor_wait} | {cursor_max} | {cqpoll} | {cqpollmax} | {dequeue} | {dequeuemax} | {cid} | {cidmax} | {waits} | {waitcyc} | {waitmax} |".format(
                su=row.get("service_units", ""),
                scale=row.get("threads_scale_divisor", ""),
                tokens_done=row.get("direct_io_poll_tokens_completed", ""),
                tokens_created=row.get("direct_io_poll_tokens_created", ""),
                pending=row.get("direct_io_poll_tokens_pending", ""),
                wait_pending=row.get("direct_io_cq_poll_wait_pending", ""),
                release_pending=row.get("direct_io_cq_release_pending", ""),
                open_groups=row.get("direct_io_poll_groups_open", ""),
                token_ratio=row.get("direct_io_poll_token_completion_ratio", ""),
                barrier_wait=row.get(
                    "direct_io_poll_token_group_barrier_wait_cycles_per_token",
                    "",
                ),
                barrier_max=row.get(
                    "direct_io_poll_token_group_barrier_wait_max_cycles", ""
                ),
                cursor_wait=row.get(
                    "direct_io_poll_token_group_cursor_wait_cycles_per_token",
                    "",
                ),
                cursor_max=row.get(
                    "direct_io_poll_token_group_cursor_wait_max_cycles", ""
                ),
                cqpoll=row.get(
                    "direct_io_poll_token_cq_poll_cycles_per_token", ""
                ),
                cqpollmax=row.get("direct_io_poll_token_cq_poll_max_cycles", ""),
                dequeue=row.get(
                    "direct_io_poll_token_cq_dequeue_cycles_per_token", ""
                ),
                dequeuemax=row.get(
                    "direct_io_poll_token_cq_dequeue_max_cycles", ""
                ),
                cid=row.get(
                    "direct_io_poll_token_cid_release_cycles_per_token", ""
                ),
                cidmax=row.get(
                    "direct_io_poll_token_cid_release_max_cycles", ""
                ),
                waits=row.get("direct_io_poll_token_release_wait_events", ""),
                waitcyc=row.get(
                    "direct_io_poll_token_release_wait_cycles_per_event", ""
                ),
                waitmax=row.get(
                    "direct_io_poll_token_release_wait_max_cycles", ""
                ),
            )
        )
    lines.extend(
        [
            "",
            "## Explicit poll_async State Machine",
            "",
            "Stage vectors use: none, CQ visibility, CQ poll, position lock, contiguous head, SQHD release, CID release.",
            "",
            "| SU | Scale | Enabled | Scheduled by stage | Completed by stage | Pending by stage | Stage drain | Dependency wakeups by stage | Captured dependencies elided |",
            "| ---: | ---: | --- | --- | --- | --- | --- | --- | ---: |",
        ]
    )
    for row in rows:
        lines.append(
            "| {su} | {scale} | {enabled} | {scheduled} | {completed} | {pending} | {drain} | {wakeups} | {elided} |".format(
                su=row.get("service_units", ""),
                scale=row.get("threads_scale_divisor", ""),
                enabled=row.get("poll_async_explicit_stages", ""),
                scheduled=row.get("poll_async_stage_scheduled", ""),
                completed=row.get("poll_async_stage_completed", ""),
                pending=row.get("poll_async_stage_pending", ""),
                drain=row.get("poll_async_stage_accounting_complete", ""),
                wakeups=row.get("poll_async_stage_ready_wakeups", ""),
                elided=row.get("control_capture_events_elided", ""),
            )
        )
    lines.extend(
        [
            "",
            "## Resident Producer Detail",
            "",
            "| SU | Scale | Logical producers | Resident completed | Resident completion | Issued rounds/resident | Completed rounds/resident | Required rounds | Round completion | Round gap | Full completion possible | Cyc/resident | Max cyc | Parent carriers | Max residency |",
            "| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: |",
        ]
    )
    for row in rows:
        lines.append(
            "| {su} | {scale} | {started} | {completed} | {ratio} | {issued_rounds} | {completed_rounds} | {required_rounds} | {round_completion} | {round_gap} | {possible} | {cycles} | {max_cycles} | {carriers} | {residency} |".format(
                su=row.get("service_units", ""),
                scale=row.get("threads_scale_divisor", ""),
                started=row.get("direct_io_logical_producers_started", ""),
                completed=row.get("direct_io_resident_producers_completed", ""),
                ratio=row.get("direct_io_resident_completion_ratio", ""),
                issued_rounds=row.get("issued_rounds_per_resident", ""),
                completed_rounds=row.get("completed_rounds_per_resident", ""),
                required_rounds=row.get("producer_commands", ""),
                round_completion=row.get("producer_round_completion_ratio", ""),
                round_gap=row.get("resident_round_gap", ""),
                possible=row.get("resident_full_completion_possible", ""),
                cycles=row.get(
                    "direct_io_resident_completion_cycles_per_resident", ""
                ),
                max_cycles=row.get("direct_io_resident_completion_max_cycles", ""),
                carriers=row.get("direct_io_producers_started", ""),
                residency=row.get("direct_io_max_producer_residency", ""),
            )
        )
    lines.extend(
        [
            "",
            "## Producer Wait Detail",
            "",
            "| SU | Scale | Cmds | Residency | Async Waits | Dispatch Waits | Dormant Waits | Dormant Wakeups | Dormant cyc/event | Refill attempts/success | Queue bind/reuse | Bind gap | Refill-after events | Resident HoL Skips | Max Dormant | Refill cyc/event | Refill max |",
            "| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for row in rows:
        lines.append(
            "| {su} | {scale} | {cmds} | {residency} | {async_waits} | {dispatch_waits} | {dormant_waits} | {dormant_wakeups} | {dormant_cyc} | {refill_attempts}/{refill_successes} | {binds}/{reuses} | {bind_gap} | {refill_after_events} | {hol} | {max_dormant} | {refill_cyc} | {refill_max} |".format(
                su=row.get("service_units", ""),
                scale=row.get("threads_scale_divisor", ""),
                cmds=row.get("producer_commands", ""),
                residency=row.get("producer_residency", ""),
                async_waits=row.get("direct_io_producer_async_depth_waits", ""),
                dispatch_waits=row.get("direct_io_producer_dispatch_waits", ""),
                dormant_waits=row.get(
                    "direct_io_producer_dormant_wait_events", ""
                ),
                dormant_wakeups=row.get(
                    "direct_io_producer_dormant_wakeups", ""
                ),
                dormant_cyc=row.get(
                    "direct_io_producer_dormant_wait_cycles_per_event", ""
                ),
                refill_attempts=row.get(
                    "direct_io_producer_refill_attempts", ""
                ),
                refill_successes=row.get(
                    "direct_io_producer_refill_successes", ""
                ),
                binds=row.get("direct_io_queue_binding_events", ""),
                reuses=row.get("direct_io_queue_binding_reuses", ""),
                bind_gap=row.get("direct_io_queue_binding_accounting_gap", ""),
                refill_after_events=row.get(
                    "direct_io_refill_after_completion_events", ""
                ),
                hol=row.get("direct_io_producer_resident_hol_skips", ""),
                max_dormant=row.get("direct_io_max_dormant_producers", ""),
                refill_cyc=row.get(
                    "direct_io_refill_after_completion_cycles_per_event", ""
                ),
                refill_max=row.get(
                    "direct_io_refill_after_completion_max_cycles", ""
                ),
            )
        )
    lines.extend(
        [
            "",
            "## Run / Host-Time Detail",
            "",
            "| SU | Scale | QPs | Cmds | Status | Max Cycle | Drain Limit | Runner s | Host Timing s | DRAM % | L2 % | Core Pipe % |",
            "| ---: | ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for row in rows:
        lines.append(
            "| {su} | {scale} | {qps} | {cmds} | {status} | {max_cycle} | {limit} | {runner_s} | {host_s} | {dram_pct} | {l2_pct} | {core_pct} |".format(
                su=row.get("service_units", ""),
                scale=row.get("threads_scale_divisor", ""),
                qps=row.get("queue_pairs", ""),
                cmds=row.get("producer_commands", ""),
                status=row.get("status", ""),
                max_cycle=row.get("max_cycle_hit", ""),
                limit=row.get("gids_completion_drain_limit_hit", ""),
                runner_s=row.get("runner_seconds", ""),
                host_s=row.get("gpgpusim_host_timing_total_s", ""),
                dram_pct=row.get("gpgpusim_host_timing_dram_pct", ""),
                l2_pct=row.get("gpgpusim_host_timing_l2_pct", ""),
                core_pct=row.get("gpgpusim_host_timing_core_pipeline_pct", ""),
            )
        )
    lines.extend(
        [
            "",
            "## Control Bottleneck Detail",
            "",
            "| SU | Scale | Control cyc/op | Control qdelay/op | Storage qdelay/op | CQ scan entries/op | CQ poll wait cyc/op | Control event scans/op | Control event issue skips/op | Control retained/op | Top event scans | Top issue skips | Top retained | Top scoreboard wait | Top scoreboard edge | Top native rejection |",
            "| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- | --- | --- | --- | --- |",
        ]
    )
    for row in rows:
        lines.append(
            "| {su} | {scale} | {ctrl} | {ctrl_q} | {storage_q} | {cq_scan} | {cq_wait} | {event_scan} | {event_issue_skip} | {event_retained} | {top_scan} | {top_issue_skip} | {top_retained} | {scoreboard} | {scoreboard_edge} | {native_reject} |".format(
                su=row.get("service_units", ""),
                scale=row.get("threads_scale_divisor", ""),
                ctrl=row.get("breakdown_control_cycles_per_storage_op", ""),
                ctrl_q=row.get("breakdown_control_queue_delay_per_storage_op", ""),
                storage_q=row.get(
                    "breakdown_storage_queue_delay_per_storage_op", ""
                ),
                cq_scan=row.get("breakdown_cq_scan_entries_per_storage_op", ""),
                cq_wait=row.get("breakdown_cq_poll_wait_cycles_per_storage_op", ""),
                event_scan=row.get(
                    "breakdown_control_event_scan_visits_per_storage_op", ""
                ),
                event_issue_skip=row.get(
                    "breakdown_control_event_issue_wait_skips_per_storage_op", ""
                ),
                event_retained=row.get(
                    "breakdown_control_event_retained_ready_per_storage_op", ""
                ),
                top_scan=row.get("top_control_event_scan_visits", ""),
                top_issue_skip=row.get("top_control_event_issue_wait_skips", ""),
                top_retained=row.get("top_control_event_retained_ready", ""),
                scoreboard=row.get("micro_op_top_scoreboard_wait", ""),
                scoreboard_edge=row.get("micro_op_top_scoreboard_wait_edge", ""),
                native_reject=row.get("top_control_native_rejections", ""),
            )
        )
    lines.extend(
        [
            "",
            "## Control Target Partition Detail",
            "",
            "| SU | Scale | Target read chunks | Target write chunks | Target rejections | Reject nonzero | Reject balance |",
            "| ---: | ---: | --- | --- | --- | ---: | ---: |",
        ]
    )
    for row in rows:
        lines.append(
            "| {su} | {scale} | {reads} | {writes} | {rejects} | {nonzero} | {balance} |".format(
                su=row.get("service_units", ""),
                scale=row.get("threads_scale_divisor", ""),
                reads=row.get("control_native_target_read_chunks", ""),
                writes=row.get("control_native_target_write_chunks", ""),
                rejects=row.get("control_native_target_rejections", ""),
                nonzero=row.get("control_native_target_rejection_nonzero", ""),
                balance=row.get(
                    "control_native_target_rejection_balance_rel_error", ""
                ),
            )
        )
    lines.extend(
        [
            "",
            "## Producer Budget Detail",
            "",
            "| SU | Scale | Async | Cmds | Drain Mode | Configured | Issued | Completed | Issue Ratio | Completion Ratio | Issue Gap | Completion Gap | Budget Status |",
            "| ---: | ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |",
        ]
    )
    for row in rows:
        lines.append(
            "| {su} | {scale} | {async_depth} | {cmds} | {drain} | {configured} | {issued} | {completed} | {issue_ratio} | {completion_ratio} | {issue_gap} | {completion_gap} | {status} |".format(
                su=row.get("service_units", ""),
                scale=row.get("threads_scale_divisor", ""),
                async_depth=row.get("async_depth", ""),
                cmds=row.get("producer_commands", ""),
                drain=row.get("direct_io_drain_mode", ""),
                configured=row.get("producer_budget_commands_configured", ""),
                issued=row.get("producer_budget_commands_issued", ""),
                completed=row.get("producer_budget_commands_completed", ""),
                issue_ratio=row.get("producer_budget_issue_ratio", ""),
                completion_ratio=row.get("producer_budget_completion_ratio", ""),
                issue_gap=row.get("producer_budget_issue_gap", ""),
                completion_gap=row.get("producer_budget_completion_gap", ""),
                status=row.get("producer_budget_status", ""),
            )
        )
    lines.extend(
        [
            "",
            "## Storage-Issue Pending Detail",
            "",
            "| SU | Scale | Pending | Deferred SQ | Ticket not issued | SQ commit wait | SQ commit done | With deps | Ready deps | Not-ready deps | Future deps | Max age | Top not-ready deps | Top unissued deps | Top issue-after deps |",
            "| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- | --- |",
        ]
    )
    for row in rows:
        lines.append(
            "| {su} | {scale} | {pending} | {deferred} | {ticket} | {commit_wait} | {commit_done} | {with_deps} | {ready} | {not_ready} | {future} | {age} | {top_not_ready} | {top_unissued} | {top_issue_after} |".format(
                su=row.get("service_units", ""),
                scale=row.get("threads_scale_divisor", ""),
                pending=row.get("storage_issue_pending", ""),
                deferred=row.get("storage_issue_pending_deferred_sq", ""),
                ticket=row.get("storage_issue_pending_sq_ticket_not_issued", ""),
                commit_wait=row.get("storage_issue_pending_sq_commit_wait", ""),
                commit_done=row.get("storage_issue_pending_sq_commit_done", ""),
                with_deps=row.get("storage_issue_pending_with_deps", ""),
                ready=row.get("storage_issue_pending_ready_deps", ""),
                not_ready=row.get("storage_issue_pending_not_ready_deps", ""),
                future=row.get("storage_issue_pending_future_deps", ""),
                age=row.get("storage_issue_pending_max_age", ""),
                top_not_ready=row.get(
                    "top_storage_issue_pending_dependency_not_ready", ""
                ),
                top_unissued=row.get(
                    "top_storage_issue_pending_dependency_unissued", ""
                ),
                top_issue_after=row.get(
                    "top_storage_issue_pending_dependency_issue_after", ""
                ),
            )
        )
    lines.extend(
        [
            "",
            "Interpretation:",
            "",
            "- `sustained_qd_pressure`: throughput is near target and average SQ/CID pressure is high.",
            "- `throughput_ok_effective_qd_pressure`: throughput is near target and an effective QD signal is high, but SQ and CID averages are imbalanced.",
            "- `single_batch_qd_window_complete`: a BaM `iodepth-block --reqs=1`-shaped row filled at least one QD window, drained all direct completions, and has complete poll-token/poll-group accounting. Use it as a single-batch QD window guard, not as persistent multi-round saturation evidence.",
            "- `persistent_qd_window_complete`: a producer_commands>1 row filled at least one QD window, issued and completed the full producer budget, completed poll-token/poll-group accounting, and reached target throughput with high effective QD pressure. This is the preferred large-QP persistent direct raw guard when `gids_completion_drain_limit_hit=0`.",
            "- `throughput_ok_bursty_qd`: throughput is near target, but QD is mostly bursty rather than continuously full.",
            "- `throughput_ok_low_average_qd`: storage target is met without sustained QD pressure; do not use as BaM raw QD-saturation calibration.",
            "- `producer_window_under_qd_capacity`: the logical GPU producer window is smaller than `queue_pairs * queue_depth`, so a clean drain is a correctness guard rather than QD1024 saturation evidence.",
            "- `finite_drain_tail_limited_qd_pressure`: a short producer budget reached QD pressure, drained cleanly, and the completion-window target ratio is high while whole-run throughput is low. This isolates warmup/drain tail from steady-state storage service.",
            "- `qd_pressure_without_target_throughput`: queues fill but completion-window throughput is still below target. Inspect CQ poll token cycles, poll-group barrier cycles, refill-after-completion cycles, and micro-op scoreboard wait before treating the row as BaM raw IOPS evidence.",
            "- `effective_qd_pressure_snapshot_not_drained`: the row created effective QD pressure through CID or producer-pending state, but did not drain before the guard; use it to debug large-QP progress, not as a closed-loop result.",
            "- `single_batch_effective_qd_pressure_snapshot_not_drained`: a one-command-per-resident BaM nvm-block-bench-shaped row reached effective QD pressure but did not drain; debug CQ progress and poll-token accounting before using it as a closed-loop calibration.",
            "- `*_pressure_snapshot_not_drained`: the row created high QD pressure, but timeout/drain limits left completion gaps; use it as a pressure snapshot only.",
            "- SQ pressure can be low when BaM-style SQHD/head release consumes SQ entries quickly. Interpret large-QP rows with `Effective QD Pressure`, `Dominant`, CID pressure, and producer pending/inflight state together.",
            "- `bounded_smoke_not_qd_saturation`: `producer_commands=0` kept the matrix bounded-smoke behavior where each resident producer only emits `async_depth` commands.",
            "- `single_batch_budget_complete`: each resident producer completed one async-depth-sized batch; useful as a correctness guard, not as persistent QD saturation evidence.",
            "- `Drain Mode=producer_budget` keeps direct-I/O producer budgets alive during max-cycle drain; `quiesce` intentionally cuts them for bounded smoke rows.",
            "- `Producer Budget Detail` separates outstanding drain from persistent command-budget completion. A row can have gap 0 and still be a max-cycle-truncated prefix of the configured BaM producer stream.",
            "- `Configured/QD`, `Issued/QD`, and `Completed/QD` compare producer demand, actual issue, and completions against `queue_pairs * queue_depth`; artifact-scale QP128/QD1024 pressure requires these values to be interpreted with controller balance and CQ release progress.",
            "- `Completed rounds/resident` is `direct_io_completions / logical resident producers`. With round-robin persistent producers, `Resident completed` can legitimately stay at zero until this reaches `Cmds`; this separates a true producer completion gap from a multi-round pressure snapshot.",
            "",
        ]
    )
    path.write_text("\n".join(lines), encoding="utf-8")


def split_csv_strings(value: str) -> set[str]:
    return {part.strip() for part in value.split(",") if part.strip()}


def requirement_label(row: dict[str, str]) -> str:
    return (
        f"su{row.get('service_units', '?')}"
        f"/scale{row.get('threads_scale_divisor', '?')}"
        f"/async{row.get('async_depth', '?')}"
        f"/cmds{row.get('producer_commands', '?')}"
        f"/res{row.get('producer_residency', '?')}"
    )


def validate_requirements(
    args: argparse.Namespace, rows: list[dict[str, str]]
) -> list[str]:
    failures: list[str] = []
    required_classes = split_csv_strings(args.require_qd_class)
    required_scale_classes = split_csv_strings(args.require_scale_class)
    required_reference_classes = split_csv_strings(args.require_reference_class)
    for row in rows:
        label = requirement_label(row)
        row_class = row.get("qd_fidelity_class", "")
        if required_classes and row_class not in required_classes:
            failures.append(
                f"{label}: qd_fidelity_class={row_class!r} "
                f"not in {sorted(required_classes)!r}"
            )
        row_scale_class = row.get("qd_scale_class", "")
        if required_scale_classes and row_scale_class not in required_scale_classes:
            failures.append(
                f"{label}: qd_scale_class={row_scale_class!r} "
                f"not in {sorted(required_scale_classes)!r}"
            )
        row_reference_class = row.get("reference_fidelity_class", "")
        if (
            required_reference_classes
            and row_reference_class not in required_reference_classes
        ):
            failures.append(
                f"{label}: reference_fidelity_class={row_reference_class!r} "
                f"not in {sorted(required_reference_classes)!r}"
            )
        if args.require_closed_loop and row.get("evaluation_class") != "closed_loop_complete":
            failures.append(
                f"{label}: evaluation_class={row.get('evaluation_class')!r} "
                "is not closed_loop_complete"
            )
        if args.require_closed_loop:
            required_resource_fields = (
                "global_storage_inflight",
                "global_worker_occupancy",
                "global_commit_occupancy",
                "request_table_current",
                "ldst_outstanding_current",
                "retained_warps_current",
                "retained_ctas_current",
                "scoreboard_entries_current",
                "native_hbm_queue_current",
            )
            missing_resource_fields = [
                name
                for name in required_resource_fields
                if row.get(name, "") in ("", None)
            ]
            if missing_resource_fields:
                failures.append(
                    f"{label}: global resource accounting missing "
                    f"({','.join(missing_resource_fields)})"
                )
            global_storage = as_int(row.get("global_storage_inflight"))
            global_worker = as_int(row.get("global_worker_occupancy"))
            global_commit = as_int(row.get("global_commit_occupancy"))
            request_table = as_int(row.get("request_table_current"))
            ldst_outstanding = as_int(row.get("ldst_outstanding_current"))
            retained_warps = as_int(row.get("retained_warps_current"))
            retained_ctas = as_int(row.get("retained_ctas_current"))
            scoreboard_entries = as_int(row.get("scoreboard_entries_current"))
            if (global_storage or global_worker or global_commit or
                    request_table or ldst_outstanding or retained_warps or
                    retained_ctas or scoreboard_entries):
                failures.append(
                    f"{label}: global resources did not drain "
                    f"(storage={global_storage}, worker={global_worker}, "
                    f"commit={global_commit}, request={request_table}, "
                    f"ldst={ldst_outstanding}, warp={retained_warps}, "
                    f"cta={retained_ctas}, scoreboard={scoreboard_entries})"
                )
            native_hbm_pending = as_int(row.get("native_hbm_queue_current"))
            if native_hbm_pending:
                failures.append(
                    f"{label}: native HBM sidecar queue did not drain "
                    f"(pending={native_hbm_pending})"
                )
        if (
            args.require_budget_complete
            and row.get("producer_budget_status") != "producer_budget_complete"
        ):
            failures.append(
                f"{label}: producer_budget_status="
                f"{row.get('producer_budget_status')!r}"
            )
        if args.require_no_drain_limit_hit:
            drain_limit_hit = as_int(row.get("gids_completion_drain_limit_hit"))
            if drain_limit_hit != 0:
                failures.append(
                    f"{label}: gids_completion_drain_limit_hit={drain_limit_hit}"
                )
        if args.require_poll_token_complete:
            if not direct_poll_token_accounting_complete(row):
                failures.append(
                    f"{label}: direct poll token accounting incomplete "
                    f"(direct_completions={as_int(row.get('direct_io_completions'))}, "
                    f"tokens={as_int(row.get('direct_io_poll_tokens_completed'))}/"
                    f"{as_int(row.get('direct_io_poll_tokens_created'))}, "
                    f"pending={as_int(row.get('direct_io_poll_tokens_pending'))}, "
                    f"groups={as_int(row.get('direct_io_poll_groups_completed'))}/"
                    f"{as_int(row.get('direct_io_poll_groups_created'))}, "
                    f"open={as_int(row.get('direct_io_poll_groups_open'))})"
                )
        if (
            args.require_poll_async_stage_drain
            and not poll_async_stage_accounting_complete(row)
        ):
            failures.append(
                f"{label}: explicit poll_async stage accounting incomplete "
                f"(enabled={row.get('poll_async_explicit_stages')}, "
                f"scheduled={row.get('poll_async_stage_scheduled')}, "
                f"completed={row.get('poll_async_stage_completed')}, "
                f"pending={row.get('poll_async_stage_pending')})"
            )
        if args.min_producer_commands is not None:
            producer_commands = as_int(row.get("producer_commands"))
            if producer_commands < args.min_producer_commands:
                failures.append(
                    f"{label}: producer_commands={producer_commands} "
                    f"< {args.min_producer_commands}"
                )
        if args.max_completion_gap is not None:
            gap = as_int(row.get("completion_gap"))
            if gap > args.max_completion_gap:
                failures.append(
                    f"{label}: completion_gap={gap} > {args.max_completion_gap}"
                )
        if args.min_target_ratio is not None:
            target_ratio = as_float(row.get("target_ratio"))
            if target_ratio < args.min_target_ratio:
                failures.append(
                    f"{label}: target_ratio={target_ratio:.6f} "
                    f"< {args.min_target_ratio:.6f}"
                )
        if args.min_window_target_ratio is not None:
            window_ratio = as_float(row.get("storage_completion_window_target_ratio"))
            if window_ratio < args.min_window_target_ratio:
                failures.append(
                    f"{label}: storage_completion_window_target_ratio="
                    f"{window_ratio:.6f} < {args.min_window_target_ratio:.6f}"
                )
        if args.min_avg_sq_pressure is not None:
            avg_sq = as_float(row.get("direct_io_avg_sq_pressure_fraction"))
            if avg_sq < args.min_avg_sq_pressure:
                failures.append(
                    f"{label}: direct_io_avg_sq_pressure_fraction="
                    f"{avg_sq:.6f} < {args.min_avg_sq_pressure:.6f}"
                )
        if args.min_avg_cid_pressure is not None:
            avg_cid = as_float(row.get("direct_io_avg_cid_pressure_fraction"))
            if avg_cid < args.min_avg_cid_pressure:
                failures.append(
                    f"{label}: direct_io_avg_cid_pressure_fraction="
                    f"{avg_cid:.6f} < {args.min_avg_cid_pressure:.6f}"
                )
        if args.min_avg_effective_pressure is not None:
            effective = as_float(
                row.get("direct_io_avg_effective_qd_pressure_fraction")
            )
            if effective < args.min_avg_effective_pressure:
                failures.append(
                    f"{label}: direct_io_avg_effective_qd_pressure_fraction="
                    f"{effective:.6f} < {args.min_avg_effective_pressure:.6f}"
                )
        if args.min_max_pressure is not None:
            max_pressure = as_float(row.get("queue_pressure_fraction"))
            if max_pressure < args.min_max_pressure:
                failures.append(
                    f"{label}: queue_pressure_fraction={max_pressure:.6f} "
                    f"< {args.min_max_pressure:.6f}"
                )
        if args.min_window_per_qd is not None:
            window_per_qd = as_float(row.get("logical_producer_window_per_qd"))
            if window_per_qd < args.min_window_per_qd:
                failures.append(
                    f"{label}: logical_producer_window_per_qd="
                    f"{window_per_qd:.6f} < {args.min_window_per_qd:.6f}"
                )
    return failures


def write_requirement_report(
    path: Path, failures: list[str], rows: list[dict[str, str]]
) -> None:
    lines: list[str] = []
    if failures:
        lines.append("FAIL: QD saturation requirements were not met.")
        lines.extend(f"- {failure}" for failure in failures)
    else:
        lines.append("PASS: QD saturation requirements were met.")
    if rows:
        lines.append("")
        lines.append("Row diagnostics:")
        for row in rows:
            lines.append(
                "- {label}: scale={scale_class}, qd={qd_class}, "
                "reference={reference}, poll_async_stage_drain={stage_drain}, "
                "budget={budget}, gap={gap}, effective={effective}, "
                "dominant={dominant}, diagnosis={diag}".format(
                    label=requirement_label(row),
                    scale_class=row.get("qd_scale_class", ""),
                    qd_class=row.get("qd_fidelity_class", ""),
                    reference=row.get("reference_fidelity_class", ""),
                    stage_drain=row.get(
                        "poll_async_stage_accounting_complete", ""
                    ),
                    budget=row.get("producer_budget_status", ""),
                    gap=row.get("completion_gap", ""),
                    effective=row.get(
                        "direct_io_avg_effective_qd_pressure_fraction", ""
                    ),
                    dominant=row.get("direct_io_qd_pressure_dominant_signal", ""),
                    diag=row.get("qd_gap_diagnosis", ""),
                )
            )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--service-units", type=parse_csv_ints, default=parse_csv_ints("4,16"))
    parser.add_argument(
        "--thread-scale-divisors",
        type=parse_csv_ints,
        default=parse_csv_ints("128,64"),
    )
    parser.add_argument(
        "--queue-pairs-override",
        type=int,
        default=0,
        help=(
            "Override total QPs after thread scaling. Use 128 for the BaM "
            "raw reference shape and 256 for the SwarmIO paper shape."
        ),
    )
    parser.add_argument(
        "--config-variant",
        default="canonical",
        help="Accel-Sim geometry variant forwarded to the matrix runner.",
    )
    parser.add_argument(
        "--config-overrides",
        default="",
        help=(
            "Semicolon-separated gpgpusim.config overrides. The canonical "
            "H100 idle-SM validation slice uses '-gpgpu_n_clusters 8'."
        ),
    )
    parser.add_argument("--async-depths", type=parse_csv_ints, default=parse_csv_ints("1"))
    parser.add_argument(
        "--producer-commands",
        type=parse_csv_nonnegative_ints,
        default=parse_csv_nonnegative_ints("32"),
        help=(
            "Comma-separated GIDS_DIRECT_IO_PRODUCER_COMMANDS values. The "
            "default 32 makes each resident producer persist past its async "
            "window and refill after completions. Use 0 only for bounded smoke; "
            "0 keeps the matrix scenario default, which uses async depth as the "
            "per-resident command budget and is not QD-saturation evidence."
        ),
    )
    parser.add_argument("--producer-residencies", type=parse_csv_ints, default=parse_csv_ints("32"))
    parser.add_argument(
        "--auto-residency-qdepth",
        action="store_true",
        help=(
            "Ignore --producer-residencies and choose residency per scale so "
            "threads * residency * async_depth reaches queue_pairs * QD. This "
            "is a heavy BaM raw QD pressure mode, not a smoke default."
        ),
    )
    parser.add_argument(
        "--auto-residency-target-pressure",
        type=float,
        default=1.0,
        help=(
            "Target fraction of queue_pairs * QD for "
            "--auto-residency-qdepth."
        ),
    )
    parser.add_argument(
        "--direct-io-poll-group-policy",
        choices=("warp", "producer", "resident", "virtual_warp"),
        default="virtual_warp",
        help=(
            "Forwarded GIDS_DIRECT_IO_POLL_GROUP_POLICY. The QD sweep defaults "
            "to virtual_warp because BaM iodepth-block shares controller/QP "
            "selection within a SIMT warp and then executes the poll loop for "
            "the warp's active lanes."
        ),
    )
    parser.add_argument(
        "--direct-io-queue-policy",
        choices=(
            "bam_round_robin",
            "round_robin",
            "bam_ctrl_round_robin",
            "bam_ctrl_sm",
            "bam_ctrl_round_robin_sm_queue",
            "bam_sm_mod",
            "page_hash",
            "storage_page",
        ),
        default="",
        help=(
            "Optional override for GIDS_DIRECT_IO_QUEUE_POLICY. Empty keeps "
            "the selected matrix scenario default."
        ),
    )
    parser.add_argument(
        "--direct-io-drain-mode",
        choices=("quiesce", "producer_budget"),
        default="quiesce",
        help=(
            "Direct-I/O producer drain semantic. quiesce keeps bounded smoke "
            "runs short by cutting producer budgets at max-cycle drain; "
            "producer_budget keeps issuing until the configured BaM-like "
            "producer budget completes or the wall-clock timeout hits."
        ),
    )
    parser.add_argument(
        "--poll-async-explicit-stages",
        choices=("on", "off"),
        default="on",
        help=(
            "Use the ordered BaM poll_async native-control stage chain. "
            "Select off only for legacy dependency-fanout A/B runs."
        ),
    )
    parser.add_argument(
        "--gids-storage-backend-model",
        choices=("target_ssd_envelope", "swarmio_artifact"),
        default="target_ssd_envelope",
    )
    parser.add_argument(
        "--gids-swarmio-worker-queue-size",
        type=int,
        default=0,
        help=(
            "Override GIDS_SWARMIO_WORKER_QUEUE_SIZE for SwarmIO-backed rows. "
            "Zero keeps the matrix default (4096); use 32768 to match the "
            "checked-in SwarmIO production configuration."
        ),
    )
    parser.add_argument("--max-cycle", type=int, default=100000)
    parser.add_argument(
        "--drain-extra-cycle",
        type=int,
        default=200000,
        help=(
            "Completion-driven drain extra-cycle guard forwarded to the "
            "matrix runner. Use 0 for unlimited simulator-side drain with a "
            "wall-clock timeout."
        ),
    )
    parser.add_argument("--timeout", type=int, default=120)
    parser.add_argument("--direct-io-eager-sq", action="store_true")
    parser.add_argument("--keep-l2", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument(
        "--summarize-only",
        action="store_true",
        help=(
            "Forward --summarize-only to the matrix runner so an existing "
            "sweep can be re-aggregated after report/parser changes without "
            "rerunning AccelSim."
        ),
    )
    parser.add_argument(
        "--require-qd-class",
        default="",
        help=(
            "Comma-separated accepted qd_fidelity_class values. When set, "
            "the sweep exits non-zero if any row is classified outside this "
            "set. Example: --require-qd-class sustained_qd_pressure."
        ),
    )
    parser.add_argument(
        "--require-scale-class",
        default="",
        help=(
            "Comma-separated accepted qd_scale_class values. This prevents a "
            "small smoke row from being accepted as mid-QP or artifact-scale "
            "evidence by accident."
        ),
    )
    parser.add_argument(
        "--require-reference-class",
        default="",
        help=(
            "Comma-separated accepted reference_fidelity_class values. Use "
            "this to prevent a scaled QD-pressure proxy from being reported "
            "as a BaM or SwarmIO published-configuration reproduction."
        ),
    )
    parser.add_argument(
        "--require-closed-loop",
        action="store_true",
        help="Require evaluation_class=closed_loop_complete for every row.",
    )
    parser.add_argument(
        "--require-budget-complete",
        action="store_true",
        help="Require producer_budget_status=producer_budget_complete.",
    )
    parser.add_argument(
        "--require-poll-token-complete",
        action="store_true",
        help=(
            "Require BaM poll_async-style direct poll-token accounting: one "
            "completed poll token per direct completion and all poll groups "
            "closed."
        ),
    )
    parser.add_argument(
        "--require-poll-async-stage-drain",
        action="store_true",
        help=(
            "Require the explicit poll_async state graph to be enabled and "
            "every scheduled CQ visibility/poll/dequeue/SQHD/CID native "
            "control event to complete."
        ),
    )
    parser.add_argument(
        "--require-no-drain-limit-hit",
        action="store_true",
        help="Require gids_completion_drain_limit_hit=0 for every row.",
    )
    parser.add_argument(
        "--min-producer-commands",
        type=int,
        default=None,
        help=(
            "Minimum GIDS_DIRECT_IO_PRODUCER_COMMANDS value. Use 2 or more "
            "when requiring persistent multi-round evidence rather than a "
            "single-batch QD window."
        ),
    )
    parser.add_argument(
        "--max-completion-gap",
        type=int,
        default=None,
        help="Maximum allowed storage/direct completion gap per row.",
    )
    parser.add_argument(
        "--min-target-ratio",
        type=float,
        default=None,
        help="Minimum whole-run storage target ratio per row.",
    )
    parser.add_argument(
        "--min-window-target-ratio",
        type=float,
        default=None,
        help="Minimum first-to-last completion-window target ratio per row.",
    )
    parser.add_argument(
        "--min-avg-sq-pressure",
        type=float,
        default=None,
        help="Minimum sampled average SQ pressure fraction per row.",
    )
    parser.add_argument(
        "--min-avg-cid-pressure",
        type=float,
        default=None,
        help="Minimum sampled average CID pressure fraction per row.",
    )
    parser.add_argument(
        "--min-avg-effective-pressure",
        type=float,
        default=None,
        help=(
            "Minimum effective QD pressure per row: max(avg SQ pressure, "
            "avg CID pressure, avg producer pending+inflight divided by QD)."
        ),
    )
    parser.add_argument(
        "--min-max-pressure",
        type=float,
        default=None,
        help="Minimum observed max queue pressure fraction per row.",
    )
    parser.add_argument(
        "--min-window-per-qd",
        type=float,
        default=None,
        help="Minimum logical producer window divided by queue_pairs * QD.",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("results/gids_qd_saturation_sweep"),
    )
    args = parser.parse_args()
    if args.auto_residency_target_pressure <= 0.0:
        parser.error("--auto-residency-target-pressure must be positive")
    if args.queue_pairs_override < 0:
        parser.error("--queue-pairs-override must be non-negative")
    if args.gids_swarmio_worker_queue_size < 0:
        parser.error("--gids-swarmio-worker-queue-size must be non-negative")

    out_dir = args.out_dir if args.out_dir.is_absolute() else (Path.cwd() / args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    if any(value == 0 for value in args.producer_commands):
        print(
            "warning: producer_commands=0 selects bounded async-depth smoke; "
            "report rows will be tagged bounded_smoke_not_qd_saturation.",
            file=sys.stderr,
        )

    rows: list[dict[str, str]] = []
    rc = 0
    for service_units in args.service_units:
        scenario_name(service_units)
        for scale_divisor in args.thread_scale_divisors:
            for async_depth in args.async_depths:
                for producer_commands in args.producer_commands:
                    residencies = (
                        [
                            auto_residency_for_qdepth(
                                scale_divisor,
                                async_depth,
                                args.auto_residency_target_pressure,
                                args.queue_pairs_override,
                            )
                        ]
                        if args.auto_residency_qdepth
                        else args.producer_residencies
                    )
                    for residency in residencies:
                        step_dir = (
                            out_dir
                            / args.gids_storage_backend_model
                            / (
                                f"su{service_units}_scale{scale_divisor}"
                                f"_async{async_depth}_cmds{producer_commands}"
                                f"_res{residency}"
                            )
                        )
                        command = build_command(
                            args, service_units, scale_divisor, async_depth,
                            residency, producer_commands, step_dir
                        )
                        print("\n### qd step")
                        print(shlex.join(command))
                        if args.dry_run:
                            returncode = 0
                        else:
                            proc = subprocess.run(command, cwd=INTEGRATION_ROOT, check=False)
                            returncode = proc.returncode
                        rc = rc or returncode
                        rows.append(
                            summarize_step(
                                step_dir, service_units, scale_divisor, async_depth,
                                residency, producer_commands, command, returncode
                            )
                        )

    summary_path = out_dir / "qd_saturation_summary.csv"
    report_path = out_dir / "qd_saturation_report.md"
    requirement_path = out_dir / "qd_saturation_requirements.txt"
    write_rows(summary_path, rows)
    emit_markdown(report_path, rows)
    failures = validate_requirements(args, rows)
    write_requirement_report(requirement_path, failures, rows)
    print(f"\nwrote {summary_path}")
    print(f"wrote {report_path}")
    print(f"wrote {requirement_path}")
    if failures:
        for failure in failures:
            print(f"requirement failure: {failure}", file=sys.stderr)
        rc = rc or 1
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
