#!/usr/bin/env python3
"""Analyze AccelSim-GIDS summaries against BaM/SwarmIO paper targets.

This script is intentionally diagnostic. It checks whether a full-path run
actually exercised enough GIDS storage operations to make a paper-level
throughput comparison meaningful, then reports the gap to the configured target.
"""

from __future__ import annotations

import argparse
import csv
import shlex
import sys
from pathlib import Path


def as_float(value: str | None, default: float = 0.0) -> float:
    if value is None or value == "":
        return default
    return float(value)


def as_int(value: str | None, default: int = 0) -> int:
    if value is None or value == "":
        return default
    return int(float(value))


def parse_flag(command: str, flag: str) -> str | None:
    if not command:
        return None
    try:
        parts = shlex.split(command)
    except ValueError:
        return None
    for index, part in enumerate(parts):
        if part == flag and index + 1 < len(parts):
            return parts[index + 1]
    return None


def load_rows(path: Path) -> list[dict[str, str]]:
    candidate = path
    if candidate.is_dir():
        candidate = candidate / "summary.csv"
    with candidate.open(newline="") as csv_file:
        return list(csv.DictReader(csv_file))


def row_target_miops(row: dict[str, str], args: argparse.Namespace) -> float:
    if args.target_miops is not None:
        return args.target_miops
    parsed = parse_flag(row.get("command", ""), "--gids-target-miops")
    if parsed is not None:
        return float(parsed)
    return 0.0


def row_latency_us(row: dict[str, str], args: argparse.Namespace) -> tuple[float, str]:
    if args.target_latency_us is not None:
        return args.target_latency_us, "arg"
    latency_cycles = as_float(row.get("latency"), 0.0)
    core_mhz = as_float(row.get("accelsim_core_freq_mhz"), 0.0)
    if latency_cycles > 0.0 and core_mhz > 0.0:
        return latency_cycles / core_mhz, "summary_latency_cycles"
    return 0.0, "none"


def selected_storage_ops(row: dict[str, str], op: str) -> int:
    reads = as_int(row.get("gids_total_storage_read_requests"))
    writes = as_int(row.get("gids_total_storage_writeback_requests"))
    commits = as_int(row.get("gids_total_swarmio_commit_completions"))
    if op == "read":
        return reads
    if op == "write":
        return writes
    if op == "all":
        return reads + writes
    if writes > 0 and reads == 0:
        return writes
    if commits > 0:
        return commits
    return reads + writes


def analyze_row(row: dict[str, str], args: argparse.Namespace) -> dict[str, str]:
    benchmark = row.get("benchmark", "<unknown>")
    status = row.get("status", "")
    core_mhz = as_float(row.get("accelsim_core_freq_mhz"), 0.0)
    sim_cycles = as_float(row.get("sim_cycles") or row.get("tot_sim_cycles"), 0.0)
    sim_us = sim_cycles / core_mhz if core_mhz > 0.0 else 0.0
    storage_ops = selected_storage_ops(row, args.op)
    achieved_miops = storage_ops / sim_us if sim_us > 0.0 else 0.0

    target_miops = row_target_miops(row, args)
    target_latency_us, latency_source = row_latency_us(row, args)
    required_qd = target_miops * target_latency_us
    queue_depth = as_int(row.get("queue_limit"))
    parsed_num_queues = parse_flag(row.get("command", ""), "--gids-num-queues")
    if args.num_queues is not None:
        num_queues = args.num_queues
    else:
        num_queues = int(parsed_num_queues) if parsed_num_queues else 0
    queue_capacity = queue_depth * num_queues if num_queues > 0 else queue_depth

    reads = as_int(row.get("gids_total_storage_read_requests"))
    writes = as_int(row.get("gids_total_storage_writeback_requests"))
    commits = as_int(row.get("gids_total_swarmio_commit_completions"))
    completion_gap = max(reads + writes - commits, 0)

    dispatches = as_int(row.get("gids_total_swarmio_dispatch_fetches"))
    fetched = as_int(row.get("gids_total_swarmio_dispatch_sqe_fetched"))
    avg_dispatch_batch = fetched / dispatches if dispatches > 0 else 0.0
    max_dispatch_batch = as_int(row.get("gids_max_swarmio_dispatch_batch"))
    worker_queue_peak = as_int(row.get("gids_max_swarmio_worker_queue"))
    pressure_proxy = max(max_dispatch_batch, worker_queue_peak)

    saturation = achieved_miops / target_miops if target_miops > 0.0 else 0.0
    path_active = as_int(row.get("analysis_gids_path_active"))
    pressure_ratio = pressure_proxy / required_qd if required_qd > 0.0 else 0.0

    issues: list[str] = []
    if path_active == 0:
        issues.append("GIDS_PATH_INACTIVE")
    if completion_gap > 0:
        issues.append("COMPLETION_GAP")
    if target_miops > 0.0 and saturation < args.min_saturation:
        issues.append("BELOW_TARGET")
    if required_qd > 0.0 and queue_capacity > 0 and queue_capacity < required_qd:
        issues.append("QUEUE_CAPACITY_LT_LITTLE_QD")
    if required_qd > 0.0 and pressure_ratio < args.min_pressure_ratio:
        issues.append("LOW_QUEUE_PRESSURE")

    if status != "OK":
        verdict = "DIAG"
    elif issues:
        verdict = "CHECK"
    else:
        verdict = "PASS"

    return {
        "benchmark": benchmark,
        "status": status,
        "verdict": verdict,
        "issues": ";".join(issues),
        "storage_ops": str(storage_ops),
        "storage_reads": str(reads),
        "storage_writes": str(writes),
        "commit_completions": str(commits),
        "completion_gap": str(completion_gap),
        "sim_cycles": f"{sim_cycles:.0f}",
        "sim_us": f"{sim_us:.6f}",
        "target_miops": f"{target_miops:.6f}",
        "achieved_miops": f"{achieved_miops:.6f}",
        "saturation": f"{saturation:.6f}",
        "target_latency_us": f"{target_latency_us:.6f}",
        "latency_source": latency_source,
        "little_required_qd": f"{required_qd:.3f}",
        "queue_depth": str(queue_depth),
        "num_queues": str(num_queues),
        "queue_capacity": str(queue_capacity),
        "avg_dispatch_batch": f"{avg_dispatch_batch:.3f}",
        "max_dispatch_batch": str(max_dispatch_batch),
        "worker_queue_peak": str(worker_queue_peak),
        "pressure_proxy": str(pressure_proxy),
        "pressure_ratio": f"{pressure_ratio:.6f}",
        "sq_full": row.get("gids_total_sq_full", ""),
        "cq_full": row.get("gids_total_cq_full", ""),
        "cid_full": row.get("gids_total_cid_full", ""),
        "worker_queue_full": row.get("gids_total_swarmio_worker_queue_full", ""),
    }


def main() -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Compare AccelSim-GIDS summary rows with BaM/SwarmIO-style "
            "throughput and queue-pressure targets."
        )
    )
    parser.add_argument("summaries", nargs="+", type=Path)
    parser.add_argument(
        "--op",
        choices=("auto", "read", "write", "all"),
        default="auto",
        help="Storage operation count used for throughput.",
    )
    parser.add_argument("--target-miops", type=float)
    parser.add_argument(
        "--target-latency-us",
        type=float,
        help=(
            "Paper/device latency used for Little's-law queue-depth estimate. "
            "If omitted, the runner latency column is converted from cycles."
        ),
    )
    parser.add_argument("--min-saturation", type=float, default=0.90)
    parser.add_argument("--min-pressure-ratio", type=float, default=0.50)
    parser.add_argument(
        "--num-queues",
        type=int,
        help=(
            "Native GIDS queue count used for queue-capacity diagnostics. "
            "summary.csv stores the benchmark command, so runner-level "
            "--gids-num-queues is not always recoverable."
        ),
    )
    parser.add_argument("--output", default="-")
    parser.add_argument(
        "--fail-on-check",
        action="store_true",
        help="Return nonzero when any row is not PASS.",
    )
    args = parser.parse_args()

    analyzed: list[dict[str, str]] = []
    for path in args.summaries:
        for row in load_rows(path):
            analyzed.append(analyze_row(row, args))

    if not analyzed:
        print("no summary rows found", file=sys.stderr)
        return 1

    fieldnames = list(analyzed[0].keys())
    if args.output == "-":
        writer = csv.DictWriter(sys.stdout, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(analyzed)
    else:
        output = Path(args.output)
        output.parent.mkdir(parents=True, exist_ok=True)
        with output.open("w", newline="") as csv_file:
            writer = csv.DictWriter(csv_file, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(analyzed)

    if args.fail_on_check and any(row["verdict"] != "PASS" for row in analyzed):
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
