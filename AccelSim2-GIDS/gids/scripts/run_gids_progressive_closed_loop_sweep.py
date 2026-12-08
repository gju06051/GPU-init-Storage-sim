#!/usr/bin/env python3
"""Run progressive closed-loop GIDS direct/full sweeps.

This wrapper deliberately separates closed-loop accuracy rows from open-loop
QD pressure snapshots. It calls run_bam_swarmio_benchmark_matrix.py at a series
of scaled thread counts and burst sizes, then writes one summary that shows
where direct raw and full GIDS rows still drain all storage/replay/transaction
counters.
"""

from __future__ import annotations

import argparse
import csv
import shlex
import subprocess
import sys
from pathlib import Path


SCRIPT_DIR = Path(__file__).resolve().parent
INTEGRATION_ROOT = SCRIPT_DIR.parent
MATRIX = SCRIPT_DIR / "run_bam_swarmio_benchmark_matrix.py"
BASE_THREADS = 1024


def parse_csv_ints(value: str) -> list[int]:
    out: list[int] = []
    for item in value.split(','):
        item = item.strip()
        if not item:
            continue
        parsed = int(item)
        if parsed <= 0:
            raise argparse.ArgumentTypeError("values must be positive integers")
        out.append(parsed)
    if not out:
        raise argparse.ArgumentTypeError("list must not be empty")
    return out


def scenario_names(service_units: int) -> str:
    target = {4: 10, 16: 40}.get(service_units)
    if target is None:
        raise argparse.ArgumentTypeError(
            "saturation profile currently defines service units 4 and 16"
        )
    suffix = f"su{service_units}_target_{target}miops_512b_smoke"
    return ",".join(
        (
            f"swarmio_direct_burst_{suffix}",
            f"swarmio_full_burst_{suffix}",
        )
    )


def read_rows(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with path.open(newline='', encoding='utf-8', errors='replace') as f:
        return list(csv.DictReader(f))


def write_rows(path: Path, rows: list[dict[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text('', encoding='utf-8')
        return
    fieldnames: list[str] = []
    seen: set[str] = set()
    for row in rows:
        for key in row:
            if key not in seen:
                seen.add(key)
                fieldnames.append(key)
    with path.open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def build_command(
    args: argparse.Namespace,
    threads: int,
    burst: int,
    reads_scale: int,
    async_depth: int,
    step_dir: Path,
) -> list[str]:
    if BASE_THREADS % threads != 0:
        raise ValueError(
            f"thread count {threads} must divide base saturation threads {BASE_THREADS}"
        )
    divisor = BASE_THREADS // threads
    command = [
        sys.executable,
        str(MATRIX),
        "--profile",
        "saturation",
        "--scenarios",
        scenario_names(args.service_units),
        "--gids-storage-backend-model",
        args.gids_storage_backend_model,
        "--threads-scale-divisor",
        str(divisor),
        "--scale-queue-pairs-with-threads",
        "--producer-burst-loads",
        str(burst),
        "--reads-per-thread-scale",
        str(reads_scale),
        "--direct-io-async-depth",
        str(async_depth),
        "--max-cycle",
        str(args.max_cycle),
        "--drain-extra-cycle",
        str(args.drain_extra_cycle),
        "--timeout",
        str(args.timeout),
        "--three-way-report",
        "--out-dir",
        str(step_dir),
    ]
    if args.direct_io_batch_poll:
        command.append("--direct-io-batch-poll")
    if args.disable_l2:
        command.append("--disable-l2")
    if args.summarize_only:
        command.append("--summarize-only")
    if args.dry_run:
        command.append("--dry-run")
    return command


def summarize_step(
    step_dir: Path,
    threads: int,
    burst: int,
    reads_scale: int,
    async_depth: int,
    command: list[str],
    returncode: int,
) -> list[dict[str, str]]:
    rows = read_rows(step_dir / "aggregate_summary.csv")
    out: list[dict[str, str]] = []
    for row in rows:
        out.append(
            {
                "threads": str(threads),
                "burst_loads": str(burst),
                "reads_per_thread_scale": str(reads_scale),
                "direct_io_async_depth_override": str(async_depth),
                "direct_io_batch_poll": row.get("direct_io_batch_poll", ""),
                "runner_exit": str(returncode),
                "scenario": row.get("scenario", ""),
                "path_mode": row.get("path_mode", ""),
                "storage_backend_model": row.get("storage_backend_model", ""),
                "status": row.get("status", ""),
                "evaluation_class": row.get("evaluation_class", ""),
                "closed_loop_complete": row.get("closed_loop_complete", ""),
                "storage_ops": row.get("storage_ops", ""),
                "storage_completions": row.get("storage_completions", ""),
                "completion_gap": row.get("completion_gap", ""),
                "direct_completion_gap": row.get("direct_completion_gap", ""),
                "transaction_gap": row.get("transaction_gap", ""),
                "replay_gap": row.get("replay_gap", ""),
                "storage_miops": row.get("storage_miops", ""),
                "storage_issued_miops": row.get("storage_issued_miops", ""),
                "target_ratio": row.get("target_ratio", ""),
                "storage_issued_target_ratio": row.get(
                    "storage_issued_target_ratio", ""
                ),
                "queue_pressure_fraction": row.get("queue_pressure_fraction", ""),
                "producer_saturation_warning": row.get("producer_saturation_warning", ""),
                "micro_op_top_scoreboard_wait": row.get("micro_op_top_scoreboard_wait", ""),
                "top_control_native_rejections": row.get("top_control_native_rejections", ""),
                "top_control_native_rejection_rates": row.get("top_control_native_rejection_rates", ""),
                "breakdown_control_native_rejections_per_access": row.get("breakdown_control_native_rejections_per_access", ""),
                "breakdown_control_warp_issue_wait_per_event": row.get("breakdown_control_warp_issue_wait_per_event", ""),
                "breakdown_pcie_fabric_queue_delay_per_storage_op": row.get("breakdown_pcie_fabric_queue_delay_per_storage_op", ""),
                "breakdown_shader_replay_wait_cycles_per_access": row.get("breakdown_shader_replay_wait_cycles_per_access", ""),
                "breakdown_cq_poll_wait_cycles_per_storage_op": row.get("breakdown_cq_poll_wait_cycles_per_storage_op", ""),
                "breakdown_cq_scan_entries_per_storage_op": row.get("breakdown_cq_scan_entries_per_storage_op", ""),
                "breakdown_cq_scan_rounds_per_storage_op": row.get("breakdown_cq_scan_rounds_per_storage_op", ""),
                "cq_scan_entries": row.get("cq_scan_entries", ""),
                "cq_scan_rounds": row.get("cq_scan_rounds", ""),
                "breakdown_storage_sched_delay_per_storage_op": row.get("breakdown_storage_sched_delay_per_storage_op", ""),
                "breakdown_dram_cache_service_cycles_per_access": row.get("breakdown_dram_cache_service_cycles_per_access", ""),
                "sq_occupancy_max": row.get("sq_occupancy_max", ""),
                "cq_occupancy_max": row.get("cq_occupancy_max", ""),
                "cid_occupancy_max": row.get("cid_occupancy_max", ""),
                "summary_csv": row.get("summary_csv", ""),
                "step_dir": str(step_dir),
                "runner_command": shlex.join(command),
            }
        )
    if not rows:
        out.append(
            {
                "threads": str(threads),
                "burst_loads": str(burst),
                "reads_per_thread_scale": str(reads_scale),
                "direct_io_async_depth_override": str(async_depth),
                "runner_exit": str(returncode),
                "scenario": "NO_AGGREGATE_SUMMARY",
                "path_mode": "",
                "storage_backend_model": "",
                "status": "NO_SUMMARY",
                "evaluation_class": "incomplete_drain",
                "closed_loop_complete": "0",
                "storage_ops": "",
                "storage_completions": "",
                "completion_gap": "",
                "direct_completion_gap": "",
                "transaction_gap": "",
                "replay_gap": "",
                "storage_miops": "",
                "storage_issued_miops": "",
                "target_ratio": "",
                "storage_issued_target_ratio": "",
                "queue_pressure_fraction": "",
                "producer_saturation_warning": "",
                "micro_op_top_scoreboard_wait": "",
                "top_control_native_rejections": "",
                "top_control_native_rejection_rates": "",
                "breakdown_control_native_rejections_per_access": "",
                "breakdown_control_warp_issue_wait_per_event": "",
                "breakdown_pcie_fabric_queue_delay_per_storage_op": "",
                "breakdown_shader_replay_wait_cycles_per_access": "",
                "breakdown_cq_poll_wait_cycles_per_storage_op": "",
                "breakdown_storage_sched_delay_per_storage_op": "",
                "breakdown_dram_cache_service_cycles_per_access": "",
                "sq_occupancy_max": "",
                "cq_occupancy_max": "",
                "cid_occupancy_max": "",
                "summary_csv": "",
                "step_dir": str(step_dir),
                "runner_command": shlex.join(command),
            }
        )
    return out


def step_complete(rows: list[dict[str, str]]) -> bool:
    real_rows = [row for row in rows if row.get("scenario") != "NO_AGGREGATE_SUMMARY"]
    return bool(real_rows) and all(
        row.get("evaluation_class") == "closed_loop_complete" and row.get("runner_exit") == "0"
        for row in real_rows
    )


def as_float(value: str | None, default: float = 0.0) -> float:
    if value is None or value == "":
        return default
    try:
        return float(value)
    except ValueError:
        return default


def best_row(rows: list[dict[str, str]], key: str) -> dict[str, str] | None:
    best: dict[str, str] | None = None
    best_value = float("-inf")
    for row in rows:
        value = as_float(row.get(key), float("-inf"))
        if value > best_value:
            best_value = value
            best = row
    return best


def row_label(row: dict[str, str] | None) -> str:
    if row is None:
        return ""
    batch_poll = row.get("direct_io_batch_poll", "")
    batch_suffix = f", batch={batch_poll}" if batch_poll else ""
    return (
        f"threads={row.get('threads', '')}, "
        f"reads={row.get('reads_per_thread_scale', '')}, "
        f"async={row.get('direct_io_async_depth_override', '')}, "
        f"burst={row.get('burst_loads', '')}"
        f"{batch_suffix}"
    )


def emit_markdown(path: Path, rows: list[dict[str, str]]) -> None:
    lines = [
        "# GIDS Progressive Closed-Loop Sweep",
        "",
        "This report finds the largest scaled BaM/SwarmIO-shaped row that still drains storage/direct/replay/transaction counters.",
        "Only `closed_loop_complete` rows should be used for BaM/SwarmIO MIOPS error comparison; pressure snapshots are queue diagnostics.",
        "",
        "## Boundary Summary",
        "",
        "| Path | Best Closed-Loop Row | Completion/Target | Completion MIOPS | Max Issued Row | Issued/Target | Issued Gap | Max Queue-Pressure Row | Queue Pressure | Max SQ/CQ/CID | Producer Note |",
        "| --- | --- | ---: | ---: | --- | ---: | ---: | --- | ---: | --- | --- |",
    ]
    path_modes = sorted({row.get("path_mode", "") for row in rows if row.get("path_mode", "")})
    for path_mode in path_modes:
        path_rows = [row for row in rows if row.get("path_mode", "") == path_mode]
        closed_rows = [
            row for row in path_rows
            if row.get("evaluation_class") == "closed_loop_complete"
        ]
        best_closed = best_row(closed_rows, "target_ratio")
        max_issued = best_row(path_rows, "storage_issued_target_ratio")
        max_pressure = best_row(path_rows, "queue_pressure_fraction")
        lines.append(
            "| {path} | {best} | {ratio} | {miops} | {issued_row} | {issued_ratio} | {issued_gap} | {pressure_row} | {pressure} | {sq}/{cq}/{cid} | {note} |".format(
                path=path_mode,
                best=row_label(best_closed),
                ratio=best_closed.get("target_ratio", "") if best_closed else "",
                miops=best_closed.get("storage_miops", "") if best_closed else "",
                issued_row=row_label(max_issued),
                issued_ratio=(
                    max_issued.get("storage_issued_target_ratio", "")
                    if max_issued
                    else ""
                ),
                issued_gap=max_issued.get("completion_gap", "") if max_issued else "",
                pressure_row=row_label(max_pressure),
                pressure=max_pressure.get("queue_pressure_fraction", "") if max_pressure else "",
                sq=max_pressure.get("sq_occupancy_max", "") if max_pressure else "",
                cq=max_pressure.get("cq_occupancy_max", "") if max_pressure else "",
                cid=max_pressure.get("cid_occupancy_max", "") if max_pressure else "",
                note=(max_pressure.get("producer_saturation_warning", "") if max_pressure else ""),
            )
        )
    lines.extend([
        "",
        "| Threads | Reads Scale | Async Depth | Burst | Path | Eval | Status | Completion MIOPS | Completion/Target | Issued MIOPS | Issued/Target | Gap | Tx Gap | Replay Gap | Queue Pressure | Max SQ/CQ/CID | Producer | Top Uop Wait | Ctrl Rej/access | Top Ctrl Rej | P2P Q/op | Replay Wait/access | CQ Poll Wait/op | CQ Scan/op |",
        "| ---: | ---: | ---: | ---: | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- | --- | ---: | --- | ---: | ---: | ---: | ---: |",
    ])
    for row in rows:
        lines.append(
            "| {threads} | {reads} | {async_depth} | {burst} | {path} | {eval} | {status} | {miops} | {ratio} | {issued} | {issued_ratio} | {gap} | {txgap} | {replaygap} | {pressure} | {sq}/{cq}/{cid} | {producer} | {topwait} | {ctrlrej} | {topctrl} | {p2pq} | {replaywait} | {cqpoll} | {cqscan} |".format(
                threads=row.get("threads", ""),
                reads=row.get("reads_per_thread_scale", ""),
                async_depth=row.get("direct_io_async_depth_override", ""),
                burst=row.get("burst_loads", ""),
                path=row.get("path_mode", ""),
                eval=row.get("evaluation_class", ""),
                status=row.get("status", ""),
                miops=row.get("storage_miops", ""),
                ratio=row.get("target_ratio", ""),
                issued=row.get("storage_issued_miops", ""),
                issued_ratio=row.get("storage_issued_target_ratio", ""),
                gap=row.get("completion_gap", ""),
                txgap=row.get("transaction_gap", ""),
                replaygap=row.get("replay_gap", ""),
                pressure=row.get("queue_pressure_fraction", ""),
                sq=row.get("sq_occupancy_max", ""),
                cq=row.get("cq_occupancy_max", ""),
                cid=row.get("cid_occupancy_max", ""),
                producer=row.get("producer_saturation_warning", ""),
                topwait=row.get("micro_op_top_scoreboard_wait", ""),
                ctrlrej=row.get("breakdown_control_native_rejections_per_access", ""),
                topctrl=row.get("top_control_native_rejections", ""),
                p2pq=row.get("breakdown_pcie_fabric_queue_delay_per_storage_op", ""),
                replaywait=row.get("breakdown_shader_replay_wait_cycles_per_access", ""),
                cqpoll=row.get("breakdown_cq_poll_wait_cycles_per_storage_op", ""),
                cqscan=row.get("breakdown_cq_scan_entries_per_storage_op", ""),
            )
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--service-units", type=int, default=4, choices=(4, 16))
    parser.add_argument(
        "--gids-storage-backend-model",
        default="target_ssd_envelope",
        choices=("target_ssd_envelope", "swarmio_artifact"),
    )
    parser.add_argument("--thread-counts", type=parse_csv_ints, default=parse_csv_ints("8,16,32"))
    parser.add_argument("--burst-loads", type=parse_csv_ints, default=parse_csv_ints("1"))
    parser.add_argument(
        "--reads-per-thread-scales",
        type=parse_csv_ints,
        default=parse_csv_ints("1"),
        help=(
            "Comma-separated multipliers forwarded to "
            "run_bam_swarmio_benchmark_matrix.py --reads-per-thread-scale. "
            "Use this to grow closed-loop operation count without changing "
            "thread count."
        ),
    )
    parser.add_argument(
        "--direct-io-async-depths",
        type=parse_csv_ints,
        default=parse_csv_ints("1"),
        help=(
            "Comma-separated GIDS_DIRECT_IO_ASYNC_DEPTH override values for "
            "direct raw rows. Full GIDS rows record the value but ignore it."
        ),
    )
    parser.add_argument(
        "--direct-io-batch-poll",
        action="store_true",
        help=(
            "Forward --direct-io-batch-poll to the matrix runner so direct "
            "raw rows use BaM iodepth-block enqueue-then-poll ordering."
        ),
    )
    parser.add_argument("--max-cycle", type=int, default=200000)
    parser.add_argument("--drain-extra-cycle", type=int, default=200000)
    parser.add_argument("--timeout", type=int, default=180)
    parser.add_argument("--out-dir", type=Path, default=Path("results/gids_progressive_closed_loop_sweep"))
    parser.add_argument("--disable-l2", action="store_true", default=True)
    parser.add_argument("--keep-l2", dest="disable_l2", action="store_false")
    parser.add_argument("--summarize-only", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--stop-on-incomplete", action="store_true")
    parser.add_argument("--fail-on-incomplete", action="store_true")
    args = parser.parse_args()

    out_dir = args.out_dir if args.out_dir.is_absolute() else (Path.cwd() / args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    all_rows: list[dict[str, str]] = []
    incomplete_seen = False
    for threads in args.thread_counts:
        if BASE_THREADS % threads != 0:
            print(
                f"thread count {threads} must divide base saturation threads {BASE_THREADS}",
                file=sys.stderr,
            )
            return 2
        for reads_scale in args.reads_per_thread_scales:
            for async_depth in args.direct_io_async_depths:
                for burst in args.burst_loads:
                    step_dir = (
                        out_dir
                        / f"su{args.service_units}_threads{threads}"
                        / (
                            f"readsx{reads_scale}_async{async_depth}_burst{burst}"
                            + ("_batchpoll" if args.direct_io_batch_poll else "")
                        )
                    )
                    command = build_command(
                        args, threads, burst, reads_scale, async_depth, step_dir
                    )
                    print(
                        f"\n### progressive step: threads={threads} "
                        f"reads_scale={reads_scale} async_depth={async_depth} "
                        f"burst={burst}"
                    )
                    print(shlex.join(command))
                    if args.dry_run:
                        returncode = 0
                        rows = [
                            {
                                "threads": str(threads),
                                "burst_loads": str(burst),
                                "reads_per_thread_scale": str(reads_scale),
                                "direct_io_async_depth_override": str(async_depth),
                                "direct_io_batch_poll": (
                                    "1" if args.direct_io_batch_poll else "0"
                                ),
                                "runner_exit": "0",
                                "scenario": "DRY_RUN",
                                "path_mode": "",
                                "storage_backend_model": args.gids_storage_backend_model,
                                "status": "DRY_RUN",
                                "evaluation_class": "dry_run",
                                "closed_loop_complete": "",
                                "storage_ops": "",
                                "storage_completions": "",
                                "completion_gap": "",
                                "direct_completion_gap": "",
                                "transaction_gap": "",
                                "replay_gap": "",
                                "storage_miops": "",
                                "storage_issued_miops": "",
                                "target_ratio": "",
                                "storage_issued_target_ratio": "",
                                "queue_pressure_fraction": "",
                                "producer_saturation_warning": "",
                                "sq_occupancy_max": "",
                                "cq_occupancy_max": "",
                                "cid_occupancy_max": "",
                                "summary_csv": "",
                                "step_dir": str(step_dir),
                                "runner_command": shlex.join(command),
                            }
                        ]
                        complete = True
                    else:
                        proc = subprocess.run(command, cwd=INTEGRATION_ROOT, check=False)
                        returncode = proc.returncode
                        rows = summarize_step(
                            step_dir, threads, burst, reads_scale, async_depth,
                            command, returncode
                        )
                        complete = step_complete(rows)
                    all_rows.extend(rows)
                    label = "dry_run" if args.dry_run else (
                        "closed_loop_complete" if complete else "not_closed_loop_complete"
                    )
                    print(
                        f"step threads={threads} reads_scale={reads_scale} "
                        f"async_depth={async_depth} burst={burst}: {label}"
                    )
                    if not complete:
                        incomplete_seen = True
                        if args.stop_on_incomplete:
                            break
                if incomplete_seen and args.stop_on_incomplete:
                    break
            if incomplete_seen and args.stop_on_incomplete:
                break
        if incomplete_seen and args.stop_on_incomplete:
            break

    summary_path = out_dir / "progressive_closed_loop_summary.csv"
    report_path = out_dir / "progressive_closed_loop_report.md"
    write_rows(summary_path, all_rows)
    emit_markdown(report_path, all_rows)
    print(f"\nwrote {summary_path}")
    print(f"wrote {report_path}")

    if incomplete_seen and args.fail_on_incomplete:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
