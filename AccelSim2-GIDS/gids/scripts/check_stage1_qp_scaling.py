#!/usr/bin/env python3
"""Validate retained QP64, BaM QP128, and SwarmIO QP256 Stage 1 drains."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path


CASES = {
    "accelsim2_qp64_lock_audit_exact": {
        "queue_pairs": 64,
        "commands": 65536,
        "scale": "large_qp_holdout",
        "reference": "scaled_qd_proxy",
        "reference_flag": None,
    },
    "accelsim2_bam_qp128_lock_audit_exact": {
        "queue_pairs": 128,
        "commands": 262144,
        "scale": "artifact_qp128_qd1024",
        "reference": "bam_asplos23_exact_shape",
        "reference_flag": "bam_asplos23_reference_match",
    },
    "accelsim2_swarmio_qp256_production_final_exact": {
        "queue_pairs": 256,
        "commands": 262144,
        "scale": "artifact_qp256_qd1024",
        "reference": "swarmio_paper26_exact_shape",
        "reference_flag": "swarmio_paper26_reference_shape_match",
    },
}


def integer(row: dict[str, str], key: str) -> int:
    value = row.get(key, "")
    if value == "":
        raise AssertionError(f"missing required field: {key}")
    return int(float(value))


def floating(row: dict[str, str], key: str) -> float:
    value = row.get(key, "")
    if value == "":
        raise AssertionError(f"missing required field: {key}")
    return float(value)


def stage_vector(row: dict[str, str], key: str) -> list[int]:
    value = row.get(key, "")
    if value == "":
        raise AssertionError(f"missing required field: {key}")
    return [int(item) for item in value.split(",")]


def check_case(path: Path, spec: dict[str, object]) -> dict[str, str]:
    with path.open(newline="", encoding="utf-8") as source:
        rows = list(csv.DictReader(source))
    if len(rows) != 1:
        raise AssertionError(f"{path}: expected one row, found {len(rows)}")
    row = rows[0]
    label = path.parent.name
    expected_qp = int(spec["queue_pairs"])
    expected_commands = int(spec["commands"])

    if row.get("status") != "OK" or integer(row, "runner_exit") != 0:
        raise AssertionError(f"{label}: simulator status/exit is not clean")
    if integer(row, "queue_pairs") != expected_qp:
        raise AssertionError(f"{label}: queue-pair shape changed")
    if integer(row, "queue_depth") != 1024:
        raise AssertionError(f"{label}: expected QD1024")
    for key in (
        "logical_producer_window",
        "producer_budget_commands_configured",
        "producer_budget_commands_issued",
        "producer_budget_commands_completed",
        "direct_io_completions",
        "storage_ops",
        "storage_completions",
    ):
        if integer(row, key) != expected_commands:
            raise AssertionError(
                f"{label}: {key}={row.get(key)}, expected {expected_commands}"
            )
    for key in (
        "completion_gap",
        "direct_completion_gap",
        "max_cycle_hit",
        "gids_completion_drain_limit_hit",
        "global_storage_inflight",
        "global_worker_occupancy",
        "global_commit_occupancy",
        "native_hbm_queue_current",
    ):
        if integer(row, key) != 0:
            raise AssertionError(f"{label}: expected clean zero {key}")

    if integer(row, "poll_async_explicit_stages") != 1:
        raise AssertionError(f"{label}: explicit poll_async stages are disabled")
    scheduled = stage_vector(row, "poll_async_stage_scheduled")
    completed = stage_vector(row, "poll_async_stage_completed")
    pending = stage_vector(row, "poll_async_stage_pending")
    if len(scheduled) != 7 or scheduled != completed:
        raise AssertionError(f"{label}: poll_async stage graph did not drain")
    if any(pending) or row.get("poll_async_stage_accounting_complete") != "yes":
        raise AssertionError(f"{label}: poll_async stage accounting is incomplete")
    if scheduled[1] != expected_commands or scheduled[-1] != expected_commands:
        raise AssertionError(f"{label}: poll_async command boundary count changed")

    if row.get("qd_fidelity_class") != "single_batch_qd_window_complete":
        raise AssertionError(f"{label}: unexpected QD fidelity classification")
    if row.get("qd_scale_class") != spec["scale"]:
        raise AssertionError(f"{label}: unexpected QD scale classification")
    if row.get("reference_fidelity_class") != spec["reference"]:
        raise AssertionError(f"{label}: unexpected reference fidelity class")
    reference_flag = spec["reference_flag"]
    if reference_flag is not None and row.get(str(reference_flag)) != "yes":
        raise AssertionError(f"{label}: exact reference-shape flag is not set")
    target_ratio = floating(row, "storage_completion_window_target_ratio")
    if not 0.90 <= target_ratio <= 1.15:
        raise AssertionError(
            f"{label}: completion-window target ratio {target_ratio:.6f} "
            "is outside [0.90, 1.15]"
        )
    if integer(row, "global_storage_inflight_max") <= 0:
        raise AssertionError(f"{label}: no storage concurrency was observed")
    if integer(row, "sq_occupancy_max") > integer(row, "queue_depth"):
        raise AssertionError(f"{label}: SQ occupancy exceeded configured depth")
    return row


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--results-root",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "results",
    )
    args = parser.parse_args()

    checked: list[tuple[str, dict[str, str]]] = []
    for directory, spec in CASES.items():
        path = args.results_root / directory / "qd_saturation_summary.csv"
        checked.append((directory, check_case(path, spec)))

    print("PASS: QP64/QP128/QP256 Stage 1 shapes all drain exactly.")
    for directory, row in checked:
        print(
            f"  {directory}: QP={row['queue_pairs']}, "
            f"commands={row['storage_completions']}, "
            f"completion-window={floating(row, 'storage_completion_window_miops'):.3f} MIOPS, "
            f"poll-stages=drained"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
