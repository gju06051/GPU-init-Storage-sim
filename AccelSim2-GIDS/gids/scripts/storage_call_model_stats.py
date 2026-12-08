#!/usr/bin/env python3
"""GIDS_STORAGE_CALL_MODEL evidence: parse the blocking storage-call model
statistics from a simulator stdout log and compare two runs (`future`, the
default, vs `blocking`).

The shader statistics block (`shader_core_stats::print`, once per kernel end)
carries

    GIDS storage call model: storage_call_model=<future|blocking>
        storage_block_events=<n> storage_blocked_warp_cycles=<n>
        storage_blocked_warps_current=<n> storage_blocked_warps_max=<n>
        storage_warp_outstanding_max=<n> storage_blocked_cores=<n>
    gids_storage_blocked_warp_cycles_by_core = <csv, one value per shader id>
    gids_storage_block_events_by_core = <csv>
    gpgpu_scheduler_samples = <n>
    gpgpu_scheduler_active_warp_sum = <n>
    gpgpu_scheduler_eligible_warp_sum = <n>
    gpgpu_scheduler_no_eligible_active_samples = <n>

and every GIDS partition echoes the same device-wide reduction next to its M2
and M3-1 knob lines (`gids_backend_t::print`):

    GIDS storage call model partition N: storage_call_model=<...> ...

`storage_block_events` counts the warps' 0 -> 1 transitions of their
outstanding pre-L2 storage access count under `blocking` (one per storage
warp instruction when the warp never has two in flight), `storage_blocked_
warp_cycles` the sum over warps of the cycles each spent ineligible for that
reason (added once per core cycle from the live per-core count, so it is
exact at every snapshot), `storage_blocked_warps_current` the warps blocked
at the snapshot (0 at a clean drain and always under `future`),
`storage_blocked_warps_max` the largest per-core count of simultaneously
blocked warps, `storage_warp_outstanding_max` the largest per-warp
outstanding count under either model (the intra-warp storage MLP: under
`blocking` at most one instruction's sectors) and `storage_blocked_cores`
the cores that blocked at least once.  Blocked warps are ineligible in the
scheduler sample, so `gpgpu_scheduler_no_eligible_active_samples` counts the
scheduler cycles a control wait left idle.

Usage:
    storage_call_model_stats.py FUTURE_RUN_DIR BLOCKING_RUN_DIR [--out compare.json]

where each run dir is a run_bam_benchmark.py --out-dir or a
run_fixed_backend_matrix.py parent (the stdout log is found under raw/ and
tot_sim_cycles is read from raw/summary.csv).
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import re
import sys

ENV_NAME = "GIDS_STORAGE_CALL_MODEL"
ENV_DEFAULT = "future"  # the historical behaviour: only the scoreboard holds the consumer
ENV_VALUES = ("future", "blocking")
# Field order of both evidence lines (shader block and per-partition echo).
CALL_FIELDS = ("storage_call_model", "storage_block_events", "storage_blocked_warp_cycles",
               "storage_blocked_warps_current", "storage_blocked_warps_max",
               "storage_warp_outstanding_max", "storage_blocked_cores")
SCHEDULER_FIELDS = ("gpgpu_scheduler_samples", "gpgpu_scheduler_active_warp_sum",
                    "gpgpu_scheduler_eligible_warp_sum", "gpgpu_scheduler_no_active_samples",
                    "gpgpu_scheduler_no_eligible_active_samples", "gpgpu_scheduler_issue_active_samples")

SHADER_LINE_RE = re.compile(r"^GIDS storage call model: (?P<body>.*?)\s*$", re.M)
PARTITION_LINE_RE = re.compile(r"^GIDS storage call model partition (?P<partition>\d+): (?P<body>.*?)\s*$", re.M)
BY_CORE_RE = re.compile(r"^gids_storage_(?P<name>blocked_warp_cycles|block_events)_by_core = (?P<csv>[0-9,]*)\s*$",
                        re.M)
SCHEDULER_RE = re.compile(r"^(?P<name>gpgpu_scheduler_[a-z_]+) = (?P<value>\d+)\s*$", re.M)


def parse_fields(body: str) -> dict[str, int | str]:
    fields: dict[str, int | str] = {}
    for token in body.split():
        key, separator, value = token.partition("=")
        if not separator or key in fields:
            raise ValueError(f"malformed storage-call token: {token!r}")
        if key == "storage_call_model":
            if value not in ENV_VALUES:
                raise ValueError(f"unknown storage_call_model {value!r}")
            fields[key] = value
        else:
            fields[key] = int(value)
    missing = [name for name in CALL_FIELDS if name not in fields]
    if missing:
        raise ValueError(f"storage-call line lacks {missing}")
    return fields


def parse_csv_ints(text: str) -> list[int]:
    return [int(item) for item in text.split(",") if item != ""]


def parse_storage_call_model_stats(stdout: str) -> dict:
    """Last printed snapshot of every storage-call line; absent statistics stay empty."""
    shader: dict[str, int | str] = {}
    for match in SHADER_LINE_RE.finditer(stdout):
        shader = parse_fields(match.group("body"))
    partitions: dict[int, dict[str, int | str]] = {}
    for match in PARTITION_LINE_RE.finditer(stdout):
        partitions[int(match.group("partition"))] = parse_fields(match.group("body"))
    by_core: dict[str, list[int]] = {}
    for match in BY_CORE_RE.finditer(stdout):
        by_core[match.group("name")] = parse_csv_ints(match.group("csv"))
    scheduler: dict[str, int] = {}
    for match in SCHEDULER_RE.finditer(stdout):
        if match.group("name") in SCHEDULER_FIELDS:
            scheduler[match.group("name")] = int(match.group("value"))
    return {"shader": shader, "partitions": partitions, "by_core": by_core, "scheduler": scheduler}


def check_invariants(stats: dict) -> list[str]:
    """Fail-closed contracts of one run's final snapshot (empty list = consistent)."""
    errors: list[str] = []
    shader = stats["shader"]
    if not shader:
        return ["missing_shader_storage_call_line"]
    blocking = shader["storage_call_model"] == "blocking"
    if shader["storage_blocked_warps_current"] != 0:
        errors.append("storage_call_not_drained:blocked_warps_current")
    if not blocking:
        for field in ("storage_block_events", "storage_blocked_warp_cycles", "storage_blocked_warps_max",
                      "storage_blocked_cores"):
            if shader[field]:
                errors.append(f"blocking_counter_without_blocking_model:{field}")
    if bool(shader["storage_blocked_cores"]) != bool(shader["storage_block_events"]):
        errors.append("blocked_cores_disagree_with_block_events")
    if shader["storage_block_events"] and not shader["storage_blocked_warps_max"]:
        errors.append("block_events_without_blocked_warps_max")
    if shader["storage_blocked_warp_cycles"] and not shader["storage_block_events"]:
        errors.append("blocked_cycles_without_block_events")
    for partition, fields in sorted(stats["partitions"].items()):
        if fields != shader:
            errors.append(f"partition_echo_differs:{partition}")
    by_core = stats["by_core"]
    if by_core.get("blocked_warp_cycles"):
        if sum(by_core["blocked_warp_cycles"]) != shader["storage_blocked_warp_cycles"]:
            errors.append("by_core_blocked_cycles_sum_ne_device_total")
    if by_core.get("block_events"):
        if sum(by_core["block_events"]) != shader["storage_block_events"]:
            errors.append("by_core_block_events_sum_ne_device_total")
        if sum(1 for value in by_core["block_events"] if value) != shader["storage_blocked_cores"]:
            errors.append("by_core_blocked_cores_ne_device_count")
    scheduler = stats["scheduler"]
    if scheduler and blocking and shader["storage_blocked_warp_cycles"]:
        # A blocked warp is sampled as active but never eligible.
        if scheduler.get("gpgpu_scheduler_active_warp_sum", 0) < shader["storage_blocked_warp_cycles"]:
            errors.append("blocked_warp_cycles_exceed_active_warp_samples")
    return errors


def find_stdout_log(run_dir: Path) -> Path:
    logs = sorted((run_dir / "raw").rglob("stdout.log"))
    if len(logs) != 1:
        raise FileNotFoundError(f"expected one raw/**/stdout.log under {run_dir}, found {len(logs)}")
    return logs[0]


def read_summary_row(run_dir: Path) -> dict[str, str]:
    with (run_dir / "raw" / "summary.csv").open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    if len(rows) != 1:
        raise ValueError(f"expected one summary row under {run_dir}, found {len(rows)}")
    return rows[0]


def describe_run(run_dir: Path) -> dict:
    stdout = find_stdout_log(run_dir).read_text(errors="replace")
    summary = read_summary_row(run_dir)
    stats = parse_storage_call_model_stats(stdout)
    shader = stats["shader"]
    scheduler = stats["scheduler"]
    samples = scheduler.get("gpgpu_scheduler_samples", 0)
    return {
        "run_dir": str(run_dir),
        "tot_sim_cycles": int(summary["tot_sim_cycles"]),
        "gids_total_accesses": int(summary.get("gids_total_accesses", 0) or 0),
        "gids_total_hits": int(summary.get("gids_total_hits", 0) or 0),
        "gids_total_misses": int(summary.get("gids_total_misses", 0) or 0),
        "calls": dict(shader),
        "blocked_warp_cycles_by_core": list(stats["by_core"].get("blocked_warp_cycles", [])),
        "block_events_by_core": list(stats["by_core"].get("block_events", [])),
        "scheduler": dict(scheduler),
        "scheduler_no_eligible_active_rate": (scheduler["gpgpu_scheduler_no_eligible_active_samples"] / samples)
        if samples and "gpgpu_scheduler_no_eligible_active_samples" in scheduler else None,
        "errors": check_invariants(stats),
    }


def compare_runs(future_dir: Path, blocking_dir: Path) -> dict:
    future = describe_run(future_dir)
    blocking = describe_run(blocking_dir)
    future_calls, blocking_calls = future["calls"], blocking["calls"]
    errors = [f"future:{error}" for error in future["errors"]] + [f"blocking:{error}" for error in blocking["errors"]]
    if future_calls.get("storage_call_model") != "future":
        errors.append("future_run_model_mismatch")
    if blocking_calls.get("storage_call_model") != "blocking":
        errors.append("blocking_run_model_mismatch")
    future_cycles = future["tot_sim_cycles"]
    return {
        "schema_version": 1,
        "knob": ENV_NAME,
        "future": future,
        "blocking": blocking,
        "blocking_engaged": bool(blocking_calls.get("storage_block_events", 0))
        and bool(blocking_calls.get("storage_blocked_warp_cycles", 0)),
        "same_access_count": future["gids_total_accesses"] == blocking["gids_total_accesses"],
        "tot_sim_cycles_delta": blocking["tot_sim_cycles"] - future_cycles,
        "tot_sim_cycles_ratio": (blocking["tot_sim_cycles"] / future_cycles) if future_cycles else None,
        "block_events": blocking_calls.get("storage_block_events", 0),
        "blocked_warp_cycles": blocking_calls.get("storage_blocked_warp_cycles", 0),
        "blocked_warps_max": blocking_calls.get("storage_blocked_warps_max", 0),
        "warp_outstanding_max_future": future_calls.get("storage_warp_outstanding_max", 0),
        "warp_outstanding_max_blocking": blocking_calls.get("storage_warp_outstanding_max", 0),
        "intra_warp_mlp_reduced": future_calls.get("storage_warp_outstanding_max", 0)
        > blocking_calls.get("storage_warp_outstanding_max", 0),
        "scheduler_no_eligible_active_samples_delta":
        blocking["scheduler"].get("gpgpu_scheduler_no_eligible_active_samples", 0)
        - future["scheduler"].get("gpgpu_scheduler_no_eligible_active_samples", 0),
        "errors": errors,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("future_dir", type=Path)
    parser.add_argument("blocking_dir", type=Path)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args(argv)
    report = compare_runs(args.future_dir, args.blocking_dir)
    text = json.dumps(report, indent=2, sort_keys=True)
    if args.out:
        args.out.write_text(text + "\n")
    print(text)
    return 1 if report["errors"] else 0


if __name__ == "__main__":
    sys.exit(main())
