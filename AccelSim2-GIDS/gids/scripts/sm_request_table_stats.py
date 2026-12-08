#!/usr/bin/env python3
"""GIDS_SM_MAX_OUTSTANDING evidence: parse the per-SM pre-L2 storage request
table statistics from a simulator stdout log and compare two runs (knob off
= unbounded vs. on = a finite table).

The shader statistics block (`shader_core_stats::print`, once per kernel end)
carries

    GIDS SM request table: sm_max_outstanding=<limit> sm_dispatched=<n>
        sm_returned=<n> sm_outstanding_current=<n> sm_outstanding_max=<n>
        sm_admit_fail_cycles=<n> sm_divergence_stall_cycles=<n>
        sm_clamped_cores=<n>
    gids_sm_outstanding_max_by_core = <csv, one value per shader id>
    gids_sm_admit_fail_cycles_by_core = <csv>
    gpgpu_stall_shd_mem[gl_mem][gids_admit_fail] = <n>
    gpgpu_stall_shd_mem[gl_mem][gids_divergence] = <n>

and every GIDS partition echoes the same device-wide reduction next to its M2
knob lines (`gids_backend_t::print`):

    GIDS SM request table partition N: sm_max_outstanding=<limit> ...

`sm_dispatched` counts storage mem_fetches the LDST unit diverted pre-L2,
`sm_returned` their replies consumed by the LDST response path (one per
dispatch, loads, atomics, stores and direct-IO completions alike), so
`sm_outstanding_current` = dispatched - returned must read 0 at a clean drain;
`sm_outstanding_max` is the largest per-core high-water mark and cannot exceed
the limit when one is set; `sm_admit_fail_cycles` counts memory_cycle
invocations refused by a full table (stall type GIDS_ADMIT_FAIL, retried next
cycle) and `sm_divergence_stall_cycles` those that left sectors of a
multi-sector storage instruction for a later cycle (GIDS_DIVERGENCE, the
label that replaced COAL_STALL on the intercept path; the total
`gpgpu_n_stall_shd_mem` is unchanged by the relabel).

Usage:
    sm_request_table_stats.py OFF_RUN_DIR ON_RUN_DIR [--out compare.json]

where each run dir is a run_bam_benchmark.py --out-dir (the stdout log is found
under raw/ and tot_sim_cycles is read from raw/summary.csv).
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import re
import sys

ENV_NAME = "GIDS_SM_MAX_OUTSTANDING"
ENV_DEFAULT = 0  # unbounded: the historical behaviour
# Field order of both evidence lines (shader block and per-partition echo).
TABLE_FIELDS = ("sm_max_outstanding", "sm_dispatched", "sm_returned", "sm_outstanding_current",
                "sm_outstanding_max", "sm_admit_fail_cycles", "sm_divergence_stall_cycles",
                "sm_clamped_cores")
STALL_LABELS = ("gids_admit_fail", "gids_divergence")

SHADER_LINE_RE = re.compile(r"^GIDS SM request table: (?P<body>.*?)\s*$", re.M)
PARTITION_LINE_RE = re.compile(r"^GIDS SM request table partition (?P<partition>\d+): (?P<body>.*?)\s*$", re.M)
BY_CORE_RE = re.compile(r"^gids_sm_(?P<name>outstanding_max|admit_fail_cycles)_by_core = (?P<csv>[0-9,]*)\s*$",
                        re.M)
STALL_BREAKDOWN_RE = re.compile(r"^gpgpu_stall_shd_mem\[gl_mem\]\[(?P<label>gids_admit_fail|gids_divergence)\]"
                                r" = (?P<value>\d+)\s*$", re.M)
STALL_TOTAL_RE = re.compile(r"^gpgpu_n_stall_shd_mem = (?P<value>\d+)\s*$", re.M)


def parse_fields(body: str) -> dict[str, int]:
    fields: dict[str, int] = {}
    for token in body.split():
        key, separator, value = token.partition("=")
        if not separator or key in fields:
            raise ValueError(f"malformed request-table token: {token!r}")
        fields[key] = int(value)
    missing = [name for name in TABLE_FIELDS if name not in fields]
    if missing:
        raise ValueError(f"request-table line lacks {missing}")
    return fields


def parse_csv_ints(text: str) -> list[int]:
    return [int(item) for item in text.split(",") if item != ""]


def parse_sm_request_table_stats(stdout: str) -> dict:
    """Last printed snapshot of every request-table line; absent statistics stay empty."""
    shader: dict[str, int] = {}
    for match in SHADER_LINE_RE.finditer(stdout):
        shader = parse_fields(match.group("body"))
    partitions: dict[int, dict[str, int]] = {}
    for match in PARTITION_LINE_RE.finditer(stdout):
        partitions[int(match.group("partition"))] = parse_fields(match.group("body"))
    by_core: dict[str, list[int]] = {}
    for match in BY_CORE_RE.finditer(stdout):
        by_core[match.group("name")] = parse_csv_ints(match.group("csv"))
    stalls: dict[str, int] = {}
    for match in STALL_BREAKDOWN_RE.finditer(stdout):
        stalls[match.group("label")] = int(match.group("value"))
    total = None
    for match in STALL_TOTAL_RE.finditer(stdout):
        total = int(match.group("value"))
    return {"shader": shader, "partitions": partitions, "by_core": by_core,
            "stall_breakdown": stalls, "stall_total": total}


def check_invariants(stats: dict) -> list[str]:
    """Fail-closed contracts of one run's final snapshot (empty list = consistent)."""
    errors: list[str] = []
    shader = stats["shader"]
    if not shader:
        return ["missing_shader_request_table_line"]
    limit = shader["sm_max_outstanding"]
    if shader["sm_dispatched"] != shader["sm_returned"]:
        errors.append("request_table_not_drained:dispatched_ne_returned")
    if shader["sm_outstanding_current"] != 0:
        errors.append("request_table_not_drained:outstanding_current")
    if limit and shader["sm_outstanding_max"] > limit:
        errors.append("request_table_overflow:outstanding_max_gt_limit")
    if limit == 0 and shader["sm_admit_fail_cycles"]:
        errors.append("admit_fail_without_limit")
    if bool(shader["sm_clamped_cores"]) != bool(shader["sm_admit_fail_cycles"]):
        errors.append("clamped_cores_disagree_with_admit_fail_cycles")
    for partition, fields in sorted(stats["partitions"].items()):
        if fields != shader:
            errors.append(f"partition_echo_differs:{partition}")
    by_core = stats["by_core"]
    if "outstanding_max" in by_core and by_core["outstanding_max"]:
        if max(by_core["outstanding_max"]) != shader["sm_outstanding_max"]:
            errors.append("by_core_outstanding_max_ne_device_max")
    if "admit_fail_cycles" in by_core and by_core["admit_fail_cycles"]:
        if sum(by_core["admit_fail_cycles"]) != shader["sm_admit_fail_cycles"]:
            errors.append("by_core_admit_fail_sum_ne_device_total")
        if sum(1 for value in by_core["admit_fail_cycles"] if value) != shader["sm_clamped_cores"]:
            errors.append("by_core_clamped_cores_ne_device_count")
    breakdown = stats["stall_breakdown"]
    if "gids_admit_fail" in breakdown and breakdown["gids_admit_fail"] != shader["sm_admit_fail_cycles"]:
        errors.append("stall_breakdown_admit_fail_ne_table_counter")
    if "gids_divergence" in breakdown and breakdown["gids_divergence"] != shader["sm_divergence_stall_cycles"]:
        errors.append("stall_breakdown_divergence_ne_table_counter")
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
    stats = parse_sm_request_table_stats(stdout)
    shader = stats["shader"]
    by_core = stats["by_core"]
    return {
        "run_dir": str(run_dir),
        "tot_sim_cycles": int(summary["tot_sim_cycles"]),
        "gids_total_accesses": int(summary.get("gids_total_accesses", 0) or 0),
        "gids_total_misses": int(summary.get("gids_total_misses", 0) or 0),
        "stall_shd_mem": int(summary.get("stall_shd_mem", 0) or 0),
        "table": dict(shader),
        "outstanding_max_by_core": list(by_core.get("outstanding_max", [])),
        "admit_fail_cycles_by_core": list(by_core.get("admit_fail_cycles", [])),
        "cores_with_storage_traffic": sum(1 for value in by_core.get("outstanding_max", []) if value),
        "stall_breakdown": dict(stats["stall_breakdown"]),
        "errors": check_invariants(stats),
    }


def compare_runs(off_dir: Path, on_dir: Path) -> dict:
    off = describe_run(off_dir)
    on = describe_run(on_dir)
    off_table, on_table = off["table"], on["table"]
    limit = on_table.get("sm_max_outstanding", 0)
    return {
        "schema_version": 1,
        "knob": ENV_NAME,
        "off": off,
        "on": on,
        "limit": limit,
        "admit_fail_engaged": bool(on_table.get("sm_admit_fail_cycles", 0)),
        "outstanding_clamped": bool(limit) and on_table.get("sm_outstanding_max", 0) <= limit
        and off_table.get("sm_outstanding_max", 0) > limit,
        "same_dispatch_count": off_table.get("sm_dispatched") == on_table.get("sm_dispatched"),
        "tot_sim_cycles_delta": on["tot_sim_cycles"] - off["tot_sim_cycles"],
        "tot_sim_cycles_ratio": (on["tot_sim_cycles"] / off["tot_sim_cycles"]) if off["tot_sim_cycles"] else None,
        "admit_fail_cycles_delta": on_table.get("sm_admit_fail_cycles", 0) - off_table.get("sm_admit_fail_cycles", 0),
        "outstanding_max_delta": on_table.get("sm_outstanding_max", 0) - off_table.get("sm_outstanding_max", 0),
        "divergence_stall_cycles_delta": on_table.get("sm_divergence_stall_cycles", 0)
        - off_table.get("sm_divergence_stall_cycles", 0),
        "stall_shd_mem_delta": on["stall_shd_mem"] - off["stall_shd_mem"],
        "errors": [f"off:{error}" for error in off["errors"]] + [f"on:{error}" for error in on["errors"]],
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("off_dir", type=Path)
    parser.add_argument("on_dir", type=Path)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args(argv)
    report = compare_runs(args.off_dir, args.on_dir)
    text = json.dumps(report, indent=2, sort_keys=True)
    if args.out:
        args.out.write_text(text + "\n")
    print(text)
    return 1 if report["errors"] else 0


if __name__ == "__main__":
    sys.exit(main())
