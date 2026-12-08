#!/usr/bin/env python3
"""GIDS_STORAGE_SERVICE evidence: parse the storage-service statistics from a
simulator stdout log and compare two runs (`legacy`, the default, vs
`envelope` / `trace` / `hybrid`).

Every GIDS partition prints, at every kernel end (`gids_backend_t::print`),

    GIDS storage service partition N: storage_service=<legacy|envelope|trace|hybrid>
        service_name=<inline|envelope|trace|hybrid>
        storage_service_submitted=<n> storage_service_refused=<n>
        storage_service_completed=<n> storage_service_parked=<n>
        storage_service_parked_max=<n> storage_service_late_visibility=<n>
        storage_service_late_visibility_cycles=<n>
        storage_service_prediction_mismatches=<n>
        storage_service_core_clock_hz=<hz>
        [service_submitted=<n> service_refused=<n> service_completed=<n>
         service_pending=<n> service_now_ps=<ps> ...service-specific tokens]

The `storage_service_*` fields are the partition's own share of the traffic
(submissions the service accepted, admission refusals it retried like legacy,
completions popped, records parked now -- accepted, completion not yet
popped, 0 at a clean drain -- and at most, completions popped after the cycle
they became visible and by how many cycles, predictions the popped completion
contradicted -- always 0, a mismatch aborts).  The `service_*` tokens are the
process-global service's own counters, identical on every partition
(`service_submitted` = sum over partitions of `storage_service_submitted`).
The envelope adds `service_core_clock_hz` / `service_iops_unit_bytes`; the
trace adds `trace_entries` / `trace_replayed` / `trace_remaining`; the hybrid
adds `hybrid_primary` / `hybrid_reference` / `hybrid_sample_every` /
`hybrid_instructions_seen` / `hybrid_instructions_sampled` / `hybrid_sampled`
/ `hybrid_reference_refused` / `hybrid_reference_completed` /
`hybrid_drift_resolved` / `hybrid_reference_pending` / `hybrid_drift_ps_sum`
/ `hybrid_drift_abs_ps_sum` / `hybrid_max_drift_ps` and the reference's own
tokens prefixed `reference_`.  Under `legacy` no service exists
(`service_name=inline`) and every counter is 0.

Usage:
    storage_service_stats.py BASE_RUN_DIR CANDIDATE_RUN_DIR [--out compare.json]

where each run dir is a run_bam_benchmark.py --out-dir or a
run_fixed_backend_matrix.py parent (the stdout log is found under raw/ and
tot_sim_cycles is read from raw/summary.csv).  The comparison records whether
the two runs are bit-identical in cycles and storage work (the refactor's
contract for `envelope`, and for a `trace` replay of the base run's recorded
latencies).
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import re
import sys

ENV_NAME = "GIDS_STORAGE_SERVICE"
ENV_DEFAULT = "legacy"  # the historical inline per-device path
ENV_VALUES = ("legacy", "envelope", "trace", "hybrid")
SERVICE_NAMES = ("inline", "envelope", "trace", "hybrid")
# Field order of the partition line's own share.
PARTITION_FIELDS = ("storage_service", "service_name", "storage_service_submitted", "storage_service_refused",
                    "storage_service_completed", "storage_service_parked", "storage_service_parked_max",
                    "storage_service_late_visibility", "storage_service_late_visibility_cycles",
                    "storage_service_prediction_mismatches", "storage_service_core_clock_hz")
# The process-global service's tokens that every non-legacy service prints.
SERVICE_FIELDS = ("service_submitted", "service_refused", "service_completed", "service_pending", "service_now_ps")
TRACE_FIELDS = ("trace_entries", "trace_replayed", "trace_remaining")
HYBRID_FIELDS = ("hybrid_primary", "hybrid_reference", "hybrid_sample_every", "hybrid_instructions_seen",
                 "hybrid_instructions_sampled", "hybrid_sampled", "hybrid_reference_refused",
                 "hybrid_reference_completed", "hybrid_drift_resolved", "hybrid_reference_pending",
                 "hybrid_drift_ps_sum", "hybrid_drift_abs_ps_sum", "hybrid_max_drift_ps")
STRING_FIELDS = ("storage_service", "service_name", "hybrid_primary", "hybrid_reference")
# Storage work the two runs must agree on when they claim the same timing.
WORK_FIELDS = ("tot_sim_cycles", "gids_total_accesses", "gids_total_hits", "gids_total_misses",
               "gids_total_storage_read_requests", "gids_total_storage_read_completions",
               "gids_total_storage_writeback_requests", "gids_total_storage_writeback_completions")

PARTITION_LINE_RE = re.compile(r"^GIDS storage service partition (?P<partition>\d+): (?P<body>.*?)\s*$", re.M)
CONSTRUCTION_LINE_RE = re.compile(r"^GIDS storage service: (?P<body>.*?)\s*$", re.M)
TRACE_LINE_RE = re.compile(r"^\s*(?P<lba>\d+)[\s,]+(?P<n_blocks>\d+)[\s,]+(?P<latency_ns>\d*(?:\.\d{1,3})?)\s*$")


def parse_fields(body: str) -> dict[str, int | str]:
    fields: dict[str, int | str] = {}
    for token in body.split():
        key, separator, value = token.partition("=")
        if not separator or not key or key in fields:
            raise ValueError(f"malformed storage-service token: {token!r}")
        if key in STRING_FIELDS:
            fields[key] = value
        else:
            fields[key] = int(value)
    missing = [name for name in PARTITION_FIELDS if name not in fields]
    if missing:
        raise ValueError(f"storage-service line lacks {missing}")
    if fields["storage_service"] not in ENV_VALUES:
        raise ValueError(f"unknown storage_service {fields['storage_service']!r}")
    if fields["service_name"] not in SERVICE_NAMES:
        raise ValueError(f"unknown service_name {fields['service_name']!r}")
    return fields


def parse_storage_service_stats(stdout: str) -> dict:
    """Last printed snapshot of every partition's line plus the construction echo."""
    partitions: dict[int, dict[str, int | str]] = {}
    for match in PARTITION_LINE_RE.finditer(stdout):
        partitions[int(match.group("partition"))] = parse_fields(match.group("body"))
    construction: dict[str, str] = {}
    for match in CONSTRUCTION_LINE_RE.finditer(stdout):
        construction = {}
        for token in match.group("body").split():
            key, separator, value = token.partition("=")
            if not separator or key in construction:
                raise ValueError(f"malformed storage-service construction token: {token!r}")
            construction[key] = value
    return {"partitions": partitions, "construction": construction}


def service_fields(fields: dict[str, int | str]) -> dict[str, int | str]:
    """The process-global part of a partition line (its own share stripped)."""
    return {name: value for name, value in fields.items() if name not in PARTITION_FIELDS}


def check_invariants(stats: dict) -> list[str]:
    """Fail-closed contracts of one run's final snapshot (empty list = consistent)."""
    errors: list[str] = []
    partitions = stats["partitions"]
    if not partitions:
        return ["missing_storage_service_lines"]
    kinds = {fields["storage_service"] for fields in partitions.values()}
    if len(kinds) != 1:
        errors.append("partitions_disagree_on_storage_service")
    kind = next(iter(kinds))
    names = {fields["service_name"] for fields in partitions.values()}
    if len(names) != 1:
        errors.append("partitions_disagree_on_service_name")
    name = next(iter(names))
    expected_name = "inline" if kind == "legacy" else kind
    if name != expected_name:
        errors.append(f"service_name_mismatch:{kind}:{name}")
    global_views = {json.dumps(service_fields(fields), sort_keys=True) for fields in partitions.values()}
    if len(global_views) != 1:
        errors.append("partitions_disagree_on_service_totals")
    submitted = sum(int(fields["storage_service_submitted"]) for fields in partitions.values())
    refused = sum(int(fields["storage_service_refused"]) for fields in partitions.values())
    completed = sum(int(fields["storage_service_completed"]) for fields in partitions.values())
    for partition, fields in sorted(partitions.items()):
        if fields["storage_service_parked"]:
            errors.append(f"storage_service_not_drained:{partition}")
        if fields["storage_service_prediction_mismatches"]:
            errors.append(f"prediction_mismatch:{partition}")
        if int(fields["storage_service_submitted"]) != int(fields["storage_service_completed"]) + \
                int(fields["storage_service_parked"]):
            errors.append(f"submitted_ne_completed_plus_parked:{partition}")
        if int(fields["storage_service_parked_max"]) < int(fields["storage_service_parked"]):
            errors.append(f"parked_exceeds_parked_max:{partition}")
        if bool(fields["storage_service_late_visibility_cycles"]) != bool(fields["storage_service_late_visibility"]):
            errors.append(f"late_visibility_cycles_disagree:{partition}")
        if not int(fields["storage_service_core_clock_hz"]):
            errors.append(f"missing_core_clock:{partition}")
    any_fields = next(iter(partitions.values()))
    if kind == "legacy":
        if submitted or refused or completed or any(
                int(fields["storage_service_parked_max"]) for fields in partitions.values()):
            errors.append("legacy_counted_service_traffic")
        if service_fields(any_fields):
            errors.append("legacy_printed_service_tokens")
        return errors
    for field in SERVICE_FIELDS:
        if field not in any_fields:
            errors.append("missing_service_field:" + field)
    if errors:
        return errors
    if int(any_fields["service_submitted"]) != submitted:
        errors.append("service_submitted_ne_partition_sum")
    if int(any_fields["service_refused"]) != refused:
        errors.append("service_refused_ne_partition_sum")
    if int(any_fields["service_completed"]) != completed:
        errors.append("service_completed_ne_partition_sum")
    if int(any_fields["service_pending"]):
        errors.append("service_pending_not_drained")
    if kind in ("trace", "hybrid"):
        prefix = "" if kind == "trace" else "reference_"
        for field in TRACE_FIELDS:
            if prefix + field not in any_fields:
                errors.append("missing_trace_field:" + prefix + field)
        if not errors:
            entries = int(any_fields[prefix + "trace_entries"])
            replayed = int(any_fields[prefix + "trace_replayed"])
            remaining = int(any_fields[prefix + "trace_remaining"])
            if entries != replayed + remaining:
                errors.append("trace_entries_ne_replayed_plus_remaining")
            if kind == "trace" and replayed != submitted:
                errors.append("trace_replayed_ne_submitted")
    if kind == "hybrid":
        for field in HYBRID_FIELDS:
            if field not in any_fields:
                errors.append("missing_hybrid_field:" + field)
        if not errors:
            if any_fields["hybrid_primary"] != "envelope" or any_fields["hybrid_reference"] != "trace":
                errors.append("hybrid_unexpected_primary_or_reference")
            sampled = int(any_fields["hybrid_sampled"])
            if sampled > submitted:
                errors.append("hybrid_sampled_exceeds_submitted")
            if int(any_fields["hybrid_instructions_sampled"]) > int(any_fields["hybrid_instructions_seen"]):
                errors.append("hybrid_instructions_sampled_exceeds_seen")
            if int(any_fields["hybrid_drift_resolved"]) + int(any_fields["hybrid_reference_pending"]) + \
                    int(any_fields["hybrid_reference_refused"]) != sampled:
                errors.append("hybrid_sampled_ne_resolved_plus_pending_plus_refused")
            if int(any_fields["hybrid_drift_abs_ps_sum"]) < abs(int(any_fields["hybrid_drift_ps_sum"])):
                errors.append("hybrid_abs_drift_below_signed_drift")
            if int(any_fields["hybrid_max_drift_ps"]) and not int(any_fields["hybrid_drift_resolved"]):
                errors.append("hybrid_max_drift_without_resolved_samples")
            if int(any_fields["reference_trace_replayed"]) != sampled - int(any_fields["hybrid_reference_refused"]):
                errors.append("hybrid_reference_replayed_ne_sampled")
    return errors


def parse_trace_file(path: Path) -> list[tuple[int, int, str]]:
    """The recorded / replayed trace: (lba, n_blocks, latency_ns) per non-comment line."""
    entries = []
    for number, raw in enumerate(path.read_text().splitlines(), 1):
        line = raw.split("#", 1)[0]
        if not line.strip():
            continue
        match = TRACE_LINE_RE.match(line)
        if not match or match.group("latency_ns") in ("", "."):
            raise ValueError(f"{path}:{number}: malformed trace line {raw!r}")
        entries.append((int(match.group("lba")), int(match.group("n_blocks")), match.group("latency_ns")))
    return entries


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
    stats = parse_storage_service_stats(stdout)
    partitions = stats["partitions"]
    any_fields = next(iter(partitions.values())) if partitions else {}
    return {
        "run_dir": str(run_dir),
        "work": {field: int(summary.get(field, 0) or 0) for field in WORK_FIELDS},
        "storage_service": any_fields.get("storage_service"),
        "service_name": any_fields.get("service_name"),
        "construction": dict(stats["construction"]),
        "partition_submitted": {str(p): int(f["storage_service_submitted"]) for p, f in sorted(partitions.items())},
        "partition_parked_max": {str(p): int(f["storage_service_parked_max"]) for p, f in sorted(partitions.items())},
        "late_visibility": sum(int(f["storage_service_late_visibility"]) for f in partitions.values()),
        "late_visibility_cycles": sum(int(f["storage_service_late_visibility_cycles"]) for f in partitions.values()),
        "service": service_fields(any_fields),
        "errors": check_invariants(stats),
    }


def compare_runs(base: dict, candidate: dict) -> dict:
    work_identical = base["work"] == candidate["work"]
    submitted = sum(candidate["partition_submitted"].values())
    result = {
        "schema_version": 1,
        "knob": ENV_NAME,
        "base_storage_service": base["storage_service"],
        "candidate_storage_service": candidate["storage_service"],
        "tot_sim_cycles_base": base["work"]["tot_sim_cycles"],
        "tot_sim_cycles_candidate": candidate["work"]["tot_sim_cycles"],
        "tot_sim_cycles_delta": candidate["work"]["tot_sim_cycles"] - base["work"]["tot_sim_cycles"],
        "work_bit_identical": work_identical,
        "candidate_submitted": submitted,
        "candidate_service_engaged": candidate["storage_service"] not in (None, "legacy") and submitted > 0,
        "candidate_storage_reads": candidate["work"]["gids_total_storage_read_completions"],
        "errors": [*("base:" + error for error in base["errors"]),
                   *("candidate:" + error for error in candidate["errors"])],
    }
    # Every storage read and write-back of the candidate went through the
    # service when it is engaged (the per-device path is the only issuer).
    expected = candidate["work"]["gids_total_storage_read_completions"] + \
        candidate["work"]["gids_total_storage_writeback_completions"]
    if result["candidate_service_engaged"] and submitted < expected:
        result["errors"].append("candidate:service_submitted_below_storage_completions")
    if candidate["storage_service"] in ("envelope", "trace", "hybrid") and not work_identical:
        result["errors"].append("candidate:timing_differs_from_base")
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("base", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args(argv)
    base = describe_run(args.base.resolve())
    candidate = describe_run(args.candidate.resolve())
    result = compare_runs(base, candidate)
    result["base"] = base
    result["candidate"] = candidate
    text = json.dumps(result, indent=2, sort_keys=True)
    if args.out:
        args.out.write_text(text + "\n")
    print(text)
    return 0 if not result["errors"] else 1


if __name__ == "__main__":
    sys.exit(main())
