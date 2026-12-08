#!/usr/bin/env python3
"""GIDS_STORAGE_QUEUE_MAPPING evidence: parse the backend's queue-mapping and
queue-contention statistics from a simulator stdout log and compare two runs
(knob off vs. on).

The backend prints, per memory partition at every kernel end,

    GIDS storage queue mapping partition N: mode=<value> smid_choices=<n>
        smid_fallbacks=<n> requests_by_queue=<csv>

(`gids_backend_t::print`, next to the `GIDS backend partition N: ...` one-liner
that carries the BaM tail-lock / CQ-position-lock counters).  `mode` echoes the
resolved GIDS_STORAGE_QUEUE_MAPPING (`page_hash` default, `storage_page`,
`ssd_data_mapping`, `bam_smid`); `smid_choices` counts gids_queue_for_page()
calls that bam_smid resolved from an originating SM id and `smid_fallbacks`
those that fell back to the page rule for lack of one (both 0 under every other
mode); `requests_by_queue` is the histogram of request chunks admitted by
push_gids() over the first 64 queues.

Usage:
    queue_mapping_stats.py OFF_RUN_DIR ON_RUN_DIR [--out compare.json]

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

ENV_NAME = "GIDS_STORAGE_QUEUE_MAPPING"
ENV_DEFAULT = "page_hash"
ENV_VALUES = ("page_hash", "storage_page", "ssd_data_mapping", "bam_smid")
# Per-queue histogram bound in gids_backend_t (queues past it are not counted).
HISTOGRAM_QUEUE_BOUND = 64

QUEUE_MAPPING_RE = re.compile(
    r"^GIDS storage queue mapping partition (?P<partition>\d+): "
    r"mode=(?P<mode>\S+) smid_choices=(?P<choices>\d+) "
    r"smid_fallbacks=(?P<fallbacks>\d+) requests_by_queue=(?P<histogram>[0-9,]*)$",
    re.M)
PARTITION_LINE_RE = re.compile(r"^GIDS backend partition (?P<partition>\d+): (?P<body>.*)$", re.M)
# Contention counters of the BaM queue protocol that a different queue mapping
# moves: SQ tail lock (bam_queue_lock_*), CQ position lock (bam_cq_pos_lock_*)
# and the CQ poll loop.  Summed over partitions; *_max_* keys are maxed.
CONTENTION_KEYS = (
    "bam_queue_lock_acquires", "bam_queue_lock_retries", "bam_queue_lock_backoff_cycles",
    "bam_queue_lock_max_backoff_cycles",
    "bam_cq_pos_lock_acquires", "bam_cq_pos_lock_retries", "bam_cq_pos_lock_backoff_cycles",
    "bam_cq_pos_lock_max_backoff_cycles", "bam_cq_pos_lock_hold_cycles",
    "cq_poll_attempts", "cq_poll_wait_rounds", "cq_poll_wait_cycles",
    "storage_reads", "storage_writebacks",
)
LIST_KEYS = ("storage_issue_queue_selections",)


def parse_csv_ints(text: str) -> list[int]:
    return [int(item) for item in text.split(",") if item != ""]


def parse_queue_mapping_stats(stdout: str) -> dict:
    """Last printed value per partition plus totals; absent statistics stay empty."""
    mode: dict[int, str] = {}
    choices: dict[int, int] = {}
    fallbacks: dict[int, int] = {}
    histogram: dict[int, list[int]] = {}
    for match in QUEUE_MAPPING_RE.finditer(stdout):
        partition = int(match.group("partition"))
        mode[partition] = match.group("mode")
        choices[partition] = int(match.group("choices"))
        fallbacks[partition] = int(match.group("fallbacks"))
        histogram[partition] = parse_csv_ints(match.group("histogram"))
    total_histogram: list[int] = []
    for values in histogram.values():
        if len(total_histogram) < len(values):
            total_histogram.extend([0] * (len(values) - len(total_histogram)))
        for index, value in enumerate(values):
            total_histogram[index] += value
    return {
        "mode": mode,
        "smid_choices": choices,
        "smid_fallbacks": fallbacks,
        "requests_by_queue": histogram,
        "smid_choices_total": sum(choices.values()),
        "smid_fallbacks_total": sum(fallbacks.values()),
        "requests_by_queue_total": total_histogram,
    }


def parse_contention_stats(stdout: str) -> dict:
    """Per-partition last `GIDS backend partition N:` key=value tokens for the
    contention counters, reduced over partitions (sum; max for *_max_* keys;
    element-wise sum for csv lists)."""
    per_partition: dict[int, dict[str, str]] = {}
    for match in PARTITION_LINE_RE.finditer(stdout):
        tokens = dict(token.split("=", 1) for token in match.group("body").split(" ") if "=" in token)
        per_partition[int(match.group("partition"))] = tokens
    reduced: dict[str, object] = {}
    for key in CONTENTION_KEYS:
        values = [int(tokens[key]) for tokens in per_partition.values() if key in tokens]
        if not values:
            continue
        reduced[key] = max(values) if "_max_" in key else sum(values)
    for key in LIST_KEYS:
        total: list[int] = []
        seen = False
        for tokens in per_partition.values():
            if key not in tokens:
                continue
            seen = True
            values = parse_csv_ints(tokens[key])
            if len(total) < len(values):
                total.extend([0] * (len(values) - len(total)))
            for index, value in enumerate(values):
                total[index] += value
        if seen:
            reduced[key] = total
    return reduced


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
    mapping = parse_queue_mapping_stats(stdout)
    modes = sorted(set(mapping["mode"].values()))
    return {
        "run_dir": str(run_dir),
        "mode": modes[0] if len(modes) == 1 else modes,
        "tot_sim_cycles": int(summary["tot_sim_cycles"]),
        "gids_total_accesses": int(summary.get("gids_total_accesses", 0) or 0),
        "gids_total_misses": int(summary.get("gids_total_misses", 0) or 0),
        "smid_choices": mapping["smid_choices_total"],
        "smid_fallbacks": mapping["smid_fallbacks_total"],
        "requests_by_queue": mapping["requests_by_queue_total"],
        "queues_used": sum(1 for value in mapping["requests_by_queue_total"] if value),
        "contention": parse_contention_stats(stdout),
    }


def compare_runs(off_dir: Path, on_dir: Path) -> dict:
    off = describe_run(off_dir)
    on = describe_run(on_dir)
    delta = {}
    for key in sorted(set(off["contention"]) | set(on["contention"])):
        a = off["contention"].get(key)
        b = on["contention"].get(key)
        if isinstance(a, int) and isinstance(b, int):
            delta[key] = b - a
    return {
        "schema_version": 1,
        "knob": ENV_NAME,
        "off": off,
        "on": on,
        "histogram_differs": off["requests_by_queue"] != on["requests_by_queue"],
        "tot_sim_cycles_delta": on["tot_sim_cycles"] - off["tot_sim_cycles"],
        "contention_delta": delta,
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
    return 0


if __name__ == "__main__":
    sys.exit(main())
