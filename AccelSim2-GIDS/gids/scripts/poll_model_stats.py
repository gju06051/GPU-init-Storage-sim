#!/usr/bin/env python3
"""GIDS_BAM_NANOSLEEP_UNIT / GIDS_BUSY_POLL_MODEL / GIDS_BAM_LOCK_RETRY_READS
evidence: parse the backend's poll-model statistics from a simulator stdout log
and compare two runs (knobs off vs. on).

The backend prints, per memory partition at every kernel end,

    GIDS BaM poll model partition N: nanosleep_unit=<cycles|ns>
        core_clock_hz=<hz> nanosleep_8ns_cycles=<n> nanosleep_256ns_cycles=<n>
        busy_poll_model=<single|repeat> busy_poll_rounds=<n> busy_poll_reads=<n>
        busy_poll_wait_after_visible_cycles=<n> busy_poll_completions=<n>
        busy_poll_pending=<n> lock_retry_reads_enabled=<0|1> lock_retry_reads=<n>

(`gids_backend_t::print`, after the `GIDS storage queue mapping partition N:`
line).  `nanosleep_unit` echoes the resolved GIDS_BAM_NANOSLEEP_UNIT and the two
`*_cycles` fields are BaM's 8 ns / 256 ns ladder ends converted with
`core_clock_hz` (identity under `cycles`); `busy_poll_model` echoes
GIDS_BUSY_POLL_MODEL; `busy_poll_rounds` counts repeat-model sleep + WAIT +
PAGE_STATE-read rounds (0 under `single`); `busy_poll_reads` counts PAGE_STATE
control reads issued by BUSY-page waiters under either model (one per waiter
under `single`, one per round under `repeat`);
`busy_poll_wait_after_visible_cycles` sums, over repeat-model waiters, the
cycles between the fill's visibility and the completing poll read's return;
`busy_poll_completions` counts repeat-model waiters replayed by a poll and
`busy_poll_pending` the pollers still live when the line was printed (0 at a
clean drain); `lock_retry_reads` counts lock-word control reads emitted by
failed BaM lock rounds (0 unless GIDS_BAM_LOCK_RETRY_READS=1).

Usage:
    poll_model_stats.py OFF_RUN_DIR ON_RUN_DIR [--out compare.json]

where each run dir is a run_bam_benchmark.py --out-dir (the stdout log is found
under raw/ and tot_sim_cycles is read from raw/summary.csv).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import sys

import queue_mapping_stats as qm

NANOSLEEP_ENV_NAME = "GIDS_BAM_NANOSLEEP_UNIT"
NANOSLEEP_ENV_DEFAULT = "cycles"
NANOSLEEP_ENV_VALUES = ("cycles", "ns")
POLL_MODEL_ENV_NAME = "GIDS_BUSY_POLL_MODEL"
POLL_MODEL_ENV_DEFAULT = "single"
POLL_MODEL_ENV_VALUES = ("single", "repeat")
LOCK_RETRY_READS_ENV_NAME = "GIDS_BAM_LOCK_RETRY_READS"
LOCK_RETRY_READS_ENV_DEFAULT = False
# BaM's __nanosleep ladder (page_cache.h acquire_page, nvm_parallel_queue.h).
NANOSLEEP_LADDER_NS = (8, 16, 32, 64, 128, 256)

POLL_MODEL_RE = re.compile(
    r"^GIDS BaM poll model partition (?P<partition>\d+): "
    r"nanosleep_unit=(?P<unit>\S+) core_clock_hz=(?P<clock>\d+) "
    r"nanosleep_8ns_cycles=(?P<ns8>\d+) nanosleep_256ns_cycles=(?P<ns256>\d+) "
    r"busy_poll_model=(?P<model>\S+) busy_poll_rounds=(?P<rounds>\d+) "
    r"busy_poll_reads=(?P<reads>\d+) "
    r"busy_poll_wait_after_visible_cycles=(?P<after_visible>\d+) "
    r"busy_poll_completions=(?P<completions>\d+) busy_poll_pending=(?P<pending>\d+) "
    r"lock_retry_reads_enabled=(?P<retry_enabled>[01]) lock_retry_reads=(?P<retry_reads>\d+)$",
    re.M)
STRING_FIELDS = ("unit", "model")
INT_FIELDS = ("clock", "ns8", "ns256", "rounds", "reads", "after_visible", "completions",
              "pending", "retry_enabled", "retry_reads")
SUMMED_FIELDS = ("rounds", "reads", "after_visible", "completions", "pending", "retry_reads")
# `GIDS backend partition N:` counters the poll model moves: the single-model
# busy-poll counters, the polling-warp accounting and the lock ladders.
CONTENTION_KEYS = qm.CONTENTION_KEYS + (
    "bam_busy_state_polls", "bam_busy_poll_cycles",
    "polling_warp_reentries", "polling_warp_cycles", "waiting_warp_events",
    "busy_waits", "max_waiters_per_page",
)


def nanosleep_cycles(ns: int, core_clock_hz: int, unit: str = "ns") -> int:
    """The backend's gids_bam_nanosleep_cycles(): identity under `cycles`,
    ceil(ns * f / 1e9) under `ns`."""
    if unit == "cycles":
        return ns
    if unit != "ns":
        raise ValueError(f"unsupported {NANOSLEEP_ENV_NAME}={unit}")
    return (ns * core_clock_hz + 999_999_999) // 1_000_000_000


def parse_poll_model_stats(stdout: str) -> dict:
    """Last printed value per partition plus totals; absent statistics stay empty."""
    per_partition: dict[int, dict[str, object]] = {}
    for match in POLL_MODEL_RE.finditer(stdout):
        fields: dict[str, object] = {name: match.group(name) for name in STRING_FIELDS}
        fields.update({name: int(match.group(name)) for name in INT_FIELDS})
        per_partition[int(match.group("partition"))] = fields
    totals = {name: sum(int(fields[name]) for fields in per_partition.values()) for name in SUMMED_FIELDS}
    return {"partitions": per_partition, "totals": totals}


def parse_contention_stats(stdout: str) -> dict:
    """The queue-mapping helper's reduction over the wider key set."""
    per_partition: dict[int, dict[str, str]] = {}
    for match in qm.PARTITION_LINE_RE.finditer(stdout):
        tokens = dict(token.split("=", 1) for token in match.group("body").split(" ") if "=" in token)
        per_partition[int(match.group("partition"))] = tokens
    reduced: dict[str, int] = {}
    for key in CONTENTION_KEYS:
        values = [int(tokens[key]) for tokens in per_partition.values() if key in tokens]
        if not values:
            continue
        reduced[key] = max(values) if key.startswith("max_") or "_max_" in key else sum(values)
    return reduced


def describe_run(run_dir: Path) -> dict:
    stdout = qm.find_stdout_log(run_dir).read_text(errors="replace")
    summary = qm.read_summary_row(run_dir)
    stats = parse_poll_model_stats(stdout)
    partitions = stats["partitions"]

    def one(name: str):
        values = sorted(set(str(fields[name]) for fields in partitions.values()))
        return values[0] if len(values) == 1 else values

    return {
        "run_dir": str(run_dir),
        "nanosleep_unit": one("unit"),
        "core_clock_hz": int(one("clock")) if partitions else None,
        "nanosleep_8ns_cycles": int(one("ns8")) if partitions else None,
        "nanosleep_256ns_cycles": int(one("ns256")) if partitions else None,
        "busy_poll_model": one("model"),
        "lock_retry_reads_enabled": bool(int(one("retry_enabled"))) if partitions else None,
        "tot_sim_cycles": int(summary["tot_sim_cycles"]),
        "gids_total_accesses": int(summary.get("gids_total_accesses", 0) or 0),
        "gids_total_misses": int(summary.get("gids_total_misses", 0) or 0),
        "busy_poll_rounds": stats["totals"].get("rounds", 0),
        "busy_poll_reads": stats["totals"].get("reads", 0),
        "busy_poll_wait_after_visible_cycles": stats["totals"].get("after_visible", 0),
        "busy_poll_completions": stats["totals"].get("completions", 0),
        "busy_poll_pending": stats["totals"].get("pending", 0),
        "lock_retry_reads": stats["totals"].get("retry_reads", 0),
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
        "knobs": [NANOSLEEP_ENV_NAME, POLL_MODEL_ENV_NAME, LOCK_RETRY_READS_ENV_NAME],
        "off": off,
        "on": on,
        "tot_sim_cycles_delta": on["tot_sim_cycles"] - off["tot_sim_cycles"],
        "busy_poll_rounds_delta": on["busy_poll_rounds"] - off["busy_poll_rounds"],
        "busy_poll_reads_delta": on["busy_poll_reads"] - off["busy_poll_reads"],
        "lock_retry_reads_delta": on["lock_retry_reads"] - off["lock_retry_reads"],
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
