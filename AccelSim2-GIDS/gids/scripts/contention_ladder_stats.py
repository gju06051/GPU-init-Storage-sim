#!/usr/bin/env python3
"""Fixed-work thread ladder of the BaM pattern benchmark: collect one row per
rung from `run_bam_benchmark.py` output directories and merge the rows of
several feature profiles into the docs/data evidence file.

The pattern benchmark (`third_party/bam/benchmarks/pattern/main.cu`, impl_type 7
RANDOM_WARP_PC) has no `--reqs`: every warp reads `-C/--COARSE` consecutive
pages of `page_size / 8` u64 elements starting at `rand() % n_data_pages`, in
each of its 11 hard-coded launches, with 64-thread blocks. Total work is
therefore `threads / 32 * COARSE` warp-pages per launch and a ladder holds
`threads * COARSE` constant (`warp_pages_per_launch` below).

Rows are read from the evidence lines the backend prints at every kernel end
(the `GIDS backend partition N:` one-liner and the five M2 knob lines) through
the per-knob helpers `queue_mapping_stats`, `poll_model_stats`,
`publish_events_stats`, `stat_atomics_stats` and `probe_grouping_stats`, plus
`raw/summary.csv` (cycles, accesses, storage reads) and `verdict.json`
(launcher status, wall seconds).

Usage:
    contention_ladder_stats.py rows --profile NAME --out rows.json \\
        --rung THREADS:COARSE=RUN_DIR [--rung ...] [--launcher-command TEXT] \\
        [--runtime libcudart.so]
    contention_ladder_stats.py merge --out docs/data/<file>.json \\
        --runtime PATH --date YYYY-MM-DD rows.json [rows.json ...] \\
        [--observations-file obs.json] [--open-issues-file issues.json] \\
        [--supplementary NAME=rows.json] [--supplementary-note NAME=TEXT]

`rows` writes {"profile", "ladder", "rows": [...]} (one row per rung, sorted
by thread count); `merge` concatenates the row files (this module's files or
a bare list of rows, flat or sectioned per `normalize_row`), computes the
per-profile direction of every numeric counter along the ladder
(`trends`) and writes the evidence file with
`evidence_class = BAM_COMPAT_MECHANISM_SENSITIVITY_NOT_HARDWARE_CALIBRATION`.
Nothing here is hardware calibration: the counters measure how the modeled
mechanisms respond to thread count, not how hardware would.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import re
import sys

import poll_model_stats as pm
import probe_grouping_stats as pg
import publish_events_stats as pe
import queue_mapping_stats as qm
import run_stage1_ssd_scaling_matrix as scaling
import stat_atomics_stats as sa

EVIDENCE_CLASS = "BAM_COMPAT_MECHANISM_SENSITIVITY_NOT_HARDWARE_CALIBRATION"
SCHEMA_VERSION = 1
# scripts -> gids -> AccelSim2-GIDS -> repository root; docs/data records paths
# relative to it.
REPO = Path(__file__).resolve().parents[3]
# pattern/main.cu: `uint64_t blocksize = 64;` and WARPSIZE 32.
PATTERN_BLOCK_THREADS = 64
WARP_SIZE = 32
# One launch per `titr` of pattern/main.cu's `for(int titr=0; titr<11; titr+=1)`.
PATTERN_LAUNCHES = 11
# summary.csv columns copied verbatim into a row.
SUMMARY_FIELDS = (
    "tot_sim_cycles", "kernel_launches", "gids_total_accesses", "gids_total_hits",
    "gids_total_misses", "gids_total_storage_read_requests", "gids_total_storage_read_completions",
    "gids_total_storage_writeback_requests", "gids_total_busy_waits",
    "gids_total_cache_slot_ref_acquires", "gids_total_cache_slot_ref_releases",
    "gids_total_control_memory_requests", "gids_total_transactions_completed",
)
# `GIDS backend partition N:` counters reduced over partitions (sum; max for
# *_max_* keys), grouped by the mechanism they belong to. The union of the
# per-knob helpers' key sets is parsed; these are the ones a row keeps.
QUEUE_LOCK_KEYS = (
    "bam_queue_lock_acquires", "bam_queue_lock_retries", "bam_queue_lock_backoff_cycles",
    "bam_queue_lock_max_backoff_cycles",
)
CQ_LOCK_KEYS = (
    "bam_cq_pos_lock_acquires", "bam_cq_pos_lock_retries", "bam_cq_pos_lock_backoff_cycles",
    "bam_cq_pos_lock_max_backoff_cycles", "bam_cq_pos_lock_hold_cycles",
)
CQ_POLL_KEYS = ("cq_poll_attempts", "cq_poll_wait_rounds", "cq_poll_wait_cycles")
BUSY_WAIT_KEYS = (
    "busy_waits", "max_waiters_per_page", "bam_busy_state_polls", "bam_busy_poll_cycles",
    "polling_warp_reentries", "polling_warp_cycles", "waiting_warp_events",
)
PROBE_KEYS = (
    "cache_probes", "uop_match_page", "uop_cache_probe", "uop_ref_acquire", "uop_ref_release",
    "bam_refcount_acquires", "bam_refcount_releases", "bam_state_fetch_adds", "bam_tlb_lookups",
    "bam_metadata_atomic_ops", "metadata_requests", "metadata_atomic_contentions",
    "metadata_atomic_wait_cycles",
)
WARP_GROUP_KEYS = (
    "bam_warp_groups", "bam_warp_leaders", "bam_warp_coalesced_lanes", "bam_warp_divergent_groups",
)
CONTROL_KEYS = ("control_memory_requests", "control_memory_write_requests", "control_memory_bytes")
STORAGE_KEYS = ("storage_reads", "storage_writebacks", "evictions")
CONTENTION_KEYS = (QUEUE_LOCK_KEYS + CQ_LOCK_KEYS + CQ_POLL_KEYS + BUSY_WAIT_KEYS + PROBE_KEYS
                   + WARP_GROUP_KEYS + CONTROL_KEYS + STORAGE_KEYS)
# Knob evidence fields copied from the five `GIDS ... partition N:` lines.
POLL_MODEL_FIELDS = (
    "nanosleep_unit", "nanosleep_8ns_cycles", "nanosleep_256ns_cycles", "busy_poll_model",
    "lock_retry_reads_enabled", "busy_poll_rounds", "busy_poll_reads",
    "busy_poll_wait_after_visible_cycles", "busy_poll_completions", "busy_poll_pending",
    "lock_retry_reads",
)
PUBLISH_FIELDS = ("publish_events_enabled", "publish_events", "publish_bytes",
                  "publish_visibility_delay_cycles", "publish_pending")
STAT_ATOMIC_FIELDS = (
    "stat_atomics_enabled", "ctrl_round_robin_enabled", "stat_atomic_events", "stat_atomic_bytes",
    "stat_atomic_events_by_word", "stat_atomic_serialized_waits", "stat_atomic_serialized_wait_cycles",
    "ctrl_counter_events", "ctrl_counter_value", "stat_atomic_skipped_pinned",
    "stat_atomic_skipped_follower", "probe_sequences",
)
GROUPING_FIELDS = ("probe_grouping", "page_pin_enabled")
GROUPING_TOTALS = ("groups_led", "followers", "cross_partition_followers", "follower_wait_cycles",
                   "release_events", "release_skips",
                   "groups_open", "groups_closed_by_count", "groups_closed_by_warp_exit", "pin_hits",
                   "pin_switches", "pin_exit_releases", "pin_release_deferrals", "pin_stale_hits",
                   "pinned_evictions_blocked", "pins_live", "pin_skipped_no_inst", "pin_deferred_releases",
                   "pin_releases_pending")
# Counters whose direction along the ladder the merge reports per profile.
TREND_KEYS = (
    "tot_sim_cycles", "wall_seconds", "gids_total_accesses", "gids_total_misses", "storage_reads",
    "bam_queue_lock_retries", "bam_queue_lock_backoff_cycles", "bam_cq_pos_lock_retries",
    "bam_cq_pos_lock_backoff_cycles", "cq_poll_wait_rounds", "cq_poll_wait_cycles", "busy_waits",
    "max_waiters_per_page", "busy_poll_rounds", "busy_poll_reads", "lock_retry_reads",
    "publish_events", "publish_visibility_delay_cycles", "stat_atomic_events", "stat_atomic_skipped_pinned",
    "stat_atomic_skipped_follower", "probe_sequences", "acquire_page_sequences",
    "stat_atomic_events_per_acquire_page",
    "stat_atomic_serialized_waits", "stat_atomic_serialized_wait_cycles", "cache_probes",
    "uop_cache_probe", "uop_ref_acquire", "bam_refcount_acquires", "metadata_atomic_contentions",
    "metadata_atomic_wait_cycles", "bam_warp_groups", "bam_warp_divergent_groups",
    "probe_groups_led", "probe_follower_wait_cycles", "page_pin_hits", "page_pin_switches",
    "page_pin_exit_releases", "control_memory_requests", "launch_1_cycles", "hit_launch_cycles_max",
    "hit_launch_stat_atomic_events_per_acquire_page",
)
# Per-launch decomposition: the simulator prints `kernel_launch_uid = K` and
# `gpu_sim_cycle = N` (that launch's own cycles) at every kernel end, followed
# by the cumulative knob lines; consecutive differences give each launch's
# share of a counter.
KERNEL_LAUNCH_RE = re.compile(r"^kernel_launch_uid = (?P<uid>\d+)", re.M)
EXIT_MARKER = "GPGPU-Sim: *** exit detected ***"
KERNEL_CYCLE_RE = re.compile(r"^gpu_sim_cycle = (?P<cycles>\d+)", re.M)
# Cumulative knob counters decomposed per launch (parser totals key -> row key).
LAUNCH_STAT_ATOMIC_KEYS = {"events": "stat_atomic_events", "serialized_waits": "stat_atomic_serialized_waits",
                           "serialized_wait_cycles": "stat_atomic_serialized_wait_cycles",
                           "skipped_pinned": "stat_atomic_skipped_pinned",
                           "skipped_follower": "stat_atomic_skipped_follower"}
LAUNCH_GROUPING_KEYS = {"groups_led": "probe_groups_led", "followers": "probe_followers",
                        "follower_wait_cycles": "probe_follower_wait_cycles", "pin_hits": "page_pin_hits",
                        "pin_switches": "page_pin_switches", "pin_exit_releases": "page_pin_exit_releases"}
LAUNCH_BACKEND_KEYS = ("accesses", "hits", "misses", "busy_waits", "storage_reads", "control_memory_requests")
# Row fields derived from the collected counters (BaM books its statistics
# once per acquire_page, i.e. once per probe sequence that is not served by
# the bam_ptr pin; the launch fields come from the per-launch decomposition).
DERIVED_FIELDS = ("acquire_page_sequences", "stat_atomic_events_per_acquire_page", "launch_1_cycles",
                  "hit_launch_cycles_min", "hit_launch_cycles_max", "hit_launch_cycles_sum",
                  "hit_launch_stat_atomic_events_per_acquire_page")


def ladder_shape(threads: int, coarse: int) -> dict[str, int]:
    """pattern/main.cu's grid for the *_WARP_PC kernels: 64-thread blocks,
    `n_warps = blocksize * numblocks / 32`, COARSE pages per warp per launch."""
    if threads <= 0 or coarse <= 0:
        raise ValueError("threads and coarse must be positive")
    blocks = -(-threads // PATTERN_BLOCK_THREADS)
    warps = blocks * PATTERN_BLOCK_THREADS // WARP_SIZE
    return {
        "threads": threads,
        "coarse": coarse,
        "ctas": blocks,
        "warps": warps,
        "warp_pages_per_launch": warps * coarse,
        "warp_pages_per_run": warps * coarse * PATTERN_LAUNCHES,
        "launches": PATTERN_LAUNCHES,
    }


def parse_rung(text: str) -> tuple[int, int, Path]:
    """`THREADS:COARSE=RUN_DIR`."""
    spec, separator, run_dir = text.partition("=")
    threads_text, colon, coarse_text = spec.partition(":")
    if not separator or not colon or not run_dir:
        raise ValueError(f"--rung expects THREADS:COARSE=RUN_DIR, got `{text}'")
    return int(threads_text), int(coarse_text), Path(run_dir)


def reduce_partition_counters(stdout: str) -> dict[str, int]:
    """Every CONTENTION_KEYS counter of the last `GIDS backend partition N:`
    line per partition, summed over partitions (maxed for *_max_* keys)."""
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


def _cumulative_totals(block: str) -> dict[str, int]:
    """The cumulative knob and backend counters of one kernel-end block,
    summed over partitions and keyed by row name (by-word list kept)."""
    totals: dict[str, object] = {}
    atomics = sa.parse_stat_atomics(block)["totals"]
    if atomics.get("events") is not None:
        for source, target in LAUNCH_STAT_ATOMIC_KEYS.items():
            totals[target] = int(atomics.get(source, 0))
        by_word = atomics.get("by_word") or []
        totals["stat_atomic_events_by_word"] = [int(by_word[index]) if index < len(by_word) else 0
                                                for index in range(len(sa.STAT_WORDS))]
    grouping = pg.parse_grouping_stats(block)["totals"]
    if grouping.get("groups_led") is not None:
        for source, target in LAUNCH_GROUPING_KEYS.items():
            totals[target] = int(grouping.get(source, 0))
    per_partition: dict[int, dict[str, str]] = {}
    for match in qm.PARTITION_LINE_RE.finditer(block):
        tokens = dict(token.split("=", 1) for token in match.group("body").split(" ") if "=" in token)
        per_partition[int(match.group("partition"))] = tokens
    for key in LAUNCH_BACKEND_KEYS:
        values = [int(tokens[key]) for tokens in per_partition.values() if key in tokens]
        if values:
            totals[key] = sum(values)
    return totals


def per_launch(stdout: str) -> list[dict]:
    """One entry per kernel launch in `stdout`: the launch's own cycles
    (`gpu_sim_cycle`) and its share of every cumulative counter the
    kernel-end evidence lines carry (consecutive differences of the summed
    partition values; the by-word vector is decomposed the same way).
    Empty when the log has no kernel-end blocks."""
    starts = [match.start() for match in KERNEL_LAUNCH_RE.finditer(stdout)]
    uids = [int(match.group("uid")) for match in KERNEL_LAUNCH_RE.finditer(stdout)]
    # Lines after the exit marker are the whole-run summary, not a launch's.
    exit_marker = stdout.find(EXIT_MARKER)
    end = exit_marker if exit_marker >= 0 else len(stdout)
    launches: list[dict] = []
    previous: dict[str, object] = {}
    for index, (uid, start) in enumerate(zip(uids, starts)):
        if start >= end:
            break
        block = stdout[start:min(starts[index + 1], end) if index + 1 < len(starts) else end]
        cycle_match = KERNEL_CYCLE_RE.search(block)
        entry: dict[str, object] = {"launch": uid,
                                    "cycles": int(cycle_match.group("cycles")) if cycle_match else None}
        cumulative = _cumulative_totals(block)
        for key, value in cumulative.items():
            before = previous.get(key)
            if isinstance(value, list):
                entry[key] = [int(value[position]) - (int(before[position]) if isinstance(before, list) else 0)
                              for position in range(len(value))]
            else:
                entry[key] = int(value) - (int(before) if isinstance(before, int) else 0)
        if "stat_atomic_events_by_word" in entry:
            entry["stat_atomic_events_by_word"] = dict(zip(sa.STAT_WORDS, entry["stat_atomic_events_by_word"]))
        if "probe_groups_led" in entry and "page_pin_hits" in entry:
            entry["acquire_page_sequences"] = int(entry["probe_groups_led"]) - int(entry["page_pin_hits"])
        elif "accesses" in entry:
            entry["acquire_page_sequences"] = int(entry["accesses"]) - int(entry.get("page_pin_hits", 0))
        acquires = entry.get("acquire_page_sequences")
        if isinstance(acquires, int) and acquires > 0 and isinstance(entry.get("stat_atomic_events"), int):
            entry["stat_atomic_events_per_acquire_page"] = round(int(entry["stat_atomic_events"]) / acquires, 4)
        launches.append(entry)
        previous = cumulative
    return launches


def launch_summary(launches: list[dict]) -> dict:
    """Launch 1 (the one carrying the cold fills) against the remaining
    launches of the same run (all hits once the working set is resident)."""
    if not launches:
        return {"launch_1": None, "hit_launches": None}
    first = launches[0]
    rest = launches[1:]
    cycles = [int(entry["cycles"]) for entry in rest if isinstance(entry.get("cycles"), int)]
    events = sum(int(entry.get("stat_atomic_events", 0) or 0) for entry in rest)
    acquires = sum(int(entry.get("acquire_page_sequences", 0) or 0) for entry in rest)
    by_word: dict[str, int] = {word: 0 for word in sa.STAT_WORDS}
    for entry in rest:
        for word, value in (entry.get("stat_atomic_events_by_word") or {}).items():
            by_word[word] = by_word.get(word, 0) + int(value)
    return {
        "launch_1": {key: first.get(key) for key in ("launch", "cycles", "accesses", "hits", "misses", "busy_waits",
                                                      "storage_reads", "stat_atomic_events",
                                                      "stat_atomic_events_by_word", "probe_groups_led",
                                                      "page_pin_hits", "acquire_page_sequences",
                                                      "stat_atomic_events_per_acquire_page",
                                                      "stat_atomic_serialized_waits",
                                                      "stat_atomic_serialized_wait_cycles",
                                                      "probe_follower_wait_cycles")},
        "hit_launches": {
            "count": len(rest),
            "cycles_min": min(cycles) if cycles else None,
            "cycles_max": max(cycles) if cycles else None,
            "cycles_sum": sum(cycles) if cycles else None,
            "misses": sum(int(entry.get("misses", 0) or 0) for entry in rest),
            "stat_atomic_events": events,
            "stat_atomic_events_by_word": by_word if any(by_word.values()) else None,
            "acquire_page_sequences": acquires,
            "stat_atomic_events_per_acquire_page": round(events / acquires, 4) if acquires else None,
            "stat_atomic_serialized_waits": sum(int(entry.get("stat_atomic_serialized_waits", 0) or 0)
                                                for entry in rest),
            "stat_atomic_serialized_wait_cycles": sum(int(entry.get("stat_atomic_serialized_wait_cycles", 0) or 0)
                                                      for entry in rest),
            "probe_follower_wait_cycles": sum(int(entry.get("probe_follower_wait_cycles", 0) or 0)
                                              for entry in rest),
        },
    }


def read_verdict(run_dir: Path) -> dict:
    path = run_dir / "verdict.json"
    if not path.is_file():
        return {"status": "MISSING_VERDICT", "wall_seconds": None, "errors": ["missing_verdict"]}
    return json.loads(path.read_text())


def read_mapping(run_dir: Path) -> dict:
    path = run_dir / "mapping.json"
    return json.loads(path.read_text()) if path.is_file() else {}


def read_launcher_command(run_dir: Path) -> str | None:
    """The `COMMAND: ...` line of `<run_dir>_launcher.log` next to the run
    directory (the ladder launch scripts write the exact run_bam_benchmark.py
    invocation there ahead of the launcher's own output); None when absent."""
    log = run_dir.parent / (run_dir.name + "_launcher.log")
    if not log.is_file():
        return None
    for line in log.read_text(errors="replace").splitlines():
        if line.startswith("COMMAND: "):
            return line[len("COMMAND: "):].strip()
    return None


def describe_rung(profile: str, threads: int, coarse: int, run_dir: Path) -> dict:
    """One ladder row: shape, launcher verdict, summary counters, contention
    counters and the five knob evidence blocks."""
    stdout = qm.find_stdout_log(run_dir).read_text(errors="replace")
    summary = qm.read_summary_row(run_dir)
    verdict = read_verdict(run_dir)
    mapping = read_mapping(run_dir)
    queue = qm.describe_run(run_dir)
    poll = pm.describe_run(run_dir)
    publish = pe.describe_run(run_dir)
    atomics = sa.describe_run(run_dir)
    grouping = pg.describe_run(run_dir)
    row: dict[str, object] = {"profile": profile, **ladder_shape(threads, coarse), "run_dir": str(run_dir)}
    row["status"] = verdict.get("status")
    row["errors"] = verdict.get("errors", [])
    row["wall_seconds"] = verdict.get("wall_seconds")
    row["bam_command"] = (mapping.get("manifest_row") or {}).get("command")
    row["launcher_command"] = read_launcher_command(run_dir)
    settings = (mapping.get("mapping") or {}).get("resolved_bam_settings") or {}
    row["page_size"] = int(settings["page_size"]) if "page_size" in settings else None
    row["runner_command"] = mapping.get("runner_command")
    row["feature_environment"] = sorted(
        item.split("=", 1)[0] + "=" + item.split("=", 1)[1]
        for index, item in enumerate(mapping.get("runner_command") or [])
        if index and (mapping.get("runner_command") or [])[index - 1] == "--extra-env")
    for field in SUMMARY_FIELDS:
        value = summary.get(field)
        row[field] = int(value) if value not in (None, "") else None
    row.update(reduce_partition_counters(stdout))
    row["queue_mapping_mode"] = queue["mode"]
    row["smid_choices"] = queue["smid_choices"]
    row["smid_fallbacks"] = queue["smid_fallbacks"]
    row["requests_by_queue"] = queue["requests_by_queue"]
    row["queues_used"] = queue["queues_used"]
    row["storage_issue_queue_selections"] = queue["contention"].get("storage_issue_queue_selections")
    for field in POLL_MODEL_FIELDS:
        row[field] = poll[field]
    for field in PUBLISH_FIELDS:
        row[field] = publish[field]
    for field in STAT_ATOMIC_FIELDS:
        row[field] = atomics[field]
    row["metadata_gate"] = atomics["gate"]
    # Top-level copies so the trend table resolves the RMW gate counters
    # (the backend one-liner does not carry them; the runtime-stat block does).
    for field in sa.GATE_FIELDS:
        row.setdefault(field, atomics["gate"].get(field))
    for field in GROUPING_FIELDS:
        row[field] = grouping[field]
    for field in GROUPING_TOTALS:
        row["probe_" + field if not field.startswith("pin") else "page_" + field] = grouping["grouping"].get(field, 0)
    row["coalescing"] = grouping["coalescing"]
    # BaM books access_cnt + (hit_cnt | miss_cnt + read_io_cnt [+ ctrl_counter])
    # once per acquire_page; a bam_ptr pin hit never enters acquire_page.
    row["acquire_page_sequences"] = int(atomics["probe_sequences"]) - int(row.get("page_pin_hits") or 0)
    row["stat_atomic_events_per_acquire_page"] = (
        round(int(row["stat_atomic_events"]) / row["acquire_page_sequences"], 4)
        if row["acquire_page_sequences"] else None)
    launches = per_launch(stdout)
    row["launches_detail"] = launches
    summary_by_launch = launch_summary(launches)
    row["launch_summary"] = summary_by_launch
    first = summary_by_launch["launch_1"] or {}
    hits = summary_by_launch["hit_launches"] or {}
    row["launch_1_cycles"] = first.get("cycles")
    row["hit_launch_cycles_min"] = hits.get("cycles_min")
    row["hit_launch_cycles_max"] = hits.get("cycles_max")
    row["hit_launch_cycles_sum"] = hits.get("cycles_sum")
    row["hit_launch_stat_atomic_events_per_acquire_page"] = hits.get("stat_atomic_events_per_acquire_page")
    return row


# A row file is either this module's {"profile", "ladder", "rows": [...]} or a
# plain list of rows; a row is either flat (this module) or sectioned (the
# host-local collector of the ladder directory: top-level shape fields plus
# "summary" / "backend" / "queue_mapping" / "poll_model" / "publish" /
# "stat_atomics" / "probe_grouping" dicts). normalize_row() flattens the
# sectioned form onto this module's key names so trends compare like with like.
SECTIONED_ROW_SECTIONS = ("summary", "backend", "queue_mapping", "poll_model", "publish", "stat_atomics",
                          "probe_grouping")
SECTIONED_KEY_RENAMES = {
    "coarse_pages_per_warp": "coarse", "n_warps": "warps", "wall_seconds_verdict": "wall_seconds",
    "mode": "queue_mapping_mode", "probe_group_followers": "probe_followers",
    "probe_group_follower_wait_cycles": "probe_follower_wait_cycles",
    "probe_group_release_events": "probe_release_events", "probe_group_release_skips": "probe_release_skips",
}


def normalize_row(row: dict) -> dict:
    """A flat row with this module's key names, whatever collector wrote it."""
    if not any(isinstance(row.get(section), dict) for section in SECTIONED_ROW_SECTIONS):
        return dict(row)
    flat: dict[str, object] = {}
    for key, value in row.items():
        if key in SECTIONED_ROW_SECTIONS:
            continue
        flat[SECTIONED_KEY_RENAMES.get(key, key)] = value
    for section in SECTIONED_ROW_SECTIONS:
        for key, value in (row.get(section) or {}).items():
            flat.setdefault(SECTIONED_KEY_RENAMES.get(key, key), value)
    by_word = flat.get("stat_atomic_events_by_word")
    if isinstance(by_word, list):
        flat["stat_atomic_events_by_word"] = {word: (by_word[index] if index < len(by_word) else 0)
                                              for index, word in enumerate(sa.STAT_WORDS)}
    if "threads" in flat and "coarse" in flat:
        for key, value in ladder_shape(int(flat["threads"]), int(flat["coarse"])).items():
            flat.setdefault(key, value)
    return flat


def load_rows(path: Path) -> tuple[list[dict], dict]:
    """Rows of one file plus its metadata (empty for a bare list)."""
    document = json.loads(path.read_text())
    if isinstance(document, list):
        return [normalize_row(row) for row in document], {}
    return [normalize_row(row) for row in document.get("rows", [])], {
        key: value for key, value in document.items() if key != "rows"}


def direction(values: list) -> str:
    numbers = [value for value in values if isinstance(value, (int, float))]
    if len(numbers) != len(values) or len(numbers) < 2:
        return "n/a"
    if all(b > a for a, b in zip(numbers, numbers[1:])):
        return "increasing"
    if all(b < a for a, b in zip(numbers, numbers[1:])):
        return "decreasing"
    if all(b == a for a, b in zip(numbers, numbers[1:])):
        return "flat"
    return "non_monotonic"


def trends(rows: list[dict]) -> dict:
    """Per profile, every TREND_KEYS counter along the thread ladder with its
    direction (rows sorted by thread count)."""
    by_profile: dict[str, list[dict]] = {}
    for row in rows:
        by_profile.setdefault(str(row["profile"]), []).append(row)
    report: dict[str, dict] = {}
    for profile, profile_rows in sorted(by_profile.items()):
        ordered = sorted(profile_rows, key=lambda row: int(row["threads"]))
        block: dict[str, object] = {"threads": [row["threads"] for row in ordered]}
        for key in TREND_KEYS:
            values = [row.get(key) for row in ordered]
            block[key] = {"values": values, "direction": direction(values)}
        report[profile] = block
    return report


def write_rows(profile: str, rungs: list[tuple[int, int, Path]], out: Path,
               launcher_command: str | None, runtime: Path | None = None) -> dict:
    rows = sorted((describe_rung(profile, threads, coarse, run_dir) for threads, coarse, run_dir in rungs),
                  key=lambda row: int(row["threads"]))
    runtime_sha256 = sha256_file(runtime) if runtime is not None and runtime.is_file() else None
    for row in rows:
        row["runtime_sha256"] = runtime_sha256
    work = sorted(set(int(row["warp_pages_per_launch"]) for row in rows))
    report = {
        "schema_version": SCHEMA_VERSION,
        "evidence_class": EVIDENCE_CLASS,
        "profile": profile,
        "ladder": {"threads": [row["threads"] for row in rows], "coarse": [row["coarse"] for row in rows],
                   "warp_pages_per_launch": work, "fixed_work": len(work) == 1,
                   "page_size": sorted(set(row["page_size"] for row in rows if row.get("page_size") is not None))},
        "launcher_command": launcher_command,
        "exact_commands": {f"t{row['threads']}": row["launcher_command"] for row in rows},
        "runtime": ({"path": str(runtime), "sha256": runtime_sha256} if runtime_sha256 else None),
        "rows": rows,
    }
    scaling.write_json(out, report)
    return report


def repo_relative(path: Path | str | None) -> str | None:
    """`path` relative to the repository root when it lies inside it."""
    if path is None:
        return None
    resolved = Path(path).resolve()
    try:
        return str(resolved.relative_to(REPO))
    except ValueError:
        return str(path)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def supplementary_block(name: str, path: Path, note: str | None) -> dict:
    """A row file kept outside the comparable ladder: its rows, their own
    trend table, the runtime(s) they ran against and the note saying why
    they are kept (a superseded earlier run, another page size)."""
    rows = load_rows(path)[0]
    return {
        "rows_file": repo_relative(path),
        "note": note,
        "superseded": bool(note and "supersed" in note.lower()),
        "runtime_sha256": sorted(set(str(row.get("runtime_sha256")) for row in rows if row.get("runtime_sha256"))),
        "profiles": sorted(set(str(row.get("profile")) for row in rows)),
        "rows": rows,
        "trends": trends(rows),
    }


def merge(row_files: list[Path], out: Path, runtime: Path | None, date: str,
          observations: list[str], open_issues: list[str], branch: str,
          supplementary: dict[str, Path] | None = None,
          supplementary_notes: dict[str, str] | None = None) -> dict:
    rows: list[dict] = []
    profiles: dict[str, dict] = {}
    for path in row_files:
        file_rows, metadata = load_rows(path)
        rows += file_rows
        for profile in sorted(set(str(row["profile"]) for row in file_rows)):
            profile_rows = sorted((row for row in file_rows if row["profile"] == profile),
                                  key=lambda row: int(row["threads"]))
            work = sorted(set(int(row["warp_pages_per_launch"]) for row in profile_rows))
            profiles[profile] = {
                # Recomputed from the rows so every profile's block has the same shape.
                "ladder": {"threads": [row["threads"] for row in profile_rows],
                           "coarse": [row.get("coarse") for row in profile_rows],
                           "warp_pages_per_launch": work, "fixed_work": len(work) == 1,
                           "page_size": sorted(set(row["page_size"] for row in profile_rows
                                                   if row.get("page_size") is not None))},
                "launcher_command": metadata.get("launcher_command"),
                "launcher_commands": [row.get("launcher_command") for row in profile_rows],
                "rows_file": repo_relative(path),
                # Whatever else the row file recorded (repro runs, runtime notes).
                "metadata": {key: value for key, value in metadata.items()
                             if key not in ("ladder", "launcher_command", "profile", "rows", "schema_version",
                                            "evidence_class")},
            }
    rows.sort(key=lambda row: (str(row["profile"]), int(row["threads"])))
    commands = sorted(set(str(row.get("bam_command")) for row in rows if row.get("bam_command")))
    document = {
        "schema_version": SCHEMA_VERSION,
        "date": date,
        "branch": branch,
        "evidence_class": EVIDENCE_CLASS,
        "hardware_calibration": False,
        "hardware_mse": None,
        "what_this_establishes": [
            "How the M2 contention mechanisms of the bam_gpu_side profile respond to the number of "
            "co-resident warps on the unmodified BaM pattern benchmark (impl_type 7, RANDOM_WARP_PC) "
            "at fixed total work, compared with the native_l2_v2 profile whose C++ defaults leave "
            "those mechanisms off.",
        ],
        "what_this_does_not_establish": [
            "No hardware calibration: cycle counts and wait cycles are the simulator's modeled costs "
            "(the statistics-word RMW gate hold in particular is the pessimistic M4 placeholder).",
            "No BaM instruction-level cost and no SSD device model beyond the fixed-latency envelope.",
        ],
        "runtime": ({"path": repo_relative(runtime), "sha256": sha256_file(runtime)}
                    if runtime and runtime.is_file() else None),
        "raw_results_root": "AccelSim2-GIDS/gids/results/bam_compat_m2_20260915/<ladder>/<profile>/t<threads>/ "
                            "(gitignored, host-local). <ladder> is one of ladder/ (the first ladder: the "
                            "native_l2_v2 rows still in use and the superseded first bam_gpu_side rows), "
                            "ladder_fixround/ (the fix-round bam_gpu_side re-run, superseded) and ladder_final/ "
                            "(the bam_gpu_side rows in `rows`); each profile's rows_file and each row's run_dir "
                            "name the actual directory, and each row's runtime_sha256 the libcudart.so it ran "
                            "against",
        "profiles": profiles,
        "bam_commands": commands,
        "rows": rows,
        "trends": trends(rows),
        # Ladders that are not rung-for-rung comparable with `rows` (another
        # page size, a repeat run): kept with their own trend table.
        "supplementary": {name: supplementary_block(name, path, (supplementary_notes or {}).get(name))
                          for name, path in sorted((supplementary or {}).items())},
        "observations": observations,
        "open_issues": open_issues,
    }
    scaling.write_json(out, document)
    return document


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    subparsers = parser.add_subparsers(dest="command", required=True)
    rows_parser = subparsers.add_parser("rows", help="collect one profile's ladder rows")
    rows_parser.add_argument("--profile", required=True)
    rows_parser.add_argument("--rung", action="append", required=True, metavar="THREADS:COARSE=RUN_DIR")
    rows_parser.add_argument("--out", type=Path, required=True)
    rows_parser.add_argument("--launcher-command", default=None,
                             help="the run_bam_benchmark.py invocation template, recorded verbatim")
    rows_parser.add_argument("--runtime", type=Path, default=None,
                             help="libcudart.so the rungs ran against; its sha256 is recorded per row")
    merge_parser = subparsers.add_parser("merge", help="merge row files into the docs/data evidence file")
    merge_parser.add_argument("row_files", type=Path, nargs="+")
    merge_parser.add_argument("--out", type=Path, required=True)
    merge_parser.add_argument("--runtime", type=Path, default=None)
    merge_parser.add_argument("--date", required=True)
    merge_parser.add_argument("--branch", default="feat/bam-compat-gpu-side")
    merge_parser.add_argument("--observations-file", type=Path, default=None,
                              help="JSON list of observation strings")
    merge_parser.add_argument("--open-issues-file", type=Path, default=None, help="JSON list of strings")
    merge_parser.add_argument("--supplementary", action="append", default=[], metavar="NAME=rows.json",
                              help="a row file kept outside the comparable ladder, with its own trend table")
    merge_parser.add_argument("--supplementary-note", action="append", default=[], metavar="NAME=TEXT",
                              help="why the supplementary block NAME is kept (e.g. superseded by `rows`); "
                                   "a note containing 'superseded' marks the block superseded")
    args = parser.parse_args(argv)
    if args.command == "rows":
        try:
            rungs = [parse_rung(text) for text in args.rung]
        except ValueError as exc:
            parser.error(str(exc))
        report = write_rows(args.profile, rungs, args.out, args.launcher_command, args.runtime)
        for row in report["rows"]:
            print(f"{args.profile} t{row['threads']} C{row['coarse']} status={row['status']} "
                  f"cycles={row['tot_sim_cycles']} accesses={row['gids_total_accesses']} "
                  f"storage_reads={row.get('storage_reads')} wall_s={row['wall_seconds']}")
        return 0
    observations = json.loads(args.observations_file.read_text()) if args.observations_file else []
    open_issues = json.loads(args.open_issues_file.read_text()) if args.open_issues_file else []
    supplementary: dict[str, Path] = {}
    for item in args.supplementary:
        name, separator, path = item.partition("=")
        if not separator or not name or not path:
            parser.error(f"--supplementary expects NAME=rows.json, got `{item}'")
        supplementary[name] = Path(path)
    supplementary_notes: dict[str, str] = {}
    for item in args.supplementary_note:
        name, separator, text = item.partition("=")
        if not separator or not name or not text:
            parser.error(f"--supplementary-note expects NAME=TEXT, got `{item}'")
        if name not in supplementary:
            parser.error(f"--supplementary-note names `{name}', which is not a --supplementary block")
        supplementary_notes[name] = text
    document = merge(args.row_files, args.out, args.runtime, args.date, observations, open_issues, args.branch,
                     supplementary, supplementary_notes)
    print(f"merged {len(document['rows'])} rows from {len(args.row_files)} files into {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
