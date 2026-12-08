#!/usr/bin/env python3
"""GIDS_BAM_STAT_ATOMICS / GIDS_BAM_CTRL_ROUND_ROBIN evidence: parse the
backend's statistics-word RMW counters from a simulator stdout log and compare
two runs (knob off vs. on).

The backend prints, per memory partition at every kernel end,

    GIDS BaM stat atomics partition N: stat_atomics_enabled=<0|1>
        ctrl_round_robin_enabled=<0|1> stat_atomic_events=<n>
        stat_atomic_bytes=<n> stat_atomic_events_by_word=<csv>
        stat_atomic_serialized_waits=<n> stat_atomic_serialized_wait_cycles=<n>
        ctrl_counter_events=<n> ctrl_counter_value=<n>
        ctrl_round_robin_selections=<csv> stat_atomic_skipped_pinned=<n>
        stat_atomic_skipped_follower=<n>

(`gids_backend_t::print`, after the `GIDS BaM publish partition N:` line).
`stat_atomics_enabled` / `ctrl_round_robin_enabled` echo the resolved knobs;
`stat_atomic_events` counts the 8-byte RMW control events the knob emitted for
BaM's range_d_t / page_cache_d_t statistics words (`page_cache.h:904-907,
1126-1194`), once per probe sequence (BaM's one `acquire_page` per
`coalesce_page` group): one `access_cnt` per probe leader, one `hit_cnt` per
hit and per released BUSY waiter or poller that claimed its group's outcome,
one `miss_cnt` and one `read_io_cnt` per page fill and one `ctrl_counter` per
fill of replicated data (so under `sector` grouping hits + misses = accesses
and `access = hit + miss`; under `warp_page` grouping the RMW counts are per
group, `access = probe_groups_led` and `hit + miss = groups`).
`stat_atomic_events_by_word` splits them in `gids_bam_stat_word_t` order
(ctrl_counter, access, miss, hit, read_io).
`stat_atomic_serialized_waits` / `_wait_cycles` are how many of those RMWs
found their word's gate held under GIDS_METADATA_ATOMIC_SERIALIZATION=1 and the
cycles they queued (a share of the partition's `metadata_atomic_wait_cycles`).
`ctrl_counter_events` are the ctrl_counter RMWs alone (the only one the miss
path waits for), `ctrl_counter_value` the device-wide counter after the last
fetch_add (advanced by either knob), and `ctrl_round_robin_selections` the fills
each SSD received from `ctrl_counter % n_ctrls` (all zero unless
GIDS_BAM_CTRL_ROUND_ROBIN=1).  `stat_atomic_skipped_pinned` counts the
`access_cnt` / `hit_cnt` RMWs the knob did not emit because GIDS_BAM_PAGE_PIN=1
served the access from the warp's pinned page (BaM's `bam_ptr::operator[]`
never enters `acquire_page`, where those counters live, for a pinned index;
two per pin-hit group), so with the pin on `hits + misses = accesses` no
longer holds for the RMWs (`access_cnt + skipped_pinned/2 = probe sequences`
instead).  `stat_atomic_skipped_follower` counts the probe resolutions (hit,
BUSY wait or miss commit) of `warp_page` group members that booked no outcome
RMW because an earlier member of their group -- normally the leader -- had
already booked the group's one `acquire_page` outcome
(`claim_gids_bam_stat_outcome`); 0 under `sector` grouping, where every sector
is its own group.  All counters are 0 with both knobs off.

The `GIDS backend partition N:` line's `control_kind_requests=` histogram is
indexed by `gids_control_event_kind_t`; the statistics words live in the
BAM_EXTRA_READS region (index 24), the only kind the knob adds to.

Usage:
    stat_atomics_stats.py OFF_RUN_DIR ON_RUN_DIR [--out compare.json]

where each run dir is a run_bam_benchmark.py --out-dir (the stdout log is found
under raw/ and tot_sim_cycles is read from raw/summary.csv).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import sys

import probe_grouping_stats as pg
import publish_events_stats as pe
import queue_mapping_stats as qm

STAT_ATOMICS_ENV_NAME = "GIDS_BAM_STAT_ATOMICS"
STAT_ATOMICS_ENV_DEFAULT = False
CTRL_ROUND_ROBIN_ENV_NAME = "GIDS_BAM_CTRL_ROUND_ROBIN"
CTRL_ROUND_ROBIN_ENV_DEFAULT = False
# The data mapping the round robin is legal under (every SSD holds every page).
CTRL_ROUND_ROBIN_DATA_MAPPING = "replicated"
# gids_bam_stat_word_t order.
STAT_WORDS = ("ctrl_counter", "access_cnt", "miss_cnt", "hit_cnt", "read_io_cnt")
# Every statistics word is a simt::atomic<uint64_t>.
STAT_WORD_BYTES = 8
# Byte index of a word inside the BAM_EXTRA_READS region: the ctrl_counter at
# 0, one 64-byte block per range/window with the four counters in range_d_t
# order.
RANGE_BLOCK_BYTES = 64
# gids_control_event_kind_t index of BAM_EXTRA_READS, the kind the RMWs use.
CONTROL_KIND_INDEX = {"BAM_EXTRA_READS": 24}
# RMWs per hit (access + hit) and per replicated miss (access + miss +
# read_io + ctrl_counter); a striped miss has no ctrl_counter RMW.
EVENTS_PER_HIT = 2
EVENTS_PER_REPLICATED_MISS = 4
EVENTS_PER_STRIPED_MISS = 3

STAT_ATOMICS_RE = re.compile(
    r"^GIDS BaM stat atomics partition (?P<partition>\d+): "
    r"stat_atomics_enabled=(?P<enabled>[01]) "
    r"ctrl_round_robin_enabled=(?P<round_robin>[01]) "
    r"stat_atomic_events=(?P<events>\d+) stat_atomic_bytes=(?P<bytes>\d+) "
    r"stat_atomic_events_by_word=(?P<by_word>[0-9,]*) "
    r"stat_atomic_serialized_waits=(?P<serialized_waits>\d+) "
    r"stat_atomic_serialized_wait_cycles=(?P<serialized_wait_cycles>\d+) "
    r"ctrl_counter_events=(?P<ctrl_counter_events>\d+) "
    r"ctrl_counter_value=(?P<ctrl_counter_value>\d+) "
    r"ctrl_round_robin_selections=(?P<round_robin_selections>[0-9,]*) "
    r"stat_atomic_skipped_pinned=(?P<skipped_pinned>\d+) "
    r"stat_atomic_skipped_follower=(?P<skipped_follower>\d+)$",
    re.M)
INT_FIELDS = ("enabled", "round_robin", "events", "bytes", "serialized_waits",
              "serialized_wait_cycles", "ctrl_counter_events", "ctrl_counter_value", "skipped_pinned",
              "skipped_follower")
LIST_FIELDS = ("by_word", "round_robin_selections")
SUMMED_FIELDS = ("events", "bytes", "serialized_waits", "serialized_wait_cycles",
                 "ctrl_counter_events", "skipped_pinned", "skipped_follower")
# Runtime-stat keys (gids_native_backend[N]_<key> = <value>) for the RMW gate
# the statistics words share with the page-metadata atomics.
GATE_RE = re.compile(
    r"^gids_native_(?:sidecar|backend)\[(?P<partition>\d+)\]_(?P<field>metadata_atomic_acquires|"
    r"metadata_atomic_contentions|metadata_atomic_wait_cycles)\s*=\s*(?P<value>\d+)\s*$", re.M)
GATE_FIELDS = ("metadata_atomic_acquires", "metadata_atomic_contentions", "metadata_atomic_wait_cycles")
# `GIDS backend partition N:` counters the statistics RMWs move: control
# memory totals plus the poll/publish contention set (the extra traffic shifts
# the miss path's CQ polls and the waiters' visibility).
CONTENTION_KEYS = pe.CONTENTION_KEYS
CONTROL_KIND_HISTOGRAM_KEY = pe.CONTROL_KIND_HISTOGRAM_KEY
LIST_KEYS = qm.LIST_KEYS


def stat_word_index(word: str, window: int = 0) -> int:
    """Byte index of `word` for range/window `window` inside BAM_EXTRA_READS
    (gids_backend_t::gids_bam_stat_word_index)."""
    if word == "ctrl_counter":
        return 0
    return RANGE_BLOCK_BYTES * (1 + window) + STAT_WORD_BYTES * (STAT_WORDS.index(word) - 1)


def expected_stat_events(accesses: int, misses: int, replicated: bool = True) -> int:
    """RMWs one run emits at a clean drain: every probe sequence (a sector
    under `sector` grouping, a (warp instruction, page) group under
    `warp_page`: pass `probe_groups_led` as `accesses`) has access_cnt plus
    hit_cnt or miss_cnt; every fill adds read_io_cnt and, for replicated data,
    the ctrl_counter."""
    per_miss = EVENTS_PER_REPLICATED_MISS if replicated else EVENTS_PER_STRIPED_MISS
    return (accesses - misses) * EVENTS_PER_HIT + misses * per_miss


def expected_events_by_word(accesses: int, misses: int, replicated: bool = True) -> list[int]:
    return [misses if replicated else 0, accesses, misses, accesses - misses, misses]


def parse_stat_atomics(stdout: str) -> dict:
    """Last printed value per partition plus totals; absent statistics stay empty."""
    per_partition: dict[int, dict[str, object]] = {}
    for match in STAT_ATOMICS_RE.finditer(stdout):
        fields: dict[str, object] = {name: int(match.group(name)) for name in INT_FIELDS}
        for name in LIST_FIELDS:
            fields[name] = qm.parse_csv_ints(match.group(name))
        per_partition[int(match.group("partition"))] = fields
    totals: dict[str, object] = {name: sum(int(fields[name]) for fields in per_partition.values())
                                 for name in SUMMED_FIELDS}
    for name in LIST_FIELDS:
        summed: list[int] = []
        for fields in per_partition.values():
            values = fields[name]
            if len(summed) < len(values):
                summed.extend([0] * (len(values) - len(summed)))
            for index, value in enumerate(values):
                summed[index] += value
        totals[name] = summed
    return {"partitions": per_partition, "totals": totals}


def parse_gate_stats(stdout: str) -> dict[str, int]:
    """The RMW gate's acquire/contention/wait counters, last value per
    partition, summed."""
    per_partition: dict[int, dict[str, int]] = {}
    for match in GATE_RE.finditer(stdout):
        bucket = per_partition.setdefault(int(match.group("partition")), {})
        bucket[match.group("field")] = int(match.group("value"))
    return {field: sum(bucket.get(field, 0) for bucket in per_partition.values())
            for field in GATE_FIELDS if any(field in bucket for bucket in per_partition.values())}


def parse_contention_stats(stdout: str) -> dict:
    """The publish knob's contention reduction plus the per-queue storage
    issue histogram (round robin moves fills between SSD queue groups)."""
    reduced = pe.parse_contention_stats(stdout)
    lists = qm.parse_contention_stats(stdout)
    for key in LIST_KEYS:
        if key in lists:
            reduced[key] = lists[key]
    histogram = reduced.get(CONTROL_KIND_HISTOGRAM_KEY)
    if isinstance(histogram, list):
        for name, index in CONTROL_KIND_INDEX.items():
            reduced["control_kind_requests_" + name.lower()] = histogram[index] if index < len(histogram) else 0
    return reduced


def probe_sequences(stdout: str, accesses: int) -> int:
    """How many BaM acquire_page calls the run modeled: the probe groups led
    under GIDS_BAM_PROBE_GROUPING=warp_page (one per (warp instruction,
    page) group, `probe_groups_led` on the probe grouping line), the sector
    accesses otherwise (a run without a grouping line is per sector)."""
    grouping = pg.parse_grouping_stats(stdout)
    partitions = grouping["partitions"]
    if partitions and all(fields["grouping"] == "warp_page" for fields in partitions.values()):
        return int(grouping["totals"]["groups_led"])
    return accesses


def describe_run(run_dir: Path) -> dict:
    stdout = qm.find_stdout_log(run_dir).read_text(errors="replace")
    summary = qm.read_summary_row(run_dir)
    stats = parse_stat_atomics(stdout)
    partitions = stats["partitions"]

    def echo(name: str):
        values = sorted(set(int(fields[name]) for fields in partitions.values()))
        if not partitions:
            return None
        return bool(values[0]) if len(values) == 1 else values

    totals = stats["totals"]
    by_word = totals.get("by_word", [])
    return {
        "run_dir": str(run_dir),
        "stat_atomics_enabled": echo("enabled"),
        "ctrl_round_robin_enabled": echo("round_robin"),
        "tot_sim_cycles": int(summary["tot_sim_cycles"]),
        "gids_total_accesses": int(summary.get("gids_total_accesses", 0) or 0),
        "gids_total_hits": int(summary.get("gids_total_hits", 0) or 0),
        "gids_total_misses": int(summary.get("gids_total_misses", 0) or 0),
        "gids_total_busy_waits": int(summary.get("gids_total_busy_waits", 0) or 0),
        "probe_sequences": probe_sequences(stdout, int(summary.get("gids_total_accesses", 0) or 0)),
        "stat_atomic_events": totals.get("events", 0),
        "stat_atomic_bytes": totals.get("bytes", 0),
        "stat_atomic_events_by_word": {word: (by_word[index] if index < len(by_word) else 0)
                                       for index, word in enumerate(STAT_WORDS)},
        "stat_atomic_serialized_waits": totals.get("serialized_waits", 0),
        "stat_atomic_serialized_wait_cycles": totals.get("serialized_wait_cycles", 0),
        "ctrl_counter_events": totals.get("ctrl_counter_events", 0),
        # The counter is device-wide: every partition prints the same value.
        "ctrl_counter_value": max((int(fields["ctrl_counter_value"]) for fields in partitions.values()),
                                  default=0),
        "ctrl_round_robin_selections": totals.get("round_robin_selections", []),
        "stat_atomic_skipped_pinned": totals.get("skipped_pinned", 0),
        "stat_atomic_skipped_follower": totals.get("skipped_follower", 0),
        "gate": parse_gate_stats(stdout),
        "contention": parse_contention_stats(stdout),
    }


def list_delta(before: list[int], after: list[int]) -> list[int]:
    width = max(len(before), len(after))
    return [(after[i] if i < len(after) else 0) - (before[i] if i < len(before) else 0) for i in range(width)]


def compare_runs(off_dir: Path, on_dir: Path) -> dict:
    off = describe_run(off_dir)
    on = describe_run(on_dir)

    def deltas(key: str) -> dict:
        delta = {}
        for name in sorted(set(off[key]) | set(on[key])):
            a = off[key].get(name)
            b = on[key].get(name)
            if isinstance(a, int) and isinstance(b, int):
                delta[name] = b - a
            elif isinstance(a, list) and isinstance(b, list):
                delta[name] = list_delta(a, b)
        return delta

    # Expected RMWs follow BaM's acquire_page count: probe groups under
    # warp_page grouping, sectors otherwise, minus the pin-served sequences
    # (two skipped words each: `access_cnt + skipped_pinned / 2 = sequences`).
    accesses = on["probe_sequences"] - on["stat_atomic_skipped_pinned"] // 2
    misses = on["gids_total_misses"]
    waits = on["stat_atomic_serialized_waits"]
    return {
        "schema_version": 1,
        "knobs": [STAT_ATOMICS_ENV_NAME, CTRL_ROUND_ROBIN_ENV_NAME],
        "off": off,
        "on": on,
        "tot_sim_cycles_delta": on["tot_sim_cycles"] - off["tot_sim_cycles"],
        "stat_atomic_events_delta": on["stat_atomic_events"] - off["stat_atomic_events"],
        "expected_stat_atomic_events_on": expected_stat_events(accesses, misses),
        "expected_stat_atomic_events_by_word_on": dict(zip(STAT_WORDS, expected_events_by_word(accesses, misses))),
        "stat_atomic_serialized_wait_cycles_per_wait":
            (on["stat_atomic_serialized_wait_cycles"] / waits) if waits else None,
        "ctrl_counter_events_delta": on["ctrl_counter_events"] - off["ctrl_counter_events"],
        "stat_atomic_skipped_pinned_delta": on["stat_atomic_skipped_pinned"] - off["stat_atomic_skipped_pinned"],
        "stat_atomic_skipped_follower_delta":
            on["stat_atomic_skipped_follower"] - off["stat_atomic_skipped_follower"],
        "ctrl_round_robin_selections_delta": list_delta(off["ctrl_round_robin_selections"],
                                                        on["ctrl_round_robin_selections"]),
        "gate_delta": deltas("gate"),
        "contention_delta": deltas("contention"),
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
