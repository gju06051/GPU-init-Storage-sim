#!/usr/bin/env python3
"""GIDS_BAM_PROBE_GROUPING / GIDS_BAM_PAGE_PIN evidence: parse the backend's
probe-grouping statistics from a simulator stdout log and compare two runs
(knobs off vs. on).

The backend prints, per memory partition at every kernel end,

    GIDS BaM probe grouping partition N: probe_grouping=<sector|warp_page>
        page_pin_enabled=<0|1> probe_groups_led=<n> probe_group_followers=<n>
        probe_group_cross_partition_followers=<n> probe_group_max_sectors=<n>
        probe_group_follower_wait_cycles=<n> probe_group_release_events=<n>
        probe_group_release_skips=<n> probe_groups_open=<n>
        probe_groups_closed_by_count=<n> probe_groups_closed_by_warp_exit=<n>
        page_pin_hits=<n> page_pin_switches=<n> page_pin_exit_releases=<n>
        page_pin_release_deferrals=<n> page_pin_stale_hits=<n>
        page_pinned_evictions_blocked=<n> page_pins_live=<n>
        page_pin_skipped_no_inst=<n> page_pin_deferred_releases=<n>
        page_pin_releases_pending=<n>

(`gids_backend_t::print`, after the `GIDS BaM stat atomics partition N:` line).
`probe_grouping` echoes the resolved GIDS_BAM_PROBE_GROUPING; under
`warp_page` `probe_groups_led` counts the probe sequences this partition
issued (one per (warp instruction, storage page) group, BaM coalesce_page's
master), `probe_group_followers` the sectors that joined an existing group
without probe events of their own (`_cross_partition_followers` those whose
leader ran on another memory partition), `probe_group_max_sectors` the widest
group, `probe_group_follower_wait_cycles` the cycles followers waited for
their group's probe (sum of probe-ready minus arrival),
`probe_group_release_events` the REF_RELEASE RMWs emitted by a group's last
completing member and `probe_group_release_skips` the member completions that
freed their slot reference without an RMW.  `probe_groups_closed_by_count`
counts groups that closed because every member the leader predicted (distinct
L2 units of its lanes' elements on the page, split at page boundaries like
`gids_request_chunks()`) had joined, `probe_groups_closed_by_warp_exit` groups
the warp's exit closed with members still expected (nonzero = the prediction
and the L2's request split disagreed).  `probe_groups_open`, `page_pins_live`
and `page_pin_releases_pending` are device-wide table sizes (0 at a clean
drain; the line repeats them on every partition).  With GIDS_BAM_PAGE_PIN=1
`page_pin_hits` counts groups whose page was already the warp's pinned page
(no TLB / PAGE_STATE / REF_ACQUIRE events), `page_pin_switches` pin moves to
another page (one REF_RELEASE each, emitted at the switch or deferred),
`page_pin_exit_releases` pins released when the warp exited (bam_ptr::fini),
`page_pin_release_deferrals` member completions whose release the pin
absorbed, `page_pin_stale_hits` pin hits on a page that was not resident,
`page_pinned_evictions_blocked` victim-scan candidates skipped while a pin
held them, `page_pin_skipped_no_inst` leader requests without a warp
instruction (L2 write-backs) that consulted no pin, and
`page_pin_deferred_releases` pin releases (switch or exit) handed to the last
completing member of the groups the pin covered so one REF_ACQUIRE never gets
two REF_RELEASEs.  All counters are 0 with both knobs off.

The `GIDS backend partition N:` line carries the counters the knobs move:
`bam_warp_groups` / `bam_warp_leaders` / `bam_warp_coalesced_lanes` /
`bam_warp_divergent_groups` (booked per group under `warp_page`, per sector
under `sector`), `bam_tlb_lookups`, `bam_state_fetch_adds`,
`bam_refcount_acquires` / `_releases`, `metadata_requests`, and the
`uop_match_page` / `uop_cache_probe` / `uop_ref_acquire` / `uop_ref_release`
micro-op counts; `cache_probes`, `accesses` and `hits` stay per sector.

Usage:
    probe_grouping_stats.py OFF_RUN_DIR ON_RUN_DIR [--out compare.json]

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

GROUPING_ENV_NAME = "GIDS_BAM_PROBE_GROUPING"
GROUPING_ENV_DEFAULT = "sector"
GROUPING_ENV_VALUES = ("sector", "warp_page")
PIN_ENV_NAME = "GIDS_BAM_PAGE_PIN"
PIN_ENV_DEFAULT = False
# Sector size the grouping counts members in (a coalesced 32-lane read of
# 8-byte elements is 256 bytes = 8 sectors, of 4-byte elements 4 sectors).
SECTOR_BYTES = 32

GROUPING_RE = re.compile(
    r"^GIDS BaM probe grouping partition (?P<partition>\d+): "
    r"probe_grouping=(?P<grouping>\S+) page_pin_enabled=(?P<pin_enabled>[01]) "
    r"probe_groups_led=(?P<groups_led>\d+) probe_group_followers=(?P<followers>\d+) "
    r"probe_group_cross_partition_followers=(?P<cross_partition_followers>\d+) "
    r"probe_group_max_sectors=(?P<max_sectors>\d+) "
    r"probe_group_follower_wait_cycles=(?P<follower_wait_cycles>\d+) "
    r"probe_group_release_events=(?P<release_events>\d+) "
    r"probe_group_release_skips=(?P<release_skips>\d+) "
    r"probe_groups_open=(?P<groups_open>\d+) "
    r"probe_groups_closed_by_count=(?P<groups_closed_by_count>\d+) "
    r"probe_groups_closed_by_warp_exit=(?P<groups_closed_by_warp_exit>\d+) "
    r"page_pin_hits=(?P<pin_hits>\d+) "
    r"page_pin_switches=(?P<pin_switches>\d+) page_pin_exit_releases=(?P<pin_exit_releases>\d+) "
    r"page_pin_release_deferrals=(?P<pin_release_deferrals>\d+) "
    r"page_pin_stale_hits=(?P<pin_stale_hits>\d+) "
    r"page_pinned_evictions_blocked=(?P<pinned_evictions_blocked>\d+) "
    r"page_pins_live=(?P<pins_live>\d+) "
    r"page_pin_skipped_no_inst=(?P<pin_skipped_no_inst>\d+) "
    r"page_pin_deferred_releases=(?P<pin_deferred_releases>\d+) "
    r"page_pin_releases_pending=(?P<pin_releases_pending>\d+)$",
    re.M)
INT_FIELDS = ("pin_enabled", "groups_led", "followers", "cross_partition_followers", "max_sectors",
              "follower_wait_cycles", "release_events", "release_skips", "groups_open",
              "groups_closed_by_count", "groups_closed_by_warp_exit", "pin_hits",
              "pin_switches", "pin_exit_releases", "pin_release_deferrals", "pin_stale_hits",
              "pinned_evictions_blocked", "pins_live", "pin_skipped_no_inst", "pin_deferred_releases",
              "pin_releases_pending")
SUMMED_FIELDS = ("groups_led", "followers", "cross_partition_followers", "follower_wait_cycles",
                 "release_events", "release_skips", "groups_closed_by_count", "groups_closed_by_warp_exit",
                 "pin_hits", "pin_switches", "pin_exit_releases", "pin_release_deferrals", "pin_stale_hits",
                 "pinned_evictions_blocked", "pin_skipped_no_inst", "pin_deferred_releases")
MAXED_FIELDS = ("max_sectors",)
# Device-wide table sizes repeated on every partition's line: the last block's
# value, not a sum.
GLOBAL_FIELDS = ("groups_open", "pins_live", "pin_releases_pending")
# `GIDS backend partition N:` counters a different grouping moves (summed;
# *_max_* keys maxed).
CONTENTION_KEYS = (
    "accesses", "hits", "misses", "cache_probes", "busy_waits",
    "bam_warp_groups", "bam_warp_leaders", "bam_warp_coalesced_lanes", "bam_warp_divergent_groups",
    "bam_tlb_lookups", "bam_state_fetch_adds", "bam_refcount_acquires", "bam_refcount_releases",
    "bam_metadata_atomic_ops", "bam_metadata_atomic_bytes", "metadata_requests",
    "uop_match_page", "uop_cache_probe", "uop_ref_acquire", "uop_ref_release",
    "control_memory_requests", "control_memory_write_requests", "control_memory_bytes",
    "control_native_completions", "metadata_atomic_contentions", "metadata_atomic_wait_cycles",
    "cache_slot_ref_acquires", "cache_slot_ref_releases", "evictions", "bam_victim_refcount_blocked",
)


def parse_grouping_stats(stdout: str) -> dict:
    """Last printed value per partition plus totals; absent statistics stay empty."""
    per_partition: dict[int, dict[str, object]] = {}
    for match in GROUPING_RE.finditer(stdout):
        fields: dict[str, object] = {name: int(match.group(name)) for name in INT_FIELDS}
        fields["grouping"] = match.group("grouping")
        per_partition[int(match.group("partition"))] = fields
    totals: dict[str, int] = {name: sum(int(fields[name]) for fields in per_partition.values())
                              for name in SUMMED_FIELDS}
    for name in MAXED_FIELDS:
        totals[name] = max((int(fields[name]) for fields in per_partition.values()), default=0)
    for name in GLOBAL_FIELDS:
        totals[name] = max((int(fields[name]) for fields in per_partition.values()), default=0)
    return {"partitions": per_partition, "totals": totals}


def parse_contention_stats(stdout: str) -> dict:
    """Scalar counters of the last `GIDS backend partition N:` line per
    partition, summed (maxed for *_max_*) over partitions."""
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


def coalescing_summary(contention: dict) -> dict:
    """Groups, lanes per group and the divergent share from the warp-group
    counters (coalesced_lanes counts lanes beyond the leader)."""
    groups = contention.get("bam_warp_groups", 0)
    lanes = contention.get("bam_warp_coalesced_lanes", 0) + groups
    return {
        "warp_groups": groups,
        "lanes_per_group": (lanes / groups) if groups else None,
        "divergent_share": (contention.get("bam_warp_divergent_groups", 0) / groups) if groups else None,
    }


def describe_run(run_dir: Path) -> dict:
    stdout = qm.find_stdout_log(run_dir).read_text(errors="replace")
    summary = qm.read_summary_row(run_dir)
    stats = parse_grouping_stats(stdout)
    partitions = stats["partitions"]
    groupings = sorted(set(str(fields["grouping"]) for fields in partitions.values()))
    pins = sorted(set(int(fields["pin_enabled"]) for fields in partitions.values()))
    contention = parse_contention_stats(stdout)
    return {
        "run_dir": str(run_dir),
        "probe_grouping": (groupings[0] if len(groupings) == 1 else groupings) if partitions else None,
        "page_pin_enabled": (bool(pins[0]) if len(pins) == 1 else pins) if partitions else None,
        "tot_sim_cycles": int(summary["tot_sim_cycles"]),
        "gids_total_accesses": int(summary.get("gids_total_accesses", 0) or 0),
        "gids_total_misses": int(summary.get("gids_total_misses", 0) or 0),
        "grouping": dict(stats["totals"]),
        "coalescing": coalescing_summary(contention),
        "contention": contention,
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
    ratios = {}
    for key in ("bam_tlb_lookups", "bam_state_fetch_adds", "bam_refcount_acquires", "bam_refcount_releases",
                "uop_cache_probe", "uop_ref_acquire", "uop_match_page", "bam_warp_groups"):
        a = off["contention"].get(key)
        b = on["contention"].get(key)
        ratios[key] = (a / b) if isinstance(a, int) and isinstance(b, int) and b else None
    on_groups = on["grouping"]
    return {
        "schema_version": 1,
        "knobs": [GROUPING_ENV_NAME, PIN_ENV_NAME],
        "off": off,
        "on": on,
        "tot_sim_cycles_delta": on["tot_sim_cycles"] - off["tot_sim_cycles"],
        "probe_groups_led_on": on_groups.get("groups_led", 0),
        "sectors_per_group_on": ((on_groups.get("groups_led", 0) + on_groups.get("followers", 0))
                                 / on_groups["groups_led"]) if on_groups.get("groups_led") else None,
        "off_over_on_ratios": ratios,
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
