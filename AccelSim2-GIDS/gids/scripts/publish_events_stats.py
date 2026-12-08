#!/usr/bin/env python3
"""GIDS_BAM_PUBLISH_EVENTS evidence: parse the backend's miss-path publish
statistics from a simulator stdout log and compare two runs (knob off vs. on).

The backend prints, per memory partition at every kernel end,

    GIDS BaM publish partition N: publish_events_enabled=<0|1>
        publish_events=<n> publish_bytes=<n>
        publish_visibility_delay_cycles=<n> publish_pending=<n>

(`gids_backend_t::print`, after the `GIDS BaM poll model partition N:` line).
`publish_events_enabled` echoes the resolved GIDS_BAM_PUBLISH_EVENTS;
`publish_events` counts the control memory events the knob emitted (one BUSY
`PAGE_STATE` RMW per miss at miss detection; one page-offset `METADATA` store,
one VALID `PAGE_STATE` RMW and one `TLB_ENTRY` write per fill at fill commit,
so 4 per miss at a clean drain), `publish_bytes` their bytes,
`publish_visibility_delay_cycles` the cycles between a fill's DMA landing and
its VALID publish completing (summed over fills; the waiters' visibility is
gated on that completion), and `publish_pending` the publishes still in
flight when the line was printed (0 at a clean drain).  All are 0 with the
knob off.

The `GIDS backend partition N:` line's `control_kind_requests=` histogram is
indexed by `gids_control_event_kind_t`; the first three entries (METADATA,
BAM_PAGE_STATE, BAM_TLB_ENTRY) are the kinds the publishes add to.

Usage:
    publish_events_stats.py OFF_RUN_DIR ON_RUN_DIR [--out compare.json]

where each run dir is a run_bam_benchmark.py --out-dir (the stdout log is found
under raw/ and tot_sim_cycles is read from raw/summary.csv).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import sys

import poll_model_stats as pm
import queue_mapping_stats as qm

ENV_NAME = "GIDS_BAM_PUBLISH_EVENTS"
ENV_DEFAULT = False
# Control events per miss once the fill has committed: BUSY RMW, offset store,
# VALID RMW, TLB entry write.
EVENTS_PER_MISS = 4
# BaM data_page_t (page_cache.h:96-101): uint32 state, uint32 offset.
PAGE_OFFSET_BYTES = 4
# gids_control_event_kind_t order (gids_backend.h): the kinds publishes use.
CONTROL_KIND_INDEX = {"METADATA": 0, "BAM_PAGE_STATE": 1, "BAM_TLB_ENTRY": 2}

PUBLISH_RE = re.compile(
    r"^GIDS BaM publish partition (?P<partition>\d+): "
    r"publish_events_enabled=(?P<enabled>[01]) publish_events=(?P<events>\d+) "
    r"publish_bytes=(?P<bytes>\d+) "
    r"publish_visibility_delay_cycles=(?P<visibility_delay>\d+) "
    r"publish_pending=(?P<pending>\d+)$",
    re.M)
INT_FIELDS = ("enabled", "events", "bytes", "visibility_delay", "pending")
SUMMED_FIELDS = ("events", "bytes", "visibility_delay", "pending")
# `GIDS backend partition N:` counters the publishes move: control memory
# request/byte totals, metadata atomics and requests, plus the poll-model
# contention set (the waiters' visibility shifts under the knob).
CONTENTION_KEYS = pm.CONTENTION_KEYS + (
    "control_memory_requests", "control_memory_write_requests", "control_memory_bytes",
    "control_native_completions", "metadata_requests", "bam_metadata_atomic_ops",
    "bam_metadata_atomic_bytes", "bam_state_fetch_adds", "bam_tlb_lookups",
)
CONTROL_KIND_HISTOGRAM_KEY = "control_kind_requests"


def expected_publish_bytes(misses: int, page_state_bytes: int = 4, tlb_entry_bytes: int = 32) -> int:
    """Bytes the four publishes of one committed miss move: two PAGE_STATE RMWs
    (BUSY, VALID; GIDS_BAM_PAGE_STATE_BYTES), the 4-byte offset store into the
    page's METADATA entry, and one TLB entry write (GIDS_BAM_TLB_ENTRY_BYTES)."""
    return misses * (2 * page_state_bytes + PAGE_OFFSET_BYTES + tlb_entry_bytes)


def parse_publish_stats(stdout: str) -> dict:
    """Last printed value per partition plus totals; absent statistics stay empty."""
    per_partition: dict[int, dict[str, int]] = {}
    for match in PUBLISH_RE.finditer(stdout):
        per_partition[int(match.group("partition"))] = {name: int(match.group(name)) for name in INT_FIELDS}
    totals = {name: sum(fields[name] for fields in per_partition.values()) for name in SUMMED_FIELDS}
    return {"partitions": per_partition, "totals": totals}


def parse_contention_stats(stdout: str) -> dict:
    """Scalar counters summed (maxed for *_max_*) over partitions, plus the
    control-kind request histogram summed element-wise."""
    per_partition: dict[int, dict[str, str]] = {}
    for match in qm.PARTITION_LINE_RE.finditer(stdout):
        tokens = dict(token.split("=", 1) for token in match.group("body").split(" ") if "=" in token)
        per_partition[int(match.group("partition"))] = tokens
    reduced: dict[str, object] = {}
    for key in CONTENTION_KEYS:
        values = [int(tokens[key]) for tokens in per_partition.values() if key in tokens]
        if not values:
            continue
        reduced[key] = max(values) if key.startswith("max_") or "_max_" in key else sum(values)
    histograms = [qm.parse_csv_ints(tokens[CONTROL_KIND_HISTOGRAM_KEY])
                  for tokens in per_partition.values() if CONTROL_KIND_HISTOGRAM_KEY in tokens]
    if histograms:
        width = max(len(histogram) for histogram in histograms)
        summed = [0] * width
        for histogram in histograms:
            for index, value in enumerate(histogram):
                summed[index] += value
        reduced[CONTROL_KIND_HISTOGRAM_KEY] = summed
        for name, index in CONTROL_KIND_INDEX.items():
            reduced["control_kind_requests_" + name.lower()] = summed[index] if index < width else 0
    return reduced


def describe_run(run_dir: Path) -> dict:
    stdout = qm.find_stdout_log(run_dir).read_text(errors="replace")
    summary = qm.read_summary_row(run_dir)
    stats = parse_publish_stats(stdout)
    partitions = stats["partitions"]
    enabled = sorted(set(fields["enabled"] for fields in partitions.values()))
    return {
        "run_dir": str(run_dir),
        "publish_events_enabled": (bool(enabled[0]) if len(enabled) == 1 else enabled) if partitions else None,
        "tot_sim_cycles": int(summary["tot_sim_cycles"]),
        "gids_total_accesses": int(summary.get("gids_total_accesses", 0) or 0),
        "gids_total_misses": int(summary.get("gids_total_misses", 0) or 0),
        "publish_events": stats["totals"].get("events", 0),
        "publish_bytes": stats["totals"].get("bytes", 0),
        "publish_visibility_delay_cycles": stats["totals"].get("visibility_delay", 0),
        "publish_pending": stats["totals"].get("pending", 0),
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
        elif isinstance(a, list) and isinstance(b, list):
            width = max(len(a), len(b))
            delta[key] = [(b[i] if i < len(b) else 0) - (a[i] if i < len(a) else 0) for i in range(width)]
    misses = on["gids_total_misses"]
    return {
        "schema_version": 1,
        "knobs": [ENV_NAME],
        "off": off,
        "on": on,
        "tot_sim_cycles_delta": on["tot_sim_cycles"] - off["tot_sim_cycles"],
        "publish_events_delta": on["publish_events"] - off["publish_events"],
        "publish_bytes_delta": on["publish_bytes"] - off["publish_bytes"],
        "expected_publish_events_on": misses * EVENTS_PER_MISS,
        "publish_visibility_delay_per_fill": (on["publish_visibility_delay_cycles"] / misses) if misses else None,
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
