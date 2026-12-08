#!/usr/bin/env python3
"""Strict, offline analysis of observational GIDS control phase JSONL traces.

Exact comparison concerns instrumented modeled edges, including observation
order for equal-cycle edges. It is not proof of uninstrumented request ownership
or of whole-simulator correctness. Sampled/capped/unfinished traces are never
accepted as full-equivalence evidence. Intervals overlap and are not additive.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from collections import Counter, defaultdict
from pathlib import Path


class TraceError(ValueError):
    """Malformed or inadmissible trace evidence."""


UINT_MAX = (1 << 64) - 1
EVENT_KEYS = {
    "type", "seq", "domain", "id", "stage", "cycle", "observation_cycle",
    "partition", "related_id", "address", "detail", "terminal", "diagnostic",
}
STATUS_KEYS = {
    "type", "cycle", "observed", "records", "sampled_out", "dropped_cap",
    "invalid", "write_errors", "pending",
}
HEADER_KEYS = {
    "type", "schema_version", "clock", "ordering", "sample_every", "max_records",
    "request_spine", "pending_scope",
}
DIAGNOSTIC_STAGES = {
    "retry", "wake", "atomic_retry", "atomic_wake", "dependency_retry",
    "dependency_wake", "native_retry", "native_wake", "atomic_wait",
}
CONTROL_INTERVALS = (
    ("created", "admitted"), ("admitted", "first_issue"),
    ("atomic_contention_begin", "atomic_acquire"),
    ("atomic_acquire", "atomic_read_response"),
    ("atomic_read_response", "atomic_write_issue"),
    ("atomic_write_issue", "atomic_release"),
    ("first_issue", "complete"), ("complete", "retire"),
)
REQUEST_STAGES = (
    "admission", "submission", "device_complete", "dma_visible", "cq_visible",
    "poll", "position_lock", "contiguous_head", "sqhd", "cid_release",
)
REQUEST_INTERVALS = tuple(zip(REQUEST_STAGES, REQUEST_STAGES[1:]))
TOKEN_STAGES = (
    "created", "admission", "submission", "storage_ready", "dma_visible",
    "cq_visible", "poll", "position_lock", "contiguous_head", "sqhd", "cid_release",
)
TOKEN_INTERVALS = tuple(zip(TOKEN_STAGES, TOKEN_STAGES[1:]))


def _unique_pairs(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise TraceError(f"duplicate JSON key: {key}")
        result[key] = value
    return result


def _integer(value, name, *, positive=False):
    if type(value) is not int or value < (1 if positive else 0) or value > UINT_MAX:
        raise TraceError(f"{name}: expected {'positive' if positive else 'nonnegative'} uint64")
    return value


def _label(value, name):
    if (not isinstance(value, str) or not 1 <= len(value) <= 96 or
            any(c not in "abcdefghijklmnopqrstuvwxyz0123456789_" for c in value)):
        raise TraceError(f"{name}: invalid trace label")


def _keys(row, expected):
    if type(row) is not dict or set(row) != expected:
        raise TraceError(f"unexpected fields for {row.get('type') if isinstance(row, dict) else 'nonobject'}")


def _histogram(values):
    """Exact observed samples; nearest-rank quantiles are not fitted estimates."""
    if not values:
        return {"count": 0, "min": None, "max": None, "mean": None,
                "p50": None, "p95": None, "p99": None, "log2_buckets": {}}
    ordered = sorted(values)
    buckets = Counter("0" if v == 0 else f"{1 << (v.bit_length() - 1)}..{(1 << v.bit_length()) - 1}"
                      for v in ordered)
    return {
        "count": len(values), "min": ordered[0], "max": ordered[-1],
        "mean": sum(values) / len(values),
        **{f"p{p}": ordered[max(0, math.ceil(p * len(values) / 100) - 1)]
           for p in (50, 95, 99)},
        "log2_buckets": dict(buckets),
    }


def _phase_report(events):
    entities = defaultdict(list)
    for event in events:
        if not event["diagnostic"]:
            entities[(event["partition"], event["domain"], event["id"])].append(event)
    phase_rows = []
    violations = []
    for domain in sorted({key[1] for key in entities}):
        members = [rows for key, rows in entities.items() if key[1] == domain]
        pairs = (CONTROL_INTERVALS if domain == "control" else TOKEN_INTERVALS
                 if domain == "io_token" else (("admission", "complete"),)
                 if domain == "request" else ())
        for begin, end in pairs:
            values = []
            absent_begin = absent_end = repeated = inverted = 0
            for rows in members:
                starts = [r for r in rows if r["stage"] == begin]
                ends = [r for r in rows if r["stage"] == end]
                absent_begin += not starts
                absent_end += not ends
                if not starts or not ends:
                    continue
                # A repeated stage may represent several chunks or CQ polls.
                # Do not silently select first/last and call it one request ROI.
                if len(starts) != 1 or len(ends) != 1:
                    repeated += 1
                    continue
                delta = ends[0]["cycle"] - starts[0]["cycle"]
                if delta < 0:
                    inverted += 1
                    continue
                values.append(delta)
            if inverted:
                violations.append(f"{domain}:{begin}->{end}: {inverted} negative intervals")
            phase_rows.append({
                "domain": domain, "begin": begin, "end": end,
                "unit": "gpu_core_cycles", "population": "same_explicit_entity_id",
                "entity_count": len(members), "missing_begin": absent_begin,
                "missing_end": absent_end, "ambiguous_repeated_stage": repeated,
                "negative_interval": inverted,
                "supported": bool(values), "histogram": _histogram(values),
                "boundary_note": "SSD completion plus PCIe arrival, not pure device completion"
                if "storage_ready" in (begin, end) else None,
            })
    request_members = [rows for key, rows in entities.items() if key[1] == "request"]
    complete_spines = sum(all(sum(r["stage"] == stage for r in rows) == 1
                              for stage in REQUEST_STAGES) for rows in request_members)
    missing = [stage for stage in REQUEST_STAGES
               if not any(r["stage"] == stage for rows in request_members for r in rows)]
    links = [event for event in events if event["domain"] == "io_token" and
             event["stage"] in ("link_parent", "link_poll_owner")]
    linked_tokens = defaultdict(set)
    for edge in links:
        linked_tokens[(edge["partition"], edge["id"])].add(edge["related_id"])
    return {
        "intervals": phase_rows,
        "intervals_are_overlapping_not_additive": True,
        "quantiles": "nearest_rank_exact_observed_samples_not_population_estimates",
        "cycle_fields": {
            "cycle": "modeled logical phase boundary; may be historical when observed",
            "observation_cycle": "core cycle of callback or state-transition observation",
            "seq": "global file observation order, including ties; not sorted by cycle",
        },
        "ownership_links": {
            "recorded_edges": len(links),
            "tokens_with_links": len(linked_tokens),
            "tokens_with_multiple_explicit_parent_ids": sum(len(v) > 1 for v in linked_tokens.values()),
            "all_coalesced_parent_membership_supported": False,
            "note": "Runtime links identify the polling owner where supplied. Unrecorded cache/coalesced parents remain unsupported, not assigned by FIFO.",
        },
        "request_spine": {
            "population": "domain=request, exact partition+id only; no inferred FIFO links",
            "request_entities": len(request_members),
            "complete_same_id_spines": complete_spines,
            "missing_stages": missing,
            "complete": bool(request_members) and complete_spines == len(request_members),
            "many_parent_ownership": "explicit link edges retained; never collapsed to one parent",
        },
        "violations": violations,
    }


def _parse_full_trace(path, require_complete=False):
    path = Path(path)
    events = []
    header = footer = None
    snapshots = []
    raw_hash = hashlib.sha256()
    pending = set()
    counts = Counter()
    last_status = None
    truncated_last_line = False
    with path.open("rb") as stream:
        for line_number, raw in enumerate(stream, 1):
            raw_hash.update(raw)
            if not raw.endswith(b"\n"):
                # Process termination may cut a JSON line. Preserve valid prefix
                # diagnostics but never treat this as complete trace evidence.
                truncated_last_line = True
                break
            try:
                row = json.loads(raw, object_pairs_hook=_unique_pairs,
                                 parse_constant=lambda s: (_ for _ in ()).throw(TraceError(s)))
            except (ValueError, UnicodeError) as exc:
                raise TraceError(f"line {line_number}: invalid JSON: {exc}") from exc
            if not isinstance(row, dict):
                raise TraceError(f"line {line_number}: object required")
            kind = row.get("type")
            if footer is not None:
                raise TraceError("record after footer")
            if header is None:
                _keys(row, HEADER_KEYS)
                if (kind != "header" or type(row["schema_version"]) is not int or
                        row["schema_version"] != 1 or row["clock"] != "gpu_core_cycle" or
                        row["ordering"] != "observation_sequence" or
                        row["request_spine"] != "only_explicitly_observed_links" or
                        row["pending_scope"] != "selected_entities_with_recorded_nonterminal_edges"):
                    raise TraceError("unsupported trace header")
                _integer(row["sample_every"], "sample_every", positive=True)
                _integer(row["max_records"], "max_records", positive=True)
                header = row
                continue
            if kind == "event":
                _keys(row, EVENT_KEYS)
                for name in ("seq", "id", "cycle", "observation_cycle", "partition", "related_id", "address", "detail"):
                    _integer(row[name], name)
                for name in ("domain", "stage"):
                    _label(row[name], name)
                for name in ("terminal", "diagnostic"):
                    if type(row[name]) is not bool:
                        raise TraceError(f"{name} must be boolean")
                if row["diagnostic"] and row["stage"] not in DIAGNOSTIC_STAGES:
                    raise TraceError("only explicitly recognized retry/wake stages may be diagnostic")
                if row["diagnostic"] and row["terminal"]:
                    raise TraceError("diagnostic retry/wake cannot terminate a modeled lifecycle")
                if row["seq"] != len(events) + 1:
                    raise TraceError("nonconsecutive event observation sequence")
                if row["id"] % header["sample_every"] != 0:
                    raise TraceError("event violates deterministic entity sampling")
                if len(events) >= header["max_records"]:
                    raise TraceError("event count exceeds declared record cap")
                entity = (row["partition"], row["domain"], row["id"])
                if row["terminal"]:
                    pending.discard(entity)
                else:
                    pending.add(entity)
                events.append(row)
                counts[f"{row['domain']}:{row['stage']}"] += 1
            elif kind in ("snapshot", "footer"):
                _keys(row, STATUS_KEYS)
                for key in STATUS_KEYS - {"type"}:
                    _integer(row[key], key)
                if row["records"] != len(events):
                    raise TraceError("status record count differs from observed prefix")
                if row["observed"] != sum(row[k] for k in ("records", "sampled_out", "dropped_cap", "invalid")):
                    raise TraceError("status counters do not conserve observed calls")
                if last_status and any(row[k] < last_status[k] for k in (
                        "observed", "records", "sampled_out", "dropped_cap", "invalid", "write_errors")):
                    raise TraceError("status counters moved backwards")
                if not row["dropped_cap"] and row["pending"] != len(pending):
                    raise TraceError("status pending count differs from recorded lifecycle")
                if row["dropped_cap"] and row["records"] != header["max_records"]:
                    raise TraceError("cap drops occurred before cap was reached")
                if header["sample_every"] == 1 and row["sampled_out"]:
                    raise TraceError("sampled out records with sampling disabled")
                last_status = row
                if kind == "footer":
                    footer = row
                else:
                    snapshots.append(row)
            else:
                raise TraceError(f"unexpected record kind: {kind}")
    if header is None:
        raise TraceError("missing complete trace header")
    phases = _phase_report(events)
    reasons = []
    if footer is None:
        reasons.append("missing_footer_process_exit_or_unfinished")
    if truncated_last_line:
        reasons.append("truncated_last_line")
    if header["sample_every"] != 1:
        reasons.append("entity_sampling_enabled")
    if footer:
        for key in ("dropped_cap", "invalid", "write_errors", "pending"):
            if footer[key]:
                reasons.append(f"{key}={footer[key]}")
    if not any(not event["diagnostic"] for event in events):
        reasons.append("no_instrumented_events")
    reasons.extend(phases["violations"])
    complete = not reasons
    result = {
        "schema_version": 1, "path": str(path), "sha256": raw_hash.hexdigest(),
        "header": header, "footer": footer, "snapshots": snapshots,
        "events": events, "stage_counts": dict(sorted(counts.items())),
        "recorded_pending": len(pending), "complete": complete,
        "incomplete_reasons": reasons, "phases": phases,
        "censoring": {
            "missing_footer": footer is None, "truncated_last_line": truncated_last_line,
            "sampled_entities_only": header["sample_every"] != 1,
            "last_status": last_status,
            "pending_unobserved_entities": None,
            "note": "Only recorded selected entities are counted; omitted stages and coalesced ownership are not inferred.",
        },
    }
    if require_complete and not complete:
        raise TraceError("incomplete trace: " + ", ".join(reasons))
    return result



# Schema 2 deliberately retains only request/I/O summaries and global control
# counts. No comparison of this representation proves individual control edges.
COMPACT_DOMAINS = ("control", "request", "io_token")
COMPACT_CONTROL_STAGES = (
    "created", "link_parent", "link_io_token", "admitted",
    "atomic_contention_begin", "atomic_acquire", "first_issue",
    "atomic_read_response", "atomic_write_issue", "atomic_release", "complete", "retire",
)
COMPACT_ENTITY_STAGES = (
    "admission", "complete", "created", "link_poll_owner", "link_parent",
    "submission", "storage_ready", "dma_visible", "cq_visible", "poll",
    "position_lock", "contiguous_head", "sqhd", "cid_release_control",
    "cq_resource_release", "cid_release", "resources_released_without_cid",
)
COMPACT_HEADER_KEYS = {
    "type", "schema_version", "mode", "clock", "ordering", "full_event_equivalence",
    "sample_every", "max_records", "max_bytes", "max_active_entities",
    "control_stage_names", "control_kind_count", "entity_stage_names",
}
COMPACT_SUMMARY_KEYS = {
    "type", "seq", "domain", "id", "partition", "address", "terminal_stage",
    "observed_edges", "stage_counts", "stage_cycles", "stage_observation_cycles",
    "stage_details", "links",
}
COMPACT_STATUS_KEYS = {
    "type", "cycle", "observed", "records", "output_bytes_before_status",
    "invalid", "write_errors", "domain_observed", "domain_started", "domain_terminal",
    "control_stage_counts", "control_stage_kind_counts", "pending", "active_peak",
    "dropped_active_observations", "dropped_links", "dropped_record_cap",
    "dropped_byte_cap", "snapshots_suppressed", "lifecycle_errors",
}
COMPACT_CENSOR_KEYS = (
    "invalid", "write_errors", "dropped_active_observations", "dropped_links",
    "dropped_record_cap", "dropped_byte_cap", "lifecycle_errors",
)
MAX_COMPACT_LINE_BYTES = 4 * 1024 * 1024


def _decode_trace_line(raw, line_number):
    try:
        row = json.loads(raw, object_pairs_hook=_unique_pairs,
                         parse_constant=lambda s: (_ for _ in ()).throw(TraceError(s)))
    except (ValueError, UnicodeError) as exc:
        raise TraceError(f"line {line_number}: invalid JSON: {exc}") from exc
    if not isinstance(row, dict):
        raise TraceError(f"line {line_number}: object required")
    return row


def _uint_array(value, length, name):
    if type(value) is not list or len(value) != length:
        raise TraceError(f"{name}: expected array of length {length}")
    for item in value:
        _integer(item, name)
    return value


def _compact_header(row):
    _keys(row, COMPACT_HEADER_KEYS)
    if (row["type"] != "header" or type(row["schema_version"]) is not int or
            row["schema_version"] != 2 or row["mode"] != "compact" or
            row["clock"] != "gpu_core_cycle" or
            row["ordering"] != "entity_terminal_observation_order" or
            row["full_event_equivalence"] is not False or
            type(row["sample_every"]) is not int or row["sample_every"] != 1 or
            row["control_stage_names"] != list(COMPACT_CONTROL_STAGES) or
            row["entity_stage_names"] != list(COMPACT_ENTITY_STAGES) or
            type(row["control_kind_count"]) is not int or row["control_kind_count"] != 31):
        raise TraceError("unsupported compact trace header")
    for key in ("max_records", "max_bytes", "max_active_entities"):
        _integer(row[key], key, positive=True)
    if row["max_bytes"] < 65536:
        raise TraceError("compact max_bytes must reserve at least 64 KiB")
    if row["max_active_entities"] > 1048576:
        raise TraceError("compact active-state limit exceeds producer hard bound")


def _compact_summary(row, expected_seq):
    _keys(row, COMPACT_SUMMARY_KEYS)
    if row["type"] != "entity_summary" or row["domain"] not in ("request", "io_token"):
        raise TraceError("unsupported compact entity summary")
    for key in ("seq", "id", "partition", "address", "observed_edges"):
        _integer(row[key], key)
    if row["seq"] != expected_seq:
        raise TraceError("nonconsecutive compact terminal observation sequence")
    n = len(COMPACT_ENTITY_STAGES)
    counts = _uint_array(row["stage_counts"], n, "stage_counts")
    if sum(counts) != row["observed_edges"] or not row["observed_edges"]:
        raise TraceError("summary stage counts do not conserve observed edges")
    for key in ("stage_cycles", "stage_observation_cycles", "stage_details"):
        values = row[key]
        if type(values) is not list or len(values) != n:
            raise TraceError(f"{key}: wrong compact stage vector")
        for count, value in zip(counts, values):
            if count == 1:
                _integer(value, key)
            elif value is not None:
                raise TraceError(f"{key}: nonsingleton stage must be null")
    terminals = ("complete",) if row["domain"] == "request" else (
        "cid_release", "resources_released_without_cid")
    if row["terminal_stage"] not in terminals:
        raise TraceError("invalid compact terminal stage")
    start = "admission" if row["domain"] == "request" else "created"
    if counts[COMPACT_ENTITY_STAGES.index(start)] != 1:
        raise TraceError("compact entity requires exactly one raw start stage")
    if any(counts[COMPACT_ENTITY_STAGES.index(stage)] != int(stage == row["terminal_stage"])
           for stage in terminals):
        raise TraceError("compact entity requires exactly one valid terminal stage")
    if type(row["links"]) is not list or len(row["links"]) > 16:
        raise TraceError("invalid compact ownership link list")
    link_counts = Counter()
    for link in row["links"]:
        _keys(link, {"stage", "related_id", "detail"})
        if link["stage"] not in ("link_parent", "link_poll_owner"):
            raise TraceError("unknown compact ownership link type")
        _integer(link["related_id"], "related_id")
        _integer(link["detail"], "detail")
        link_counts[link["stage"]] += 1
    for stage in ("link_parent", "link_poll_owner"):
        if counts[COMPACT_ENTITY_STAGES.index(stage)] < link_counts[stage]:
            raise TraceError("compact link records exceed their stage count")
    return sum(counts[COMPACT_ENTITY_STAGES.index(stage)] - link_counts[stage]
               for stage in ("link_parent", "link_poll_owner"))


def _compact_phase_report(connection, populations, coverage, links):
    intervals = []
    violations = []
    for domain in ("request", "io_token"):
        pairs = (("admission", "complete"),) if domain == "request" else TOKEN_INTERVALS
        for begin, end in pairs:
            key = (domain, begin, end)
            state = coverage[key]
            count = state["count"]
            histogram = {
                "count": count, "min": None, "max": None, "mean": None,
                "p50": None, "p95": None, "p99": None, "log2_buckets": {},
            }
            if count:
                # Decimal uint64 keys sort exactly by length then text. Values
                # and counts live on disk, not in an unbounded Python list.
                cursor = connection.execute(
                    "SELECT value, count FROM latency WHERE domain=? AND begin=? AND end=? "
                    "ORDER BY length(value), value", key)
                ranks = {name: max(1, (p * count + 99) // 100)
                         for name, p in (("p50", 50), ("p95", 95), ("p99", 99))}
                seen = total = 0
                buckets = Counter()
                for value_text, repetitions in cursor:
                    value = int(value_text)
                    if histogram["min"] is None:
                        histogram["min"] = value
                    histogram["max"] = value
                    total += value * repetitions
                    seen += repetitions
                    for name, rank in ranks.items():
                        if histogram[name] is None and seen >= rank:
                            histogram[name] = value
                    bucket = "0" if value == 0 else (
                        f"{1 << (value.bit_length() - 1)}..{(1 << value.bit_length()) - 1}")
                    buckets[bucket] += repetitions
                if seen != count:
                    raise TraceError("disk histogram population mismatch")
                histogram["mean"] = total / count
                histogram["log2_buckets"] = dict(buckets)
            if state["negative_interval"]:
                violations.append(f"{domain}:{begin}->{end}: negative intervals")
            intervals.append({
                "domain": domain, "begin": begin, "end": end, "unit": "gpu_core_cycles",
                "population": "all_recorded_completed_same_explicit_entity_ids",
                "entity_count": populations[domain], "supported": bool(count),
                **{name: state[name] for name in (
                    "missing_begin", "missing_end", "ambiguous_repeated_stage", "negative_interval")},
                "histogram": histogram,
                "boundary_note": "SSD completion plus PCIe arrival, not pure device completion"
                if "storage_ready" in (begin, end) else None,
            })
    return {
        "intervals": intervals, "intervals_are_overlapping_not_additive": True,
        "quantiles": "nearest_rank_exact_all_recorded_singleton_endpoint_samples",
        "control_intervals_supported": False,
        "control_scope": "global_kind_stage_counts_no_control_event_timing_or_order",
        "ownership_links": {
            **links, "all_coalesced_parent_membership_supported": False,
            "note": "Explicit polling-owner links are not all coalesced parent membership.",
        },
        "request_spine": {
            "request_entities": populations["request"], "complete_same_id_spines": 0,
            "complete": False, "missing_stages": list(REQUEST_STAGES[1:]),
            "population": "separate request and io_token identities; never inferred or collapsed",
        },
        "violations": violations,
    }


def _parse_compact_trace(path, require_complete=False):
    import sqlite3
    import tempfile

    path = Path(path)
    raw_hash = hashlib.sha256()
    header = footer = last_status = None
    snapshots = []
    snapshot_count = records = prefix_bytes = 0
    truncated = False
    missing_recorded_links = 0
    populations = Counter()
    record_stage_counts = {domain: [0] * len(COMPACT_ENTITY_STAGES)
                           for domain in ("request", "io_token")}
    record_observed = Counter()
    coverage = defaultdict(Counter)
    links = Counter(recorded_edges=0, tokens_with_links=0,
                    tokens_with_multiple_explicit_parent_ids=0)
    with tempfile.TemporaryDirectory(prefix="gids-compact-analysis-") as temp:
        database = sqlite3.connect(str(Path(temp) / "scratch.sqlite"))
        try:
            database.execute("PRAGMA cache_size=-2048")
            database.execute("PRAGMA temp_store=FILE")
            database.execute("CREATE TABLE ids (partition TEXT, domain TEXT, id TEXT, "
                             "PRIMARY KEY(partition, domain, id)) WITHOUT ROWID")
            database.execute("CREATE TABLE latency (domain TEXT, begin TEXT, end TEXT, "
                             "value TEXT, count INTEGER, PRIMARY KEY(domain, begin, end, value)) WITHOUT ROWID")
            with path.open("rb") as stream:
                line_number = 0
                while True:
                    raw = stream.readline(MAX_COMPACT_LINE_BYTES + 1)
                    if not raw:
                        break
                    line_number += 1
                    if len(raw) > MAX_COMPACT_LINE_BYTES:
                        raise TraceError("compact record exceeds bounded line budget")
                    raw_hash.update(raw)
                    before = prefix_bytes
                    prefix_bytes += len(raw)
                    if header is not None and prefix_bytes > header["max_bytes"]:
                        raise TraceError("compact trace exceeds declared byte cap")
                    if not raw.endswith(b"\n"):
                        truncated = True
                        break
                    row = _decode_trace_line(raw, line_number)
                    kind = row.get("type")
                    if footer is not None:
                        raise TraceError("record after compact footer")
                    if header is None:
                        _compact_header(row)
                        header = row
                        continue
                    if kind == "entity_summary":
                        missing_recorded_links += _compact_summary(row, records + 1)
                        if records >= header["max_records"]:
                            raise TraceError("compact summary count exceeds cap")
                        if prefix_bytes > header["max_bytes"]:
                            raise TraceError("compact summary exceeds declared byte cap")
                        identity = (str(row["partition"]), row["domain"], str(row["id"]))
                        try:
                            database.execute("INSERT INTO ids VALUES (?, ?, ?)", identity)
                        except sqlite3.IntegrityError as exc:
                            raise TraceError("duplicate completed compact entity identity") from exc
                        records += 1
                        domain = row["domain"]
                        populations[domain] += 1
                        record_observed[domain] += row["observed_edges"]
                        for i, value in enumerate(row["stage_counts"]):
                            record_stage_counts[domain][i] += value
                        pairs = (("admission", "complete"),) if domain == "request" else TOKEN_INTERVALS
                        for begin, end in pairs:
                            a, b = COMPACT_ENTITY_STAGES.index(begin), COMPACT_ENTITY_STAGES.index(end)
                            state = coverage[(domain, begin, end)]
                            ca, cb = row["stage_counts"][a], row["stage_counts"][b]
                            state["missing_begin"] += not ca
                            state["missing_end"] += not cb
                            if not ca or not cb:
                                continue
                            if ca != 1 or cb != 1:
                                state["ambiguous_repeated_stage"] += 1
                                continue
                            delta = row["stage_cycles"][b] - row["stage_cycles"][a]
                            if delta < 0:
                                state["negative_interval"] += 1
                                continue
                            state["count"] += 1
                            database.execute(
                                "INSERT INTO latency VALUES (?, ?, ?, ?, 1) "
                                "ON CONFLICT(domain, begin, end, value) DO UPDATE SET count=count+1",
                                (domain, begin, end, str(delta)))
                        if domain == "io_token":
                            links["recorded_edges"] += len(row["links"])
                            parents = {link["related_id"] for link in row["links"]}
                            links["tokens_with_links"] += bool(parents)
                            links["tokens_with_multiple_explicit_parent_ids"] += len(parents) > 1
                    elif kind in ("snapshot", "footer"):
                        _keys(row, COMPACT_STATUS_KEYS)
                        array_keys = {"domain_observed", "domain_started", "domain_terminal",
                                      "pending", "control_stage_counts", "control_stage_kind_counts"}
                        for key in COMPACT_STATUS_KEYS - {"type"} - array_keys:
                            _integer(row[key], key)
                        for key in ("domain_observed", "domain_started", "domain_terminal", "pending"):
                            _uint_array(row[key], 3, key)
                        _uint_array(row["control_stage_counts"], len(COMPACT_CONTROL_STAGES),
                                    "control_stage_counts")
                        matrix = row["control_stage_kind_counts"]
                        if type(matrix) is not list or len(matrix) != len(COMPACT_CONTROL_STAGES):
                            raise TraceError("invalid control stage/kind matrix")
                        for i, vector in enumerate(matrix):
                            _uint_array(vector, 31, "control_stage_kind_counts")
                            if sum(vector) != row["control_stage_counts"][i]:
                                raise TraceError("control kind counts do not conserve stage counts")
                        if row["records"] != records or row["output_bytes_before_status"] != before:
                            raise TraceError("compact status prefix record/byte count mismatch")
                        if row["dropped_links"] < missing_recorded_links:
                            raise TraceError("missing compact links lack an explicit drop count")
                        if prefix_bytes > header["max_bytes"]:
                            raise TraceError("compact status exceeds declared byte cap")
                        if row["observed"] != sum(row["domain_observed"]) + row["invalid"]:
                            raise TraceError("compact observed calls do not conserve domains")
                        control = row["control_stage_counts"]
                        if row["domain_observed"][0] != sum(control):
                            raise TraceError("control aggregate does not conserve observations")
                        if (row["domain_started"][0] != control[0] or
                                row["domain_terminal"][0] != control[-1]):
                            raise TraceError("control aggregate lifecycle count mismatch")
                        if row["domain_terminal"][0] > row["domain_started"][0]:
                            if not row["lifecycle_errors"]:
                                raise TraceError("control terminal count exceeds starts")
                        elif row["pending"][0] != row["domain_started"][0] - row["domain_terminal"][0]:
                            raise TraceError("control pending count does not conserve lifecycle")
                        if sum(row["pending"][1:]) > header["max_active_entities"]:
                            raise TraceError("compact active population exceeds declared limit")
                        if row["active_peak"] < sum(row["pending"][1:]):
                            raise TraceError("compact active peak below pending population")
                        if row["active_peak"] > header["max_active_entities"]:
                            raise TraceError("compact active peak exceeds declared limit")
                        for index, domain in enumerate(("request", "io_token"), 1):
                            if row["domain_terminal"][index] < populations[domain]:
                                raise TraceError("more completed summaries than raw terminal observations")
                            if row["domain_observed"][index] < record_observed[domain]:
                                raise TraceError("summaries contain more edges than raw domain observations")
                            if not any(row[key] for key in COMPACT_CENSOR_KEYS):
                                if row["domain_terminal"][index] != populations[domain]:
                                    raise TraceError("uncensored domain terminal population omits summaries")
                                if row["domain_started"][index] != populations[domain] + row["pending"][index]:
                                    raise TraceError("uncensored domain starts do not conserve pending population")
                        if last_status:
                            scalars = (COMPACT_STATUS_KEYS - {"type", "cycle", "pending"} - array_keys)
                            if any(row[key] < last_status[key] for key in scalars):
                                raise TraceError("compact status counters moved backwards")
                            for key in ("domain_observed", "domain_started", "domain_terminal",
                                        "control_stage_counts"):
                                if any(a < b for a, b in zip(row[key], last_status[key])):
                                    raise TraceError("compact domain/stage counters moved backwards")
                            if any(a < b for va, vb in zip(matrix, last_status["control_stage_kind_counts"])
                                   for a, b in zip(va, vb)):
                                raise TraceError("compact kind counters moved backwards")
                        last_status = row
                        if kind == "footer":
                            footer = row
                        else:
                            snapshot_count += 1
                            snapshots.append(row)
                            if len(snapshots) > 8:
                                snapshots.pop(0)
                    else:
                        raise TraceError(f"unexpected compact record kind: {kind}")
            if header is None:
                raise TraceError("missing complete compact header")
            phases = _compact_phase_report(database, populations, coverage, links)
        finally:
            database.close()
    reasons = []
    if footer is None:
        reasons.append("missing_footer_process_exit_or_unfinished")
    if truncated:
        reasons.append("truncated_last_line")
    if footer:
        for key in COMPACT_CENSOR_KEYS:
            if footer[key]:
                reasons.append(f"{key}={footer[key]}")
        if any(footer["pending"]):
            reasons.append("pending_entities")
        if not any(footer[key] for key in COMPACT_CENSOR_KEYS) and not any(footer["pending"]):
            for i, domain in enumerate(("request", "io_token"), 1):
                if footer["domain_observed"][i] != record_observed[domain]:
                    raise TraceError("uncensored drained domain observations omit summary edges")
            counts = dict(zip(COMPACT_CONTROL_STAGES, footer["control_stage_counts"]))
            base = counts["created"]
            if any(counts[stage] != base for stage in ("admitted", "first_issue", "complete", "retire")):
                raise TraceError("drained control lifecycle stage conservation failed")
            atomic = counts["atomic_acquire"]
            if any(counts[stage] != atomic for stage in (
                    "atomic_read_response", "atomic_write_issue", "atomic_release")):
                raise TraceError("drained atomic RMW stage conservation failed")
            if counts["atomic_contention_begin"] > atomic:
                raise TraceError("atomic contention events exceed acquisitions")
    if not records:
        reasons.append("no_completed_request_or_io_summaries")
    reasons.extend(phases["violations"])
    result = {
        "schema_version": 2, "path": str(path), "sha256": raw_hash.hexdigest(),
        "header": header, "footer": footer, "snapshots": snapshots,
        "snapshot_count": snapshot_count, "snapshots_retained": "last_eight_only",
        "summary_records": records,
        "summary_populations": {domain: populations[domain] for domain in ("request", "io_token")},
        "summary_stage_counts": record_stage_counts,
        "stage_counts": {f"{domain}:{stage}": value for domain, vector in record_stage_counts.items()
                         for stage, value in zip(COMPACT_ENTITY_STAGES, vector) if value},
        "recorded_pending": sum(footer["pending"]) if footer else None,
        "complete": not reasons, "incomplete_reasons": reasons, "phases": phases,
        "coverage": {
            "kind": "compact_summary_equivalence",
            "full_event_equivalence": False, "hardware_accuracy_validated": False,
            "all_request_spines_validated": False,
            "control": "global_kind_stage_counts_only",
            "request_io": "all_uncensored_completed_entity_summaries",
        },
        "censoring": {
            "missing_footer": footer is None, "truncated_last_line": truncated,
            "sampled_entities_only": False, "last_status": last_status,
            "pending_unobserved_entities": None,
            "note": "Incomplete/capped/invalid populations cannot establish compact summary equivalence.",
        },
    }
    if require_complete and not result["complete"]:
        raise TraceError("incomplete compact trace: " + ", ".join(reasons))
    return result


def parse_trace(path, require_complete=False):
    """Autodetect strict full schema 1 or disk-backed bounded compact schema 2."""
    path = Path(path)
    with path.open("rb") as stream:
        raw = stream.readline(MAX_COMPACT_LINE_BYTES + 1)
    if not raw.endswith(b"\n") or len(raw) > MAX_COMPACT_LINE_BYTES:
        raise TraceError("missing complete bounded trace header")
    header = _decode_trace_line(raw, 1)
    if header.get("schema_version") == 2:
        return _parse_compact_trace(path, require_complete)
    return _parse_full_trace(path, require_complete)


def summarize_trace(parsed):
    return {key: value for key, value in parsed.items() if key != "events"}


def _modeled_edges(parsed):
    return ({key: value for key, value in row.items() if key not in ("seq", "diagnostic")}
            for row in parsed["events"] if not row["diagnostic"])


def compare_traces(baseline_path, candidate_path, require_complete=True):
    baseline = parse_trace(baseline_path)
    candidate = parse_trace(candidate_path)
    if baseline["schema_version"] == 2 and candidate["schema_version"] == 2:
        return _compare_compact_traces(baseline, candidate, require_complete)
    if baseline["schema_version"] != candidate["schema_version"]:
        raise TraceError("mixed trace schemas require compare_full_to_compact")
    matching, mismatch, first, left_count, right_count = _compare_record_iterators(
        _modeled_edges(baseline), _modeled_edges(candidate))
    same_contract = baseline["header"] == candidate["header"]
    eligible = baseline["complete"] and candidate["complete"] and same_contract
    return {
        "schema_version": 1,
        "status": "PASS" if eligible and matching else "FAIL" if eligible else "INCOMPLETE",
        "scope": "instrumented_modeled_edges_only_not_unobserved_request_spine",
        "exact_modeled_edges_equal": matching,
        "full_equivalence_validated": eligible and matching,
        "full_event_equivalence": eligible and matching,
        "compact_summary_equivalence": False,
        "complete_required": require_complete,
        "same_trace_contract": same_contract,
        "first_mismatch_index": mismatch,
        "first_mismatch": first,
        "baseline_modeled_edges": left_count, "candidate_modeled_edges": right_count,
        "baseline": summarize_trace(baseline), "candidate": summarize_trace(candidate),
    }



COMPACT_SEMANTIC_COUNTERS = (
    "observed", "records", "domain_observed", "domain_started", "domain_terminal",
    "control_stage_counts", "control_stage_kind_counts", "pending",
)
COMPACT_EXCLUDED_STATUS = (
    "cycle", "output_bytes_before_status", "active_peak", "snapshots_suppressed",
)


def _compact_semantics(parsed):
    if parsed["footer"] is None:
        return None
    return {key: parsed["footer"][key] for key in COMPACT_SEMANTIC_COUNTERS}


def _stream_compact_summaries(parsed):
    """Second pass compares actual records, not a digest-only approximation."""
    digest = hashlib.sha256()
    with Path(parsed["path"]).open("rb") as stream:
        number = 0
        while True:
            raw = stream.readline(MAX_COMPACT_LINE_BYTES + 1)
            if not raw:
                break
            number += 1
            if len(raw) > MAX_COMPACT_LINE_BYTES:
                raise TraceError("compact record exceeds bounded line budget")
            digest.update(raw)
            if not raw.endswith(b"\n"):
                break
            row = _decode_trace_line(raw, number)
            if row.get("type") == "entity_summary":
                yield row
    if digest.hexdigest() != parsed["sha256"]:
        raise TraceError("trace changed between validation and exact comparison")


def _compare_record_iterators(left, right):
    from itertools import zip_longest
    sentinel = object()
    mismatch = None
    first = None
    left_count = right_count = 0
    for index, (a, b) in enumerate(zip_longest(left, right, fillvalue=sentinel)):
        left_count += a is not sentinel
        right_count += b is not sentinel
        if mismatch is None and a != b:
            mismatch = index
            first = {"baseline": None if a is sentinel else a,
                     "candidate": None if b is sentinel else b}
    return mismatch is None, mismatch, first, left_count, right_count


def _compare_compact_traces(baseline, candidate, require_complete=True):
    matching, mismatch, first, left_count, right_count = _compare_record_iterators(
        _stream_compact_summaries(baseline), _stream_compact_summaries(candidate))
    same_contract = baseline["header"] == candidate["header"]
    counters_equal = _compact_semantics(baseline) == _compact_semantics(candidate)
    eligible = baseline["complete"] and candidate["complete"] and same_contract
    validated = eligible and matching and counters_equal
    return {
        "schema_version": 2,
        "status": "PASS" if validated else "FAIL" if eligible else "INCOMPLETE",
        "scope": "compact_summary_equivalence_not_individual_control_edges",
        "compact_summary_equivalence": validated,
        "complete_compact_summary_equivalence": validated,
        "full_event_equivalence": False, "full_equivalence_validated": False,
        "exact_modeled_edges_equal": False,
        "exact_completed_summaries_equal": matching,
        "control_and_population_counters_equal": counters_equal,
        "complete_required": require_complete, "same_trace_contract": same_contract,
        "first_mismatch_index": mismatch, "first_mismatch": first,
        "baseline_summary_records": left_count, "candidate_summary_records": right_count,
        "ignored_host_status_fields": list(COMPACT_EXCLUDED_STATUS),
        "snapshot_records_compared": False,
        "baseline": summarize_trace(baseline), "candidate": summarize_trace(candidate),
    }


def _project_full_summaries(parsed, aggregate):
    """Projection audit only: full parsing remains the small-audit legacy path."""
    active = {}
    sequence = 0
    aggregate.update(
        observed=0, records=0, domain_observed=[0, 0, 0],
        domain_started=[0, 0, 0], domain_terminal=[0, 0, 0],
        control_stage_counts=[0] * len(COMPACT_CONTROL_STAGES),
        control_stage_kind_counts=[[0] * 31 for _ in COMPACT_CONTROL_STAGES],
        pending=[0, 0, 0])
    for event in parsed["events"]:
        domain, stage = event["domain"], event["stage"]
        if event["diagnostic"]:
            raise TraceError("full-to-compact projection does not omit unsupported diagnostics")
        if domain not in COMPACT_DOMAINS:
            raise TraceError("full-to-compact projection contains an unsupported domain")
        index = COMPACT_DOMAINS.index(domain)
        aggregate["observed"] += 1
        aggregate["domain_observed"][index] += 1
        if index == 0:
            if stage not in COMPACT_CONTROL_STAGES or event["detail"] >= 31:
                raise TraceError("full control event has unsupported compact stage/kind")
            position = COMPACT_CONTROL_STAGES.index(stage)
            aggregate["control_stage_counts"][position] += 1
            aggregate["control_stage_kind_counts"][position][event["detail"]] += 1
            if stage == "created":
                aggregate["domain_started"][0] += 1
                aggregate["pending"][0] += 1
            if event["terminal"]:
                if stage != "retire" or not aggregate["pending"][0]:
                    raise TraceError("full control lifecycle cannot be projected")
                aggregate["domain_terminal"][0] += 1
                aggregate["pending"][0] -= 1
            continue
        if stage not in COMPACT_ENTITY_STAGES:
            raise TraceError("full entity event has unsupported compact stage")
        position = COMPACT_ENTITY_STAGES.index(stage)
        if stage == ("admission" if domain == "request" else "created"):
            aggregate["domain_started"][index] += 1
        key = (event["partition"], domain, event["id"])
        if key not in active:
            count = len(COMPACT_ENTITY_STAGES)
            active[key] = dict(
                type="entity_summary", seq=0, domain=domain, id=event["id"],
                partition=event["partition"], address=event["address"], terminal_stage="",
                observed_edges=0, stage_counts=[0] * count, stage_cycles=[None] * count,
                stage_observation_cycles=[None] * count, stage_details=[None] * count, links=[])
            aggregate["pending"][index] += 1
        state = active[key]
        if state["address"] != event["address"]:
            raise TraceError("entity address changed within full-to-compact projection")
        state["observed_edges"] += 1
        state["stage_counts"][position] += 1
        for output, original in (("stage_cycles", "cycle"),
                                 ("stage_observation_cycles", "observation_cycle"),
                                 ("stage_details", "detail")):
            state[output][position] = event[original] if state["stage_counts"][position] == 1 else None
        if stage in ("link_parent", "link_poll_owner"):
            state["links"].append({name: event[name] for name in ("stage", "related_id", "detail")})
            if len(state["links"]) > 16:
                raise TraceError("full entity links exceed compact uncensored contract")
        if event["terminal"]:
            sequence += 1
            state["seq"] = sequence
            state["terminal_stage"] = stage
            _compact_summary(state, sequence)
            aggregate["records"] += 1
            aggregate["domain_terminal"][index] += 1
            aggregate["pending"][index] -= 1
            del active[key]
            yield state


def compare_full_to_compact(full_path, compact_path):
    """Exact retained-semantics audit; never claims full-event equivalence."""
    full = parse_trace(full_path)
    compact = parse_trace(compact_path)
    if full["schema_version"] != 1 or compact["schema_version"] != 2:
        raise TraceError("projection requires full schema 1 followed by compact schema 2")
    aggregate = {}
    matching, mismatch, first, left_count, right_count = _compare_record_iterators(
        _project_full_summaries(full, aggregate), _stream_compact_summaries(compact))
    counters_equal = aggregate == _compact_semantics(compact)
    eligible = full["complete"] and compact["complete"]
    validated = eligible and matching and counters_equal
    return {
        "schema_version": 2,
        "status": "PASS" if validated else "FAIL" if eligible else "INCOMPLETE",
        "scope": "exact_full_to_compact_retained_semantics_projection_only",
        "compact_projection_equivalence_validated": validated,
        "compact_summary_equivalence": validated,
        "full_equivalence_validated": False, "full_event_equivalence": False,
        "exact_completed_summaries_equal": matching,
        "control_and_population_counters_equal": counters_equal,
        "first_mismatch_index": mismatch, "first_mismatch": first,
        "full_projected_summary_records": left_count, "compact_summary_records": right_count,
        "projected_counters": aggregate, "compact_counters": _compact_semantics(compact),
        "ignored_host_status_fields": list(COMPACT_EXCLUDED_STATUS),
        "snapshot_records_compared": False,
        "full": summarize_trace(full), "compact": summarize_trace(compact),
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    analyze = sub.add_parser("analyze")
    analyze.add_argument("trace", type=Path)
    analyze.add_argument("--require-complete", action="store_true")
    compare = sub.add_parser("compare")
    compare.add_argument("baseline", type=Path)
    compare.add_argument("candidate", type=Path)
    project = sub.add_parser("project", help="audit full-to-compact retained semantics")
    project.add_argument("full", type=Path)
    project.add_argument("compact", type=Path)
    for cmd in (analyze, compare, project):
        cmd.add_argument("--out", type=Path)
    args = parser.parse_args(argv)
    try:
        if args.command == "analyze":
            report = summarize_trace(parse_trace(args.trace, args.require_complete))
            status = 0 if report["complete"] else 2
        elif args.command == "compare":
            report = compare_traces(args.baseline, args.candidate)
            status = {"PASS": 0, "FAIL": 1, "INCOMPLETE": 2}[report["status"]]
        else:
            report = compare_full_to_compact(args.full, args.compact)
            status = {"PASS": 0, "FAIL": 1, "INCOMPLETE": 2}[report["status"]]
        encoded = json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n"
        if args.out:
            with args.out.open("x") as stream:
                stream.write(encoded)
        else:
            print(encoded, end="")
        return status
    except (OSError, TraceError) as exc:
        parser.exit(1, f"invalid trace: {exc}\n")


if __name__ == "__main__":
    raise SystemExit(main())
