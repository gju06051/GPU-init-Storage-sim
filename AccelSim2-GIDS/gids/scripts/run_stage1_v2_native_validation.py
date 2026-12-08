#!/usr/bin/env python3
"""Fail-closed, bounded-work native replay regressions (not calibration).

This validator requires counters emitted by the real native L2/interconnect
implementation. A direct-to-DRAM replay, a missing new binary, a partial run,
or fabricated zero defaults cannot pass. Unit tests exercise this result gate;
only a completed simulator execution constitutes integrated evidence.

``--profile`` selects a native_l2_icnt feature profile from ``PROFILE_FLAGS``:
``native_l2_v2`` (default) is the default-behaviour gate whose four fixture
cycle counts must stay bit-identical; ``bam_gpu_side`` turns every M2 knob on
and is checked against the knobs' own evidence lines (``KNOB_ECHOES``);
``bam_artifact_calibrated`` adds the two M4 anchor knobs at their
artifact-log-fitted values (the M3
``GIDS_SM_MAX_OUTSTANDING``, ``GIDS_STORAGE_CALL_MODEL``,
``GIDS_BAM_EXTRA_REGS_PER_THREAD``, ``GIDS_BAM_EXTRA_SHMEM_PER_CTA`` and
``GIDS_CONTROL_ISSUE_ACCOUNTING`` echoes are registered there too but no
shipped profile names them). All other gates
are profile-independent fixture-shape and conservation checks.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import csv
from dataclasses import asdict, dataclass
import os
from pathlib import Path
import re
import subprocess
import sys
import time

import run_stage1_ssd_scaling_matrix as scaling


SCRIPT = Path(__file__).resolve()
GIDS = SCRIPT.parent.parent
FRAMEWORK = GIDS.parent
REPO = FRAMEWORK.parent
RUNNER = SCRIPT.parent / "run_fixed_backend_matrix.py"
MICRO_MANIFEST = FRAMEWORK / "gpu_benchmark/benchmarks/prepare/gids_micro_manifest.tsv"
CONFIG = GIDS / "configs/accelsim/canonical/h100_sxm_hbm3sid_1stack_16ch.gpgpusim.config"
RUNTIME = FRAMEWORK / "gpu-simulator/build/release/gpgpu-sim/libcudart.so"
BENCHMARK = FRAMEWORK / "gpu_benchmark/benchmarks/prepare/bin/gids_dirty_write_proxy"
EVIDENCE = "NATIVE_L2_ICNT_MECHANISM_REGRESSION_NOT_HARDWARE_CALIBRATION"
NATIVE_FIELDS = ("issued", "completed", "pending", "l2_hits", "l2_misses",
                 "admission_rejections", "return_callback_count", "parent_local_returns",
                 "sector_transport_bytes")
NATIVE_RE = re.compile(r"^gids_native_replay\[(\d+)\]_([a-z0-9_]+)\s*=\s*(\S+)\s*$", re.M)
TRAFFIC_RE = re.compile(r"^gids_native_(?:sidecar|backend)\[(\d+)\]_([a-z0-9_]+)\s*=\s*(\S+)\s*$", re.M)
ORIGINS = ("gpu_control", "gpu_replay", "ssd_dma", "device_control")
LEDGER_FIELDS = ("issued", "completed", "read_bytes", "write_bytes", "completed_bytes")
PROFILE_FLAGS = {
    "sidecar_baseline": {"GIDS_CACHE_REPLAY_HIERARCHY": "sidecar",
                         "GIDS_CONTROL_SHARED_ADDRESSES": "0",
                         "GIDS_METADATA_ATOMIC_SERIALIZATION": "0",
                         "GIDS_DMA_VISIBILITY": "legacy_post_cq"},
    "origin_visibility_v2": {"GIDS_CACHE_REPLAY_HIERARCHY": "sidecar",
                             "GIDS_CONTROL_SHARED_ADDRESSES": "1",
                             "GIDS_METADATA_ATOMIC_SERIALIZATION": "1",
                             "GIDS_DMA_VISIBILITY": "data_before_cq"},
    "native_l2_v2": {"GIDS_CACHE_REPLAY_HIERARCHY": "native_l2_icnt",
                     "GIDS_CONTROL_SHARED_ADDRESSES": "1",
                     "GIDS_METADATA_ATOMIC_SERIALIZATION": "1",
                     "GIDS_DMA_VISIBILITY": "data_before_cq"},
    # native_l2_v2 plus every M2 contention-fidelity knob at its BaM-faithful
    # value (docs/archive/development/bam_compat_plan.md, M2). Each knob's C++ default is the
    # historical behaviour, so the three profiles above stay bit-identical.
    # GIDS_BAM_CTRL_ROUND_ROBIN=1 needs the replicated data mapping (the C++
    # default); the launcher's --gids-env overrides any single knob.
    "bam_gpu_side": {"GIDS_CACHE_REPLAY_HIERARCHY": "native_l2_icnt",
                     "GIDS_CONTROL_SHARED_ADDRESSES": "1",
                     "GIDS_METADATA_ATOMIC_SERIALIZATION": "1",
                     "GIDS_DMA_VISIBILITY": "data_before_cq",
                     "GIDS_STORAGE_QUEUE_MAPPING": "bam_smid",
                     "GIDS_BAM_NANOSLEEP_UNIT": "ns",
                     "GIDS_BUSY_POLL_MODEL": "repeat",
                     "GIDS_BAM_LOCK_RETRY_READS": "1",
                     "GIDS_BAM_PUBLISH_EVENTS": "1",
                     "GIDS_BAM_STAT_ATOMICS": "1",
                     "GIDS_BAM_CTRL_ROUND_ROBIN": "1",
                     "GIDS_BAM_PROBE_GROUPING": "warp_page",
                     "GIDS_BAM_PAGE_PIN": "1"},
}
# bam_gpu_side plus the M4 anchor knobs at the values fitted against the BaM
# ASPLOS'23 artifact-evaluation logs (gids/docs/bam_artifact_calibration.md;
# docs/data/bam_artifact_calibration_20260918.json `fit.hardware_scale_knobs`,
# superseding the 2026-09-17 fit): control words travel through the requesting
# cluster's L2 slice, the RMW gate covers one 32-byte sector, a gated RMW is
# one L2-slice transaction (`GIDS_METADATA_ATOMIC_SINGLE_PHASE=1`) and the
# gate hands a contended sector to the oldest waiter in arrival order every
# `GIDS_METADATA_ATOMIC_UNIT_CYCLES` cycle(s) (`fifo`), so BaM's GPU-wide
# statistics sector drains at one RMW per cycle -- the throughput the artifact's
# cache-hot row implies. Fitted at the artifact's own 108-SM geometry (one
# resident wave, both launches warm); no SM-count rescaling applies any more,
# and a reduced-SM reproduction is simply not statistics-RMW-bound
# (gids/docs/bam_artifact_suite.md). Evidence class
# BAM_ARTIFACT_INTEGRATED_CALIBRATION_INPUT_NOT_HELD_OUT_ACCURACY: fitted on
# the artifact machine's logged runs, not validated against hardware.
CALIBRATED_ANCHOR_KNOBS = {"GIDS_CONTROL_HIERARCHY": "native_l2_icnt",
                           "GIDS_METADATA_ATOMIC_GATE_BYTES": "32",
                           "GIDS_METADATA_ATOMIC_UNIT_CYCLES": "1",
                           "GIDS_METADATA_ATOMIC_UNIT_HANDOFF": "fifo",
                           "GIDS_METADATA_ATOMIC_SINGLE_PHASE": "1"}
PROFILE_FLAGS["bam_artifact_calibrated"] = {**PROFILE_FLAGS["bam_gpu_side"], **CALIBRATED_ANCHOR_KNOBS}
# Profiles this validator can gate: the native replay counters it requires
# only exist under the native_l2_icnt hierarchy.
NATIVE_PROFILES = tuple(sorted(name for name, flags in PROFILE_FLAGS.items()
                               if flags["GIDS_CACHE_REPLAY_HIERARCHY"] == "native_l2_icnt"))
# The M2 knobs echo their resolved value on the `GIDS ... partition N:` lines
# gids_backend_t::print writes at every kernel end (the runner does not enable
# the gpgpu_runtime_stat block that carries the gids_backend[N]_* keys), so a
# profile that sets them is checked against each partition's last snapshot of
# the named line: environment name -> (line title, echo field, drain field).
# The drain field, when present, must read zero in that final snapshot.
KNOB_ECHOES = {
    "GIDS_STORAGE_QUEUE_MAPPING": ("GIDS storage queue mapping", "mode", None),
    "GIDS_BAM_NANOSLEEP_UNIT": ("GIDS BaM poll model", "nanosleep_unit", None),
    "GIDS_BUSY_POLL_MODEL": ("GIDS BaM poll model", "busy_poll_model", "busy_poll_pending"),
    "GIDS_BAM_LOCK_RETRY_READS": ("GIDS BaM poll model", "lock_retry_reads_enabled", None),
    "GIDS_BAM_PUBLISH_EVENTS": ("GIDS BaM publish", "publish_events_enabled", "publish_pending"),
    "GIDS_BAM_STAT_ATOMICS": ("GIDS BaM stat atomics", "stat_atomics_enabled", None),
    # M4 anchor knobs (BaM artifact calibration): echoed on their own line.
    "GIDS_METADATA_ATOMIC_UNIT_CYCLES": ("GIDS anchor knobs", "metadata_atomic_unit_cycles", None),
    "GIDS_METADATA_ATOMIC_GATE_BYTES": ("GIDS anchor knobs", "metadata_atomic_gate_bytes", None),
    "GIDS_METADATA_ATOMIC_UNIT_HANDOFF": ("GIDS anchor knobs", "metadata_atomic_unit_handoff", None),
    "GIDS_METADATA_ATOMIC_SINGLE_PHASE": ("GIDS anchor knobs", "metadata_atomic_single_phase", None),
    "GIDS_CONTROL_HIERARCHY": ("GIDS anchor knobs", "control_hierarchy", None),
    "GIDS_BAM_CTRL_ROUND_ROBIN": ("GIDS BaM stat atomics", "ctrl_round_robin_enabled", None),
    "GIDS_BAM_PROBE_GROUPING": ("GIDS BaM probe grouping", "probe_grouping", "probe_groups_open"),
    "GIDS_BAM_PAGE_PIN": ("GIDS BaM probe grouping", "page_pin_enabled", "page_pins_live"),
    # M3-1: the per-SM pre-L2 request table.  The counters are per shader
    # core (shader_core_stats), reduced device-wide and echoed on every
    # partition's line; a live entry at the final snapshot is a leak.  No
    # shipped profile names it (its default 0 is the historical unbounded
    # table), so only an explicit profile or --gids-env engages the gate.
    "GIDS_SM_MAX_OUTSTANDING": ("GIDS SM request table", "sm_max_outstanding", "sm_outstanding_current"),
    # M3-2: the blocking storage-call model.  Per shader core like M3-1; a
    # warp still blocked at the final snapshot is a leak.  No shipped profile
    # names it (its default `future` is the historical behaviour).
    "GIDS_STORAGE_CALL_MODEL": ("GIDS storage call model", "storage_call_model", "storage_blocked_warps_current"),
    # M3-3: BaM's device-software register / shared-memory footprint added
    # to every kernel's occupancy arithmetic.  The record lives in gpgpu_sim
    # (one line per launch in the kernel-launch statistics block), echoed
    # device-wide on every partition; nothing drains.  No shipped profile
    # names them (their default 0 is the ptxas count alone).
    "GIDS_BAM_EXTRA_REGS_PER_THREAD": ("GIDS BaM kernel resources", "extra_regs_per_thread", None),
    "GIDS_BAM_EXTRA_SHMEM_PER_CTA": ("GIDS BaM kernel resources", "extra_shmem_per_cta", None),
    # M3-4: control micro-ops consuming real scheduler issue slots.  The
    # debt queues are per shader core, reduced device-wide and echoed on
    # every partition's line; debt a core cannot lose to any warp expires at
    # its last warp's exit, so a slot still owed at the final snapshot is a
    # leak.  No shipped profile names it (its default `none` is the
    # historical behaviour).
    "GIDS_CONTROL_ISSUE_ACCOUNTING": ("GIDS control issue accounting", "control_issue_accounting",
                                      "control_issue_debt_outstanding"),
    # M4-1: the storage service in front of the per-device SSD array.  The
    # counters are per partition (its share of the service traffic); a request
    # still parked -- accepted by the service, completion not popped -- at the
    # final snapshot is a leak.  No shipped profile names it (its default
    # `legacy` is the historical inline path); `--extra-env
    # GIDS_STORAGE_SERVICE=envelope` engages the gate for the refactor's
    # bit-identity check.
    "GIDS_STORAGE_SERVICE": ("GIDS storage service", "storage_service", "storage_service_parked"),
}
KNOB_LINE_RE = re.compile(r"^(GIDS (?:storage queue mapping|SM request table|storage call model|"
                          r"control issue accounting|storage service|anchor knobs|"
                          r"BaM (?:poll model|publish|stat atomics|probe grouping|kernel resources)))"
                          r" partition (\d+): (.*?)\s*$", re.M)
PARENT_FIELDS = ("gids_total_transactions_created", "gids_total_transactions_completed",
                 "gids_total_shader_completion_tokens", "gids_total_original_mem_fetch_completions")
ZERO_FIELDS = tuple(dict.fromkeys((*scaling.ZERO_DRAIN_FIELDS,
    "gids_total_dram_cache_pending", "gids_total_transactions_legacy_l2_bridge",
    "gids_total_normal_l2_mshr_held_cycles_by_gids", "gids_total_cross_page_requests")))


@dataclass(frozen=True)
class Case:
    name: str
    benchmark: str
    requests: int
    storage_reads: int
    software_hits: int
    capacity_bytes: int
    min_l2_hits: int = 0
    min_evictions: int = 0
    min_l2_invalidated_hits: int = 0
    native_nonstorage_traffic: bool = False


CASES = (
    Case("same_page_native_hit", "gids_same_page_reuse_tiny", 2, 1, 1, 4096,
         min_l2_hits=1),
    Case("one_slot_reuse", "gids_slot_reuse_eviction_tiny", 4, 4, 0, 4096,
         min_evictions=3, min_l2_invalidated_hits=3),
    Case("cold_post_fill", "gids_window_read_tiny", 8, 8, 0, 32768),
    Case("mixed_native_storage", "gids_mixed_native_storage_warp_tiny", 2, 2, 0, 8192,
         native_nonstorage_traffic=True),
)


def integer(value: object, field: str) -> int:
    """Counters must be present, finite, integral and nonnegative."""
    return scaling.strict_nonnegative_integer(value, field)


def native_partition_stats(text: str) -> dict[int, dict[str, int | str]]:
    """Read the one final native capability/counter snapshot, never defaults."""
    partitions: dict[int, dict[str, int | str]] = {}
    for match in NATIVE_RE.finditer(text):
        partition, field, value = match.groups()
        bucket = partitions.setdefault(int(partition), {})
        if field in bucket:
            raise ValueError(f"duplicate_native_counter:{partition}:{field}")
        if field in ("hierarchy_level", "child_path"):
            bucket[field] = value
        else:
            bucket[field] = integer(value, f"native_replay[{partition}].{field}")
    if not partitions:
        raise ValueError("native_replay_capability_missing")
    for partition, bucket in partitions.items():
        if bucket.get("hierarchy_level") != "native_l2_icnt":
            raise ValueError(f"native_replay_hierarchy_mismatch:{partition}")
        for field in NATIVE_FIELDS:
            if field not in bucket:
                raise ValueError(f"missing_native_counter:{partition}:{field}")
    return partitions


def native_replay_errors(summary: dict[str, str], stdout_text: str,
                         expected_parents: int, min_l2_hits: int = 0) -> list[str]:
    """Shared gate for real native replay rows, including v2 three-way rows.

    Child sectors are not parent GPU operations. Every accepted child must
    return exactly once while only each original parent completes its shader
    token. HBM read counts are intentionally not used to infer cache hits.
    """
    errors: list[str] = []
    if not isinstance(expected_parents, int) or expected_parents <= 0:
        return ["invalid_expected_parents"]
    try:
        native = native_partition_stats(stdout_text)
        totals = {field: sum(int(part[field]) for part in native.values())
                  for field in NATIVE_FIELDS}
        if totals["issued"] < expected_parents:
            errors.append("native_replay_children_below_parent_count")
        if totals["parent_local_returns"] != expected_parents:
            errors.append("native_parent_local_return_count_mismatch")
        if totals["sector_transport_bytes"] != totals["issued"] * 32:
            errors.append("native_sector_transport_byte_mismatch")
        for partition, part in native.items():
            if part["issued"] != part["completed"] or part["completed"] != part["return_callback_count"]:
                errors.append(f"native_replay_completion_conservation:{partition}")
            # GIDS_NATIVE_CHILD_PATH=sm_ldst: replays the SM's L1D answered
            # never probe the L2.
            if (int(part["l2_hits"]) + int(part["l2_misses"]) +
                    int(part.get("l1d_served", 0)) != part["issued"]):
                errors.append(f"native_replay_l2_probe_conservation:{partition}")
            if part["pending"]:
                errors.append(f"native_replay_not_drained:{partition}")
        if totals["l2_hits"] < min_l2_hits:
            errors.append("required_native_l2_hit_not_observed")
        for field in PARENT_FIELDS:
            if integer(summary.get(field), field) != expected_parents:
                errors.append("parent_completion_count:" + field)
        for field in ZERO_FIELDS:
            if integer(summary.get(field), field):
                errors.append("not_drained_or_legacy:" + field)
        for prefix in ("cache_slot_replay", "shader_replay_tokens"):
            start = "gids_total_" + prefix + ("_requests" if prefix == "cache_slot_replay" else "_created")
            end = "gids_total_" + prefix + ("_completions" if prefix == "cache_slot_replay" else "_completed")
            if integer(summary.get(start), start) != integer(summary.get(end), end):
                errors.append("replay_event_not_drained:" + prefix)
        acquired = integer(summary.get("gids_total_cache_slot_ref_acquires"), "cache_slot_ref_acquires")
        released = integer(summary.get("gids_total_cache_slot_ref_releases"), "cache_slot_ref_releases")
        if acquired < expected_parents or acquired != released:
            errors.append("cache_slot_lifetime_conservation")
    except (ValueError, TypeError, KeyError) as exc:
        errors.append(str(exc))
    return errors


def feature_partition_stats(text: str) -> dict[int, dict[str, str]]:
    selected = {"traffic_accounting_version", "cache_replay_hierarchy", "control_shared_addresses",
                "metadata_atomic_serialization", "dma_visibility", "metadata_atomic_acquires",
                "metadata_atomic_releases", "metadata_atomic_contentions", "metadata_atomic_pending",
                "dma_visibility_started", "dma_visibility_completed", "dma_visibility_published",
                "dma_visibility_pending"}
    selected.update("traffic_" + origin + "_" + field for origin in ORIGINS for field in LEDGER_FIELDS)
    partitions: dict[int, dict[str, str]] = {}
    for match in TRAFFIC_RE.finditer(text):
        partition, field, value = match.groups()
        if field not in selected:
            continue
        bucket = partitions.setdefault(int(partition), {})
        if field in bucket:
            raise ValueError(f"duplicate_feature_counter:{partition}:{field}")
        bucket[field] = value
    if not partitions:
        raise ValueError("v2_traffic_capability_missing")
    for partition, bucket in partitions.items():
        missing = selected - bucket.keys()
        if missing:
            raise ValueError(f"missing_feature_counter:{partition}:{sorted(missing)[0]}")
    return partitions


def knob_partition_stats(text: str) -> dict[str, dict[int, dict[str, str]]]:
    """Last per-partition snapshot of every M2 knob evidence line, by line title."""
    lines: dict[str, dict[int, dict[str, str]]] = {}
    for match in KNOB_LINE_RE.finditer(text):
        title, partition, body = match.groups()
        fields: dict[str, str] = {}
        for token in body.split():
            key, separator, value = token.partition("=")
            if not separator or not key or key in fields:
                raise ValueError(f"malformed_knob_evidence:{partition}:{token}")
            fields[key] = value
        lines.setdefault(title, {})[int(partition)] = fields
    return lines


def knob_echo_errors(stdout_text: str, knobs: dict[str, str], partitions: set[int]) -> list[str]:
    """Every partition's final knob snapshot must echo the profile and be drained.

    A knob the runtime never printed, printed for fewer partitions than the v2
    ledger, or resolved to another value fails closed; a nonzero drain field in
    the final snapshot (pollers, publishes, probe groups or page pins still
    live) fails the run even though the summary counters are conserved.
    """
    errors: list[str] = []
    lines = knob_partition_stats(stdout_text)
    for name, expected in sorted(knobs.items()):
        title, field, drain = KNOB_ECHOES[name]
        snapshots = lines.get(title, {})
        for partition in sorted(partitions):
            fields = snapshots.get(partition)
            if fields is None:
                errors.append(f"missing_knob_evidence:{partition}:{field}")
                continue
            if fields.get(field) is None:
                errors.append(f"missing_knob_field:{partition}:{field}")
            elif fields[field] != expected:
                errors.append(f"runtime_feature_mismatch:{partition}:{field}")
            if drain is not None and integer(fields.get(drain), f"{partition}:{drain}"):
                errors.append(f"knob_not_drained:{partition}:{drain}")
    return errors


def feature_profile_errors(summary: dict[str, str], stdout_text: str, feature_profile: str,
                           expected_requests: int, mode: str,
                           expected_primary_reads: int | None = None) -> list[str]:
    """Validate feature activation and physical/logical conservation on real logs.

    Shared by the v2 calibration runner. This is not an ordering epoch model:
    the v2 profile deliberately disables the older second-read approximation.
    Full request count, drain and per-device byte gates remain the caller's job.
    """
    if feature_profile not in PROFILE_FLAGS:
        return ["unknown_feature_profile"]
    if mode not in scaling.VALID_MODES:
        return ["unknown_three_way_mode"]
    errors: list[str] = []
    try:
        partitions = feature_partition_stats(stdout_text)
        flags = PROFILE_FLAGS[feature_profile]
        for partition, bucket in partitions.items():
            if integer(bucket["traffic_accounting_version"], "traffic_accounting_version") != 2:
                errors.append(f"traffic_accounting_version_mismatch:{partition}")
            for environment_name, expected in flags.items():
                if environment_name in KNOB_ECHOES:
                    continue  # echoed on the knob evidence lines, checked below
                field = environment_name.removeprefix("GIDS_").lower()
                if bucket[field] != expected:
                    errors.append(f"runtime_feature_mismatch:{partition}:{field}")
            for origin in ORIGINS:
                values = {field: integer(bucket["traffic_" + origin + "_" + field],
                                         f"{partition}:{origin}:{field}") for field in LEDGER_FIELDS}
                if values["issued"] != values["completed"]:
                    errors.append(f"origin_completion_conservation:{partition}:{origin}")
                if values["read_bytes"] + values["write_bytes"] != values["completed_bytes"]:
                    errors.append(f"origin_byte_conservation:{partition}:{origin}")
                if bool(values["issued"]) != bool(values["completed_bytes"]):
                    errors.append(f"origin_empty_event_or_unowned_bytes:{partition}:{origin}")
            acquired = integer(bucket["metadata_atomic_acquires"], "metadata_atomic_acquires")
            released = integer(bucket["metadata_atomic_releases"], "metadata_atomic_releases")
            pending = integer(bucket["metadata_atomic_pending"], "metadata_atomic_pending")
            if acquired != released or pending:
                errors.append(f"metadata_atomic_not_drained:{partition}")
            visibility = {field: integer(bucket["dma_visibility_" + field], "dma_visibility_" + field)
                          for field in ("started", "completed", "published", "pending")}
            if visibility["pending"] or not (visibility["started"] == visibility["completed"] == visibility["published"]):
                errors.append(f"dma_visibility_not_published_after_arrival:{partition}")
        knobs = {name: value for name, value in flags.items() if name in KNOB_ECHOES}
        if knobs:
            errors.extend(knob_echo_errors(stdout_text, knobs, set(partitions)))
        totals = {field: sum(integer(bucket[field], field) for bucket in partitions.values())
                  for field in ("metadata_atomic_acquires", "dma_visibility_started",
                                *("traffic_" + origin + "_" + field for origin in ORIGINS for field in LEDGER_FIELDS))}
        if flags["GIDS_METADATA_ATOMIC_SERIALIZATION"] == "1" and not totals["metadata_atomic_acquires"]:
            errors.append("metadata_atomic_path_not_exercised")
        if flags["GIDS_METADATA_ATOMIC_SERIALIZATION"] == "0" and totals["metadata_atomic_acquires"]:
            errors.append("disabled_metadata_atomic_path_was_exercised")
        if flags["GIDS_DMA_VISIBILITY"] == "legacy_post_cq" and totals["dma_visibility_started"]:
            errors.append("disabled_early_dma_visibility_path_was_exercised")
        second_reads = integer(summary.get("gids_total_bam_second_reads"), "gids_total_bam_second_reads")
        if second_reads:
            errors.append("unexpected_ordering_read_in_second_read_disabled_profile")
        primary_reads = (0 if mode == "cache_api_only" else expected_requests) if expected_primary_reads is None else expected_primary_reads
        physical_reads = integer(summary.get("gids_total_storage_read_requests"), "gids_total_storage_read_requests")
        if physical_reads != primary_reads + second_reads:
            errors.append("physical_vs_primary_and_ordering_read_conservation")
        if mode == "cache_api_only":
            if totals["traffic_ssd_dma_issued"] or totals["dma_visibility_started"]:
                errors.append("cache_only_touched_dma_visibility")
        elif mode == "full_cold_storage" and flags["GIDS_DMA_VISIBILITY"] == "data_before_cq":
            if totals["dma_visibility_started"] != primary_reads:
                errors.append("cold_dma_visibility_did_not_cover_all_primary_reads")
        if mode != "direct_raw" and flags["GIDS_CACHE_REPLAY_HIERARCHY"] == "native_l2_icnt":
            errors.extend(native_replay_errors(summary, stdout_text, expected_requests))
            native = native_partition_stats(stdout_text)
            children = sum(int(bucket["issued"]) for bucket in native.values())
            if totals["traffic_gpu_replay_issued"] != children:
                errors.append("native_replay_origin_issued_mismatch")
            if totals["traffic_gpu_replay_read_bytes"] != children * 32 or totals["traffic_gpu_replay_write_bytes"]:
                errors.append("native_readonly_sector_byte_conservation")
    except (ValueError, TypeError, KeyError) as exc:
        errors.append(str(exc))
    return sorted(set(errors))


def read_row(path: Path) -> dict[str, str]:
    with path.open(newline="", encoding="utf-8") as source:
        reader = csv.DictReader(source)
        if not reader.fieldnames or len(reader.fieldnames) != len(set(reader.fieldnames)):
            raise ValueError("missing_or_duplicate_summary_fields")
        rows = list(reader)
    if len(rows) != 1:
        raise ValueError("expected_exactly_one_summary_row")
    return rows[0]


def validate(case: Case, summary: dict[str, str], text: str,
             feature_profile: str = "native_l2_v2",
             extra_knobs: dict[str, str] | None = None) -> dict:
    """Fixture-shape, drain and conservation gates for one native profile run.

    Every gate but the runtime feature echo is profile-independent: a profile
    that adds knobs changes cycles, not the fixture's requests, storage reads,
    fill bytes or conservation identities.  ``extra_knobs`` (the ``--extra-env``
    settings registered in ``KNOB_ECHOES``) are checked like profile knobs.
    """
    if feature_profile not in NATIVE_PROFILES:
        return {"case": case.name, "status": "FAIL", "evidence_class": EVIDENCE,
                "hardware_calibration": False, "full_size_acceptance": False,
                "expected": asdict(case), "feature_profile": feature_profile,
                "errors": ["unknown_native_feature_profile"],
                "simulated_cycles": summary.get("tot_sim_cycles"), "stdout": summary.get("stdout")}
    errors = native_replay_errors(summary, text, case.requests, case.min_l2_hits)
    try:
        if summary.get("status") != "OK":
            errors.append("incomplete_summary_status:" + str(summary.get("status")))
        for field in ("exit_code", "timed_out", "max_cycle_hit",
                      "gids_completion_drain_limit_hit", "summary_recovered_from_logs"):
            if integer(summary.get(field), field):
                errors.append("incomplete_execution:" + field)
        for field in ("final_sim_stats_present", "backend_runtime_stats_present", "gids_runtime_stats_present"):
            if integer(summary.get(field), field) != 1:
                errors.append("missing_final_stats:" + field)
        if not integer(summary.get("tot_sim_cycles"), "tot_sim_cycles"):
            errors.append("zero_simulated_cycles")
        exact = {
            "gids_total_accesses": case.requests,
            "gids_total_hits": case.software_hits,
            "gids_total_misses": case.storage_reads,
            "gids_total_storage_read_requests": case.storage_reads,
            "gids_total_storage_read_completions": case.storage_reads,
            "gids_total_storage_writeback_requests": 0,
            "gids_total_storage_writeback_completions": 0,
            "gids_total_hbm_fill_bytes": case.storage_reads * 4096,
            "gids_total_dram_cache_fill_native_write_requests": case.storage_reads * 64,
        }
        for field, expected in exact.items():
            if integer(summary.get(field), field) != expected:
                errors.append("fixture_shape_or_dma_byte_mismatch:" + field)
        for field, minimum in (("gids_total_evictions", case.min_evictions),
                               ("gids_total_cache_slot_l2_invalidation_hits", case.min_l2_invalidated_hits)):
            if integer(summary.get(field), field) < minimum:
                errors.append("slot_reuse_pressure_missing:" + field)
        if case.native_nonstorage_traffic and not integer(summary.get("l2_accesses"), "l2_accesses"):
            errors.append("mixed_native_traffic_missing")
        features = feature_partition_stats(text)
        dma_write_bytes = sum(integer(bucket["traffic_ssd_dma_write_bytes"], "ssd_dma_write_bytes")
                              for bucket in features.values())
        if dma_write_bytes != case.storage_reads * 4096:
            errors.append("ssd_dma_origin_write_byte_mismatch")
        # The one-page reuse fixture deliberately contains both a cold access
        # and a hit. Its expected physical work is explicit, not relabeled.
        errors.extend(feature_profile_errors(summary, text, feature_profile, case.requests,
                                             "full_cold_storage", case.storage_reads))
        extra = {name: value for name, value in (extra_knobs or {}).items() if name in KNOB_ECHOES}
        if extra:
            errors.extend(knob_echo_errors(text, extra, set(features)))
        if sum(integer(bucket["dma_visibility_started"], "dma_visibility_started")
               for bucket in features.values()) != case.storage_reads:
            errors.append("fixture_dma_visibility_count_mismatch")
    except (ValueError, TypeError) as exc:
        errors.append(str(exc))
    return {"case": case.name, "status": "PASS" if not errors else "FAIL",
            "evidence_class": EVIDENCE, "hardware_calibration": False,
            "full_size_acceptance": False, "expected": asdict(case),
            "feature_profile": feature_profile,
            "errors": sorted(set(errors)), "simulated_cycles": summary.get("tot_sim_cycles"),
            "stdout": summary.get("stdout")}


def command_for(case: Case, out_dir: Path, feature_environment: dict[str, str],
                timeout: int = 0, config_overrides: str = "") -> list[str]:
    if timeout < 0:
        raise ValueError("timeout must be nonnegative; zero has no wall timeout")
    options = {
        "backend": "gids", "gids-base-backend": "native", "gids-architecture-mode": "native",
        "manifest": str(MICRO_MANIFEST), "benchmarks": case.benchmark,
        "gpgpusim-config": str(CONFIG), "config-variant": "canonical",
        "latencies": "21780", "queue-limits": "8", "max-cycle": "2000000",
        "completion-driven-gids-drain": "on", "gids-completion-drain-max-extra-cycle": "2000000",
        "timeout": str(timeout), "jobs": "1", "summary-check-mode": "bounded",
        "summary-check-fail-on": "never", "summary-check-expected-partitions": "none",
        "gids-cache-capacity": str(case.capacity_bytes), "gids-page-size": "4096",
        "gids-num-queues": "4", "gids-sq-depth": "1024", "gids-cq-depth": "1024",
        "gids-cid-count": "1024", "gids-storage-window-file": "auto",
        "gids-storage-window-fallback": "none", "gids-cache-replacement": "clock",
        "gids-dram-cache-path": "native", "gids-dram-cache-native-req-bytes": "64",
        "gids-control-path": "native", "gids-control-native-req-bytes": "32",
        "gids-target-miops": "5.1", "gids-target-unit-bytes": "512",
        "gids-storage-backend-model": "target_ssd_envelope", "gids-target-partitions": "1",
        "gids-sched-instances": "8", "gids-swarmio-io-unit-bytes": "512",
        "gids-swarmio-service-units": "4", "gids-swarmio-workers-per-service-unit": "1",
        "gids-sq-doorbell-cycles": "2", "gids-cq-poll-cycles": "3",
        "gids-intercept-path": "pre_l2_pseudo_op", "gids-completion-path": "cache_slot_replay",
        "gids-bam-second-read": "0", "out-dir": str(out_dir),
    }
    environment = {"GIDS_CACHE_PREPOPULATE_WINDOWS": "0", "GIDS_ACTIVE_SSDS": "1",
                   "GIDS_STORAGE_DEVICE_MODEL": "per_device", "GIDS_NUM_CONTROLLERS": "1",
                   "GIDS_STORAGE_CONTROLLERS_PER_SSD": "1", "GIDS_STORAGE_CONTROLLER_QUEUE_DEPTH": "1024",
                   "GIDS_STORAGE_READ_LATENCY": "21780", "GIDS_STORAGE_READ_JITTER_CYCLES": "0",
                   "GIDS_STORAGE_READ_TAIL_PPM": "0", "GIDS_STORAGE_READ_TAIL_EXTRA_CYCLES": "0",
                   "GIDS_POLL_ASYNC_EXPLICIT_STAGES": "1", **feature_environment}
    command = [sys.executable, str(RUNNER)]
    for key, value in options.items():
        command += ["--" + key, value]
    for name, value in sorted(environment.items()):
        if not re.fullmatch(r"GIDS_[A-Z0-9_]+", name) or not isinstance(value, str):
            raise ValueError("invalid_feature_environment:" + name)
        command += ["--extra-env", name + "=" + value]
    if config_overrides:
        # Extra gpgpusim.config lines (e.g. "-vm_mode full" for the address-
        # translation integration runs); none by default, so the default
        # command is unchanged.
        command += ["--config-overrides", config_overrides]
    return command


def parse_extra_env(items: list[str]) -> dict[str, str]:
    """``--extra-env GIDS_NAME=VALUE`` settings exported to every fixture run.

    A profile knob cannot be overridden this way (the profile's evidence gate
    would then check a value the run did not use); a knob registered in
    ``KNOB_ECHOES`` is gated on its evidence line like a profile knob.
    """
    environment: dict[str, str] = {}
    for item in items:
        name, separator, value = item.partition("=")
        if not separator or not re.fullmatch(r"GIDS_[A-Z0-9_]+", name) or name in environment:
            raise ValueError(f"--extra-env expects a unique GIDS_NAME=VALUE, got `{item}'")
        environment[name] = value
    return environment


def capture_inputs(runtime: Path = RUNTIME) -> dict:
    paths = {SCRIPT, RUNNER, Path(scaling.__file__).resolve(), MICRO_MANIFEST, CONFIG, runtime, BENCHMARK}
    for directory in (FRAMEWORK / "gpu-simulator/gpgpu-sim/src",
                      FRAMEWORK / "gpu-simulator/gpgpu-sim/libcuda",
                      FRAMEWORK / "gpu_benchmark/benchmarks/prepare/src"):
        paths.update(path for path in directory.rglob("*") if path.is_file() and
                     path.suffix in {".cc", ".c", ".cpp", ".cu", ".h", ".hpp", ".cuh"})
    records = [scaling.file_record(path) for path in sorted(paths)]
    return {"files": records, "digest": scaling.canonical_digest(records),
            "source_binary_relation": "content_identity_not_a_build_attestation"}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--cases", help="Comma-separated fixture names; default is all")
    parser.add_argument("--jobs", type=int, choices=range(1, 5), default=1)
    parser.add_argument("--timeout", type=int, default=0, help="Zero means no wall timeout")
    parser.add_argument("--profile", choices=NATIVE_PROFILES, default="native_l2_v2",
                        help="native_l2_icnt feature profile from PROFILE_FLAGS; native_l2_v2 is the "
                             "default-behaviour gate, bam_gpu_side turns every M2 knob on")
    parser.add_argument("--extra-env", action="append", default=[], metavar="GIDS_NAME=VALUE",
                        help="Additional GIDS_* setting exported to every fixture run (repeatable; may "
                             "not override a profile knob; a KNOB_ECHOES knob is gated on its evidence line)")
    parser.add_argument("--gpgpu-build", type=Path, default=None, metavar="DIR",
                        help="Simulator build tree whose libcudart.so the fixtures load (runner GIDS_GPGPU_BUILD); "
                             "default gpu-simulator/build/release/gpgpu-sim. Recorded in inputs.json")
    parser.add_argument("--config-overrides", default="", metavar="LINES",
                        help="Semicolon-separated gpgpusim.config lines forwarded to every fixture "
                             "(e.g. '-vm_mode full'); empty by default")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    selected = set(args.cases.split(",")) if args.cases else {case.name for case in CASES}
    if not selected or selected - {case.name for case in CASES} or args.timeout < 0:
        parser.error("invalid cases or negative timeout")
    try:
        extra_env = parse_extra_env(args.extra_env)
    except ValueError as exc:
        parser.error(str(exc))
    if set(extra_env) & set(PROFILE_FLAGS[args.profile]):
        parser.error("--extra-env may not override a profile knob: "
                     + ",".join(sorted(set(extra_env) & set(PROFILE_FLAGS[args.profile]))))
    feature_env = dict(PROFILE_FLAGS[args.profile], **extra_env)
    output = args.out_dir.resolve()
    if output.exists():
        parser.error("output exists; preserve evidence and choose a new directory")
    cases = [case for case in CASES if case.name in selected]
    commands = {case.name: command_for(case, output / case.name / "raw", feature_env, args.timeout,
                                       args.config_overrides)
                for case in cases}
    output.mkdir(parents=True, exist_ok=False)
    report = {"schema_version": 1, "evidence_class": EVIDENCE,
              "status": "DRY_RUN" if args.dry_run else "RUNNING", "full_size_acceptance": False,
              "hardware_calibration": False, "cases": [asdict(case) for case in cases],
              "commands": commands, "feature_profile": args.profile,
              "config_overrides": args.config_overrides,
              "feature_environment": feature_env, "extra_environment": extra_env, "runs": [], "errors": []}
    scaling.write_json(output / "report.json", report)
    if args.dry_run:
        print(f"DRY_RUN: {len(cases)} fixtures, no simulator launched: {output}")
        return 0
    try:
        runtime = (args.gpgpu_build.resolve() / "libcudart.so") if args.gpgpu_build is not None else RUNTIME
        inputs = capture_inputs(runtime)
        inputs["runtime"] = str(runtime)
    except OSError as exc:
        report.update(status="BLOCKED", errors=["missing_input:" + str(exc)])
        scaling.write_json(output / "report.json", report)
        return 2
    scaling.write_json(output / "inputs.json", inputs)
    environment = {name: value for name, value in os.environ.items() if not name.startswith("GIDS_")}
    if args.gpgpu_build is not None:
        environment["GIDS_GPGPU_BUILD"] = str(args.gpgpu_build.resolve())

    def run_one(case: Case) -> dict:
        case_dir = output / case.name
        case_dir.mkdir()
        start = time.monotonic()
        with (case_dir / "runner.log").open("w", encoding="utf-8") as log:
            process = subprocess.run(commands[case.name], cwd=GIDS, env=environment,
                                     stdout=log, stderr=subprocess.STDOUT, check=False)
        try:
            summary = read_row(case_dir / "raw/summary.csv")
            text = Path(summary["stdout"]).read_text(encoding="utf-8", errors="replace")
            result = validate(case, summary, text, args.profile, extra_env)
            result["artifacts"] = {"summary": scaling.file_record(case_dir / "raw/summary.csv")}
            for name in ("stdout", "stderr", "gpgpusim_config_run"):
                result["artifacts"][name] = scaling.file_record(Path(summary[name]))
        except (OSError, ValueError, KeyError) as exc:
            result = {"case": case.name, "status": "FAIL", "errors": ["missing_or_invalid_result:" + str(exc)]}
        result.update(runner_exit=process.returncode, wall_seconds=time.monotonic() - start)
        if process.returncode:
            result["errors"].append("runner_nonzero_exit")
            result["status"] = "FAIL"
        scaling.write_json(case_dir / "run.json", result)
        return result

    with ThreadPoolExecutor(max_workers=args.jobs) as executor:
        futures = {executor.submit(run_one, case): case for case in cases}
        for future in as_completed(futures):
            case = futures[future]
            try:
                result = future.result()
            except Exception as exc:
                result = {"case": case.name, "status": "FAIL", "errors": ["execution_exception:" + str(exc)]}
            report["runs"].append(result)
            scaling.write_json(output / "report.json", report)
            print(f"{result['status']}: {case.name} ({len(report['runs'])}/{len(cases)})", flush=True)
    try:
        current = capture_inputs(runtime)
        current["runtime"] = str(runtime)
        if current != inputs:
            report["errors"].append("source_or_binary_inputs_changed")
    except OSError as exc:
        report["errors"].append("input_recheck_failed:" + str(exc))
    report["status"] = "PASS" if (not report["errors"] and len(report["runs"]) == len(cases)
                                       and all(run["status"] == "PASS" for run in report["runs"])) else "FAIL"
    scaling.write_json(output / "report.json", report)
    print(f"{report['status']}: {output / 'report.json'}", flush=True)
    return 0 if report["status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
