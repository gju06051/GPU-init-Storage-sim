#!/usr/bin/env python3
"""Thread-safe gates for the additive v2 review; no profile-registry mutation.

These gates inspect counters on the actual RMW/CQ issue paths, not merely
balanced aggregate ledgers. They are mechanism evidence, not a hardware error
estimate or a full transaction trace. Source/binary digests identify content;
they do not attest that a binary was built from that source.
"""
from __future__ import annotations

import run_stage1_v2_native_validation as native

ENV_FIELDS = {
    "GIDS_CACHE_REPLAY_HIERARCHY": "cache_replay_hierarchy",
    "GIDS_CONTROL_SHARED_ADDRESSES": "control_shared_addresses",
    "GIDS_METADATA_ATOMIC_SERIALIZATION": "metadata_atomic_serialization",
    "GIDS_DMA_VISIBILITY": "dma_visibility",
    "GIDS_CONTROL_LAYOUT_RESERVE_DEPTH": "control_layout_reserve_depth",
}
REVIEW_FIELDS = (
    "review_accounting_version", "native_replay_config_validated",
    "control_layout_reserve_depth", "control_layout_fingerprint",
    "metadata_atomic_read_phases", "metadata_atomic_completed_write_phases",
    "metadata_atomic_ordering_violations", "dma_cq_gate_events",
    "dma_cq_gate_checks", "dma_cq_gate_wait_cycles", "dma_cq_ordering_violations",
)
EXECUTION_FIELDS = {
    "GIDS_METADATA_ATOMIC_TRAFFIC": "metadata_atomic_traffic",
    "GIDS_CONTROL_HIERARCHY": "control_hierarchy",
    "GIDS_CONTROL_ISSUE_ACCOUNTING": "control_issue_accounting",
    "GIDS_CONTROL_RESPONSE_WAKEUP": "control_response_wakeup",
}
OPTIONAL_COUNTERS = {"metadata_atomic_two_phase", "metadata_atomic_two_phase_events"}


def review_runtime_stats(stdout_text: str) -> dict[int, dict[str, str | int]]:
    """Require a single complete final snapshot, including zero-work partitions."""
    partitions = native.feature_partition_stats(stdout_text)
    for match in native.TRAFFIC_RE.finditer(stdout_text):
        partition, field, value = match.groups()
        if field not in (*REVIEW_FIELDS, *EXECUTION_FIELDS.values(), *OPTIONAL_COUNTERS):
            continue
        bucket = partitions.setdefault(int(partition), {})
        if field in bucket:
            raise ValueError(f"duplicate_review_counter:{partition}:{field}")
        bucket[field] = (value if field in EXECUTION_FIELDS.values() else
                         native.integer(value, f"review[{partition}].{field}"))
    for partition, bucket in partitions.items():
        for field in REVIEW_FIELDS:
            if field not in bucket:
                raise ValueError(f"missing_review_counter:{partition}:{field}")
    return partitions


def review_feature_errors(summary: dict[str, str], stdout_text: str,
                          expected_env: dict[str, str], expected_requests: int,
                          mode: str, expected_logical_depths: dict[str, int] | None = None,
                          expected_primary_reads: int | None = None,
                          expected_page_bytes: int = 4096) -> list[str]:
    """Check arbitrary explicit feature combinations, safe for parallel callers.

    Direct mode eagerly validates native configuration but does not exercise
    native replay. expected_primary_reads supports tiny mixed hot/cold fixtures.
    Campaigns must pass their explicit page size (Optane 512 B, Samsung 4 KiB);
    the 4 KiB default is only for the existing native mechanism fixtures.
    Full request-count/status/SSD device gates remain the campaign caller's job.
    """
    if mode not in native.scaling.VALID_MODES:
        return ["unknown_three_way_mode"]
    if not isinstance(expected_requests, int) or expected_requests <= 0:
        return ["invalid_expected_requests"]
    if set(ENV_FIELDS) - expected_env.keys():
        return ["missing_explicit_review_feature_environment"]
    errors: list[str] = []
    try:
        native_mode = expected_env["GIDS_CACHE_REPLAY_HIERARCHY"] == "native_l2_icnt"
        atomic_mode = expected_env["GIDS_METADATA_ATOMIC_SERIALIZATION"] == "1"
        traffic_mode = expected_env.get("GIDS_METADATA_ATOMIC_TRAFFIC", "legacy")
        if traffic_mode not in {"legacy", "read_write", "single"}:
            return ["invalid_atomic_traffic_mode"]
        two_phase = traffic_mode == "read_write" or (traffic_mode == "legacy" and atomic_mode
                     and expected_env.get("GIDS_METADATA_ATOMIC_SINGLE_PHASE", "0") == "0")
        early_dma = expected_env["GIDS_DMA_VISIBILITY"] == "data_before_cq"
        for field, allowed in (("GIDS_CACHE_REPLAY_HIERARCHY", ("sidecar", "native_l2_icnt")),
                               ("GIDS_CONTROL_SHARED_ADDRESSES", ("0", "1")),
                               ("GIDS_METADATA_ATOMIC_SERIALIZATION", ("0", "1")),
                               ("GIDS_DMA_VISIBILITY", ("legacy_post_cq", "data_before_cq"))):
            if expected_env[field] not in allowed:
                return ["invalid_review_environment:" + field]
        reserve = native.integer(expected_env["GIDS_CONTROL_LAYOUT_RESERVE_DEPTH"], "reserve")
        page_bytes = native.integer(expected_page_bytes, "expected_page_bytes")
        if not page_bytes or page_bytes % 128:
            return ["invalid_expected_page_bytes"]
        if atomic_mode and expected_env["GIDS_CONTROL_SHARED_ADDRESSES"] != "1":
            return ["invalid_atomic_without_shared_address_profile"]
        parts = review_runtime_stats(stdout_text)
        enabled_partitions = native.integer(summary.get("backend_enabled_partitions"), "backend_enabled_partitions")
        printed_partitions = native.integer(summary.get("backend_runtime_print_partitions"), "backend_runtime_print_partitions")
        if not enabled_partitions or printed_partitions != enabled_partitions:
            errors.append("configured_backend_partition_count_mismatch")
        expected_partition_ids = set(range(enabled_partitions))
        if set(parts) != expected_partition_ids:
            errors.append("control_snapshot_configured_partition_coverage")
        for pid, bucket in parts.items():
            val = lambda field: native.integer(bucket[field], f"{pid}:{field}")
            for environment_name, field in ENV_FIELDS.items():
                if str(bucket[field]) != str(expected_env[environment_name]):
                    errors.append(f"runtime_feature_mismatch:{pid}:{field}")
            for environment_name, field in EXECUTION_FIELDS.items():
                if environment_name in expected_env and str(bucket.get(field)) != expected_env[environment_name]:
                    errors.append(f"runtime_execution_contract_mismatch:{pid}:{field}")
            for field, expected in (("traffic_accounting_version", 2),
                                    ("review_accounting_version", 1),
                                    ("native_replay_config_validated", int(native_mode))):
                if val(field) != expected:
                    errors.append(f"runtime_capability_mismatch:{pid}:{field}")
            if not val("control_layout_fingerprint"):
                errors.append(f"missing_layout_identity:{pid}")
            for origin in native.ORIGINS:
                ledger = {field: val(f"traffic_{origin}_{field}") for field in native.LEDGER_FIELDS}
                if ledger["issued"] != ledger["completed"]:
                    errors.append(f"origin_completion_conservation:{pid}:{origin}")
                if ledger["read_bytes"] + ledger["write_bytes"] != ledger["completed_bytes"]:
                    errors.append(f"origin_byte_conservation:{pid}:{origin}")
                if bool(ledger["issued"]) != bool(ledger["completed_bytes"]):
                    errors.append(f"origin_empty_event_or_unowned_bytes:{pid}:{origin}")
            phases = [val(field) for field in ("metadata_atomic_acquires", "metadata_atomic_releases",
                                               "metadata_atomic_read_phases",
                                               "metadata_atomic_completed_write_phases")]
            if phases[0] != phases[1] or val("metadata_atomic_pending"):
                errors.append(f"metadata_rmw_phase_conservation:{pid}")
            if "GIDS_METADATA_ATOMIC_TRAFFIC" in expected_env:
                if val("metadata_atomic_two_phase") != int(two_phase):
                    errors.append(f"metadata_rmw_traffic_mode_mismatch:{pid}")
                expected_phases = val("metadata_atomic_two_phase_events")
                if phases[2:] != [expected_phases, expected_phases] or (not two_phase and expected_phases):
                    errors.append(f"metadata_rmw_phase_conservation:{pid}")
                if two_phase and atomic_mode and expected_phases != phases[0]:
                    errors.append(f"metadata_rmw_gate_coverage:{pid}")
            elif len(set(phases)) != 1:
                errors.append(f"metadata_rmw_phase_conservation:{pid}")
            if val("metadata_atomic_ordering_violations"):
                errors.append(f"metadata_rmw_issue_order_violation:{pid}")
            if not atomic_mode and (any(phases[:2]) or val("metadata_atomic_contentions")
                                    or (not two_phase and any(phases[2:]))):
                errors.append(f"disabled_metadata_atomic_path_was_exercised:{pid}")
            visibility = [val("dma_visibility_" + field) for field in ("started", "completed", "published")]
            if len(set(visibility)) != 1 or val("dma_visibility_pending"):
                errors.append(f"dma_visibility_not_published_after_arrival:{pid}")
            if val("dma_cq_gate_events") != visibility[0] or val("dma_cq_gate_checks") != visibility[0]:
                errors.append(f"dma_cq_per_event_check_coverage:{pid}")
            if val("dma_cq_ordering_violations"):
                errors.append(f"dma_before_cq_issue_order_violation:{pid}")
            if (not early_dma or mode != "full_cold_storage") and (
                    any(visibility) or val("dma_cq_gate_wait_cycles")):
                errors.append(f"inactive_early_dma_path_was_exercised:{pid}")
        totals = {field: sum(native.integer(bucket[field], field) for bucket in parts.values())
                  for field in ("metadata_atomic_acquires", "dma_visibility_started",
                                *("traffic_" + origin + "_" + field
                                  for origin in native.ORIGINS for field in native.LEDGER_FIELDS))}
        if atomic_mode and not totals["metadata_atomic_acquires"]:
            errors.append("metadata_atomic_path_not_exercised")
        second = native.integer(summary.get("gids_total_bam_second_reads"), "bam_second_reads")
        if second:
            errors.append("unexpected_ordering_read_in_second_read_disabled_profile")
        primary = (0 if mode == "cache_api_only" else expected_requests) if expected_primary_reads is None else expected_primary_reads
        primary = native.integer(primary, "expected_primary_reads")
        for field in ("gids_total_storage_read_requests", "gids_total_storage_read_completions"):
            if native.integer(summary.get(field), field) != primary + second:
                errors.append("physical_vs_primary_and_ordering_read_conservation:" + field)
        if mode == "cache_api_only" and totals["traffic_ssd_dma_issued"]:
            errors.append("cache_only_touched_ssd_dma")
        if mode == "full_cold_storage":
            if early_dma and totals["dma_visibility_started"] != primary:
                errors.append("cold_dma_visibility_did_not_cover_all_primary_reads")
            if totals["traffic_ssd_dma_write_bytes"] != primary * page_bytes:
                errors.append("ssd_dma_primary_page_byte_conservation")
        if expected_logical_depths is not None:
            for name, summary_field in (("sq", "gids_config_sq_depth"), ("cq", "gids_config_cq_depth"),
                                        ("cid", "gids_config_cid_count")):
                depth = native.integer(expected_logical_depths[name], "logical_" + name)
                if native.integer(summary.get(summary_field), summary_field) != depth:
                    errors.append("logical_depth_mismatch:" + name)
                if reserve and (not depth or depth > reserve):
                    errors.append("logical_depth_exceeds_physical_layout:" + name)
        if native_mode:
            replay = native.native_partition_stats(stdout_text)
            if set(replay) != set(parts):
                errors.append("native_and_control_partition_set_mismatch")
            if set(replay) != expected_partition_ids:
                errors.append("native_snapshot_configured_partition_coverage")
            children = sum(int(bucket["issued"]) for bucket in replay.values())
            if mode == "direct_raw":
                for pid, bucket in replay.items():
                    for field in native.NATIVE_FIELDS:
                        if bucket[field]:
                            errors.append(f"direct_mode_exercised_native_replay:{pid}:{field}")
            else:
                errors.extend(native.native_replay_errors(summary, stdout_text, expected_requests))
            if totals["traffic_gpu_replay_issued"] != children:
                errors.append("native_replay_origin_issued_mismatch")
            if totals["traffic_gpu_replay_read_bytes"] != children * 32 or totals["traffic_gpu_replay_write_bytes"]:
                errors.append("native_readonly_sector_byte_conservation")
        if mode == "direct_raw" and totals["traffic_gpu_replay_issued"]:
            errors.append("direct_mode_exercised_gpu_replay_origin")
    except (ValueError, TypeError, KeyError) as exc:
        errors.append(str(exc))
    return sorted(set(errors))
