#!/usr/bin/env python3
"""Additive measurement contracts; not simulator inputs or accuracy targets.

Adapters name existing counters without changing their timing or collection.
Hardware candidates require explicit condition, population and mapping review.
"""
from __future__ import annotations

SOURCES = {
    "accel_metrics": "https://github.com/accel-sim/accel-sim-framework/blob/dev/util/plotting/correl_mappings.py",
    "accel_scores": "https://github.com/accel-sim/accel-sim-framework/blob/dev/util/plotting/plot-correlation.py",
    "accel_tuner": "https://github.com/accel-sim/accel-sim-framework/tree/dev/util/tuner",
    "ncu": "https://docs.nvidia.com/nsight-compute/ProfilingGuide/index.html",
    "gem5": "https://www.gem5.org/documentation/learning_gem5/part1/gem5_stats/",
    "mqsim": "https://www.usenix.org/conference/fast18/presentation/tavakkol",
    "simplessd": "https://docs.simplessd.org/en/v2.0.12/download.html",
    "fio": "https://fio.readthedocs.io/en/master/fio_doc.html",
}


def catalog():
    metrics = []

    def add(name, component, unit, population, definition, adapter=None,
            role="hardware_candidate", window="kernel_including_drain", modes=None,
            readiness=None, sources=None):
        metrics.append({"id": name, "component": component, "unit": unit,
                        "population": population, "window": window, "definition": definition,
                        "adapter": adapter, "role": role,
                        "modes": modes or ["direct_raw", "cache_api_only", "full_cold_storage"],
                        "readiness": readiness or ("available" if adapter else "needs_instrumentation"),
                        "hardware_mapping_review_required": True,
                        "sources": sources or ["accel_metrics", "ncu"]})

    def scalar(field):
        return {"kind": "summary", "field": field}

    def ratio(numerator, denominator):
        return {"kind": "ratio", "numerator": numerator, "denominator": denominator}

    cache_modes = ["cache_api_only", "full_cold_storage"]
    io_modes = ["direct_raw", "full_cold_storage"]
    add("kernel_cycles", "execution", "gpu_core_cycle", "whole_gpu_kernel",
        "Native completed kernel core cycles, including the configured drain boundary.", scalar("sim_cycles"))
    add("kernel_elapsed_ns", "execution", "ns", "whole_gpu_kernel",
        "Core cycles * 1000 / configured core MHz; not host simulator wall time.", {"kind": "elapsed_ns"})
    add("logical_throughput", "execution", "Mreq/s", "logical_storage_access",
        "Completed logical requests * core MHz / kernel cycles; cache hits still count.", {"kind": "logical_rate"})
    add("gpu_active_thread_instructions", "execution", "active_thread_instruction", "native_proxy_instruction_stream",
        "gpu_sim_insn: active-lane instruction completions; excludes synthetic GIDS API micro-ops.", scalar("sim_insn"))
    add("gpu_active_thread_ipc", "execution", "active_thread_instruction/gpu_core_cycle", "native_proxy_instruction_stream",
        "Independent simulated instruction numerator divided by simulated core cycles; not warp IPC.", ratio("sim_insn", "sim_cycles"))
    add("scheduler_eligible_warps", "execution", "warp/scheduler_sample", "sampled_native_scheduler",
        "Sum of scoreboard/PC-eligible warps divided by samples; not pipeline-port availability.",
        ratio("scheduler_eligible_warp_sum", "scheduler_samples"))
    add("scheduler_no_eligible_fraction", "execution", "fraction", "active_native_scheduler_samples",
        "No-eligible-active samples / (all samples - no-active samples); not a GIDS stall pie.",
        {"kind": "active_scheduler_fraction"})
    for suffix, field in (("accesses", "l2_accesses"), ("misses", "l2_misses"),
                          ("pending_hits", "l2_pending_hits"), ("reservation_fails", "l2_reservation_fails")):
        add("l2_" + suffix, "cache", "native_cache_access", "all_native_l2_clients",
            "Native aggregate " + suffix + "; verify cache request/sector semantics before matching Nsight sectors.", scalar(field))
    add("l2_miss_fraction", "cache", "fraction", "all_native_l2_clients",
        "Sum of native L2 misses / sum of native L2 accesses; never average partition ratios.", ratio("l2_misses", "l2_accesses"))
    for suffix in ("hits", "misses", "evictions", "dirty_evictions"):
        add("software_cache_" + suffix, "software_cache", "backend_event", "software_page_cache",
            "Backend page-cache classified " + suffix + "; not hardware L2 sectors.", scalar("gids_total_" + suffix), modes=cache_modes)
    add("software_cache_hit_fraction", "software_cache", "fraction", "classified_software_page_cache_access",
        "Page hits / (page hits + page misses); excludes a direct bypass.",
        {"kind": "cache_hit_fraction"}, modes=cache_modes)
    add("transaction_latency_samples", "latency", "transaction", "gids_backend_transactions",
        "Count of backend arrival-to-return-path-admission latency samples.", scalar("gids_global_transaction_latency_samples"), role="mechanism")
    add("transaction_latency_mean", "latency", "gpu_core_cycle", "gids_backend_transactions",
        "Sum/count of backend arrival-to-return-path-admission delays, before final shader retirement.",
        ratio("gids_global_transaction_latency_sum", "gids_global_transaction_latency_samples"))
    for suffix in ("min", "p50", "p90", "p99", "max"):
        add("transaction_latency_" + suffix, "latency", "gpu_core_cycle", "gids_backend_transactions",
            "Backend transaction " + suffix + "; percentiles use nearest rank ceil(p*N/100), not SSD service latency.",
            scalar("gids_global_transaction_latency_" + suffix))
    add("storage_read_completions", "storage", "physical_io", "ssd_array_read",
        "Completed physical reads; keep logical accesses and ordering reads separate.",
        scalar("gids_total_storage_read_completions"), sources=["mqsim", "fio"])
    add("storage_write_completions", "storage", "physical_io", "ssd_array_write",
        "Sum of per-device accepted writes, equivalent to completed writes only after verified per-device complete drain.",
        {"kind": "device_sum", "field": "writes"}, sources=["mqsim", "fio"])
    for name, field, definition in (
        ("ssd_sampled_latency_mean", "sampled_latency_cycles", "Weighted mean of sampled device model latencies; an input-draw diagnostic, NOT measured response latency."),
        ("ssd_device_queue_delay_mean", "queue_cycles", "Sum of per-device modeled queue delays divided by array accepted I/Os; not an application-latency percentile."),
    ):
        add(name, "storage", "gpu_core_cycle/io", "ssd_model_accepted_io", definition,
            {"kind": "device_mean", "field": field}, role="mechanism", modes=io_modes, sources=["mqsim"])
    for field in ("tails", "iops_limited", "bandwidth_limited"):
        add("ssd_model_" + field, "storage", "model_event", "ssd_service_envelope",
            "Sum of per-device " + field + " events; device-model diagnoses, not independent hardware counters.",
            {"kind": "device_sum", "field": field}, role="mechanism", sources=["mqsim"])
    add("ssd_completion_window_iops", "storage", "MIOPS", "physical_ssd_completions",
        "(N-1) * core MHz / (last completion - first completion); undefined for N<=1 or zero span.",
        {"kind": "completion_window_rate"}, modes=io_modes,
        window="first_to_last_ssd_completion", sources=["mqsim", "fio"])
    add("ssd_completion_window_bandwidth", "storage", "GB/s", "physical_ssd_payload",
        "Completion-window MIOPS * fixed record bytes / 1000; payload only, decimal GB/s.",
        {"kind": "completion_window_bandwidth"}, modes=io_modes,
        window="first_to_last_ssd_completion", sources=["simplessd", "fio"])
    for queue in ("sq", "cq", "cid"):
        add(queue + "_mean_occupancy", "queues", "entry", "global_" + queue + "_state_machine",
            "Global occupancy entry-cycle integral / kernel core cycles; not the average of wall-time snapshots.",
            ratio("gids_global_" + queue + "_occupancy_entry_cycles", "sim_cycles"), role="mechanism", sources=["mqsim", "gem5"])
        add(queue + "_max_occupancy", "queues", "entry", "global_" + queue + "_state_machine",
            "True emitted global total high-water mark; do not sum per-partition maxima.",
            scalar("gids_max_" + queue + "_global_total_occupancy"), role="mechanism", sources=["mqsim", "gem5"])
    add("control_admission_wait", "control", "event_cycle", "active_control_admission_events",
        "Sum of waiting event durations; concurrent waits overlap and can exceed kernel cycles.",
        scalar("gids_total_control_admission_wait_cycles"), role="mechanism", sources=["gem5"])
    add("cq_poll_miss_fraction", "control", "fraction", "modeled_cq_poll_attempts",
        "Poll misses / poll attempts; not hardware SM issue or time utilization.",
        ratio("gids_total_cq_poll_misses", "gids_total_cq_poll_attempts"), role="mechanism", sources=["mqsim"])
    for direction in ("g2d", "d2g", "mmio"):
        add("pcie_" + direction + "_bytes", "pcie", "B", "modeled_" + direction + "_fabric_events",
            "Directional modeled payload/control bytes; excludes unmodeled TLP/link encoding overhead.",
            scalar("gids_total_pcie_fabric_" + direction + "_bytes"), sources=["mqsim"])
        add("pcie_" + direction + "_mean_wait", "pcie", "gpu_core_cycle/event", "modeled_" + direction + "_fabric_events",
            "Sum of directional calendar queue delays / events; not an exclusive end-to-end time share.",
            ratio("gids_total_pcie_fabric_" + direction + "_queue_delay", "gids_total_pcie_fabric_" + direction + "_events"),
            role="mechanism", sources=["mqsim"])
    add("hbm_fill_native_writes", "hbm", "native_chunk", "software_cache_fill_sidecars",
        "Chunks actually issued for software-cache fills; record size and 32/64/128B chunks remain separate.",
        scalar("gids_total_dram_cache_fill_native_write_requests"), role="mechanism")
    add("native_hbm_issue_rejections", "hbm", "retry_attempt", "native_sidecar_issue",
        "Repeated issue rejection attempts, not unique rejected transactions or exclusive stalled cycles.",
        scalar("gids_native_hbm_issue_rejections"), role="diagnostic")
    for origin in ("gpu_control", "gpu_replay", "ssd_dma", "device_control"):
        for field, unit in (("issued", "modeled_chunk"), ("read_bytes", "B"), ("write_bytes", "B")):
            add(origin + "_" + field, "origins", unit, "issuing_backend_" + origin,
                "Sum of origin ledger " + field + "; requested bytes, not padded DRAM beats or physical destination-channel attribution.",
                {"kind": "runtime_sum", "field": "traffic_" + origin + "_" + field}, role="mechanism")
    for field, unit, definition in (
        ("metadata_atomic_acquires", "modeled_rmw", "Serialized metadata RMW operations, not native atomics executed by SM instructions."),
        ("metadata_atomic_contentions", "retry_attempt", "Repeated metadata ownership contention attempts."),
        ("metadata_atomic_ordering_violations", "violation", "Actual modeled read/write boundary violation counter; must remain zero."),
        ("dma_cq_gate_wait_cycles", "event_cycle", "CQ event cycles waiting for native DMA completion; overlapping waits."),
        ("dma_cq_ordering_violations", "violation", "CQ issue before data-completion violation counter; must remain zero."),
    ):
        add(field, "ordering", unit, "gids_modeled_dependencies", definition,
            {"kind": "runtime_sum", "field": field}, role="mechanism", sources=["mqsim"])
    for field in ("issued", "l2_hits", "l2_misses", "admission_rejections", "sector_transport_bytes"):
        add("replay_" + field, "native_replay", "B" if field.endswith("bytes") else "native_child",
            "native_l2_icnt_replay_children", "Native replay " + field + "; disabled capability is unavailable, not an inferred zero.",
            {"kind": "replay_sum", "field": field}, role="mechanism")
    from stage1_v2_native_metric_parser import METRICS
    for metric in METRICS:
        add(metric["id"], "native_gpu", metric["unit"], metric["population"], metric["definition"],
            {"kind": "native_scalar", "field": metric["key"]}, role=metric["role"],
            window=metric["window"])
    # These are deliberate coverage gaps, not zero-valued measurements.
    for name, component, population, definition, readiness in (
        ("transaction_latency_p95_p999", "latency", "gids_backend_transactions", "Export exact p95/p99.9 or mergeable histograms with sample count and rank convention.", "needs_instrumentation"),
        ("ssd_per_device_latency_cdf", "storage", "controller_accepted_io", "Record controller accept/service start/data complete/CQE times per device; separate unloaded service from stack delay.", "needs_instrumentation"),
        ("control_stage_latency_cdf", "control", "logical_nvme_command", "Timestamp CQ visibility, poll, lock, contiguous head, SQHD and CID release with command identity.", "needs_instrumentation"),
        ("queue_time_weighted_histograms", "queues", "per_qp_per_controller", "Time-integrated occupancy distributions and residence histograms, not periodic wall-clock snapshots.", "needs_instrumentation"),
        ("hbm_physical_channel_bytes", "hbm", "actual_dram_destination_channels", "Parse audited detailed read/write beats and atom size per channel; origin requested bytes are insufficient.", "needs_adapter_audit"),
        ("hbm_row_hit_latency_and_blp", "hbm", "native_dram_requests", "Matched row hit/miss latency, bank-level parallelism, bus occupancy and queue integrals.", "needs_adapter_audit"),
        ("hbm_refresh_count", "hbm", "native_dram_refresh", "Blocked: n_ref printout lacks an audited initialization/update contract; exclude current values.", "blocked_counter_contract"),
        ("sm_issue_stall_breakdown", "execution", "full_bam_instruction_stream", "Native proxy issue counters do not include complete BaM API instruction execution.", "model_scope_gap"),
        ("pcie_tlp_wire_efficiency", "pcie", "physical_pcie_link", "Actual TLP headers/retries/encoding and bidirectional wire bandwidth require a compatible link model and measurement.", "model_scope_gap"),
        ("ssd_gc_write_amplification", "storage", "nand_ftl_internal", "Current device envelope has no NAND/FTL garbage collector; cannot claim MQSim/SimpleSSD internal-state fidelity.", "out_of_scope"),
        ("energy_per_io", "energy", "gpu_and_storage_energy", "Requires a separate calibrated power model and condition-matched energy measurements.", "out_of_scope"),
    ):
        add(name, component, "not_yet_defined", population, definition, role="diagnostic",
            readiness=readiness, sources=["mqsim", "accel_tuner", "gem5"])
    ids = [metric["id"] for metric in metrics]
    if len(ids) != len(set(ids)):
        raise ValueError("duplicate metric id")
    return {"schema_version": 1, "name": "gids-v2-detailed-calibration-metrics",
            "sources": SOURCES, "metrics": metrics,
            "accuracy_thresholds": None,
            "policy": "No universal tolerance. Predeclare per-metric targets and holdout conditions; never infer missing as zero."}
