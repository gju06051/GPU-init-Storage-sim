#!/usr/bin/env python3
"""Run BaM/SwarmIO-shaped AccelSim-GIDS full-path benchmark rows.

The default ``smoke`` profile scales the artifact request counts down so the
rows can finish on the local AccelSim setup while preserving the important
shape:

* BaM ``nvm-block-bench``: many GPU threads, 512 B requests, 128 queues,
  queue depth 1024.
* BaM ``nvm-array-bench``: one storage-backed array, repeated accesses, and a
  software DRAM-cache reuse window.
* SwarmIO GPU-centric scaling: the same GPU request generator driven through
  4/8/16 service-unit target envelopes.

``smoke`` describes the request-count scale, not a synthetic storage device.
Integrated rows therefore use a measured SSD latency profile by default.  A
tiny synthetic latency can still be requested explicitly with
``--storage-latency-cycles`` and is labeled as such in the output.
"""

from __future__ import annotations

import argparse
import csv
import importlib.util
import shlex
import subprocess
import sys
from collections import defaultdict
from dataclasses import dataclass, replace
from pathlib import Path


SCRIPT_DIR = Path(__file__).resolve().parent
INTEGRATION_ROOT = SCRIPT_DIR.parent
ACCELSIM_ROOT = (
    INTEGRATION_ROOT.parent
    if (INTEGRATION_ROOT.parent / "gpu_benchmark").exists()
    else INTEGRATION_ROOT.parents[1]
)
RUNNER = SCRIPT_DIR / "run_fixed_backend_matrix.py"
SCADA_MANIFEST = (
    ACCELSIM_ROOT / "gpu_benchmark" / "benchmarks" / "prepare" / "gids_scada_manifest.tsv"
)
SCADA_BENCHMARK = "gids_scada_random_read_env"
DEFAULT_STANDALONE_SUMMARY = (
    INTEGRATION_ROOT / "results" / "gids_swarmio_scalability_validation" / "summary.csv"
)
_RUNNER_HELPERS = None


@dataclass(frozen=True)
class IntegratedSystemProfile:
    """GPU/PCIe profile used to convert measured SSD latency to core cycles."""

    core_clock_mhz: int
    pcie_generation: int
    pcie_fabric_bytes_per_cycle: int
    gpgpusim_config: Path
    smoke_gpgpusim_config: Path
    storage_latency_cycles: dict[str, int]


INTEGRATED_SYSTEM_PROFILES: dict[str, IntegratedSystemProfile] = {
    "bam_a100_gen4": IntegratedSystemProfile(
        core_clock_mhz=1410,
        pcie_generation=4,
        pcie_fabric_bytes_per_cycle=18,
        gpgpusim_config=(
            INTEGRATION_ROOT
            / "configs"
            / "accelsim"
            / "canonical"
            / "a100_hbm2e_full_40ch.gpgpusim.config"
        ),
        smoke_gpgpusim_config=(
            INTEGRATION_ROOT
            / "configs"
            / "accelsim"
            / "canonical"
            / "a100_hbm2e_1stack_8ch.gpgpusim.config"
        ),
        storage_latency_cycles={
            "optane_11us": 15_510,
            "samsung_324us": 456_840,
        },
    ),
    "h100_gen5_exploration": IntegratedSystemProfile(
        core_clock_mhz=1980,
        pcie_generation=5,
        pcie_fabric_bytes_per_cycle=32,
        gpgpusim_config=(
            INTEGRATION_ROOT
            / "configs"
            / "accelsim"
            / "canonical"
            / "h100_sxm_hbm3sid_full_80ch.gpgpusim.config"
        ),
        smoke_gpgpusim_config=(
            INTEGRATION_ROOT
            / "configs"
            / "accelsim"
            / "canonical"
            / "h100_sxm_hbm3sid_1stack_16ch.gpgpusim.config"
        ),
        storage_latency_cycles={
            "optane_11us": 21_780,
            "samsung_324us": 641_520,
        },
    ),
}
DEFAULT_SYSTEM_PROFILE = "h100_gen5_exploration"
DEFAULT_SSD_LATENCY_PROFILE = "optane_11us"
SSD_LATENCY_MICROSECONDS = {
    "optane_11us": 11,
    "samsung_324us": 324,
}
DEFAULT_STORAGE_LATENCY_CYCLES = INTEGRATED_SYSTEM_PROFILES[
    DEFAULT_SYSTEM_PROFILE
].storage_latency_cycles[DEFAULT_SSD_LATENCY_PROFILE]


def resolve_integrated_storage_latency(
    system_profile: str,
    ssd_latency_profile: str,
    explicit_cycles: int,
) -> tuple[int, str]:
    """Resolve latency and return a machine-readable provenance label."""

    if explicit_cycles < 0:
        raise ValueError("--storage-latency-cycles must be >= 0")
    if explicit_cycles > 0:
        provenance = (
            "explicit_synthetic_override"
            if explicit_cycles < 1_000
            else "explicit_measured_override"
        )
        return explicit_cycles, provenance
    profile = INTEGRATED_SYSTEM_PROFILES[system_profile]
    return profile.storage_latency_cycles[ssd_latency_profile], "measured_profile"


def csv_values(text: str) -> tuple[str, ...]:
    values = tuple(item.strip() for item in text.split(",") if item.strip())
    if not values:
        raise argparse.ArgumentTypeError("scenario list must not be empty")
    return values


def as_float(value: str | None, default: float = 0.0) -> float:
    if value is None or value == "":
        return default
    return float(value)


def as_int(value: str | None, default: int = 0) -> int:
    if value is None or value == "":
        return default
    return int(float(value))


def fmt_float(value: float | None) -> str:
    if value is None:
        return ""
    return f"{value:.6f}"


def safe_div(numerator: float, denominator: float) -> float | None:
    if denominator == 0.0:
        return None
    return numerator / denominator


def resolve_dram_cache_native_req_bytes(
    scenario: "Scenario", args: argparse.Namespace
) -> int:
    value = str(args.gids_dram_cache_native_req_bytes).strip().lower()
    if value == "record":
        return scenario.record_bytes
    try:
        parsed = int(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(
            "--gids-dram-cache-native-req-bytes must be 'record' or a positive integer"
        ) from exc
    if parsed <= 0:
        raise argparse.ArgumentTypeError(
            "--gids-dram-cache-native-req-bytes must be positive"
        )
    return parsed


def dram_cache_granularity_provenance(value: str) -> str:
    normalized = str(value).strip().lower()
    if normalized == "record":
        return "legacy_synthetic_record_granularity"
    if int(normalized) in (32, 64, 128):
        return "calibrated_native_chunk"
    return "explicit_native_chunk"


def resolve_gids_queue_depths(
    scenario: "Scenario", args: argparse.Namespace
) -> tuple[int, int, int]:
    sq_depth = args.gids_sq_depth or scenario.queue_depth
    cq_depth = args.gids_cq_depth or scenario.queue_depth
    cid_count = args.gids_cid_count or scenario.queue_depth
    for name, value in (
        ("--gids-sq-depth", sq_depth),
        ("--gids-cq-depth", cq_depth),
        ("--gids-cid-count", cid_count),
    ):
        if value <= 0:
            raise argparse.ArgumentTypeError(f"{name} must be positive")
    return sq_depth, cq_depth, cid_count


def pct_delta(value: float, reference: float) -> float | None:
    ratio = safe_div(value, reference)
    if ratio is None:
        return None
    return 100.0 * (ratio - 1.0)


CONTROL_EVENT_KIND_NAMES = (
    "METADATA",
    "BAM_PAGE_STATE",
    "BAM_TLB_ENTRY",
    "BAM_REFCOUNT",
    "BAM_SLOT_STATE",
    "BAM_SLOT_LOCK",
    "BAM_CLOCK_HAND",
    "BAM_WARP_GROUP",
    "BAM_QUEUE_TICKET",
    "BAM_QUEUE_LOCK",
    "BAM_CID_TICKET",
    "BAM_CID_STATE",
    "BAM_CQ_POS_LOCK",
    "BAM_CQ_TAIL",
    "BAM_CQ_HEAD_MARK",
    "SQ_ENTRY",
    "SQ_DOORBELL",
    "BAM_PRP_TABLE",
    "BAM_NVM_CMD_HEADER",
    "BAM_NVM_CMD_DATA_PTR",
    "BAM_NVM_CMD_RW_BLKS",
    "BAM_PC_Q_HEAD",
    "BAM_PC_Q_TAIL",
    "BAM_PC_Q_LOCK",
    "BAM_EXTRA_READS",
    "SWARMIO_SQ_FETCH",
    "SWARMIO_COMMIT_DESC",
    "CQ_ENTRY",
    "CQ_POLL",
    "CQ_DOORBELL",
    "BAM_SQ_HEAD",
)

MICRO_OP_KIND_NAMES = (
    "MATCH_PAGE",
    "CACHE_PROBE",
    "REF_ACQUIRE",
    "VICTIM_SELECT",
    "BUILD_NVME_CMD",
    "SQ_RESERVE",
    "SQ_COMMIT",
    "MMIO_DOORBELL",
    "CQ_POLL",
    "CQ_CONSUME",
    "CACHE_SLOT_REPLAY",
    "REF_RELEASE",
    "WAIT",
)


def parse_int_vector(value: str | None) -> list[int]:
    if not value:
        return []
    out: list[int] = []
    for item in value.split(","):
        item = item.strip()
        if not item:
            continue
        out.append(int(item))
    return out


def balance_stats(values: list[int]) -> tuple[int, float, int]:
    if not values:
        return 0, 0.0, 0
    total = sum(values)
    nonzero = sum(1 for value in values if value != 0)
    if total == 0:
        return 0, 0.0, nonzero
    ideal = total / len(values)
    max_delta = max(abs(value - ideal) for value in values)
    rel_error = max_delta / ideal if ideal > 0 else 0.0
    return int(round(max_delta)), rel_error, nonzero


def top_micro_op_wait_summary(value: str | None, limit: int = 4) -> str:
    counts = parse_int_vector(value)
    pairs: list[tuple[str, int]] = []
    for index, count in enumerate(counts):
        if count <= 0:
            continue
        name = (
            MICRO_OP_KIND_NAMES[index]
            if index < len(MICRO_OP_KIND_NAMES)
            else f"UOP_{index}"
        )
        pairs.append((name, count))
    pairs.sort(key=lambda item: item[1], reverse=True)
    return "; ".join(f"{name}:{count}" for name, count in pairs[:limit])


def top_micro_op_wait_edge_summary(value: str | None, limit: int = 4) -> str:
    counts = parse_int_vector(value)
    if not counts:
        return ""
    width = len(MICRO_OP_KIND_NAMES)
    pairs: list[tuple[str, int]] = []
    for index, count in enumerate(counts):
        if count <= 0:
            continue
        src = index // width
        dst = index % width
        src_name = (
            MICRO_OP_KIND_NAMES[src] if src < width else f"UOP_{src}"
        )
        dst_name = (
            MICRO_OP_KIND_NAMES[dst] if dst < width else f"UOP_{dst}"
        )
        pairs.append((f"{src_name}->{dst_name}", count))
    pairs.sort(key=lambda item: item[1], reverse=True)
    return "; ".join(f"{name}:{count}" for name, count in pairs[:limit])


def scenario_semantic_path(scenario: "Scenario") -> str:
    if scenario.direct_io:
        if scenario.direct_io_batch_poll:
            if scenario.producer_mode == "persistent_burst":
                return "direct_raw_burst_batch_poll_producer"
            if scenario.producer_mode == "persistent":
                return "direct_raw_persistent_batch_poll_producer"
            return "direct_raw_batch_poll_bounded"
        if scenario.producer_mode == "persistent_burst":
            return "direct_raw_burst_producer"
        if scenario.producer_mode == "persistent":
            return "direct_raw_persistent_producer"
        return "direct_raw_bounded"
    if scenario.producer_mode == "persistent_burst":
        return "full_gids_burst_proxy"
    if scenario.producer_mode == "persistent":
        return "full_gids_naive_bam_cache_api"
    return "full_gids_bounded"


def top_control_rejection_summary(value: str | None, limit: int = 4) -> str:
    counts = parse_int_vector(value)
    pairs: list[tuple[str, int]] = []
    for index, count in enumerate(counts):
        if count <= 0:
            continue
        if index < len(CONTROL_EVENT_KIND_NAMES):
            name = CONTROL_EVENT_KIND_NAMES[index]
        else:
            name = f"KIND_{index}"
        pairs.append((name, count))
    pairs.sort(key=lambda item: item[1], reverse=True)
    return "; ".join(f"{name}:{count}" for name, count in pairs[:limit])


def top_control_counter_summary(value: str | None, limit: int = 4) -> str:
    counts = parse_int_vector(value)
    pairs: list[tuple[str, int]] = []
    for index, count in enumerate(counts):
        if count <= 0:
            continue
        name = (
            CONTROL_EVENT_KIND_NAMES[index]
            if index < len(CONTROL_EVENT_KIND_NAMES)
            else f"KIND_{index}"
        )
        pairs.append((name, count))
    pairs.sort(key=lambda item: item[1], reverse=True)
    return "; ".join(f"{name}:{count}" for name, count in pairs[:limit])


def control_rejection_rate_summary(
    rejections_value: str | None, chunks_value: str | None, limit: int = 4
) -> str:
    rejections = parse_int_vector(rejections_value)
    chunks = parse_int_vector(chunks_value)
    pairs: list[tuple[str, float, int, int]] = []
    for index, rejects in enumerate(rejections):
        if rejects <= 0:
            continue
        issued_chunks = chunks[index] if index < len(chunks) else 0
        if issued_chunks <= 0:
            continue
        name = (
            CONTROL_EVENT_KIND_NAMES[index]
            if index < len(CONTROL_EVENT_KIND_NAMES)
            else f"KIND_{index}"
        )
        pairs.append((name, rejects / issued_chunks, rejects, issued_chunks))
    pairs.sort(key=lambda item: item[1], reverse=True)
    return "; ".join(
        f"{name}:{rate:.3f}({rejects}/{chunks})"
        for name, rate, rejects, chunks in pairs[:limit]
    )


def queue_pressure_note(
    *,
    producer_mode: str,
    target_ratio: float,
    issued_target_ratio: float,
    sq_depth: int,
    cq_depth: int,
    cid_count: int,
    sq_occupancy: int,
    cq_occupancy: int,
    cid_occupancy: int,
    pressure_capacity: int,
    stats_ready: bool,
) -> tuple[str, str, str]:
    """Classify whether a persistent row plausibly saturated the NVMe queue path."""
    if not stats_ready:
        return "", "", ""
    max_occupancy = max(sq_occupancy, cq_occupancy, cid_occupancy)
    configured_depth = max(sq_depth, cq_depth, cid_count)
    configured_capacity = pressure_capacity if pressure_capacity > 0 else configured_depth
    if configured_capacity <= 0:
        return str(max_occupancy), "", ""

    pressure = max_occupancy / configured_capacity
    low_pressure_limit = max(8, min(32, configured_capacity // 16))
    qd_saturation_limit = (
        max(16, min(128, configured_capacity // 8))
        if configured_capacity >= 128
        else low_pressure_limit
    )
    detail = (
        f"max SQ/CQ/CID={sq_occupancy}/{cq_occupancy}/{cid_occupancy}, "
        f"depth SQ/CQ/CID={sq_depth}/{cq_depth}/{cid_count}, "
        f"pressure_capacity={configured_capacity}, "
        f"pressure={pressure:.6f}, completion_target_ratio={target_ratio:.6f}, "
        f"issued_target_ratio={issued_target_ratio:.6f}"
    )
    if not producer_mode.startswith("persistent"):
        return str(max_occupancy), f"{pressure:.6f}", ""
    if target_ratio >= 0.80:
        if configured_capacity >= 128 and max_occupancy <= qd_saturation_limit:
            return (
                str(max_occupancy),
                f"{pressure:.6f}",
                "THROUGHPUT_OK_LOW_QUEUE_PRESSURE: completion throughput is "
                "near target but SQ/CQ/CID occupancy is far below the "
                "configured QD; use this row as closed-loop throughput, not "
                f"BaM raw QD-saturation calibration; {detail}",
            )
        return str(max_occupancy), f"{pressure:.6f}", "OK"
    if issued_target_ratio >= 0.80:
        return (
            str(max_occupancy),
            f"{pressure:.6f}",
            "ISSUE_RATE_OK_COMPLETION_DRAIN_GAP: producer issued near/above "
            "target, but storage completions did not drain in this row; use "
            "as a pressure/progress snapshot, not BaM raw QD-saturation "
            f"accuracy; {detail}",
        )
    if target_ratio < 0.80 and max_occupancy <= low_pressure_limit:
        return (
            str(max_occupancy),
            f"{pressure:.6f}",
            "LOW_QUEUE_PRESSURE: producer/control path did not keep SQ/CQ/CID busy; "
            "do not treat this row as storage-saturated calibration",
        )
    return str(max_occupancy), f"{pressure:.6f}", f"CHECK: {detail}"


@dataclass(frozen=True)
class Scenario:
    name: str
    suite: str
    artifact_source: str
    access_mode: str
    threads: int
    reads_per_thread: int
    passes: int
    active_ssds: int
    queue_pairs: int
    queue_depth: int
    record_bytes: int
    locality_pages: int
    cache_capacity: int
    storage_latency_cycles: int
    target_miops: float
    expected_effective_miops: float
    swarmio_service_units: int
    swarmio_sched_instances: int
    swarmio_dsa_peak_miops: float = 10.0
    swarmio_service_units_per_dsa: int = 4
    swarmio_sustained_efficiency: float = 0.966
    note: str = ""
    direct_io: bool = False
    direct_io_early_release: bool = False
    direct_io_async_depth: int = 1
    direct_io_producer_commands: int = 0
    direct_io_producer_residency: int = 1
    direct_io_batch_poll: bool = False
    direct_io_eager_sq: bool = False
    direct_io_poll_group_policy: str = "warp"
    direct_io_queue_policy: str = "bam_round_robin"
    write_allocate: int = 1
    partition_spread: str = "on"
    producer_mode: str = "bounded"
    producer_burst_loads: int = 4
    queue_mapping: str = "round_robin"
    data_mapping: str = "replicated"
    queue_pairs_per_ssd: int = 0
    mixed_write_percent: int = 50
    write_pattern: str = "ratio"
    min_drain_extra_cycle: int = 500_000
    system_profile: str = DEFAULT_SYSTEM_PROFILE
    ssd_latency_profile: str = DEFAULT_SSD_LATENCY_PROFILE
    storage_latency_provenance: str = "measured_profile"
    pcie_fabric_bytes_per_cycle: str = ""
    pcie_fabric_provenance: str = ""

    @property
    def logical_requests(self) -> int:
        return self.threads * self.reads_per_thread * self.passes

    @property
    def effective_queue_pairs_per_ssd(self) -> int:
        if self.queue_pairs_per_ssd > 0:
            return self.queue_pairs_per_ssd
        if self.queue_mapping == "per_ssd" and self.active_ssds > 0:
            return max(1, (self.queue_pairs + self.active_ssds - 1) // self.active_ssds)
        return self.queue_pairs

    @property
    def total_queue_pairs(self) -> int:
        if self.queue_mapping == "per_ssd":
            return self.effective_queue_pairs_per_ssd * self.active_ssds
        return self.queue_pairs


def smoke_scenarios() -> tuple[Scenario, ...]:
    return (
        Scenario(
            name="bam_direct_block_512b_q128_smoke",
            suite="bam-block-direct",
            artifact_source=(
                "BaM nvm-block-bench raw path: GPU threads produce NVMe "
                "commands directly, 512 B requests, queue_depth=1024, "
                "num_queues=128"
            ),
            access_mode="read",
            threads=1024,
            reads_per_thread=1,
            passes=1,
            active_ssds=1,
            queue_pairs=128,
            queue_depth=1024,
            record_bytes=512,
            locality_pages=8192,
            cache_capacity=8 * 1024 * 1024,
            storage_latency_cycles=DEFAULT_STORAGE_LATENCY_CYCLES,
            target_miops=5.1,
            expected_effective_miops=5.1,
            swarmio_service_units=4,
            swarmio_sched_instances=8,
            note="Raw storage-only calibration row; bypasses software DRAM-cache probe/fill.",
            direct_io=True,
        ),
        Scenario(
            name="bam_block_512b_q128_smoke",
            suite="bam-block",
            artifact_source=(
                "BaM nvm-block-bench --threads=262144 --page_size=512 "
                "--queue_depth=1024 --num_queues=128 --random=true"
            ),
            access_mode="read",
            threads=1024,
            reads_per_thread=1,
            passes=1,
            active_ssds=1,
            queue_pairs=128,
            queue_depth=1024,
            record_bytes=512,
            locality_pages=8192,
            cache_capacity=8 * 1024 * 1024,
            storage_latency_cycles=DEFAULT_STORAGE_LATENCY_CYCLES,
            target_miops=5.1,
            expected_effective_miops=5.1,
            swarmio_service_units=4,
            swarmio_sched_instances=8,
            note="Scaled direct block row; unique pages should mostly miss in the GIDS cache.",
        ),
        Scenario(
            name="bam_direct_4ssd_per_ssd_q128_512b_smoke",
            suite="bam-block-direct-multissd",
            artifact_source=(
                "BaM nvm-block-bench multi-controller shape: requests are "
                "round-robin distributed across SSDs, with a queue-pair set "
                "per SSD/controller"
            ),
            access_mode="read",
            threads=2048,
            reads_per_thread=1,
            passes=1,
            active_ssds=4,
            queue_pairs=512,
            queue_pairs_per_ssd=128,
            queue_mapping="per_ssd",
            data_mapping="replicated",
            queue_depth=1024,
            record_bytes=512,
            locality_pages=4096,
            cache_capacity=8 * 1024 * 1024,
            storage_latency_cycles=DEFAULT_STORAGE_LATENCY_CYCLES,
            target_miops=20.4,
            expected_effective_miops=20.4,
            swarmio_service_units=16,
            swarmio_sched_instances=8,
            note="Multi-SSD direct row: 4 SSDs, 128 queue pairs per SSD, replicated physical data segments.",
            direct_io=True,
            direct_io_queue_policy="bam_ctrl_round_robin",
        ),
        Scenario(
            name="bam_full_4ssd_per_ssd_q128_512b_smoke",
            suite="bam-block-full-multissd",
            artifact_source=(
                "BaM nvm-array/nvm-block full-path shape: GPU accesses a "
                "storage-backed array through the software DRAM cache, then "
                "misses are mapped onto per-SSD queue-pair groups"
            ),
            access_mode="read",
            threads=2048,
            reads_per_thread=1,
            passes=1,
            active_ssds=4,
            queue_pairs=512,
            queue_pairs_per_ssd=128,
            queue_mapping="per_ssd",
            data_mapping="replicated",
            queue_depth=1024,
            record_bytes=512,
            locality_pages=4096,
            cache_capacity=8 * 1024 * 1024,
            storage_latency_cycles=DEFAULT_STORAGE_LATENCY_CYCLES,
            target_miops=20.4,
            expected_effective_miops=20.4,
            swarmio_service_units=16,
            swarmio_sched_instances=8,
            note=(
                "Multi-SSD full GIDS row: software DRAM-cache miss path plus "
                "4 SSDs, 128 queue pairs per SSD, replicated physical data segments."
            ),
        ),
        Scenario(
            name="bam_same_page_coalesce_512b_smoke",
            suite="bam-cache-coalesce",
            artifact_source=(
                "BaM page-cache concurrent same-page miss: many GPU requests "
                "target one storage page and should coalesce behind one fill"
            ),
            access_mode="read",
            threads=1024,
            reads_per_thread=1,
            passes=1,
            active_ssds=1,
            queue_pairs=128,
            queue_depth=1024,
            record_bytes=512,
            locality_pages=1,
            cache_capacity=512,
            storage_latency_cycles=DEFAULT_STORAGE_LATENCY_CYCLES,
            target_miops=5.1,
            expected_effective_miops=5.1,
            swarmio_service_units=4,
            swarmio_sched_instances=8,
            note="Coalescing validation: expect 1024 accesses, one miss/storage read, many busy waiters.",
            partition_spread="off",
        ),
        Scenario(
            name="bam_array_cache_reuse_512b_smoke",
            suite="bam-array",
            artifact_source=(
                "BaM nvm-array-bench --threads=1048576 --page_size=512 "
                "--queue_depth=1024 --num_queues=128 --random=false"
            ),
            access_mode="read",
            threads=1024,
            reads_per_thread=4,
            passes=2,
            active_ssds=1,
            queue_pairs=128,
            queue_depth=1024,
            record_bytes=512,
            locality_pages=256,
            cache_capacity=256 * 512,
            storage_latency_cycles=DEFAULT_STORAGE_LATENCY_CYCLES,
            target_miops=5.1,
            expected_effective_miops=5.1,
            swarmio_service_units=4,
            swarmio_sched_instances=8,
            note="Scaled array-cache row; the second kernel pass should hit in the GIDS cache.",
        ),
        Scenario(
            name="bam_write_dirty_eviction_512b_smoke",
            suite="bam-writeback",
            artifact_source=(
                "BaM write-heavy cache pressure: storage-backed writes with a "
                "small software DRAM cache should force dirty victim writeback"
            ),
            access_mode="write",
            threads=512,
            reads_per_thread=2,
            passes=1,
            active_ssds=1,
            queue_pairs=128,
            queue_depth=1024,
            record_bytes=512,
            locality_pages=128,
            cache_capacity=8 * 512,
            storage_latency_cycles=DEFAULT_STORAGE_LATENCY_CYCLES,
            target_miops=5.1,
            expected_effective_miops=5.1,
            swarmio_service_units=4,
            swarmio_sched_instances=8,
            note="Dirty eviction/writeback pressure row; expect dirty_evictions and storage_writebacks.",
        ),
        Scenario(
            name="bam_mixed_queue_interference_512b_smoke",
            suite="bam-mixed",
            artifact_source=(
                "BaM mixed read/write pressure: read fills and dirty writebacks "
                "share SQ/CQ/CID/SwarmIO queues"
            ),
            access_mode="mixed",
            threads=512,
            reads_per_thread=2,
            passes=1,
            active_ssds=1,
            queue_pairs=128,
            queue_depth=1024,
            record_bytes=512,
            locality_pages=128,
            cache_capacity=16 * 512,
            storage_latency_cycles=DEFAULT_STORAGE_LATENCY_CYCLES,
            target_miops=5.1,
            expected_effective_miops=5.1,
            swarmio_service_units=4,
            swarmio_sched_instances=8,
            note="Mixed read/write interference row; checks fill plus writeback ordering counters.",
        ),
        Scenario(
            name="bam_mixed_burst_interference_512b_smoke",
            suite="bam-mixed",
            artifact_source=(
                "BaM mixed read/write pressure with bursty writes: queue and "
                "writeback interference should be more visible than an "
                "alternating pattern"
            ),
            access_mode="mixed",
            threads=512,
            reads_per_thread=2,
            passes=1,
            active_ssds=1,
            queue_pairs=128,
            queue_depth=1024,
            record_bytes=512,
            locality_pages=128,
            cache_capacity=16 * 512,
            storage_latency_cycles=DEFAULT_STORAGE_LATENCY_CYCLES,
            target_miops=5.1,
            expected_effective_miops=5.1,
            swarmio_service_units=4,
            swarmio_sched_instances=8,
            note="Burst mixed row; write clusters stress shared SQ/CQ/CID and dirty victim handling.",
            mixed_write_percent=75,
            write_pattern="burst",
        ),
        Scenario(
            name="bam_mixed_no_write_allocate_512b_smoke",
            suite="bam-mixed",
            artifact_source=(
                "BaM mixed read/write pressure with GIDS write allocate "
                "disabled, used to separate write allocation from queue "
                "interference"
            ),
            access_mode="mixed",
            threads=512,
            reads_per_thread=2,
            passes=1,
            active_ssds=1,
            queue_pairs=128,
            queue_depth=1024,
            record_bytes=512,
            locality_pages=128,
            cache_capacity=16 * 512,
            storage_latency_cycles=DEFAULT_STORAGE_LATENCY_CYCLES,
            target_miops=5.1,
            expected_effective_miops=5.1,
            swarmio_service_units=4,
            swarmio_sched_instances=8,
            note="No-write-allocate comparison row for mixed read/write ordering.",
            write_allocate=0,
            mixed_write_percent=50,
            write_pattern="ratio",
        ),
        Scenario(
            name="swarmio_direct_su4_target_10miops_512b_smoke",
            suite="swarmio-scale-direct",
            artifact_source=(
                "SwarmIO 4 service-unit raw nvm-block-bench calibration: "
                "512 B requests, queue_depth=1024"
            ),
            access_mode="read",
            threads=2048,
            reads_per_thread=1,
            passes=1,
            active_ssds=1,
            queue_pairs=128,
            queue_depth=1024,
            record_bytes=512,
            locality_pages=16384,
            cache_capacity=8 * 1024 * 1024,
            storage_latency_cycles=DEFAULT_STORAGE_LATENCY_CYCLES,
            target_miops=10.0,
            expected_effective_miops=9.66,
            swarmio_service_units=4,
            swarmio_sched_instances=8,
            note="Direct raw path for SU4 three-way comparison.",
            direct_io=True,
        ),
        Scenario(
            name="swarmio_su4_target_10miops_512b_smoke",
            suite="swarmio-scale",
            artifact_source=(
                "SwarmIO run_bam.sh / nvm-block-bench with 4 service units, "
                "512 B requests, queue_depth=1024"
            ),
            access_mode="read",
            threads=1024,
            reads_per_thread=1,
            passes=1,
            active_ssds=1,
            queue_pairs=128,
            queue_depth=1024,
            record_bytes=512,
            locality_pages=8192,
            cache_capacity=8 * 1024 * 1024,
            storage_latency_cycles=DEFAULT_STORAGE_LATENCY_CYCLES,
            target_miops=10.0,
            expected_effective_miops=9.66,
            swarmio_service_units=4,
            swarmio_sched_instances=8,
            note="One DSA-equivalent SwarmIO envelope: 4 service units.",
        ),
        Scenario(
            name="swarmio_direct_su8_target_20miops_512b_smoke",
            suite="swarmio-scale-direct",
            artifact_source=(
                "SwarmIO 8 service-unit raw nvm-block-bench calibration: "
                "512 B requests, queue_depth=1024"
            ),
            access_mode="read",
            threads=2048,
            reads_per_thread=1,
            passes=1,
            active_ssds=1,
            queue_pairs=128,
            queue_depth=1024,
            record_bytes=512,
            locality_pages=16384,
            cache_capacity=8 * 1024 * 1024,
            storage_latency_cycles=DEFAULT_STORAGE_LATENCY_CYCLES,
            target_miops=20.0,
            expected_effective_miops=19.32,
            swarmio_service_units=8,
            swarmio_sched_instances=8,
            note="Direct raw path for SU8 three-way comparison.",
            direct_io=True,
        ),
        Scenario(
            name="swarmio_su8_target_20miops_512b_smoke",
            suite="swarmio-scale",
            artifact_source=(
                "SwarmIO run_bam.sh / nvm-block-bench with 8 service units, "
                "512 B requests, queue_depth=1024"
            ),
            access_mode="read",
            threads=1024,
            reads_per_thread=1,
            passes=1,
            active_ssds=1,
            queue_pairs=128,
            queue_depth=1024,
            record_bytes=512,
            locality_pages=8192,
            cache_capacity=8 * 1024 * 1024,
            storage_latency_cycles=DEFAULT_STORAGE_LATENCY_CYCLES,
            target_miops=20.0,
            expected_effective_miops=19.32,
            swarmio_service_units=8,
            swarmio_sched_instances=8,
            note="Two DSA-equivalent SwarmIO envelope: 8 service units.",
        ),
        Scenario(
            name="swarmio_direct_su16_target_40miops_512b_smoke",
            suite="swarmio-scale-direct",
            artifact_source=(
                "SwarmIO 16 service-unit raw nvm-block-bench calibration: "
                "512 B requests, queue_depth=1024"
            ),
            access_mode="read",
            threads=2048,
            reads_per_thread=1,
            passes=1,
            active_ssds=1,
            queue_pairs=128,
            queue_depth=1024,
            record_bytes=512,
            locality_pages=16384,
            cache_capacity=8 * 1024 * 1024,
            storage_latency_cycles=DEFAULT_STORAGE_LATENCY_CYCLES,
            target_miops=40.0,
            expected_effective_miops=38.64,
            swarmio_service_units=16,
            swarmio_sched_instances=8,
            note="Direct raw storage-only calibration for separating SwarmIO envelope from full GIDS overhead.",
            direct_io=True,
        ),
        Scenario(
            name="swarmio_su16_target_40miops_512b_smoke",
            suite="swarmio-scale",
            artifact_source=(
                "SwarmIO paper 40 MIOPS target shape: 16 service units, "
                "512 B requests, queue_depth=1024"
            ),
            access_mode="read",
            threads=1024,
            reads_per_thread=1,
            passes=1,
            active_ssds=1,
            queue_pairs=128,
            queue_depth=1024,
            record_bytes=512,
            locality_pages=8192,
            cache_capacity=8 * 1024 * 1024,
            storage_latency_cycles=DEFAULT_STORAGE_LATENCY_CYCLES,
            target_miops=40.0,
            expected_effective_miops=38.64,
            swarmio_service_units=16,
            swarmio_sched_instances=8,
            note="Four DSA-equivalent SwarmIO envelope: 16 service units.",
        ),
    )


def full_scenarios() -> tuple[Scenario, ...]:
    """Return artifact-scale commands for documentation/dry-run use.

    These rows are intentionally not the default because full AccelSim execution
    with hundreds of thousands of GPU threads can be very slow.
    """

    return (
        Scenario(
            name="bam_block_512b_q128_full",
            suite="bam-block",
            artifact_source=(
                "BaM nvm-block-bench --threads=262144 --page_size=512 "
                "--queue_depth=1024 --num_queues=128 --random=true"
            ),
            access_mode="read",
            threads=262144,
            reads_per_thread=1,
            passes=1,
            active_ssds=1,
            queue_pairs=128,
            queue_depth=1024,
            record_bytes=512,
            locality_pages=262144,
            cache_capacity=512 * 1024 * 1024,
            storage_latency_cycles=DEFAULT_STORAGE_LATENCY_CYCLES,
            target_miops=5.1,
            expected_effective_miops=5.1,
            swarmio_service_units=4,
            swarmio_sched_instances=8,
            note="Artifact-size BaM direct block row.",
        ),
        Scenario(
            name="bam_array_512b_q128_full",
            suite="bam-array",
            artifact_source=(
                "BaM nvm-array-bench --threads=1048576 --page_size=512 "
                "--queue_depth=1024 --num_queues=128 --random=false"
            ),
            access_mode="read",
            threads=1048576,
            reads_per_thread=1,
            passes=1,
            active_ssds=1,
            queue_pairs=128,
            queue_depth=1024,
            record_bytes=512,
            locality_pages=1048576,
            cache_capacity=512 * 1024 * 1024,
            storage_latency_cycles=DEFAULT_STORAGE_LATENCY_CYCLES,
            target_miops=5.1,
            expected_effective_miops=5.1,
            swarmio_service_units=4,
            swarmio_sched_instances=8,
            note="Artifact-size BaM array row; use only for long validation.",
        ),
    )


def persistent_scenarios() -> tuple[Scenario, ...]:
    """Return BaM nvm-block-bench-like persistent producer rows.

    These rows keep one kernel launch active while each GPU thread produces
    multiple contiguous request-id waves. This is closer to BaM's raw
    nvm-block-bench pressure than the bounded one-touch rows because every
    iteration exposes a full wave of queue-pair-distributed requests before
    the next per-thread request is issued.
    """

    rows: list[Scenario] = []
    for service_units, target_miops, sustained in (
        (4, 10.0, 9.66),
        (8, 20.0, 19.32),
        (16, 40.0, 38.64),
    ):
        suffix = f"su{service_units}_target_{int(target_miops)}miops_512b"
        common = dict(
            access_mode="read",
            threads=1024,
            reads_per_thread=2,
            passes=1,
            active_ssds=1,
            queue_pairs=128,
            queue_depth=1024,
            record_bytes=512,
            locality_pages=16384,
            cache_capacity=8 * 1024 * 1024,
            storage_latency_cycles=DEFAULT_STORAGE_LATENCY_CYCLES,
            target_miops=target_miops,
            expected_effective_miops=sustained,
            swarmio_service_units=service_units,
            swarmio_sched_instances=8,
            producer_mode="persistent",
        )
        rows.append(
            Scenario(
                name=f"swarmio_direct_persistent_{suffix}_smoke",
                suite="swarmio-persistent-direct",
                artifact_source=(
                    "BaM nvm-block-bench-like persistent producer through "
                    f"SwarmIO {service_units} service units, direct raw mode"
                ),
                note=(
                    "Persistent direct raw producer; software DRAM-cache "
                    "probe/fill is bypassed but SQ/CQ/CID/polling remain."
                ),
                direct_io=True,
                direct_io_producer_residency=32,
                direct_io_queue_policy="bam_ctrl_round_robin",
                **common,
            )
        )
        rows.append(
            Scenario(
                name=f"swarmio_full_persistent_{suffix}_smoke",
                suite="swarmio-persistent-full",
                artifact_source=(
                    "BaM nvm-block-bench-like persistent producer through "
                    f"SwarmIO {service_units} service units, full GIDS path"
                ),
                note=(
                    "Persistent full GIDS producer; includes page-cache "
                    "probe, SQ/CQ/CID, storage service, and HBM fill."
                ),
                **common,
            )
        )
    return tuple(rows)


def saturation_scenarios() -> tuple[Scenario, ...]:
    """Return independent-load producer rows for queue saturation probes."""

    rows: list[Scenario] = []
    for service_units, target_miops, sustained in (
        (4, 10.0, 9.66),
        (16, 40.0, 38.64),
    ):
        suffix = f"su{service_units}_target_{int(target_miops)}miops_512b"
        common = dict(
            access_mode="read",
            threads=1024,
            reads_per_thread=4,
            passes=1,
            active_ssds=1,
            queue_pairs=128,
            queue_depth=1024,
            record_bytes=512,
            locality_pages=16384,
            cache_capacity=8 * 1024 * 1024,
            storage_latency_cycles=DEFAULT_STORAGE_LATENCY_CYCLES,
            target_miops=target_miops,
            expected_effective_miops=sustained,
            swarmio_service_units=service_units,
            swarmio_sched_instances=8,
            producer_mode="persistent_burst",
        )
        rows.append(
            Scenario(
                name=f"swarmio_direct_burst_{suffix}_smoke",
                suite="swarmio-saturation-direct",
                artifact_source=(
                    "BaM nvm-block-bench-like independent-load burst producer "
                    f"through SwarmIO {service_units} service units, direct raw mode"
                ),
                note=(
                    "Burst direct raw producer; each thread issues independent "
                    "read loads before consuming results so the GIDS queue path "
                    "can build higher occupancy."
                ),
                direct_io=True,
                direct_io_early_release=True,
                direct_io_producer_residency=32,
                direct_io_queue_policy="bam_ctrl_round_robin",
                **common,
            )
        )
        rows.append(
            Scenario(
                name=f"swarmio_full_burst_{suffix}_smoke",
                suite="swarmio-saturation-full",
                artifact_source=(
                    "BaM nvm-array-like independent-load burst producer through "
                    f"SwarmIO {service_units} service units, full GIDS path"
                ),
                note=(
                    "Burst full GIDS producer; keeps software DRAM-cache and "
                    "cache-slot replay enabled while trying to expose more "
                    "independent outstanding storage-backed loads."
                ),
                **common,
            )
        )
    return tuple(rows)


def iodepth_scenarios() -> tuple[Scenario, ...]:
    """Return BaM iodepth-block-like direct raw async producer rows."""

    rows: list[Scenario] = []
    for service_units, target_miops, sustained in (
        (4, 10.0, 9.66),
        (8, 20.0, 19.32),
        (16, 40.0, 38.64),
    ):
        suffix = f"su{service_units}_target_{int(target_miops)}miops_512b"
        common = dict(
            access_mode="read",
            threads=1024,
            reads_per_thread=1,
            passes=1,
            active_ssds=1,
            queue_pairs=128,
            queue_depth=1024,
            record_bytes=512,
            locality_pages=16384,
            cache_capacity=8 * 1024 * 1024,
            storage_latency_cycles=DEFAULT_STORAGE_LATENCY_CYCLES,
            target_miops=target_miops,
            expected_effective_miops=sustained,
            swarmio_service_units=service_units,
            swarmio_sched_instances=8,
            producer_mode="persistent",
            min_drain_extra_cycle=2_000_000,
        )
        for reqs in (1, 4):
            rows.append(
                Scenario(
                    name=f"swarmio_direct_iodepth{reqs}_{suffix}_smoke",
                    suite=(
                        "swarmio-iodepth-direct"
                        if reqs == 1
                        else "swarmio-iodepth-direct-variant"
                    ),
                    artifact_source=(
                        "BaM iodepth-block-like raw producer: each GPU "
                        f"producer enqueues {reqs} async NVMe command"
                        f"{'s' if reqs != 1 else ''} before the poll loop, "
                        f"through SwarmIO {service_units} service units. "
                        "The baseline row matches benchmark.sh --reqs=1; "
                        "larger reqs rows are batch-depth variants."
                    ),
                    note=(
                        "Direct raw async-depth calibration; bypasses software "
                        "DRAM-cache probe/fill and models BaM "
                        "access_data_async + poll_async style command "
                        "batching."
                    ),
                    direct_io=True,
                    direct_io_async_depth=reqs,
                    direct_io_producer_residency=32,
                    direct_io_batch_poll=True,
                    direct_io_poll_group_policy="virtual_warp",
                    direct_io_queue_policy="bam_ctrl_sm",
                    **common,
                )
            )
    rows.append(
        Scenario(
            name="swarmio_direct_iodepth4_4ssd_mapping_512b_smoke",
            suite="swarmio-iodepth-direct-multissd",
            artifact_source=(
                "BaM iodepth-block multi-controller mapping smoke: "
                "ctrl = smid % n_ctrls, then per-controller queue_counter "
                "selects a queue pair."
            ),
            note=(
                "Compact multi-SSD direct iodepth mapping row. It uses one "
                "logical producer per AccelSim storage touch so controller/QP "
                "selection can be inspected without artifact-scale runtime."
            ),
            access_mode="read",
            threads=1024,
            reads_per_thread=1,
            passes=1,
            active_ssds=4,
            queue_pairs=16,
            queue_pairs_per_ssd=4,
            queue_mapping="per_ssd",
            data_mapping="replicated",
            queue_depth=1024,
            record_bytes=512,
            locality_pages=16384,
            cache_capacity=8 * 1024 * 1024,
            storage_latency_cycles=DEFAULT_STORAGE_LATENCY_CYCLES,
            target_miops=40.0,
            expected_effective_miops=38.64,
            swarmio_service_units=16,
            swarmio_sched_instances=8,
            producer_mode="persistent",
            min_drain_extra_cycle=2_000_000,
            direct_io=True,
            direct_io_async_depth=4,
            direct_io_producer_residency=1,
            direct_io_batch_poll=True,
            direct_io_poll_group_policy="virtual_warp",
            direct_io_queue_policy="bam_ctrl_sm",
        )
    )
    return tuple(rows)


def scenario_map(profile: str) -> dict[str, Scenario]:
    if profile == "smoke":
        scenarios = smoke_scenarios()
    elif profile == "persistent":
        scenarios = persistent_scenarios()
    elif profile == "saturation":
        scenarios = saturation_scenarios()
    elif profile == "iodepth":
        scenarios = iodepth_scenarios()
    else:
        scenarios = full_scenarios()
    return {scenario.name: scenario for scenario in scenarios}


def scaled_scenario(
    scenario: Scenario,
    reads_per_thread_scale: int,
    threads_scale_divisor: int,
    scale_queue_pairs_with_threads: bool,
) -> Scenario:
    if (
        reads_per_thread_scale <= 1
        and threads_scale_divisor <= 1
        and not scale_queue_pairs_with_threads
    ):
        return scenario
    reads_per_thread = (
        scenario.reads_per_thread * reads_per_thread_scale
        if reads_per_thread_scale > 1
        else scenario.reads_per_thread
    )
    threads = (
        max(1, scenario.threads // threads_scale_divisor)
        if threads_scale_divisor > 1
        else scenario.threads
    )
    logical_requests = threads * reads_per_thread * scenario.passes
    note_parts = [scenario.note]
    if reads_per_thread_scale > 1:
        note_parts.append(
            f"Request count scaled by {reads_per_thread_scale}x for long-run validation."
        )
    if threads_scale_divisor > 1:
        note_parts.append(
            f"Thread count divided by {threads_scale_divisor}x for deterministic tiny validation."
        )
    queue_pairs = scenario.queue_pairs
    queue_pairs_per_ssd = scenario.queue_pairs_per_ssd
    if scale_queue_pairs_with_threads and threads_scale_divisor > 1:
        queue_pairs = max(1, scenario.queue_pairs // threads_scale_divisor)
        if scenario.queue_pairs_per_ssd > 0:
            queue_pairs_per_ssd = max(
                1, scenario.queue_pairs_per_ssd // threads_scale_divisor
            )
        note_parts.append(
            "Queue-pair count divided by the same factor to preserve "
            "artifact-like producer-per-QP pressure."
        )
    locality_pages = scenario.locality_pages
    if reads_per_thread_scale > 1 and scenario.suite != "bam-cache-coalesce":
        locality_pages = max(scenario.locality_pages, logical_requests)
    return replace(
        scenario,
        threads=threads,
        reads_per_thread=reads_per_thread,
        queue_pairs=queue_pairs,
        queue_pairs_per_ssd=queue_pairs_per_ssd,
        locality_pages=locality_pages,
        note=" ".join(part for part in note_parts if part),
    )


def runner_command(
    scenario: Scenario,
    args: argparse.Namespace,
    out_dir: Path,
    storage_backend_model: str,
) -> list[str]:
    dram_cache_native_req_bytes = resolve_dram_cache_native_req_bytes(scenario, args)
    sq_depth, cq_depth, cid_count = resolve_gids_queue_depths(scenario, args)
    drain_extra_cycle = (
        0
        if args.drain_extra_cycle == 0
        else max(args.drain_extra_cycle, scenario.min_drain_extra_cycle)
    )
    effective_direct_io_eager_sq = (
        scenario.direct_io_eager_sq or scenario.direct_io_batch_poll
    )

    cmd = [
        sys.executable,
        str(RUNNER),
        "--backend",
        "gids",
        "--gids-base-backend",
        "native",
        "--manifest",
        str(args.manifest),
        "--benchmarks",
        args.benchmark,
        "--latencies",
        str(scenario.storage_latency_cycles),
        "--queue-limits",
        str(scenario.queue_depth),
        "--config-variant",
        args.config_variant,
        "--gpgpusim-config",
        str(args.gpgpusim_config),
        "--max-cycle",
        str(args.max_cycle),
        "--completion-driven-gids-drain",
        "on",
        "--gids-completion-drain-max-extra-cycle",
        str(drain_extra_cycle),
        "--timeout",
        str(args.timeout),
        "--timeout-signal",
        args.timeout_signal,
        "--jobs",
        "1",
        "--summary-check-mode",
        "bounded",
        "--summary-check-fail-on",
        "never",
        "--summary-check-expected-partitions",
        "none",
        "--core-granularity-profile",
        "off",
        "--gids-storage-window-file",
        "auto",
        "--gids-storage-window-fallback",
        "none",
        "--gids-page-size",
        str(scenario.record_bytes),
        "--gids-cache-capacity",
        str(scenario.cache_capacity),
        "--gids-num-queues",
        str(scenario.total_queue_pairs),
        "--gids-sq-depth",
        str(sq_depth),
        "--gids-cq-depth",
        str(cq_depth),
        "--gids-cid-count",
        str(cid_count),
        "--gids-cache-metadata-bytes",
        "64",
        "--gids-cache-replacement",
        "clock",
        "--gids-write-allocate",
        str(scenario.write_allocate),
        "--gids-direct-io-mode",
        "1" if scenario.direct_io else "0",
        "--gids-intercept-path",
        args.gids_intercept_path,
        "--gids-completion-path",
        args.gids_completion_path,
        "--gids-micro-op-stream-policy",
        args.gids_micro_op_stream_policy,
        "--gids-dram-cache-path",
        "native",
        "--gids-dram-cache-native-req-bytes",
        str(dram_cache_native_req_bytes),
        "--gids-dram-cache-queue-depth",
        str(scenario.queue_depth),
        "--gids-control-path",
        "native",
        "--gids-control-native-req-bytes",
        "32",
        "--gids-target-miops",
        f"{scenario.target_miops:.6f}",
        "--gids-target-partitions",
        str(args.target_partitions),
        "--gids-target-unit-bytes",
        str(scenario.record_bytes),
        "--gids-storage-backend-model",
        storage_backend_model,
        "--gids-sched-instances",
        str(scenario.swarmio_sched_instances),
        "--gids-swarmio-io-unit-bytes",
        str(scenario.record_bytes),
        "--gids-swarmio-service-units",
        str(scenario.swarmio_service_units),
        "--gids-swarmio-workers-per-service-unit",
        "1",
        "--gids-swarmio-worker-queue-size",
        str(args.gids_swarmio_worker_queue_size),
        "--gids-swarmio-commit-queue-size",
        "0",
        "--gids-swarmio-dsa-peak-miops",
        f"{scenario.swarmio_dsa_peak_miops:.6f}",
        "--gids-swarmio-service-units-per-dsa",
        str(scenario.swarmio_service_units_per_dsa),
        "--gids-swarmio-sustained-efficiency",
        f"{scenario.swarmio_sustained_efficiency:.6f}",
        "--gids-sq-doorbell-cycles",
        "2",
        "--gids-cq-poll-cycles",
        "3",
        "--gids-pcie-fabric-bytes-per-cycle",
        str(args.gids_pcie_fabric_bytes_per_cycle),
        "--gids-pcie-fabric-base-cycles",
        str(args.gids_pcie_fabric_base_cycles),
        "--gids-pcie-fabric-g2d-lanes",
        str(args.gids_pcie_fabric_g2d_lanes),
        "--gids-pcie-fabric-d2g-lanes",
        str(args.gids_pcie_fabric_d2g_lanes),
        "--gids-pcie-fabric-mmio-lanes",
        str(args.gids_pcie_fabric_mmio_lanes),
        "--extra-env",
        f"GIDS_SCADA_MODE={scenario.access_mode}",
        "--extra-env",
        f"GIDS_SCADA_THREADS={scenario.threads}",
        "--extra-env",
        f"GIDS_SCADA_READS_PER_THREAD={scenario.reads_per_thread}",
        "--extra-env",
        f"GIDS_SCADA_PASSES={scenario.passes}",
        "--extra-env",
        f"GIDS_SCADA_ACTIVE_SSDS={scenario.active_ssds}",
        "--extra-env",
        f"GIDS_ACTIVE_SSDS={scenario.active_ssds}",
        "--extra-env",
        f"GIDS_NUM_CONTROLLERS={scenario.active_ssds}",
        "--extra-env",
        f"GIDS_SCADA_QUEUE_PAIRS={scenario.total_queue_pairs}",
        "--extra-env",
        f"GIDS_SCADA_QUEUE_PAIRS_PER_SSD={scenario.effective_queue_pairs_per_ssd}",
        "--extra-env",
        f"GIDS_QUEUE_PAIRS_PER_SSD={scenario.effective_queue_pairs_per_ssd}",
        "--extra-env",
        f"GIDS_SCADA_RECORD_BYTES={scenario.record_bytes}",
        "--extra-env",
        f"GIDS_SCADA_LOCALITY_PAGES={scenario.locality_pages}",
        "--extra-env",
        f"GIDS_SCADA_PARTITION_SPREAD={scenario.partition_spread}",
        "--extra-env",
        f"GIDS_SCADA_PRODUCER_MODE={scenario.producer_mode}",
        "--extra-env",
        f"GIDS_SCADA_BURST_LOADS={max(1, scenario.producer_burst_loads)}",
        "--extra-env",
        f"GIDS_SCADA_QUEUE_MAPPING={scenario.queue_mapping}",
        "--extra-env",
        f"GIDS_SCADA_DATA_MAPPING={scenario.data_mapping}",
        "--extra-env",
        "GIDS_STORAGE_QUEUE_MAPPING=ssd_data_mapping",
        "--extra-env",
        f"GIDS_STORAGE_DATA_MAPPING={scenario.data_mapping}",
        "--extra-env",
        f"GIDS_STORAGE_PAGES_PER_SSD={scenario.locality_pages}",
        "--extra-env",
        f"GIDS_SCADA_MIXED_WRITE_PERCENT={scenario.mixed_write_percent}",
        "--extra-env",
        f"GIDS_SCADA_WRITE_PATTERN={scenario.write_pattern}",
        "--extra-env",
        "GIDS_DIRECT_IO_EARLY_SHADER_RELEASE="
        f"{1 if scenario.direct_io_early_release else 0}",
        "--extra-env",
        f"GIDS_DIRECT_IO_ASYNC_DEPTH={max(1, scenario.direct_io_async_depth)}",
        "--extra-env",
        "GIDS_DIRECT_IO_PRODUCER_COMMANDS="
        f"{max(0, scenario.direct_io_producer_commands)}",
        "--extra-env",
        "GIDS_DIRECT_IO_PRODUCER_RESIDENCY="
        f"{max(1, scenario.direct_io_producer_residency)}",
        "--extra-env",
        f"GIDS_DIRECT_IO_BATCH_POLL={1 if scenario.direct_io_batch_poll else 0}",
        "--extra-env",
        f"GIDS_DIRECT_IO_EAGER_SQ={1 if effective_direct_io_eager_sq else 0}",
        "--extra-env",
        f"GIDS_DIRECT_IO_POLL_GROUP_POLICY={scenario.direct_io_poll_group_policy}",
        "--extra-env",
        f"GIDS_DIRECT_IO_QUEUE_POLICY={scenario.direct_io_queue_policy}",
        "--extra-env",
        f"GIDS_DIRECT_IO_DRAIN_MODE={args.direct_io_drain_mode}",
        "--extra-env",
        "GIDS_POLL_ASYNC_EXPLICIT_STAGES="
        f"{1 if args.poll_async_explicit_stages == 'on' else 0}",
        "--out-dir",
        str(out_dir),
    ]
    if args.config_overrides:
        cmd.extend(["--config-overrides", args.config_overrides])
    if args.disable_l2:
        cmd.extend(["--l2-cache-config", "none"])
    elif args.a100_l2_8mb:
        cmd.append("--a100-l2-8mb")
    if args.summarize_only:
        cmd.append("--summarize-only")
    return cmd


def read_summary(path: Path) -> dict[str, str]:
    with path.open(newline="") as csv_file:
        rows = list(csv.DictReader(csv_file))
    if not rows:
        return {}
    return rows[0]


def load_runner_helpers():
    global _RUNNER_HELPERS
    if _RUNNER_HELPERS is not None:
        return _RUNNER_HELPERS
    spec = importlib.util.spec_from_file_location(
        "gids_run_fixed_backend_matrix_helpers", RUNNER
    )
    if spec is None or spec.loader is None:
        raise RuntimeError(f"failed to load {RUNNER}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    _RUNNER_HELPERS = module
    return module


def refresh_summary_from_stdout(
    summary_path: Path, row: dict[str, str]
) -> dict[str, str]:
    stdout_text = row.get("stdout", "")
    if not stdout_text:
        return row
    stdout_path = Path(stdout_text)
    if not stdout_path.exists():
        return row
    helpers = load_runner_helpers()
    refreshed: dict[str, str | int | float] = dict(row)
    stdout = stdout_path.read_text(encoding="utf-8", errors="replace")
    refreshed.update(helpers.extract_gids_partition_stats(stdout))
    refreshed.update(helpers.derive_analysis_stats(refreshed))
    run_dir = stdout_path.parent
    helpers.write_analysis_logs(run_dir, refreshed)
    write_rows(summary_path, [refreshed])
    return {key: str(value) for key, value in refreshed.items()}


def summarize_row(
    scenario: Scenario,
    runner_out_dir: Path,
    runner_exit: int,
    command: list[str],
    storage_backend_model: str,
    micro_op_stream_policy: str,
    direct_io_drain_mode: str,
    dram_cache_native_req_bytes: int,
    dram_cache_granularity_source: str,
    sq_depth: int,
    cq_depth: int,
    cid_count: int,
) -> dict[str, str]:
    summary_path = runner_out_dir / "summary.csv"
    row = read_summary(summary_path) if summary_path.exists() else {}
    if row:
        row = refresh_summary_from_stdout(summary_path, row)
    core_mhz = as_float(row.get("accelsim_core_freq_mhz"), 0.0)
    sim_cycles = as_float(row.get("tot_sim_cycles") or row.get("sim_cycles"), 0.0)
    final_stats_flag = row.get("final_sim_stats_present", "")
    has_final_stats = sim_cycles > 0.0 and (
        final_stats_flag == "" or as_int(final_stats_flag) > 0
    )
    has_gids_stats = (
        as_int(row.get("gids_runtime_stats_present"), 0) > 0
        or as_int(row.get("gids_total_accesses"), 0) > 0
        or as_int(row.get("gids_total_storage_read_requests"), 0) > 0
        or as_int(row.get("gids_total_direct_io_read_requests"), 0) > 0
        or as_int(row.get("gids_total_control_memory_requests"), 0) > 0
    )
    raw_status = row.get("status", "NO_SUMMARY")
    status = raw_status
    if row and not has_final_stats and not has_gids_stats:
        status = f"{raw_status}_NO_FINAL_STATS_NO_GIDS_STATS"
    elif row and not has_final_stats:
        status = f"{raw_status}_NO_FINAL_STATS"
    elif row and raw_status.startswith("TIMEBOX") and not has_gids_stats:
        status = f"{raw_status}_NO_GIDS_STATS"
    sim_us = sim_cycles / core_mhz if core_mhz > 0.0 else 0.0
    counter_stats_ready = has_final_stats or has_gids_stats
    accesses = as_int(row.get("gids_total_accesses")) if counter_stats_ready else 0
    misses = as_int(row.get("gids_total_misses")) if counter_stats_ready else 0
    busy_waits = (
        as_int(row.get("gids_total_busy_waits")) if counter_stats_ready else 0
    )
    storage_reads = (
        as_int(row.get("gids_total_storage_read_requests"))
        if counter_stats_ready
        else 0
    )
    writebacks = (
        as_int(row.get("gids_total_storage_writeback_requests"))
        if counter_stats_ready
        else 0
    )
    writeback_latency_cycles = (
        as_int(row.get("gids_total_writeback_latency_cycles"))
        if counter_stats_ready
        else 0
    )
    direct_reads = (
        as_int(row.get("gids_total_direct_io_read_requests"))
        if counter_stats_ready
        else 0
    )
    direct_writes = (
        as_int(row.get("gids_total_direct_io_write_requests"))
        if counter_stats_ready
        else 0
    )
    direct_completions = (
        as_int(row.get("gids_total_direct_io_completions"))
        if counter_stats_ready
        else 0
    )
    direct_active_lanes = (
        as_int(row.get("gids_total_direct_io_active_lanes"))
        if counter_stats_ready
        else 0
    )
    direct_max_active_lanes = (
        as_int(row.get("gids_total_direct_io_max_active_lanes"))
        if counter_stats_ready
        else 0
    )
    direct_logical_producers_started = (
        as_int(row.get("gids_total_direct_io_logical_producers_started"))
        if counter_stats_ready
        else 0
    )
    direct_max_producer_residency = (
        as_int(row.get("gids_max_direct_io_producer_residency"))
        if counter_stats_ready
        else 0
    )
    direct_resident_producers_completed = (
        as_int(row.get("gids_total_direct_io_resident_producers_completed"))
        if counter_stats_ready
        else 0
    )
    direct_resident_completion_cycles = (
        as_int(row.get("gids_total_direct_io_resident_completion_cycles"))
        if counter_stats_ready
        else 0
    )
    direct_resident_completion_max_cycles = (
        as_int(row.get("gids_max_direct_io_resident_completion_cycles"))
        if counter_stats_ready
        else 0
    )
    direct_producers_started = (
        as_int(row.get("gids_total_direct_io_producers_started"))
        if counter_stats_ready
        else 0
    )
    direct_producer_commands_configured = (
        as_int(row.get("gids_total_direct_io_producer_commands_configured"))
        if counter_stats_ready
        else 0
    )
    direct_producer_commands_issued = (
        as_int(row.get("gids_total_direct_io_producer_commands_issued"))
        if counter_stats_ready
        else 0
    )
    direct_producer_quiesce_events = (
        as_int(row.get("gids_total_direct_io_producer_quiesce_events"))
        if counter_stats_ready
        else 0
    )
    direct_producer_quiesced_commands = (
        as_int(row.get("gids_total_direct_io_producer_quiesced_commands"))
        if counter_stats_ready
        else 0
    )
    direct_max_pending_producers = (
        as_int(row.get("gids_max_direct_io_pending_producers"))
        if counter_stats_ready
        else 0
    )
    direct_refill_attempts = (
        as_int(row.get("gids_total_direct_io_producer_refill_attempts"))
        if counter_stats_ready
        else 0
    )
    direct_refill_successes = (
        as_int(row.get("gids_total_direct_io_producer_refill_successes"))
        if counter_stats_ready
        else 0
    )
    direct_queue_binding_events = (
        as_int(row.get("gids_total_direct_io_queue_binding_events"))
        if counter_stats_ready
        else 0
    )
    direct_queue_binding_reuses = (
        as_int(row.get("gids_total_direct_io_queue_binding_reuses"))
        if counter_stats_ready
        else 0
    )
    direct_inflight_commands_max = (
        as_int(row.get("gids_max_direct_io_inflight_commands"))
        if counter_stats_ready
        else 0
    )
    direct_refill_after_completion_events = (
        as_int(row.get("gids_total_direct_io_refill_after_completion_events"))
        if counter_stats_ready
        else 0
    )
    direct_refill_after_completion_cycles = (
        as_int(row.get("gids_total_direct_io_refill_after_completion_cycles"))
        if counter_stats_ready
        else 0
    )
    direct_refill_after_completion_max_cycles = (
        as_int(row.get("gids_max_direct_io_refill_after_completion_cycles"))
        if counter_stats_ready
        else 0
    )
    direct_async_depth_waits = (
        as_int(row.get("gids_total_direct_io_producer_async_depth_waits"))
        if counter_stats_ready
        else 0
    )
    direct_dispatch_waits = (
        as_int(row.get("gids_total_direct_io_producer_dispatch_waits"))
        if counter_stats_ready
        else 0
    )
    direct_dormant_wait_events = (
        as_int(row.get("gids_total_direct_io_producer_dormant_wait_events"))
        if counter_stats_ready
        else 0
    )
    direct_dormant_wakeups = (
        as_int(row.get("gids_total_direct_io_producer_dormant_wakeups"))
        if counter_stats_ready
        else 0
    )
    direct_dormant_wait_cycles = (
        as_int(row.get("gids_total_direct_io_producer_dormant_wait_cycles"))
        if counter_stats_ready
        else 0
    )
    direct_resident_hol_skips = (
        as_int(row.get("gids_total_direct_io_producer_resident_hol_skips"))
        if counter_stats_ready
        else 0
    )
    direct_dormant_producers = (
        as_int(row.get("gids_total_direct_io_dormant_producers"))
        if counter_stats_ready
        else 0
    )
    direct_max_dormant_producers = (
        as_int(row.get("gids_max_direct_io_dormant_producers"))
        if counter_stats_ready
        else 0
    )
    direct_control_dep_waits = (
        as_int(row.get("gids_total_direct_io_producer_control_dep_waits"))
        if counter_stats_ready
        else 0
    )
    direct_control_dep_wait_cycles = (
        as_int(row.get("gids_total_direct_io_producer_control_dep_wait_cycles"))
        if counter_stats_ready
        else 0
    )
    direct_blocked_storage_queue = (
        as_int(row.get("gids_total_direct_io_producer_blocked_storage_queue"))
        if counter_stats_ready
        else 0
    )
    direct_blocked_worker_queue = (
        as_int(row.get("gids_total_direct_io_producer_blocked_worker_queue"))
        if counter_stats_ready
        else 0
    )
    direct_blocked_sq = (
        as_int(row.get("gids_total_direct_io_producer_blocked_sq"))
        if counter_stats_ready
        else 0
    )
    direct_blocked_cq = (
        as_int(row.get("gids_total_direct_io_producer_blocked_cq"))
        if counter_stats_ready
        else 0
    )
    direct_blocked_cid = (
        as_int(row.get("gids_total_direct_io_producer_blocked_cid"))
        if counter_stats_ready
        else 0
    )
    direct_blocked_invalid = (
        as_int(row.get("gids_total_direct_io_producer_blocked_invalid"))
        if counter_stats_ready
        else 0
    )
    direct_burst_precheck_commands = (
        as_int(row.get("gids_total_direct_io_burst_precheck_commands"))
        if counter_stats_ready
        else 0
    )
    direct_burst_precheck_blocks = (
        as_int(row.get("gids_total_direct_io_burst_precheck_blocks"))
        if counter_stats_ready
        else 0
    )
    direct_burst_precheck_blocked_commands = (
        as_int(row.get("gids_total_direct_io_burst_precheck_blocked_commands"))
        if counter_stats_ready
        else 0
    )
    direct_pending_commands = (
        as_int(row.get("gids_total_direct_io_pending_commands"))
        if counter_stats_ready
        else 0
    )
    direct_pending_commands_max = (
        as_int(row.get("gids_max_direct_io_pending_commands"))
        if counter_stats_ready
        else 0
    )
    direct_queue_sample_cycles = (
        as_int(row.get("gids_total_direct_io_queue_sample_cycles"))
        if counter_stats_ready
        else 0
    )
    direct_sq_occupancy_sample_sum = (
        as_float(row.get("gids_total_direct_io_sq_occupancy_sample_sum"), 0.0)
        if counter_stats_ready
        else 0.0
    )
    direct_cq_occupancy_sample_sum = (
        as_float(row.get("gids_total_direct_io_cq_occupancy_sample_sum"), 0.0)
        if counter_stats_ready
        else 0.0
    )
    direct_cid_occupancy_sample_sum = (
        as_float(row.get("gids_total_direct_io_cid_occupancy_sample_sum"), 0.0)
        if counter_stats_ready
        else 0.0
    )
    direct_pending_commands_sample_sum = (
        as_float(row.get("gids_total_direct_io_pending_commands_sample_sum"), 0.0)
        if counter_stats_ready
        else 0.0
    )
    direct_producer_inflight_sample_sum = (
        as_float(
            row.get("gids_total_direct_io_producer_inflight_sample_sum"), 0.0
        )
        if counter_stats_ready
        else 0.0
    )
    direct_queue_capacity = scenario.queue_depth * max(1, scenario.total_queue_pairs)
    direct_avg_sq_occupancy = safe_div(
        direct_sq_occupancy_sample_sum, direct_queue_sample_cycles
    )
    direct_avg_cq_occupancy = safe_div(
        direct_cq_occupancy_sample_sum, direct_queue_sample_cycles
    )
    direct_avg_cid_occupancy = safe_div(
        direct_cid_occupancy_sample_sum, direct_queue_sample_cycles
    )
    direct_avg_pending_commands = safe_div(
        direct_pending_commands_sample_sum, direct_queue_sample_cycles
    )
    direct_avg_producer_inflight = safe_div(
        direct_producer_inflight_sample_sum, direct_queue_sample_cycles
    )
    direct_sq_visibility_events = (
        as_int(row.get("gids_total_direct_io_sq_visibility_events"))
        if counter_stats_ready
        else 0
    )
    direct_sq_visibility_cycles = (
        as_int(row.get("gids_total_direct_io_sq_visibility_cycles"))
        if counter_stats_ready
        else 0
    )
    direct_sq_visibility_max_cycles = (
        as_int(row.get("gids_max_direct_io_sq_visibility_cycles"))
        if counter_stats_ready
        else 0
    )
    direct_batch_flushes = (
        as_int(row.get("gids_total_direct_io_batch_flushes"))
        if counter_stats_ready
        else 0
    )
    direct_batch_flush_commands = (
        as_int(row.get("gids_total_direct_io_batch_flush_commands"))
        if counter_stats_ready
        else 0
    )
    direct_batch_flush_max_commands = (
        as_int(row.get("gids_max_direct_io_batch_flush_commands"))
        if counter_stats_ready
        else 0
    )
    direct_poll_groups_created = (
        as_int(row.get("gids_total_direct_io_poll_groups_created"))
        if counter_stats_ready
        else 0
    )
    direct_poll_groups_completed = (
        as_int(row.get("gids_total_direct_io_poll_groups_completed"))
        if counter_stats_ready
        else 0
    )
    direct_poll_group_commands = (
        as_int(row.get("gids_total_direct_io_poll_group_commands"))
        if counter_stats_ready
        else 0
    )
    direct_poll_group_barrier_cycles = (
        as_int(row.get("gids_total_direct_io_poll_group_barrier_cycles"))
        if counter_stats_ready
        else 0
    )
    direct_poll_group_release_wait_events = (
        as_int(row.get("gids_total_direct_io_poll_group_release_wait_events"))
        if counter_stats_ready
        else 0
    )
    direct_poll_group_release_wait_cycles = (
        as_int(row.get("gids_total_direct_io_poll_group_release_wait_cycles"))
        if counter_stats_ready
        else 0
    )
    direct_poll_group_release_wait_max_cycles = (
        as_int(row.get("gids_max_direct_io_poll_group_release_wait_cycles"))
        if counter_stats_ready
        else 0
    )
    direct_poll_tokens_created = (
        as_int(row.get("gids_total_direct_io_poll_tokens_created"))
        if counter_stats_ready
        else 0
    )
    direct_poll_tokens_completed = (
        as_int(row.get("gids_total_direct_io_poll_tokens_completed"))
        if counter_stats_ready
        else 0
    )
    direct_poll_token_group_barrier_wait_cycles = (
        as_int(row.get("gids_total_direct_io_poll_token_group_barrier_wait_cycles"))
        if counter_stats_ready
        else 0
    )
    direct_poll_token_group_barrier_wait_max_cycles = (
        as_int(row.get("gids_max_direct_io_poll_token_group_barrier_wait_cycles"))
        if counter_stats_ready
        else 0
    )
    direct_poll_token_group_cursor_wait_cycles = (
        as_int(row.get("gids_total_direct_io_poll_token_group_cursor_wait_cycles"))
        if counter_stats_ready
        else 0
    )
    direct_poll_token_group_cursor_wait_max_cycles = (
        as_int(row.get("gids_max_direct_io_poll_token_group_cursor_wait_cycles"))
        if counter_stats_ready
        else 0
    )
    direct_poll_token_cq_poll_cycles = (
        as_int(row.get("gids_total_direct_io_poll_token_cq_poll_cycles"))
        if counter_stats_ready
        else 0
    )
    direct_poll_token_cq_poll_max_cycles = (
        as_int(row.get("gids_max_direct_io_poll_token_cq_poll_cycles"))
        if counter_stats_ready
        else 0
    )
    direct_poll_token_cq_dequeue_cycles = (
        as_int(row.get("gids_total_direct_io_poll_token_cq_dequeue_cycles"))
        if counter_stats_ready
        else 0
    )
    direct_poll_token_cq_dequeue_max_cycles = (
        as_int(row.get("gids_max_direct_io_poll_token_cq_dequeue_cycles"))
        if counter_stats_ready
        else 0
    )
    direct_poll_token_cid_release_cycles = (
        as_int(row.get("gids_total_direct_io_poll_token_cid_release_cycles"))
        if counter_stats_ready
        else 0
    )
    direct_poll_token_cid_release_max_cycles = (
        as_int(row.get("gids_max_direct_io_poll_token_cid_release_cycles"))
        if counter_stats_ready
        else 0
    )
    direct_poll_token_release_wait_events = (
        as_int(row.get("gids_total_direct_io_poll_token_release_wait_events"))
        if counter_stats_ready
        else 0
    )
    direct_poll_token_release_wait_cycles = (
        as_int(row.get("gids_total_direct_io_poll_token_release_wait_cycles"))
        if counter_stats_ready
        else 0
    )
    direct_poll_tokens_pending = (
        as_int(row.get("gids_total_direct_io_poll_tokens_pending"))
        if counter_stats_ready
        else 0
    )
    direct_cq_poll_wait_pending = (
        as_int(row.get("gids_total_direct_io_cq_poll_wait_pending"))
        if counter_stats_ready
        else 0
    )
    direct_cq_poll_wait_pending_native_reads = (
        as_int(row.get("gids_total_direct_io_cq_poll_wait_pending_native_reads"))
        if counter_stats_ready
        else 0
    )
    direct_cq_release_pending = (
        as_int(row.get("gids_total_direct_io_cq_release_pending"))
        if counter_stats_ready
        else 0
    )
    direct_cq_release_pending_dependencies = (
        as_int(row.get("gids_total_direct_io_cq_release_pending_dependencies"))
        if counter_stats_ready
        else 0
    )
    direct_poll_groups_open = (
        as_int(row.get("gids_total_direct_io_poll_groups_open"))
        if counter_stats_ready
        else 0
    )
    direct_poll_group_release_wait_open = (
        as_int(row.get("gids_total_direct_io_poll_group_release_wait_open"))
        if counter_stats_ready
        else 0
    )
    direct_poll_token_release_wait_max_cycles = (
        as_int(row.get("gids_max_direct_io_poll_token_release_wait_cycles"))
        if counter_stats_ready
        else 0
    )
    transactions_created = (
        as_int(row.get("gids_total_transactions_created"))
        if counter_stats_ready
        else 0
    )
    transactions_completed = (
        as_int(row.get("gids_total_transactions_completed"))
        if counter_stats_ready
        else 0
    )
    legacy_l2_bridge = (
        as_int(row.get("gids_total_transactions_legacy_l2_bridge"))
        if counter_stats_ready
        else 0
    )
    pre_l2_pseudo_ops = (
        as_int(row.get("gids_total_pre_l2_pseudo_ops"))
        if counter_stats_ready
        else 0
    )
    cache_slot_replay_requests = (
        as_int(row.get("gids_total_cache_slot_replay_requests"))
        if counter_stats_ready
        else 0
    )
    cache_slot_replay_completions = (
        as_int(row.get("gids_total_cache_slot_replay_completions"))
        if counter_stats_ready
        else 0
    )
    shader_completion_tokens = (
        as_int(row.get("gids_total_shader_completion_tokens"))
        if counter_stats_ready
        else 0
    )
    if counter_stats_ready and shader_completion_tokens == 0:
        shader_completion_tokens = as_int(
            row.get("gids_total_original_mem_fetch_completions")
        )
    normal_l2_mshr_held_cycles = (
        as_int(row.get("gids_total_normal_l2_mshr_held_cycles_by_gids"))
        if counter_stats_ready
        else 0
    )
    commits = (
        as_int(row.get("gids_total_swarmio_commit_completions"))
        if counter_stats_ready
        else 0
    )
    backend_completed_reads = (
        as_int(row.get("backend_total_completed_reads")) if counter_stats_ready else 0
    )
    backend_completed_writes = (
        as_int(row.get("backend_total_completed_writes")) if counter_stats_ready else 0
    )
    storage_read_completions = (
        as_int(row.get("gids_total_storage_read_completions"))
        if counter_stats_ready
        else 0
    )
    storage_writeback_completions = (
        as_int(row.get("gids_total_storage_writeback_completions"))
        if counter_stats_ready
        else 0
    )
    hbm_fills = (
        as_int(row.get("gids_total_hbm_fill_requests")) if counter_stats_ready else 0
    )
    storage_ops = storage_reads + writebacks
    storage_unit_ops_present = row.get("gids_total_storage_unit_ops", "") != ""
    storage_unit_ops = (
        as_int(row.get("gids_total_storage_unit_ops"))
        if counter_stats_ready and storage_unit_ops_present
        else 0
    )
    storage_issue_ops = (
        storage_unit_ops if storage_unit_ops_present else storage_ops
    )
    coalescing_invariant = ""
    coalescing_invariant_detail = ""
    if scenario.suite == "bam-cache-coalesce" and counter_stats_ready:
        expected_busy_waits = max(0, accesses - 1)
        coalescing_ok = (
            storage_reads == 1
            and writebacks == 0
            and misses == 1
            and hbm_fills == 1
            and cache_slot_replay_requests == accesses
            and cache_slot_replay_completions == accesses
            and busy_waits >= expected_busy_waits
        )
        coalescing_invariant = "PASS" if coalescing_ok else "FAIL"
        coalescing_invariant_detail = (
            f"accesses={accesses} misses={misses} busy_waits={busy_waits} "
            f"storage_reads={storage_reads} writebacks={writebacks} "
            f"hbm_fills={hbm_fills} replay={cache_slot_replay_requests}/"
            f"{cache_slot_replay_completions} expected_busy>={expected_busy_waits}"
        )
    storage_request_miops = storage_ops / sim_us if sim_us > 0.0 else 0.0
    storage_request_target_ratio = (
        storage_request_miops / scenario.expected_effective_miops
        if scenario.expected_effective_miops > 0.0
        else 0.0
    )
    storage_issued_miops = storage_issue_ops / sim_us if sim_us > 0.0 else 0.0
    storage_issued_target_ratio = (
        storage_issued_miops / scenario.expected_effective_miops
        if scenario.expected_effective_miops > 0.0
        else 0.0
    )
    storage_miops = storage_issued_miops
    access_miops = accesses / sim_us if sim_us > 0.0 else 0.0
    target_ratio = (
        storage_miops / scenario.expected_effective_miops
        if scenario.expected_effective_miops > 0.0
        else 0.0
    )
    storage_completion_counters_present = (
        row.get("gids_total_storage_read_completions", "") != ""
        or row.get("gids_total_storage_writeback_completions", "") != ""
    )
    if storage_completion_counters_present:
        storage_completions = storage_read_completions + storage_writeback_completions
        storage_completion_basis = "gids_storage_read_write_completions"
    elif storage_backend_model == "swarmio_artifact":
        storage_completions = commits
        storage_completion_basis = "swarmio_commit_completions"
    else:
        storage_completions = backend_completed_reads + backend_completed_writes
        storage_completion_basis = "backend_completed_read_write"
        if storage_completions == 0:
            storage_completions = (
                direct_completions if scenario.direct_io else hbm_fills + writebacks
            )
            storage_completion_basis = "target_backend_completion_fallback"
    completion_gap = max(storage_ops - storage_completions, 0)
    direct_completion_gap = (
        max(direct_reads + direct_writes - direct_completions, 0)
        if scenario.direct_io
        else 0
    )
    transaction_gap = max(transactions_created - transactions_completed, 0)
    replay_gap = max(cache_slot_replay_requests - cache_slot_replay_completions, 0)
    timed_out = raw_status.startswith("TIMEBOX") or as_int(row.get("timed_out"), 0) > 0
    if (
        counter_stats_ready
        and not timed_out
        and completion_gap == 0
        and direct_completion_gap == 0
        and transaction_gap == 0
        and replay_gap == 0
    ):
        evaluation_class = "closed_loop_complete"
        evaluation_note = "all GIDS storage/direct/replay counters drained"
    elif timed_out:
        evaluation_class = "pressure_snapshot"
        evaluation_note = (
            "wall-time timebox snapshot; use for queue pressure, not absolute "
            "BaM/SwarmIO accuracy"
        )
    else:
        evaluation_class = "incomplete_drain"
        evaluation_note = (
            f"completion_gap={completion_gap} direct_gap={direct_completion_gap} "
            f"transaction_gap={transaction_gap} replay_gap={replay_gap}"
        )
    storage_completion_miops = (
        storage_completions / sim_us if sim_us > 0.0 else 0.0
    )
    storage_completion_window_miops = (
        as_float(row.get("analysis_gids_storage_completion_window_miops"), 0.0)
        if counter_stats_ready
        else 0.0
    )
    storage_completion_window_target_ratio = (
        storage_completion_window_miops / scenario.expected_effective_miops
        if scenario.expected_effective_miops > 0.0
        else 0.0
    )
    direct_io_completion_window_miops = (
        as_float(row.get("analysis_gids_direct_io_completion_window_miops"), 0.0)
        if counter_stats_ready
        else 0.0
    )
    direct_io_completion_window_target_ratio = (
        direct_io_completion_window_miops / scenario.expected_effective_miops
        if scenario.expected_effective_miops > 0.0
        else 0.0
    )
    storage_miops = storage_completion_miops
    target_ratio = (
        storage_miops / scenario.expected_effective_miops
        if scenario.expected_effective_miops > 0.0
        else 0.0
    )
    storage_or_direct_ops = max(storage_ops, direct_reads + direct_writes)
    writeback_ops = writebacks
    control_requests = (
        as_int(row.get("gids_total_control_memory_requests"))
        if counter_stats_ready
        else 0
    )
    metadata_requests = (
        as_float(row.get("gids_total_metadata_requests"), 0.0)
        if counter_stats_ready
        else 0.0
    )
    metadata_bytes = (
        as_float(row.get("gids_total_metadata_bytes"), 0.0)
        if counter_stats_ready
        else 0.0
    )
    bam_metadata_atomic_ops = (
        as_float(row.get("gids_total_bam_metadata_atomic_ops"), 0.0)
        if counter_stats_ready
        else 0.0
    )
    bam_metadata_atomic_bytes = (
        as_float(row.get("gids_total_bam_metadata_atomic_bytes"), 0.0)
        if counter_stats_ready
        else 0.0
    )
    control_cycles = (
        as_float(row.get("gids_total_control_memory_service_cycles"), 0.0)
        if counter_stats_ready
        else 0.0
    )
    control_queue_delay = (
        as_float(row.get("gids_total_control_memory_queue_delay_cycles"), 0.0)
        if counter_stats_ready
        else 0.0
    )
    control_native_rejections = (
        as_float(row.get("gids_total_control_native_rejections"), 0.0)
        if counter_stats_ready
        else 0.0
    )
    control_warp_issue_wait = (
        as_float(row.get("gids_total_control_warp_issue_wait_cycles"), 0.0)
        if counter_stats_ready
        else 0.0
    )
    control_warp_ordered_events = (
        as_float(row.get("gids_total_control_warp_ordered_events"), 0.0)
        if counter_stats_ready
        else 0.0
    )
    control_event_scan_cycles = (
        as_float(row.get("gids_total_control_event_scan_cycles"), 0.0)
        if counter_stats_ready
        else 0.0
    )
    control_event_scan_visits = (
        as_float(row.get("gids_total_control_event_scan_visits"), 0.0)
        if counter_stats_ready
        else 0.0
    )
    control_event_issue_wait_skips = (
        as_float(row.get("gids_total_control_event_issue_wait_skips"), 0.0)
        if counter_stats_ready
        else 0.0
    )
    control_event_retained_ready = (
        as_float(row.get("gids_total_control_event_retained_ready"), 0.0)
        if counter_stats_ready
        else 0.0
    )
    control_event_erases = (
        as_float(row.get("gids_total_control_event_erases"), 0.0)
        if counter_stats_ready
        else 0.0
    )
    control_kind_requests = row.get("gids_control_kind_requests", "")
    control_kind_bytes = row.get("gids_control_kind_bytes", "")
    control_kind_chunks = row.get("gids_control_kind_chunks", "")
    control_kind_native_chunks = row.get("gids_control_kind_native_chunks", "")
    control_kind_native_rejections = row.get("gids_control_kind_native_rejections", "")
    control_native_target_read_chunks = row.get(
        "gids_control_native_target_read_chunks", ""
    )
    control_native_target_write_chunks = row.get(
        "gids_control_native_target_write_chunks", ""
    )
    control_native_target_rejections = row.get(
        "gids_control_native_target_rejections", ""
    )
    control_kind_scan_visits = row.get("gids_control_kind_scan_visits", "")
    control_kind_issue_wait_skips = row.get(
        "gids_control_kind_issue_wait_skips", ""
    )
    control_kind_retained_ready = row.get(
        "gids_control_kind_retained_ready", ""
    )
    cq_release_dependency_blocked_kind = row.get(
        "gids_cq_release_dependency_blocked_kind", ""
    )
    cq_release_dependency_blocked_not_ready_kind = row.get(
        "gids_cq_release_dependency_blocked_not_ready_kind", ""
    )
    cq_release_dependency_blocked_future_kind = row.get(
        "gids_cq_release_dependency_blocked_future_kind", ""
    )
    cq_release_pending_dependency_kind = row.get(
        "gids_cq_release_pending_dependency_kind", ""
    )
    cq_release_pending_dependency_ready_kind = row.get(
        "gids_cq_release_pending_dependency_ready_kind", ""
    )
    cq_release_pending_dependency_not_ready_kind = row.get(
        "gids_cq_release_pending_dependency_not_ready_kind", ""
    )
    cq_release_pending_dependency_future_kind = row.get(
        "gids_cq_release_pending_dependency_future_kind", ""
    )
    cq_release_pending_dependency_unissued_kind = row.get(
        "gids_cq_release_pending_dependency_unissued_kind", ""
    )
    cq_release_pending_dependency_partial_kind = row.get(
        "gids_cq_release_pending_dependency_partial_kind", ""
    )
    cq_release_pending_dependency_issued_wait_kind = row.get(
        "gids_cq_release_pending_dependency_issued_wait_kind", ""
    )
    cq_release_pending_dependency_issue_after_kind = row.get(
        "gids_cq_release_pending_dependency_issue_after_kind", ""
    )
    cq_release_pending_dependency_dispatch_future_kind = row.get(
        "gids_cq_release_pending_dependency_dispatch_future_kind", ""
    )
    cq_release_pending_dependency_next_issue_future_kind = row.get(
        "gids_cq_release_pending_dependency_next_issue_future_kind", ""
    )
    storage_issue_pending_dependency_kind = row.get(
        "gids_storage_issue_pending_dependency_kind", ""
    )
    storage_issue_pending_dependency_ready_kind = row.get(
        "gids_storage_issue_pending_dependency_ready_kind", ""
    )
    storage_issue_pending_dependency_not_ready_kind = row.get(
        "gids_storage_issue_pending_dependency_not_ready_kind", ""
    )
    storage_issue_pending_dependency_future_kind = row.get(
        "gids_storage_issue_pending_dependency_future_kind", ""
    )
    storage_issue_pending_dependency_unissued_kind = row.get(
        "gids_storage_issue_pending_dependency_unissued_kind", ""
    )
    storage_issue_pending_dependency_partial_kind = row.get(
        "gids_storage_issue_pending_dependency_partial_kind", ""
    )
    storage_issue_pending_dependency_issued_wait_kind = row.get(
        "gids_storage_issue_pending_dependency_issued_wait_kind", ""
    )
    storage_issue_pending_dependency_issue_after_kind = row.get(
        "gids_storage_issue_pending_dependency_issue_after_kind", ""
    )
    storage_issue_pending_dependency_dispatch_future_kind = row.get(
        "gids_storage_issue_pending_dependency_dispatch_future_kind", ""
    )
    storage_issue_pending_dependency_next_issue_future_kind = row.get(
        "gids_storage_issue_pending_dependency_next_issue_future_kind", ""
    )
    control_native_chunks = (
        float(sum(parse_int_vector(control_kind_native_chunks)))
        if counter_stats_ready
        else 0.0
    )
    control_native_target_rejection_values = (
        parse_int_vector(control_native_target_rejections)
        if counter_stats_ready
        else []
    )
    _, control_native_target_rejection_balance, control_native_target_rejection_nonzero = (
        balance_stats(control_native_target_rejection_values)
    )
    dram_cache_service = (
        as_float(row.get("gids_total_dram_cache_service_cycles"), 0.0)
        if counter_stats_ready
        else 0.0
    )
    dram_cache_rejections = (
        as_float(row.get("gids_total_dram_cache_native_rejections"), 0.0)
        if counter_stats_ready
        else 0.0
    )
    storage_queue_delay = (
        as_float(row.get("gids_total_storage_queue_delay_cycles"), 0.0)
        if counter_stats_ready
        else 0.0
    )
    storage_sched_delay = (
        as_float(row.get("gids_total_storage_sched_delay_cycles"), 0.0)
        if counter_stats_ready
        else 0.0
    )
    swarmio_queue_delay = (
        as_float(row.get("gids_total_swarmio_queue_delay_cycles"), 0.0)
        if counter_stats_ready
        else 0.0
    )
    swarmio_sched_delay = (
        as_float(row.get("gids_total_swarmio_sched_delay_cycles"), 0.0)
        if counter_stats_ready
        else 0.0
    )
    cq_poll_cycles = (
        as_float(row.get("gids_total_cq_poll_cycles"), 0.0) if counter_stats_ready else 0.0
    )
    cq_poll_wait_rounds = (
        as_float(row.get("gids_total_cq_poll_wait_rounds"), 0.0)
        if counter_stats_ready
        else 0.0
    )
    cq_poll_wait_cycles = (
        as_float(row.get("gids_total_cq_poll_wait_cycles"), 0.0)
        if counter_stats_ready
        else 0.0
    )
    cq_poll_wait_scan_cycles = (
        as_float(row.get("gids_total_cq_poll_wait_scan_cycles"), 0.0)
        if counter_stats_ready
        else 0.0
    )
    cq_poll_wait_scan_visits = (
        as_float(row.get("gids_total_cq_poll_wait_scan_visits"), 0.0)
        if counter_stats_ready
        else 0.0
    )
    cq_poll_wait_native_sleep_events = (
        as_float(row.get("gids_total_cq_poll_wait_native_sleep_events"), 0.0)
        if counter_stats_ready
        else 0.0
    )
    cq_release_pending = (
        as_float(row.get("gids_total_cq_release_pending"), 0.0)
        if counter_stats_ready
        else 0.0
    )
    cq_release_events = (
        as_float(row.get("gids_total_cq_release_events"), 0.0)
        if counter_stats_ready
        else 0.0
    )
    cq_release_completions = (
        as_float(row.get("gids_total_cq_release_completions"), 0.0)
        if counter_stats_ready
        else 0.0
    )
    cq_release_scan_visits = (
        as_float(row.get("gids_total_cq_release_scan_visits"), 0.0)
        if counter_stats_ready
        else 0.0
    )
    cq_release_dependency_wait_cycles = (
        as_float(row.get("gids_total_cq_release_dependency_wait_cycles"), 0.0)
        if counter_stats_ready
        else 0.0
    )
    cq_scan_entries = (
        as_float(row.get("gids_total_cq_scan_entries"), 0.0)
        if counter_stats_ready
        else 0.0
    )
    cq_scan_rounds = (
        as_float(row.get("gids_total_cq_scan_rounds"), 0.0)
        if counter_stats_ready
        else 0.0
    )
    sq_doorbell_cycles = (
        as_float(row.get("gids_total_sq_doorbell_cycles"), 0.0)
        if counter_stats_ready
        else 0.0
    )
    cq_doorbell_cycles = (
        as_float(row.get("gids_total_cq_doorbell_cycles"), 0.0)
        if counter_stats_ready
        else 0.0
    )
    stall_cycles = (
        as_float(row.get("gids_total_stall_cycles"), 0.0)
        if counter_stats_ready
        else 0.0
    )
    pcie_fabric_events = (
        as_float(row.get("gids_total_pcie_fabric_events"), 0.0)
        if counter_stats_ready
        else 0.0
    )
    pcie_fabric_bytes = (
        as_float(row.get("gids_total_pcie_fabric_bytes"), 0.0)
        if counter_stats_ready
        else 0.0
    )
    pcie_fabric_service_cycles = (
        as_float(row.get("gids_total_pcie_fabric_service_cycles"), 0.0)
        if counter_stats_ready
        else 0.0
    )
    pcie_fabric_queue_delay = (
        as_float(row.get("gids_total_pcie_fabric_queue_delay"), 0.0)
        if counter_stats_ready
        else 0.0
    )
    pcie_fabric_g2d_queue_delay = (
        as_float(row.get("gids_total_pcie_fabric_g2d_queue_delay"), 0.0)
        if counter_stats_ready
        else 0.0
    )
    pcie_fabric_g2d_service_cycles = (
        as_float(row.get("gids_total_pcie_fabric_g2d_service_cycles"), 0.0)
        if counter_stats_ready
        else 0.0
    )
    pcie_fabric_g2d_max_queue_delay = (
        as_float(row.get("gids_total_pcie_fabric_g2d_max_queue_delay"), 0.0)
        if counter_stats_ready
        else 0.0
    )
    pcie_fabric_d2g_queue_delay = (
        as_float(row.get("gids_total_pcie_fabric_d2g_queue_delay"), 0.0)
        if counter_stats_ready
        else 0.0
    )
    pcie_fabric_d2g_service_cycles = (
        as_float(row.get("gids_total_pcie_fabric_d2g_service_cycles"), 0.0)
        if counter_stats_ready
        else 0.0
    )
    pcie_fabric_d2g_max_queue_delay = (
        as_float(row.get("gids_total_pcie_fabric_d2g_max_queue_delay"), 0.0)
        if counter_stats_ready
        else 0.0
    )
    pcie_fabric_mmio_queue_delay = (
        as_float(row.get("gids_total_pcie_fabric_mmio_queue_delay"), 0.0)
        if counter_stats_ready
        else 0.0
    )
    pcie_fabric_mmio_service_cycles = (
        as_float(row.get("gids_total_pcie_fabric_mmio_service_cycles"), 0.0)
        if counter_stats_ready
        else 0.0
    )
    pcie_fabric_mmio_max_queue_delay = (
        as_float(row.get("gids_total_pcie_fabric_mmio_max_queue_delay"), 0.0)
        if counter_stats_ready
        else 0.0
    )
    shader_replay_wait_cycles = (
        as_float(row.get("gids_total_shader_replay_token_wait_cycles"), 0.0)
        if counter_stats_ready
        else 0.0
    )
    shader_replay_ldst_instructions = (
        as_float(row.get("gids_total_shader_replay_ldst_instructions"), 0.0)
        if counter_stats_ready
        else 0.0
    )
    shader_replay_ldst_wait_cycles = (
        as_float(row.get("gids_total_shader_replay_ldst_wait_cycles"), 0.0)
        if counter_stats_ready
        else 0.0
    )
    sq_occupancy_max = (
        as_int(row.get("gids_max_sq_occupancy")) if counter_stats_ready else 0
    )
    cq_occupancy_max = (
        as_int(row.get("gids_max_cq_occupancy")) if counter_stats_ready else 0
    )
    cid_occupancy_max = (
        as_int(row.get("gids_max_cid_occupancy")) if counter_stats_ready else 0
    )
    sq_global_occupancy_max = (
        as_int(row.get("gids_max_sq_global_occupancy"))
        if counter_stats_ready
        else 0
    )
    cq_global_occupancy_max = (
        as_int(row.get("gids_max_cq_global_occupancy"))
        if counter_stats_ready
        else 0
    )
    cid_global_occupancy_max = (
        as_int(row.get("gids_max_cid_global_occupancy"))
        if counter_stats_ready
        else 0
    )
    sq_total_occupancy_max = (
        as_int(row.get("gids_max_sq_total_occupancy"))
        if counter_stats_ready
        else 0
    )
    cq_total_occupancy_max = (
        as_int(row.get("gids_max_cq_total_occupancy"))
        if counter_stats_ready
        else 0
    )
    cid_total_occupancy_max = (
        as_int(row.get("gids_max_cid_total_occupancy"))
        if counter_stats_ready
        else 0
    )
    sq_global_total_occupancy_max = (
        as_int(row.get("gids_max_sq_global_total_occupancy"))
        if counter_stats_ready
        else 0
    )
    cq_global_total_occupancy_max = (
        as_int(row.get("gids_max_cq_global_total_occupancy"))
        if counter_stats_ready
        else 0
    )
    cid_global_total_occupancy_max = (
        as_int(row.get("gids_max_cid_global_total_occupancy"))
        if counter_stats_ready
        else 0
    )
    pressure_sq = sq_global_total_occupancy_max or sq_total_occupancy_max or sq_occupancy_max
    pressure_cq = cq_global_total_occupancy_max or cq_total_occupancy_max or cq_occupancy_max
    pressure_cid = cid_global_total_occupancy_max or cid_total_occupancy_max or cid_occupancy_max
    pressure_uses_global_total = bool(
        sq_global_total_occupancy_max
        or cq_global_total_occupancy_max
        or cid_global_total_occupancy_max
    )
    pressure_capacity = scenario.queue_depth
    if pressure_uses_global_total:
        pressure_capacity *= max(1, scenario.queue_pairs)
    direct_queue_selections = (
        parse_int_vector(row.get("gids_direct_io_queue_selections"))
        if counter_stats_ready and scenario.direct_io
        else []
    )
    storage_issue_queue_selections = (
        parse_int_vector(row.get("gids_storage_issue_queue_selections"))
        if counter_stats_ready
        else []
    )
    direct_queue_selection_sum = sum(direct_queue_selections)
    direct_queue_selection_nonzero = sum(
        1 for value in direct_queue_selections if value
    )
    storage_issue_queue_selection_sum = sum(storage_issue_queue_selections)
    storage_issue_queue_selection_nonzero = sum(
        1 for value in storage_issue_queue_selections if value
    )
    direct_controller_sums: list[int] = []
    storage_issue_controller_sums: list[int] = []
    qps_per_ssd = scenario.effective_queue_pairs_per_ssd
    if direct_queue_selections and qps_per_ssd > 0 and scenario.active_ssds > 0:
        for ssd_id in range(scenario.active_ssds):
            begin = ssd_id * qps_per_ssd
            end = begin + qps_per_ssd
            direct_controller_sums.append(sum(direct_queue_selections[begin:end]))
    if (
        storage_issue_queue_selections
        and qps_per_ssd > 0
        and scenario.active_ssds > 0
    ):
        for ssd_id in range(scenario.active_ssds):
            begin = ssd_id * qps_per_ssd
            end = begin + qps_per_ssd
            storage_issue_controller_sums.append(
                sum(storage_issue_queue_selections[begin:end])
            )
    (
        direct_controller_balance_max_delta,
        direct_controller_balance_rel_error,
        direct_controller_nonzero,
    ) = balance_stats(direct_controller_sums)
    (
        storage_issue_controller_balance_max_delta,
        storage_issue_controller_balance_rel_error,
        storage_issue_controller_nonzero,
    ) = balance_stats(storage_issue_controller_sums)
    direct_ops = direct_reads + direct_writes
    queue_pressure_max, queue_pressure_fraction, producer_saturation_warning = (
        queue_pressure_note(
            producer_mode=scenario.producer_mode,
            target_ratio=target_ratio,
            issued_target_ratio=storage_issued_target_ratio,
            sq_depth=sq_depth,
            cq_depth=cq_depth,
            cid_count=cid_count,
            sq_occupancy=pressure_sq,
            cq_occupancy=pressure_cq,
            cid_occupancy=pressure_cid,
            pressure_capacity=pressure_capacity,
            stats_ready=counter_stats_ready,
        )
    )

    effective_direct_io_eager_sq = (
        scenario.direct_io_eager_sq or scenario.direct_io_batch_poll
    )

    return {
        "scenario": scenario.name,
        "suite": scenario.suite,
        "path_mode": "direct-io" if scenario.direct_io else "gids-full-path",
        "semantic_path": scenario_semantic_path(scenario),
        "micro_op_stream_policy": micro_op_stream_policy,
        "storage_backend_model": storage_backend_model,
        "artifact_source": scenario.artifact_source,
        "note": scenario.note,
        "system_profile": scenario.system_profile,
        "ssd_latency_profile": scenario.ssd_latency_profile,
        "storage_latency_cycles": str(scenario.storage_latency_cycles),
        "storage_latency_provenance": scenario.storage_latency_provenance,
        "pcie_fabric_bytes_per_cycle": scenario.pcie_fabric_bytes_per_cycle,
        "pcie_fabric_provenance": scenario.pcie_fabric_provenance,
        "direct_io_early_release": "1" if scenario.direct_io_early_release else "0",
        "direct_io_async_depth": str(max(1, scenario.direct_io_async_depth)),
        "direct_io_producer_commands": str(
            max(0, scenario.direct_io_producer_commands)
        ),
        "direct_io_producer_residency": str(
            max(1, scenario.direct_io_producer_residency)
        ),
        "direct_io_batch_poll": "1" if scenario.direct_io_batch_poll else "0",
        "direct_io_eager_sq": "1" if effective_direct_io_eager_sq else "0",
        "direct_io_poll_group_policy": scenario.direct_io_poll_group_policy,
        "direct_io_queue_policy": scenario.direct_io_queue_policy,
        "direct_io_drain_mode": direct_io_drain_mode,
        "direct_io_queue_selection_sum": (
            str(direct_queue_selection_sum)
            if counter_stats_ready and scenario.direct_io
            else ""
        ),
        "direct_io_queue_selection_nonzero": (
            str(direct_queue_selection_nonzero)
            if counter_stats_ready and scenario.direct_io
            else ""
        ),
        "direct_io_controller_selection_sums": (
            ",".join(str(value) for value in direct_controller_sums)
            if counter_stats_ready and scenario.direct_io and direct_controller_sums
            else ""
        ),
        "direct_io_controller_selection_nonzero": (
            str(direct_controller_nonzero)
            if counter_stats_ready and scenario.direct_io and direct_controller_sums
            else ""
        ),
        "direct_io_controller_balance_max_delta": (
            str(direct_controller_balance_max_delta)
            if counter_stats_ready and scenario.direct_io and direct_controller_sums
            else ""
        ),
        "direct_io_controller_balance_rel_error": (
            f"{direct_controller_balance_rel_error:.6f}"
            if counter_stats_ready and scenario.direct_io and direct_controller_sums
            else ""
        ),
        "storage_issue_queue_selection_sum": (
            str(storage_issue_queue_selection_sum) if counter_stats_ready else ""
        ),
        "storage_issue_queue_selection_nonzero": (
            str(storage_issue_queue_selection_nonzero) if counter_stats_ready else ""
        ),
        "storage_issue_controller_selection_sums": (
            ",".join(str(value) for value in storage_issue_controller_sums)
            if counter_stats_ready and storage_issue_controller_sums
            else ""
        ),
        "storage_issue_controller_selection_nonzero": (
            str(storage_issue_controller_nonzero)
            if counter_stats_ready and storage_issue_controller_sums
            else ""
        ),
        "storage_issue_controller_balance_max_delta": (
            str(storage_issue_controller_balance_max_delta)
            if counter_stats_ready and storage_issue_controller_sums
            else ""
        ),
        "storage_issue_controller_balance_rel_error": (
            f"{storage_issue_controller_balance_rel_error:.6f}"
            if counter_stats_ready and storage_issue_controller_sums
            else ""
        ),
        "storage_issue_queue_selection_matches_ops": (
            "1"
            if counter_stats_ready
            and storage_issue_queue_selection_sum == storage_ops
            else ("0" if counter_stats_ready else "")
        ),
        "direct_io_queue_selection_matches_commands": (
            "1"
            if counter_stats_ready
            and scenario.direct_io
            and direct_queue_selection_sum == direct_ops
            else ("0" if counter_stats_ready and scenario.direct_io else "")
        ),
        "runner_exit": str(runner_exit),
        "status": status,
        "raw_status": raw_status,
        "evaluation_class": evaluation_class,
        "evaluation_note": evaluation_note,
        "closed_loop_complete": "1" if evaluation_class == "closed_loop_complete" else "0",
        "direct_completion_gap": str(direct_completion_gap) if counter_stats_ready else "",
        "transaction_gap": str(transaction_gap) if counter_stats_ready else "",
        "replay_gap": str(replay_gap) if counter_stats_ready else "",
        "final_sim_stats_present": "1" if has_final_stats else "0",
        "gids_runtime_stats_present": "1" if has_gids_stats else "0",
        "backend_runtime_stats_present": row.get("backend_runtime_stats_present", ""),
        "timebox_missing_final_stats": row.get("timebox_missing_final_stats", ""),
        "runner_seconds": row.get("seconds", ""),
        "summary_recovered_from_logs": row.get(
            "summary_recovered_from_logs", ""
        ),
        "max_cycle_hit": row.get("max_cycle_hit", ""),
        "gids_completion_drain_limit_hit": row.get(
            "gids_completion_drain_limit_hit", ""
        ),
        "gpgpusim_host_timing_total_us": row.get(
            "gpgpusim_host_timing_total_us", ""
        ),
        "gpgpusim_host_timing_dram_pct": row.get(
            "gpgpusim_host_timing_dram_pct", ""
        ),
        "gpgpusim_host_timing_l2_pct": row.get(
            "gpgpusim_host_timing_l2_pct", ""
        ),
        "gpgpusim_host_timing_core_pipeline_pct": row.get(
            "gpgpusim_host_timing_core_pipeline_pct", ""
        ),
        "l2_cache_config": row.get("l2_cache_config", ""),
        "threads": str(scenario.threads),
        "reads_per_thread": str(scenario.reads_per_thread),
        "passes": str(scenario.passes),
        "producer_mode": scenario.producer_mode,
        "producer_burst_loads": str(max(1, scenario.producer_burst_loads)),
        "logical_requests_configured": str(scenario.logical_requests),
        "direct_io_commands_configured": str(
            scenario.logical_requests
            * (
                max(1, scenario.direct_io_producer_commands)
                if scenario.direct_io_producer_commands > 0
                else max(1, scenario.direct_io_async_depth)
            )
            * max(1, scenario.direct_io_producer_residency)
            if scenario.direct_io
            else scenario.logical_requests
        ),
        "active_ssds": str(scenario.active_ssds),
        "queue_pairs": str(scenario.total_queue_pairs),
        "queue_pairs_per_ssd": str(scenario.effective_queue_pairs_per_ssd),
        "queue_mapping": scenario.queue_mapping,
        "data_mapping": scenario.data_mapping,
        "queue_depth": str(scenario.queue_depth),
        "gids_sq_depth": str(sq_depth),
        "gids_cq_depth": str(cq_depth),
        "gids_cid_count": str(cid_count),
        "gids_config_swarmio_worker_queue_size": row.get(
            "gids_config_swarmio_worker_queue_size", ""
        ),
        "record_bytes": str(scenario.record_bytes),
        "dram_cache_native_req_bytes": str(dram_cache_native_req_bytes),
        "dram_cache_granularity_provenance": dram_cache_granularity_source,
        "locality_pages": str(scenario.locality_pages),
        "cache_capacity": str(scenario.cache_capacity),
        "write_allocate": str(scenario.write_allocate),
        "mixed_write_percent": str(scenario.mixed_write_percent),
        "write_pattern": scenario.write_pattern,
        "target_miops": f"{scenario.target_miops:.6f}",
        "expected_effective_miops": f"{scenario.expected_effective_miops:.6f}",
        "swarmio_service_units": str(scenario.swarmio_service_units),
        "swarmio_sched_instances": str(scenario.swarmio_sched_instances),
        "sim_cycles": f"{sim_cycles:.0f}" if has_final_stats else "",
        "sim_us": f"{sim_us:.6f}" if has_final_stats else "",
        "gids_accesses": str(accesses) if counter_stats_ready else "",
        "gids_hits": row.get("gids_total_hits", "") if counter_stats_ready else "",
        "gids_misses": row.get("gids_total_misses", "") if counter_stats_ready else "",
        "gids_hit_rate": row.get("gids_hit_rate", "") if counter_stats_ready else "",
        "storage_reads": str(storage_reads) if counter_stats_ready else "",
        "storage_writebacks": str(writebacks) if counter_stats_ready else "",
        "storage_ops": str(storage_ops) if counter_stats_ready else "",
        "storage_issue_ops": (
            str(storage_issue_ops) if counter_stats_ready else ""
        ),
        "gids_global_storage_inflight": row.get(
            "gids_global_storage_inflight", ""
        ) if counter_stats_ready else "",
        "gids_global_storage_inflight_max": row.get(
            "gids_global_storage_inflight_max", ""
        ) if counter_stats_ready else "",
        "gids_global_storage_queue_max": row.get(
            "gids_global_storage_queue_max", ""
        ) if counter_stats_ready else "",
        "gids_global_worker_occupancy": row.get(
            "gids_global_worker_occupancy", ""
        ) if counter_stats_ready else "",
        "gids_global_worker_occupancy_max": row.get(
            "gids_global_worker_occupancy_max", ""
        ) if counter_stats_ready else "",
        "gids_global_worker_queue_max": row.get(
            "gids_global_worker_queue_max", ""
        ) if counter_stats_ready else "",
        "gids_global_commit_occupancy": row.get(
            "gids_global_commit_occupancy", ""
        ) if counter_stats_ready else "",
        "gids_global_commit_occupancy_max": row.get(
            "gids_global_commit_occupancy_max", ""
        ) if counter_stats_ready else "",
        "gids_global_commit_queue_max": row.get(
            "gids_global_commit_queue_max", ""
        ) if counter_stats_ready else "",
        "gids_global_request_table_current": row.get(
            "gids_global_request_table_current", ""
        ) if counter_stats_ready else "",
        "gids_global_request_table_max": row.get(
            "gids_global_request_table_max", ""
        ) if counter_stats_ready else "",
        "gids_global_request_table_entry_cycles": row.get(
            "gids_global_request_table_entry_cycles", ""
        ) if counter_stats_ready else "",
        "gids_global_dependency_request_cycles": row.get(
            "gids_global_dependency_request_cycles", ""
        ) if counter_stats_ready else "",
        "gids_global_ldst_outstanding_current": row.get(
            "gids_global_ldst_outstanding_current", ""
        ) if counter_stats_ready else "",
        "gids_global_ldst_outstanding_max": row.get(
            "gids_global_ldst_outstanding_max", ""
        ) if counter_stats_ready else "",
        "gids_global_ldst_outstanding_entry_cycles": row.get(
            "gids_global_ldst_outstanding_entry_cycles", ""
        ) if counter_stats_ready else "",
        "gids_global_retained_warps_current": row.get(
            "gids_global_retained_warps_current", ""
        ) if counter_stats_ready else "",
        "gids_global_retained_warps_max": row.get(
            "gids_global_retained_warps_max", ""
        ) if counter_stats_ready else "",
        "gids_global_retained_warp_cycles": row.get(
            "gids_global_retained_warp_cycles", ""
        ) if counter_stats_ready else "",
        "gids_global_retained_ctas_current": row.get(
            "gids_global_retained_ctas_current", ""
        ) if counter_stats_ready else "",
        "gids_global_retained_ctas_max": row.get(
            "gids_global_retained_ctas_max", ""
        ) if counter_stats_ready else "",
        "gids_global_retained_cta_cycles": row.get(
            "gids_global_retained_cta_cycles", ""
        ) if counter_stats_ready else "",
        "gids_global_retained_register_cycles": row.get(
            "gids_global_retained_register_cycles", ""
        ) if counter_stats_ready else "",
        "gids_global_retained_shared_byte_cycles": row.get(
            "gids_global_retained_shared_byte_cycles", ""
        ) if counter_stats_ready else "",
        "gids_global_scoreboard_entries_current": row.get(
            "gids_global_scoreboard_entries_current", ""
        ) if counter_stats_ready else "",
        "gids_global_scoreboard_entries_max": row.get(
            "gids_global_scoreboard_entries_max", ""
        ) if counter_stats_ready else "",
        "gids_global_scoreboard_entry_cycles": row.get(
            "gids_global_scoreboard_entry_cycles", ""
        ) if counter_stats_ready else "",
        "gids_native_hbm_queue_current": row.get(
            "gids_native_hbm_queue_current", ""
        ) if counter_stats_ready else "",
        "gids_native_hbm_queue_max": row.get(
            "gids_native_hbm_queue_max", ""
        ) if counter_stats_ready else "",
        "gids_native_hbm_issue_rejections": row.get(
            "gids_native_hbm_issue_rejections", ""
        ) if counter_stats_ready else "",
        "gids_native_hbm_capacity_rejections": row.get(
            "gids_native_hbm_capacity_rejections", ""
        ) if counter_stats_ready else "",
        "storage_request_miops": (
            f"{storage_request_miops:.6f}" if has_final_stats else ""
        ),
        "storage_request_target_ratio": (
            f"{storage_request_target_ratio:.6f}" if has_final_stats else ""
        ),
        "coalescing_invariant": coalescing_invariant,
        "coalescing_invariant_detail": coalescing_invariant_detail,
        "storage_read_completions": (
            str(storage_read_completions) if counter_stats_ready else ""
        ),
        "storage_writeback_completions": (
            str(storage_writeback_completions) if counter_stats_ready else ""
        ),
        "direct_io_reads": str(direct_reads) if counter_stats_ready else "",
        "direct_io_writes": str(direct_writes) if counter_stats_ready else "",
        "direct_io_completions": str(direct_completions) if counter_stats_ready else "",
        "direct_io_active_lanes": str(direct_active_lanes) if counter_stats_ready else "",
        "direct_io_max_active_lanes": (
            str(direct_max_active_lanes) if counter_stats_ready else ""
        ),
        "direct_io_logical_producers_started": (
            str(direct_logical_producers_started) if counter_stats_ready else ""
        ),
        "direct_io_max_producer_residency": (
            str(direct_max_producer_residency) if counter_stats_ready else ""
        ),
        "direct_io_resident_producers_completed": (
            str(direct_resident_producers_completed) if counter_stats_ready else ""
        ),
        "direct_io_resident_completion_ratio": (
            f"{direct_resident_producers_completed / direct_logical_producers_started:.6f}"
            if counter_stats_ready and direct_logical_producers_started > 0
            else ""
        ),
        "direct_io_resident_completion_cycles_per_resident": (
            f"{direct_resident_completion_cycles / direct_resident_producers_completed:.6f}"
            if counter_stats_ready and direct_resident_producers_completed > 0
            else ""
        ),
        "direct_io_resident_completion_max_cycles": (
            str(direct_resident_completion_max_cycles)
            if counter_stats_ready
            else ""
        ),
        "direct_io_producers_started": (
            str(direct_producers_started) if counter_stats_ready else ""
        ),
        "direct_io_producer_commands_configured": (
            str(direct_producer_commands_configured) if counter_stats_ready else ""
        ),
        "direct_io_producer_commands_issued": (
            str(direct_producer_commands_issued) if counter_stats_ready else ""
        ),
        "direct_io_producer_quiesce_events": (
            str(direct_producer_quiesce_events) if counter_stats_ready else ""
        ),
        "direct_io_producer_quiesced_commands": (
            str(direct_producer_quiesced_commands) if counter_stats_ready else ""
        ),
        "direct_io_max_pending_producers": (
            str(direct_max_pending_producers) if counter_stats_ready else ""
        ),
        "direct_io_producer_refill_attempts": (
            str(direct_refill_attempts) if counter_stats_ready else ""
        ),
        "direct_io_producer_refill_successes": (
            str(direct_refill_successes) if counter_stats_ready else ""
        ),
        "direct_io_producer_refill_success_ratio": (
            f"{direct_refill_successes / direct_refill_attempts:.6f}"
            if counter_stats_ready and direct_refill_attempts > 0
            else ""
        ),
        "direct_io_queue_binding_events": (
            str(direct_queue_binding_events) if counter_stats_ready else ""
        ),
        "direct_io_queue_binding_reuses": (
            str(direct_queue_binding_reuses) if counter_stats_ready else ""
        ),
        "direct_io_queue_binding_reuse_ratio": (
            f"{direct_queue_binding_reuses / direct_producer_commands_issued:.6f}"
            if counter_stats_ready and direct_producer_commands_issued > 0
            else ""
        ),
        "direct_io_queue_binding_accounting_gap": (
            str(
                direct_producer_commands_issued
                - direct_queue_binding_events
                - direct_queue_binding_reuses
            )
            if counter_stats_ready
            else ""
        ),
        "direct_io_inflight_commands_max": (
            str(direct_inflight_commands_max) if counter_stats_ready else ""
        ),
        "direct_io_refill_after_completion_events": (
            str(direct_refill_after_completion_events)
            if counter_stats_ready
            else ""
        ),
        "direct_io_refill_after_completion_cycles": (
            str(direct_refill_after_completion_cycles)
            if counter_stats_ready
            else ""
        ),
        "direct_io_refill_after_completion_cycles_per_event": (
            f"{direct_refill_after_completion_cycles / direct_refill_after_completion_events:.6f}"
            if counter_stats_ready and direct_refill_after_completion_events > 0
            else ""
        ),
        "direct_io_refill_after_completion_max_cycles": (
            str(direct_refill_after_completion_max_cycles)
            if counter_stats_ready
            else ""
        ),
        "direct_io_producer_async_depth_waits": (
            str(direct_async_depth_waits) if counter_stats_ready else ""
        ),
        "direct_io_producer_dispatch_waits": (
            str(direct_dispatch_waits) if counter_stats_ready else ""
        ),
        "direct_io_producer_dormant_wait_events": (
            str(direct_dormant_wait_events) if counter_stats_ready else ""
        ),
        "direct_io_producer_dormant_wakeups": (
            str(direct_dormant_wakeups) if counter_stats_ready else ""
        ),
        "direct_io_producer_dormant_wait_cycles": (
            str(direct_dormant_wait_cycles) if counter_stats_ready else ""
        ),
        "direct_io_producer_dormant_wait_cycles_per_event": (
            f"{direct_dormant_wait_cycles / direct_dormant_wait_events:.6f}"
            if counter_stats_ready and direct_dormant_wait_events > 0
            else ""
        ),
        "direct_io_producer_resident_hol_skips": (
            str(direct_resident_hol_skips) if counter_stats_ready else ""
        ),
        "direct_io_dormant_producers": (
            str(direct_dormant_producers) if counter_stats_ready else ""
        ),
        "direct_io_max_dormant_producers": (
            str(direct_max_dormant_producers) if counter_stats_ready else ""
        ),
        "direct_io_producer_control_dep_waits": (
            str(direct_control_dep_waits) if counter_stats_ready else ""
        ),
        "direct_io_producer_control_dep_wait_cycles": (
            str(direct_control_dep_wait_cycles) if counter_stats_ready else ""
        ),
        "direct_io_producer_control_dep_wait_cycles_per_wait": (
            f"{direct_control_dep_wait_cycles / direct_control_dep_waits:.6f}"
            if counter_stats_ready and direct_control_dep_waits > 0
            else ""
        ),
        "direct_io_producer_blocked_storage_queue": (
            str(direct_blocked_storage_queue) if counter_stats_ready else ""
        ),
        "direct_io_producer_blocked_worker_queue": (
            str(direct_blocked_worker_queue) if counter_stats_ready else ""
        ),
        "direct_io_producer_blocked_sq": (
            str(direct_blocked_sq) if counter_stats_ready else ""
        ),
        "direct_io_producer_blocked_cq": (
            str(direct_blocked_cq) if counter_stats_ready else ""
        ),
        "direct_io_producer_blocked_cid": (
            str(direct_blocked_cid) if counter_stats_ready else ""
        ),
        "direct_io_producer_blocked_invalid": (
            str(direct_blocked_invalid) if counter_stats_ready else ""
        ),
        "direct_io_producer_refill_matches_issued": (
            "1"
            if counter_stats_ready
            and direct_refill_successes == direct_producer_commands_issued
            else ("0" if counter_stats_ready else "")
        ),
        "direct_io_burst_precheck_commands": (
            str(direct_burst_precheck_commands) if counter_stats_ready else ""
        ),
        "direct_io_burst_precheck_blocks": (
            str(direct_burst_precheck_blocks) if counter_stats_ready else ""
        ),
        "direct_io_burst_precheck_blocked_commands": (
            str(direct_burst_precheck_blocked_commands)
            if counter_stats_ready
            else ""
        ),
        "direct_io_pending_commands": (
            str(direct_pending_commands) if counter_stats_ready else ""
        ),
        "direct_io_pending_commands_max": (
            str(direct_pending_commands_max) if counter_stats_ready else ""
        ),
        "direct_io_queue_sample_cycles": (
            str(direct_queue_sample_cycles)
            if counter_stats_ready and scenario.direct_io
            else ""
        ),
        "direct_io_avg_sq_occupancy": (
            fmt_float(direct_avg_sq_occupancy)
            if counter_stats_ready and scenario.direct_io
            else ""
        ),
        "direct_io_avg_cq_occupancy": (
            fmt_float(direct_avg_cq_occupancy)
            if counter_stats_ready and scenario.direct_io
            else ""
        ),
        "direct_io_avg_cid_occupancy": (
            fmt_float(direct_avg_cid_occupancy)
            if counter_stats_ready and scenario.direct_io
            else ""
        ),
        "direct_io_avg_pending_commands": (
            fmt_float(direct_avg_pending_commands)
            if counter_stats_ready and scenario.direct_io
            else ""
        ),
        "direct_io_avg_producer_inflight": (
            fmt_float(direct_avg_producer_inflight)
            if counter_stats_ready and scenario.direct_io
            else ""
        ),
        "direct_io_avg_sq_pressure_fraction": (
            fmt_float(safe_div(direct_avg_sq_occupancy or 0.0, direct_queue_capacity))
            if counter_stats_ready and scenario.direct_io
            else ""
        ),
        "direct_io_avg_cid_pressure_fraction": (
            fmt_float(safe_div(direct_avg_cid_occupancy or 0.0, direct_queue_capacity))
            if counter_stats_ready and scenario.direct_io
            else ""
        ),
        "direct_io_sq_visibility_events": (
            str(direct_sq_visibility_events) if counter_stats_ready else ""
        ),
        "direct_io_sq_visibility_cycles": (
            str(direct_sq_visibility_cycles) if counter_stats_ready else ""
        ),
        "direct_io_sq_visibility_cycles_per_event": (
            f"{direct_sq_visibility_cycles / direct_sq_visibility_events:.6f}"
            if counter_stats_ready and direct_sq_visibility_events > 0
            else ""
        ),
        "direct_io_sq_visibility_max_cycles": (
            str(direct_sq_visibility_max_cycles) if counter_stats_ready else ""
        ),
        "direct_io_batch_flushes": (
            str(direct_batch_flushes) if counter_stats_ready else ""
        ),
        "direct_io_batch_flush_commands": (
            str(direct_batch_flush_commands) if counter_stats_ready else ""
        ),
        "direct_io_batch_flush_commands_per_flush": (
            f"{direct_batch_flush_commands / direct_batch_flushes:.6f}"
            if counter_stats_ready and direct_batch_flushes > 0
            else ""
        ),
        "direct_io_batch_flush_max_commands": (
            str(direct_batch_flush_max_commands) if counter_stats_ready else ""
        ),
        "direct_io_poll_groups_created": (
            str(direct_poll_groups_created) if counter_stats_ready else ""
        ),
        "direct_io_poll_groups_completed": (
            str(direct_poll_groups_completed) if counter_stats_ready else ""
        ),
        "direct_io_poll_group_completion_ratio": (
            f"{direct_poll_groups_completed / direct_poll_groups_created:.6f}"
            if counter_stats_ready and direct_poll_groups_created > 0
            else ""
        ),
        "direct_io_commands_per_poll_group": (
            f"{direct_poll_group_commands / direct_poll_groups_created:.6f}"
            if counter_stats_ready and direct_poll_groups_created > 0
            else ""
        ),
        "direct_io_poll_group_barrier_cycles_per_group": (
            f"{direct_poll_group_barrier_cycles / direct_poll_groups_created:.6f}"
            if counter_stats_ready and direct_poll_groups_created > 0
            else ""
        ),
        "direct_io_poll_group_release_wait_events": (
            str(direct_poll_group_release_wait_events)
            if counter_stats_ready
            else ""
        ),
        "direct_io_poll_group_release_wait_cycles_per_event": (
            f"{direct_poll_group_release_wait_cycles / direct_poll_group_release_wait_events:.6f}"
            if counter_stats_ready and direct_poll_group_release_wait_events > 0
            else ""
        ),
        "direct_io_poll_group_release_wait_max_cycles": (
            str(direct_poll_group_release_wait_max_cycles)
            if counter_stats_ready
            else ""
        ),
        "direct_io_poll_tokens_created": (
            str(direct_poll_tokens_created) if counter_stats_ready else ""
        ),
        "direct_io_poll_tokens_completed": (
            str(direct_poll_tokens_completed) if counter_stats_ready else ""
        ),
        "direct_io_poll_token_completion_ratio": (
            f"{direct_poll_tokens_completed / direct_poll_tokens_created:.6f}"
            if counter_stats_ready and direct_poll_tokens_created > 0
            else ""
        ),
        "direct_io_poll_token_group_barrier_wait_cycles_per_token": (
            f"{direct_poll_token_group_barrier_wait_cycles / direct_poll_tokens_created:.6f}"
            if counter_stats_ready and direct_poll_tokens_created > 0
            else ""
        ),
        "direct_io_poll_token_group_barrier_wait_max_cycles": (
            str(direct_poll_token_group_barrier_wait_max_cycles)
            if counter_stats_ready
            else ""
        ),
        "direct_io_poll_token_group_cursor_wait_cycles_per_token": (
            f"{direct_poll_token_group_cursor_wait_cycles / direct_poll_tokens_created:.6f}"
            if counter_stats_ready and direct_poll_tokens_created > 0
            else ""
        ),
        "direct_io_poll_token_group_cursor_wait_max_cycles": (
            str(direct_poll_token_group_cursor_wait_max_cycles)
            if counter_stats_ready
            else ""
        ),
        "direct_io_poll_token_cq_poll_cycles_per_token": (
            f"{direct_poll_token_cq_poll_cycles / direct_poll_tokens_created:.6f}"
            if counter_stats_ready and direct_poll_tokens_created > 0
            else ""
        ),
        "direct_io_poll_token_cq_poll_max_cycles": (
            str(direct_poll_token_cq_poll_max_cycles)
            if counter_stats_ready
            else ""
        ),
        "direct_io_poll_token_cq_dequeue_cycles_per_token": (
            f"{direct_poll_token_cq_dequeue_cycles / direct_poll_tokens_created:.6f}"
            if counter_stats_ready and direct_poll_tokens_created > 0
            else ""
        ),
        "direct_io_poll_token_cq_dequeue_max_cycles": (
            str(direct_poll_token_cq_dequeue_max_cycles)
            if counter_stats_ready
            else ""
        ),
        "direct_io_poll_token_cid_release_cycles_per_token": (
            f"{direct_poll_token_cid_release_cycles / direct_poll_tokens_created:.6f}"
            if counter_stats_ready and direct_poll_tokens_created > 0
            else ""
        ),
        "direct_io_poll_token_cid_release_max_cycles": (
            str(direct_poll_token_cid_release_max_cycles)
            if counter_stats_ready
            else ""
        ),
        "direct_io_poll_token_release_wait_events": (
            str(direct_poll_token_release_wait_events)
            if counter_stats_ready
            else ""
        ),
        "direct_io_poll_token_release_wait_cycles_per_event": (
            f"{direct_poll_token_release_wait_cycles / direct_poll_token_release_wait_events:.6f}"
            if counter_stats_ready and direct_poll_token_release_wait_events > 0
            else ""
        ),
        "direct_io_poll_token_release_wait_max_cycles": (
            str(direct_poll_token_release_wait_max_cycles)
            if counter_stats_ready
            else ""
        ),
        "direct_io_poll_tokens_pending": (
            str(direct_poll_tokens_pending) if counter_stats_ready else ""
        ),
        "direct_io_cq_poll_wait_pending": (
            str(direct_cq_poll_wait_pending) if counter_stats_ready else ""
        ),
        "direct_io_cq_poll_wait_pending_native_reads": (
            str(direct_cq_poll_wait_pending_native_reads)
            if counter_stats_ready
            else ""
        ),
        "direct_io_cq_release_pending": (
            str(direct_cq_release_pending) if counter_stats_ready else ""
        ),
        "direct_io_cq_release_pending_dependencies": (
            str(direct_cq_release_pending_dependencies)
            if counter_stats_ready
            else ""
        ),
        "direct_io_poll_groups_open": (
            str(direct_poll_groups_open) if counter_stats_ready else ""
        ),
        "direct_io_poll_group_release_wait_open": (
            str(direct_poll_group_release_wait_open)
            if counter_stats_ready
            else ""
        ),
        "direct_io_cq_poll_wait_pending_per_poll_token": (
            fmt_float(safe_div(direct_cq_poll_wait_pending, direct_poll_tokens_pending))
            if counter_stats_ready and direct_poll_tokens_pending > 0
            else ""
        ),
        "direct_io_cq_release_pending_per_poll_token": (
            fmt_float(safe_div(direct_cq_release_pending, direct_poll_tokens_pending))
            if counter_stats_ready and direct_poll_tokens_pending > 0
            else ""
        ),
        "storage_issue_pending": (
            row.get("gids_total_storage_issue_pending", "")
            if counter_stats_ready
            else ""
        ),
        "storage_issue_pending_deferred_sq": (
            row.get("gids_total_storage_issue_pending_deferred_sq", "")
            if counter_stats_ready
            else ""
        ),
        "storage_issue_pending_sq_ticket_not_issued": (
            row.get("gids_total_storage_issue_pending_sq_ticket_not_issued", "")
            if counter_stats_ready
            else ""
        ),
        "storage_issue_pending_sq_commit_wait": (
            row.get("gids_total_storage_issue_pending_sq_commit_wait", "")
            if counter_stats_ready
            else ""
        ),
        "storage_issue_pending_sq_commit_done": (
            row.get("gids_total_storage_issue_pending_sq_commit_done", "")
            if counter_stats_ready
            else ""
        ),
        "storage_issue_pending_with_deps": (
            row.get("gids_total_storage_issue_pending_with_deps", "")
            if counter_stats_ready
            else ""
        ),
        "storage_issue_pending_ready_deps": (
            row.get("gids_total_storage_issue_pending_ready_deps", "")
            if counter_stats_ready
            else ""
        ),
        "storage_issue_pending_not_ready_deps": (
            row.get("gids_total_storage_issue_pending_not_ready_deps", "")
            if counter_stats_ready
            else ""
        ),
        "storage_issue_pending_future_deps": (
            row.get("gids_total_storage_issue_pending_future_deps", "")
            if counter_stats_ready
            else ""
        ),
        "storage_issue_pending_max_age": (
            row.get("gids_max_storage_issue_pending_age", "")
            if counter_stats_ready
            else ""
        ),
        "top_storage_issue_pending_dependency": (
            top_control_counter_summary(storage_issue_pending_dependency_kind)
            if counter_stats_ready
            else ""
        ),
        "top_storage_issue_pending_dependency_ready": (
            top_control_counter_summary(
                storage_issue_pending_dependency_ready_kind
            )
            if counter_stats_ready
            else ""
        ),
        "top_storage_issue_pending_dependency_not_ready": (
            top_control_counter_summary(
                storage_issue_pending_dependency_not_ready_kind
            )
            if counter_stats_ready
            else ""
        ),
        "top_storage_issue_pending_dependency_future": (
            top_control_counter_summary(
                storage_issue_pending_dependency_future_kind
            )
            if counter_stats_ready
            else ""
        ),
        "top_storage_issue_pending_dependency_unissued": (
            top_control_counter_summary(
                storage_issue_pending_dependency_unissued_kind
            )
            if counter_stats_ready
            else ""
        ),
        "top_storage_issue_pending_dependency_partial": (
            top_control_counter_summary(
                storage_issue_pending_dependency_partial_kind
            )
            if counter_stats_ready
            else ""
        ),
        "top_storage_issue_pending_dependency_issued_wait": (
            top_control_counter_summary(
                storage_issue_pending_dependency_issued_wait_kind
            )
            if counter_stats_ready
            else ""
        ),
        "top_storage_issue_pending_dependency_issue_after": (
            top_control_counter_summary(
                storage_issue_pending_dependency_issue_after_kind
            )
            if counter_stats_ready
            else ""
        ),
        "top_storage_issue_pending_dependency_dispatch_future": (
            top_control_counter_summary(
                storage_issue_pending_dependency_dispatch_future_kind
            )
            if counter_stats_ready
            else ""
        ),
        "top_storage_issue_pending_dependency_next_issue_future": (
            top_control_counter_summary(
                storage_issue_pending_dependency_next_issue_future_kind
            )
            if counter_stats_ready
            else ""
        ),
        "direct_io_active_lanes_per_transaction": (
            f"{direct_active_lanes / transactions_created:.6f}"
            if counter_stats_ready and transactions_created > 0
            else ""
        ),
        "transactions_created": str(transactions_created) if counter_stats_ready else "",
        "transactions_completed": str(transactions_completed) if counter_stats_ready else "",
        "legacy_l2_bridge_transactions": (
            str(legacy_l2_bridge) if counter_stats_ready else ""
        ),
        "pre_l2_pseudo_ops": str(pre_l2_pseudo_ops) if counter_stats_ready else "",
        "cache_slot_replay_requests": (
            str(cache_slot_replay_requests) if counter_stats_ready else ""
        ),
        "cache_slot_replay_completions": (
            str(cache_slot_replay_completions) if counter_stats_ready else ""
        ),
        "shader_completion_tokens": (
            str(shader_completion_tokens) if counter_stats_ready else ""
        ),
        "micro_ops_total": (
            row.get("gids_total_micro_ops", "") if counter_stats_ready else ""
        ),
        "micro_op_scoreboard_wait_cycles": (
            row.get("gids_total_micro_op_scoreboard_wait_cycles", "")
            if counter_stats_ready
            else ""
        ),
        "micro_op_sm_issue_wait_cycles": (
            row.get("gids_total_micro_op_sm_issue_wait_cycles", "")
            if counter_stats_ready
            else ""
        ),
        "micro_op_max_issue_wait_cycles": (
            row.get("gids_total_micro_op_max_issue_wait_cycles", "")
            if counter_stats_ready
            else ""
        ),
        "micro_op_scoreboard_wait_by_kind": (
            row.get("gids_micro_op_scoreboard_wait_by_kind", "")
            if counter_stats_ready
            else ""
        ),
        "micro_op_top_scoreboard_wait": (
            top_micro_op_wait_summary(
                row.get("gids_micro_op_scoreboard_wait_by_kind", "")
            )
            if counter_stats_ready
            else ""
        ),
        "micro_op_sm_wait_by_kind": (
            row.get("gids_micro_op_sm_wait_by_kind", "")
            if counter_stats_ready
            else ""
        ),
        "micro_op_max_issue_wait_by_kind": (
            row.get("gids_micro_op_max_issue_wait_by_kind", "")
            if counter_stats_ready
            else ""
        ),
        "micro_op_scoreboard_wait_edge_by_kind": (
            row.get("gids_micro_op_scoreboard_wait_edge_by_kind", "")
            if counter_stats_ready
            else ""
        ),
        "micro_op_top_scoreboard_wait_edge": (
            top_micro_op_wait_edge_summary(
                row.get("gids_micro_op_scoreboard_wait_edge_by_kind", "")
            )
            if counter_stats_ready
            else ""
        ),
        "normal_l2_mshr_held_cycles_by_gids": (
            str(normal_l2_mshr_held_cycles) if counter_stats_ready else ""
        ),
        "swarmio_commits": str(commits) if counter_stats_ready else "",
        "storage_completions": str(storage_completions) if counter_stats_ready else "",
        "storage_completion_basis": (
            storage_completion_basis if counter_stats_ready else ""
        ),
        "completion_gap": str(completion_gap) if counter_stats_ready else "",
        "storage_miops": f"{storage_miops:.6f}" if has_final_stats else "",
        "storage_completion_miops": (
            f"{storage_completion_miops:.6f}" if has_final_stats else ""
        ),
        "storage_completion_window_cycles": row.get(
            "analysis_gids_storage_completion_window_cycles", ""
        )
        if counter_stats_ready
        else "",
        "storage_completion_window_miops": (
            f"{storage_completion_window_miops:.6f}"
            if counter_stats_ready and storage_completion_window_miops > 0.0
            else ""
        ),
        "storage_completion_window_target_ratio": (
            f"{storage_completion_window_target_ratio:.6f}"
            if counter_stats_ready and storage_completion_window_miops > 0.0
            else ""
        ),
        "direct_io_completion_window_cycles": row.get(
            "analysis_gids_direct_io_completion_window_cycles", ""
        )
        if counter_stats_ready
        else "",
        "direct_io_completion_window_miops": (
            f"{direct_io_completion_window_miops:.6f}"
            if counter_stats_ready and direct_io_completion_window_miops > 0.0
            else ""
        ),
        "direct_io_completion_window_target_ratio": (
            f"{direct_io_completion_window_target_ratio:.6f}"
            if counter_stats_ready and direct_io_completion_window_miops > 0.0
            else ""
        ),
        "gids_control_addr_layout": row.get("gids_control_addr_layout", ""),
        "storage_issued_miops": (
            f"{storage_issued_miops:.6f}" if has_final_stats else ""
        ),
        "storage_issued_target_ratio": (
            f"{storage_issued_target_ratio:.6f}" if has_final_stats else ""
        ),
        "access_miops": f"{access_miops:.6f}" if has_final_stats else "",
        "target_ratio": f"{target_ratio:.6f}" if has_final_stats else "",
        "active_partitions": row.get("backend_active_partitions", ""),
        "max_partition_share": row.get("backend_max_partition_share", ""),
        "sq_full": row.get("gids_total_sq_full", ""),
        "cq_full": row.get("gids_total_cq_full", ""),
        "cid_full": row.get("gids_total_cid_full", ""),
        "sq_occupancy_max": str(sq_occupancy_max) if counter_stats_ready else "",
        "cq_occupancy_max": str(cq_occupancy_max) if counter_stats_ready else "",
        "cid_occupancy_max": str(cid_occupancy_max) if counter_stats_ready else "",
        "sq_global_occupancy_max": (
            str(sq_global_occupancy_max) if counter_stats_ready else ""
        ),
        "cq_global_occupancy_max": (
            str(cq_global_occupancy_max) if counter_stats_ready else ""
        ),
        "cid_global_occupancy_max": (
            str(cid_global_occupancy_max) if counter_stats_ready else ""
        ),
        "sq_total_occupancy_max": (
            str(sq_total_occupancy_max) if counter_stats_ready else ""
        ),
        "cq_total_occupancy_max": (
            str(cq_total_occupancy_max) if counter_stats_ready else ""
        ),
        "cid_total_occupancy_max": (
            str(cid_total_occupancy_max) if counter_stats_ready else ""
        ),
        "sq_global_total_occupancy_max": (
            str(sq_global_total_occupancy_max) if counter_stats_ready else ""
        ),
        "cq_global_total_occupancy_max": (
            str(cq_global_total_occupancy_max) if counter_stats_ready else ""
        ),
        "cid_global_total_occupancy_max": (
            str(cid_global_total_occupancy_max) if counter_stats_ready else ""
        ),
        "queue_pressure_max": queue_pressure_max,
        "queue_pressure_fraction": queue_pressure_fraction,
        "producer_saturation_warning": producer_saturation_warning,
        "backend_full": row.get("gids_total_backend_full", ""),
        "cache_full": row.get("gids_total_cache_full", ""),
        "dirty_evictions": row.get("gids_total_dirty_evictions", ""),
        "hbm_fills": row.get("gids_total_hbm_fill_requests", ""),
        "dram_cache_fills": row.get("gids_total_dram_cache_fill_requests", ""),
        "dram_cache_writebacks": row.get(
            "gids_total_dram_cache_writeback_requests", ""
        ),
        "dram_cache_fill_native_writes": row.get(
            "gids_total_dram_cache_fill_native_write_requests", ""
        ),
        "dram_cache_writeback_native_reads": row.get(
            "gids_total_dram_cache_writeback_native_read_requests", ""
        ),
        "worker_queue_full": row.get("gids_total_swarmio_worker_queue_full", ""),
        "max_dispatch_batch": row.get("gids_max_swarmio_dispatch_batch", ""),
        "worker_queue_peak": row.get("gids_max_swarmio_worker_queue", ""),
        "commit_queue_full": row.get("gids_total_swarmio_commit_queue_full", ""),
        "commit_queue_peak": row.get("gids_max_swarmio_commit_queue", ""),
        "breakdown_control_requests_per_access": (
            fmt_float(safe_div(control_requests, accesses))
            if counter_stats_ready
            else ""
        ),
        "breakdown_control_requests_per_storage_op": (
            fmt_float(safe_div(control_requests, storage_or_direct_ops))
            if counter_stats_ready
            else ""
        ),
        "breakdown_control_cycles_per_access": (
            fmt_float(safe_div(control_cycles, accesses)) if counter_stats_ready else ""
        ),
        "breakdown_control_cycles_per_storage_op": (
            fmt_float(safe_div(control_cycles, storage_or_direct_ops))
            if counter_stats_ready
            else ""
        ),
        "breakdown_control_queue_delay_per_access": (
            fmt_float(safe_div(control_queue_delay, accesses))
            if counter_stats_ready
            else ""
        ),
        "breakdown_control_queue_delay_per_storage_op": (
            fmt_float(safe_div(control_queue_delay, storage_or_direct_ops))
            if counter_stats_ready
            else ""
        ),
        "breakdown_control_native_rejections_per_access": (
            fmt_float(safe_div(control_native_rejections, accesses))
            if counter_stats_ready
            else ""
        ),
        "breakdown_control_native_rejections_per_control_chunk": (
            fmt_float(safe_div(control_native_rejections, control_native_chunks))
            if counter_stats_ready
            else ""
        ),
        "control_kind_requests": control_kind_requests if counter_stats_ready else "",
        "control_kind_bytes": control_kind_bytes if counter_stats_ready else "",
        "control_kind_chunks": control_kind_chunks if counter_stats_ready else "",
        "control_kind_native_chunks": (
            control_kind_native_chunks if counter_stats_ready else ""
        ),
        "control_kind_native_rejections": (
            control_kind_native_rejections if counter_stats_ready else ""
        ),
        "control_native_target_read_chunks": (
            control_native_target_read_chunks if counter_stats_ready else ""
        ),
        "control_native_target_write_chunks": (
            control_native_target_write_chunks if counter_stats_ready else ""
        ),
        "control_native_target_rejections": (
            control_native_target_rejections if counter_stats_ready else ""
        ),
        "control_native_target_rejection_nonzero": (
            str(control_native_target_rejection_nonzero)
            if counter_stats_ready
            else ""
        ),
        "control_native_target_rejection_balance_rel_error": (
            fmt_float(control_native_target_rejection_balance)
            if counter_stats_ready
            else ""
        ),
        "control_kind_scan_visits": (
            control_kind_scan_visits if counter_stats_ready else ""
        ),
        "control_kind_issue_wait_skips": (
            control_kind_issue_wait_skips if counter_stats_ready else ""
        ),
        "control_kind_retained_ready": (
            control_kind_retained_ready if counter_stats_ready else ""
        ),
        "top_control_requests": (
            top_control_counter_summary(control_kind_requests)
            if counter_stats_ready
            else ""
        ),
        "top_control_native_chunks": (
            top_control_counter_summary(control_kind_native_chunks)
            if counter_stats_ready
            else ""
        ),
        "top_control_native_rejections": (
            top_control_rejection_summary(control_kind_native_rejections)
            if counter_stats_ready
            else ""
        ),
        "top_control_native_rejection_rates": (
            control_rejection_rate_summary(
                control_kind_native_rejections, control_kind_native_chunks
            )
            if counter_stats_ready
            else ""
        ),
        "top_control_event_scan_visits": (
            top_control_counter_summary(control_kind_scan_visits)
            if counter_stats_ready
            else ""
        ),
        "top_control_event_issue_wait_skips": (
            top_control_counter_summary(control_kind_issue_wait_skips)
            if counter_stats_ready
            else ""
        ),
        "top_control_event_retained_ready": (
            top_control_counter_summary(control_kind_retained_ready)
            if counter_stats_ready
            else ""
        ),
        "breakdown_control_warp_issue_wait_per_access": (
            fmt_float(safe_div(control_warp_issue_wait, accesses))
            if counter_stats_ready
            else ""
        ),
        "breakdown_control_warp_issue_wait_per_storage_op": (
            fmt_float(safe_div(control_warp_issue_wait, storage_or_direct_ops))
            if counter_stats_ready
            else ""
        ),
        "breakdown_control_warp_issue_wait_per_event": (
            fmt_float(safe_div(control_warp_issue_wait, control_warp_ordered_events))
            if counter_stats_ready
            else ""
        ),
        "breakdown_control_event_scan_cycles_per_storage_op": (
            fmt_float(safe_div(control_event_scan_cycles, storage_or_direct_ops))
            if counter_stats_ready
            else ""
        ),
        "breakdown_control_event_scan_visits_per_storage_op": (
            fmt_float(safe_div(control_event_scan_visits, storage_or_direct_ops))
            if counter_stats_ready
            else ""
        ),
        "breakdown_control_event_issue_wait_skips_per_storage_op": (
            fmt_float(safe_div(control_event_issue_wait_skips, storage_or_direct_ops))
            if counter_stats_ready
            else ""
        ),
        "breakdown_control_event_retained_ready_per_storage_op": (
            fmt_float(safe_div(control_event_retained_ready, storage_or_direct_ops))
            if counter_stats_ready
            else ""
        ),
        "breakdown_control_event_erases_per_storage_op": (
            fmt_float(safe_div(control_event_erases, storage_or_direct_ops))
            if counter_stats_ready
            else ""
        ),
        "control_event_scan_cycles": (
            fmt_float(control_event_scan_cycles) if counter_stats_ready else ""
        ),
        "control_event_scan_visits": (
            fmt_float(control_event_scan_visits) if counter_stats_ready else ""
        ),
        "control_event_issue_wait_skips": (
            fmt_float(control_event_issue_wait_skips)
            if counter_stats_ready
            else ""
        ),
        "control_event_retained_ready": (
            fmt_float(control_event_retained_ready) if counter_stats_ready else ""
        ),
        "control_event_erases": (
            fmt_float(control_event_erases) if counter_stats_ready else ""
        ),
        "breakdown_metadata_requests_per_access": (
            fmt_float(safe_div(metadata_requests, accesses))
            if counter_stats_ready
            else ""
        ),
        "breakdown_metadata_bytes_per_access": (
            fmt_float(safe_div(metadata_bytes, accesses))
            if counter_stats_ready
            else ""
        ),
        "breakdown_bam_metadata_atomic_ops_per_access": row.get(
            "analysis_gids_bam_metadata_atomic_ops_per_access", ""
        )
        if counter_stats_ready
        else "",
        "breakdown_bam_metadata_atomic_ops_per_storage_op": (
            fmt_float(safe_div(bam_metadata_atomic_ops, storage_or_direct_ops))
            if counter_stats_ready
            else ""
        ),
        "breakdown_bam_metadata_atomic_bytes_per_storage_op": (
            fmt_float(safe_div(bam_metadata_atomic_bytes, storage_or_direct_ops))
            if counter_stats_ready
            else ""
        ),
        "breakdown_bam_queue_ticket_fetch_adds_per_storage_op": row.get(
            "analysis_gids_bam_queue_ticket_fetch_adds_per_storage_request", ""
        )
        if counter_stats_ready
        else "",
        "breakdown_bam_queue_lock_acquires_per_storage_op": row.get(
            "analysis_gids_bam_queue_lock_acquires_per_storage_request", ""
        )
        if counter_stats_ready
        else "",
        "breakdown_bam_queue_lock_retries_per_storage_op": row.get(
            "analysis_gids_bam_queue_lock_retries_per_storage_request", ""
        )
        if counter_stats_ready
        else "",
        "breakdown_bam_queue_lock_backoff_cycles_per_storage_op": row.get(
            "analysis_gids_bam_queue_lock_backoff_cycles_per_storage_request", ""
        )
        if counter_stats_ready
        else "",
        "breakdown_bam_cid_ticket_fetch_adds_per_storage_op": row.get(
            "analysis_gids_bam_cid_ticket_fetch_adds_per_storage_request", ""
        )
        if counter_stats_ready
        else "",
        "breakdown_bam_cid_state_fetch_ors_per_storage_op": row.get(
            "analysis_gids_bam_cid_state_fetch_ors_per_storage_request", ""
        )
        if counter_stats_ready
        else "",
        "breakdown_bam_cid_state_stores_per_storage_op": row.get(
            "analysis_gids_bam_cid_state_stores_per_storage_request", ""
        )
        if counter_stats_ready
        else "",
        "breakdown_bam_cq_pos_lock_backoff_cycles_per_storage_op": row.get(
            "analysis_gids_bam_cq_pos_lock_backoff_cycles_per_storage_request",
            "",
        )
        if counter_stats_ready
        else "",
        "breakdown_bam_cq_pos_lock_hold_cycles_per_storage_op": row.get(
            "analysis_gids_bam_cq_pos_lock_hold_cycles_per_storage_request", ""
        )
        if counter_stats_ready
        else "",
        "breakdown_cq_poll_cycles_per_storage_op": (
            fmt_float(safe_div(cq_poll_cycles, storage_or_direct_ops))
            if counter_stats_ready
            else ""
        ),
        "breakdown_cq_poll_wait_rounds_per_storage_op": (
            fmt_float(safe_div(cq_poll_wait_rounds, storage_or_direct_ops))
            if counter_stats_ready
            else ""
        ),
        "breakdown_cq_poll_wait_cycles_per_storage_op": (
            fmt_float(safe_div(cq_poll_wait_cycles, storage_or_direct_ops))
            if counter_stats_ready
            else ""
        ),
        "cq_poll_wait_scan_cycles": (
            row.get("gids_total_cq_poll_wait_scan_cycles", "")
            if counter_stats_ready
            else ""
        ),
        "cq_poll_wait_scan_visits": (
            row.get("gids_total_cq_poll_wait_scan_visits", "")
            if counter_stats_ready
            else ""
        ),
        "cq_poll_wait_native_sleep_events": (
            row.get("gids_total_cq_poll_wait_native_sleep_events", "")
            if counter_stats_ready
            else ""
        ),
        "poll_async_explicit_stages": (
            row.get("gids_poll_async_explicit_stages", "")
            if counter_stats_ready
            else ""
        ),
        "poll_async_stage_scheduled": (
            row.get("gids_poll_async_stage_scheduled", "")
            if counter_stats_ready
            else ""
        ),
        "poll_async_stage_completed": (
            row.get("gids_poll_async_stage_completed", "")
            if counter_stats_ready
            else ""
        ),
        "poll_async_stage_ready_wakeups": (
            row.get("gids_poll_async_stage_ready_wakeups", "")
            if counter_stats_ready
            else ""
        ),
        "control_capture_events_elided": (
            row.get("gids_total_control_capture_events_elided", "")
            if counter_stats_ready
            else ""
        ),
        "control_memory_partitions": (
            row.get("gids_control_memory_partitions", "")
            if counter_stats_ready
            else ""
        ),
        "control_buffer_alignment": (
            row.get("gids_control_buffer_alignment", "")
            if counter_stats_ready
            else ""
        ),
        "control_kind_target_native_chunks": (
            row.get("gids_control_kind_target_native_chunks", "")
            if counter_stats_ready
            else ""
        ),
        "control_kind_target_native_rejections": (
            row.get("gids_control_kind_target_native_rejections", "")
            if counter_stats_ready
            else ""
        ),
        "cq_poll_wait_scan_visits_per_round": (
            fmt_float(safe_div(cq_poll_wait_scan_visits, cq_poll_wait_rounds))
            if counter_stats_ready
            else ""
        ),
        "cq_poll_wait_native_sleep_events_per_round": (
            fmt_float(
                safe_div(cq_poll_wait_native_sleep_events, cq_poll_wait_rounds)
            )
            if counter_stats_ready
            else ""
        ),
        "cq_poll_wait_scan_cycles_per_round": (
            fmt_float(safe_div(cq_poll_wait_scan_cycles, cq_poll_wait_rounds))
            if counter_stats_ready
            else ""
        ),
        "breakdown_cq_scan_entries_per_storage_op": (
            fmt_float(safe_div(cq_scan_entries, storage_or_direct_ops))
            if counter_stats_ready
            else ""
        ),
        "breakdown_cq_scan_rounds_per_storage_op": (
            fmt_float(safe_div(cq_scan_rounds, storage_or_direct_ops))
            if counter_stats_ready
            else ""
        ),
        "cq_scan_entries": fmt_float(cq_scan_entries) if counter_stats_ready else "",
        "cq_scan_rounds": fmt_float(cq_scan_rounds) if counter_stats_ready else "",
        "breakdown_doorbell_cycles_per_storage_op": (
            fmt_float(
                safe_div(sq_doorbell_cycles + cq_doorbell_cycles, storage_or_direct_ops)
            )
            if counter_stats_ready
            else ""
        ),
        "breakdown_dram_cache_service_cycles_per_access": (
            fmt_float(safe_div(dram_cache_service, accesses))
            if counter_stats_ready
            else ""
        ),
        "breakdown_dram_cache_service_cycles_per_fill": (
            fmt_float(safe_div(dram_cache_service, hbm_fills))
            if counter_stats_ready
            else ""
        ),
        "breakdown_dram_cache_native_rejections_per_fill": (
            fmt_float(safe_div(dram_cache_rejections, hbm_fills))
            if counter_stats_ready
            else ""
        ),
        "breakdown_storage_queue_delay_per_storage_op": (
            fmt_float(safe_div(storage_queue_delay, storage_or_direct_ops))
            if counter_stats_ready
            else ""
        ),
        "breakdown_storage_sched_delay_per_storage_op": (
            fmt_float(safe_div(storage_sched_delay, storage_or_direct_ops))
            if counter_stats_ready
            else ""
        ),
        "breakdown_swarmio_queue_delay_per_storage_op": (
            fmt_float(safe_div(swarmio_queue_delay, storage_or_direct_ops))
            if counter_stats_ready
            else ""
        ),
        "breakdown_swarmio_sched_delay_per_storage_op": (
            fmt_float(safe_div(swarmio_sched_delay, storage_or_direct_ops))
            if counter_stats_ready
            else ""
        ),
        "breakdown_pcie_fabric_events_per_storage_op": (
            fmt_float(safe_div(pcie_fabric_events, storage_or_direct_ops))
            if counter_stats_ready
            else ""
        ),
        "breakdown_pcie_fabric_bytes_per_storage_op": (
            fmt_float(safe_div(pcie_fabric_bytes, storage_or_direct_ops))
            if counter_stats_ready
            else ""
        ),
        "breakdown_pcie_fabric_service_cycles_per_storage_op": (
            fmt_float(safe_div(pcie_fabric_service_cycles, storage_or_direct_ops))
            if counter_stats_ready
            else ""
        ),
        "breakdown_pcie_fabric_queue_delay_per_storage_op": (
            fmt_float(safe_div(pcie_fabric_queue_delay, storage_or_direct_ops))
            if counter_stats_ready
            else ""
        ),
        "breakdown_pcie_fabric_g2d_queue_delay_per_storage_op": (
            fmt_float(safe_div(pcie_fabric_g2d_queue_delay, storage_or_direct_ops))
            if counter_stats_ready
            else ""
        ),
        "breakdown_pcie_fabric_g2d_service_cycles_per_storage_op": (
            fmt_float(safe_div(pcie_fabric_g2d_service_cycles, storage_or_direct_ops))
            if counter_stats_ready
            else ""
        ),
        "breakdown_pcie_fabric_g2d_max_queue_delay": (
            fmt_float(pcie_fabric_g2d_max_queue_delay) if counter_stats_ready else ""
        ),
        "breakdown_pcie_fabric_d2g_queue_delay_per_storage_op": (
            fmt_float(safe_div(pcie_fabric_d2g_queue_delay, storage_or_direct_ops))
            if counter_stats_ready
            else ""
        ),
        "breakdown_pcie_fabric_d2g_service_cycles_per_storage_op": (
            fmt_float(safe_div(pcie_fabric_d2g_service_cycles, storage_or_direct_ops))
            if counter_stats_ready
            else ""
        ),
        "breakdown_pcie_fabric_d2g_max_queue_delay": (
            fmt_float(pcie_fabric_d2g_max_queue_delay) if counter_stats_ready else ""
        ),
        "breakdown_pcie_fabric_mmio_queue_delay_per_storage_op": (
            fmt_float(safe_div(pcie_fabric_mmio_queue_delay, storage_or_direct_ops))
            if counter_stats_ready
            else ""
        ),
        "breakdown_pcie_fabric_mmio_service_cycles_per_storage_op": (
            fmt_float(safe_div(pcie_fabric_mmio_service_cycles, storage_or_direct_ops))
            if counter_stats_ready
            else ""
        ),
        "breakdown_pcie_fabric_mmio_max_queue_delay": (
            fmt_float(pcie_fabric_mmio_max_queue_delay) if counter_stats_ready else ""
        ),
        "breakdown_shader_replay_wait_cycles_per_access": (
            fmt_float(safe_div(shader_replay_wait_cycles, accesses))
            if counter_stats_ready
            else ""
        ),
        "breakdown_shader_replay_ldst_wait_cycles_per_access": (
            fmt_float(safe_div(shader_replay_ldst_wait_cycles, accesses))
            if counter_stats_ready
            else ""
        ),
        "breakdown_shader_replay_ldst_wait_cycles_per_instruction": (
            fmt_float(
                safe_div(
                    shader_replay_ldst_wait_cycles,
                    shader_replay_ldst_instructions,
                )
            )
            if counter_stats_ready
            else ""
        ),
        "breakdown_stall_cycles_per_access": (
            fmt_float(safe_div(stall_cycles, accesses)) if counter_stats_ready else ""
        ),
        "breakdown_writebacks_per_storage_op": (
            fmt_float(safe_div(writeback_ops, storage_ops))
            if counter_stats_ready
            else ""
        ),
        "breakdown_writeback_latency_cycles_per_writeback": (
            fmt_float(safe_div(writeback_latency_cycles, writeback_ops))
            if counter_stats_ready
            else ""
        ),
        "cid_release_ratio": row.get("analysis_gids_cid_release_ratio", ""),
        "commit_completion_ratio": row.get(
            "analysis_gids_swarmio_commit_completion_ratio", ""
        ),
        "dram_cache_completion_ratio": row.get(
            "analysis_gids_dram_cache_native_event_completion_ratio", ""
        ),
        "direct_io_completion_ratio": row.get(
            "analysis_gids_direct_io_completion_ratio", ""
        ),
        "cq_release_pending": (
            row.get("gids_total_cq_release_pending", "")
            if counter_stats_ready
            else ""
        ),
        "cq_release_max_pending": (
            row.get("gids_max_cq_release_pending", "")
            if counter_stats_ready
            else ""
        ),
        "cq_release_events": (
            row.get("gids_total_cq_release_events", "")
            if counter_stats_ready
            else ""
        ),
        "cq_release_completions": (
            row.get("gids_total_cq_release_completions", "")
            if counter_stats_ready
            else ""
        ),
        "cq_release_completion_ratio": (
            fmt_float(safe_div(cq_release_completions, cq_release_events))
            if counter_stats_ready
            else ""
        ),
        "cq_release_scan_visits": (
            row.get("gids_total_cq_release_scan_visits", "")
            if counter_stats_ready
            else ""
        ),
        "cq_release_scan_visits_per_release": (
            fmt_float(safe_div(cq_release_scan_visits, cq_release_events))
            if counter_stats_ready
            else ""
        ),
        "cq_release_dependency_wait_events": (
            row.get("gids_total_cq_release_dependency_wait_events", "")
            if counter_stats_ready
            else ""
        ),
        "cq_release_dependency_wait_cycles": (
            row.get("gids_total_cq_release_dependency_wait_cycles", "")
            if counter_stats_ready
            else ""
        ),
        "cq_release_dependency_wait_cycles_per_release": (
            fmt_float(
                safe_div(cq_release_dependency_wait_cycles, cq_release_events)
            )
            if counter_stats_ready
            else ""
        ),
        "cq_release_dependency_max_wait_cycles": (
            row.get("gids_max_cq_release_dependency_wait_cycles", "")
            if counter_stats_ready
            else ""
        ),
        "cq_release_dependency_blocked_kind": (
            cq_release_dependency_blocked_kind
            if counter_stats_ready
            else ""
        ),
        "cq_release_dependency_blocked_not_ready_kind": (
            cq_release_dependency_blocked_not_ready_kind
            if counter_stats_ready
            else ""
        ),
        "cq_release_dependency_blocked_future_kind": (
            cq_release_dependency_blocked_future_kind
            if counter_stats_ready
            else ""
        ),
        "top_cq_release_dependency_blocked": (
            top_control_counter_summary(cq_release_dependency_blocked_kind)
            if counter_stats_ready
            else ""
        ),
        "top_cq_release_dependency_not_ready": (
            top_control_counter_summary(
                cq_release_dependency_blocked_not_ready_kind
            )
            if counter_stats_ready
            else ""
        ),
        "top_cq_release_dependency_future": (
            top_control_counter_summary(cq_release_dependency_blocked_future_kind)
            if counter_stats_ready
            else ""
        ),
        "cq_release_pending_dependency_kind": (
            cq_release_pending_dependency_kind
            if counter_stats_ready
            else ""
        ),
        "cq_release_pending_dependency_ready_kind": (
            cq_release_pending_dependency_ready_kind
            if counter_stats_ready
            else ""
        ),
        "cq_release_pending_dependency_not_ready_kind": (
            cq_release_pending_dependency_not_ready_kind
            if counter_stats_ready
            else ""
        ),
        "cq_release_pending_dependency_future_kind": (
            cq_release_pending_dependency_future_kind
            if counter_stats_ready
            else ""
        ),
        "top_cq_release_pending_dependency": (
            top_control_counter_summary(cq_release_pending_dependency_kind)
            if counter_stats_ready
            else ""
        ),
        "top_cq_release_pending_dependency_ready": (
            top_control_counter_summary(cq_release_pending_dependency_ready_kind)
            if counter_stats_ready
            else ""
        ),
        "top_cq_release_pending_dependency_not_ready": (
            top_control_counter_summary(
                cq_release_pending_dependency_not_ready_kind
            )
            if counter_stats_ready
            else ""
        ),
        "top_cq_release_pending_dependency_future": (
            top_control_counter_summary(cq_release_pending_dependency_future_kind)
            if counter_stats_ready
            else ""
        ),
        "top_cq_release_pending_dependency_unissued": (
            top_control_counter_summary(cq_release_pending_dependency_unissued_kind)
            if counter_stats_ready
            else ""
        ),
        "top_cq_release_pending_dependency_partial": (
            top_control_counter_summary(cq_release_pending_dependency_partial_kind)
            if counter_stats_ready
            else ""
        ),
        "top_cq_release_pending_dependency_issued_wait": (
            top_control_counter_summary(
                cq_release_pending_dependency_issued_wait_kind
            )
            if counter_stats_ready
            else ""
        ),
        "top_cq_release_pending_dependency_issue_after": (
            top_control_counter_summary(
                cq_release_pending_dependency_issue_after_kind
            )
            if counter_stats_ready
            else ""
        ),
        "top_cq_release_pending_dependency_dispatch_future": (
            top_control_counter_summary(
                cq_release_pending_dependency_dispatch_future_kind
            )
            if counter_stats_ready
            else ""
        ),
        "top_cq_release_pending_dependency_next_issue_future": (
            top_control_counter_summary(
                cq_release_pending_dependency_next_issue_future_kind
            )
            if counter_stats_ready
            else ""
        ),
        "transaction_completion_ratio": row.get(
            "analysis_gids_transaction_completion_ratio", ""
        ),
        "legacy_l2_bridge_ratio": row.get(
            "analysis_gids_legacy_l2_bridge_ratio", ""
        ),
        "cache_slot_replay_completion_ratio": row.get(
            "analysis_gids_cache_slot_replay_completion_ratio", ""
        ),
        "direct_io_request_fraction": row.get(
            "analysis_gids_direct_io_requests_per_storage_request", ""
        ),
        "storage_only_reference_miops": f"{scenario.expected_effective_miops:.6f}",
        "full_or_direct_target_ratio": (
            f"{target_ratio:.6f}" if has_final_stats else ""
        ),
        "full_or_direct_issued_target_ratio": (
            f"{storage_issued_target_ratio:.6f}" if has_final_stats else ""
        ),
        "summary_csv": str(summary_path),
        "runner_command": shlex.join(command),
    }


def write_rows(path: Path, rows: list[dict[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    with path.open("w", newline="") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def load_standalone_swarmio(summary_path: Path) -> dict[int, dict[str, str]]:
    if not summary_path.exists():
        return {}
    rows_by_su: dict[int, dict[str, str]] = {}
    with summary_path.open(newline="") as csv_file:
        for row in csv.DictReader(csv_file):
            if row.get("kind") not in ("swarmio_scalability", "swarmio_target"):
                continue
            service_units = as_int(row.get("swarmio_service_units"))
            if service_units <= 0:
                continue
            sim_ops = as_float(row.get("sim_ops_per_sec"), 0.0)
            rows_by_su[service_units] = {
                "storage_only_miops": fmt_float(sim_ops / 1_000_000.0),
                "storage_only_source": row.get("scenario", "standalone"),
                "storage_only_error_pct": row.get("storage_only_error_pct", ""),
            }
    return rows_by_su


def best_row(rows: list[dict[str, str]], mode: str) -> dict[str, str] | None:
    candidates = [row for row in rows if row.get("path_mode") == mode]
    candidates = [row for row in candidates if row.get("status") == "OK"]
    candidates = [
        row
        for row in candidates
        if row.get("evaluation_class") == "closed_loop_complete"
    ]
    if not candidates:
        return None
    return max(candidates, key=lambda row: as_float(row.get("storage_miops"), 0.0))


def emit_three_way_report(
    out_dir: Path,
    rows: list[dict[str, str]],
    standalone_summary: Path,
) -> None:
    grouped: dict[tuple[str, int], list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        suite = row.get("suite", "")
        if not suite.startswith("swarmio"):
            continue
        backend_model = row.get("storage_backend_model", "unknown")
        service_units = as_int(row.get("swarmio_service_units"))
        if service_units > 0:
            grouped[(backend_model, service_units)].append(row)

    standalone = load_standalone_swarmio(standalone_summary)
    report_rows: list[dict[str, str]] = []
    for backend_model, service_units in sorted(grouped):
        service_rows = grouped[(backend_model, service_units)]
        direct = best_row(service_rows, "direct-io")
        full = best_row(service_rows, "gids-full-path")
        reference = direct or full or service_rows[0]
        expected = reference.get("expected_effective_miops", "")
        if backend_model == "swarmio_artifact":
            storage_only = standalone.get(service_units, {})
            storage_only_miops = storage_only.get("storage_only_miops", expected)
            storage_only_source = storage_only.get(
                "storage_only_source", "sustained_target_envelope"
            )
            storage_only_error_pct = storage_only.get("storage_only_error_pct", "")
        else:
            storage_only_miops = expected or reference.get("target_miops", "")
            storage_only_source = "scenario_expected_target_envelope"
            storage_only_error_pct = "0.000000" if storage_only_miops else ""
        storage_only_value = as_float(storage_only_miops)
        direct_miops_text = direct.get("storage_miops", "") if direct else ""
        full_miops_text = full.get("storage_miops", "") if full else ""
        direct_miops = as_float(direct_miops_text) if direct_miops_text else None
        full_miops = as_float(full_miops_text) if full_miops_text else None
        report_rows.append(
            {
                "storage_backend_model": backend_model,
                "service_units": str(service_units),
                "target_miops": reference.get("target_miops", ""),
                "storage_only_miops": storage_only_miops,
                "storage_only_source": storage_only_source,
                "storage_only_error_pct": storage_only_error_pct,
                "direct_scenario": direct.get("scenario", "") if direct else "",
                "direct_status": direct.get("status", "") if direct else "",
                "direct_evaluation_class": (
                    direct.get("evaluation_class", "") if direct else ""
                ),
                "direct_miops": direct_miops_text,
                "direct_error_pct": fmt_float(
                    pct_delta(direct_miops, storage_only_value)
                    if direct_miops is not None
                    else None
                ),
                "direct_vs_storage_only": fmt_float(
                    safe_div(direct_miops, storage_only_value)
                    if direct_miops is not None
                    else None
                ),
                "full_scenario": full.get("scenario", "") if full else "",
                "full_status": full.get("status", "") if full else "",
                "full_evaluation_class": (
                    full.get("evaluation_class", "") if full else ""
                ),
                "full_miops": full_miops_text,
                "full_error_pct": fmt_float(
                    pct_delta(full_miops, storage_only_value)
                    if full_miops is not None
                    else None
                ),
                "full_vs_storage_only": fmt_float(
                    safe_div(full_miops, storage_only_value)
                    if full_miops is not None
                    else None
                ),
                "full_vs_direct": fmt_float(
                    safe_div(full_miops, direct_miops)
                    if full_miops is not None and direct_miops is not None
                    else None
                ),
                "direct_queue_pressure_fraction": (
                    direct.get("queue_pressure_fraction", "") if direct else ""
                ),
                "direct_producer_saturation_warning": (
                    direct.get("producer_saturation_warning", "") if direct else ""
                ),
                "full_queue_pressure_fraction": (
                    full.get("queue_pressure_fraction", "") if full else ""
                ),
                "full_producer_saturation_warning": (
                    full.get("producer_saturation_warning", "") if full else ""
                ),
                "direct_pcie_fabric_queue_delay_per_storage_op": (
                    direct.get("breakdown_pcie_fabric_queue_delay_per_storage_op", "")
                    if direct
                    else ""
                ),
                "direct_pcie_fabric_d2g_queue_delay_per_storage_op": (
                    direct.get(
                        "breakdown_pcie_fabric_d2g_queue_delay_per_storage_op", ""
                    )
                    if direct
                    else ""
                ),
                "direct_pcie_fabric_d2g_service_cycles_per_storage_op": (
                    direct.get(
                        "breakdown_pcie_fabric_d2g_service_cycles_per_storage_op", ""
                    )
                    if direct
                    else ""
                ),
                "direct_pcie_fabric_d2g_max_queue_delay": (
                    direct.get("breakdown_pcie_fabric_d2g_max_queue_delay", "")
                    if direct
                    else ""
                ),
                "direct_control_cycles_per_storage_op": (
                    direct.get("breakdown_control_cycles_per_storage_op", "")
                    if direct
                    else ""
                ),
                "direct_control_event_scan_visits_per_storage_op": (
                    direct.get(
                        "breakdown_control_event_scan_visits_per_storage_op", ""
                    )
                    if direct
                    else ""
                ),
                "direct_control_event_issue_wait_skips_per_storage_op": (
                    direct.get(
                        "breakdown_control_event_issue_wait_skips_per_storage_op",
                        "",
                    )
                    if direct
                    else ""
                ),
                "direct_top_control_native_rejection_rates": (
                    direct.get("top_control_native_rejection_rates", "")
                    if direct
                    else ""
                ),
                "direct_top_control_event_scan_visits": (
                    direct.get("top_control_event_scan_visits", "")
                    if direct
                    else ""
                ),
                "direct_top_control_event_issue_wait_skips": (
                    direct.get("top_control_event_issue_wait_skips", "")
                    if direct
                    else ""
                ),
                "full_pcie_fabric_queue_delay_per_storage_op": (
                    full.get("breakdown_pcie_fabric_queue_delay_per_storage_op", "")
                    if full
                    else ""
                ),
                "full_pcie_fabric_d2g_queue_delay_per_storage_op": (
                    full.get(
                        "breakdown_pcie_fabric_d2g_queue_delay_per_storage_op", ""
                    )
                    if full
                    else ""
                ),
                "full_pcie_fabric_d2g_service_cycles_per_storage_op": (
                    full.get(
                        "breakdown_pcie_fabric_d2g_service_cycles_per_storage_op", ""
                    )
                    if full
                    else ""
                ),
                "full_pcie_fabric_d2g_max_queue_delay": (
                    full.get("breakdown_pcie_fabric_d2g_max_queue_delay", "")
                    if full
                    else ""
                ),
                "full_shader_replay_wait_cycles_per_access": (
                    full.get("breakdown_shader_replay_wait_cycles_per_access", "")
                    if full
                    else ""
                ),
                "full_shader_replay_ldst_wait_cycles_per_access": (
                    full.get(
                        "breakdown_shader_replay_ldst_wait_cycles_per_access", ""
                    )
                    if full
                    else ""
                ),
                "full_shader_replay_ldst_wait_cycles_per_instruction": (
                    full.get(
                        "breakdown_shader_replay_ldst_wait_cycles_per_instruction",
                        "",
                    )
                    if full
                    else ""
                ),
                "full_control_cycles_per_access": (
                    full.get("breakdown_control_cycles_per_access", "")
                    if full
                    else ""
                ),
                "full_control_cycles_per_storage_op": (
                    full.get("breakdown_control_cycles_per_storage_op", "")
                    if full
                    else ""
                ),
                "full_control_event_scan_visits_per_storage_op": (
                    full.get(
                        "breakdown_control_event_scan_visits_per_storage_op", ""
                    )
                    if full
                    else ""
                ),
                "full_control_event_issue_wait_skips_per_storage_op": (
                    full.get(
                        "breakdown_control_event_issue_wait_skips_per_storage_op",
                        "",
                    )
                    if full
                    else ""
                ),
                "full_metadata_requests_per_access": (
                    full.get("breakdown_metadata_requests_per_access", "")
                    if full
                    else ""
                ),
                "full_bam_metadata_atomic_ops_per_storage_op": (
                    full.get(
                        "breakdown_bam_metadata_atomic_ops_per_storage_op", ""
                    )
                    if full
                    else ""
                ),
                "full_hbm_fill_cycles_per_fill": (
                    full.get("breakdown_dram_cache_service_cycles_per_fill", "")
                    if full
                    else ""
                ),
                "full_bam_queue_lock_backoff_cycles_per_storage_op": (
                    full.get(
                        "breakdown_bam_queue_lock_backoff_cycles_per_storage_op",
                        "",
                    )
                    if full
                    else ""
                ),
                "full_bam_cid_state_fetch_ors_per_storage_op": (
                    full.get(
                        "breakdown_bam_cid_state_fetch_ors_per_storage_op", ""
                    )
                    if full
                    else ""
                ),
                "full_bam_cid_state_stores_per_storage_op": (
                    full.get("breakdown_bam_cid_state_stores_per_storage_op", "")
                    if full
                    else ""
                ),
                "full_bam_cq_pos_lock_backoff_cycles_per_storage_op": (
                    full.get(
                        "breakdown_bam_cq_pos_lock_backoff_cycles_per_storage_op",
                        "",
                    )
                    if full
                    else ""
                ),
                "full_bam_cq_pos_lock_hold_cycles_per_storage_op": (
                    full.get(
                        "breakdown_bam_cq_pos_lock_hold_cycles_per_storage_op", ""
                    )
                    if full
                    else ""
                ),
                "full_storage_queue_delay_per_storage_op": (
                    full.get("breakdown_storage_queue_delay_per_storage_op", "")
                    if full
                    else ""
                ),
                "full_swarmio_queue_delay_per_storage_op": (
                    full.get("breakdown_swarmio_queue_delay_per_storage_op", "")
                    if full
                    else ""
                ),
                "full_control_rejections_per_access": (
                    full.get("breakdown_control_native_rejections_per_access", "")
                    if full
                    else ""
                ),
                "full_control_rejections_per_control_chunk": (
                    full.get(
                        "breakdown_control_native_rejections_per_control_chunk", ""
                    )
                    if full
                    else ""
                ),
                "full_top_control_requests": (
                    full.get("top_control_requests", "") if full else ""
                ),
                "full_top_control_native_rejections": (
                    full.get("top_control_native_rejections", "") if full else ""
                ),
                "full_top_control_native_rejection_rates": (
                    full.get("top_control_native_rejection_rates", "")
                    if full
                    else ""
                ),
                "full_top_control_event_scan_visits": (
                    full.get("top_control_event_scan_visits", "") if full else ""
                ),
                "full_top_control_event_issue_wait_skips": (
                    full.get("top_control_event_issue_wait_skips", "")
                    if full
                    else ""
                ),
                "full_sq_occupancy_max": (
                    full.get("sq_occupancy_max", "") if full else ""
                ),
                "full_cq_occupancy_max": (
                    full.get("cq_occupancy_max", "") if full else ""
                ),
                "full_cid_occupancy_max": (
                    full.get("cid_occupancy_max", "") if full else ""
                ),
            }
        )

    if not report_rows:
        return

    csv_path = out_dir / "three_way_summary.csv"
    write_rows(csv_path, report_rows)

    md_lines = [
        "# GIDS Three-Way SwarmIO Path Report",
        "",
        "| Backend | SU | Storage-only MIOPS | Direct raw MIOPS | Direct error | Full GIDS MIOPS | Full error | Full/Direct | Main full-path signals |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |",
    ]
    for row in report_rows:
        direct_error = (
            f"{row['direct_error_pct']}%" if row["direct_error_pct"] else ""
        )
        full_error = f"{row['full_error_pct']}%" if row["full_error_pct"] else ""
        signals = (
            "direct eval={direct_eval}, full eval={full_eval}, "
            "direct pressure={direct_pressure}, direct note={direct_note}, "
            "full pressure={full_pressure}, full note={full_note}, "
            "direct control cyc/op={direct_control}, "
            "direct control scan/op={direct_control_scan}, "
            "full control cyc/access={control}, full control cyc/op={control_op}, "
            "full control scan/op={control_scan}, "
            "full control issue-skip/op={control_issue_skip}, "
            "full top event scans={top_event_scans}, "
            "full top issue skips={top_issue_skips}, "
            "metadata req/access={metadata_req}, "
            "metadata atomics/op={metadata_atomics}, HBM fill cyc/fill={hbm}, "
            "storage qdelay/op={storage_q}, SwarmIO qdelay/op={swq}, "
            "P2P qdelay/op={pcie}, "
            "P2P D2G qdelay/op={pcie_d2g}, "
            "P2P D2G service/op={pcie_d2g_service}, "
            "P2P D2G max qdelay={pcie_d2g_max}, "
            "replay wait/access={replay}, "
            "replay LDST wait/access={replay_ldst}, "
            "queue lock backoff/op={queue_backoff}, "
            "CID fetch_or/op={cid_fetch_or}, CID store/op={cid_store}, "
            "CQ pos lock backoff/op={cq_pos_backoff}, "
            "CQ pos lock hold/op={cq_pos_hold}, "
            "max SQ/CQ/CID={sq_occ}/{cq_occ}/{cid_occ}, "
            "control reject/access={reject}, control reject/chunk={reject_rate}, "
            "full top control requests={top_requests}, "
            "top control rejects={top_rejects}, "
            "top reject rates={top_reject_rates}"
        ).format(
            direct_eval=row["direct_evaluation_class"],
            full_eval=row["full_evaluation_class"],
            control=row["full_control_cycles_per_access"],
            control_op=row["full_control_cycles_per_storage_op"],
            direct_control=row["direct_control_cycles_per_storage_op"],
            direct_control_scan=row[
                "direct_control_event_scan_visits_per_storage_op"
            ],
            control_scan=row[
                "full_control_event_scan_visits_per_storage_op"
            ],
            control_issue_skip=row[
                "full_control_event_issue_wait_skips_per_storage_op"
            ],
            top_event_scans=row["full_top_control_event_scan_visits"],
            top_issue_skips=row[
                "full_top_control_event_issue_wait_skips"
            ],
            metadata_req=row["full_metadata_requests_per_access"],
            metadata_atomics=row[
                "full_bam_metadata_atomic_ops_per_storage_op"
            ],
            direct_pressure=row["direct_queue_pressure_fraction"],
            direct_note=row["direct_producer_saturation_warning"],
            full_pressure=row["full_queue_pressure_fraction"],
            full_note=row["full_producer_saturation_warning"],
            hbm=row["full_hbm_fill_cycles_per_fill"],
            storage_q=row["full_storage_queue_delay_per_storage_op"],
            swq=row["full_swarmio_queue_delay_per_storage_op"],
            pcie=row["full_pcie_fabric_queue_delay_per_storage_op"],
            pcie_d2g=row["full_pcie_fabric_d2g_queue_delay_per_storage_op"],
            pcie_d2g_service=row[
                "full_pcie_fabric_d2g_service_cycles_per_storage_op"
            ],
            pcie_d2g_max=row["full_pcie_fabric_d2g_max_queue_delay"],
            replay=row["full_shader_replay_wait_cycles_per_access"],
            replay_ldst=row["full_shader_replay_ldst_wait_cycles_per_access"],
            queue_backoff=row[
                "full_bam_queue_lock_backoff_cycles_per_storage_op"
            ],
            cid_fetch_or=row["full_bam_cid_state_fetch_ors_per_storage_op"],
            cid_store=row["full_bam_cid_state_stores_per_storage_op"],
            cq_pos_backoff=row[
                "full_bam_cq_pos_lock_backoff_cycles_per_storage_op"
            ],
            cq_pos_hold=row["full_bam_cq_pos_lock_hold_cycles_per_storage_op"],
            sq_occ=row["full_sq_occupancy_max"],
            cq_occ=row["full_cq_occupancy_max"],
            cid_occ=row["full_cid_occupancy_max"],
            reject=row["full_control_rejections_per_access"],
            reject_rate=row["full_control_rejections_per_control_chunk"],
            top_requests=row["full_top_control_requests"],
            top_rejects=row["full_top_control_native_rejections"],
            top_reject_rates=row["full_top_control_native_rejection_rates"],
        )
        md_lines.append(
            "| {backend} | {su} | {storage} | {direct} | {direct_error} | {full} | "
            "{full_error} | {full_direct} | {signals} |".format(
                backend=row["storage_backend_model"],
                su=row["service_units"],
                storage=row["storage_only_miops"],
                direct=row["direct_miops"],
                direct_error=direct_error,
                full=row["full_miops"],
                full_error=full_error,
                full_direct=row["full_vs_direct"],
                signals=signals,
            )
        )
    md_lines.extend(
        [
            "",
            "For `swarmio_artifact`, Storage-only is loaded from the standalone "
            "SwarmIO calibration summary when available. For "
            "`target_ssd_envelope`, Storage-only is the scenario expected target "
            "envelope, so emulator-worker overhead is not mixed into architecture "
            "rows. Direct raw keeps GPU-side SQ/CQ/CID and polling but bypasses "
            "the software DRAM-cache probe/fill. Full GIDS includes the BaM-like "
            "software cache, storage service, and native HBM fill/control sidecar.",
            "Only rows tagged closed_loop_complete are selected for direct/full "
            "three-way comparison. Timeboxed saturation rows are pressure snapshots: "
            "use them to diagnose queue/CQ/CID pressure, not as accuracy numbers.",
            "",
        ]
    )
    (out_dir / "three_way_report.md").write_text("\n".join(md_lines), encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--profile",
        choices=("smoke", "persistent", "saturation", "iodepth", "full"),
        default="smoke",
    )
    parser.add_argument(
        "--scenarios",
        type=csv_values,
        default=(),
        help="Comma-separated scenario names. Defaults to every scenario in the profile.",
    )
    parser.add_argument("--manifest", type=Path, default=SCADA_MANIFEST)
    parser.add_argument("--benchmark", default=SCADA_BENCHMARK)
    parser.add_argument(
        "--config-variant",
        default="canonical",
        help=(
            "Geometry overrides applied on top of the canonical config selected "
            "by --system-profile. canonical is recommended for calibrated rows."
        ),
    )
    parser.add_argument(
        "--system-profile",
        choices=tuple(INTEGRATED_SYSTEM_PROFILES),
        default=DEFAULT_SYSTEM_PROFILE,
        help=(
            "Integrated GPU/PCIe calibration profile. bam_a100_gen4 uses the "
            "A100 1410 MHz config; h100_gen5_exploration uses H100 1980 MHz."
        ),
    )
    parser.add_argument(
        "--ssd-latency-profile",
        choices=tuple(
            INTEGRATED_SYSTEM_PROFILES[DEFAULT_SYSTEM_PROFILE].storage_latency_cycles
        ),
        default=DEFAULT_SSD_LATENCY_PROFILE,
        help=(
            "Measured storage latency source: Optane 11 us or Samsung 324 us. "
            "Cycles are derived from the selected GPU core clock."
        ),
    )
    parser.add_argument(
        "--gpgpusim-config",
        type=Path,
        default=None,
        help=(
            "Explicit AccelSim config. By default the canonical A100 or H100 "
            "config paired with --system-profile is used."
        ),
    )
    parser.add_argument(
        "--config-overrides",
        default="",
        help=(
            "Semicolon-separated gpgpusim.config overrides forwarded after "
            "the variant. This is used by the validated idle-SM slice while "
            "retaining canonical H100 clocks and all 40 HBM partitions."
        ),
    )
    parser.add_argument("--max-cycle", type=int, default=1_000_000)
    parser.add_argument(
        "--storage-latency-cycles",
        type=int,
        default=0,
        help=(
            "Explicitly override the measured profile latency. 0 selects "
            "--system-profile/--ssd-latency-profile. Values below 1000 cycles "
            "are accepted only as explicitly labeled synthetic smoke inputs."
        ),
    )
    parser.add_argument(
        "--drain-extra-cycle",
        type=int,
        default=500_000,
        help=(
            "Requested GIDS completion-drain extra-cycle guard. 0 preserves "
            "the lower-level runner's unlimited simulator-side drain; "
            "positive values are raised to each scenario's minimum guard."
        ),
    )
    parser.add_argument("--timeout", type=int, default=300)
    parser.add_argument(
        "--timeout-signal",
        choices=("auto", "TERM", "INT"),
        default="auto",
        help=(
            "Forwarded to run_fixed_backend_matrix.py. auto lets GIDS rows use "
            "SIGINT graceful stat dumps while non-GIDS rows keep legacy TERM."
        ),
    )
    parser.add_argument(
        "--target-partitions",
        type=int,
        default=1,
        help=(
            "Forwarded GIDS_STORAGE_TARGET_PARTITIONS divisor. The storage "
            "scheduler is global, so 1 keeps scenario target MIOPS as a global "
            "device envelope."
        ),
    )
    parser.add_argument(
        "--gids-pcie-fabric-bytes-per-cycle",
        default="profile",
        help=(
            "Forwarded GIDS_PCIE_FABRIC_BYTES_PER_CYCLE. profile selects "
            "18 B/cycle for A100/Gen4 or 32 B/cycle for H100/Gen5; pass a "
            "positive numeric value for an explicit ablation."
        ),
    )
    parser.add_argument(
        "--gids-pcie-fabric-base-cycles",
        default="0",
        help="Forwarded GIDS_PCIE_FABRIC_BASE_CYCLES.",
    )
    parser.add_argument(
        "--gids-pcie-fabric-g2d-lanes",
        default="1",
        help="Forwarded GIDS_PCIE_FABRIC_G2D_LANES.",
    )
    parser.add_argument(
        "--gids-pcie-fabric-d2g-lanes",
        default="1",
        help="Forwarded GIDS_PCIE_FABRIC_D2G_LANES.",
    )
    parser.add_argument(
        "--gids-pcie-fabric-mmio-lanes",
        default="1",
        help="Forwarded GIDS_PCIE_FABRIC_MMIO_LANES.",
    )
    parser.add_argument(
        "--gids-micro-op-stream-policy",
        choices=("unified", "split_replay", "async_replay"),
        default="unified",
        help=(
            "Forwarded GIDS_MICRO_OP_STREAM_POLICY. unified is the default "
            "BaM-like single warp stream; split_replay/async_replay are "
            "optimized/reference-reuse ablation policies for replay-token "
            "issue modeling."
        ),
    )
    parser.add_argument(
        "--gids-dram-cache-native-req-bytes",
        default="64",
        help=(
            "Forwarded GIDS_DRAM_CACHE_NATIVE_REQ_BYTES. The calibrated "
            "integrated default is 64 B; use 32/64/128 for HBM chunk "
            "sensitivity. 'record' is retained only as a labeled legacy "
            "synthetic one-request-per-record override."
        ),
    )
    parser.add_argument(
        "--gids-storage-backend-model",
        choices=("target_ssd_envelope", "swarmio_artifact"),
        default="swarmio_artifact",
        help=(
            "Forwarded to run_fixed_backend_matrix.py. Use "
            "target_ssd_envelope to remove SwarmIO emulator worker/commit "
            "queues from architecture rows."
        ),
    )
    parser.add_argument(
        "--gids-storage-backend-models",
        type=csv_values,
        default=(),
        help=(
            "Comma-separated backend models to run in one aggregate report, "
            "for example swarmio_artifact,target_ssd_envelope. When set, "
            "this overrides --gids-storage-backend-model."
        ),
    )
    parser.add_argument(
        "--gids-swarmio-worker-queue-size",
        type=int,
        default=4096,
        help=(
            "Forwarded GIDS_SWARMIO_WORKER_QUEUE_SIZE. The 4096 default "
            "matches the SwarmIO Makefile/Kbuild fallback; pass 32768 for the "
            "checked-in production configs. Small values are useful for "
            "dependency-ready worker wake regression guards."
        ),
    )
    parser.add_argument(
        "--gids-intercept-path",
        choices=("l2_miss", "pre_l2_pseudo_op"),
        default="pre_l2_pseudo_op",
        help=(
            "Forwarded GIDS_INTERCEPT_PATH. The BaM/SwarmIO artifact matrix "
            "defaults to pre_l2_pseudo_op so storage-window accesses do not "
            "hold normal L2/MSHR resources. Use l2_miss for legacy "
            "compatibility regression rows."
        ),
    )
    parser.add_argument(
        "--gids-completion-path",
        choices=("original_mem_fetch", "cache_slot_replay"),
        default="cache_slot_replay",
        help=(
            "Forwarded GIDS_COMPLETION_PATH. cache_slot_replay waits for the "
            "native cache-slot HBM replay path before shader token release."
        ),
    )
    parser.add_argument(
        "--reads-per-thread-scale",
        type=int,
        default=1,
        help=(
            "Multiply each selected scenario's reads_per_thread. Cold/unique "
            "rows expand locality_pages; same-page coalescing rows preserve "
            "their fixed locality."
        ),
    )
    parser.add_argument(
        "--producer-burst-loads",
        type=int,
        default=0,
        help=(
            "Override GIDS_SCADA_BURST_LOADS for persistent_burst proxy rows. "
            "Default 0 keeps the scenario value, currently 4."
        ),
    )
    parser.add_argument(
        "--direct-io-async-depth",
        type=int,
        default=0,
        help=(
            "Override GIDS_DIRECT_IO_ASYNC_DEPTH for direct-I/O scenarios. "
            "Default 0 keeps each scenario value."
        ),
    )
    parser.add_argument(
        "--direct-io-producer-commands",
        type=int,
        default=0,
        help=(
            "Override GIDS_DIRECT_IO_PRODUCER_COMMANDS for direct-I/O scenarios. "
            "0 keeps the runtime default, which uses the async depth. Use this "
            "for scaled BaM nvm-block-bench/QD saturation calibration where one "
            "simulated producer stands in for a longer raw benchmark command stream."
        ),
    )
    parser.add_argument(
        "--direct-io-producer-residency",
        type=int,
        default=0,
        help=(
            "Override GIDS_DIRECT_IO_PRODUCER_RESIDENCY for direct-I/O scenarios. "
            "0 keeps each scenario value. Persistent direct rows default to 32 "
            "so one coalesced AccelSim storage touch can stand in for a warp of "
            "BaM nvm-block-bench GPU command producers."
        ),
    )
    parser.add_argument(
        "--direct-io-batch-poll",
        action="store_true",
        help=(
            "Forward GIDS_DIRECT_IO_BATCH_POLL=1 for direct-I/O scenarios. "
            "This experimental row models BaM iodepth-block ordering where "
            "a thread enqueues its async commands first and starts CQ polling "
            "after the batch."
        ),
    )
    parser.add_argument(
        "--direct-io-eager-sq",
        action="store_true",
        help=(
            "Forward GIDS_DIRECT_IO_EAGER_SQ=1 for direct-I/O scenarios. "
            "This holdout mode lets access_data_async-style commands become "
            "storage-visible before the batch poll barrier opens."
        ),
    )
    parser.add_argument(
        "--direct-io-poll-group-policy",
        choices=("warp", "producer", "resident", "virtual_warp"),
        default="",
        help=(
            "Override GIDS_DIRECT_IO_POLL_GROUP_POLICY for direct-I/O "
            "scenarios. Default keeps the scenario value. 'virtual_warp' "
            "groups 32 logical resident producers into one BaM-like SIMT poll "
            "loop; 'resident' splits lanes into independent per-thread poll "
            "loops; 'warp' keeps the legacy whole-carrier poll group."
        ),
    )
    parser.add_argument(
        "--direct-io-queue-policy",
        choices=(
            "bam_round_robin",
            "round_robin",
            "bam_ctrl_round_robin",
            "bam_ctrl_sm",
            "bam_ctrl_round_robin_sm_queue",
            "bam_sm_mod",
            "page_hash",
            "storage_page",
        ),
        default="",
        help=(
            "Override GIDS_DIRECT_IO_QUEUE_POLICY for direct-I/O scenarios. "
            "Default keeps each scenario's BaM artifact mapping: nvm-block "
            "uses controller/queue round-robin, while iodepth-block uses "
            "SM-to-controller mapping plus per-controller queue counters."
        ),
    )
    parser.add_argument(
        "--direct-io-drain-mode",
        choices=("quiesce", "producer_budget"),
        default="quiesce",
        help=(
            "Forward GIDS_DIRECT_IO_DRAIN_MODE. quiesce preserves bounded "
            "smoke behavior by cutting direct-I/O producer budgets at "
            "max-cycle drain; producer_budget keeps BaM raw-producer command "
            "budgets alive during drain for QD-saturation fidelity runs."
        ),
    )
    parser.add_argument(
        "--poll-async-explicit-stages",
        choices=("on", "off"),
        default="on",
        help=(
            "Enable the ordered CQ visibility/poll/position-lock/contiguous-"
            "head/SQHD/CID native-control dependency chain. off is retained "
            "only for legacy A/B comparison."
        ),
    )
    parser.add_argument(
        "--threads-scale-divisor",
        type=int,
        default=1,
        help=(
            "Divide each selected scenario's thread count for deterministic "
            "tiny validation runs. Use this for smoke/report plumbing checks, "
            "not for artifact-scale performance calibration."
        ),
    )
    parser.add_argument(
        "--scale-queue-pairs-with-threads",
        action="store_true",
        help=(
            "When --threads-scale-divisor is used, divide queue_pairs by the "
            "same factor so scaled rows preserve producer-per-QP pressure."
        ),
    )
    parser.add_argument(
        "--queue-pairs-override",
        type=int,
        default=0,
        help=(
            "Override the selected scenario's total queue-pair count after "
            "thread scaling. This keeps the BaM QP128 and SwarmIO-paper "
            "QP256 reference shapes as separate experiments."
        ),
    )
    parser.add_argument(
        "--gids-sq-depth",
        type=int,
        default=0,
        help="Override the scenario SQ depth. Default 0 uses the scenario queue_depth.",
    )
    parser.add_argument(
        "--gids-cq-depth",
        type=int,
        default=0,
        help="Override the scenario CQ depth. Default 0 uses the scenario queue_depth.",
    )
    parser.add_argument(
        "--gids-cid-count",
        type=int,
        default=0,
        help="Override the scenario CID count. Default 0 uses the scenario queue_depth.",
    )
    parser.add_argument("--disable-l2", action="store_true", default=True)
    parser.add_argument("--keep-l2", action="store_false", dest="disable_l2")
    parser.add_argument("--a100-l2-8mb", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument(
        "--summarize-only",
        action="store_true",
        help="Regenerate aggregate_summary.csv from existing per-scenario summary.csv files.",
    )
    parser.add_argument(
        "--three-way-report",
        action="store_true",
        help=(
            "Emit three_way_summary.csv and three_way_report.md comparing "
            "SwarmIO storage-only, direct raw, and full GIDS paths by service-unit count."
        ),
    )
    parser.add_argument(
        "--standalone-summary",
        type=Path,
        default=DEFAULT_STANDALONE_SUMMARY,
        help="Standalone SwarmIO calibration summary.csv used for storage-only MIOPS.",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=INTEGRATION_ROOT / "results" / "gids_bam_swarmio_benchmarks",
    )
    args = parser.parse_args()

    try:
        storage_latency_cycles, storage_latency_provenance = (
            resolve_integrated_storage_latency(
                args.system_profile,
                args.ssd_latency_profile,
                args.storage_latency_cycles,
            )
        )
    except ValueError as exc:
        parser.error(str(exc))
    system_profile = INTEGRATED_SYSTEM_PROFILES[args.system_profile]
    args.gpgpusim_config = (
        args.gpgpusim_config.expanduser().resolve()
        if args.gpgpusim_config is not None
        else system_profile.gpgpusim_config.resolve()
    )
    if not args.gpgpusim_config.is_file():
        parser.error(f"GPGPU-Sim config does not exist: {args.gpgpusim_config}")
    if str(args.gids_pcie_fabric_bytes_per_cycle).strip().lower() == "profile":
        args.gids_pcie_fabric_bytes_per_cycle = str(
            system_profile.pcie_fabric_bytes_per_cycle
        )
        args.pcie_fabric_provenance = "system_profile"
    else:
        try:
            if float(args.gids_pcie_fabric_bytes_per_cycle) <= 0.0:
                raise ValueError
        except ValueError:
            parser.error(
                "--gids-pcie-fabric-bytes-per-cycle must be 'profile' or a positive number"
            )
        args.pcie_fabric_provenance = "explicit_override"

    if args.producer_burst_loads < 0 or args.producer_burst_loads > 32:
        print("--producer-burst-loads must be 0 or a value in 1..32", file=sys.stderr)
        return 2
    if args.direct_io_async_depth < 0:
        print("--direct-io-async-depth must be >= 0", file=sys.stderr)
        return 2
    if args.direct_io_producer_commands < 0:
        print("--direct-io-producer-commands must be >= 0", file=sys.stderr)
        return 2
    if args.direct_io_producer_residency < 0:
        print("--direct-io-producer-residency must be >= 0", file=sys.stderr)
        return 2
    if args.queue_pairs_override < 0:
        print("--queue-pairs-override must be >= 0", file=sys.stderr)
        return 2
    if args.gids_swarmio_worker_queue_size < 0:
        print("--gids-swarmio-worker-queue-size must be >= 0", file=sys.stderr)
        return 2

    profile_note = (
        "SYNTHETIC storage latency override: "
        f"{storage_latency_cycles} cycles; not a calibration result."
        if storage_latency_provenance == "explicit_synthetic_override"
        else (
            "Explicit measured storage latency override: "
            f"{storage_latency_cycles} cycles."
            if storage_latency_provenance == "explicit_measured_override"
            else (
                f"Measured storage profile {args.system_profile}/"
                f"{args.ssd_latency_profile}: {SSD_LATENCY_MICROSECONDS[args.ssd_latency_profile]} us "
                f"at {system_profile.core_clock_mhz} MHz = "
                f"{storage_latency_cycles} cycles."
            )
        )
    )
    try:
        granularity_source = dram_cache_granularity_provenance(
            args.gids_dram_cache_native_req_bytes
        )
        if (
            str(args.gids_dram_cache_native_req_bytes).strip().lower() != "record"
            and int(args.gids_dram_cache_native_req_bytes) <= 0
        ):
            raise ValueError(
                "--gids-dram-cache-native-req-bytes must be positive"
            )
    except ValueError as exc:
        parser.error(str(exc))
    if granularity_source == "legacy_synthetic_record_granularity":
        profile_note += (
            " LEGACY SYNTHETIC HBM granularity: one native request per record; "
            "exclude this row from calibrated 32/64/128 B comparisons."
        )
    else:
        profile_note += (
            " Native HBM cache-fill chunk: "
            f"{args.gids_dram_cache_native_req_bytes} B "
            f"({granularity_source})."
        )
    profile_note += (
        f" PCIe Gen{system_profile.pcie_generation} fabric: "
        f"{args.gids_pcie_fabric_bytes_per_cycle} B/core-cycle "
        f"({args.pcie_fabric_provenance})."
    )
    scenarios_by_name = {
        name: replace(
            scenario,
            storage_latency_cycles=storage_latency_cycles,
            system_profile=args.system_profile,
            ssd_latency_profile=args.ssd_latency_profile,
            storage_latency_provenance=storage_latency_provenance,
            pcie_fabric_bytes_per_cycle=str(
                args.gids_pcie_fabric_bytes_per_cycle
            ),
            pcie_fabric_provenance=args.pcie_fabric_provenance,
            note=f"{scenario.note} {profile_note}".strip(),
        )
        for name, scenario in scenario_map(args.profile).items()
    }
    selected_names = args.scenarios or tuple(scenarios_by_name)
    missing = [name for name in selected_names if name not in scenarios_by_name]
    if missing:
        print("unknown scenario(s): " + ",".join(missing), file=sys.stderr)
        print("available: " + ",".join(scenarios_by_name), file=sys.stderr)
        return 2

    backend_models = args.gids_storage_backend_models or (
        args.gids_storage_backend_model,
    )
    valid_backend_models = {"target_ssd_envelope", "swarmio_artifact"}
    invalid_backend_models = [
        model for model in backend_models if model not in valid_backend_models
    ]
    if invalid_backend_models:
        print(
            "unknown backend model(s): " + ",".join(invalid_backend_models),
            file=sys.stderr,
        )
        print(
            "available: " + ",".join(sorted(valid_backend_models)),
            file=sys.stderr,
        )
        return 2
    multi_backend = len(backend_models) > 1

    out_dir = args.out_dir if args.out_dir.is_absolute() else (Path.cwd() / args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    print(
        "storage profile: "
        f"{args.system_profile}/{args.ssd_latency_profile} "
        f"{storage_latency_cycles} cycles "
        f"({storage_latency_provenance}); config={args.gpgpusim_config}",
        flush=True,
    )
    print(
        f"PCIe Gen{system_profile.pcie_generation} fabric: "
        f"{args.gids_pcie_fabric_bytes_per_cycle} B/core-cycle "
        f"({args.pcie_fabric_provenance})",
        flush=True,
    )
    print(
        "HBM cache-fill granularity: "
        f"{args.gids_dram_cache_native_req_bytes} "
        f"({granularity_source})",
        flush=True,
    )

    aggregate_rows: list[dict[str, str]] = []
    for storage_backend_model in backend_models:
        for name in selected_names:
            scenario = scaled_scenario(
                scenarios_by_name[name],
                max(1, args.reads_per_thread_scale),
                max(1, args.threads_scale_divisor),
                args.scale_queue_pairs_with_threads,
            )
            if args.queue_pairs_override > 0:
                queue_pairs_per_ssd = max(
                    1,
                    (args.queue_pairs_override + scenario.active_ssds - 1)
                    // max(1, scenario.active_ssds),
                )
                scenario = replace(
                    scenario,
                    queue_pairs=args.queue_pairs_override,
                    queue_pairs_per_ssd=queue_pairs_per_ssd,
                    note=(
                        scenario.note
                        + " Total queue pairs overridden to "
                        + f"{args.queue_pairs_override}."
                    ).strip(),
                )
            if args.producer_burst_loads > 0:
                scenario = replace(
                    scenario,
                    producer_burst_loads=args.producer_burst_loads,
                    note=(
                        scenario.note
                        + f" Producer burst loads overridden to {args.producer_burst_loads}."
                    ).strip(),
                )
            if args.direct_io_async_depth > 0 and scenario.direct_io:
                scenario = replace(
                    scenario,
                    direct_io_async_depth=args.direct_io_async_depth,
                    note=(
                        scenario.note
                        + " Direct-I/O async depth overridden to "
                        + f"{args.direct_io_async_depth}."
                    ).strip(),
                )
            if args.direct_io_producer_commands > 0 and scenario.direct_io:
                scenario = replace(
                    scenario,
                    direct_io_producer_commands=args.direct_io_producer_commands,
                    note=(
                        scenario.note
                        + " Direct-I/O producer command budget overridden to "
                        + f"{args.direct_io_producer_commands}."
                    ).strip(),
                )
            if args.direct_io_producer_residency > 0 and scenario.direct_io:
                scenario = replace(
                    scenario,
                    direct_io_producer_residency=args.direct_io_producer_residency,
                    note=(
                        scenario.note
                        + " Direct-I/O producer residency overridden to "
                        + f"{args.direct_io_producer_residency}."
                    ).strip(),
                )
            if args.direct_io_batch_poll and scenario.direct_io:
                scenario = replace(
                    scenario,
                    direct_io_batch_poll=True,
                    note=(
                        scenario.note
                        + " Direct-I/O batch polling enabled to emulate "
                        "BaM iodepth-block enqueue-then-poll ordering."
                    ).strip(),
                )
            if args.direct_io_eager_sq and scenario.direct_io:
                scenario = replace(
                    scenario,
                    direct_io_eager_sq=True,
                    note=(
                        scenario.note
                        + " Direct-I/O eager SQ issue enabled as a holdout "
                        "for access_data_async visibility."
                    ).strip(),
                )
            if args.direct_io_poll_group_policy and scenario.direct_io:
                scenario = replace(
                    scenario,
                    direct_io_poll_group_policy=args.direct_io_poll_group_policy,
                    note=(
                        scenario.note
                        + " Direct-I/O poll group policy overridden to "
                        + f"{args.direct_io_poll_group_policy}."
                    ).strip(),
                )
            if args.direct_io_queue_policy and scenario.direct_io:
                scenario = replace(
                    scenario,
                    direct_io_queue_policy=args.direct_io_queue_policy,
                    note=(
                        scenario.note
                        + " Direct-I/O queue policy overridden to "
                        + f"{args.direct_io_queue_policy}."
                    ).strip(),
                )
            scenario_out_dir = (
                out_dir / storage_backend_model / scenario.name
                if multi_backend
                else out_dir / scenario.name
            )
            command = runner_command(
                scenario, args, scenario_out_dir, storage_backend_model
            )
            sq_depth, cq_depth, cid_count = resolve_gids_queue_depths(
                scenario, args
            )
            print(f"\n### {storage_backend_model}/{scenario.name}")
            print(shlex.join(command))
            if args.dry_run:
                continue
            proc = subprocess.run(command, cwd=INTEGRATION_ROOT, check=False)
            proc_returncode = proc.returncode
            aggregate_rows.append(
                summarize_row(
                    scenario,
                    scenario_out_dir,
                    proc_returncode,
                    command,
                    storage_backend_model,
                    args.gids_micro_op_stream_policy,
                    args.direct_io_drain_mode,
                    resolve_dram_cache_native_req_bytes(scenario, args),
                    dram_cache_granularity_provenance(
                        args.gids_dram_cache_native_req_bytes
                    ),
                    sq_depth,
                    cq_depth,
                    cid_count,
                )
            )

    if not args.dry_run:
        aggregate_path = out_dir / "aggregate_summary.csv"
        write_rows(aggregate_path, aggregate_rows)
        print(f"\nwrote {aggregate_path}")
        standalone_summary = (
            args.standalone_summary
            if args.standalone_summary.is_absolute()
            else (Path.cwd() / args.standalone_summary).resolve()
        )
        if args.three_way_report:
            emit_three_way_report(out_dir, aggregate_rows, standalone_summary)
            print(f"wrote {out_dir / 'three_way_summary.csv'}")
            print(f"wrote {out_dir / 'three_way_report.md'}")
        for row in aggregate_rows:
            print(
                "{scenario} [{path}]: status={status} storage_ops={ops} "
                "backend={backend_model} "
                "direct={direct} hbm_fills={hbm_fills} "
                "legacy_l2={legacy_l2} pre_l2={pre_l2} "
                "replay={replay_req}/{replay_done} shader_tokens={shader_tokens} "
                "coalescing={coalescing} "
                "hit_rate={hit_rate} storage_miops={miops} issued_miops={issued_miops} "
                "target_ratio={ratio} issued_target_ratio={issued_ratio} "
                "completion_gap={gap} eval={eval_class} "
                "direct_gap={direct_gap} tx_gap={tx_gap} replay_gap={replay_gap}".format(
                    scenario=row["scenario"],
                    path=row["path_mode"],
                    backend_model=row["storage_backend_model"],
                    status=row["status"],
                    ops=row["storage_ops"],
                    direct=row["direct_io_completions"],
                    hbm_fills=row["hbm_fills"],
                    legacy_l2=row["legacy_l2_bridge_transactions"],
                    pre_l2=row["pre_l2_pseudo_ops"],
                    replay_req=row["cache_slot_replay_requests"],
                    replay_done=row["cache_slot_replay_completions"],
                    shader_tokens=row["shader_completion_tokens"],
                    coalescing=row["coalescing_invariant"] or "-",
                    hit_rate=row["gids_hit_rate"],
                    miops=row["storage_miops"],
                    issued_miops=row["storage_issued_miops"],
                    ratio=row["target_ratio"],
                    issued_ratio=row["storage_issued_target_ratio"],
                    gap=row["completion_gap"],
                    eval_class=row["evaluation_class"],
                    direct_gap=row["direct_completion_gap"],
                    tx_gap=row["transaction_gap"],
                    replay_gap=row["replay_gap"],
                )
            )
        return (
            1
            if any(
                row["runner_exit"] != "0"
                or row.get("coalescing_invariant") == "FAIL"
                for row in aggregate_rows
            )
            else 0
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
