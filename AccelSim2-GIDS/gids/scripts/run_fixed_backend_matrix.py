#!/usr/bin/env python3
"""Run a bounded Accel-Sim backend benchmark matrix.

The runs are intentionally capped with -gpgpu_max_cycle.  For this integration
smoke test, reaching the cap after the requested backend is constructed and
kernels launch is treated as a healthy bounded run, not as a benchmark failure.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import re
import shutil
import struct
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from shlex import quote, split

INTEGRATION_ROOT = Path(__file__).resolve().parents[1]

# This sidecar is deliberately separate from the final simulator statistics.
# Even an `end` record is diagnostic_partial: only the normal simulator output
# and strict final-state checks can establish completion / clean drain.
GIDS_PROGRESS_COUNTERS: tuple[str, ...] = (
    "native_hbm_pending", "accesses", "transactions_created",
    "transactions_completed", "transactions_inflight", "storage_requests",
    "storage_completions", "storage_inflight", "direct_completions",
    "replay_completions", "control_pending", "control_runnable", "control_live",
    "control_wait_admission", "control_pre_admission",
    "control_pre_admission_timed", "control_wait_dependency",
    "control_wait_native", "control_wait_warp", "control_wait_time",
    "cache_probes_pending", "dram_cache_pending", "storage_issue_pending",
    "sq_occupancy", "cq_occupancy", "cid_occupancy",
)
GIDS_PROGRESS_FIELDS: tuple[str, ...] = (
    "gids_progress_enabled", "gids_progress_interval_ms", "gids_progress_path",
    "gids_progress_evidence_class", "gids_progress_partial",
    "gids_progress_status", "gids_progress_records", "gids_progress_errors",
    "gids_progress_error_detail", "gids_progress_truncated_last_line",
    "gids_progress_last_record_line", "gids_progress_last_sequence", "gids_progress_last_cycle",
    "gids_progress_last_kernel_cycle", "gids_progress_last_reason",
    "gids_progress_last_wall_seconds", "gids_progress_last_signal",
    "gids_progress_interrupt_snapshot_present", "gids_progress_partitions",
    *("gids_progress_total_" + name for name in GIDS_PROGRESS_COUNTERS),
)


def progress_environment(run_dir: Path, backend: str, enabled: str,
                         interval_ms: int) -> str:
    """Apply CLI ownership after extra / inherited environment settings."""
    if enabled not in {"on", "off"}:
        raise ValueError("--gids-progress must be on or off")
    if isinstance(interval_ms, bool) or not isinstance(interval_ms, int) or interval_ms < 0:
        raise ValueError("--gids-progress-interval-ms must be a nonnegative integer")
    if backend != "gids" or enabled == "off":
        return ("unset GIDS_PROGRESS_FILE\nunset GIDS_PROGRESS_INTERVAL_MS\n"
                "unset GIDS_PROGRESS_INTERVAL_CYCLES")
    return (f"export GIDS_PROGRESS_FILE={quote(str(run_dir / 'gids_progress.jsonl'))}\n"
            f"export GIDS_PROGRESS_INTERVAL_MS={interval_ms}")


def _progress_integer(value: object, field: str) -> int:
    # JSON booleans are Python integers, but never valid simulator counters.
    if type(value) is not int or value < 0:
        raise ValueError(f"{field} must be an unsigned integer")
    return value


def _progress_object(pairs: list[tuple[str, object]]) -> dict[str, object]:
    result: dict[str, object] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON key: {key}")
        result[key] = value
    return result


def _progress_invalid_constant(value: str) -> None:
    raise ValueError(f"non-finite JSON value: {value}")


def validate_progress_record(record: object) -> dict[str, object]:
    """Validate schema 1 without accepting snapshots as completion evidence."""
    if not isinstance(record, dict):
        raise ValueError("record must be a JSON object")
    if type(record.get("schema_version")) is not int or record["schema_version"] != 1:
        raise ValueError("schema_version must be 1")
    if record.get("evidence_class") != "diagnostic_partial" or record.get("partial") is not True:
        raise ValueError("record must be marked diagnostic_partial / partial=true")
    if record.get("reason") not in {"start", "periodic", "interrupt", "end"}:
        raise ValueError("unknown snapshot reason")
    for field in ("sequence", "cycle", "kernel_cycle", "signal"):
        _progress_integer(record.get(field), field)
    if record["sequence"] == 0:
        raise ValueError("sequence must be positive")
    if record["signal"] not in (0, 2, 15):
        raise ValueError("signal must be 0, 2, or 15")
    if (record["reason"] == "interrupt") != (record["signal"] != 0):
        raise ValueError("interrupt reason and signal must agree")
    if record["kernel_cycle"] > record["cycle"]:
        raise ValueError("kernel_cycle exceeds total cycle")
    wall = record.get("wall_seconds")
    if type(wall) not in (int, float) or not math.isfinite(wall) or wall < 0:
        raise ValueError("wall_seconds must be finite and nonnegative")
    partitions = record.get("partitions")
    if not isinstance(partitions, list):
        raise ValueError("partitions must be a list")
    ids: set[int] = set()
    for partition in partitions:
        if not isinstance(partition, dict):
            raise ValueError("partition must be an object")
        partition_id = _progress_integer(partition.get("partition"), "partition")
        if partition_id in ids:
            raise ValueError(f"duplicate partition: {partition_id}")
        ids.add(partition_id)
        for field in GIDS_PROGRESS_COUNTERS:
            _progress_integer(partition.get(field), field)
    return record


def extract_gids_progress_stats(path: Path, enabled: str = "on",
                                interval_ms: int = 10000) -> dict[str, str | int | float]:
    """Read complete JSONL records, retaining diagnostics before a torn tail.

    All fields are prefixed gids_progress_. A corrupt record is reported, never
    silently repaired or mixed with stdout final counters. A last valid snapshot
    may be stale (e.g. SIGKILL during one long cycle) and is always partial.
    """
    stats: dict[str, str | int | float] = dict.fromkeys(GIDS_PROGRESS_FIELDS, "")
    stats.update({"gids_progress_enabled": enabled,
                  "gids_progress_interval_ms": interval_ms,
                  "gids_progress_path": str(path) if enabled == "on" else "",
                  "gids_progress_evidence_class": "diagnostic_partial",
                  "gids_progress_partial": 1,
                  "gids_progress_status": "disabled" if enabled != "on" else "missing",
                  "gids_progress_records": 0, "gids_progress_errors": 0,
                  "gids_progress_truncated_last_line": 0,
                  "gids_progress_interrupt_snapshot_present": 0})
    if enabled != "on" or not path.exists():
        return stats
    errors: list[str] = []
    last: dict[str, object] | None = None
    try:
        # Stream records: long-run periodic logs must not be copied into RAM.
        with path.open("rb") as stream:
            for line_number, raw in enumerate(stream, 1):
                if not raw.endswith(b"\n"):
                    stats["gids_progress_truncated_last_line"] = 1
                    errors.append(f"line {line_number}: incomplete final JSONL line")
                    break
                try:
                    record = validate_progress_record(json.loads(
                        raw.decode("utf-8"), object_pairs_hook=_progress_object,
                        parse_constant=_progress_invalid_constant))
                    if last is not None:
                        if record["sequence"] <= last["sequence"]:
                            raise ValueError("snapshot sequence did not increase")
                        if record["cycle"] < last["cycle"] or record["wall_seconds"] < last["wall_seconds"]:
                            raise ValueError("snapshot cycle or wall time moved backwards")
                    last = record
                    stats["gids_progress_records"] += 1
                    stats["gids_progress_last_record_line"] = line_number
                    if record["reason"] == "interrupt":
                        stats["gids_progress_interrupt_snapshot_present"] = 1
                except (ValueError, TypeError, OverflowError) as exc:
                    errors.append(f"line {line_number}: {exc}")
    except OSError as exc:
        errors.append(f"cannot read sidecar: {exc}")
    stats["gids_progress_errors"] = len(errors)
    stats["gids_progress_error_detail"] = "; ".join(errors[:8])
    if stats["gids_progress_truncated_last_line"]:
        stats["gids_progress_status"] = "partial_truncated" if last else "invalid_truncated"
    elif errors:
        stats["gids_progress_status"] = "partial_with_errors" if last else "invalid"
    else:
        stats["gids_progress_status"] = "partial" if last else "empty"
    if last is not None:
        stats.update({"gids_progress_last_sequence": last["sequence"],
                      "gids_progress_last_cycle": last["cycle"],
                      "gids_progress_last_kernel_cycle": last["kernel_cycle"],
                      "gids_progress_last_reason": last["reason"],
                      "gids_progress_last_wall_seconds": last["wall_seconds"],
                      "gids_progress_last_signal": last["signal"],
                      "gids_progress_partitions": len(last["partitions"])})
        for field in GIDS_PROGRESS_COUNTERS:
            stats["gids_progress_total_" + field] = sum(
                partition[field] for partition in last["partitions"])
    return stats


def env_path(name: str, default: Path) -> Path:
    return Path(os.environ.get(name, str(default))).expanduser().resolve()


DEFAULT_WORKSPACE_ROOT = (
    INTEGRATION_ROOT.parents[1]
    if INTEGRATION_ROOT.parent.name == "simulator"
    else INTEGRATION_ROOT.parent
)
WORKSPACE_ROOT = env_path("GIDS_WORKSPACE_ROOT", DEFAULT_WORKSPACE_ROOT)


def default_simulator_root(name: str) -> Path:
    direct = WORKSPACE_ROOT / name
    nested = WORKSPACE_ROOT / "simulator" / name
    return direct if direct.exists() else nested


GPGPU_ROOT = env_path(
    "GIDS_GPGPU_ROOT", WORKSPACE_ROOT / "gpu-simulator" / "gpgpu-sim"
)
GPU_BENCHMARK_ROOT = env_path("GIDS_GPU_BENCHMARK_ROOT", WORKSPACE_ROOT / "gpu_benchmark")
GPGPU_BUILD = env_path(
    "GIDS_GPGPU_BUILD",
    WORKSPACE_ROOT / "gpu-simulator" / "build" / "release" / "gpgpu-sim",
)
GPGPU_SETUP = GPGPU_ROOT / "setup"
GPGPU_CONFIG = env_path(
    "GIDS_GPGPU_CONFIG",
    GPGPU_ROOT / "configs" / "tested-cfgs" / "SM90_H100" / "gpgpusim.config",
)
GPU_APP_BIN = (
    GPU_BENCHMARK_ROOT
    / "common"
    / "gpu-app-collection-harness"
    / "bin"
    / "12.3"
    / "release"
)
GRAPHBIG_GPU = GPU_BENCHMARK_ROOT / "suites" / "graphBIG" / "gpu_bench"
GRAPHBIG_DATA = GPU_BENCHMARK_ROOT / "suites" / "graphBIG" / "dataset" / "small"
PARBOIL_DATA = GPU_BENCHMARK_ROOT / "common" / "gpu-app-collection-harness" / "data_dirs" / "parboil" / "datasets"
LOCAL_BENCHMARK_DIR = INTEGRATION_ROOT / "benchmarks"
GPU_BENCHMARK_MAIN_DIR = GPU_BENCHMARK_ROOT / "benchmarks" / "main"
GPU_BENCHMARK_SYSTEM_DIR = GPU_BENCHMARK_ROOT / "benchmarks" / "system"
GPU_BENCHMARK_PREPARE_DIR = GPU_BENCHMARK_ROOT / "benchmarks" / "prepare"
GPU_BENCHMARK_INVENTORY_DIR = GPU_BENCHMARK_ROOT / "benchmarks" / "inventory"
MANIFEST_MAIN = GPU_BENCHMARK_MAIN_DIR / "manifest.tsv"
MANIFEST_MAIN_OPTIONAL = GPU_BENCHMARK_MAIN_DIR / "manifest.optional.tsv"
MANIFEST_SYSTEM_CHECK = GPU_BENCHMARK_SYSTEM_DIR / "manifest.tsv"
MANIFEST_GIDS_MICRO = GPU_BENCHMARK_PREPARE_DIR / "gids_micro_manifest.tsv"
MANIFEST_GIDS_SCADA = GPU_BENCHMARK_PREPARE_DIR / "gids_scada_manifest.tsv"
MANIFEST_OPERATIONAL = LOCAL_BENCHMARK_DIR / "operational_manifest.tsv"
MANIFEST_FINAL = LOCAL_BENCHMARK_DIR / "final_manifest.tsv"
MANIFEST_BROAD = GPU_BENCHMARK_INVENTORY_DIR / "sg_hbm_benchmark_manifest_broad.tsv"
MANIFEST_EXTRA_BUILT = GPU_BENCHMARK_INVENTORY_DIR / "sg_hbm_benchmark_manifest_extra_built.tsv"
MANIFEST_EXTRA_VALIDATED = GPU_BENCHMARK_INVENTORY_DIR / "sg_hbm_benchmark_manifest_extra_validated.tsv"
MANIFEST_MORE_SUITES_BUILT = GPU_BENCHMARK_INVENTORY_DIR / "sg_hbm_benchmark_manifest_more_suites_built.tsv"
MANIFEST_MORE_SUITES_VALIDATED = GPU_BENCHMARK_INVENTORY_DIR / "sg_hbm_benchmark_manifest_more_suites_validated.tsv"
ACCELSIM_DRAM_PARTITION_QUEUES = "64:64:64:64"
ACCELSIM_DRAM_SCHED_QUEUE_SIZE = 64
ACCELSIM_DRAM_RETURN_QUEUE_SIZE = 192
ACCELSIM_DEFAULT_DRAM_QUEUE_OVERRIDES: tuple[str, ...] = (
    f"-gpgpu_dram_partition_queues {ACCELSIM_DRAM_PARTITION_QUEUES}",
    f"-gpgpu_frfcfs_dram_sched_queue_size {ACCELSIM_DRAM_SCHED_QUEUE_SIZE}",
    f"-gpgpu_dram_return_queue_size {ACCELSIM_DRAM_RETURN_QUEUE_SIZE}",
)
A100_L2_8MB_CONFIG = "S:128:128:16,L:B:m:L:X,A:192:4,32:0,32"
A100_HBM_ADDR_MAPPING = (
    "-gpgpu_mem_addr_mapping "
    "dramid@8;00000000.00000000.00000000.00000000."
    "0000RRRR.RRRRRRRR.RBBBCCCC.BCCSSSSS"
)
A100_1STACK_OVERRIDES: tuple[str, ...] = (
    "-gpgpu_n_clusters 22",
    "-gpgpu_n_mem 8",
    *ACCELSIM_DEFAULT_DRAM_QUEUE_OVERRIDES,
)
A100_5STACK_OVERRIDES: tuple[str, ...] = (
    "-gpgpu_n_clusters 108",
    "-gpgpu_n_mem 40",
    "-gpgpu_n_sub_partition_per_mchannel 4",
    *ACCELSIM_DEFAULT_DRAM_QUEUE_OVERRIDES,
    "-gpgpu_memory_partition_indexing 6",
    "-gpgpu_mem_address_mask 1",
    A100_HBM_ADDR_MAPPING,
)
H100_HBM_ADDR_MAPPING = (
    "-gpgpu_mem_addr_mapping "
    "dramid@8;00000000.00000000.00000000.00000000."
    "00RRRRRR.RRRRRRRR.BBBBBBCC.CCCSSSSS"
)
H100_HBM_DRAM_TIMING = (
    "-gpgpu_dram_timing_opt "
    "nbk=64:CCD=2:RRD=5:RCD=30:RAS=66:RP=30:RC=96:CL=29:WL=13:"
    "CDLR=9:WR=13:nbkgrp=4:CCDL=4:RTPL=5"
)
H100_1STACK_OVERRIDES: tuple[str, ...] = (
    "-gpgpu_n_clusters 26",
    "-gpgpu_clock_domains 1980:1980:1980:2000",
    "-ptx_opcode_initiation_fp 1,1,1,1,2",
    "-gpgpu_shmem_option 0,8,16,32,64,100,132,164,196,228",
    "-gpgpu_unified_l1d_size 256",
    "-gpgpu_shmem_size 233472",
    "-gpgpu_shmem_sizeDefault 233472",
    "-gpgpu_n_mem 16",
    "-gpgpu_n_sub_partition_per_mchannel 2",
    *ACCELSIM_DEFAULT_DRAM_QUEUE_OVERRIDES,
    "-gpgpu_cache:dl2 S:128:128:20,L:B:m:L:X,A:192:4,32:0,32",
    "-gpgpu_memory_partition_indexing 2",
    "-gpgpu_mem_address_mask 1",
    H100_HBM_ADDR_MAPPING,
    H100_HBM_DRAM_TIMING,
)
H100_FULL_OVERRIDES: tuple[str, ...] = (
    "-gpgpu_n_clusters 132",
    "-gpgpu_clock_domains 1980:1980:1980:2000",
    "-ptx_opcode_initiation_fp 1,1,1,1,2",
    "-gpgpu_shmem_option 0,8,16,32,64,100,132,164,196,228",
    "-gpgpu_unified_l1d_size 256",
    "-gpgpu_shmem_size 233472",
    "-gpgpu_shmem_sizeDefault 233472",
    "-gpgpu_n_mem 80",
    "-gpgpu_n_sub_partition_per_mchannel 2",
    *ACCELSIM_DEFAULT_DRAM_QUEUE_OVERRIDES,
    "-gpgpu_cache:dl2 S:128:128:20,L:B:m:L:X,A:192:4,32:0,32",
    "-gpgpu_memory_partition_indexing 6",
    "-gpgpu_mem_address_mask 1",
    H100_HBM_ADDR_MAPPING,
    H100_HBM_DRAM_TIMING,
)
CONFIG_VARIANTS: dict[str, tuple[str, ...]] = {
    "a100_full": ACCELSIM_DEFAULT_DRAM_QUEUE_OVERRIDES,
    "a100_1stack": A100_1STACK_OVERRIDES,
    "a100_5stack": A100_5STACK_OVERRIDES,
    "canonical": (),
    "h100_1stack": H100_1STACK_OVERRIDES,
    "h100_full": H100_FULL_OVERRIDES,
}


@dataclass(frozen=True)
class Benchmark:
    name: str
    suite: str
    command: tuple[str, ...]
    workdir: str = "."
    expected_class: str = ""
    main_reason: str = ""


CORE_BENCHMARKS: tuple[Benchmark, ...] = (
    Benchmark("polybench_2dconv", "polybench", ("polybench-2DConvolution",)),
    Benchmark("polybench_2mm", "polybench", ("polybench-2mm",)),
    Benchmark("polybench_3dconv", "polybench", ("polybench-3DConvolution",)),
    Benchmark("polybench_3mm", "polybench", ("polybench-3mm",)),
    Benchmark("polybench_atax", "polybench", ("polybench-atax",)),
    Benchmark("polybench_bicg", "polybench", ("polybench-bicg",)),
    Benchmark("polybench_correlation", "polybench", ("polybench-correlation",)),
    Benchmark("polybench_covariance", "polybench", ("polybench-covariance",)),
    Benchmark("polybench_fdtd2d", "polybench", ("polybench-fdtd2d",)),
    Benchmark("polybench_gemm", "polybench", ("polybench-gemm",)),
    Benchmark("polybench_gesummv", "polybench", ("polybench-gesummv",)),
    Benchmark("polybench_gramschmidt", "polybench", ("polybench-gramschmidt",)),
    Benchmark("polybench_mvt", "polybench", ("polybench-mvt",)),
    Benchmark("polybench_syr2k", "polybench", ("polybench-syr2k",)),
    Benchmark("polybench_syrk", "polybench", ("polybench-syrk",)),
    Benchmark("micro_mem_lat", "microbench", ("mem_lat",)),
    Benchmark("ispass_lib", "ispass-2009", ("ispass-2009-LIB",)),
    Benchmark("ispass_lps", "ispass-2009", ("ispass-2009-LPS",)),
    Benchmark("micro_mem_bw", "microbench", ("mem_bw",)),
    Benchmark("ispass_nqu", "ispass-2009", ("ispass-2009-NQU",)),
    Benchmark("ispass_ray", "ispass-2009", ("ispass-2009-RAY", "256", "256")),
    Benchmark("ispass_sto", "ispass-2009", ("ispass-2009-STO",)),
)

GRAPHBIG_BENCHMARKS: tuple[Benchmark, ...] = (
    Benchmark(
        "graphbig_bfs_data_thread",
        "graphBIG",
        (str(GRAPHBIG_GPU / "gpu_BFS" / "bfs_data_thread_centric"), "--dataset", str(GRAPHBIG_DATA), "--root", "31"),
    ),
    Benchmark(
        "graphbig_bfs_data_warp",
        "graphBIG",
        (str(GRAPHBIG_GPU / "gpu_BFS" / "bfs_data_warp_centric"), "--dataset", str(GRAPHBIG_DATA), "--root", "31"),
    ),
    Benchmark(
        "graphbig_bfs_topo_atomic",
        "graphBIG",
        (str(GRAPHBIG_GPU / "gpu_BFS" / "bfs_topo_atomic"), "--dataset", str(GRAPHBIG_DATA), "--root", "31"),
    ),
    Benchmark(
        "graphbig_bfs_topo_frontier",
        "graphBIG",
        (str(GRAPHBIG_GPU / "gpu_BFS" / "bfs_topo_frontier"), "--dataset", str(GRAPHBIG_DATA), "--root", "31"),
    ),
    Benchmark(
        "graphbig_bfs_topo_thread",
        "graphBIG",
        (str(GRAPHBIG_GPU / "gpu_BFS" / "bfs_topo_thread_centric"), "--dataset", str(GRAPHBIG_DATA), "--root", "31"),
    ),
    Benchmark(
        "graphbig_bfs_topo_unroll",
        "graphBIG",
        (str(GRAPHBIG_GPU / "gpu_BFS" / "bfs_topo_unroll"), "--dataset", str(GRAPHBIG_DATA), "--root", "31"),
    ),
    Benchmark(
        "graphbig_bfs_topo_warp",
        "graphBIG",
        (str(GRAPHBIG_GPU / "gpu_BFS" / "bfs_topo_warp_centric"), "--dataset", str(GRAPHBIG_DATA), "--root", "31"),
    ),
    Benchmark(
        "graphbig_betweenness",
        "graphBIG",
        (str(GRAPHBIG_GPU / "gpu_BetweennessCentr" / "betweenness"), "--dataset", str(GRAPHBIG_DATA)),
    ),
    Benchmark(
        "graphbig_connected_comp",
        "graphBIG",
        (str(GRAPHBIG_GPU / "gpu_ConnectedComp" / "connected_comp"), "--dataset", str(GRAPHBIG_DATA)),
    ),
    Benchmark(
        "graphbig_degree_centr",
        "graphBIG",
        (str(GRAPHBIG_GPU / "gpu_DegreeCentr" / "degree_centr"), "--dataset", str(GRAPHBIG_DATA)),
    ),
    Benchmark(
        "graphbig_gc_topo_thread",
        "graphBIG",
        (str(GRAPHBIG_GPU / "gpu_GraphColoring" / "gc_topo_thread_centric"), "--dataset", str(GRAPHBIG_DATA)),
    ),
    Benchmark(
        "graphbig_kcore",
        "graphBIG",
        (str(GRAPHBIG_GPU / "gpu_kCore" / "kcore"), "--dataset", str(GRAPHBIG_DATA)),
    ),
    Benchmark(
        "graphbig_sssp_data_thread",
        "graphBIG",
        (str(GRAPHBIG_GPU / "gpu_SSSP" / "sssp_data_thread_centric"), "--dataset", str(GRAPHBIG_DATA), "--root", "31"),
    ),
    Benchmark(
        "graphbig_sssp_data_warp",
        "graphBIG",
        (str(GRAPHBIG_GPU / "gpu_SSSP" / "sssp_data_warp_centric"), "--dataset", str(GRAPHBIG_DATA), "--root", "31"),
    ),
    Benchmark(
        "graphbig_sssp_topo_thread",
        "graphBIG",
        (str(GRAPHBIG_GPU / "gpu_SSSP" / "sssp_topo_thread_centric"), "--dataset", str(GRAPHBIG_DATA), "--root", "31"),
    ),
    Benchmark(
        "graphbig_sssp_topo_warp",
        "graphBIG",
        (str(GRAPHBIG_GPU / "gpu_SSSP" / "sssp_topo_warp_centric"), "--dataset", str(GRAPHBIG_DATA), "--root", "31"),
    ),
    Benchmark(
        "graphbig_triangle_count",
        "graphBIG",
        (str(GRAPHBIG_GPU / "gpu_TriangleCount" / "triangle_count"), "--dataset", str(GRAPHBIG_DATA)),
    ),
)

def load_manifest_benchmarks(path: Path) -> tuple[Benchmark, ...]:
    if not path.exists():
        return ()
    with path.open("r", encoding="utf-8", newline="") as f:
        rows = csv.DictReader(f, delimiter="\t")
        return tuple(
            Benchmark(
                name=row["name"],
                suite=row["suite"],
                command=tuple(split(row["command"])),
                workdir=row.get("workdir", ".") or ".",
                expected_class=row.get("expected_class", ""),
                main_reason=row.get("main_reason", ""),
            )
            for row in rows
            if row.get("name") and row.get("command")
        )


def load_benchmark_selection(path: Path) -> tuple[str, ...]:
    truthy = {"1", "true", "yes", "y", "on", "run"}
    falsey = {"0", "false", "no", "n", "off", "skip", ""}
    selected: list[str] = []
    seen: set[str] = set()
    with path.open("r", encoding="utf-8", newline="") as f:
        rows = csv.DictReader(f, delimiter="\t")
        if not rows.fieldnames:
            return ()
        if "run" not in rows.fieldnames:
            raise ValueError(f"{path} is missing required 'run' column")
        name_column = "name" if "name" in rows.fieldnames else "benchmark"
        if name_column not in rows.fieldnames:
            raise ValueError(f"{path} is missing required 'name' column")
        for lineno, row in enumerate(rows, start=2):
            name = (row.get(name_column) or "").strip()
            if not name or name.startswith("#"):
                continue
            flag = (row.get("run") or "").strip().lower()
            if flag in falsey:
                continue
            if flag not in truthy:
                raise ValueError(
                    f"{path}:{lineno}: run must be 1/0, true/false, yes/no, or on/off"
                )
            if name not in seen:
                selected.append(name)
                seen.add(name)
    return tuple(selected)


def select_benchmarks_by_name(
    benches: tuple[Benchmark, ...],
    selected_names: tuple[str, ...],
    extra_benches: tuple[Benchmark, ...] = (),
) -> tuple[Benchmark, ...]:
    by_name = {bench.name: bench for bench in (*benches, *extra_benches)}
    missing = [name for name in selected_names if name not in by_name]
    if missing:
        raise KeyError(",".join(missing))
    return tuple(by_name[name] for name in selected_names)


MANIFEST_MAIN_BENCHMARKS = load_manifest_benchmarks(MANIFEST_MAIN)
MANIFEST_MAIN_OPTIONAL_BENCHMARKS = load_manifest_benchmarks(MANIFEST_MAIN_OPTIONAL)
MANIFEST_SYSTEM_CHECK_BENCHMARKS = load_manifest_benchmarks(MANIFEST_SYSTEM_CHECK)
MANIFEST_GIDS_MICRO_BENCHMARKS = load_manifest_benchmarks(MANIFEST_GIDS_MICRO)
MANIFEST_GIDS_SCADA_BENCHMARKS = load_manifest_benchmarks(MANIFEST_GIDS_SCADA)
MANIFEST_OPERATIONAL_BENCHMARKS = load_manifest_benchmarks(MANIFEST_OPERATIONAL)
MANIFEST_FINAL_BENCHMARKS = load_manifest_benchmarks(MANIFEST_FINAL)
MANIFEST_BROAD_BENCHMARKS = load_manifest_benchmarks(MANIFEST_BROAD)
MANIFEST_EXTRA_BUILT_BENCHMARKS = load_manifest_benchmarks(MANIFEST_EXTRA_BUILT)
MANIFEST_EXTRA_VALIDATED_BENCHMARKS = load_manifest_benchmarks(MANIFEST_EXTRA_VALIDATED)
MANIFEST_MORE_SUITES_BUILT_BENCHMARKS = load_manifest_benchmarks(MANIFEST_MORE_SUITES_BUILT)
MANIFEST_MORE_SUITES_VALIDATED_BENCHMARKS = load_manifest_benchmarks(MANIFEST_MORE_SUITES_VALIDATED)


BENCHMARK_PRESETS: dict[str, tuple[Benchmark, ...]] = {
    "core": CORE_BENCHMARKS,
    "graphbig": GRAPHBIG_BENCHMARKS,
    "accelsim_gids_main": MANIFEST_MAIN_BENCHMARKS or MANIFEST_FINAL_BENCHMARKS,
    "accelsim_gids_system_check": MANIFEST_SYSTEM_CHECK_BENCHMARKS,
    "accelsim_gids_micro": MANIFEST_GIDS_MICRO_BENCHMARKS,
    "accelsim_gids_scada": MANIFEST_GIDS_SCADA_BENCHMARKS,
    "accelsim_gids_operational": MANIFEST_OPERATIONAL_BENCHMARKS,
    "accelsim_gids_final": MANIFEST_FINAL_BENCHMARKS,
    "stackganged": CORE_BENCHMARKS + GRAPHBIG_BENCHMARKS,
    "stackganged_operational": MANIFEST_OPERATIONAL_BENCHMARKS,
    "stackganged_broad": MANIFEST_BROAD_BENCHMARKS or (CORE_BENCHMARKS + GRAPHBIG_BENCHMARKS),
    "stackganged_extra_built": MANIFEST_EXTRA_BUILT_BENCHMARKS,
    "stackganged_extra_validated": MANIFEST_EXTRA_VALIDATED_BENCHMARKS,
    "stackganged_more_suites_built": MANIFEST_MORE_SUITES_BUILT_BENCHMARKS,
    "stackganged_more_suites_validated": MANIFEST_MORE_SUITES_VALIDATED_BENCHMARKS,
    "stackganged_all_built": (MANIFEST_BROAD_BENCHMARKS or (CORE_BENCHMARKS + GRAPHBIG_BENCHMARKS))
    + MANIFEST_EXTRA_BUILT_BENCHMARKS
    + MANIFEST_MORE_SUITES_BUILT_BENCHMARKS,
    "stackganged_all_validated": MANIFEST_OPERATIONAL_BENCHMARKS
    or (MANIFEST_BROAD_BENCHMARKS or (CORE_BENCHMARKS + GRAPHBIG_BENCHMARKS))
    + MANIFEST_EXTRA_VALIDATED_BENCHMARKS
    + MANIFEST_MORE_SUITES_VALIDATED_BENCHMARKS,
}
BENCHMARKS: tuple[Benchmark, ...] = BENCHMARK_PRESETS["core"]


# GPGPU-Sim may interleave md5/PTX extraction output with backend init lines;
# keep the partition/queue tail form so a split "backend enabled" line still counts.
ENABLED_RE = re.compile(
    r"(?:GIDS fixed-latency backend enabled: "
    r"partition=(\d+).*?queue_limit=\d+|"
    r"GIDS AccelSim-native sidecar enabled: partition=(\d+).*?queue_limit=\d+|"
    r"GIDS backend enabled: partition=(\d+).*?qdepth=\d+)"
)
BACKEND_PRINT_RE = re.compile(
    r"(?:GIDS fixed backend|GIDS AccelSim-native sidecar|GIDS backend) partition (\d+):"
)
BACKEND_PARTITION_STAT_RE = re.compile(
    r"(?:GIDS fixed backend|GIDS AccelSim-native sidecar|GIDS backend) partition (\d+): .*?"
    r"accepted_reads=(\d+) completed_reads=(\d+) "
    r"accepted_writes=(\d+)(?: completed_writes=(\d+))? rejected=(\d+)"
    r"(?: rejected_inflight=(\d+) rejected_native=(\d+) "
    r"backend_full=(\d+) global_inflight_reads=(\d+) inflight_limit=(\d+)"
    r"(?: global_outstanding_reads=(\d+) "
    r"global_callback_untracked_writes=(\d+) "
    r"global_accepted_reads=(\d+) global_completed_reads=(\d+) "
    r"global_accepted_writes=(\d+) global_completed_writes=(\d+))?"
    r")?"
)
BACKEND_GLOBAL_READ_LATENCY_RE = re.compile(
    r"global_read_latency_samples=(?P<samples>\d+) "
    r"global_read_latency_sum=(?P<sum>\d+) "
    r"global_read_latency_avg=(?P<avg>[0-9.]+) "
    r"global_read_latency_p50=(?P<p50>\d+) "
    r"global_read_latency_p90=(?P<p90>\d+) "
    r"global_read_latency_p95=(?P<p95>\d+) "
    r"global_read_latency_p99=(?P<p99>\d+) "
    r"global_read_latency_max=(?P<max>\d+)"
)
GIDS_STORAGE_WINDOW_STAT_RE = re.compile(
    r"GIDS backend partition (?P<partition>\d+): .*?"
    r"storage_window_count=(?P<count>\d+) "
    r"storage_window_bytes=(?P<bytes>\d+) "
    r"storage_window_matched=(?P<matched>\d+) "
    r"storage_window_unmatched=(?P<unmatched>\d+) "
    r"storage_window_reloads=(?P<reloads>\d+) "
    r"storage_window_malformed=(?P<malformed>\d+)"
)
GIDS_PENDING_STAT_RE = re.compile(
    r"GIDS backend partition (?P<partition>\d+): .*?"
    r"valid=(?P<valid_pages>\d+) "
    r"dirty=(?P<dirty_pages>\d+) "
    r"busy=(?P<busy_pages>\d+) "
    r"(?:refcounted_pages=(?P<refcounted_pages>\d+) "
    r"live_page_refs=(?P<live_page_refs>\d+) )?"
    r"fills=(?P<pending_fills>\d+) "
    r"inflight=(?P<inflight_storage>\d+) "
    r"qdepth=(?P<storage_queue_depth>\d+)"
    r"(?: max_waiters_per_page=(?P<max_waiters_per_page>\d+))?"
)
GIDS_GLOBAL_RESOURCE_STAT_RE = re.compile(
    r"GIDS global resources partition (?P<partition>\d+): "
    r"storage_inflight=(?P<storage_inflight>\d+) "
    r"storage_inflight_max=(?P<storage_inflight_max>\d+) "
    r"storage_queue_max=(?P<storage_queue_max>\d+) "
    r"worker_occupancy=(?P<worker_occupancy>\d+) "
    r"worker_occupancy_max=(?P<worker_occupancy_max>\d+) "
    r"worker_queue_max=(?P<worker_queue_max>\d+) "
    r"commit_occupancy=(?P<commit_occupancy>\d+) "
    r"commit_occupancy_max=(?P<commit_occupancy_max>\d+) "
    r"commit_queue_max=(?P<commit_queue_max>\d+)"
    r"(?: storage_inflight_entry_cycles="
    r"(?P<storage_inflight_entry_cycles>\d+) "
    r"sq_occupancy_current=(?P<sq_occupancy_current>\d+) "
    r"sq_occupancy_entry_cycles=(?P<sq_occupancy_entry_cycles>\d+) "
    r"cq_occupancy_current=(?P<cq_occupancy_current>\d+) "
    r"cq_occupancy_entry_cycles=(?P<cq_occupancy_entry_cycles>\d+) "
    r"cid_occupancy_current=(?P<cid_occupancy_current>\d+) "
    r"cid_occupancy_entry_cycles=(?P<cid_occupancy_entry_cycles>\d+))?"
    r"(?: request_table_current=(?P<request_table_current>\d+) "
    r"request_table_max=(?P<request_table_max>\d+) "
    r"request_table_entry_cycles=(?P<request_table_entry_cycles>\d+) "
    r"dependency_request_cycles=(?P<dependency_request_cycles>\d+) "
    r"ldst_outstanding_current=(?P<ldst_outstanding_current>\d+) "
    r"ldst_outstanding_max=(?P<ldst_outstanding_max>\d+) "
    r"ldst_outstanding_entry_cycles="
    r"(?P<ldst_outstanding_entry_cycles>\d+) "
    r"retained_warps_current=(?P<retained_warps_current>\d+) "
    r"retained_warps_max=(?P<retained_warps_max>\d+) "
    r"retained_warp_cycles=(?P<retained_warp_cycles>\d+) "
    r"retained_ctas_current=(?P<retained_ctas_current>\d+) "
    r"retained_ctas_max=(?P<retained_ctas_max>\d+) "
    r"retained_cta_cycles=(?P<retained_cta_cycles>\d+) "
    r"retained_register_cycles=(?P<retained_register_cycles>\d+) "
    r"retained_shared_byte_cycles="
    r"(?P<retained_shared_byte_cycles>\d+) "
    r"scoreboard_entries_current="
    r"(?P<scoreboard_entries_current>\d+) "
    r"scoreboard_entries_max=(?P<scoreboard_entries_max>\d+) "
    r"scoreboard_entry_cycles=(?P<scoreboard_entry_cycles>\d+)"
    r"(?: cache_metadata_resident_current="
    r"(?P<cache_metadata_resident_current>\d+) "
    r"cache_metadata_resident_max=(?P<cache_metadata_resident_max>\d+) "
    r"cache_metadata_resident_entry_cycles="
    r"(?P<cache_metadata_resident_entry_cycles>\d+) "
    r"cache_metadata_busy_current=(?P<cache_metadata_busy_current>\d+) "
    r"cache_metadata_busy_max=(?P<cache_metadata_busy_max>\d+) "
    r"cache_metadata_busy_entry_cycles="
    r"(?P<cache_metadata_busy_entry_cycles>\d+))?"
    r"(?: transaction_latency_samples="
    r"(?P<transaction_latency_samples>\d+) "
    r"transaction_latency_sum=(?P<transaction_latency_sum>\d+) "
    r"transaction_latency_min=(?P<transaction_latency_min>\d+) "
    r"transaction_latency_p50=(?P<transaction_latency_p50>\d+) "
    r"transaction_latency_p90=(?P<transaction_latency_p90>\d+) "
    r"transaction_latency_p99=(?P<transaction_latency_p99>\d+) "
    r"transaction_latency_max=(?P<transaction_latency_max>\d+))?"
    r")?"
)
GIDS_NATIVE_HBM_STAT_RE = re.compile(
    r"gids_native_hbm\[(?P<partition>\d+)\]_queue_current = "
    r"(?P<queue_current>\d+)\s+"
    r"gids_native_hbm\[(?P=partition)\]_queue_max = "
    r"(?P<queue_max>\d+)\s+"
    r"gids_native_hbm\[(?P=partition)\]_issue_rejections = "
    r"(?P<issue_rejections>\d+)\s+"
    r"gids_native_hbm\[(?P=partition)\]_capacity_rejections = "
    r"(?P<capacity_rejections>\d+)"
)
GIDS_WRITEBACK_LATENCY_RE = re.compile(
    r"gids_backend\[(?P<partition>\d+)\]_writeback_latency_cycles = "
    r"(?P<cycles>\d+)"
)
GIDS_MAX_WAITERS_RE = re.compile(
    r"gids_backend\[(?P<partition>\d+)\]_max_waiters_per_page = "
    r"(?P<waiters>\d+)"
)
GIDS_POLL_ASYNC_STAT_RE = re.compile(
    r"GIDS poll_async partition (?P<partition>\d+): "
    r"explicit_stages=(?P<explicit_stages>\d+) "
    r"stage_scheduled=(?P<stage_scheduled>[0-9,]+) "
    r"stage_completed=(?P<stage_completed>[0-9,]+) "
    r"stage_ready_wakeups=(?P<stage_ready_wakeups>[0-9,]+) "
    r"capture_events_elided=(?P<capture_events_elided>\d+)"
)
GIDS_CONTROL_ADMISSION_STAT_RE = re.compile(
    r"GIDS control admission partition (?P<partition>\d+): "
    r"depth=(?P<depth>\d+) pending=(?P<pending>\d+) "
    r"max_pending=(?P<max_pending>\d+) waiting=(?P<waiting>\d+) "
    r"pre_admission=(?P<pre_admission>\d+) timed=(?P<timed>\d+) "
    r"live=(?P<live>\d+) max_waiting=(?P<max_waiting>\d+) "
    r"waits=(?P<waits>\d+) promotions=(?P<promotions>\d+) "
    r"wait_cycles=(?P<wait_cycles>\d+) "
    r"max_wait_cycles=(?P<max_wait_cycles>\d+)"
)
GIDS_SSD_ARRAY_STAT_RE = re.compile(
    r"GIDS SSD array: scheduler=(?P<scheduler>\S+) "
    r"attempts=(?P<attempts>\d+) accepted=(?P<accepted>\d+) "
    r"completed=(?P<completed>\d+) inflight=(?P<inflight>\d+) "
    r"max_inflight=(?P<max_inflight>\d+) "
    r"invalid_queue=(?P<invalid_queue>\d+) "
    r"controller_full=(?P<controller_full>\d+) "
    r"nonmonotonic=(?P<nonmonotonic>\d+)"
)
GIDS_CONTROL_TARGET_MAP_RE = re.compile(
    r"GIDS control target map partition (?P<partition>\d+): "
    r"memory_partitions=(?P<memory_partitions>\d+) "
    r"buffer_alignment=(?P<buffer_alignment>\d+) "
    r"kind_native_chunks_by_target=(?P<kind_native_chunks>[0-9,]+) "
    r"kind_native_rejections_by_target=(?P<kind_native_rejections>[0-9,]+)"
)
GIDS_PARTITION_STAT_RE = re.compile(
    r"GIDS backend partition (?P<partition>\d+): .*?"
    r"hit_rate=(?P<hit_rate>[0-9.]+) accesses=(?P<accesses>\d+) "
    r"hits=(?P<hits>\d+) misses=(?P<misses>\d+) "
    r"cache_probes=(?P<cache_probes>\d+) busy_waits=(?P<busy_waits>\d+) "
    r"queue_full=(?P<queue_full>\d+) "
    r"(?:sq_full=(?P<sq_full>\d+) cq_full=(?P<cq_full>\d+) "
    r"cid_full=(?P<cid_full>\d+) )?"
    r"(?:bam_queue_admission_checks=(?P<bam_queue_admission_checks>\d+) "
    r"bam_sq_admission_blocks=(?P<bam_sq_admission_blocks>\d+) "
    r"bam_cq_admission_blocks=(?P<bam_cq_admission_blocks>\d+) "
    r"bam_cid_admission_blocks=(?P<bam_cid_admission_blocks>\d+) "
    r"bam_queue_admission_wait_events=(?P<bam_queue_admission_wait_events>\d+) "
    r"bam_queue_admission_wait_cycles=(?P<bam_queue_admission_wait_cycles>\d+) "
    r"bam_queue_admission_wait_max_cycles=(?P<bam_queue_admission_wait_max_cycles>\d+) )?"
    r"(?:sq_occupancy_max=(?P<sq_occupancy_max>\d+) "
    r"cq_occupancy_max=(?P<cq_occupancy_max>\d+) "
    r"cid_occupancy_max=(?P<cid_occupancy_max>\d+) "
    r"(?:(?:sq_global_occupancy_max="
    r"(?P<sq_global_occupancy_max>\d+) "
    r"cq_global_occupancy_max="
    r"(?P<cq_global_occupancy_max>\d+) "
    r"cid_global_occupancy_max="
    r"(?P<cid_global_occupancy_max>\d+) )?)"
    r"(?:sq_total_occupancy_max=(?P<sq_total_occupancy_max>\d+) "
    r"cq_total_occupancy_max=(?P<cq_total_occupancy_max>\d+) "
    r"cid_total_occupancy_max=(?P<cid_total_occupancy_max>\d+) "
    r"(?:sq_global_total_occupancy_max="
    r"(?P<sq_global_total_occupancy_max>\d+) "
    r"cq_global_total_occupancy_max="
    r"(?P<cq_global_total_occupancy_max>\d+) "
    r"cid_global_total_occupancy_max="
    r"(?P<cid_global_total_occupancy_max>\d+) )?)?)?"
    r"cache_full=(?P<cache_full>\d+) "
    r"evictions=(?P<evictions>\d+) dirty_evictions=(?P<dirty_evictions>\d+) "
    r"storage_reads=(?P<storage_reads>\d+) "
    r"storage_writebacks=(?P<storage_writebacks>\d+) "
    r"(?:storage_read_completions=(?P<storage_read_completions>\d+) "
    r"storage_writeback_completions=(?P<storage_writeback_completions>\d+) "
    r"(?:storage_first_completion_cycle="
    r"(?P<storage_first_completion_cycle>\d+) "
    r"storage_last_completion_cycle="
    r"(?P<storage_last_completion_cycle>\d+) )?)?"
    r"(?:writeback_latency_cycles=(?P<writeback_latency_cycles>\d+) )?"
    r"(?:direct_io_reads=(?P<direct_io_reads>\d+) "
    r"direct_io_writes=(?P<direct_io_writes>\d+) "
    r"direct_io_completions=(?P<direct_io_completions>\d+) "
    r"(?:direct_io_first_completion_cycle="
    r"(?P<direct_io_first_completion_cycle>\d+) "
    r"direct_io_last_completion_cycle="
    r"(?P<direct_io_last_completion_cycle>\d+) )?"
    r"(?:direct_io_active_lanes=(?P<direct_io_active_lanes>\d+) "
    r"direct_io_max_active_lanes=(?P<direct_io_max_active_lanes>\d+) "
    r"(?:direct_io_logical_producers_started="
    r"(?P<direct_io_logical_producers_started>\d+) "
    r"direct_io_max_producer_residency="
    r"(?P<direct_io_max_producer_residency>\d+) "
    r"(?:direct_io_resident_producers_completed="
    r"(?P<direct_io_resident_producers_completed>\d+) "
    r"direct_io_resident_completion_cycles="
    r"(?P<direct_io_resident_completion_cycles>\d+) "
    r"direct_io_resident_completion_max_cycles="
    r"(?P<direct_io_resident_completion_max_cycles>\d+) )?)?"
    r"(?:direct_io_producers_started="
    r"(?P<direct_io_producers_started>\d+) "
    r"direct_io_producer_commands_configured="
    r"(?P<direct_io_producer_commands_configured>\d+) "
    r"direct_io_producer_commands_issued="
    r"(?P<direct_io_producer_commands_issued>\d+) "
    r"(?:direct_io_producer_quiesce_events="
    r"(?P<direct_io_producer_quiesce_events>\d+) "
    r"direct_io_producer_quiesced_commands="
    r"(?P<direct_io_producer_quiesced_commands>\d+) )?"
    r"direct_io_max_pending_producers="
    r"(?P<direct_io_max_pending_producers>\d+) "
    r"(?:direct_io_producer_refill_attempts="
    r"(?P<direct_io_producer_refill_attempts>\d+) "
    r"direct_io_producer_refill_successes="
    r"(?P<direct_io_producer_refill_successes>\d+) "
    r"(?:direct_io_queue_binding_events="
    r"(?P<direct_io_queue_binding_events>\d+) "
    r"direct_io_queue_binding_reuses="
    r"(?P<direct_io_queue_binding_reuses>\d+) )?"
    r"(?:direct_io_inflight_commands_max="
    r"(?P<direct_io_inflight_commands_max>\d+) "
    r"direct_io_refill_after_completion_events="
    r"(?P<direct_io_refill_after_completion_events>\d+) "
    r"direct_io_refill_after_completion_cycles="
    r"(?P<direct_io_refill_after_completion_cycles>\d+) "
    r"direct_io_refill_after_completion_max_cycles="
    r"(?P<direct_io_refill_after_completion_max_cycles>\d+) )?"
    r"direct_io_producer_async_depth_waits="
    r"(?P<direct_io_producer_async_depth_waits>\d+) "
    r"direct_io_producer_dispatch_waits="
    r"(?P<direct_io_producer_dispatch_waits>\d+) "
    r"(?:direct_io_producer_dormant_wait_events="
    r"(?P<direct_io_producer_dormant_wait_events>\d+) "
    r"direct_io_producer_dormant_wakeups="
    r"(?P<direct_io_producer_dormant_wakeups>\d+) "
    r"direct_io_producer_dormant_wait_cycles="
    r"(?P<direct_io_producer_dormant_wait_cycles>\d+) "
    r"direct_io_producer_resident_hol_skips="
    r"(?P<direct_io_producer_resident_hol_skips>\d+) "
    r"direct_io_dormant_producers="
    r"(?P<direct_io_dormant_producers>\d+) "
    r"direct_io_max_dormant_producers="
    r"(?P<direct_io_max_dormant_producers>\d+) )?"
    r"direct_io_producer_control_dep_waits="
    r"(?P<direct_io_producer_control_dep_waits>\d+) "
    r"direct_io_producer_control_dep_wait_cycles="
    r"(?P<direct_io_producer_control_dep_wait_cycles>\d+) "
    r"direct_io_producer_blocked_storage_queue="
    r"(?P<direct_io_producer_blocked_storage_queue>\d+) "
    r"direct_io_producer_blocked_worker_queue="
    r"(?P<direct_io_producer_blocked_worker_queue>\d+) "
    r"direct_io_producer_blocked_sq="
    r"(?P<direct_io_producer_blocked_sq>\d+) "
    r"direct_io_producer_blocked_cq="
    r"(?P<direct_io_producer_blocked_cq>\d+) "
    r"direct_io_producer_blocked_cid="
    r"(?P<direct_io_producer_blocked_cid>\d+) "
    r"direct_io_producer_blocked_invalid="
    r"(?P<direct_io_producer_blocked_invalid>\d+) "
    r"(?:direct_io_pending_commands="
    r"(?P<direct_io_pending_commands>\d+) "
    r"direct_io_pending_commands_max="
    r"(?P<direct_io_pending_commands_max>\d+) "
    r"(?:direct_io_queue_sample_cycles="
    r"(?P<direct_io_queue_sample_cycles>\d+) "
    r"direct_io_sq_occupancy_sample_sum="
    r"(?P<direct_io_sq_occupancy_sample_sum>\d+) "
    r"direct_io_cq_occupancy_sample_sum="
    r"(?P<direct_io_cq_occupancy_sample_sum>\d+) "
    r"direct_io_cid_occupancy_sample_sum="
    r"(?P<direct_io_cid_occupancy_sample_sum>\d+) "
    r"direct_io_pending_commands_sample_sum="
    r"(?P<direct_io_pending_commands_sample_sum>\d+) "
    r"direct_io_producer_inflight_sample_sum="
    r"(?P<direct_io_producer_inflight_sample_sum>\d+) )?"
    r"(?:direct_io_sq_visibility_events="
    r"(?P<direct_io_sq_visibility_events>\d+) "
    r"direct_io_sq_visibility_cycles="
    r"(?P<direct_io_sq_visibility_cycles>\d+) "
    r"direct_io_sq_visibility_max_cycles="
    r"(?P<direct_io_sq_visibility_max_cycles>\d+) "
    r"(?:direct_io_batch_flushes="
    r"(?P<direct_io_batch_flushes>\d+) "
    r"direct_io_batch_flush_commands="
    r"(?P<direct_io_batch_flush_commands>\d+) "
    r"direct_io_batch_flush_max_commands="
    r"(?P<direct_io_batch_flush_max_commands>\d+) "
    r"(?:direct_io_poll_groups_created="
    r"(?P<direct_io_poll_groups_created>\d+) "
    r"direct_io_poll_groups_completed="
    r"(?P<direct_io_poll_groups_completed>\d+) "
    r"direct_io_poll_group_commands="
    r"(?P<direct_io_poll_group_commands>\d+) "
    r"direct_io_poll_group_barrier_cycles="
    r"(?P<direct_io_poll_group_barrier_cycles>\d+) "
    r"direct_io_poll_group_release_wait_events="
    r"(?P<direct_io_poll_group_release_wait_events>\d+) "
    r"direct_io_poll_group_release_wait_cycles="
    r"(?P<direct_io_poll_group_release_wait_cycles>\d+) "
    r"direct_io_poll_group_release_wait_max_cycles="
    r"(?P<direct_io_poll_group_release_wait_max_cycles>\d+) "
    r"(?:direct_io_poll_tokens_created="
    r"(?P<direct_io_poll_tokens_created>\d+) "
    r"direct_io_poll_tokens_completed="
    r"(?P<direct_io_poll_tokens_completed>\d+) "
    r"(?:direct_io_poll_token_group_barrier_wait_cycles="
    r"(?P<direct_io_poll_token_group_barrier_wait_cycles>\d+) "
    r"direct_io_poll_token_group_barrier_wait_max_cycles="
    r"(?P<direct_io_poll_token_group_barrier_wait_max_cycles>\d+) "
    r"direct_io_poll_token_group_cursor_wait_cycles="
    r"(?P<direct_io_poll_token_group_cursor_wait_cycles>\d+) "
    r"direct_io_poll_token_group_cursor_wait_max_cycles="
    r"(?P<direct_io_poll_token_group_cursor_wait_max_cycles>\d+) )?"
    r"direct_io_poll_token_cq_poll_cycles="
    r"(?P<direct_io_poll_token_cq_poll_cycles>\d+) "
    r"direct_io_poll_token_cq_poll_max_cycles="
    r"(?P<direct_io_poll_token_cq_poll_max_cycles>\d+) "
    r"direct_io_poll_token_cq_dequeue_cycles="
    r"(?P<direct_io_poll_token_cq_dequeue_cycles>\d+) "
    r"direct_io_poll_token_cq_dequeue_max_cycles="
    r"(?P<direct_io_poll_token_cq_dequeue_max_cycles>\d+) "
    r"direct_io_poll_token_cid_release_cycles="
    r"(?P<direct_io_poll_token_cid_release_cycles>\d+) "
    r"direct_io_poll_token_cid_release_max_cycles="
    r"(?P<direct_io_poll_token_cid_release_max_cycles>\d+) "
    r"direct_io_poll_token_release_wait_events="
    r"(?P<direct_io_poll_token_release_wait_events>\d+) "
    r"direct_io_poll_token_release_wait_cycles="
    r"(?P<direct_io_poll_token_release_wait_cycles>\d+) "
    r"direct_io_poll_token_release_wait_max_cycles="
    r"(?P<direct_io_poll_token_release_wait_max_cycles>\d+) "
    r"(?:direct_io_poll_tokens_pending="
    r"(?P<direct_io_poll_tokens_pending>\d+) "
    r"direct_io_cq_poll_wait_pending="
    r"(?P<direct_io_cq_poll_wait_pending>\d+) "
    r"direct_io_cq_poll_wait_pending_native_reads="
    r"(?P<direct_io_cq_poll_wait_pending_native_reads>\d+) "
    r"direct_io_cq_release_pending="
    r"(?P<direct_io_cq_release_pending>\d+) "
    r"direct_io_cq_release_pending_dependencies="
    r"(?P<direct_io_cq_release_pending_dependencies>\d+) "
    r"direct_io_poll_groups_open="
    r"(?P<direct_io_poll_groups_open>\d+) "
    r"direct_io_poll_group_release_wait_open="
    r"(?P<direct_io_poll_group_release_wait_open>\d+) )?)?)?)?)?)?)?)?"
    r"(?:storage_issue_pending="
    r"(?P<storage_issue_pending>\d+) "
    r"storage_issue_pending_deferred_sq="
    r"(?P<storage_issue_pending_deferred_sq>\d+) "
    r"storage_issue_pending_sq_ticket_not_issued="
    r"(?P<storage_issue_pending_sq_ticket_not_issued>\d+) "
    r"storage_issue_pending_sq_commit_wait="
    r"(?P<storage_issue_pending_sq_commit_wait>\d+) "
    r"storage_issue_pending_sq_commit_done="
    r"(?P<storage_issue_pending_sq_commit_done>\d+) "
    r"storage_issue_pending_with_deps="
    r"(?P<storage_issue_pending_with_deps>\d+) "
    r"storage_issue_pending_ready_deps="
    r"(?P<storage_issue_pending_ready_deps>\d+) "
    r"storage_issue_pending_not_ready_deps="
    r"(?P<storage_issue_pending_not_ready_deps>\d+) "
    r"storage_issue_pending_future_deps="
    r"(?P<storage_issue_pending_future_deps>\d+) "
    r"storage_issue_pending_max_age="
    r"(?P<storage_issue_pending_max_age>\d+) "
    r"storage_issue_pending_dependency_kind="
    r"(?P<storage_issue_pending_dependency_kind>[0-9,]+) "
    r"storage_issue_pending_dependency_ready_kind="
    r"(?P<storage_issue_pending_dependency_ready_kind>[0-9,]+) "
    r"storage_issue_pending_dependency_not_ready_kind="
    r"(?P<storage_issue_pending_dependency_not_ready_kind>[0-9,]+) "
    r"storage_issue_pending_dependency_future_kind="
    r"(?P<storage_issue_pending_dependency_future_kind>[0-9,]+) "
    r"storage_issue_pending_dependency_unissued_kind="
    r"(?P<storage_issue_pending_dependency_unissued_kind>[0-9,]+) "
    r"storage_issue_pending_dependency_partial_kind="
    r"(?P<storage_issue_pending_dependency_partial_kind>[0-9,]+) "
    r"storage_issue_pending_dependency_issued_wait_kind="
    r"(?P<storage_issue_pending_dependency_issued_wait_kind>[0-9,]+) "
    r"storage_issue_pending_dependency_issue_after_kind="
    r"(?P<storage_issue_pending_dependency_issue_after_kind>[0-9,]+) "
    r"storage_issue_pending_dependency_dispatch_future_kind="
    r"(?P<storage_issue_pending_dependency_dispatch_future_kind>[0-9,]+) "
    r"storage_issue_pending_dependency_next_issue_future_kind="
    r"(?P<storage_issue_pending_dependency_next_issue_future_kind>[0-9,]+) )?"
    r"(?:storage_issue_queue_selections="
    r"(?P<storage_issue_queue_selections>[0-9,]+) )?"
    r"(?:direct_io_queue_selections="
    r"(?P<direct_io_queue_selections>[0-9,]+) "
    r"(?:direct_io_burst_precheck_commands="
    r"(?P<direct_io_burst_precheck_commands>\d+) "
    r"direct_io_burst_precheck_blocks="
    r"(?P<direct_io_burst_precheck_blocks>\d+) "
    r"direct_io_burst_precheck_blocked_commands="
    r"(?P<direct_io_burst_precheck_blocked_commands>\d+) )?)?)?)?"
    r"(?:transactions_created=(?P<transactions_created>\d+) "
    r"transactions_completed=(?P<transactions_completed>\d+) "
    r"transactions_inflight=(?P<transactions_inflight>\d+) "
    r"transactions_legacy_l2_bridge=(?P<transactions_legacy_l2_bridge>\d+) "
    r"pre_l2_pseudo_ops=(?P<pre_l2_pseudo_ops>\d+) "
    r"cache_slot_replay_requests=(?P<cache_slot_replay_requests>\d+) "
    r"cache_slot_replay_bytes=(?P<cache_slot_replay_bytes>\d+) "
    r"(?:cache_slot_replay_return_annotations="
    r"(?P<cache_slot_replay_return_annotations>\d+) "
    r"cache_slot_replay_return_chunks="
    r"(?P<cache_slot_replay_return_chunks>\d+) "
    r"cache_slot_replay_return_bytes="
    r"(?P<cache_slot_replay_return_bytes>\d+) )?"
    r"(?:cross_page_requests=(?P<cross_page_requests>\d+) "
    r"cross_page_bytes=(?P<cross_page_bytes>\d+) )?"
    r"cache_slot_replay_completions=(?P<cache_slot_replay_completions>\d+) "
    r"(?:cache_slot_replay_orphan_requests="
    r"(?P<cache_slot_replay_orphan_requests>\d+) "
    r"cache_slot_replay_orphan_completions="
    r"(?P<cache_slot_replay_orphan_completions>\d+) )?"
    r"(?:cache_slot_ref_acquires=(?P<cache_slot_ref_acquires>\d+) "
    r"cache_slot_ref_releases=(?P<cache_slot_ref_releases>\d+) )?"
    r"(?:cache_slot_l2_invalidation_requests=(?P<cache_slot_l2_invalidation_requests>\d+) "
    r"cache_slot_l2_invalidation_lines=(?P<cache_slot_l2_invalidation_lines>\d+) "
    r"cache_slot_l2_invalidation_hits=(?P<cache_slot_l2_invalidation_hits>\d+) )?"
    r"(?:shader_replay_tokens_created=(?P<shader_replay_tokens_created>\d+) "
    r"shader_replay_tokens_issued=(?P<shader_replay_tokens_issued>\d+) "
    r"shader_replay_tokens_completed=(?P<shader_replay_tokens_completed>\d+) "
    r"shader_replay_token_wait_cycles=(?P<shader_replay_token_wait_cycles>\d+) "
    r"(?:shader_replay_ldst_instructions=(?P<shader_replay_ldst_instructions>\d+) "
    r"shader_replay_ldst_issue_cycles=(?P<shader_replay_ldst_issue_cycles>\d+) "
    r"shader_replay_ldst_wait_cycles=(?P<shader_replay_ldst_wait_cycles>\d+) "
    r"shader_replay_ldst_max_wait_cycles=(?P<shader_replay_ldst_max_wait_cycles>\d+) )?"
    r")?"
    r"(?:shader_completion_tokens=(?P<shader_completion_tokens>\d+) )?"
    r"original_mem_fetch_completions=(?P<original_mem_fetch_completions>\d+) "
    r"normal_l2_mshr_held_cycles_by_gids=(?P<normal_l2_mshr_held_cycles_by_gids>\d+) )?"
    r"(?:micro_ops_total=(?P<micro_ops_total>\d+) "
    r"micro_op_cycles=(?P<micro_op_cycles>\d+) "
    r"micro_op_memory_bytes=(?P<micro_op_memory_bytes>\d+) "
    r"micro_op_atomic_ops=(?P<micro_op_atomic_ops>\d+) "
    r"(?:micro_op_issue_cycles=(?P<micro_op_issue_cycles>\d+) "
    r"micro_op_scoreboard_wait_cycles=(?P<micro_op_scoreboard_wait_cycles>\d+) "
    r"micro_op_sm_issue_wait_cycles=(?P<micro_op_sm_issue_wait_cycles>\d+) "
    r"micro_op_max_issue_wait_cycles=(?P<micro_op_max_issue_wait_cycles>\d+) "
    r"(?:micro_op_scoreboard_wait_by_kind="
    r"(?P<micro_op_scoreboard_wait_by_kind>[0-9,]+) "
    r"micro_op_sm_wait_by_kind=(?P<micro_op_sm_wait_by_kind>[0-9,]+) "
    r"micro_op_max_issue_wait_by_kind="
    r"(?P<micro_op_max_issue_wait_by_kind>[0-9,]+) "
    r"(?:micro_op_scoreboard_wait_edge_by_kind="
    r"(?P<micro_op_scoreboard_wait_edge_by_kind>[0-9,]+) )?)?)?"
    r"uop_match_page=(?P<uop_match_page>\d+) "
    r"uop_cache_probe=(?P<uop_cache_probe>\d+) "
    r"uop_ref_acquire=(?P<uop_ref_acquire>\d+) "
    r"uop_victim_select=(?P<uop_victim_select>\d+) "
    r"uop_build_nvme_cmd=(?P<uop_build_nvme_cmd>\d+) "
    r"uop_sq_reserve=(?P<uop_sq_reserve>\d+) "
    r"uop_sq_commit=(?P<uop_sq_commit>\d+) "
    r"uop_mmio_doorbell=(?P<uop_mmio_doorbell>\d+) "
    r"uop_cq_poll=(?P<uop_cq_poll>\d+) "
    r"uop_cq_consume=(?P<uop_cq_consume>\d+) "
    r"(?:uop_cache_slot_replay=(?P<uop_cache_slot_replay>\d+) )?"
    r"uop_ref_release=(?P<uop_ref_release>\d+) "
    r"uop_wait=(?P<uop_wait>\d+) )?"
    r"hbm_fills=(?P<hbm_fills>\d+) hbm_fill_bytes=(?P<hbm_fill_bytes>\d+) "
    r"(?:hbm_hit_reads=(?P<hbm_hit_reads>\d+) "
    r"hbm_hit_writes=(?P<hbm_hit_writes>\d+) "
    r"hbm_hit_read_bytes=(?P<hbm_hit_read_bytes>\d+) "
    r"hbm_hit_write_bytes=(?P<hbm_hit_write_bytes>\d+) "
    r"(?:pcie_mmio_doorbells=(?P<pcie_mmio_doorbells>\d+) "
    r"pcie_mmio_bytes=(?P<pcie_mmio_bytes>\d+) "
    r"pcie_sqe_fetches=(?P<pcie_sqe_fetches>\d+) "
    r"pcie_sqe_fetch_bytes=(?P<pcie_sqe_fetch_bytes>\d+) "
    r"pcie_prp_fetches=(?P<pcie_prp_fetches>\d+) "
    r"pcie_prp_fetch_bytes=(?P<pcie_prp_fetch_bytes>\d+) "
    r"pcie_read_dma=(?P<pcie_read_dma>\d+) "
    r"pcie_read_dma_bytes=(?P<pcie_read_dma_bytes>\d+) "
    r"pcie_write_dma=(?P<pcie_write_dma>\d+) "
    r"pcie_write_dma_bytes=(?P<pcie_write_dma_bytes>\d+) "
    r"pcie_cqe_writes=(?P<pcie_cqe_writes>\d+) "
    r"pcie_cqe_write_bytes=(?P<pcie_cqe_write_bytes>\d+) "
    r"(?:pcie_fabric_events=(?P<pcie_fabric_events>\d+) "
    r"pcie_fabric_bytes=(?P<pcie_fabric_bytes>\d+) "
    r"pcie_fabric_service_cycles=(?P<pcie_fabric_service_cycles>\d+) "
    r"pcie_fabric_queue_delay=(?P<pcie_fabric_queue_delay>\d+) "
    r"pcie_fabric_max_queue_delay=(?P<pcie_fabric_max_queue_delay>\d+) "
    r"pcie_fabric_g2d_events=(?P<pcie_fabric_g2d_events>\d+) "
    r"pcie_fabric_g2d_bytes=(?P<pcie_fabric_g2d_bytes>\d+) "
    r"(?:pcie_fabric_g2d_service_cycles=(?P<pcie_fabric_g2d_service_cycles>\d+) )?"
    r"pcie_fabric_g2d_queue_delay=(?P<pcie_fabric_g2d_queue_delay>\d+) "
    r"(?:pcie_fabric_g2d_max_queue_delay=(?P<pcie_fabric_g2d_max_queue_delay>\d+) )?"
    r"pcie_fabric_d2g_events=(?P<pcie_fabric_d2g_events>\d+) "
    r"pcie_fabric_d2g_bytes=(?P<pcie_fabric_d2g_bytes>\d+) "
    r"(?:pcie_fabric_d2g_service_cycles=(?P<pcie_fabric_d2g_service_cycles>\d+) )?"
    r"pcie_fabric_d2g_queue_delay=(?P<pcie_fabric_d2g_queue_delay>\d+) "
    r"(?:pcie_fabric_d2g_max_queue_delay=(?P<pcie_fabric_d2g_max_queue_delay>\d+) )?"
    r"pcie_fabric_mmio_events=(?P<pcie_fabric_mmio_events>\d+) "
    r"pcie_fabric_mmio_bytes=(?P<pcie_fabric_mmio_bytes>\d+) "
    r"(?:pcie_fabric_mmio_service_cycles=(?P<pcie_fabric_mmio_service_cycles>\d+) )?"
    r"pcie_fabric_mmio_queue_delay=(?P<pcie_fabric_mmio_queue_delay>\d+) )?)?"
    r"(?:pcie_fabric_mmio_max_queue_delay=(?P<pcie_fabric_mmio_max_queue_delay>\d+) )?"
    r"(?:storage_unit_ops=(?P<storage_unit_ops>\d+) "
    r"storage_sched_delay=(?P<storage_sched_delay>\d+) "
    r"storage_min_delay=(?P<storage_min_delay>\d+) "
    r"storage_queue_delay=(?P<storage_queue_delay>\d+) "
    r"storage_max_queue_delay=(?P<storage_max_queue_delay>\d+) )?"
    r"(?:swarmio_unit_ops=(?P<swarmio_unit_ops>\d+) "
    r"swarmio_sched_delay=(?P<swarmio_sched_delay>\d+) "
    r"swarmio_min_delay=(?P<swarmio_min_delay>\d+) "
    r"swarmio_queue_delay=(?P<swarmio_queue_delay>\d+) "
    r"swarmio_max_queue_delay=(?P<swarmio_max_queue_delay>\d+) "
    r"swarmio_service_dispatches=(?P<swarmio_service_dispatches>\d+) "
    r"swarmio_worker_queue_full=(?P<swarmio_worker_queue_full>\d+) "
    r"swarmio_worker_queue_max=(?P<swarmio_worker_queue_max>\d+) "
    r"(?:swarmio_commit_queue_full=(?P<swarmio_commit_queue_full>\d+) "
    r"swarmio_commit_queue_max=(?P<swarmio_commit_queue_max>\d+) "
    r"(?:(?:swarmio_commit_queue_wait_events="
    r"(?P<swarmio_commit_queue_wait_events>\d+) "
    r"swarmio_commit_queue_wait_cycles="
    r"(?P<swarmio_commit_queue_wait_cycles>\d+) "
    r"swarmio_commit_queue_wait_max_cycles="
    r"(?P<swarmio_commit_queue_wait_max_cycles>\d+) )?)?"
    r")?"
    r"(?:swarmio_dispatch_fetches=(?P<swarmio_dispatch_fetches>\d+) "
    r"swarmio_dispatch_sqe_fetched=(?P<swarmio_dispatch_sqe_fetched>\d+) "
    r"swarmio_dispatch_fetch_bytes=(?P<swarmio_dispatch_fetch_bytes>\d+) "
    r"swarmio_dispatch_max_batch=(?P<swarmio_dispatch_max_batch>\d+) "
    r"swarmio_worker_dma_requests=(?P<swarmio_worker_dma_requests>\d+) "
    r"swarmio_worker_dma_descs=(?P<swarmio_worker_dma_descs>\d+) "
    r"swarmio_worker_dma_batches=(?P<swarmio_worker_dma_batches>\d+) "
    r"swarmio_worker_dma_queue_delay=(?P<swarmio_worker_dma_queue_delay>\d+) "
    r"swarmio_worker_dma_max_queue_delay=(?P<swarmio_worker_dma_max_queue_delay>\d+) "
    r"swarmio_commit_enqueues=(?P<swarmio_commit_enqueues>\d+) "
    r"swarmio_commit_completions=(?P<swarmio_commit_completions>\d+) "
    r"swarmio_commit_queue_delay=(?P<swarmio_commit_queue_delay>\d+) "
    r"swarmio_commit_max_queue_delay=(?P<swarmio_commit_max_queue_delay>\d+) )?)?)?"
    r"(?:sq_doorbells=(?P<sq_doorbells>\d+) "
    r"cq_doorbells=(?P<cq_doorbells>\d+) "
    r"sq_doorbell_cycles=(?P<sq_doorbell_cycles>\d+) "
    r"cq_doorbell_cycles=(?P<cq_doorbell_cycles>\d+) "
    r"cq_poll_attempts=(?P<cq_poll_attempts>\d+) "
    r"cq_poll_hits=(?P<cq_poll_hits>\d+) "
    r"cq_poll_misses=(?P<cq_poll_misses>\d+) "
    r"cq_poll_cycles=(?P<cq_poll_cycles>\d+) "
    r"(?:cq_poll_wait_rounds=(?P<cq_poll_wait_rounds>\d+) "
    r"cq_poll_wait_cycles=(?P<cq_poll_wait_cycles>\d+) "
    r"cq_poll_wait_max_cycles=(?P<cq_poll_wait_max_cycles>\d+) "
    r"(?:(?:cq_poll_wait_scan_cycles="
    r"(?P<cq_poll_wait_scan_cycles>\d+) "
    r"cq_poll_wait_scan_visits="
    r"(?P<cq_poll_wait_scan_visits>\d+) "
    r"cq_poll_wait_native_sleep_events="
    r"(?P<cq_poll_wait_native_sleep_events>\d+) )?)?"
    r")?"
    r"(?:cq_release_pending=(?P<cq_release_pending>\d+) "
    r"cq_release_max_pending=(?P<cq_release_max_pending>\d+) "
    r"cq_release_events=(?P<cq_release_events>\d+) "
    r"cq_release_completions=(?P<cq_release_completions>\d+) "
    r"cq_release_scan_cycles=(?P<cq_release_scan_cycles>\d+) "
    r"cq_release_scan_visits=(?P<cq_release_scan_visits>\d+) "
    r"cq_release_future_skips=(?P<cq_release_future_skips>\d+) "
    r"cq_release_dependency_wait_events="
    r"(?P<cq_release_dependency_wait_events>\d+) "
    r"cq_release_dependency_wait_cycles="
    r"(?P<cq_release_dependency_wait_cycles>\d+) "
    r"cq_release_dependency_max_wait_cycles="
    r"(?P<cq_release_dependency_max_wait_cycles>\d+) "
    r"(?:cq_release_dependency_blocked_kind="
    r"(?P<cq_release_dependency_blocked_kind>[0-9,]+) "
    r"cq_release_dependency_blocked_not_ready_kind="
    r"(?P<cq_release_dependency_blocked_not_ready_kind>[0-9,]+) "
    r"cq_release_dependency_blocked_future_kind="
    r"(?P<cq_release_dependency_blocked_future_kind>[0-9,]+) "
    r"(?:cq_release_pending_dependency_kind="
    r"(?P<cq_release_pending_dependency_kind>[0-9,]+) "
    r"cq_release_pending_dependency_ready_kind="
    r"(?P<cq_release_pending_dependency_ready_kind>[0-9,]+) "
    r"cq_release_pending_dependency_not_ready_kind="
    r"(?P<cq_release_pending_dependency_not_ready_kind>[0-9,]+) "
    r"cq_release_pending_dependency_future_kind="
    r"(?P<cq_release_pending_dependency_future_kind>[0-9,]+) "
    r"(?:cq_release_pending_dependency_unissued_kind="
    r"(?P<cq_release_pending_dependency_unissued_kind>[0-9,]+) "
    r"cq_release_pending_dependency_partial_kind="
    r"(?P<cq_release_pending_dependency_partial_kind>[0-9,]+) "
    r"cq_release_pending_dependency_issued_wait_kind="
    r"(?P<cq_release_pending_dependency_issued_wait_kind>[0-9,]+) "
    r"cq_release_pending_dependency_issue_after_kind="
    r"(?P<cq_release_pending_dependency_issue_after_kind>[0-9,]+) "
    r"cq_release_pending_dependency_dispatch_future_kind="
    r"(?P<cq_release_pending_dependency_dispatch_future_kind>[0-9,]+) "
    r"cq_release_pending_dependency_next_issue_future_kind="
    r"(?P<cq_release_pending_dependency_next_issue_future_kind>[0-9,]+) "
    r")?)?)?)?"
    r"(?:cq_scan_entries=(?P<cq_scan_entries>\d+) "
    r"cq_scan_rounds=(?P<cq_scan_rounds>\d+) "
    r"cq_phase_mismatches=(?P<cq_phase_mismatches>\d+) "
    r"sq_tail_wraps=(?P<sq_tail_wraps>\d+) "
    r"sq_head_wraps=(?P<sq_head_wraps>\d+) "
    r"cq_tail_wraps=(?P<cq_tail_wraps>\d+) "
    r"cq_head_wraps=(?P<cq_head_wraps>\d+) "
    r"(?:sq_ticket_wait_cycles=(?P<sq_ticket_wait_cycles>\d+) "
    r"(?:sq_ticket_turn_wait_events=(?P<sq_ticket_turn_wait_events>\d+) "
    r"sq_ticket_turn_wait_max_cycles=(?P<sq_ticket_turn_wait_max_cycles>\d+) "
    r"(?:sq_resident_ticket_events=(?P<sq_resident_ticket_events>\d+) "
    r"sq_resident_ticket_wait_events=(?P<sq_resident_ticket_wait_events>\d+) "
    r"sq_resident_ticket_commits=(?P<sq_resident_ticket_commits>\d+) )?)?"
    r"sq_hole_cycles=(?P<sq_hole_cycles>\d+) "
    r"sq_doorbell_batches=(?P<sq_doorbell_batches>\d+) "
    r"sq_doorbell_sqe_total=(?P<sq_doorbell_sqe_total>\d+) "
    r"(?:sq_completion_holes=(?P<sq_completion_holes>\d+) "
    r"sq_out_of_order_completions=(?P<sq_out_of_order_completions>\d+) "
    r"sq_head_advance_total=(?P<sq_head_advance_total>\d+) )?"
    r"polling_warp_reentries=(?P<polling_warp_reentries>\d+) "
    r"polling_warp_cycles=(?P<polling_warp_cycles>\d+) "
    r"waiting_warp_events=(?P<waiting_warp_events>\d+) )?"
    r"cid_allocations=(?P<cid_allocations>\d+) "
    r"cid_releases=(?P<cid_releases>\d+) )?)?"
    r"(?:metadata_requests=(?P<metadata_requests>\d+) "
    r"metadata_bytes=(?P<metadata_bytes>\d+) "
    r"metadata_service_cycles=(?P<metadata_service_cycles>\d+) "
    r"metadata_queue_delay=(?P<metadata_queue_delay>\d+) "
    r"metadata_max_queue_delay=(?P<metadata_max_queue_delay>\d+) "
    r"replacement_scans=(?P<replacement_scans>\d+) "
    r"replacement_second_chances=(?P<replacement_second_chances>\d+) "
    r"(?:bam_refcount_acquires=(?P<bam_refcount_acquires>\d+) "
    r"bam_refcount_releases=(?P<bam_refcount_releases>\d+) "
    r"bam_state_fetch_adds=(?P<bam_state_fetch_adds>\d+) "
    r"bam_busy_state_polls=(?P<bam_busy_state_polls>\d+) "
    r"bam_busy_poll_cycles=(?P<bam_busy_poll_cycles>\d+) "
    r"bam_slot_lock_attempts=(?P<bam_slot_lock_attempts>\d+) "
    r"bam_slot_lock_successes=(?P<bam_slot_lock_successes>\d+) "
    r"bam_slot_lock_failures=(?P<bam_slot_lock_failures>\d+) "
    r"bam_victim_refcount_blocked=(?P<bam_victim_refcount_blocked>\d+) "
    r"bam_dirty_victim_writebacks=(?P<bam_dirty_victim_writebacks>\d+) "
    r"(?:bam_tlb_lookups=(?P<bam_tlb_lookups>\d+) "
    r"bam_metadata_atomic_ops=(?P<bam_metadata_atomic_ops>\d+) "
    r"bam_metadata_atomic_bytes=(?P<bam_metadata_atomic_bytes>\d+) "
    r"bam_warp_groups=(?P<bam_warp_groups>\d+) "
    r"bam_warp_leaders=(?P<bam_warp_leaders>\d+) "
    r"bam_warp_coalesced_lanes=(?P<bam_warp_coalesced_lanes>\d+) "
    r"bam_warp_divergent_groups=(?P<bam_warp_divergent_groups>\d+) "
    r"bam_cache_lock_retries=(?P<bam_cache_lock_retries>\d+) "
    r"bam_slot_state_reads=(?P<bam_slot_state_reads>\d+) "
    r"bam_slot_state_writes=(?P<bam_slot_state_writes>\d+) "
    r"bam_clock_hand_updates=(?P<bam_clock_hand_updates>\d+) "
    r"bam_queue_ticket_fetch_adds=(?P<bam_queue_ticket_fetch_adds>\d+) "
    r"bam_queue_lock_acquires=(?P<bam_queue_lock_acquires>\d+) "
    r"(?:bam_queue_lock_retries=(?P<bam_queue_lock_retries>\d+) "
    r"bam_queue_lock_backoff_cycles=(?P<bam_queue_lock_backoff_cycles>\d+) "
    r"bam_queue_lock_max_backoff_cycles=(?P<bam_queue_lock_max_backoff_cycles>\d+) "
    r"(?:bam_cid_ticket_fetch_adds="
    r"(?P<bam_cid_ticket_fetch_adds>\d+) "
    r"bam_cid_state_fetch_ors=(?P<bam_cid_state_fetch_ors>\d+) "
    r"bam_cid_state_stores=(?P<bam_cid_state_stores>\d+) )?"
    r"(?:bam_cq_pos_lock_acquires=(?P<bam_cq_pos_lock_acquires>\d+) "
    r"bam_cq_pos_lock_retries=(?P<bam_cq_pos_lock_retries>\d+) "
    r"bam_cq_pos_lock_backoff_cycles="
    r"(?P<bam_cq_pos_lock_backoff_cycles>\d+) "
    r"bam_cq_pos_lock_max_backoff_cycles="
    r"(?P<bam_cq_pos_lock_max_backoff_cycles>\d+) "
    r"bam_cq_pos_lock_hold_cycles="
    r"(?P<bam_cq_pos_lock_hold_cycles>\d+) "
    r"bam_cq_pos_lock_max_hold_cycles="
    r"(?P<bam_cq_pos_lock_max_hold_cycles>\d+) )?)?"
    r")?"
    r"(?:bam_prp1_reads=(?P<bam_prp1_reads>\d+) "
    r"bam_prp2_reads=(?P<bam_prp2_reads>\d+) "
    r"bam_prp_table_read_bytes=(?P<bam_prp_table_read_bytes>\d+) "
    r"bam_nvm_cmd_headers=(?P<bam_nvm_cmd_headers>\d+) "
    r"bam_nvm_cmd_data_ptrs=(?P<bam_nvm_cmd_data_ptrs>\d+) "
    r"bam_nvm_cmd_rw_blks=(?P<bam_nvm_cmd_rw_blks>\d+) "
    r"bam_second_reads=(?P<bam_second_reads>\d+) "
    r"(?:bam_pc_q_head_reads=(?P<bam_pc_q_head_reads>\d+) "
    r"bam_pc_q_head_writes=(?P<bam_pc_q_head_writes>\d+) "
    r"bam_pc_q_tail_fetch_adds=(?P<bam_pc_q_tail_fetch_adds>\d+) "
    r"bam_pc_q_lock_acquires=(?P<bam_pc_q_lock_acquires>\d+) "
    r"bam_extra_reads_updates=(?P<bam_extra_reads_updates>\d+) )?)?)?)?"
    r"(?:control_memory_requests=(?P<control_memory_requests>\d+) "
    r"control_memory_reads=(?P<control_memory_reads>\d+) "
    r"control_memory_writes=(?P<control_memory_writes>\d+) "
    r"control_memory_bytes=(?P<control_memory_bytes>\d+) "
    r"control_memory_service_cycles=(?P<control_memory_service_cycles>\d+) "
    r"control_memory_queue_delay=(?P<control_memory_queue_delay>\d+) "
    r"control_memory_max_queue_delay=(?P<control_memory_max_queue_delay>\d+) "
    r"control_memory_full=(?P<control_memory_full>\d+) "
    r"control_memory_pending=(?P<control_memory_pending>\d+) "
    r"control_memory_max_pending=(?P<control_memory_max_pending>\d+) "
    r"control_native_reads=(?P<control_native_reads>\d+) "
    r"control_native_writes=(?P<control_native_writes>\d+) "
    r"control_native_completions=(?P<control_native_completions>\d+) "
    r"control_native_rejections=(?P<control_native_rejections>\d+) "
    r"(?:control_native_target_read_chunks="
    r"(?P<control_native_target_read_chunks>[0-9,]+) "
    r"control_native_target_write_chunks="
    r"(?P<control_native_target_write_chunks>[0-9,]+) "
    r"control_native_target_rejections="
    r"(?P<control_native_target_rejections>[0-9,]+) )?"
    r"(?:control_warp_ordered_events=(?P<control_warp_ordered_events>\d+) "
    r"control_warp_issue_wait=(?P<control_warp_issue_wait>\d+) "
    r"control_warp_max_issue_wait=(?P<control_warp_max_issue_wait>\d+) )?"
    r"(?:control_event_scan_cycles=(?P<control_event_scan_cycles>\d+) "
    r"control_event_scan_visits=(?P<control_event_scan_visits>\d+) "
    r"control_event_future_skips=(?P<control_event_future_skips>\d+) "
    r"control_event_blocked_warp_skips="
    r"(?P<control_event_blocked_warp_skips>\d+) "
    r"(?:control_event_blocked_warp_dormant="
    r"(?P<control_event_blocked_warp_dormant>\d+) "
    r"control_event_blocked_warp_wakeups="
    r"(?P<control_event_blocked_warp_wakeups>\d+) )?"
    r"control_event_issue_wait_skips="
    r"(?P<control_event_issue_wait_skips>\d+) "
    r"control_event_retained_ready="
    r"(?P<control_event_retained_ready>\d+) "
    r"control_event_erases=(?P<control_event_erases>\d+) "
    r"(?:control_issue_dependency_links="
    r"(?P<control_issue_dependency_links>\d+) "
    r"control_issue_dependency_wait_events="
    r"(?P<control_issue_dependency_wait_events>\d+) "
    r"control_issue_dependency_wait_cycles="
    r"(?P<control_issue_dependency_wait_cycles>\d+) "
    r"control_issue_dependency_max_wait_cycles="
    r"(?P<control_issue_dependency_max_wait_cycles>\d+) )?)?"
    r"(?:control_kind_requests=(?P<control_kind_requests>[0-9,]+) "
    r"control_kind_bytes=(?P<control_kind_bytes>[0-9,]+) "
    r"control_kind_chunks=(?P<control_kind_chunks>[0-9,]+) "
    r"control_kind_native_chunks=(?P<control_kind_native_chunks>[0-9,]+) "
    r"control_kind_native_rejections="
    r"(?P<control_kind_native_rejections>[0-9,]+) "
    r"(?:control_kind_scan_visits="
    r"(?P<control_kind_scan_visits>[0-9,]+) "
    r"control_kind_issue_wait_skips="
    r"(?P<control_kind_issue_wait_skips>[0-9,]+) "
    r"control_kind_retained_ready="
    r"(?P<control_kind_retained_ready>[0-9,]+) )?)?)?"
    r"(?:logical_access_requests=(?P<logical_access_requests>\d+) "
    r"logical_access_ops=(?P<logical_access_ops>\d+) "
    r"logical_access_bytes=(?P<logical_access_bytes>\d+) "
    r"logical_access_service_cycles=(?P<logical_access_service_cycles>\d+) "
    r"logical_access_queue_delay=(?P<logical_access_queue_delay>\d+) "
    r"logical_access_max_queue_delay=(?P<logical_access_max_queue_delay>\d+) )?"
    r"dram_cache_requests=(?P<dram_cache_requests>\d+) "
    r"dram_cache_hit_requests=(?P<dram_cache_hit_requests>\d+) "
    r"dram_cache_fill_requests=(?P<dram_cache_fill_requests>\d+) "
    r"dram_cache_writeback_requests=(?P<dram_cache_writeback_requests>\d+) "
    r"dram_cache_read_bytes=(?P<dram_cache_read_bytes>\d+) "
    r"dram_cache_write_bytes=(?P<dram_cache_write_bytes>\d+) "
    r"dram_cache_service_cycles=(?P<dram_cache_service_cycles>\d+) "
    r"dram_cache_queue_delay=(?P<dram_cache_queue_delay>\d+) "
    r"dram_cache_max_queue_delay=(?P<dram_cache_max_queue_delay>\d+) "
    r"dram_cache_full=(?P<dram_cache_full>\d+) "
    r"dram_cache_pending=(?P<dram_cache_pending>\d+) "
    r"dram_cache_max_pending=(?P<dram_cache_max_pending>\d+) "
    r"(?:dram_cache_native_reads=(?P<dram_cache_native_reads>\d+) "
    r"dram_cache_native_writes=(?P<dram_cache_native_writes>\d+) "
    r"dram_cache_native_completions=(?P<dram_cache_native_completions>\d+) "
    r"dram_cache_native_rejections=(?P<dram_cache_native_rejections>\d+) "
    r"(?:dram_cache_fill_native_writes=(?P<dram_cache_fill_native_writes>\d+) "
    r"dram_cache_hit_native_reads=(?P<dram_cache_hit_native_reads>\d+) "
    r"dram_cache_hit_native_writes=(?P<dram_cache_hit_native_writes>\d+) "
    r"dram_cache_writeback_native_reads=(?P<dram_cache_writeback_native_reads>\d+) )?)?"
    r".*?backend_full=(?P<backend_full>\d+) "
    r"stall_cycles=(?P<stall_cycles>\d+) "
    r"max_stall_cycles=(?P<max_stall_cycles>\d+)"
)
LAUNCH_RE = re.compile(r"GPGPU-Sim PTX: cudaLaunch")
TRACE_KERNEL_RE = re.compile(r"^Processing kernel ", re.MULTILINE)
STAT_RE = re.compile(r"^([A-Za-z0-9_]+)\s*=\s*([0-9.]+)")
HOST_TIMING_STAGES = (
    "clock",
    "core_icnt",
    "mem_to_icnt",
    "dram",
    "l2",
    "icnt_transfer",
    "core_pipeline",
    "power_model",
    "core_bookkeeping",
    "runtime_stats",
    "total",
)


def parse_csv_ints(text: str) -> list[int]:
    values: list[int] = []
    for item in text.split(","):
        item = item.strip()
        if not item:
            continue
        values.append(int(item, 0))
    return values


def shell_join(items: tuple[str, ...] | list[str]) -> str:
    return " ".join(quote(str(item)) for item in items)


def expand_manifest_arg(arg: str) -> list[str]:
    if arg == "@parboil_tpacf_small_inputs":
        input_dir = PARBOIL_DATA / "tpacf" / "small" / "input"
        inputs = [input_dir / "Datapnts.1"] + [input_dir / f"Randompnts.{idx}" for idx in range(1, 101)]
        return [",".join(str(path) for path in inputs)]
    return [arg]


def resolve_workspace_path(path_arg: Path) -> Path:
    if path_arg.is_absolute():
        return path_arg.resolve(strict=False)
    if path_arg.parts and path_arg.parts[0] == "gpu_benchmark":
        return GPU_BENCHMARK_ROOT.joinpath(*path_arg.parts[1:]).resolve(strict=False)
    return (WORKSPACE_ROOT / path_arg).resolve(strict=False)


def resolve_input_path(path_arg: Path) -> Path:
    if path_arg.is_absolute():
        return path_arg.resolve(strict=False)
    candidates = [
        (Path.cwd() / path_arg).resolve(strict=False),
        (INTEGRATION_ROOT / path_arg).resolve(strict=False),
        (WORKSPACE_ROOT / path_arg).resolve(strict=False),
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate
    return candidates[0]


def resolve_manifest_executable(command0: Path, workdir: str) -> Path:
    if command0.is_absolute():
        return command0
    if command0.parts and command0.parts[0] == "gpu_benchmark":
        return resolve_workspace_path(command0)
    if command0.parent != Path("."):
        base = Path(workdir)
        if workdir != "." and not base.is_absolute():
            command0 = base / command0
        return resolve_workspace_path(command0)
    return GPU_APP_BIN / command0


def absolutize_repo_path_arg(arg: str) -> str:
    parts = arg.split(",")
    resolved_parts: list[str] = []
    for part in parts:
        path_arg = Path(part)
        if not path_arg.is_absolute() and path_arg.parts and path_arg.parts[0] == "gpu_benchmark":
            resolved_parts.append(str(resolve_workspace_path(path_arg)))
        else:
            resolved_parts.append(part)
    return ",".join(resolved_parts)


def benchmark_command(bench: Benchmark) -> list[str]:
    command0 = Path(bench.command[0])
    exe = resolve_manifest_executable(command0, bench.workdir)

    args: list[str] = []
    for arg in bench.command[1:]:
        for expanded_arg in expand_manifest_arg(arg):
            args.append(absolutize_repo_path_arg(expanded_arg))
    return [str(exe), *args]


def gpgpusim_option_key(line: str) -> str | None:
    stripped = line.strip()
    if not stripped or not stripped.startswith("-"):
        return None
    return stripped.split(maxsplit=1)[0]


def collapse_gpgpusim_config(lines: list[str]) -> list[str]:
    last_option_line: dict[str, int] = {}
    for index, line in enumerate(lines):
        key = gpgpusim_option_key(line)
        if key:
            last_option_line[key] = index

    return [
        line
        for index, line in enumerate(lines)
        if not (
            (key := gpgpusim_option_key(line))
            and last_option_line[key] != index
        )
    ]


def write_config(
    run_dir: Path,
    source_config: Path,
    max_cycle: int,
    completion_driven_gids_drain: str,
    gids_completion_drain_max_extra_cycle: int,
    l2_cache_config: str,
    config_overrides: tuple[str, ...],
    override_files: tuple[Path, ...],
    gpgpusim_host_timing: str,
) -> None:
    generated_lines = [
        "# Generated by run_fixed_backend_matrix.py\n",
        "# Duplicate GPGPU-Sim options are collapsed after applying all overrides.\n",
        f"# base_config: {source_config}\n",
        "\n",
    ]
    source_text = source_config.read_text(encoding="utf-8")
    source_lines = source_text.splitlines(keepends=True)
    # Tested configs keep the BookSim topology next to gpgpusim.config.  Runs
    # execute in isolated output directories, so make that relative path
    # explicit instead of depending on the caller's current directory.
    for index, line in enumerate(source_lines):
        stripped = line.strip()
        if stripped.startswith("-inter_config_file "):
            value = stripped.split(maxsplit=1)[1]
            path = Path(value)
            if not path.is_absolute():
                suffix = "\n" if line.endswith("\n") else ""
                source_lines[index] = (
                    f"-inter_config_file {(source_config.parent / path).resolve()}"
                    f"{suffix}"
                )
    generated_lines.extend(source_lines)
    if source_text and not source_text.endswith("\n"):
        generated_lines.append("\n")

    generated_lines.append("\n# AccelSim native HBM effective overrides\n")
    if l2_cache_config:
        generated_lines.append(f"-gpgpu_cache:dl2 {l2_cache_config}\n")
    if config_overrides:
        generated_lines.append("# inline/variant overrides\n")
        generated_lines.extend(f"{override}\n" for override in config_overrides)
    for override_file in override_files:
        generated_lines.append(f"# override_file: {override_file}\n")
        text = override_file.read_text(encoding="utf-8")
        generated_lines.extend(text.splitlines(keepends=True))
        if text and not text.endswith("\n"):
            generated_lines.append("\n")
    generated_lines.extend(
        (
            f"-gpgpu_max_cycle {max_cycle}\n",
            f"-gpgpu_gids_completion_driven_drain {1 if completion_driven_gids_drain == 'on' else 0}\n",
            f"-gpgpu_gids_completion_drain_max_extra_cycle {gids_completion_drain_max_extra_cycle}\n",
            "-gpgpu_kernel_launch_latency 0\n",
            "-gpgpu_runtime_stat 1000000000\n",
            f"-gpgpu_host_timing {1 if gpgpusim_host_timing == 'on' else 0}\n",
            "-liveness_message_freq 1000000\n",
        )
    )

    effective_lines = collapse_gpgpusim_config(generated_lines)
    (run_dir / "gpgpusim.config").write_text("".join(effective_lines), encoding="utf-8")


def resolve_summary_check_expected_partitions(value: str) -> int | None:
    normalized = value.strip().lower()
    if normalized in {"", "none", "off"}:
        return None
    if normalized == "auto":
        return None
    try:
        parsed = int(value, 0)
    except ValueError as exc:
        raise ValueError("--summary-check-expected-partitions must be auto, none, or an integer") from exc
    if parsed <= 0:
        raise ValueError("--summary-check-expected-partitions must be positive")
    return parsed


def cli_numeric_nonzero(value: object) -> bool:
    text = str(value).strip()
    if not text:
        return False
    try:
        return int(text, 0) != 0
    except ValueError:
        return float(text) != 0.0


def run_summary_check(
    summary: Path,
    out_dir: Path,
    mode: str,
    fail_on: str,
    expected_partitions: int | None,
) -> int:
    checker = Path(__file__).resolve().with_name("check_summary.py")
    text_report = out_dir / "summary_check.txt"
    json_report = out_dir / "summary_check.json"
    cmd = [
        sys.executable,
        str(checker),
        str(summary),
        "--mode",
        mode,
        "--fail-on",
        fail_on,
        "--json-out",
        str(json_report),
    ]
    if expected_partitions is not None:
        cmd.extend(["--expected-partitions", str(expected_partitions)])

    proc = subprocess.run(cmd, text=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=False)
    report_text = proc.stdout
    if proc.stderr:
        if report_text and not report_text.endswith("\n"):
            report_text += "\n"
        report_text += "\n[stderr]\n" + proc.stderr
    text_report.write_text(report_text, encoding="utf-8")
    print(f"summary_check={text_report}", flush=True)
    print(f"summary_check_json={json_report}", flush=True)
    print(f"summary_check_exit={proc.returncode}", flush=True)
    if report_text:
        print(report_text.rstrip(), flush=True)
    return proc.returncode


def prepare_benchmark_inputs(bench: Benchmark, run_dir: Path) -> None:
    if bench.name == "ispass_bfs":
        (run_dir / "SampleGraph.txt").write_text(
            "\n".join(
                [
                    "4",
                    "0 2",
                    "2 1",
                    "3 1",
                    "4 0",
                    "0",
                    "4",
                    "1 1",
                    "2 1",
                    "3 1",
                    "3 1",
                    "",
                ]
            ),
            encoding="ascii",
        )
    elif bench.name == "ispass_nn":
        data_dir = run_dir / "data"
        data_dir.mkdir(exist_ok=True)
        for filename, count in (
            ("lw1.wei", 156),
            ("lw2.wei", 7800),
            ("lw3.wei", 125100),
            ("lw4.wei", 1010),
        ):
            (data_dir / filename).write_bytes(struct.pack("<f", 0.01) * count)

        num_images = 28
        if len(bench.command) > 1:
            try:
                num_images = max(num_images, int(bench.command[1]))
            except ValueError:
                pass
        with (data_dir / "t10k-images-idx3-ubyte").open("wb") as f:
            f.write((2051).to_bytes(4, "big"))
            f.write(num_images.to_bytes(4, "big"))
            f.write((28).to_bytes(4, "big"))
            f.write((28).to_bytes(4, "big"))
            f.write(bytes([0x40]) * 28 * 28 * num_images)
    elif bench.name == "rodinia_myocyte":
        data_dir = run_dir.parent.parent / "data" / "myocyte"
        data_dir.mkdir(parents=True, exist_ok=True)
        (data_dir / "y.txt").write_text("\n".join(["1.0"] * 91) + "\n", encoding="ascii")
        (data_dir / "params.txt").write_text("\n".join(["1.0"] * 18) + "\n", encoding="ascii")
    elif bench.name == "rodinia_nn":
        src = GPU_BENCHMARK_ROOT / "common" / "gpu-app-collection-harness" / "src" / "cuda" / "rodinia" / "3.1"
        data_src = src / "data" / "nn"
        data_dir = run_dir / "data"
        data_dir.mkdir(exist_ok=True)
        for item in data_src.glob("cane4_*.db"):
            link = data_dir / item.name
            if link.exists() or link.is_symlink():
                link.unlink()
            link.symlink_to(item)
        (run_dir / "filelist_4").write_text(
            "\n".join(f"data/cane4_{idx}.db" for idx in range(4)) + "\n",
            encoding="ascii",
        )


def classify_status(exit_code: int, timed_out: bool, stdout: str, stderr: str, require_backend: bool) -> str:
    enabled = bool(ENABLED_RE.search(stdout))
    launched = bool(LAUNCH_RE.search(stdout) or TRACE_KERNEL_RE.search(stdout))
    max_cycle = "break due to reaching the maximum cycles" in stdout
    dumped = "dumped core" in stderr.lower()
    crash_code = exit_code in (134, 139, -6, -11)
    ready = launched and (enabled or not require_backend)

    if timed_out:
        if ready:
            return "TIMEBOX_OK"
        return "TIMEOUT"
    if dumped or crash_code:
        return "CRASH"
    if ready and max_cycle:
        return "MAX_CYCLE_OK"
    if exit_code == 0 and ready:
        return "OK"
    if exit_code == 0 and enabled and require_backend:
        return "BACKEND_STARTED_NO_KERNEL"
    if exit_code == 0 and not require_backend:
        return "OK"
    if enabled:
        return "BACKEND_STARTED_ERROR"
    return "NO_BACKEND"


def detect_wall_timeout(returncode: int, timeout_s: int, timeout_signal: str) -> bool:
    if timeout_s <= 0:
        return False
    signal_numbers = {
        "INT": 2,
        "TERM": 15,
    }
    timed_out_codes = {124, 137, -9}
    signal_number = signal_numbers.get(timeout_signal)
    if signal_number is not None:
        timed_out_codes.add(128 + signal_number)
        timed_out_codes.add(-signal_number)
    return returncode in timed_out_codes


def resolve_timeout_signal(setting: str, backend: str) -> str:
    normalized = setting.strip().upper()
    if normalized == "AUTO":
        return "INT" if backend == "gids" else "TERM"
    return normalized


def extract_last_numeric(stdout: str, key: str) -> str:
    value = ""
    pattern = re.compile(rf"^\s*{re.escape(key)}\s*=\s*(\S+)")
    for line in stdout.splitlines():
        match = pattern.match(line)
        if match:
            value = match.group(1)
    return value


def numeric_stat_present(value: str | int | float | None) -> bool:
    if value is None or value == "":
        return False
    try:
        float(value)
    except (TypeError, ValueError):
        return False
    return True


def extract_clock_domains(config_path: Path) -> tuple[str, str, str, str]:
    domains = ""
    for line in config_path.read_text(encoding="utf-8", errors="replace").splitlines():
        stripped = line.strip()
        if stripped.startswith("-gpgpu_clock_domains "):
            domains = stripped.split(None, 1)[1].split("#", 1)[0].strip()
    parts = domains.split(":")
    if len(parts) != 4:
        return ("", "", "", "")
    return tuple(parts)  # type: ignore[return-value]


def extract_dram_latency(config_path: Path) -> str:
    latency = ""
    for line in config_path.read_text(encoding="utf-8", errors="replace").splitlines():
        stripped = line.strip()
        if stripped.startswith("-dram_latency "):
            latency = stripped.split(None, 1)[1].split("#", 1)[0].strip().split()[0]
    return latency


def extract_host_timing_stats(stdout: str) -> dict[str, str]:
    stats = {
        "gpgpusim_host_timing_enabled": extract_last_numeric(
            stdout, "gpgpusim_host_timing_enabled"
        )
    }
    for stage in HOST_TIMING_STAGES:
        for suffix in ("us", "calls", "pct"):
            key = f"gpgpusim_host_timing_{stage}_{suffix}"
            stats[key] = extract_last_numeric(stdout, key)
    return stats


def compute_ratio(numer: str, denom: str) -> str:
    try:
        n = float(numer)
        d = float(denom)
    except ValueError:
        return ""
    if d == 0:
        return ""
    return f"{n / d:.6f}"


def value_float(row: dict[str, str | int | float], key: str) -> float | None:
    value = row.get(key, "")
    if value == "":
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def value_int(row: dict[str, str | int | float], key: str) -> int | None:
    value = value_float(row, key)
    if value is None:
        return None
    return int(value)


def ratio_float(numer: float | int | None, denom: float | int | None) -> str:
    if numer is None or denom is None or float(denom) == 0.0:
        return ""
    return format_float(float(numer) / float(denom))


def resolve_gids_queue_resource_depth(setting: str, default_depth: int | str) -> int | str:
    normalized = setting.strip().lower()
    if normalized in {"auto", "queue", "queue_limit", "queue-limit"}:
        return default_depth
    if normalized in {"unbounded", "none", "off"}:
        return 0
    try:
        return int(setting, 0)
    except ValueError:
        return setting


def per_kinst(count: float | int | None, insn: float | int | None) -> str:
    if count is None or insn is None or float(insn) == 0.0:
        return ""
    return format_float(float(count) * 1000.0 / float(insn))


def parse_int_list_text(text: object) -> list[int]:
    if not isinstance(text, str) or not text:
        return []
    values: list[int] = []
    for item in text.split(","):
        item = item.strip()
        if not item:
            continue
        try:
            values.append(int(item, 0))
        except ValueError:
            return []
    return values


def derive_analysis_stats(row: dict[str, str | int | float]) -> dict[str, str | int]:
    stats: dict[str, str | int] = {}

    core_mhz = value_float(row, "accelsim_core_freq_mhz")
    sim_cycles = value_float(row, "tot_sim_cycles") or value_float(
        row, "sim_cycles"
    )
    sim_insn = value_float(row, "tot_sim_insn") or value_float(row, "sim_insn")
    l2_misses = value_float(row, "l2_misses")
    mem_read_global = value_float(row, "mem_read_global")
    mem_write_global = value_float(row, "mem_write_global")
    load_insn = value_float(row, "load_insn")
    store_insn = value_float(row, "store_insn")
    scheduler_samples = value_float(row, "scheduler_samples")
    scheduler_active_warp_sum = value_float(row, "scheduler_active_warp_sum")
    scheduler_eligible_warp_sum = value_float(
        row, "scheduler_eligible_warp_sum"
    )
    scheduler_no_active_samples = value_float(
        row, "scheduler_no_active_samples"
    )
    scheduler_no_eligible_active_samples = value_float(
        row, "scheduler_no_eligible_active_samples"
    )
    scheduler_issue_active_samples = value_float(
        row, "scheduler_issue_active_samples"
    )

    accepted_reads = value_float(row, "backend_total_accepted_reads")
    accepted_writes = value_float(row, "backend_total_accepted_writes")
    completed_reads = value_float(row, "backend_total_completed_reads")
    completed_writes = value_float(row, "backend_total_completed_writes")
    if completed_writes is None:
        completed_writes = value_float(row, "backend_global_completed_writes")
    global_accepted_writes = value_float(row, "backend_global_accepted_writes")
    global_completed_writes = value_float(row, "backend_global_completed_writes")
    global_callback_untracked_writes = value_float(
        row, "backend_global_callback_untracked_writes"
    )
    backend_total = (accepted_reads or 0.0) + (accepted_writes or 0.0)
    memory_request_total = backend_total

    accepted_total = backend_total
    rejected = value_float(row, "backend_total_rejected")
    rejected_inflight = value_float(row, "backend_total_rejected_inflight")
    rejected_native = value_float(row, "backend_total_rejected_native")
    full_stalls = value_float(row, "backend_total_full_stalls")

    stats.update(
        {
            "analysis_mem_requests_per_kinst": per_kinst(
                memory_request_total, sim_insn
            ),
            "analysis_l2_misses_per_kinst": per_kinst(l2_misses, sim_insn),
            "analysis_global_mem_per_kinst": per_kinst(
                (mem_read_global or 0.0) + (mem_write_global or 0.0), sim_insn
            ),
            "analysis_load_store_insn_per_kinst": per_kinst(
                (load_insn or 0.0) + (store_insn or 0.0), sim_insn
            ),
            "analysis_avg_active_warps_per_scheduler": ratio_float(
                scheduler_active_warp_sum, scheduler_samples
            ),
            "analysis_avg_eligible_warps_per_scheduler": ratio_float(
                scheduler_eligible_warp_sum, scheduler_samples
            ),
            "analysis_scheduler_no_active_rate": ratio_float(
                scheduler_no_active_samples, scheduler_samples
            ),
            "analysis_scheduler_no_eligible_active_rate": ratio_float(
                scheduler_no_eligible_active_samples, scheduler_samples
            ),
            "analysis_scheduler_issue_active_rate": ratio_float(
                scheduler_issue_active_samples, scheduler_samples
            ),
            "analysis_backend_reject_per_accept": ratio_float(rejected, accepted_total),
            "analysis_backend_inflight_reject_per_accept": ratio_float(
                rejected_inflight, accepted_total
            ),
            "analysis_backend_native_reject_per_accept": ratio_float(
                rejected_native, accepted_total
            ),
            "analysis_backend_full_stall_per_accept": ratio_float(
                full_stalls, accepted_total
            ),
            "analysis_backend_read_completion_gap": format_numeric(
                (accepted_reads - completed_reads)
                if accepted_reads is not None and completed_reads is not None
                else None
            ),
            "analysis_backend_write_completion_gap": format_numeric(
                (accepted_writes - completed_writes)
                if accepted_writes is not None and completed_writes is not None
                else None
            ),
            "analysis_backend_global_write_completion_gap": format_numeric(
                (global_accepted_writes - global_completed_writes)
                if global_accepted_writes is not None
                and global_completed_writes is not None
                else None
            ),
            "analysis_backend_global_write_completion_ratio": ratio_float(
                global_completed_writes, global_accepted_writes
            ),
            "analysis_backend_global_callback_untracked_write_fraction": ratio_float(
                global_callback_untracked_writes, global_accepted_writes
            ),
        }
    )

    backend_reads_by_partition = parse_int_list_text(row.get("backend_accepted_reads_by_partition"))
    stats["analysis_backend_accepted_read_partition_cv"] = compute_cv(
        backend_reads_by_partition
    )

    gids_accesses = value_float(row, "gids_total_accesses")
    gids_backend_full = value_float(row, "gids_total_backend_full")
    gids_config_sq_depth = value_float(row, "gids_config_sq_depth")
    gids_config_cq_depth = value_float(row, "gids_config_cq_depth")
    gids_config_cid_count = value_float(row, "gids_config_cid_count")
    gids_max_sq_occupancy = value_float(row, "gids_max_sq_occupancy")
    gids_max_cq_occupancy = value_float(row, "gids_max_cq_occupancy")
    gids_max_cid_occupancy = value_float(row, "gids_max_cid_occupancy")
    gids_max_sq_global_occupancy = value_float(
        row, "gids_max_sq_global_occupancy"
    )
    gids_max_cq_global_occupancy = value_float(
        row, "gids_max_cq_global_occupancy"
    )
    gids_max_cid_global_occupancy = value_float(
        row, "gids_max_cid_global_occupancy"
    )
    gids_depth_check_sq_occupancy = (
        gids_max_sq_global_occupancy or gids_max_sq_occupancy
    )
    gids_depth_check_cq_occupancy = (
        gids_max_cq_global_occupancy or gids_max_cq_occupancy
    )
    gids_depth_check_cid_occupancy = (
        gids_max_cid_global_occupancy or gids_max_cid_occupancy
    )
    gids_bam_queue_admission_checks = value_float(
        row, "gids_total_bam_queue_admission_checks"
    )
    gids_bam_sq_admission_blocks = value_float(
        row, "gids_total_bam_sq_admission_blocks"
    )
    gids_bam_cq_admission_blocks = value_float(
        row, "gids_total_bam_cq_admission_blocks"
    )
    gids_bam_cid_admission_blocks = value_float(
        row, "gids_total_bam_cid_admission_blocks"
    )
    gids_bam_queue_admission_wait_events = value_float(
        row, "gids_total_bam_queue_admission_wait_events"
    )
    gids_bam_queue_admission_wait_cycles = value_float(
        row, "gids_total_bam_queue_admission_wait_cycles"
    )
    gids_bam_admission_blocks = (
        (gids_bam_sq_admission_blocks or 0.0)
        + (gids_bam_cq_admission_blocks or 0.0)
        + (gids_bam_cid_admission_blocks or 0.0)
    )
    gids_storage_reads = value_float(row, "gids_total_storage_read_requests")
    gids_storage_writebacks = value_float(
        row, "gids_total_storage_writeback_requests"
    )
    gids_storage_read_completions = value_float(
        row, "gids_total_storage_read_completions"
    )
    gids_storage_writeback_completions = value_float(
        row, "gids_total_storage_writeback_completions"
    )
    gids_first_storage_completion_cycle = value_float(
        row, "gids_first_storage_completion_cycle"
    )
    gids_last_storage_completion_cycle = value_float(
        row, "gids_last_storage_completion_cycle"
    )
    gids_direct_io_reads = value_float(row, "gids_total_direct_io_read_requests")
    gids_direct_io_writes = value_float(row, "gids_total_direct_io_write_requests")
    gids_direct_io_completions = value_float(
        row, "gids_total_direct_io_completions"
    )
    gids_first_direct_io_completion_cycle = value_float(
        row, "gids_first_direct_io_completion_cycle"
    )
    gids_last_direct_io_completion_cycle = value_float(
        row, "gids_last_direct_io_completion_cycle"
    )
    gids_direct_io_logical_producers_started = value_float(
        row, "gids_total_direct_io_logical_producers_started"
    )
    gids_direct_io_resident_producers_completed = value_float(
        row, "gids_total_direct_io_resident_producers_completed"
    )
    gids_direct_io_resident_completion_cycles = value_float(
        row, "gids_total_direct_io_resident_completion_cycles"
    )
    gids_direct_io_poll_groups_created = value_float(
        row, "gids_total_direct_io_poll_groups_created"
    )
    gids_direct_io_poll_groups_completed = value_float(
        row, "gids_total_direct_io_poll_groups_completed"
    )
    gids_direct_io_poll_group_commands = value_float(
        row, "gids_total_direct_io_poll_group_commands"
    )
    gids_direct_io_poll_group_barrier_cycles = value_float(
        row, "gids_total_direct_io_poll_group_barrier_cycles"
    )
    gids_direct_io_poll_group_release_wait_events = value_float(
        row, "gids_total_direct_io_poll_group_release_wait_events"
    )
    gids_direct_io_poll_group_release_wait_cycles = value_float(
        row, "gids_total_direct_io_poll_group_release_wait_cycles"
    )
    gids_direct_io_poll_tokens_created = value_float(
        row, "gids_total_direct_io_poll_tokens_created"
    )
    gids_direct_io_poll_tokens_completed = value_float(
        row, "gids_total_direct_io_poll_tokens_completed"
    )
    gids_direct_io_poll_token_group_barrier_wait_cycles = value_float(
        row, "gids_total_direct_io_poll_token_group_barrier_wait_cycles"
    )
    gids_direct_io_poll_token_group_cursor_wait_cycles = value_float(
        row, "gids_total_direct_io_poll_token_group_cursor_wait_cycles"
    )
    gids_direct_io_poll_token_cq_poll_cycles = value_float(
        row, "gids_total_direct_io_poll_token_cq_poll_cycles"
    )
    gids_direct_io_poll_token_cq_dequeue_cycles = value_float(
        row, "gids_total_direct_io_poll_token_cq_dequeue_cycles"
    )
    gids_direct_io_poll_token_cid_release_cycles = value_float(
        row, "gids_total_direct_io_poll_token_cid_release_cycles"
    )
    gids_direct_io_poll_token_release_wait_events = value_float(
        row, "gids_total_direct_io_poll_token_release_wait_events"
    )
    gids_direct_io_poll_token_release_wait_cycles = value_float(
        row, "gids_total_direct_io_poll_token_release_wait_cycles"
    )
    gids_direct_io_poll_tokens_pending = value_float(
        row, "gids_total_direct_io_poll_tokens_pending"
    )
    gids_direct_io_cq_poll_wait_pending = value_float(
        row, "gids_total_direct_io_cq_poll_wait_pending"
    )
    gids_direct_io_cq_release_pending = value_float(
        row, "gids_total_direct_io_cq_release_pending"
    )
    gids_direct_io_poll_groups_open = value_float(
        row, "gids_total_direct_io_poll_groups_open"
    )
    gids_transactions_created = value_float(row, "gids_total_transactions_created")
    gids_transactions_completed = value_float(
        row, "gids_total_transactions_completed"
    )
    gids_transactions_legacy_l2_bridge = value_float(
        row, "gids_total_transactions_legacy_l2_bridge"
    )
    gids_cache_slot_replay_requests = value_float(
        row, "gids_total_cache_slot_replay_requests"
    )
    gids_cache_slot_replay_completions = value_float(
        row, "gids_total_cache_slot_replay_completions"
    )
    gids_cache_slot_replay_bytes = value_float(
        row, "gids_total_cache_slot_replay_bytes"
    )
    gids_cache_slot_replay_return_chunks = value_float(
        row, "gids_total_cache_slot_replay_return_chunks"
    )
    gids_cache_slot_replay_return_bytes = value_float(
        row, "gids_total_cache_slot_replay_return_bytes"
    )
    gids_cross_page_requests = value_float(row, "gids_total_cross_page_requests")
    gids_shader_replay_ldst_wait_cycles = value_float(
        row, "gids_total_shader_replay_ldst_wait_cycles"
    )
    gids_shader_replay_ldst_instructions = value_float(
        row, "gids_total_shader_replay_ldst_instructions"
    )
    gids_shader_completion_tokens = value_float(
        row, "gids_total_shader_completion_tokens"
    )
    if gids_shader_completion_tokens is None:
        gids_shader_completion_tokens = value_float(
            row, "gids_total_original_mem_fetch_completions"
        )
    gids_normal_l2_mshr_held_cycles = value_float(
        row, "gids_total_normal_l2_mshr_held_cycles_by_gids"
    )
    gids_direct_io_requests = (gids_direct_io_reads or 0.0) + (
        gids_direct_io_writes or 0.0
    )
    gids_storage_requests = (gids_storage_reads or 0.0) + (
        gids_storage_writebacks or 0.0
    )
    gids_storage_completions = (gids_storage_read_completions or 0.0) + (
        gids_storage_writeback_completions or 0.0
    )
    gids_storage_unit_ops = value_float(row, "gids_total_storage_unit_ops")
    gids_swarmio_unit_ops = value_float(row, "gids_total_swarmio_unit_ops")
    gids_swarmio_dispatch_fetches = value_float(
        row, "gids_total_swarmio_dispatch_fetches"
    )
    gids_swarmio_dispatch_sqe_fetched = value_float(
        row, "gids_total_swarmio_dispatch_sqe_fetched"
    )
    gids_swarmio_worker_dma_requests = value_float(
        row, "gids_total_swarmio_worker_dma_requests"
    )
    gids_swarmio_worker_dma_batches = value_float(
        row, "gids_total_swarmio_worker_dma_batches"
    )
    gids_swarmio_commit_enqueues = value_float(
        row, "gids_total_swarmio_commit_enqueues"
    )
    gids_swarmio_commit_completions = value_float(
        row, "gids_total_swarmio_commit_completions"
    )
    gids_stall_cycles = value_float(row, "gids_total_stall_cycles")
    # These storage-stall classes are causal and may overlap.  For example, a
    # dependency can remain live while the request also waits in SQ/device/CQ.
    # Keep them separate instead of presenting their sum as an exclusive GPU
    # cycle breakdown.
    gids_storage_dependency_stall_cycles = value_float(
        row, "gids_global_dependency_request_cycles"
    )
    gids_storage_queue_wait_cycles = (
        (gids_bam_queue_admission_wait_cycles or 0.0)
        + (value_float(row, "gids_total_storage_queue_delay_cycles") or 0.0)
    )
    gids_storage_queue_full_events = (
        (value_float(row, "gids_total_queue_full") or 0.0)
        + gids_bam_admission_blocks
    )
    gids_storage_mshr_full_events = gids_backend_full
    gids_storage_cache_wait_cycles = (
        (value_float(row, "gids_total_dram_cache_service_cycles") or 0.0)
        + (value_float(row, "gids_total_dram_cache_queue_delay_cycles") or 0.0)
    )
    gids_storage_completion_wait_cycles = (
        (value_float(row, "gids_total_cq_poll_wait_cycles") or 0.0)
        + (value_float(row, "gids_total_cq_release_dependency_wait_cycles") or 0.0)
        + (value_float(row, "gids_total_shader_replay_token_wait_cycles") or 0.0)
    )
    gids_storage_request_generation_stall_cycles = (
        (value_float(row, "gids_total_micro_op_scoreboard_wait_cycles") or 0.0)
        + (value_float(row, "gids_total_micro_op_sm_issue_wait_cycles") or 0.0)
        + (value_float(
            row, "gids_total_direct_io_producer_control_dep_wait_cycles"
        ) or 0.0)
    )
    gids_storage_metadata_stall_cycles = (
        (value_float(row, "gids_total_metadata_service_cycles") or 0.0)
        + (value_float(row, "gids_total_metadata_queue_delay_cycles") or 0.0)
    )
    gids_storage_active_polling_cycles = (
        (value_float(row, "gids_total_polling_warp_cycles") or 0.0)
        + (value_float(row, "gids_total_cq_poll_cycles") or 0.0)
    )
    gids_hbm_fill_bytes = value_float(row, "gids_total_hbm_fill_bytes")
    gids_hbm_hit_bytes = (
        (value_float(row, "gids_total_hbm_hit_read_bytes") or 0.0)
        + (value_float(row, "gids_total_hbm_hit_write_bytes") or 0.0)
    )
    gids_dram_cache_bytes = (
        (value_float(row, "gids_total_dram_cache_read_bytes") or 0.0)
        + (value_float(row, "gids_total_dram_cache_write_bytes") or 0.0)
    )
    gids_dram_cache_queue_delay = value_float(
        row, "gids_total_dram_cache_queue_delay_cycles"
    )
    gids_dram_cache_service = value_float(
        row, "gids_total_dram_cache_service_cycles"
    )
    gids_dram_cache_native_reads = value_float(
        row, "gids_total_dram_cache_native_read_requests"
    )
    gids_dram_cache_native_writes = value_float(
        row, "gids_total_dram_cache_native_write_requests"
    )
    gids_dram_cache_native_completions = value_float(
        row, "gids_total_dram_cache_native_completions"
    )
    gids_dram_cache_native_rejections = value_float(
        row, "gids_total_dram_cache_native_rejections"
    )
    gids_dram_cache_fill_native_writes = value_float(
        row, "gids_total_dram_cache_fill_native_write_requests"
    )
    gids_dram_cache_writeback_native_reads = value_float(
        row, "gids_total_dram_cache_writeback_native_read_requests"
    )
    gids_dram_cache_native_chunks = (
        (gids_dram_cache_native_reads or 0.0)
        + (gids_dram_cache_native_writes or 0.0)
    )
    gids_dram_cache_requests = value_float(row, "gids_total_dram_cache_requests")
    gids_dram_cache_fills = value_float(
        row, "gids_total_dram_cache_fill_requests"
    )
    gids_dram_cache_writebacks = value_float(
        row, "gids_total_dram_cache_writeback_requests"
    )
    gids_metadata_service = value_float(
        row, "gids_total_metadata_service_cycles"
    )
    gids_metadata_queue_delay = value_float(
        row, "gids_total_metadata_queue_delay_cycles"
    )
    gids_control_memory_service = value_float(
        row, "gids_total_control_memory_service_cycles"
    )
    gids_control_memory_queue_delay = value_float(
        row, "gids_total_control_memory_queue_delay_cycles"
    )
    gids_control_memory_bytes = value_float(
        row, "gids_total_control_memory_bytes"
    )
    gids_control_memory_requests = value_float(
        row, "gids_total_control_memory_requests"
    )
    gids_control_native_reads = value_float(
        row, "gids_total_control_native_read_requests"
    )
    gids_control_native_writes = value_float(
        row, "gids_total_control_native_write_requests"
    )
    gids_control_native_completions = value_float(
        row, "gids_total_control_native_completions"
    )
    gids_control_native_rejections = value_float(
        row, "gids_total_control_native_rejections"
    )
    gids_control_warp_ordered_events = value_float(
        row, "gids_total_control_warp_ordered_events"
    )
    gids_control_warp_issue_wait = value_float(
        row, "gids_total_control_warp_issue_wait_cycles"
    )
    gids_control_native_chunks = (
        (gids_control_native_reads or 0.0)
        + (gids_control_native_writes or 0.0)
    )
    gids_cq_scan_entries = value_float(row, "gids_total_cq_scan_entries")
    gids_cq_poll_hits = value_float(row, "gids_total_cq_poll_hits")
    gids_cid_allocations = value_float(row, "gids_total_cid_allocations")
    gids_cid_releases = value_float(row, "gids_total_cid_releases")
    gids_replacement_scans = value_float(row, "gids_total_replacement_scans")
    gids_replacement_second_chances = value_float(
        row, "gids_total_replacement_second_chances"
    )
    gids_bam_refcount_acquires = value_float(
        row, "gids_total_bam_refcount_acquires"
    )
    gids_bam_refcount_releases = value_float(
        row, "gids_total_bam_refcount_releases"
    )
    gids_bam_slot_lock_attempts = value_float(
        row, "gids_total_bam_slot_lock_attempts"
    )
    gids_bam_slot_lock_failures = value_float(
        row, "gids_total_bam_slot_lock_failures"
    )
    gids_bam_metadata_atomic_ops = value_float(
        row, "gids_total_bam_metadata_atomic_ops"
    )
    gids_bam_metadata_atomic_bytes = value_float(
        row, "gids_total_bam_metadata_atomic_bytes"
    )
    gids_bam_warp_groups = value_float(row, "gids_total_bam_warp_groups")
    gids_bam_warp_coalesced_lanes = value_float(
        row, "gids_total_bam_warp_coalesced_lanes"
    )
    gids_bam_warp_divergent_groups = value_float(
        row, "gids_total_bam_warp_divergent_groups"
    )
    gids_bam_cache_lock_retries = value_float(
        row, "gids_total_bam_cache_lock_retries"
    )
    gids_bam_queue_ticket_fetch_adds = value_float(
        row, "gids_total_bam_queue_ticket_fetch_adds"
    )
    gids_bam_queue_lock_acquires = value_float(
        row, "gids_total_bam_queue_lock_acquires"
    )
    gids_bam_queue_lock_retries = value_float(
        row, "gids_total_bam_queue_lock_retries"
    )
    gids_bam_queue_lock_backoff_cycles = value_float(
        row, "gids_total_bam_queue_lock_backoff_cycles"
    )
    gids_bam_cid_ticket_fetch_adds = value_float(
        row, "gids_total_bam_cid_ticket_fetch_adds"
    )
    gids_bam_cid_state_fetch_ors = value_float(
        row, "gids_total_bam_cid_state_fetch_ors"
    )
    gids_bam_cid_state_stores = value_float(
        row, "gids_total_bam_cid_state_stores"
    )
    gids_bam_cq_pos_lock_acquires = value_float(
        row, "gids_total_bam_cq_pos_lock_acquires"
    )
    gids_bam_cq_pos_lock_retries = value_float(
        row, "gids_total_bam_cq_pos_lock_retries"
    )
    gids_bam_cq_pos_lock_backoff_cycles = value_float(
        row, "gids_total_bam_cq_pos_lock_backoff_cycles"
    )
    gids_bam_cq_pos_lock_hold_cycles = value_float(
        row, "gids_total_bam_cq_pos_lock_hold_cycles"
    )
    gids_bam_prp1_reads = value_float(row, "gids_total_bam_prp1_reads")
    gids_bam_prp2_reads = value_float(row, "gids_total_bam_prp2_reads")
    gids_bam_cmd_headers = value_float(
        row, "gids_total_bam_nvm_cmd_headers"
    )
    gids_bam_cmd_data_ptrs = value_float(
        row, "gids_total_bam_nvm_cmd_data_ptrs"
    )
    gids_bam_cmd_rw_blks = value_float(
        row, "gids_total_bam_nvm_cmd_rw_blks"
    )
    gids_bam_second_reads = value_float(row, "gids_total_bam_second_reads")
    gids_bam_primary_commands = gids_storage_requests - (
        gids_bam_second_reads or 0.0
    )
    if gids_bam_primary_commands < 0:
        gids_bam_primary_commands = 0.0
    gids_bam_cache_primary_commands = gids_bam_primary_commands - gids_direct_io_requests
    if gids_bam_cache_primary_commands < 0:
        gids_bam_cache_primary_commands = 0.0
    gids_bam_pc_q_head_reads = value_float(
        row, "gids_total_bam_pc_q_head_reads"
    )
    gids_bam_pc_q_head_writes = value_float(
        row, "gids_total_bam_pc_q_head_writes"
    )
    gids_bam_pc_q_tail_fetch_adds = value_float(
        row, "gids_total_bam_pc_q_tail_fetch_adds"
    )
    gids_bam_pc_q_lock_acquires = value_float(
        row, "gids_total_bam_pc_q_lock_acquires"
    )
    gids_bam_extra_reads_updates = value_float(
        row, "gids_total_bam_extra_reads_updates"
    )
    gids_dirty_evictions = value_float(row, "gids_total_dirty_evictions")
    gids_evictions = value_float(row, "gids_total_evictions")
    gids_writeback_latency_cycles = value_float(
        row, "gids_total_writeback_latency_cycles"
    )
    gids_logical_access_service = value_float(
        row, "gids_total_logical_access_service_cycles"
    )
    gids_logical_access_queue_delay = value_float(
        row, "gids_total_logical_access_queue_delay_cycles"
    )
    gids_logical_access_ops = value_float(row, "gids_total_logical_access_ops")
    gids_path_active: str | int = ""
    if row.get("backend") == "gids":
        gids_path_active = 1 if gids_accesses and gids_accesses > 0.0 else 0
    gids_storage_completion_window_cycles = None
    if (
        gids_first_storage_completion_cycle is not None
        and gids_last_storage_completion_cycle is not None
        and gids_last_storage_completion_cycle > gids_first_storage_completion_cycle
    ):
        gids_storage_completion_window_cycles = (
            gids_last_storage_completion_cycle
            - gids_first_storage_completion_cycle
        )
    gids_direct_io_completion_window_cycles = None
    if (
        gids_first_direct_io_completion_cycle is not None
        and gids_last_direct_io_completion_cycle is not None
        and gids_last_direct_io_completion_cycle
        > gids_first_direct_io_completion_cycle
    ):
        gids_direct_io_completion_window_cycles = (
            gids_last_direct_io_completion_cycle
            - gids_first_direct_io_completion_cycle
        )
    gids_storage_completion_window_miops = (
        (gids_storage_completions - 1.0)
        / (gids_storage_completion_window_cycles / core_mhz)
        if gids_storage_completion_window_cycles
        and core_mhz
        and core_mhz > 0.0
        and gids_storage_completions > 1.0
        else None
    )
    gids_direct_io_completion_window_miops = (
        (gids_direct_io_completions - 1.0)
        / (gids_direct_io_completion_window_cycles / core_mhz)
        if gids_direct_io_completion_window_cycles
        and core_mhz
        and core_mhz > 0.0
        and gids_direct_io_completions
        and gids_direct_io_completions > 1.0
        else None
    )
    stats.update(
        {
            "analysis_gids_path_active": gids_path_active,
            "analysis_gids_accesses_per_l2_miss": ratio_float(
                gids_accesses, l2_misses
            ),
            "analysis_gids_storage_reads_per_l2_miss": ratio_float(
                gids_storage_reads, l2_misses
            ),
            "analysis_gids_storage_reads_per_access": ratio_float(
                gids_storage_reads, gids_accesses
            ),
            "analysis_gids_storage_writebacks_per_access": ratio_float(
                gids_storage_writebacks, gids_accesses
            ),
            "analysis_gids_storage_read_completion_gap": format_numeric(
                (gids_storage_reads - gids_storage_read_completions)
                if gids_storage_reads is not None
                and gids_storage_read_completions is not None
                else None
            ),
            "analysis_gids_storage_writeback_completion_gap": format_numeric(
                (gids_storage_writebacks - gids_storage_writeback_completions)
                if gids_storage_writebacks is not None
                and gids_storage_writeback_completions is not None
                else None
            ),
            "analysis_gids_storage_completion_ratio": ratio_float(
                gids_storage_completions, gids_storage_requests
            ),
            "analysis_gids_storage_completion_window_cycles": format_numeric(
                gids_storage_completion_window_cycles
            ),
            "analysis_gids_storage_completion_window_miops": format_float(
                gids_storage_completion_window_miops
            )
            if gids_storage_completion_window_miops is not None
            else "",
            "analysis_gids_writeback_latency_cycles_per_writeback": ratio_float(
                gids_writeback_latency_cycles, gids_storage_writebacks
            ),
            "analysis_gids_direct_io_requests_per_storage_request": ratio_float(
                gids_direct_io_requests, gids_storage_requests
            ),
            "analysis_gids_direct_io_completion_ratio": ratio_float(
                gids_direct_io_completions, gids_direct_io_requests
            ),
            "analysis_gids_direct_io_completion_window_cycles": format_numeric(
                gids_direct_io_completion_window_cycles
            ),
            "analysis_gids_direct_io_completion_window_miops": format_float(
                gids_direct_io_completion_window_miops
            )
            if gids_direct_io_completion_window_miops is not None
            else "",
            "analysis_gids_direct_io_resident_completion_ratio": ratio_float(
                gids_direct_io_resident_producers_completed,
                gids_direct_io_logical_producers_started,
            ),
            "analysis_gids_direct_io_resident_completion_cycles_per_resident": ratio_float(
                gids_direct_io_resident_completion_cycles,
                gids_direct_io_resident_producers_completed,
            ),
            "analysis_gids_direct_io_poll_group_completion_ratio": ratio_float(
                gids_direct_io_poll_groups_completed,
                gids_direct_io_poll_groups_created,
            ),
            "analysis_gids_direct_io_commands_per_poll_group": ratio_float(
                gids_direct_io_poll_group_commands,
                gids_direct_io_poll_groups_created,
            ),
            "analysis_gids_direct_io_poll_group_barrier_cycles_per_group": ratio_float(
                gids_direct_io_poll_group_barrier_cycles,
                gids_direct_io_poll_groups_created,
            ),
            "analysis_gids_direct_io_poll_group_release_wait_cycles_per_event": ratio_float(
                gids_direct_io_poll_group_release_wait_cycles,
                gids_direct_io_poll_group_release_wait_events,
            ),
            "analysis_gids_direct_io_poll_token_completion_ratio": ratio_float(
                gids_direct_io_poll_tokens_completed,
                gids_direct_io_poll_tokens_created,
            ),
            "analysis_gids_direct_io_poll_token_group_barrier_wait_cycles_per_token": ratio_float(
                gids_direct_io_poll_token_group_barrier_wait_cycles,
                gids_direct_io_poll_tokens_created,
            ),
            "analysis_gids_direct_io_poll_token_group_cursor_wait_cycles_per_token": ratio_float(
                gids_direct_io_poll_token_group_cursor_wait_cycles,
                gids_direct_io_poll_tokens_created,
            ),
            "analysis_gids_direct_io_poll_token_cq_poll_cycles_per_token": ratio_float(
                gids_direct_io_poll_token_cq_poll_cycles,
                gids_direct_io_poll_tokens_created,
            ),
            "analysis_gids_direct_io_poll_token_cq_dequeue_cycles_per_token": ratio_float(
                gids_direct_io_poll_token_cq_dequeue_cycles,
                gids_direct_io_poll_tokens_created,
            ),
            "analysis_gids_direct_io_poll_token_cid_release_cycles_per_token": ratio_float(
                gids_direct_io_poll_token_cid_release_cycles,
                gids_direct_io_poll_tokens_created,
            ),
            "analysis_gids_direct_io_poll_token_release_wait_cycles_per_event": ratio_float(
                gids_direct_io_poll_token_release_wait_cycles,
                gids_direct_io_poll_token_release_wait_events,
            ),
            "analysis_gids_direct_io_cq_poll_wait_pending_per_poll_token": ratio_float(
                gids_direct_io_cq_poll_wait_pending,
                gids_direct_io_poll_tokens_pending,
            ),
            "analysis_gids_direct_io_cq_release_pending_per_poll_token": ratio_float(
                gids_direct_io_cq_release_pending,
                gids_direct_io_poll_tokens_pending,
            ),
            "analysis_gids_direct_io_open_poll_groups_per_poll_token": ratio_float(
                gids_direct_io_poll_groups_open,
                gids_direct_io_poll_tokens_pending,
            ),
            "analysis_gids_transaction_completion_ratio": ratio_float(
                gids_transactions_completed, gids_transactions_created
            ),
            "analysis_gids_legacy_l2_bridge_ratio": ratio_float(
                gids_transactions_legacy_l2_bridge, gids_transactions_created
            ),
            "analysis_gids_cache_slot_replay_requests_per_transaction": ratio_float(
                gids_cache_slot_replay_requests, gids_transactions_created
            ),
            "analysis_gids_cache_slot_replay_completion_ratio": ratio_float(
                gids_cache_slot_replay_completions,
                gids_cache_slot_replay_requests,
            ),
            "analysis_gids_cache_slot_replay_return_chunks_per_request": ratio_float(
                gids_cache_slot_replay_return_chunks,
                gids_cache_slot_replay_requests,
            ),
            "analysis_gids_cache_slot_replay_return_bytes_per_replay_byte": ratio_float(
                gids_cache_slot_replay_return_bytes,
                gids_cache_slot_replay_bytes,
            ),
            "analysis_gids_cross_page_requests_per_access": ratio_float(
                gids_cross_page_requests, gids_accesses
            ),
            "analysis_gids_shader_completion_token_ratio": ratio_float(
                gids_shader_completion_tokens, gids_transactions_created
            ),
            "analysis_gids_shader_replay_ldst_wait_cycles_per_instruction": ratio_float(
                gids_shader_replay_ldst_wait_cycles,
                gids_shader_replay_ldst_instructions,
            ),
            "analysis_gids_normal_l2_mshr_held_cycles_per_transaction": ratio_float(
                gids_normal_l2_mshr_held_cycles, gids_transactions_created
            ),
            "analysis_gids_storage_unit_ops_per_storage_request": ratio_float(
                gids_storage_unit_ops, gids_storage_requests
            ),
            "analysis_gids_swarmio_unit_ops_per_storage_request": ratio_float(
                gids_swarmio_unit_ops, gids_storage_requests
            ),
            "analysis_gids_swarmio_dispatch_fetches_per_storage_request": ratio_float(
                gids_swarmio_dispatch_fetches, gids_storage_requests
            ),
            "analysis_gids_swarmio_sqe_fetched_per_dispatch": ratio_float(
                gids_swarmio_dispatch_sqe_fetched, gids_swarmio_dispatch_fetches
            ),
            "analysis_gids_swarmio_worker_dma_requests_per_storage_request": ratio_float(
                gids_swarmio_worker_dma_requests, gids_storage_requests
            ),
            "analysis_gids_swarmio_worker_dma_batches_per_request": ratio_float(
                gids_swarmio_worker_dma_batches, gids_swarmio_worker_dma_requests
            ),
            "analysis_gids_swarmio_commit_completion_ratio": ratio_float(
                gids_swarmio_commit_completions, gids_swarmio_commit_enqueues
            ),
            "analysis_gids_backend_full_per_access": ratio_float(
                gids_backend_full, gids_accesses
            ),
            "analysis_gids_bam_admission_blocks_per_check": ratio_float(
                gids_bam_admission_blocks, gids_bam_queue_admission_checks
            ),
            "analysis_gids_bam_admission_blocks_per_storage_request": ratio_float(
                gids_bam_admission_blocks, gids_storage_requests
            ),
            "analysis_gids_bam_sq_admission_blocks_per_storage_request": ratio_float(
                gids_bam_sq_admission_blocks, gids_storage_requests
            ),
            "analysis_gids_bam_cq_admission_blocks_per_storage_request": ratio_float(
                gids_bam_cq_admission_blocks, gids_storage_requests
            ),
            "analysis_gids_bam_cid_admission_blocks_per_storage_request": ratio_float(
                gids_bam_cid_admission_blocks, gids_storage_requests
            ),
            "analysis_gids_bam_queue_admission_wait_cycles_per_event": ratio_float(
                gids_bam_queue_admission_wait_cycles,
                gids_bam_queue_admission_wait_events,
            ),
            "analysis_gids_bam_queue_admission_wait_cycles_per_storage_request": ratio_float(
                gids_bam_queue_admission_wait_cycles, gids_storage_requests
            ),
            "analysis_gids_max_sq_occupancy_utilization": ratio_float(
                gids_depth_check_sq_occupancy, gids_config_sq_depth
            ),
            "analysis_gids_max_cq_occupancy_utilization": ratio_float(
                gids_depth_check_cq_occupancy, gids_config_cq_depth
            ),
            "analysis_gids_max_cid_occupancy_utilization": ratio_float(
                gids_depth_check_cid_occupancy, gids_config_cid_count
            ),
            "analysis_gids_avg_outstanding_io": ratio_float(
                value_float(row, "gids_global_storage_inflight_entry_cycles"),
                sim_cycles,
            ),
            "analysis_gids_avg_sq_occupancy": ratio_float(
                value_float(row, "gids_global_sq_occupancy_entry_cycles"),
                sim_cycles,
            ),
            "analysis_gids_avg_cq_occupancy": ratio_float(
                value_float(row, "gids_global_cq_occupancy_entry_cycles"),
                sim_cycles,
            ),
            "analysis_gids_avg_cid_occupancy": ratio_float(
                value_float(row, "gids_global_cid_occupancy_entry_cycles"),
                sim_cycles,
            ),
            "analysis_gids_avg_storage_mshr_occupancy": ratio_float(
                value_float(row, "gids_global_storage_mshr_entry_cycles"),
                sim_cycles,
            ),
            "analysis_gids_avg_cache_metadata_resident": ratio_float(
                value_float(
                    row, "gids_global_cache_metadata_resident_entry_cycles"
                ),
                sim_cycles,
            ),
            "analysis_gids_avg_cache_metadata_busy": ratio_float(
                value_float(row, "gids_global_cache_metadata_busy_entry_cycles"),
                sim_cycles,
            ),
            "analysis_gids_stall_cycles_per_access": ratio_float(
                gids_stall_cycles, gids_accesses
            ),
            "analysis_gids_storage_dependency_stall_cycles": format_numeric(
                gids_storage_dependency_stall_cycles
            ),
            "analysis_gids_storage_queue_wait_cycles": format_numeric(
                gids_storage_queue_wait_cycles
            ),
            "analysis_gids_storage_queue_full_events": format_numeric(
                gids_storage_queue_full_events
            ),
            "analysis_gids_storage_mshr_full_events": format_numeric(
                gids_storage_mshr_full_events
            ),
            "analysis_gids_storage_cache_wait_cycles": format_numeric(
                gids_storage_cache_wait_cycles
            ),
            "analysis_gids_storage_completion_wait_cycles": format_numeric(
                gids_storage_completion_wait_cycles
            ),
            "analysis_gids_storage_request_generation_stall_cycles": (
                format_numeric(gids_storage_request_generation_stall_cycles)
            ),
            "analysis_gids_storage_metadata_stall_cycles": format_numeric(
                gids_storage_metadata_stall_cycles
            ),
            "analysis_gids_storage_active_polling_cycles": format_numeric(
                gids_storage_active_polling_cycles
            ),
            "analysis_gids_hbm_fill_bytes_per_access": ratio_float(
                gids_hbm_fill_bytes, gids_accesses
            ),
            "analysis_gids_hbm_hit_bytes_per_access": ratio_float(
                gids_hbm_hit_bytes, gids_accesses
            ),
            "analysis_gids_dram_cache_bytes_per_access": ratio_float(
                gids_dram_cache_bytes, gids_accesses
            ),
            "analysis_gids_dram_cache_queue_delay_per_access": ratio_float(
                gids_dram_cache_queue_delay, gids_accesses
            ),
            "analysis_gids_dram_cache_service_cycles_per_access": ratio_float(
                gids_dram_cache_service, gids_accesses
            ),
            "analysis_gids_dram_cache_native_chunks_per_event": ratio_float(
                gids_dram_cache_native_chunks, gids_dram_cache_requests
            ),
            "analysis_gids_dram_cache_native_event_completion_ratio": ratio_float(
                gids_dram_cache_native_completions, gids_dram_cache_requests
            ),
            "analysis_gids_dram_cache_fill_native_writes_per_fill": ratio_float(
                gids_dram_cache_fill_native_writes, gids_dram_cache_fills
            ),
            "analysis_gids_dram_cache_writeback_native_reads_per_writeback": ratio_float(
                gids_dram_cache_writeback_native_reads, gids_dram_cache_writebacks
            ),
            "analysis_gids_dram_cache_native_reject_per_chunk": ratio_float(
                gids_dram_cache_native_rejections,
                gids_dram_cache_native_chunks,
            ),
            "analysis_gids_metadata_cycles_per_access": ratio_float(
                gids_metadata_service, gids_accesses
            ),
            "analysis_gids_metadata_queue_delay_per_access": ratio_float(
                gids_metadata_queue_delay, gids_accesses
            ),
            "analysis_gids_control_memory_bytes_per_access": ratio_float(
                gids_control_memory_bytes, gids_accesses
            ),
            "analysis_gids_control_memory_cycles_per_access": ratio_float(
                gids_control_memory_service, gids_accesses
            ),
            "analysis_gids_control_memory_queue_delay_per_access": ratio_float(
                gids_control_memory_queue_delay, gids_accesses
            ),
            "analysis_gids_control_native_chunks_per_event": ratio_float(
                gids_control_native_chunks, gids_control_memory_requests
            ),
            "analysis_gids_control_native_event_completion_ratio": ratio_float(
                gids_control_native_completions, gids_control_memory_requests
            ),
            "analysis_gids_control_native_reject_per_chunk": ratio_float(
                gids_control_native_rejections, gids_control_native_chunks
            ),
            "analysis_gids_control_warp_issue_wait_per_event": ratio_float(
                gids_control_warp_issue_wait, gids_control_warp_ordered_events
            ),
            "analysis_gids_control_warp_issue_wait_per_access": ratio_float(
                gids_control_warp_issue_wait, gids_accesses
            ),
            "analysis_gids_cq_scan_entries_per_completion": ratio_float(
                gids_cq_scan_entries, gids_cq_poll_hits
            ),
            "analysis_gids_cid_release_ratio": ratio_float(
                gids_cid_releases, gids_cid_allocations
            ),
            "analysis_gids_replacement_second_chance_rate": ratio_float(
                gids_replacement_second_chances, gids_replacement_scans
            ),
            "analysis_gids_bam_refcount_release_ratio": ratio_float(
                gids_bam_refcount_releases, gids_bam_refcount_acquires
            ),
            "analysis_gids_bam_slot_lock_failure_rate": ratio_float(
                gids_bam_slot_lock_failures, gids_bam_slot_lock_attempts
            ),
            "analysis_gids_bam_metadata_atomic_ops_per_access": ratio_float(
                gids_bam_metadata_atomic_ops, gids_accesses
            ),
            "analysis_gids_bam_metadata_atomic_bytes_per_access": ratio_float(
                gids_bam_metadata_atomic_bytes, gids_accesses
            ),
            "analysis_gids_bam_warp_coalesced_lanes_per_group": ratio_float(
                gids_bam_warp_coalesced_lanes, gids_bam_warp_groups
            ),
            "analysis_gids_bam_warp_divergence_rate": ratio_float(
                gids_bam_warp_divergent_groups, gids_bam_warp_groups
            ),
            "analysis_gids_bam_cache_lock_retries_per_access": ratio_float(
                gids_bam_cache_lock_retries, gids_accesses
            ),
            "analysis_gids_bam_queue_ticket_fetch_adds_per_storage_request": ratio_float(
                gids_bam_queue_ticket_fetch_adds, gids_storage_requests
            ),
            "analysis_gids_bam_queue_lock_acquires_per_storage_request": ratio_float(
                gids_bam_queue_lock_acquires, gids_storage_requests
            ),
            "analysis_gids_bam_queue_lock_retries_per_storage_request": ratio_float(
                gids_bam_queue_lock_retries, gids_storage_requests
            ),
            "analysis_gids_bam_queue_lock_backoff_cycles_per_storage_request": ratio_float(
                gids_bam_queue_lock_backoff_cycles, gids_storage_requests
            ),
            "analysis_gids_bam_cid_ticket_fetch_adds_per_storage_request": ratio_float(
                gids_bam_cid_ticket_fetch_adds, gids_storage_requests
            ),
            "analysis_gids_bam_cid_state_fetch_ors_per_storage_request": ratio_float(
                gids_bam_cid_state_fetch_ors, gids_storage_requests
            ),
            "analysis_gids_bam_cid_state_stores_per_storage_request": ratio_float(
                gids_bam_cid_state_stores, gids_storage_requests
            ),
            "analysis_gids_bam_cq_pos_lock_acquires_per_storage_request": ratio_float(
                gids_bam_cq_pos_lock_acquires, gids_storage_requests
            ),
            "analysis_gids_bam_cq_pos_lock_retries_per_storage_request": ratio_float(
                gids_bam_cq_pos_lock_retries, gids_storage_requests
            ),
            "analysis_gids_bam_cq_pos_lock_backoff_cycles_per_storage_request": ratio_float(
                gids_bam_cq_pos_lock_backoff_cycles, gids_storage_requests
            ),
            "analysis_gids_bam_cq_pos_lock_hold_cycles_per_storage_request": ratio_float(
                gids_bam_cq_pos_lock_hold_cycles, gids_storage_requests
            ),
            "analysis_gids_bam_prp1_reads_per_storage_request": ratio_float(
                gids_bam_prp1_reads, gids_storage_requests
            ),
            "analysis_gids_bam_prp1_reads_per_primary_command": ratio_float(
                gids_bam_prp1_reads, gids_bam_cache_primary_commands
            ),
            "analysis_gids_bam_prp2_reads_per_storage_request": ratio_float(
                gids_bam_prp2_reads, gids_storage_requests
            ),
            "analysis_gids_bam_prp2_reads_per_primary_command": ratio_float(
                gids_bam_prp2_reads, gids_bam_cache_primary_commands
            ),
            "analysis_gids_bam_nvm_cmd_headers_per_storage_request": ratio_float(
                gids_bam_cmd_headers, gids_storage_requests
            ),
            "analysis_gids_bam_nvm_cmd_headers_per_primary_command": ratio_float(
                gids_bam_cmd_headers, gids_bam_primary_commands
            ),
            "analysis_gids_bam_nvm_cmd_data_ptrs_per_storage_request": ratio_float(
                gids_bam_cmd_data_ptrs, gids_storage_requests
            ),
            "analysis_gids_bam_nvm_cmd_data_ptrs_per_primary_command": ratio_float(
                gids_bam_cmd_data_ptrs, gids_bam_primary_commands
            ),
            "analysis_gids_bam_nvm_cmd_rw_blks_per_storage_request": ratio_float(
                gids_bam_cmd_rw_blks, gids_storage_requests
            ),
            "analysis_gids_bam_pc_q_tail_updates_per_second_read": ratio_float(
                gids_bam_pc_q_tail_fetch_adds, gids_bam_second_reads
            ),
            "analysis_gids_bam_pc_q_lock_acquires_per_second_read": ratio_float(
                gids_bam_pc_q_lock_acquires, gids_bam_second_reads
            ),
            "analysis_gids_bam_extra_reads_updates_per_second_read": ratio_float(
                gids_bam_extra_reads_updates, gids_bam_second_reads
            ),
            "analysis_gids_bam_second_reads_per_storage_read": ratio_float(
                gids_bam_second_reads, gids_storage_reads
            ),
            "analysis_gids_dirty_eviction_rate": ratio_float(
                gids_dirty_evictions, gids_evictions
            ),
            "analysis_gids_storage_writebacks_per_dirty_eviction": ratio_float(
                gids_storage_writebacks, gids_dirty_evictions
            ),
            "analysis_gids_logical_access_cycles_per_access": ratio_float(
                gids_logical_access_service, gids_accesses
            ),
            "analysis_gids_logical_access_queue_delay_per_access": ratio_float(
                gids_logical_access_queue_delay, gids_accesses
            ),
            "analysis_gids_logical_ops_per_access": ratio_float(
                gids_logical_access_ops, gids_accesses
            ),
        }
    )

    return stats


def write_analysis_logs(run_dir: Path, row: dict[str, str | int | float]) -> None:
    gpgpu_keys = (
        "benchmark",
        "status",
        "timeout_seconds",
        "timeout_signal",
        "timed_out",
        "final_sim_stats_present",
        "backend_runtime_stats_present",
        "gids_runtime_stats_present",
        "timebox_missing_final_stats",
        *GIDS_PROGRESS_FIELDS,
        "config_variant",
        "backend",
        "kernel_launches",
        "max_cycle_hit",
        "gids_completion_driven_drain",
        "gids_completion_drain_limit_hit",
        "accelsim_core_freq_mhz",
        "accelsim_l2_freq_mhz",
        "accelsim_dram_freq_mhz",
        "sim_cycles",
        "tot_sim_cycles",
        "sim_insn",
        "tot_sim_insn",
        "ipc",
        "tot_ipc",
        "l2_accesses",
        "l2_misses",
        "l2_miss_rate",
        "l2_pending_hits",
        "l2_reservation_fails",
        "l2_bw_gbs",
        "l2_bw_total_gbs",
        "stall_dramfull",
        "stall_icnt2sh",
        "stall_shd_mem",
        "scheduler_samples",
        "scheduler_active_warp_sum",
        "scheduler_eligible_warp_sum",
        "scheduler_no_active_samples",
        "scheduler_no_eligible_active_samples",
        "scheduler_issue_active_samples",
        "scheduler_active_warp_max",
        "scheduler_eligible_warp_max",
        "l1cache_bkconflict",
        "mem_read_global",
        "mem_write_global",
        "load_insn",
        "store_insn",
        "core_granularity_profile_present",
        "core_granularity_transactions",
        "core_granularity_sector_efficiency",
        "core_granularity_avg_useful_bytes",
        "core_granularity_useful_8b_ratio",
        "core_granularity_useful_16b_ratio",
        "core_granularity_useful_32b_ratio",
        "analysis_mem_requests_per_kinst",
        "analysis_l2_misses_per_kinst",
        "analysis_global_mem_per_kinst",
        "analysis_load_store_insn_per_kinst",
        "analysis_avg_active_warps_per_scheduler",
        "analysis_avg_eligible_warps_per_scheduler",
        "analysis_scheduler_no_active_rate",
        "analysis_scheduler_no_eligible_active_rate",
        "analysis_scheduler_issue_active_rate",
        "analysis_backend_accepted_read_partition_cv",
        "analysis_gids_path_active",
        "analysis_gids_accesses_per_l2_miss",
        "analysis_gids_storage_reads_per_l2_miss",
        "analysis_gids_storage_reads_per_access",
        "analysis_gids_storage_writebacks_per_access",
        "analysis_gids_storage_read_completion_gap",
        "analysis_gids_storage_writeback_completion_gap",
        "analysis_gids_storage_completion_ratio",
        "analysis_gids_storage_completion_window_cycles",
        "analysis_gids_storage_completion_window_miops",
        "analysis_gids_writeback_latency_cycles_per_writeback",
        "analysis_gids_direct_io_requests_per_storage_request",
        "analysis_gids_direct_io_completion_ratio",
        "analysis_gids_direct_io_completion_window_cycles",
        "analysis_gids_direct_io_completion_window_miops",
        "analysis_gids_direct_io_resident_completion_ratio",
        "analysis_gids_direct_io_resident_completion_cycles_per_resident",
        "analysis_gids_direct_io_poll_group_completion_ratio",
        "analysis_gids_direct_io_commands_per_poll_group",
        "analysis_gids_direct_io_poll_group_barrier_cycles_per_group",
        "analysis_gids_direct_io_poll_group_release_wait_cycles_per_event",
        "analysis_gids_direct_io_poll_token_completion_ratio",
        "analysis_gids_direct_io_poll_token_group_barrier_wait_cycles_per_token",
        "analysis_gids_direct_io_poll_token_group_cursor_wait_cycles_per_token",
        "analysis_gids_direct_io_poll_token_cq_poll_cycles_per_token",
        "analysis_gids_direct_io_poll_token_cq_dequeue_cycles_per_token",
        "analysis_gids_direct_io_poll_token_cid_release_cycles_per_token",
        "analysis_gids_direct_io_poll_token_release_wait_cycles_per_event",
        "analysis_gids_direct_io_cq_poll_wait_pending_per_poll_token",
        "analysis_gids_direct_io_cq_release_pending_per_poll_token",
        "analysis_gids_direct_io_open_poll_groups_per_poll_token",
        "analysis_gids_transaction_completion_ratio",
        "analysis_gids_legacy_l2_bridge_ratio",
        "analysis_gids_cache_slot_replay_requests_per_transaction",
        "analysis_gids_cache_slot_replay_completion_ratio",
        "analysis_gids_cache_slot_replay_return_chunks_per_request",
        "analysis_gids_cache_slot_replay_return_bytes_per_replay_byte",
        "analysis_gids_cross_page_requests_per_access",
        "analysis_gids_shader_completion_token_ratio",
        "analysis_gids_shader_replay_ldst_wait_cycles_per_instruction",
        "analysis_gids_normal_l2_mshr_held_cycles_per_transaction",
        "analysis_gids_storage_unit_ops_per_storage_request",
        "analysis_gids_swarmio_unit_ops_per_storage_request",
        "analysis_gids_swarmio_dispatch_fetches_per_storage_request",
        "analysis_gids_swarmio_sqe_fetched_per_dispatch",
        "analysis_gids_swarmio_worker_dma_requests_per_storage_request",
        "analysis_gids_swarmio_worker_dma_batches_per_request",
        "analysis_gids_swarmio_commit_completion_ratio",
        "analysis_gids_backend_full_per_access",
        "analysis_gids_bam_admission_blocks_per_check",
        "analysis_gids_bam_admission_blocks_per_storage_request",
        "analysis_gids_bam_sq_admission_blocks_per_storage_request",
        "analysis_gids_bam_cq_admission_blocks_per_storage_request",
        "analysis_gids_bam_cid_admission_blocks_per_storage_request",
        "analysis_gids_bam_queue_admission_wait_cycles_per_event",
        "analysis_gids_bam_queue_admission_wait_cycles_per_storage_request",
        "analysis_gids_max_sq_occupancy_utilization",
        "analysis_gids_max_cq_occupancy_utilization",
        "analysis_gids_max_cid_occupancy_utilization",
        "analysis_gids_avg_outstanding_io",
        "analysis_gids_avg_sq_occupancy",
        "analysis_gids_avg_cq_occupancy",
        "analysis_gids_avg_cid_occupancy",
        "analysis_gids_avg_storage_mshr_occupancy",
        "analysis_gids_avg_cache_metadata_resident",
        "analysis_gids_avg_cache_metadata_busy",
        "analysis_gids_stall_cycles_per_access",
        "analysis_gids_storage_dependency_stall_cycles",
        "analysis_gids_storage_queue_wait_cycles",
        "analysis_gids_storage_queue_full_events",
        "analysis_gids_storage_mshr_full_events",
        "analysis_gids_storage_cache_wait_cycles",
        "analysis_gids_storage_completion_wait_cycles",
        "analysis_gids_storage_request_generation_stall_cycles",
        "analysis_gids_storage_metadata_stall_cycles",
        "analysis_gids_storage_active_polling_cycles",
        "analysis_gids_hbm_fill_bytes_per_access",
        "analysis_gids_hbm_hit_bytes_per_access",
        "analysis_gids_dram_cache_bytes_per_access",
        "analysis_gids_dram_cache_queue_delay_per_access",
        "analysis_gids_dram_cache_service_cycles_per_access",
        "analysis_gids_dram_cache_native_chunks_per_event",
        "analysis_gids_dram_cache_native_event_completion_ratio",
        "analysis_gids_dram_cache_fill_native_writes_per_fill",
        "analysis_gids_dram_cache_writeback_native_reads_per_writeback",
        "analysis_gids_dram_cache_native_reject_per_chunk",
        "analysis_gids_metadata_cycles_per_access",
        "analysis_gids_metadata_queue_delay_per_access",
        "analysis_gids_control_memory_bytes_per_access",
        "analysis_gids_control_memory_cycles_per_access",
        "analysis_gids_control_memory_queue_delay_per_access",
        "analysis_gids_control_native_chunks_per_event",
        "analysis_gids_control_native_event_completion_ratio",
        "analysis_gids_control_native_reject_per_chunk",
        "analysis_gids_cq_scan_entries_per_completion",
        "analysis_gids_cid_release_ratio",
        "analysis_gids_replacement_second_chance_rate",
        "analysis_gids_bam_refcount_release_ratio",
        "analysis_gids_bam_slot_lock_failure_rate",
        "analysis_gids_bam_metadata_atomic_ops_per_access",
        "analysis_gids_bam_metadata_atomic_bytes_per_access",
        "analysis_gids_bam_warp_coalesced_lanes_per_group",
        "analysis_gids_bam_warp_divergence_rate",
        "analysis_gids_bam_cache_lock_retries_per_access",
        "analysis_gids_bam_queue_ticket_fetch_adds_per_storage_request",
        "analysis_gids_bam_queue_lock_acquires_per_storage_request",
        "analysis_gids_bam_queue_lock_retries_per_storage_request",
        "analysis_gids_bam_queue_lock_backoff_cycles_per_storage_request",
        "analysis_gids_bam_cid_ticket_fetch_adds_per_storage_request",
        "analysis_gids_bam_cid_state_fetch_ors_per_storage_request",
        "analysis_gids_bam_cid_state_stores_per_storage_request",
        "analysis_gids_bam_cq_pos_lock_acquires_per_storage_request",
        "analysis_gids_bam_cq_pos_lock_retries_per_storage_request",
        "analysis_gids_bam_cq_pos_lock_backoff_cycles_per_storage_request",
        "analysis_gids_bam_cq_pos_lock_hold_cycles_per_storage_request",
        "analysis_gids_bam_prp1_reads_per_storage_request",
        "analysis_gids_bam_prp1_reads_per_primary_command",
        "analysis_gids_bam_prp2_reads_per_storage_request",
        "analysis_gids_bam_prp2_reads_per_primary_command",
        "analysis_gids_bam_nvm_cmd_headers_per_storage_request",
        "analysis_gids_bam_nvm_cmd_headers_per_primary_command",
        "analysis_gids_bam_nvm_cmd_data_ptrs_per_storage_request",
        "analysis_gids_bam_nvm_cmd_data_ptrs_per_primary_command",
        "analysis_gids_bam_nvm_cmd_rw_blks_per_storage_request",
        "analysis_gids_bam_pc_q_tail_updates_per_second_read",
        "analysis_gids_bam_pc_q_lock_acquires_per_second_read",
        "analysis_gids_bam_extra_reads_updates_per_second_read",
        "analysis_gids_bam_second_reads_per_storage_read",
        "analysis_gids_dirty_eviction_rate",
        "analysis_gids_storage_writebacks_per_dirty_eviction",
        "analysis_gids_logical_access_cycles_per_access",
        "analysis_gids_logical_access_queue_delay_per_access",
        "analysis_gids_logical_ops_per_access",
        "gids_hit_rate",
        "gids_storage_window_count",
        "gids_storage_window_bytes",
        "gids_storage_window_matched_accesses",
        "gids_storage_window_unmatched_accesses",
        "gids_storage_window_reload_count",
        "gids_storage_window_malformed_lines",
        "gids_total_accesses",
        "gids_total_hits",
        "gids_total_misses",
        "gids_total_storage_read_requests",
        "gids_total_storage_writeback_requests",
        "gids_total_storage_read_completions",
        "gids_total_storage_writeback_completions",
        "gids_first_storage_completion_cycle",
        "gids_last_storage_completion_cycle",
        "gids_total_writeback_latency_cycles",
        "gids_total_direct_io_read_requests",
        "gids_total_direct_io_write_requests",
        "gids_total_direct_io_completions",
        "gids_first_direct_io_completion_cycle",
        "gids_last_direct_io_completion_cycle",
        "gids_total_direct_io_active_lanes",
        "gids_total_direct_io_max_active_lanes",
        "gids_total_direct_io_logical_producers_started",
        "gids_max_direct_io_producer_residency",
        "gids_total_direct_io_resident_producers_completed",
        "gids_total_direct_io_resident_completion_cycles",
        "gids_max_direct_io_resident_completion_cycles",
        "gids_total_direct_io_producers_started",
        "gids_total_direct_io_producer_commands_configured",
        "gids_total_direct_io_producer_commands_issued",
        "gids_total_direct_io_producer_quiesce_events",
        "gids_total_direct_io_producer_quiesced_commands",
        "gids_max_direct_io_pending_producers",
        "gids_total_direct_io_producer_refill_attempts",
        "gids_total_direct_io_producer_refill_successes",
        "gids_total_direct_io_queue_binding_events",
        "gids_total_direct_io_queue_binding_reuses",
        "gids_max_direct_io_inflight_commands",
        "gids_total_direct_io_refill_after_completion_events",
        "gids_total_direct_io_refill_after_completion_cycles",
        "gids_max_direct_io_refill_after_completion_cycles",
        "gids_total_direct_io_producer_async_depth_waits",
        "gids_total_direct_io_producer_dispatch_waits",
        "gids_total_direct_io_producer_dormant_wait_events",
        "gids_total_direct_io_producer_dormant_wakeups",
        "gids_total_direct_io_producer_dormant_wait_cycles",
        "gids_total_direct_io_producer_resident_hol_skips",
        "gids_total_direct_io_dormant_producers",
        "gids_max_direct_io_dormant_producers",
        "gids_total_direct_io_producer_control_dep_waits",
        "gids_total_direct_io_producer_control_dep_wait_cycles",
        "gids_total_direct_io_producer_blocked_storage_queue",
        "gids_total_direct_io_producer_blocked_worker_queue",
        "gids_total_direct_io_producer_blocked_sq",
        "gids_total_direct_io_producer_blocked_cq",
        "gids_total_direct_io_producer_blocked_cid",
        "gids_total_direct_io_producer_blocked_invalid",
        "gids_total_direct_io_pending_commands",
        "gids_max_direct_io_pending_commands",
        "gids_total_direct_io_sq_visibility_events",
        "gids_total_direct_io_sq_visibility_cycles",
        "gids_max_direct_io_sq_visibility_cycles",
        "gids_total_direct_io_batch_flushes",
        "gids_total_direct_io_batch_flush_commands",
        "gids_max_direct_io_batch_flush_commands",
        "gids_total_direct_io_poll_groups_created",
        "gids_total_direct_io_poll_groups_completed",
        "gids_total_direct_io_poll_group_commands",
        "gids_total_direct_io_poll_group_barrier_cycles",
        "gids_total_direct_io_poll_group_release_wait_events",
        "gids_total_direct_io_poll_group_release_wait_cycles",
        "gids_max_direct_io_poll_group_release_wait_cycles",
        "gids_total_direct_io_poll_tokens_created",
        "gids_total_direct_io_poll_tokens_completed",
        "gids_total_direct_io_poll_token_group_barrier_wait_cycles",
        "gids_max_direct_io_poll_token_group_barrier_wait_cycles",
        "gids_total_direct_io_poll_token_group_cursor_wait_cycles",
        "gids_max_direct_io_poll_token_group_cursor_wait_cycles",
        "gids_total_direct_io_poll_token_cq_poll_cycles",
        "gids_max_direct_io_poll_token_cq_poll_cycles",
        "gids_total_direct_io_poll_token_cq_dequeue_cycles",
        "gids_max_direct_io_poll_token_cq_dequeue_cycles",
        "gids_total_direct_io_poll_token_cid_release_cycles",
        "gids_max_direct_io_poll_token_cid_release_cycles",
        "gids_total_direct_io_poll_token_release_wait_events",
        "gids_total_direct_io_poll_token_release_wait_cycles",
        "gids_max_direct_io_poll_token_release_wait_cycles",
        "gids_total_direct_io_poll_tokens_pending",
        "gids_total_direct_io_cq_poll_wait_pending",
        "gids_total_direct_io_cq_poll_wait_pending_native_reads",
        "gids_total_direct_io_cq_release_pending",
        "gids_total_direct_io_cq_release_pending_dependencies",
        "gids_total_direct_io_poll_groups_open",
        "gids_total_direct_io_poll_group_release_wait_open",
        "gids_total_storage_issue_pending",
        "gids_total_storage_issue_pending_deferred_sq",
        "gids_total_storage_issue_pending_sq_ticket_not_issued",
        "gids_total_storage_issue_pending_sq_commit_wait",
        "gids_total_storage_issue_pending_sq_commit_done",
        "gids_total_storage_issue_pending_with_deps",
        "gids_total_storage_issue_pending_ready_deps",
        "gids_total_storage_issue_pending_not_ready_deps",
        "gids_total_storage_issue_pending_future_deps",
        "gids_max_storage_issue_pending_age",
        "gids_storage_issue_pending_dependency_kind",
        "gids_storage_issue_pending_dependency_ready_kind",
        "gids_storage_issue_pending_dependency_not_ready_kind",
        "gids_storage_issue_pending_dependency_future_kind",
        "gids_storage_issue_pending_dependency_unissued_kind",
        "gids_storage_issue_pending_dependency_partial_kind",
        "gids_storage_issue_pending_dependency_issued_wait_kind",
        "gids_storage_issue_pending_dependency_issue_after_kind",
        "gids_storage_issue_pending_dependency_dispatch_future_kind",
        "gids_storage_issue_pending_dependency_next_issue_future_kind",
        "gids_storage_issue_queue_selections",
        "gids_direct_io_queue_selections",
        "gids_total_direct_io_burst_precheck_commands",
        "gids_total_direct_io_burst_precheck_blocks",
        "gids_total_direct_io_burst_precheck_blocked_commands",
        "gids_total_transactions_created",
        "gids_total_transactions_completed",
        "gids_total_transactions_inflight",
        "gids_total_transactions_legacy_l2_bridge",
        "gids_total_pre_l2_pseudo_ops",
        "gids_total_cache_slot_replay_requests",
        "gids_total_cache_slot_replay_bytes",
        "gids_total_cache_slot_replay_return_annotations",
        "gids_total_cache_slot_replay_return_chunks",
        "gids_total_cache_slot_replay_return_bytes",
        "gids_total_cross_page_requests",
        "gids_total_cross_page_bytes",
        "gids_total_cache_slot_replay_completions",
        "gids_total_cache_slot_replay_orphan_requests",
        "gids_total_cache_slot_replay_orphan_completions",
        "gids_total_cache_slot_ref_acquires",
        "gids_total_cache_slot_ref_releases",
        "gids_total_shader_replay_tokens_created",
        "gids_total_shader_replay_tokens_issued",
        "gids_total_shader_replay_tokens_completed",
        "gids_total_shader_replay_token_wait_cycles",
        "gids_total_shader_replay_ldst_instructions",
        "gids_total_shader_replay_ldst_issue_cycles",
        "gids_total_shader_replay_ldst_wait_cycles",
        "gids_total_shader_replay_ldst_max_wait_cycles",
        "gids_total_shader_completion_tokens",
        "gids_total_original_mem_fetch_completions",
        "gids_total_normal_l2_mshr_held_cycles_by_gids",
        "gids_total_micro_ops",
        "gids_total_micro_op_cycles",
        "gids_total_micro_op_memory_bytes",
        "gids_total_micro_op_atomic_ops",
        "gids_total_micro_op_issue_cycles",
        "gids_total_micro_op_scoreboard_wait_cycles",
        "gids_total_micro_op_sm_issue_wait_cycles",
        "gids_total_micro_op_max_issue_wait_cycles",
        "gids_micro_op_scoreboard_wait_by_kind",
        "gids_micro_op_sm_wait_by_kind",
        "gids_micro_op_max_issue_wait_by_kind",
        "gids_micro_op_scoreboard_wait_edge_by_kind",
        "gids_total_uop_match_page",
        "gids_total_uop_cache_probe",
        "gids_total_uop_ref_acquire",
        "gids_total_uop_victim_select",
        "gids_total_uop_build_nvme_cmd",
        "gids_total_uop_sq_reserve",
        "gids_total_uop_sq_commit",
        "gids_total_uop_mmio_doorbell",
        "gids_total_uop_cq_poll",
        "gids_total_uop_cq_consume",
        "gids_total_uop_cache_slot_replay",
        "gids_total_uop_ref_release",
        "gids_total_uop_wait",
        "gids_total_hbm_fill_bytes",
        "gids_total_hbm_hit_read_bytes",
        "gids_total_hbm_hit_write_bytes",
        "gids_total_dram_cache_requests",
        "gids_total_dram_cache_read_bytes",
        "gids_total_dram_cache_write_bytes",
        "gids_total_dram_cache_queue_delay_cycles",
        "gids_total_dram_cache_native_read_requests",
        "gids_total_dram_cache_native_write_requests",
        "gids_total_dram_cache_fill_native_write_requests",
        "gids_total_dram_cache_hit_native_read_requests",
        "gids_total_dram_cache_hit_native_write_requests",
        "gids_total_dram_cache_writeback_native_read_requests",
        "gids_total_dram_cache_native_completions",
        "gids_total_dram_cache_native_rejections",
        "gids_total_metadata_requests",
        "gids_total_metadata_bytes",
        "gids_total_metadata_service_cycles",
        "gids_total_metadata_queue_delay_cycles",
        "gids_total_replacement_scans",
        "gids_total_replacement_second_chances",
        "gids_total_bam_refcount_acquires",
        "gids_total_bam_refcount_releases",
        "gids_total_bam_state_fetch_adds",
        "gids_total_bam_busy_state_polls",
        "gids_total_bam_busy_poll_cycles",
        "gids_total_bam_slot_lock_attempts",
        "gids_total_bam_slot_lock_successes",
        "gids_total_bam_slot_lock_failures",
        "gids_total_bam_victim_refcount_blocked",
        "gids_total_bam_dirty_victim_writebacks",
        "gids_total_bam_tlb_lookups",
        "gids_total_bam_metadata_atomic_ops",
        "gids_total_bam_metadata_atomic_bytes",
        "gids_total_bam_warp_groups",
        "gids_total_bam_warp_leaders",
        "gids_total_bam_warp_coalesced_lanes",
        "gids_total_bam_warp_divergent_groups",
        "gids_total_bam_cache_lock_retries",
        "gids_total_bam_slot_state_reads",
        "gids_total_bam_slot_state_writes",
        "gids_total_bam_clock_hand_updates",
        "gids_total_bam_queue_ticket_fetch_adds",
        "gids_total_bam_queue_lock_acquires",
        "gids_total_bam_queue_lock_retries",
        "gids_total_bam_queue_lock_backoff_cycles",
        "gids_total_bam_queue_lock_max_backoff_cycles",
        "gids_total_bam_cid_ticket_fetch_adds",
        "gids_total_bam_cid_state_fetch_ors",
        "gids_total_bam_cid_state_stores",
        "gids_total_bam_cq_pos_lock_acquires",
        "gids_total_bam_cq_pos_lock_retries",
        "gids_total_bam_cq_pos_lock_backoff_cycles",
        "gids_total_bam_cq_pos_lock_max_backoff_cycles",
        "gids_total_bam_cq_pos_lock_hold_cycles",
        "gids_total_bam_cq_pos_lock_max_hold_cycles",
        "gids_total_logical_access_requests",
        "gids_total_logical_access_ops",
        "gids_total_logical_access_bytes",
        "gids_total_logical_access_service_cycles",
        "gids_total_logical_access_queue_delay_cycles",
        "gids_total_storage_unit_ops",
        "gids_total_storage_queue_delay_cycles",
        "gids_max_storage_queue_delay",
        "gids_total_swarmio_unit_ops",
        "gids_total_swarmio_queue_delay_cycles",
        "gids_total_swarmio_worker_queue_full",
        "gids_max_swarmio_worker_queue",
        "gids_total_swarmio_commit_queue_full",
        "gids_max_swarmio_commit_queue",
        "gids_total_swarmio_commit_queue_wait_events",
        "gids_total_swarmio_commit_queue_wait_cycles",
        "gids_max_swarmio_commit_queue_wait_cycles",
        "gids_total_swarmio_dispatch_fetches",
        "gids_total_swarmio_dispatch_sqe_fetched",
        "gids_total_swarmio_dispatch_fetch_bytes",
        "gids_max_swarmio_dispatch_batch",
        "gids_total_swarmio_worker_dma_requests",
        "gids_total_swarmio_worker_dma_descs",
        "gids_total_swarmio_worker_dma_batches",
        "gids_total_swarmio_worker_dma_queue_delay_cycles",
        "gids_max_swarmio_worker_dma_queue_delay",
        "gids_total_swarmio_commit_enqueues",
        "gids_total_swarmio_commit_completions",
        "gids_total_swarmio_commit_queue_delay_cycles",
        "gids_max_swarmio_commit_queue_delay",
        "gids_total_stall_cycles",
        "gpgpusim_host_timing_total_us",
        "gpgpusim_host_timing_total_calls",
        "gpgpusim_host_timing_dram_us",
        "gpgpusim_host_timing_dram_pct",
        "gpgpusim_host_timing_l2_us",
        "gpgpusim_host_timing_l2_pct",
    )
    for path, title, keys in (
        (run_dir / "gpgpusim.result", "AccelSim/GPGPU-Sim result summary", gpgpu_keys),
    ):
        lines = [f"# {title}"]
        for key in keys:
            lines.append(f"{key}={row.get(key, '')}")
        path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def extract_core_granularity_profile_stats(
    profile_path: Path, enabled: str
) -> dict[str, str | int]:
    stats: dict[str, str | int] = {
        "core_granularity_profile_enabled": enabled,
        "core_granularity_profile_present": 0,
        "core_granularity_profile_csv": str(profile_path) if enabled == "on" else "",
        "core_granularity_transactions": "",
        "core_granularity_total_useful_bytes": "",
        "core_granularity_total_access_bytes": "",
        "core_granularity_sector_efficiency": "",
        "core_granularity_avg_useful_bytes": "",
        "core_granularity_useful_8b_ratio": "",
        "core_granularity_useful_16b_ratio": "",
        "core_granularity_useful_32b_ratio": "",
        "core_granularity_lane_4b_ratio": "",
        "core_granularity_lane_8b_ratio": "",
        "core_granularity_access_32b_ratio": "",
    }
    if enabled != "on" or not profile_path.exists():
        return stats

    transactions = 0
    total_useful_bytes = 0
    total_access_bytes = 0
    useful_8b_transactions = 0
    useful_16b_transactions = 0
    useful_32b_transactions = 0
    lane_4b_transactions = 0
    lane_8b_transactions = 0
    access_32b_transactions = 0

    with profile_path.open(newline="", encoding="utf-8", errors="replace") as f:
        for row in csv.DictReader(f):
            txn = int(row.get("transactions") or 0)
            useful_bytes = int(row.get("useful_bytes") or 0)
            lane_bytes = int(row.get("lane_bytes") or 0)
            access_size = int(row.get("access_size") or 0)
            transactions += txn
            total_useful_bytes += int(row.get("total_useful_bytes") or 0)
            total_access_bytes += int(row.get("total_access_bytes") or 0)
            if useful_bytes == 8:
                useful_8b_transactions += txn
            if useful_bytes == 16:
                useful_16b_transactions += txn
            if useful_bytes == 32:
                useful_32b_transactions += txn
            if lane_bytes == 4:
                lane_4b_transactions += txn
            if lane_bytes == 8:
                lane_8b_transactions += txn
            if access_size == 32:
                access_32b_transactions += txn

    stats.update(
        {
            "core_granularity_profile_present": 1,
            "core_granularity_transactions": transactions,
            "core_granularity_total_useful_bytes": total_useful_bytes,
            "core_granularity_total_access_bytes": total_access_bytes,
            "core_granularity_sector_efficiency": compute_ratio(
                str(total_useful_bytes), str(total_access_bytes)
            ),
            "core_granularity_avg_useful_bytes": compute_ratio(
                str(total_useful_bytes), str(transactions)
            ),
            "core_granularity_useful_8b_ratio": compute_ratio(
                str(useful_8b_transactions), str(transactions)
            ),
            "core_granularity_useful_16b_ratio": compute_ratio(
                str(useful_16b_transactions), str(transactions)
            ),
            "core_granularity_useful_32b_ratio": compute_ratio(
                str(useful_32b_transactions), str(transactions)
            ),
            "core_granularity_lane_4b_ratio": compute_ratio(
                str(lane_4b_transactions), str(transactions)
            ),
            "core_granularity_lane_8b_ratio": compute_ratio(
                str(lane_8b_transactions), str(transactions)
            ),
            "core_granularity_access_32b_ratio": compute_ratio(
                str(access_32b_transactions), str(transactions)
            ),
        }
    )
    return stats


def format_int_list(values: list[int]) -> str:
    return ",".join(str(value) for value in values)


def compute_cv(values: list[int]) -> str:
    if not values:
        return ""
    mean = sum(values) / len(values)
    if mean == 0:
        return ""
    variance = sum((value - mean) ** 2 for value in values) / len(values)
    return f"{(variance ** 0.5) / mean:.6f}"


def format_float(value: float) -> str:
    return f"{value:.6f}"


def format_numeric(value: float | int | None) -> str:
    if value is None:
        return ""
    if isinstance(value, int):
        return str(value)
    if value.is_integer():
        return str(int(value))
    return format_float(value)


def extract_enabled_partitions(stdout: str) -> set[int]:
    partitions: set[int] = set()
    for match in ENABLED_RE.findall(stdout):
        values = match if isinstance(match, tuple) else (match,)
        for value in values:
            if value:
                partitions.add(int(value))
    return partitions


def empty_gids_stats() -> dict[str, str | int]:
    keys = (
        "gids_active_partitions",
        "gids_hit_rate",
        "gids_storage_window_count",
        "gids_storage_window_bytes",
        "gids_storage_window_matched_accesses",
        "gids_storage_window_unmatched_accesses",
        "gids_storage_window_reload_count",
        "gids_storage_window_malformed_lines",
        "gids_total_valid_pages",
        "gids_total_dirty_pages",
        "gids_total_busy_pages",
        "gids_total_refcounted_pages",
        "gids_total_live_page_refs",
        "gids_total_pending_fills",
        "gids_total_inflight_storage",
        "gids_max_storage_queue_depth",
        "gids_global_storage_inflight",
        "gids_global_storage_inflight_max",
        "gids_global_storage_queue_max",
        "gids_global_worker_occupancy",
        "gids_global_worker_occupancy_max",
        "gids_global_worker_queue_max",
        "gids_global_commit_occupancy",
        "gids_global_commit_occupancy_max",
        "gids_global_commit_queue_max",
        "gids_global_storage_inflight_entry_cycles",
        "gids_global_sq_occupancy_current",
        "gids_global_sq_occupancy_entry_cycles",
        "gids_global_cq_occupancy_current",
        "gids_global_cq_occupancy_entry_cycles",
        "gids_global_cid_occupancy_current",
        "gids_global_cid_occupancy_entry_cycles",
        "gids_global_request_table_current",
        "gids_global_request_table_max",
        "gids_global_request_table_entry_cycles",
        "gids_global_storage_mshr_current",
        "gids_global_storage_mshr_max",
        "gids_global_storage_mshr_entry_cycles",
        "gids_global_dependency_request_cycles",
        "gids_global_ldst_outstanding_current",
        "gids_global_ldst_outstanding_max",
        "gids_global_ldst_outstanding_entry_cycles",
        "gids_global_retained_warps_current",
        "gids_global_retained_warps_max",
        "gids_global_retained_warp_cycles",
        "gids_global_retained_ctas_current",
        "gids_global_retained_ctas_max",
        "gids_global_retained_cta_cycles",
        "gids_global_retained_register_cycles",
        "gids_global_retained_shared_byte_cycles",
        "gids_global_scoreboard_entries_current",
        "gids_global_scoreboard_entries_max",
        "gids_global_scoreboard_entry_cycles",
        "gids_global_cache_metadata_resident_current",
        "gids_global_cache_metadata_resident_max",
        "gids_global_cache_metadata_resident_entry_cycles",
        "gids_global_cache_metadata_busy_current",
        "gids_global_cache_metadata_busy_max",
        "gids_global_cache_metadata_busy_entry_cycles",
        "gids_global_transaction_latency_samples",
        "gids_global_transaction_latency_sum",
        "gids_global_transaction_latency_min",
        "gids_global_transaction_latency_p50",
        "gids_global_transaction_latency_p90",
        "gids_global_transaction_latency_p99",
        "gids_global_transaction_latency_max",
        "analysis_gids_global_transaction_latency_avg",
        "gids_native_hbm_queue_current",
        "gids_native_hbm_queue_max",
        "gids_native_hbm_issue_rejections",
        "gids_native_hbm_capacity_rejections",
        "gids_max_waiters_per_page",
        "gids_total_pending_work_estimate",
        "gids_total_accesses",
        "gids_total_cache_probes",
        "gids_total_hits",
        "gids_total_misses",
        "gids_total_busy_waits",
        "gids_total_queue_full",
        "gids_total_sq_full",
        "gids_total_cq_full",
        "gids_total_cid_full",
        "gids_total_bam_queue_admission_checks",
        "gids_total_bam_sq_admission_blocks",
        "gids_total_bam_cq_admission_blocks",
        "gids_total_bam_cid_admission_blocks",
        "gids_total_bam_queue_admission_wait_events",
        "gids_total_bam_queue_admission_wait_cycles",
        "gids_max_bam_queue_admission_wait_cycles",
        "gids_max_sq_occupancy",
        "gids_max_cq_occupancy",
        "gids_max_cid_occupancy",
        "gids_max_sq_global_occupancy",
        "gids_max_cq_global_occupancy",
        "gids_max_cid_global_occupancy",
        "gids_max_sq_total_occupancy",
        "gids_max_cq_total_occupancy",
        "gids_max_cid_total_occupancy",
        "gids_max_sq_global_total_occupancy",
        "gids_max_cq_global_total_occupancy",
        "gids_max_cid_global_total_occupancy",
        "gids_total_cache_full",
        "gids_total_backend_full",
        "gids_total_evictions",
        "gids_total_dirty_evictions",
        "gids_total_storage_read_requests",
        "gids_total_storage_writeback_requests",
        "gids_total_storage_read_completions",
        "gids_total_storage_writeback_completions",
        "gids_first_storage_completion_cycle",
        "gids_last_storage_completion_cycle",
        "gids_total_writeback_latency_cycles",
        "gids_total_direct_io_read_requests",
        "gids_total_direct_io_write_requests",
        "gids_total_direct_io_completions",
        "gids_first_direct_io_completion_cycle",
        "gids_last_direct_io_completion_cycle",
        "gids_total_direct_io_active_lanes",
        "gids_total_direct_io_max_active_lanes",
        "gids_total_direct_io_logical_producers_started",
        "gids_max_direct_io_producer_residency",
        "gids_total_direct_io_producers_started",
        "gids_total_direct_io_producer_commands_configured",
        "gids_total_direct_io_producer_commands_issued",
        "gids_total_direct_io_producer_quiesce_events",
        "gids_total_direct_io_producer_quiesced_commands",
        "gids_max_direct_io_pending_producers",
        "gids_total_direct_io_producer_refill_attempts",
        "gids_total_direct_io_producer_refill_successes",
        "gids_total_direct_io_queue_binding_events",
        "gids_total_direct_io_queue_binding_reuses",
        "gids_max_direct_io_inflight_commands",
        "gids_total_direct_io_refill_after_completion_events",
        "gids_total_direct_io_refill_after_completion_cycles",
        "gids_max_direct_io_refill_after_completion_cycles",
        "gids_total_direct_io_producer_async_depth_waits",
        "gids_total_direct_io_producer_dispatch_waits",
        "gids_total_direct_io_producer_dormant_wait_events",
        "gids_total_direct_io_producer_dormant_wakeups",
        "gids_total_direct_io_producer_dormant_wait_cycles",
        "gids_total_direct_io_producer_resident_hol_skips",
        "gids_total_direct_io_dormant_producers",
        "gids_max_direct_io_dormant_producers",
        "gids_total_direct_io_producer_control_dep_waits",
        "gids_total_direct_io_producer_control_dep_wait_cycles",
        "gids_total_direct_io_producer_blocked_storage_queue",
        "gids_total_direct_io_producer_blocked_worker_queue",
        "gids_total_direct_io_producer_blocked_sq",
        "gids_total_direct_io_producer_blocked_cq",
        "gids_total_direct_io_producer_blocked_cid",
        "gids_total_direct_io_producer_blocked_invalid",
        "gids_total_direct_io_pending_commands",
        "gids_max_direct_io_pending_commands",
        "gids_total_direct_io_sq_visibility_events",
        "gids_total_direct_io_sq_visibility_cycles",
        "gids_max_direct_io_sq_visibility_cycles",
        "gids_total_direct_io_batch_flushes",
        "gids_total_direct_io_batch_flush_commands",
        "gids_max_direct_io_batch_flush_commands",
        "gids_total_direct_io_poll_groups_created",
        "gids_total_direct_io_poll_groups_completed",
        "gids_total_direct_io_poll_group_commands",
        "gids_total_direct_io_poll_group_barrier_cycles",
        "gids_total_direct_io_poll_group_release_wait_events",
        "gids_total_direct_io_poll_group_release_wait_cycles",
        "gids_max_direct_io_poll_group_release_wait_cycles",
        "gids_total_direct_io_poll_tokens_created",
        "gids_total_direct_io_poll_tokens_completed",
        "gids_total_direct_io_poll_token_group_barrier_wait_cycles",
        "gids_max_direct_io_poll_token_group_barrier_wait_cycles",
        "gids_total_direct_io_poll_token_group_cursor_wait_cycles",
        "gids_max_direct_io_poll_token_group_cursor_wait_cycles",
        "gids_total_direct_io_poll_token_cq_poll_cycles",
        "gids_max_direct_io_poll_token_cq_poll_cycles",
        "gids_total_direct_io_poll_token_cq_dequeue_cycles",
        "gids_max_direct_io_poll_token_cq_dequeue_cycles",
        "gids_total_direct_io_poll_token_cid_release_cycles",
        "gids_max_direct_io_poll_token_cid_release_cycles",
        "gids_total_direct_io_poll_token_release_wait_events",
        "gids_total_direct_io_poll_token_release_wait_cycles",
        "gids_max_direct_io_poll_token_release_wait_cycles",
        "gids_total_direct_io_poll_tokens_pending",
        "gids_total_direct_io_cq_poll_wait_pending",
        "gids_total_direct_io_cq_poll_wait_pending_native_reads",
        "gids_total_direct_io_cq_release_pending",
        "gids_total_direct_io_cq_release_pending_dependencies",
        "gids_total_direct_io_poll_groups_open",
        "gids_total_direct_io_poll_group_release_wait_open",
        "gids_total_storage_issue_pending",
        "gids_total_storage_issue_pending_deferred_sq",
        "gids_total_storage_issue_pending_sq_ticket_not_issued",
        "gids_total_storage_issue_pending_sq_commit_wait",
        "gids_total_storage_issue_pending_sq_commit_done",
        "gids_total_storage_issue_pending_with_deps",
        "gids_total_storage_issue_pending_ready_deps",
        "gids_total_storage_issue_pending_not_ready_deps",
        "gids_total_storage_issue_pending_future_deps",
        "gids_max_storage_issue_pending_age",
        "gids_storage_issue_pending_dependency_kind",
        "gids_storage_issue_pending_dependency_ready_kind",
        "gids_storage_issue_pending_dependency_not_ready_kind",
        "gids_storage_issue_pending_dependency_future_kind",
        "gids_storage_issue_pending_dependency_unissued_kind",
        "gids_storage_issue_pending_dependency_partial_kind",
        "gids_storage_issue_pending_dependency_issued_wait_kind",
        "gids_storage_issue_pending_dependency_issue_after_kind",
        "gids_storage_issue_pending_dependency_dispatch_future_kind",
        "gids_storage_issue_pending_dependency_next_issue_future_kind",
        "gids_storage_issue_queue_selections",
        "gids_direct_io_queue_selections",
        "gids_total_direct_io_burst_precheck_commands",
        "gids_total_direct_io_burst_precheck_blocks",
        "gids_total_direct_io_burst_precheck_blocked_commands",
        "gids_total_transactions_created",
        "gids_total_transactions_completed",
        "gids_total_transactions_inflight",
        "gids_total_transactions_legacy_l2_bridge",
        "gids_total_pre_l2_pseudo_ops",
        "gids_total_cache_slot_replay_requests",
        "gids_total_cache_slot_replay_bytes",
        "gids_total_cache_slot_replay_return_annotations",
        "gids_total_cache_slot_replay_return_chunks",
        "gids_total_cache_slot_replay_return_bytes",
        "gids_total_cross_page_requests",
        "gids_total_cross_page_bytes",
        "gids_total_cache_slot_replay_completions",
        "gids_total_cache_slot_replay_orphan_requests",
        "gids_total_cache_slot_replay_orphan_completions",
        "gids_total_cache_slot_ref_acquires",
        "gids_total_cache_slot_ref_releases",
        "gids_total_shader_replay_tokens_created",
        "gids_total_shader_replay_tokens_issued",
        "gids_total_shader_replay_tokens_completed",
        "gids_total_shader_replay_token_wait_cycles",
        "gids_total_shader_replay_ldst_instructions",
        "gids_total_shader_replay_ldst_issue_cycles",
        "gids_total_shader_replay_ldst_wait_cycles",
        "gids_total_shader_replay_ldst_max_wait_cycles",
        "gids_total_shader_completion_tokens",
        "gids_total_original_mem_fetch_completions",
        "gids_total_normal_l2_mshr_held_cycles_by_gids",
        "gids_total_micro_ops",
        "gids_total_micro_op_cycles",
        "gids_total_micro_op_memory_bytes",
        "gids_total_micro_op_atomic_ops",
        "gids_total_micro_op_issue_cycles",
        "gids_total_micro_op_scoreboard_wait_cycles",
        "gids_total_micro_op_sm_issue_wait_cycles",
        "gids_total_micro_op_max_issue_wait_cycles",
        "gids_micro_op_scoreboard_wait_by_kind",
        "gids_micro_op_sm_wait_by_kind",
        "gids_micro_op_max_issue_wait_by_kind",
        "gids_micro_op_scoreboard_wait_edge_by_kind",
        "gids_total_uop_match_page",
        "gids_total_uop_cache_probe",
        "gids_total_uop_ref_acquire",
        "gids_total_uop_victim_select",
        "gids_total_uop_build_nvme_cmd",
        "gids_total_uop_sq_reserve",
        "gids_total_uop_sq_commit",
        "gids_total_uop_mmio_doorbell",
        "gids_total_uop_cq_poll",
        "gids_total_uop_cq_consume",
        "gids_total_uop_cache_slot_replay",
        "gids_total_uop_ref_release",
        "gids_total_uop_wait",
        "gids_total_hbm_fill_requests",
        "gids_total_hbm_fill_bytes",
        "gids_total_hbm_hit_read_requests",
        "gids_total_hbm_hit_write_requests",
        "gids_total_hbm_hit_read_bytes",
        "gids_total_hbm_hit_write_bytes",
        "gids_total_pcie_mmio_doorbells",
        "gids_total_pcie_mmio_bytes",
        "gids_total_pcie_sqe_fetches",
        "gids_total_pcie_sqe_fetch_bytes",
        "gids_total_pcie_prp_fetches",
        "gids_total_pcie_prp_fetch_bytes",
        "gids_total_pcie_read_dma",
        "gids_total_pcie_read_dma_bytes",
        "gids_total_pcie_write_dma",
        "gids_total_pcie_write_dma_bytes",
        "gids_total_pcie_cqe_writes",
        "gids_total_pcie_cqe_write_bytes",
        "gids_total_pcie_fabric_events",
        "gids_total_pcie_fabric_bytes",
        "gids_total_pcie_fabric_service_cycles",
        "gids_total_pcie_fabric_queue_delay",
        "gids_total_pcie_fabric_max_queue_delay",
        "gids_total_pcie_fabric_g2d_events",
        "gids_total_pcie_fabric_g2d_bytes",
        "gids_total_pcie_fabric_g2d_service_cycles",
        "gids_total_pcie_fabric_g2d_queue_delay",
        "gids_total_pcie_fabric_g2d_max_queue_delay",
        "gids_total_pcie_fabric_d2g_events",
        "gids_total_pcie_fabric_d2g_bytes",
        "gids_total_pcie_fabric_d2g_service_cycles",
        "gids_total_pcie_fabric_d2g_queue_delay",
        "gids_total_pcie_fabric_d2g_max_queue_delay",
        "gids_total_pcie_fabric_mmio_events",
        "gids_total_pcie_fabric_mmio_bytes",
        "gids_total_pcie_fabric_mmio_service_cycles",
        "gids_total_pcie_fabric_mmio_queue_delay",
        "gids_total_pcie_fabric_mmio_max_queue_delay",
        "gids_total_dram_cache_requests",
        "gids_total_dram_cache_hit_requests",
        "gids_total_dram_cache_fill_requests",
        "gids_total_dram_cache_writeback_requests",
        "gids_total_dram_cache_read_bytes",
        "gids_total_dram_cache_write_bytes",
        "gids_total_dram_cache_service_cycles",
        "gids_total_dram_cache_queue_delay_cycles",
        "gids_max_dram_cache_queue_delay",
        "gids_total_dram_cache_full",
        "gids_total_dram_cache_pending",
        "gids_max_dram_cache_pending",
        "gids_total_dram_cache_native_read_requests",
        "gids_total_dram_cache_native_write_requests",
        "gids_total_dram_cache_fill_native_write_requests",
        "gids_total_dram_cache_hit_native_read_requests",
        "gids_total_dram_cache_hit_native_write_requests",
        "gids_total_dram_cache_writeback_native_read_requests",
        "gids_total_dram_cache_native_completions",
        "gids_total_dram_cache_native_rejections",
        "gids_total_metadata_requests",
        "gids_total_metadata_bytes",
        "gids_total_metadata_service_cycles",
        "gids_total_metadata_queue_delay_cycles",
        "gids_max_metadata_queue_delay",
        "gids_total_replacement_scans",
        "gids_total_replacement_second_chances",
        "gids_total_bam_refcount_acquires",
        "gids_total_bam_refcount_releases",
        "gids_total_bam_state_fetch_adds",
        "gids_total_bam_busy_state_polls",
        "gids_total_bam_busy_poll_cycles",
        "gids_total_bam_slot_lock_attempts",
        "gids_total_bam_slot_lock_successes",
        "gids_total_bam_slot_lock_failures",
        "gids_total_bam_victim_refcount_blocked",
        "gids_total_bam_dirty_victim_writebacks",
        "gids_total_bam_tlb_lookups",
        "gids_total_bam_metadata_atomic_ops",
        "gids_total_bam_metadata_atomic_bytes",
        "gids_total_bam_warp_groups",
        "gids_total_bam_warp_leaders",
        "gids_total_bam_warp_coalesced_lanes",
        "gids_total_bam_warp_divergent_groups",
        "gids_total_bam_cache_lock_retries",
        "gids_total_bam_slot_state_reads",
        "gids_total_bam_slot_state_writes",
        "gids_total_bam_clock_hand_updates",
        "gids_total_bam_queue_ticket_fetch_adds",
        "gids_total_bam_queue_lock_acquires",
        "gids_total_bam_queue_lock_retries",
        "gids_total_bam_queue_lock_backoff_cycles",
        "gids_total_bam_queue_lock_max_backoff_cycles",
        "gids_total_bam_cid_ticket_fetch_adds",
        "gids_total_bam_cid_state_fetch_ors",
        "gids_total_bam_cid_state_stores",
        "gids_total_bam_cq_pos_lock_acquires",
        "gids_total_bam_cq_pos_lock_retries",
        "gids_total_bam_cq_pos_lock_backoff_cycles",
        "gids_total_bam_cq_pos_lock_max_backoff_cycles",
        "gids_total_bam_cq_pos_lock_hold_cycles",
        "gids_total_bam_cq_pos_lock_max_hold_cycles",
        "gids_total_bam_prp1_reads",
        "gids_total_bam_prp2_reads",
        "gids_total_bam_prp_table_read_bytes",
        "gids_total_bam_nvm_cmd_headers",
        "gids_total_bam_nvm_cmd_data_ptrs",
        "gids_total_bam_nvm_cmd_rw_blks",
        "gids_total_bam_second_reads",
        "gids_total_bam_pc_q_head_reads",
        "gids_total_bam_pc_q_head_writes",
        "gids_total_bam_pc_q_tail_fetch_adds",
        "gids_total_bam_pc_q_lock_acquires",
        "gids_total_bam_extra_reads_updates",
        "gids_total_control_memory_requests",
        "gids_total_control_memory_read_requests",
        "gids_total_control_memory_write_requests",
        "gids_total_control_memory_bytes",
        "gids_total_control_memory_service_cycles",
        "gids_total_control_memory_queue_delay_cycles",
        "gids_max_control_memory_queue_delay",
        "gids_total_control_memory_full",
        "gids_total_control_memory_pending",
        "gids_max_control_memory_pending",
        "gids_total_control_admission_waiting",
        "gids_total_control_pre_admission",
        "gids_total_control_pre_admission_timed",
        "gids_total_control_live_events",
        "gids_total_control_admission_waits",
        "gids_total_control_admission_promotions",
        "gids_total_control_admission_wait_cycles",
        "gids_max_control_admission_wait_cycles",
        "gids_max_control_admission_waiting",
        "gids_ssd_array_scheduler",
        "gids_ssd_array_submit_attempts",
        "gids_ssd_array_accepted",
        "gids_ssd_array_completed",
        "gids_ssd_array_inflight",
        "gids_ssd_array_max_inflight",
        "gids_ssd_array_invalid_queue",
        "gids_ssd_array_controller_full",
        "gids_ssd_array_nonmonotonic",
        "gids_total_control_native_read_requests",
        "gids_total_control_native_write_requests",
        "gids_total_control_native_completions",
        "gids_total_control_native_rejections",
        "gids_total_control_warp_ordered_events",
        "gids_total_control_warp_issue_wait_cycles",
        "gids_max_control_warp_issue_wait_cycles",
        "gids_total_control_event_scan_cycles",
        "gids_total_control_event_scan_visits",
        "gids_total_control_event_future_skips",
        "gids_total_control_event_blocked_warp_skips",
        "gids_total_control_event_blocked_warp_dormant",
        "gids_total_control_event_blocked_warp_wakeups",
        "gids_total_control_event_issue_wait_skips",
        "gids_total_control_event_retained_ready",
        "gids_total_control_event_erases",
        "gids_total_control_issue_dependency_links",
        "gids_total_control_issue_dependency_wait_events",
        "gids_total_control_issue_dependency_wait_cycles",
        "gids_max_control_issue_dependency_wait_cycles",
        "gids_control_kind_requests",
        "gids_control_kind_bytes",
        "gids_control_kind_chunks",
        "gids_control_kind_native_chunks",
        "gids_control_kind_native_rejections",
        "gids_control_kind_scan_visits",
        "gids_control_kind_issue_wait_skips",
        "gids_control_kind_retained_ready",
        "gids_total_logical_access_requests",
        "gids_total_logical_access_ops",
        "gids_total_logical_access_bytes",
        "gids_total_logical_access_service_cycles",
        "gids_total_logical_access_queue_delay_cycles",
        "gids_max_logical_access_queue_delay",
        "gids_total_storage_unit_ops",
        "gids_total_storage_sched_delay_cycles",
        "gids_total_storage_min_delay_cycles",
        "gids_total_storage_queue_delay_cycles",
        "gids_max_storage_queue_delay",
        "gids_total_swarmio_unit_ops",
        "gids_total_swarmio_sched_delay_cycles",
        "gids_total_swarmio_min_delay_cycles",
        "gids_total_swarmio_queue_delay_cycles",
        "gids_max_swarmio_queue_delay",
        "gids_total_swarmio_service_dispatches",
        "gids_total_swarmio_worker_queue_full",
        "gids_max_swarmio_worker_queue",
        "gids_total_swarmio_commit_queue_full",
        "gids_max_swarmio_commit_queue",
        "gids_total_swarmio_commit_queue_wait_events",
        "gids_total_swarmio_commit_queue_wait_cycles",
        "gids_max_swarmio_commit_queue_wait_cycles",
        "gids_total_swarmio_dispatch_fetches",
        "gids_total_swarmio_dispatch_sqe_fetched",
        "gids_total_swarmio_dispatch_fetch_bytes",
        "gids_max_swarmio_dispatch_batch",
        "gids_total_swarmio_worker_dma_requests",
        "gids_total_swarmio_worker_dma_descs",
        "gids_total_swarmio_worker_dma_batches",
        "gids_total_swarmio_worker_dma_queue_delay_cycles",
        "gids_max_swarmio_worker_dma_queue_delay",
        "gids_total_swarmio_commit_enqueues",
        "gids_total_swarmio_commit_completions",
        "gids_total_swarmio_commit_queue_delay_cycles",
        "gids_max_swarmio_commit_queue_delay",
        "gids_total_sq_doorbells",
        "gids_total_cq_doorbells",
        "gids_total_sq_doorbell_cycles",
        "gids_total_cq_doorbell_cycles",
        "gids_total_cq_poll_attempts",
        "gids_total_cq_poll_hits",
        "gids_total_cq_poll_misses",
        "gids_total_cq_poll_cycles",
        "gids_total_cq_poll_wait_rounds",
        "gids_total_cq_poll_wait_cycles",
        "gids_max_cq_poll_wait_cycles",
        "gids_poll_async_explicit_stages",
        "gids_poll_async_stage_scheduled",
        "gids_poll_async_stage_completed",
        "gids_poll_async_stage_ready_wakeups",
        "gids_total_control_capture_events_elided",
        "gids_control_memory_partitions",
        "gids_control_buffer_alignment",
        "gids_control_kind_target_native_chunks",
        "gids_control_kind_target_native_rejections",
        "gids_total_cq_release_pending",
        "gids_max_cq_release_pending",
        "gids_total_cq_release_events",
        "gids_total_cq_release_completions",
        "gids_total_cq_release_scan_cycles",
        "gids_total_cq_release_scan_visits",
        "gids_total_cq_release_future_skips",
        "gids_total_cq_release_dependency_wait_events",
        "gids_total_cq_release_dependency_wait_cycles",
        "gids_max_cq_release_dependency_wait_cycles",
        "gids_cq_release_dependency_blocked_kind",
        "gids_cq_release_dependency_blocked_not_ready_kind",
        "gids_cq_release_dependency_blocked_future_kind",
        "gids_cq_release_pending_dependency_kind",
        "gids_cq_release_pending_dependency_ready_kind",
        "gids_cq_release_pending_dependency_not_ready_kind",
        "gids_cq_release_pending_dependency_future_kind",
        "gids_cq_release_pending_dependency_unissued_kind",
        "gids_cq_release_pending_dependency_partial_kind",
        "gids_cq_release_pending_dependency_issued_wait_kind",
        "gids_cq_release_pending_dependency_issue_after_kind",
        "gids_cq_release_pending_dependency_dispatch_future_kind",
        "gids_cq_release_pending_dependency_next_issue_future_kind",
        "gids_total_cq_scan_entries",
        "gids_total_cq_scan_rounds",
        "gids_total_cq_phase_mismatches",
        "gids_total_sq_tail_wraps",
        "gids_total_sq_head_wraps",
        "gids_total_cq_tail_wraps",
        "gids_total_cq_head_wraps",
        "gids_total_sq_ticket_wait_cycles",
        "gids_total_sq_ticket_turn_wait_events",
        "gids_max_sq_ticket_turn_wait_cycles",
        "gids_total_sq_resident_ticket_events",
        "gids_total_sq_resident_ticket_wait_events",
        "gids_total_sq_resident_ticket_commits",
        "gids_total_sq_hole_cycles",
        "gids_total_sq_doorbell_batches",
        "gids_total_sq_doorbell_sqe_total",
        "gids_total_sq_completion_holes",
        "gids_total_sq_out_of_order_completions",
        "gids_total_sq_head_advance_total",
        "gids_total_polling_warp_reentries",
        "gids_total_polling_warp_cycles",
        "gids_total_waiting_warp_events",
        "gids_total_cid_allocations",
        "gids_total_cid_releases",
        "gids_total_stall_cycles",
        "gids_max_stall_cycles",
        "gids_accesses_by_partition",
        "gids_hits_by_partition",
        "gids_misses_by_partition",
        "gids_storage_reads_by_partition",
        "gids_storage_writebacks_by_partition",
        "gids_writeback_latency_cycles_by_partition",
        "gids_dram_cache_requests_by_partition",
        "gids_dram_cache_queue_delay_by_partition",
        "gids_control_memory_requests_by_partition",
        "gids_control_native_rejections_by_partition",
        "gids_stall_cycles_by_partition",
    )
    return {key: "" for key in keys}


def extract_gids_partition_stats(stdout: str) -> dict[str, str | int]:
    window_raw: dict[int, dict[str, int]] = {}
    for match in GIDS_STORAGE_WINDOW_STAT_RE.finditer(stdout):
        partition = int(match.group("partition"))
        window_raw[partition] = {
            "storage_window_count": int(match.group("count")),
            "storage_window_bytes": int(match.group("bytes")),
            "storage_window_matched": int(match.group("matched")),
            "storage_window_unmatched": int(match.group("unmatched")),
            "storage_window_reloads": int(match.group("reloads")),
            "storage_window_malformed": int(match.group("malformed")),
        }

    pending_raw: dict[int, dict[str, int]] = {}
    for match in GIDS_PENDING_STAT_RE.finditer(stdout):
        partition = int(match.group("partition"))
        pending_raw[partition] = {
            "valid_pages": int(match.group("valid_pages")),
            "dirty_pages": int(match.group("dirty_pages")),
            "busy_pages": int(match.group("busy_pages")),
            "refcounted_pages": int(match.group("refcounted_pages") or 0),
            "live_page_refs": int(match.group("live_page_refs") or 0),
            "pending_fills": int(match.group("pending_fills")),
            "inflight_storage": int(match.group("inflight_storage")),
            "storage_queue_depth": int(match.group("storage_queue_depth")),
            "max_waiters_per_page": int(
                match.group("max_waiters_per_page") or 0
            ),
        }

    global_resource_stats = {
        "storage_inflight": 0,
        "storage_inflight_max": 0,
        "storage_queue_max": 0,
        "worker_occupancy": 0,
        "worker_occupancy_max": 0,
        "worker_queue_max": 0,
        "commit_occupancy": 0,
        "commit_occupancy_max": 0,
        "commit_queue_max": 0,
        "storage_inflight_entry_cycles": 0,
        "sq_occupancy_current": 0,
        "sq_occupancy_entry_cycles": 0,
        "cq_occupancy_current": 0,
        "cq_occupancy_entry_cycles": 0,
        "cid_occupancy_current": 0,
        "cid_occupancy_entry_cycles": 0,
        "request_table_current": 0,
        "request_table_max": 0,
        "request_table_entry_cycles": 0,
        "dependency_request_cycles": 0,
        "ldst_outstanding_current": 0,
        "ldst_outstanding_max": 0,
        "ldst_outstanding_entry_cycles": 0,
        "retained_warps_current": 0,
        "retained_warps_max": 0,
        "retained_warp_cycles": 0,
        "retained_ctas_current": 0,
        "retained_ctas_max": 0,
        "retained_cta_cycles": 0,
        "retained_register_cycles": 0,
        "retained_shared_byte_cycles": 0,
        "scoreboard_entries_current": 0,
        "scoreboard_entries_max": 0,
        "scoreboard_entry_cycles": 0,
        "cache_metadata_resident_current": 0,
        "cache_metadata_resident_max": 0,
        "cache_metadata_resident_entry_cycles": 0,
        "cache_metadata_busy_current": 0,
        "cache_metadata_busy_max": 0,
        "cache_metadata_busy_entry_cycles": 0,
        "transaction_latency_samples": 0,
        "transaction_latency_sum": 0,
        "transaction_latency_min": 0,
        "transaction_latency_p50": 0,
        "transaction_latency_p90": 0,
        "transaction_latency_p99": 0,
        "transaction_latency_max": 0,
    }
    global_resource_match = GIDS_GLOBAL_RESOURCE_STAT_RE.search(stdout)
    if global_resource_match:
        for key in global_resource_stats:
            global_resource_stats[key] = int(
                global_resource_match.group(key) or 0
            )

    native_hbm_stats = [
        {
            "queue_current": int(match.group("queue_current")),
            "queue_max": int(match.group("queue_max")),
            "issue_rejections": int(match.group("issue_rejections")),
            "capacity_rejections": int(match.group("capacity_rejections")),
        }
        for match in GIDS_NATIVE_HBM_STAT_RE.finditer(stdout)
    ]

    writeback_latency_raw: dict[int, int] = {}
    for match in GIDS_WRITEBACK_LATENCY_RE.finditer(stdout):
        partition = int(match.group("partition"))
        writeback_latency_raw[partition] = int(match.group("cycles"))

    max_waiters_raw: dict[int, int] = {}
    for match in GIDS_MAX_WAITERS_RE.finditer(stdout):
        partition = int(match.group("partition"))
        max_waiters_raw[partition] = int(match.group("waiters"))

    poll_async_raw: dict[int, dict[str, int | list[int]]] = {}
    for match in GIDS_POLL_ASYNC_STAT_RE.finditer(stdout):
        partition = int(match.group("partition"))

        def parse_stage_list(name: str) -> list[int]:
            return [int(item) for item in match.group(name).split(",")]

        poll_async_raw[partition] = {
            "poll_async_explicit_stages": int(match.group("explicit_stages")),
            "poll_async_stage_scheduled": parse_stage_list(
                "stage_scheduled"
            ),
            "poll_async_stage_completed": parse_stage_list(
                "stage_completed"
            ),
            "poll_async_stage_ready_wakeups": parse_stage_list(
                "stage_ready_wakeups"
            ),
            "control_capture_events_elided": int(
                match.group("capture_events_elided")
            ),
        }

    control_admission_raw: dict[int, dict[str, int]] = {}
    for match in GIDS_CONTROL_ADMISSION_STAT_RE.finditer(stdout):
        partition = int(match.group("partition"))
        control_admission_raw[partition] = {
            name: int(match.group(name))
            for name in (
                "depth",
                "pending",
                "max_pending",
                "waiting",
                "pre_admission",
                "timed",
                "live",
                "max_waiting",
                "waits",
                "promotions",
                "wait_cycles",
                "max_wait_cycles",
            )
        }

    ssd_array_stats: dict[str, str | int] = {
        "scheduler": "",
        "attempts": 0,
        "accepted": 0,
        "completed": 0,
        "inflight": 0,
        "max_inflight": 0,
        "invalid_queue": 0,
        "controller_full": 0,
        "nonmonotonic": 0,
    }
    ssd_array_matches = list(GIDS_SSD_ARRAY_STAT_RE.finditer(stdout))
    if ssd_array_matches:
        latest_ssd_array = ssd_array_matches[-1]
        ssd_array_stats["scheduler"] = latest_ssd_array.group("scheduler")
        for name in (
            "attempts",
            "accepted",
            "completed",
            "inflight",
            "max_inflight",
            "invalid_queue",
            "controller_full",
            "nonmonotonic",
        ):
            ssd_array_stats[name] = int(latest_ssd_array.group(name))

    control_target_map_raw: dict[int, dict[str, int | list[int]]] = {}
    for match in GIDS_CONTROL_TARGET_MAP_RE.finditer(stdout):
        partition = int(match.group("partition"))
        control_target_map_raw[partition] = {
            "control_memory_partitions": int(
                match.group("memory_partitions")
            ),
            "control_buffer_alignment": int(
                match.group("buffer_alignment")
            ),
            "control_kind_target_native_chunks": [
                int(item)
                for item in match.group("kind_native_chunks").split(",")
            ],
            "control_kind_target_native_rejections": [
                int(item)
                for item in match.group("kind_native_rejections").split(",")
            ],
        }

    raw: dict[int, dict[str, int]] = {}
    for match in GIDS_PARTITION_STAT_RE.finditer(stdout):
        partition = int(match.group("partition"))
        def group_int(name: str) -> int:
            value = match.group(name)
            return int(value) if value is not None else 0

        def group_int_list(name: str) -> list[int]:
            value = match.group(name)
            if not value:
                return []
            return [int(item) for item in value.split(",") if item]

        raw[partition] = {
            "accesses": int(match.group("accesses")),
            "poll_async_explicit_stages": int(
                poll_async_raw.get(partition, {}).get(
                    "poll_async_explicit_stages", 0
                )
            ),
            "poll_async_stage_scheduled": poll_async_raw.get(
                partition, {}
            ).get("poll_async_stage_scheduled", []),
            "poll_async_stage_completed": poll_async_raw.get(
                partition, {}
            ).get("poll_async_stage_completed", []),
            "poll_async_stage_ready_wakeups": poll_async_raw.get(
                partition, {}
            ).get("poll_async_stage_ready_wakeups", []),
            "control_capture_events_elided": int(
                poll_async_raw.get(partition, {}).get(
                    "control_capture_events_elided", 0
                )
            ),
            "control_admission_depth": control_admission_raw.get(partition, {}).get(
                "depth", 0
            ),
            "control_admission_waiting": control_admission_raw.get(partition, {}).get(
                "waiting", 0
            ),
            "control_pre_admission": control_admission_raw.get(partition, {}).get(
                "pre_admission", 0
            ),
            "control_pre_admission_timed": control_admission_raw.get(partition, {}).get(
                "timed", 0
            ),
            "control_live_events": control_admission_raw.get(partition, {}).get(
                "live", 0
            ),
            "control_admission_max_waiting": control_admission_raw.get(
                partition, {}
            ).get("max_waiting", 0),
            "control_admission_waits": control_admission_raw.get(partition, {}).get(
                "waits", 0
            ),
            "control_admission_promotions": control_admission_raw.get(
                partition, {}
            ).get("promotions", 0),
            "control_admission_wait_cycles": control_admission_raw.get(
                partition, {}
            ).get("wait_cycles", 0),
            "control_admission_max_wait_cycles": control_admission_raw.get(
                partition, {}
            ).get("max_wait_cycles", 0),
            "control_memory_partitions": int(
                control_target_map_raw.get(partition, {}).get(
                    "control_memory_partitions", 0
                )
            ),
            "control_buffer_alignment": int(
                control_target_map_raw.get(partition, {}).get(
                    "control_buffer_alignment", 0
                )
            ),
            "control_kind_target_native_chunks": control_target_map_raw.get(
                partition, {}
            ).get("control_kind_target_native_chunks", []),
            "control_kind_target_native_rejections": (
                control_target_map_raw.get(partition, {}).get(
                    "control_kind_target_native_rejections", []
                )
            ),
            "storage_window_count": window_raw.get(partition, {}).get(
                "storage_window_count", 0
            ),
            "storage_window_bytes": window_raw.get(partition, {}).get(
                "storage_window_bytes", 0
            ),
            "storage_window_matched": window_raw.get(partition, {}).get(
                "storage_window_matched", 0
            ),
            "storage_window_unmatched": window_raw.get(partition, {}).get(
                "storage_window_unmatched", 0
            ),
            "storage_window_reloads": window_raw.get(partition, {}).get(
                "storage_window_reloads", 0
            ),
            "storage_window_malformed": window_raw.get(partition, {}).get(
                "storage_window_malformed", 0
            ),
            "valid_pages": pending_raw.get(partition, {}).get(
                "valid_pages", 0
            ),
            "dirty_pages": pending_raw.get(partition, {}).get(
                "dirty_pages", 0
            ),
            "busy_pages": pending_raw.get(partition, {}).get(
                "busy_pages", 0
            ),
            "pending_fills": pending_raw.get(partition, {}).get(
                "pending_fills", 0
            ),
            "inflight_storage": pending_raw.get(partition, {}).get(
                "inflight_storage", 0
            ),
            "storage_queue_depth": pending_raw.get(partition, {}).get(
                "storage_queue_depth", 0
            ),
            "max_waiters_per_page": max_waiters_raw.get(
                partition,
                pending_raw.get(partition, {}).get("max_waiters_per_page", 0),
            ),
            "cache_probes": int(match.group("cache_probes")),
            "hits": int(match.group("hits")),
            "misses": int(match.group("misses")),
            "busy_waits": int(match.group("busy_waits")),
            "queue_full": int(match.group("queue_full")),
            "sq_full": group_int("sq_full"),
            "cq_full": group_int("cq_full"),
            "cid_full": group_int("cid_full"),
            "bam_queue_admission_checks": group_int(
                "bam_queue_admission_checks"
            ),
            "bam_sq_admission_blocks": group_int(
                "bam_sq_admission_blocks"
            ),
            "bam_cq_admission_blocks": group_int(
                "bam_cq_admission_blocks"
            ),
            "bam_cid_admission_blocks": group_int(
                "bam_cid_admission_blocks"
            ),
            "bam_queue_admission_wait_events": group_int(
                "bam_queue_admission_wait_events"
            ),
            "bam_queue_admission_wait_cycles": group_int(
                "bam_queue_admission_wait_cycles"
            ),
            "bam_queue_admission_wait_max_cycles": group_int(
                "bam_queue_admission_wait_max_cycles"
            ),
            "sq_occupancy_max": group_int("sq_occupancy_max"),
            "cq_occupancy_max": group_int("cq_occupancy_max"),
            "cid_occupancy_max": group_int("cid_occupancy_max"),
            "sq_global_occupancy_max": group_int("sq_global_occupancy_max"),
            "cq_global_occupancy_max": group_int("cq_global_occupancy_max"),
            "cid_global_occupancy_max": group_int("cid_global_occupancy_max"),
            "sq_total_occupancy_max": group_int("sq_total_occupancy_max"),
            "cq_total_occupancy_max": group_int("cq_total_occupancy_max"),
            "cid_total_occupancy_max": group_int("cid_total_occupancy_max"),
            "sq_global_total_occupancy_max": group_int(
                "sq_global_total_occupancy_max"
            ),
            "cq_global_total_occupancy_max": group_int(
                "cq_global_total_occupancy_max"
            ),
            "cid_global_total_occupancy_max": group_int(
                "cid_global_total_occupancy_max"
            ),
            "cache_full": int(match.group("cache_full")),
            "backend_full": int(match.group("backend_full")),
            "evictions": int(match.group("evictions")),
            "dirty_evictions": int(match.group("dirty_evictions")),
            "storage_reads": int(match.group("storage_reads")),
            "storage_writebacks": int(match.group("storage_writebacks")),
            "storage_read_completions": group_int("storage_read_completions"),
            "storage_writeback_completions": group_int(
                "storage_writeback_completions"
            ),
            "storage_first_completion_cycle": group_int(
                "storage_first_completion_cycle"
            ),
            "storage_last_completion_cycle": group_int(
                "storage_last_completion_cycle"
            ),
            "writeback_latency_cycles": group_int("writeback_latency_cycles")
            or writeback_latency_raw.get(partition, 0),
            "direct_io_reads": group_int("direct_io_reads"),
            "direct_io_writes": group_int("direct_io_writes"),
            "direct_io_completions": group_int("direct_io_completions"),
            "direct_io_first_completion_cycle": group_int(
                "direct_io_first_completion_cycle"
            ),
            "direct_io_last_completion_cycle": group_int(
                "direct_io_last_completion_cycle"
            ),
            "direct_io_active_lanes": group_int("direct_io_active_lanes"),
            "direct_io_max_active_lanes": group_int(
                "direct_io_max_active_lanes"
            ),
            "direct_io_logical_producers_started": group_int(
                "direct_io_logical_producers_started"
            ),
            "direct_io_max_producer_residency": group_int(
                "direct_io_max_producer_residency"
            ),
            "direct_io_resident_producers_completed": group_int(
                "direct_io_resident_producers_completed"
            ),
            "direct_io_resident_completion_cycles": group_int(
                "direct_io_resident_completion_cycles"
            ),
            "direct_io_resident_completion_max_cycles": group_int(
                "direct_io_resident_completion_max_cycles"
            ),
            "direct_io_producers_started": group_int(
                "direct_io_producers_started"
            ),
            "direct_io_producer_commands_configured": group_int(
                "direct_io_producer_commands_configured"
            ),
            "direct_io_producer_commands_issued": group_int(
                "direct_io_producer_commands_issued"
            ),
            "direct_io_producer_quiesce_events": group_int(
                "direct_io_producer_quiesce_events"
            ),
            "direct_io_producer_quiesced_commands": group_int(
                "direct_io_producer_quiesced_commands"
            ),
            "direct_io_max_pending_producers": group_int(
                "direct_io_max_pending_producers"
            ),
            "direct_io_producer_refill_attempts": group_int(
                "direct_io_producer_refill_attempts"
            ),
            "direct_io_producer_refill_successes": group_int(
                "direct_io_producer_refill_successes"
            ),
            "direct_io_queue_binding_events": group_int(
                "direct_io_queue_binding_events"
            ),
            "direct_io_queue_binding_reuses": group_int(
                "direct_io_queue_binding_reuses"
            ),
            "direct_io_inflight_commands_max": group_int(
                "direct_io_inflight_commands_max"
            ),
            "direct_io_refill_after_completion_events": group_int(
                "direct_io_refill_after_completion_events"
            ),
            "direct_io_refill_after_completion_cycles": group_int(
                "direct_io_refill_after_completion_cycles"
            ),
            "direct_io_refill_after_completion_max_cycles": group_int(
                "direct_io_refill_after_completion_max_cycles"
            ),
            "direct_io_producer_async_depth_waits": group_int(
                "direct_io_producer_async_depth_waits"
            ),
            "direct_io_producer_dispatch_waits": group_int(
                "direct_io_producer_dispatch_waits"
            ),
            "direct_io_producer_dormant_wait_events": group_int(
                "direct_io_producer_dormant_wait_events"
            ),
            "direct_io_producer_dormant_wakeups": group_int(
                "direct_io_producer_dormant_wakeups"
            ),
            "direct_io_producer_dormant_wait_cycles": group_int(
                "direct_io_producer_dormant_wait_cycles"
            ),
            "direct_io_producer_resident_hol_skips": group_int(
                "direct_io_producer_resident_hol_skips"
            ),
            "direct_io_dormant_producers": group_int(
                "direct_io_dormant_producers"
            ),
            "direct_io_max_dormant_producers": group_int(
                "direct_io_max_dormant_producers"
            ),
            "direct_io_producer_control_dep_waits": group_int(
                "direct_io_producer_control_dep_waits"
            ),
            "direct_io_producer_control_dep_wait_cycles": group_int(
                "direct_io_producer_control_dep_wait_cycles"
            ),
            "direct_io_producer_blocked_storage_queue": group_int(
                "direct_io_producer_blocked_storage_queue"
            ),
            "direct_io_producer_blocked_worker_queue": group_int(
                "direct_io_producer_blocked_worker_queue"
            ),
            "direct_io_producer_blocked_sq": group_int(
                "direct_io_producer_blocked_sq"
            ),
            "direct_io_producer_blocked_cq": group_int(
                "direct_io_producer_blocked_cq"
            ),
            "direct_io_producer_blocked_cid": group_int(
                "direct_io_producer_blocked_cid"
            ),
            "direct_io_producer_blocked_invalid": group_int(
                "direct_io_producer_blocked_invalid"
            ),
            "direct_io_pending_commands": group_int(
                "direct_io_pending_commands"
            ),
            "direct_io_pending_commands_max": group_int(
                "direct_io_pending_commands_max"
            ),
            "direct_io_queue_sample_cycles": group_int(
                "direct_io_queue_sample_cycles"
            ),
            "direct_io_sq_occupancy_sample_sum": group_int(
                "direct_io_sq_occupancy_sample_sum"
            ),
            "direct_io_cq_occupancy_sample_sum": group_int(
                "direct_io_cq_occupancy_sample_sum"
            ),
            "direct_io_cid_occupancy_sample_sum": group_int(
                "direct_io_cid_occupancy_sample_sum"
            ),
            "direct_io_pending_commands_sample_sum": group_int(
                "direct_io_pending_commands_sample_sum"
            ),
            "direct_io_producer_inflight_sample_sum": group_int(
                "direct_io_producer_inflight_sample_sum"
            ),
            "direct_io_sq_visibility_events": group_int(
                "direct_io_sq_visibility_events"
            ),
            "direct_io_sq_visibility_cycles": group_int(
                "direct_io_sq_visibility_cycles"
            ),
            "direct_io_sq_visibility_max_cycles": group_int(
                "direct_io_sq_visibility_max_cycles"
            ),
            "direct_io_batch_flushes": group_int("direct_io_batch_flushes"),
            "direct_io_batch_flush_commands": group_int(
                "direct_io_batch_flush_commands"
            ),
            "direct_io_batch_flush_max_commands": group_int(
                "direct_io_batch_flush_max_commands"
            ),
            "direct_io_poll_groups_created": group_int(
                "direct_io_poll_groups_created"
            ),
            "direct_io_poll_groups_completed": group_int(
                "direct_io_poll_groups_completed"
            ),
            "direct_io_poll_group_commands": group_int(
                "direct_io_poll_group_commands"
            ),
            "direct_io_poll_group_barrier_cycles": group_int(
                "direct_io_poll_group_barrier_cycles"
            ),
            "direct_io_poll_group_release_wait_events": group_int(
                "direct_io_poll_group_release_wait_events"
            ),
            "direct_io_poll_group_release_wait_cycles": group_int(
                "direct_io_poll_group_release_wait_cycles"
            ),
            "direct_io_poll_group_release_wait_max_cycles": group_int(
                "direct_io_poll_group_release_wait_max_cycles"
            ),
            "direct_io_poll_tokens_created": group_int(
                "direct_io_poll_tokens_created"
            ),
            "direct_io_poll_tokens_completed": group_int(
                "direct_io_poll_tokens_completed"
            ),
            "direct_io_poll_token_group_barrier_wait_cycles": group_int(
                "direct_io_poll_token_group_barrier_wait_cycles"
            ),
            "direct_io_poll_token_group_barrier_wait_max_cycles": group_int(
                "direct_io_poll_token_group_barrier_wait_max_cycles"
            ),
            "direct_io_poll_token_group_cursor_wait_cycles": group_int(
                "direct_io_poll_token_group_cursor_wait_cycles"
            ),
            "direct_io_poll_token_group_cursor_wait_max_cycles": group_int(
                "direct_io_poll_token_group_cursor_wait_max_cycles"
            ),
            "direct_io_poll_token_cq_poll_cycles": group_int(
                "direct_io_poll_token_cq_poll_cycles"
            ),
            "direct_io_poll_token_cq_poll_max_cycles": group_int(
                "direct_io_poll_token_cq_poll_max_cycles"
            ),
            "direct_io_poll_token_cq_dequeue_cycles": group_int(
                "direct_io_poll_token_cq_dequeue_cycles"
            ),
            "direct_io_poll_token_cq_dequeue_max_cycles": group_int(
                "direct_io_poll_token_cq_dequeue_max_cycles"
            ),
            "direct_io_poll_token_cid_release_cycles": group_int(
                "direct_io_poll_token_cid_release_cycles"
            ),
            "direct_io_poll_token_cid_release_max_cycles": group_int(
                "direct_io_poll_token_cid_release_max_cycles"
            ),
            "direct_io_poll_token_release_wait_events": group_int(
                "direct_io_poll_token_release_wait_events"
            ),
            "direct_io_poll_token_release_wait_cycles": group_int(
                "direct_io_poll_token_release_wait_cycles"
            ),
            "direct_io_poll_token_release_wait_max_cycles": group_int(
                "direct_io_poll_token_release_wait_max_cycles"
            ),
            "direct_io_poll_tokens_pending": group_int(
                "direct_io_poll_tokens_pending"
            ),
            "direct_io_cq_poll_wait_pending": group_int(
                "direct_io_cq_poll_wait_pending"
            ),
            "direct_io_cq_poll_wait_pending_native_reads": group_int(
                "direct_io_cq_poll_wait_pending_native_reads"
            ),
            "direct_io_cq_release_pending": group_int(
                "direct_io_cq_release_pending"
            ),
            "direct_io_cq_release_pending_dependencies": group_int(
                "direct_io_cq_release_pending_dependencies"
            ),
            "direct_io_poll_groups_open": group_int("direct_io_poll_groups_open"),
            "direct_io_poll_group_release_wait_open": group_int(
                "direct_io_poll_group_release_wait_open"
            ),
            "storage_issue_pending": group_int("storage_issue_pending"),
            "storage_issue_pending_deferred_sq": group_int(
                "storage_issue_pending_deferred_sq"
            ),
            "storage_issue_pending_sq_ticket_not_issued": group_int(
                "storage_issue_pending_sq_ticket_not_issued"
            ),
            "storage_issue_pending_sq_commit_wait": group_int(
                "storage_issue_pending_sq_commit_wait"
            ),
            "storage_issue_pending_sq_commit_done": group_int(
                "storage_issue_pending_sq_commit_done"
            ),
            "storage_issue_pending_with_deps": group_int(
                "storage_issue_pending_with_deps"
            ),
            "storage_issue_pending_ready_deps": group_int(
                "storage_issue_pending_ready_deps"
            ),
            "storage_issue_pending_not_ready_deps": group_int(
                "storage_issue_pending_not_ready_deps"
            ),
            "storage_issue_pending_future_deps": group_int(
                "storage_issue_pending_future_deps"
            ),
            "storage_issue_pending_max_age": group_int(
                "storage_issue_pending_max_age"
            ),
            "storage_issue_pending_dependency_kind": group_int_list(
                "storage_issue_pending_dependency_kind"
            ),
            "storage_issue_pending_dependency_ready_kind": group_int_list(
                "storage_issue_pending_dependency_ready_kind"
            ),
            "storage_issue_pending_dependency_not_ready_kind": group_int_list(
                "storage_issue_pending_dependency_not_ready_kind"
            ),
            "storage_issue_pending_dependency_future_kind": group_int_list(
                "storage_issue_pending_dependency_future_kind"
            ),
            "storage_issue_pending_dependency_unissued_kind": group_int_list(
                "storage_issue_pending_dependency_unissued_kind"
            ),
            "storage_issue_pending_dependency_partial_kind": group_int_list(
                "storage_issue_pending_dependency_partial_kind"
            ),
            "storage_issue_pending_dependency_issued_wait_kind": group_int_list(
                "storage_issue_pending_dependency_issued_wait_kind"
            ),
            "storage_issue_pending_dependency_issue_after_kind": group_int_list(
                "storage_issue_pending_dependency_issue_after_kind"
            ),
            "storage_issue_pending_dependency_dispatch_future_kind": group_int_list(
                "storage_issue_pending_dependency_dispatch_future_kind"
            ),
            "storage_issue_pending_dependency_next_issue_future_kind": group_int_list(
                "storage_issue_pending_dependency_next_issue_future_kind"
            ),
            "storage_issue_queue_selections": group_int_list(
                "storage_issue_queue_selections"
            ),
            "direct_io_queue_selections": group_int_list(
                "direct_io_queue_selections"
            ),
            "direct_io_burst_precheck_commands": group_int(
                "direct_io_burst_precheck_commands"
            ),
            "direct_io_burst_precheck_blocks": group_int(
                "direct_io_burst_precheck_blocks"
            ),
            "direct_io_burst_precheck_blocked_commands": group_int(
                "direct_io_burst_precheck_blocked_commands"
            ),
            "transactions_created": group_int("transactions_created"),
            "transactions_completed": group_int("transactions_completed"),
            "transactions_inflight": group_int("transactions_inflight"),
            "transactions_legacy_l2_bridge": group_int(
                "transactions_legacy_l2_bridge"
            ),
            "pre_l2_pseudo_ops": group_int("pre_l2_pseudo_ops"),
            "cache_slot_replay_requests": group_int(
                "cache_slot_replay_requests"
            ),
            "cache_slot_replay_bytes": group_int("cache_slot_replay_bytes"),
            "cache_slot_replay_return_annotations": group_int(
                "cache_slot_replay_return_annotations"
            ),
            "cache_slot_replay_return_chunks": group_int(
                "cache_slot_replay_return_chunks"
            ),
            "cache_slot_replay_return_bytes": group_int(
                "cache_slot_replay_return_bytes"
            ),
            "cross_page_requests": group_int("cross_page_requests"),
            "cross_page_bytes": group_int("cross_page_bytes"),
            "cache_slot_replay_completions": group_int(
                "cache_slot_replay_completions"
            ),
            "cache_slot_replay_orphan_requests": group_int(
                "cache_slot_replay_orphan_requests"
            ),
            "cache_slot_replay_orphan_completions": group_int(
                "cache_slot_replay_orphan_completions"
            ),
            "cache_slot_ref_acquires": group_int("cache_slot_ref_acquires"),
            "cache_slot_ref_releases": group_int("cache_slot_ref_releases"),
            "cache_slot_l2_invalidation_requests": group_int(
                "cache_slot_l2_invalidation_requests"
            ),
            "cache_slot_l2_invalidation_lines": group_int(
                "cache_slot_l2_invalidation_lines"
            ),
            "cache_slot_l2_invalidation_hits": group_int(
                "cache_slot_l2_invalidation_hits"
            ),
            "shader_replay_tokens_created": group_int(
                "shader_replay_tokens_created"
            ),
            "shader_replay_tokens_issued": group_int(
                "shader_replay_tokens_issued"
            ),
            "shader_replay_tokens_completed": group_int(
                "shader_replay_tokens_completed"
            ),
            "shader_replay_token_wait_cycles": group_int(
                "shader_replay_token_wait_cycles"
            ),
            "shader_replay_ldst_instructions": group_int(
                "shader_replay_ldst_instructions"
            ),
            "shader_replay_ldst_issue_cycles": group_int(
                "shader_replay_ldst_issue_cycles"
            ),
            "shader_replay_ldst_wait_cycles": group_int(
                "shader_replay_ldst_wait_cycles"
            ),
            "shader_replay_ldst_max_wait_cycles": group_int(
                "shader_replay_ldst_max_wait_cycles"
            ),
            "shader_completion_tokens": group_int("shader_completion_tokens"),
            "original_mem_fetch_completions": group_int(
                "original_mem_fetch_completions"
            ),
            "normal_l2_mshr_held_cycles_by_gids": group_int(
                "normal_l2_mshr_held_cycles_by_gids"
            ),
            "micro_ops_total": group_int("micro_ops_total"),
            "micro_op_cycles": group_int("micro_op_cycles"),
            "micro_op_memory_bytes": group_int("micro_op_memory_bytes"),
            "micro_op_atomic_ops": group_int("micro_op_atomic_ops"),
            "micro_op_issue_cycles": group_int("micro_op_issue_cycles"),
            "micro_op_scoreboard_wait_cycles": group_int(
                "micro_op_scoreboard_wait_cycles"
            ),
            "micro_op_sm_issue_wait_cycles": group_int(
                "micro_op_sm_issue_wait_cycles"
            ),
            "micro_op_max_issue_wait_cycles": group_int(
                "micro_op_max_issue_wait_cycles"
            ),
            "micro_op_scoreboard_wait_by_kind": group_int_list(
                "micro_op_scoreboard_wait_by_kind"
            ),
            "micro_op_sm_wait_by_kind": group_int_list(
                "micro_op_sm_wait_by_kind"
            ),
            "micro_op_max_issue_wait_by_kind": group_int_list(
                "micro_op_max_issue_wait_by_kind"
            ),
            "micro_op_scoreboard_wait_edge_by_kind": group_int_list(
                "micro_op_scoreboard_wait_edge_by_kind"
            ),
            "uop_match_page": group_int("uop_match_page"),
            "uop_cache_probe": group_int("uop_cache_probe"),
            "uop_ref_acquire": group_int("uop_ref_acquire"),
            "uop_victim_select": group_int("uop_victim_select"),
            "uop_build_nvme_cmd": group_int("uop_build_nvme_cmd"),
            "uop_sq_reserve": group_int("uop_sq_reserve"),
            "uop_sq_commit": group_int("uop_sq_commit"),
            "uop_mmio_doorbell": group_int("uop_mmio_doorbell"),
            "uop_cq_poll": group_int("uop_cq_poll"),
            "uop_cq_consume": group_int("uop_cq_consume"),
            "uop_cache_slot_replay": group_int("uop_cache_slot_replay"),
            "uop_ref_release": group_int("uop_ref_release"),
            "uop_wait": group_int("uop_wait"),
            "hbm_fills": int(match.group("hbm_fills")),
            "hbm_fill_bytes": int(match.group("hbm_fill_bytes")),
            "hbm_hit_reads": group_int("hbm_hit_reads"),
            "hbm_hit_writes": group_int("hbm_hit_writes"),
            "hbm_hit_read_bytes": group_int("hbm_hit_read_bytes"),
            "hbm_hit_write_bytes": group_int("hbm_hit_write_bytes"),
            "pcie_mmio_doorbells": group_int("pcie_mmio_doorbells"),
            "pcie_mmio_bytes": group_int("pcie_mmio_bytes"),
            "pcie_sqe_fetches": group_int("pcie_sqe_fetches"),
            "pcie_sqe_fetch_bytes": group_int("pcie_sqe_fetch_bytes"),
            "pcie_prp_fetches": group_int("pcie_prp_fetches"),
            "pcie_prp_fetch_bytes": group_int("pcie_prp_fetch_bytes"),
            "pcie_read_dma": group_int("pcie_read_dma"),
            "pcie_read_dma_bytes": group_int("pcie_read_dma_bytes"),
            "pcie_write_dma": group_int("pcie_write_dma"),
            "pcie_write_dma_bytes": group_int("pcie_write_dma_bytes"),
            "pcie_cqe_writes": group_int("pcie_cqe_writes"),
            "pcie_cqe_write_bytes": group_int("pcie_cqe_write_bytes"),
            "pcie_fabric_events": group_int("pcie_fabric_events"),
            "pcie_fabric_bytes": group_int("pcie_fabric_bytes"),
            "pcie_fabric_service_cycles": group_int(
                "pcie_fabric_service_cycles"
            ),
            "pcie_fabric_queue_delay": group_int("pcie_fabric_queue_delay"),
            "pcie_fabric_max_queue_delay": group_int(
                "pcie_fabric_max_queue_delay"
            ),
            "pcie_fabric_g2d_events": group_int("pcie_fabric_g2d_events"),
            "pcie_fabric_g2d_bytes": group_int("pcie_fabric_g2d_bytes"),
            "pcie_fabric_g2d_service_cycles": group_int(
                "pcie_fabric_g2d_service_cycles"
            ),
            "pcie_fabric_g2d_queue_delay": group_int(
                "pcie_fabric_g2d_queue_delay"
            ),
            "pcie_fabric_g2d_max_queue_delay": group_int(
                "pcie_fabric_g2d_max_queue_delay"
            ),
            "pcie_fabric_d2g_events": group_int("pcie_fabric_d2g_events"),
            "pcie_fabric_d2g_bytes": group_int("pcie_fabric_d2g_bytes"),
            "pcie_fabric_d2g_service_cycles": group_int(
                "pcie_fabric_d2g_service_cycles"
            ),
            "pcie_fabric_d2g_queue_delay": group_int(
                "pcie_fabric_d2g_queue_delay"
            ),
            "pcie_fabric_d2g_max_queue_delay": group_int(
                "pcie_fabric_d2g_max_queue_delay"
            ),
            "pcie_fabric_mmio_events": group_int("pcie_fabric_mmio_events"),
            "pcie_fabric_mmio_bytes": group_int("pcie_fabric_mmio_bytes"),
            "pcie_fabric_mmio_service_cycles": group_int(
                "pcie_fabric_mmio_service_cycles"
            ),
            "pcie_fabric_mmio_queue_delay": group_int(
                "pcie_fabric_mmio_queue_delay"
            ),
            "pcie_fabric_mmio_max_queue_delay": group_int(
                "pcie_fabric_mmio_max_queue_delay"
            ),
            "dram_cache_requests": group_int("dram_cache_requests"),
            "dram_cache_hit_requests": group_int("dram_cache_hit_requests"),
            "dram_cache_fill_requests": group_int("dram_cache_fill_requests"),
            "dram_cache_writeback_requests": group_int(
                "dram_cache_writeback_requests"
            ),
            "dram_cache_read_bytes": group_int("dram_cache_read_bytes"),
            "dram_cache_write_bytes": group_int("dram_cache_write_bytes"),
            "dram_cache_service_cycles": group_int(
                "dram_cache_service_cycles"
            ),
            "dram_cache_queue_delay": group_int("dram_cache_queue_delay"),
            "dram_cache_max_queue_delay": group_int(
                "dram_cache_max_queue_delay"
            ),
            "dram_cache_full": group_int("dram_cache_full"),
            "dram_cache_pending": group_int("dram_cache_pending"),
            "dram_cache_max_pending": group_int("dram_cache_max_pending"),
            "dram_cache_native_reads": group_int(
                "dram_cache_native_reads"
            ),
            "dram_cache_native_writes": group_int(
                "dram_cache_native_writes"
            ),
            "dram_cache_fill_native_writes": group_int(
                "dram_cache_fill_native_writes"
            ),
            "dram_cache_hit_native_reads": group_int(
                "dram_cache_hit_native_reads"
            ),
            "dram_cache_hit_native_writes": group_int(
                "dram_cache_hit_native_writes"
            ),
            "dram_cache_writeback_native_reads": group_int(
                "dram_cache_writeback_native_reads"
            ),
            "dram_cache_native_completions": group_int(
                "dram_cache_native_completions"
            ),
            "dram_cache_native_rejections": group_int(
                "dram_cache_native_rejections"
            ),
            "metadata_requests": group_int("metadata_requests"),
            "metadata_bytes": group_int("metadata_bytes"),
            "metadata_service_cycles": group_int(
                "metadata_service_cycles"
            ),
            "metadata_queue_delay": group_int("metadata_queue_delay"),
            "metadata_max_queue_delay": group_int(
                "metadata_max_queue_delay"
            ),
            "replacement_scans": group_int("replacement_scans"),
            "replacement_second_chances": group_int(
                "replacement_second_chances"
            ),
            "bam_refcount_acquires": group_int("bam_refcount_acquires"),
            "bam_refcount_releases": group_int("bam_refcount_releases"),
            "bam_state_fetch_adds": group_int("bam_state_fetch_adds"),
            "bam_busy_state_polls": group_int("bam_busy_state_polls"),
            "bam_busy_poll_cycles": group_int("bam_busy_poll_cycles"),
            "bam_slot_lock_attempts": group_int("bam_slot_lock_attempts"),
            "bam_slot_lock_successes": group_int("bam_slot_lock_successes"),
            "bam_slot_lock_failures": group_int("bam_slot_lock_failures"),
            "bam_victim_refcount_blocked": group_int(
                "bam_victim_refcount_blocked"
            ),
            "bam_dirty_victim_writebacks": group_int(
                "bam_dirty_victim_writebacks"
            ),
            "bam_tlb_lookups": group_int("bam_tlb_lookups"),
            "bam_metadata_atomic_ops": group_int(
                "bam_metadata_atomic_ops"
            ),
            "bam_metadata_atomic_bytes": group_int(
                "bam_metadata_atomic_bytes"
            ),
            "bam_warp_groups": group_int("bam_warp_groups"),
            "bam_warp_leaders": group_int("bam_warp_leaders"),
            "bam_warp_coalesced_lanes": group_int(
                "bam_warp_coalesced_lanes"
            ),
            "bam_warp_divergent_groups": group_int(
                "bam_warp_divergent_groups"
            ),
            "bam_cache_lock_retries": group_int("bam_cache_lock_retries"),
            "bam_slot_state_reads": group_int("bam_slot_state_reads"),
            "bam_slot_state_writes": group_int("bam_slot_state_writes"),
            "bam_clock_hand_updates": group_int("bam_clock_hand_updates"),
            "bam_queue_ticket_fetch_adds": group_int(
                "bam_queue_ticket_fetch_adds"
            ),
            "bam_queue_lock_acquires": group_int(
                "bam_queue_lock_acquires"
            ),
            "bam_queue_lock_retries": group_int("bam_queue_lock_retries"),
            "bam_queue_lock_backoff_cycles": group_int(
                "bam_queue_lock_backoff_cycles"
            ),
            "bam_queue_lock_max_backoff_cycles": group_int(
                "bam_queue_lock_max_backoff_cycles"
            ),
            "bam_cid_ticket_fetch_adds": group_int(
                "bam_cid_ticket_fetch_adds"
            ),
            "bam_cid_state_fetch_ors": group_int(
                "bam_cid_state_fetch_ors"
            ),
            "bam_cid_state_stores": group_int("bam_cid_state_stores"),
            "bam_cq_pos_lock_acquires": group_int(
                "bam_cq_pos_lock_acquires"
            ),
            "bam_cq_pos_lock_retries": group_int(
                "bam_cq_pos_lock_retries"
            ),
            "bam_cq_pos_lock_backoff_cycles": group_int(
                "bam_cq_pos_lock_backoff_cycles"
            ),
            "bam_cq_pos_lock_max_backoff_cycles": group_int(
                "bam_cq_pos_lock_max_backoff_cycles"
            ),
            "bam_cq_pos_lock_hold_cycles": group_int(
                "bam_cq_pos_lock_hold_cycles"
            ),
            "bam_cq_pos_lock_max_hold_cycles": group_int(
                "bam_cq_pos_lock_max_hold_cycles"
            ),
            "bam_prp1_reads": group_int("bam_prp1_reads"),
            "bam_prp2_reads": group_int("bam_prp2_reads"),
            "bam_prp_table_read_bytes": group_int(
                "bam_prp_table_read_bytes"
            ),
            "bam_nvm_cmd_headers": group_int("bam_nvm_cmd_headers"),
            "bam_nvm_cmd_data_ptrs": group_int(
                "bam_nvm_cmd_data_ptrs"
            ),
            "bam_nvm_cmd_rw_blks": group_int("bam_nvm_cmd_rw_blks"),
            "bam_second_reads": group_int("bam_second_reads"),
            "bam_pc_q_head_reads": group_int("bam_pc_q_head_reads"),
            "bam_pc_q_head_writes": group_int("bam_pc_q_head_writes"),
            "bam_pc_q_tail_fetch_adds": group_int(
                "bam_pc_q_tail_fetch_adds"
            ),
            "bam_pc_q_lock_acquires": group_int(
                "bam_pc_q_lock_acquires"
            ),
            "bam_extra_reads_updates": group_int(
                "bam_extra_reads_updates"
            ),
            "control_memory_requests": group_int("control_memory_requests"),
            "control_memory_reads": group_int("control_memory_reads"),
            "control_memory_writes": group_int("control_memory_writes"),
            "control_memory_bytes": group_int("control_memory_bytes"),
            "control_memory_service_cycles": group_int(
                "control_memory_service_cycles"
            ),
            "control_memory_queue_delay": group_int(
                "control_memory_queue_delay"
            ),
            "control_memory_max_queue_delay": group_int(
                "control_memory_max_queue_delay"
            ),
            "control_memory_full": group_int("control_memory_full"),
            "control_memory_pending": group_int("control_memory_pending"),
            "control_memory_max_pending": group_int(
                "control_memory_max_pending"
            ),
            "control_native_reads": group_int("control_native_reads"),
            "control_native_writes": group_int("control_native_writes"),
            "control_native_completions": group_int(
                "control_native_completions"
            ),
            "control_native_rejections": group_int(
                "control_native_rejections"
            ),
            "control_native_target_read_chunks": group_int_list(
                "control_native_target_read_chunks"
            ),
            "control_native_target_write_chunks": group_int_list(
                "control_native_target_write_chunks"
            ),
            "control_native_target_rejections": group_int_list(
                "control_native_target_rejections"
            ),
            "control_warp_ordered_events": group_int(
                "control_warp_ordered_events"
            ),
            "control_warp_issue_wait": group_int(
                "control_warp_issue_wait"
            ),
            "control_warp_max_issue_wait": group_int(
                "control_warp_max_issue_wait"
            ),
            "control_event_scan_cycles": group_int(
                "control_event_scan_cycles"
            ),
            "control_event_scan_visits": group_int(
                "control_event_scan_visits"
            ),
            "control_event_future_skips": group_int(
                "control_event_future_skips"
            ),
            "control_event_blocked_warp_skips": group_int(
                "control_event_blocked_warp_skips"
            ),
            "control_event_blocked_warp_dormant": group_int(
                "control_event_blocked_warp_dormant"
            ),
            "control_event_blocked_warp_wakeups": group_int(
                "control_event_blocked_warp_wakeups"
            ),
            "control_event_issue_wait_skips": group_int(
                "control_event_issue_wait_skips"
            ),
            "control_event_retained_ready": group_int(
                "control_event_retained_ready"
            ),
            "control_event_erases": group_int("control_event_erases"),
            "control_issue_dependency_links": group_int(
                "control_issue_dependency_links"
            ),
            "control_issue_dependency_wait_events": group_int(
                "control_issue_dependency_wait_events"
            ),
            "control_issue_dependency_wait_cycles": group_int(
                "control_issue_dependency_wait_cycles"
            ),
            "control_issue_dependency_max_wait_cycles": group_int(
                "control_issue_dependency_max_wait_cycles"
            ),
            "control_kind_requests": group_int_list("control_kind_requests"),
            "control_kind_bytes": group_int_list("control_kind_bytes"),
            "control_kind_chunks": group_int_list("control_kind_chunks"),
            "control_kind_native_chunks": group_int_list(
                "control_kind_native_chunks"
            ),
            "control_kind_native_rejections": group_int_list(
                "control_kind_native_rejections"
            ),
            "control_kind_scan_visits": group_int_list(
                "control_kind_scan_visits"
            ),
            "control_kind_issue_wait_skips": group_int_list(
                "control_kind_issue_wait_skips"
            ),
            "control_kind_retained_ready": group_int_list(
                "control_kind_retained_ready"
            ),
            "logical_access_requests": group_int("logical_access_requests"),
            "logical_access_ops": group_int("logical_access_ops"),
            "logical_access_bytes": group_int("logical_access_bytes"),
            "logical_access_service_cycles": group_int(
                "logical_access_service_cycles"
            ),
            "logical_access_queue_delay": group_int(
                "logical_access_queue_delay"
            ),
            "logical_access_max_queue_delay": group_int(
                "logical_access_max_queue_delay"
            ),
            "storage_unit_ops": group_int("storage_unit_ops"),
            "storage_sched_delay": group_int("storage_sched_delay"),
            "storage_min_delay": group_int("storage_min_delay"),
            "storage_queue_delay": group_int("storage_queue_delay"),
            "storage_max_queue_delay": group_int("storage_max_queue_delay"),
            "swarmio_unit_ops": group_int("swarmio_unit_ops"),
            "swarmio_sched_delay": group_int("swarmio_sched_delay"),
            "swarmio_min_delay": group_int("swarmio_min_delay"),
            "swarmio_queue_delay": group_int("swarmio_queue_delay"),
            "swarmio_max_queue_delay": group_int("swarmio_max_queue_delay"),
            "swarmio_service_dispatches": group_int(
                "swarmio_service_dispatches"
            ),
            "swarmio_worker_queue_full": group_int(
                "swarmio_worker_queue_full"
            ),
            "swarmio_worker_queue_max": group_int(
                "swarmio_worker_queue_max"
            ),
            "swarmio_commit_queue_full": group_int(
                "swarmio_commit_queue_full"
            ),
            "swarmio_commit_queue_max": group_int(
                "swarmio_commit_queue_max"
            ),
            "swarmio_commit_queue_wait_events": group_int(
                "swarmio_commit_queue_wait_events"
            ),
            "swarmio_commit_queue_wait_cycles": group_int(
                "swarmio_commit_queue_wait_cycles"
            ),
            "swarmio_commit_queue_wait_max_cycles": group_int(
                "swarmio_commit_queue_wait_max_cycles"
            ),
            "swarmio_dispatch_fetches": group_int(
                "swarmio_dispatch_fetches"
            ),
            "swarmio_dispatch_sqe_fetched": group_int(
                "swarmio_dispatch_sqe_fetched"
            ),
            "swarmio_dispatch_fetch_bytes": group_int(
                "swarmio_dispatch_fetch_bytes"
            ),
            "swarmio_dispatch_max_batch": group_int(
                "swarmio_dispatch_max_batch"
            ),
            "swarmio_worker_dma_requests": group_int(
                "swarmio_worker_dma_requests"
            ),
            "swarmio_worker_dma_descs": group_int(
                "swarmio_worker_dma_descs"
            ),
            "swarmio_worker_dma_batches": group_int(
                "swarmio_worker_dma_batches"
            ),
            "swarmio_worker_dma_queue_delay": group_int(
                "swarmio_worker_dma_queue_delay"
            ),
            "swarmio_worker_dma_max_queue_delay": group_int(
                "swarmio_worker_dma_max_queue_delay"
            ),
            "swarmio_commit_enqueues": group_int("swarmio_commit_enqueues"),
            "swarmio_commit_completions": group_int(
                "swarmio_commit_completions"
            ),
            "swarmio_commit_queue_delay": group_int(
                "swarmio_commit_queue_delay"
            ),
            "swarmio_commit_max_queue_delay": group_int(
                "swarmio_commit_max_queue_delay"
            ),
            "sq_doorbells": group_int("sq_doorbells"),
            "cq_doorbells": group_int("cq_doorbells"),
            "sq_doorbell_cycles": group_int("sq_doorbell_cycles"),
            "cq_doorbell_cycles": group_int("cq_doorbell_cycles"),
            "cq_poll_attempts": group_int("cq_poll_attempts"),
            "cq_poll_hits": group_int("cq_poll_hits"),
            "cq_poll_misses": group_int("cq_poll_misses"),
            "cq_poll_cycles": group_int("cq_poll_cycles"),
            "cq_poll_wait_rounds": group_int("cq_poll_wait_rounds"),
            "cq_poll_wait_cycles": group_int("cq_poll_wait_cycles"),
            "cq_poll_wait_max_cycles": group_int("cq_poll_wait_max_cycles"),
            "cq_poll_wait_scan_cycles": group_int("cq_poll_wait_scan_cycles"),
            "cq_poll_wait_scan_visits": group_int("cq_poll_wait_scan_visits"),
            "cq_poll_wait_native_sleep_events": group_int(
                "cq_poll_wait_native_sleep_events"
            ),
            "cq_release_pending": group_int("cq_release_pending"),
            "cq_release_max_pending": group_int("cq_release_max_pending"),
            "cq_release_events": group_int("cq_release_events"),
            "cq_release_completions": group_int("cq_release_completions"),
            "cq_release_scan_cycles": group_int("cq_release_scan_cycles"),
            "cq_release_scan_visits": group_int("cq_release_scan_visits"),
            "cq_release_future_skips": group_int("cq_release_future_skips"),
            "cq_release_dependency_wait_events": group_int(
                "cq_release_dependency_wait_events"
            ),
            "cq_release_dependency_wait_cycles": group_int(
                "cq_release_dependency_wait_cycles"
            ),
            "cq_release_dependency_max_wait_cycles": group_int(
                "cq_release_dependency_max_wait_cycles"
            ),
            "cq_release_dependency_blocked_kind": group_int_list(
                "cq_release_dependency_blocked_kind"
            ),
            "cq_release_dependency_blocked_not_ready_kind": group_int_list(
                "cq_release_dependency_blocked_not_ready_kind"
            ),
            "cq_release_dependency_blocked_future_kind": group_int_list(
                "cq_release_dependency_blocked_future_kind"
            ),
            "cq_release_pending_dependency_kind": group_int_list(
                "cq_release_pending_dependency_kind"
            ),
            "cq_release_pending_dependency_ready_kind": group_int_list(
                "cq_release_pending_dependency_ready_kind"
            ),
            "cq_release_pending_dependency_not_ready_kind": group_int_list(
                "cq_release_pending_dependency_not_ready_kind"
            ),
            "cq_release_pending_dependency_future_kind": group_int_list(
                "cq_release_pending_dependency_future_kind"
            ),
            "cq_release_pending_dependency_unissued_kind": group_int_list(
                "cq_release_pending_dependency_unissued_kind"
            ),
            "cq_release_pending_dependency_partial_kind": group_int_list(
                "cq_release_pending_dependency_partial_kind"
            ),
            "cq_release_pending_dependency_issued_wait_kind": group_int_list(
                "cq_release_pending_dependency_issued_wait_kind"
            ),
            "cq_release_pending_dependency_issue_after_kind": group_int_list(
                "cq_release_pending_dependency_issue_after_kind"
            ),
            "cq_release_pending_dependency_dispatch_future_kind": group_int_list(
                "cq_release_pending_dependency_dispatch_future_kind"
            ),
            "cq_release_pending_dependency_next_issue_future_kind": group_int_list(
                "cq_release_pending_dependency_next_issue_future_kind"
            ),
            "cq_scan_entries": group_int("cq_scan_entries"),
            "cq_scan_rounds": group_int("cq_scan_rounds"),
            "cq_phase_mismatches": group_int("cq_phase_mismatches"),
            "sq_tail_wraps": group_int("sq_tail_wraps"),
            "sq_head_wraps": group_int("sq_head_wraps"),
            "cq_tail_wraps": group_int("cq_tail_wraps"),
            "cq_head_wraps": group_int("cq_head_wraps"),
            "sq_ticket_wait_cycles": group_int("sq_ticket_wait_cycles"),
            "sq_ticket_turn_wait_events": group_int("sq_ticket_turn_wait_events"),
            "sq_ticket_turn_wait_max_cycles": group_int(
                "sq_ticket_turn_wait_max_cycles"
            ),
            "sq_resident_ticket_events": group_int("sq_resident_ticket_events"),
            "sq_resident_ticket_wait_events": group_int(
                "sq_resident_ticket_wait_events"
            ),
            "sq_resident_ticket_commits": group_int(
                "sq_resident_ticket_commits"
            ),
            "sq_hole_cycles": group_int("sq_hole_cycles"),
            "sq_doorbell_batches": group_int("sq_doorbell_batches"),
            "sq_doorbell_sqe_total": group_int("sq_doorbell_sqe_total"),
            "sq_completion_holes": group_int("sq_completion_holes"),
            "sq_out_of_order_completions": group_int(
                "sq_out_of_order_completions"
            ),
            "sq_head_advance_total": group_int("sq_head_advance_total"),
            "polling_warp_reentries": group_int("polling_warp_reentries"),
            "polling_warp_cycles": group_int("polling_warp_cycles"),
            "waiting_warp_events": group_int("waiting_warp_events"),
            "cid_allocations": group_int("cid_allocations"),
            "cid_releases": group_int("cid_releases"),
            "stall_cycles": int(match.group("stall_cycles")),
            "max_stall_cycles": int(match.group("max_stall_cycles")),
        }

    if not raw:
        return empty_gids_stats()

    partition_count = max(raw) + 1

    def by_partition(key: str) -> list[int]:
        return [
            raw.get(partition, {}).get(key, 0)
            for partition in range(partition_count)
        ]

    def summed_list(key: str) -> list[int]:
        result: list[int] = []
        for partition in range(partition_count):
            values = raw.get(partition, {}).get(key, [])
            if not isinstance(values, list):
                continue
            if len(result) < len(values):
                result.extend([0] * (len(values) - len(result)))
            for index, value in enumerate(values):
                result[index] += value
        return result

    def maxed_list(key: str) -> list[int]:
        result: list[int] = []
        for partition in range(partition_count):
            values = raw.get(partition, {}).get(key, [])
            if not isinstance(values, list):
                continue
            if len(result) < len(values):
                result.extend([0] * (len(values) - len(result)))
            for index, value in enumerate(values):
                result[index] = max(result[index], value)
        return result

    accesses_by_partition = by_partition("accesses")
    cache_probes_by_partition = by_partition("cache_probes")
    hits_by_partition = by_partition("hits")
    misses_by_partition = by_partition("misses")
    storage_reads_by_partition = by_partition("storage_reads")
    storage_writebacks_by_partition = by_partition("storage_writebacks")
    storage_read_completions_by_partition = by_partition("storage_read_completions")
    storage_writeback_completions_by_partition = by_partition(
        "storage_writeback_completions"
    )
    storage_first_completion_cycle_by_partition = by_partition(
        "storage_first_completion_cycle"
    )
    storage_last_completion_cycle_by_partition = by_partition(
        "storage_last_completion_cycle"
    )
    writeback_latency_cycles_by_partition = by_partition("writeback_latency_cycles")
    direct_io_reads_by_partition = by_partition("direct_io_reads")
    direct_io_writes_by_partition = by_partition("direct_io_writes")
    direct_io_completions_by_partition = by_partition("direct_io_completions")
    direct_io_first_completion_cycle_by_partition = by_partition(
        "direct_io_first_completion_cycle"
    )
    direct_io_last_completion_cycle_by_partition = by_partition(
        "direct_io_last_completion_cycle"
    )
    direct_io_active_lanes_by_partition = by_partition("direct_io_active_lanes")
    direct_io_max_active_lanes_by_partition = by_partition(
        "direct_io_max_active_lanes"
    )
    direct_io_logical_producers_started_by_partition = by_partition(
        "direct_io_logical_producers_started"
    )
    direct_io_max_producer_residency_by_partition = by_partition(
        "direct_io_max_producer_residency"
    )
    direct_io_resident_producers_completed_by_partition = by_partition(
        "direct_io_resident_producers_completed"
    )
    direct_io_resident_completion_cycles_by_partition = by_partition(
        "direct_io_resident_completion_cycles"
    )
    direct_io_resident_completion_max_cycles_by_partition = by_partition(
        "direct_io_resident_completion_max_cycles"
    )
    direct_io_producers_started_by_partition = by_partition(
        "direct_io_producers_started"
    )
    direct_io_producer_commands_configured_by_partition = by_partition(
        "direct_io_producer_commands_configured"
    )
    direct_io_producer_commands_issued_by_partition = by_partition(
        "direct_io_producer_commands_issued"
    )
    direct_io_producer_quiesce_events_by_partition = by_partition(
        "direct_io_producer_quiesce_events"
    )
    direct_io_producer_quiesced_commands_by_partition = by_partition(
        "direct_io_producer_quiesced_commands"
    )
    direct_io_max_pending_producers_by_partition = by_partition(
        "direct_io_max_pending_producers"
    )
    direct_io_producer_refill_attempts_by_partition = by_partition(
        "direct_io_producer_refill_attempts"
    )
    direct_io_producer_refill_successes_by_partition = by_partition(
        "direct_io_producer_refill_successes"
    )
    direct_io_queue_binding_events_by_partition = by_partition(
        "direct_io_queue_binding_events"
    )
    direct_io_queue_binding_reuses_by_partition = by_partition(
        "direct_io_queue_binding_reuses"
    )
    direct_io_producer_async_depth_waits_by_partition = by_partition(
        "direct_io_producer_async_depth_waits"
    )
    direct_io_producer_dispatch_waits_by_partition = by_partition(
        "direct_io_producer_dispatch_waits"
    )
    direct_io_producer_dormant_wait_events_by_partition = by_partition(
        "direct_io_producer_dormant_wait_events"
    )
    direct_io_producer_dormant_wakeups_by_partition = by_partition(
        "direct_io_producer_dormant_wakeups"
    )
    direct_io_producer_dormant_wait_cycles_by_partition = by_partition(
        "direct_io_producer_dormant_wait_cycles"
    )
    direct_io_producer_resident_hol_skips_by_partition = by_partition(
        "direct_io_producer_resident_hol_skips"
    )
    direct_io_dormant_producers_by_partition = by_partition(
        "direct_io_dormant_producers"
    )
    direct_io_max_dormant_producers_by_partition = by_partition(
        "direct_io_max_dormant_producers"
    )
    direct_io_producer_control_dep_waits_by_partition = by_partition(
        "direct_io_producer_control_dep_waits"
    )
    direct_io_producer_control_dep_wait_cycles_by_partition = by_partition(
        "direct_io_producer_control_dep_wait_cycles"
    )
    direct_io_producer_blocked_storage_queue_by_partition = by_partition(
        "direct_io_producer_blocked_storage_queue"
    )
    direct_io_producer_blocked_worker_queue_by_partition = by_partition(
        "direct_io_producer_blocked_worker_queue"
    )
    direct_io_producer_blocked_sq_by_partition = by_partition(
        "direct_io_producer_blocked_sq"
    )
    direct_io_producer_blocked_cq_by_partition = by_partition(
        "direct_io_producer_blocked_cq"
    )
    direct_io_producer_blocked_cid_by_partition = by_partition(
        "direct_io_producer_blocked_cid"
    )
    direct_io_producer_blocked_invalid_by_partition = by_partition(
        "direct_io_producer_blocked_invalid"
    )
    direct_io_pending_commands_by_partition = by_partition(
        "direct_io_pending_commands"
    )
    direct_io_pending_commands_max_by_partition = by_partition(
        "direct_io_pending_commands_max"
    )
    direct_io_queue_sample_cycles_by_partition = by_partition(
        "direct_io_queue_sample_cycles"
    )
    direct_io_sq_occupancy_sample_sum_by_partition = by_partition(
        "direct_io_sq_occupancy_sample_sum"
    )
    direct_io_cq_occupancy_sample_sum_by_partition = by_partition(
        "direct_io_cq_occupancy_sample_sum"
    )
    direct_io_cid_occupancy_sample_sum_by_partition = by_partition(
        "direct_io_cid_occupancy_sample_sum"
    )
    direct_io_pending_commands_sample_sum_by_partition = by_partition(
        "direct_io_pending_commands_sample_sum"
    )
    direct_io_producer_inflight_sample_sum_by_partition = by_partition(
        "direct_io_producer_inflight_sample_sum"
    )
    direct_io_sq_visibility_events_by_partition = by_partition(
        "direct_io_sq_visibility_events"
    )
    direct_io_sq_visibility_cycles_by_partition = by_partition(
        "direct_io_sq_visibility_cycles"
    )
    direct_io_sq_visibility_max_cycles_by_partition = by_partition(
        "direct_io_sq_visibility_max_cycles"
    )
    direct_io_poll_groups_created_by_partition = by_partition(
        "direct_io_poll_groups_created"
    )
    direct_io_poll_groups_completed_by_partition = by_partition(
        "direct_io_poll_groups_completed"
    )
    direct_io_poll_group_commands_by_partition = by_partition(
        "direct_io_poll_group_commands"
    )
    direct_io_poll_group_barrier_cycles_by_partition = by_partition(
        "direct_io_poll_group_barrier_cycles"
    )
    direct_io_poll_group_release_wait_events_by_partition = by_partition(
        "direct_io_poll_group_release_wait_events"
    )
    direct_io_poll_group_release_wait_cycles_by_partition = by_partition(
        "direct_io_poll_group_release_wait_cycles"
    )
    direct_io_poll_group_release_wait_max_cycles_by_partition = by_partition(
        "direct_io_poll_group_release_wait_max_cycles"
    )
    direct_io_poll_tokens_created_by_partition = by_partition(
        "direct_io_poll_tokens_created"
    )
    direct_io_poll_tokens_completed_by_partition = by_partition(
        "direct_io_poll_tokens_completed"
    )
    direct_io_poll_token_group_barrier_wait_cycles_by_partition = by_partition(
        "direct_io_poll_token_group_barrier_wait_cycles"
    )
    direct_io_poll_token_group_barrier_wait_max_cycles_by_partition = by_partition(
        "direct_io_poll_token_group_barrier_wait_max_cycles"
    )
    direct_io_poll_token_group_cursor_wait_cycles_by_partition = by_partition(
        "direct_io_poll_token_group_cursor_wait_cycles"
    )
    direct_io_poll_token_group_cursor_wait_max_cycles_by_partition = by_partition(
        "direct_io_poll_token_group_cursor_wait_max_cycles"
    )
    direct_io_poll_token_cq_poll_cycles_by_partition = by_partition(
        "direct_io_poll_token_cq_poll_cycles"
    )
    direct_io_poll_token_cq_poll_max_cycles_by_partition = by_partition(
        "direct_io_poll_token_cq_poll_max_cycles"
    )
    direct_io_poll_token_cq_dequeue_cycles_by_partition = by_partition(
        "direct_io_poll_token_cq_dequeue_cycles"
    )
    direct_io_poll_token_cq_dequeue_max_cycles_by_partition = by_partition(
        "direct_io_poll_token_cq_dequeue_max_cycles"
    )
    direct_io_poll_token_cid_release_cycles_by_partition = by_partition(
        "direct_io_poll_token_cid_release_cycles"
    )
    direct_io_poll_token_cid_release_max_cycles_by_partition = by_partition(
        "direct_io_poll_token_cid_release_max_cycles"
    )
    direct_io_poll_token_release_wait_events_by_partition = by_partition(
        "direct_io_poll_token_release_wait_events"
    )
    direct_io_poll_token_release_wait_cycles_by_partition = by_partition(
        "direct_io_poll_token_release_wait_cycles"
    )
    direct_io_poll_token_release_wait_max_cycles_by_partition = by_partition(
        "direct_io_poll_token_release_wait_max_cycles"
    )
    direct_io_burst_precheck_commands_by_partition = by_partition(
        "direct_io_burst_precheck_commands"
    )
    direct_io_burst_precheck_blocks_by_partition = by_partition(
        "direct_io_burst_precheck_blocks"
    )
    direct_io_burst_precheck_blocked_commands_by_partition = by_partition(
        "direct_io_burst_precheck_blocked_commands"
    )
    transactions_created_by_partition = by_partition("transactions_created")
    transactions_completed_by_partition = by_partition("transactions_completed")
    transactions_inflight_by_partition = by_partition("transactions_inflight")
    transactions_legacy_l2_bridge_by_partition = by_partition(
        "transactions_legacy_l2_bridge"
    )
    pre_l2_pseudo_ops_by_partition = by_partition("pre_l2_pseudo_ops")
    cache_slot_replay_requests_by_partition = by_partition(
        "cache_slot_replay_requests"
    )
    cache_slot_replay_bytes_by_partition = by_partition("cache_slot_replay_bytes")
    cache_slot_replay_return_annotations_by_partition = by_partition(
        "cache_slot_replay_return_annotations"
    )
    cache_slot_replay_return_chunks_by_partition = by_partition(
        "cache_slot_replay_return_chunks"
    )
    cache_slot_replay_return_bytes_by_partition = by_partition(
        "cache_slot_replay_return_bytes"
    )
    cache_slot_replay_completions_by_partition = by_partition(
        "cache_slot_replay_completions"
    )
    cache_slot_replay_orphan_requests_by_partition = by_partition(
        "cache_slot_replay_orphan_requests"
    )
    cache_slot_replay_orphan_completions_by_partition = by_partition(
        "cache_slot_replay_orphan_completions"
    )
    shader_completion_tokens_by_partition = by_partition(
        "shader_completion_tokens"
    )
    original_mem_fetch_completions_by_partition = by_partition(
        "original_mem_fetch_completions"
    )
    normal_l2_mshr_held_cycles_by_partition = by_partition(
        "normal_l2_mshr_held_cycles_by_gids"
    )
    dram_cache_requests_by_partition = by_partition("dram_cache_requests")
    dram_cache_queue_delay_by_partition = by_partition("dram_cache_queue_delay")
    control_memory_requests_by_partition = by_partition("control_memory_requests")
    control_native_rejections_by_partition = by_partition(
        "control_native_rejections"
    )
    metadata_queue_delay_by_partition = by_partition("metadata_queue_delay")
    stall_cycles_by_partition = by_partition("stall_cycles")

    total_accesses = sum(accesses_by_partition)
    total_hits = sum(hits_by_partition)
    total_cache_probes = sum(cache_probes_by_partition)
    def min_nonzero(values: list[int]) -> int:
        nonzero = [value for value in values if value > 0]
        return min(nonzero) if nonzero else 0

    return {
        "gids_active_partitions": sum(1 for value in accesses_by_partition if value > 0),
        "gids_hit_rate": format_float(total_hits / total_cache_probes)
        if total_cache_probes
        else "",
        "gids_storage_window_count": max(
            by_partition("storage_window_count")
        ),
        "gids_storage_window_bytes": max(
            by_partition("storage_window_bytes")
        ),
        "gids_storage_window_matched_accesses": sum(
            by_partition("storage_window_matched")
        ),
        "gids_storage_window_unmatched_accesses": sum(
            by_partition("storage_window_unmatched")
        ),
        "gids_storage_window_reload_count": max(
            by_partition("storage_window_reloads")
        ),
        "gids_storage_window_malformed_lines": max(
            by_partition("storage_window_malformed")
        ),
        "gids_total_valid_pages": sum(by_partition("valid_pages")),
        "gids_total_dirty_pages": sum(by_partition("dirty_pages")),
        "gids_total_busy_pages": sum(by_partition("busy_pages")),
        "gids_total_refcounted_pages": sum(by_partition("refcounted_pages")),
        "gids_total_live_page_refs": sum(by_partition("live_page_refs")),
        "gids_total_pending_fills": sum(by_partition("pending_fills")),
        "gids_total_inflight_storage": sum(
            by_partition("inflight_storage")
        ),
        "gids_max_storage_queue_depth": max(
            by_partition("storage_queue_depth")
        ),
        "gids_global_storage_inflight": global_resource_stats[
            "storage_inflight"
        ],
        "gids_global_storage_inflight_max": global_resource_stats[
            "storage_inflight_max"
        ],
        "gids_global_storage_queue_max": global_resource_stats[
            "storage_queue_max"
        ],
        "gids_global_worker_occupancy": global_resource_stats[
            "worker_occupancy"
        ],
        "gids_global_worker_occupancy_max": global_resource_stats[
            "worker_occupancy_max"
        ],
        "gids_global_worker_queue_max": global_resource_stats[
            "worker_queue_max"
        ],
        "gids_global_commit_occupancy": global_resource_stats[
            "commit_occupancy"
        ],
        "gids_global_commit_occupancy_max": global_resource_stats[
            "commit_occupancy_max"
        ],
        "gids_global_commit_queue_max": global_resource_stats[
            "commit_queue_max"
        ],
        "gids_global_storage_inflight_entry_cycles": global_resource_stats[
            "storage_inflight_entry_cycles"
        ],
        "gids_global_sq_occupancy_current": global_resource_stats[
            "sq_occupancy_current"
        ],
        "gids_global_sq_occupancy_entry_cycles": global_resource_stats[
            "sq_occupancy_entry_cycles"
        ],
        "gids_global_cq_occupancy_current": global_resource_stats[
            "cq_occupancy_current"
        ],
        "gids_global_cq_occupancy_entry_cycles": global_resource_stats[
            "cq_occupancy_entry_cycles"
        ],
        "gids_global_cid_occupancy_current": global_resource_stats[
            "cid_occupancy_current"
        ],
        "gids_global_cid_occupancy_entry_cycles": global_resource_stats[
            "cid_occupancy_entry_cycles"
        ],
        "gids_global_request_table_current": global_resource_stats[
            "request_table_current"
        ],
        "gids_global_request_table_max": global_resource_stats[
            "request_table_max"
        ],
        "gids_global_request_table_entry_cycles": global_resource_stats[
            "request_table_entry_cycles"
        ],
        "gids_global_storage_mshr_current": global_resource_stats[
            "request_table_current"
        ],
        "gids_global_storage_mshr_max": global_resource_stats[
            "request_table_max"
        ],
        "gids_global_storage_mshr_entry_cycles": global_resource_stats[
            "request_table_entry_cycles"
        ],
        "gids_global_dependency_request_cycles": global_resource_stats[
            "dependency_request_cycles"
        ],
        "gids_global_ldst_outstanding_current": global_resource_stats[
            "ldst_outstanding_current"
        ],
        "gids_global_ldst_outstanding_max": global_resource_stats[
            "ldst_outstanding_max"
        ],
        "gids_global_ldst_outstanding_entry_cycles": global_resource_stats[
            "ldst_outstanding_entry_cycles"
        ],
        "gids_global_retained_warps_current": global_resource_stats[
            "retained_warps_current"
        ],
        "gids_global_retained_warps_max": global_resource_stats[
            "retained_warps_max"
        ],
        "gids_global_retained_warp_cycles": global_resource_stats[
            "retained_warp_cycles"
        ],
        "gids_global_retained_ctas_current": global_resource_stats[
            "retained_ctas_current"
        ],
        "gids_global_retained_ctas_max": global_resource_stats[
            "retained_ctas_max"
        ],
        "gids_global_retained_cta_cycles": global_resource_stats[
            "retained_cta_cycles"
        ],
        "gids_global_retained_register_cycles": global_resource_stats[
            "retained_register_cycles"
        ],
        "gids_global_retained_shared_byte_cycles": global_resource_stats[
            "retained_shared_byte_cycles"
        ],
        "gids_global_scoreboard_entries_current": global_resource_stats[
            "scoreboard_entries_current"
        ],
        "gids_global_scoreboard_entries_max": global_resource_stats[
            "scoreboard_entries_max"
        ],
        "gids_global_scoreboard_entry_cycles": global_resource_stats[
            "scoreboard_entry_cycles"
        ],
        "gids_global_cache_metadata_resident_current": global_resource_stats[
            "cache_metadata_resident_current"
        ],
        "gids_global_cache_metadata_resident_max": global_resource_stats[
            "cache_metadata_resident_max"
        ],
        "gids_global_cache_metadata_resident_entry_cycles": global_resource_stats[
            "cache_metadata_resident_entry_cycles"
        ],
        "gids_global_cache_metadata_busy_current": global_resource_stats[
            "cache_metadata_busy_current"
        ],
        "gids_global_cache_metadata_busy_max": global_resource_stats[
            "cache_metadata_busy_max"
        ],
        "gids_global_cache_metadata_busy_entry_cycles": global_resource_stats[
            "cache_metadata_busy_entry_cycles"
        ],
        "gids_global_transaction_latency_samples": global_resource_stats[
            "transaction_latency_samples"
        ],
        "gids_global_transaction_latency_sum": global_resource_stats[
            "transaction_latency_sum"
        ],
        "gids_global_transaction_latency_min": global_resource_stats[
            "transaction_latency_min"
        ],
        "gids_global_transaction_latency_p50": global_resource_stats[
            "transaction_latency_p50"
        ],
        "gids_global_transaction_latency_p90": global_resource_stats[
            "transaction_latency_p90"
        ],
        "gids_global_transaction_latency_p99": global_resource_stats[
            "transaction_latency_p99"
        ],
        "gids_global_transaction_latency_max": global_resource_stats[
            "transaction_latency_max"
        ],
        "analysis_gids_global_transaction_latency_avg": ratio_float(
            global_resource_stats["transaction_latency_sum"],
            global_resource_stats["transaction_latency_samples"],
        ),
        "gids_native_hbm_queue_current": sum(
            item["queue_current"] for item in native_hbm_stats
        ),
        "gids_native_hbm_queue_max": max(
            (item["queue_max"] for item in native_hbm_stats), default=0
        ),
        "gids_native_hbm_issue_rejections": sum(
            item["issue_rejections"] for item in native_hbm_stats
        ),
        "gids_native_hbm_capacity_rejections": sum(
            item["capacity_rejections"] for item in native_hbm_stats
        ),
        "gids_max_waiters_per_page": max(
            by_partition("max_waiters_per_page")
        ),
        "gids_total_pending_work_estimate": sum(
            by_partition("busy_pages")
        )
        + sum(by_partition("pending_fills"))
        + sum(by_partition("inflight_storage"))
        + sum(by_partition("dram_cache_pending"))
        + max(
            sum(by_partition("control_memory_pending")),
            sum(by_partition("control_live_events")),
        ),
        "gids_total_accesses": total_accesses,
        "gids_total_cache_probes": sum(by_partition("cache_probes")),
        "gids_total_hits": total_hits,
        "gids_total_misses": sum(misses_by_partition),
        "gids_total_busy_waits": sum(by_partition("busy_waits")),
        "gids_total_queue_full": sum(by_partition("queue_full")),
        "gids_total_sq_full": sum(by_partition("sq_full")),
        "gids_total_cq_full": sum(by_partition("cq_full")),
        "gids_total_cid_full": sum(by_partition("cid_full")),
        "gids_total_bam_queue_admission_checks": sum(
            by_partition("bam_queue_admission_checks")
        ),
        "gids_total_bam_sq_admission_blocks": sum(
            by_partition("bam_sq_admission_blocks")
        ),
        "gids_total_bam_cq_admission_blocks": sum(
            by_partition("bam_cq_admission_blocks")
        ),
        "gids_total_bam_cid_admission_blocks": sum(
            by_partition("bam_cid_admission_blocks")
        ),
        "gids_total_bam_queue_admission_wait_events": sum(
            by_partition("bam_queue_admission_wait_events")
        ),
        "gids_total_bam_queue_admission_wait_cycles": sum(
            by_partition("bam_queue_admission_wait_cycles")
        ),
        "gids_max_bam_queue_admission_wait_cycles": max(
            by_partition("bam_queue_admission_wait_max_cycles") or [0]
        ),
        "gids_max_sq_occupancy": max(by_partition("sq_occupancy_max") or [0]),
        "gids_max_cq_occupancy": max(by_partition("cq_occupancy_max") or [0]),
        "gids_max_cid_occupancy": max(by_partition("cid_occupancy_max") or [0]),
        "gids_max_sq_global_occupancy": max(
            by_partition("sq_global_occupancy_max") or [0]
        ),
        "gids_max_cq_global_occupancy": max(
            by_partition("cq_global_occupancy_max") or [0]
        ),
        "gids_max_cid_global_occupancy": max(
            by_partition("cid_global_occupancy_max") or [0]
        ),
        "gids_max_sq_total_occupancy": max(
            by_partition("sq_total_occupancy_max") or [0]
        ),
        "gids_max_cq_total_occupancy": max(
            by_partition("cq_total_occupancy_max") or [0]
        ),
        "gids_max_cid_total_occupancy": max(
            by_partition("cid_total_occupancy_max") or [0]
        ),
        "gids_max_sq_global_total_occupancy": max(
            by_partition("sq_global_total_occupancy_max") or [0]
        ),
        "gids_max_cq_global_total_occupancy": max(
            by_partition("cq_global_total_occupancy_max") or [0]
        ),
        "gids_max_cid_global_total_occupancy": max(
            by_partition("cid_global_total_occupancy_max") or [0]
        ),
        "gids_total_cache_full": sum(by_partition("cache_full")),
        "gids_total_backend_full": sum(by_partition("backend_full")),
        "gids_total_evictions": sum(by_partition("evictions")),
        "gids_total_dirty_evictions": sum(by_partition("dirty_evictions")),
        "gids_total_storage_read_requests": sum(storage_reads_by_partition),
        "gids_total_storage_writeback_requests": sum(storage_writebacks_by_partition),
        "gids_total_storage_read_completions": sum(
            storage_read_completions_by_partition
        ),
        "gids_total_storage_writeback_completions": sum(
            storage_writeback_completions_by_partition
        ),
        "gids_first_storage_completion_cycle": min_nonzero(
            storage_first_completion_cycle_by_partition
        ),
        "gids_last_storage_completion_cycle": max(
            storage_last_completion_cycle_by_partition or [0]
        ),
        "gids_total_writeback_latency_cycles": sum(
            writeback_latency_cycles_by_partition
        ),
        "gids_total_direct_io_read_requests": sum(direct_io_reads_by_partition),
        "gids_total_direct_io_write_requests": sum(direct_io_writes_by_partition),
        "gids_total_direct_io_completions": sum(direct_io_completions_by_partition),
        "gids_first_direct_io_completion_cycle": min_nonzero(
            direct_io_first_completion_cycle_by_partition
        ),
        "gids_last_direct_io_completion_cycle": max(
            direct_io_last_completion_cycle_by_partition or [0]
        ),
        "gids_total_direct_io_active_lanes": sum(
            direct_io_active_lanes_by_partition
        ),
        "gids_total_direct_io_max_active_lanes": max(
            direct_io_max_active_lanes_by_partition or [0]
        ),
        "gids_total_direct_io_logical_producers_started": sum(
            direct_io_logical_producers_started_by_partition
        ),
        "gids_max_direct_io_producer_residency": max(
            direct_io_max_producer_residency_by_partition or [0]
        ),
        "gids_total_direct_io_resident_producers_completed": sum(
            direct_io_resident_producers_completed_by_partition
        ),
        "gids_total_direct_io_resident_completion_cycles": sum(
            direct_io_resident_completion_cycles_by_partition
        ),
        "gids_max_direct_io_resident_completion_cycles": max(
            direct_io_resident_completion_max_cycles_by_partition or [0]
        ),
        "gids_total_direct_io_producers_started": sum(
            direct_io_producers_started_by_partition
        ),
        "gids_total_direct_io_producer_commands_configured": sum(
            direct_io_producer_commands_configured_by_partition
        ),
        "gids_total_direct_io_producer_commands_issued": sum(
            direct_io_producer_commands_issued_by_partition
        ),
        "gids_total_direct_io_producer_quiesce_events": sum(
            direct_io_producer_quiesce_events_by_partition
        ),
        "gids_total_direct_io_producer_quiesced_commands": sum(
            direct_io_producer_quiesced_commands_by_partition
        ),
        "gids_max_direct_io_pending_producers": max(
            direct_io_max_pending_producers_by_partition or [0]
        ),
        "gids_total_direct_io_producer_refill_attempts": sum(
            direct_io_producer_refill_attempts_by_partition
        ),
        "gids_total_direct_io_producer_refill_successes": sum(
            direct_io_producer_refill_successes_by_partition
        ),
        "gids_total_direct_io_queue_binding_events": sum(
            direct_io_queue_binding_events_by_partition
        ),
        "gids_total_direct_io_queue_binding_reuses": sum(
            direct_io_queue_binding_reuses_by_partition
        ),
        "gids_max_direct_io_inflight_commands": max(
            by_partition("direct_io_inflight_commands_max") or [0]
        ),
        "gids_total_direct_io_refill_after_completion_events": sum(
            by_partition("direct_io_refill_after_completion_events")
        ),
        "gids_total_direct_io_refill_after_completion_cycles": sum(
            by_partition("direct_io_refill_after_completion_cycles")
        ),
        "gids_max_direct_io_refill_after_completion_cycles": max(
            by_partition("direct_io_refill_after_completion_max_cycles") or [0]
        ),
        "gids_total_direct_io_producer_async_depth_waits": sum(
            direct_io_producer_async_depth_waits_by_partition
        ),
        "gids_total_direct_io_producer_dispatch_waits": sum(
            direct_io_producer_dispatch_waits_by_partition
        ),
        "gids_total_direct_io_producer_dormant_wait_events": sum(
            direct_io_producer_dormant_wait_events_by_partition
        ),
        "gids_total_direct_io_producer_dormant_wakeups": sum(
            direct_io_producer_dormant_wakeups_by_partition
        ),
        "gids_total_direct_io_producer_dormant_wait_cycles": sum(
            direct_io_producer_dormant_wait_cycles_by_partition
        ),
        "gids_total_direct_io_producer_resident_hol_skips": sum(
            direct_io_producer_resident_hol_skips_by_partition
        ),
        "gids_total_direct_io_dormant_producers": sum(
            direct_io_dormant_producers_by_partition
        ),
        "gids_max_direct_io_dormant_producers": max(
            direct_io_max_dormant_producers_by_partition or [0]
        ),
        "gids_total_direct_io_producer_control_dep_waits": sum(
            direct_io_producer_control_dep_waits_by_partition
        ),
        "gids_total_direct_io_producer_control_dep_wait_cycles": sum(
            direct_io_producer_control_dep_wait_cycles_by_partition
        ),
        "gids_total_direct_io_producer_blocked_storage_queue": sum(
            direct_io_producer_blocked_storage_queue_by_partition
        ),
        "gids_total_direct_io_producer_blocked_worker_queue": sum(
            direct_io_producer_blocked_worker_queue_by_partition
        ),
        "gids_total_direct_io_producer_blocked_sq": sum(
            direct_io_producer_blocked_sq_by_partition
        ),
        "gids_total_direct_io_producer_blocked_cq": sum(
            direct_io_producer_blocked_cq_by_partition
        ),
        "gids_total_direct_io_producer_blocked_cid": sum(
            direct_io_producer_blocked_cid_by_partition
        ),
        "gids_total_direct_io_producer_blocked_invalid": sum(
            direct_io_producer_blocked_invalid_by_partition
        ),
        "gids_total_direct_io_pending_commands": sum(
            direct_io_pending_commands_by_partition
        ),
        "gids_max_direct_io_pending_commands": max(
            direct_io_pending_commands_max_by_partition or [0]
        ),
        "gids_total_direct_io_queue_sample_cycles": sum(
            direct_io_queue_sample_cycles_by_partition
        ),
        "gids_total_direct_io_sq_occupancy_sample_sum": sum(
            direct_io_sq_occupancy_sample_sum_by_partition
        ),
        "gids_total_direct_io_cq_occupancy_sample_sum": sum(
            direct_io_cq_occupancy_sample_sum_by_partition
        ),
        "gids_total_direct_io_cid_occupancy_sample_sum": sum(
            direct_io_cid_occupancy_sample_sum_by_partition
        ),
        "gids_total_direct_io_pending_commands_sample_sum": sum(
            direct_io_pending_commands_sample_sum_by_partition
        ),
        "gids_total_direct_io_producer_inflight_sample_sum": sum(
            direct_io_producer_inflight_sample_sum_by_partition
        ),
        "gids_total_direct_io_sq_visibility_events": sum(
            direct_io_sq_visibility_events_by_partition
        ),
        "gids_total_direct_io_sq_visibility_cycles": sum(
            direct_io_sq_visibility_cycles_by_partition
        ),
        "gids_max_direct_io_sq_visibility_cycles": max(
            direct_io_sq_visibility_max_cycles_by_partition or [0]
        ),
        "gids_total_direct_io_batch_flushes": sum(
            by_partition("direct_io_batch_flushes")
        ),
        "gids_total_direct_io_batch_flush_commands": sum(
            by_partition("direct_io_batch_flush_commands")
        ),
        "gids_max_direct_io_batch_flush_commands": max(
            by_partition("direct_io_batch_flush_max_commands") or [0]
        ),
        "gids_total_direct_io_poll_groups_created": sum(
            direct_io_poll_groups_created_by_partition
        ),
        "gids_total_direct_io_poll_groups_completed": sum(
            direct_io_poll_groups_completed_by_partition
        ),
        "gids_total_direct_io_poll_group_commands": sum(
            direct_io_poll_group_commands_by_partition
        ),
        "gids_total_direct_io_poll_group_barrier_cycles": sum(
            direct_io_poll_group_barrier_cycles_by_partition
        ),
        "gids_total_direct_io_poll_group_release_wait_events": sum(
            direct_io_poll_group_release_wait_events_by_partition
        ),
        "gids_total_direct_io_poll_group_release_wait_cycles": sum(
            direct_io_poll_group_release_wait_cycles_by_partition
        ),
        "gids_max_direct_io_poll_group_release_wait_cycles": max(
            direct_io_poll_group_release_wait_max_cycles_by_partition or [0]
        ),
        "gids_total_direct_io_poll_tokens_created": sum(
            direct_io_poll_tokens_created_by_partition
        ),
        "gids_total_direct_io_poll_tokens_completed": sum(
            direct_io_poll_tokens_completed_by_partition
        ),
        "gids_total_direct_io_poll_token_group_barrier_wait_cycles": sum(
            direct_io_poll_token_group_barrier_wait_cycles_by_partition
        ),
        "gids_max_direct_io_poll_token_group_barrier_wait_cycles": max(
            direct_io_poll_token_group_barrier_wait_max_cycles_by_partition or [0]
        ),
        "gids_total_direct_io_poll_token_group_cursor_wait_cycles": sum(
            direct_io_poll_token_group_cursor_wait_cycles_by_partition
        ),
        "gids_max_direct_io_poll_token_group_cursor_wait_cycles": max(
            direct_io_poll_token_group_cursor_wait_max_cycles_by_partition or [0]
        ),
        "gids_total_direct_io_poll_token_cq_poll_cycles": sum(
            direct_io_poll_token_cq_poll_cycles_by_partition
        ),
        "gids_max_direct_io_poll_token_cq_poll_cycles": max(
            direct_io_poll_token_cq_poll_max_cycles_by_partition or [0]
        ),
        "gids_total_direct_io_poll_token_cq_dequeue_cycles": sum(
            direct_io_poll_token_cq_dequeue_cycles_by_partition
        ),
        "gids_max_direct_io_poll_token_cq_dequeue_cycles": max(
            direct_io_poll_token_cq_dequeue_max_cycles_by_partition or [0]
        ),
        "gids_total_direct_io_poll_token_cid_release_cycles": sum(
            direct_io_poll_token_cid_release_cycles_by_partition
        ),
        "gids_max_direct_io_poll_token_cid_release_cycles": max(
            direct_io_poll_token_cid_release_max_cycles_by_partition or [0]
        ),
        "gids_total_direct_io_poll_token_release_wait_events": sum(
            direct_io_poll_token_release_wait_events_by_partition
        ),
        "gids_total_direct_io_poll_token_release_wait_cycles": sum(
            direct_io_poll_token_release_wait_cycles_by_partition
        ),
        "gids_max_direct_io_poll_token_release_wait_cycles": max(
            direct_io_poll_token_release_wait_max_cycles_by_partition or [0]
        ),
        "gids_total_direct_io_poll_tokens_pending": sum(
            by_partition("direct_io_poll_tokens_pending")
        ),
        "gids_total_direct_io_cq_poll_wait_pending": sum(
            by_partition("direct_io_cq_poll_wait_pending")
        ),
        "gids_total_direct_io_cq_poll_wait_pending_native_reads": sum(
            by_partition("direct_io_cq_poll_wait_pending_native_reads")
        ),
        "gids_total_direct_io_cq_release_pending": sum(
            by_partition("direct_io_cq_release_pending")
        ),
        "gids_total_direct_io_cq_release_pending_dependencies": sum(
            by_partition("direct_io_cq_release_pending_dependencies")
        ),
        "gids_total_direct_io_poll_groups_open": sum(
            by_partition("direct_io_poll_groups_open")
        ),
        "gids_total_direct_io_poll_group_release_wait_open": sum(
            by_partition("direct_io_poll_group_release_wait_open")
        ),
        "gids_total_storage_issue_pending": sum(
            by_partition("storage_issue_pending")
        ),
        "gids_total_storage_issue_pending_deferred_sq": sum(
            by_partition("storage_issue_pending_deferred_sq")
        ),
        "gids_total_storage_issue_pending_sq_ticket_not_issued": sum(
            by_partition("storage_issue_pending_sq_ticket_not_issued")
        ),
        "gids_total_storage_issue_pending_sq_commit_wait": sum(
            by_partition("storage_issue_pending_sq_commit_wait")
        ),
        "gids_total_storage_issue_pending_sq_commit_done": sum(
            by_partition("storage_issue_pending_sq_commit_done")
        ),
        "gids_total_storage_issue_pending_with_deps": sum(
            by_partition("storage_issue_pending_with_deps")
        ),
        "gids_total_storage_issue_pending_ready_deps": sum(
            by_partition("storage_issue_pending_ready_deps")
        ),
        "gids_total_storage_issue_pending_not_ready_deps": sum(
            by_partition("storage_issue_pending_not_ready_deps")
        ),
        "gids_total_storage_issue_pending_future_deps": sum(
            by_partition("storage_issue_pending_future_deps")
        ),
        "gids_max_storage_issue_pending_age": max(
            by_partition("storage_issue_pending_max_age") or [0]
        ),
        "gids_storage_issue_pending_dependency_kind": format_int_list(
            summed_list("storage_issue_pending_dependency_kind")
        ),
        "gids_storage_issue_pending_dependency_ready_kind": format_int_list(
            summed_list("storage_issue_pending_dependency_ready_kind")
        ),
        "gids_storage_issue_pending_dependency_not_ready_kind": format_int_list(
            summed_list("storage_issue_pending_dependency_not_ready_kind")
        ),
        "gids_storage_issue_pending_dependency_future_kind": format_int_list(
            summed_list("storage_issue_pending_dependency_future_kind")
        ),
        "gids_storage_issue_pending_dependency_unissued_kind": format_int_list(
            summed_list("storage_issue_pending_dependency_unissued_kind")
        ),
        "gids_storage_issue_pending_dependency_partial_kind": format_int_list(
            summed_list("storage_issue_pending_dependency_partial_kind")
        ),
        "gids_storage_issue_pending_dependency_issued_wait_kind": format_int_list(
            summed_list("storage_issue_pending_dependency_issued_wait_kind")
        ),
        "gids_storage_issue_pending_dependency_issue_after_kind": format_int_list(
            summed_list("storage_issue_pending_dependency_issue_after_kind")
        ),
        "gids_storage_issue_pending_dependency_dispatch_future_kind": (
            format_int_list(
                summed_list(
                    "storage_issue_pending_dependency_dispatch_future_kind"
                )
            )
        ),
        "gids_storage_issue_pending_dependency_next_issue_future_kind": (
            format_int_list(
                summed_list(
                    "storage_issue_pending_dependency_next_issue_future_kind"
                )
            )
        ),
        "gids_storage_issue_queue_selections": format_int_list(
            summed_list("storage_issue_queue_selections")
        ),
        "gids_direct_io_queue_selections": format_int_list(
            summed_list("direct_io_queue_selections")
        ),
        "gids_total_direct_io_burst_precheck_commands": sum(
            direct_io_burst_precheck_commands_by_partition
        ),
        "gids_total_direct_io_burst_precheck_blocks": sum(
            direct_io_burst_precheck_blocks_by_partition
        ),
        "gids_total_direct_io_burst_precheck_blocked_commands": sum(
            direct_io_burst_precheck_blocked_commands_by_partition
        ),
        "gids_total_transactions_created": sum(transactions_created_by_partition),
        "gids_total_transactions_completed": sum(
            transactions_completed_by_partition
        ),
        "gids_total_transactions_inflight": sum(transactions_inflight_by_partition),
        "gids_total_transactions_legacy_l2_bridge": sum(
            transactions_legacy_l2_bridge_by_partition
        ),
        "gids_total_pre_l2_pseudo_ops": sum(pre_l2_pseudo_ops_by_partition),
        "gids_total_cache_slot_replay_requests": sum(
            cache_slot_replay_requests_by_partition
        ),
        "gids_total_cache_slot_replay_bytes": sum(
            cache_slot_replay_bytes_by_partition
        ),
        "gids_total_cache_slot_replay_return_annotations": sum(
            cache_slot_replay_return_annotations_by_partition
        ),
        "gids_total_cache_slot_replay_return_chunks": sum(
            cache_slot_replay_return_chunks_by_partition
        ),
        "gids_total_cache_slot_replay_return_bytes": sum(
            cache_slot_replay_return_bytes_by_partition
        ),
        "gids_total_cross_page_requests": sum(by_partition("cross_page_requests")),
        "gids_total_cross_page_bytes": sum(by_partition("cross_page_bytes")),
        "gids_total_cache_slot_replay_completions": sum(
            cache_slot_replay_completions_by_partition
        ),
        "gids_total_cache_slot_replay_orphan_requests": sum(
            cache_slot_replay_orphan_requests_by_partition
        ),
        "gids_total_cache_slot_replay_orphan_completions": sum(
            cache_slot_replay_orphan_completions_by_partition
        ),
        "gids_total_cache_slot_ref_acquires": sum(
            by_partition("cache_slot_ref_acquires")
        ),
        "gids_total_cache_slot_ref_releases": sum(
            by_partition("cache_slot_ref_releases")
        ),
        "gids_total_cache_slot_l2_invalidation_requests": sum(
            by_partition("cache_slot_l2_invalidation_requests")
        ),
        "gids_total_cache_slot_l2_invalidation_lines": sum(
            by_partition("cache_slot_l2_invalidation_lines")
        ),
        "gids_total_cache_slot_l2_invalidation_hits": sum(
            by_partition("cache_slot_l2_invalidation_hits")
        ),
        "gids_total_shader_replay_tokens_created": sum(
            by_partition("shader_replay_tokens_created")
        ),
        "gids_total_shader_replay_tokens_issued": sum(
            by_partition("shader_replay_tokens_issued")
        ),
        "gids_total_shader_replay_tokens_completed": sum(
            by_partition("shader_replay_tokens_completed")
        ),
        "gids_total_shader_replay_token_wait_cycles": sum(
            by_partition("shader_replay_token_wait_cycles")
        ),
        "gids_total_shader_replay_ldst_instructions": sum(
            by_partition("shader_replay_ldst_instructions")
        ),
        "gids_total_shader_replay_ldst_issue_cycles": sum(
            by_partition("shader_replay_ldst_issue_cycles")
        ),
        "gids_total_shader_replay_ldst_wait_cycles": sum(
            by_partition("shader_replay_ldst_wait_cycles")
        ),
        "gids_total_shader_replay_ldst_max_wait_cycles": max(
            by_partition("shader_replay_ldst_max_wait_cycles") or [0]
        ),
        "gids_total_shader_completion_tokens": sum(
            shader_completion_tokens_by_partition
        ),
        "gids_total_original_mem_fetch_completions": sum(
            original_mem_fetch_completions_by_partition
        ),
        "gids_total_normal_l2_mshr_held_cycles_by_gids": sum(
            normal_l2_mshr_held_cycles_by_partition
        ),
        "gids_total_micro_ops": sum(by_partition("micro_ops_total")),
        "gids_total_micro_op_cycles": sum(by_partition("micro_op_cycles")),
        "gids_total_micro_op_memory_bytes": sum(
            by_partition("micro_op_memory_bytes")
        ),
        "gids_total_micro_op_atomic_ops": sum(
            by_partition("micro_op_atomic_ops")
        ),
        "gids_total_micro_op_issue_cycles": sum(
            by_partition("micro_op_issue_cycles")
        ),
        "gids_total_micro_op_scoreboard_wait_cycles": sum(
            by_partition("micro_op_scoreboard_wait_cycles")
        ),
        "gids_total_micro_op_sm_issue_wait_cycles": sum(
            by_partition("micro_op_sm_issue_wait_cycles")
        ),
        "gids_total_micro_op_max_issue_wait_cycles": max(
            by_partition("micro_op_max_issue_wait_cycles") or [0]
        ),
        "gids_micro_op_scoreboard_wait_by_kind": format_int_list(
            summed_list("micro_op_scoreboard_wait_by_kind")
        ),
        "gids_micro_op_sm_wait_by_kind": format_int_list(
            summed_list("micro_op_sm_wait_by_kind")
        ),
        "gids_micro_op_max_issue_wait_by_kind": format_int_list(
            maxed_list("micro_op_max_issue_wait_by_kind")
        ),
        "gids_micro_op_scoreboard_wait_edge_by_kind": format_int_list(
            summed_list("micro_op_scoreboard_wait_edge_by_kind")
        ),
        "gids_total_uop_match_page": sum(by_partition("uop_match_page")),
        "gids_total_uop_cache_probe": sum(by_partition("uop_cache_probe")),
        "gids_total_uop_ref_acquire": sum(by_partition("uop_ref_acquire")),
        "gids_total_uop_victim_select": sum(
            by_partition("uop_victim_select")
        ),
        "gids_total_uop_build_nvme_cmd": sum(
            by_partition("uop_build_nvme_cmd")
        ),
        "gids_total_uop_sq_reserve": sum(by_partition("uop_sq_reserve")),
        "gids_total_uop_sq_commit": sum(by_partition("uop_sq_commit")),
        "gids_total_uop_mmio_doorbell": sum(
            by_partition("uop_mmio_doorbell")
        ),
        "gids_total_uop_cq_poll": sum(by_partition("uop_cq_poll")),
        "gids_total_uop_cq_consume": sum(by_partition("uop_cq_consume")),
        "gids_total_uop_cache_slot_replay": sum(
            by_partition("uop_cache_slot_replay")
        ),
        "gids_total_uop_ref_release": sum(by_partition("uop_ref_release")),
        "gids_total_uop_wait": sum(by_partition("uop_wait")),
        "gids_total_hbm_fill_requests": sum(by_partition("hbm_fills")),
        "gids_total_hbm_fill_bytes": sum(by_partition("hbm_fill_bytes")),
        "gids_total_hbm_hit_read_requests": sum(by_partition("hbm_hit_reads")),
        "gids_total_hbm_hit_write_requests": sum(by_partition("hbm_hit_writes")),
        "gids_total_hbm_hit_read_bytes": sum(by_partition("hbm_hit_read_bytes")),
        "gids_total_hbm_hit_write_bytes": sum(
            by_partition("hbm_hit_write_bytes")
        ),
        "gids_total_pcie_mmio_doorbells": sum(
            by_partition("pcie_mmio_doorbells")
        ),
        "gids_total_pcie_mmio_bytes": sum(by_partition("pcie_mmio_bytes")),
        "gids_total_pcie_sqe_fetches": sum(by_partition("pcie_sqe_fetches")),
        "gids_total_pcie_sqe_fetch_bytes": sum(
            by_partition("pcie_sqe_fetch_bytes")
        ),
        "gids_total_pcie_prp_fetches": sum(by_partition("pcie_prp_fetches")),
        "gids_total_pcie_prp_fetch_bytes": sum(
            by_partition("pcie_prp_fetch_bytes")
        ),
        "gids_total_pcie_read_dma": sum(by_partition("pcie_read_dma")),
        "gids_total_pcie_read_dma_bytes": sum(
            by_partition("pcie_read_dma_bytes")
        ),
        "gids_total_pcie_write_dma": sum(by_partition("pcie_write_dma")),
        "gids_total_pcie_write_dma_bytes": sum(
            by_partition("pcie_write_dma_bytes")
        ),
        "gids_total_pcie_cqe_writes": sum(by_partition("pcie_cqe_writes")),
        "gids_total_pcie_cqe_write_bytes": sum(
            by_partition("pcie_cqe_write_bytes")
        ),
        "gids_total_pcie_fabric_events": sum(by_partition("pcie_fabric_events")),
        "gids_total_pcie_fabric_bytes": sum(by_partition("pcie_fabric_bytes")),
        "gids_total_pcie_fabric_service_cycles": sum(
            by_partition("pcie_fabric_service_cycles")
        ),
        "gids_total_pcie_fabric_queue_delay": sum(
            by_partition("pcie_fabric_queue_delay")
        ),
        "gids_total_pcie_fabric_max_queue_delay": max(
            by_partition("pcie_fabric_max_queue_delay") or [0]
        ),
        "gids_total_pcie_fabric_g2d_events": sum(
            by_partition("pcie_fabric_g2d_events")
        ),
        "gids_total_pcie_fabric_g2d_bytes": sum(
            by_partition("pcie_fabric_g2d_bytes")
        ),
        "gids_total_pcie_fabric_g2d_service_cycles": sum(
            by_partition("pcie_fabric_g2d_service_cycles")
        ),
        "gids_total_pcie_fabric_g2d_queue_delay": sum(
            by_partition("pcie_fabric_g2d_queue_delay")
        ),
        "gids_total_pcie_fabric_g2d_max_queue_delay": max(
            by_partition("pcie_fabric_g2d_max_queue_delay") or [0]
        ),
        "gids_total_pcie_fabric_d2g_events": sum(
            by_partition("pcie_fabric_d2g_events")
        ),
        "gids_total_pcie_fabric_d2g_bytes": sum(
            by_partition("pcie_fabric_d2g_bytes")
        ),
        "gids_total_pcie_fabric_d2g_service_cycles": sum(
            by_partition("pcie_fabric_d2g_service_cycles")
        ),
        "gids_total_pcie_fabric_d2g_queue_delay": sum(
            by_partition("pcie_fabric_d2g_queue_delay")
        ),
        "gids_total_pcie_fabric_d2g_max_queue_delay": max(
            by_partition("pcie_fabric_d2g_max_queue_delay") or [0]
        ),
        "gids_total_pcie_fabric_mmio_events": sum(
            by_partition("pcie_fabric_mmio_events")
        ),
        "gids_total_pcie_fabric_mmio_bytes": sum(
            by_partition("pcie_fabric_mmio_bytes")
        ),
        "gids_total_pcie_fabric_mmio_service_cycles": sum(
            by_partition("pcie_fabric_mmio_service_cycles")
        ),
        "gids_total_pcie_fabric_mmio_queue_delay": sum(
            by_partition("pcie_fabric_mmio_queue_delay")
        ),
        "gids_total_pcie_fabric_mmio_max_queue_delay": max(
            by_partition("pcie_fabric_mmio_max_queue_delay") or [0]
        ),
        "gids_total_dram_cache_requests": sum(dram_cache_requests_by_partition),
        "gids_total_dram_cache_hit_requests": sum(
            by_partition("dram_cache_hit_requests")
        ),
        "gids_total_dram_cache_fill_requests": sum(
            by_partition("dram_cache_fill_requests")
        ),
        "gids_total_dram_cache_writeback_requests": sum(
            by_partition("dram_cache_writeback_requests")
        ),
        "gids_total_dram_cache_read_bytes": sum(
            by_partition("dram_cache_read_bytes")
        ),
        "gids_total_dram_cache_write_bytes": sum(
            by_partition("dram_cache_write_bytes")
        ),
        "gids_total_dram_cache_service_cycles": sum(
            by_partition("dram_cache_service_cycles")
        ),
        "gids_total_dram_cache_queue_delay_cycles": sum(
            dram_cache_queue_delay_by_partition
        ),
        "gids_max_dram_cache_queue_delay": max(
            by_partition("dram_cache_max_queue_delay")
        ),
        "gids_total_dram_cache_full": sum(by_partition("dram_cache_full")),
        "gids_total_dram_cache_pending": sum(
            by_partition("dram_cache_pending")
        ),
        "gids_max_dram_cache_pending": max(
            by_partition("dram_cache_max_pending")
        ),
        "gids_total_dram_cache_native_read_requests": sum(
            by_partition("dram_cache_native_reads")
        ),
        "gids_total_dram_cache_native_write_requests": sum(
            by_partition("dram_cache_native_writes")
        ),
        "gids_total_dram_cache_fill_native_write_requests": sum(
            by_partition("dram_cache_fill_native_writes")
        ),
        "gids_total_dram_cache_hit_native_read_requests": sum(
            by_partition("dram_cache_hit_native_reads")
        ),
        "gids_total_dram_cache_hit_native_write_requests": sum(
            by_partition("dram_cache_hit_native_writes")
        ),
        "gids_total_dram_cache_writeback_native_read_requests": sum(
            by_partition("dram_cache_writeback_native_reads")
        ),
        "gids_total_dram_cache_native_completions": sum(
            by_partition("dram_cache_native_completions")
        ),
        "gids_total_dram_cache_native_rejections": sum(
            by_partition("dram_cache_native_rejections")
        ),
        "gids_total_metadata_requests": sum(by_partition("metadata_requests")),
        "gids_total_metadata_bytes": sum(by_partition("metadata_bytes")),
        "gids_total_metadata_service_cycles": sum(
            by_partition("metadata_service_cycles")
        ),
        "gids_total_metadata_queue_delay_cycles": sum(
            metadata_queue_delay_by_partition
        ),
        "gids_max_metadata_queue_delay": max(
            by_partition("metadata_max_queue_delay")
        ),
        "gids_total_replacement_scans": sum(
            by_partition("replacement_scans")
        ),
        "gids_total_replacement_second_chances": sum(
            by_partition("replacement_second_chances")
        ),
        "gids_total_bam_refcount_acquires": sum(
            by_partition("bam_refcount_acquires")
        ),
        "gids_total_bam_refcount_releases": sum(
            by_partition("bam_refcount_releases")
        ),
        "gids_total_bam_state_fetch_adds": sum(
            by_partition("bam_state_fetch_adds")
        ),
        "gids_total_bam_busy_state_polls": sum(
            by_partition("bam_busy_state_polls")
        ),
        "gids_total_bam_busy_poll_cycles": sum(
            by_partition("bam_busy_poll_cycles")
        ),
        "gids_total_bam_slot_lock_attempts": sum(
            by_partition("bam_slot_lock_attempts")
        ),
        "gids_total_bam_slot_lock_successes": sum(
            by_partition("bam_slot_lock_successes")
        ),
        "gids_total_bam_slot_lock_failures": sum(
            by_partition("bam_slot_lock_failures")
        ),
        "gids_total_bam_victim_refcount_blocked": sum(
            by_partition("bam_victim_refcount_blocked")
        ),
        "gids_total_bam_dirty_victim_writebacks": sum(
            by_partition("bam_dirty_victim_writebacks")
        ),
        "gids_total_bam_tlb_lookups": sum(by_partition("bam_tlb_lookups")),
        "gids_total_bam_metadata_atomic_ops": sum(
            by_partition("bam_metadata_atomic_ops")
        ),
        "gids_total_bam_metadata_atomic_bytes": sum(
            by_partition("bam_metadata_atomic_bytes")
        ),
        "gids_total_bam_warp_groups": sum(by_partition("bam_warp_groups")),
        "gids_total_bam_warp_leaders": sum(by_partition("bam_warp_leaders")),
        "gids_total_bam_warp_coalesced_lanes": sum(
            by_partition("bam_warp_coalesced_lanes")
        ),
        "gids_total_bam_warp_divergent_groups": sum(
            by_partition("bam_warp_divergent_groups")
        ),
        "gids_total_bam_cache_lock_retries": sum(
            by_partition("bam_cache_lock_retries")
        ),
        "gids_total_bam_slot_state_reads": sum(
            by_partition("bam_slot_state_reads")
        ),
        "gids_total_bam_slot_state_writes": sum(
            by_partition("bam_slot_state_writes")
        ),
        "gids_total_bam_clock_hand_updates": sum(
            by_partition("bam_clock_hand_updates")
        ),
        "gids_total_bam_queue_ticket_fetch_adds": sum(
            by_partition("bam_queue_ticket_fetch_adds")
        ),
        "gids_total_bam_queue_lock_acquires": sum(
            by_partition("bam_queue_lock_acquires")
        ),
        "gids_total_bam_queue_lock_retries": sum(
            by_partition("bam_queue_lock_retries")
        ),
        "gids_total_bam_queue_lock_backoff_cycles": sum(
            by_partition("bam_queue_lock_backoff_cycles")
        ),
        "gids_total_bam_queue_lock_max_backoff_cycles": max(
            by_partition("bam_queue_lock_max_backoff_cycles") or [0]
        ),
        "gids_total_bam_cid_ticket_fetch_adds": sum(
            by_partition("bam_cid_ticket_fetch_adds")
        ),
        "gids_total_bam_cid_state_fetch_ors": sum(
            by_partition("bam_cid_state_fetch_ors")
        ),
        "gids_total_bam_cid_state_stores": sum(
            by_partition("bam_cid_state_stores")
        ),
        "gids_total_bam_cq_pos_lock_acquires": sum(
            by_partition("bam_cq_pos_lock_acquires")
        ),
        "gids_total_bam_cq_pos_lock_retries": sum(
            by_partition("bam_cq_pos_lock_retries")
        ),
        "gids_total_bam_cq_pos_lock_backoff_cycles": sum(
            by_partition("bam_cq_pos_lock_backoff_cycles")
        ),
        "gids_total_bam_cq_pos_lock_max_backoff_cycles": max(
            by_partition("bam_cq_pos_lock_max_backoff_cycles") or [0]
        ),
        "gids_total_bam_cq_pos_lock_hold_cycles": sum(
            by_partition("bam_cq_pos_lock_hold_cycles")
        ),
        "gids_total_bam_cq_pos_lock_max_hold_cycles": max(
            by_partition("bam_cq_pos_lock_max_hold_cycles") or [0]
        ),
        "gids_total_bam_prp1_reads": sum(by_partition("bam_prp1_reads")),
        "gids_total_bam_prp2_reads": sum(by_partition("bam_prp2_reads")),
        "gids_total_bam_prp_table_read_bytes": sum(
            by_partition("bam_prp_table_read_bytes")
        ),
        "gids_total_bam_nvm_cmd_headers": sum(
            by_partition("bam_nvm_cmd_headers")
        ),
        "gids_total_bam_nvm_cmd_data_ptrs": sum(
            by_partition("bam_nvm_cmd_data_ptrs")
        ),
        "gids_total_bam_nvm_cmd_rw_blks": sum(
            by_partition("bam_nvm_cmd_rw_blks")
        ),
        "gids_total_bam_second_reads": sum(by_partition("bam_second_reads")),
        "gids_total_bam_pc_q_head_reads": sum(
            by_partition("bam_pc_q_head_reads")
        ),
        "gids_total_bam_pc_q_head_writes": sum(
            by_partition("bam_pc_q_head_writes")
        ),
        "gids_total_bam_pc_q_tail_fetch_adds": sum(
            by_partition("bam_pc_q_tail_fetch_adds")
        ),
        "gids_total_bam_pc_q_lock_acquires": sum(
            by_partition("bam_pc_q_lock_acquires")
        ),
        "gids_total_bam_extra_reads_updates": sum(
            by_partition("bam_extra_reads_updates")
        ),
        "gids_total_control_memory_requests": sum(
            by_partition("control_memory_requests")
        ),
        "gids_total_control_memory_read_requests": sum(
            by_partition("control_memory_reads")
        ),
        "gids_total_control_memory_write_requests": sum(
            by_partition("control_memory_writes")
        ),
        "gids_total_control_memory_bytes": sum(
            by_partition("control_memory_bytes")
        ),
        "gids_total_control_memory_service_cycles": sum(
            by_partition("control_memory_service_cycles")
        ),
        "gids_total_control_memory_queue_delay_cycles": sum(
            by_partition("control_memory_queue_delay")
        ),
        "gids_max_control_memory_queue_delay": max(
            by_partition("control_memory_max_queue_delay")
        ),
        "gids_total_control_memory_full": sum(
            by_partition("control_memory_full")
        ),
        "gids_total_control_memory_pending": sum(
            by_partition("control_memory_pending")
        ),
        "gids_max_control_memory_pending": max(
            by_partition("control_memory_max_pending")
        ),
        "gids_total_control_admission_waiting": sum(
            by_partition("control_admission_waiting")
        ),
        "gids_total_control_pre_admission": sum(
            by_partition("control_pre_admission")
        ),
        "gids_total_control_pre_admission_timed": sum(
            by_partition("control_pre_admission_timed")
        ),
        "gids_total_control_live_events": sum(
            by_partition("control_live_events")
        ),
        "gids_total_control_admission_waits": sum(
            by_partition("control_admission_waits")
        ),
        "gids_total_control_admission_promotions": sum(
            by_partition("control_admission_promotions")
        ),
        "gids_total_control_admission_wait_cycles": sum(
            by_partition("control_admission_wait_cycles")
        ),
        "gids_max_control_admission_wait_cycles": max(
            by_partition("control_admission_max_wait_cycles") or [0]
        ),
        "gids_max_control_admission_waiting": max(
            by_partition("control_admission_max_waiting") or [0]
        ),
        "gids_ssd_array_scheduler": ssd_array_stats["scheduler"],
        "gids_ssd_array_submit_attempts": ssd_array_stats["attempts"],
        "gids_ssd_array_accepted": ssd_array_stats["accepted"],
        "gids_ssd_array_completed": ssd_array_stats["completed"],
        "gids_ssd_array_inflight": ssd_array_stats["inflight"],
        "gids_ssd_array_max_inflight": ssd_array_stats["max_inflight"],
        "gids_ssd_array_invalid_queue": ssd_array_stats["invalid_queue"],
        "gids_ssd_array_controller_full": ssd_array_stats[
            "controller_full"
        ],
        "gids_ssd_array_nonmonotonic": ssd_array_stats["nonmonotonic"],
        "gids_total_control_native_read_requests": sum(
            by_partition("control_native_reads")
        ),
        "gids_total_control_native_write_requests": sum(
            by_partition("control_native_writes")
        ),
        "gids_total_control_native_completions": sum(
            by_partition("control_native_completions")
        ),
        "gids_total_control_native_rejections": sum(
            by_partition("control_native_rejections")
        ),
        "gids_control_native_target_read_chunks": format_int_list(
            summed_list("control_native_target_read_chunks")
        ),
        "gids_control_native_target_write_chunks": format_int_list(
            summed_list("control_native_target_write_chunks")
        ),
        "gids_control_native_target_rejections": format_int_list(
            summed_list("control_native_target_rejections")
        ),
        "gids_total_control_warp_ordered_events": sum(
            by_partition("control_warp_ordered_events")
        ),
        "gids_total_control_warp_issue_wait_cycles": sum(
            by_partition("control_warp_issue_wait")
        ),
        "gids_max_control_warp_issue_wait_cycles": max(
            by_partition("control_warp_max_issue_wait")
        ),
        "gids_total_control_event_scan_cycles": sum(
            by_partition("control_event_scan_cycles")
        ),
        "gids_total_control_event_scan_visits": sum(
            by_partition("control_event_scan_visits")
        ),
        "gids_total_control_event_future_skips": sum(
            by_partition("control_event_future_skips")
        ),
        "gids_total_control_event_blocked_warp_skips": sum(
            by_partition("control_event_blocked_warp_skips")
        ),
        "gids_total_control_event_blocked_warp_dormant": sum(
            by_partition("control_event_blocked_warp_dormant")
        ),
        "gids_total_control_event_blocked_warp_wakeups": sum(
            by_partition("control_event_blocked_warp_wakeups")
        ),
        "gids_total_control_event_issue_wait_skips": sum(
            by_partition("control_event_issue_wait_skips")
        ),
        "gids_total_control_event_retained_ready": sum(
            by_partition("control_event_retained_ready")
        ),
        "gids_total_control_event_erases": sum(
            by_partition("control_event_erases")
        ),
        "gids_total_control_issue_dependency_links": sum(
            by_partition("control_issue_dependency_links")
        ),
        "gids_total_control_issue_dependency_wait_events": sum(
            by_partition("control_issue_dependency_wait_events")
        ),
        "gids_total_control_issue_dependency_wait_cycles": sum(
            by_partition("control_issue_dependency_wait_cycles")
        ),
        "gids_max_control_issue_dependency_wait_cycles": max(
            by_partition("control_issue_dependency_max_wait_cycles") or [0]
        ),
        "gids_control_kind_requests": format_int_list(
            summed_list("control_kind_requests")
        ),
        "gids_control_kind_bytes": format_int_list(
            summed_list("control_kind_bytes")
        ),
        "gids_control_kind_chunks": format_int_list(
            summed_list("control_kind_chunks")
        ),
        "gids_control_kind_native_chunks": format_int_list(
            summed_list("control_kind_native_chunks")
        ),
        "gids_control_kind_native_rejections": format_int_list(
            summed_list("control_kind_native_rejections")
        ),
        "gids_control_kind_scan_visits": format_int_list(
            summed_list("control_kind_scan_visits")
        ),
        "gids_control_kind_issue_wait_skips": format_int_list(
            summed_list("control_kind_issue_wait_skips")
        ),
        "gids_control_kind_retained_ready": format_int_list(
            summed_list("control_kind_retained_ready")
        ),
        "gids_total_logical_access_requests": sum(
            by_partition("logical_access_requests")
        ),
        "gids_total_logical_access_ops": sum(by_partition("logical_access_ops")),
        "gids_total_logical_access_bytes": sum(
            by_partition("logical_access_bytes")
        ),
        "gids_total_logical_access_service_cycles": sum(
            by_partition("logical_access_service_cycles")
        ),
        "gids_total_logical_access_queue_delay_cycles": sum(
            by_partition("logical_access_queue_delay")
        ),
        "gids_max_logical_access_queue_delay": max(
            by_partition("logical_access_max_queue_delay")
        ),
        "gids_total_storage_unit_ops": sum(by_partition("storage_unit_ops")),
        "gids_total_storage_sched_delay_cycles": sum(
            by_partition("storage_sched_delay")
        ),
        "gids_total_storage_min_delay_cycles": sum(
            by_partition("storage_min_delay")
        ),
        "gids_total_storage_queue_delay_cycles": sum(
            by_partition("storage_queue_delay")
        ),
        "gids_max_storage_queue_delay": max(
            by_partition("storage_max_queue_delay")
        ),
        "gids_total_swarmio_unit_ops": sum(by_partition("swarmio_unit_ops")),
        "gids_total_swarmio_sched_delay_cycles": sum(
            by_partition("swarmio_sched_delay")
        ),
        "gids_total_swarmio_min_delay_cycles": sum(
            by_partition("swarmio_min_delay")
        ),
        "gids_total_swarmio_queue_delay_cycles": sum(
            by_partition("swarmio_queue_delay")
        ),
        "gids_max_swarmio_queue_delay": max(
            by_partition("swarmio_max_queue_delay")
        ),
        "gids_total_swarmio_service_dispatches": sum(
            by_partition("swarmio_service_dispatches")
        ),
        "gids_total_swarmio_worker_queue_full": sum(
            by_partition("swarmio_worker_queue_full")
        ),
        "gids_max_swarmio_worker_queue": max(
            by_partition("swarmio_worker_queue_max")
        ),
        "gids_total_swarmio_commit_queue_full": sum(
            by_partition("swarmio_commit_queue_full")
        ),
        "gids_max_swarmio_commit_queue": max(
            by_partition("swarmio_commit_queue_max")
        ),
        "gids_total_swarmio_commit_queue_wait_events": sum(
            by_partition("swarmio_commit_queue_wait_events")
        ),
        "gids_total_swarmio_commit_queue_wait_cycles": sum(
            by_partition("swarmio_commit_queue_wait_cycles")
        ),
        "gids_max_swarmio_commit_queue_wait_cycles": max(
            by_partition("swarmio_commit_queue_wait_max_cycles")
        ),
        "gids_total_swarmio_dispatch_fetches": sum(
            by_partition("swarmio_dispatch_fetches")
        ),
        "gids_total_swarmio_dispatch_sqe_fetched": sum(
            by_partition("swarmio_dispatch_sqe_fetched")
        ),
        "gids_total_swarmio_dispatch_fetch_bytes": sum(
            by_partition("swarmio_dispatch_fetch_bytes")
        ),
        "gids_max_swarmio_dispatch_batch": max(
            by_partition("swarmio_dispatch_max_batch")
        ),
        "gids_total_swarmio_worker_dma_requests": sum(
            by_partition("swarmio_worker_dma_requests")
        ),
        "gids_total_swarmio_worker_dma_descs": sum(
            by_partition("swarmio_worker_dma_descs")
        ),
        "gids_total_swarmio_worker_dma_batches": sum(
            by_partition("swarmio_worker_dma_batches")
        ),
        "gids_total_swarmio_worker_dma_queue_delay_cycles": sum(
            by_partition("swarmio_worker_dma_queue_delay")
        ),
        "gids_max_swarmio_worker_dma_queue_delay": max(
            by_partition("swarmio_worker_dma_max_queue_delay")
        ),
        "gids_total_swarmio_commit_enqueues": sum(
            by_partition("swarmio_commit_enqueues")
        ),
        "gids_total_swarmio_commit_completions": sum(
            by_partition("swarmio_commit_completions")
        ),
        "gids_total_swarmio_commit_queue_delay_cycles": sum(
            by_partition("swarmio_commit_queue_delay")
        ),
        "gids_max_swarmio_commit_queue_delay": max(
            by_partition("swarmio_commit_max_queue_delay")
        ),
        "gids_total_sq_doorbells": sum(by_partition("sq_doorbells")),
        "gids_total_cq_doorbells": sum(by_partition("cq_doorbells")),
        "gids_total_sq_doorbell_cycles": sum(
            by_partition("sq_doorbell_cycles")
        ),
        "gids_total_cq_doorbell_cycles": sum(
            by_partition("cq_doorbell_cycles")
        ),
        "gids_total_cq_poll_attempts": sum(by_partition("cq_poll_attempts")),
        "gids_total_cq_poll_hits": sum(by_partition("cq_poll_hits")),
        "gids_total_cq_poll_misses": sum(by_partition("cq_poll_misses")),
        "gids_total_cq_poll_cycles": sum(by_partition("cq_poll_cycles")),
        "gids_total_cq_poll_wait_rounds": sum(
            by_partition("cq_poll_wait_rounds")
        ),
        "gids_total_cq_poll_wait_cycles": sum(
            by_partition("cq_poll_wait_cycles")
        ),
        "gids_max_cq_poll_wait_cycles": max(
            by_partition("cq_poll_wait_max_cycles") or [0]
        ),
        "gids_total_cq_poll_wait_scan_cycles": sum(
            by_partition("cq_poll_wait_scan_cycles")
        ),
        "gids_total_cq_poll_wait_scan_visits": sum(
            by_partition("cq_poll_wait_scan_visits")
        ),
        "gids_total_cq_poll_wait_native_sleep_events": sum(
            by_partition("cq_poll_wait_native_sleep_events")
        ),
        "gids_poll_async_explicit_stages": max(
            by_partition("poll_async_explicit_stages") or [0]
        ),
        "gids_poll_async_stage_scheduled": format_int_list(
            summed_list("poll_async_stage_scheduled")
        ),
        "gids_poll_async_stage_completed": format_int_list(
            summed_list("poll_async_stage_completed")
        ),
        "gids_poll_async_stage_ready_wakeups": format_int_list(
            summed_list("poll_async_stage_ready_wakeups")
        ),
        "gids_total_control_capture_events_elided": sum(
            by_partition("control_capture_events_elided")
        ),
        "gids_control_memory_partitions": max(
            by_partition("control_memory_partitions") or [0]
        ),
        "gids_control_buffer_alignment": max(
            by_partition("control_buffer_alignment") or [0]
        ),
        "gids_control_kind_target_native_chunks": format_int_list(
            summed_list("control_kind_target_native_chunks")
        ),
        "gids_control_kind_target_native_rejections": format_int_list(
            summed_list("control_kind_target_native_rejections")
        ),
        "gids_total_cq_release_pending": sum(
            by_partition("cq_release_pending")
        ),
        "gids_max_cq_release_pending": max(
            by_partition("cq_release_max_pending") or [0]
        ),
        "gids_total_cq_release_events": sum(
            by_partition("cq_release_events")
        ),
        "gids_total_cq_release_completions": sum(
            by_partition("cq_release_completions")
        ),
        "gids_total_cq_release_scan_cycles": sum(
            by_partition("cq_release_scan_cycles")
        ),
        "gids_total_cq_release_scan_visits": sum(
            by_partition("cq_release_scan_visits")
        ),
        "gids_total_cq_release_future_skips": sum(
            by_partition("cq_release_future_skips")
        ),
        "gids_total_cq_release_dependency_wait_events": sum(
            by_partition("cq_release_dependency_wait_events")
        ),
        "gids_total_cq_release_dependency_wait_cycles": sum(
            by_partition("cq_release_dependency_wait_cycles")
        ),
        "gids_max_cq_release_dependency_wait_cycles": max(
            by_partition("cq_release_dependency_max_wait_cycles") or [0]
        ),
        "gids_cq_release_dependency_blocked_kind": format_int_list(
            summed_list("cq_release_dependency_blocked_kind")
        ),
        "gids_cq_release_dependency_blocked_not_ready_kind": format_int_list(
            summed_list("cq_release_dependency_blocked_not_ready_kind")
        ),
        "gids_cq_release_dependency_blocked_future_kind": format_int_list(
            summed_list("cq_release_dependency_blocked_future_kind")
        ),
        "gids_cq_release_pending_dependency_kind": format_int_list(
            summed_list("cq_release_pending_dependency_kind")
        ),
        "gids_cq_release_pending_dependency_ready_kind": format_int_list(
            summed_list("cq_release_pending_dependency_ready_kind")
        ),
        "gids_cq_release_pending_dependency_not_ready_kind": format_int_list(
            summed_list("cq_release_pending_dependency_not_ready_kind")
        ),
        "gids_cq_release_pending_dependency_future_kind": format_int_list(
            summed_list("cq_release_pending_dependency_future_kind")
        ),
        "gids_cq_release_pending_dependency_unissued_kind": format_int_list(
            summed_list("cq_release_pending_dependency_unissued_kind")
        ),
        "gids_cq_release_pending_dependency_partial_kind": format_int_list(
            summed_list("cq_release_pending_dependency_partial_kind")
        ),
        "gids_cq_release_pending_dependency_issued_wait_kind": format_int_list(
            summed_list("cq_release_pending_dependency_issued_wait_kind")
        ),
        "gids_cq_release_pending_dependency_issue_after_kind": format_int_list(
            summed_list("cq_release_pending_dependency_issue_after_kind")
        ),
        "gids_cq_release_pending_dependency_dispatch_future_kind": (
            format_int_list(
                summed_list("cq_release_pending_dependency_dispatch_future_kind")
            )
        ),
        "gids_cq_release_pending_dependency_next_issue_future_kind": (
            format_int_list(
                summed_list(
                    "cq_release_pending_dependency_next_issue_future_kind"
                )
            )
        ),
        "gids_total_cq_scan_entries": sum(by_partition("cq_scan_entries")),
        "gids_total_cq_scan_rounds": sum(by_partition("cq_scan_rounds")),
        "gids_total_cq_phase_mismatches": sum(
            by_partition("cq_phase_mismatches")
        ),
        "gids_total_sq_tail_wraps": sum(by_partition("sq_tail_wraps")),
        "gids_total_sq_head_wraps": sum(by_partition("sq_head_wraps")),
        "gids_total_cq_tail_wraps": sum(by_partition("cq_tail_wraps")),
        "gids_total_cq_head_wraps": sum(by_partition("cq_head_wraps")),
        "gids_total_sq_ticket_wait_cycles": sum(
            by_partition("sq_ticket_wait_cycles")
        ),
        "gids_total_sq_ticket_turn_wait_events": sum(
            by_partition("sq_ticket_turn_wait_events")
        ),
        "gids_max_sq_ticket_turn_wait_cycles": max(
            by_partition("sq_ticket_turn_wait_max_cycles") or [0]
        ),
        "gids_total_sq_resident_ticket_events": sum(
            by_partition("sq_resident_ticket_events")
        ),
        "gids_total_sq_resident_ticket_wait_events": sum(
            by_partition("sq_resident_ticket_wait_events")
        ),
        "gids_total_sq_resident_ticket_commits": sum(
            by_partition("sq_resident_ticket_commits")
        ),
        "gids_total_sq_hole_cycles": sum(by_partition("sq_hole_cycles")),
        "gids_total_sq_doorbell_batches": sum(
            by_partition("sq_doorbell_batches")
        ),
        "gids_total_sq_doorbell_sqe_total": sum(
            by_partition("sq_doorbell_sqe_total")
        ),
        "gids_total_sq_completion_holes": sum(
            by_partition("sq_completion_holes")
        ),
        "gids_total_sq_out_of_order_completions": sum(
            by_partition("sq_out_of_order_completions")
        ),
        "gids_total_sq_head_advance_total": sum(
            by_partition("sq_head_advance_total")
        ),
        "gids_total_polling_warp_reentries": sum(
            by_partition("polling_warp_reentries")
        ),
        "gids_total_polling_warp_cycles": sum(
            by_partition("polling_warp_cycles")
        ),
        "gids_total_waiting_warp_events": sum(
            by_partition("waiting_warp_events")
        ),
        "gids_total_cid_allocations": sum(by_partition("cid_allocations")),
        "gids_total_cid_releases": sum(by_partition("cid_releases")),
        "gids_total_stall_cycles": sum(stall_cycles_by_partition),
        "gids_max_stall_cycles": max(by_partition("max_stall_cycles")),
        "gids_accesses_by_partition": format_int_list(accesses_by_partition),
        "gids_hits_by_partition": format_int_list(hits_by_partition),
        "gids_misses_by_partition": format_int_list(misses_by_partition),
        "gids_storage_reads_by_partition": format_int_list(storage_reads_by_partition),
        "gids_storage_writebacks_by_partition": format_int_list(
            storage_writebacks_by_partition
        ),
        "gids_writeback_latency_cycles_by_partition": format_int_list(
            writeback_latency_cycles_by_partition
        ),
        "gids_dram_cache_requests_by_partition": format_int_list(
            dram_cache_requests_by_partition
        ),
        "gids_dram_cache_queue_delay_by_partition": format_int_list(
            dram_cache_queue_delay_by_partition
        ),
        "gids_control_memory_requests_by_partition": format_int_list(
            control_memory_requests_by_partition
        ),
        "gids_control_native_rejections_by_partition": format_int_list(
            control_native_rejections_by_partition
        ),
        "gids_stall_cycles_by_partition": format_int_list(stall_cycles_by_partition),
    }


def extract_backend_partition_stats(
    stdout: str, known_partitions: set[int]
) -> dict[str, str | int]:
    stats: dict[int, tuple[int, int, int, int, int, int, int, int]] = {}
    completed_writes_known = False
    global_inflight_reads = ""
    inflight_limit = ""
    global_outstanding_reads = ""
    global_callback_untracked_writes = ""
    global_accepted_reads = ""
    global_completed_reads = ""
    global_accepted_writes = ""
    global_completed_writes = ""
    global_read_latency_samples = ""
    global_read_latency_sum = ""
    global_read_latency_avg = ""
    global_read_latency_p50 = ""
    global_read_latency_p90 = ""
    global_read_latency_p95 = ""
    global_read_latency_p99 = ""
    global_read_latency_max = ""
    for match in BACKEND_PARTITION_STAT_RE.finditer(stdout):
        partition = int(match.group(1))
        accepted_reads = int(match.group(2))
        completed_reads = int(match.group(3))
        accepted_writes = int(match.group(4))
        completed_writes_text = match.group(5)
        completed_writes = int(completed_writes_text or 0)
        completed_writes_known = completed_writes_known or completed_writes_text is not None
        rejected = int(match.group(6))
        rejected_inflight = int(match.group(7) or 0)
        rejected_native = int(match.group(8) or 0)
        backend_full = int(match.group(9) or 0)
        if match.group(10) is not None:
            global_inflight_reads = match.group(10)
        if match.group(11) is not None:
            inflight_limit = match.group(11)
        if match.group(12) is not None:
            global_outstanding_reads = match.group(12)
            global_callback_untracked_writes = match.group(13)
            global_accepted_reads = match.group(14)
            global_completed_reads = match.group(15)
            global_accepted_writes = match.group(16)
            global_completed_writes = match.group(17)
        stats[partition] = (
            accepted_reads,
            completed_reads,
            accepted_writes,
            completed_writes,
            rejected,
            rejected_inflight,
            rejected_native,
            backend_full,
        )

    for match in BACKEND_GLOBAL_READ_LATENCY_RE.finditer(stdout):
        global_read_latency_samples = match.group("samples")
        global_read_latency_sum = match.group("sum")
        global_read_latency_avg = match.group("avg")
        global_read_latency_p50 = match.group("p50")
        global_read_latency_p90 = match.group("p90")
        global_read_latency_p95 = match.group("p95")
        global_read_latency_p99 = match.group("p99")
        global_read_latency_max = match.group("max")

    if not stats and not known_partitions:
        return {
            "backend_active_partitions": "",
            "backend_max_partition_share": "",
            "backend_partition_cv": "",
            "backend_total_accepted_reads": "",
            "backend_total_completed_reads": "",
            "backend_total_accepted_writes": "",
            "backend_total_completed_writes": "",
            "backend_total_rejected": "",
            "backend_total_rejected_inflight": "",
            "backend_total_rejected_native": "",
            "backend_total_full_stalls": "",
            "backend_global_inflight_reads": "",
            "backend_inflight_limit": "",
            "backend_global_outstanding_reads": "",
            "backend_global_callback_untracked_writes": "",
            "backend_global_accepted_reads": "",
            "backend_global_completed_reads": "",
            "backend_global_accepted_writes": "",
            "backend_global_completed_writes": "",
            "backend_global_read_latency_samples": "",
            "backend_global_read_latency_sum": "",
            "backend_global_read_latency_avg": "",
            "backend_global_read_latency_p50": "",
            "backend_global_read_latency_p90": "",
            "backend_global_read_latency_p95": "",
            "backend_global_read_latency_p99": "",
            "backend_global_read_latency_max": "",
            "backend_accepted_reads_by_partition": "",
            "backend_accepted_writes_by_partition": "",
            "backend_completed_writes_by_partition": "",
            "backend_rejected_by_partition": "",
            "backend_rejected_inflight_by_partition": "",
            "backend_rejected_native_by_partition": "",
            "backend_full_by_partition": "",
        }

    partition_count = max(set(stats) | known_partitions) + 1
    accepted_reads_by_partition = [
        stats.get(partition, (0, 0, 0, 0, 0, 0, 0, 0))[0]
        for partition in range(partition_count)
    ]
    completed_reads_by_partition = [
        stats.get(partition, (0, 0, 0, 0, 0, 0, 0, 0))[1]
        for partition in range(partition_count)
    ]
    accepted_writes_by_partition = [
        stats.get(partition, (0, 0, 0, 0, 0, 0, 0, 0))[2]
        for partition in range(partition_count)
    ]
    completed_writes_by_partition = [
        stats.get(partition, (0, 0, 0, 0, 0, 0, 0, 0))[3]
        for partition in range(partition_count)
    ]
    rejected_by_partition = [
        stats.get(partition, (0, 0, 0, 0, 0, 0, 0, 0))[4]
        for partition in range(partition_count)
    ]
    rejected_inflight_by_partition = [
        stats.get(partition, (0, 0, 0, 0, 0, 0, 0, 0))[5]
        for partition in range(partition_count)
    ]
    rejected_native_by_partition = [
        stats.get(partition, (0, 0, 0, 0, 0, 0, 0, 0))[6]
        for partition in range(partition_count)
    ]
    backend_full_by_partition = [
        stats.get(partition, (0, 0, 0, 0, 0, 0, 0, 0))[7]
        for partition in range(partition_count)
    ]
    accepted_by_partition = [
        reads + writes
        for reads, writes in zip(accepted_reads_by_partition, accepted_writes_by_partition)
    ]
    total_accepted = sum(accepted_by_partition)
    active_partitions = sum(1 for value in accepted_by_partition if value > 0)
    max_partition_share = (
        f"{max(accepted_by_partition) / total_accepted:.6f}"
        if total_accepted
        else ""
    )

    return {
        "backend_active_partitions": active_partitions,
        "backend_max_partition_share": max_partition_share,
        "backend_partition_cv": compute_cv(accepted_by_partition),
        "backend_total_accepted_reads": sum(accepted_reads_by_partition),
        "backend_total_completed_reads": sum(completed_reads_by_partition),
        "backend_total_accepted_writes": sum(accepted_writes_by_partition),
        "backend_total_completed_writes": sum(completed_writes_by_partition)
        if completed_writes_known
        else global_completed_writes,
        "backend_total_rejected": sum(rejected_by_partition),
        "backend_total_rejected_inflight": sum(rejected_inflight_by_partition),
        "backend_total_rejected_native": sum(rejected_native_by_partition),
        "backend_total_full_stalls": sum(backend_full_by_partition),
        "backend_global_inflight_reads": global_inflight_reads,
        "backend_inflight_limit": inflight_limit,
        "backend_global_outstanding_reads": global_outstanding_reads,
        "backend_global_callback_untracked_writes": global_callback_untracked_writes,
        "backend_global_accepted_reads": global_accepted_reads,
        "backend_global_completed_reads": global_completed_reads,
        "backend_global_accepted_writes": global_accepted_writes,
        "backend_global_completed_writes": global_completed_writes,
        "backend_global_read_latency_samples": global_read_latency_samples,
        "backend_global_read_latency_sum": global_read_latency_sum,
        "backend_global_read_latency_avg": global_read_latency_avg,
        "backend_global_read_latency_p50": global_read_latency_p50,
        "backend_global_read_latency_p90": global_read_latency_p90,
        "backend_global_read_latency_p95": global_read_latency_p95,
        "backend_global_read_latency_p99": global_read_latency_p99,
        "backend_global_read_latency_max": global_read_latency_max,
        "backend_accepted_reads_by_partition": format_int_list(
            accepted_reads_by_partition
        ),
        "backend_accepted_writes_by_partition": format_int_list(
            accepted_writes_by_partition
        ),
        "backend_completed_writes_by_partition": format_int_list(
            completed_writes_by_partition
        )
        if completed_writes_known
        else "",
        "backend_rejected_by_partition": format_int_list(rejected_by_partition),
        "backend_rejected_inflight_by_partition": format_int_list(
            rejected_inflight_by_partition
        ),
        "backend_rejected_native_by_partition": format_int_list(
            rejected_native_by_partition
        ),
        "backend_full_by_partition": format_int_list(backend_full_by_partition),
    }


def run_one(
    bench: Benchmark,
    latency: int,
    queue_limit: int,
    max_cycle: int,
    completion_driven_gids_drain: str,
    gids_completion_drain_max_extra_cycle: int,
    timeout_s: int,
    timeout_signal: str,
    out_dir: Path,
    gpgpusim_config: Path,
    l2_cache_config: str,
    config_override_files: tuple[Path, ...],
    backend: str,
    config_variant: str,
    config_overrides: tuple[str, ...],
    gpgpusim_host_timing: str,
    core_granularity_profile: str,
    gids_base_backend: str,
    gids_env: tuple[str, ...],
    gids_storage_window_file: str,
    gids_storage_queue_depth_setting: str,
    gids_sq_depth_setting: str,
    gids_cq_depth_setting: str,
    gids_cid_count_setting: str,
    gids_control_addr_layout: str,
    gids_swarmio_worker_queue_size_setting: str,
    summarize_only: bool,
    gids_progress: str = "on",
    gids_progress_interval_ms: int = 10000,
) -> dict[str, str | int | float]:
    run_dir = (out_dir / config_variant / bench.name / f"{backend}_lat{latency}_q{queue_limit}").resolve()
    stdout_path = run_dir / "stdout.log"
    stderr_path = run_dir / "stderr.log"
    core_granularity_profile_path = run_dir / "core_granularity_profile.csv"
    progress_path = run_dir / "gids_progress.jsonl"
    # Keep these exports last: inherited/extra environment must not override the
    # per-run path or accidentally enable observation on a non-GIDS backend.
    progress_env = progress_environment(run_dir, backend, gids_progress,
                                        gids_progress_interval_ms)
    if summarize_only:
        required_logs = (run_dir / "gpgpusim.config", stdout_path, stderr_path)
        missing_logs = [path for path in required_logs if not path.exists()]
        if missing_logs:
            raise FileNotFoundError(
                "cannot summarize existing run; missing "
                + ", ".join(str(path) for path in missing_logs)
            )
    else:
        if run_dir.exists():
            shutil.rmtree(run_dir)
        run_dir.mkdir(parents=True, exist_ok=True)
        write_config(
            run_dir,
            gpgpusim_config,
            max_cycle,
            completion_driven_gids_drain,
            gids_completion_drain_max_extra_cycle,
            l2_cache_config,
            config_overrides,
            config_override_files,
            gpgpusim_host_timing,
        )
    core_freq_mhz, icnt_freq_mhz, l2_freq_mhz, dram_freq_mhz = extract_clock_domains(
        run_dir / "gpgpusim.config"
    )
    if not summarize_only:
        prepare_benchmark_inputs(bench, run_dir)

    cmd = benchmark_command(bench)
    run_gids_env = list(gids_env)
    run_gids_storage_window_file = ""
    if backend == "gids" and gids_storage_window_file:
        if gids_storage_window_file == "auto":
            window_path = run_dir / "gids_storage_windows.tsv"
            # Leave the file absent until gids_malloc_array/register_storage_window
            # writes the first entry.  Pre-creating an empty/header-only file lets
            # early backend construction cache an empty window set before the CUDA
            # allocation API appends the storage-backed range.
            if not summarize_only and window_path.exists():
                window_path.unlink()
        else:
            window_path = Path(gids_storage_window_file)
        run_gids_storage_window_file = str(window_path)
        run_gids_env.append(
            f"export GIDS_STORAGE_WINDOW_FILE={quote(run_gids_storage_window_file)}"
        )

    backend_env = ""
    if backend == "fixed":
        fixed_env = [
            "export GIDS_BACKEND=fixed",
            "export GIDS_ALLOW_LEGACY_BACKEND=1",
            f"export GIDS_FIXED_LATENCY={latency}",
            f"export GIDS_QUEUE_LIMIT={queue_limit}",
            *run_gids_env,
        ]
        backend_env = "\n".join(fixed_env)
    elif backend == "native":
        backend_env = "\n".join(run_gids_env)
    elif backend == "gids":
        gids_storage_queue_depth = resolve_gids_queue_resource_depth(
            gids_storage_queue_depth_setting, queue_limit
        )
        gids_sq_depth = resolve_gids_queue_resource_depth(
            gids_sq_depth_setting, queue_limit
        )
        gids_cq_depth = resolve_gids_queue_resource_depth(
            gids_cq_depth_setting, gids_sq_depth
        )
        gids_cid_count = resolve_gids_queue_resource_depth(
            gids_cid_count_setting, gids_sq_depth
        )
        gids_base_env = [
            f"export GIDS_FIXED_LATENCY={latency}",
            f"export GIDS_QUEUE_LIMIT={queue_limit}",
            "export GIDS_ENABLE=1",
            "export GIDS_ALLOW_LEGACY_BACKEND=1",
            f"export GIDS_STORAGE_LATENCY={latency}",
            f"export GIDS_STORAGE_QUEUE_DEPTH={gids_storage_queue_depth}",
            *run_gids_env,
            f"export GIDS_SQ_DEPTH={quote(str(gids_sq_depth))}",
            f"export GIDS_CQ_DEPTH={quote(str(gids_cq_depth))}",
            f"export GIDS_CID_COUNT={quote(str(gids_cid_count))}",
        ]
        if gids_base_backend == "fixed":
            gids_base_env.insert(0, "export GIDS_BACKEND=fixed")
        else:
            gids_base_env.insert(0, "export GIDS_BACKEND=native")
        backend_env = "\n".join(gids_base_env)
    profile_env = """
unset GIDS_CORE_GRANULARITY_PROFILE
unset GIDS_CORE_GRANULARITY_PROFILE_FILE
""".strip()
    if core_granularity_profile == "on":
        profile_env = f"""
export GIDS_CORE_GRANULARITY_PROFILE=1
export GIDS_CORE_GRANULARITY_PROFILE_FILE={quote(str(core_granularity_profile_path))}
""".strip()

    run_cmd = shell_join(cmd)
    if timeout_s > 0:
        run_cmd = f"timeout --signal={timeout_signal} --kill-after=5s {timeout_s}s {run_cmd}"

    bash = f"""
	set -euo pipefail
	source {quote(str(GPGPU_SETUP))}
	export LD_LIBRARY_PATH={quote(str(GPGPU_BUILD))}:${{LD_LIBRARY_PATH:-}}
	{backend_env}
	{profile_env}
	{progress_env}
exec {run_cmd}
""".strip()

    if summarize_only:
        stdout = stdout_path.read_text(encoding="utf-8", errors="replace")
        stderr = stderr_path.read_text(encoding="utf-8", errors="replace")
        proc_returncode = 0 if "GPGPU-Sim: *** exit detected ***" in stdout else 1
        elapsed: float | str = ""
    else:
        start = time.time()
        with stdout_path.open("w", encoding="utf-8", errors="replace") as out, stderr_path.open(
            "w", encoding="utf-8", errors="replace"
        ) as err:
            proc = subprocess.run(
                ["bash", "-lc", bash],
                cwd=run_dir,
                stdout=out,
                stderr=err,
                check=False,
            )
        elapsed = time.time() - start
        proc_returncode = proc.returncode
        stdout = stdout_path.read_text(encoding="utf-8", errors="replace")
        stderr = stderr_path.read_text(encoding="utf-8", errors="replace")
    timed_out = detect_wall_timeout(proc_returncode, timeout_s, timeout_signal)
    status = classify_status(proc_returncode, timed_out, stdout, stderr, backend != "native")

    enabled_partitions = extract_enabled_partitions(stdout)
    printed_partitions = set(int(x) for x in BACKEND_PRINT_RE.findall(stdout))
    backend_partition_stats = extract_backend_partition_stats(
        stdout, enabled_partitions | printed_partitions
    )
    gids_partition_stats = extract_gids_partition_stats(stdout)
    host_timing_stats = extract_host_timing_stats(stdout)
    core_granularity_stats = extract_core_granularity_profile_stats(
        core_granularity_profile_path, core_granularity_profile
    )
    progress_stats = extract_gids_progress_stats(
        progress_path, gids_progress if backend == "gids" else "off",
        gids_progress_interval_ms,
    )
    launches = len(LAUNCH_RE.findall(stdout)) + len(TRACE_KERNEL_RE.findall(stdout))
    l2_accesses = extract_last_numeric(stdout, "L2_total_cache_accesses")
    l2_misses = extract_last_numeric(stdout, "L2_total_cache_misses")
    sim_cycles = extract_last_numeric(stdout, "gpu_sim_cycle")
    tot_sim_cycles = extract_last_numeric(stdout, "gpu_tot_sim_cycle")
    final_sim_stats_present = int(
        numeric_stat_present(sim_cycles) or numeric_stat_present(tot_sim_cycles)
    )
    backend_runtime_stats_present = int(bool(printed_partitions))
    gids_runtime_stats_present = int(bool(GIDS_PARTITION_STAT_RE.search(stdout)))
    timebox_missing_final_stats = int(
        timed_out and status == "TIMEBOX_OK" and not final_sim_stats_present
    )

    gpgpusim_result_path = run_dir / "gpgpusim.result"

    row: dict[str, str | int | float] = {
        "benchmark": bench.name,
        "suite": bench.suite,
        "expected_class": bench.expected_class,
        "benchmark_workdir": bench.workdir,
        "main_reason": bench.main_reason,
        "config_variant": config_variant,
        "gpgpusim_config_source": str(gpgpusim_config),
        "gpgpusim_config_run": str(run_dir / "gpgpusim.config"),
        "config_override_files": ";".join(str(path) for path in config_override_files),
        "config_overrides": ";".join(config_overrides),
        "gpgpusim_host_timing": gpgpusim_host_timing,
        "accelsim_core_freq_mhz": core_freq_mhz,
        "accelsim_icnt_freq_mhz": icnt_freq_mhz,
        "accelsim_l2_freq_mhz": l2_freq_mhz,
        "accelsim_dram_freq_mhz": dram_freq_mhz,
        "backend": backend,
        "latency": latency,
        "queue_limit": queue_limit,
        "gids_config_storage_queue_depth": resolve_gids_queue_resource_depth(
            gids_storage_queue_depth_setting, queue_limit
        ),
        "gids_config_sq_depth": resolve_gids_queue_resource_depth(
            gids_sq_depth_setting, queue_limit
        ),
        "gids_config_cq_depth": resolve_gids_queue_resource_depth(
            gids_cq_depth_setting,
            resolve_gids_queue_resource_depth(gids_sq_depth_setting, queue_limit),
        ),
        "gids_config_cid_count": resolve_gids_queue_resource_depth(
            gids_cid_count_setting,
            resolve_gids_queue_resource_depth(gids_sq_depth_setting, queue_limit),
        ),
        "gids_config_swarmio_worker_queue_size": gids_swarmio_worker_queue_size_setting,
        "gids_control_addr_layout": gids_control_addr_layout,
        "l2_cache_config": l2_cache_config,
        "status": status,
        "exit_code": proc_returncode,
        "seconds": round(elapsed, 3) if isinstance(elapsed, float) else elapsed,
        "summary_recovered_from_logs": int(summarize_only),
        "timeout_seconds": timeout_s,
        "timeout_signal": timeout_signal,
        "timed_out": int(timed_out),
        "final_sim_stats_present": final_sim_stats_present,
        "backend_runtime_stats_present": backend_runtime_stats_present,
        "gids_runtime_stats_present": gids_runtime_stats_present,
        "timebox_missing_final_stats": timebox_missing_final_stats,
        "backend_enabled_partitions": len(enabled_partitions | printed_partitions),
        "backend_runtime_print_partitions": len(printed_partitions),
        **backend_partition_stats,
        **gids_partition_stats,
        **host_timing_stats,
        **core_granularity_stats,
        **progress_stats,
        "kernel_launches": launches,
        "max_cycle_hit": int("break due to reaching the maximum cycles" in stdout),
        "gids_completion_driven_drain": int(
            "GIDS completion-driven max-cycle drain started" in stdout
        ),
        "gids_completion_drain_limit_hit": int(
            "GIDS completion-driven drain hit extra-cycle limit" in stdout
        ),
        "l2_accesses": l2_accesses,
        "l2_misses": l2_misses,
        "l2_miss_rate": compute_ratio(l2_misses, l2_accesses),
        "l2_pending_hits": extract_last_numeric(stdout, "L2_total_cache_pending_hits"),
        "l2_reservation_fails": extract_last_numeric(stdout, "L2_total_cache_reservation_fails"),
        "l2_bw_gbs": extract_last_numeric(stdout, "L2_BW"),
        "l2_bw_total_gbs": extract_last_numeric(stdout, "L2_BW_total"),
        "sim_cycles": sim_cycles,
        "tot_sim_cycles": tot_sim_cycles,
        "sim_insn": extract_last_numeric(stdout, "gpu_sim_insn"),
        "tot_sim_insn": extract_last_numeric(stdout, "gpu_tot_sim_insn"),
        "ipc": extract_last_numeric(stdout, "gpu_ipc"),
        "tot_ipc": extract_last_numeric(stdout, "gpu_tot_ipc"),
        "stall_dramfull": extract_last_numeric(stdout, "gpu_stall_dramfull"),
        "stall_icnt2sh": extract_last_numeric(stdout, "gpu_stall_icnt2sh"),
        "mem_read_global": extract_last_numeric(stdout, "gpgpu_n_mem_read_global"),
        "mem_write_global": extract_last_numeric(stdout, "gpgpu_n_mem_write_global"),
        "load_insn": extract_last_numeric(stdout, "gpgpu_n_load_insn"),
        "store_insn": extract_last_numeric(stdout, "gpgpu_n_store_insn"),
        "stall_shd_mem": extract_last_numeric(stdout, "gpgpu_n_stall_shd_mem"),
        "scheduler_samples": extract_last_numeric(
            stdout, "gpgpu_scheduler_samples"
        ),
        "scheduler_active_warp_sum": extract_last_numeric(
            stdout, "gpgpu_scheduler_active_warp_sum"
        ),
        "scheduler_eligible_warp_sum": extract_last_numeric(
            stdout, "gpgpu_scheduler_eligible_warp_sum"
        ),
        "scheduler_no_active_samples": extract_last_numeric(
            stdout, "gpgpu_scheduler_no_active_samples"
        ),
        "scheduler_no_eligible_active_samples": extract_last_numeric(
            stdout, "gpgpu_scheduler_no_eligible_active_samples"
        ),
        "scheduler_issue_active_samples": extract_last_numeric(
            stdout, "gpgpu_scheduler_issue_active_samples"
        ),
        "scheduler_active_warp_max": extract_last_numeric(
            stdout, "gpgpu_scheduler_active_warp_max"
        ),
        "scheduler_eligible_warp_max": extract_last_numeric(
            stdout, "gpgpu_scheduler_eligible_warp_max"
        ),
        "l1cache_bkconflict": extract_last_numeric(stdout, "gpgpu_n_l1cache_bkconflict"),
        "stdout": str(stdout_path),
        "stderr": str(stderr_path),
        "gpgpusim_result": str(gpgpusim_result_path),
        "command": shell_join(cmd),
        "gids_storage_window_file": run_gids_storage_window_file,
    }
    row.update(derive_analysis_stats(row))
    write_analysis_logs(run_dir, row)
    return row


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--latencies",
        default="1,10,50,190",
        help="Comma-separated fixed latency cycle values.",
    )
    parser.add_argument(
        "--queue-limits",
        default=str(ACCELSIM_DRAM_SCHED_QUEUE_SIZE),
        help="Comma-separated GIDS_QUEUE_LIMIT values.",
    )
    parser.add_argument(
        "--backend",
        choices=("fixed", "gids", "native"),
        default="fixed",
        help=(
            "Use the fixed-latency external backend, GIDS, or the native "
            "Accel-Sim DRAM path."
        ),
    )
    parser.add_argument(
        "--config-variant",
        choices=sorted(CONFIG_VARIANTS),
        default="canonical",
        help="Accel-Sim geometry override preset.",
    )
    parser.add_argument(
        "--config-overrides",
        default="",
        help="Extra semicolon-separated gpgpusim.config override lines applied after the variant.",
    )
    parser.add_argument(
        "--gpgpusim-config",
        type=Path,
        default=GPGPU_CONFIG,
        help=(
            "Base AccelSim/GPGPU-Sim config to copy into each run directory. "
            "Relative paths are resolved from the current directory, the integration root, then the workspace root."
        ),
    )
    parser.add_argument(
        "--accelsim-config-override-file",
        type=Path,
        action="append",
        default=[],
        help=(
            "Apply an AccelSim/GPGPU-Sim config fragment after --config-variant "
            "and --config-overrides. May be specified multiple times."
        ),
    )
    parser.add_argument("--max-cycle", type=int, default=50_000)
    parser.add_argument(
        "--completion-driven-gids-drain",
        choices=("on", "off"),
        default="off",
        help=(
            "When on, writes -gpgpu_gids_completion_driven_drain=1 so a "
            "GIDS run that reaches --max-cycle keeps cycling while GIDS "
            "storage/cache/control/native-DRAM work is still outstanding."
        ),
    )
    parser.add_argument(
        "--gids-completion-drain-max-extra-cycle",
        type=int,
        default=0,
        help=(
            "Extra-cycle guard for --completion-driven-gids-drain. 0 means "
            "no simulator-side extra-cycle limit; keep a wall timeout for "
            "long graph validation rows."
        ),
    )
    parser.add_argument(
        "--timeout",
        type=int,
        default=0,
        help="Per-run wall-clock timeout in seconds. The default 0 disables it.",
    )
    parser.add_argument(
        "--timeout-signal",
        choices=("auto", "TERM", "INT"),
        default="auto",
        help=(
            "Signal passed to GNU timeout before --kill-after. auto uses INT "
            "for --backend gids so AccelSim can save a diagnostic partial snapshot, "
            "and TERM for legacy non-GIDS rows."
        ),
    )
    parser.add_argument(
        "--gids-progress", choices=("on", "off"), default="on",
        help=("Write diagnostic partial JSONL progress for the gids backend. "
              "These snapshots never count as final statistics or clean drain."),
    )
    parser.add_argument(
        "--gids-progress-interval-ms", type=int, default=10000,
        help=("Wall-clock progress interval in milliseconds (nonnegative). "
              "0 disables periodic snapshots, retaining start/interrupt/end."),
    )
    parser.add_argument("--jobs", type=int, default=min(os.cpu_count() or 1, 32))
    parser.add_argument(
        "--gpgpusim-host-timing",
        choices=("on", "off"),
        default="off",
        help=(
            "Accept the legacy GIDS host-stage timing switch. Accel-Sim 2.0 "
            "uses its native performance counters; off is the default."
        ),
    )
    parser.add_argument(
        "--core-granularity-profile",
        choices=("on", "off"),
        default="off",
        help=(
            "Enable coalesced core memory granularity profiling. When on, each "
            "run writes core_granularity_profile.csv in its run directory."
        ),
    )
    parser.add_argument(
        "--gids-storage-base",
        default="0",
        help="GIDS_STORAGE_BASE for --backend gids.",
    )
    parser.add_argument(
        "--gids-base-backend",
        choices=("native", "fixed"),
        default="native",
        help=(
            "Base HBM path used by --backend gids. native keeps normal memory "
            "on AccelSim DRAM and injects GIDS HBM traffic into native dram_t."
        ),
    )
    parser.add_argument(
        "--gids-architecture-mode",
        choices=("native", "legacy"),
        default="native",
        help=(
            "native models BaM-like GIDS by issuing cache metadata, DRAM-cache, "
            "and control structures through AccelSim native DRAM events. legacy "
            "allows old synthetic latency/bandwidth sensitivity knobs."
        ),
    )
    parser.add_argument(
        "--gids-storage-size",
        default="0",
        help="GIDS_STORAGE_SIZE for --backend gids. 0 means all addresses.",
    )
    parser.add_argument(
        "--gids-storage-api",
        choices=("legacy", "explicit"),
        default="legacy",
        help=(
            "Storage address API: legacy retains frozen window/range behavior; "
            "explicit accepts only live gids::storage_array registrations and "
            "keeps all other CUDA memory native."
        ),
    )
    parser.add_argument(
        "--gids-storage-window-file",
        default="",
        help=(
            "GIDS_STORAGE_WINDOW_FILE for --backend gids. Use 'auto' to create "
            "one per-run window file that benchmark-side gids_malloc helpers "
            "append to. When set, only registered windows are storage-backed."
        ),
    )
    parser.add_argument(
        "--gids-storage-window-strict",
        choices=("0", "1"),
        default="1",
        help=(
            "GIDS_STORAGE_WINDOW_STRICT. 1 aborts on malformed registered "
            "window lines; missing/empty files are allowed for lazy allocation."
        ),
    )
    parser.add_argument(
        "--gids-storage-window-reload-cycles",
        default="1024",
        help=(
            "GIDS_STORAGE_WINDOW_RELOAD_CYCLES. The backend lazily reloads the "
            "window file so benchmark-side allocations can register after init."
        ),
    )
    parser.add_argument(
        "--gids-storage-window-fallback",
        choices=("none", "legacy"),
        default="none",
        help=(
            "GIDS_STORAGE_WINDOW_FALLBACK. legacy falls back to "
            "GIDS_STORAGE_BASE/SIZE when a configured window file has no "
            "registered windows, allowing GIDS runs without gids_malloc_array."
        ),
    )
    parser.add_argument(
        "--gids-page-size",
        default="4096",
        help="GIDS_CACHE_PAGE_SIZE for --backend gids.",
    )
    parser.add_argument(
        "--gids-cache-capacity",
        default=str(64 * 1024 * 1024),
        help="GIDS_CACHE_CAPACITY_BYTES for --backend gids.",
    )
    parser.add_argument(
        "--gids-num-queues",
        default="1",
        help="GIDS_NUM_QUEUES for --backend gids.",
    )
    parser.add_argument(
        "--gids-hit-cycles",
        default="0",
        help=argparse.SUPPRESS,
    )
    parser.add_argument(
        "--gids-miss-issue-cycles",
        default="0",
        help=argparse.SUPPRESS,
    )
    parser.add_argument(
        "--gids-busy-wait-cycles",
        default="0",
        help=argparse.SUPPRESS,
    )
    parser.add_argument(
        "--gids-fill-cycles",
        default="0",
        help=argparse.SUPPRESS,
    )
    parser.add_argument(
        "--gids-cache-metadata-latency",
        default="0",
        help=argparse.SUPPRESS,
    )
    parser.add_argument(
        "--gids-cache-metadata-bytes",
        default="64",
        help="GIDS_CACHE_METADATA_BYTES charged per software cache metadata access.",
    )
    parser.add_argument(
        "--gids-cache-metadata-bw-bytes-per-cycle",
        default="0",
        help=argparse.SUPPRESS,
    )
    parser.add_argument(
        "--gids-cache-replacement",
        choices=("clock", "lru"),
        default="clock",
        help="GIDS_CACHE_REPLACEMENT policy for the software DRAM cache.",
    )
    parser.add_argument(
        "--gids-logical-access-latency",
        default="0",
        help=argparse.SUPPRESS,
    )
    parser.add_argument(
        "--gids-logical-access-unit-bytes",
        default="0",
        help=(
            "GIDS_LOGICAL_ACCESS_UNIT_BYTES. 0 disables op splitting and keeps "
            "one logical op per mem_fetch."
        ),
    )
    parser.add_argument(
        "--gids-logical-access-bw-bytes-per-cycle",
        default="0",
        help=argparse.SUPPRESS,
    )
    parser.add_argument(
        "--gids-dram-cache-latency",
        default="0",
        help=argparse.SUPPRESS,
    )
    parser.add_argument(
        "--gids-dram-cache-bw-bytes-per-cycle",
        default="0",
        help=argparse.SUPPRESS,
    )
    parser.add_argument(
        "--gids-dram-cache-queue-depth",
        default="0",
        help=(
            "GIDS_DRAM_CACHE_QUEUE_DEPTH for --backend gids. "
            "0 means unbounded."
        ),
    )
    parser.add_argument(
        "--gids-dram-cache-path",
        choices=("native", "local"),
        default="native",
        help=(
            "GIDS_DRAM_CACHE_PATH. local uses the lightweight serialized port; "
            "native injects GIDS DRAM-cache traffic into AccelSim dram_t."
        ),
    )
    parser.add_argument(
        "--gids-dram-cache-base",
        default="0",
        help="GIDS_DRAM_CACHE_BASE, the modeled HBM base address for cache slots.",
    )
    parser.add_argument(
        "--gids-dram-cache-native-req-bytes",
        default="32",
        help=(
            "GIDS_DRAM_CACHE_NATIVE_REQ_BYTES. Page fills are split into this "
            "many bytes per native AccelSim DRAM request."
        ),
    )
    parser.add_argument(
        "--gids-control-path",
        choices=("native", "local"),
        default="native",
        help=(
            "GIDS_CONTROL_PATH. native injects BaM software metadata and "
            "SQ/CQ control-structure accesses into AccelSim dram_t."
        ),
    )
    parser.add_argument(
        "--gids-control-base",
        default="0",
        help=(
            "GIDS_CONTROL_BASE for memory-resident BaM metadata/SQ/CQ "
            "structures. 0 places it after the modeled DRAM-cache region."
        ),
    )
    parser.add_argument(
        "--gids-control-latency",
        default="0",
        help=argparse.SUPPRESS,
    )
    parser.add_argument(
        "--gids-control-bw-bytes-per-cycle",
        default="0",
        help=argparse.SUPPRESS,
    )
    parser.add_argument(
        "--gids-control-queue-depth",
        default="0",
        help="GIDS_CONTROL_QUEUE_DEPTH for pending control HBM events. 0 is unbounded.",
    )
    parser.add_argument(
        "--gids-control-native-req-bytes",
        default="32",
        help=(
            "GIDS_CONTROL_NATIVE_REQ_BYTES. Metadata and SQ/CQ accesses are "
            "split into this many bytes per native AccelSim DRAM request."
        ),
    )
    parser.add_argument(
        "--gids-control-addr-layout",
        choices=("bam_buffered", "bam_contiguous", "legacy_partition_stride"),
        default="bam_buffered",
        help=(
            "GIDS_CONTROL_ADDR_LAYOUT. bam_buffered models BaM's separate "
            "GPU allocations for SQ/CQ/CID/page-cache metadata buffers and "
            "lets their allocation colors distribute over native HBM "
            "partitions. bam_contiguous preserves the previous per-kind "
            "contiguous region map; legacy_partition_stride preserves the "
            "old partition-local synthetic map for historical comparison."
        ),
    )
    parser.add_argument(
        "--gids-sq-entry-bytes",
        default="64",
        help="GIDS_SQ_ENTRY_BYTES, matching NVMe SQE size by default.",
    )
    parser.add_argument(
        "--gids-cq-entry-bytes",
        default="16",
        help="GIDS_CQ_ENTRY_BYTES, matching NVMe CQE size by default.",
    )
    parser.add_argument(
        "--gids-doorbell-bytes",
        default="4",
        help="GIDS_DOORBELL_BYTES for SQ/CQ doorbell MMIO-like writes.",
    )
    parser.add_argument(
        "--gids-bam-prp-entry-bytes",
        default="8",
        help="GIDS_BAM_PRP_ENTRY_BYTES for BaM page_cache_d_t PRP1/PRP2 table reads.",
    )
    parser.add_argument(
        "--gids-bam-prp2-enable",
        choices=("auto", "0", "1"),
        default="auto",
        help=(
            "GIDS_BAM_PRP2_ENABLE. auto follows the backend default, which "
            "enables PRP2 when a page spans more than one 4 KiB NVMe page."
        ),
    )
    parser.add_argument(
        "--gids-bam-nvm-cmd-header-bytes",
        default="8",
        help="GIDS_BAM_NVM_CMD_HEADER_BYTES for BaM nvm_cmd_header construction.",
    )
    parser.add_argument(
        "--gids-bam-nvm-cmd-data-ptr-bytes",
        default="16",
        help="GIDS_BAM_NVM_CMD_DATA_PTR_BYTES for BaM nvm_cmd_data_ptr/PRP fields.",
    )
    parser.add_argument(
        "--gids-bam-nvm-cmd-rw-blks-bytes",
        default="12",
        help="GIDS_BAM_NVM_CMD_RW_BLKS_BYTES for BaM nvm_cmd_rw_blks construction.",
    )
    parser.add_argument(
        "--gids-bam-second-read",
        choices=("0", "1"),
        default="0",
        help=(
            "GIDS_BAM_IO_CONSISTENCY_SECOND_READ. 1 approximates BaM artifact "
            "enqueue_second() for read visibility experiments; keep 0 for the "
            "baseline architecture model."
        ),
    )
    parser.add_argument(
        "--gids-target-miops",
        default="0",
        help="GIDS_STORAGE_TARGET_MIOPS for --backend gids.",
    )
    parser.add_argument(
        "--gids-target-partitions",
        default="1",
        help=(
            "GIDS_STORAGE_TARGET_PARTITIONS divisor. The integrated storage "
            "scheduler is global; leave this at 1 when GIDS_STORAGE_TARGET_MIOPS "
            "is already a global device/service envelope."
        ),
    )
    parser.add_argument(
        "--gids-target-unit-bytes",
        default="512",
        help=(
            "GIDS_STORAGE_TARGET_UNIT_BYTES for --backend gids. "
            "Use 512 for SwarmIO-style IO-unit MIOPS, or the request size "
            "when calibrating against device-level request MIOPS."
        ),
    )
    parser.add_argument(
        "--gids-storage-backend-model",
        choices=("target_ssd_envelope", "swarmio_artifact"),
        default="swarmio_artifact",
        help=(
            "GIDS_STORAGE_BACKEND_MODEL. target_ssd_envelope keeps the SSD "
            "latency/throughput envelope and PCIe P2P events; swarmio_artifact "
            "also models SwarmIO dispatcher, worker, and commit queues."
        ),
    )
    parser.add_argument(
        "--gids-sched-instances",
        default="1",
        help="GIDS_STORAGE_SCHED_INSTANCES for --backend gids.",
    )
    parser.add_argument(
        "--gids-swarmio-io-unit-bytes",
        default="512",
        help="GIDS_SWARMIO_IO_UNIT_BYTES for SwarmIO-style storage timing.",
    )
    parser.add_argument(
        "--gids-swarmio-read-min-latency",
        default="0",
        help="GIDS_SWARMIO_READ_MIN_LATENCY; 0 derives from storage latency.",
    )
    parser.add_argument(
        "--gids-swarmio-write-min-latency",
        default="0",
        help="GIDS_SWARMIO_WRITE_MIN_LATENCY; 0 derives from storage latency.",
    )
    parser.add_argument(
        "--gids-swarmio-read-sched-cycles",
        default="0",
        help="GIDS_SWARMIO_READ_SCHED_CYCLES; 0 derives from target MIOPS.",
    )
    parser.add_argument(
        "--gids-swarmio-write-sched-cycles",
        default="0",
        help="GIDS_SWARMIO_WRITE_SCHED_CYCLES; 0 derives from target MIOPS.",
    )
    parser.add_argument(
        "--gids-swarmio-service-units",
        default="16",
        help="GIDS_SWARMIO_NUM_SERVICE_UNITS, matching SwarmIO artifact default.",
    )
    parser.add_argument(
        "--gids-swarmio-workers-per-service-unit",
        default="1",
        help="GIDS_SWARMIO_WORKERS_PER_SERVICE_UNIT.",
    )
    parser.add_argument(
        "--gids-swarmio-max-fetch-sqes",
        default="1024",
        help="GIDS_SWARMIO_MAX_FETCH_SQES dispatcher batch metadata.",
    )
    parser.add_argument(
        "--gids-swarmio-worker-queue-size",
        default="4096",
        help=(
            "GIDS_SWARMIO_WORKER_QUEUE_SIZE local worker queue depth. The "
            "4096 default matches the Makefile/Kbuild fallback; checked-in "
            "SwarmIO production configs use 32768."
        ),
    )
    parser.add_argument(
        "--gids-swarmio-commit-queue-size",
        default="0",
        help="GIDS_SWARMIO_COMMIT_QUEUE_SIZE per service-unit commit queue depth; 0 derives from SwarmIO NR_COMMIT_QUEUE_SIZE * workers_per_service_unit.",
    )
    parser.add_argument(
        "--gids-swarmio-dma-batch-size",
        default="16",
        help="GIDS_SWARMIO_DMA_BATCH_SIZE metadata from SwarmIO artifact.",
    )
    parser.add_argument(
        "--gids-swarmio-dma-descs-per-worker",
        default="32",
        help="GIDS_SWARMIO_DMA_DESCS_PER_WORKER metadata from SwarmIO artifact.",
    )
    parser.add_argument(
        "--gids-swarmio-worker-dma-issue-cycles",
        default="0",
        help="GIDS_SWARMIO_WORKER_DMA_ISSUE_CYCLES per worker DMA batch.",
    )
    parser.add_argument(
        "--gids-swarmio-commit-cycles",
        default="0",
        help="GIDS_SWARMIO_COMMIT_CYCLES per SwarmIO commit queue completion.",
    )
    parser.add_argument(
        "--gids-swarmio-aggregated-timing",
        choices=("0", "1"),
        default="1",
        help="GIDS_SWARMIO_AGGREGATED_TIMING metadata flag.",
    )
    parser.add_argument(
        "--gids-swarmio-dsa-peak-miops",
        default="10.0",
        help="GIDS_SWARMIO_DSA_PEAK_MIOPS, per DSA device peak envelope.",
    )
    parser.add_argument(
        "--gids-swarmio-service-units-per-dsa",
        default="4",
        help="GIDS_SWARMIO_SERVICE_UNITS_PER_DSA from the SwarmIO setup.",
    )
    parser.add_argument(
        "--gids-swarmio-sustained-efficiency",
        default="0.966",
        help="GIDS_SWARMIO_SUSTAINED_EFFICIENCY for paper-scale sustained IOPS.",
    )
    parser.add_argument(
        "--gids-swarmio-nonagg-timing-cap-miops",
        default="11.1",
        help="GIDS_SWARMIO_NONAGG_TIMING_CAP_MIOPS for non-aggregated timing updates.",
    )
    parser.add_argument(
        "--gids-write-allocate",
        choices=("0", "1"),
        default="1",
        help="GIDS_WRITE_ALLOCATE for --backend gids.",
    )
    parser.add_argument(
        "--gids-direct-io-mode",
        choices=("0", "1"),
        default="0",
        help=(
            "GIDS_DIRECT_IO_MODE. 1 models BaM nvm-block-bench style raw "
            "GPU command production and bypasses software DRAM-cache lookup/fill."
        ),
    )
    parser.add_argument(
        "--gids-intercept-path",
        choices=("l2_miss", "pre_l2_pseudo_op"),
        default="pre_l2_pseudo_op",
        help=(
            "GIDS_INTERCEPT_PATH. Native architecture runs default to "
            "pre_l2_pseudo_op so selective storage-window accesses enter the "
            "BaM-like software cache before normal L1/L2 ownership. Use "
            "l2_miss explicitly for the legacy backend diversion path."
        ),
    )
    parser.add_argument(
        "--gids-completion-path",
        choices=("original_mem_fetch", "cache_slot_replay"),
        default="cache_slot_replay",
        help=(
            "GIDS_COMPLETION_PATH. Native architecture runs default to "
            "cache_slot_replay, which releases the shader token after native "
            "cache-slot HBM replay accounting completes. Use "
            "original_mem_fetch explicitly for legacy completion behavior."
        ),
    )
    parser.add_argument(
        "--gids-micro-op-stream-policy",
        choices=("unified", "split_replay", "async_replay"),
        default="unified",
        help=(
            "GIDS_MICRO_OP_STREAM_POLICY. unified preserves the BaM-like "
            "single same-warp pseudo-op readiness stream. split_replay gives "
            "CACHE_SLOT_REPLAY its own stream. async_replay treats replay "
            "token issue as SM-resource-only and does not update source-warp "
            "readiness; use only for optimized/reference-reuse ablation rows."
        ),
    )
    parser.add_argument(
        "--gids-storage-queue-depth",
        default="0",
        help=(
            "GIDS_STORAGE_QUEUE_DEPTH for --backend gids. 0 disables the extra "
            "target-storage inflight cap so BaM SQ/CQ/CID depth provides queue "
            "pressure. Use queue_limit to reproduce the old per-run cap."
        ),
    )
    parser.add_argument(
        "--gids-sq-depth",
        default="auto",
        help=(
            "GIDS_SQ_DEPTH for --backend gids. auto uses the per-run queue "
            "limit unless an explicit depth is provided."
        ),
    )
    parser.add_argument(
        "--gids-cq-depth",
        default="auto",
        help="GIDS_CQ_DEPTH for --backend gids. auto follows GIDS_SQ_DEPTH.",
    )
    parser.add_argument(
        "--gids-cid-count",
        default="auto",
        help="GIDS_CID_COUNT for --backend gids. auto follows GIDS_SQ_DEPTH.",
    )
    parser.add_argument(
        "--gids-sq-doorbell-cycles",
        default="0",
        help="GIDS_SQ_DOORBELL_CYCLES for BaM-like SQ doorbell overhead.",
    )
    parser.add_argument(
        "--gids-cq-doorbell-cycles",
        default="0",
        help="GIDS_CQ_DOORBELL_CYCLES for BaM-like CQ head doorbell overhead.",
    )
    parser.add_argument(
        "--gids-cq-poll-cycles",
        default="0",
        help="GIDS_CQ_POLL_CYCLES for BaM-like completion polling overhead.",
    )
    parser.add_argument(
        "--gids-cq-scan-depth",
        default="0",
        help=(
            "GIDS_CQ_SCAN_DEPTH for BaM-like CQ polling. 0 scans CQ_DEPTH-1."
        ),
    )
    parser.add_argument(
        "--gids-pcie-fabric-bytes-per-cycle",
        default="64",
        help=(
            "GIDS_PCIE_FABRIC_BYTES_PER_CYCLE for GPU-SSD P2P fabric events. "
            "Default preserves the active single-lane model bandwidth."
        ),
    )
    parser.add_argument(
        "--gids-pcie-fabric-base-cycles",
        default="0",
        help="GIDS_PCIE_FABRIC_BASE_CYCLES added to each modeled P2P fabric event.",
    )
    parser.add_argument(
        "--gids-pcie-fabric-g2d-lanes",
        default="1",
        help="GIDS_PCIE_FABRIC_G2D_LANES for SQE/PRP/write-DMA GPU-to-device traffic.",
    )
    parser.add_argument(
        "--gids-pcie-fabric-d2g-lanes",
        default="1",
        help="GIDS_PCIE_FABRIC_D2G_LANES for read-DMA/CQE device-to-GPU traffic.",
    )
    parser.add_argument(
        "--gids-pcie-fabric-mmio-lanes",
        default="1",
        help="GIDS_PCIE_FABRIC_MMIO_LANES for MMIO doorbell traffic.",
    )
    parser.add_argument(
        "--extra-env",
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help="Additional environment variable exported for every benchmark run.",
    )
    parser.add_argument(
        "--summary-check",
        choices=("on", "off"),
        default="on",
        help="Run scripts/check_summary.py after writing summary.csv.",
    )
    parser.add_argument(
        "--summary-check-mode",
        choices=("auto", "bounded", "unbounded"),
        default="auto",
        help="Mode passed to check_summary.py for bounded/unbounded interpretation.",
    )
    parser.add_argument(
        "--summary-check-fail-on",
        choices=("P0", "P1", "P2", "never"),
        default="never",
        help=(
            "Quality-gate severity for the automatic post-run summary check. "
            "The default writes summary_check.txt/json without failing the matrix run."
        ),
    )
    parser.add_argument(
        "--summary-check-expected-partitions",
        default="auto",
        help=(
            "Expected backend partitions for check_summary.py. Use auto for the "
            "script default, none to disable the partition-count check, or an "
            "explicit integer."
        ),
    )
    parser.add_argument(
        "--summarize-only",
        action="store_true",
        help=(
            "Rebuild summary.csv and summary-check reports from existing "
            "per-run stdout/stderr logs without rerunning AccelSim."
        ),
    )
    parser.add_argument("--limit", type=int, default=0, help="Limit benchmark count for smoke tests.")
    parser.add_argument(
        "--preset",
        choices=sorted(BENCHMARK_PRESETS),
        default="accelsim_gids_main",
        help="Built-in benchmark preset.",
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=None,
        help="Load benchmarks from a TSV manifest instead of --preset.",
    )
    parser.add_argument(
        "--benchmarks",
        default="",
        help="Comma-separated benchmark names to run. Defaults to the built-in matrix.",
    )
    parser.add_argument(
        "--benchmark-selection-file",
        type=Path,
        default=None,
        help=(
            "TSV with run and name columns. Rows with run=1 are selected. "
            "When used with the default main preset, optional main rows are also available."
        ),
    )
    parser.add_argument(
        "--list-benchmarks",
        action="store_true",
        help="List selected benchmarks and exit without running Accel-Sim.",
    )
    parser.add_argument(
        "--a100-l2-8mb",
        action="store_true",
        help=f"Override A100 L2 to about 8 MiB using {A100_L2_8MB_CONFIG}.",
    )
    parser.add_argument(
        "--l2-cache-config",
        default="",
        help="Explicit -gpgpu_cache:dl2 override. Takes precedence over --a100-l2-8mb.",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=INTEGRATION_ROOT / "results" / "fixed_backend_matrix",
    )
    args = parser.parse_args()
    if args.gids_storage_api == "explicit":
        if args.backend != "gids":
            parser.error("--gids-storage-api explicit requires --backend gids")
        if args.gids_storage_window_file or args.gids_storage_window_fallback != "none":
            parser.error("explicit storage API cannot mix TSV windows or legacy fallback")
        if cli_numeric_nonzero(args.gids_storage_base) or cli_numeric_nonzero(args.gids_storage_size):
            parser.error("explicit storage API cannot mix legacy storage base/size ranges")
    args.timeout_signal = resolve_timeout_signal(args.timeout_signal, args.backend)
    if args.gids_progress_interval_ms < 0:
        parser.error("--gids-progress-interval-ms must be nonnegative")
    if args.gids_architecture_mode == "native":
        additive_timing_knobs = (
            ("--gids-hit-cycles", args.gids_hit_cycles),
            ("--gids-miss-issue-cycles", args.gids_miss_issue_cycles),
            ("--gids-busy-wait-cycles", args.gids_busy_wait_cycles),
            ("--gids-fill-cycles", args.gids_fill_cycles),
            ("--gids-cache-metadata-latency", args.gids_cache_metadata_latency),
            (
                "--gids-cache-metadata-bw-bytes-per-cycle",
                args.gids_cache_metadata_bw_bytes_per_cycle,
            ),
            ("--gids-logical-access-latency", args.gids_logical_access_latency),
            (
                "--gids-logical-access-bw-bytes-per-cycle",
                args.gids_logical_access_bw_bytes_per_cycle,
            ),
            ("--gids-dram-cache-latency", args.gids_dram_cache_latency),
            (
                "--gids-dram-cache-bw-bytes-per-cycle",
                args.gids_dram_cache_bw_bytes_per_cycle,
            ),
            ("--gids-control-latency", args.gids_control_latency),
            (
                "--gids-control-bw-bytes-per-cycle",
                args.gids_control_bw_bytes_per_cycle,
            ),
        )
        nonzero_knobs = [
            name
            for name, value in additive_timing_knobs
            if cli_numeric_nonzero(value)
        ]
        if nonzero_knobs:
            parser.error(
                "native GIDS architecture mode rejects additive timing knobs: "
                + ", ".join(nonzero_knobs)
                + ". Use native metadata/control/HBM traffic, or use "
                "--gids-architecture-mode legacy for old sensitivity runs."
            )

    gpgpusim_config = resolve_input_path(args.gpgpusim_config)
    config_override_files = tuple(resolve_input_path(path) for path in args.accelsim_config_override_file)
    l2_cache_config = args.l2_cache_config or (A100_L2_8MB_CONFIG if args.a100_l2_8mb else "")
    config_overrides = CONFIG_VARIANTS[args.config_variant]
    if args.config_overrides:
        config_overrides += tuple(
            item.strip() for item in args.config_overrides.split(";") if item.strip()
        )
    extra_env: list[str] = []
    for item in args.extra_env:
        if "=" not in item:
            raise ValueError("--extra-env values must use KEY=VALUE")
        key, value = item.split("=", 1)
        if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", key):
            raise ValueError(f"invalid environment variable name: {key}")
        if key in {"GIDS_PROGRESS_FILE", "GIDS_PROGRESS_INTERVAL_MS"}:
            parser.error(f"{key} is runner-owned; use --gids-progress / --gids-progress-interval-ms")
        if key == "GIDS_STORAGE_API_MODE":
            parser.error("GIDS_STORAGE_API_MODE is runner-owned; use --gids-storage-api")
        if args.gids_storage_api == "explicit" and key in {
            "GIDS_STORAGE_WINDOW_FILE", "GIDS_STORAGE_WINDOW_FALLBACK",
            "GIDS_STORAGE_BASE", "GIDS_STORAGE_SIZE", "GIDS_ENABLE",
        }:
            parser.error(f"{key} conflicts with explicit storage API routing")
        extra_env.append(f"export {key}={quote(value)}")
    # Explicit mode must not inherit a stale path from a previous TSV run.
    if args.gids_storage_api == "explicit":
        extra_env.append("unset GIDS_STORAGE_WINDOW_FILE")
    gids_env_list = [
        f"export GIDS_STORAGE_API_MODE={quote(args.gids_storage_api)}",
        f"export GIDS_STORAGE_BASE={quote(str(args.gids_storage_base))}",
        f"export GIDS_STORAGE_SIZE={quote(str(args.gids_storage_size))}",
        f"export GIDS_STORAGE_WINDOW_STRICT={quote(str(args.gids_storage_window_strict))}",
        f"export GIDS_STORAGE_WINDOW_RELOAD_CYCLES={quote(str(args.gids_storage_window_reload_cycles))}",
        f"export GIDS_STORAGE_WINDOW_FALLBACK={quote(str(args.gids_storage_window_fallback))}",
        f"export GIDS_CACHE_PAGE_SIZE={quote(str(args.gids_page_size))}",
        f"export GIDS_CACHE_CAPACITY_BYTES={quote(str(args.gids_cache_capacity))}",
        f"export GIDS_NUM_QUEUES={quote(str(args.gids_num_queues))}",
        f"export GIDS_CACHE_METADATA_BYTES={quote(str(args.gids_cache_metadata_bytes))}",
        f"export GIDS_CACHE_REPLACEMENT={quote(str(args.gids_cache_replacement))}",
        f"export GIDS_LOGICAL_ACCESS_UNIT_BYTES={quote(str(args.gids_logical_access_unit_bytes))}",
        f"export GIDS_DRAM_CACHE_QUEUE_DEPTH={quote(str(args.gids_dram_cache_queue_depth))}",
        f"export GIDS_DRAM_CACHE_PATH={quote(str(args.gids_dram_cache_path))}",
        f"export GIDS_DRAM_CACHE_BASE={quote(str(args.gids_dram_cache_base))}",
        f"export GIDS_DRAM_CACHE_NATIVE_REQ_BYTES={quote(str(args.gids_dram_cache_native_req_bytes))}",
        f"export GIDS_CONTROL_PATH={quote(str(args.gids_control_path))}",
        f"export GIDS_CONTROL_BASE={quote(str(args.gids_control_base))}",
        f"export GIDS_CONTROL_ADDR_LAYOUT={quote(str(args.gids_control_addr_layout))}",
        f"export GIDS_CONTROL_QUEUE_DEPTH={quote(str(args.gids_control_queue_depth))}",
        f"export GIDS_CONTROL_NATIVE_REQ_BYTES={quote(str(args.gids_control_native_req_bytes))}",
        f"export GIDS_SQ_ENTRY_BYTES={quote(str(args.gids_sq_entry_bytes))}",
        f"export GIDS_CQ_ENTRY_BYTES={quote(str(args.gids_cq_entry_bytes))}",
        f"export GIDS_DOORBELL_BYTES={quote(str(args.gids_doorbell_bytes))}",
        f"export GIDS_BAM_PRP_ENTRY_BYTES={quote(str(args.gids_bam_prp_entry_bytes))}",
        f"export GIDS_BAM_NVM_CMD_HEADER_BYTES={quote(str(args.gids_bam_nvm_cmd_header_bytes))}",
        f"export GIDS_BAM_NVM_CMD_DATA_PTR_BYTES={quote(str(args.gids_bam_nvm_cmd_data_ptr_bytes))}",
        f"export GIDS_BAM_NVM_CMD_RW_BLKS_BYTES={quote(str(args.gids_bam_nvm_cmd_rw_blks_bytes))}",
        f"export GIDS_BAM_IO_CONSISTENCY_SECOND_READ={quote(str(args.gids_bam_second_read))}",
        f"export GIDS_STORAGE_TARGET_MIOPS={quote(str(args.gids_target_miops))}",
        f"export GIDS_STORAGE_TARGET_PARTITIONS={quote(str(args.gids_target_partitions))}",
        f"export GIDS_STORAGE_TARGET_UNIT_BYTES={quote(str(args.gids_target_unit_bytes))}",
        f"export GIDS_STORAGE_BACKEND_MODEL={quote(str(args.gids_storage_backend_model))}",
        f"export GIDS_STORAGE_SCHED_INSTANCES={quote(str(args.gids_sched_instances))}",
        f"export GIDS_SWARMIO_IO_UNIT_BYTES={quote(str(args.gids_swarmio_io_unit_bytes))}",
        f"export GIDS_SWARMIO_READ_MIN_LATENCY={quote(str(args.gids_swarmio_read_min_latency))}",
        f"export GIDS_SWARMIO_WRITE_MIN_LATENCY={quote(str(args.gids_swarmio_write_min_latency))}",
        f"export GIDS_SWARMIO_READ_SCHED_CYCLES={quote(str(args.gids_swarmio_read_sched_cycles))}",
        f"export GIDS_SWARMIO_WRITE_SCHED_CYCLES={quote(str(args.gids_swarmio_write_sched_cycles))}",
        f"export GIDS_SWARMIO_NUM_SERVICE_UNITS={quote(str(args.gids_swarmio_service_units))}",
        f"export GIDS_SWARMIO_WORKERS_PER_SERVICE_UNIT={quote(str(args.gids_swarmio_workers_per_service_unit))}",
        f"export GIDS_SWARMIO_MAX_FETCH_SQES={quote(str(args.gids_swarmio_max_fetch_sqes))}",
        f"export GIDS_SWARMIO_WORKER_QUEUE_SIZE={quote(str(args.gids_swarmio_worker_queue_size))}",
        f"export GIDS_SWARMIO_COMMIT_QUEUE_SIZE={quote(str(args.gids_swarmio_commit_queue_size))}",
        f"export GIDS_SWARMIO_DMA_BATCH_SIZE={quote(str(args.gids_swarmio_dma_batch_size))}",
        f"export GIDS_SWARMIO_DMA_DESCS_PER_WORKER={quote(str(args.gids_swarmio_dma_descs_per_worker))}",
        f"export GIDS_SWARMIO_WORKER_DMA_ISSUE_CYCLES={quote(str(args.gids_swarmio_worker_dma_issue_cycles))}",
        f"export GIDS_SWARMIO_COMMIT_CYCLES={quote(str(args.gids_swarmio_commit_cycles))}",
        f"export GIDS_SWARMIO_AGGREGATED_TIMING={quote(str(args.gids_swarmio_aggregated_timing))}",
        f"export GIDS_SWARMIO_DSA_PEAK_MIOPS={quote(str(args.gids_swarmio_dsa_peak_miops))}",
        f"export GIDS_SWARMIO_SERVICE_UNITS_PER_DSA={quote(str(args.gids_swarmio_service_units_per_dsa))}",
        f"export GIDS_SWARMIO_SUSTAINED_EFFICIENCY={quote(str(args.gids_swarmio_sustained_efficiency))}",
        f"export GIDS_SWARMIO_NONAGG_TIMING_CAP_MIOPS={quote(str(args.gids_swarmio_nonagg_timing_cap_miops))}",
        f"export GIDS_WRITE_ALLOCATE={quote(str(args.gids_write_allocate))}",
        f"export GIDS_DIRECT_IO_MODE={quote(str(args.gids_direct_io_mode))}",
        f"export GIDS_INTERCEPT_PATH={quote(str(args.gids_intercept_path))}",
        f"export GIDS_COMPLETION_PATH={quote(str(args.gids_completion_path))}",
        f"export GIDS_MICRO_OP_STREAM_POLICY={quote(str(args.gids_micro_op_stream_policy))}",
        f"export GIDS_SQ_DOORBELL_CYCLES={quote(str(args.gids_sq_doorbell_cycles))}",
        f"export GIDS_CQ_DOORBELL_CYCLES={quote(str(args.gids_cq_doorbell_cycles))}",
        f"export GIDS_CQ_POLL_CYCLES={quote(str(args.gids_cq_poll_cycles))}",
        f"export GIDS_CQ_SCAN_DEPTH={quote(str(args.gids_cq_scan_depth))}",
        f"export GIDS_PCIE_FABRIC_BYTES_PER_CYCLE={quote(str(args.gids_pcie_fabric_bytes_per_cycle))}",
        f"export GIDS_PCIE_FABRIC_BASE_CYCLES={quote(str(args.gids_pcie_fabric_base_cycles))}",
        f"export GIDS_PCIE_FABRIC_G2D_LANES={quote(str(args.gids_pcie_fabric_g2d_lanes))}",
        f"export GIDS_PCIE_FABRIC_D2G_LANES={quote(str(args.gids_pcie_fabric_d2g_lanes))}",
        f"export GIDS_PCIE_FABRIC_MMIO_LANES={quote(str(args.gids_pcie_fabric_mmio_lanes))}",
        *extra_env,
    ]
    if args.gids_architecture_mode != "native":
        gids_env_list.extend(
            [
                f"export GIDS_CACHE_HIT_CYCLES={quote(str(args.gids_hit_cycles))}",
                f"export GIDS_CACHE_MISS_ISSUE_CYCLES={quote(str(args.gids_miss_issue_cycles))}",
                f"export GIDS_CACHE_BUSY_WAIT_CYCLES={quote(str(args.gids_busy_wait_cycles))}",
                f"export GIDS_HBM_FILL_CYCLES={quote(str(args.gids_fill_cycles))}",
                f"export GIDS_CACHE_METADATA_LATENCY={quote(str(args.gids_cache_metadata_latency))}",
                f"export GIDS_CACHE_METADATA_BW_BYTES_PER_CYCLE={quote(str(args.gids_cache_metadata_bw_bytes_per_cycle))}",
                f"export GIDS_LOGICAL_ACCESS_LATENCY={quote(str(args.gids_logical_access_latency))}",
                f"export GIDS_LOGICAL_ACCESS_BW_BYTES_PER_CYCLE={quote(str(args.gids_logical_access_bw_bytes_per_cycle))}",
                f"export GIDS_DRAM_CACHE_LATENCY={quote(str(args.gids_dram_cache_latency))}",
                f"export GIDS_DRAM_CACHE_BW_BYTES_PER_CYCLE={quote(str(args.gids_dram_cache_bw_bytes_per_cycle))}",
                f"export GIDS_CONTROL_LATENCY={quote(str(args.gids_control_latency))}",
                f"export GIDS_CONTROL_BW_BYTES_PER_CYCLE={quote(str(args.gids_control_bw_bytes_per_cycle))}",
            ]
        )
    if args.gids_sq_depth.strip().lower() != "auto":
        gids_env_list.append(
            f"export GIDS_SQ_DEPTH={quote(str(args.gids_sq_depth))}"
        )
    if args.gids_cq_depth.strip().lower() != "auto":
        gids_env_list.append(
            f"export GIDS_CQ_DEPTH={quote(str(args.gids_cq_depth))}"
        )
    if args.gids_cid_count.strip().lower() != "auto":
        gids_env_list.append(
            f"export GIDS_CID_COUNT={quote(str(args.gids_cid_count))}"
        )
    if args.gids_bam_prp2_enable.strip().lower() != "auto":
        gids_env_list.append(
            f"export GIDS_BAM_PRP2_ENABLE={quote(str(args.gids_bam_prp2_enable))}"
        )
    gids_env = tuple(gids_env_list)
    gids_storage_window_file = args.gids_storage_window_file.strip()
    if gids_storage_window_file and gids_storage_window_file != "auto":
        gids_storage_window_file = str(
            (Path.cwd() / gids_storage_window_file).resolve(strict=False)
            if not Path(gids_storage_window_file).is_absolute()
            else Path(gids_storage_window_file).resolve(strict=False)
        )

    if args.backend == "gids" and args.gids_base_backend != "native":
        print(
            "--backend gids requires --gids-base-backend native so addresses "
            "outside the GIDS storage window keep the normal AccelSim "
            "L2->dram_t path",
            file=sys.stderr,
        )
        return 2
    benches = load_manifest_benchmarks(args.manifest) if args.manifest else BENCHMARK_PRESETS[args.preset]
    selection_file = resolve_input_path(args.benchmark_selection_file) if args.benchmark_selection_file else None
    if selection_file:
        if not selection_file.exists():
            print(f"missing benchmark selection file: {selection_file}", file=sys.stderr)
            return 2
        try:
            selected_names = load_benchmark_selection(selection_file)
            extra_benches = (
                MANIFEST_MAIN_OPTIONAL_BENCHMARKS
                if not args.manifest and args.preset == "accelsim_gids_main"
                else ()
            )
            benches = select_benchmarks_by_name(benches, selected_names, extra_benches)
        except ValueError as exc:
            print(str(exc), file=sys.stderr)
            return 2
        except KeyError as exc:
            print(f"unknown benchmark(s) in {selection_file}: {exc}", file=sys.stderr)
            return 2
    if args.benchmarks:
        requested = {item.strip() for item in args.benchmarks.split(",") if item.strip()}
        benches = tuple(bench for bench in benches if bench.name in requested)
        missing_names = requested - {bench.name for bench in benches}
        if missing_names:
            print("unknown benchmark(s): " + ",".join(sorted(missing_names)), file=sys.stderr)
            return 2
    if args.limit:
        benches = benches[: args.limit]
    if not benches:
        source = str(args.manifest) if args.manifest else args.preset
        print(f"no benchmarks selected from {source}", file=sys.stderr)
        return 2
    if args.list_benchmarks:
        writer = csv.writer(sys.stdout, delimiter="\t", lineterminator="\n")
        writer.writerow(["name", "suite", "expected_class", "workdir", "command", "main_reason"])
        for bench in benches:
            writer.writerow(
                [
                    bench.name,
                    bench.suite,
                    bench.expected_class,
                    bench.workdir,
                    shell_join(list(bench.command)),
                    bench.main_reason,
                ]
            )
        return 0
    if (
        args.backend == "gids"
        and args.gids_dram_cache_path == "native"
        and args.gids_base_backend != "native"
    ):
        print(
            "--gids-dram-cache-path native requires --backend gids "
            "--gids-base-backend native",
            file=sys.stderr,
        )
        return 2
    if (
        args.backend == "gids"
        and args.gids_control_path == "native"
        and args.gids_base_backend != "native"
    ):
        print(
            "--gids-control-path native requires --backend gids "
            "--gids-base-backend native",
            file=sys.stderr,
        )
        return 2
    if args.backend == "gids" and args.gids_architecture_mode == "native":
        synthetic_timing_args = {
            "--gids-hit-cycles": args.gids_hit_cycles,
            "--gids-miss-issue-cycles": args.gids_miss_issue_cycles,
            "--gids-busy-wait-cycles": args.gids_busy_wait_cycles,
            "--gids-fill-cycles": args.gids_fill_cycles,
            "--gids-cache-metadata-latency": args.gids_cache_metadata_latency,
            "--gids-cache-metadata-bw-bytes-per-cycle": args.gids_cache_metadata_bw_bytes_per_cycle,
            "--gids-logical-access-latency": args.gids_logical_access_latency,
            "--gids-logical-access-bw-bytes-per-cycle": args.gids_logical_access_bw_bytes_per_cycle,
        }
        if args.gids_dram_cache_path == "native":
            synthetic_timing_args.update(
                {
                    "--gids-dram-cache-latency": args.gids_dram_cache_latency,
                    "--gids-dram-cache-bw-bytes-per-cycle": args.gids_dram_cache_bw_bytes_per_cycle,
                }
            )
        if args.gids_control_path == "native":
            synthetic_timing_args.update(
                {
                    "--gids-control-latency": args.gids_control_latency,
                    "--gids-control-bw-bytes-per-cycle": args.gids_control_bw_bytes_per_cycle,
                }
            )
        nonzero_synthetic = [
            name
            for name, value in synthetic_timing_args.items()
            if str(value).strip() not in ("", "0", "0.0")
        ]
        if nonzero_synthetic:
            print(
                "--gids-architecture-mode native requires legacy synthetic "
                "timing knobs to stay 0: " + ", ".join(nonzero_synthetic),
                file=sys.stderr,
            )
            return 2
    missing = [path for path in (GPGPU_SETUP, GPGPU_BUILD / "libcudart.so", gpgpusim_config) if not path.exists()]
    missing.extend(path for path in config_override_files if not path.exists())
    if missing:
        for path in missing:
            print(f"missing required file: {path}", file=sys.stderr)
        return 2
    try:
        summary_check_expected_partitions = resolve_summary_check_expected_partitions(
            args.summary_check_expected_partitions
        )
    except ValueError as exc:
        print(str(exc), file=sys.stderr)
        return 2
    (GPGPU_BUILD / "libcudart.so.12").symlink_to("libcudart.so") if not (
        GPGPU_BUILD / "libcudart.so.12"
    ).exists() else None
    latencies = parse_csv_ints(args.latencies)
    queue_limits = parse_csv_ints(args.queue_limits)
    out_dir = args.out_dir if args.out_dir.is_absolute() else (Path.cwd() / args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    tasks = [
        (bench, latency, queue_limit)
        for bench in benches
        for latency in latencies
        for queue_limit in queue_limits
    ]
    print(
        f"running {len(tasks)} jobs: benchmarks={len(benches)} "
        f"latencies={latencies} queue_limits={queue_limits} jobs={args.jobs} "
        f"backend={args.backend} config_variant={args.config_variant} "
        f"gpgpusim_config={gpgpusim_config} "
        f"workspace_root={WORKSPACE_ROOT} "
        f"gpu_benchmark_root={GPU_BENCHMARK_ROOT} "
        f"l2_cache_config={l2_cache_config or 'base-config'} "
        f"gpgpusim_host_timing={args.gpgpusim_host_timing} "
        f"core_granularity_profile={args.core_granularity_profile} "
        f"timeout={args.timeout} "
        f"timeout_signal={args.timeout_signal} "
        f"gids_progress={args.gids_progress if args.backend == 'gids' else 'off'} "
        f"gids_progress_interval_ms={args.gids_progress_interval_ms} "
        f"config_override_files={';'.join(str(path) for path in config_override_files) or 'none'} "
        f"config_overrides={';'.join(config_overrides) or 'none'} "
        f"summary_check={args.summary_check} "
        f"summary_check_mode={args.summary_check_mode} "
        f"completion_driven_gids_drain={args.completion_driven_gids_drain} "
        f"gids_completion_drain_max_extra_cycle={args.gids_completion_drain_max_extra_cycle} "
        f"summary_check_expected_partitions={summary_check_expected_partitions if summary_check_expected_partitions is not None else 'none'}"
        ,
        flush=True,
    )

    rows: list[dict[str, str | int | float]] = []
    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        futures = [
            pool.submit(
                run_one,
                bench,
                latency,
                queue_limit,
                args.max_cycle,
                args.completion_driven_gids_drain,
                args.gids_completion_drain_max_extra_cycle,
                args.timeout,
                args.timeout_signal,
                out_dir,
                gpgpusim_config,
                l2_cache_config,
                config_override_files,
                args.backend,
                args.config_variant,
                config_overrides,
                args.gpgpusim_host_timing,
                args.core_granularity_profile,
                args.gids_base_backend,
                gids_env,
                gids_storage_window_file,
                args.gids_storage_queue_depth,
                args.gids_sq_depth,
                args.gids_cq_depth,
                args.gids_cid_count,
                args.gids_control_addr_layout,
                args.gids_swarmio_worker_queue_size,
                args.summarize_only,
                args.gids_progress,
                args.gids_progress_interval_ms,
            )
            for bench, latency, queue_limit in tasks
        ]
        for future in as_completed(futures):
            row = future.result()
            rows.append(row)
            print(
                f"[{len(rows):03d}/{len(tasks):03d}] {row['benchmark']} "
                f"{row['backend']} lat={row['latency']} q={row['queue_limit']} "
                f"{row['status']} enabled={row['backend_enabled_partitions']} "
                f"launches={row['kernel_launches']} {row['seconds']}s"
                ,
                flush=True,
            )

    rows.sort(key=lambda r: (str(r["benchmark"]), int(r["latency"]), int(r["queue_limit"])))
    summary = out_dir / "summary.csv"
    fields = [
        "benchmark",
        "suite",
        "expected_class",
        "benchmark_workdir",
        "main_reason",
        "config_variant",
        "gpgpusim_config_source",
        "gpgpusim_config_run",
        "config_override_files",
        "config_overrides",
        "gpgpusim_host_timing",
        "core_granularity_profile_enabled",
        "core_granularity_profile_present",
        "core_granularity_profile_csv",
        "core_granularity_transactions",
        "core_granularity_total_useful_bytes",
        "core_granularity_total_access_bytes",
        "core_granularity_sector_efficiency",
        "core_granularity_avg_useful_bytes",
        "core_granularity_useful_8b_ratio",
        "core_granularity_useful_16b_ratio",
        "core_granularity_useful_32b_ratio",
        "core_granularity_lane_4b_ratio",
        "core_granularity_lane_8b_ratio",
        "core_granularity_access_32b_ratio",
        "accelsim_core_freq_mhz",
        "accelsim_icnt_freq_mhz",
        "accelsim_l2_freq_mhz",
        "accelsim_dram_freq_mhz",
        "backend",
        "latency",
        "queue_limit",
        "gids_config_storage_queue_depth",
        "gids_config_sq_depth",
        "gids_config_cq_depth",
        "gids_config_cid_count",
        "gids_config_swarmio_worker_queue_size",
        "gids_control_addr_layout",
        "l2_cache_config",
        "status",
        "exit_code",
        "seconds",
        "summary_recovered_from_logs",
        "timeout_seconds",
        "timeout_signal",
        "timed_out",
        "final_sim_stats_present",
        "backend_runtime_stats_present",
        "gids_runtime_stats_present",
        "timebox_missing_final_stats",
        *GIDS_PROGRESS_FIELDS,
        "backend_enabled_partitions",
        "backend_runtime_print_partitions",
        "backend_active_partitions",
        "backend_max_partition_share",
        "backend_partition_cv",
        "backend_total_accepted_reads",
        "backend_total_completed_reads",
        "backend_total_accepted_writes",
        "backend_total_completed_writes",
        "backend_total_rejected",
        "backend_total_rejected_inflight",
        "backend_total_rejected_native",
        "backend_total_full_stalls",
        "backend_global_inflight_reads",
        "backend_inflight_limit",
        "backend_global_outstanding_reads",
        "backend_global_callback_untracked_writes",
        "backend_global_accepted_reads",
        "backend_global_completed_reads",
        "backend_global_accepted_writes",
        "backend_global_completed_writes",
        "backend_global_read_latency_samples",
        "backend_global_read_latency_sum",
        "backend_global_read_latency_avg",
        "backend_global_read_latency_p50",
        "backend_global_read_latency_p90",
        "backend_global_read_latency_p95",
        "backend_global_read_latency_p99",
        "backend_global_read_latency_max",
        "backend_accepted_reads_by_partition",
        "backend_accepted_writes_by_partition",
        "backend_completed_writes_by_partition",
        "backend_rejected_by_partition",
        "backend_rejected_inflight_by_partition",
        "backend_rejected_native_by_partition",
        "backend_full_by_partition",
        "gids_active_partitions",
        "gids_hit_rate",
        "gids_storage_window_count",
        "gids_storage_window_bytes",
        "gids_storage_window_matched_accesses",
        "gids_storage_window_unmatched_accesses",
        "gids_storage_window_reload_count",
        "gids_storage_window_malformed_lines",
        "gids_total_valid_pages",
        "gids_total_dirty_pages",
        "gids_total_busy_pages",
        "gids_total_refcounted_pages",
        "gids_total_live_page_refs",
        "gids_total_pending_fills",
        "gids_total_inflight_storage",
        "gids_max_storage_queue_depth",
        "gids_global_storage_inflight",
        "gids_global_storage_inflight_max",
        "gids_global_storage_queue_max",
        "gids_global_worker_occupancy",
        "gids_global_worker_occupancy_max",
        "gids_global_worker_queue_max",
        "gids_global_commit_occupancy",
        "gids_global_commit_occupancy_max",
        "gids_global_commit_queue_max",
        "gids_global_storage_inflight_entry_cycles",
        "gids_global_sq_occupancy_current",
        "gids_global_sq_occupancy_entry_cycles",
        "gids_global_cq_occupancy_current",
        "gids_global_cq_occupancy_entry_cycles",
        "gids_global_cid_occupancy_current",
        "gids_global_cid_occupancy_entry_cycles",
        "gids_global_request_table_current",
        "gids_global_request_table_max",
        "gids_global_request_table_entry_cycles",
        "gids_global_storage_mshr_current",
        "gids_global_storage_mshr_max",
        "gids_global_storage_mshr_entry_cycles",
        "gids_global_dependency_request_cycles",
        "gids_global_ldst_outstanding_current",
        "gids_global_ldst_outstanding_max",
        "gids_global_ldst_outstanding_entry_cycles",
        "gids_global_retained_warps_current",
        "gids_global_retained_warps_max",
        "gids_global_retained_warp_cycles",
        "gids_global_retained_ctas_current",
        "gids_global_retained_ctas_max",
        "gids_global_retained_cta_cycles",
        "gids_global_retained_register_cycles",
        "gids_global_retained_shared_byte_cycles",
        "gids_global_scoreboard_entries_current",
        "gids_global_scoreboard_entries_max",
        "gids_global_scoreboard_entry_cycles",
        "gids_global_cache_metadata_resident_current",
        "gids_global_cache_metadata_resident_max",
        "gids_global_cache_metadata_resident_entry_cycles",
        "gids_global_cache_metadata_busy_current",
        "gids_global_cache_metadata_busy_max",
        "gids_global_cache_metadata_busy_entry_cycles",
        "gids_global_transaction_latency_samples",
        "gids_global_transaction_latency_sum",
        "gids_global_transaction_latency_min",
        "gids_global_transaction_latency_p50",
        "gids_global_transaction_latency_p90",
        "gids_global_transaction_latency_p99",
        "gids_global_transaction_latency_max",
        "analysis_gids_global_transaction_latency_avg",
        "gids_native_hbm_queue_current",
        "gids_native_hbm_queue_max",
        "gids_native_hbm_issue_rejections",
        "gids_native_hbm_capacity_rejections",
        "gids_max_waiters_per_page",
        "gids_total_pending_work_estimate",
        "gids_total_accesses",
        "gids_total_cache_probes",
        "gids_total_hits",
        "gids_total_misses",
        "gids_total_busy_waits",
        "gids_total_queue_full",
        "gids_total_sq_full",
        "gids_total_cq_full",
        "gids_total_cid_full",
        "gids_total_bam_queue_admission_checks",
        "gids_total_bam_sq_admission_blocks",
        "gids_total_bam_cq_admission_blocks",
        "gids_total_bam_cid_admission_blocks",
        "gids_total_bam_queue_admission_wait_events",
        "gids_total_bam_queue_admission_wait_cycles",
        "gids_max_bam_queue_admission_wait_cycles",
        "gids_max_sq_occupancy",
        "gids_max_cq_occupancy",
        "gids_max_cid_occupancy",
        "gids_max_sq_global_occupancy",
        "gids_max_cq_global_occupancy",
        "gids_max_cid_global_occupancy",
        "gids_max_sq_total_occupancy",
        "gids_max_cq_total_occupancy",
        "gids_max_cid_total_occupancy",
        "gids_max_sq_global_total_occupancy",
        "gids_max_cq_global_total_occupancy",
        "gids_max_cid_global_total_occupancy",
        "gids_total_cache_full",
        "gids_total_backend_full",
        "gids_total_evictions",
        "gids_total_dirty_evictions",
        "gids_total_storage_read_requests",
        "gids_total_storage_writeback_requests",
        "gids_total_storage_read_completions",
        "gids_total_storage_writeback_completions",
        "gids_first_storage_completion_cycle",
        "gids_last_storage_completion_cycle",
        "gids_total_writeback_latency_cycles",
        "gids_total_direct_io_read_requests",
        "gids_total_direct_io_write_requests",
        "gids_total_direct_io_completions",
        "gids_first_direct_io_completion_cycle",
        "gids_last_direct_io_completion_cycle",
        "gids_total_direct_io_active_lanes",
        "gids_total_direct_io_max_active_lanes",
        "gids_total_direct_io_logical_producers_started",
        "gids_max_direct_io_producer_residency",
        "gids_total_direct_io_resident_producers_completed",
        "gids_total_direct_io_resident_completion_cycles",
        "gids_max_direct_io_resident_completion_cycles",
        "gids_total_direct_io_producers_started",
        "gids_total_direct_io_producer_commands_configured",
        "gids_total_direct_io_producer_commands_issued",
        "gids_total_direct_io_producer_quiesce_events",
        "gids_total_direct_io_producer_quiesced_commands",
        "gids_max_direct_io_pending_producers",
        "gids_total_direct_io_producer_refill_attempts",
        "gids_total_direct_io_producer_refill_successes",
        "gids_total_direct_io_queue_binding_events",
        "gids_total_direct_io_queue_binding_reuses",
        "gids_max_direct_io_inflight_commands",
        "gids_total_direct_io_refill_after_completion_events",
        "gids_total_direct_io_refill_after_completion_cycles",
        "gids_max_direct_io_refill_after_completion_cycles",
        "gids_total_direct_io_producer_async_depth_waits",
        "gids_total_direct_io_producer_dispatch_waits",
        "gids_total_direct_io_producer_dormant_wait_events",
        "gids_total_direct_io_producer_dormant_wakeups",
        "gids_total_direct_io_producer_dormant_wait_cycles",
        "gids_total_direct_io_producer_resident_hol_skips",
        "gids_total_direct_io_dormant_producers",
        "gids_max_direct_io_dormant_producers",
        "gids_total_direct_io_producer_control_dep_waits",
        "gids_total_direct_io_producer_control_dep_wait_cycles",
        "gids_total_direct_io_producer_blocked_storage_queue",
        "gids_total_direct_io_producer_blocked_worker_queue",
        "gids_total_direct_io_producer_blocked_sq",
        "gids_total_direct_io_producer_blocked_cq",
        "gids_total_direct_io_producer_blocked_cid",
        "gids_total_direct_io_producer_blocked_invalid",
        "gids_total_direct_io_pending_commands",
        "gids_max_direct_io_pending_commands",
        "gids_total_direct_io_queue_sample_cycles",
        "gids_total_direct_io_sq_occupancy_sample_sum",
        "gids_total_direct_io_cq_occupancy_sample_sum",
        "gids_total_direct_io_cid_occupancy_sample_sum",
        "gids_total_direct_io_pending_commands_sample_sum",
        "gids_total_direct_io_producer_inflight_sample_sum",
        "gids_total_direct_io_sq_visibility_events",
        "gids_total_direct_io_sq_visibility_cycles",
        "gids_max_direct_io_sq_visibility_cycles",
        "gids_total_direct_io_batch_flushes",
        "gids_total_direct_io_batch_flush_commands",
        "gids_max_direct_io_batch_flush_commands",
        "gids_total_direct_io_poll_groups_created",
        "gids_total_direct_io_poll_groups_completed",
        "gids_total_direct_io_poll_group_commands",
        "gids_total_direct_io_poll_group_barrier_cycles",
        "gids_total_direct_io_poll_group_release_wait_events",
        "gids_total_direct_io_poll_group_release_wait_cycles",
        "gids_max_direct_io_poll_group_release_wait_cycles",
        "gids_total_direct_io_poll_tokens_created",
        "gids_total_direct_io_poll_tokens_completed",
        "gids_total_direct_io_poll_token_group_barrier_wait_cycles",
        "gids_max_direct_io_poll_token_group_barrier_wait_cycles",
        "gids_total_direct_io_poll_token_group_cursor_wait_cycles",
        "gids_max_direct_io_poll_token_group_cursor_wait_cycles",
        "gids_total_direct_io_poll_token_cq_poll_cycles",
        "gids_max_direct_io_poll_token_cq_poll_cycles",
        "gids_total_direct_io_poll_token_cq_dequeue_cycles",
        "gids_max_direct_io_poll_token_cq_dequeue_cycles",
        "gids_total_direct_io_poll_token_cid_release_cycles",
        "gids_max_direct_io_poll_token_cid_release_cycles",
        "gids_total_direct_io_poll_token_release_wait_events",
        "gids_total_direct_io_poll_token_release_wait_cycles",
        "gids_max_direct_io_poll_token_release_wait_cycles",
        "gids_total_direct_io_poll_tokens_pending",
        "gids_total_direct_io_cq_poll_wait_pending",
        "gids_total_direct_io_cq_poll_wait_pending_native_reads",
        "gids_total_direct_io_cq_release_pending",
        "gids_total_direct_io_cq_release_pending_dependencies",
        "gids_total_direct_io_poll_groups_open",
        "gids_total_direct_io_poll_group_release_wait_open",
        "gids_total_storage_issue_pending",
        "gids_total_storage_issue_pending_deferred_sq",
        "gids_total_storage_issue_pending_sq_ticket_not_issued",
        "gids_total_storage_issue_pending_sq_commit_wait",
        "gids_total_storage_issue_pending_sq_commit_done",
        "gids_total_storage_issue_pending_with_deps",
        "gids_total_storage_issue_pending_ready_deps",
        "gids_total_storage_issue_pending_not_ready_deps",
        "gids_total_storage_issue_pending_future_deps",
        "gids_max_storage_issue_pending_age",
        "gids_storage_issue_pending_dependency_kind",
        "gids_storage_issue_pending_dependency_ready_kind",
        "gids_storage_issue_pending_dependency_not_ready_kind",
        "gids_storage_issue_pending_dependency_future_kind",
        "gids_storage_issue_pending_dependency_unissued_kind",
        "gids_storage_issue_pending_dependency_partial_kind",
        "gids_storage_issue_pending_dependency_issued_wait_kind",
        "gids_storage_issue_pending_dependency_issue_after_kind",
        "gids_storage_issue_pending_dependency_dispatch_future_kind",
        "gids_storage_issue_pending_dependency_next_issue_future_kind",
        "gids_storage_issue_queue_selections",
        "gids_direct_io_queue_selections",
        "gids_total_direct_io_burst_precheck_commands",
        "gids_total_direct_io_burst_precheck_blocks",
        "gids_total_direct_io_burst_precheck_blocked_commands",
        "gids_total_transactions_created",
        "gids_total_transactions_completed",
        "gids_total_transactions_inflight",
        "gids_total_transactions_legacy_l2_bridge",
        "gids_total_pre_l2_pseudo_ops",
        "gids_total_cache_slot_replay_requests",
        "gids_total_cache_slot_replay_bytes",
        "gids_total_cache_slot_replay_return_annotations",
        "gids_total_cache_slot_replay_return_chunks",
        "gids_total_cache_slot_replay_return_bytes",
        "gids_total_cross_page_requests",
        "gids_total_cross_page_bytes",
        "gids_total_cache_slot_replay_completions",
        "gids_total_cache_slot_replay_orphan_requests",
        "gids_total_cache_slot_replay_orphan_completions",
        "gids_total_cache_slot_ref_acquires",
        "gids_total_cache_slot_ref_releases",
        "gids_total_cache_slot_l2_invalidation_requests",
        "gids_total_cache_slot_l2_invalidation_lines",
        "gids_total_cache_slot_l2_invalidation_hits",
        "gids_total_shader_replay_tokens_created",
        "gids_total_shader_replay_tokens_issued",
        "gids_total_shader_replay_tokens_completed",
        "gids_total_shader_replay_token_wait_cycles",
        "gids_total_shader_replay_ldst_instructions",
        "gids_total_shader_replay_ldst_issue_cycles",
        "gids_total_shader_replay_ldst_wait_cycles",
        "gids_total_shader_replay_ldst_max_wait_cycles",
        "gids_total_shader_completion_tokens",
        "gids_total_original_mem_fetch_completions",
        "gids_total_normal_l2_mshr_held_cycles_by_gids",
        "gids_total_micro_ops",
        "gids_total_micro_op_cycles",
        "gids_total_micro_op_memory_bytes",
        "gids_total_micro_op_atomic_ops",
        "gids_total_micro_op_issue_cycles",
        "gids_total_micro_op_scoreboard_wait_cycles",
        "gids_total_micro_op_sm_issue_wait_cycles",
        "gids_total_micro_op_max_issue_wait_cycles",
        "gids_micro_op_scoreboard_wait_by_kind",
        "gids_micro_op_sm_wait_by_kind",
        "gids_micro_op_max_issue_wait_by_kind",
        "gids_micro_op_scoreboard_wait_edge_by_kind",
        "gids_total_uop_match_page",
        "gids_total_uop_cache_probe",
        "gids_total_uop_ref_acquire",
        "gids_total_uop_victim_select",
        "gids_total_uop_build_nvme_cmd",
        "gids_total_uop_sq_reserve",
        "gids_total_uop_sq_commit",
        "gids_total_uop_mmio_doorbell",
        "gids_total_uop_cq_poll",
        "gids_total_uop_cq_consume",
        "gids_total_uop_cache_slot_replay",
        "gids_total_uop_ref_release",
        "gids_total_uop_wait",
        "gids_total_hbm_fill_requests",
        "gids_total_hbm_fill_bytes",
        "gids_total_hbm_hit_read_requests",
        "gids_total_hbm_hit_write_requests",
        "gids_total_hbm_hit_read_bytes",
        "gids_total_hbm_hit_write_bytes",
        "gids_total_pcie_mmio_doorbells",
        "gids_total_pcie_mmio_bytes",
        "gids_total_pcie_sqe_fetches",
        "gids_total_pcie_sqe_fetch_bytes",
        "gids_total_pcie_prp_fetches",
        "gids_total_pcie_prp_fetch_bytes",
        "gids_total_pcie_read_dma",
        "gids_total_pcie_read_dma_bytes",
        "gids_total_pcie_write_dma",
        "gids_total_pcie_write_dma_bytes",
        "gids_total_pcie_cqe_writes",
        "gids_total_pcie_cqe_write_bytes",
        "gids_total_pcie_fabric_events",
        "gids_total_pcie_fabric_bytes",
        "gids_total_pcie_fabric_service_cycles",
        "gids_total_pcie_fabric_queue_delay",
        "gids_total_pcie_fabric_max_queue_delay",
        "gids_total_pcie_fabric_g2d_events",
        "gids_total_pcie_fabric_g2d_bytes",
        "gids_total_pcie_fabric_g2d_service_cycles",
        "gids_total_pcie_fabric_g2d_queue_delay",
        "gids_total_pcie_fabric_g2d_max_queue_delay",
        "gids_total_pcie_fabric_d2g_events",
        "gids_total_pcie_fabric_d2g_bytes",
        "gids_total_pcie_fabric_d2g_service_cycles",
        "gids_total_pcie_fabric_d2g_queue_delay",
        "gids_total_pcie_fabric_d2g_max_queue_delay",
        "gids_total_pcie_fabric_mmio_events",
        "gids_total_pcie_fabric_mmio_bytes",
        "gids_total_pcie_fabric_mmio_service_cycles",
        "gids_total_pcie_fabric_mmio_queue_delay",
        "gids_total_pcie_fabric_mmio_max_queue_delay",
        "gids_total_dram_cache_requests",
        "gids_total_dram_cache_hit_requests",
        "gids_total_dram_cache_fill_requests",
        "gids_total_dram_cache_writeback_requests",
        "gids_total_dram_cache_read_bytes",
        "gids_total_dram_cache_write_bytes",
        "gids_total_dram_cache_service_cycles",
        "gids_total_dram_cache_queue_delay_cycles",
        "gids_max_dram_cache_queue_delay",
        "gids_total_dram_cache_full",
        "gids_total_dram_cache_pending",
        "gids_max_dram_cache_pending",
        "gids_total_dram_cache_native_read_requests",
        "gids_total_dram_cache_native_write_requests",
        "gids_total_dram_cache_fill_native_write_requests",
        "gids_total_dram_cache_hit_native_read_requests",
        "gids_total_dram_cache_hit_native_write_requests",
        "gids_total_dram_cache_writeback_native_read_requests",
        "gids_total_dram_cache_native_completions",
        "gids_total_dram_cache_native_rejections",
        "gids_total_metadata_requests",
        "gids_total_metadata_bytes",
        "gids_total_metadata_service_cycles",
        "gids_total_metadata_queue_delay_cycles",
        "gids_max_metadata_queue_delay",
        "gids_total_replacement_scans",
        "gids_total_replacement_second_chances",
        "gids_total_bam_refcount_acquires",
        "gids_total_bam_refcount_releases",
        "gids_total_bam_state_fetch_adds",
        "gids_total_bam_busy_state_polls",
        "gids_total_bam_busy_poll_cycles",
        "gids_total_bam_slot_lock_attempts",
        "gids_total_bam_slot_lock_successes",
        "gids_total_bam_slot_lock_failures",
        "gids_total_bam_victim_refcount_blocked",
        "gids_total_bam_dirty_victim_writebacks",
        "gids_total_bam_tlb_lookups",
        "gids_total_bam_metadata_atomic_ops",
        "gids_total_bam_metadata_atomic_bytes",
        "gids_total_bam_warp_groups",
        "gids_total_bam_warp_leaders",
        "gids_total_bam_warp_coalesced_lanes",
        "gids_total_bam_warp_divergent_groups",
        "gids_total_bam_cache_lock_retries",
        "gids_total_bam_slot_state_reads",
        "gids_total_bam_slot_state_writes",
        "gids_total_bam_clock_hand_updates",
        "gids_total_bam_queue_ticket_fetch_adds",
        "gids_total_bam_queue_lock_acquires",
        "gids_total_bam_queue_lock_retries",
        "gids_total_bam_queue_lock_backoff_cycles",
        "gids_total_bam_queue_lock_max_backoff_cycles",
        "gids_total_bam_cid_ticket_fetch_adds",
        "gids_total_bam_cid_state_fetch_ors",
        "gids_total_bam_cid_state_stores",
        "gids_total_bam_cq_pos_lock_acquires",
        "gids_total_bam_cq_pos_lock_retries",
        "gids_total_bam_cq_pos_lock_backoff_cycles",
        "gids_total_bam_cq_pos_lock_max_backoff_cycles",
        "gids_total_bam_cq_pos_lock_hold_cycles",
        "gids_total_bam_cq_pos_lock_max_hold_cycles",
        "gids_total_bam_prp1_reads",
        "gids_total_bam_prp2_reads",
        "gids_total_bam_prp_table_read_bytes",
        "gids_total_bam_nvm_cmd_headers",
        "gids_total_bam_nvm_cmd_data_ptrs",
        "gids_total_bam_nvm_cmd_rw_blks",
        "gids_total_bam_second_reads",
        "gids_total_bam_pc_q_head_reads",
        "gids_total_bam_pc_q_head_writes",
        "gids_total_bam_pc_q_tail_fetch_adds",
        "gids_total_bam_pc_q_lock_acquires",
        "gids_total_bam_extra_reads_updates",
        "gids_total_control_memory_requests",
        "gids_total_control_memory_read_requests",
        "gids_total_control_memory_write_requests",
        "gids_total_control_memory_bytes",
        "gids_total_control_memory_service_cycles",
        "gids_total_control_memory_queue_delay_cycles",
        "gids_max_control_memory_queue_delay",
        "gids_total_control_memory_full",
        "gids_total_control_memory_pending",
        "gids_max_control_memory_pending",
        "gids_total_control_admission_waiting",
        "gids_total_control_pre_admission",
        "gids_total_control_pre_admission_timed",
        "gids_total_control_live_events",
        "gids_total_control_admission_waits",
        "gids_total_control_admission_promotions",
        "gids_total_control_admission_wait_cycles",
        "gids_max_control_admission_wait_cycles",
        "gids_max_control_admission_waiting",
        "gids_ssd_array_scheduler",
        "gids_ssd_array_submit_attempts",
        "gids_ssd_array_accepted",
        "gids_ssd_array_completed",
        "gids_ssd_array_inflight",
        "gids_ssd_array_max_inflight",
        "gids_ssd_array_invalid_queue",
        "gids_ssd_array_controller_full",
        "gids_ssd_array_nonmonotonic",
        "gids_total_control_native_read_requests",
        "gids_total_control_native_write_requests",
        "gids_total_control_native_completions",
        "gids_total_control_native_rejections",
        "gids_control_native_target_read_chunks",
        "gids_control_native_target_write_chunks",
        "gids_control_native_target_rejections",
        "gids_total_control_warp_ordered_events",
        "gids_total_control_warp_issue_wait_cycles",
        "gids_max_control_warp_issue_wait_cycles",
        "gids_total_control_event_scan_cycles",
        "gids_total_control_event_scan_visits",
        "gids_total_control_event_future_skips",
        "gids_total_control_event_blocked_warp_skips",
        "gids_total_control_event_blocked_warp_dormant",
        "gids_total_control_event_blocked_warp_wakeups",
        "gids_total_control_event_issue_wait_skips",
        "gids_total_control_event_retained_ready",
        "gids_total_control_event_erases",
        "gids_total_control_issue_dependency_links",
        "gids_total_control_issue_dependency_wait_events",
        "gids_total_control_issue_dependency_wait_cycles",
        "gids_max_control_issue_dependency_wait_cycles",
        "gids_control_kind_requests",
        "gids_control_kind_bytes",
        "gids_control_kind_chunks",
        "gids_control_kind_native_chunks",
        "gids_control_kind_native_rejections",
        "gids_control_kind_scan_visits",
        "gids_control_kind_issue_wait_skips",
        "gids_control_kind_retained_ready",
        "gids_total_logical_access_requests",
        "gids_total_logical_access_ops",
        "gids_total_logical_access_bytes",
        "gids_total_logical_access_service_cycles",
        "gids_total_logical_access_queue_delay_cycles",
        "gids_max_logical_access_queue_delay",
        "gids_total_storage_unit_ops",
        "gids_total_storage_sched_delay_cycles",
        "gids_total_storage_min_delay_cycles",
        "gids_total_storage_queue_delay_cycles",
        "gids_max_storage_queue_delay",
        "gids_total_swarmio_unit_ops",
        "gids_total_swarmio_sched_delay_cycles",
        "gids_total_swarmio_min_delay_cycles",
        "gids_total_swarmio_queue_delay_cycles",
        "gids_max_swarmio_queue_delay",
        "gids_total_swarmio_service_dispatches",
        "gids_total_swarmio_worker_queue_full",
        "gids_max_swarmio_worker_queue",
        "gids_total_swarmio_commit_queue_full",
        "gids_max_swarmio_commit_queue",
        "gids_total_swarmio_commit_queue_wait_events",
        "gids_total_swarmio_commit_queue_wait_cycles",
        "gids_max_swarmio_commit_queue_wait_cycles",
        "gids_total_swarmio_dispatch_fetches",
        "gids_total_swarmio_dispatch_sqe_fetched",
        "gids_total_swarmio_dispatch_fetch_bytes",
        "gids_max_swarmio_dispatch_batch",
        "gids_total_swarmio_worker_dma_requests",
        "gids_total_swarmio_worker_dma_descs",
        "gids_total_swarmio_worker_dma_batches",
        "gids_total_swarmio_worker_dma_queue_delay_cycles",
        "gids_max_swarmio_worker_dma_queue_delay",
        "gids_total_swarmio_commit_enqueues",
        "gids_total_swarmio_commit_completions",
        "gids_total_swarmio_commit_queue_delay_cycles",
        "gids_max_swarmio_commit_queue_delay",
        "gids_total_sq_doorbells",
        "gids_total_cq_doorbells",
        "gids_total_sq_doorbell_cycles",
        "gids_total_cq_doorbell_cycles",
        "gids_total_cq_poll_attempts",
        "gids_total_cq_poll_hits",
        "gids_total_cq_poll_misses",
        "gids_total_cq_poll_cycles",
        "gids_total_cq_poll_wait_rounds",
        "gids_total_cq_poll_wait_cycles",
        "gids_max_cq_poll_wait_cycles",
        "gids_total_cq_poll_wait_scan_cycles",
        "gids_total_cq_poll_wait_scan_visits",
        "gids_total_cq_poll_wait_native_sleep_events",
        "gids_poll_async_explicit_stages",
        "gids_poll_async_stage_scheduled",
        "gids_poll_async_stage_completed",
        "gids_poll_async_stage_ready_wakeups",
        "gids_total_control_capture_events_elided",
        "gids_control_memory_partitions",
        "gids_control_buffer_alignment",
        "gids_control_kind_target_native_chunks",
        "gids_control_kind_target_native_rejections",
        "gids_total_cq_release_pending",
        "gids_max_cq_release_pending",
        "gids_total_cq_release_events",
        "gids_total_cq_release_completions",
        "gids_total_cq_release_scan_cycles",
        "gids_total_cq_release_scan_visits",
        "gids_total_cq_release_future_skips",
        "gids_total_cq_release_dependency_wait_events",
        "gids_total_cq_release_dependency_wait_cycles",
        "gids_max_cq_release_dependency_wait_cycles",
        "gids_cq_release_dependency_blocked_kind",
        "gids_cq_release_dependency_blocked_not_ready_kind",
        "gids_cq_release_dependency_blocked_future_kind",
        "gids_cq_release_pending_dependency_kind",
        "gids_cq_release_pending_dependency_ready_kind",
        "gids_cq_release_pending_dependency_not_ready_kind",
        "gids_cq_release_pending_dependency_future_kind",
        "gids_cq_release_pending_dependency_unissued_kind",
        "gids_cq_release_pending_dependency_partial_kind",
        "gids_cq_release_pending_dependency_issued_wait_kind",
        "gids_cq_release_pending_dependency_issue_after_kind",
        "gids_cq_release_pending_dependency_dispatch_future_kind",
        "gids_cq_release_pending_dependency_next_issue_future_kind",
        "gids_total_cq_scan_entries",
        "gids_total_cq_scan_rounds",
        "gids_total_cq_phase_mismatches",
        "gids_total_sq_tail_wraps",
        "gids_total_sq_head_wraps",
        "gids_total_cq_tail_wraps",
        "gids_total_cq_head_wraps",
        "gids_total_sq_ticket_wait_cycles",
        "gids_total_sq_ticket_turn_wait_events",
        "gids_max_sq_ticket_turn_wait_cycles",
        "gids_total_sq_resident_ticket_events",
        "gids_total_sq_resident_ticket_wait_events",
        "gids_total_sq_resident_ticket_commits",
        "gids_total_sq_hole_cycles",
        "gids_total_sq_doorbell_batches",
        "gids_total_sq_doorbell_sqe_total",
        "gids_total_sq_completion_holes",
        "gids_total_sq_out_of_order_completions",
        "gids_total_sq_head_advance_total",
        "gids_total_polling_warp_reentries",
        "gids_total_polling_warp_cycles",
        "gids_total_waiting_warp_events",
        "gids_total_cid_allocations",
        "gids_total_cid_releases",
        "gids_total_stall_cycles",
        "gids_max_stall_cycles",
        "gids_accesses_by_partition",
        "gids_hits_by_partition",
        "gids_misses_by_partition",
        "gids_storage_reads_by_partition",
        "gids_storage_writebacks_by_partition",
        "gids_writeback_latency_cycles_by_partition",
        "gids_dram_cache_requests_by_partition",
        "gids_dram_cache_queue_delay_by_partition",
        "gids_control_memory_requests_by_partition",
        "gids_control_native_rejections_by_partition",
        "gids_stall_cycles_by_partition",
        "analysis_mem_requests_per_kinst",
        "analysis_l2_misses_per_kinst",
        "analysis_global_mem_per_kinst",
        "analysis_load_store_insn_per_kinst",
        "analysis_avg_active_warps_per_scheduler",
        "analysis_avg_eligible_warps_per_scheduler",
        "analysis_scheduler_no_active_rate",
        "analysis_scheduler_no_eligible_active_rate",
        "analysis_scheduler_issue_active_rate",
        "analysis_backend_reject_per_accept",
        "analysis_backend_inflight_reject_per_accept",
        "analysis_backend_native_reject_per_accept",
        "analysis_backend_full_stall_per_accept",
        "analysis_backend_read_completion_gap",
        "analysis_backend_write_completion_gap",
        "analysis_backend_global_write_completion_gap",
        "analysis_backend_global_write_completion_ratio",
        "analysis_backend_global_callback_untracked_write_fraction",
        "analysis_backend_accepted_read_partition_cv",
        "analysis_gids_path_active",
        "analysis_gids_accesses_per_l2_miss",
        "analysis_gids_storage_reads_per_l2_miss",
        "analysis_gids_storage_reads_per_access",
        "analysis_gids_storage_writebacks_per_access",
        "analysis_gids_storage_read_completion_gap",
        "analysis_gids_storage_writeback_completion_gap",
        "analysis_gids_storage_completion_ratio",
        "analysis_gids_storage_completion_window_cycles",
        "analysis_gids_storage_completion_window_miops",
        "analysis_gids_writeback_latency_cycles_per_writeback",
        "analysis_gids_direct_io_requests_per_storage_request",
        "analysis_gids_direct_io_completion_ratio",
        "analysis_gids_direct_io_completion_window_cycles",
        "analysis_gids_direct_io_completion_window_miops",
        "analysis_gids_direct_io_resident_completion_ratio",
        "analysis_gids_direct_io_resident_completion_cycles_per_resident",
        "analysis_gids_direct_io_poll_group_completion_ratio",
        "analysis_gids_direct_io_commands_per_poll_group",
        "analysis_gids_direct_io_poll_group_barrier_cycles_per_group",
        "analysis_gids_direct_io_poll_group_release_wait_cycles_per_event",
        "analysis_gids_direct_io_poll_token_completion_ratio",
        "analysis_gids_direct_io_poll_token_group_barrier_wait_cycles_per_token",
        "analysis_gids_direct_io_poll_token_group_cursor_wait_cycles_per_token",
        "analysis_gids_direct_io_poll_token_cq_poll_cycles_per_token",
        "analysis_gids_direct_io_poll_token_cq_dequeue_cycles_per_token",
        "analysis_gids_direct_io_poll_token_cid_release_cycles_per_token",
        "analysis_gids_direct_io_poll_token_release_wait_cycles_per_event",
        "analysis_gids_direct_io_cq_poll_wait_pending_per_poll_token",
        "analysis_gids_direct_io_cq_release_pending_per_poll_token",
        "analysis_gids_direct_io_open_poll_groups_per_poll_token",
        "analysis_gids_transaction_completion_ratio",
        "analysis_gids_legacy_l2_bridge_ratio",
        "analysis_gids_cache_slot_replay_requests_per_transaction",
        "analysis_gids_cache_slot_replay_completion_ratio",
        "analysis_gids_cache_slot_replay_return_chunks_per_request",
        "analysis_gids_cache_slot_replay_return_bytes_per_replay_byte",
        "analysis_gids_cross_page_requests_per_access",
        "analysis_gids_shader_completion_token_ratio",
        "analysis_gids_shader_replay_ldst_wait_cycles_per_instruction",
        "analysis_gids_normal_l2_mshr_held_cycles_per_transaction",
        "analysis_gids_storage_unit_ops_per_storage_request",
        "analysis_gids_swarmio_unit_ops_per_storage_request",
        "analysis_gids_swarmio_dispatch_fetches_per_storage_request",
        "analysis_gids_swarmio_sqe_fetched_per_dispatch",
        "analysis_gids_swarmio_worker_dma_requests_per_storage_request",
        "analysis_gids_swarmio_worker_dma_batches_per_request",
        "analysis_gids_swarmio_commit_completion_ratio",
        "analysis_gids_backend_full_per_access",
        "analysis_gids_bam_admission_blocks_per_check",
        "analysis_gids_bam_admission_blocks_per_storage_request",
        "analysis_gids_bam_sq_admission_blocks_per_storage_request",
        "analysis_gids_bam_cq_admission_blocks_per_storage_request",
        "analysis_gids_bam_cid_admission_blocks_per_storage_request",
        "analysis_gids_bam_queue_admission_wait_cycles_per_event",
        "analysis_gids_bam_queue_admission_wait_cycles_per_storage_request",
        "analysis_gids_max_sq_occupancy_utilization",
        "analysis_gids_max_cq_occupancy_utilization",
        "analysis_gids_max_cid_occupancy_utilization",
        "analysis_gids_avg_outstanding_io",
        "analysis_gids_avg_sq_occupancy",
        "analysis_gids_avg_cq_occupancy",
        "analysis_gids_avg_cid_occupancy",
        "analysis_gids_avg_storage_mshr_occupancy",
        "analysis_gids_avg_cache_metadata_resident",
        "analysis_gids_avg_cache_metadata_busy",
        "analysis_gids_stall_cycles_per_access",
        "analysis_gids_storage_dependency_stall_cycles",
        "analysis_gids_storage_queue_wait_cycles",
        "analysis_gids_storage_queue_full_events",
        "analysis_gids_storage_mshr_full_events",
        "analysis_gids_storage_cache_wait_cycles",
        "analysis_gids_storage_completion_wait_cycles",
        "analysis_gids_storage_request_generation_stall_cycles",
        "analysis_gids_storage_metadata_stall_cycles",
        "analysis_gids_storage_active_polling_cycles",
        "analysis_gids_hbm_fill_bytes_per_access",
        "analysis_gids_hbm_hit_bytes_per_access",
        "analysis_gids_dram_cache_bytes_per_access",
        "analysis_gids_dram_cache_queue_delay_per_access",
        "analysis_gids_dram_cache_service_cycles_per_access",
        "analysis_gids_dram_cache_native_chunks_per_event",
        "analysis_gids_dram_cache_native_event_completion_ratio",
        "analysis_gids_dram_cache_fill_native_writes_per_fill",
        "analysis_gids_dram_cache_writeback_native_reads_per_writeback",
        "analysis_gids_dram_cache_native_reject_per_chunk",
        "analysis_gids_metadata_cycles_per_access",
        "analysis_gids_metadata_queue_delay_per_access",
        "analysis_gids_control_memory_bytes_per_access",
        "analysis_gids_control_memory_cycles_per_access",
        "analysis_gids_control_memory_queue_delay_per_access",
        "analysis_gids_control_native_chunks_per_event",
        "analysis_gids_control_native_event_completion_ratio",
        "analysis_gids_control_native_reject_per_chunk",
        "analysis_gids_control_warp_issue_wait_per_event",
        "analysis_gids_control_warp_issue_wait_per_access",
        "analysis_gids_cq_scan_entries_per_completion",
        "analysis_gids_cid_release_ratio",
        "analysis_gids_replacement_second_chance_rate",
        "analysis_gids_bam_refcount_release_ratio",
        "analysis_gids_bam_slot_lock_failure_rate",
        "analysis_gids_bam_metadata_atomic_ops_per_access",
        "analysis_gids_bam_metadata_atomic_bytes_per_access",
        "analysis_gids_bam_warp_coalesced_lanes_per_group",
        "analysis_gids_bam_warp_divergence_rate",
        "analysis_gids_bam_cache_lock_retries_per_access",
        "analysis_gids_bam_queue_ticket_fetch_adds_per_storage_request",
        "analysis_gids_bam_queue_lock_acquires_per_storage_request",
        "analysis_gids_bam_queue_lock_retries_per_storage_request",
        "analysis_gids_bam_queue_lock_backoff_cycles_per_storage_request",
        "analysis_gids_bam_cid_ticket_fetch_adds_per_storage_request",
        "analysis_gids_bam_cid_state_fetch_ors_per_storage_request",
        "analysis_gids_bam_cid_state_stores_per_storage_request",
        "analysis_gids_bam_cq_pos_lock_acquires_per_storage_request",
        "analysis_gids_bam_cq_pos_lock_retries_per_storage_request",
        "analysis_gids_bam_cq_pos_lock_backoff_cycles_per_storage_request",
        "analysis_gids_bam_cq_pos_lock_hold_cycles_per_storage_request",
        "analysis_gids_bam_prp1_reads_per_storage_request",
        "analysis_gids_bam_prp1_reads_per_primary_command",
        "analysis_gids_bam_prp2_reads_per_storage_request",
        "analysis_gids_bam_prp2_reads_per_primary_command",
        "analysis_gids_bam_nvm_cmd_headers_per_storage_request",
        "analysis_gids_bam_nvm_cmd_headers_per_primary_command",
        "analysis_gids_bam_nvm_cmd_data_ptrs_per_storage_request",
        "analysis_gids_bam_nvm_cmd_data_ptrs_per_primary_command",
        "analysis_gids_bam_nvm_cmd_rw_blks_per_storage_request",
        "analysis_gids_bam_pc_q_tail_updates_per_second_read",
        "analysis_gids_bam_pc_q_lock_acquires_per_second_read",
        "analysis_gids_bam_extra_reads_updates_per_second_read",
        "analysis_gids_bam_second_reads_per_storage_read",
        "analysis_gids_dirty_eviction_rate",
        "analysis_gids_storage_writebacks_per_dirty_eviction",
        "analysis_gids_logical_access_cycles_per_access",
        "analysis_gids_logical_access_queue_delay_per_access",
        "analysis_gids_logical_ops_per_access",
        "kernel_launches",
        "max_cycle_hit",
        "gids_completion_driven_drain",
        "gids_completion_drain_limit_hit",
        "l2_accesses",
        "l2_misses",
        "l2_miss_rate",
        "l2_pending_hits",
        "l2_reservation_fails",
        "l2_bw_gbs",
        "l2_bw_total_gbs",
        "sim_cycles",
        "tot_sim_cycles",
        "sim_insn",
        "tot_sim_insn",
        "ipc",
        "tot_ipc",
        "stall_dramfull",
        "stall_icnt2sh",
        "mem_read_global",
        "mem_write_global",
        "load_insn",
        "store_insn",
        "stall_shd_mem",
        "scheduler_samples",
        "scheduler_active_warp_sum",
        "scheduler_eligible_warp_sum",
        "scheduler_no_active_samples",
        "scheduler_no_eligible_active_samples",
        "scheduler_issue_active_samples",
        "scheduler_active_warp_max",
        "scheduler_eligible_warp_max",
        "l1cache_bkconflict",
        "gpgpusim_host_timing_enabled",
        *(
            f"gpgpusim_host_timing_{stage}_{suffix}"
            for stage in HOST_TIMING_STAGES
            for suffix in ("us", "calls", "pct")
        ),
        "stdout",
        "stderr",
        "gpgpusim_result",
        "command",
        "gids_storage_window_file",
    ]
    with summary.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)

    status_counts: dict[str, int] = {}
    for row in rows:
        status_counts[str(row["status"])] = status_counts.get(str(row["status"]), 0) + 1
    print(f"summary={summary}", flush=True)
    print("status_counts=" + ",".join(f"{k}:{v}" for k, v in sorted(status_counts.items())), flush=True)
    if args.summary_check == "on":
        check_exit = run_summary_check(
            summary,
            out_dir,
            args.summary_check_mode,
            args.summary_check_fail_on,
            summary_check_expected_partitions,
        )
        if check_exit != 0 and args.summary_check_fail_on != "never":
            return check_exit
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
