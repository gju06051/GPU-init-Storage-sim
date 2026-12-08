#!/usr/bin/env python3
"""Run a BaM Figure-7-style GIDS breakdown smoke.

The rows intentionally keep the same CUDA kernel shape and separate:

* native_hbm_compute: storage array allocated as ordinary cudaMalloc memory.
* gids_cache_api_only: storage array registered with gids_malloc_array(), but
  the registered window is pre-populated into the software DRAM cache so every
  access goes through the BaM-like cache API and hits in HBM.
* gids_full_storage: same storage-backed allocation with a cold software DRAM
  cache, so misses build SQ/CQ commands, use the storage backend, fill HBM
  cache slots, and replay the load.
"""

from __future__ import annotations

import argparse
import csv
import re
import shlex
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

from run_bam_swarmio_benchmark_matrix import (
    DEFAULT_SSD_LATENCY_PROFILE,
    INTEGRATED_SYSTEM_PROFILES,
    SSD_LATENCY_MICROSECONDS,
    dram_cache_granularity_provenance,
    resolve_integrated_storage_latency,
)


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
GRAPH_MANIFEST = (
    ACCELSIM_ROOT
    / "gpu_benchmark"
    / "benchmarks"
    / "prepare"
    / "gids_graph_embedding_manifest.tsv"
)
PREPARE_DIR = ACCELSIM_ROOT / "gpu_benchmark" / "benchmarks" / "prepare"
SCADA_BENCHMARK = "gids_scada_random_read_env"
GRAPH_BENCHMARK = "gids_graph_embedding_env"
SCADA_ECHO_RE = re.compile(
    r"gids_scada_random_read_proxy .*threads=(?P<threads>\d+) "
    r"reads_per_thread=(?P<reads_per_thread>\d+) "
    r"passes=(?P<passes>\d+) .*requests=(?P<requests>\d+) "
    r"active_ssds=(?P<active_ssds>\d+) queue_pairs=(?P<queue_pairs>\d+) "
    r".*record_bytes=(?P<record_bytes>\d+) "
    r"locality_pages=(?P<locality_pages>\d+)"
)
GRAPH_ECHO_RE = re.compile(
    r"gids_graph_embedding_proxy mode=(?P<mode>\S+) alloc=(?P<alloc>\S+) "
    r"pattern=(?P<pattern>\S+) requests=(?P<requests>\d+) "
    r"entries=(?P<entries>\d+) dim=(?P<dim>\d+) "
    r"locality=(?P<locality>\d+) iters=(?P<iters>\d+) "
    r"block_size=(?P<block_size>\d+) record_bytes=(?P<record_bytes>\d+) "
    r"storage_bytes=(?P<storage_bytes>\d+)"
    r"(?: .*?final_frontier=(?P<final_frontier>\d+))?"
    r"(?: .*?checksum=(?P<checksum>[-+0-9.eE]+))?"
)


@dataclass(frozen=True)
class RowSpec:
    name: str
    backend: str
    alloc_mode: str
    prepopulate: bool


ROWS = (
    RowSpec("native_hbm_compute", "native", "native", False),
    RowSpec("gids_cache_api_only", "gids", "gids", True),
    RowSpec("gids_full_storage", "gids", "gids", False),
)


def as_float(value: str | None, default: float = 0.0) -> float:
    if value is None or value == "":
        return default
    try:
        return float(value)
    except ValueError:
        return default


def as_int(value: str | None, default: int = 0) -> int:
    if value is None or value == "":
        return default
    try:
        return int(float(value))
    except ValueError:
        return default


def fmt(value: float | None) -> str:
    if value is None:
        return ""
    return f"{value:.6f}"


def read_summary(path: Path) -> dict[str, str]:
    with path.open(newline="", encoding="utf-8", errors="replace") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        return {}
    return rows[0]


def workload_record_bytes(args: argparse.Namespace) -> int:
    if args.workload == "graph":
        return args.dim * 4
    return args.record_bytes


def dram_cache_native_req_bytes(args: argparse.Namespace) -> int:
    value = str(args.gids_dram_cache_native_req_bytes).strip().lower()
    if value == "record":
        return workload_record_bytes(args)
    parsed = int(value)
    if parsed <= 0:
        raise ValueError("--gids-dram-cache-native-req-bytes must be positive")
    return parsed


def workload_cache_capacity(args: argparse.Namespace, row: RowSpec | None = None) -> int:
    if args.workload == "graph":
        if row is not None and row.prepopulate:
            return args.entries * workload_record_bytes(args)
        return args.locality * workload_record_bytes(args)
    return args.locality_pages * workload_record_bytes(args)


def workload_manifest(args: argparse.Namespace) -> Path:
    return GRAPH_MANIFEST if args.workload == "graph" else SCADA_MANIFEST


def workload_benchmark(args: argparse.Namespace) -> str:
    return GRAPH_BENCHMARK if args.workload == "graph" else SCADA_BENCHMARK


def workload_build_target(args: argparse.Namespace) -> str:
    return "gids_graph_embedding_proxy" if args.workload == "graph" else "gids_scada_random_read_proxy"


def workload_expected_cold_misses(args: argparse.Namespace) -> int | None:
    if (
        args.workload == "graph"
        and args.pattern == "sequential"
        and args.graph_mode
        not in (
            "frontier_bfs_dynamic",
            "frontier_bfs_compact",
            "frontier_bfs_prefix_compact",
            "frontier_bfs_multiblock_prefix_compact",
            "frontier_bfs_atomic_queue",
        )
    ):
        return min(args.requests, args.locality)
    return None


def workload_expected_gids_accesses(args: argparse.Namespace) -> int | None:
    if args.workload == "graph":
        if args.graph_mode in (
            "frontier_bfs_dynamic",
            "frontier_bfs_compact",
            "frontier_bfs_prefix_compact",
            "frontier_bfs_multiblock_prefix_compact",
            "frontier_bfs_atomic_queue",
        ):
            return None
        return args.requests * args.dim * args.graph_iters
    if args.workload == "scada":
        return args.threads * args.reads_per_thread
    return None


def workload_extra_env(row: RowSpec, args: argparse.Namespace) -> list[str]:
    if args.workload == "graph":
        return [
            "GIDS_GRAPH_MODE=" + args.graph_mode,
            "GIDS_GRAPH_ALLOC_MODE=" + row.alloc_mode,
            "GIDS_GRAPH_PATTERN=" + args.pattern,
            f"GIDS_GRAPH_REQUESTS={args.requests}",
            f"GIDS_GRAPH_ENTRIES={args.entries}",
            f"GIDS_GRAPH_DIM={args.dim}",
            f"GIDS_GRAPH_LOCALITY={args.locality}",
            f"GIDS_GRAPH_ITERS={args.graph_iters}",
            f"GIDS_GRAPH_BLOCK_SIZE={args.block_size}",
            f"GIDS_CACHE_PREPOPULATE_WINDOWS={1 if row.prepopulate else 0}",
        ]
    return [
        "GIDS_SCADA_MODE=read",
        f"GIDS_SCADA_ALLOC_MODE={row.alloc_mode}",
        f"GIDS_SCADA_THREADS={args.threads}",
        f"GIDS_SCADA_READS_PER_THREAD={args.reads_per_thread}",
        "GIDS_SCADA_PASSES=1",
        "GIDS_SCADA_ACTIVE_SSDS=1",
        f"GIDS_SCADA_QUEUE_PAIRS={args.queue_pairs}",
        f"GIDS_SCADA_RECORD_BYTES={args.record_bytes}",
        f"GIDS_SCADA_LOCALITY_PAGES={args.locality_pages}",
        "GIDS_SCADA_PRODUCER_MODE=bounded",
        "GIDS_SCADA_PARTITION_SPREAD=on",
        f"GIDS_CACHE_PREPOPULATE_WINDOWS={1 if row.prepopulate else 0}",
    ]


def attach_benchmark_echo(row: dict[str, str], args: argparse.Namespace) -> None:
    stdout = row.get("stdout", "")
    if not stdout:
        row["breakdown_benchmark_echo_ok"] = "0"
        row["breakdown_benchmark_echo_reason"] = "missing_stdout_path"
        return
    path = Path(stdout)
    if not path.exists():
        row["breakdown_benchmark_echo_ok"] = "0"
        row["breakdown_benchmark_echo_reason"] = "stdout_path_missing"
        return
    text = path.read_text(encoding="utf-8", errors="replace")
    match = None
    echo_re = GRAPH_ECHO_RE if args.workload == "graph" else SCADA_ECHO_RE
    for candidate in echo_re.finditer(text):
        match = candidate
    if match is None:
        row["breakdown_benchmark_echo_ok"] = "0"
        row["breakdown_benchmark_echo_reason"] = "benchmark_echo_missing"
        return

    if args.workload == "graph":
        expected = {
            "requests": args.requests,
            "entries": args.entries,
            "dim": args.dim,
            "locality": args.locality,
            "iters": args.graph_iters,
            "block_size": args.block_size,
            "record_bytes": workload_record_bytes(args),
        }
        for key in ("mode", "pattern"):
            actual_text = match.group(key)
            expected_text = args.graph_mode if key == "mode" else args.pattern
            row[f"breakdown_benchmark_{key}"] = actual_text
            if actual_text != expected_text:
                row["breakdown_benchmark_echo_ok"] = "0"
                row["breakdown_benchmark_echo_reason"] = (
                    f"{key}:{actual_text}!={expected_text}"
                )
                return
        final_frontier = match.groupdict().get("final_frontier")
        if final_frontier is not None:
            row["breakdown_benchmark_final_frontier"] = final_frontier
        checksum = match.groupdict().get("checksum")
        if checksum is not None:
            row["breakdown_benchmark_checksum"] = checksum
    else:
        expected = {
            "threads": args.threads,
            "reads_per_thread": args.reads_per_thread,
            "passes": 1,
            "requests": args.threads * args.reads_per_thread,
            "active_ssds": 1,
            "queue_pairs": args.queue_pairs,
            "record_bytes": args.record_bytes,
            "locality_pages": args.locality_pages,
        }
    mismatches: list[str] = []
    for key, expected_value in expected.items():
        actual = as_int(match.group(key))
        row[f"breakdown_benchmark_{key}"] = str(actual)
        if actual != expected_value:
            mismatches.append(f"{key}:{actual}!={expected_value}")
    if mismatches:
        row["breakdown_benchmark_echo_ok"] = "0"
        row["breakdown_benchmark_echo_reason"] = ";".join(mismatches)
    else:
        row["breakdown_benchmark_echo_ok"] = "1"
        row["breakdown_benchmark_echo_reason"] = "ok"


def run_command(cmd: list[str], cwd: Path) -> None:
    print("$ " + shlex.join(cmd), flush=True)
    subprocess.run(cmd, cwd=cwd, check=True)


def build_benchmark(args: argparse.Namespace) -> None:
    run_command(["make", "-C", str(PREPARE_DIR), workload_build_target(args)], ACCELSIM_ROOT)


def runner_command(row: RowSpec, args: argparse.Namespace, out_dir: Path) -> list[str]:
    record_bytes = workload_record_bytes(args)
    cache_capacity = workload_cache_capacity(args, row)
    cmd = [
        sys.executable,
        str(RUNNER),
        "--backend",
        row.backend,
        "--gids-base-backend",
        "native",
        "--manifest",
        str(workload_manifest(args)),
        "--benchmarks",
        workload_benchmark(args),
        "--latencies",
        str(args.latency),
        "--queue-limits",
        str(args.queue_depth),
        "--config-variant",
        args.config_variant,
        "--gpgpusim-config",
        str(args.gpgpusim_config),
        "--max-cycle",
        str(args.max_cycle),
        "--timeout",
        str(args.timeout),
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
        str(record_bytes),
        "--gids-cache-capacity",
        str(cache_capacity),
        "--gids-num-queues",
        str(args.queue_pairs),
        "--gids-sq-depth",
        str(args.queue_depth),
        "--gids-cq-depth",
        str(args.queue_depth),
        "--gids-cid-count",
        str(args.queue_depth),
        "--gids-cache-replacement",
        "clock",
        "--gids-direct-io-mode",
        "0",
        "--gids-intercept-path",
        "pre_l2_pseudo_op",
        "--gids-completion-path",
        "cache_slot_replay",
        "--gids-dram-cache-path",
        "native",
        "--gids-dram-cache-native-req-bytes",
        str(dram_cache_native_req_bytes(args)),
        "--gids-control-path",
        "native",
        "--gids-control-native-req-bytes",
        "32",
        "--gids-target-miops",
        f"{args.target_miops:.6f}",
        "--gids-target-unit-bytes",
        str(record_bytes),
        "--gids-storage-backend-model",
        args.storage_backend_model,
        "--gids-sched-instances",
        str(args.sched_instances),
        "--gids-swarmio-io-unit-bytes",
        str(record_bytes),
        "--gids-swarmio-service-units",
        str(args.service_units),
        "--gids-swarmio-workers-per-service-unit",
        "1",
        "--gids-swarmio-worker-queue-size",
        "4096",
        "--gids-swarmio-commit-queue-size",
        "0",
        "--gids-sq-doorbell-cycles",
        "2",
        "--gids-cq-poll-cycles",
        "3",
        "--gids-pcie-fabric-bytes-per-cycle",
        str(args.gids_pcie_fabric_bytes_per_cycle),
    ]
    for env in workload_extra_env(row, args):
        cmd.extend(["--extra-env", env])
    cmd.extend(["--out-dir", str(out_dir)])
    if args.a100_l2_8mb:
        cmd.append("--a100-l2-8mb")
    return cmd


def run_row(row: RowSpec, args: argparse.Namespace, out_dir: Path) -> dict[str, str]:
    row_out = out_dir / row.name
    cmd = runner_command(row, args, row_out)
    run_command(cmd, INTEGRATION_ROOT)
    summary = read_summary(row_out / "summary.csv")
    summary["breakdown_row"] = row.name
    summary["breakdown_alloc_mode"] = row.alloc_mode
    summary["breakdown_prepopulate"] = "1" if row.prepopulate else "0"
    summary["breakdown_system_profile"] = args.system_profile
    summary["breakdown_ssd_latency_profile"] = args.ssd_latency_profile
    summary["breakdown_storage_latency_cycles"] = str(args.latency)
    summary["breakdown_storage_latency_provenance"] = (
        args.storage_latency_provenance
    )
    summary["breakdown_dram_cache_native_req_bytes"] = str(
        dram_cache_native_req_bytes(args)
    )
    summary["breakdown_dram_cache_granularity_provenance"] = (
        args.dram_cache_granularity_provenance
    )
    summary["breakdown_pcie_fabric_bytes_per_cycle"] = str(
        args.gids_pcie_fabric_bytes_per_cycle
    )
    summary["breakdown_pcie_fabric_provenance"] = args.pcie_fabric_provenance
    expected_cold_misses = workload_expected_cold_misses(args)
    if row.name == "gids_full_storage" and expected_cold_misses is not None:
        actual_misses = as_int(summary.get("gids_total_misses"))
        summary["breakdown_expected_cold_misses"] = str(expected_cold_misses)
        summary["breakdown_cold_miss_count_ok"] = (
            "1" if actual_misses == expected_cold_misses else "0"
        )
    expected_accesses = workload_expected_gids_accesses(args)
    if row.backend == "gids" and expected_accesses is not None:
        actual_accesses = as_int(summary.get("gids_total_accesses"))
        summary["breakdown_expected_gids_accesses"] = str(expected_accesses)
        summary["breakdown_gids_access_count_ok"] = (
            "1" if actual_accesses == expected_accesses else "0"
        )
    attach_benchmark_echo(summary, args)
    return summary


def cycles(row: dict[str, str]) -> float:
    value = as_float(row.get("tot_sim_cycles"))
    if value > 0:
        return value
    return as_float(row.get("sim_cycles"))


def instructions(row: dict[str, str]) -> float:
    value = as_float(row.get("tot_sim_insn"))
    if value > 0:
        return value
    return as_float(row.get("sim_insn"))


def same_float_text(left: str | None, right: str | None, tolerance: float = 1.0e-6) -> bool:
    if left is None or right is None or left == "" or right == "":
        return True
    return abs(as_float(left) - as_float(right)) <= tolerance


def classify(row: dict[str, str]) -> str:
    name = row.get("breakdown_row", "")
    accesses = as_int(row.get("gids_total_accesses"))
    hits = as_int(row.get("gids_total_hits"))
    misses = as_int(row.get("gids_total_misses"))
    reads = as_int(row.get("gids_total_storage_read_requests"))
    matched = as_int(row.get("gids_storage_window_matched_accesses"))
    replay = as_int(row.get("gids_total_cache_slot_replay_requests"))
    replay_done = as_int(row.get("gids_total_cache_slot_replay_completions"))
    if name == "native_hbm_compute":
        if row.get("breakdown_benchmark_echo_ok") != "1":
            return "native_benchmark_env_mismatch"
        if accesses == 0:
            return "native_compute_ok"
        return "native_compute_has_gids_traffic"
    if name == "gids_cache_api_only":
        if row.get("breakdown_benchmark_echo_ok") != "1":
            return "cache_api_benchmark_env_mismatch"
        if (
            accesses > 0
            and hits >= accesses
            and misses == 0
            and reads == 0
            and replay > 0
            and replay == replay_done
        ):
            return "cache_api_hit_only_ok"
        return "cache_api_hit_only_mismatch"
    if name == "gids_full_storage":
        if row.get("breakdown_benchmark_echo_ok") != "1":
            return "full_storage_benchmark_env_mismatch"
        if accesses > 0 and matched > 0 and misses > 0 and reads > 0:
            return "full_storage_miss_path_ok"
        return "full_storage_missing_storage_io"
    return "unknown"


def timing_validity(
    native: dict[str, str], cache_only: dict[str, str], full_storage: dict[str, str]
) -> tuple[bool, str]:
    native_cycles = cycles(native)
    cache_cycles = cycles(cache_only)
    full_cycles = cycles(full_storage)
    native_insn = instructions(native)
    cache_insn = instructions(cache_only)
    native_load_insn = as_float(native.get("load_insn"))
    cache_load_insn = as_float(cache_only.get("load_insn"))
    reasons: list[str] = []

    if classify(native) != "native_compute_ok":
        reasons.append("native_row_has_gids_traffic")
    if classify(cache_only) != "cache_api_hit_only_ok":
        reasons.append("cache_only_not_hit_only")
    if classify(full_storage) != "full_storage_miss_path_ok":
        reasons.append("full_storage_missing_miss_path")
    native_frontier = native.get("breakdown_benchmark_final_frontier", "")
    cache_frontier = cache_only.get("breakdown_benchmark_final_frontier", "")
    full_frontier = full_storage.get("breakdown_benchmark_final_frontier", "")
    if native_frontier and cache_frontier and cache_frontier != native_frontier:
        reasons.append("cache_only_final_frontier_mismatch")
    if native_frontier and full_frontier and full_frontier != native_frontier:
        reasons.append("full_storage_final_frontier_mismatch")
    native_checksum = native.get("breakdown_benchmark_checksum", "")
    cache_checksum = cache_only.get("breakdown_benchmark_checksum", "")
    full_checksum = full_storage.get("breakdown_benchmark_checksum", "")
    if not same_float_text(native_checksum, cache_checksum):
        reasons.append("cache_only_checksum_mismatch")
    if not same_float_text(native_checksum, full_checksum):
        reasons.append("full_storage_checksum_mismatch")
    if native_cycles > 0 and cache_cycles > 0 and cache_cycles < native_cycles:
        reasons.append("cache_only_cycles_below_native")
    if cache_cycles > 0 and full_cycles > 0 and full_cycles < cache_cycles:
        reasons.append("full_storage_cycles_below_cache_only")
    if native_insn > 0 and cache_insn > 0 and cache_insn < native_insn * 0.9:
        reasons.append("cache_only_instruction_count_below_native")
    if (
        native_load_insn > 0
        and cache_load_insn > 0
        and cache_load_insn < native_load_insn * 0.9
    ):
        reasons.append("cache_only_load_instruction_count_below_native")

    if reasons:
        return False, ";".join(reasons)
    return True, "valid"


def summarize(rows: list[dict[str, str]], out_dir: Path) -> list[dict[str, str]]:
    by_name = {row["breakdown_row"]: row for row in rows}
    native_row = by_name.get("native_hbm_compute", {})
    cache_row = by_name.get("gids_cache_api_only", {})
    full_row = by_name.get("gids_full_storage", {})
    compute_cycles = cycles(native_row)
    cache_cycles = cycles(cache_row)
    full_cycles = cycles(full_row)
    valid, validity_reason = timing_validity(native_row, cache_row, full_row)
    cache_api_overhead = cache_cycles - compute_cycles if valid else None
    storage_io_estimate = full_cycles - cache_cycles if valid else None
    total_extra = full_cycles - compute_cycles if valid else None

    output: list[dict[str, str]] = []
    for row in rows:
        row_cycles = cycles(row)
        row_insn = instructions(row)
        accesses = as_int(row.get("gids_total_accesses"))
        storage_reads = as_int(row.get("gids_total_storage_read_requests"))
        storage_read_completions = as_int(
            row.get("gids_total_storage_read_completions")
        )
        output.append(
            {
                "row": row["breakdown_row"],
                "status": row.get("status", ""),
                "classification": classify(row),
                "system_profile": row.get("breakdown_system_profile", ""),
                "ssd_latency_profile": row.get(
                    "breakdown_ssd_latency_profile", ""
                ),
                "storage_latency_cycles": row.get(
                    "breakdown_storage_latency_cycles", ""
                ),
                "storage_latency_provenance": row.get(
                    "breakdown_storage_latency_provenance", ""
                ),
                "dram_cache_native_req_bytes": row.get(
                    "breakdown_dram_cache_native_req_bytes", ""
                ),
                "dram_cache_granularity_provenance": row.get(
                    "breakdown_dram_cache_granularity_provenance", ""
                ),
                "pcie_fabric_bytes_per_cycle": row.get(
                    "breakdown_pcie_fabric_bytes_per_cycle", ""
                ),
                "pcie_fabric_provenance": row.get(
                    "breakdown_pcie_fabric_provenance", ""
                ),
                "breakdown_timing_valid": "1" if valid else "0",
                "breakdown_validity_reason": validity_reason,
                "benchmark_echo_ok": row.get("breakdown_benchmark_echo_ok", ""),
                "benchmark_echo_reason": row.get(
                    "breakdown_benchmark_echo_reason", ""
                ),
                "benchmark_threads": row.get("breakdown_benchmark_threads", ""),
                "benchmark_reads_per_thread": row.get(
                    "breakdown_benchmark_reads_per_thread", ""
                ),
                "benchmark_requests": row.get("breakdown_benchmark_requests", ""),
                "benchmark_mode": row.get("breakdown_benchmark_mode", ""),
                "benchmark_pattern": row.get("breakdown_benchmark_pattern", ""),
                "benchmark_entries": row.get("breakdown_benchmark_entries", ""),
                "benchmark_dim": row.get("breakdown_benchmark_dim", ""),
                "benchmark_locality": row.get("breakdown_benchmark_locality", ""),
                "benchmark_iters": row.get("breakdown_benchmark_iters", ""),
                "benchmark_final_frontier": row.get(
                    "breakdown_benchmark_final_frontier", ""
                ),
                "benchmark_checksum": row.get("breakdown_benchmark_checksum", ""),
                "benchmark_record_bytes": row.get(
                    "breakdown_benchmark_record_bytes", ""
                ),
                "cycles": fmt(row_cycles),
                "cycles_vs_native": fmt(row_cycles - compute_cycles),
                "sim_insn": fmt(row_insn),
                "sim_insn_vs_native": fmt(row_insn - instructions(native_row)),
                "load_insn": row.get("load_insn", ""),
                "load_insn_vs_native": fmt(
                    as_float(row.get("load_insn")) - as_float(native_row.get("load_insn"))
                ),
                "compute_cycles": fmt(compute_cycles),
                "cache_api_overhead_cycles": fmt(cache_api_overhead),
                "storage_io_estimate_cycles": fmt(storage_io_estimate),
                "cache_api_share_of_full_extra": fmt(
                    cache_api_overhead / total_extra
                    if valid
                    and cache_api_overhead is not None
                    and total_extra is not None
                    and total_extra > 0
                    else None
                ),
                "storage_share_of_full_extra": fmt(
                    storage_io_estimate / total_extra
                    if valid
                    and storage_io_estimate is not None
                    and total_extra is not None
                    and total_extra > 0
                    else None
                ),
                "gids_accesses": str(accesses),
                "expected_gids_accesses": row.get(
                    "breakdown_expected_gids_accesses", ""
                ),
                "gids_access_count_ok": row.get(
                    "breakdown_gids_access_count_ok", ""
                ),
                "gids_hits": row.get("gids_total_hits", ""),
                "gids_misses": row.get("gids_total_misses", ""),
                "gids_hit_rate": row.get("gids_hit_rate", ""),
                "expected_cold_misses": row.get(
                    "breakdown_expected_cold_misses", ""
                ),
                "cold_miss_count_ok": row.get("breakdown_cold_miss_count_ok", ""),
                "storage_reads": str(storage_reads),
                "storage_read_completions": str(storage_read_completions),
                "storage_completion_gap": str(
                    storage_reads - storage_read_completions
                ),
                "cache_slot_replay_requests": row.get(
                    "gids_total_cache_slot_replay_requests", ""
                ),
                "cache_slot_replay_completions": row.get(
                    "gids_total_cache_slot_replay_completions", ""
                ),
                "metadata_cycles_per_access": row.get(
                    "analysis_gids_metadata_cycles_per_access", ""
                ),
                "control_cycles_per_access": row.get(
                    "analysis_gids_control_memory_cycles_per_access", ""
                ),
                "dram_cache_cycles_per_access": row.get(
                    "analysis_gids_dram_cache_service_cycles_per_access", ""
                ),
                "micro_op_scoreboard_wait_per_access": row.get(
                    "analysis_gids_micro_op_scoreboard_wait_cycles_per_access", ""
                ),
                "stdout": row.get("stdout", ""),
                "stderr": row.get("stderr", ""),
            }
        )
    return output


def write_csv(path: Path, rows: list[dict[str, str]]) -> None:
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fields: list[str] = []
    seen: set[str] = set()
    for row in rows:
        for key in row:
            if key not in seen:
                seen.add(key)
                fields.append(key)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def write_report(path: Path, rows: list[dict[str, str]]) -> None:
    lines = [
        "# GIDS BaM-Style Breakdown",
        "",
        "This is a small Figure-7-style decomposition: native HBM compute, "
        "BaM-like software DRAM-cache API with all pages pre-populated, and "
        "cold full GIDS storage miss path.",
        "",
        "| row | status | class | timing valid | requests | iters | final frontier | checksum | cycles | insn | load insn | accesses | hits/misses | expected misses | storage reads | replay |",
        "| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- | --- | --- | --- |",
    ]
    for row in rows:
        lines.append(
            "| {row} | {status} | {cls} | {valid} | {requests} | {iters} | {final_frontier} | {checksum} | {cycles} | {insn} | {load_insn} | {accesses} {accesses_ok} | {hits}/{misses} | {expected} {expected_ok} | {reads}/{done} gap {gap} | {replay}/{replay_done} |".format(
                row=row["row"],
                status=row["status"],
                cls=row["classification"],
                valid=row["breakdown_timing_valid"],
                requests=row["benchmark_requests"],
                iters=row["benchmark_iters"],
                final_frontier=row["benchmark_final_frontier"],
                checksum=row["benchmark_checksum"],
                cycles=row["cycles"],
                insn=row["sim_insn"],
                load_insn=row["load_insn"],
                accesses=row["gids_accesses"],
                accesses_ok=(
                    "ok=" + row["gids_access_count_ok"]
                    if row["gids_access_count_ok"]
                    else ""
                ),
                hits=row["gids_hits"],
                misses=row["gids_misses"],
                expected=row["expected_cold_misses"],
                expected_ok=(
                    "ok=" + row["cold_miss_count_ok"]
                    if row["cold_miss_count_ok"]
                    else ""
                ),
                reads=row["storage_reads"],
                done=row["storage_read_completions"],
                gap=row["storage_completion_gap"],
                replay=row["cache_slot_replay_requests"],
                replay_done=row["cache_slot_replay_completions"],
            )
        )
    if rows:
        first = rows[0]
        if first["breakdown_timing_valid"] != "1":
            lines.extend(
                [
                    "",
                    "## Timing Validity",
                    "",
                    "This run is a semantic smoke, not a valid absolute BaM "
                    "Figure-7 timing decomposition.",
                    "",
                    f"- reason: {first['breakdown_validity_reason']}",
                    "- interpretation: native, cache-only, and full-storage "
                    "paths are functionally separated, but the current "
                    "pre-L2/cache-slot replay path compresses AccelSim shader "
                    "instruction accounting relative to native HBM execution.",
                ]
            )
        lines.extend(
            [
                "",
                "## Derived Breakdown",
                "",
                f"- system_profile: {first['system_profile']}",
                f"- ssd_latency_profile: {first['ssd_latency_profile']}",
                f"- storage_latency_cycles: {first['storage_latency_cycles']}",
                f"- storage_latency_provenance: {first['storage_latency_provenance']}",
                f"- dram_cache_native_req_bytes: {first['dram_cache_native_req_bytes']}",
                f"- dram_cache_granularity_provenance: {first['dram_cache_granularity_provenance']}",
                f"- pcie_fabric_bytes_per_cycle: {first['pcie_fabric_bytes_per_cycle']}",
                f"- pcie_fabric_provenance: {first['pcie_fabric_provenance']}",
                f"- compute_cycles: {first['compute_cycles']}",
                f"- cache_api_overhead_cycles: {first['cache_api_overhead_cycles']}",
                f"- storage_io_estimate_cycles: {first['storage_io_estimate_cycles']}",
                f"- cache_api_share_of_full_extra: {first['cache_api_share_of_full_extra']}",
                f"- storage_share_of_full_extra: {first['storage_share_of_full_extra']}",
            ]
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workload", choices=("scada", "graph"), default="scada")
    parser.add_argument("--threads", type=int, default=128)
    parser.add_argument("--reads-per-thread", type=int, default=1)
    parser.add_argument("--record-bytes", type=int, default=512)
    parser.add_argument("--locality-pages", type=int, default=128)
    parser.add_argument(
        "--graph-mode",
        choices=(
            "graph_fetch",
            "embedding",
            "frontier_bfs",
            "frontier_bfs_dynamic",
            "frontier_bfs_compact",
            "frontier_bfs_prefix_compact",
            "frontier_bfs_multiblock_prefix_compact",
            "frontier_bfs_atomic_queue",
        ),
        default="graph_fetch",
    )
    parser.add_argument("--requests", type=int, default=64)
    parser.add_argument("--entries", type=int, default=128)
    parser.add_argument("--dim", type=int, default=128)
    parser.add_argument("--locality", type=int, default=128)
    parser.add_argument("--graph-iters", type=int, default=1)
    parser.add_argument(
        "--pattern", choices=("random", "sequential"), default="random"
    )
    parser.add_argument("--block-size", type=int, default=128)
    parser.add_argument("--queue-pairs", type=int, default=8)
    parser.add_argument("--queue-depth", type=int, default=1024)
    parser.add_argument(
        "--gids-dram-cache-native-req-bytes",
        default="64",
        help=(
            "Native HBM cache-fill chunk; calibrated default 64 B. Use "
            "32/64/128 for sensitivity. 'record' is a labeled legacy "
            "synthetic one-request-per-record override."
        ),
    )
    parser.add_argument(
        "--latency",
        type=int,
        default=0,
        help=(
            "Explicit storage-latency cycles. 0 derives the measured value "
            "from --system-profile/--ssd-latency-profile; a sub-1000 value "
            "is labeled as a synthetic smoke override."
        ),
    )
    parser.add_argument("--target-miops", type=float, default=10.0)
    parser.add_argument("--service-units", type=int, default=4)
    parser.add_argument("--sched-instances", type=int, default=8)
    parser.add_argument("--max-cycle", type=int, default=100_000)
    parser.add_argument("--timeout", type=int, default=120)
    parser.add_argument("--config-variant", default="canonical")
    parser.add_argument(
        "--gids-pcie-fabric-bytes-per-cycle",
        default="profile",
        help=(
            "profile selects 18 B/core-cycle for A100/Gen4 or 32 for "
            "H100/Gen5; a positive value is an explicit ablation."
        ),
    )
    parser.add_argument(
        "--system-profile",
        choices=tuple(INTEGRATED_SYSTEM_PROFILES),
        default="bam_a100_gen4",
        help="GPU/PCIe calibration profile; the BaM breakdown defaults to A100/Gen4.",
    )
    parser.add_argument(
        "--ssd-latency-profile",
        choices=tuple(
            INTEGRATED_SYSTEM_PROFILES["bam_a100_gen4"].storage_latency_cycles
        ),
        default=DEFAULT_SSD_LATENCY_PROFILE,
        help="Measured Optane 11 us or Samsung 324 us latency profile.",
    )
    parser.add_argument(
        "--gpgpusim-config",
        type=Path,
        default=None,
        help=(
            "Explicit AccelSim config. Default selects the canonical one-stack "
            "A100 or H100 config paired with --system-profile."
        ),
    )
    parser.add_argument("--a100-l2-8mb", action="store_true")
    parser.add_argument(
        "--storage-backend-model",
        choices=("target_ssd_envelope", "swarmio_artifact"),
        default="swarmio_artifact",
    )
    parser.add_argument(
        "--skip-build",
        action="store_true",
        help="Do not rebuild the selected benchmark proxy before running.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print all three resolved runner commands without building or executing.",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=INTEGRATION_ROOT / "results" / "gids_bam_breakdown_smoke",
    )
    args = parser.parse_args()

    try:
        args.latency, args.storage_latency_provenance = (
            resolve_integrated_storage_latency(
                args.system_profile,
                args.ssd_latency_profile,
                args.latency,
            )
        )
    except ValueError as exc:
        parser.error(str(exc))
    system_profile = INTEGRATED_SYSTEM_PROFILES[args.system_profile]
    args.gpgpusim_config = (
        args.gpgpusim_config.expanduser().resolve()
        if args.gpgpusim_config is not None
        else system_profile.smoke_gpgpusim_config.resolve()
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
    try:
        dram_cache_native_req_bytes(args)
        args.dram_cache_granularity_provenance = (
            dram_cache_granularity_provenance(
                args.gids_dram_cache_native_req_bytes
            )
        )
    except (ValueError, argparse.ArgumentTypeError) as exc:
        parser.error(str(exc))
    latency_label = (
        f"measured, {SSD_LATENCY_MICROSECONDS[args.ssd_latency_profile]} us nominal"
        if args.storage_latency_provenance == "measured_profile"
        else args.storage_latency_provenance
    )
    print(
        f"storage profile: {args.system_profile}/{args.ssd_latency_profile} "
        f"{args.latency} cycles ({latency_label})",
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
        f"({args.dram_cache_granularity_provenance})",
        flush=True,
    )

    if args.workload == "scada":
        if args.threads <= 0 or args.reads_per_thread <= 0:
            print("--threads and --reads-per-thread must be positive", file=sys.stderr)
            return 2
        if args.record_bytes <= 0 or args.locality_pages <= 0:
            print("--record-bytes and --locality-pages must be positive", file=sys.stderr)
            return 2
        if args.locality_pages < args.threads * args.reads_per_thread:
            print(
                "--locality-pages should cover the request count for a cold-miss breakdown row",
                file=sys.stderr,
            )
            return 2
    else:
        if (
            args.requests <= 0
            or args.entries <= 0
            or args.dim <= 0
            or args.locality <= 0
            or args.graph_iters <= 0
            or args.block_size <= 0
        ):
            print(
                "--requests, --entries, --dim, --locality, --graph-iters, and --block-size must be positive",
                file=sys.stderr,
            )
            return 2
        if args.locality > args.entries:
            print("--locality must be no larger than --entries", file=sys.stderr)
            return 2

    if args.dry_run:
        for row in ROWS:
            print("$ " + shlex.join(runner_command(row, args, args.out_dir / row.name)))
        return 0

    args.out_dir.mkdir(parents=True, exist_ok=True)
    if not args.skip_build:
        build_benchmark(args)
    raw_rows = [run_row(row, args, args.out_dir) for row in ROWS]
    summary_rows = summarize(raw_rows, args.out_dir)
    write_csv(args.out_dir / "bam_breakdown_summary.csv", summary_rows)
    write_report(args.out_dir / "bam_breakdown_report.md", summary_rows)
    for row in summary_rows:
        print(
            "{row}: {status} {cls} cycles={cycles} hits={hits} misses={misses} storage={reads}/{done}".format(
                row=row["row"],
                status=row["status"],
                cls=row["classification"],
                cycles=row["cycles"],
                hits=row["gids_hits"],
                misses=row["gids_misses"],
                reads=row["storage_reads"],
                done=row["storage_read_completions"],
            )
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
