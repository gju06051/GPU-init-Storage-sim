#!/usr/bin/env python3
"""Explicit allocation/placement smoke and frozen synthetic graph sensitivity.

The CUDA proxy checks full CPU-reference outputs. This driver additionally gates
identity, native/storage separation, native replay conservation and clean drain.
These are algorithm proxies, NOT unmodified BaM or hardware accuracy evidence.
Use launch_stage1_campaign.py for durable background execution and cancellation.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, wait, FIRST_COMPLETED
from dataclasses import asdict, dataclass, replace
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import re
import shlex
import signal
import subprocess
import sys
import threading
import time

import run_stage1_ssd_scaling_matrix as evidence
import run_stage1_v2_native_validation as native
import stage1_host_telemetry as telemetry
import bam_api_memory_accounting as memory_accounting

SCRIPT = Path(__file__).resolve()
GIDS = SCRIPT.parent.parent
REPO = GIDS.parent.parent
PREPARE = GIDS.parent / "gpu_benchmark/benchmarks/prepare"
PROXY = PREPARE / "bin/gids_bam_api_workloads"
DEVICE_MANIFEST = GIDS / "calibration/stage1_fidelity_v2_manifest.json"
BASE_MANIFEST = GIDS / "calibration/stage1_ssd_scaling_manifest.json"
EVIDENCE = "BAM_DERIVED_READ_SIDE_API_MECHANISM_AND_SYNTHETIC_GRAPH_SENSITIVITY"
INPUTS = {"vector_add": ("values_a", "values_b"), "sequential_read": ("values",),
          "random_read": ("values", "indices"), "bfs": ("row_offsets", "col_indices"),
          "cc": ("row_offsets", "col_indices")}
PLACEMENTS = ("memory", "storage", "mixed", "reverse_mixed")
PROFILES = ("bam_a100_pcie4", "h100_pcie5")
PRODUCTS = ("gids_optane_4kb_read", "bam_samsung_4kb_read")


@dataclass(frozen=True)
class Case:
    workload: str
    placement: str = "mixed"
    elements: int = 129
    vertices: int = 35
    degree: int = 4
    seed: int = 1
    profile: str = "h100_smoke"
    product: str = "gids_optane_4kb_read"
    ssds: int = 1
    cache_mode: str = "cold"
    # Fixed bounded-mechanism fixture, not a production HBM/cache capacity.
    # Out-of-core studies need an explicit residency budget and larger datasets.
    cache_bytes: int = 1048576
    hbm_chunk: int = 64
    # Explicit named-array syntax must receive the same routing gates as aliases.
    storage_arrays: str | None = None
    # Opt-in frontend requested-byte check, not a global cudaMalloc capacity.
    hbm_budget_bytes: int | None = None
    reserved_hbm_bytes: int | None = None

    @property
    def key(self) -> str:
        identity = asdict(self)
        # Preserve frozen pre-ledger experiment keys; an explicit budget has a
        # distinct identity and cannot silently reuse an unbudgeted result.
        for name in ("hbm_budget_bytes", "reserved_hbm_bytes"):
            if identity[name] is None:
                identity.pop(name)
        digest = evidence.canonical_digest(identity)[:12]
        return f"{self.workload}_{self.placement}_v{self.vertices}_{digest}"


def selected_arrays(case: Case) -> list[str]:
    names = INPUTS[case.workload]
    if case.storage_arrays is not None:
        selected = [] if case.storage_arrays == "none" else case.storage_arrays.split(",")
        if len(set(selected)) != len(selected) or not set(selected) <= set(names):
            raise ValueError("unknown, duplicate or mutable storage array")
        return sorted(selected)
    if case.placement not in PLACEMENTS:
        raise ValueError("unknown placement")
    primary = names[-1] if case.workload in {"bfs", "cc"} else names[0]
    return sorted(name for name in names if case.placement == "storage" or
                  (case.placement == "mixed" and name == primary) or
                  (case.placement == "reverse_mixed" and name != primary))


def build_plan(suite: str) -> list[Case]:
    cases = []
    if suite == "smoke":
        for workload in INPUTS:
            placements = ("memory", "storage") if workload == "sequential_read" else PLACEMENTS
            cases += [Case(workload, placement) for placement in placements]
        for workload in ("bfs", "cc"):
            cases += [Case(workload, storage_arrays="col_indices"),
                      Case(workload, "storage", cache_mode="cache_only")]
            # A small graph on full GPU profiles exercises two controllers.
            # Long-latency Samsung has a separate reduced-GPU plumbing pilot.
            cases += [Case(workload, "storage", vertices=4, degree=1, profile=profile, ssds=2)
                      for profile in PROFILES]
            cases += [Case(workload, "storage", vertices=4, degree=1,
                           product="bam_samsung_4kb_read", ssds=2)]
    elif suite == "graph":
        for workload in ("bfs", "cc"):
            for vertices in (512, 4096):
                for degree in (4, 12):
                    cases += [Case(workload, placement, vertices=vertices, degree=degree,
                                   profile="h100_pcie5") for placement in PLACEMENTS]
            for profile in PROFILES:
                base = Case(workload, vertices=4096, degree=12, profile=profile)
                for product in PRODUCTS:
                    for ssds in (1, 2):
                        for mode in ("cold", "cache_only"):
                            cases.append(replace(base, product=product, ssds=ssds, cache_mode=mode))
                cases += [replace(base, hbm_chunk=chunk) for chunk in (32, 128)]
    elif suite == "capacity":
        # Admission plumbing only. Declared budget/reserve are test inputs,
        # not a measured HBM residency ledger or an out-of-core workload.
        cases = [Case(workload, placement, hbm_budget_bytes=80 * 1024**3,
                      reserved_hbm_bytes=1024**3)
                 for workload in ("vector_add", "bfs", "cc") for placement in ("memory", "mixed")]
    else:
        raise ValueError("unknown suite")
    return list(dict.fromkeys(cases))


def utc() -> str:
    return datetime.now(timezone.utc).isoformat()


def write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n")
    temporary.replace(path)


def workload_command(case: Case) -> list[str]:
    capacity_options(case)
    command = [str(PROXY), "--workload", case.workload, "--elements", str(case.elements),
               "--vertices", str(case.vertices), "--degree", str(case.degree), "--seed", str(case.seed)]
    if case.hbm_budget_bytes is not None:
        command += ["--hbm-budget-bytes", str(case.hbm_budget_bytes), "--cache-bytes", str(case.cache_bytes),
                    "--reserved-hbm-bytes", str(case.reserved_hbm_bytes)]
    if case.storage_arrays is None:
        return command + ["--placement", case.placement]
    selected_arrays(case)
    return command + ["--storage-arrays", case.storage_arrays]


def capacity_options(case: Case) -> None:
    if type(case.cache_bytes) is not int or not 0 < case.cache_bytes <= 2**64 - 1 or case.cache_bytes % 4096:
        raise ValueError("cache size must be a positive uint64 multiple of 4096 bytes")
    values = (case.hbm_budget_bytes, case.reserved_hbm_bytes)
    if all(value is None for value in values):
        return
    if any(type(value) is not int or value < 0 or value > 2**64 - 1 for value in values):
        raise ValueError("HBM budget and reserved bytes must both be uint64 integers")
    if not case.hbm_budget_bytes or case.cache_bytes + case.reserved_hbm_bytes > case.hbm_budget_bytes:
        raise ValueError("HBM budget cannot admit declared cache and reserved bytes")


def command_for(case: Case, destination: Path, timeout: int) -> list[str]:
    selected_arrays(case)
    capacity_options(case)
    if case.product not in PRODUCTS or case.profile not in (*PROFILES, "h100_smoke"):
        raise ValueError("unknown device/GPU profile")
    if case.ssds not in (1, 2) or case.cache_mode not in ("cold", "cache_only"):
        raise ValueError("invalid storage count/cache mode")
    if case.hbm_chunk not in (32, 64, 128) or case.cache_bytes <= 0 or case.cache_bytes % 4096:
        raise ValueError("invalid native chunk/cache size")
    device = json.loads(DEVICE_MANIFEST.read_text())["device_service_inputs"][case.product]
    profiles = json.loads(BASE_MANIFEST.read_text())["gpu_profiles"]
    profile = profiles["h100_pcie5" if case.profile == "h100_smoke" else case.profile]
    latency = math.ceil(device["effective_latency_ns"] * profile["core_clock_mhz"] / 1000)
    config = native.CONFIG if case.profile == "h100_smoke" else (
        BASE_MANIFEST.parent / profile["gpgpusim_config"]).resolve()
    base = native.Case(case.key, "bam_api", 1, 1, 0, case.cache_bytes)
    command = native.command_for(base, destination / "raw", native.PROFILE_FLAGS["native_l2_v2"], timeout)
    options = {"manifest": str(destination / "workload.tsv"), "gids-storage-window-file": "",
               "gpgpusim-config": str(config), "latencies": str(latency), "queue-limits": "1024",
               "gids-num-queues": "128", "gids-target-unit-bytes": "4096",
               "gids-swarmio-io-unit-bytes": "4096",
               "gids-target-miops": str(device["per_ssd_miops"] * case.ssds),
               "gids-dram-cache-native-req-bytes": str(case.hbm_chunk),
               # No wall timeout in graph runs; simulated runaway guards remain.
               "max-cycle": "20000000" if case.profile == "h100_smoke" else "2000000000",
               "gids-completion-drain-max-extra-cycle": "20000000"}
    for option, value in options.items():
        command[command.index("--" + option) + 1] = value
    command += ["--gids-storage-api", "explicit", "--gids-control-queue-depth", "1024",
                "--gids-dram-cache-queue-depth", "1024", "--gids-storage-queue-depth", "0",
                "--gids-pcie-fabric-bytes-per-cycle", str(profile["pcie_bytes_per_core_cycle"]),
                "--gids-pcie-fabric-base-cycles", "0", "--gids-progress", "on",
                "--gids-progress-interval-ms", "5000"]
    environment = {"GIDS_ACTIVE_SSDS": str(case.ssds), "GIDS_NUM_CONTROLLERS": str(case.ssds),
                   "GIDS_STORAGE_READ_LATENCY": str(latency),
                   "GIDS_CACHE_PREPOPULATE_WINDOWS": "1" if case.cache_mode == "cache_only" else "0",
                   "GIDS_STORAGE_BLOCK_SIZE": "512", "GIDS_STORAGE_QUEUE_MAPPING": "ssd_data_mapping",
                   "GIDS_STORAGE_DATA_MAPPING": "striped",
                   "GIDS_STORAGE_READ_MIOPS_PER_SSD": "0",
                   "GIDS_STORAGE_READ_BANDWIDTH_GBPS_PER_SSD": "0",
                   "GIDS_CONTROL_LAYOUT_RESERVE_DEPTH": "4096"}
    for key, value in environment.items():
        matches = [i for i, arg in enumerate(command) if arg.startswith(key + "=")]
        if matches:
            if len(matches) != 1: raise ValueError("duplicate environment key:" + key)
            command[matches[0]] = key + "=" + value
        else:
            command += ["--extra-env", key + "=" + value]
    return command


def capture_inputs() -> dict:
    paths = [SCRIPT, Path(telemetry.__file__), Path(memory_accounting.__file__), PROXY, PREPARE / "Makefile", DEVICE_MANIFEST, BASE_MANIFEST,
             *sorted((GIDS / "include/gids").glob("*.h*"))]
    profiles = json.loads(BASE_MANIFEST.read_text())["gpu_profiles"]
    paths += [(BASE_MANIFEST.parent / p["gpgpusim_config"]).resolve() for p in profiles.values()]
    return {"native": native.capture_inputs(), "campaign": [evidence.file_record(p) for p in paths]}


def final_counter_text(text: str) -> str:
    """Multi-kernel runtime stats are cumulative. Keep the LAST of each key.

    Other validators deliberately reject duplicates for single-kernel fixtures;
    do not weaken those gates globally or sum repeated cumulative snapshots.
    """
    counters = {}
    for line in text.splitlines():
        match = re.match(r"^(gids_[a-z_]+\[\d+\]_[a-z0-9_]+)\s*=", line)
        if match: counters[match[1]] = line
    return "\n".join(counters.values())


def device_errors(case: Case, text: str, reads: int) -> list[str]:
    """Check the final cumulative physical ledger, not scalar/edge-visit counts."""
    errors = []
    def fields(line):
        return dict(re.findall(r"([a-z_]+)=(\S+)", line))
    arrays = re.findall(r"^GIDS SSD array: (.*)$", text, re.M)
    if not arrays: return ["missing_ssd_array_ledger"]
    array = fields(arrays[-1])
    if array.get("scheduler") != "per_device": errors.append("wrong_ssd_scheduler")
    # Only device rows in the LAST array snapshot belong to its final ledger.
    final_snapshot = text[text.rfind("GIDS SSD array: "):]
    devices = {}
    for identity, line in re.findall(r"^GIDS SSD device (\d+): (.*)$", final_snapshot, re.M):
        if int(identity) in devices: errors.append("duplicate_ssd_device")
        devices[int(identity)] = fields(line)
    if set(devices) != set(range(case.ssds)): errors.append("wrong_ssd_device_count")
    try:
        for key in ("accepted", "completed"):
            if native.integer(array.get(key), key) != reads: errors.append("ssd_array_read_conservation:" + key)
        for key in ("inflight", "invalid_queue", "nonmonotonic"):
            if native.integer(array.get(key), key): errors.append("ssd_array_invalid:" + key)
        total_reads = total_bytes = 0
        for identity, device in devices.items():
            count = native.integer(device.get("reads"), "device_reads")
            for key in ("accepted", "completed"):
                if native.integer(device.get(key), key) != count: errors.append(f"ssd_device_conservation:{identity}:{key}")
            for key in ("inflight", "writes", "write_bytes"):
                if native.integer(device.get(key), key): errors.append(f"ssd_device_invalid:{identity}:{key}")
            byte_count = native.integer(device.get("read_bytes"), "device_read_bytes")
            if byte_count != count * 4096: errors.append(f"ssd_device_transfer_size:{identity}")
            total_reads += count
            total_bytes += byte_count
        if total_reads != reads or total_bytes != reads * 4096: errors.append("ssd_device_array_byte_conservation")
    except (ValueError, TypeError) as exc:
        errors.append(str(exc))
    return errors


def validate(case: Case, summary: dict, text: str, *, require_memory_accounting: bool = False) -> tuple[list[str], dict]:
    errors, result = [], {}
    if summary.get("status") != "OK": errors.append("incomplete_status")
    try:
        echoes = re.findall(r"^GIDS_API_WORKLOAD_RESULT (\{.*\})$", text, re.M)
        if len(echoes) != 1: raise ValueError("missing_or_duplicate_workload_result")
        result = json.loads(echoes[0])
        for key, expected in {"workload": case.workload, "seed": case.seed,
                              "placement": "custom" if case.storage_arrays is not None else case.placement,
                              "elements": 0 if case.workload in {"bfs", "cc"} else case.elements,
                              "vertices": case.vertices if case.workload in {"bfs", "cc"} else 0,
                              "requested_degree": case.degree if case.workload in {"bfs", "cc"} else 0,
                              "model_scope": "deterministic_algorithm_proxy"}.items():
            if result.get(key) != expected: errors.append("workload_identity:" + key)
        if result.get("oracle_ok") is not True or result.get("converged") is not True:
            errors.append("cpu_oracle_or_convergence_failure")
        storage = selected_arrays(case)
        if sorted(result.get("storage_arrays", [])) != storage: errors.append("storage_mapping_mismatch")
        mutable = ["state_current", "state_next"] if case.workload in {"bfs", "cc"} else ["output"]
        expected_native = sorted((set(INPUTS[case.workload]) - set(storage)) | set(mutable))
        if sorted(result.get("native_arrays", [])) != expected_native: errors.append("native_mapping_mismatch")
        for name in ("checksum", "topology_hash"):
            if not re.fullmatch(r"[0-9a-f]{16}", str(result.get(name, ""))): errors.append("invalid:" + name)
        logical = result.get("logical_reads_by_array", {})
        if set(logical) != set(INPUTS[case.workload]): errors.append("logical_read_array_identity")
        for count in logical.values(): native.integer(count, "logical_reads")
        if sum(logical.values()) != native.integer(result.get("logical_input_reads"), "logical_input_reads"):
            errors.append("logical_input_read_conservation")
        if sum(logical.get(key, 0) for key in storage) != native.integer(result.get("logical_storage_reads"), "logical_storage_reads"):
            errors.append("logical_storage_read_conservation")
        iterations = native.integer(result.get("iterations"), "iterations")
        edges = native.integer(result.get("edges"), "edges")
        if case.workload in {"bfs", "cc"}:
            if not 1 <= iterations <= case.vertices: errors.append("invalid_graph_iterations")
            if not 0 < edges <= 2 * case.vertices * case.degree or edges % 2:
                errors.append("invalid_graph_edge_count")
            expected_logical = {"row_offsets": iterations * case.vertices * 2,
                                "col_indices": iterations * edges}
        else:
            if iterations != 1 or edges != 0: errors.append("invalid_linear_work")
            expected_logical = {name: case.elements for name in INPUTS[case.workload]}
        if logical != expected_logical: errors.append("logical_algorithm_work_mismatch")
        capacity_options(case)
        errors += memory_accounting.errors(case, result, INPUTS[case.workload], storage,
                                           required=require_memory_accounting)
        final = final_counter_text(text)
        modes = re.findall(r"^gids_storage_api\[\d+\]_mode\s*=\s*(\S+)", final, re.M)
        if not modes or any(mode != "explicit" for mode in modes): errors.append("missing_explicit_routing")
        for field in ("exit_code", "timed_out", "max_cycle_hit", "summary_recovered_from_logs",
                      "gids_completion_drain_limit_hit", *native.ZERO_FIELDS):
            if native.integer(summary.get(field), field): errors.append("incomplete:" + field)
        for field in ("final_sim_stats_present", "backend_runtime_stats_present", "gids_runtime_stats_present"):
            if native.integer(summary.get(field), field) != 1: errors.append("missing:" + field)
        parents = native.integer(summary.get("gids_total_transactions_completed"), "parents")
        reads = native.integer(summary.get("gids_total_storage_read_completions"), "reads")
        accesses = native.integer(summary.get("gids_total_accesses"), "accesses")
        hits = native.integer(summary.get("gids_total_hits"), "hits")
        misses = native.integer(summary.get("gids_total_misses"), "misses")
        busy = native.integer(summary.get("gids_total_busy_waits"), "busy_waits")
        probes = native.integer(summary.get("gids_total_cache_probes"), "cache_probes")
        if accesses != parents or probes != accesses:
            errors.append("cache_probe_parent_conservation")
        if hits + misses + busy != accesses:
            errors.append("cache_outcome_conservation")
        if misses != reads:
            errors.append("primary_miss_ssd_read_conservation")
        errors += device_errors(case, text, reads)
        if bool(parents) != bool(storage): errors.append("storage_native_separation_failure")
        for field in native.PARENT_FIELDS:
            if native.integer(summary.get(field), field) != parents: errors.append("parent_conservation:" + field)
        for start, end in (("gids_total_storage_read_requests", "gids_total_storage_read_completions"),
                           ("gids_total_cache_slot_ref_acquires", "gids_total_cache_slot_ref_releases"),
                           ("gids_total_cache_slot_replay_requests", "gids_total_cache_slot_replay_completions"),
                           ("gids_total_dram_cache_requests", "gids_total_dram_cache_native_completions"),
                           ("gids_total_control_memory_requests", "gids_total_control_native_completions")):
            if native.integer(summary.get(start), start) != native.integer(summary.get(end), end):
                errors.append("not_conserved:" + start)
        for field in ("gids_total_storage_writeback_requests", "gids_total_storage_writeback_completions"):
            if native.integer(summary.get(field), field): errors.append("unexpected_storage_write")
        if case.cache_mode == "cache_only" or not storage:
            if reads: errors.append("unexpected_ssd_io")
        elif not reads: errors.append("cold_storage_not_exercised")
        if parents:
            errors += native.feature_profile_errors(summary, final, "native_l2_v2", parents,
                        "cache_api_only" if case.cache_mode == "cache_only" else "full_cold_storage",
                        expected_primary_reads=reads)
        if not native.integer(summary.get("l2_accesses"), "l2_accesses"): errors.append("missing_native_memory_traffic")
        if not native.integer(summary.get("tot_sim_cycles"), "tot_sim_cycles"): errors.append("missing_cycles")
    except (KeyError, ValueError, TypeError, AttributeError) as exc:
        errors.append("invalid_result:" + str(exc))
    return sorted(set(errors)), result


def cross_placement_errors(runs: list[dict]) -> list[str]:
    identities, errors = {}, []
    for run in runs:
        if run.get("status") != "PASS": continue
        case, value = run["case"], run["workload_result"]
        key = tuple(case[name] for name in ("workload", "elements", "vertices", "degree", "seed"))
        signature = tuple(value.get(name) for name in ("checksum", "topology_hash", "edges", "iterations", "logical_input_reads"))
        if key in identities and identities[key] != signature:
            errors.append("cross_placement_algorithm_mismatch:" + run["key"])
        identities[key] = signature
    return errors


def result_metrics(case: Case, summary: dict) -> dict:
    profiles = json.loads(BASE_MANIFEST.read_text())["gpu_profiles"]
    profile = profiles["h100_pcie5" if case.profile == "h100_smoke" else case.profile]
    clock = profile["core_clock_mhz"]
    accesses = native.integer(summary.get("gids_total_accesses"), "accesses")
    hits = native.integer(summary.get("gids_total_hits"), "hits")
    busy = native.integer(summary.get("gids_total_busy_waits"), "busy_waits")
    return dict(core_clock_mhz=clock,
                simulated_gpu_us=native.integer(summary.get("tot_sim_cycles"), "cycles") / clock,
                native_dma_fill_chunk_bytes=case.hbm_chunk, native_replay_sector_bytes=32,
                resident_hit_fraction=hits / accesses if accesses else None,
                busy_coalesced_fraction=busy / accesses if accesses else None,
                control_path="direct_dram_sidecar", data_replay_path="native_l2_icnt")


def cancelled_execution(runner_exit: int | None, summary: dict | None,
                        signal_observed: bool) -> bool:
    """Only attributed signal termination is cancellation, not arbitrary FAIL.

    The durable launcher owns process-group termination. A SIGTERM arriving
    after a genuine oracle/timeout failure must never reclassify that failure.
    """
    if not signal_observed:
        return False
    terminated = {-int(signal.SIGTERM), -int(signal.SIGINT),
                  128 + int(signal.SIGTERM), 128 + int(signal.SIGINT)}
    if summary is not None:
        try:
            if any(str(summary.get(key)) == "1" for key in ("timed_out", "max_cycle_hit", "gids_completion_drain_limit_hit")):
                return False
            child_exit = int(summary.get("exit_code", ""))
            if child_exit not in terminated and child_exit != 0:
                return False
            if summary.get("status") == "OK" or str(summary.get("final_sim_stats_present")) == "1":
                return False
            if child_exit in terminated and str(summary.get("timed_out")) == "0":
                return True
        except (ValueError, TypeError):
            return False
    return runner_exit in terminated


def outcome_counts(runs: list[dict], total: int, active: int = 0) -> dict:
    return dict(finished=len(runs), completed=len(runs),  # compatibility: terminal rows, not PASS count
                passed=sum(row["status"] == "PASS" for row in runs),
                failed=sum(row["status"] == "FAIL" for row in runs),
                cancelled=sum(row["status"] == "CANCELLED" for row in runs),
                queued=total - len(runs) - active)


def campaign_status(runs: list[dict], total: int, errors: list[str], cancelled: bool) -> str:
    if errors or any(row["status"] not in ("PASS", "CANCELLED") for row in runs):
        return "FAIL"
    if len(runs) == total and all(row["status"] == "PASS" for row in runs):
        return "PASS"
    return "CANCELLED" if cancelled else "FAIL"


def prepare(out: Path, suite: str, jobs: int, timeout: int) -> dict:
    if out.exists(): raise ValueError("output exists; preserve evidence and choose a new directory")
    cases = build_plan(suite)
    inputs = capture_inputs()
    out.mkdir(parents=True)
    rows = []
    for case in cases:
        destination = out / "rows" / case.key
        destination.mkdir(parents=True)
        manifest = destination / "workload.tsv"
        manifest.write_text("name\tsuite\tclass\tworkdir\tcommand\tnote\n" +
                            "bam_api\tbam-api\tGraph\t.\t" + shlex.join(workload_command(case)) +
                            "\tSynthetic read-side proxy; full CPU oracle; no hardware MSE\n")
        rows.append({"key": case.key, "case": asdict(case), "destination": str(destination),
                     "command": command_for(case, destination, timeout), "manifest": evidence.file_record(manifest)})
    prepared = {"schema_version": 2, "validation_schema_version": 2, "suite": suite, "created_utc": utc(), "jobs": jobs,
                "wall_timeout_seconds": timeout, "evidence_class": EVIDENCE, "hardware_mse": None,
                "paper_dataset_reproduction": False, "inputs": inputs, "rows": rows}
    prepared["digest"] = evidence.canonical_digest(prepared)
    write_json(out / "prepared.json", prepared)
    write_json(out / "report.json", {"status": "PREPARED", "total": len(rows), "runs": [],
                                     "evidence_class": EVIDENCE, "hardware_mse": None})
    return prepared


def run(out: Path) -> int:
    prepared = json.loads((out / "prepared.json").read_text())
    payload = {key: value for key, value in prepared.items() if key != "digest"}
    if evidence.canonical_digest(payload) != prepared["digest"]: raise ValueError("prepared digest mismatch")
    # Atomic permanent ownership: only one coordinator may ever dispatch into
    # these result directories. A stale claim requires a fresh evidence root.
    try:
        (out / "run.claim").mkdir()
    except FileExistsError:
        raise ValueError("already claimed; no silent retry/resume") from None
    if capture_inputs() != prepared["inputs"]: raise ValueError("inputs changed since preparation")
    for row in prepared["rows"]:
        if evidence.file_record(Path(row["manifest"]["path"])) != row["manifest"]:
            raise ValueError("workload manifest changed")
    write_json(out / "started.json", {"started_utc": utc(), "pid": os.getpid(), "digest": prepared["digest"]})
    report = {"status": "RUNNING", "validation_schema_version": 2, "evidence_class": EVIDENCE, "hardware_mse": None,
              "paper_dataset_reproduction": False, "total": len(prepared["rows"]), "jobs": prepared["jobs"],
              "prepared_digest": prepared["digest"], "started_utc": utc(), "runs": [], "errors": []}
    stopped = threading.Event()
    cancellation_signals = []
    def stop(signum, frame):
        cancellation_signals.append(signum)
        stopped.set()
    for sig in (signal.SIGTERM, signal.SIGINT): signal.signal(sig, stop)
    environment = {key: value for key, value in os.environ.items() if not key.startswith("GIDS_")}

    def execute(row: dict) -> dict:
        destination, case = Path(row["destination"]), Case(**row["case"])
        start = time.monotonic()
        result = {"key": row["key"], "case": row["case"], "errors": []}
        summary = None
        signal_at_termination = False
        try:
            with (destination / "runner.log").open("w") as log:
                process = subprocess.run(row["command"], cwd=GIDS, env=environment,
                                         stdout=log, stderr=subprocess.STDOUT, check=False)
            result["runner_exit"] = process.returncode
            signal_at_termination = bool(cancellation_signals)
            summary = native.read_row(destination / "raw/summary.csv")
            text = Path(summary["stdout"]).read_text(errors="replace")
            errors, workload_result = validate(case, summary, text, require_memory_accounting=True)
            result.update(errors=errors, workload_result=workload_result,
                          cycles=summary.get("tot_sim_cycles"), parents=summary.get("gids_total_transactions_completed"),
                          storage_reads=summary.get("gids_total_storage_read_completions"),
                          cache_hits=summary.get("gids_total_hits"), cache_misses=summary.get("gids_total_misses"),
                          cache_busy_coalesced=summary.get("gids_total_busy_waits"),
                          **result_metrics(case, summary),
                          summary=evidence.file_record(destination / "raw/summary.csv"),
                          stdout=evidence.file_record(Path(summary["stdout"])))
            if process.returncode: result["errors"].append("runner_nonzero_exit")
        except (OSError, ValueError, KeyError) as exc:
            result["errors"].append("missing_or_invalid_result:" + str(exc))
        result.update(status="FAIL" if result["errors"] else "PASS", host_seconds=time.monotonic() - start)
        if result["status"] == "FAIL" and cancelled_execution(result.get("runner_exit"), summary, signal_at_termination):
            result.update(status="CANCELLED", cancellation_reason="supervisor_signal_termination")
        write_json(destination / "result.json", result)
        return result

    rows, pending, previous, last_sample = iter(prepared["rows"]), {}, None, 0.0
    exhausted = False
    with ThreadPoolExecutor(max_workers=prepared["jobs"]) as pool:
        while pending or not exhausted:
            while not exhausted and len(pending) < prepared["jobs"]:
                if stopped.is_set():
                    exhausted = True
                    break
                row = next(rows, None)
                if row is None:
                    exhausted = True
                    break
                try:
                    changed = (capture_inputs() != prepared["inputs"] or
                               evidence.file_record(Path(row["manifest"]["path"])) != row["manifest"])
                except (OSError, ValueError) as exc:
                    changed = True
                    report["errors"].append("input_missing_before_dispatch:" + str(exc))
                if changed:
                    report["errors"].append("source_binary_or_manifest_changed_before_dispatch")
                    exhausted = True
                    stopped.set()
                    break
                pending[pool.submit(execute, row)] = row["key"]
            done, _ = wait(pending, timeout=1, return_when=FIRST_COMPLETED) if pending else (set(), set())
            for future in done:
                pending.pop(future)
                result = future.result()
                report["runs"].append(result)
                print(f"{result['status']}: {result['key']}: {result['errors']}", flush=True)
            if done or time.monotonic() - last_sample >= 30:
                try:
                    previous = telemetry.snapshot([out], previous, simulator_executables=[PROXY])
                except (OSError, ValueError) as exc:
                    previous = {"evidence_class": "diagnostic_partial", "errors": [str(exc)], "processes": []}
                write_json(out / "host_telemetry.json", previous)
                with (out / "host_telemetry.jsonl").open("a") as stream:
                    stream.write(json.dumps(previous, allow_nan=False) + "\n")
                report.update(updated_utc=utc(), active=list(pending.values()),
                              **outcome_counts(report["runs"], report["total"], len(pending)))
                write_json(out / "report.json", report)
                last_sample = time.monotonic()
    try:
        if capture_inputs() != prepared["inputs"]: report["errors"].append("source_or_binary_changed_during_run")
    except (OSError, ValueError) as exc:
        report["errors"].append("input_missing_after_run:" + str(exc))
    for row in prepared["rows"]:
        try:
            if evidence.file_record(Path(row["manifest"]["path"])) != row["manifest"]:
                report["errors"].append("workload_manifest_changed:" + row["key"])
        except OSError:
            report["errors"].append("workload_manifest_missing:" + row["key"])
    report["errors"] += cross_placement_errors(report["runs"])
    report["cancellation_signals"] = cancellation_signals
    report["status"] = campaign_status(report["runs"], report["total"], report["errors"], bool(cancellation_signals))
    report.update(finished_utc=utc(), active=[], **outcome_counts(report["runs"], report["total"]))
    write_json(out / "report.json", report)
    print(f"{report['status']}: {out / 'report.json'}", flush=True)
    return 0 if report["status"] == "PASS" else 1


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("smoke", "prepare", "run"))
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--suite", choices=("smoke", "graph", "capacity"), default="graph")
    parser.add_argument("--jobs", type=int, choices=range(1, 17), default=8)
    parser.add_argument("--timeout", type=int, default=0, help="Row wall timeout; zero is unlimited")
    args = parser.parse_args()
    if args.timeout < 0: parser.error("timeout must be nonnegative")
    out = args.out_dir.resolve()
    try:
        if args.action in ("smoke", "prepare"):
            prepared = prepare(out, "smoke" if args.action == "smoke" else args.suite,
                               args.jobs, args.timeout if args.action == "prepare" else (args.timeout or 180))
            print(f"PREPARED {len(prepared['rows'])} rows: {out}", flush=True)
        if args.action in ("smoke", "run"): return run(out)
    except (OSError, ValueError, KeyError) as exc:
        parser.error(str(exc))
    return 0


if __name__ == "__main__":
    sys.exit(main())
