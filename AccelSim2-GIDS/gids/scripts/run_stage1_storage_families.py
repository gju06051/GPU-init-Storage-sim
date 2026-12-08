#!/usr/bin/env python3
"""Compare explicit Optane and NAND NVMe profiles without changing frozen Stage-1.

These are configured device-envelope experiments, not new measured-hardware
fits. Inherited GIDS_* variables are removed; only the generated, recorded
command controls the run. The default 4 KiB request is shared by both families.
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import re
import shlex
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any

import run_fixed_backend_matrix as fixed
import run_stage1_ssd_scaling_matrix as scaling
import storage_device_profiles as devices


SCRIPT = Path(__file__).resolve()
GPU_PROFILES = {"bam_a100_pcie4", "h100_pcie5"}
MODES = ("direct_raw", "cache_api_only", "full_cold_storage")
PROFILE_PREFIX = "GIDS SSD profile: "
BACKEND_PREFIX = "GIDS backend enabled: "


def selection(value: str, allowed: set[str], label: str) -> list[str]:
    selected = value.split(",")
    if not selected or any(not item or item.strip() != item for item in selected):
        raise ValueError(f"{label}: use a nonempty comma-separated selection")
    if len(set(selected)) != len(selected) or set(selected) - allowed:
        raise ValueError(f"{label}: unsupported or duplicate selection; choose {sorted(allowed)}")
    return selected


def sanitized_environment(source: dict[str, str]) -> dict[str, str]:
    """Never inherit an SSD cap, tail knob, alternate binary, or workload knob."""
    return {name: value for name, value in source.items() if not name.startswith("GIDS_")}


def set_environment(command: list[str], values: dict[str, str]) -> None:
    """Replace same-key --extra-env entries, preserving a single assignment."""
    assignments: dict[str, str] = {}
    retained: list[str] = []
    index = 0
    while index < len(command):
        if command[index] == "--extra-env":
            if index + 1 >= len(command) or "=" not in command[index + 1]:
                raise ValueError("malformed --extra-env")
            name, value = command[index + 1].split("=", 1)
            if name in assignments:
                raise ValueError("duplicate --extra-env:" + name)
            assignments[name] = value
            index += 2
        else:
            retained.append(command[index])
            index += 1
    for name, value in values.items():
        if not re.fullmatch(r"GIDS_[A-Z0-9_]+", name) or not isinstance(value, str):
            raise ValueError("invalid resolved environment:" + name)
        assignments[name] = value
    for name in sorted(assignments):
        retained.extend(("--extra-env", name + "=" + assignments[name]))
    command[:] = retained


def generated_config(directory: Path, manifest: dict[str, Any], profile: str,
                     maximum: int, drain: int) -> Path:
    directory.mkdir(parents=True, exist_ok=False)
    source = scaling.resolve_relative(scaling.DEFAULT_MANIFEST,
                                      manifest["gpu_profiles"][profile]["gpgpusim_config"])
    fixed.write_config(directory, source, maximum, "on", drain, "", (), (), "off")
    path = directory / "gpgpusim.config"
    actual = Decimal(fixed.extract_clock_domains(path)[0])
    expected = Decimal(str(manifest["gpu_profiles"][profile]["core_clock_mhz"]))
    if not actual.is_finite() or actual <= 0 or actual != expected:
        raise ValueError(f"effective config clock mismatch for {profile}: {actual} != {expected}")
    return path


def build_plan(manifest: dict[str, Any], products: list[str], profiles: list[str],
               counts: list[int], modes: list[str], request_bytes: int,
               clocks: dict[str, int]) -> list[tuple[scaling.PlanRow, dict[str, Any]]]:
    """Derive an in-memory manifest; never alter the 108-row manifest or lock."""
    if request_bytes not in {512, 4096}:
        raise ValueError("request_bytes must be 512 or 4096")
    if not counts or len(set(counts)) != len(counts) or any(type(n) is not int or n < 1 or n > 128 for n in counts):
        raise ValueError("SSD counts must be distinct integers in 1..128 for fixed QP128")
    if (not products or set(products) - set(devices.PROFILE_PATHS)
            or not profiles or set(profiles) - GPU_PROFILES or not modes or set(modes) - set(MODES)):
        raise ValueError("unsupported or empty plan selection")
    loaded = {name: devices.load_profile(devices.PROFILE_PATHS[name]) for name in products}
    derived = copy.deepcopy(manifest)
    derived["ssd_products"] = {}
    result = []
    for gpu in profiles:
        if clocks.get(gpu) != manifest["gpu_profiles"][gpu]["core_clock_mhz"]:
            raise ValueError("effective clock missing or mismatched:" + gpu)
        for name in products:
            for count in counts:
                resolved = devices.resolve_profile(loaded[name], request_bytes=request_bytes,
                    core_clock_mhz=clocks[gpu], ssd_count=count, controller_queue_depth=1024,
                    operation="read")
                derived["ssd_products"][name] = {
                    "request_bytes": request_bytes, "latency_ns": resolved["latency_ns"],
                    "read_bandwidth_gbps_per_ssd": float(resolved["environment"].get(
                        "GIDS_STORAGE_READ_BANDWIDTH_GBPS_PER_SSD", "0")),
                    "read_bandwidth_cap_provenance": "unbounded_no_independent_bandwidth_anchor",
                }
                point = {"ssd_count": count, "target_miops": resolved["target_miops"],
                         "provenance": resolved["evidence_class"]}
                for mode in modes:
                    row = scaling.baseline_row(derived, gpu, name, point, mode,
                                               "storage_family", f"read_{request_bytes}b")
                    frozen = {"logical_requests": 262144, "total_queue_pairs": 128,
                              "queue_depth_per_qp": 1024, "sq_depth": 1024, "cq_depth": 1024,
                              "cid_count": 1024, "control_queue_depth": 1024,
                              "hbm_request_bytes": 64, "control_native_request_bytes": 32,
                              "controllers_per_ssd": 1, "controller_queue_depth": 1024,
                              "storage_backend_model": "target_ssd_envelope",
                              "ssd_device_model": "per_device"}
                    if any(getattr(row, key) != value for key, value in frozen.items()):
                        raise ValueError("fixed GPU/API/controller shape changed")
                    if row.latency_cycles != resolved["latency_cycles"]:
                        raise ValueError("physical latency conversion mismatch")
                    result.append((row, copy.deepcopy(resolved)))
    return result


def command_for(row: scaling.PlanRow, resolved: dict[str, Any], manifest: dict[str, Any],
                output: Path, divisor: int, timeout: int) -> tuple[list[str], dict[str, int]]:
    budget = scaling.execution_budget(row, divisor, timeout=timeout)
    command = scaling.runner_command(row, manifest, scaling.DEFAULT_MANIFEST, output,
                                     divisor, budget["max_cycle"], budget["drain_extra_cycle"], timeout)
    # target_miops in PlanRow is a descriptive N*device-rate budget input, not
    # a second array throttle. The explicit per-device direction cap owns I/O.
    command[command.index("--gids-target-miops") + 1] = "0"
    set_environment(command, resolved["environment"])
    command.extend(("--gids-progress", "on", "--gids-progress-interval-ms", "10000"))
    return command, budget


def marker_records(text: str, prefix: str) -> list[dict[str, str]]:
    records = []
    for line in text.splitlines():
        if not line.startswith(prefix):
            continue
        fields: dict[str, str] = {}
        for token in line[len(prefix):].split():
            if "=" not in token:
                raise ValueError("malformed runtime marker:" + prefix)
            name, value = token.split("=", 1)
            if not name or not value or name in fields:
                raise ValueError("duplicate/empty runtime marker field:" + name)
            fields[name] = value
        records.append(fields)
    return records


def decimal_equal(actual: Any, expected: Any) -> bool:
    try:
        value, target = Decimal(str(actual)), Decimal(str(expected))
        return value.is_finite() and target.is_finite() and value == target
    except (ValueError, InvalidOperation):
        return False


def runtime_errors(row: scaling.PlanRow, resolved: dict[str, Any], summary: dict[str, str],
                   text: str, expected_requests: int, planned_config: Path) -> list[str]:
    errors = []
    semantic = scaling.semantic_check(row, summary, expected_requests)
    if semantic != "ok":
        errors.append("semantic:" + semantic)
    if "GPGPU-Sim: *** exit detected ***" not in text:
        errors.append("missing_normal_exit_marker")
    try:
        actual = Path(summary["gpgpusim_config_run"])
        if actual.read_bytes() != planned_config.read_bytes():
            errors.append("runtime_config_differs_from_planned_config")
        if not decimal_equal(fixed.extract_clock_domains(actual)[0], row.core_clock_mhz):
            errors.append("runtime_core_clock_mismatch")
    except (OSError, KeyError) as exc:
        errors.append("runtime_config_error:" + str(exc))
    for key, value in {"gids_config_sq_depth": 1024, "gids_config_cq_depth": 1024,
                       "gids_config_cid_count": 1024, "queue_limit": 1024,
                       "gids_config_storage_queue_depth": 0,
                       "latency": row.latency_cycles}.items():
        if not decimal_equal(summary.get(key), value):
            errors.append("runtime_summary_shape:" + key)
    try:
        profile_markers = marker_records(text, PROFILE_PREFIX)
        ids = [scaling.strict_nonnegative_integer(item.get("device"), "device") for item in profile_markers]
        if sorted(ids) != list(range(row.ssd_count)):
            errors.append("profile_marker_device_ids_missing_or_duplicate")
        rate = Decimal(str(resolved["read_miops_per_ssd"])) * 1000000
        bandwidth = Decimal(resolved["environment"].get("GIDS_STORAGE_READ_BANDWIDTH_GBPS_PER_SSD", "0")) * 1000000000
        expected_profile = {
            "id": resolved["profile_id"], "media": resolved["media_family"],
            "request_bytes": row.request_bytes, "read_only": 1,
            "latency_semantics": resolved["latency_semantics"],
            "core_clock_hz": row.core_clock_mhz * 1000000,
            "controllers": 1, "controller_qdepth": 1024,
            "shared_iops": 0, "read_iops": rate, "write_iops": 0,
            "shared_bandwidth_bytes_per_second": 0,
            "read_bandwidth_bytes_per_second": bandwidth,
            "write_bandwidth_bytes_per_second": 0,
            "read_latency": row.latency_cycles, "write_latency": 0,
        }
        for marker in profile_markers:
            for key, expected in expected_profile.items():
                matches = (marker.get(key) == expected if isinstance(expected, str)
                           else decimal_equal(marker.get(key), expected))
                if not matches:
                    errors.append("runtime_profile_mismatch:" + key)
        backend_markers = marker_records(text, BACKEND_PREFIX)
        if not backend_markers:
            errors.append("missing_backend_configuration_markers")
        expected_backend = {
            "queues": 128, "qdepth": 0, "active_ssds": row.ssd_count,
            "sq_depth": 1024, "cq_depth": 1024, "cid_count": 1024,
            "page": row.request_bytes, "block": 512, "target_unit": row.request_bytes,
            "target_miops": 0, "target_partitions": 1,
            "storage_latency": row.latency_cycles, "storage_model": "target_ssd_envelope",
            "sched_instances": 8, "service_units": 4, "workers_per_su": 1,
            "worker_q": 4096, "control_path": "native", "control_qdepth": 1024,
            "control_native_req": 32, "dram_cache_path": "native", "dram_cache_native_req": 64,
            "pcie_bpc": row.pcie_bytes_per_core_cycle, "pcie_base": 0,
            "direct_io": int(row.mode == "direct_raw"),
            "cache_prepopulate_windows": int(row.mode == "cache_api_only"),
            "direct_io_request_bytes": row.request_bytes,
            "direct_io_queue_policy": "bam_qp_interleaved", "poll_async_explicit_stages": 1,
        }
        for marker in backend_markers:
            for key, expected in expected_backend.items():
                matches = (marker.get(key) == expected if isinstance(expected, str)
                           else decimal_equal(marker.get(key), expected))
                if not matches:
                    errors.append("runtime_backend_shape:" + key)
    except (ValueError, InvalidOperation) as exc:
        errors.append("invalid_runtime_marker:" + str(exc))
    try:
        for field in ("gids_progress_errors", "gids_progress_truncated_last_line"):
            if scaling.strict_nonnegative_integer(summary.get(field), field):
                errors.append("progress_error:" + field)
        if scaling.strict_nonnegative_integer(summary.get("gids_progress_records"), "progress_records") == 0:
            errors.append("missing_progress_records")
    except ValueError as exc:
        errors.append(str(exc))
    return sorted(set(errors))


def capture_inputs(manifest: dict[str, Any], environment: dict[str, str],
                   config_paths: list[Path], product_names: list[str]) -> dict[str, Any]:
    # Explicit canonical paths: inherited GIDS_* path overrides were sanitized.
    gpgpu = scaling.ACCELSIM_ROOT / "gpu-simulator/gpgpu-sim"
    benchmark = scaling.ACCELSIM_ROOT / "gpu_benchmark/benchmarks/prepare"
    sources = {SCRIPT, Path(devices.__file__).resolve(), Path(fixed.__file__).resolve(),
               Path(scaling.__file__).resolve(), gpgpu / "setup"}
    for directory in (gpgpu / "src", gpgpu / "libcuda", gpgpu / "libopencl", benchmark / "src"):
        sources.update(path for path in directory.rglob("*") if path.is_file()
                       and path.suffix in {".c", ".cc", ".cpp", ".h", ".hpp", ".cu", ".cuh"})
    source_files = [scaling.file_record(path) for path in sorted(sources)]
    configs = {scaling.DEFAULT_MANIFEST, scaling.DEFAULT_MANIFEST.with_suffix(".lock.json"),
               scaling.SCADA_MANIFEST, *config_paths,
               *(devices.PROFILE_PATHS[name] for name in product_names)}
    configs.update(scaling.resolve_relative(scaling.DEFAULT_MANIFEST, profile["gpgpusim_config"])
                   for profile in manifest["gpu_profiles"].values())
    for name in product_names:
        profile = devices.load_profile(devices.PROFILE_PATHS[name])
        for source in profile["sources"].values():
            if source.get("local_path"):
                configs.add(devices.REPO_ROOT / source["local_path"])
    for profile in manifest["gpu_profiles"].values():
        path = scaling.resolve_relative(scaling.DEFAULT_MANIFEST, profile["gpgpusim_config"])
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip().startswith("-inter_config_file "):
                network = Path(line.strip().split(None, 1)[1])
                configs.add(network if network.is_absolute() else path.parent / network)
    binaries = [scaling.ACCELSIM_ROOT / "gpu-simulator/build/release/gpgpu-sim/libcudart.so",
                benchmark / "bin/gids_scada_random_read_proxy"]
    return {"source_files": source_files, "source_digest": scaling.canonical_digest(source_files),
            "config_files": [scaling.file_record(path) for path in sorted(configs)],
            "binary_files": [scaling.file_record(path) for path in binaries],
            "effective_environment": {name: value for name, value in sorted(environment.items())
                if name.startswith(("GIDS_", "GPGPUSIM_", "ACCELSIM_", "CUDA_"))
                or name in {"LD_LIBRARY_PATH", "LD_PRELOAD"}}}


def input_errors(inputs: dict[str, Any]) -> list[str]:
    errors = []
    if inputs.get("source_digest") != scaling.canonical_digest(inputs.get("source_files")):
        errors.append("source_digest_mismatch")
    for category in ("source_files", "binary_files", "config_files"):
        if not isinstance(inputs.get(category), list) or not inputs[category]:
            errors.append("missing_input_category:" + category)
            continue
        for record in inputs.get(category, []):
            try:
                if scaling.file_record(Path(record["path"])) != record:
                    errors.append("changed_input:" + record["path"])
            except (OSError, KeyError) as exc:
                errors.append("unreadable_input:" + str(exc))
    return errors


def run_one(job: dict[str, Any], inputs: dict[str, Any], environment: dict[str, str]) -> dict[str, Any]:
    row, output = job["row"], job["output"]
    result = {"row_id": row.row_id, "plan": asdict(row), "resolved_profile": job["resolved"],
              "command": job["command"], "evidence_class": job["evidence_class"],
              "inputs_digest": scaling.canonical_digest(inputs), "state": "running"}
    scaling.write_json(output / "run.json", result)
    errors = input_errors(inputs)
    if errors:
        result.update(state="not_started_input_changed", status="FAIL", errors=errors)
        scaling.write_json(output / "run.json", result)
        return result
    started = time.monotonic()
    try:
        with (output / "runner.stdout.log").open("w") as stdout, (output / "runner.stderr.log").open("w") as stderr:
            process = subprocess.run(job["command"], cwd=scaling.INTEGRATION_ROOT,
                                     env=sanitized_environment(environment), stdout=stdout, stderr=stderr, check=False)
        runner_exit = process.returncode
    except OSError as exc:
        runner_exit = -1
        errors.append("launch_failed:" + str(exc))
    result["host_elapsed_seconds"] = time.monotonic() - started
    result["runner_exit"] = runner_exit
    if runner_exit != 0:
        errors.append("runner_exit:" + str(runner_exit))
    summary_path = output / "raw/summary.csv"
    summary = scaling.read_first_csv_row(summary_path)
    summary.update(scaling.extract_per_device_ssd_stats(summary))
    try:
        stdout_text = Path(summary["stdout"]).read_text(encoding="utf-8", errors="replace")
        errors.extend(runtime_errors(row, job["resolved"], summary, stdout_text,
                                     job["expected_requests"], job["planned_config"]))
    except (OSError, KeyError, ValueError) as exc:
        errors.append("runtime_validation_error:" + str(exc))
    artifacts = {}
    paths = {"summary": summary_path, "runner_stdout": output / "runner.stdout.log",
             "runner_stderr": output / "runner.stderr.log", "plan": output / "plan.json",
             "resolved_profile": output / "resolved_profile.json", "planned_config": job["planned_config"]}
    for field in ("stdout", "stderr", "gpgpusim_config_run", "gids_progress_path"):
        if summary.get(field):
            paths[field] = Path(summary[field])
        else:
            errors.append("missing_artifact:" + field)
    for name, path in paths.items():
        if path.is_file():
            artifacts[name] = scaling.file_record(path)
        else:
            errors.append("missing_artifact:" + name)
    errors.extend(input_errors(inputs))
    result.update(state="complete" if not errors else "incomplete", status="PASS" if not errors else "FAIL",
                  errors=sorted(set(errors)), summary=summary, artifacts=artifacts)
    scaling.write_json(output / "run.json", result)
    return result


def artifact_errors(runs: list[dict[str, Any]]) -> list[str]:
    errors = []
    for run in runs:
        for record in run.get("artifacts", {}).values():
            try:
                if scaling.file_record(Path(record["path"])) != record:
                    errors.append("changed_artifact:" + record["path"])
            except (KeyError, OSError) as exc:
                errors.append("unreadable_artifact:" + str(exc))
    return errors


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--devices", default=",".join(devices.PROFILE_PATHS))
    parser.add_argument("--profiles", default="bam_a100_pcie4,h100_pcie5")
    parser.add_argument("--counts", default="1,2")
    parser.add_argument("--modes", default=",".join(MODES))
    parser.add_argument("--request-bytes", type=int, choices=(512, 4096), default=4096)
    parser.add_argument("--request-scale-divisor", type=int, default=1,
                        help="1 preserves 262144 requests; larger values are mechanism smoke only")
    parser.add_argument("--timeout", type=int, default=0,
                        help="per-simulator wall seconds; 0 unbounded, a timeout can never pass")
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--out-dir", type=Path, required=True, help="must not already exist")
    args = parser.parse_args()
    try:
        products = selection(args.devices, set(devices.PROFILE_PATHS), "devices")
        profiles = selection(args.profiles, GPU_PROFILES, "profiles")
        modes = selection(args.modes, set(MODES), "modes")
        counts = [int(value) for value in args.counts.split(",")]
        if (not counts or len(set(counts)) != len(counts) or any(n < 1 or n > 128 for n in counts)
                or args.request_scale_divisor < 1 or args.timeout < 0 or args.jobs < 1):
            raise ValueError("counts must be distinct 1..128; divisor/jobs positive; timeout nonnegative")
        output = args.out_dir.resolve()
        if output.exists():
            raise ValueError("output directory already exists; retain evidence and choose a new path")
        inherited = dict(os.environ)
        environment = sanitized_environment(inherited)
        removed = sorted(set(inherited) - set(environment))
        # In this runner process only; child simulation uses the same sanitized environment.
        for name in removed:
            os.environ.pop(name, None)
        manifest = scaling.load_manifest(scaling.DEFAULT_MANIFEST)
        failures = scaling.validate_manifest(manifest, scaling.DEFAULT_MANIFEST)
        if failures:
            raise ValueError("invalid frozen template: " + "; ".join(failures))
        output.mkdir(parents=True, exist_ok=False)
        clocks, config_paths = {}, []
        for gpu in profiles:
            path = generated_config(output / "clock_configs" / gpu, manifest, gpu, 0, 0)
            clocks[gpu] = int(Decimal(fixed.extract_clock_domains(path)[0]))
            config_paths.append(path)
        rows = build_plan(manifest, products, profiles, counts, modes, args.request_bytes, clocks)
        evidence_class = ("FULL_CONFIGURED_ENVELOPE_VALIDATION" if args.request_scale_divisor == 1
                          else "PRODUCT_PROFILE_MECHANISM_SMOKE")
        jobs = []
        for row, resolved in rows:
            row_output = output / row.row_id
            row_output.mkdir()
            command, budget = command_for(row, resolved, manifest, row_output / "raw",
                                          args.request_scale_divisor, args.timeout)
            planned = generated_config(row_output / "planned_config", manifest, row.profile,
                                       budget["max_cycle"], budget["drain_extra_cycle"])
            record = {**scaling.plan_record(row, command, args.request_scale_divisor),
                      **budget, "evidence_class": evidence_class}
            scaling.write_json(row_output / "plan.json", record)
            scaling.write_json(row_output / "resolved_profile.json", resolved)
            config_paths.extend((planned, row_output / "plan.json", row_output / "resolved_profile.json"))
            jobs.append({"row": row, "resolved": resolved, "output": row_output, "command": command,
                         "planned_config": planned, "expected_requests": record["simulated_logical_requests"],
                         "evidence_class": evidence_class})
        inputs = capture_inputs(manifest, environment, config_paths, products)
        scaling.write_json(output / "inputs.json", inputs)
    except (ValueError, OSError, InvalidOperation) as exc:
        print("ERROR: " + str(exc), file=sys.stderr)
        return 2
    report = {"schema_version": 1, "campaign": "storage_device_families", "state": "planned",
              "status": "DRY_RUN" if args.dry_run else "RUNNING", "evidence_class": evidence_class,
              "measured_hardware_fit": False, "extends_frozen_108_acceptance": False,
              "requested_rows": len(jobs), "completed_rows": 0, "runs": [], "errors": [],
              "inputs_digest": scaling.canonical_digest(inputs), "inputs_file": str(output / "inputs.json"),
              "sanitized_inherited_variable_names": removed,
              "selection": {"devices": products, "profiles": profiles, "counts": counts, "modes": modes,
                            "request_bytes": args.request_bytes, "request_scale_divisor": args.request_scale_divisor},
              "commands": [shlex.join(job["command"]) for job in jobs]}
    scaling.write_json(output / "report.json", report)
    if args.dry_run:
        print(f"DRY_RUN: {len(jobs)} rows; {output / 'report.json'}", flush=True)
        return 0
    with ThreadPoolExecutor(max_workers=args.jobs) as executor:
        futures = {executor.submit(run_one, job, inputs, environment): job for job in jobs}
        for future in as_completed(futures):
            job = futures[future]
            try:
                result = future.result()
            except Exception as exc:
                result = {"row_id": job["row"].row_id, "status": "FAIL", "state": "incomplete",
                          "errors": ["unexpected_runner_error:" + str(exc)]}
            report["runs"].append(result)
            report["completed_rows"] = len(report["runs"])
            scaling.write_json(output / "report.json", report)
            print(f"{result['status']}: {result['row_id']} ({report['completed_rows']}/{len(jobs)})", flush=True)
    report["runs"].sort(key=lambda item: item["row_id"])
    report["errors"] = input_errors(inputs) + artifact_errors(report["runs"])
    report["state"] = "finished"
    report["status"] = ("PASS" if not report["errors"] and len(report["runs"]) == len(jobs)
                        and all(run["status"] == "PASS" for run in report["runs"]) else "FAIL")
    report["inputs_unchanged"] = not input_errors(inputs)
    scaling.write_json(output / "report.json", report)
    print(f"{report['status']}: {output / 'report.json'}", flush=True)
    return 0 if report["status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
