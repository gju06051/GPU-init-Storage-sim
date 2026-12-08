#!/usr/bin/env python3
"""Capture read-only host capabilities before paired workload experiments.

This is not a benchmark, hardware validation, or calibration measurement. It
does not issue storage requests, import GPU frameworks, invoke profilers, drop
caches, modify modules, or install software. The only created file is the
explicitly requested, new-only JSON report. Tool output is diagnostic evidence,
not proof that a GIDS, cuFile, or simulator workload is ready to run.
"""

from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import io
import json
import math
import os
from pathlib import Path
import platform
import shutil
import stat
import subprocess
import sys
import time


EVIDENCE_KIND = "capability_snapshot_not_measurement"
GPU_FIELDS = ("index", "name", "memory.total", "compute_cap", "driver_version")
GPU_FALLBACK_FIELDS = ("index", "name", "memory.total", "driver_version")
BLOCK_COLUMNS = "NAME,KNAME,TYPE,SIZE,MODEL,TRAN,ROTA,MOUNTPOINTS"
VERSION_TOOLS = ("ncu", "nvcc", "fio")


def text_output(value: str | bytes | None) -> str:
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace")
    return value or ""


def probe(argv: list[str], timeout_seconds: float) -> dict:
    """Run one fixed-argument inventory command without a shell or stdin."""
    if not argv or not all(isinstance(item, str) for item in argv):
        raise ValueError("probe argv must be a nonempty list of strings")
    if not math.isfinite(timeout_seconds) or not 0 < timeout_seconds <= 60:
        raise ValueError("command timeout must be finite and in (0, 60] seconds")
    executable = shutil.which(argv[0])
    result = {
        "argv": list(argv), "resolved_executable": executable,
        "status": "unavailable", "returncode": None, "stdout": "", "stderr": "",
        "timeout_seconds": timeout_seconds, "elapsed_seconds": 0.0,
        "error": None,
    }
    if executable is None:
        result["error"] = "executable_not_found"
        return result
    result["argv"][0] = executable
    start = time.monotonic()
    try:
        completed = subprocess.run(
            result["argv"], shell=False, stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            text=True, encoding="utf-8", errors="replace", check=False,
            timeout=timeout_seconds,
            env={**os.environ, "LC_ALL": "C", "LANG": "C"},
        )
        result.update(returncode=completed.returncode, stdout=completed.stdout,
                      stderr=completed.stderr,
                      status="ok" if completed.returncode == 0 else "error")
        if completed.returncode:
            result["error"] = "nonzero_exit"
    except subprocess.TimeoutExpired as exc:
        result.update(status="timeout", stdout=text_output(exc.stdout),
                      stderr=text_output(exc.stderr), error="command_timeout")
    except OSError as exc:
        result.update(status="error", error=f"{type(exc).__name__}: {exc}")
    result["elapsed_seconds"] = round(time.monotonic() - start, 6)
    return result


def gpu_inventory(result: dict, fields: tuple[str, ...]) -> tuple[list[dict], list[str]]:
    if result["status"] != "ok":
        return [], []
    devices, errors = [], []
    for row_number, row in enumerate(csv.reader(io.StringIO(result["stdout"])), 1):
        if not row or all(not field.strip() for field in row):
            continue
        if len(row) != len(fields):
            errors.append(f"gpu_csv_row_{row_number}: unexpected field count")
            continue
        record = dict(zip(fields, (field.strip() for field in row)))
        try:
            devices.append({
                "index": int(record["index"]), "model": record["name"],
                "memory_total_mib": int(record["memory.total"]),
                "compute_capability": record.get("compute_cap"),
                "driver_version": record["driver_version"],
            })
        except (KeyError, ValueError) as exc:
            errors.append(f"gpu_csv_row_{row_number}: {exc}")
    return devices, errors


def json_inventory(result: dict, member: str) -> tuple[list, list[str]]:
    if result["status"] != "ok":
        return [], []
    try:
        parsed = json.loads(result["stdout"])
        value = parsed[member]
        if not isinstance(value, list):
            raise ValueError(f"{member} is not an array")
        return value, []
    except (json.JSONDecodeError, KeyError, TypeError, ValueError) as exc:
        return [], [f"{member}_parse_error: {exc}"]


def inspect_test_file(path: Path) -> dict:
    """Inspect metadata only; refuse symlinks, devices, directories and FIFOs."""
    absolute = path.absolute()
    for component in (absolute, *absolute.parents):
        if component.is_symlink():
            raise ValueError(f"test file path contains a symlink: {component}")
    metadata = absolute.lstat()
    if not stat.S_ISREG(metadata.st_mode):
        raise ValueError("test file must be an existing regular, non-symlink file")
    resolved = absolute.resolve(strict=True)
    return {
        "path": str(resolved), "size_bytes": metadata.st_size,
        "mtime_ns": metadata.st_mtime_ns,
        "filesystem_device": {"major": os.major(metadata.st_dev),
                              "minor": os.minor(metadata.st_dev)},
        "operation": "stat_and_mount_association_only",
        "contents_read": False, "checksum": None,
        "dataset_identity_validated": False,
    }


def collect(timeout_seconds: float = 5.0, test_file: dict | None = None) -> dict:
    """Collect capability hints; missing tools never become a pass/fail score."""
    probes = {}
    errors = []

    def run(name: str, argv: list[str]) -> dict:
        result = probe(argv, timeout_seconds)
        probes[name] = result
        if result["status"] != "ok":
            errors.append({"probe": name, "status": result["status"],
                           "error": result["error"]})
        return result

    gpu_fields = GPU_FIELDS
    gpu_result = run("gpu_query", ["nvidia-smi", "--query-gpu=" + ",".join(gpu_fields),
                                   "--format=csv,noheader,nounits"])
    if gpu_result["status"] == "error":
        # Older drivers may not expose compute_cap. Retain the failed query and
        # explicitly leave that field unknown in the fallback inventory.
        gpu_fields = GPU_FALLBACK_FIELDS
        gpu_result = run("gpu_query_without_compute_cap", [
            "nvidia-smi", "--query-gpu=" + ",".join(gpu_fields),
            "--format=csv,noheader,nounits"])
    gpus, gpu_errors = gpu_inventory(gpu_result, gpu_fields)
    errors.extend({"probe": "gpu_inventory", "status": "parse_error", "error": error}
                  for error in gpu_errors)
    run("gpu_topology", ["nvidia-smi", "topo", "-m"])

    block_result = run("block_devices", ["lsblk", "--json", "--bytes", "--output",
                                        BLOCK_COLUMNS])
    if block_result["status"] == "error":
        block_result = run("block_devices_single_mountpoint", [
            "lsblk", "--json", "--bytes", "--output",
            BLOCK_COLUMNS.replace("MOUNTPOINTS", "MOUNTPOINT")])
    block_devices, block_errors = json_inventory(block_result, "blockdevices")
    errors.extend({"probe": "block_devices", "status": "parse_error", "error": error}
                  for error in block_errors)

    tool_inventory = {}
    for name, executable in (("python", sys.executable),
                             *((name, name) for name in VERSION_TOOLS)):
        result = run("version_" + name, [executable, "--version"])
        tool_inventory[name] = {
            "path": result["resolved_executable"], "status": result["status"],
            "version_text": (result["stdout"] or result["stderr"]).strip()
            if result["status"] == "ok" else None,
            "probe": "version_" + name,
            "benchmark_or_profiling_executed": False,
        }
    # cuFile is primarily a library, not a standardized version-query CLI.
    # Finding a helper does not prove a working direct-I/O path. In particular,
    # do not invoke gdscheck validation or search/probe raw devices here.
    tool_inventory["cufile"] = {
        "status": "not_validated",
        "helper_paths": {name: shutil.which(name)
                         for name in ("cufile", "gdscheck", "gdscheck.py")},
        "version_text": None,
        "note": "Helper availability only; cuFile library/version and direct-I/O path unverified.",
        "benchmark_or_profiling_executed": False,
    }

    file_record = dict(test_file) if test_file is not None else None
    if file_record is not None:
        mount_result = run("test_file_mount", ["findmnt", "--json", "--target",
                                              file_record["path"], "--output",
                                              "TARGET,SOURCE,FSTYPE"])
        mounts, mount_errors = json_inventory(mount_result, "filesystems")
        file_record["mount_associations"] = mounts
        errors.extend({"probe": "test_file_mount", "status": "parse_error", "error": error}
                      for error in mount_errors)

    return {
        "schema_version": 1, "evidence_kind": EVIDENCE_KIND,
        "captured_at_utc": datetime.now(timezone.utc).isoformat(),
        "status": "snapshot_with_unavailable_or_error_probes" if errors else "snapshot_collected",
        "calibration_ready": False, "hardware_validation_passed": False,
        "hardware_mse": None, "measurement_samples": [],
        "host": {"operating_system": platform.system(), "kernel_release": platform.release(),
                 "architecture": platform.machine(), "logical_cpu_count": os.cpu_count()},
        "gpu_devices": gpus, "block_devices": block_devices,
        "tools": tool_inventory, "test_file": file_record,
        "probes": probes, "errors": errors,
        "safety": {
            "shell_execution": False, "benchmark_execution": False,
            "profiler_execution": False, "raw_device_io": False,
            "test_file_content_io": False, "dataset_hashing": False,
            "cache_or_module_changes": False, "software_installation": False,
            "writes": "explicit_new_report_file_only",
            "serials_or_gpu_uuids_requested": False,
        },
        "limitations": [
            "Availability and topology are capability hints, not performance or correctness measurements.",
            "GPU-resident, host-issued cuFile/GDS, and GPU-initiated BaM/GIDS are distinct execution paths.",
            "A visible block device is not necessarily a local NVMe device, dedicated device, or safe test target.",
            "Visible GPU memory is not an enforced workload allocation budget or proof of out-of-core execution.",
            "Software versions, active data paths, workload correctness, ROI, repetitions and paired measurements remain to be validated.",
        ],
    }


def write_new_json(path: Path, payload: dict) -> None:
    """Never truncate or replace an existing result, including dangling links."""
    with path.open("x", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True, allow_nan=False)
        handle.write("\n")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True,
                        help="new JSON report path; parent directory must already exist")
    parser.add_argument("--command-timeout-seconds", type=float, default=5.0)
    parser.add_argument("--test-file", type=Path,
                        help="optional existing regular file: stat/mount association only; no content I/O")
    args = parser.parse_args(argv)
    if not math.isfinite(args.command_timeout_seconds) or not 0 < args.command_timeout_seconds <= 60:
        parser.error("command-timeout-seconds must be finite and in (0, 60]")
    if os.path.lexists(args.output):
        parser.error("output already exists; choose a new report path")
    if not args.output.parent.is_dir():
        parser.error("output parent directory must already exist")
    try:
        test_file = inspect_test_file(args.test_file) if args.test_file is not None else None
    except (OSError, ValueError) as exc:
        parser.error(f"invalid test file: {exc}")
    snapshot = collect(args.command_timeout_seconds, test_file)
    try:
        write_new_json(args.output, snapshot)
    except OSError as exc:
        parser.error(f"cannot create new report: {exc}")
    print(f"{snapshot['status']}: {args.output} (capability snapshot; not calibration)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
