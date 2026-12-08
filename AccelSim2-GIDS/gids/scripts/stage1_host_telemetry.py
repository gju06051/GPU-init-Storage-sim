#!/usr/bin/env python3
"""Read-only host-cost observations for explicitly scoped Stage-1 simulators.

The caller owns persistence. No process is signalled, attached to, or modified.
These observations are partial diagnostics, never experiment acceptance evidence.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from launch_stage1_campaign import last_progress, read_object


PROC_ROOT = Path("/proc")
SIMULATOR = (Path(__file__).resolve().parents[2]
             / "gpu_benchmark/benchmarks/prepare/bin/gids_scada_random_read_proxy")
MAX_SEARCH_ENTRIES = 256
MAX_SEARCH_DEPTH = 3
DISCLAIMER = (
    "Host diagnostic only: CPU utilization is percent of one logical CPU; "
    "SMT, competing jobs, CPU placement and logging can change host elapsed time. "
    "Progress rates use observed simulator wall time and are not modeled SSD IOPS "
    "or acceptance evidence. Wait inventories overlap and are not additive percentages. "
    "PID churn never establishes throughput."
)


def _under(path: Path, roots: list[Path]) -> bool:
    return any(path == root or root in path.parents for root in roots)


def _finite(value: Any) -> bool:
    return type(value) in (int, float) and math.isfinite(value)


def _simulator_paths(executables: list[Path] | None) -> frozenset[str]:
    """An explicit allowlist replaces, rather than broadens, the legacy default."""
    if executables is None:
        return frozenset({str(SIMULATOR)})
    if not executables:
        raise ValueError("simulator executable allowlist must not be empty")
    paths = set()
    for value in executables:
        path = Path(value)
        if not path.is_absolute():
            raise ValueError("simulator executable must be an absolute path: " + str(path))
        try:
            resolved = path.resolve(strict=True)
        except (OSError, RuntimeError) as exc:
            raise ValueError("invalid simulator executable: " + str(path)) from exc
        if not resolved.is_file() or not os.access(resolved, os.X_OK):
            raise ValueError("simulator path is not an executable file: " + str(path))
        paths.add(str(resolved))
    return frozenset(paths)


def _stat(proc: Path) -> dict[str, Any]:
    # The comm field can contain spaces and closing parentheses.
    fields = (proc / "stat").read_text().rsplit(")", 1)[1].split()
    return {"state": fields[0], "start_ticks": int(fields[19]),
            "cpu_ticks": int(fields[11]) + int(fields[12]),
            "rss_pages": int(fields[21])}


def _progress_path(cwd: Path) -> tuple[Path | None, str | None]:
    direct = cwd / "gids_progress.jsonl"
    if direct.is_file() and not direct.is_symlink():
        return direct, None
    # Real simulator working directories contain the sidecar directly. A small
    # bounded descendant search supports wrapper layouts without walking roots.
    pending = [(cwd, 0)]
    found: list[Path] = []
    visited = 0
    try:
        while pending:
            directory, depth = pending.pop()
            with os.scandir(directory) as entries:
                for entry in entries:
                    visited += 1
                    if visited > MAX_SEARCH_ENTRIES:
                        return None, "progress descendant search limit reached"
                    if entry.is_symlink():
                        continue
                    if entry.name == direct.name and entry.is_file(follow_symlinks=False):
                        found.append(Path(entry.path))
                    elif depth < MAX_SEARCH_DEPTH and entry.is_dir(follow_symlinks=False):
                        pending.append((Path(entry.path), depth + 1))
    except OSError as exc:
        return None, str(exc)
    if len(found) == 1:
        return found[0], None
    return None, "multiple progress sidecars" if found else "no progress sidecar found"


def _process(proc: Path, roots: list[Path], uptime: float | None,
             ticks: int, page_bytes: int,
             executables: frozenset[str]) -> dict[str, Any] | None:
    if proc.stat().st_uid != os.getuid():
        return None
    before = _stat(proc)
    if before["state"] in {"Z", "X"}:
        return None
    # Exact executable path, not a comm/command-line substring match. Deleted
    # executables are deliberately excluded as their identity no longer matches.
    executable = os.readlink(proc / "exe")
    if executable not in executables:
        return None
    cwd = Path(os.readlink(proc / "cwd")).resolve()
    if not _under(cwd, roots):
        return None
    current = _stat(proc)
    if (current["start_ticks"] != before["start_ticks"] or current["state"] in {"Z", "X"}
            or os.readlink(proc / "exe") != executable):
        return None
    pid = int(proc.name)
    result: dict[str, Any] = {
        "identity": f"{pid}:{current['start_ticks']}", "pid": pid,
        "start_ticks": current["start_ticks"], "cpu_seconds": current["cpu_ticks"] / ticks,
        "rss_mib": max(0, current["rss_pages"]) * page_bytes / (1024 * 1024),
        "elapsed_seconds": max(0, uptime - current["start_ticks"] / ticks) if uptime is not None else None,
        "cwd": str(cwd), "executable": executable,
    }
    path, error = _progress_path(cwd)
    result["progress"] = last_progress(path) if path else {
        "evidence_class": "diagnostic_partial", "error": error}
    return result


def _rates(current: dict[str, Any], old: dict[str, Any] | None,
           interval: float | None) -> dict[str, Any]:
    result: dict[str, Any] = {
        "host_interval_seconds": interval, "cpu_utilization_percent": None,
        "progress_interval_seconds": None, "simulated_cycles_per_second": None,
        "transactions_completed_per_second": None, "storage_completions_per_second": None,
        "progress_advanced": False,
    }
    if old is None or not _finite(interval) or interval <= 0:
        return result
    cpu_old, cpu_now = old.get("cpu_seconds"), current.get("cpu_seconds")
    if _finite(cpu_old) and _finite(cpu_now) and cpu_now >= cpu_old:
        result["cpu_utilization_percent"] = (cpu_now - cpu_old) / interval * 100
    before, after = old.get("progress"), current.get("progress")
    if not isinstance(before, dict) or not isinstance(after, dict):
        return result
    if before.get("error") or after.get("error") or before.get("path") != after.get("path"):
        return result
    for key in ("sequence", "cycle", "wall_seconds"):
        if not _finite(before.get(key)) or not _finite(after.get(key)) or after[key] < before[key]:
            return result
    elapsed = after["wall_seconds"] - before["wall_seconds"]
    if after["sequence"] == before["sequence"] or elapsed <= 0:
        return result
    result.update(progress_interval_seconds=elapsed, progress_advanced=True,
                  simulated_cycles_per_second=(after["cycle"] - before["cycle"]) / elapsed)
    totals_before, totals_after = before.get("partition_totals", {}), after.get("partition_totals", {})
    if isinstance(totals_before, dict) and isinstance(totals_after, dict):
        for counter in ("transactions_completed", "storage_completions"):
            first, last = totals_before.get(counter), totals_after.get(counter)
            if _finite(first) and _finite(last) and 0 <= first <= last:
                result[counter + "_per_second"] = (last - first) / elapsed
    return result


def snapshot(progress_roots: list[Path], previous: dict | None = None, *,
             simulator_executables: list[Path] | None = None) -> dict:
    """Return a JSON-serializable sample; previous must be an earlier sample.

    Only same-boot PID+start-tick matches receive rates. CPU rate uses the sample
    monotonic interval; simulator rates use the two progress records' wall time.
    Missing, stale or discontinuous progress produces null rates, not zero work.
    None retains the SCADA-only default. An explicit executable allowlist must
    contain absolute executable-file paths; exact /proc/exe and campaign-root
    checks still apply. No process-name or command-line substring matching.
    """
    executables = _simulator_paths(simulator_executables)
    epoch, monotonic = time.time(), time.monotonic()
    result: dict[str, Any] = {
        "schema_version": 1, "sampled_utc": datetime.fromtimestamp(epoch, timezone.utc).isoformat(),
        "sample_epoch": epoch, "sample_monotonic_seconds": monotonic,
        "evidence_class": "diagnostic_partial", "acceptance_status": "NOT_EVALUATED",
        "disclaimer": DISCLAIMER, "errors": [],
        "simulator_executables": sorted(executables),
    }
    errors = result["errors"]
    roots = []
    for path in progress_roots:
        try:
            roots.append(Path(path).resolve())
        except (OSError, RuntimeError) as exc:
            errors.append("progress root: " + str(exc))
    roots = sorted(set(roots))
    result["progress_roots"] = [str(path) for path in roots]
    try:
        result["boot_id"] = (PROC_ROOT / "sys/kernel/random/boot_id").read_text().strip()
    except OSError:
        result["boot_id"] = None
    try:
        uptime = float((PROC_ROOT / "uptime").read_text().split()[0])
        if not _finite(uptime) or uptime < 0:
            uptime = None
    except (OSError, ValueError, IndexError):
        uptime = None
    host: dict[str, Any] = {"logical_cpu_count": os.cpu_count(), "available_memory_mib": None,
                            "disks": []}
    try:
        host["allowed_logical_cpu_count"] = len(os.sched_getaffinity(0))
    except (AttributeError, OSError):
        host["allowed_logical_cpu_count"] = None
    try:
        host["load_average"] = list(os.getloadavg())
    except OSError:
        host["load_average"] = None
    try:
        for line in (PROC_ROOT / "meminfo").read_text().splitlines():
            if line.startswith("MemAvailable:"):
                host["available_memory_mib"] = int(line.split()[1]) / 1024
                break
    except (OSError, ValueError, IndexError) as exc:
        errors.append("memory: " + str(exc))
    for root in roots:
        try:
            existing = root
            while not existing.exists() and existing != existing.parent:
                existing = existing.parent
            usage = shutil.disk_usage(existing)
            host["disks"].append({"progress_root": str(root), "measured_path": str(existing),
                                  "total_bytes": usage.total, "free_bytes": usage.free})
        except OSError as exc:
            errors.append("disk: " + str(exc))
    result["host"] = host
    old_by_id: dict[str, dict] = {}
    interval = None
    if (isinstance(previous, dict) and result["boot_id"]
            and previous.get("boot_id") == result["boot_id"]):
        timestamp = previous.get("sample_monotonic_seconds")
        if _finite(timestamp) and monotonic > timestamp:
            interval = monotonic - timestamp
            old_processes = previous.get("processes", [])
            if isinstance(old_processes, list):
                old_by_id = {item["identity"]: item for item in old_processes
                             if isinstance(item, dict) and isinstance(item.get("identity"), str)}
    processes = []
    scan_errors = 0
    ticks, page_bytes = os.sysconf("SC_CLK_TCK"), os.sysconf("SC_PAGE_SIZE")
    try:
        with os.scandir(PROC_ROOT) as entries:
            for entry in entries:
                if not roots or not entry.name.isdigit():
                    continue
                try:
                    process = _process(Path(entry.path), roots, uptime, ticks, page_bytes,
                                       executables)
                except (OSError, ValueError, IndexError, RuntimeError):
                    scan_errors += 1
                    continue
                if process is not None:
                    old = old_by_id.get(process["identity"])
                    # exec() preserves PID/start ticks. Do not attribute one
                    # executable's cost/progress to another between samples.
                    # Older SCADA-only snapshots lacked this explicit field.
                    if old and old.get("executable", str(SIMULATOR)) != process["executable"]:
                        old = None
                    process["rates"] = _rates(process, old, interval)
                    processes.append(process)
    except OSError as exc:
        errors.append("process scan: " + str(exc))
    processes.sort(key=lambda item: item["pid"])
    result.update(processes=processes, simulator_count=len(processes), process_scan_errors=scan_errors)
    cpu_rates = [p["rates"]["cpu_utilization_percent"] for p in processes
                 if p["rates"]["cpu_utilization_percent"] is not None]
    result["matched_process_rates"] = {
        "cpu_process_count": len(cpu_rates),
        "cpu_utilization_percent": sum(cpu_rates) if cpu_rates else None,
        "progress_process_count": sum(p["rates"]["progress_advanced"] for p in processes),
    }
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--progress-root", type=Path, action="append", required=True,
                        help="Campaign directory to observe; repeat for multiple roots.")
    parser.add_argument("--simulator-executable", type=Path, action="append",
                        help="Absolute executable-file allowlist; repeat for multiple binaries. "
                             "If omitted, observe only the existing SCADA proxy.")
    parser.add_argument("--previous", type=Path,
                        help="Prior JSON snapshot for same-process rate calculation.")
    args = parser.parse_args(argv)
    try:
        previous = read_object(args.previous) if args.previous else None
        result = snapshot(args.progress_root, previous,
                          simulator_executables=args.simulator_executable)
    except (OSError, ValueError, RuntimeError) as exc:
        parser.error(str(exc))
    json.dump(result, sys.stdout, indent=2, sort_keys=True, allow_nan=False)
    sys.stdout.write("\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
