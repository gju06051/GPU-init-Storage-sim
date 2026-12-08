#!/usr/bin/env python3
"""Bounded explicit-storage/native-memory separation checks, not calibration."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import re
import subprocess
import sys

import run_stage1_ssd_scaling_matrix as evidence
import run_stage1_v2_native_validation as native

GIDS = Path(__file__).resolve().parent.parent
FRAMEWORK = GIDS.parent
MANIFEST = FRAMEWORK / "gpu_benchmark/benchmarks/prepare/gids_storage_api_manifest.tsv"
PROXY = MANIFEST.parent / "bin/gids_storage_api_proxy"
EVIDENCE = "EXPLICIT_STORAGE_API_MECHANISM_REGRESSION_NOT_CALIBRATION"
CASES = {
    "mixed": ("gids_api_mixed", 8, 8),
    "native": ("gids_api_native", 0, 0),
    "tiny": ("gids_api_tiny", 2, 2),
    "lifecycle": ("gids_api_lifecycle", 16, 12),
    "cache_only": ("gids_api_mixed", 8, 0),
    "scada": ("gids_api_scada", 32, 32),
}


def command_for(name: str, out: Path, timeout: int, extra_env: dict[str, str] | None = None) -> list[str]:
    benchmark, requests, reads = CASES[name]
    case = native.Case(name, benchmark, requests, reads, requests - reads, 65536)
    feature_env = dict(native.PROFILE_FLAGS["native_l2_v2"], **(extra_env or {}))
    command = native.command_for(case, out, feature_env, timeout)
    for option, value in (("--manifest", str(MANIFEST)),
                          ("--gids-storage-window-file", "")):
        command[command.index(option) + 1] = value
    command += ["--gids-storage-api", "explicit"]
    if name == "cache_only":
        index = command.index("GIDS_CACHE_PREPOPULATE_WINDOWS=0")
        command[index] = "GIDS_CACHE_PREPOPULATE_WINDOWS=1"
    return command


def capture_inputs() -> dict:
    paths = [Path(__file__), MANIFEST, PROXY,
             MANIFEST.parent / "bin/gids_scada_random_read_proxy",
             *sorted((GIDS / "include/gids").glob("*.h*"))]
    return {"native": native.capture_inputs(),
            "api": [evidence.file_record(path) for path in paths]}


def validate(name: str, row: dict[str, str], text: str) -> list[str]:
    _, requests, reads = CASES[name]
    errors = []
    if row.get("status") != "OK": errors.append("incomplete_status")
    if name == "scada":
        if not re.search(r"gids_scada_random_read_proxy mode=read alloc=api .*requests=32 ", text):
            errors.append("missing_scada_api_workload_echo")
    elif "GIDS_STORAGE_API_CHECK PASS" not in text:
        errors.append("missing_functional_check")
    # For multi-kernel lifecycle tests, inspect the final cumulative snapshots.
    stats = {}
    for partition, field, value in re.findall(
            r"^gids_storage_api\[(\d+)\]_([a-z_]+)\s*=\s*(\S+)", text, re.M):
        stats.setdefault(partition, {})[field] = value
    if not stats or any(part.get("mode") != "explicit" for part in stats.values()):
        errors.append("missing_explicit_routing_capability")
    try:
        for field in ("exit_code", "timed_out", "max_cycle_hit", "summary_recovered_from_logs",
                      "gids_completion_drain_limit_hit", *native.ZERO_FIELDS):
            if native.integer(row.get(field), field): errors.append("incomplete:" + field)
        for field in ("final_sim_stats_present", "backend_runtime_stats_present", "gids_runtime_stats_present"):
            if native.integer(row.get(field), field) != 1: errors.append("missing:" + field)
        exact = {field: requests for field in native.PARENT_FIELDS}
        exact.update(gids_total_accesses=requests, gids_total_hits=requests - reads,
                     gids_total_misses=reads, gids_total_storage_read_requests=reads,
                     gids_total_storage_read_completions=reads,
                     gids_total_storage_writeback_requests=0,
                     gids_total_storage_writeback_completions=0)
        for field, expected in exact.items():
            if native.integer(row.get(field), field) != expected:
                errors.append(f"wrong_work:{field}:{row.get(field)}!={expected}")
        for start, end in (("gids_total_cache_slot_ref_acquires", "gids_total_cache_slot_ref_releases"),
                           ("gids_total_cache_slot_replay_requests", "gids_total_cache_slot_replay_completions"),
                           ("gids_total_dram_cache_requests", "gids_total_dram_cache_native_completions"),
                           ("gids_total_control_memory_requests", "gids_total_control_native_completions")):
            if native.integer(row.get(start), start) != native.integer(row.get(end), end):
                errors.append("not_conserved:" + start)
        if not native.integer(row.get("l2_accesses"), "l2_accesses"):
            errors.append("native_memory_traffic_missing")
    except (ValueError, TypeError) as exc:
        errors.append(str(exc))
    return errors


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--jobs", type=int, choices=range(1, 7), default=2)
    parser.add_argument("--timeout", type=int, default=120)
    parser.add_argument("--cases", default=",".join(CASES))
    parser.add_argument("--extra-env", action="append", default=[], metavar="GIDS_NAME=VALUE",
                        help="Additional GIDS_* setting exported to every condition (repeatable; may not "
                             "override a native_l2_v2 knob)")
    args = parser.parse_args()
    names = args.cases.split(",")
    if args.timeout <= 0 or not names or len(set(names)) != len(names) or set(names) - CASES.keys():
        parser.error("invalid case selection or nonpositive bounded timeout")
    try:
        extra_env = native.parse_extra_env(args.extra_env)
    except ValueError as exc:
        parser.error(str(exc))
    if set(extra_env) & set(native.PROFILE_FLAGS["native_l2_v2"]):
        parser.error("--extra-env may not override a native_l2_v2 knob")
    output = args.out_dir.resolve()
    if output.exists(): parser.error("output exists; choose a fresh evidence directory")
    inputs = capture_inputs()
    output.mkdir(parents=True)
    evidence.write_json(output / "inputs.json", inputs)
    environment = {key: value for key, value in os.environ.items() if not key.startswith("GIDS_")}
    commands = {name: command_for(name, output / name / "raw", args.timeout, extra_env) for name in names}
    report = {"schema_version": 1, "status": "RUNNING", "evidence_class": EVIDENCE,
              "hardware_mse": None, "full_size_acceptance": False, "commands": commands,
              "extra_environment": extra_env, "runs": [], "errors": []}
    evidence.write_json(output / "report.json", report)

    def run(name: str) -> dict:
        destination = output / name
        destination.mkdir()
        with (destination / "runner.log").open("w") as log:
            process = subprocess.run(commands[name], cwd=GIDS, env=environment,
                                     stdout=log, stderr=subprocess.STDOUT, check=False)
        result = {"case": name, "runner_exit": process.returncode, "errors": []}
        try:
            row = native.read_row(destination / "raw/summary.csv")
            text = Path(row["stdout"]).read_text()
            result.update(errors=validate(name, row, text), cycles=row.get("tot_sim_cycles"),
                          parents=row.get("gids_total_transactions_completed"),
                          storage_reads=row.get("gids_total_storage_read_completions"),
                          summary=evidence.file_record(destination / "raw/summary.csv"),
                          stdout=evidence.file_record(Path(row["stdout"])))
        except (OSError, ValueError, KeyError) as exc:
            result["errors"].append("missing_or_invalid_result:" + str(exc))
        if process.returncode: result["errors"].append("runner_nonzero_exit")
        result["status"] = "FAIL" if result["errors"] else "PASS"
        evidence.write_json(destination / "result.json", result)
        return result

    with ThreadPoolExecutor(max_workers=args.jobs) as executor:
        for result in executor.map(run, names):
            report["runs"].append(result)
            evidence.write_json(output / "report.json", report)
            print(f"{result['status']}: {result['case']}: {result['errors']}", flush=True)
    if capture_inputs() != inputs: report["errors"].append("source_or_binary_changed_during_run")
    report["status"] = "PASS" if not report["errors"] and all(
        run["status"] == "PASS" for run in report["runs"]) else "FAIL"
    evidence.write_json(output / "report.json", report)
    print(f"{report['status']}: {output / 'report.json'}")
    return 0 if report["status"] == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())
