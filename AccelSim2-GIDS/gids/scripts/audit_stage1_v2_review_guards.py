#!/usr/bin/env python3
"""Audit actual tiny ordering logs and run three new fail-closed guards.

This is bounded mechanism evidence, not full-size acceptance or hardware MSE.
All output directories must be new. At most two simulator processes run; no
wall timeout is applied and core dumps are disabled before workers are started.
"""

from concurrent.futures import ThreadPoolExecutor
import argparse
import json
import os
from pathlib import Path
import resource
import subprocess
import time

import run_stage1_v2_native_validation as native


FIXTURE = native.GIDS / "tests/fixtures/h100_v2_review_l2_disabled.gpgpusim.config"
ATOMIC_FIELDS = ("metadata_atomic_read_phases", "metadata_atomic_completed_write_phases",
                 "metadata_atomic_acquires", "metadata_atomic_releases")
DMA_FIELDS = ("dma_cq_gate_events", "dma_cq_gate_checks", "dma_visibility_started",
              "dma_visibility_completed", "dma_visibility_published")
ZERO_FIELDS = ("metadata_atomic_ordering_violations", "metadata_atomic_pending",
               "dma_cq_ordering_violations", "dma_visibility_pending")
SUM_FIELDS = (*ATOMIC_FIELDS, *DMA_FIELDS, *ZERO_FIELDS, "dma_cq_gate_wait_cycles")


def record(path):
    return native.scaling.file_record(Path(path))


def inputs():
    captured = native.capture_inputs()
    captured["audit_script"] = record(__file__)
    captured["l2_disabled_fixture"] = record(FIXTURE)
    return captured


def audit_positive(output):
    source = json.loads((output / "report.json").read_text())
    results = []
    if source.get("status") != "PASS":
        raise ValueError("source_native_report_not_pass")
    for case in native.CASES:
        previous = next(run for run in source["runs"] if run["case"] == case.name)
        stdout = Path(previous["stdout"])
        artifact = record(stdout)
        errors = []
        if artifact != previous["artifacts"]["stdout"]:
            errors.append("raw_stdout_hash_changed_since_validation")
        text = stdout.read_text()
        parts = {}
        for match in native.TRAFFIC_RE.finditer(text):
            partition, field, value = match.groups()
            bucket = parts.setdefault(int(partition), {})
            if field in bucket:
                raise ValueError(f"duplicate_counter:{partition}:{field}")
            bucket[field] = value
        if set(parts) != set(range(16)):
            errors.append("expected_exactly_16_partitions")
        totals = dict.fromkeys(SUM_FIELDS, 0)
        for partition, bucket in parts.items():
            try:
                numbers = {field: native.integer(bucket[field], field) for field in SUM_FIELDS}
                for field in SUM_FIELDS:
                    totals[field] += numbers[field]
                for field, expected in (("review_accounting_version", "1"),
                                        ("native_replay_config_validated", "1")):
                    if bucket.get(field) != expected:
                        errors.append(f"required_marker:{partition}:{field}")
                if len({numbers[field] for field in ATOMIC_FIELDS}) != 1:
                    errors.append(f"atomic_phase_conservation:{partition}")
                if len({numbers[field] for field in DMA_FIELDS}) != 1:
                    errors.append(f"dma_cq_gate_conservation:{partition}")
                for field in ZERO_FIELDS:
                    if numbers[field]:
                        errors.append(f"nonzero_violation_or_pending:{partition}:{field}")
            except (KeyError, ValueError) as exc:
                errors.append(f"missing_or_invalid_counter:{partition}:{exc}")
        if not totals["metadata_atomic_acquires"]:
            errors.append("atomic_path_not_exercised")
        if totals["dma_visibility_started"] != case.storage_reads:
            errors.append("dma_count_not_expected_storage_fills")
        results.append({"case": case.name, "status": "PASS" if not errors else "FAIL",
                        "errors": errors, "partitions": len(parts), "totals": totals,
                        "expected_storage_reads": case.storage_reads,
                        "simulated_cycles": previous["simulated_cycles"], "stdout": artifact})
    return {"schema_version": 1, "status": "PASS" if all(r["status"] == "PASS" for r in results) else "FAIL",
            "evidence_class": "actual_tiny_native_ordering_counter_audit_not_hardware_calibration",
            "hardware_calibration": False, "mse_eligible": False,
            "full_size_acceptance": False, "source_report": record(output / "report.json"),
            "limitations": ["Counters observe implemented ordering guards; this is not an independent full event trace.",
                            "Workloads contain only 2, 4, 8, and 2 logical requests."], "cases": results}


def replace_option(command, key, value):
    command[command.index(key) + 1] = str(value)


def run_negatives(output):
    if output.exists():
        raise ValueError("output exists; preserve evidence and choose a new directory")
    original = native.CONFIG.read_text().splitlines()
    fixture = FIXTURE.read_text().splitlines()
    expected_fixture = ["-gpgpu_cache:dl2 none" if line.startswith("-gpgpu_cache:dl2 ") else line
                        for line in original]
    if fixture != expected_fixture:
        raise ValueError("fixture_must_change_only_dl2_to_valid_none_syntax")
    cases = (
        {"name": "reserve_below_logical_depth", "env": {"GIDS_CONTROL_LAYOUT_RESERVE_DEPTH": "512"},
         "options": {},
         "diagnostic": "GIDS_CONTROL_LAYOUT_RESERVE_DEPTH: reserved control layout must cover finite logical depth"},
        # A 64B target unit permits the existing constructor to shrink its
        # implicit storage block from 512B to 64B. Without this isolation the
        # older page<block guard aborts before the new 128B replay guard.
        {"name": "native_page_64_unaligned", "env": {},
         "options": {"--gids-page-size": "64", "--gids-target-unit-bytes": "64"},
         "diagnostic": "GIDS native_l2_icnt requires 128-byte-aligned cache base and page size"},
        {"name": "direct_raw_native_l2_disabled", "env": {},
         "options": {"--gpgpusim-config": str(FIXTURE), "--gids-direct-io-mode": "1"},
         "diagnostic": "GIDS native_l2_icnt replay requires enabled data L2, 128-byte L2 lines, disabled LRC, and one native non-SST chiplet"},
    )
    before = inputs()
    output.mkdir(parents=True)
    native.scaling.write_json(output / "inputs.json", before)
    environment = {k: v for k, v in os.environ.items() if not k.startswith("GIDS_")}
    commands = {}
    for case in cases:
        flags = {**native.PROFILE_FLAGS["native_l2_v2"], **case["env"]}
        command = native.command_for(native.CASES[2], output / case["name"] / "raw", flags, 0)
        replace_option(command, "--summary-check-fail-on", "P0")
        for key, value in case["options"].items():
            if key in command:
                replace_option(command, key, value)
            else:
                command += [key, value]
        commands[case["name"]] = command
    native.scaling.write_json(output / "commands.json", commands)

    def run_one(case):
        case_dir = output / case["name"]
        case_dir.mkdir()
        start = time.monotonic()
        with (case_dir / "runner.log").open("w") as log:
            process = subprocess.run(commands[case["name"]], cwd=native.GIDS, env=environment,
                                     stdout=log, stderr=subprocess.STDOUT, check=False)
        result = {"case": case["name"], "runner_exit": process.returncode,
                  "wall_seconds": time.monotonic() - start,
                  "expected_stderr_diagnostic": case["diagnostic"],
                  "feature_environment_overrides": case["env"], "cli_overrides": case["options"],
                  "errors": []}
        try:
            row = native.read_row(case_dir / "raw/summary.csv")
            stderr = Path(row["stderr"]).read_text(errors="replace")
            stdout = Path(row["stdout"]).read_text(errors="replace")
            matches = sum(line.strip() == case["diagnostic"] for line in stderr.splitlines())
            result.update(simulator_exit=int(row["exit_code"]), timed_out=int(row["timed_out"]),
                          summary_status=row["status"], diagnostic_exact_matches=matches,
                          native_replay_snapshots=len(native.NATIVE_RE.findall(stdout)),
                          artifacts={"summary": record(case_dir / "raw/summary.csv"),
                                     **{key: record(row[key]) for key in ("stdout", "stderr", "gpgpusim_config_run")}})
            if not process.returncode or not result["simulator_exit"]:
                result["errors"].append("unsupported_configuration_not_rejected")
            if result["timed_out"] or matches != 1:
                result["errors"].append("missing_exact_intended_guard_or_timeout")
            if result["summary_status"] != "NO_BACKEND" or result["native_replay_snapshots"]:
                result["errors"].append("not_eager_before_backend_and_replay")
        except (OSError, KeyError, ValueError) as exc:
            result["errors"].append("invalid_or_missing_execution_evidence:" + str(exc))
        result["status"] = "PASS" if not result["errors"] else "FAIL"
        native.scaling.write_json(case_dir / "audit.json", result)
        print(result["status"] + ": " + case["name"], flush=True)
        return result

    with ThreadPoolExecutor(max_workers=2) as executor:
        results = list(executor.map(run_one, cases))
    stable = inputs() == before
    report = {"schema_version": 1, "status": "PASS" if stable and all(r["status"] == "PASS" for r in results) else "FAIL",
              "evidence_class": "actual_fail_closed_geometry_guard_regression_not_performance_calibration",
              "status_semantics": "PASS means exact intended eager rejection, not workload success.",
              "hardware_calibration": False, "mse_eligible": False, "full_size_acceptance": False,
              "core_dumps_disabled": resource.getrlimit(resource.RLIMIT_CORE) == (0, 0),
              "max_concurrent_simulators": 2, "wall_timeout_seconds": 0,
              "input_hashes_stable": stable, "input_digest": before["digest"],
              "runtime": record(native.RUNTIME), "fixture": record(FIXTURE),
              "audit_script": record(__file__), "cases": results}
    native.scaling.write_json(output / "report.json", report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--native-results", type=Path, required=True)
    parser.add_argument("--negative-out", type=Path, required=True)
    args = parser.parse_args()
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    positive = audit_positive(args.native_results.resolve())
    negative = run_negatives(args.negative_out.resolve())
    native.scaling.write_json(args.negative_out / "native_ordering_audit.json", positive)
    print(f"Ordering: {positive['status']}; negative guards: {negative['status']}", flush=True)
    return 0 if positive["status"] == negative["status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
