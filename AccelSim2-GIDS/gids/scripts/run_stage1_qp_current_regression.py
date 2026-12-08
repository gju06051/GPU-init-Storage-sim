#!/usr/bin/env python3
"""Rerun exact queue mechanisms against current source/binary, never product fits.

The retained QP64/QP128/QP256 shapes use synthetic 20-cycle storage latency.
These are correctness/queue-protocol regressions, not SSD-product calibration.
Existing historical results are read-only inputs and are never overwritten.
"""

from __future__ import annotations

import argparse
import json
import os
import shlex
import signal
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import check_stage1_qp_scaling as checker
import run_stage1_ssd_scaling_matrix as scaling


SCRIPT_DIR = Path(__file__).resolve().parent
INTEGRATION_ROOT = SCRIPT_DIR.parent
DEFAULT_OUT = INTEGRATION_ROOT / "results/stage1_qp_current_20260902"
DEFAULT_REPORT = DEFAULT_OUT / "report.json"
SCOPE = "queue_mechanism_regression_not_product_calibration"
QD_RUNNER = SCRIPT_DIR / "run_gids_qd_saturation_sweep.py"
HISTORICAL_CONFIG = (INTEGRATION_ROOT.parent / "gpu-simulator/gpgpu-sim/configs/tested-cfgs/SM90_H100/gpgpusim.config")
HISTORICAL_DEFAULT_OVERRIDES = {
    "--storage-latency-cycles": "20", "--gpgpusim-config": str(HISTORICAL_CONFIG),
    "--gids-pcie-fabric-bytes-per-cycle": "64", "--gids-dram-cache-native-req-bytes": "512",
}


def capture_inputs() -> dict[str, Any]:
    manifest = scaling.load_manifest(scaling.DEFAULT_MANIFEST)
    inputs = scaling.capture_inputs(manifest, scaling.DEFAULT_MANIFEST)
    extras = (Path(__file__), QD_RUNNER, SCRIPT_DIR / "run_bam_swarmio_benchmark_matrix.py",
              SCRIPT_DIR / "check_stage1_qp_scaling.py")
    files = {record["path"]: record for record in inputs["source_files"]}
    for path in extras:
        record = scaling.file_record(path)
        files[record["path"]] = record
    inputs["source_files"] = [files[key] for key in sorted(files)]
    inputs["source_digest"] = scaling.canonical_digest(inputs["source_files"])
    inputs["config_files"].append(scaling.file_record(HISTORICAL_CONFIG))
    return inputs


def normalized_matrix_command(command: str) -> list[str]:
    tokens = shlex.split(command)[1:]  # Python interpreter path is observational.
    result = []
    index = 0
    while index < len(tokens):
        if tokens[index] in {"--out-dir", "--timeout"}:
            index += 2
        elif (tokens[index] in HISTORICAL_DEFAULT_OVERRIDES and index + 1 < len(tokens)
              and tokens[index + 1] == HISTORICAL_DEFAULT_OVERRIDES[tokens[index]]):
            # Historical commands inherited 20; current matrix defaults use
            # measured latency, so reproducing the old mechanism is explicit.
            index += 2
        else:
            result.append(tokens[index])
            index += 1
    return result


def case_command(name: str, output: Path, timeout_seconds: int) -> list[str]:
    spec = checker.CASES[name]
    qp = int(spec["queue_pairs"])
    command = [sys.executable, str(Path(__file__).resolve()), "--qd-child-synthetic",
               "--service-units", "16",
               "--thread-scale-divisors", "2" if qp == 64 else "1",
               "--queue-pairs-override", str(qp), "--config-variant", "canonical",
               "--config-overrides", "-gpgpu_n_clusters 4", "--async-depths", "1",
               "--producer-commands", "1", "--producer-residencies", "128" if qp == 64 else "256",
               "--direct-io-poll-group-policy", "virtual_warp", "--direct-io-drain-mode", "producer_budget",
               "--poll-async-explicit-stages", "on", "--gids-storage-backend-model",
               "swarmio_artifact" if qp == 256 else "target_ssd_envelope",
               "--max-cycle", "40000", "--drain-extra-cycle", "0", "--timeout", str(timeout_seconds),
               "--direct-io-eager-sq", "--direct-io-queue-policy", "bam_ctrl_sm",
               "--require-closed-loop", "--require-budget-complete", "--require-poll-token-complete",
               "--require-poll-async-stage-drain", "--require-no-drain-limit-hit",
               "--max-completion-gap", "0", "--out-dir", str(output)]
    if qp == 256:
        command.extend(("--gids-swarmio-worker-queue-size", "32768"))
    return command


def check_raw_summary(path: Path) -> list[str]:
    errors = []
    row = scaling.read_first_csv_row(path)
    if row.get("status") != "OK":
        errors.append("raw_status_not_ok:" + row.get("status", "missing"))
    zero_fields = ("exit_code", "timed_out", "max_cycle_hit", "gids_completion_drain_limit_hit",
                   "summary_recovered_from_logs", *scaling.ZERO_DRAIN_FIELDS)
    one_fields = ("final_sim_stats_present", "backend_runtime_stats_present", "gids_runtime_stats_present")
    for field, expected in [*((field, 0) for field in zero_fields), *((field, 1) for field in one_fields)]:
        try:
            actual = scaling.strict_nonnegative_integer(row.get(field), field)
            if actual != expected:
                errors.append("raw_not_clean:" + field)
        except ValueError as exc:
            errors.append(str(exc))
    for left, right in (("gids_total_transactions_created", "gids_total_transactions_completed"),
                        ("gids_total_control_memory_requests", "gids_total_control_native_completions"),
                        ("gids_total_dram_cache_requests", "gids_total_dram_cache_native_completions")):
        try:
            if scaling.strict_nonnegative_integer(row.get(left), left) != scaling.strict_nonnegative_integer(row.get(right), right):
                errors.append("raw_conservation:" + left)
        except ValueError as exc:
            errors.append(str(exc))
    try:
        stdout = Path(row["stdout"]).read_text(encoding="utf-8", errors="replace")
        if "GPGPU-Sim: *** exit detected ***" not in stdout:
            errors.append("raw_terminal_exit_marker_missing")
    except (OSError, KeyError):
        errors.append("raw_stdout_missing")
    return errors


def run_case(name: str, root: Path, timeout_seconds: int) -> dict[str, Any]:
    spec = checker.CASES[name]
    output = root / name
    output.mkdir()
    original_path = INTEGRATION_ROOT / "results" / name / "qd_saturation_summary.csv"
    original = scaling.read_first_csv_row(original_path)
    command = case_command(name, output, timeout_seconds)
    result: dict[str, Any] = {"name": name, "queue_pairs": spec["queue_pairs"],
                             "expected_commands": spec["commands"], "command": command,
                             "source_summary": scaling.file_record(original_path),
                             "original_runner_command": original["runner_command"],
                             "timeout_seconds": timeout_seconds, "state": "running"}
    scaling.write_json(output / "run.json", result)
    start = time.monotonic()
    outer_timeout = False
    with (output / "runner.stdout.log").open("w") as stdout, (output / "runner.stderr.log").open("w") as stderr:
        process = subprocess.Popen(command, cwd=INTEGRATION_ROOT, stdout=stdout, stderr=stderr, start_new_session=True)
        try:
            # Positive simulator timeouts retain a bounded CSV cleanup interval.
            # Zero disables both the simulator and wrapper wall-clock limits.
            returncode = process.wait(timeout=timeout_seconds + 30 if timeout_seconds else None)
        except subprocess.TimeoutExpired:
            outer_timeout = True
            os.killpg(process.pid, signal.SIGTERM)
            try:
                returncode = process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGKILL)
                returncode = process.wait()
    errors = []
    if returncode:
        errors.append("runner_exit:" + str(returncode))
    if outer_timeout:
        errors.append("wrapper_cleanup_timeout")
    qd_path = output / "qd_saturation_summary.csv"
    qd = scaling.read_first_csv_row(qd_path)
    if normalized_matrix_command(qd.get("runner_command", "")) != normalized_matrix_command(original["runner_command"]):
        errors.append("original_shape_command_changed")
    try:
        checker.check_case(qd_path, spec)
    except (AssertionError, OSError, ValueError) as exc:
        errors.append("canonical_gate:" + str(exc))
    raw_paths = list(output.glob("**/summary.csv"))
    artifact_paths = {"qd_summary": qd_path, "runner_stdout": output / "runner.stdout.log",
                      "runner_stderr": output / "runner.stderr.log"}
    if len(raw_paths) == 1:
        raw = scaling.read_first_csv_row(raw_paths[0])
        errors.extend(check_raw_summary(raw_paths[0]))
        artifact_paths["raw_summary"] = raw_paths[0]
        for name_key, field in (("stdout", "stdout"), ("stderr", "stderr"), ("config", "gpgpusim_config_run")):
            if raw.get(field):
                artifact_paths[name_key] = Path(raw[field])
        if raw.get("gpgpusim_config_source"):
            artifact_paths["source_config"] = Path(raw["gpgpusim_config_source"])
        if scaling.strict_nonnegative_integer(raw.get("latency"), "latency") != 20:
            errors.append("synthetic_20_cycle_shape_changed")
    else:
        errors.append("missing_or_ambiguous_raw_summary")
    artifacts = {key: scaling.file_record(path) for key, path in artifact_paths.items() if path.is_file()}
    result.update({"runner_exit": returncode, "elapsed_seconds": round(time.monotonic() - start, 3),
                   "state": "complete" if not errors else "incomplete", "errors": errors, "artifacts": artifacts,
                   "direct_io_completions": qd.get("direct_io_completions", ""),
                   "status": qd.get("status", "missing"), "completion_gap": qd.get("completion_gap", ""),
                   "storage_completion_window_miops": qd.get("storage_completion_window_miops", "")})
    scaling.write_json(output / "run.json", result)
    return result


def verify_report(path: Path, verify_current_inputs: bool = True) -> list[str]:
    errors = []
    try:
        report = json.loads(path.read_text(encoding="utf-8"))
        if report.get("schema_version") != 1 or report.get("scope") != SCOPE or report.get("state") != "complete":
            errors.append("qp_report_not_complete")
        if not report.get("source_fingerprint_unchanged"):
            errors.append("qp_inputs_changed_during_execution")
        inputs = report["inputs"]
        if report.get("input_digest") != scaling.canonical_digest(inputs):
            errors.append("qp_input_digest_mismatch")
        if verify_current_inputs and inputs != capture_inputs():
            errors.append("qp_current_inputs_mismatch")
        cases = report.get("cases", [])
        if sorted(case.get("name", "") for case in cases) != sorted(checker.CASES):
            errors.append("qp_case_coverage_mismatch")
        for case in cases:
            name = case["name"]
            if case.get("state") != "complete" or case.get("runner_exit") != 0 or case.get("errors"):
                errors.append(name + ":incomplete")
            for key in ("qd_summary", "raw_summary", "stdout", "stderr", "config", "source_config"):
                artifact = case["artifacts"][key]
                if scaling.file_record(Path(artifact["path"])) != artifact:
                    errors.append(name + ":artifact_mismatch:" + key)
            try:
                checker.check_case(Path(case["artifacts"]["qd_summary"]["path"]), checker.CASES[name])
            except (AssertionError, ValueError) as exc:
                errors.append(name + ":canonical_gate:" + str(exc))
            errors.extend(name + ":" + error for error in check_raw_summary(Path(case["artifacts"]["raw_summary"]["path"])))
    except (OSError, ValueError, KeyError, TypeError) as exc:
        errors.append("invalid_qp_report:" + str(exc))
    return errors


def main() -> int:
    if sys.argv[1:2] == ["--qd-child-synthetic"]:
        # Reuse the unchanged canonical QD CLI/summarizer. Only its delegated
        # matrix command needs the explicit historical synthetic latency; the
        # QD CLI itself has no forwarding option for this newly added setting.
        import run_gids_qd_saturation_sweep as qd
        original_build = qd.build_command
        def explicit_synthetic_command(*args, **kwargs):
            return original_build(*args, **kwargs) + [value for item in HISTORICAL_DEFAULT_OVERRIDES.items() for value in item]
        qd.build_command = explicit_synthetic_command
        sys.argv = [str(QD_RUNNER), *sys.argv[2:]]
        return qd.main()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--timeout", type=int, default=600,
                        help="per-simulator wall seconds; 0 unbounded, otherwise 1..600")
    parser.add_argument("--jobs", type=int, default=3, choices=(1, 2, 3))
    parser.add_argument("--verify-report", type=Path)
    args = parser.parse_args()
    if args.verify_report:
        errors = verify_report(args.verify_report)
        print(json.dumps({"state": "PASS" if not errors else "INCOMPLETE", "errors": errors}, indent=2))
        return int(bool(errors))
    if not 0 <= args.timeout <= 600:
        parser.error("--timeout must be 0 (unbounded) or between 1 and 600 seconds")
    output = args.out_dir.resolve()
    if output.exists():
        parser.error(f"refusing to overwrite an existing output directory: {output}")
    output.mkdir(parents=True)
    inputs = capture_inputs()
    report = {"schema_version": 1, "scope": SCOPE, "storage_latency_cycles": 20,
              "state": "running", "inputs": inputs, "input_digest": scaling.canonical_digest(inputs),
              "git_commit_at_start": scaling.git_revision(), "started_at": datetime.now(timezone.utc).isoformat(),
              "source_fingerprint_unchanged": True, "cases": []}
    scaling.write_json(output / "report.json", report)
    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        futures = {pool.submit(run_case, name, output, args.timeout): name for name in checker.CASES}
        for future in as_completed(futures):
            try:
                result = future.result()
            except Exception as exc:
                result = {"name": futures[future], "state": "incomplete", "errors": [repr(exc)]}
            report["cases"].append(result)
            scaling.write_json(output / "report.json", report)
            print(json.dumps({key: value for key, value in result.items() if key not in {"artifacts", "command", "original_runner_command"}}), flush=True)
    report["source_fingerprint_unchanged"] = capture_inputs() == inputs
    report["state"] = "complete" if report["source_fingerprint_unchanged"] and all(case["state"] == "complete" for case in report["cases"]) else "incomplete"
    report["finished_at"] = datetime.now(timezone.utc).isoformat()
    scaling.write_json(output / "report.json", report)
    print(f"{report['state']}: {output / 'report.json'}", flush=True)
    return int(report["state"] != "complete")


if __name__ == "__main__":
    raise SystemExit(main())
