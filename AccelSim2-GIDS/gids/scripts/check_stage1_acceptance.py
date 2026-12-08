#!/usr/bin/env python3
"""Separate retained baseline regressions from the full Stage-1 evidence exit.

The default is fail-closed: old fixed-latency/SwarmIO baseline evidence alone
cannot establish that the new per-device SSD campaign is complete.  Bounded
smokes and scaled-down requests are useful tests, but are not full calibration
evidence.  Even a complete campaign is not independent hardware validation.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.util
import json
import re
import shlex
import subprocess
import sys
from collections import Counter
from dataclasses import asdict
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any


def read_csv(path: Path) -> list[dict[str, str]]:
    if not path.is_file():
        raise AssertionError(f"missing evidence: {path}")
    with path.open(newline="", encoding="utf-8") as source:
        reader = csv.DictReader(source)
        headers = reader.fieldnames or []
        if not headers or len(headers) != len(set(headers)):
            raise AssertionError(f"{path}: empty or duplicate CSV header")
        rows = list(reader)
    if any(None in row or None in row.values() for row in rows):
        raise AssertionError(f"{path}: malformed CSV row")
    return rows


def exact_integer(record: dict[str, Any], name: str) -> int:
    value = record.get(name)
    try:
        number = Decimal(str(value))
    except InvalidOperation as exc:
        raise AssertionError(f"missing/invalid integer {name}: {value!r}") from exc
    if not number.is_finite() or number != number.to_integral_value():
        raise AssertionError(f"missing/invalid integer {name}: {value!r}")
    return int(number)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_module(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise AssertionError(f"cannot import {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def check_full_plan_records(
    records: list[dict[str, str]], expected_rows: list[Any], label: str
) -> list[str]:
    """Reject subset, duplicate, stale, or smoke plans before inspecting results."""
    errors: list[str] = []
    expected = {row.row_id: row for row in expected_rows}
    counts = Counter(record.get("row_id", "") for record in records)
    missing = sorted(set(expected) - counts.keys())
    extra = sorted(counts.keys() - set(expected))
    duplicate = sorted(row_id for row_id, count in counts.items() if count != 1)
    if missing:
        errors.append(f"{label}: missing {len(missing)} required rows: {', '.join(missing[:3])}")
    if extra:
        errors.append(f"{label}: unexpected rows: {', '.join(extra[:3])}")
    if duplicate:
        errors.append(f"{label}: duplicate rows: {', '.join(duplicate[:3])}")
    for record in records:
        row_id = record.get("row_id", "")
        if row_id not in expected:
            continue
        row = expected[row_id]
        try:
            for name, value in asdict(row).items():
                actual = record.get(name)
                if isinstance(value, int):
                    matches = exact_integer(record, name) == value
                elif isinstance(value, float):
                    try:
                        matches = Decimal(str(actual)) == Decimal(str(value))
                    except InvalidOperation:
                        matches = False
                else:
                    matches = actual == value
                if not matches:
                    raise AssertionError(f"{name}={actual!r}, expected {value!r}")
            if exact_integer(record, "request_scale_divisor") != 1:
                raise AssertionError("scaled smoke requests cannot satisfy full exit")
            if exact_integer(record, "simulated_logical_requests") != row.logical_requests:
                raise AssertionError("simulated workload does not equal full logical workload")
        except AssertionError as exc:
            errors.append(f"{label}/{row_id}: {exc}")
    return errors


def require_completed_run(summary: dict[str, str]) -> None:
    """Do not accept MAX_CYCLE_OK/TIMEBOX_OK or missing terminal evidence."""
    if summary.get("status") != "OK":
        raise AssertionError(f"run did not finish normally: {summary.get('status')!r}")
    for name in (
        "exit_code", "timed_out", "max_cycle_hit", "gids_completion_drain_limit_hit",
        "summary_recovered_from_logs",
    ):
        if exact_integer(summary, name) != 0:
            raise AssertionError(f"run completion flag is not clean: {name}")
    for name in (
        "final_sim_stats_present", "backend_runtime_stats_present", "gids_runtime_stats_present",
    ):
        if exact_integer(summary, name) != 1:
            raise AssertionError(f"missing final statistics: {name}")
    control_requests = exact_integer(summary, "gids_total_control_memory_requests")
    control_completions = exact_integer(summary, "gids_total_control_native_completions")
    if min(control_requests, control_completions) < 0 or control_requests != control_completions:
        raise AssertionError("control native request/completion conservation mismatch")
    stdout_path = Path(summary.get("stdout", ""))
    if not stdout_path.is_file():
        raise AssertionError("missing simulator stdout log")
    stdout = stdout_path.read_text(encoding="utf-8", errors="replace")
    if "GPGPU-Sim: *** exit detected ***" not in stdout:
        raise AssertionError("simulator stdout has no normal exit marker")
    if "break due to reaching the maximum cycles" in stdout:
        raise AssertionError("simulator stdout reports bounded execution")


def check_ssd_model_regression(root: Path) -> list[str]:
    """Require current, named production-model tests; old smoke markers are not enough."""
    report_path = root / "gids" / "results" / "stage1_ssd_model_regression" / "report.json"
    try:
        regression = load_module(
            root / "gids" / "scripts" / "run_gids_ssd_model_regression.py",
            "acceptance_ssd_model_regression",
        )
        report = json.loads(report_path.read_text(encoding="utf-8"))
        if report.get("schema_version") != 1 or report.get("status") != "PASS":
            raise AssertionError("missing/failed model regression status")
        if report.get("errors") != []:
            raise AssertionError("model regression errors are nonempty or missing")
        required = sorted(regression.REQUIRED_CASES)
        cases = report.get("test_cases", [])
        if sorted(case.get("name", "") for case in cases) != required:
            raise AssertionError("model regression cases are missing, duplicated, or unexpected")
        if any(case.get("status") != "PASS" for case in cases):
            raise AssertionError("model regression case failed")
        if sorted(report.get("required_cases", [])) != required:
            raise AssertionError("model regression required-case contract changed")
        hashes = report.get("source_sha256", {})
        if set(hashes) != set(regression.SOURCE_FILES):
            raise AssertionError("model regression source provenance is incomplete")
        for name, digest in hashes.items():
            if sha256(root.parent / name) != digest:
                raise AssertionError(f"model regression source changed: {name}")
        if not re.fullmatch(r"[0-9a-f]{40}", report.get("git_revision", "")):
            raise AssertionError("model regression git provenance is missing")
        commands = report.get("commands", [])
        if [command.get("name") for command in commands] != ["configure", "build", "cases", "ctest"]:
            raise AssertionError("model regression build/test command evidence is incomplete")
        for command in commands:
            if command.get("returncode") != 0 or command.get("timed_out") is not False:
                raise AssertionError(f"model regression command failed: {command.get('name')}")
            if not command.get("argv") or not Path(command.get("log", "")).is_file():
                raise AssertionError("model regression command/log provenance is missing")
        output = Path(commands[2]["log"]).read_text(encoding="utf-8", errors="replace")
        logged = re.findall(r"^(PASS|FAIL): ([a-z0-9_]+)$", output, re.MULTILINE)
        if (sorted(name for _, name in logged) != required
                or any(status != "PASS" for status, _ in logged)
                or "gids_ssd_model_smoke: PASS" not in output):
            raise AssertionError("model regression raw log does not establish all named cases")
    except (AssertionError, OSError, ValueError, KeyError, TypeError) as exc:
        return [f"SSD model regression: {exc}"]
    return []


def check_adversarial_report(root: Path, report_path: Path | None = None) -> list[str]:
    """Recheck current-code finite-admission/tail stress, including raw artifacts."""
    report_path = report_path or root / "gids/results/stage1_integrated_adversarial/report.json"
    try:
        report = json.loads(report_path.read_text(encoding="utf-8"))
        regression = load_module(root / "gids/scripts/run_stage1_integrated_adversarial.py",
                                 "acceptance_integrated_adversarial")
        if (report.get("schema_version") != 1 or report.get("status") != "PASS"
                or report.get("errors") != []):
            raise AssertionError("missing/failed adversarial report status")
        expected = {case["name"]: case for case in regression.CASES}
        cases = report.get("cases", [])
        if (report.get("requested_cases") != sorted(expected)
                or sorted(case.get("name", "") for case in cases) != sorted(expected)):
            raise AssertionError("all four unique adversarial cases are required")
        if report.get("source_sha256") != regression.hashes():
            raise AssertionError("adversarial source/config/binary provenance changed or is incomplete")
        for record in cases:
            case = expected[record["name"]]
            if (record.get("status") != "PASS" or record.get("returncode") != 0
                    or any(record.get(key) != value for key, value in case.items())):
                raise AssertionError(f"adversarial case did not pass its exact shape: {case['name']}")
            row_dir = report_path.parent / case["name"]
            summary_path = row_dir / "summary.csv"
            if (record.get("summary") != str(summary_path)
                    or record.get("summary_sha256") != sha256(summary_path)):
                raise AssertionError(f"adversarial summary artifact changed: {case['name']}")
            command = record.get("argv", [])
            timeout = int(command[command.index("--timeout") + 1])
            if timeout <= 0 or command != regression.command_for(case, row_dir, timeout):
                raise AssertionError(f"adversarial command changed: {case['name']}")
            rows = read_csv(summary_path)
            if len(rows) != 1:
                raise AssertionError("adversarial summary must contain exactly one row")
            require_completed_run(rows[0])
            if record.get("metrics") != regression.validate(case, summary_path):
                raise AssertionError(f"adversarial raw metrics differ from report: {case['name']}")
            control = record.get("control_checker", {})
            if control.get("returncode") != 0 or "PASS:" not in control.get("output", ""):
                raise AssertionError(f"adversarial finite-control checker failed: {case['name']}")
            run_gate("adversarial finite control", [sys.executable, str(regression.CONTROL_CHECKER),
                     str(summary_path), "--depth", "2"], root)
    except (AssertionError, OSError, ValueError, KeyError, TypeError, IndexError) as exc:
        return [f"Integrated adversarial regression ({report_path}): {exc}"]
    return []


def check_current_qp_report(root: Path, report_path: Path | None = None) -> list[str]:
    """Old QP drains remain baselines; full exit also needs current source/binary evidence."""
    report_path = report_path or root / "gids/results/stage1_qp_current_regression/report.json"
    try:
        if not report_path.is_file():
            raise AssertionError(f"missing current QP64/QP128/QP256 report: {report_path}")
        regression = load_module(root / "gids/scripts/run_stage1_qp_current_regression.py",
                                 "acceptance_current_qp_regression")
        failures = regression.verify_report(report_path, verify_current_inputs=True)
        if failures:
            raise AssertionError("; ".join(failures))
        report = json.loads(report_path.read_text(encoding="utf-8"))
        for case in report.get("cases", []):
            spec = regression.checker.CASES[case["name"]]
            if (exact_integer(case, "queue_pairs") != spec["queue_pairs"]
                    or exact_integer(case, "expected_commands") != spec["commands"]):
                raise AssertionError(f"fresh QP case shape changed: {case['name']}")
            rows = read_csv(Path(case["artifacts"]["raw_summary"]["path"]))
            if len(rows) != 1:
                raise AssertionError("fresh QP raw summary must contain exactly one row")
            require_completed_run(rows[0])
            # Logical producer commands outnumber physical carrier transactions.
            for name in ("gids_total_direct_io_completions", "gids_total_storage_read_requests",
                         "gids_total_storage_read_completions"):
                if exact_integer(rows[0], name) != spec["commands"]:
                    raise AssertionError(f"{case['name']}: raw logical command count mismatch: {name}")
    except (AssertionError, OSError, ValueError, KeyError, TypeError) as exc:
        return [f"Current-code QP regression: {exc}"]
    return []


def check_integrated_campaign(
    root: Path, results: Path, *, adversarial_report: Path | None = None,
    qp_report: Path | None = None,
) -> list[str]:
    """Inspect full row artifacts, not merely an aggregate CSV's PASS column."""
    scripts = root / "gids" / "scripts"
    manifest_path = root / "gids" / "calibration" / "stage1_ssd_scaling_manifest.json"
    runner = load_module(scripts / "run_stage1_ssd_scaling_matrix.py", "acceptance_ssd_runner")
    plan_checker = load_module(scripts / "check_stage1_ssd_scaling_plan.py", "acceptance_ssd_plan")
    manifest = runner.load_manifest(manifest_path)
    expected_rows = runner.build_plan(manifest)
    errors = check_ssd_model_regression(root)
    errors.extend(check_adversarial_report(root, adversarial_report))
    errors.extend(check_current_qp_report(root, qp_report))
    errors.extend(runner.validate_manifest(manifest, manifest_path))
    errors.extend(runner.validate_plan(expected_rows, manifest))
    try:
        run_gate(
            "SSD scaling frozen plan",
            [sys.executable, str(scripts / "check_stage1_ssd_scaling_plan.py"),
             "--manifest", str(manifest_path),
             "--lock", str(manifest_path.with_name("stage1_ssd_scaling_manifest.lock.json")),
             "--plan-csv", str(results / "plan.csv")],
            root,
        )
        plan = read_csv(results / "plan.csv")
        aggregate = read_csv(results / "aggregate_summary.csv")
    except (AssertionError, OSError, ValueError) as exc:
        return [*errors, str(exc)]
    errors.extend(check_full_plan_records(plan, expected_rows, "plan"))
    errors.extend(check_full_plan_records(aggregate, expected_rows, "aggregate"))
    planned = {record.get("row_id"): record for record in plan}
    actual = {record.get("row_id"): record for record in aggregate}
    for row in expected_rows:
        if row.row_id not in planned or row.row_id not in actual:
            continue
        record = actual[row.row_id]
        try:
            command = record.get("command", "")
            if not command or command != planned[row.row_id].get("command"):
                raise AssertionError("aggregate command differs from retained plan")
            options = plan_checker.command_options(command)
            budgets = []
            for option in ("--max-cycle", "--gids-completion-drain-max-extra-cycle", "--timeout"):
                values = options.get(option, ())
                if len(values) != 1:
                    raise AssertionError(f"missing/duplicate runtime option {option}")
                budgets.append(exact_integer({option: values[0]}, option))
            row_dir = results / "rows" / row.row_id
            canonical_command = runner.runner_command(
                row, manifest, manifest_path, row_dir, 1, *budgets
            )
            if options != plan_checker.command_options(shlex.join(canonical_command)):
                raise AssertionError("executed settings differ from canonical frozen row")
            if exact_integer(record, "runner_exit") != 0:
                raise AssertionError("matrix runner failed")
            if record.get("semantic_check") != "ok":
                raise AssertionError(f"runner semantic check: {record.get('semantic_check')!r}")
            provenance_errors = runner.verify_row_provenance(
                row_dir / "provenance.json", row, manifest, row.logical_requests,
                command=shlex.split(command), verify_current_inputs=True,
            )
            if provenance_errors:
                raise AssertionError("provenance: " + "; ".join(provenance_errors))
            raw_rows = read_csv(row_dir / "summary.csv")
            if len(raw_rows) != 1:
                raise AssertionError("expected exactly one raw simulator summary row")
            summary = raw_rows[0]
            require_completed_run(summary)
            summary.update(runner.extract_per_device_ssd_stats(summary))
            check = runner.semantic_check(row, summary)
            if check != "ok":
                raise AssertionError(f"raw simulator semantic check: {check}")
            for name in runner.SUMMARY_COLUMNS:
                if record.get(name) != summary.get(name, ""):
                    raise AssertionError(f"aggregate/raw summary mismatch: {name}")
        except (AssertionError, OSError, ValueError, KeyError) as exc:
            errors.append(f"{row.row_id}: {exc}")
    return errors


def run_gate(label: str, command: list[str], root: Path) -> str:
    result = subprocess.run(
        command,
        cwd=root,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        check=False,
    )
    output = result.stdout.strip()
    if result.returncode != 0:
        raise AssertionError(
            f"{label} failed with exit {result.returncode}:\n{output}"
        )
    pass_lines = [line.strip() for line in output.splitlines() if "PASS:" in line]
    if not pass_lines and label != "native HBM baseline":
        raise AssertionError(f"{label} produced no PASS marker:\n{output}")
    return pass_lines[-1] if pass_lines else "PASS: native HBM summary is clean"


def require_marker(path: Path, marker: str) -> None:
    if not path.is_file():
        raise AssertionError(f"missing Stage 1 evidence: {path}")
    text = path.read_text(encoding="utf-8", errors="replace")
    if marker not in text:
        raise AssertionError(f"{path}: missing marker {marker!r}")


def check_baseline(root: Path) -> list[tuple[str, str]]:
    scripts = root / "gids" / "scripts"
    results = root / "gids" / "results"
    python = sys.executable

    calibration = results / "stage1_calibration"
    research_calibration = results / "stage1_research_calibration"
    require_marker(
        calibration / "storage_backend_smoke.txt",
        "gids_storage_backend_smoke PASS",
    )
    require_marker(
        calibration / "queue_model_smoke.txt", "gids_queue_model_smoke PASS"
    )
    require_marker(
        calibration / "storage_array_microbench.txt",
        "gids_storage_array_microbench PASS",
    )

    gates = (
        (
            "CSV schema",
            [
                python,
                str(scripts / "check_summary_csv_schema.py"),
                str(results),
            ],
        ),
        (
            "native HBM baseline",
            [
                python,
                str(scripts / "check_summary.py"),
                str(
                    results
                    / "accelsim2_h100_native_post_retirement_smoke"
                    / "summary.csv"
                ),
                "--mode",
                "bounded",
            ],
        ),
        (
            "frozen calibration",
            [
                python,
                str(scripts / "check_stage1_calibration_freeze.py"),
                "--artifact-summary",
                str(calibration / "artifact_summary.csv"),
            ],
        ),
        (
            "artifact anchors",
            [
                python,
                str(scripts / "check_gids_artifact_calibration.py"),
                str(calibration / "artifact_summary.csv"),
            ],
        ),
        (
            "research addendum freeze",
            [
                python,
                str(scripts / "check_stage1_calibration_freeze.py"),
                "--manifest",
                str(root / "gids" / "calibration" / "stage1_research_manifest.json"),
                "--lock",
                str(
                    root
                    / "gids"
                    / "calibration"
                    / "stage1_research_manifest.lock.json"
                ),
                "--artifact-summary",
                str(research_calibration / "artifact_summary.csv"),
            ],
        ),
        (
            "research storage anchors",
            [
                python,
                str(scripts / "check_gids_artifact_calibration.py"),
                str(research_calibration / "artifact_summary.csv"),
                "--min-rows",
                "8",
                "--max-final-error-pct",
                "5",
                "--max-direct-storage-error-pct",
                "5",
            ],
        ),
        (
            "research relationship guards",
            [
                python,
                str(scripts / "check_stage1_research_guards.py"),
            ],
        ),
        (
            "component trends",
            [
                python,
                str(scripts / "check_gids_stage1_microbench.py"),
                str(calibration / "trend_summary.csv"),
            ],
        ),
        (
            "QP scaling",
            [python, str(scripts / "check_stage1_qp_scaling.py")],
        ),
        (
            "integrated statistics",
            [
                python,
                str(scripts / "check_stage1_resource_accounting.py"),
                str(results / "stage1_resource_accounting_smoke" / "summary.csv"),
            ],
        ),
        (
            "integrated serialized/MLP",
            [
                python,
                str(scripts / "check_stage1_mlp_pair.py"),
                str(results / "stage1_mlp_pair" / "summary.csv"),
            ],
        ),
        (
            "integrated compute overlap",
            [
                python,
                str(scripts / "check_stage1_compute_overlap.py"),
                str(results / "stage1_compute_overlap" / "summary.csv"),
            ],
        ),
        (
            "integrated overload",
            [
                python,
                str(scripts / "check_stage1_queue_overload.py"),
                str(results / "stage1_queue_overload" / "summary.csv"),
            ],
        ),
        (
            "small graph workloads",
            [
                python,
                str(scripts / "check_stage1_graph_workloads.py"),
                str(results / "stage1_graph_workloads" / "summary.csv"),
            ],
        ),
    )

    passed: list[tuple[str, str]] = []
    for label, command in gates:
        passed.append((label, run_gate(label, command, root)))

    return passed


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--root", type=Path, default=Path(__file__).resolve().parents[2],
    )
    parser.add_argument(
        "--scope", choices=("baseline", "integrated", "full"), default="full",
        help="Baseline is retained regression evidence only; full is the default exit gate.",
    )
    parser.add_argument(
        "--scaling-results", type=Path,
        help="Full per-device campaign directory (default: gids/results/stage1_ssd_scaling).",
    )
    parser.add_argument("--json-report", type=Path)
    parser.add_argument("--adversarial-report", type=Path,
                        help="Current-code four-case integrated stress report.json.")
    parser.add_argument("--qp-report", type=Path,
                        help="Fresh current-code QP64/QP128/QP256 regression report.json.")
    args = parser.parse_args()
    root = args.root.resolve()
    results = (args.scaling_results or root / "gids" / "results" / "stage1_ssd_scaling").resolve()
    adversarial_report = (args.adversarial_report or root / "gids/results/stage1_integrated_adversarial/report.json").resolve()
    qp_report = (args.qp_report or root / "gids/results/stage1_qp_current_regression/report.json").resolve()
    report: dict[str, Any] = {
        "schema_version": 1,
        "scope": args.scope,
        "baseline": {"status": "NOT_RUN"},
        "integrated": {"status": "NOT_RUN", "results": str(results),
                       "adversarial_report": str(adversarial_report), "qp_report": str(qp_report)},
        "hardware_validation": "NOT_ESTABLISHED_BY_THIS_GATE",
    }
    exit_code = 0
    if args.scope in {"baseline", "full"}:
        try:
            passed = check_baseline(root)
            report["baseline"] = {"status": "PASS", "gates": dict(passed)}
            print("PASS: retained Stage 1 baseline regression gates passed (not the integrated exit).")
            print("  standalone components: storage backend, queue model, cache array")
            for label, result in passed:
                print(f"  {label}: {result}")
        except (AssertionError, OSError, ValueError) as exc:
            report["baseline"] = {"status": "FAIL", "errors": [str(exc)]}
            print(f"FAIL: Stage 1 baseline regression: {exc}")
            exit_code = 1
    if args.scope in {"integrated", "full"}:
        try:
            errors = check_integrated_campaign(root, results, adversarial_report=adversarial_report,
                                              qp_report=qp_report)
        except (AssertionError, OSError, ValueError, KeyError) as exc:
            errors = [str(exc)]
        report["integrated"].update(
            status="NOT_READY" if errors else "PASS", errors=errors,
        )
        if errors:
            print(f"NOT READY: Stage 1 integrated SSD campaign exit ({len(errors)} issue(s)).")
            for error in errors[:20]:
                print(f"  {error}")
            if len(errors) > 20:
                print(f"  ... {len(errors) - 20} additional issues; use --json-report for all.")
            if exit_code == 0:
                exit_code = 2
        else:
            print("PASS: full integrated SSD campaign evidence is complete and cleanly drained.")
    if args.scope == "baseline":
        print("Stage 1 integrated exit was not evaluated; baseline PASS does not authorize Stage 2.")
    elif args.scope == "full" and exit_code == 0:
        print("PASS: Stage 1 baseline and full integrated evidence gates passed.")
        print("Independent hardware accuracy and bottleneck attribution require separate analysis.")
    report["status"] = "PASS" if exit_code == 0 else ("FAIL" if exit_code == 1 else "NOT_READY")
    if args.json_report:
        args.json_report.parent.mkdir(parents=True, exist_ok=True)
        args.json_report.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
