#!/usr/bin/env python3
"""Fail-closed regression tests; synthetic fixtures are never calibration data."""

from __future__ import annotations

import contextlib
import csv
import importlib.util
import io
import json
import sys
import tempfile
import types
import unittest
from dataclasses import asdict
from pathlib import Path
from unittest.mock import patch


SCRIPTS = Path(__file__).resolve().parent


def load(name: str, filename: str):
    spec = importlib.util.spec_from_file_location(name, SCRIPTS / filename)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


gate = load("test_acceptance_gate", "check_stage1_acceptance.py")
runner = load("test_acceptance_runner", "run_stage1_ssd_scaling_matrix.py")


class FullCoverageTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        manifest_path = SCRIPTS.parent / "calibration" / "stage1_ssd_scaling_manifest.json"
        cls.rows = runner.build_plan(runner.load_manifest(manifest_path))

    def setUp(self):
        self.records = []
        for row in self.rows:
            record = {name: str(value) for name, value in asdict(row).items()}
            record.update(request_scale_divisor="1", simulated_logical_requests=str(row.logical_requests))
            self.records.append(record)

    def errors(self):
        return gate.check_full_plan_records(self.records, self.rows, "fixture")

    def test_complete_canonical_plan(self):
        self.assertEqual(len(self.rows), 108)
        self.assertEqual(self.errors(), [])

    def test_missing_row_is_not_full_coverage(self):
        self.records.pop()
        self.assertIn("missing 1 required rows", " ".join(self.errors()))

    def test_duplicate_does_not_substitute_for_missing_row(self):
        self.records[-1] = self.records[0].copy()
        errors = " ".join(self.errors())
        self.assertIn("missing 1", errors)
        self.assertIn("duplicate rows", errors)

    def test_unknown_row_rejected(self):
        self.records.append({"row_id": "unplanned"})
        self.assertIn("unexpected rows", " ".join(self.errors()))

    def test_scaled_smoke_cannot_satisfy_exit(self):
        self.records[0]["request_scale_divisor"] = "1024"
        self.assertIn("scaled smoke", " ".join(self.errors()))

    def test_short_workload_cannot_satisfy_exit(self):
        self.records[0]["simulated_logical_requests"] = "1"
        self.assertIn("full logical workload", " ".join(self.errors()))

    def test_fractional_request_count_is_not_rounded(self):
        self.records[0]["simulated_logical_requests"] = "262144.5"
        self.assertIn("invalid integer", " ".join(self.errors()))

    def test_changed_frozen_queue_setting_rejected(self):
        self.records[0]["sq_depth"] = "4096"
        self.assertIn("sq_depth", " ".join(self.errors()))

    def test_projection_cannot_be_relabelled_as_measurement(self):
        projection = next(record for record in self.records if record["provenance"] == "linear_projection")
        projection["provenance"] = "measured_anchor"
        self.assertIn("provenance", " ".join(self.errors()))

    def test_missing_and_nonfinite_values_rejected(self):
        for value in (None, "", "NaN", "Infinity", "not-a-number"):
            with self.subTest(value=value), self.assertRaises(AssertionError):
                gate.exact_integer({"counter": value}, "counter")


class TerminalEvidenceTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix="stage1-acceptance-test-")
        self.addCleanup(self.temporary.cleanup)
        self.stdout = Path(self.temporary.name) / "stdout.log"
        self.stdout.write_text("GPGPU-Sim: *** exit detected ***\n", encoding="utf-8")
        self.summary = {
            "status": "OK", "exit_code": "0", "timed_out": "0", "max_cycle_hit": "0",
            "gids_completion_drain_limit_hit": "0", "summary_recovered_from_logs": "0",
            "final_sim_stats_present": "1", "backend_runtime_stats_present": "1",
            "gids_runtime_stats_present": "1", "stdout": str(self.stdout),
            "gids_total_control_memory_requests": "34481",
            "gids_total_control_native_completions": "34481",
        }

    def test_clean_terminal_evidence(self):
        gate.require_completed_run(self.summary)

    def test_bounded_and_failed_statuses_rejected(self):
        for status in ("MAX_CYCLE_OK", "TIMEBOX_OK", "CRASH", "", "BACKEND_STARTED_NO_KERNEL"):
            with self.subTest(status=status), self.assertRaises(AssertionError):
                gate.require_completed_run({**self.summary, "status": status})

    def test_missing_zero_field_is_not_assumed_zero(self):
        del self.summary["timed_out"]
        with self.assertRaisesRegex(AssertionError, "timed_out"):
            gate.require_completed_run(self.summary)

    def test_recovered_log_cannot_establish_original_exit_code(self):
        self.summary["summary_recovered_from_logs"] = "1"
        with self.assertRaisesRegex(AssertionError, "summary_recovered"):
            gate.require_completed_run(self.summary)

    def test_missing_terminal_marker_rejected(self):
        self.stdout.write_text("kernel launched\n", encoding="utf-8")
        with self.assertRaisesRegex(AssertionError, "normal exit marker"):
            gate.require_completed_run(self.summary)

    def test_bounded_log_rejected_even_if_csv_says_ok(self):
        self.stdout.write_text(
            "break due to reaching the maximum cycles\nGPGPU-Sim: *** exit detected ***\n",
            encoding="utf-8",
        )
        with self.assertRaisesRegex(AssertionError, "bounded execution"):
            gate.require_completed_run(self.summary)

    def test_missing_final_stats_rejected(self):
        self.summary["gids_runtime_stats_present"] = "0"
        with self.assertRaisesRegex(AssertionError, "missing final statistics"):
            gate.require_completed_run(self.summary)

    def test_control_native_event_loss_rejected(self):
        self.summary["gids_total_control_native_completions"] = "34480"
        with self.assertRaisesRegex(AssertionError, "conservation mismatch"):
            gate.require_completed_run(self.summary)

    def test_control_native_event_duplication_rejected(self):
        self.summary["gids_total_control_native_completions"] = "34482"
        with self.assertRaisesRegex(AssertionError, "conservation mismatch"):
            gate.require_completed_run(self.summary)

    def test_missing_control_native_counter_rejected(self):
        del self.summary["gids_total_control_native_completions"]
        with self.assertRaisesRegex(AssertionError, "control_native_completions"):
            gate.require_completed_run(self.summary)

    def test_negative_control_counters_cannot_conserve(self):
        self.summary["gids_total_control_memory_requests"] = "-1"
        self.summary["gids_total_control_native_completions"] = "-1"
        with self.assertRaisesRegex(AssertionError, "conservation mismatch"):
            gate.require_completed_run(self.summary)


class CsvEvidenceTests(unittest.TestCase):
    def test_duplicate_header_and_short_rows_rejected(self):
        with tempfile.TemporaryDirectory(prefix="stage1-acceptance-csv-") as temporary:
            path = Path(temporary) / "summary.csv"
            for content in ("status,status\nOK,OK\n", "status,count\nOK\n", ""):
                with self.subTest(content=content):
                    path.write_text(content, encoding="utf-8")
                    with self.assertRaises(AssertionError):
                        gate.read_csv(path)


class IntegratedArtifactTests(unittest.TestCase):
    """Test gate orchestration independently of the separately tested SSD semantics."""

    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix="stage1-acceptance-artifacts-")
        self.addCleanup(self.temporary.cleanup)
        self.results = Path(self.temporary.name)
        self.root = SCRIPTS.parents[1]
        manifest_path = SCRIPTS.parent / "calibration" / "stage1_ssd_scaling_manifest.json"
        manifest = runner.load_manifest(manifest_path)
        self.row = runner.build_plan(manifest)[0]
        row_dir = self.results / "rows" / self.row.row_id
        row_dir.mkdir(parents=True)
        command = runner.runner_command(self.row, manifest, manifest_path, row_dir, 1,
                                        100000000, 100000000, 3600)
        self.plan = runner.plan_record(self.row, command, 1)
        stdout_path = row_dir / "stdout.log"
        stdout_path.write_text("GPGPU-Sim: *** exit detected ***\n", encoding="utf-8")
        self.raw_summary = {
            "status": "OK", "exit_code": "0", "timed_out": "0", "max_cycle_hit": "0",
            "gids_completion_drain_limit_hit": "0", "summary_recovered_from_logs": "0",
            "final_sim_stats_present": "1", "backend_runtime_stats_present": "1",
            "gids_runtime_stats_present": "1", "stdout": str(stdout_path),
            "gids_total_control_memory_requests": "34481",
            "gids_total_control_native_completions": "34481",
        }
        self.aggregate = {**self.plan, "runner_exit": "0", "semantic_check": "ok",
                          "status": "OK", "exit_code": "0"}
        self.provenance_errors = []
        self.semantic_result = "ok"
        self.fake_runner = types.SimpleNamespace(
            load_manifest=lambda _: manifest,
            build_plan=lambda _: [self.row],
            validate_manifest=lambda *_: [], validate_plan=lambda *_: [],
            runner_command=runner.runner_command,
            verify_row_provenance=lambda *_, **__: self.provenance_errors,
            extract_per_device_ssd_stats=lambda _: {},
            semantic_check=lambda *_: self.semantic_result,
            SUMMARY_COLUMNS=("status", "exit_code"),
        )
        plan_checker = load("test_acceptance_plan_checker", "check_stage1_ssd_scaling_plan.py")
        self.module_patch = patch.object(
            gate, "load_module",
            side_effect=lambda _path, name: self.fake_runner if name == "acceptance_ssd_runner" else plan_checker,
        )
        self.module_patch.start()
        self.addCleanup(self.module_patch.stop)
        self.run_gate_patch = patch.object(gate, "run_gate", return_value="PASS: fixture plan")
        self.run_gate_patch.start()
        self.addCleanup(self.run_gate_patch.stop)
        self.model_patch = patch.object(gate, "check_ssd_model_regression", return_value=[])
        self.model_patch.start()
        self.addCleanup(self.model_patch.stop)
        self.adversarial_patch = patch.object(gate, "check_adversarial_report", return_value=[])
        self.adversarial_check = self.adversarial_patch.start()
        self.addCleanup(self.adversarial_patch.stop)
        self.qp_patch = patch.object(gate, "check_current_qp_report", return_value=[])
        self.qp_check = self.qp_patch.start()
        self.addCleanup(self.qp_patch.stop)

    @staticmethod
    def write_csv(path, record):
        with path.open("w", newline="", encoding="utf-8") as output:
            writer = csv.DictWriter(output, fieldnames=list(record))
            writer.writeheader()
            writer.writerow(record)

    def errors(self):
        self.write_csv(self.results / "plan.csv", self.plan)
        self.write_csv(self.results / "aggregate_summary.csv", self.aggregate)
        self.write_csv(self.results / "rows" / self.row.row_id / "summary.csv", self.raw_summary)
        return gate.check_integrated_campaign(self.root, self.results)

    def test_consistent_artifacts_pass_orchestration(self):
        self.assertEqual(self.errors(), [])

    def test_failed_runner_is_not_masked_by_ok_summary(self):
        self.aggregate["runner_exit"] = "1"
        self.assertIn("matrix runner failed", " ".join(self.errors()))

    def test_changed_actual_command_is_rejected(self):
        for record in (self.plan, self.aggregate):
            record["command"] = record["command"].replace("--gids-num-queues 128", "--gids-num-queues 64")
        self.assertIn("canonical frozen row", " ".join(self.errors()))

    def test_missing_provenance_rejected(self):
        self.provenance_errors.append("missing provenance file")
        self.assertIn("provenance", " ".join(self.errors()))

    def test_raw_semantics_recomputed_not_trusted_from_aggregate(self):
        self.semantic_result = "exact_request_count_mismatch"
        self.assertIn("exact_request_count_mismatch", " ".join(self.errors()))

    def test_aggregate_stats_must_match_raw_summary(self):
        self.aggregate["status"] = "MAX_CYCLE_OK"
        self.assertIn("aggregate/raw summary mismatch", " ".join(self.errors()))

    def test_missing_regressions_are_collected_independently(self):
        self.adversarial_check.return_value = ["missing adversarial proof"]
        self.qp_check.return_value = ["missing fresh QP proof"]
        self.assertEqual(self.errors(), ["missing adversarial proof", "missing fresh QP proof"])


class CurrentRegressionReportTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix="stage1-current-regression-")
        self.addCleanup(self.temporary.cleanup)
        self.directory = Path(self.temporary.name)
        self.root = SCRIPTS.parents[1]
        self.report_path = self.directory / "report.json"
        self.cases = tuple({"name": f"case{n}", "mode": "direct_raw", "controller_depth": n + 1}
                           for n in range(4))
        self.command_for = lambda case, row_dir, timeout: ["python", "fixture_runner.py", "--timeout", str(timeout),
                                                         "--case", case["name"], "--out-dir", str(row_dir)]
        self.report = {"schema_version": 1, "status": "PASS", "errors": [],
                       "requested_cases": sorted(case["name"] for case in self.cases),
                       "source_sha256": {"fixture_binary": "current"}, "cases": []}
        for case in self.cases:
            row_dir = self.directory / case["name"]
            row_dir.mkdir()
            stdout = row_dir / "stdout.log"
            stdout.write_text("GPGPU-Sim: *** exit detected ***\n", encoding="utf-8")
            summary = {
                "status": "OK", "exit_code": "0", "timed_out": "0", "max_cycle_hit": "0",
                "gids_completion_drain_limit_hit": "0", "summary_recovered_from_logs": "0",
                "final_sim_stats_present": "1", "backend_runtime_stats_present": "1",
                "gids_runtime_stats_present": "1", "stdout": str(stdout),
                "gids_total_control_memory_requests": "100", "gids_total_control_native_completions": "100",
            }
            summary_path = row_dir / "summary.csv"
            IntegratedArtifactTests.write_csv(summary_path, summary)
            self.report["cases"].append({**case, "status": "PASS", "returncode": 0,
                "argv": self.command_for(case, row_dir, 300), "summary": str(summary_path),
                "summary_sha256": gate.sha256(summary_path), "metrics": {"exact_requests": 32},
                "control_checker": {"returncode": 0, "output": "PASS: control"}})
        self.module = types.SimpleNamespace(
            CASES=self.cases, hashes=lambda: {"fixture_binary": "current"}, command_for=self.command_for,
            validate=lambda *_: {"exact_requests": 32}, CONTROL_CHECKER=Path("fixture_checker.py"),
        )
        self.module_patch = patch.object(gate, "load_module", return_value=self.module)
        self.module_patch.start()
        self.addCleanup(self.module_patch.stop)
        self.run_patch = patch.object(gate, "run_gate", return_value="PASS: fixture control")
        self.run_patch.start()
        self.addCleanup(self.run_patch.stop)

    def errors(self):
        self.report_path.write_text(json.dumps(self.report), encoding="utf-8")
        return gate.check_adversarial_report(self.root, self.report_path)

    def test_all_current_adversarial_cases_pass(self):
        self.assertEqual(self.errors(), [])

    def test_partial_case_report_rejected(self):
        self.report["cases"].pop()
        self.assertIn("all four unique", " ".join(self.errors()))

    def test_old_binary_report_rejected(self):
        self.report["source_sha256"]["fixture_binary"] = "old"
        self.assertIn("provenance changed", " ".join(self.errors()))

    def test_changed_summary_rejected(self):
        self.report["cases"][0]["summary_sha256"] = "wrong"
        self.assertIn("summary artifact changed", " ".join(self.errors()))

    def test_changed_stress_command_rejected(self):
        self.report["cases"][0]["argv"] += ["--modified-factor", "1"]
        self.assertIn("command changed", " ".join(self.errors()))

    def test_raw_metrics_are_recomputed(self):
        self.report["cases"][0]["metrics"] = {"exact_requests": 31}
        self.assertIn("raw metrics differ", " ".join(self.errors()))

    def test_qp_verifier_requires_current_inputs(self):
        self.report_path.write_text("{}", encoding="utf-8")
        verifier = unittest.mock.Mock(return_value=[])
        with patch.object(gate, "load_module", return_value=types.SimpleNamespace(verify_report=verifier)):
            self.assertEqual(gate.check_current_qp_report(self.root, self.report_path), [])
        verifier.assert_called_once_with(self.report_path, verify_current_inputs=True)

    def test_missing_qp_report_rejected(self):
        errors = gate.check_current_qp_report(self.root, self.directory / "missing.json")
        self.assertIn("missing current QP64/QP128/QP256", " ".join(errors))

    def test_failed_fresh_qp_verifier_rejected(self):
        self.report_path.write_text("{}", encoding="utf-8")
        with patch.object(gate, "load_module", return_value=types.SimpleNamespace(
                verify_report=lambda *_, **__: ["QP128 exact count mismatch"])):
            self.assertIn("QP128 exact count mismatch", " ".join(gate.check_current_qp_report(self.root, self.report_path)))

    def test_qp_raw_command_count_cannot_hide_behind_correct_qd_report(self):
        summary_path = self.directory / "case0" / "summary.csv"
        summary = gate.read_csv(summary_path)[0]
        summary.update(gids_total_direct_io_completions="65536", gids_total_storage_read_requests="65536",
                       gids_total_storage_read_completions="65535")
        IntegratedArtifactTests.write_csv(summary_path, summary)
        self.report_path.write_text(json.dumps({"cases": [{
            "name": "qp64", "queue_pairs": 64, "expected_commands": 65536,
            "artifacts": {"raw_summary": {"path": str(summary_path)}},
        }]}), encoding="utf-8")
        module = types.SimpleNamespace(verify_report=lambda *_, **__: [],
                    checker=types.SimpleNamespace(CASES={"qp64": {"queue_pairs": 64, "commands": 65536}}))
        with patch.object(gate, "load_module", return_value=module):
            errors = gate.check_current_qp_report(self.root, self.report_path)
        self.assertIn("raw logical command count mismatch", " ".join(errors))


class ModelRegressionEvidenceTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix="stage1-model-evidence-")
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name) / "AccelSim2-GIDS"
        out = self.root / "gids" / "results" / "stage1_ssd_model_regression"
        out.mkdir(parents=True)
        self.report_path = out / "report.json"
        self.source = self.root.parent / "model.cc"
        self.source.write_text("fixture source\n", encoding="utf-8")
        self.log = out / "cases.log"
        self.log.write_text("PASS: one\nPASS: two\ngids_ssd_model_smoke: PASS\n", encoding="utf-8")
        self.report = {
            "schema_version": 1, "status": "PASS", "errors": [],
            "test_cases": [{"name": "one", "status": "PASS"}, {"name": "two", "status": "PASS"}],
            "required_cases": ["one", "two"],
            "source_sha256": {"model.cc": gate.sha256(self.source)},
            "git_revision": "1" * 40,
            "commands": [{"name": name, "argv": ["fixture"], "log": str(self.log),
                          "returncode": 0, "timed_out": False}
                         for name in ("configure", "build", "cases", "ctest")],
        }
        self.module_patch = patch.object(gate, "load_module", return_value=types.SimpleNamespace(
            REQUIRED_CASES=("one", "two"), SOURCE_FILES=("model.cc",)))
        self.module_patch.start()
        self.addCleanup(self.module_patch.stop)

    def errors(self):
        self.report_path.write_text(json.dumps(self.report), encoding="utf-8")
        return gate.check_ssd_model_regression(self.root)

    def test_current_source_and_named_cases_pass(self):
        self.assertEqual(self.errors(), [])

    def test_stale_source_rejected(self):
        self.source.write_text("changed source\n", encoding="utf-8")
        self.assertIn("source changed", " ".join(self.errors()))

    def test_incomplete_case_set_rejected(self):
        self.report["test_cases"].pop()
        self.assertIn("cases are missing", " ".join(self.errors()))

    def test_duplicate_case_rejected(self):
        self.report["test_cases"].append(self.report["test_cases"][0])
        self.assertIn("duplicated", " ".join(self.errors()))

    def test_missing_source_provenance_rejected(self):
        self.report["source_sha256"] = {}
        self.assertIn("source provenance", " ".join(self.errors()))

    def test_timed_out_command_rejected(self):
        self.report["commands"][2]["timed_out"] = True
        self.assertIn("command failed", " ".join(self.errors()))

    def test_raw_log_must_establish_named_case_results(self):
        self.log.write_text("gids_ssd_model_smoke: PASS\n", encoding="utf-8")
        self.assertIn("raw log", " ".join(self.errors()))


class ScopeTests(unittest.TestCase):
    def test_default_full_does_not_pass_on_baseline_only(self):
        output = io.StringIO()
        with patch.object(sys, "argv", ["check_stage1_acceptance.py"]), \
             patch.object(gate, "check_baseline", return_value=[]), \
             patch.object(gate, "check_integrated_campaign", return_value=["missing full campaign"]), \
             contextlib.redirect_stdout(output):
            self.assertEqual(gate.main(), 2)
        self.assertIn("NOT READY", output.getvalue())
        self.assertNotIn("baseline and full integrated evidence gates passed", output.getvalue())

    def test_explicit_baseline_scope_preserves_regression_command(self):
        output = io.StringIO()
        with patch.object(sys, "argv", ["check_stage1_acceptance.py", "--scope", "baseline"]), \
             patch.object(gate, "check_baseline", return_value=[]), \
             patch.object(gate, "check_integrated_campaign") as integrated, \
             contextlib.redirect_stdout(output):
            self.assertEqual(gate.main(), 0)
        integrated.assert_not_called()
        self.assertIn("does not authorize Stage 2", output.getvalue())

    def test_json_not_ready_report(self):
        with tempfile.TemporaryDirectory(prefix="stage1-acceptance-json-") as temporary:
            report_path = Path(temporary) / "report.json"
            with patch.object(sys, "argv", ["check_stage1_acceptance.py", "--scope", "integrated",
                                           "--json-report", str(report_path)]), \
                 patch.object(gate, "check_integrated_campaign", return_value=["missing full campaign"]), \
                 contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(gate.main(), 2)
            report = json.loads(report_path.read_text(encoding="utf-8"))
            self.assertEqual(report["status"], "NOT_READY")
            self.assertEqual(report["baseline"]["status"], "NOT_RUN")
            self.assertEqual(report["hardware_validation"], "NOT_ESTABLISHED_BY_THIS_GATE")


if __name__ == "__main__":
    unittest.main()
