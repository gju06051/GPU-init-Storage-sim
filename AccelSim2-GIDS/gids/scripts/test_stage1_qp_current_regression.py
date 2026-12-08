#!/usr/bin/env python3
"""Offline guards for the fresh historical-shape QP regression wrapper."""

from __future__ import annotations

from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
import json
import shlex
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import run_stage1_qp_current_regression as qp


class HistoricalShapeTests(unittest.TestCase):
    def test_historical_default_overrides_are_explicit_and_narrow(self):
        original = "python3 matrix.py --profile iodepth --timeout 14400 --out-dir /old"
        current = "python3 matrix.py --profile iodepth --timeout 600 --out-dir /new " + shlex.join(
            [value for item in qp.HISTORICAL_DEFAULT_OVERRIDES.items() for value in item])
        self.assertEqual(qp.normalized_matrix_command(original), qp.normalized_matrix_command(current))
        self.assertNotEqual(qp.normalized_matrix_command(original),
                            qp.normalized_matrix_command(current.replace("--storage-latency-cycles 20", "--storage-latency-cycles 21")))
        self.assertNotEqual(qp.normalized_matrix_command(original),
                            qp.normalized_matrix_command(current + " --queue-pairs-override 32"))

    def test_three_published_queue_shapes_do_not_mix_backends(self):
        for name, spec in qp.checker.CASES.items():
            command = qp.case_command(name, Path("/example") / name, 600)
            def option(name):
                return command[command.index(name) + 1]
            self.assertEqual(option("--queue-pairs-override"), str(spec["queue_pairs"]))
            self.assertEqual(option("--timeout"), "600")
            self.assertEqual(option("--producer-commands"), "1")
            self.assertEqual(option("--poll-async-explicit-stages"), "on")
            if spec["queue_pairs"] == 256:
                self.assertEqual(option("--gids-storage-backend-model"), "swarmio_artifact")
                self.assertEqual(option("--gids-swarmio-worker-queue-size"), "32768")
            else:
                self.assertEqual(option("--gids-storage-backend-model"), "target_ssd_envelope")

    def test_missing_partial_or_forged_digest_reports_fail(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "report.json"
            self.assertTrue(qp.verify_report(path, False))
            report = {"schema_version": 1, "scope": qp.SCOPE, "state": "running",
                      "source_fingerprint_unchanged": True, "inputs": {}, "input_digest": "wrong", "cases": []}
            path.write_text(json.dumps(report), encoding="utf-8")
            errors = qp.verify_report(path, False)
            self.assertIn("qp_report_not_complete", errors)
            self.assertIn("qp_case_coverage_mismatch", errors)
            self.assertIn("qp_input_digest_mismatch", errors)


class TimeoutTests(unittest.TestCase):
    def test_unbounded_and_positive_waits_preserve_incomplete_gate(self):
        name = next(iter(qp.checker.CASES))
        original = {"runner_command": "python matrix.py --timeout 600 --out-dir /original"}
        for timeout, expected_wait in ((0, None), (1, 31), (600, 630)):
            with self.subTest(timeout=timeout), tempfile.TemporaryDirectory() as directory:
                with patch.object(qp.subprocess, "Popen") as popen, \
                     patch.object(qp.os, "killpg") as killpg, \
                     patch.object(qp.scaling, "read_first_csv_row", return_value=original), \
                     patch.object(qp.scaling, "file_record", side_effect=lambda path: {"path": str(path)}), \
                     patch.object(qp.checker, "check_case", side_effect=AssertionError("no final statistics")):
                    popen.return_value.wait.return_value = 0
                    result = qp.run_case(name, Path(directory), timeout)
                popen.return_value.wait.assert_called_once_with(timeout=expected_wait)
                command = popen.call_args.args[0]
                self.assertEqual(command[command.index("--timeout") + 1], str(timeout))
                killpg.assert_not_called()
                self.assertEqual(result["state"], "incomplete")
                self.assertIn("canonical_gate:no final statistics", result["errors"])
                self.assertIn("missing_or_ambiguous_raw_summary", result["errors"])

    def test_positive_cleanup_timeout_still_terminates_owned_process_group(self):
        name = next(iter(qp.checker.CASES))
        original = {"runner_command": "python matrix.py --timeout 600 --out-dir /original"}
        with tempfile.TemporaryDirectory() as directory:
            with patch.object(qp.subprocess, "Popen") as popen, \
                 patch.object(qp.os, "killpg") as killpg, \
                 patch.object(qp.scaling, "read_first_csv_row", return_value=original), \
                 patch.object(qp.scaling, "file_record", side_effect=lambda path: {"path": str(path)}), \
                 patch.object(qp.checker, "check_case", side_effect=AssertionError("no final statistics")):
                popen.return_value.pid = 12345
                popen.return_value.wait.side_effect = [qp.subprocess.TimeoutExpired("runner", 31), -15]
                result = qp.run_case(name, Path(directory), 1)
            self.assertEqual([call.kwargs for call in popen.return_value.wait.call_args_list],
                             [{"timeout": 31}, {"timeout": 5}])
            killpg.assert_called_once_with(12345, qp.signal.SIGTERM)
            self.assertEqual(result["state"], "incomplete")
            self.assertIn("wrapper_cleanup_timeout", result["errors"])

    def test_cli_unbounded_runs_all_three_cases_and_default_stays_bounded(self):
        for timeout_options, expected_timeout in ((["--timeout", "0"], 0), ([], 600)):
            with self.subTest(options=timeout_options), tempfile.TemporaryDirectory() as directory:
                output = Path(directory) / "fresh"
                def incomplete(name, root, timeout):
                    return {"name": name, "state": "incomplete"}
                with patch.object(qp.sys, "argv", [str(qp.__file__), "--out-dir", str(output), *timeout_options]), \
                     patch.object(qp, "capture_inputs", return_value={}), \
                     patch.object(qp.scaling, "git_revision", return_value="test"), \
                     patch.object(qp, "run_case", side_effect=incomplete) as run_case, \
                     redirect_stdout(StringIO()):
                    self.assertEqual(qp.main(), 1)
                self.assertEqual({call.args[0] for call in run_case.call_args_list}, set(qp.checker.CASES))
                self.assertTrue(all(call.args[2] == expected_timeout for call in run_case.call_args_list))
                report = json.loads((output / "report.json").read_text())
                self.assertEqual(report["state"], "incomplete")
                self.assertEqual(len(report["cases"]), 3)

    def test_cli_rejects_negative_and_excessive_timeouts_before_creating_output(self):
        for timeout in (-1, 601):
            with self.subTest(timeout=timeout), tempfile.TemporaryDirectory() as directory:
                output = Path(directory) / "fresh"
                with patch.object(qp.sys, "argv", [str(qp.__file__), "--out-dir", str(output),
                                                   "--timeout", str(timeout)]), redirect_stderr(StringIO()):
                    with self.assertRaises(SystemExit) as raised:
                        qp.main()
                self.assertEqual(raised.exception.code, 2)
                self.assertFalse(output.exists())


if __name__ == "__main__":
    unittest.main()
