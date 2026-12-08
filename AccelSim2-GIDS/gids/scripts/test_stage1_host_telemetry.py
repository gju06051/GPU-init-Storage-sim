#!/usr/bin/env python3
"""Host telemetry tests with synthetic /proc and progress files; no GPU needed."""

import json
import io
import os
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import patch

import stage1_host_telemetry as telemetry


class TelemetryTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.base = Path(self.temporary.name)
        self.proc = self.base / "proc"
        self.root = self.base / "campaign"
        self.cwd = self.root / "row/raw"
        self.cwd.mkdir(parents=True)
        (self.proc / "sys/kernel/random").mkdir(parents=True)
        (self.proc / "sys/kernel/random/boot_id").write_text("test-boot\n")
        (self.proc / "uptime").write_text("1000 200\n")
        (self.proc / "meminfo").write_text("MemAvailable: 1048576 kB\n")
        self.executable = self.base / "gids_scada_random_read_proxy"
        self.executable.touch()
        self.executable.chmod(0o700)
        self.patches = [patch.object(telemetry, "PROC_ROOT", self.proc),
                        patch.object(telemetry, "SIMULATOR", self.executable)]
        for item in self.patches:
            item.start()

    def tearDown(self):
        for item in reversed(self.patches):
            item.stop()
        self.temporary.cleanup()

    def process(self, pid=123, start=1000, cpu=100, cwd=None, executable=None, state="R"):
        proc = self.proc / str(pid)
        proc.mkdir(exist_ok=True)
        fields = ["0"] * 22
        fields[0], fields[11], fields[12] = state, str(cpu), "0"
        fields[19], fields[21] = str(start), "256"
        (proc / "stat").write_text(f"{pid} (gids (name) with spaces) " + " ".join(fields))
        for name, target in (("cwd", cwd or self.cwd), ("exe", executable or self.executable)):
            link = proc / name
            if link.is_symlink():
                link.unlink()
            link.symlink_to(target)
        return proc

    def progress(self, sequence=1, cycle=100, wall=10, completed=5, path=None):
        path = path or self.cwd / "gids_progress.jsonl"
        record = {"sequence": sequence, "cycle": cycle, "kernel_cycle": cycle,
                  "wall_seconds": wall, "reason": "periodic", "signal": 0,
                  "partitions": [{"transactions_completed": completed,
                                  "storage_completions": completed + 1,
                                  "control_wait_dependency": 3}]}
        with path.open("a") as stream:
            stream.write(json.dumps(record) + "\n")
        return path

    def sample(self, previous=None, monotonic=100, simulator_executables=None):
        with patch.object(telemetry.time, "monotonic", return_value=monotonic):
            return telemetry.snapshot([self.root], previous,
                                      simulator_executables=simulator_executables)

    def extra_executable(self, name="gids_bam_api_proxy"):
        path = self.base / name
        path.touch()
        path.chmod(0o700)
        return path

    def test_scoped_identity_resources_and_matched_rates(self):
        ticks = os.sysconf("SC_CLK_TCK")
        self.process(cpu=10 * ticks)
        self.progress()
        first = self.sample()
        self.assertEqual(first["simulator_count"], 1)
        self.assertEqual(first["host"]["available_memory_mib"], 1024)
        process = first["processes"][0]
        self.assertEqual(process["identity"], "123:1000")
        self.assertEqual(process["cpu_seconds"], 10)
        self.assertGreater(process["rss_mib"], 0)
        self.assertIsNone(process["rates"]["cpu_utilization_percent"])
        self.assertEqual(process["progress"]["partition_totals"]["control_wait_dependency"], 3)
        self.process(cpu=20 * ticks)
        self.progress(sequence=2, cycle=300, wall=30, completed=15)
        second = self.sample(first, 120)
        rates = second["processes"][0]["rates"]
        self.assertEqual(rates["cpu_utilization_percent"], 50)
        self.assertEqual(rates["simulated_cycles_per_second"], 10)
        self.assertEqual(rates["transactions_completed_per_second"], 0.5)
        self.assertEqual(rates["storage_completions_per_second"], 0.5)
        json.dumps(second, allow_nan=False)

    def test_filter_exact_executable_root_boundary_uid_and_zombies(self):
        self.process()
        self.process(124, executable=self.base / "different_executable")
        sibling = self.base / "campaign-other"
        sibling.mkdir()
        self.process(125, cwd=sibling)
        self.process(126, state="Z")
        self.assertEqual(self.sample()["simulator_count"], 1)
        with patch.object(telemetry.os, "getuid", return_value=os.getuid() + 1):
            self.assertEqual(self.sample()["simulator_count"], 0)

    def test_explicit_allowlist_replaces_default_and_retains_scope(self):
        other = self.extra_executable()
        self.process()
        self.process(124, executable=other)
        sibling = self.base / "campaign-other"
        sibling.mkdir()
        self.process(125, executable=other, cwd=sibling)
        default = self.sample()
        self.assertEqual([row["pid"] for row in default["processes"]], [123])
        selected = self.sample(simulator_executables=[other])
        self.assertEqual(selected["simulator_executables"], [str(other)])
        self.assertEqual([row["pid"] for row in selected["processes"]], [124])
        self.assertEqual(selected["processes"][0]["executable"], str(other))
        both = self.sample(simulator_executables=[self.executable, other])
        self.assertEqual([row["pid"] for row in both["processes"]], [123, 124])
        with patch.object(telemetry.os, "getuid", return_value=os.getuid() + 1):
            self.assertEqual(self.sample(simulator_executables=[other])["simulator_count"], 0)

    def test_explicit_paths_are_validated_before_any_process_scan(self):
        nonexecutable = self.base / "not-executable"
        nonexecutable.touch()
        for paths in ([], [Path("relative-proxy")], [self.base / "missing"],
                      [self.base], [nonexecutable]):
            with self.subTest(paths=paths):
                with patch.object(telemetry, "_process") as process:
                    with self.assertRaises(ValueError):
                        self.sample(simulator_executables=paths)
                    process.assert_not_called()

    def test_explicit_aliases_are_canonical_exact_matches_not_prefixes(self):
        other = self.extra_executable()
        alias = self.base / "proxy-alias"
        alias.symlink_to(other)
        self.process(executable=other)
        self.process(124, executable=Path(str(other) + " (deleted)"))
        self.process(125, executable=Path(str(other) + "-different"))
        selected = self.sample(simulator_executables=[other, alias, other])
        self.assertEqual(selected["simulator_executables"], [str(other)])
        self.assertEqual([row["pid"] for row in selected["processes"]], [123])

    def test_exec_change_with_same_pid_and_start_has_no_cross_binary_rates(self):
        other = self.extra_executable()
        allowed = [self.executable, other]
        self.process()
        self.progress()
        first = self.sample(simulator_executables=allowed)
        self.process(cpu=500, executable=other)
        self.progress(sequence=2, cycle=500, wall=30, completed=20)
        second = self.sample(first, 120, simulator_executables=allowed)
        self.assertIsNone(second["processes"][0]["rates"]["cpu_utilization_percent"])
        self.assertIsNone(second["processes"][0]["rates"]["simulated_cycles_per_second"])

    def test_legacy_scada_snapshot_without_executable_remains_rate_compatible(self):
        self.process()
        self.progress()
        first = self.sample()
        del first["processes"][0]["executable"]
        self.process(cpu=500)
        self.progress(sequence=2, cycle=500, wall=30, completed=20)
        second = self.sample(first, 120)
        self.assertIsNotNone(second["processes"][0]["rates"]["cpu_utilization_percent"])

    def test_cli_supports_repeatable_scoped_executables_and_prior_json(self):
        other = self.extra_executable()
        self.process()
        self.process(124, executable=other)
        previous = self.base / "previous.json"
        previous.write_text(json.dumps(self.sample()))
        output = io.StringIO()
        with redirect_stdout(output):
            code = telemetry.main([
                "--progress-root", str(self.root), "--previous", str(previous),
                "--simulator-executable", str(self.executable),
                "--simulator-executable", str(other),
            ])
        self.assertEqual(code, 0)
        sample = json.loads(output.getvalue())
        self.assertEqual(sample["simulator_count"], 2)
        self.assertEqual(sample["acceptance_status"], "NOT_EVALUATED")
        self.assertEqual(sample["progress_roots"], [str(self.root)])

    def test_cli_defaults_to_scada_and_rejects_relative_executable(self):
        self.process()
        self.process(124, executable=self.extra_executable())
        output = io.StringIO()
        with redirect_stdout(output):
            self.assertEqual(telemetry.main(["--progress-root", str(self.root)]), 0)
        self.assertEqual(json.loads(output.getvalue())["simulator_count"], 1)
        with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as caught:
            telemetry.main(["--progress-root", str(self.root),
                            "--simulator-executable", "relative-proxy"])
        self.assertEqual(caught.exception.code, 2)

    def test_cli_rejects_invalid_previous_without_creating_output(self):
        previous = self.base / "previous.json"
        previous.write_text('{"sample_epoch": NaN}\n')
        output = io.StringIO()
        with redirect_stdout(output), redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit) as caught:
                telemetry.main(["--progress-root", str(self.root),
                                "--previous", str(previous)])
        self.assertEqual(caught.exception.code, 2)
        self.assertEqual(output.getvalue(), "")

    def test_pid_reuse_reboot_and_nonmonotonic_samples_have_no_rates(self):
        self.process()
        self.progress()
        first = self.sample()
        self.process(start=2000, cpu=500)
        self.progress(sequence=2, cycle=500, wall=30, completed=10)
        self.assertIsNone(self.sample(first, 120)["processes"][0]["rates"]["cpu_utilization_percent"])
        self.process()
        for previous, now in ((dict(first, boot_id="other-boot"), 120), (first, 90)):
            second = self.sample(previous, now)
            self.assertIsNone(second["processes"][0]["rates"]["simulated_cycles_per_second"])

    def test_new_process_has_no_aggregate_utilization_and_roots_may_be_empty(self):
        self.process()
        first = self.sample()
        self.assertIsNone(first["matched_process_rates"]["cpu_utilization_percent"])
        self.assertEqual(first["matched_process_rates"]["cpu_process_count"], 0)
        self.assertEqual(telemetry.snapshot([])["simulator_count"], 0)

    def test_malformed_progress_does_not_hide_the_running_process(self):
        self.process()
        (self.cwd / "gids_progress.jsonl").write_text('{"cycle": NaN}\n')
        result = self.sample()
        self.assertEqual(result["simulator_count"], 1)
        self.assertIn("error", result["processes"][0]["progress"])
        json.dumps(result, allow_nan=False)

    def test_stale_missing_and_decreasing_progress_are_not_zero_rates(self):
        self.process()
        path = self.progress()
        first = self.sample()
        self.assertIsNone(self.sample(first, 120)["processes"][0]["rates"]["simulated_cycles_per_second"])
        self.progress(sequence=2, cycle=50, wall=30)
        self.assertFalse(self.sample(first, 120)["processes"][0]["rates"]["progress_advanced"])
        path.unlink()
        self.assertIn("error", self.sample()["processes"][0]["progress"])

    def test_truncated_tail_retains_last_complete_record_with_bounded_read(self):
        self.process()
        path = self.cwd / "gids_progress.jsonl"
        with path.open("wb") as stream:
            stream.write(b"x" * (3 * 1024 * 1024) + b"\n")
        self.progress(path=path)
        with path.open("ab") as stream:
            stream.write(b'{"sequence":')
        progress = self.sample()["processes"][0]["progress"]
        self.assertEqual(progress["sequence"], 1)
        self.assertTrue(progress["truncated_last_line"])
        self.assertGreater(progress["bytes"], 2 * 1024 * 1024)

    def test_descendant_search_is_bounded_and_ambiguous_paths_are_rejected(self):
        self.process()
        nested = self.cwd / "child"
        nested.mkdir()
        self.progress(path=nested / "gids_progress.jsonl")
        self.assertEqual(self.sample()["processes"][0]["progress"]["sequence"], 1)
        other = self.cwd / "other"
        other.mkdir()
        self.progress(path=other / "gids_progress.jsonl")
        self.assertEqual(self.sample()["processes"][0]["progress"]["error"], "multiple progress sidecars")
        with patch.object(telemetry, "MAX_SEARCH_ENTRIES", 0):
            self.assertIn("limit", self.sample()["processes"][0]["progress"]["error"])

    def test_proc_disappearance_and_malformed_stats_do_not_abort_sample(self):
        self.process()
        bad = self.process(124)
        (bad / "stat").write_text("incomplete")
        gone = self.process(125)
        (gone / "exe").unlink()
        result = self.sample()
        self.assertEqual(result["simulator_count"], 1)
        self.assertEqual(result["process_scan_errors"], 2)


if __name__ == "__main__":
    unittest.main()
