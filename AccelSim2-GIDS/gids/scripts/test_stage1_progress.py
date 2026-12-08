#!/usr/bin/env python3
"""Diagnostic progress is observable, fail-closed, and never terminal evidence."""

from __future__ import annotations

import copy
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import check_stage1_acceptance as acceptance
import run_fixed_backend_matrix as runner
import run_stage1_ssd_scaling_matrix as scaling


def record(cycle: int = 10, reason: str = "periodic") -> dict:
    partitions = []
    for number in (0, 1):
        partition = dict.fromkeys(runner.GIDS_PROGRESS_COUNTERS, number)
        partition["partition"] = number
        partitions.append(partition)
    return {"schema_version": 1, "evidence_class": "diagnostic_partial",
            "partial": True, "reason": reason, "sequence": cycle + 1,
            "cycle": cycle, "kernel_cycle": cycle, "wall_seconds": cycle / 10,
            "signal": 2 if reason == "interrupt" else 0, "partitions": partitions}


class ProgressParserTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix="gids-progress-test-")
        self.addCleanup(self.temporary.cleanup)
        self.path = Path(self.temporary.name) / "gids_progress.jsonl"

    def parse(self, *records: dict, suffix: bytes = b"") -> dict:
        self.path.write_bytes(b"".join(json.dumps(item).encode() + b"\n" for item in records) + suffix)
        return runner.extract_gids_progress_stats(self.path)

    def test_valid_partial_records_aggregate_only_last_snapshot(self):
        result = self.parse(record(0, "start"), record(20), record(30, "end"))
        self.assertEqual(result["gids_progress_status"], "partial")
        self.assertEqual(result["gids_progress_records"], 3)
        self.assertEqual(result["gids_progress_last_cycle"], 30)
        self.assertEqual(result["gids_progress_last_reason"], "end")
        self.assertEqual(result["gids_progress_partitions"], 2)
        for counter in runner.GIDS_PROGRESS_COUNTERS:
            self.assertEqual(result["gids_progress_total_" + counter], 1)
        self.assertTrue(all(key.startswith("gids_progress_") for key in result))
        self.assertEqual(set(result), set(runner.GIDS_PROGRESS_FIELDS))

    def test_interrupt_snapshot_is_partial_not_final_statistics(self):
        result = self.parse(record(20, "interrupt"))
        self.assertEqual(result["gids_progress_last_signal"], 2)
        self.assertEqual(result["gids_progress_interrupt_snapshot_present"], 1)
        self.assertEqual(result["gids_progress_partial"], 1)
        self.assertNotIn("sim_cycles", result)
        self.assertNotIn("tot_sim_cycles", result)
        self.assertNotIn("final_sim_stats_present", result)
        self.assertNotIn("gids_runtime_stats_present", result)

    def test_unknown_extra_fields_are_not_counted_as_final_metrics(self):
        snapshot = record()
        snapshot["sim_cycles"] = 900
        snapshot["partitions"][0]["future_histogram"] = [1, 2]
        result = self.parse(snapshot)
        self.assertEqual(result["gids_progress_records"], 1)
        self.assertNotIn("sim_cycles", result)
        self.assertNotIn("gids_progress_total_future_histogram", result)

    def test_missing_file_empty_file_and_disabled_are_distinct(self):
        result = runner.extract_gids_progress_stats(self.path)
        self.assertEqual(result["gids_progress_status"], "missing")
        self.assertEqual(result["gids_progress_last_cycle"], "")
        self.assertEqual(self.parse()["gids_progress_status"], "empty")
        self.parse(record())
        result = runner.extract_gids_progress_stats(self.path, "off")
        self.assertEqual(result["gids_progress_status"], "disabled")
        self.assertEqual(result["gids_progress_path"], "")
        self.assertEqual(result["gids_progress_records"], 0)

    def test_truncated_tail_preserves_only_preceding_complete_record(self):
        for suffix in (b'{"schema_version":', json.dumps(record(30)).encode()):
            result = self.parse(record(20), suffix=suffix)
            self.assertEqual(result["gids_progress_status"], "partial_truncated")
            self.assertEqual(result["gids_progress_records"], 1)
            self.assertEqual(result["gids_progress_last_cycle"], 20)
            self.assertEqual(result["gids_progress_truncated_last_line"], 1)
            self.assertEqual(result["gids_progress_errors"], 1)
        self.assertEqual(self.parse(suffix=b'{')["gids_progress_status"], "invalid_truncated")

    def test_malformed_complete_tail_is_flagged_without_poisoning_prior_snapshot(self):
        for suffix in (b"garbage\n", b"\xff\n", b"{}\n", b"null\n", b"[]\n", b"\n"):
            result = self.parse(record(), suffix=suffix)
            self.assertEqual(result["gids_progress_status"], "partial_with_errors")
            self.assertEqual(result["gids_progress_last_cycle"], 10)
            self.assertEqual(result["gids_progress_errors"], 1)

    def test_duplicate_json_keys_and_partition_ids_are_rejected(self):
        duplicate_key = json.dumps(record()).replace('"cycle": 10', '"cycle": 10, "cycle": 100')
        result = self.parse(suffix=duplicate_key.encode() + b"\n")
        self.assertEqual(result["gids_progress_status"], "invalid")
        self.assertIn("duplicate JSON key", result["gids_progress_error_detail"])
        snapshot = record()
        snapshot["partitions"][1]["partition"] = 0
        self.assertEqual(self.parse(snapshot)["gids_progress_status"], "invalid")

    def test_schema_and_required_top_level_fields_fail_closed(self):
        original = record()
        for field in ("schema_version", "evidence_class", "partial", "reason", "sequence", "cycle",
                      "kernel_cycle", "wall_seconds", "signal", "partitions"):
            snapshot = copy.deepcopy(original)
            del snapshot[field]
            self.assertEqual(self.parse(snapshot)["gids_progress_status"], "invalid", field)
        for field, bad in (("schema_version", True), ("schema_version", 2),
                           ("partial", 1), ("partial", False),
                           ("evidence_class", "final"), ("reason", "complete"),
                           ("sequence", 0), ("signal", 9), ("signal", 2),
                           ("partitions", {}), ("kernel_cycle", 11)):
            snapshot = copy.deepcopy(original)
            snapshot[field] = bad
            self.assertEqual(self.parse(snapshot)["gids_progress_status"], "invalid", field)

    def test_required_partition_fields_reject_missing_negative_bool_fractional(self):
        for field in ("partition", *runner.GIDS_PROGRESS_COUNTERS):
            for invalid in (None, "", "1", -1, 0.5, True, float("nan"), float("inf")):
                with self.subTest(field=field, invalid=invalid):
                    snapshot = record()
                    if invalid is None:
                        del snapshot["partitions"][0][field]
                    else:
                        snapshot["partitions"][0][field] = invalid
                    self.assertEqual(self.parse(snapshot)["gids_progress_status"], "invalid")

    def test_nonfinite_wall_time_and_negative_counters_are_rejected(self):
        for field in ("sequence", "cycle", "kernel_cycle", "signal", "wall_seconds"):
            for invalid in (-1, float("inf"), float("nan"), "10", True):
                snapshot = record()
                snapshot[field] = invalid
                self.assertEqual(self.parse(snapshot)["gids_progress_status"], "invalid", (field, invalid))

    def test_total_cycle_and_wall_are_monotonic_but_kernel_cycle_can_reset(self):
        result = self.parse(record(20), record(10))
        self.assertEqual(result["gids_progress_status"], "partial_with_errors")
        self.assertEqual(result["gids_progress_last_cycle"], 20)
        reset = record(30)
        reset["kernel_cycle"] = 0
        self.assertEqual(self.parse(record(20), reset)["gids_progress_records"], 2)
        reset["wall_seconds"] = 0
        self.assertEqual(self.parse(record(20), reset)["gids_progress_errors"], 1)

    def test_duplicate_and_regressing_sequences_are_rejected(self):
        for sequence in (21, 1):
            second = record(30)
            second["sequence"] = sequence
            result = self.parse(record(20), second)
            self.assertEqual(result["gids_progress_status"], "partial_with_errors")
            self.assertEqual(result["gids_progress_last_sequence"], 21)
            self.assertIn("sequence did not increase", result["gids_progress_error_detail"])

    def test_partial_snapshot_cannot_satisfy_strict_final_gates(self):
        progress = self.parse(record(262144, "end"))
        stdout = self.path.with_name("stdout.log")
        stdout.write_text("GPGPU-Sim: *** exit detected ***\n", encoding="utf-8")
        summary = {"status": "OK", "exit_code": "0", "timed_out": "0", "max_cycle_hit": "0",
                   "gids_completion_drain_limit_hit": "0", "summary_recovered_from_logs": "0",
                   "final_sim_stats_present": "0", "backend_runtime_stats_present": "0",
                   "gids_runtime_stats_present": "0", "stdout": str(stdout), **progress}
        with self.assertRaisesRegex(AssertionError, "missing final statistics"):
            acceptance.require_completed_run(summary)
        plan_row = scaling.build_plan(scaling.load_manifest(scaling.DEFAULT_MANIFEST))[0]
        self.assertNotEqual(scaling.semantic_check(plan_row, summary), "ok")


class RunnerProgressIntegrationTests(unittest.TestCase):
    def test_environment_is_owned_by_cli_and_non_gids_disables_inherited_values(self):
        directory = Path("/tmp/path with spaces")
        enabled = runner.progress_environment(directory, "gids", "on", 0)
        self.assertIn("export GIDS_PROGRESS_FILE='/tmp/path with spaces/gids_progress.jsonl'", enabled)
        self.assertIn("export GIDS_PROGRESS_INTERVAL_MS=0", enabled)
        for backend, mode in (("gids", "off"), ("native", "on"), ("fixed", "on")):
            self.assertEqual(runner.progress_environment(directory, backend, mode, 10000),
                             "unset GIDS_PROGRESS_FILE\nunset GIDS_PROGRESS_INTERVAL_MS\n"
                             "unset GIDS_PROGRESS_INTERVAL_CYCLES")
        for invalid in (-1, 0.5, True, "1"):
            with self.assertRaises(ValueError):
                runner.progress_environment(directory, "gids", "on", invalid)

    def test_cli_rejects_negative_interval_and_reserved_extra_env(self):
        for flags in (("--gids-progress-interval-ms", "-1"),
                      ("--extra-env", "GIDS_PROGRESS_FILE=/tmp/foreign.jsonl"),
                      ("--extra-env", "GIDS_PROGRESS_INTERVAL_MS=1")):
            result = subprocess.run([sys.executable, str(Path(runner.__file__)),
                                     "--list-benchmarks", *flags], capture_output=True, text=True)
            self.assertEqual(result.returncode, 2, result.stderr)
            self.assertIn("progress", result.stderr)

    def test_timeout_collects_partial_without_final_stats_and_preserves_kill_grace(self):
        with tempfile.TemporaryDirectory(prefix="gids-runner-progress-") as temporary:
            directory = Path(temporary)
            config = directory / "source.config"
            config.write_text("-gpgpu_clock_domains 1410:1410:1410:1512\n", encoding="utf-8")
            seen = []

            def run_process(command, *, cwd, stdout, stderr, check):
                seen.append(command[-1])
                stdout.write("GIDS backend enabled: partition=0 qdepth=1024\n"
                             "GPGPU-Sim PTX: cudaLaunch\n")
                (Path(cwd) / "gids_progress.jsonl").write_text(
                    json.dumps(record(100, "interrupt")) + "\n", encoding="utf-8")
                return SimpleNamespace(returncode=124)

            with patch.object(runner, "benchmark_command", return_value=("/bin/true",)), \
                 patch.object(runner.subprocess, "run", side_effect=run_process):
                row = runner.run_one(
                    bench=runner.Benchmark("fixture", "fixture", ("/bin/true",)),
                    latency=20, queue_limit=1024, max_cycle=1000000,
                    completion_driven_gids_drain="on", gids_completion_drain_max_extra_cycle=1000000,
                    timeout_s=1, timeout_signal="INT", out_dir=directory / "runs",
                    gpgpusim_config=config, l2_cache_config="", config_override_files=(),
                    backend="gids", config_variant="canonical", config_overrides=(),
                    gpgpusim_host_timing="off", core_granularity_profile="off",
                    gids_base_backend="native", gids_env=("export GIDS_PROGRESS_FILE=/tmp/wrong",),
                    gids_storage_window_file="", gids_storage_queue_depth_setting="0",
                    gids_sq_depth_setting="1024", gids_cq_depth_setting="1024",
                    gids_cid_count_setting="1024", gids_control_addr_layout="legacy",
                    gids_swarmio_worker_queue_size_setting="1024", summarize_only=False,
                    gids_progress="on", gids_progress_interval_ms=7,
                )
            self.assertIn("timeout --signal=INT --kill-after=5s 1s", seen[0])
            self.assertGreater(seen[0].rfind("export GIDS_PROGRESS_FILE="),
                               seen[0].find("export GIDS_PROGRESS_FILE=/tmp/wrong"))
            self.assertEqual(row["gids_progress_records"], 1)
            self.assertEqual(row["gids_progress_last_cycle"], 100)
            self.assertEqual(row["gids_progress_interval_ms"], 7)
            self.assertEqual(row["gids_progress_interrupt_snapshot_present"], 1)
            self.assertEqual(row["status"], "TIMEBOX_OK")
            self.assertEqual(row["timed_out"], 1)
            self.assertEqual(row["timebox_missing_final_stats"], 1)
            self.assertEqual(row["final_sim_stats_present"], 0)
            self.assertEqual(row["gids_runtime_stats_present"], 0)
            self.assertEqual(row["sim_cycles"], "")
            self.assertEqual(row["tot_sim_cycles"], "")


if __name__ == "__main__":
    unittest.main()
