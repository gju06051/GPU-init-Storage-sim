"""Fail-closed tests for observation / control-host same-binary equivalence."""

from pathlib import Path
import shlex
import unittest
from unittest.mock import patch

import run_stage1_control_equivalence as harness


class ControlEquivalenceTests(unittest.TestCase):
    def setUp(self):
        self.case = harness.CASES["direct_qd4"]
        self.row = {name: "0" for name in harness.ZERO_FIELDS}
        self.row.update({name: "1" for name in harness.ONE_FIELDS})
        self.row.update({
            "status": "OK", "sim_cycles": "1000", "tot_sim_cycles": "1000",
            "gids_total_control_memory_requests": "500", "gids_total_control_native_completions": "500",
            "gids_total_dram_cache_requests": "0", "gids_total_dram_cache_native_completions": "0",
            "gids_total_cache_slot_ref_acquires": "0", "gids_total_cache_slot_ref_releases": "0",
            "gids_total_storage_writeback_requests": "0", "gids_total_storage_writeback_completions": "0",
            "gids_poll_async_stage_scheduled": "0,32,64,64,32,32,32",
            "gids_poll_async_stage_completed": "0,32,64,64,32,32,32",
            "gids_control_event_scan_visits": "9000", "gids_global_sq_occupancy_entry_cycles": "100",
            "command": "benchmark --requests 32", "seconds": "2.5", "stdout": "/old/out.log",
            "gids_progress_records": "0", "gids_progress_path": "", "gids_progress_last_cycle": "",
        })
        for name in ("gids_total_transactions_created", "gids_total_transactions_completed",
                     "gids_total_storage_read_requests", "gids_total_storage_read_completions",
                     "gids_ssd_array_accepted", "gids_ssd_array_completed", "gids_total_direct_io_completions"):
            self.row[name] = "32"
        self.reference = shlex.split("python runner.py --max-cycle 2000 --extra-env GIDS_STORAGE_READ_LATENCY=60 "
                                    "--extra-env GIDS_CONTROL_HOST_OPTIMIZATION=0 --gids-progress off "
                                    "--gids-progress-interval-ms 1000 --out-dir /old --timeout 10")
        self.optimized = shlex.split("python runner.py --max-cycle 2000 --extra-env GIDS_STORAGE_READ_LATENCY=60 "
                                    "--extra-env GIDS_CONTROL_HOST_OPTIMIZATION=1 --gids-progress on "
                                    "--gids-progress-interval-ms 1 --out-dir /new --timeout 10")

    def compare(self, row=None, candidate_command=None, baseline=None):
        return harness.comparison(self.case, self.row if baseline is None else baseline,
                                  self.row if row is None else row, self.reference,
                                  self.optimized if candidate_command is None else candidate_command)

    def test_only_host_and_progress_differences_are_ignored(self):
        candidate = dict(self.row, seconds="1.5", stdout="/new/out.log", gids_progress_records="50",
                         gids_progress_path="/new/gids_progress.jsonl", gids_progress_last_cycle="1000")
        result = self.compare(candidate)
        self.assertEqual(result["status"], "PASS", result["errors"])
        self.assertIn("gids_control_event_scan_visits", result["compared_columns"])
        self.assertIn("runner_command", result["compared_columns"])

    def test_all_modeled_counter_changes_are_rejected(self):
        for name in ("sim_cycles", "gids_control_event_scan_visits", "gids_global_sq_occupancy_entry_cycles",
                     "gids_total_control_memory_requests"):
            with self.subTest(name=name):
                candidate = dict(self.row)
                candidate[name] = str(int(candidate[name]) + 1)
                self.assertEqual(self.compare(candidate)["status"], "FAIL")

    def test_modeled_cli_env_and_workload_commands_are_not_ignored(self):
        for old, new in (("2000", "2001"), ("GIDS_STORAGE_READ_LATENCY=60", "GIDS_STORAGE_READ_LATENCY=61")):
            candidate = [new if token == old else token for token in self.optimized]
            result = self.compare(candidate_command=candidate)
            self.assertEqual(result["status"], "FAIL")
            self.assertTrue(any("runner_command" in error for error in result["errors"]))
        self.assertEqual(self.compare(dict(self.row, command="benchmark --requests 31"))["status"], "FAIL")

    def test_extra_env_equal_form_only_normalizes_allowed_names(self):
        self.assertEqual(harness.normalize_command("runner --extra-env=GIDS_CONTROL_HOST_OPTIMIZATION=0 --x 1"),
                         harness.normalize_command("runner --extra-env=GIDS_CONTROL_HOST_OPTIMIZATION=1 --x 1"))
        self.assertNotEqual(harness.normalize_command("runner --extra-env=GIDS_STORAGE_READ_LATENCY=60"),
                            harness.normalize_command("runner --extra-env=GIDS_STORAGE_READ_LATENCY=61"))

    def test_malformed_host_option_is_rejected(self):
        for command in ("runner --gids-progress", "runner --extra-env"):
            with self.subTest(command=command), self.assertRaises(ValueError):
                harness.normalize_command(command)

    def test_identical_timeboxed_summaries_cannot_pass(self):
        for key, value in (("status", "TIMEBOX_OK_NO_FINAL_STATS_NO_GIDS_STATS"),
                           ("timed_out", "1"), ("exit_code", "124"), ("max_cycle_hit", "1"),
                           ("summary_recovered_from_logs", "1"), ("gids_total_transactions_completed", "31")):
            with self.subTest(key=key):
                row = dict(self.row, **{key: value})
                self.assertEqual(self.compare(row, baseline=row)["status"], "FAIL")

    def test_every_missing_or_nonzero_transient_fails(self):
        for name in harness.ZERO_FIELDS:
            for value in ("", "1", "nan", "-1", "0.5"):
                with self.subTest(name=name, value=value):
                    row = dict(self.row, **{name: value})
                    self.assertEqual(self.compare(row, baseline=row)["status"], "FAIL")

    def test_final_flags_and_poll_graph_required(self):
        for name in (*harness.ONE_FIELDS, "gids_poll_async_stage_scheduled", "gids_poll_async_stage_completed"):
            row = dict(self.row, **{name: ""})
            with self.subTest(name=name):
                self.assertEqual(self.compare(row, baseline=row)["status"], "FAIL")
        unfinished = dict(self.row, gids_poll_async_stage_completed="0,32,64,64,32,32,31")
        self.assertEqual(self.compare(unfinished, baseline=unfinished)["status"], "FAIL")

    def test_missing_or_new_model_column_fails(self):
        candidate = dict(self.row)
        candidate.pop("gids_control_event_scan_visits")
        self.assertEqual(self.compare(candidate)["status"], "FAIL")
        self.assertEqual(self.compare(dict(self.row, new_model_counter="0"))["status"], "FAIL")

    def test_cache_requires_hits_replay_and_no_storage(self):
        case = harness.CASES["cache_4096"]
        row = dict(self.row)
        for name in ("gids_total_transactions_created", "gids_total_transactions_completed", "gids_total_accesses",
                     "gids_total_hits", "gids_total_cache_slot_replay_requests", "gids_total_cache_slot_replay_completions"):
            row[name] = "4096"
        for name in ("gids_total_storage_read_requests", "gids_total_storage_read_completions",
                     "gids_ssd_array_accepted", "gids_ssd_array_completed", "gids_total_misses"):
            row[name] = "0"
        row["gids_poll_async_stage_scheduled"] = row["gids_poll_async_stage_completed"] = "0,0,0,0,0,0,0"
        self.assertEqual(harness.clean_errors(case, row), [])
        row["gids_total_storage_read_requests"] = "1"
        self.assertTrue(harness.clean_errors(case, row))

    def test_swarmio_has_no_array_but_requires_global_drain(self):
        case = harness.CASES["qp256_scaled"]
        row = {name: value for name, value in self.row.items() if not name.startswith("gids_ssd_array_")}
        for name in ("gids_total_transactions_created", "gids_total_transactions_completed",
                     "gids_total_storage_read_requests", "gids_total_storage_read_completions",
                     "gids_total_direct_io_completions"):
            row[name] = "256"
        row["gids_poll_async_stage_scheduled"] = row["gids_poll_async_stage_completed"] = "0,256,512,512,256,256,256"
        self.assertEqual(harness.clean_errors(case, row), [])
        self.assertEqual(harness.comparison(case, row, row, self.reference, self.optimized)["status"], "PASS")
        for name in ("gids_global_storage_inflight", "gids_global_worker_occupancy", "gids_global_commit_occupancy",
                     "gids_global_sq_occupancy_current", "gids_total_control_memory_pending"):
            with self.subTest(name=name):
                self.assertTrue(harness.clean_errors(case, dict(row, **{name: ""})))
                self.assertTrue(harness.clean_errors(case, dict(row, **{name: "1"})))
        self.assertTrue(harness.clean_errors(harness.CASES["qp128_scaled"], row))

    def test_generated_small_commands_keep_modeled_knobs_identical(self):
        for name in ("direct_qd1", "cold_qd4", "qp64_scaled", "qp128_scaled", "qp256_scaled"):
            case = harness.CASES[name]
            commands = [harness.command_for(case, variant, Path("/tmp") / variant, 60) for variant in harness.VARIANTS]
            with self.subTest(name=name):
                self.assertEqual(len({harness.normalize_command(command) for command in commands}), 1)
                for command in commands:
                    self.assertIn("GIDS_STORAGE_READ_LATENCY=60", command)
                    self.assertIn(f"GIDS_SCADA_THREADS={case.requests}", command)
                if case.kind == "qp":
                    self.assertIn(f"GIDS_SCADA_QUEUE_PAIRS={case.queue_pairs}", commands[0])

    def test_canonical_cache_command_is_4096(self):
        commands = [harness.command_for(harness.CASES["cache_4096"], variant, Path("/tmp") / variant, 60)
                    for variant in harness.VARIANTS]
        self.assertEqual(len({harness.normalize_command(command) for command in commands}), 1)
        self.assertIn("GIDS_SCADA_THREADS=4096", commands[0])
        self.assertIn("GIDS_CACHE_PREPOPULATE_WINDOWS=1", commands[0])

    def test_missing_pair_never_claims_equivalence(self):
        report = {"selected_cases": [self.case.name], "selected_variants": ["reference"],
                  "runs": [{"case": {"name": self.case.name}, "variant": "reference", "status": "PASS"}], "errors": []}
        harness.finalize_report(report)
        self.assertEqual(report["status"], "CLEAN_RUNS_NO_EQUIVALENCE_PAIR")
        self.assertTrue(all(pair["status"] == "NOT_RUN" for pair in report["pairs"]))
        self.assertFalse(report["all_cases_all_pairs_complete"])

    def test_changed_binary_or_missing_marker_rejects_pair(self):
        base = {"case": {"name": self.case.name}, "variant": "observed", "status": "PASS",
                "inputs_digest": "before", "host_optimization_runtime_marker_verified": True}
        report = {"selected_cases": [self.case.name], "selected_variants": ["observed", "optimized"],
                  "runs": [base, dict(base, variant="optimized", inputs_digest="after")], "errors": []}
        harness.finalize_report(report)
        self.assertEqual(report["status"], "FAIL")
        report["runs"][1].update(inputs_digest="before", host_optimization_runtime_marker_verified=False)
        harness.finalize_report(report)
        self.assertEqual(report["status"], "FAIL")

    def test_current_input_hash_change_is_rejected(self):
        inputs = {category: [{"path": "/tmp/" + category, "sha256": "before"}]
                  for category in ("source_files", "binary_files", "config_files")}
        with patch.object(harness.scaling, "file_record", side_effect=lambda path: {"path": str(path), "sha256": "after"}):
            self.assertEqual(len(harness.current_input_errors(inputs)), 3)

    def test_duplicate_option_overrides_rejected(self):
        with self.assertRaises(ValueError):
            harness.set_option(["runner", "--x", "1", "--x", "2"], "--x", "3")
        with self.assertRaises(ValueError):
            harness.set_environment(["runner", "--extra-env", "GIDS_X=1", "--extra-env", "GIDS_X=2"], "GIDS_X", "3")


if __name__ == "__main__":
    unittest.main()
