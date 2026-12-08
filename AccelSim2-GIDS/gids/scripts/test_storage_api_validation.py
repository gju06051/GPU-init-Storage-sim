"""Fail-closed checks for the explicit API experiment harness and CLI boundary."""

from pathlib import Path
import subprocess
import sys
import unittest

import run_storage_api_validation as api


class ValidationTests(unittest.TestCase):
    def fixture(self, name="mixed"):
        _, parents, reads = api.CASES[name]
        row = {field: "0" for field in api.native.ZERO_FIELDS}
        row.update({field: str(parents) for field in api.native.PARENT_FIELDS})
        row.update(status="OK", exit_code="0", timed_out="0", max_cycle_hit="0",
                   summary_recovered_from_logs="0", gids_completion_drain_limit_hit="0",
                   final_sim_stats_present="1", backend_runtime_stats_present="1",
                   gids_runtime_stats_present="1", l2_accesses="10",
                   gids_total_accesses=str(parents), gids_total_hits=str(parents-reads),
                   gids_total_misses=str(reads), gids_total_storage_read_requests=str(reads),
                   gids_total_storage_read_completions=str(reads),
                   gids_total_storage_writeback_requests="0", gids_total_storage_writeback_completions="0")
        for start, end in (("cache_slot_ref_acquires", "cache_slot_ref_releases"),
                           ("cache_slot_replay_requests", "cache_slot_replay_completions"),
                           ("dram_cache_requests", "dram_cache_native_completions"),
                           ("control_memory_requests", "control_native_completions")):
            row["gids_total_" + start] = row["gids_total_" + end] = "0"
        text = "gids_storage_api[0]_mode = explicit\nGIDS_STORAGE_API_CHECK PASS\n"
        if name == "scada":
            text = "gids_storage_api[0]_mode = explicit\ngids_scada_random_read_proxy mode=read alloc=api producer=bounded requests=32 checksum=1\n"
        return row, text

    def test_each_canonical_shape(self):
        for name in api.CASES:
            with self.subTest(name=name):
                self.assertEqual(api.validate(name, *self.fixture(name)), [])

    def test_native_memory_must_not_issue_storage(self):
        row, text = self.fixture("native")
        row["gids_total_storage_read_requests"] = "1"
        self.assertTrue(api.validate("native", row, text))

    def test_partial_or_missing_metrics_cannot_pass(self):
        for field in ("final_sim_stats_present", "gids_total_transactions_completed", "exit_code"):
            row, text = self.fixture()
            del row[field]
            self.assertTrue(api.validate("mixed", row, text))

    def test_timeout_and_pending_work_cannot_pass(self):
        for field in ("timed_out", "gids_completion_drain_limit_hit", api.native.ZERO_FIELDS[0]):
            row, text = self.fixture()
            row[field] = "1"
            self.assertTrue(api.validate("mixed", row, text))

    def test_capability_and_functional_echo_required(self):
        row, text = self.fixture()
        self.assertTrue(api.validate("mixed", row, text.replace("explicit", "legacy")))
        self.assertTrue(api.validate("mixed", row, text.replace("GIDS_STORAGE_API_CHECK PASS", "")))

    def test_commands_are_explicit_without_legacy_windows(self):
        for name in api.CASES:
            command = api.command_for(name, Path("/tmp/not-executed-api-test"), 120)
            self.assertEqual(command[command.index("--gids-storage-api") + 1], "explicit")
            self.assertEqual(command[command.index("--gids-storage-window-file") + 1], "")
            self.assertEqual(command[command.index("--gids-storage-window-fallback") + 1], "none")
            self.assertEqual(command[command.index("--benchmarks") + 1], api.CASES[name][0])

    def test_manifest_has_every_case(self):
        names = {line.split("\t")[0] for line in api.MANIFEST.read_text().splitlines()[1:]}
        self.assertTrue({case[0] for case in api.CASES.values()} <= names)

    def test_cli_rejects_conflicting_routing_without_execution(self):
        cases = [
            ["--backend", "native"],
            ["--gids-storage-window-file", "auto"],
            ["--gids-storage-window-fallback", "legacy"],
            ["--gids-storage-size", "4096"],
            ["--extra-env", "GIDS_STORAGE_API_MODE=legacy"],
            ["--extra-env", "GIDS_STORAGE_WINDOW_FILE=somewhere"],
        ]
        for flags in cases:
            with self.subTest(flags=flags):
                result = subprocess.run([sys.executable, str(api.native.RUNNER), "--backend", "gids",
                                         "--gids-storage-api", "explicit", "--list-benchmarks", *flags],
                                        capture_output=True, text=True)
                self.assertEqual(result.returncode, 2, result.stdout + result.stderr)


if __name__ == "__main__":
    unittest.main()
