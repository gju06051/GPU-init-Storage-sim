#!/usr/bin/env python3
"""Result-gate tests, not integrated timing evidence."""

from pathlib import Path
import subprocess
import unittest

import run_stage1_v2_timing_equivalence as timing
import run_stage1_v2_native_validation as native
from test_stage1_v2_native_validation import fixture


class TimingEquivalenceGateTests(unittest.TestCase):
    def setUp(self):
        self.case = native.CASES[0]
        self.row, self.text = fixture(self.case)
        for field in ("gids_total_dram_cache_requests", "gids_total_dram_cache_native_completions",
                      "gids_total_control_memory_requests", "gids_total_control_native_completions"):
            self.row[field] = "2"
        for name, expected in native.PROFILE_FLAGS["sidecar_baseline"].items():
            old = native.PROFILE_FLAGS["native_l2_v2"][name]
            field = name.removeprefix("GIDS_").lower()
            self.text = self.text.replace(f"gids_native_sidecar[0]_{field} = {old}",
                                          f"gids_native_sidecar[0]_{field} = {expected}")
        for field, old in (("metadata_atomic_acquires", 4), ("metadata_atomic_releases", 4),
                           ("dma_visibility_started", 1), ("dma_visibility_completed", 1),
                           ("dma_visibility_published", 1)):
            self.text = self.text.replace(f"gids_native_sidecar[0]_{field} = {old}",
                                          f"gids_native_sidecar[0]_{field} = 0")
        self.commands = [native.command_for(self.case, Path("/tmp/v2-test-not-run") / variant,
                                            native.PROFILE_FLAGS["sidecar_baseline"])
                         for variant in ("reference", "candidate")]

    def compare(self, candidate=None, text=None, command=None):
        return timing.compare(self.case, self.row, candidate or dict(self.row),
                              self.text if text is None else text, self.commands[0], command or self.commands[1])

    def test_complete_equal_records_are_equivalent(self):
        self.assertEqual(self.compare()["errors"], [])

    def test_cycle_delta_fails(self):
        self.assertEqual(self.compare(dict(self.row, tot_sim_cycles="40001"))["status"], "FAIL")

    def test_same_partial_is_not_equivalent(self):
        self.row["status"] = "MAX_CYCLE"
        self.assertEqual(self.compare()["status"], "FAIL")

    def test_changed_model_flag_is_not_normalized_away(self):
        changed = list(self.commands[1])
        changed[changed.index("--latencies") + 1] = "20"
        self.assertEqual(self.compare(command=changed)["status"], "FAIL")

    def test_new_binary_with_missing_counter_capability_fails(self):
        self.assertEqual(self.compare(text="")["status"], "FAIL")

    def test_host_observation_changes_are_excluded_only(self):
        self.row.update(seconds="1.0", gids_progress_last_cycle="30000")
        candidate = dict(self.row, seconds="9.0", gids_progress_last_cycle="39000")
        self.assertEqual(self.compare(candidate)["errors"], [])

    def test_reference_config_path_is_compared_unless_normalized(self):
        other = Path("/tmp/v2-test-not-run/reference.gpgpusim.config")
        reference = timing.with_config(self.commands[0], other)
        self.assertEqual(reference[reference.index("--gpgpusim-config") + 1], str(other))
        self.assertEqual(len(reference), len(self.commands[0]))
        self.assertEqual(self.compare(command=timing.with_config(self.commands[1], other))["status"], "FAIL")
        normalized = timing.with_config(reference, native.CONFIG)
        self.assertEqual(timing.compare(self.case, self.row, dict(self.row), self.text, normalized,
                                        self.commands[1])["errors"], [])

    def test_normalizing_the_config_keeps_other_arguments_compared(self):
        changed = timing.with_config(self.commands[0], Path("/tmp/v2-test-not-run/reference.gpgpusim.config"))
        changed[changed.index("--latencies") + 1] = "20"
        normalized = timing.with_config(changed, native.CONFIG)
        self.assertEqual(timing.compare(self.case, self.row, dict(self.row), self.text, normalized,
                                        self.commands[1])["status"], "FAIL")


class ReferenceConfigTests(unittest.TestCase):
    def test_config_options_drop_comments_and_keep_the_last_setting(self):
        text = "# header\n-a 1\n-b 2 # note\n\n-a 3\n-flag\n"
        self.assertEqual(timing.config_options(text), {"-a": "3", "-b": "2", "-flag": ""})

    def test_differences_cover_changed_added_and_removed_options(self):
        self.assertEqual(timing.config_differences("-a 1\n-b 2\n-c 3\n", "-a 1\n-b 5\n-d 4\n"), ["-b", "-c", "-d"])
        self.assertEqual(timing.config_differences("-a 1\n", "-a 1 # same\n"), [])

    def test_tolerated_options_are_the_october_canonical_lines(self):
        self.assertEqual(timing.REFERENCE_CONFIG_TOLERATED_OPTIONS, {
            "-ptx_opcode_latency_int", "-ptx_opcode_initiation_int", "-gpgpu_memory_order_model",
            "-gpgpu_fence_latency_cta", "-gpgpu_fence_latency_gpu", "-gpgpu_fence_latency_gpu_idle",
            "-gpgpu_fence_latency_sys", "-gpgpu_fence_interval_cta", "-gpgpu_fence_interval_gpu",
            "-gpgpu_cctl_ivall_latency", "-gpgpu_red_nonblocking"})

    def test_september_gate_config_differs_only_in_tolerated_options(self):
        try:
            old = timing.config_at_revision("746be72~1")
        except (OSError, subprocess.CalledProcessError) as exc:
            self.skipTest(f"git history unavailable: {exc}")
        differences = timing.config_differences(old, native.CONFIG.read_text(encoding="utf-8"))
        self.assertTrue(differences)
        self.assertLessEqual(set(differences), timing.REFERENCE_CONFIG_TOLERATED_OPTIONS)


if __name__ == "__main__":
    unittest.main()
