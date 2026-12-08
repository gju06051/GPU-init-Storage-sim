#!/usr/bin/env python3
"""Service/observation independence and fail-closed v2 plan tests; no GPU."""
import copy
import json
import tempfile
import unittest
from dataclasses import asdict
from pathlib import Path
from unittest.mock import patch

import analyze_stage1_fidelity_v2 as analysis
import run_stage1_fidelity_v2 as v2
import run_stage1_ssd_scaling_matrix as scaling
from test_stage1_ssd_scaling_runner import clean_summary


class FidelityPlanTests(unittest.TestCase):
    def setUp(self):
        self.spec, self.base = v2.load_inputs()

    def manifest(self, product="bam_optane_512b_read", count=10):
        return v2.derived_manifest(self.spec, self.base, product, count)

    def row(self, mode="full_cold_storage", count=10):
        return next(row for row in scaling.build_plan(self.manifest(count=count),
                    products={"bam_optane_512b_read"}, counts={count},
                    profiles={"bam_a100_pcie4"}, campaigns={"ssd_scaling"}) if row.mode == mode)

    def command(self, manifest):
        row = next(row for row in scaling.build_plan(manifest,
                   products={"bam_optane_512b_read"}, counts={10},
                   campaigns={"ssd_scaling"}) if row.mode == "full_cold_storage")
        return v2.v2_runner_command(row, manifest, Path("/tmp/v2/manifest.json"),
                                    Path("/tmp/v2/row"), 1024, 2000000, 2000000,
                                    0, "native_l2_v2")

    def test_manifest_lock_and_frozen_base_unchanged(self):
        before = scaling.DEFAULT_MANIFEST.read_bytes()
        lock_before = scaling.DEFAULT_MANIFEST.with_suffix(".lock.json").read_bytes()
        for product, device in self.spec["device_service_inputs"].items():
            for count in device["ssd_counts"]:
                derived = self.manifest(product, count)
                self.assertEqual(scaling.validate_manifest(derived, v2.DEFAULT_MANIFEST), [])
        self.assertEqual(scaling.DEFAULT_MANIFEST.read_bytes(), before)
        self.assertEqual(scaling.DEFAULT_MANIFEST.with_suffix(".lock.json").read_bytes(), lock_before)
        self.assertEqual(v2.digest(json.loads(before)), self.spec["base_manifest_digest"])

    def test_system_observation_edits_cannot_change_manifest_or_command(self):
        original = self.manifest()
        changed = copy.deepcopy(self.spec)
        changed["system_observations"][0]["value"] = 1234567.89
        changed["system_observations"][1]["value"] = 1
        changed["system_observations"].append({"target_miops": 2.0, "ssd_cap": 0.1})
        derived = v2.derived_manifest(changed, self.base, "bam_optane_512b_read", 10)
        self.assertEqual(derived, original)
        self.assertEqual(self.command(derived), self.command(original))

    def test_10_ssd_input_is_51_not_45p8_and_no_hidden_cap(self):
        row = self.row()
        self.assertEqual(row.target_miops, 51.0)
        command = self.command(self.manifest())
        self.assertEqual(command[command.index("--gids-target-miops") + 1], "51.000000")
        self.assertNotIn("45.8", " ".join(command))
        self.assertIn("GIDS_STORAGE_READ_MIOPS_PER_SSD=0", command)
        self.assertIn("GIDS_STORAGE_READ_BANDWIDTH_GBPS_PER_SSD=0.000000", command)
        self.assertEqual(command[command.index("--gids-target-partitions") + 1], "1")

    def test_per_device_service_invariant_across_every_count(self):
        for product, device in self.spec["device_service_inputs"].items():
            for count in device["ssd_counts"]:
                manifest = self.manifest(product, count)
                rows = scaling.build_plan(manifest, products={product}, counts={count}, campaigns={"ssd_scaling"})
                for row in rows:
                    self.assertAlmostEqual(row.target_miops / count, device["per_ssd_miops"])
                    self.assertEqual(row.request_bytes, device["request_bytes"])

    def test_hbm_transfer_units_are_distinct_and_explicit(self):
        manifest = self.manifest("gids_optane_4kb_read", 1)
        row = scaling.build_plan(manifest, products={"gids_optane_4kb_read"},
                                 counts={1}, campaigns={"ssd_scaling"})[0]
        command = v2.v2_runner_command(row, manifest, v2.DEFAULT_MANIFEST,
                                       Path("/tmp/row"), 1024, 2000000, 2000000,
                                       0, "sidecar_baseline")
        self.assertEqual(row.request_bytes, 4096)
        self.assertEqual(row.hbm_request_bytes, 64)
        self.assertIn("GIDS_STORAGE_BLOCK_SIZE=512", command)
        self.assertIn("GIDS_DIRECT_IO_REQUEST_BYTES=4096", command)
        self.assertIn("10^9", self.spec["units"]["bandwidth_gb_s"])

    def test_all_groups_have_three_way_and_one_factor_only(self):
        groups = v2.build_groups(self.spec, self.base, Path("/tmp/v2"))
        self.assertEqual(len(groups), 68)
        self.assertEqual(sum(group["expected_rows"] for group in groups), 680)
        self.assertEqual(len({group["out_dir"] for group in groups}), 68)
        for group in groups:
            self.assertEqual(group["logical_requests_per_row"], 256)
            self.assertEqual(group["expected_rows"], 10)
            self.assertIn("0", group["command"][group["command"].index("--timeout") + 1:][:1])
            manifest = self.manifest(group["product"], group["ssd_count"])
            rows = scaling.build_plan(manifest, profiles={group["profile"]},
                                      products={group["product"]}, counts={group["ssd_count"]},
                                      campaigns={"ssd_scaling", "one_factor_ablation"})
            self.assertEqual(scaling.validate_plan(rows, manifest), [])
            self.assertEqual({row.mode for row in rows if row.campaign == "ssd_scaling"}, scaling.VALID_MODES)

    def test_full_requires_explicit_switch_and_keeps_same_shape(self):
        smoke = v2.build_groups(self.spec, self.base, Path("/tmp/v2"), counts={10})
        full = v2.build_groups(self.spec, self.base, Path("/tmp/v2"), counts={10}, full=True)
        self.assertEqual(len(smoke), len(full))
        self.assertEqual({group["logical_requests_per_row"] for group in full}, {262144})
        self.assertEqual({group["manifest_digest"] for group in smoke}, {group["manifest_digest"] for group in full})

    def test_gpu_clock_pcie_profiles_not_mixed(self):
        manifest = self.manifest()
        rows = scaling.build_plan(manifest, products={"bam_optane_512b_read"}, counts={10}, campaigns={"ssd_scaling"})
        for row in rows:
            if row.profile == "bam_a100_pcie4":
                self.assertEqual((row.core_clock_mhz, row.latency_cycles, row.pcie_bytes_per_core_cycle), (1410, 15510, 18))
            else:
                self.assertEqual((row.core_clock_mhz, row.latency_cycles, row.pcie_bytes_per_core_cycle), (1980, 21780, 32))

    def test_feature_profiles_explicit_and_fail_closed(self):
        baseline = v2.feature_environment("sidecar_baseline")
        native = v2.feature_environment("native_l2_v2")
        self.assertEqual(baseline["GIDS_CACHE_REPLAY_HIERARCHY"], "sidecar")
        self.assertEqual(native["GIDS_CACHE_REPLAY_HIERARCHY"], "native_l2_icnt")
        self.assertEqual(native["GIDS_DMA_VISIBILITY"], "data_before_cq")
        self.assertEqual(native["GIDS_BAM_IO_CONSISTENCY_SECOND_READ"], "0")
        # Every profile mirrors run_stage1_v2_native_validation.PROFILE_FLAGS plus the
        # second-read pin, so validate_runtime gates the same flags this runner exports.
        import run_stage1_v2_native_validation as gate
        self.assertEqual(set(v2.FEATURE_PROFILES), set(gate.PROFILE_FLAGS))
        for name, flags in gate.PROFILE_FLAGS.items():
            self.assertEqual(v2.feature_environment(name), {**flags, "GIDS_BAM_IO_CONSISTENCY_SECOND_READ": "0"}, name)
        self.assertEqual(v2.feature_environment("bam_gpu_side")["GIDS_STORAGE_QUEUE_MAPPING"], "bam_smid")
        with self.assertRaises(ValueError):
            v2.feature_environment("native_l1")
        native["GIDS_DMA_VISIBILITY"] = "bad"
        self.assertEqual(v2.feature_environment("native_l2_v2")["GIDS_DMA_VISIBILITY"], "data_before_cq")

    def test_invalid_selection_and_overwrite_rejected(self):
        for kwargs in ({"counts": {3}}, {"products": {"unknown"}}, {"profiles": {"a100"}},
                       {"feature_profiles": ["native_l2_v2", "native_l2_v2"]}):
            with self.assertRaises(ValueError):
                v2.build_groups(self.spec, self.base, Path("/tmp/v2"), **kwargs)
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "immutable.json"
            v2.write_immutable(path, {"a": 1})
            v2.write_immutable(path, {"a": 1})
            with self.assertRaises(ValueError):
                v2.write_immutable(path, {"a": 2})

    def test_service_latencies_not_misrepresented_as_unloaded_measurements(self):
        for device in self.spec["device_service_inputs"].values():
            self.assertIn("not_", device["latency_provenance"])
            self.assertIn("not_unloaded_device_measurement", device["rate_provenance"])
        self.assertTrue(all(not observation["mse_eligible"] for observation in self.spec["system_observations"]))

    def test_io_ledger_exact_three_modes(self):
        for mode in scaling.VALID_MODES:
            row = self.row(mode)
            summary = clean_summary(row)
            summary["gids_total_bam_second_reads"] = "0"
            ledger = v2.io_ledger(row, summary, 256)
            self.assertEqual(ledger["errors"], [])
            self.assertEqual(ledger["application_logical_requests"], 256)
            self.assertEqual(ledger["ordering_ssd_reads"], 0)
            self.assertEqual(ledger["physical_ssd_reads"], 0 if mode == "cache_api_only" else 256)

    def test_ordering_reads_never_silently_subtracted_from_evidence(self):
        row = self.row()
        summary = clean_summary(row)
        summary["gids_total_bam_second_reads"] = "1"
        ledger = v2.io_ledger(row, summary, 256)
        self.assertEqual(ledger["physical_ssd_reads"], 256)
        self.assertEqual(ledger["ordering_ssd_reads"], 1)
        self.assertEqual(ledger["primary_ssd_reads"], 255)
        self.assertIn("ordering_traffic_not_enabled_in_primary_profiles", ledger["errors"])
        self.assertIn("logical_primary_request_count_mismatch", ledger["errors"])

    def test_missing_ordering_counter_is_not_assumed_zero(self):
        row = self.row()
        summary = clean_summary(row)
        summary.pop("gids_total_bam_second_reads", None)
        with self.assertRaises(ValueError):
            v2.io_ledger(row, summary, 256)

    def test_runtime_capability_missing_rejects_old_binary(self):
        self.assertTrue(v2.validate_runtime(self.row(), {}, "native_l2_v2", 256))

    def test_adapter_is_scoped_and_hashes_itself(self):
        before = scaling.runner_command
        with v2.native_adapter("native_l2_v2"):
            self.assertIsNot(scaling.runner_command, before)
            command = scaling.runner_command(self.row(), self.manifest(), v2.DEFAULT_MANIFEST,
                                             Path("/tmp/row"), 1024, 2000000, 2000000, 0)
            self.assertIn("GIDS_CACHE_REPLAY_HIERARCHY=native_l2_icnt", command)
        self.assertIs(scaling.runner_command, before)

    def test_native_semantic_not_weakened(self):
        row = self.row()
        summary = clean_summary(row)
        summary["gids_total_bam_second_reads"] = "0"
        with v2.native_adapter("native_l2_v2"), patch.object(v2, "validate_runtime", return_value=[]):
            self.assertEqual(scaling.semantic_check(row, summary, 256), "ok")
            summary["gids_total_misses"] = "255"
            self.assertNotEqual(scaling.semantic_check(row, summary, 256), "ok")

    def test_no_results_no_hardware_mse(self):
        report = analysis.describe([], self.spec)
        self.assertEqual(report["valid_rows"], 0)
        self.assertIsNone(report["hardware_mse"])
        self.assertEqual(report["system_observations"][0]["value"], 45.8)
        self.assertEqual(report["observation_usage"], "context only; never passed to simulator and not fitted")

    def test_partial_three_way_not_complete_or_full(self):
        row = self.row()
        summary = clean_summary(row)
        summary.update(gids_total_bam_second_reads="0", sim_cycles="1000000")
        record = dict(asdict(row), feature_profile="native_l2_v2", full_size=False,
                      simulated_logical_requests="256", whole_run_miops=.36096,
                      summary=summary, io_ledger=v2.io_ledger(row, summary, 256))
        report = analysis.describe([record], self.spec)
        self.assertFalse(report["three_way"][0]["complete_three_way"])
        self.assertFalse(report["three_way"][0]["full_size"])
        self.assertTrue(all(knee["claim"] == "inconclusive_or_no_observed_shift" for knee in report["knees"]))


if __name__ == "__main__":
    unittest.main()
