#!/usr/bin/env python3
"""Offline contracts for detailed metrics; never starts a simulator."""
from __future__ import annotations

import copy
import io
import json
import os
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

import collect_stage1_v2_metrics as collector


class CollectorTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix="gids-metric-unit-")
        self.addCleanup(self.temporary.cleanup)
        self.directory = Path(self.temporary.name)
        self.specs = {item["id"]: item for item in collector.definitions.catalog()["metrics"]}
        self.stdout = self.directory / "stdout.log"
        self.stdout.write_text(self.native_text(), encoding="utf-8")

    @staticmethod
    def native_text():
        lines = ["gpu_occupancy = 12.5%"]
        for partition in range(2):
            prefix = f"gids_native_replay[{partition}]_"
            lines.append(prefix + "hierarchy_level = native_l2_icnt")
            lines.extend(prefix + field + " = 0" for field in collector.native.NATIVE_FIELDS)
        return "\n".join(lines) + "\n"

    def record(self):
        return {
            "summary": {
                "stdout": str(self.stdout), "backend_enabled_partitions": "2",
                "sim_cycles": "100", "sim_insn": "200",
                "gids_ssd_array_completed": "3", "gids_total_storage_read_completions": "1",
                "gids_first_storage_completion_cycle": "10",
                "gids_last_storage_completion_cycle": "30",
                "gids_total_hits": "1", "gids_total_misses": "1",
                "scheduler_samples": "4", "scheduler_no_active_samples": "1",
                "scheduler_no_eligible_active_samples": "1",
                "scheduler_eligible_warp_sum": "6",
                "gids_global_sq_occupancy_entry_cycles": "300",
                "gids_global_transaction_latency_sum": "120",
                "gids_global_transaction_latency_samples": "4",
                "stage1_ssd_device_accepted": "3", "stage1_ssd_device_writes": "2",
                "stage1_ssd_device_queue_cycles": "6",
            },
            "plan_row": {
                "profile": "a100_fixture", "product": "optane_fixture", "ssd_count": 1,
                "core_clock_mhz": 1000, "request_bytes": 512,
                "mode": "full_cold_storage", "variation": "baseline", "campaign": "ssd_scaling",
                "row_id": "baseline", "changed_factor": "none", "sq_depth": 1024,
                "total_queue_pairs": 128,
            },
            "requests": 3, "review_id": "fixture-row", "feature": "native_full",
            "feature_environment": {"GIDS_CACHE_REPLAY_HIERARCHY": "native_l2_icnt"},
            "workload_window": {"series": "bounded", "cache_capacity_bytes": 16777216,
                                "logical_universe_requests": 4096},
            "identity_digest": "fixture-identity",
            "runtime": {0: {"traffic_gpu_control_issued": "2"},
                        1: {"traffic_gpu_control_issued": "3"}},
        }

    def observation(self, metric, record=None):
        return collector.extract_record(record or self.record(), [self.specs[metric]])[2][0]

    def environment_fixture(self, name, environment, interpreter=None):
        root = self.directory / name
        row = root / "row"
        row.mkdir(parents=True)
        (root / "plan.json").write_text(json.dumps({"rows": [{"out_dir": str(row)}]}))
        identity = {"command": [interpreter or sys.executable, "fixture-runner.py"],
                    "inputs": {"inherited_environment": environment}}
        (row / "provenance.json").write_text(json.dumps({"identity": identity}))
        return root

    def test_number_preserves_exact_integer_and_finite_fraction(self):
        large = 2**64 - 1
        self.assertEqual(collector.number(str(large), "x"), large)
        self.assertIs(type(collector.number(str(large), "x")), int)
        self.assertEqual(collector.number("1.25", "x"), 1.25)
        self.assertEqual(collector.number("0", "x"), 0)

    def test_number_missing_is_not_zero(self):
        for value in (None, ""):
            with self.subTest(value=value), self.assertRaises(collector.MissingMetric):
                collector.number(value, "x")

    def test_number_rejects_negative_nonfinite_boolean_and_underflow(self):
        for value in ("-1", "NaN", "Infinity", "-Infinity", "bad", True, False, "1e-1000"):
            with self.subTest(value=value), self.assertRaises(ValueError):
                collector.number(value, "x")

    def test_ratio_zero_is_not_applicable(self):
        for numerator in (0, 1):
            with self.assertRaises(collector.NotApplicable):
                collector.divide(numerator, 0)
        self.assertEqual(collector.divide(3, 2), 1.5)

    def test_available_zero_missing_and_unsupported_are_distinct(self):
        record = self.record()
        record["summary"]["l2_accesses"] = "0"
        observed = self.observation("l2_accesses", record)
        self.assertEqual((observed["status"], observed["value"]), ("available", 0))
        del record["summary"]["l2_accesses"]
        missing = self.observation("l2_accesses", record)
        self.assertEqual((missing["status"], missing["value"]), ("missing", None))
        unsupported = self.observation("hbm_refresh_count", record)
        self.assertEqual((unsupported["status"], unsupported["value"]), ("unsupported", None))
        self.assertEqual(unsupported["reason"], "blocked_counter_contract")

    def test_mode_bypass_precedes_missing_metric(self):
        record = self.record()
        record["plan_row"]["mode"] = "direct_raw"
        del record["summary"]["gids_total_hits"]
        observed = self.observation("software_cache_hits", record)
        self.assertEqual((observed["status"], observed["value"]), ("not_applicable", None))
        self.assertEqual(observed["reason"], "path_bypasses_metric_population")

    def test_fraction_bounds_and_zero_denominator(self):
        record = self.record()
        for misses, accesses, status, value in ((0, 0, "not_applicable", None),
                                                (0, 1, "available", 0),
                                                (1, 1, "available", 1)):
            record["summary"].update(l2_misses=str(misses), l2_accesses=str(accesses))
            observed = self.observation("l2_miss_fraction", record)
            self.assertEqual((observed["status"], observed["value"]), (status, value))
        record["summary"].update(l2_misses="2", l2_accesses="1")
        with self.assertRaisesRegex(ValueError, "fraction_exceeds_one"):
            self.observation("l2_miss_fraction", record)

    def test_percent_retains_unit_and_rejects_invalid_range(self):
        observed = self.observation("native_gpu_occupancy_percent")
        self.assertEqual((observed["value"], observed["unit"]), (12.5, "percent"))
        for literal in ("101%", "-1%", "12.5", "NaN%"):
            self.stdout.write_text(self.native_text().replace("12.5%", literal))
            with self.subTest(literal=literal), self.assertRaises(ValueError):
                self.observation("native_gpu_occupancy_percent")

    def test_disabled_replay_is_not_inferred_zero(self):
        record = self.record()
        record["feature_environment"]["GIDS_CACHE_REPLAY_HIERARCHY"] = "sidecar"
        record["feature"] = "native_off"
        self.stdout.write_text("gpu_occupancy = 12.5%\n")
        observed = self.observation("replay_issued", record)
        self.assertEqual((observed["status"], observed["value"]), ("not_applicable", None))
        self.assertEqual(observed["reason"], "native_replay_disabled")

    def test_enabled_direct_replay_zero_is_valid_observation(self):
        record = self.record()
        record["plan_row"]["mode"] = "direct_raw"
        observed = self.observation("replay_issued", record)
        self.assertEqual((observed["status"], observed["value"]), ("available", 0))

    def test_enabled_replay_missing_capability_fails_closed(self):
        self.stdout.write_text("gpu_occupancy = 12.5%\n")
        with self.assertRaisesRegex(ValueError, "native_replay_capability_missing"):
            self.observation("replay_issued")

    def test_native_scalar_epoch_duplicates_fail_closed(self):
        self.stdout.write_text(self.native_text() + "gpu_occupancy = 12.5%\n")
        with self.assertRaisesRegex(ValueError, "duplicate"):
            self.observation("kernel_cycles")

    def test_native_replay_epoch_duplicates_fail_closed(self):
        self.stdout.write_text(self.native_text() + "gids_native_replay[0]_issued = 0\n")
        with self.assertRaisesRegex(ValueError, "duplicate_native_counter"):
            self.observation("replay_issued")

    def test_runtime_sum_requires_exact_partition_coverage(self):
        record = self.record()
        self.assertEqual(self.observation("gpu_control_issued", record)["value"], 5)
        del record["runtime"][1]
        observed = self.observation("gpu_control_issued", record)
        self.assertEqual((observed["status"], observed["value"]), ("missing", None))
        self.assertIn("partition_coverage", observed["reason"])

    def test_runtime_missing_counter_is_not_inferred_zero(self):
        record = self.record()
        record["runtime"][1] = {}
        observed = self.observation("gpu_control_issued", record)
        self.assertEqual((observed["status"], observed["value"]), ("missing", None))

    def test_global_sq_and_latency_denominators(self):
        record = self.record()
        self.assertEqual(self.observation("sq_mean_occupancy", record)["value"], 3)
        self.assertEqual(self.observation("transaction_latency_mean", record)["value"], 30)
        self.assertEqual(self.observation("kernel_elapsed_ns", record)["value"], 100)
        self.assertEqual(self.observation("logical_throughput", record)["value"], 30)

    def test_active_scheduler_denominator(self):
        record = self.record()
        self.assertAlmostEqual(self.observation("scheduler_no_eligible_fraction", record)["value"], 1 / 3)
        record["summary"]["scheduler_no_active_samples"] = "5"
        with self.assertRaisesRegex(ValueError, "invalid_scheduler_denominator"):
            self.observation("scheduler_no_eligible_fraction", record)

    def test_completion_window_uses_exact_array_count_and_n_minus_one(self):
        record = self.record()
        record["analysis"] = {"completion_window_iops": "0.000"}
        self.assertEqual(self.observation("ssd_completion_window_iops", record)["value"], 100)
        self.assertAlmostEqual(self.observation("ssd_completion_window_bandwidth", record)["value"], 51.2)

    def test_completion_window_undefined_and_nonmonotonic(self):
        for completions in (0, 1):
            record = self.record()
            record["summary"]["gids_ssd_array_completed"] = str(completions)
            observed = self.observation("ssd_completion_window_iops", record)
            self.assertEqual((observed["status"], observed["value"]), ("not_applicable", None))
        record = self.record()
        record["summary"]["gids_last_storage_completion_cycle"] = "10"
        self.assertEqual(self.observation("ssd_completion_window_iops", record)["status"], "not_applicable")
        record["summary"]["gids_last_storage_completion_cycle"] = "9"
        with self.assertRaisesRegex(ValueError, "nonmonotonic_completion_window"):
            self.observation("ssd_completion_window_iops", record)

    def test_device_vectors_require_cardinality_integer_and_presence(self):
        record = self.record()
        self.assertEqual(collector.device_vector(record, "writes"), [2])
        for literal in ("1,2", "1.5", "-1", "NaN"):
            record["summary"]["stage1_ssd_device_writes"] = literal
            with self.subTest(literal=literal), self.assertRaises(ValueError):
                collector.device_vector(record, "writes")
        del record["summary"]["stage1_ssd_device_writes"]
        with self.assertRaises(collector.MissingMetric):
            collector.device_vector(record, "writes")

    def test_device_write_completions_and_weighted_queue_mean(self):
        record = self.record()
        record["plan_row"]["ssd_count"] = 2
        record["summary"].update(stage1_ssd_device_writes="1,3", stage1_ssd_device_accepted="2,6",
                                 stage1_ssd_device_queue_cycles="20,6")
        self.assertEqual(self.observation("storage_write_completions", record)["value"], 4)
        self.assertEqual(self.observation("ssd_device_queue_delay_mean", record)["value"], 26 / 8)
        record["summary"]["stage1_ssd_device_accepted"] = "0,0"
        self.assertEqual(self.observation("ssd_device_queue_delay_mean", record)["status"], "not_applicable")

    def test_baseline_reference_condition_dedup(self):
        baseline = self.record()
        reference = copy.deepcopy(baseline)
        reference["plan_row"].update(row_id="reference", campaign="ablation", variation="reference",
                                     changed_factor="reference", provenance={"not": "a modeling input"})
        reference["review_id"] = "reference-row"
        reference["identity_digest"] = "different-execution"
        self.assertEqual(collector.condition(baseline), collector.condition(reference))

    def test_condition_distinguishes_causal_inputs_and_workload_window(self):
        baseline = self.record()
        baseline_id = collector.condition(baseline)[0]
        for field, value in (("request_bytes", 4096), ("ssd_count", 2), ("sq_depth", 2048),
                             ("mode", "direct_raw")):
            changed = copy.deepcopy(baseline)
            changed["plan_row"][field] = value
            self.assertNotEqual(collector.condition(changed)[0], baseline_id)
        for scope, field, value in (("workload_window", "cache_capacity_bytes", 8192),
                                     ("workload_window", "logical_universe_requests", 8192),
                                     ("feature_environment", "GIDS_CACHE_REPLAY_HIERARCHY", "sidecar")):
            changed = copy.deepcopy(baseline)
            changed[scope][field] = value
            self.assertNotEqual(collector.condition(changed)[0], baseline_id)
        changed = copy.deepcopy(baseline)
        changed["requests"] = 262144
        self.assertNotEqual(collector.condition(changed)[0], baseline_id)

    def test_counterfactual_observations_are_not_hardware_candidates(self):
        record = self.record()
        self.assertEqual(self.observation("kernel_cycles", record)["role"], "hardware_candidate")
        record["plan_row"]["variation"] = "reference"
        self.assertEqual(self.observation("kernel_cycles", record)["role"], "hardware_candidate")
        record["plan_row"]["variation"] = "pcie_relief"
        self.assertEqual(self.observation("kernel_cycles", record)["role"], "mechanism")
        record["plan_row"]["variation"] = "baseline"
        record["feature"] = "native_off"
        self.assertEqual(self.observation("kernel_cycles", record)["role"], "mechanism")

    def test_catalog_has_unique_explicit_contracts_and_unsupported_gaps(self):
        catalog = collector.definitions.catalog()
        self.assertEqual(len(catalog["metrics"]), len(self.specs))
        for metric in catalog["metrics"]:
            for field in ("id", "unit", "population", "window", "definition", "role", "readiness"):
                self.assertTrue(metric[field], (metric["id"], field))
            self.assertTrue(metric["hardware_mapping_review_required"])
        self.assertIsNone(catalog["accuracy_thresholds"])
        self.assertIsNone(self.specs["hbm_refresh_count"]["adapter"])

    def test_hardware_template_deduplicates_and_never_copies_simulator_values(self):
        observed = self.observation("kernel_cycles")
        excluded = dict(observed, metric_id="excluded", role="mechanism")
        missing = dict(observed, metric_id="missing", status="missing", value=None)
        cid, settings = collector.condition(self.record())
        bundle = {"catalog_digest": "catalog", "conditions": {cid: settings, "unused": {}},
                  "observations": [observed, dict(observed, row_id="reference-row"), excluded, missing]}
        template = collector.hardware_template(bundle)
        self.assertEqual(len(template["observations"]), 1)
        self.assertEqual(set(template["conditions"]), {cid})
        entry = template["observations"][0]
        self.assertIsNone(entry["value"])
        for flag in ("independent_hardware", "condition_verified", "mapping_verified"):
            self.assertIs(entry[flag], False)
        self.assertEqual(entry["artifact"], {"path": "", "sha256": ""})
        self.assertEqual(entry["split"], "holdout")
        self.assertIn("NOT MEASURED", template["instructions"])
        self.assertEqual(template, collector.seal(template))

    def test_seal_is_idempotent_nonmutating_and_rejects_nan(self):
        original = {"value": None, "bundle_digest": "obsolete"}
        sealed = collector.seal(original)
        self.assertEqual(original["bundle_digest"], "obsolete")
        self.assertEqual(sealed, collector.seal(sealed))
        self.assertNotEqual(sealed["bundle_digest"], collector.seal({"value": 0})["bundle_digest"])
        with self.assertRaises(ValueError):
            collector.seal({"value": float("nan")})

    def test_write_new_never_overwrites(self):
        destination = self.directory / "nested" / "result.json"
        collector.write_new(destination, {"original": True})
        before = destination.read_bytes()
        with self.assertRaises(FileExistsError):
            collector.write_new(destination, {"replacement": True})
        self.assertEqual(destination.read_bytes(), before)

    def test_cli_existing_output_rejects_before_collection(self):
        with patch.object(collector, "collect") as collect, redirect_stdout(io.StringIO()) as output:
            code = collector.main(["collect", "--campaign", "unused", "--out-dir", str(self.directory)])
        self.assertEqual(code, 1)
        collect.assert_not_called()
        self.assertEqual(json.loads(output.getvalue())["error"], "output_directory_exists")

    def test_hardware_reseal_is_not_approval_and_cannot_overwrite(self):
        source = self.directory / "template.json"
        destination = self.directory / "sealed.json"
        source.write_text(json.dumps({"bundle_kind": "gids_v2_hardware_observations",
                                     "observations": [{"value": None, "independent_hardware": False}]}))
        self.assertEqual(collector.main(["seal-hardware", "--input", str(source), "--out", str(destination)]), 0)
        value = json.loads(destination.read_text())
        self.assertIsNone(value["observations"][0]["value"])
        self.assertIs(value["observations"][0]["independent_hardware"], False)
        before = destination.read_bytes()
        with redirect_stdout(io.StringIO()):
            self.assertEqual(collector.main(["seal-hardware", "--input", str(source), "--out", str(destination)]), 1)
        self.assertEqual(destination.read_bytes(), before)

    def test_hardware_reseal_rejects_wrong_kind(self):
        source, destination = self.directory / "wrong.json", self.directory / "never.json"
        source.write_text(json.dumps({"bundle_kind": "gids_v2_metric_observations"}))
        with redirect_stdout(io.StringIO()):
            self.assertEqual(collector.main(["seal-hardware", "--input", str(source), "--out", str(destination)]), 1)
        self.assertFalse(destination.exists())

    def test_recorded_environment_restores_after_normal_and_exception_exit(self):
        root = self.environment_fixture("environment", {"GIDS_METRIC_TEST": "recorded"})
        for raise_inside in (False, True):
            with self.subTest(raise_inside=raise_inside), patch.dict(os.environ, {
                    "GIDS_METRIC_TEST": "original", "CUDA_METRIC_TEST": "original-cuda",
                    "METRIC_UNRELATED": "unchanged"}):
                before = dict(os.environ)
                try:
                    with collector.recorded_environment([root]):
                        self.assertEqual(os.environ["GIDS_METRIC_TEST"], "recorded")
                        self.assertNotIn("CUDA_METRIC_TEST", os.environ)
                        self.assertEqual(os.environ["METRIC_UNRELATED"], "unchanged")
                        os.environ["ACCELSIM_METRIC_NEW"] = "temporary"
                        if raise_inside:
                            raise RuntimeError("fixture exception")
                except RuntimeError:
                    if not raise_inside:
                        raise
                self.assertEqual(dict(os.environ), before)

    def test_recorded_environment_rejects_mixed_invalid_or_wrong_interpreter(self):
        first = self.environment_fixture("first", {"GIDS_METRIC_TEST": "one"})
        mixed = self.environment_fixture("mixed", {"GIDS_METRIC_TEST": "two"})
        irrelevant = self.environment_fixture("irrelevant", {"PATH": "not-authorized"})
        numeric = self.environment_fixture("numeric", {"GIDS_METRIC_TEST": 1})
        interpreter = self.environment_fixture("interpreter", {}, "/not/the/current/python")
        before = dict(os.environ)
        for roots in ([first, mixed], [irrelevant], [numeric], [interpreter]):
            with self.subTest(roots=roots), self.assertRaises(ValueError):
                with collector.recorded_environment(roots):
                    self.fail("invalid environment was accepted")
            self.assertEqual(dict(os.environ), before)


if __name__ == "__main__":
    unittest.main()
