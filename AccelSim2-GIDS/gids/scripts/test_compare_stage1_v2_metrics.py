"""Synthetic offline contract fixtures, NOT hardware accuracy measurements."""
from copy import deepcopy
from contextlib import redirect_stderr, redirect_stdout
import hashlib
import io
import json
import math
from pathlib import Path
import tempfile
import unittest

import compare_stage1_v2_metrics as comparator


def seal(bundle):
    bundle.pop("bundle_digest", None)
    bundle["bundle_digest"] = comparator.canonical_digest(bundle)
    return bundle


class ComparisonContractTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.raw = self.root / "synthetic-physical-repeat-fixture.txt"
        self.raw.write_text("Synthetic unit-test fixture only: repetitions 9, 10, 11.\n")
        self.raw_hash = hashlib.sha256(self.raw.read_bytes()).hexdigest()
        self.settings = dict(profile="a100_gen4", product="optane", request_bytes=512,
                             mode="cold_storage", cache_series="fixed_1gib", actual_requests=262144,
                             device_count=10, sq_depth=1024)
        self.cid = comparator.canonical_digest(self.settings)
        self.sim = seal(dict(schema_version=1, bundle_kind="gids_v2_metric_observations",
            catalog_digest="synthetic-catalog", evidence=dict(complete=True, source_digest="synthetic-source", artifact_hashes=[]),
            conditions={self.cid: self.settings}, observations=[self.sim_observation(12)]))
        self.hardware = seal(dict(schema_version=1, bundle_kind="gids_v2_hardware_observations",
            catalog_digest="synthetic-catalog", conditions=deepcopy(self.sim["conditions"]),
            observations=[self.hardware_observation(value, str(index)) for index, value in enumerate((9, 10, 11))]))

    def sim_observation(self, value, row="reference", cid=None, metric="throughput"):
        return dict(condition_id=cid or self.cid, row_id=row, metric_id=metric, value=value,
                    status="available", unit="MIOPS", window="whole_run", population="logical_requests",
                    role="hardware_candidate", hardware_mapping_review_required=True)

    def hardware_observation(self, value, repeat, cid=None, metric="throughput", split="holdout"):
        return dict(condition_id=cid or self.cid, metric_id=metric, value=value, repeat_id=repeat,
            unit="MIOPS", window="whole_run", population="logical_requests", split=split,
            independent_hardware=True, condition_verified=True, mapping_verified=True,
            artifact=dict(path=self.raw.name, sha256=self.raw_hash), tool_version="synthetic fixture v1",
            raw_counter_name="synthetic_completed_requests / synthetic_elapsed_us",
            measurement_protocol="Synthetic unit test, not physical measurements",
            hardware_configuration={"synthetic": True})

    def result(self):
        return comparator.compare(seal(self.sim), seal(self.hardware), self.root)

    def invalid(self, message):
        report = self.result()
        self.assertEqual(report["status"], "INVALID", report)
        self.assertIn(message, " ".join(report["errors"]))
        self.assertEqual(report["groups"], [])
        self.assertEqual(report["per_condition"], [])
        self.assertIsNone(report["hardware_mse"])

    def add_condition(self, overrides, simvalue=18, hardwarevalues=(19, 20, 21), split="holdout"):
        settings = dict(self.settings, **overrides)
        cid = comparator.canonical_digest(settings)
        self.sim["conditions"][cid] = settings
        self.hardware["conditions"][cid] = deepcopy(settings)
        self.sim["observations"].append(self.sim_observation(simvalue, row=cid, cid=cid))
        self.hardware["observations"].extend(self.hardware_observation(v, str(i), cid=cid, split=split)
                                             for i, v in enumerate(hardwarevalues))
        return cid

    def test_ready_means_statistics_and_no_accuracy_claim(self):
        report = self.result()
        self.assertEqual(report["status"], "READY_FOR_REVIEW")
        row = report["per_condition"][0]
        self.assertEqual((row["hardware_mean"], row["simulation_mean"], row["delta"]), (10, 12, 2))
        self.assertEqual((row["hardware_n"], row["hardware_sample_stdev"]), (3, 1))
        self.assertAlmostEqual(row["hardware_mean_standard_error"], 1 / math.sqrt(3))
        metrics = report["groups"][0]["metrics"]
        self.assertEqual((metrics["mae"], metrics["mse"], metrics["rmse"]), (2, 4, 2))
        self.assertAlmostEqual(metrics["relative_rmse"], .2)
        self.assertAlmostEqual(metrics["mape_percent"], 20)
        self.assertAlmostEqual(metrics["wape_percent"], 20)
        self.assertAlmostEqual(metrics["nrmse_mean_abs_reference"], .2)
        self.assertIsNone(report["hardware_mse"])
        self.assertFalse(report["hardware_accuracy_established"])
        self.assertFalse(report["hardware_calibrated"])
        self.assertIsNone(metrics["confidence_interval"])
        self.assertIsNone(metrics["r_squared"])

    def test_blank_template_is_not_ready_not_zero_mse(self):
        for row in self.hardware["observations"]:
            row.update(value=None, independent_hardware=False, condition_verified=False, mapping_verified=False,
                       repeat_id=None, artifact={"path": None, "sha256": None})
        report = self.result()
        self.assertEqual(report["status"], "NOT_READY")
        self.assertEqual(report["groups"], [])
        self.assertIsNone(report["hardware_mse"])

    def test_simulation_references_average_not_independent_hardware_repeats(self):
        self.sim["observations"].append(self.sim_observation(14, row="reference-repeat"))
        # Counterfactual rows sharing the same physical condition cannot influence accuracy.
        counterfactual = self.sim_observation(1000, row="mechanism-repeat")
        counterfactual["role"] = "mechanism"
        self.sim["observations"].append(counterfactual)
        row = self.result()["per_condition"][0]
        self.assertEqual((row["simulation_mean"], row["simulation_observation_count"], row["hardware_n"]), (13, 2, 3))
        self.hardware["observations"] = self.hardware["observations"][:2]
        self.assertEqual(self.result()["status"], "NOT_READY")

    def test_same_artifact_can_contain_distinct_repeat_records(self):
        self.assertEqual(self.result()["status"], "READY_FOR_REVIEW")
        self.assertEqual(len({r["artifact"]["sha256"] for r in self.hardware["observations"]}), 1)

    def test_duplicate_sim_row_metric_rejected(self):
        self.sim["observations"].append(deepcopy(self.sim["observations"][0]))
        self.invalid("duplicate_simulation_row_metric")

    def test_duplicate_hardware_repeat_rejected(self):
        self.hardware["observations"][2]["repeat_id"] = "0"
        self.invalid("duplicate_hardware_repeat_key")

    def test_fit_holdout_condition_leak_rejected(self):
        self.hardware["observations"][2]["split"] = "fit"
        self.invalid("condition_leaks_across_fit_and_holdout")

    def test_fit_holdout_groups_remain_separate(self):
        self.add_condition({"device_count": 8}, split="fit")
        report = self.result()
        self.assertEqual(report["status"], "READY_FOR_REVIEW")
        self.assertEqual({g["group"]["split"] for g in report["groups"]}, {"fit", "holdout"})
        self.assertEqual(len(report["groups"]), 2)

    def test_condition_weighting_not_repeat_weighting(self):
        self.add_condition({"device_count": 8}, simvalue=16)
        self.hardware["observations"].append(self.hardware_observation(10, "fourth"))
        metrics = self.result()["groups"][0]["metrics"]
        self.assertEqual(metrics["n_conditions"], 2)
        self.assertEqual((metrics["mae"], metrics["mse"]), (3, 10))
        self.assertAlmostEqual(metrics["rmse"], math.sqrt(10))
        self.assertAlmostEqual(metrics["nrmse_mean_abs_reference"], math.sqrt(10) / 15)
        self.assertAlmostEqual(metrics["relative_rmse"], .2)
        self.assertAlmostEqual(metrics["wape_percent"], 20)

    def test_heterogeneous_group_settings_not_pooled(self):
        for field, value in (("profile", "h100_gen5"), ("product", "samsung"),
                             ("request_bytes", 4096), ("mode", "direct_raw"), ("cache_series", "fixed_16mib")):
            self.add_condition({field: value})
        report = self.result()
        self.assertEqual(len(report["groups"]), 6)
        self.assertTrue(all(g["metrics"]["n_conditions"] == 1 for g in report["groups"]))
        self.assertIsNone(report["hardware_mse"])

    def test_zero_references_absolute_errors_and_relative_coverage(self):
        cid = self.add_condition({"device_count": 8}, simvalue=1, hardwarevalues=(0, 0, 0))
        metrics = self.result()["groups"][0]["metrics"]
        self.assertEqual(metrics["mse"], 2.5)
        self.assertEqual(metrics["relative_nonzero_reference_conditions"], 1)
        self.assertEqual(metrics["relative_excluded_condition_ids"], [cid])
        self.assertAlmostEqual(metrics["mape_percent"], 20)
        self.assertAlmostEqual(metrics["wape_percent"], 30)

    def test_all_zero_reference_relative_scores_are_null(self):
        for row in self.hardware["observations"]:
            row["value"] = 0
        metrics = self.result()["groups"][0]["metrics"]
        self.assertEqual(metrics["mse"], 144)
        for field in ("relative_rmse", "mape_percent", "wape_percent", "nrmse_mean_abs_reference"):
            self.assertIsNone(metrics[field])

    def test_missing_simulation_value_never_imputed_zero(self):
        self.sim["observations"][0].update(value=None, status="missing")
        report = self.result()
        self.assertEqual(report["status"], "NOT_READY")
        self.assertEqual(report["groups"], [])
        self.assertIn("simulation_value_missing", [i["reason"] for i in report["readiness_issues"]])

    def test_nonavailable_simulation_must_be_null(self):
        self.sim["observations"][0].update(value=0, status="unsupported")
        self.invalid("unavailable_metric_must_be_null")

    def test_insufficient_repeats_and_stricter_repeat_rule(self):
        for count in (1, 2):
            with self.subTest(count=count):
                hardware = deepcopy(self.hardware)
                hardware["observations"] = hardware["observations"][:count]
                self.assertEqual(comparator.compare(self.sim, seal(hardware), self.root)["status"], "NOT_READY")
        self.assertEqual(comparator.compare(self.sim, self.hardware, self.root, 4)["status"], "NOT_READY")
        self.assertEqual(comparator.compare(self.sim, self.hardware, self.root, 2)["status"], "INVALID")

    def test_unverified_hardware_cannot_be_scored(self):
        for field in ("independent_hardware", "condition_verified", "mapping_verified"):
            with self.subTest(field=field):
                hardware = deepcopy(self.hardware)
                for row in hardware["observations"]:
                    row[field] = False
                report = comparator.compare(self.sim, seal(hardware), self.root)
                self.assertEqual(report["status"], "NOT_READY")
                self.assertEqual(report["groups"], [])

    def test_mechanism_only_condition_is_ineligible(self):
        self.sim["observations"][0]["role"] = "mechanism"
        self.invalid("metric_or_condition_is_not_hardware_candidate")

    def test_descriptor_mismatches_fail_closed(self):
        for field in comparator.DESCRIPTORS:
            with self.subTest(field=field):
                hardware = deepcopy(self.hardware)
                hardware["observations"][0][field] = "incompatible"
                report = comparator.compare(self.sim, seal(hardware), self.root)
                self.assertEqual(report["status"], "INVALID")
                self.assertIn("hardware_metric_descriptor_mismatch", report["errors"])

    def test_unknown_metric_rejected(self):
        self.hardware["observations"][0]["metric_id"] = "fabricated_p999"
        self.invalid("unknown_hardware_condition_or_metric")

    def test_condition_settings_tamper_rejected(self):
        self.hardware["conditions"][self.cid]["sq_depth"] = 2048
        self.invalid("condition_digest_mismatch")

    def test_valid_but_unplanned_condition_rejected(self):
        settings = dict(self.settings, sq_depth=2048)
        cid = comparator.canonical_digest(settings)
        self.hardware["conditions"][cid] = settings
        self.invalid("hardware_condition_alignment_mismatch")

    def test_catalog_mismatch_rejected(self):
        self.hardware["catalog_digest"] = "another-catalog"
        self.invalid("catalog_digest_mismatch")

    def test_bundle_digest_required_and_changes_rejected(self):
        for key in ("sim", "hardware"):
            with self.subTest(key=key):
                sim, hardware = deepcopy(self.sim), deepcopy(self.hardware)
                (sim if key == "sim" else hardware).pop("bundle_digest")
                self.assertEqual(comparator.compare(sim, hardware, self.root)["status"], "INVALID")
        self.sim["observations"][0]["value"] = 999
        self.assertEqual(comparator.compare(self.sim, self.hardware, self.root)["status"], "INVALID")

    def test_complete_simulation_evidence_required(self):
        self.sim["evidence"]["complete"] = False
        self.invalid("simulation_evidence_incomplete")

    def test_simulator_artifact_registry_mandatory_and_hashes_well_formed(self):
        for bad in (None, "not-a-list", ["short-hash"], [1]):
            with self.subTest(bad=bad):
                sim = deepcopy(self.sim)
                sim["evidence"]["artifact_hashes"] = bad
                report = comparator.compare(seal(sim), self.hardware, self.root)
                self.assertEqual(report["status"], "INVALID")
                self.assertIn("invalid_simulation_artifact_hash_registry", report["errors"])
        self.sim["evidence"].pop("artifact_hashes")
        self.invalid("invalid_simulation_artifact_hash_registry")

    def test_boolean_schema_version_rejected(self):
        self.hardware["schema_version"] = True
        self.invalid("invalid_bundle_schema_or_kind")

    def test_negative_and_bool_values_rejected(self):
        for value in (-1, True, "12"):
            for kind in ("simulation", "hardware"):
                with self.subTest(value=value, kind=kind):
                    sim, hardware = deepcopy(self.sim), deepcopy(self.hardware)
                    (sim if kind == "simulation" else hardware)["observations"][0]["value"] = value
                    report = comparator.compare(seal(sim), seal(hardware), self.root)
                    self.assertEqual(report["status"], "INVALID")

    def test_nonfinite_values_cannot_be_sealed_or_compared(self):
        for value in (float("nan"), float("inf"), -float("inf")):
            with self.subTest(value=value):
                sim = deepcopy(self.sim)
                sim["observations"][0]["value"] = value
                with self.assertRaises(ValueError):
                    seal(sim)
                self.assertEqual(comparator.compare(sim, self.hardware, self.root)["status"], "INVALID")

    def test_derived_overflow_fails_closed(self):
        self.sim["observations"][0]["value"] = 1e308
        report = self.result()
        self.assertEqual(report["status"], "INVALID")
        json.dumps(report, allow_nan=False)

    def test_missing_artifact_rejected(self):
        self.hardware["observations"][0]["artifact"]["path"] = "absent-fixture.txt"
        self.assertEqual(self.result()["status"], "INVALID")

    def test_artifact_hash_mismatch_rejected(self):
        self.hardware["observations"][0]["artifact"]["sha256"] = "0" * 64
        self.invalid("hardware_artifact_hash_mismatch")

    def test_simulation_raw_artifact_cannot_be_hardware_reference(self):
        self.sim["evidence"]["artifact_hashes"] = [self.raw_hash]
        self.invalid("hardware_artifact_reuses_simulator_evidence")

    def test_missing_measurement_metadata_rejected(self):
        self.hardware["observations"][0].pop("measurement_protocol")
        self.invalid("missing_hardware_measurement_metadata")

    def test_populated_hardware_requires_named_raw_counter(self):
        self.hardware["observations"][0].pop("raw_counter_name")
        self.invalid("missing_hardware_measurement_metadata:raw_counter_name")

    def test_blank_or_nontext_raw_counter_rejected(self):
        for value in ("   ", True, ["counter"]):
            with self.subTest(value=value):
                hardware = deepcopy(self.hardware)
                hardware["observations"][0]["raw_counter_name"] = value
                report = comparator.compare(self.sim, seal(hardware), self.root)
                self.assertEqual(report["status"], "INVALID")
                self.assertIn("missing_text:raw_counter_name", report["errors"])

    def test_boolean_metadata_not_an_explicit_protocol(self):
        self.hardware["observations"][0]["measurement_protocol"] = True
        self.invalid("invalid_hardware_measurement_metadata:measurement_protocol")

    def test_partial_coverage_not_falsely_ready(self):
        self.add_condition({"device_count": 8})
        self.hardware["observations"] = self.hardware["observations"][:3]
        report = self.result()
        self.assertEqual(report["status"], "PARTIAL_READY")
        self.assertEqual(report["coverage"]["unscored_condition_metrics"], 1)

    def test_json_duplicate_keys_and_nonfinite_literals_rejected(self):
        for text in ('{"a":1,"a":2}', '{"value":NaN}', '{"value":Infinity}'):
            path = self.root / "invalid.json"
            path.write_text(text)
            with self.assertRaises(ValueError):
                comparator.read_bundle(path)

    def test_cli_new_only_output_and_status(self):
        simpath, hwpath, out = [self.root / p for p in ("sim.json", "hardware.json", "report.json")]
        simpath.write_text(json.dumps(self.sim))
        hwpath.write_text(json.dumps(self.hardware))
        args = ["--sim", str(simpath), "--hardware", str(hwpath), "--out", str(out)]
        with redirect_stdout(io.StringIO()):
            self.assertEqual(comparator.main(args), 0)
        prior = out.read_bytes()
        self.assertEqual(json.loads(prior)["status"], "READY_FOR_REVIEW")
        with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            comparator.main(args)
        self.assertEqual(out.read_bytes(), prior)


if __name__ == "__main__":
    unittest.main()
