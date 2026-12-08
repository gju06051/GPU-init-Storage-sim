"""Synthetic offline contract fixtures only: no physical measurements or launches."""
from contextlib import redirect_stderr, redirect_stdout
from copy import deepcopy
import hashlib
import io
import json
import math
from pathlib import Path
import tempfile
import unittest

import paired_workload_calibration as paired


class PairedWorkloadCalibrationTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.sources = [self.artifact("source.txt", "fixture workload source", "workload_source"),
                        self.artifact("data.txt", "fixture input data", "dataset")]
        self.signature = {
            "workload": {"name": "synthetic-query-q6", "revision": "fixture-r1"},
            "dataset": {"name": "synthetic-fixture", "seed": 1, "rows": 256},
            "parameters": {"selectivity": 0.01},
            "placement": {"io_path": "bam_gpu_initiated", "payload": "storage", "scratch": "hbm"},
            "roi": {"name": "query_only", "warmup_included": False},
            "cache": {"mode": "cold", "bytes": 1048576},
            "profile": {"gpu_model": "fixture_gpu", "storage_device_model": "fixture_ssd",
                        "storage_device_count": 1, "gpu_clock_mhz": 1000},
            "measurement_protocol": {"protocol_id": "fixture-v1", "timer": "completed_roi"}}
        self.metric = {"metric_id": "throughput", "unit": "MIOPS", "window": "query_only",
                       "population": "completed_logical_requests"}
        self.case = {"case_id": "case0", "candidate_id": "fixture_candidate", "split": "fit",
                     "split_group": "fixture_dataset0", "ready_to_run": True, "readiness_issues": [],
                     "signature": deepcopy(self.signature),
                     "source_artifacts": [{"role": art["role"], "sha256": art["sha256"]} for art in self.sources],
                     "metrics": [deepcopy(self.metric)]}
        self.plan = {"schema_version": 1, "kind": "paired_workload_calibration_plan", "frozen": True,
                     "min_hardware_repeats": 3, "cases": [self.case]}
        self.sim = self.bundle("simulation", [self.make_run("simulation", "sim0", 12)])
        self.hardware = self.bundle("hardware", [self.make_run("hardware", "hw" + str(index), value)
                                                for index, value in enumerate((9, 10, 11))])

    def artifact(self, name, content, role=None):
        path = self.root / name
        path.write_text("Synthetic unit-test evidence, NOT hardware results.\n" + content)
        artifact = {"path": name, "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
        if role:
            artifact["role"] = role
        return artifact

    def make_run(self, kind, run_id, value, case=None):
        case = case or self.case
        evidence = {"complete": True, "clean_drain": True, "correctness_passed": True,
                    "mapping_reviewed": True, "tool_version": "synthetic contract fixture v1",
                    "protocol": {"synthetic_test": True, "not_physical_results": True},
                    "raw_artifact": self.artifact(run_id + ".txt", f"{kind} {run_id}: {value}"),
                    "source_artifacts": deepcopy(self.sources)}
        if kind == "hardware":
            evidence.update(independent_hardware=True, condition_verified=True)
        return {"run_id": run_id, "case_id": case["case_id"], "split": case["split"],
                "signature": deepcopy(case["signature"]),
                "backend": {"kind": "physical" if kind == "hardware" else "simulation",
                            "io_path": case["signature"]["placement"]["io_path"],
                            "synthetic_backing": kind == "simulation"},
                "evidence": evidence,
                "metrics": [dict(metric, value=value, raw_counter_name="fixture_completed / fixture_roi_us")
                            for metric in case["metrics"]]}

    def bundle(self, kind, runs):
        return {"schema_version": 1, "kind": "paired_workload_runs", "run_kind": kind,
                "plan_digest": paired.canonical_digest(self.plan), "runs": runs}

    def reseal(self):
        for bundle in (self.sim, self.hardware):
            bundle["plan_digest"] = paired.canonical_digest(self.plan)

    def result(self):
        return paired.compare(self.plan, self.sim, self.hardware, self.root)

    def invalid(self, expected):
        report = self.result()
        self.assertEqual(report["status"], "INVALID", report)
        self.assertIn(expected, " ".join(report["errors"]))
        self.assertEqual(report["groups"], [])
        self.assertEqual(report["per_condition"], [])
        self.assertIsNone(report["hardware_mse"])

    def add_case(self, field, value, split="fit"):
        index = len(self.plan["cases"])
        case = deepcopy(self.case)
        case.update(case_id=f"case{index}", split_group=f"dataset_group{index}", split=split)
        section, key = field
        case["signature"][section][key] = value
        self.plan["cases"].append(case)
        self.sim["runs"].append(self.make_run("simulation", f"sim_case{index}", 12, case))
        self.hardware["runs"].extend(self.make_run("hardware", f"hw_case{index}_repeat{r}", value, case)
                                     for r, value in enumerate((9, 10, 11)))
        self.reseal()
        return case

    def test_ready_statistics_are_not_a_calibration_claim(self):
        result = self.result()
        self.assertEqual(result["status"], "READY_FOR_REVIEW", result)
        self.assertFalse(result["hardware_calibrated"])
        self.assertFalse(result["hardware_accuracy_established"])
        self.assertFalse(result["automatic_fitting_performed"])
        self.assertIsNone(result["hardware_mse"])
        row = result["per_condition"][0]
        self.assertEqual((row["hardware_mean"], row["simulation_mean"], row["delta"]), (10, 12, 2))
        self.assertEqual((row["hardware_n"], row["hardware_sample_stdev"]), (3, 1))
        self.assertAlmostEqual(row["hardware_mean_standard_error"], 1 / math.sqrt(3))
        metric = result["groups"][0]["metrics"]
        self.assertEqual((metric["mse"], metric["rmse"], metric["mae"]), (4, 2, 2))
        self.assertAlmostEqual(metric["mape_percent"], 20)
        self.assertIsNone(metric["confidence_interval"])
        self.assertIsNone(metric["acceptance_threshold"])

    def test_empty_unfrozen_template_stays_not_ready(self):
        self.plan["frozen"] = False
        self.case.update(ready_to_run=False, readiness_issues=["adapter_not_implemented"], source_artifacts=[])
        self.case["signature"]["dataset"]["sha256"] = None
        self.sim["runs"] = []
        self.hardware["runs"] = []
        self.reseal()
        self.assertEqual(paired.validate_plan(self.plan)["template_case_count"], 1)
        result = self.result()
        self.assertEqual(result["status"], "NOT_READY")
        self.assertIsNone(result["hardware_mse"])
        self.assertEqual(result["groups"], [])

    def test_unfrozen_populated_plan_cannot_score(self):
        self.plan["frozen"] = False
        self.reseal()
        result = self.result()
        self.assertEqual(result["status"], "NOT_READY")
        self.assertEqual(result["groups"], [])

    def test_no_cases_is_not_ready_not_vacuous_success(self):
        self.plan["cases"] = []
        self.sim["runs"] = []
        self.hardware["runs"] = []
        self.reseal()
        result = self.result()
        self.assertEqual(result["status"], "NOT_READY")
        self.assertEqual(result["coverage"]["planned_case_metrics"], 0)

    def test_plan_cannot_lower_repeat_requirement(self):
        for value in (0, 1, 2, True, 3.0):
            with self.subTest(value=value):
                self.plan["min_hardware_repeats"] = value
                self.invalid("at_least_three_hardware_repeats_required")

    def test_fewer_hardware_repeats_not_ready(self):
        self.hardware["runs"].pop()
        self.assertEqual(self.result()["status"], "NOT_READY")

    def test_higher_predeclared_repeat_requirement_enforced(self):
        self.plan["min_hardware_repeats"] = 5
        self.reseal()
        self.assertEqual(self.result()["status"], "NOT_READY")

    def test_source_data_signature_and_roi_mismatches_rejected(self):
        original = deepcopy(self.hardware)
        for section, field, value in (("workload", "revision", "other"), ("dataset", "seed", 2),
                                      ("parameters", "selectivity", 0.1), ("placement", "payload", "hbm"),
                                      ("roi", "name", "end_to_end"), ("cache", "mode", "warm"),
                                      ("profile", "gpu_model", "other_gpu"),
                                      ("measurement_protocol", "protocol_id", "other")):
            with self.subTest(section=section):
                self.hardware = deepcopy(original)
                self.hardware["runs"][0]["signature"][section][field] = value
                self.invalid("run_signature_mismatch")

    def test_plan_digest_must_be_current(self):
        self.plan["frozen"] = False
        self.invalid("run_plan_digest_mismatch")

    def test_signature_preserves_boolean_integer_and_float_types(self):
        original = deepcopy(self.hardware)
        for section, field, value in (("dataset", "seed", True), ("dataset", "seed", 1.0),
                                      ("profile", "storage_device_count", True),
                                      ("roi", "warmup_included", 0)):
            with self.subTest(section=section, field=field, value=value):
                self.hardware = deepcopy(original)
                self.hardware["runs"][0]["signature"][section][field] = value
                self.invalid("run_signature_mismatch")

    def test_unknown_run_case_rejected(self):
        self.hardware["runs"][0]["case_id"] = "not_in_plan"
        self.invalid("unknown_run_case")

    def test_ready_signature_rejects_nested_blanks(self):
        for value in (None, "", "   ", {}, []):
            with self.subTest(value=value):
                self.case["signature"]["parameters"]["semantic_value"] = value
                self.invalid("ready_signature_contains_unresolved_values")

    def test_even_template_has_named_signature_sections(self):
        self.case["ready_to_run"] = False
        self.case["signature"]["parameters"] = {}
        self.invalid("missing_signature_section")

    def test_untyped_ready_flag_rejected(self):
        self.case["ready_to_run"] = 1
        self.invalid("ready_to_run_must_be_boolean")

    def test_valid_different_units_and_populations_have_separate_groups(self):
        metric = {"metric_id": "device_latency", "unit": "us", "window": "request_service",
                  "population": "completed_ssd_requests"}
        self.case["metrics"].append(metric)
        for bundle in (self.sim, self.hardware):
            for run in bundle["runs"]:
                run["metrics"].append(dict(metric, value=20, raw_counter_name="fixture_device_latency_us"))
        self.reseal()
        report = self.result()
        self.assertEqual(report["status"], "READY_FOR_REVIEW")
        self.assertEqual(len(report["groups"]), 2)
        self.assertEqual({group["group"]["unit"] for group in report["groups"]}, {"us", "MIOPS"})

    def test_plan_duplicate_case_id_rejected(self):
        self.plan["cases"].append(deepcopy(self.case))
        self.invalid("duplicate_case_id")

    def test_split_group_cannot_leak(self):
        case = self.add_case(("dataset", "seed"), 2, "holdout")
        case["split_group"] = self.case["split_group"]
        self.invalid("split_group_leaks_across_fit_holdout")

    def test_same_condition_cannot_leak_with_renamed_split_group(self):
        case = deepcopy(self.case)
        case.update(case_id="renamed", split="holdout", split_group="renamed")
        self.plan["cases"].append(case)
        self.invalid("condition_leaks_across_fit_holdout")

    def test_run_split_cannot_override_predeclared_assignment(self):
        self.hardware["runs"][0]["split"] = "holdout"
        self.invalid("run_split_mismatch")

    def test_different_queries_profiles_parameters_and_splits_never_pool(self):
        self.add_case(("workload", "name"), "synthetic-query-q3")
        self.add_case(("profile", "gpu_model"), "other_gpu")
        self.add_case(("cache", "mode"), "warm")
        self.add_case(("parameters", "selectivity"), 0.1)
        self.add_case(("dataset", "seed"), 2, "holdout")
        self.add_case(("roi", "name"), "end_to_end")
        result = self.result()
        self.assertEqual(result["status"], "READY_FOR_REVIEW", result)
        self.assertEqual(len(result["groups"]), 7)
        self.assertTrue(all(group["metrics"]["n_conditions"] == 1 for group in result["groups"]))

    def test_unit_window_population_mismatch_not_coerced(self):
        original = deepcopy(self.hardware)
        for field, value in (("unit", "IOPS"), ("window", "whole_run"), ("population", "ssd_ios")):
            with self.subTest(field=field):
                self.hardware = deepcopy(original)
                self.hardware["runs"][0]["metrics"][0][field] = value
                self.invalid("metric_descriptor_or_coverage_mismatch")

    def test_null_is_unavailable_not_zero(self):
        self.hardware["runs"][0]["metrics"][0]["value"] = None
        result = self.result()
        self.assertEqual(result["status"], "NOT_READY")
        self.assertEqual(result["groups"], [])

    def test_invalid_metric_values_rejected(self):
        for value in (True, "12", -1, float("nan"), float("inf"), float("-inf")):
            with self.subTest(value=value):
                self.hardware["runs"][0]["metrics"][0]["value"] = value
                self.assertEqual(self.result()["status"], "INVALID")

    def test_missing_value_requires_explicit_null(self):
        self.hardware["runs"][0]["metrics"][0].pop("value")
        self.invalid("metric_value_missing_use_null")

    def test_duplicate_metric_rejected(self):
        self.hardware["runs"][0]["metrics"].append(deepcopy(self.hardware["runs"][0]["metrics"][0]))
        self.invalid("duplicate_metric_id")

    def test_duplicate_hardware_run_id_rejected(self):
        self.hardware["runs"][1]["run_id"] = self.hardware["runs"][0]["run_id"]
        self.invalid("duplicate_run_id")

    def test_same_raw_file_not_three_independent_repetitions(self):
        self.hardware["runs"][1]["evidence"]["raw_artifact"] = deepcopy(self.hardware["runs"][0]["evidence"]["raw_artifact"])
        self.invalid("duplicate_hardware_raw_evidence")

    def test_copied_raw_file_not_independent_repetition(self):
        original = self.hardware["runs"][0]["evidence"]["raw_artifact"]
        target = self.root / "copied.txt"
        target.write_bytes((self.root / original["path"]).read_bytes())
        self.hardware["runs"][1]["evidence"]["raw_artifact"] = dict(original, path="copied.txt")
        self.invalid("duplicate_hardware_raw_evidence")

    def test_simulator_raw_cannot_be_renamed_hardware(self):
        self.hardware["runs"][0]["evidence"]["raw_artifact"] = deepcopy(self.sim["runs"][0]["evidence"]["raw_artifact"])
        self.invalid("hardware_raw_reuses_simulator_evidence")

    def test_simulator_raw_copy_cannot_be_hardware(self):
        original = self.sim["runs"][0]["evidence"]["raw_artifact"]
        (self.root / "fake-hardware.txt").write_bytes((self.root / original["path"]).read_bytes())
        self.hardware["runs"][0]["evidence"]["raw_artifact"] = dict(original, path="fake-hardware.txt")
        self.invalid("hardware_raw_reuses_simulator_evidence")

    def test_changed_raw_artifact_rejected(self):
        artifact = self.hardware["runs"][0]["evidence"]["raw_artifact"]
        (self.root / artifact["path"]).write_text("changed after sealing")
        self.invalid("artifact_hash_mismatch")

    def test_changed_source_artifact_rejected(self):
        (self.root / self.sources[0]["path"]).write_text("changed source")
        self.invalid("artifact_hash_mismatch")

    def test_source_revision_hash_mismatch_rejected(self):
        replacement = self.artifact("different-source.txt", "different workload", "workload_source")
        self.hardware["runs"][0]["evidence"]["source_artifacts"][0] = replacement
        self.invalid("shared_source_artifact_mismatch")

    def test_backend_binaries_can_differ_shared_sources_cannot(self):
        self.sim["runs"][0]["evidence"]["source_artifacts"].append(self.artifact("sim.bin", "simulator build", "binary"))
        for run in self.hardware["runs"]:
            run["evidence"]["source_artifacts"].append(self.artifact("hw.bin", "hardware build", "binary"))
        self.assertEqual(self.result()["status"], "READY_FOR_REVIEW")

    def test_hardware_requires_real_non_synthetic_backend(self):
        self.hardware["runs"][0]["backend"]["synthetic_backing"] = True
        self.invalid("hardware_synthetic_backing_forbidden")

    def test_backend_cannot_be_relabelled_simulation(self):
        self.hardware["runs"][0]["backend"]["kind"] = "simulation"
        self.invalid("wrong_backend_kind")

    def test_io_path_must_match_declared_mapping(self):
        self.hardware["runs"][0]["backend"]["io_path"] = "host_initiated_gds"
        self.invalid("run_io_path_mismatch")

    def test_gate_failure_is_not_silently_excluded(self):
        baseline = deepcopy(self.hardware)
        for gate in ("complete", "clean_drain", "correctness_passed", "mapping_reviewed",
                     "independent_hardware", "condition_verified"):
            with self.subTest(gate=gate):
                self.hardware = deepcopy(baseline)
                self.hardware["runs"].append(self.make_run("hardware", "extra", 10))
                self.hardware["runs"][0]["evidence"][gate] = False
                result = self.result()
                self.assertEqual(result["status"], "NOT_READY")
                self.assertEqual(result["groups"], [])

    def test_simulator_clean_drain_required(self):
        self.sim["runs"][0]["evidence"]["clean_drain"] = False
        self.assertEqual(self.result()["status"], "NOT_READY")

    def test_gate_requires_boolean_not_truthy_string(self):
        self.hardware["runs"][0]["evidence"]["complete"] = "true"
        self.invalid("missing_boolean_evidence")

    def test_raw_counter_mapping_required(self):
        self.hardware["runs"][0]["metrics"][0]["raw_counter_name"] = ""
        self.invalid("missing_text:raw_counter_name")

    def test_ready_plan_requires_real_profile(self):
        self.case["signature"]["profile"]["storage_device_model"] = None
        self.invalid("ready_signature_contains_unresolved_values")

    def test_ready_profile_requires_storage_count(self):
        self.case["signature"]["profile"].pop("storage_device_count")
        self.invalid("invalid_storage_device_count")

    def test_native_no_storage_requires_explicit_not_applicable(self):
        self.case["signature"]["profile"].update(storage_device_count=0, storage_device_model="not_applicable")
        self.case["signature"]["placement"]["io_path"] = "native_gpu_memory"
        self.assertEqual(paired.validate_plan(self.plan)["ready_case_count"], 1)

    def test_ready_case_requires_source_and_dataset_digests(self):
        self.case["source_artifacts"] = []
        self.invalid("ready_case_missing_workload_or_dataset_digest")

    def test_zero_reference_excludes_only_relative_metrics(self):
        for run in self.hardware["runs"]:
            run["metrics"][0]["value"] = 0
        result = self.result()
        metric = result["groups"][0]["metrics"]
        self.assertEqual(metric["mse"], 144)
        self.assertIsNone(metric["mape_percent"])
        self.assertEqual(metric["relative_zero_reference_conditions"], 1)

    def test_overflow_cannot_emit_infinite_mse(self):
        self.sim["runs"][0]["metrics"][0]["value"] = 1e308
        self.assertEqual(self.result()["status"], "INVALID")
        self.assertEqual(self.result()["groups"], [])

    def test_simulation_repeats_averaged_not_hardware_count(self):
        self.sim["runs"].append(self.make_run("simulation", "sim1", 14))
        row = self.result()["per_condition"][0]
        self.assertEqual((row["simulation_mean"], row["hardware_n"]), (13, 3))

    def test_duplicate_json_keys_and_nonfinite_constants_rejected(self):
        path = self.root / "bad.json"
        for content in ('{"x":1,"x":2}', '{"x":NaN}', '{"x":Infinity}'):
            path.write_text(content)
            with self.assertRaises(ValueError):
                paired.read_bundle(path)

    def test_cli_validate_and_new_only_comparison(self):
        paths = {}
        for name, value in (("plan", self.plan), ("sim", self.sim), ("hardware", self.hardware)):
            path = self.root / (name + ".json")
            path.write_text(json.dumps(value))
            paths[name] = str(path)
        with redirect_stdout(io.StringIO()):
            self.assertEqual(paired.main(["validate", "--plan", paths["plan"]]), 0)
            argv = ["compare", "--plan", paths["plan"], "--sim", paths["sim"],
                    "--hardware", paths["hardware"], "--out", str(self.root / "report.json")]
            self.assertEqual(paired.main(argv), 0)
        before = (self.root / "report.json").read_bytes()
        with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            paired.main(argv)
        self.assertEqual((self.root / "report.json").read_bytes(), before)


if __name__ == "__main__":
    unittest.main()
