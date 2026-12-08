#!/usr/bin/env python3
"""Independent plan and attribution regression tests; no simulator required."""
import unittest
import copy
import csv
import json
import tempfile
from dataclasses import asdict
from pathlib import Path
from unittest.mock import patch

import analyze_stage1_ssd_scaling as analysis
import run_stage1_knee_sweep as knee
import run_stage1_ssd_scaling_matrix as scaling


class KneePlanTests(unittest.TestCase):
    def test_frozen_extension_preserves_base_and_one_factor_contract(self):
        extension, base = knee.load_inputs(knee.DEFAULT_MANIFEST)
        total = 0
        targets = []
        for count in extension["ssd_counts"]:
            derived = knee.derived_manifest(extension, base, count)
            self.assertEqual(scaling.validate_manifest(derived, knee.DEFAULT_MANIFEST), [])
            rows = scaling.build_plan(derived, products={extension["synthetic_product"]},
                                      campaigns={"one_factor_ablation"})
            self.assertEqual(scaling.validate_plan(rows, derived), [])
            self.assertEqual(len(rows), 14)
            self.assertEqual({r.provenance for r in rows}, {"linear_projection"})
            self.assertEqual({r.target_miops / count for r in rows}, {5.1})
            self.assertEqual({r.logical_requests for r in rows}, {262144})
            total += len(rows)
            targets.append(rows[0].target_miops)
        self.assertEqual(total, 84)
        self.assertEqual(targets, [5.1, 10.2, 20.4, 40.8, 81.6, 163.2])
        original = knee.read_frozen(knee.DEFAULT_MANIFEST.parent / extension["base_manifest"])
        self.assertEqual(knee.digest(original), extension["base_manifest_digest"])

    def test_plan_record_round_trip(self):
        extension, base = knee.load_inputs(knee.DEFAULT_MANIFEST)
        row = scaling.build_plan(knee.derived_manifest(extension, base, 1),
                                 campaigns={"one_factor_ablation"})[0]
        record = {k: str(v) for k, v in asdict(row).items()}
        self.assertEqual(analysis.plan_from_record(record), row)


class AttributionTests(unittest.TestCase):
    @staticmethod
    def synthetic_shift_rows(pressure_count=1):
        extension, base = knee.load_inputs(knee.DEFAULT_MANIFEST)
        records = []
        for count in extension["ssd_counts"]:
            rows = scaling.build_plan(
                knee.derived_manifest(extension, base, count),
                campaigns={"one_factor_ablation"}, products={extension["synthetic_product"]},
                profiles={"bam_a100_pcie4"},
            )
            for row in rows:
                if row.variation not in {"reference", "pcie_bw_double"}:
                    continue
                ratios = ({1: .91, 2: .95, 4: .8, 8: .7, 16: .5, 32: .3}
                          if row.variation == "reference" else
                          {1: .98, 2: .95, 4: .95, 8: .7, 16: .5, 32: .3})
                throughput = row.target_miops * ratios[count]
                cycles = row.logical_requests * row.core_clock_mhz / throughput
                pressure = (100 if row.variation == "reference" else 50) if count == pressure_count else 0
                record = {key: str(value) for key, value in asdict(row).items()}
                record.update(
                    simulated_logical_requests="262144", request_scale_divisor="1",
                    full_size=True, whole_run_miops=throughput,
                    summary={"sim_cycles": str(cycles), "gids_total_pcie_fabric_queue_delay": str(pressure)},
                )
                records.append(record)
        return records, extension

    @staticmethod
    def pcie_knee(report):
        return next(row for row in report["knees"]
                    if row["profile"] == "bam_a100_pcie4" and row["variation"] == "pcie_bw_double")

    def test_zero_pressure_does_not_establish_causality(self):
        ref = {"row_id": "ref", "summary": {"sim_cycles": "100", "gids_total_control_admission_wait_cycles": "0"}}
        row = {"row_id": "row", "changed_factor": "control_queue_depth",
               "summary": {"sim_cycles": "80", "gids_total_control_admission_wait_cycles": "0"}}
        self.assertEqual(analysis.paired_effect(ref, row)["evidence"], "inactive_reference_resource")

    def test_missing_pressure_is_not_zero(self):
        ref = {"row_id": "ref", "summary": {"sim_cycles": "100"}}
        row = {"row_id": "row", "changed_factor": "control_queue_depth", "summary": {"sim_cycles": "80"}}
        self.assertEqual(analysis.paired_effect(ref, row)["evidence"], "missing_pressure_counter")

    def test_knee_requires_observed_transition(self):
        def points(values):
            return [{"ssd_count": str(2 ** i), "target_miops": "10", "whole_run_miops": x} for i, x in enumerate(values)]
        self.assertEqual(analysis.discrete_knee(points([10, 9.5, 8]), .9), 4)
        self.assertIsNone(analysis.discrete_knee(points([8, 7, 6]), .9))
        self.assertIsNone(analysis.discrete_knee(points([10, 10, 10]), .9))

    def test_no_data_has_no_knee_claim_or_mse(self):
        report = analysis.analyze([], knee.read_frozen(knee.DEFAULT_MANIFEST))
        self.assertIsNone(report["hardware_mse"])
        self.assertTrue(all(not row["complete_counts"] for row in report["knees"]))
        self.assertTrue(all(row["claim"] == "inconclusive_or_no_observed_shift" for row in report["knees"]))

    def test_pressure_only_outside_crossing_cannot_support_knee(self):
        rows, extension = self.synthetic_shift_rows(pressure_count=1)
        result = self.pcie_knee(analysis.analyze(rows, extension))
        self.assertEqual(result["reference_discrete_knee"], 4)
        self.assertEqual(result["relieved_discrete_knee"], 8)
        self.assertEqual(result["supported_relief_points"], 1)
        self.assertEqual(result["supported_crossing_points"], 0)
        self.assertEqual(result["claim"], "inconclusive_or_no_observed_shift")

    def test_matching_crossing_pressure_can_support_synthetic_shift(self):
        rows, extension = self.synthetic_shift_rows(pressure_count=4)
        report = analysis.analyze(rows, extension)
        result = self.pcie_knee(report)
        self.assertEqual(result["supported_crossing_points"], 1)
        self.assertEqual(result["claim"], "observed_knee_moves_right")
        self.assertIsNone(report["hardware_mse"])

    def test_missing_count_cannot_support_full_sweep(self):
        rows, extension = self.synthetic_shift_rows(pressure_count=4)
        rows.pop()
        result = self.pcie_knee(analysis.analyze(rows, extension))
        self.assertFalse(result["complete_counts"])
        self.assertEqual(result["claim"], "inconclusive_or_no_observed_shift")

    def test_smoke_row_cannot_support_full_size_shift(self):
        rows, extension = self.synthetic_shift_rows(pressure_count=4)
        rows[-1]["full_size"] = False
        result = self.pcie_knee(analysis.analyze(rows, extension))
        self.assertTrue(result["complete_counts"])
        self.assertFalse(result["full_size"])
        self.assertEqual(result["claim"], "inconclusive_or_no_observed_shift")

    def test_full_reference_and_smoke_relief_are_not_compared(self):
        rows, extension = self.synthetic_shift_rows(pressure_count=4)
        changed = next(row for row in rows if row["variation"] == "pcie_bw_double")
        changed["simulated_logical_requests"] = "256"
        changed["request_scale_divisor"] = "1024"
        changed["full_size"] = False
        report = analysis.analyze(rows, extension)
        pair = next(pair for pair in report["one_factor_pairs"] if pair["row_id"] == changed["row_id"])
        self.assertEqual(pair["evidence"], "unmatched_settings_or_work")
        self.assertNotIn("whole_run_speedup", pair)

    def test_second_changed_factor_prevents_one_factor_pair(self):
        rows, extension = self.synthetic_shift_rows(pressure_count=4)
        changed = next(row for row in rows if row["variation"] == "pcie_bw_double")
        changed["scheduler_instances"] = "16"
        report = analysis.analyze(rows, extension)
        pair = next(pair for pair in report["one_factor_pairs"] if pair["row_id"] == changed["row_id"])
        self.assertEqual(pair["evidence"], "unmatched_settings_or_work")

    def test_equivalent_controls_do_not_inflate_independent_configuration_count(self):
        rows, extension = self.synthetic_shift_rows()
        reference = next(row for row in rows if row["variation"] == "reference")
        duplicate = copy.deepcopy(reference)
        duplicate.update(row_id="cross_campaign_control", campaign="ssd_scaling", variation="baseline")
        report = analysis.analyze([reference, duplicate], extension)
        self.assertEqual(report["valid_rows"], 2)
        self.assertEqual(report["independent_configurations"], 1)
        self.assertEqual(len(report["repeated_controls"]), 1)
        self.assertTrue(report["repeated_controls"][0]["deterministic_match"])

    def test_hbm_chunk_count_is_not_queue_pressure(self):
        reference = {"row_id": "ref", "summary": {"sim_cycles": "100", "gids_total_dram_cache_fill_native_write_requests": "128"}}
        changed = {"row_id": "row", "changed_factor": "hbm_request_bytes",
                   "summary": {"sim_cycles": "80", "gids_total_dram_cache_fill_native_write_requests": "64"}}
        self.assertEqual(analysis.paired_effect(reference, changed)["evidence"], "traffic_count_changed_not_pressure")


class AnalysisInputEvidenceTests(unittest.TestCase):
    """Exercise analyzer contract plumbing without pretending fixtures are measurements."""

    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix="stage1-analysis-evidence-")
        self.addCleanup(self.temporary.cleanup)
        self.directory = Path(self.temporary.name)
        manifest_path = scaling.DEFAULT_MANIFEST
        self.manifest = scaling.load_manifest(manifest_path)
        self.row = scaling.build_plan(self.manifest, profiles={"bam_a100_pcie4"},
                                      products={"bam_optane_512b_read"}, counts={1},
                                      campaigns={"ssd_scaling"}, modes={"full_cold_storage"})[0]
        self.record = {key: str(value) for key, value in asdict(self.row).items()}
        self.record.update(runner_exit="0", semantic_check="ok", request_scale_divisor="1",
                           simulated_logical_requests="262144", command="python fixture_runner.py")
        self.row_dir = self.directory / "rows" / self.row.row_id
        self.row_dir.mkdir(parents=True)
        self.provenance_path = self.row_dir / "provenance.json"
        self.provenance_path.write_text(json.dumps({"identity": {
            "manifest_digest": scaling.canonical_digest(self.manifest),
            "inputs": {"config_files": [{"path": str(manifest_path)}]},
        }}), encoding="utf-8")
        self.summary = {"status": "OK", "gids_total_accesses": "262144", "sim_cycles": "100000000"}
        self.summary_path = self.row_dir / "summary.csv"
        self.aggregate = self.directory / "aggregate_summary.csv"
        self.semantic_patch = patch.object(scaling, "semantic_check", return_value="ok")
        self.semantic_patch.start()
        self.addCleanup(self.semantic_patch.stop)
        self.provenance_patch = patch.object(scaling, "verify_row_provenance", return_value=[])
        self.provenance_check = self.provenance_patch.start()
        self.addCleanup(self.provenance_patch.stop)

    @staticmethod
    def write_csv(path, record):
        with path.open("w", newline="", encoding="utf-8") as output:
            writer = csv.DictWriter(output, fieldnames=list(record))
            writer.writeheader()
            writer.writerow(record)

    def load(self):
        self.write_csv(self.aggregate, self.record)
        self.write_csv(self.summary_path, self.summary)
        return analysis.load_rows([self.aggregate])

    def test_valid_canonical_input_invokes_current_provenance_check(self):
        rows, failures = self.load()
        self.assertEqual(failures, [])
        self.assertEqual(len(rows), 1)
        self.assertTrue(rows[0]["full_size"])
        self.assertEqual(self.provenance_check.call_args.kwargs, {"verify_current_inputs": True})

    def test_missing_provenance_is_rejected(self):
        self.provenance_path.unlink()
        rows, failures = self.load()
        self.assertEqual(rows, [])
        self.assertIn("provenance.json", " ".join(failures))

    def test_modified_metadata_is_rejected_before_statistics(self):
        self.record["ssd_count"] = "2"
        rows, failures = self.load()
        self.assertEqual(rows, [])
        self.assertIn("canonical frozen row", " ".join(failures))
        self.provenance_check.assert_not_called()

    def test_relabelling_short_workload_as_full_is_rejected(self):
        self.record.update(logical_requests="1", simulated_logical_requests="1")
        self.summary["gids_total_accesses"] = "1"
        rows, failures = self.load()
        self.assertEqual(rows, [])
        self.assertIn("canonical frozen row", " ".join(failures))

    def test_inconsistent_simulated_workload_is_rejected(self):
        self.record["simulated_logical_requests"] = "256"
        rows, failures = self.load()
        self.assertEqual(rows, [])
        self.assertIn("request count differs", " ".join(failures))

    def test_stale_provenance_is_rejected(self):
        self.provenance_check.return_value = ["provenance_current_input_mismatch:fixture"]
        rows, failures = self.load()
        self.assertEqual(rows, [])
        self.assertIn("provenance_current_input_mismatch", " ".join(failures))

    def test_scaled_smoke_stays_descriptive_not_full_size(self):
        self.record.update(request_scale_divisor="1024", simulated_logical_requests="256")
        self.summary["gids_total_accesses"] = "256"
        rows, failures = self.load()
        self.assertEqual(failures, [])
        self.assertFalse(rows[0]["full_size"])
        self.assertEqual(self.provenance_check.call_args.args[3], 256)

    def test_zero_divisor_is_reported_not_divided(self):
        self.record["request_scale_divisor"] = "0"
        rows, failures = self.load()
        self.assertEqual(rows, [])
        self.assertIn("invalid request scale divisor", " ".join(failures))

    def test_failed_aggregate_cannot_use_successful_raw_counts(self):
        self.record["runner_exit"] = "1"
        rows, failures = self.load()
        self.assertEqual(rows, [])
        self.assertIn("aggregate execution/semantic gate", " ".join(failures))


if __name__ == "__main__":
    unittest.main()
