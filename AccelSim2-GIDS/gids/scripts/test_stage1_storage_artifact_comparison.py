#!/usr/bin/env python3
"""Full-work production service residuals must not become hardware accuracy."""
from __future__ import annotations

import copy
import json
import math
import tempfile
import unittest
from decimal import Decimal
from pathlib import Path

import compare_stage1_storage_artifacts as comparison


class RawArtifactTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.references = comparison.load_references()
        cls.text = Path(cls.references[0]["source"]["path"]).read_text(encoding="utf-8")

    def test_exact_population_is_three_real_measured_logs(self):
        self.assertEqual({row["scenario"] for row in self.references}, comparison.EXPECTED_IDS)
        expected = (53459.9, 328288, 172061)
        self.assertEqual(tuple(row["raw_reference"]["reference_elapsed_us"] for row in self.references), expected)
        for row in self.references:
            raw = row["raw_reference"]
            self.assertEqual(raw["requests"], 262144)
            self.assertEqual(raw["threads_per_block"], 64)
            self.assertEqual(raw["repeat_count"], 1)
            self.assertEqual(raw["pattern"], "random_with_replacement")
            self.assertIsNone(raw["gpu_model"])
            self.assertIsNone(raw["gpu_clock_mhz"])

    def test_two_samsung_reference_has_256_total_queues(self):
        raw = self.references[2]["raw_reference"]
        self.assertEqual(raw["queues_per_controller"], 128)
        self.assertEqual(raw["total_queue_pairs"], 256)
        self.assertEqual(raw["queue_depth_per_qp"], 1024)

    def test_raw_command_overrides_erroneous_readme_size(self):
        self.assertEqual(self.references[1]["raw_reference"]["request_bytes"], 4096)
        self.assertEqual(self.references[2]["raw_reference"]["request_bytes"], 4096)

    def test_log_hashes_match_profile_pins(self):
        for row in self.references:
            self.assertEqual(row["source"]["sha256"], row["profile"]["sources"][row["scenario"]]["sha256"])

    def test_reported_gb_label_is_gib(self):
        for row in self.references:
            raw = row["raw_reference"]
            self.assertEqual(raw["reported_bandwidth_actual_unit"], "GiB/s")
            calculated = raw["bytes"] / raw["reference_elapsed_us"] * 1e6 / 2**30
            self.assertLess(abs(raw["reported_bandwidth_value"] / calculated - 1), 1e-5)

    def test_missing_duplicate_and_inconsistent_raw_records_are_rejected(self):
        mutations = (
            self.text.replace("Elapsed Time:", "Lost Time:"),
            self.text + self.text,
            self.text.replace("Number of Ops: 262144", "Number of Ops: 262143"),
            self.text.replace("Data Size (bytes): 134217728", "Data Size (bytes): 134217727"),
            self.text.replace("Ops/sec: 4.90356e+06", "Ops/sec: 7e+06"),
            self.text.replace("n_qps: 128", "n_qps: 64"),
            self.text.replace("--threads=262144", "--threads=262144 --threads=262144"),
            self.text.replace("--random=true", "--random=false"),
            self.text.replace("--pages=262144", "--pages=262144 --unknown=1"),
            self.text.replace("Elapsed Time: 53459.9", "Elapsed Time: 0"),
        )
        for text in mutations:
            with self.subTest(text=text[:70]), self.assertRaises(ValueError):
                comparison.parse_log_text(text)


class ResidualPolicyTests(unittest.TestCase):
    def rows(self):
        return [{"scenario": scenario, "status": "PASS", "reference_elapsed_us": 10,
                 "service_elapsed_us": 12} for scenario in sorted(comparison.EXPECTED_IDS)]

    def test_equal_point_weighting_and_units(self):
        result = comparison.residual_metrics(self.rows())
        self.assertEqual(result["n"], 3)
        self.assertEqual(result["mse_us_squared"], 4)
        self.assertEqual(result["rmse_us"], 2)
        self.assertAlmostEqual(result["relative_mse"], 0.04)
        self.assertAlmostEqual(result["relative_rmse_percent"], 20)
        self.assertFalse(result["hardware_accuracy_established"])
        self.assertFalse(result["independent_holdout"])

    def test_missing_duplicate_or_extra_population_is_rejected(self):
        rows = self.rows()
        for changed in (rows[:2], rows + [rows[0]], [rows[0], rows[0], rows[2]],
                        [dict(rows[0], scenario="envelope_derived"), *rows[1:]]):
            with self.subTest(ids=[row["scenario"] for row in changed]), self.assertRaises(ValueError):
                comparison.residual_metrics(changed)

    def test_failed_or_partial_rows_cannot_be_filtered_into_mse(self):
        for status in ("RUNNING", "TIMEOUT", "FAIL", "PARTIAL", ""):
            rows = self.rows()
            rows[1]["status"] = status
            with self.subTest(status=status), self.assertRaises(ValueError):
                comparison.residual_metrics(rows)

    def test_invalid_elapsed_is_rejected(self):
        for key in ("reference_elapsed_us", "service_elapsed_us"):
            for value in (0, -1, math.inf, math.nan, None, True):
                rows = self.rows()
                rows[0][key] = value
                with self.subTest(key=key, value=value), self.assertRaises(ValueError):
                    comparison.residual_metrics(rows)


class ProductionArtifactComparisonTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temporary = tempfile.TemporaryDirectory(prefix="gids-artifact-service-test-")
        cls.addClassCleanup(cls.temporary.cleanup)
        cls.directory = Path(cls.temporary.name) / "full262k"
        cls.report = comparison.execute(cls.directory, Decimal("1410"))
        if cls.report["status"] != "PASS":
            raise AssertionError(json.dumps(cls.report, indent=2))

    def test_production_model_retires_all_three_262k_streams(self):
        self.assertEqual(len(self.report["rows"]), 3)
        total = 0
        for row in self.report["rows"]:
            service = row["service"]
            self.assertEqual(service["accepted"], 262144)
            self.assertEqual(service["completed"], 262144)
            self.assertEqual(service["inflight"], 0)
            total += service["completed"]
        self.assertEqual(total, 786432)

    def test_single_device_rates_and_latencies_are_not_refitted(self):
        for row in self.report["rows"]:
            resolved = row["resolved_profile"]
            optane = row["profile_id"] == "intel_optane_p5800x"
            env = resolved["environment"]
            self.assertEqual(Decimal(env["GIDS_STORAGE_READ_MIOPS_PER_SSD"]), Decimal("5.1" if optane else "0.8"))
            self.assertEqual(resolved["latency_cycles"], 15510 if optane else 456840)
            self.assertEqual(env["GIDS_STORAGE_TARGET_MIOPS"], "0")
            self.assertEqual(env["GIDS_STORAGE_READ_BANDWIDTH_GBPS_PER_SSD"], "0")

    def test_cycles_are_converted_to_microseconds_not_host_wall_time(self):
        for row in self.report["rows"]:
            self.assertEqual(row["service_elapsed_us"], row["service"]["cycle"] / 1410)
            self.assertNotEqual(row["service_elapsed_us"], row["wall_seconds"] * 1e6)

    def test_full_service_elapsed_has_exact_finite_envelope_timing(self):
        for row in self.report["rows"]:
            service = row["service"]
            per_device = 262144 // row["raw_reference"]["ssd_count"]
            latency = row["resolved_profile"]["latency_cycles"]
            interval = service["interval_cycles"]
            self.assertGreaterEqual(1024 * interval, latency)
            self.assertEqual(service["cycle"], max(latency, interval) + (per_device - 1) * interval)

    def test_clean_drain_failures_rejected(self):
        row = self.report["rows"][0]
        for key, value in (("accepted", 262143), ("completed", 262143), ("inflight", 1),
                           ("queue_labels_total", 64), ("interval_cycles", 1), ("status", "TIMEOUT")):
            result = copy.deepcopy(row["service"])
            result[key] = value
            with self.subTest(key=key), self.assertRaises(ValueError):
                comparison.validate_service(result, row["raw_reference"], row["service"]["interval_cycles"])

    def test_per_device_byte_and_queue_conservation_is_required(self):
        row = self.report["rows"][2]
        for key, value in (("id", 0), ("completed", 131071), ("bytes_read", 1),
                           ("inflight", 1), ("inflight_max", 2048)):
            result = copy.deepcopy(row["service"])
            result["devices"][1][key] = value
            with self.subTest(key=key), self.assertRaises(ValueError):
                comparison.validate_service(result, row["raw_reference"], row["service"]["interval_cycles"])

    def test_report_does_not_claim_integrated_or_new_hardware_accuracy(self):
        for key in ("integrated_run", "new_physical_measurement", "hardware_accuracy_established", "independent_holdout"):
            self.assertIs(self.report[key], False)
        joined = " ".join(self.report["qualifications"])
        for phrase in ("Timing boundaries differ", "256 total QPs", "Controller admission QD1024", "not unseen holdout"):
            self.assertIn(phrase, joined)

    def test_inputs_binary_and_raw_artifacts_are_hash_pinned(self):
        self.assertTrue(self.report["inputs_unchanged"])
        self.assertEqual(self.report["inputs_before"], self.report["inputs_after"])
        for record in self.report["inputs_before"] + [self.report["build"]["binary"]]:
            self.assertEqual(comparison.file_record(Path(record["path"])), record)
        for row in self.report["rows"]:
            for record in row["artifacts"]:
                self.assertEqual(comparison.file_record(Path(record["path"])), record)

    def test_measured_mse_population_remains_exact_three(self):
        self.assertEqual(self.report["metrics"], comparison.residual_metrics(self.report["rows"]))
        self.assertEqual(self.report["metrics"]["n"], 3)

    def test_existing_result_directory_is_not_overwritten(self):
        original = (self.directory / "report.json").read_bytes()
        with self.assertRaises(FileExistsError):
            comparison.execute(self.directory, Decimal("1410"))
        self.assertEqual((self.directory / "report.json").read_bytes(), original)


if __name__ == "__main__":
    unittest.main()
