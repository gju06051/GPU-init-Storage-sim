"""Portable arithmetic/scope checks for the separate production-service snapshot."""

import json
import math
from pathlib import Path
import unittest


SNAPSHOT = Path(__file__).resolve().parents[1] / "data/storage_service_artifact_metrics.json"


class StorageServiceSnapshotTests(unittest.TestCase):
    def setUp(self):
        self.snapshot = json.loads(SNAPSHOT.read_text(encoding="utf-8"))

    def test_exact_full_work_population_and_scope(self):
        data = self.snapshot
        self.assertEqual(data["status"], "PASS")
        self.assertEqual(data["requests_per_scenario"], 262144)
        self.assertEqual(data["total_completed"], 3 * 262144)
        self.assertEqual(len(data["rows"]), 3)
        self.assertEqual({row["scenario"] for row in data["rows"]},
                         {"bam_one_optane", "bam_one_samsung", "bam_two_samsung"})
        for field in ("integrated_run", "new_physical_measurement",
                      "hardware_accuracy_established", "independent_holdout"):
            self.assertIs(data[field], False)
        self.assertIs(data["metrics"]["hardware_accuracy_established"], False)
        self.assertEqual(data["metrics"]["n"], 3)

    def test_model_cycles_and_residuals(self):
        for row in self.snapshot["rows"]:
            self.assertGreater(row["reference_elapsed_us"], 0)
            elapsed = row["model_cycles"] / float(row["model_clock_mhz"])
            self.assertEqual(row["service_elapsed_us"], elapsed)
            self.assertAlmostEqual(row["signed_elapsed_error_percent"],
                                   100 * (elapsed / row["reference_elapsed_us"] - 1), places=12)
            self.assertRegex(row["reference_sha256"], r"^[0-9a-f]{64}$")

    def test_equal_weight_mse_recomputed_from_elapsed(self):
        rows = self.snapshot["rows"]
        errors = [row["service_elapsed_us"] - row["reference_elapsed_us"] for row in rows]
        relative = [error / row["reference_elapsed_us"] for error, row in zip(errors, rows)]
        mse = math.fsum(error ** 2 for error in errors) / len(rows)
        relative_mse = math.fsum(error ** 2 for error in relative) / len(rows)
        metrics = self.snapshot["metrics"]
        self.assertEqual(metrics["mse_us_squared"], mse)
        self.assertEqual(metrics["relative_mse"], relative_mse)
        self.assertEqual(metrics["relative_rmse_percent"], 100 * math.sqrt(relative_mse))


if __name__ == "__main__":
    unittest.main()
