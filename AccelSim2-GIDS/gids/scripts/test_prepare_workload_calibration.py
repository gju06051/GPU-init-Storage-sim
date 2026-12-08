"""CPU-only preparation checks; no workload/device execution."""
import copy
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import prepare_workload_calibration as prep


class PreparationTests(unittest.TestCase):
    def setUp(self):
        self.catalog = prep.load_catalog(prep.CATALOG)

    def test_all_candidates_unready_and_unmeasured(self):
        files = prep.prepare(self.catalog, "a100_gen4")
        self.assertEqual(files["candidate_matrix.json"]["candidate_count"], 30)
        self.assertFalse(files["plan.template.json"]["frozen"])
        self.assertTrue(all(not row["ready_to_run"] for row in files["plan.template.json"]["cases"]))
        for name in ("hardware.template.json", "simulation.template.json"):
            self.assertEqual(files[name]["runs"], [])
            self.assertEqual(files[name]["plan_digest"], prep.canonical_digest(files["plan.template.json"]))

    def test_profiles_remain_separate(self):
        a = prep.prepare(self.catalog, "a100_gen4")["plan.template.json"]
        h = prep.prepare(self.catalog, "h100_gen5")["plan.template.json"]
        self.assertNotEqual(prep.canonical_digest(a), prep.canonical_digest(h))
        self.assertEqual(a["cases"][0]["signature"]["profile"]["pcie_generation"], 4)
        self.assertEqual(h["cases"][0]["signature"]["profile"]["pcie_generation"], 5)

    def test_non_adapter_roles_remain_unresolved(self):
        files = prep.prepare(self.catalog, "custom")
        cases = {case["candidate_id"]: case for case in files["plan.template.json"]["cases"]}
        for cid in ("taobench", "mlperf_training", "ceph", "opensearch", "clickbench"):
            self.assertIsNone(cases[cid]["signature"]["placement"]["io_path"])
            self.assertTrue(any("I/O path unresolved" in issue for issue in cases[cid]["readiness_issues"]))
        for cid in ("snb", "tpcds", "libcudf_operators"):
            self.assertEqual(cases[cid]["signature"]["placement"]["io_path"], "gids_gpu_initiated")

    def test_special_and_symlink_inputs_rejected_before_read(self):
        with tempfile.TemporaryDirectory() as tmp:
            fifo = Path(tmp) / "fifo"
            os.mkfifo(fifo)
            link = Path(tmp) / "link"
            link.symlink_to(prep.CATALOG)
            for path in (fifo, link, Path(tmp), Path("/dev/null")):
                with self.subTest(path=path), patch.object(prep, "read_bundle") as read:
                    with self.assertRaises(ValueError):
                        prep.load_catalog(path)
                    read.assert_not_called()
                with self.subTest(artifact=path), patch.object(Path, "read_bytes") as read:
                    with self.assertRaises(ValueError):
                        prep.artifact(path, "candidate_catalog")
                    read.assert_not_called()

    def test_nonobject_catalog_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "invalid.json"
            for payload in ([], None, {"candidates": [1], "candidate_count": 1}):
                path.write_text(json.dumps(payload))
                with self.assertRaises(ValueError):
                    prep.load_catalog(path)

    def test_four_analytics_templates_have_honest_backend_and_timing(self):
        cases = prep.fixture_cases("custom")
        self.assertEqual(len(cases), 4)
        self.assertEqual({c["split"] for c in cases}, {"fit", "holdout"})
        for case in cases:
            self.assertFalse(case["ready_to_run"])
            self.assertIsNone(case["signature"]["dataset"]["sha256"])
            self.assertEqual(case["signature"]["dataset"]["layout"], "uint32_selector_uint64_values_v1")
            self.assertEqual(sorted(case["signature"]["dataset"]["columns"].values()), ["uint32", "uint64"])
            self.assertIn("not_cuda_event_walltime", case["signature"]["measurement_protocol"]["simulator_time"])
            if case["signature"]["placement"]["arrays"] == "mixed":
                self.assertTrue(any("Physical BaM/GIDS adapter missing" in issue for issue in case["readiness_issues"]))

    def test_subset_and_bad_selections(self):
        files = prep.prepare(self.catalog, "custom", ["libcudf_operators"])
        self.assertEqual(files["candidate_matrix.json"]["candidate_count"], 1)
        for selection in ([], ["missing"], ["graph500", "graph500"]):
            with self.assertRaises(ValueError):
                prep.prepare(self.catalog, "custom", selection)

    def test_input_catalog_not_mutated(self):
        original = copy.deepcopy(self.catalog)
        prep.prepare(self.catalog, "custom")
        self.assertEqual(self.catalog, original)

    def test_invalid_catalog_counts_or_ids(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "bad.json"
            for payload in ({"candidate_count": 2, "candidates": [{"id": "a"}]},
                            {"candidate_count": 2, "candidates": [{"id": "a"}, {"id": "a"}]},
                            {"candidate_count": 1, "candidates": [{"id": "../x"}]}):
                path.write_text(json.dumps(payload))
                with self.assertRaises(ValueError):
                    prep.load_catalog(path)

    def test_cli_new_only_and_templates_parse(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "new"
            with patch("sys.argv", ["prepare", "--profile", "custom", "--out-dir", str(out)]):
                self.assertEqual(prep.main(), 0)
                self.assertEqual(prep.main(), 2)
            files = list(out.glob("*.json"))
            self.assertEqual(len(files), 8)
            for path in files:
                json.loads(path.read_text())


if __name__ == "__main__":
    unittest.main()
