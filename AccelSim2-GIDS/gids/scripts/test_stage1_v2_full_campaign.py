#!/usr/bin/env python3
"""Full coordinator contracts; only dry-run planning and mocked execution."""
from contextlib import contextmanager, redirect_stdout
import copy
import io
import json
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

import run_stage1_v2_full_campaign as full


def report_fixture():
    spec, _, _ = full.review.load_inputs()
    report = dict(status="VALIDATED_BOUNDED_REVIEW_ONLY", expected_rows=72, valid_rows=72,
                  full_size_rows=72, request_counts_executed=[262144], failures=[], missing_rows=[],
                  invalid_pairs=[], hardware_mse=None, knee_claim=None, startup_ladder=[],
                  hardware_accuracy_eligibility={"eligible": False}, three_way=[], feature_effects=[], resource_effects=[])
    for profile in spec["profiles"]:
        for product, product_spec in spec["products"].items():
            for count in product_spec["default_ssd_counts"]:
                report["three_way"].append(dict(profile=profile, product=product, ssd_count=count,
                    requests=262144, complete=True,
                    results={mode: {"cycles": 1000000, "whole_run_miops": 10.0} for mode in spec["modes"]}))
            for contrast in spec["feature_contrasts"]:
                report["feature_effects"].append(dict(profile=profile, product=product,
                    ssd_count=product_spec["contrast_ssd_count"], requests=262144, contrast=contrast["id"],
                    one_flag_changed=True, geometry_compatible=True,
                    claim="isolated_model_feature_effect_at_this_workload", speedup=1.0))
        for factor in ("pcie_bytes_per_core_cycle", "control_queue_depth", "sq_depth", "cq_depth", "cid_count", "native_hbm_buswidth_bytes"):
            report["resource_effects"].append(dict(profile=profile, product=spec["resource_product"],
                ssd_count=spec["resource_ssd_count"], requests=262144, factor=factor, causal_pair_valid=True,
                identical_physical_layout=True, one_resource_changed=True, whole_run_speedup=1.0))
    return report


class FullAcceptanceTests(unittest.TestCase):
    def test_complete_full_shape(self):
        self.assertTrue(full.full_acceptance(report_fixture()))

    def test_bounded_partial_or_hardware_claim_rejected(self):
        for field, value in (("valid_rows", 71), ("full_size_rows", 0),
                             ("request_counts_executed", [256]), ("failures", ["failed"]),
                             ("missing_rows", ["missing"]), ("invalid_pairs", [{}]),
                             ("hardware_mse", 0), ("knee_claim", "observed"),
                             ("startup_ladder", [{}]), ("hardware_accuracy_eligibility", {"eligible": True})):
            with self.subTest(field=field):
                report = report_fixture(); report[field] = value
                self.assertFalse(full.full_acceptance(report))

    def test_duplicate_missing_or_wrong_identity_rejected(self):
        for field in ("three_way", "feature_effects", "resource_effects"):
            for action in ("duplicate", "missing", "smoke"):
                report = report_fixture()
                if action == "duplicate": report[field][1] = copy.deepcopy(report[field][0])
                elif action == "missing": report[field].pop()
                else: report[field][0]["requests"] = 256
                with self.subTest(field=field, action=action):
                    self.assertFalse(full.full_acceptance(report))

    def test_missing_capability_and_nonfinite_data_rejected(self):
        for key in report_fixture():
            report = report_fixture(); del report[key]
            with self.subTest(key=key):
                self.assertFalse(full.full_acceptance(report))
        for value in (float("nan"), float("inf"), 0, -1, "10"):
            report = report_fixture(); report["resource_effects"][0]["whole_run_speedup"] = value
            self.assertFalse(full.full_acceptance(report))

    def test_partial_three_way_or_noncausal_pair_rejected(self):
        report = report_fixture(); del report["three_way"][0]["results"]["direct_raw"]
        self.assertFalse(full.full_acceptance(report))
        for group, field in (("feature_effects", "one_flag_changed"),
                              ("feature_effects", "geometry_compatible"),
                              ("resource_effects", "identical_physical_layout")):
            report = report_fixture(); report[group][0][field] = False
            self.assertFalse(full.full_acceptance(report))


class FullPreparationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temporary = tempfile.TemporaryDirectory(prefix="gids-full-coordinator-unit-")
        cls.out = Path(cls.temporary.name) / "prepared"
        # Real canonical dry-run subprocesses generate plans, never GPU rows.
        with patch.object(full.subprocess, "run", wraps=subprocess.run) as execute:
            cls.prepared = full.prepare(cls.out, 8)
            cls.commands = [call.args[0] for call in execute.call_args_list]

    @classmethod
    def tearDownClass(cls):
        cls.temporary.cleanup()

    def test_actual_dry_run_full_population_without_gpu_output(self):
        rows = self.prepared["payload"]["rows"]
        self.assertEqual(len(rows), 72)
        self.assertEqual(len({row["review_id"] for row in rows}), 72)
        self.assertEqual({kind: sum(row["kind"] == kind for row in rows) for kind in full.SUITES}, full.SUITES)
        for command in self.commands:
            self.assertIn("--dry-run", command); self.assertIn("--full", command)
        for row in rows:
            self.assertEqual(row["requests"], 262144)
            self.assertEqual(row["workload_window"]["series"], "full")
            self.assertEqual(row["workload_window"]["cache_capacity_bytes"], 1073741824)
            self.assertFalse(Path(row["out_dir"]).exists())
        self.assertEqual(full.load_prepared(self.out), self.prepared)

    def test_no_overwrite_and_jobs_bounds(self):
        with self.assertRaises(FileExistsError): full.prepare(self.out, 8)
        for jobs in (0, 9, -1, True, 1.5):
            with self.subTest(jobs=jobs), self.assertRaises(ValueError):
                full.prepare(Path(self.temporary.name) / "must-not-exist", jobs)
        self.assertFalse((Path(self.temporary.name) / "must-not-exist").exists())

    def test_dispatch_is_exact_permutation_with_focus_first(self):
        payload = self.prepared["payload"]
        expected = sorted(payload["rows"], key=full.dispatch_key)
        self.assertEqual(payload["dispatch_order"], [row["review_id"] for row in expected])
        first = expected[0]["plan_row"]
        self.assertEqual((first["profile"], first["product"], first["ssd_count"]),
                         ("bam_a100_pcie4", "bam_optane_512b_read", 10))

    @contextmanager
    def changed_prepared(self, mutate, rehash=False):
        path = self.out / "prepared.json"; original = path.read_bytes()
        value = json.loads(original); mutate(value)
        if rehash: value["digest"] = full.review.v2.digest(value["payload"])
        path.write_text(json.dumps(value))
        try: yield
        finally: path.write_bytes(original)

    def test_digest_and_rehashed_noncanonical_queue_rejected(self):
        with self.changed_prepared(lambda value: value["payload"].update(jobs=7)):
            with self.assertRaisesRegex(ValueError, "digest"): full.load_prepared(self.out)
        with self.changed_prepared(lambda value: value["payload"]["dispatch_order"].reverse(), rehash=True):
            with self.assertRaisesRegex(ValueError, "queue mismatch"): full.load_prepared(self.out)

    def test_source_or_environment_drift_rejected(self):
        with patch.object(full, "capture_campaign_inputs", return_value={"changed": True}):
            with self.assertRaisesRegex(ValueError, "drift"): full.load_prepared(self.out)

    def test_drift_before_second_dispatch_drains_first_without_launching_more(self):
        with tempfile.TemporaryDirectory(prefix="gids-full-dispatch-unit-") as temporary:
            out = Path(temporary)
            prepared = copy.deepcopy(self.prepared)
            prepared["payload"]["out_dir"] = str(out)
            for index, row in enumerate(prepared["payload"]["rows"]):
                row["out_dir"] = str(out / "rows" / str(index))
            prepared["digest"] = full.review.v2.digest(prepared["payload"])
            (out / "prepared.json").write_text(json.dumps(prepared))
            def fake_analysis(command, **kwargs):
                self.assertEqual(command[1], str(full.ANALYZER))
                (out / "analysis.json").write_text(json.dumps(dict(status="INCOMPLETE_OR_INVALID", valid_rows=1, full_size_rows=1)))
                return subprocess.CompletedProcess(command, 1)
            def fake_row(item, *args):
                return {"review_id": item["review_id"], "state": "PASS"}
            with (patch.object(full, "load_prepared", return_value=prepared),
                  patch.object(full, "capture_campaign_inputs", side_effect=[prepared["payload"]["inputs"], {"drift": True}]),
                  patch.object(full.review, "execute_row", side_effect=fake_row) as execute,
                  patch.object(full.subprocess, "run", side_effect=fake_analysis),
                  patch.object(full, "snapshot", return_value={"test_only": True}),
                  patch.object(full.resource, "setrlimit"),
                  patch.object(full.signal, "signal", return_value=None),
                  redirect_stdout(io.StringIO())):
                self.assertEqual(full.run(out), 1)
            self.assertEqual(execute.call_count, 1)
            status = json.loads((out / "status.json").read_text())
            self.assertEqual(status["completed_rows"], 1)
            self.assertEqual(status["queued_rows"], 71)
            self.assertEqual(status["running"], [])
            self.assertTrue(status["blocked_reasons"])
            self.assertEqual(json.loads((out / "completion.json").read_text())["state"], "INCOMPLETE_OR_INVALID")

    def test_existing_row_output_prevents_any_execution(self):
        path = Path(self.prepared["payload"]["rows"][0]["out_dir"])
        path.mkdir(parents=True); marker = path / "existing.txt"; marker.write_text("preserve")
        try:
            with patch.object(full.resource, "setrlimit"), patch.object(full.review, "execute_row") as execute:
                with self.assertRaisesRegex(ValueError, "existing row output"): full.run(self.out)
                execute.assert_not_called()
            self.assertEqual(marker.read_text(), "preserve")
        finally:
            marker.unlink(); path.rmdir()

    def test_exclusive_start_marker_prevents_duplicate_run(self):
        marker = self.out / "started.json"; marker.write_text("preserve existing ownership")
        try:
            with patch.object(full.resource, "setrlimit"), patch.object(full.review, "execute_row") as execute:
                with self.assertRaises(FileExistsError): full.run(self.out)
                execute.assert_not_called()
            self.assertEqual(marker.read_text(), "preserve existing ownership")
        finally: marker.unlink()


if __name__ == "__main__":
    unittest.main()
