#!/usr/bin/env python3
"""Reject malformed legacy fitted-envelope evidence before old freeze checks."""

import csv
from decimal import Decimal
import io
from pathlib import Path
import unittest
from unittest.mock import patch

import check_stage1_component_review as check


class StrictComponentReviewTests(unittest.TestCase):
    def setUp(self):
        self.header = sorted(check.REQUIRED_FIELDS)
        self.row = {field: "0" for field in self.header}
        self.row.update(scenario="calibration", kind="direct_block", source="frozen_artifact",
                        status="PASS", validation_role="enforced", storage_op="read",
                        ref_elapsed_us="10", storage_elapsed_us="10", sim_elapsed_us="10",
                        storage_requests="16", request_bytes="512", target_miops="5.1",
                        latency_ns="11000")
        self.manifest = {"calibration_rows": {"calibration": {"kind": "direct_block",
                          "storage_requests": 16, "request_bytes": 512, "latency_ns": 11000}},
                         "diagnostic_rows": []}

    def read(self, rows=None, header=None):
        stream = io.StringIO()
        selected_header = self.header if header is None else header
        writer = csv.writer(stream)
        writer.writerow(selected_header)
        for row in ([self.row] if rows is None else rows):
            writer.writerow([row.get(field, "") for field in selected_header])
        with patch.object(Path, "open", return_value=io.StringIO(stream.getvalue())):
            return check.read_rows(Path("/not-used/summary.csv"))

    def test_complete_finite_fixture(self):
        result = check.audit_rows(self.manifest, self.read(), Decimal("10"))
        self.assertEqual(result["status"], "PASS")
        self.assertEqual(result["legacy_component_fit_elapsed_mse_us2"], 0)

    def test_nonfinite_every_numeric_field(self):
        for field in check.REQUIRED_FIELDS - check.TEXT_FIELDS:
            for value in ("nan", "NaN", "Infinity", "-Infinity", ""):
                with self.subTest(field=field, value=value), self.assertRaises(ValueError):
                    self.read([dict(self.row, **{field: value})])

    def test_duplicate_header_and_scenario_fail(self):
        with self.assertRaisesRegex(ValueError, "duplicate_csv_header"):
            self.read(header=self.header + ["scenario"])
        with self.assertRaisesRegex(ValueError, "duplicate_scenario"):
            self.read(rows=[self.row, dict(self.row)])

    def test_missing_header_or_rows_fail(self):
        with self.assertRaisesRegex(ValueError, "missing_required_csv_fields"):
            self.read(header=[field for field in self.header if field != "sim_elapsed_us"])
        with self.assertRaisesRegex(ValueError, "empty_summary"):
            self.read(rows=[])
        with self.assertRaisesRegex(ValueError, "scenario_set_mismatch"):
            check.audit_rows(self.manifest, [], Decimal("10"))

    def test_extra_scenarios_cannot_hide_missing_calibration(self):
        extra = dict(self.row, scenario="unrequested")
        with self.assertRaisesRegex(ValueError, "scenario_set_mismatch"):
            check.audit_rows(self.manifest, [self.row, extra], Decimal("10"))

    def test_diagnostic_cannot_be_reclassified(self):
        manifest = dict(self.manifest, diagnostic_rows=["diagnostic"])
        result = check.audit_rows(manifest, [self.row, dict(self.row, scenario="diagnostic")], Decimal("10"))
        self.assertIn("diagnostic:diagnostic_reclassified_as_calibration", result["errors"])

    def test_nonzero_residual_wrong_frozen_shape_and_excess_error_fail(self):
        for field, value in (("stack_overhead_us", "1"), ("stack_overhead_ns_per_cache_access", "1"),
                             ("storage_requests", "15"), ("elapsed_error_pct", "10.01"),
                             ("storage_only_error_pct", "-10.01")):
            with self.subTest(field=field):
                result = check.audit_rows(self.manifest, [dict(self.row, **{field: value})], Decimal("10"))
                self.assertEqual(result["status"], "FAIL")

    def test_negative_or_zero_times_fail(self):
        with self.assertRaises(ValueError):
            self.read([dict(self.row, sim_elapsed_us="-1")])
        result = check.audit_rows(self.manifest, [dict(self.row, sim_elapsed_us="0")], Decimal("10"))
        self.assertEqual(result["status"], "FAIL")

    def test_fabricated_passing_error_cannot_mask_wrong_elapsed(self):
        row = dict(self.row, sim_elapsed_us="20", storage_elapsed_us="20")
        result = check.audit_rows(self.manifest, [row], Decimal("10"))
        for field in ("elapsed_error_pct", "storage_only_error_pct"):
            self.assertIn("calibration:recomputed_error_threshold_exceeded:" + field, result["errors"])
            self.assertIn("calibration:reported_error_disagrees_with_elapsed:" + field, result["errors"])

    def test_zero_storage_diagnostic_has_no_modelled_gpu_time(self):
        manifest = dict(self.manifest, diagnostic_rows=["all_hot_diagnostic"])
        row = dict(self.row, scenario="all_hot_diagnostic", validation_role="diagnostic", status="DIAG",
                   storage_requests="0", sim_elapsed_us="0", storage_elapsed_us="0")
        result = check.audit_rows(manifest, [self.row, row], Decimal("10"))
        self.assertEqual(result["status"], "PASS")
        self.assertEqual(result["enforced_rows"], 1)


if __name__ == "__main__":
    unittest.main()
