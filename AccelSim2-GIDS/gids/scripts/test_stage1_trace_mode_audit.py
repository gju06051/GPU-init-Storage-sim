"""Pure cross-mode gating tests; never launch simulator workloads."""

import copy
import unittest

import audit_stage1_trace_modes as audit


def row(stage="trace"):
    return {"row_id": "condition__" + stage + "__baseline", "variant": "baseline",
            "condition_id": "condition", "stage": stage, "status": "PASS",
            "summary": {"tot_sim_cycles": "1234", "gids_total_accesses": "16"},
            "modeled_counters": {"gids_native_backend[0]_metadata_atomic_wait_cycles": "10"},
            "artifacts": {"trace": {"path": "/fixture/trace"}}}


def projection(*args):
    return {"status": "PASS", "compact_projection_equivalence_validated": True,
            "full_equivalence_validated": False}


class CrossModeTests(unittest.TestCase):
    def compare(self, left, right, project=projection):
        return audit.compare_rows(left, right, projection=project)

    def test_complete_projection_and_modeled_values_pass(self):
        result = self.compare([row()], [row()])
        self.assertEqual(result["status"], "PASS")
        self.assertEqual(result["compared_fields"], 3)
        self.assertEqual(result["projected_trace_pairs"], 1)
        self.assertFalse(result["full_event_equivalence"])
        self.assertIsNone(result["hardware_mse"])

    def test_changed_modeled_cycle_fails(self):
        changed = row()
        changed["summary"]["tot_sim_cycles"] = "1235"
        self.assertEqual(self.compare([row()], [changed])["status"], "FAIL")

    def test_changed_wait_counter_fails(self):
        changed = row()
        changed["modeled_counters"]["gids_native_backend[0]_metadata_atomic_wait_cycles"] = "11"
        self.assertEqual(self.compare([row()], [changed])["status"], "FAIL")

    def test_unknown_missing_metric_fails(self):
        changed = row()
        changed["summary"]["unknown_architectural_metric"] = "1"
        self.assertEqual(self.compare([row()], [changed])["status"], "FAIL")

    def test_same_variant_host_algorithm_work_must_also_match(self):
        baseline, changed = row(), row()
        baseline["summary"]["gids_total_control_event_scan_visits"] = "123"
        changed["summary"]["gids_total_control_event_scan_visits"] = "124"
        self.assertEqual(self.compare([baseline], [changed])["status"], "FAIL")

    def test_optional_pristine_rows_excluded_only(self):
        pristine = row()
        pristine.update(variant="pristine", row_id="condition__trace__pristine")
        self.assertEqual(self.compare([row(), pristine], [row()])["status"], "PASS")

    def test_empty_missing_duplicate_or_invalid_rows_fail(self):
        failed = row()
        failed["status"] = "FAIL"
        for left, right in (([], []), ([row()], []), ([row(), row()], [row()]), ([row()], [failed])):
            with self.subTest(left=left, right=right):
                self.assertEqual(self.compare(left, right)["status"], "FAIL")

    def test_projection_or_scope_failure_blocks(self):
        for field, value in (("status", "INCOMPLETE"),
                             ("compact_projection_equivalence_validated", False),
                             ("full_equivalence_validated", True)):
            result = projection()
            result[field] = value
            with self.subTest(field=field):
                self.assertEqual(self.compare([row()], [row()], lambda *args: result)["status"], "FAIL")

    def test_trace_off_rows_also_compared_without_projection(self):
        def forbidden(*args):
            raise AssertionError("trace-off comparison must not parse a trace")
        report = self.compare([row("cost")], [row("cost")], forbidden)
        self.assertEqual(report["status"], "PASS")
        self.assertFalse(report["compact_projection_equivalence_validated"])
        changed = copy.deepcopy(row("cost"))
        changed["summary"]["tot_sim_cycles"] = "1"
        self.assertEqual(self.compare([row("cost")], [changed], forbidden)["status"], "FAIL")


if __name__ == "__main__":
    unittest.main()
