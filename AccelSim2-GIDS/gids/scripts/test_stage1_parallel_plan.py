#!/usr/bin/env python3
"""Independent coverage and concurrency checks; no GPU simulator is invoked."""
from dataclasses import FrozenInstanceError, replace
import json
from pathlib import Path
import tempfile
import unittest

import run_stage1_knee_sweep as knee
import run_stage1_ssd_scaling_matrix as scaling
import stage1_parallel_plan as planner


class ParallelPlanTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temporary = tempfile.TemporaryDirectory(prefix="stage1-parallel-plan-")
        cls.root = Path(cls.temporary.name) / "uncreated"
        cls.tasks, cls.coverage = planner.make_tasks(cls.root)

    @classmethod
    def tearDownClass(cls):
        cls.temporary.cleanup()

    def altered(self, index, **changes):
        tasks = list(self.tasks)
        tasks[index] = replace(tasks[index], **changes)
        return tasks

    def test_planning_does_not_create_outputs_and_tasks_are_immutable(self):
        self.assertFalse(self.root.exists())
        with self.assertRaises(FrozenInstanceError):
            self.tasks[0].slots = 1
        encoded = json.loads(json.dumps([task.to_dict() for task in self.tasks]))
        self.assertEqual(encoded[0]["command"], list(self.tasks[0].command))

    def test_exact_native_frozen_and_knee_coverage(self):
        manifest = scaling.load_manifest(scaling.DEFAULT_MANIFEST)
        expected_frozen = {row.row_id for row in scaling.build_plan(manifest)}
        extension, base = knee.load_inputs(knee.DEFAULT_MANIFEST)
        expected_knee = {row.row_id for count in extension["ssd_counts"] for row in scaling.build_plan(
            knee.derived_manifest(extension, base, count), products={extension["synthetic_product"]},
            campaigns={"one_factor_ablation"})}
        self.assertEqual(set(self.coverage["row_ids"]["frozen"]), expected_frozen)
        self.assertEqual(set(self.coverage["row_ids"]["knee"]), expected_knee)
        self.assertEqual(self.coverage["kind_rows"], {"frozen": 108, "knee": 84, "qp": 3})
        self.assertEqual(self.coverage["kind_tasks"], {"frozen": 64, "knee": 12, "qp": 1})
        self.assertEqual((self.coverage["planned_tasks"], self.coverage["planned_rows"]), (77, 195))

    def test_complete_native_groups_and_slot_accounting(self):
        for task in self.tasks:
            options = planner.command_options(task)
            self.assertEqual(options["--timeout"], "0")
            self.assertLessEqual(int(options.get("--jobs", "1")), task.slots)
            if task.kind == "qp":
                self.assertEqual(task.slots, 3)
                continue
            self.assertEqual(options["--request-scale-divisor"], "1")
            rows = planner.task_rows(task)
            self.assertTrue(all(row.logical_requests == 262144 for row in rows))
            self.assertEqual(len(rows), task.expected_rows)
            self.assertEqual(task.slots, 1)
            if rows[0].campaign == "one_factor_ablation":
                self.assertEqual(sum(row.variation == "reference" for row in rows), 1)
                self.assertEqual(len(rows), 7 if task.kind == "knee" else 15)
            elif rows[0].campaign == "hbm_granularity":
                self.assertEqual({row.hbm_request_bytes for row in rows}, {32, 64, 128})
            else:
                self.assertEqual(len(rows), 1)
        manifest = scaling.load_manifest(scaling.DEFAULT_MANIFEST)
        row = scaling.build_plan(manifest)[0]
        budget = scaling.execution_budget(row, 1)
        command = scaling.runner_command(row, manifest, scaling.DEFAULT_MANIFEST, self.root / "raw", 1,
                                         budget["max_cycle"], budget["drain_extra_cycle"], 0)
        self.assertEqual(command[command.index("--jobs") + 1], "1")

    def test_launch_order_prioritizes_full_groups_then_interleaves_baselines(self):
        self.assertEqual(self.tasks[0].kind, "qp")
        self.assertTrue(all(task.kind == "knee" for task in self.tasks[1:13]))
        self.assertEqual([task.expected_rows for task in self.tasks[13:23]], [15, 15] + [3] * 8)
        self.assertTrue(all(task.expected_rows == 1 for task in self.tasks[23:]))
        first_six = [planner.task_rows(task)[0] for task in self.tasks[23:29]]
        self.assertEqual(len({(row.profile, row.mode) for row in first_six}), 6)

    def test_duplicate_ids_outputs_and_rows_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "duplicate task ID"):
            planner.validate_tasks((*self.tasks, self.tasks[-1]))
        with self.assertRaisesRegex(ValueError, "duplicate task output"):
            planner.validate_tasks(self.altered(1, out_dir=self.tasks[2].out_dir))
        duplicate = replace(self.tasks[-1], task_id="duplicate", out_dir=str(self.root / "duplicate"),
                            command=tuple(str(self.root / "duplicate") if token == self.tasks[-1].out_dir else token
                                          for token in self.tasks[-1].command))
        with self.assertRaisesRegex(ValueError, "overlapping frozen rows"):
            planner.validate_tasks((*self.tasks, duplicate))

    def test_missing_coverage_changed_workload_and_oversubscribed_child_fail(self):
        with self.assertRaisesRegex(ValueError, "coverage differs"):
            planner.validate_tasks(self.tasks[:-1])
        with self.assertRaisesRegex(ValueError, "declared slots"):
            planner.validate_tasks(self.altered(0, slots=1))
        for option, replacement, expected_error in (("--timeout", "600", "zero-timeout"),
                                                    ("--request-scale-divisor", "1024", "full request")):
            command = list(self.tasks[1].command)
            command[command.index(option) + 1] = replacement
            with self.assertRaisesRegex(ValueError, expected_error):
                planner.validate_tasks(self.altered(1, command=tuple(command)))

    def test_dry_run_and_collection_use_actual_native_directories(self):
        self.assertIsNone(planner.dry_run_command(self.tasks[0]))
        for task in self.tasks[1:]:
            self.assertEqual(planner.dry_run_command(task), (*task.command, "--dry-run"))
        self.assertEqual(len(self.coverage["frozen_shards"]), 64)
        self.assertEqual(len(self.coverage["knee_shards"]), 12)
        for task, path in zip(self.tasks[1:13], self.coverage["knee_shards"]):
            self.assertEqual(Path(path), Path(task.out_dir) / ("ssd" + planner.command_options(task)["--counts"]))


if __name__ == "__main__":
    unittest.main()
