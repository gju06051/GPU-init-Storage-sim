#!/usr/bin/env python3
"""Bounded scheduler tests with fake children; no simulator is launched."""
from contextlib import redirect_stdout
import csv
from io import StringIO
import json
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import patch

import run_stage1_parallel_campaign as campaign


class CampaignTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory(prefix="stage1-parallel-campaign-test-")
        self.addCleanup(temporary.cleanup)
        self.output = Path(temporary.name) / "campaign"
        self.inputs = {"identity": "unchanged"}
        self.coverage = {"planned_rows": 5, "frozen_shards": [], "knee_shards": []}
        self.tasks = (self.task("qp", "qp"), self.task("frozen"), self.task("knee", "knee"))

    def task(self, name, kind="frozen"):
        return campaign.planner.CampaignTask(
            task_id=name, kind=kind, slots=3 if kind == "qp" else 1,
            command=("fake-runner", name), out_dir=str(self.output / "experiments" / name),
            expected_rows=3 if kind == "qp" else 1)

    def save_plan(self, record):
        value = {key: item for key, item in record.items() if key != "plan_digest"}
        value["plan_digest"] = campaign.scaling.canonical_digest(value)
        campaign.write_json(self.output / "plan.json", value)
        return value

    def prepared_record(self, tasks=None, slots=4):
        self.output.mkdir(parents=True, exist_ok=True)
        (self.output / "logs").mkdir(exist_ok=True)
        record = {"state": "PREPARED", "out_dir": str(self.output), "coverage": self.coverage,
                  "tasks": [task.to_dict() for task in (self.tasks if tasks is None else tasks)],
                  "inputs": self.inputs, "prepared_artifacts": [], "simulator_slots": slots,
                  "observed_roots": []}
        return self.save_plan(record)

    def read_prepared(self):
        with patch.object(campaign.planner, "make_tasks", return_value=(self.tasks, self.coverage)), \
             patch.object(campaign, "campaign_inputs", return_value=self.inputs):
            return campaign.read_prepared(self.output)

    def aggregate(self, task, rows):
        directory = Path(task.out_dir) / "ssd1" if task.kind == "knee" else Path(task.out_dir)
        directory.mkdir(parents=True, exist_ok=True)
        path = directory / "aggregate_summary.csv"
        with path.open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=("row_id", "runner_exit", "semantic_check", "request_scale_divisor"))
            writer.writeheader()
            writer.writerows(rows)
        return path

    def outcome(self, task, returncode=0):
        with patch.object(campaign.planner, "task_rows", return_value=(SimpleNamespace(row_id="expected"),)):
            return campaign.task_outcome(task.to_dict(), returncode)

    def test_weighted_dispatch_reserves_three_qp_slots_and_uses_remaining_capacity(self):
        pending = [self.tasks[0].to_dict(), self.tasks[1].to_dict()]
        self.assertEqual(campaign.ready_index(pending, 0, 3), 0)
        self.assertEqual(campaign.ready_index(pending, 1, 3), 1)
        self.assertEqual(campaign.ready_index(pending, 2, 3), 1)
        self.assertIsNone(campaign.ready_index(pending, 3, 3))
        self.assertIsNone(campaign.ready_index(pending[:1], 1, 3))
        self.assertIsNone(campaign.ready_index([], 0, 44))

    def test_zero_exit_with_missing_aggregate_is_not_completion(self):
        for task in self.tasks[1:]:
            with self.subTest(kind=task.kind):
                result = self.outcome(task)
                self.assertEqual(result["state"], "FAILED_OR_INCOMPLETE")
                self.assertEqual(result["completed_rows"], 0)
                self.assertTrue(result["errors"])

    def test_native_coverage_full_work_and_row_gate_are_required(self):
        task = self.tasks[1]
        good = {"row_id": "expected", "runner_exit": "0", "semantic_check": "ok", "request_scale_divisor": "1"}
        self.aggregate(task, [good])
        result = self.outcome(task)
        self.assertEqual(result["state"], "COMPLETE_NATIVE_GATES")
        self.assertIn("final raw/provenance analysis remains separate", result["acceptance"])
        for rows in ([dict(good, row_id="wrong")], [good, good],
                     [dict(good, semantic_check="missing_final_stats")],
                     [dict(good, request_scale_divisor="1024")], [dict(good, runner_exit="124")]):
            with self.subTest(rows=rows):
                self.aggregate(task, rows)
                self.assertEqual(self.outcome(task)["state"], "FAILED_OR_INCOMPLETE")
        self.aggregate(task, [good])
        self.assertIn("runner_exit:7", self.outcome(task, 7)["errors"])

    def test_knee_aggregate_must_be_unique_and_match_expected_rows(self):
        task = self.tasks[2]
        good = {"row_id": "expected", "runner_exit": "0", "semantic_check": "ok", "request_scale_divisor": "1"}
        source = self.aggregate(task, [good])
        self.assertEqual(self.outcome(task)["state"], "COMPLETE_NATIVE_GATES")
        extra = Path(task.out_dir) / "ssd2" / source.name
        extra.parent.mkdir()
        extra.write_bytes(source.read_bytes())
        self.assertIn("missing_or_ambiguous_aggregate", self.outcome(task)["errors"])

    def test_qp_zero_exit_requires_verified_complete_report(self):
        task = self.tasks[0]
        missing = campaign.task_outcome(task.to_dict(), 0)
        self.assertEqual(missing["state"], "FAILED_OR_INCOMPLETE")
        path = Path(task.out_dir)
        path.mkdir(parents=True)
        (path / "report.json").write_text(json.dumps({"cases": [{"state": "complete"}] * 3}))
        with patch.object(campaign.qp, "verify_report", return_value=["qp_inputs_changed_during_execution"]):
            result = campaign.task_outcome(task.to_dict(), 0)
        self.assertEqual(result["completed_rows"], 3)
        self.assertEqual(result["state"], "FAILED_OR_INCOMPLETE")
        self.assertIn("qp_inputs_changed_during_execution", result["errors"])

    def test_prepare_refuses_existing_directory_without_changing_files(self):
        self.output.mkdir()
        sentinel = self.output / "plan.json"
        sentinel.write_text("user-owned")
        with patch.object(campaign.planner, "make_tasks", return_value=(self.tasks, self.coverage)), \
             patch.object(campaign, "campaign_inputs", return_value=self.inputs), \
             patch.object(campaign.subprocess, "run") as run:
            with self.assertRaises(FileExistsError):
                campaign.prepare(self.output, 44, [])
        run.assert_not_called()
        self.assertEqual(sentinel.read_text(), "user-owned")

    def test_prepare_requires_enough_slots_for_internal_qp_concurrency(self):
        for slots in (-1, 0, 1, 2):
            with self.subTest(slots=slots), self.assertRaisesRegex(ValueError, "three slots"):
                campaign.prepare(self.output, slots, [])
        self.assertFalse(self.output.exists())

    def test_failed_native_dry_run_persists_invalid_plan(self):
        with patch.object(campaign.planner, "make_tasks", return_value=(self.tasks, self.coverage)), \
             patch.object(campaign, "campaign_inputs", return_value=self.inputs), \
             patch.object(campaign.subprocess, "run", return_value=SimpleNamespace(returncode=2)) as run:
            with self.assertRaisesRegex(ValueError, "native preparation failed"):
                campaign.prepare(self.output, 44, [])
        self.assertEqual(run.call_count, 2)
        self.assertTrue(all(call.args[0][-1] == "--dry-run" for call in run.call_args_list))
        record = json.loads((self.output / "plan.json").read_text())
        self.assertEqual(record["state"], "INVALID")
        self.assertEqual(len(record["failures"]), 2)
        self.assertFalse(Path(self.tasks[0].out_dir).exists())

    def test_preparation_detects_source_drift_even_when_all_dry_runs_exit_zero(self):
        with patch.object(campaign.planner, "make_tasks", return_value=(self.tasks, self.coverage)), \
             patch.object(campaign, "campaign_inputs", side_effect=[self.inputs, {"identity": "changed"}]), \
             patch.object(campaign.subprocess, "run", return_value=SimpleNamespace(returncode=0)):
            with self.assertRaisesRegex(ValueError, "native preparation failed"):
                campaign.prepare(self.output, 44, [])
        record = json.loads((self.output / "plan.json").read_text())
        self.assertIn({"error": "inputs_changed_during_preparation"}, record["failures"])

    def test_read_prepared_accepts_only_unchanged_canonical_plan(self):
        record = self.prepared_record()
        self.assertEqual(self.read_prepared(), record)
        record["simulator_slots"] = 43
        campaign.write_json(self.output / "plan.json", record)
        with self.assertRaisesRegex(ValueError, "digest mismatch"):
            self.read_prepared()
        record["tasks"][0]["slots"] = 1
        self.save_plan(record)
        with self.assertRaisesRegex(ValueError, "canonical frozen tasks"):
            self.read_prepared()

    def test_read_prepared_rejects_source_or_prepared_artifact_drift(self):
        record = self.prepared_record()
        record["inputs"] = {"identity": "old"}
        self.save_plan(record)
        with self.assertRaisesRegex(ValueError, "changed since preparation"):
            self.read_prepared()
        record["inputs"] = self.inputs
        artifact = self.output / "plan.csv"
        artifact.write_text("prepared rows")
        record["prepared_artifacts"] = [campaign.scaling.file_record(artifact)]
        self.save_plan(record)
        self.read_prepared()
        artifact.write_text("changed rows")
        with self.assertRaisesRegex(ValueError, "prepared artifact changed"):
            self.read_prepared()

    def test_read_prepared_refuses_all_raw_output_markers(self):
        for name in ("summary.csv", "provenance.json", "gids_progress.jsonl", "rows", "qp"):
            with self.subTest(marker=name), tempfile.TemporaryDirectory() as directory:
                self.output = Path(directory) / "campaign"
                self.tasks = (self.task("qp", "qp"), self.task("frozen"))
                self.prepared_record()
                marker = (Path(self.tasks[0].out_dir) if name == "qp" else
                          Path(self.tasks[1].out_dir) / "nested" / name)
                marker.parent.mkdir(parents=True, exist_ok=True)
                if name in {"rows", "qp"}:
                    marker.mkdir()
                else:
                    marker.write_text("retained raw evidence")
                with self.assertRaisesRegex(ValueError, "refusing to reuse raw task output"):
                    self.read_prepared()

    def test_read_prepared_rejects_wrong_root_or_invalid_state(self):
        record = self.prepared_record()
        for field, value in (("out_dir", "/different"), ("state", "INVALID")):
            changed = dict(record, **{field: value})
            self.save_plan(changed)
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, "not the prepared output"):
                self.read_prepared()

    def test_finite_scheduler_never_exceeds_slots_and_continues_after_failures(self):
        tasks = (self.task("qp", "qp"), self.task("fails"), self.task("cannot_launch"), self.task("later"))
        record = self.prepared_record(tasks, slots=4)
        children = []
        launched = []
        occupations = []
        statuses = []
        real_write_json = campaign.write_json

        def spawn(command, **kwargs):
            name = command[1]
            launched.append(name)
            if name == "cannot_launch":
                raise OSError("test executable missing")
            slots = 3 if name == "qp" else 1
            occupied = sum(child.slots for child in children if child.returncode is None) + slots
            occupations.append(occupied)
            self.assertLessEqual(occupied, 4)
            child = SimpleNamespace(pid=1000 + len(children), slots=slots, returncode=None,
                                    remaining=3 if name == "qp" else 1,
                                    stdout=kwargs["stdout"], stderr=kwargs["stderr"])
            def poll():
                child.remaining -= 1
                if child.remaining <= 0:
                    child.returncode = 7 if name == "fails" else 0
                return child.returncode
            child.poll = poll
            children.append(child)
            return child

        def outcome(task, code):
            return {"state": "COMPLETE_NATIVE_GATES" if code == 0 else "FAILED_OR_INCOMPLETE",
                    "runner_exit": code}

        def remember(path, value):
            if path.name == "status.json":
                statuses.append(json.loads(json.dumps(value)))
            real_write_json(path, value)

        with patch.object(campaign, "read_prepared", return_value=record), \
             patch.object(campaign, "campaign_inputs", return_value=self.inputs), \
             patch.object(campaign.subprocess, "Popen", side_effect=spawn), \
             patch.object(campaign, "task_outcome", side_effect=outcome), \
             patch.object(campaign, "finish_analysis", return_value=[]), \
             patch.object(campaign, "write_json", side_effect=remember), \
             patch.object(campaign.time, "monotonic", return_value=0), \
             patch.object(campaign.time, "sleep") as sleep, redirect_stdout(StringIO()):
            self.assertEqual(campaign.run(self.output), 1)
        self.assertEqual(launched, [task.task_id for task in tasks])
        self.assertEqual(max(occupations), 4)
        self.assertLess(sleep.call_count, 10)
        self.assertTrue(all(state["occupied_simulator_slots"] <= 4 for state in statuses))
        self.assertTrue(all(child.stdout.closed and child.stderr.closed for child in children))
        final = statuses[-1]
        self.assertEqual(final["state"], "FINISHED_WITH_FAILURES")
        self.assertEqual(final["finished_tasks"]["cannot_launch"]["state"], "LAUNCH_FAILED")
        self.assertEqual(final["finished_tasks"]["later"]["state"], "COMPLETE_NATIVE_GATES")
        self.assertEqual(final["occupied_simulator_slots"], 0)
        self.assertEqual(final["queued_tasks"], 0)

    def test_input_drift_drains_active_tasks_and_blocks_queued_dispatch(self):
        tasks = (self.task("qp", "qp"), self.task("queued"))
        record = self.prepared_record(tasks, slots=3)
        with patch.object(campaign, "read_prepared", return_value=record), \
             patch.object(campaign, "campaign_inputs", side_effect=[self.inputs, {"identity": "changed"}]), \
             patch.object(campaign.subprocess, "Popen") as popen, \
             patch.object(campaign, "task_outcome", return_value={"state": "COMPLETE_NATIVE_GATES"}), \
             patch.object(campaign, "finish_analysis") as analyze, \
             patch.object(campaign.time, "monotonic", return_value=0), \
             patch.object(campaign.time, "sleep"), redirect_stdout(StringIO()):
            popen.return_value.pid = 1234
            popen.return_value.poll.side_effect = [None, 0]
            self.assertEqual(campaign.run(self.output), 2)
        popen.assert_called_once()
        analyze.assert_not_called()
        final = json.loads((self.output / "status.json").read_text())
        self.assertEqual(final["state"], "BLOCKED_INPUT_DRIFT")
        self.assertEqual(final["queued_task_ids"], ["queued"])
        self.assertEqual(final["occupied_simulator_slots"], 0)

    def test_duplicate_start_refused_before_launching_any_child(self):
        record = self.prepared_record()
        marker = self.output / "started.json"
        marker.write_text("retained previous launch")
        with patch.object(campaign, "read_prepared", return_value=record), \
             patch.object(campaign.subprocess, "Popen") as popen:
            with self.assertRaises(FileExistsError):
                campaign.run(self.output)
        popen.assert_not_called()
        self.assertEqual(marker.read_text(), "retained previous launch")


if __name__ == "__main__":
    unittest.main()
