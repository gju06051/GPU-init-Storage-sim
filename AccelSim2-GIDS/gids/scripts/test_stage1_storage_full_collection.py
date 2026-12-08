#!/usr/bin/env python3
"""Fail-closed full-work collection; no simulator or measured hardware needed."""

import copy
import json
import os
import shlex
import subprocess
import sys
import tempfile
import unittest
from dataclasses import asdict
from pathlib import Path
from unittest.mock import patch

import collect_stage1_storage_full as collector
import test_stage1_progress as progress_fixtures
import test_stage1_ssd_scaling_runner as scaling_fixtures
import test_stage1_storage_families as family_fixtures


family = collector.family
scaling = collector.scaling
fixed = collector.fixed


class ProgressTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.path = Path(self.temporary.name) / "progress.jsonl"

    def write(self, *records, suffix=b""):
        self.path.write_bytes(b"".join(json.dumps(value).encode() + b"\n" for value in records) + suffix)
        return collector.progress_snapshot(self.path)

    def test_sums_partition_counters_without_promoting_end(self):
        result = self.write(progress_fixtures.record(10), progress_fixtures.record(20, "end"))
        self.assertEqual(result["cycle"], 20)
        self.assertEqual(result["sequence"], 21)
        self.assertEqual(result["wall_seconds"], 2)
        self.assertEqual(result["partition_totals"]["transactions_completed"], 1)
        self.assertTrue(result["partial"])
        self.assertEqual(result["evidence_class"], "diagnostic_partial")
        self.assertNotIn("final_metrics", result)

    def test_duplicate_sequence_and_duplicate_json_key_are_diagnostic_errors(self):
        result = self.write(progress_fixtures.record(10), progress_fixtures.record(10))
        self.assertEqual(result["errors"], 1)
        self.assertEqual(result["records"], 1)
        duplicate = json.dumps(progress_fixtures.record(20)).replace('"cycle": 20', '"cycle": 20, "cycle": 99')
        result = self.write(progress_fixtures.record(10), suffix=duplicate.encode() + b"\n")
        self.assertEqual(result["errors"], 1)
        self.assertEqual(result["cycle"], 10)

    def test_concurrent_truncated_append_preserves_last_complete_snapshot(self):
        result = self.write(progress_fixtures.record(10), suffix=b'{"schema_version":')
        self.assertEqual(result["truncated_last_line"], 1)
        self.assertEqual(result["status"], "partial_truncated")
        self.assertEqual(result["cycle"], 10)
        self.assertTrue(result["partial"])

    def test_malformed_complete_line_never_becomes_final(self):
        result = self.write(progress_fixtures.record(10), suffix=b"garbage\n")
        self.assertEqual(result["errors"], 1)
        self.assertEqual(result["cycle"], 10)

    def test_optional_age_is_max_while_scan_counters_are_sums(self):
        record = progress_fixtures.record(10)
        for index, partition in enumerate(record["partitions"]):
            partition["control_oldest_dispatch_age_cycles"] = 10 + index
            partition["control_scan_visits"] = 100 + index
        result = self.write(record)
        self.assertEqual(result["max_control_oldest_dispatch_age_cycles"], 11)
        self.assertEqual(result["partition_diagnostics"]["control_scan_visits"], 201)
        self.assertEqual(result["optional_counter_errors"], [])
        self.assertIn("overlap", result["wait_inventory_note"])

    def test_optional_counter_must_be_unsigned_and_present_on_all_partitions(self):
        for value in (True, -1, 0.5, "1", None):
            record = progress_fixtures.record(10)
            for partition in record["partitions"]:
                partition["control_scan_visits"] = value
            self.assertTrue(self.write(record)["optional_counter_errors"])
        record["partitions"][0]["control_scan_visits"] = 1
        del record["partitions"][1]["control_scan_visits"]
        self.assertTrue(self.write(record)["optional_counter_errors"])


class CollectionTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.campaign = self.root / "campaign"
        self.campaign.mkdir()
        self.row, self.resolved = family_fixtures.plan(count=1, size=512, mode="direct_raw")
        self.output = self.campaign / self.row.row_id
        self.output.mkdir()
        self.command, budget = family.command_for(self.row, self.resolved, family_fixtures.MANIFEST,
                                                  self.output / "raw", 1, 0)
        self.plan = {**scaling.plan_record(self.row, self.command, 1), **budget,
                     "evidence_class": collector.FULL_EVIDENCE}
        scaling.write_json(self.output / "plan.json", self.plan)
        scaling.write_json(self.output / "resolved_profile.json", self.resolved)
        self.config = family.generated_config(self.output / "planned_config", family_fixtures.MANIFEST,
                                              self.row.profile, budget["max_cycle"], budget["drain_extra_cycle"])
        self.sentinel = self.root / "source_binary_fixture"
        self.sentinel.write_text("not simulator evidence; test-only fixture")
        self.inputs = {"source_files": [scaling.file_record(self.sentinel)],
                       "binary_files": [scaling.file_record(self.sentinel)],
                       "config_files": [scaling.file_record(path) for path in
                                        (self.config, self.output / "plan.json", self.output / "resolved_profile.json")]}
        self.inputs["source_digest"] = scaling.canonical_digest(self.inputs["source_files"])
        scaling.write_json(self.campaign / "inputs.json", self.inputs)
        self.digest = scaling.canonical_digest(self.inputs)
        self.report = {"schema_version": 1, "campaign": "storage_device_families", "state": "planned",
            "status": "RUNNING", "evidence_class": collector.FULL_EVIDENCE,
            "requested_rows": 1, "completed_rows": 0, "runs": [], "errors": [],
            "inputs_digest": self.digest, "inputs_file": str(self.campaign / "inputs.json"),
            "commands": [shlex.join(self.command)],
            "selection": {"devices": [self.row.product], "profiles": [self.row.profile], "counts": [1],
                          "modes": [self.row.mode], "request_bytes": 512, "request_scale_divisor": 1}}
        self.save_report()

    def save_report(self):
        scaling.write_json(self.campaign / "report.json", self.report)

    def collect(self):
        return collector.collect([self.campaign])

    def start(self):
        self.run = {"row_id": self.row.row_id, "state": "running", "plan": asdict(self.row),
                    "resolved_profile": self.resolved, "command": self.command,
                    "evidence_class": collector.FULL_EVIDENCE, "inputs_digest": self.digest}
        scaling.write_json(self.output / "run.json", self.run)
        raw = collector.raw_directory(self.output, self.row)
        raw.mkdir(parents=True)
        (raw / "gids_progress.jsonl").write_text(json.dumps(progress_fixtures.record(10, "end")) + "\n")

    def finish(self, requests=collector.FULL_REQUESTS):
        self.start()
        paths = collector.row_paths(self.output, self.row)
        paths["gpgpusim_config_run"].write_bytes(self.config.read_bytes())
        summary, text = family_fixtures.runtime_fixture(self.row, self.resolved, paths["gpgpusim_config_run"])
        summary.update(scaling_fixtures.clean_summary(self.row, requests))
        summary.update({name: str(paths[name]) for name in ("stdout", "stderr", "gpgpusim_config_run", "gids_progress_path")})
        summary.update({"sim_cycles": "1000000", "kernel_launches": "1"})
        summary.update({name: str(value) for name, value in fixed.extract_gids_progress_stats(paths["gids_progress_path"]).items()})
        array = "GIDS SSD array: scheduler=per_device " + " ".join(
            name + "=" + summary["stage1_ssd_array_" + name] for name in scaling.ARRAY_FIELDS)
        order = ("accepted", "completed", "reads", "writes", "read_bytes", "write_bytes", "inflight",
                 "max_inflight", "queue_cycles", "max_queue", "sampled_latency_cycles", "max_sampled_latency",
                 "tails", "iops_limited", "bandwidth_limited", "shared_iops_limited", "direction_iops_limited",
                 "shared_bandwidth_limited", "direction_bandwidth_limited")
        device = "GIDS SSD device 0: " + " ".join(name + "=" + summary["stage1_ssd_device_" + name] for name in order)
        text += "\ngpu_sim_cycle = 1000000\ngpu_tot_sim_cycle = 1000000\n" + array + "\n" + device + "\n"
        paths["stdout"].write_text(text)
        for name in ("stderr", "runner_stdout", "runner_stderr"):
            paths[name].write_text("")
        scaling.write_csv(paths["summary"], [{name: value for name, value in summary.items()
                                               if not name.startswith("stage1_ssd_")}])
        self.run.update(state="complete", status="PASS", runner_exit=0, errors=[], summary=summary,
                        host_elapsed_seconds=1, artifacts={name: scaling.file_record(path) for name, path in paths.items()})
        scaling.write_json(self.output / "run.json", self.run)
        self.report.update(state="finished", status="PASS", completed_rows=1, runs=[self.run])
        self.save_report()
        # This test isolates collector logic, not the separately covered C++
        # textual GIDS partition parser. SSD parsing and runtime gates are real.
        self.addCleanup(patch.stopall)
        patch.object(fixed, "extract_gids_partition_stats", return_value={name: summary[name]
                     for name in (*scaling.ZERO_DRAIN_FIELDS, *scaling.COUNT_FIELDS)}).start()
        patch.object(fixed, "extract_backend_partition_stats", return_value={}).start()

    def test_unstarted_and_stale_running_are_distinct_neither_is_complete(self):
        result = self.collect()
        self.assertEqual(result["row_status_counts"]["UNSTARTED"], 1)
        self.start()
        result = self.collect()
        self.assertEqual(result["status"], "IN_PROGRESS_OR_INTERRUPTED")
        self.assertEqual(result["clean_rows"], 0)
        row = result["campaigns"][0]["rows"][0]
        self.assertIsNone(row["final_metrics"])
        self.assertEqual(row["process_liveness"], "not_checked")
        self.assertEqual(row["progress"]["reason"], "end")

    def test_full_clean_final_metrics_are_separate_from_partial_snapshot(self):
        self.finish()
        result = self.collect()
        self.assertEqual(result["status"], "PASS", result)
        self.assertFalse(result["measured_hardware_fit"])
        row = result["campaigns"][0]["rows"][0]
        self.assertEqual(row["final_metrics"]["logical_requests"], 262144)
        self.assertEqual(row["progress"]["partition_totals"]["transactions_completed"], 1)
        self.assertEqual(row["final_metrics"]["transactions_completed"], "262144")
        self.assertAlmostEqual(row["final_metrics"]["single_kernel_elapsed_us"], 1000000 / 1410)

    def test_parent_pass_cannot_promote_missing_or_partial_runs(self):
        self.report.update(status="PASS", state="finished")
        self.save_report()
        self.assertEqual(self.collect()["status"], "INVALID")
        self.start()
        self.assertEqual(self.collect()["status"], "INVALID")

    def test_partial_sidecar_without_run_metadata_is_not_called_unstarted(self):
        self.start()
        (self.output / "run.json").unlink()
        result = self.collect()
        self.assertEqual(result["row_status_counts"]["IN_PROGRESS_OR_INTERRUPTED"], 1)
        self.assertEqual(result["clean_rows"], 0)

    def test_clean_32_request_execution_cannot_satisfy_full_work(self):
        self.finish(requests=32)
        result = self.collect()
        self.assertEqual(result["status"], "INVALID")
        self.assertTrue(any(error.startswith("semantic:")
                            for error in result["campaigns"][0]["rows"][0]["errors"]))

    def test_removed_required_artifact_cannot_pass(self):
        self.finish()
        del self.run["artifacts"]["stdout"]
        scaling.write_json(self.output / "run.json", self.run)
        self.save_report()
        result = self.collect()
        self.assertEqual(result["status"], "INVALID")
        self.assertIn("missing_or_unexpected_artifact_set", result["campaigns"][0]["rows"][0]["errors"])

    def test_reduced_workloads_zero_rows_and_subset_report_rejected(self):
        original = copy.deepcopy(self.report)
        for field, value in (("request_scale_divisor", 8192), ("request_scale_divisor", True), ("modes", [])):
            self.report = copy.deepcopy(original)
            self.report["selection"][field] = value
            self.save_report()
            self.assertEqual(self.collect()["status"], "INVALID")
        self.report = copy.deepcopy(original)
        self.report["requested_rows"] = 0
        self.save_report()
        self.assertEqual(self.collect()["status"], "INVALID")
        self.report = copy.deepcopy(original)
        extra = self.campaign / "omitted_row"
        extra.mkdir()
        scaling.write_json(extra / "plan.json", self.plan)
        self.save_report()
        self.assertEqual(self.collect()["status"], "INVALID")

    def test_duplicate_or_unexpected_reported_rows_rejected(self):
        self.start()
        for runs in ([self.run, self.run], [{"row_id": "unexpected"}]):
            self.report.update(runs=runs, completed_rows=len(runs))
            self.save_report()
            self.assertEqual(self.collect()["status"], "INVALID")

    def test_duplicate_campaigns_and_empty_selection_rejected(self):
        for campaigns in ([], [self.campaign, self.campaign]):
            with self.assertRaises(ValueError):
                collector.collect(campaigns)

    def test_source_config_binary_or_plan_tamper_rejected(self):
        for path in (self.sentinel, self.config, self.output / "plan.json"):
            before = path.read_bytes()
            path.write_bytes(before + b"\nchanged\n")
            self.assertEqual(self.collect()["status"], "INVALID")
            path.write_bytes(before)

    def test_reduced_plan_or_command_is_rejected_even_after_rehashing(self):
        self.plan["simulated_logical_requests"] = 32
        self.plan["command"] = self.plan["command"].replace("GIDS_SCADA_THREADS=262144", "GIDS_SCADA_THREADS=32")
        scaling.write_json(self.output / "plan.json", self.plan)
        self.inputs["config_files"] = [scaling.file_record(Path(item["path"])) for item in self.inputs["config_files"]]
        scaling.write_json(self.campaign / "inputs.json", self.inputs)
        self.report["inputs_digest"] = scaling.canonical_digest(self.inputs)
        self.report["commands"] = [self.plan["command"]]
        self.save_report()
        result = self.collect()
        self.assertEqual(result["status"], "INVALID")
        self.assertIn("not_full_work:simulated_logical_requests", result["campaigns"][0]["rows"][0]["errors"])

    def test_completed_raw_artifact_tamper_rejected(self):
        self.finish()
        paths = collector.row_paths(self.output, self.row)
        for name in ("stdout", "gids_progress_path", "summary"):
            original = paths[name].read_bytes()
            paths[name].write_bytes(original + b"tamper\n")
            self.assertEqual(self.collect()["status"], "INVALID", name)
            paths[name].write_bytes(original)

    def test_stored_summary_only_change_rejected(self):
        self.finish()
        self.run["summary"]["gids_total_transactions_completed"] = "32"
        scaling.write_json(self.output / "run.json", self.run)
        self.save_report()
        result = self.collect()
        self.assertEqual(result["status"], "INVALID")

    def test_raw_runtime_profile_substitution_rejected_even_with_updated_hash(self):
        self.finish()
        paths = collector.row_paths(self.output, self.row)
        paths["stdout"].write_text(paths["stdout"].read_text().replace("id=intel_optane_p5800x", "id=samsung_980pro"))
        self.run["artifacts"]["stdout"] = scaling.file_record(paths["stdout"])
        scaling.write_json(self.output / "run.json", self.run)
        self.save_report()
        result = self.collect()
        self.assertEqual(result["status"], "INVALID")
        self.assertIn("runtime_profile_mismatch:id", result["campaigns"][0]["rows"][0]["errors"])

    def test_incomplete_run_keeps_partial_and_never_passes(self):
        self.start()
        self.run.update(state="incomplete", status="FAIL", errors=["runner_exit:124"])
        scaling.write_json(self.output / "run.json", self.run)
        self.report.update(runs=[self.run], completed_rows=1)
        self.save_report()
        result = self.collect()
        self.assertEqual(result["status"], "INCOMPLETE")
        self.assertEqual(result["campaigns"][0]["rows"][0]["progress"]["cycle"], 10)

    def test_invalid_metadata_is_fail_closed_not_an_exception(self):
        for value in ([], None, True):
            self.report["selection"] = value
            self.save_report()
            self.assertEqual(self.collect()["status"], "INVALID")

    def test_output_only_replaces_its_own_matching_report(self):
        report = self.collect()
        output = self.root / "collected.json"
        collector.write_output(output, report)
        collector.write_output(output, report)
        self.assertEqual(collector.read_object(output)["collector"], collector.COLLECTOR)
        for path in (self.sentinel, self.campaign / "report.json", self.output / "raw/new.json"):
            with self.assertRaises(ValueError):
                collector.write_output(path, report)
        foreign = self.root / "foreign.json"
        scaling.write_json(foreign, {"status": "PASS"})
        with self.assertRaises(ValueError):
            collector.write_output(foreign, report)

    def test_output_symlink_and_hardlink_cannot_overwrite_input(self):
        report = self.collect()
        for kind in ("symlink", "hardlink"):
            path = self.root / kind
            if kind == "symlink":
                path.symlink_to(self.sentinel)
            else:
                os.link(self.sentinel, path)
            with self.assertRaises(ValueError):
                collector.write_output(path, report)
        self.assertIn("test-only fixture", self.sentinel.read_text())

    def test_require_complete_cli_rejects_live_snapshot(self):
        self.start()
        result = subprocess.run([sys.executable, str(Path(collector.__file__)), "--campaign", str(self.campaign),
                                 "--require-complete"], capture_output=True, text=True)
        self.assertEqual(result.returncode, 1, result.stderr)
        self.assertIn("IN_PROGRESS_OR_INTERRUPTED", result.stdout)


if __name__ == "__main__":
    unittest.main()
