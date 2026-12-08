#!/usr/bin/env python3
"""Adversarial exact timing-comparison tests; synthetic fixtures only."""
from copy import deepcopy
import csv
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import analyze_bam_api_results as evidence
import compare_bam_api_timing as compare
from test_analyze_bam_api_results import fixture_campaign, write_json


def summary_fixture():
    return {"tot_sim_cycles": "1234", "sim_cycles": "1234", "tot_sim_insn": "5678",
            "gids_total_transactions_completed": "10", "gids_total_storage_read_completions": "2",
            "gids_total_hits": "8", "gids_traffic_gpu_replay_read_bytes": "320",
            "gids_progress_last_cycle": "1234", "gids_progress_total_transactions_completed": "10",
            "gids_control_event_scan_visits": "100", "gids_queue_wait_cycles": "20",
            "seconds": "1.4", "gids_progress_records": "4", "gids_progress_last_sequence": "4",
            "gids_progress_last_record_line": "4", "gids_progress_last_wall_seconds": "1.3",
            "stdout": "/baseline/stdout.log", "gpgpusim_host_timing_dram_us": "10",
            "gpgpusim_host_timing_dram_calls": "50", "gpgpusim_host_timing_dram_pct": "20"}


class SummaryComparisonTests(unittest.TestCase):
    def test_host_only_changes_are_documented_and_do_not_change_simulated_equality(self):
        before = summary_fixture()
        after = dict(before)
        for field in compare.EXCLUSIONS:
            if field in after:
                after[field] = "changed host metadata"
        result = compare.summary_comparison(before, after)
        self.assertEqual(result["status"], "PASS")
        self.assertEqual(result["baseline_compared_values_sha256"], result["candidate_compared_values_sha256"])
        self.assertIn("gids_progress_last_cycle", result["compared_fields"])

    def test_cycle_instruction_traffic_origin_queue_and_scan_changes_fail(self):
        before = summary_fixture()
        for field in ("tot_sim_cycles", "sim_cycles", "tot_sim_insn", "gids_total_transactions_completed",
                      "gids_total_storage_read_completions", "gids_total_hits", "gids_traffic_gpu_replay_read_bytes",
                      "gids_progress_last_cycle", "gids_progress_total_transactions_completed",
                      "gids_control_event_scan_visits", "gids_queue_wait_cycles"):
            with self.subTest(field=field):
                after = dict(before, **{field: str(int(before[field]) + 1)})
                result = compare.summary_comparison(before, after)
                self.assertEqual(result["status"], "FAIL")
                self.assertEqual(result["mismatches"][0]["field"], field)

    def test_no_arbitrary_numeric_tolerance(self):
        before = summary_fixture()
        before["ipc"] = "1.000000"
        after = dict(before, ipc="1.000001")
        self.assertEqual(compare.summary_comparison(before, after)["status"], "FAIL")

    def test_new_counter_is_not_silently_dropped(self):
        before = summary_fixture()
        with self.assertRaisesRegex(ValueError, "schema mismatch"):
            compare.summary_comparison(before, dict(before, new_simulated_counter="1"))

    def test_only_explicit_null_budget_fields_are_ignored_in_case_identity(self):
        self.assertEqual(compare.canonical_case({"vertices": 35, "hbm_budget_bytes": None}), {"vertices": 35})
        self.assertEqual(compare.canonical_case({"vertices": 35, "hbm_budget_bytes": 100}),
                         {"vertices": 35, "hbm_budget_bytes": 100})

    def test_command_preserves_timing_knobs(self):
        before = ["python", "runner", "--manifest", "a", "--out-dir", "old", "--timeout", "60", "--latencies", "20"]
        after = ["python", "runner", "--manifest", "b", "--out-dir", "new", "--timeout", "120", "--latencies", "20"]
        self.assertEqual(compare.normalize_command(before), compare.normalize_command(after))
        after[-1] = "21"
        self.assertNotEqual(compare.normalize_command(before), compare.normalize_command(after))


class BoundCampaignTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.runtime = self.root / "libcudart.so"
        self.runtime.write_bytes(b"fixed simulator runtime fixture")
        self.config = self.root / "source.gpgpusim.config"
        self.config.write_text("identical GPU config\n")

    def campaign(self, name):
        campaign, _ = fixture_campaign(self.root / name)
        prepared = evidence.read_json(campaign / "prepared.json")
        report = evidence.read_json(campaign / "report.json")
        records = [evidence.record(self.runtime), evidence.record(self.config)]
        prepared["inputs"] = {"native": {"files": records, "digest": evidence.digest(records)}, "campaign": []}
        prepared["digest"] = evidence.digest({key: value for key, value in prepared.items() if key != "digest"})
        report["prepared_digest"] = prepared["digest"]
        for run in report["runs"]:
            summary_path = Path(run["summary"]["path"])
            summary = evidence.read_summary(summary_path)
            run_config = summary_path.parent / "gpgpusim.config"
            run_config.write_bytes(self.config.read_bytes())
            summary.update(gpgpusim_config_source=str(self.config), gpgpusim_config_run=str(run_config))
            with summary_path.open("w", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=list(summary))
                writer.writeheader()
                writer.writerow(summary)
            run["summary"] = evidence.record(summary_path)
            write_json(campaign / "rows" / run["key"] / "result.json", run)
        write_json(campaign / "prepared.json", prepared)
        write_json(campaign / "report.json", report)
        return campaign

    def test_end_to_end_frozen_hash_bound_exact_comparison(self):
        baseline, candidate = self.campaign("before"), self.campaign("after")
        result = compare.compare(baseline, candidate)
        self.assertEqual(result["status"], "PASS")
        self.assertEqual(result["pair_count"], 1)
        self.assertEqual(result["mismatched_fields"], 0)
        self.assertIsNone(result["hardware_mse"])

    def test_current_source_content_not_substituted_for_historical_capture(self):
        baseline, candidate = self.campaign("before"), self.campaign("after")
        # No attempt to call today's live capture_inputs() is permitted.
        with patch("run_stage1_v2_native_validation.capture_inputs", side_effect=AssertionError("live capture")):
            self.assertEqual(compare.compare(baseline, candidate)["status"], "PASS")

    def test_frozen_runtime_mismatch_rejects_admission(self):
        baseline, candidate = self.campaign("before"), self.campaign("after")
        prepared = evidence.read_json(candidate / "prepared.json")
        prepared["inputs"]["native"]["files"][0]["sha256"] = "f" * 64
        prepared["inputs"]["native"]["digest"] = evidence.digest(prepared["inputs"]["native"]["files"])
        prepared["digest"] = evidence.digest({key: value for key, value in prepared.items() if key != "digest"})
        report = evidence.read_json(candidate / "report.json")
        report["prepared_digest"] = prepared["digest"]
        write_json(candidate / "prepared.json", prepared)
        write_json(candidate / "report.json", report)
        with self.assertRaisesRegex(ValueError, "runtime identity mismatch"):
            compare.compare(baseline, candidate)

    def test_config_bytes_mismatch_rejects_admission(self):
        baseline, candidate = self.campaign("before"), self.campaign("after")
        run = evidence.read_json(candidate / "report.json")["runs"][0]
        summary = evidence.read_summary(Path(run["summary"]["path"]))
        Path(summary["gpgpusim_config_run"]).write_text("changed simulation config\n")
        with self.assertRaisesRegex(ValueError, "GPU config identity mismatch"):
            compare.compare(baseline, candidate)

    def test_invalid_raw_hash_is_rejected_before_comparison(self):
        baseline, candidate = self.campaign("before"), self.campaign("after")
        run = evidence.read_json(candidate / "report.json")["runs"][0]
        Path(run["summary"]["path"]).write_text("spoofed summary\n")
        with self.assertRaisesRegex(ValueError, "artifact hash mismatch"):
            compare.compare(baseline, candidate)

    def test_comparison_does_not_overwrite_evidence(self):
        baseline, candidate = self.campaign("before"), self.campaign("after")
        report = compare.compare(baseline, candidate)
        with self.assertRaisesRegex(ValueError, "historical campaign"):
            compare.write_report(report, candidate / "comparison", baseline, candidate)
        out = self.root / "comparison"
        compare.write_report(report, out, baseline, candidate)
        with self.assertRaisesRegex(ValueError, "output exists"):
            compare.write_report(report, out, baseline, candidate)


if __name__ == "__main__":
    unittest.main()
