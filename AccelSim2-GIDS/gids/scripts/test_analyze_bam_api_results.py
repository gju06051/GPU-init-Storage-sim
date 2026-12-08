#!/usr/bin/env python3
"""Artifact/admission tests; fixture PASS is not simulator/hardware evidence."""
from copy import deepcopy
from dataclasses import asdict, replace
import csv
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import analyze_bam_api_results as analysis
import run_bam_api_campaign as gate
from test_bam_api_campaign import fixture, echo


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, sort_keys=True) + "\n")


def fixture_campaign(root, cases=None, cancel_last=False):
    campaign = root / "campaign"
    cases = cases or [gate.Case("bfs")]
    plans, runs = [], []
    for index, case in enumerate(cases):
        case_dict = asdict(case)
        key = analysis.case_key(case_dict)
        destination = campaign / "rows" / key
        raw = destination / "raw"
        raw.mkdir(parents=True)
        manifest = destination / "workload.tsv"
        manifest.write_text("immutable workload fixture\n")
        plans.append({"key": key, "case": case_dict, "destination": str(destination),
                      "command": ["fixture"], "manifest": analysis.record(manifest)})
        if cancel_last and index == len(cases) - 1:
            result = {"key": key, "case": case_dict, "status": "FAIL", "errors": ["no summary"], "host_seconds": 1.0}
        else:
            summary, text, value = fixture(case)
            summary["gids_total_busy_waits"] = "0"
            summary["gids_total_evictions"] = "0"
            summary["gids_total_hits"] = str(int(summary["gids_total_transactions_completed"]) -
                                              int(summary["gids_total_storage_read_completions"]))
            summary["gids_total_misses"] = summary["gids_total_storage_read_completions"]
            stdout = raw / "stdout.log"
            summary["stdout"] = str(stdout)
            mhz = analysis.CLOCKS_MHZ[case.profile]
            stdout.write_text(echo(text, value) + f"-gpgpu_clock_domains {mhz}:{mhz}:{mhz}:2000\n")
            summary_path = raw / "summary.csv"
            with summary_path.open("w", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=list(summary))
                writer.writeheader()
                writer.writerow(summary)
            result = {"key": key, "case": case_dict, "status": "PASS", "errors": [], "runner_exit": 0,
                      "host_seconds": 1.0, "workload_result": value,
                      "summary": analysis.record(summary_path), "stdout": analysis.record(stdout)}
            for name, field in {"cycles": "tot_sim_cycles", "parents": "gids_total_transactions_completed",
                                "storage_reads": "gids_total_storage_read_completions",
                                "cache_hits": "gids_total_hits", "cache_misses": "gids_total_misses"}.items():
                result[name] = summary[field]
        write_json(destination / "result.json", result)
        runs.append(result)
    prepared = {"rows": plans, "hardware_mse": None}
    prepared["digest"] = analysis.digest(prepared)
    report = {"prepared_digest": prepared["digest"], "runs": runs, "total": len(runs), "completed": len(runs),
              "status": "FAIL" if cancel_last else "PASS", "errors": ["interrupted_or_dispatch_stopped"] if cancel_last else [],
              "active": [], "queued": 0, "finished_utc": "2026-09-14T00:00:00Z", "hardware_mse": None,
              "paper_dataset_reproduction": False}
    write_json(campaign / "prepared.json", prepared)
    write_json(campaign / "report.json", report)
    retirement = None
    if cancel_last:
        def portable(path):
            return dict(analysis.record(path), path=str(path.relative_to(root)))
        retired = {"supervisor_status": "CANCELLED", "hardware_mse": None,
                   "artifacts": [portable(campaign / name) for name in ("prepared.json", "report.json")],
                   "original_conditions": len(runs), "retained_completed_conditions": len(runs) - 1,
                   "intentionally_cancelled_conditions": 1,
                   "cancelled_rows": [{"key": runs[-1]["key"], "case": runs[-1]["case"],
                                       "evidence_status": "INTENTIONALLY_CANCELLED_NOT_CLEAN_DRAIN"}],
                   "retained_rows": [{"key": row["key"], "status": "PASS",
                                      "result": portable(campaign / "rows" / row["key"] / "result.json")}
                                     for row in runs[:-1]]}
        retirement = root / "retirement.json"
        write_json(retirement, retired)
    return campaign, retirement


class AnalyzeAdmissionTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)

    def analyze(self, campaign, retirement=None):
        with patch.object(analysis, "REPO", self.root):
            return analysis.analyze(campaign, retirement)

    def mutate_report(self, campaign, mutation):
        report = analysis.read_json(campaign / "report.json")
        mutation(report)
        write_json(campaign / "report.json", report)

    def test_admits_complete_campaign_and_normalizes_cycles(self):
        campaign, _ = fixture_campaign(self.root)
        result = self.analyze(campaign)
        self.assertEqual(result["counts"]["admitted_pass"], 1)
        row = result["rows"][0]
        self.assertEqual(row["simulated_us"], row["cycles"] / 1980)
        self.assertIsNone(result["hardware_mse"])
        self.assertFalse(result["larger_than_hbm_validated"])

    def test_retains_parent_fail_and_excludes_only_hash_bound_cancellation(self):
        cases = [gate.Case("bfs"), gate.Case("cc", cache_bytes=8192)]
        campaign, retirement = fixture_campaign(self.root, cases, cancel_last=True)
        result = self.analyze(campaign, retirement)
        self.assertEqual(result["historical_campaign_status"], "FAIL")
        self.assertEqual(result["analysis_status"], "ADMITTED_COMPLETED_SUBSET")
        self.assertEqual(result["counts"], {"planned": 2, "admitted_pass": 1,
                                          "intentionally_cancelled": 1, "cancelled_not_clean_drain": 1})

    def test_failed_subset_requires_retirement(self):
        campaign, _ = fixture_campaign(self.root, [gate.Case("bfs"), gate.Case("cc")], True)
        with self.assertRaisesRegex(ValueError, "retirement evidence"):
            self.analyze(campaign)

    def test_retirement_does_not_allow_parent_unrelated_errors(self):
        campaign, retirement = fixture_campaign(self.root, [gate.Case("bfs"), gate.Case("cc")], True)
        self.mutate_report(campaign, lambda report: report["errors"].append("source_or_binary_changed_during_run"))
        retired = analysis.read_json(retirement)
        retired["artifacts"][1]["sha256"] = analysis.record(campaign / "report.json")["sha256"]
        write_json(retirement, retired)
        with self.assertRaisesRegex(ValueError, "unrelated errors"):
            self.analyze(campaign, retirement)

    def test_changed_raw_stdout_is_not_admitted(self):
        campaign, _ = fixture_campaign(self.root)
        run = analysis.read_json(campaign / "report.json")["runs"][0]
        Path(run["stdout"]["path"]).write_text("replaced stdout\n")
        with self.assertRaisesRegex(ValueError, "artifact hash mismatch"):
            self.analyze(campaign)

    def test_changed_raw_summary_is_not_admitted(self):
        campaign, _ = fixture_campaign(self.root)
        run = analysis.read_json(campaign / "report.json")["runs"][0]
        Path(run["summary"]["path"]).write_text("status\nOK\n")
        with self.assertRaisesRegex(ValueError, "artifact hash mismatch"):
            self.analyze(campaign)

    def test_changed_manifest_is_not_admitted(self):
        campaign, _ = fixture_campaign(self.root)
        plan = analysis.read_json(campaign / "prepared.json")["rows"][0]
        Path(plan["manifest"]["path"]).write_text("modified\n")
        with self.assertRaisesRegex(ValueError, "artifact hash mismatch"):
            self.analyze(campaign)

    def test_row_result_must_equal_parent_report(self):
        campaign, _ = fixture_campaign(self.root)
        self.mutate_report(campaign, lambda report: report["runs"][0].update(cycles="123"))
        with self.assertRaisesRegex(ValueError, "report/result mismatch"):
            self.analyze(campaign)

    def test_prepared_digest_must_match(self):
        campaign, _ = fixture_campaign(self.root)
        prepared = analysis.read_json(campaign / "prepared.json")
        prepared["digest"] = "0" * 64
        write_json(campaign / "prepared.json", prepared)
        with self.assertRaisesRegex(ValueError, "prepared digest mismatch"):
            self.analyze(campaign)

    def test_duplicate_report_rows_are_rejected(self):
        campaign, _ = fixture_campaign(self.root)
        self.mutate_report(campaign, lambda report: report["runs"].append(report["runs"][0]))
        with self.assertRaisesRegex(ValueError, "row set mismatch"):
            self.analyze(campaign)

    def test_running_report_is_not_admitted(self):
        campaign, _ = fixture_campaign(self.root)
        self.mutate_report(campaign, lambda report: report.update(active=["row"]))
        with self.assertRaisesRegex(ValueError, "not finalized"):
            self.analyze(campaign)

    def test_fabricated_hardware_metric_is_rejected(self):
        campaign, _ = fixture_campaign(self.root)
        self.mutate_report(campaign, lambda report: report.update(hardware_mse=0))
        with self.assertRaisesRegex(ValueError, "hardware"):
            self.analyze(campaign)

    def test_case_digest_preserves_legacy_identity_with_optional_null_budgets(self):
        case = asdict(gate.Case("bfs"))
        key = analysis.case_key(case)
        case.update(hbm_budget_bytes=None, reserved_hbm_bytes=None)
        self.assertEqual(analysis.case_key(case), key)
        case["hbm_budget_bytes"] = 1000000
        self.assertNotEqual(analysis.case_key(case), key)

    def test_integer_is_fail_closed(self):
        for value in (True, None, "", "nan", "1.0", -1, "-2"):
            with self.subTest(value=value), self.assertRaises(ValueError):
                analysis.integer(value, "test")

    def test_duplicate_json_keys_rejected(self):
        path = self.root / "duplicate.json"
        path.write_text('{"status":"PASS","status":"FAIL"}')
        with self.assertRaisesRegex(ValueError, "duplicate JSON"):
            analysis.read_json(path)

    def test_duplicate_summary_columns_rejected(self):
        path = self.root / "duplicate.csv"
        path.write_text("status,status\nOK,OK\n")
        with self.assertRaisesRegex(ValueError, "duplicate summary"):
            analysis.read_summary(path)

    def test_fresh_output_only_and_no_historical_writes(self):
        campaign, _ = fixture_campaign(self.root)
        result = self.analyze(campaign)
        original = analysis.record(campaign / "report.json")
        out = self.root / "analysis"
        analysis.write_analysis(result, out, campaign)
        self.assertTrue((out / "rows.csv").is_file())
        self.assertEqual(analysis.record(campaign / "report.json"), original)
        with self.assertRaisesRegex(ValueError, "already exists"):
            analysis.write_analysis(result, out, campaign)
        with self.assertRaisesRegex(ValueError, "historical campaign"):
            analysis.write_analysis(result, campaign / "analysis", campaign)


class MatchedComparisonTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)

    def test_matched_axes_and_shared_full_scan_label(self):
        base = gate.Case("bfs")
        cases = [base, replace(base, ssds=2), replace(base, cache_mode="cache_only"),
                 replace(base, hbm_chunk=32), replace(base, hbm_chunk=128),
                 replace(base, workload="cc"), replace(base, placement="memory")]
        campaign, _ = fixture_campaign(self.root, cases)
        result = analysis.analyze(campaign)
        for name in ("ssd_scaling", "cache_cold_vs_prepopulated", "bfs_vs_cc_shared_proxy"):
            self.assertEqual(len(result["comparisons"][name]), 1)
        self.assertEqual(len(result["comparisons"]["dma_fill_transfer_granularity"]), 2)
        self.assertEqual(result["aggregate"]["bfs_cc_identical_cycle_pairs"], 1)
        self.assertTrue(any("same synchronous full-edge-scan" in note for note in result["limitations"]))

    def test_bfs_cc_checksums_and_iteration_counts_may_legitimately_differ(self):
        campaign, _ = fixture_campaign(self.root)
        first = analysis.analyze(campaign)["rows"][0]
        second = deepcopy(first)
        second.update(workload="cc", key="cc", checksum="fedcba9876543210")
        self.assertEqual(len(analysis.comparisons([first, second], "workload", "bfs", ("cc",))), 1)
        second["iterations"] += 1
        pair = analysis.comparisons([first, second], "workload", "bfs", ("cc",))[0]
        self.assertFalse(pair["identical_logical_work_signature"])
        second["topology_hash"] = "different"
        with self.assertRaisesRegex(ValueError, "signature disagreement"):
            analysis.comparisons([first, second], "workload", "bfs", ("cc",))

    def test_named_array_selector_does_not_duplicate_alias_match(self):
        base = gate.Case("bfs")
        cases = [base, replace(base, storage_arrays="col_indices"), replace(base, placement="memory")]
        campaign, _ = fixture_campaign(self.root, cases)
        result = analysis.analyze(campaign)
        self.assertEqual(len(result["comparisons"]["placements"]), 1)

    def test_profile_speedup_uses_time_not_cycles(self):
        campaign, _ = fixture_campaign(self.root)
        first = analysis.analyze(campaign)["rows"][0]
        first.update(profile="bam_a100_pcie4", cycles=1410000, simulated_us=1000)
        second = dict(first, profile="h100_pcie5", cycles=1980000, simulated_us=1000, key="h100")
        pair = analysis.comparisons([first, second], "profile", "bam_a100_pcie4", ("h100_pcie5",))[0]
        self.assertEqual(pair["speedup_baseline_over_variant"], 1.0)

    def test_mismatched_dataset_not_compared(self):
        campaign, _ = fixture_campaign(self.root)
        first = analysis.analyze(campaign)["rows"][0]
        second = dict(first, ssds=2, vertices=4096, key="different_dataset")
        self.assertEqual(analysis.comparisons([first, second], "ssds", 1, (2,)), [])


if __name__ == "__main__":
    unittest.main()
