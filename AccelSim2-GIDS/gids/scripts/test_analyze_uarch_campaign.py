import csv
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import analyze_uarch_campaign as analysis


class CampaignAnalysisTests(unittest.TestCase):
    def test_same_workload_at_distinct_ssd_counts_has_separate_partial_reports(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(analysis, "RESULTS", Path(tmp)):
            base = Path(tmp) / "test"
            for config in ("4k-1ssd", "4k-10ssd", "4k"):
                run = base / config / "fixture/case"
                run.mkdir(parents=True)
                (run / "gids_pc_samples.tsv").touch()
                if config == "4k":
                    (run / "record.json").write_text(json.dumps(
                        {"config": "4k", "tier": "fixture", "status": "PASS", "ssds": 4}))
            with patch.object(sys, "argv", ["analyze_uarch_campaign.py", "--label", "test"]):
                self.assertEqual(analysis.main(), 0)
            out = base / "analysis"
            with (out / "tables.csv").open() as f:
                by_count = {int(row["ssds"]): row for row in csv.DictReader(f)}
            self.assertEqual(set(by_count), {1, 4, 10})
            for count, row in by_count.items():
                self.assertEqual(row["page_label"], "4k")
                report = json.loads((out / "runs" / row["config"] / "fixture/case.json").read_text())
                self.assertEqual(report["ssds"], count)
                self.assertEqual(report["status"], "PASS" if count == 4 else "running")

    def test_lineinfo_respects_result_and_build_provenance(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(analysis, "RESULTS", Path(tmp)):
            canonical = {"label": "default", "artifacts": {"build_label": "common-build"}}
            self.assertEqual(analysis.default_lineinfo(Path(tmp) / "default", canonical),
                             Path(tmp) / "common-build/lineinfo")
            label = Path(tmp) / "experiment"
            (label / "config").mkdir(parents=True)
            (label / "config/sources.json").write_text('{"build_label":"variant-build"}')
            self.assertEqual(analysis.default_lineinfo(label, canonical), Path(tmp) / "variant-build/lineinfo")
            (label / "lineinfo").mkdir()
            (label / "lineinfo/pairs.json").write_text("{}")
            self.assertEqual(analysis.default_lineinfo(label, canonical), label / "lineinfo")

    def test_identical_rows_from_two_campaigns_keep_their_builds_and_reports(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(analysis, "RESULTS", Path(tmp)):
            runs = []
            for name in ("first", "second"):
                label = Path(tmp) / name
                (label / "config").mkdir(parents=True)
                (label / "config/sources.json").write_text(json.dumps({"build_label": f"{name}-build"}))
                run = label / "4k-4ssd/fixture/case"
                run.mkdir(parents=True)
                runs.append(str(run))
            out = Path(tmp) / "tables"
            argv = ["analysis", "--runs", *runs, "--out", str(out)]
            with patch.object(sys, "argv", argv), patch.object(analysis, "Mapper") as mapper:
                self.assertEqual(analysis.main(), 0)
                self.assertEqual([args[0] for args, _ in mapper.call_args_list],
                                 [Path(tmp) / f"{name}-build/lineinfo" for name in ("first", "second")])
            with (out / "tables.csv").open() as f:
                self.assertEqual([r["campaign"] for r in csv.DictReader(f)], ["first", "second"])
            for source in ("first", "second"):
                report = out / "runs" / source / "4k-4ssd/fixture/case.json"
                res = json.loads(report.read_text())
                self.assertEqual(res["campaign"], source)
                self.assertEqual(Path(res["run"]), Path(tmp) / source / "4k-4ssd/fixture/case")


if __name__ == "__main__":
    unittest.main()
