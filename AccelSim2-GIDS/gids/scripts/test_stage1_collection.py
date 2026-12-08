import tempfile
import unittest
from pathlib import Path

from collect_stage1_campaign import collect
from run_stage1_ssd_scaling_matrix import write_csv


class CollectionTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix="gids-stage1-collect-")
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)

    def shard(self, name, row):
        path = self.root / name
        path.mkdir()
        write_csv(path / "plan.csv", [{"row_id": row, "request_scale_divisor": "1024"}])
        write_csv(path / "aggregate_summary.csv", [{"row_id": row, "status": "MAX_CYCLE"}])
        (path / "rows" / row).mkdir(parents=True)
        return path

    def test_collection_does_not_promote_or_copy_results(self):
        shard = self.shard("a", "r1")
        report = collect([shard], self.root / "out")
        self.assertEqual(report["status"], "COLLECTED_NOT_ACCEPTED")
        self.assertEqual((self.root / "out/rows/r1").resolve(), shard / "rows/r1")
        self.assertIn("1024", (self.root / "out/plan.csv").read_text())
        self.assertIn("MAX_CYCLE", (self.root / "out/aggregate_summary.csv").read_text())
        collect([shard], self.root / "out")

    def test_duplicate_shards_rejected(self):
        shard = self.shard("a", "r1")
        with self.assertRaisesRegex(ValueError, "overlapping"):
            collect([shard, shard], self.root / "out")

    def test_existing_evidence_is_not_replaced(self):
        shard = self.shard("a", "r1")
        (self.root / "out/rows/r1").mkdir(parents=True)
        with self.assertRaisesRegex(ValueError, "refusing"):
            collect([shard], self.root / "out")

    def test_prior_rows_are_not_silently_dropped(self):
        first, second = self.shard("a", "r1"), self.shard("b", "r2")
        collect([first, second], self.root / "out")
        with self.assertRaisesRegex(ValueError, "silently remove"):
            collect([first], self.root / "out")

    def test_output_metadata_symlinks_cannot_overwrite_source_evidence(self):
        shard = self.shard("a", "r1")
        original = shard / "rows/r1/stdout.log"
        original.write_text("ORIGINAL RAW LOG\n")
        for filename in ("plan.csv", "aggregate_summary.csv", "collection.json"):
            with self.subTest(filename=filename):
                out = self.root / ("out_" + filename.replace(".", "_"))
                out.mkdir()
                (out / filename).symlink_to(original)
                with self.assertRaisesRegex(ValueError, "indirect or non-file"):
                    collect([shard], out)
                self.assertEqual(original.read_text(), "ORIGINAL RAW LOG\n")
                self.assertFalse((out / "rows").exists())
                self.assertEqual(list(out.iterdir()), [out / filename])

    def test_broken_metadata_symlink_is_rejected_before_creating_its_target(self):
        shard = self.shard("a", "r1")
        out = self.root / "out"
        out.mkdir()
        missing = shard / "not_created.csv"
        (out / "aggregate_summary.csv").symlink_to(missing)
        with self.assertRaisesRegex(ValueError, "indirect or non-file"):
            collect([shard], out)
        self.assertFalse(missing.exists())
        self.assertFalse((out / "plan.csv").exists())
        self.assertFalse((out / "rows").exists())

    def test_row_root_symlink_cannot_add_links_to_source_directory(self):
        shard = self.shard("a", "r1")
        source_rows = self.root / "source_rows"
        source_rows.mkdir()
        (source_rows / "sentinel").write_text("preserve")
        out = self.root / "out"
        out.mkdir()
        (out / "rows").symlink_to(source_rows, target_is_directory=True)
        with self.assertRaisesRegex(ValueError, "linked collection row directory"):
            collect([shard], out)
        self.assertEqual([path.name for path in source_rows.iterdir()], ["sentinel"])
        self.assertFalse((out / "plan.csv").exists())

    def test_non_file_metadata_is_rejected_before_creating_links(self):
        shard = self.shard("a", "r1")
        out = self.root / "out"
        (out / "aggregate_summary.csv").mkdir(parents=True)
        with self.assertRaisesRegex(ValueError, "indirect or non-file"):
            collect([shard], out)
        self.assertFalse((out / "rows").exists())
        self.assertFalse((out / "plan.csv").exists())


if __name__ == "__main__":
    unittest.main()
