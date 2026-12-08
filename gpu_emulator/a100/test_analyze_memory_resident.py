"""Timing aggregation must not turn cold startup, mismatched inputs, or CPU work into GPU speedups."""
import copy
import json
from pathlib import Path
import tempfile
import unittest

import analyze_memory_resident as report


class ComparisonTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.manifest = {"cases": ["01_fixture"], "variants": {"01_fixture": ["op"]}, "gpu_uuid": "GPU-test",
                         "build": {"binary_sha256": "build"}, "options": {"repeats": 3, "passes": 3}}
        self.records = []
        for i, scale in enumerate((1, 2, 8), 1):
            record = {"status": "PASS", "gpu_uuid": "GPU-test", "build": self.manifest["build"],
                      "bundles": {"op": {"layout": {"a": {"bytes": 32}}, "params": {"image_bytes": 4096},
                                          "image_sha256": "input"}},
                      "options": {"grid_sms": 106, "block": 128, "passes": 3, "page": 4096, "cache": 64 << 20,
                                  "queues": 16, "qdepth": 1024, "emu_sms": 2, "ssd": "optane"},
                      "rows": [{"variant": "op", "mode": mode, "status": "PASS", "returncode": 0,
                                "pass_ms": [1000, scale * cost, scale * cost],
                                "launch": {"max_blocks": 424, "block": 128}}
                               for mode, cost in (("direct", 1), ("bam", 4))]}
            self.records.append(record)
        self.save()

    def save(self):
        for i, record in enumerate(self.records, 1):
            path = self.root / "port" / f"r{i}" / "01_fixture.json"
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(record))

    def test_warm_excludes_startup_and_uses_median_of_processes(self):
        row, = report.port_rows(self.root, self.manifest)
        self.assertEqual(row["direct_warm_us"], 2000)
        self.assertEqual(row["bam_warm_over_direct"], 4)
        self.assertEqual(row["direct_first_us"], 1000000)
        self.assertEqual(row["direct_warm_run_max_us"], 8000)

    def test_rejects_changed_input_between_repeats(self):
        self.records[1]["bundles"]["op"]["image_sha256"] = "different"
        self.save()
        with self.assertRaisesRegex(ValueError, "different inputs"):
            report.port_rows(self.root, self.manifest)

    def test_rejects_failed_or_duplicate_mode(self):
        self.records[0]["rows"].append(copy.deepcopy(self.records[0]["rows"][0]))
        self.save()
        with self.assertRaisesRegex(ValueError, "missing/duplicate"):
            report.port_rows(self.root, self.manifest)

    def test_rejects_emulator_in_direct_result(self):
        self.records[0]["rows"][0]["emu"] = {"completed": 10}
        self.save()
        with self.assertRaisesRegex(ValueError, "emulator in direct"):
            report.port_rows(self.root, self.manifest)

    def test_engine_timings_counted_once_and_cpu_labeled(self):
        cell = {"median": 2, "repeats": 20}
        record = {"timing": {"pandas_cpu": cell}, "engines": {"pandas_cpu": {"timing": cell}}}
        timings = report.repeated_timings(record)
        self.assertEqual(list(timings), ["timing.pandas_cpu"])
        self.assertEqual(report.native_scope("22_dataframe_query", "timing.pandas_cpu", record)[0], "cpu_reference")

    def test_transfer_and_file_scopes_remain_explicit(self):
        self.assertEqual(report.native_scope("11_faiss_ivfpq", "timing", {})[0], "gpu_index_host_queries")
        self.assertEqual(report.native_scope("14_cudf_csv_decode", "timing.read_csv_file", {})[0], "host_file_page_cache")
        self.assertEqual(report.native_scope("14_cudf_csv_decode", "timing.read_csv_buffer", {})[0], "host_memory_input")


if __name__ == "__main__":
    unittest.main()
