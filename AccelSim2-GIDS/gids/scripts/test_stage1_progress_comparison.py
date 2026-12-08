"""Exact snapshot-prefix comparison never becomes full clean-drain evidence."""

import json
from pathlib import Path
import tempfile
import unittest

import compare_gids_progress as comparator
import run_fixed_backend_matrix as runner


def snapshot(cycle: int, sequence: int, reason: str = "periodic") -> dict:
    partitions = []
    for partition_id in (0, 1):
        partition = {name: partition_id + cycle for name in runner.GIDS_PROGRESS_COUNTERS}
        partition.update(partition=partition_id, control_oldest_dispatch_age_cycles=cycle,
                         control_scan_visits=cycle * 20)
        partitions.append(partition)
    return {"schema_version": 1, "evidence_class": "diagnostic_partial", "partial": True,
            "sequence": sequence, "reason": reason, "cycle": cycle, "kernel_cycle": cycle,
            "wall_seconds": cycle / 10, "signal": 2 if reason == "interrupt" else 0,
            "partitions": partitions}


class ProgressComparisonTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory(prefix="gids-progress-comparison-")
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.left, self.right = self.root / "left.jsonl", self.root / "right.jsonl"

    def write(self, path: Path, records: list[dict], suffix: bytes = b"") -> None:
        path.write_bytes(b"".join(json.dumps(record).encode() + b"\n" for record in records) + suffix)

    def compare(self, left=None, right=None, suffix: bytes = b""):
        records = [snapshot(0, 1, "start"), snapshot(10, 2), snapshot(20, 3), snapshot(25, 4, "interrupt")]
        self.write(self.left, records if left is None else left)
        self.write(self.right, records if right is None else right, suffix)
        return comparator.compare_files(self.left, self.right)

    def test_shared_cycles_all_fields_exact_and_always_partial(self):
        right = [snapshot(0, 1, "start"), snapshot(10, 4), snapshot(20, 5), snapshot(30, 6), snapshot(35, 7, "interrupt")]
        for record in right:
            record["wall_seconds"] *= 0.5
            record["partitions"].reverse()
        result = self.compare(right=right)
        self.assertEqual(result["status"], comparator.PARTIAL_STATUS)
        self.assertEqual(result["compared_cycles"], [10, 20])
        self.assertEqual(result["matching_cycle_count"], 2)
        self.assertTrue(result["partial"])
        for key in ("clean_drain_proven", "full_timing_equivalence_proven", "hardware_calibration_proven"):
            self.assertFalse(result[key])
        self.assertIn("control_oldest_dispatch_age_cycles", result["compared_partition_field_sets"][0])
        self.assertEqual(result["baseline"]["sha256"], comparator.file_hash(self.left)["sha256"])

    def test_every_common_cycle_is_compared_not_just_latest(self):
        right = [snapshot(10, 1), snapshot(20, 2)]
        right[0]["partitions"][0]["control_scan_visits"] += 1
        result = self.compare(left=[snapshot(10, 1), snapshot(20, 2)], right=right)
        self.assertEqual(result["status"], "MISMATCH")
        self.assertEqual(result["matching_cycles"], [20])
        self.assertIn("cycle[10].partitions.0.control_scan_visits", result["errors"][0])

    def test_missing_counter_oldest_age_and_extra_counter_mismatches(self):
        for field in ("transactions_completed", "control_oldest_dispatch_age_cycles", "control_scan_visits"):
            right = snapshot(10, 1)
            right["partitions"][0].pop(field)
            result = self.compare(left=[snapshot(10, 1)], right=[right])
            with self.subTest(field=field):
                self.assertEqual(result["status"], "MISMATCH")
        right = snapshot(10, 1)
        right["partitions"][0]["new_future_counter"] = 0
        self.assertEqual(self.compare(left=[snapshot(10, 1)], right=[right])["status"], "MISMATCH")

    def test_counter_values_types_partitions_and_kernel_cycles_mismatch(self):
        edits = [lambda record: record["partitions"][0].update(control_oldest_dispatch_age_cycles=9),
                 lambda record: record["partitions"][0].update(control_scan_visits=True),
                 lambda record: record["partitions"][0].update(control_scan_visits=1.5),
                 lambda record: record["partitions"][0].update(control_scan_visits=-1),
                 lambda record: record["partitions"][0].update(extra_histogram=[1]),
                 lambda record: record["partitions"].pop(),
                 lambda record: record.update(kernel_cycle=0),
                 lambda record: record.update(extra_modeled_counter=1)]
        for index, edit in enumerate(edits):
            right = snapshot(10, 1)
            edit(right)
            with self.subTest(index=index):
                self.assertEqual(self.compare(left=[snapshot(10, 1)], right=[right])["status"], "MISMATCH")

    def test_duplicate_periodic_and_conflicting_same_cycle_records_rejected(self):
        left = [snapshot(10, 1), snapshot(10, 2)]
        self.assertEqual(self.compare(left=left, right=left)["status"], "MISMATCH")
        zero_duplicates = [snapshot(0, 1), snapshot(0, 2)]
        self.assertEqual(self.compare(left=zero_duplicates, right=zero_duplicates)["status"], "MISMATCH")
        left = [snapshot(10, 1), snapshot(10, 2, "interrupt")]
        self.assertEqual(self.compare(left=left, right=left)["status"], comparator.PARTIAL_STATUS)
        left[1]["partitions"][0]["accesses"] += 1
        self.assertEqual(self.compare(left=left, right=left)["status"], "MISMATCH")

    def test_cycle_sequence_wall_regression_and_schema_change_rejected(self):
        for key, value in (("cycle", 9), ("sequence", 1), ("wall_seconds", 0)):
            second = snapshot(20, 2)
            second[key] = value
            if key == "cycle":
                second["kernel_cycle"] = value
            records = [snapshot(10, 1), second]
            with self.subTest(key=key):
                self.assertEqual(self.compare(left=records, right=records)["status"], "MISMATCH")
        records = [snapshot(10, 1), snapshot(20, 2)]
        records[1]["partitions"][0]["new_counter"] = 0
        self.assertEqual(self.compare(left=records, right=records)["status"], "MISMATCH")

    def test_truncated_tail_is_warning_and_only_complete_prefix_compared(self):
        for suffix in (b'{"cycle":', json.dumps(snapshot(30, 5)).encode()):
            result = self.compare(suffix=suffix)
            self.assertEqual(result["status"], comparator.PARTIAL_STATUS)
            self.assertTrue(result["warnings"])
            self.assertEqual(result["compared_cycles"], [10, 20])
            self.assertEqual(result["candidate"]["sha256"], comparator.file_hash(self.right)["sha256"])

    def test_malformed_complete_line_duplicate_json_or_unknown_schema_fail(self):
        for suffix in (b'garbage\n', b'{}\n', b'{"schema_version":1,"schema_version":1}\n', b'NaN\n'):
            self.assertEqual(self.compare(suffix=suffix)["status"], "MISMATCH")
        for key, value in (("schema_version", 2), ("partial", False), ("evidence_class", "final")):
            bad = snapshot(10, 1)
            bad[key] = value
            self.assertEqual(self.compare(left=[bad], right=[bad])["status"], "MISMATCH")

    def test_no_common_positive_periodic_progress_never_passes(self):
        for left, right in (([snapshot(0, 1)], [snapshot(0, 1)]),
                            ([snapshot(10, 1, "interrupt")], [snapshot(10, 1, "interrupt")]),
                            ([snapshot(10, 1)], [snapshot(20, 1)]), ([], [])):
            self.assertEqual(self.compare(left, right)["status"], "NO_COMMON_PROGRESS")
        self.left.unlink()
        self.assertEqual(comparator.compare_files(self.left, self.right)["status"], "MISMATCH")

    def test_missing_or_empty_partitions_rejected_for_periodic_record(self):
        bad = snapshot(10, 1)
        bad["partitions"] = []
        self.assertEqual(self.compare(left=[bad], right=[bad])["status"], "MISMATCH")


if __name__ == "__main__":
    unittest.main()
