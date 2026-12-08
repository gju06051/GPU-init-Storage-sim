#!/usr/bin/env python3
"""Negative regressions for the bounded integrated stress result gate."""

import csv
import io
from pathlib import Path
import unittest
from unittest.mock import patch

import run_stage1_integrated_adversarial as runner


class IntegratedAdversarialGateTests(unittest.TestCase):
    def setUp(self):
        self.case = runner.CASES[2]
        self.row = {key: "0" for key in runner.ZERO_FIELDS}
        self.row.update({
            "status": "OK", "sim_cycles": "100000", "stdout": "/unused/stdout.log",
            "command": "gids_scada_random_read_proxy", "gids_ssd_array_scheduler": "per_device",
            "gids_poll_async_stage_scheduled": "0,32,64,64,32,32,32",
            "gids_poll_async_stage_completed": "0,32,64,64,32,32,32",
            "gids_ssd_array_max_inflight": "4", "gids_ssd_array_controller_full": "0",
            "gids_total_direct_io_completions": "32", "gids_total_sq_out_of_order_completions": "5",
            "gids_max_control_memory_pending": "2", "gids_total_control_memory_full": "7",
        })
        for key in ("gids_total_storage_read_requests", "gids_total_storage_read_completions",
                    "gids_total_transactions_created", "gids_total_transactions_completed",
                    "gids_ssd_array_accepted", "gids_ssd_array_completed"):
            self.row[key] = "32"
        for resource in ("sq", "cq", "cid"):
            self.row[f"gids_max_{resource}_occupancy"] = "4"
        self.stdout = "GIDS SSD device 0: accepted=32 completed=32 reads=32 writes=0 read_bytes=16384 write_bytes=0 inflight=0 tails=15\n"

    def validate(self, row=None, stdout=None, case=None):
        data = io.StringIO()
        row = self.row if row is None else row
        writer = csv.DictWriter(data, fieldnames=list(row))
        writer.writeheader()
        writer.writerow(row)
        with patch.object(Path, "open", return_value=io.StringIO(data.getvalue())), \
             patch.object(Path, "read_text", return_value=self.stdout if stdout is None else stdout):
            return runner.validate(self.case if case is None else case, Path("/unused/summary.csv"))

    def test_valid_direct(self):
        self.assertEqual(self.validate()["exact_requests"], 32)

    def test_partial_work_and_bad_status_fail(self):
        for key, value in (("status", "MAX_CYCLE"), ("gids_total_transactions_completed", "1"),
                           ("gids_total_storage_read_completions", "31"),
                           ("gids_ssd_array_completed", "31")):
            with self.subTest(key=key), self.assertRaises(AssertionError):
                self.validate(dict(self.row, **{key: value}))

    def test_missing_or_nonzero_drain_counters_fail(self):
        for key in runner.ZERO_FIELDS:
            for value in ("", "1"):
                with self.subTest(key=key, value=value), self.assertRaises(AssertionError):
                    self.validate(dict(self.row, **{key: value}))

    def test_missing_or_unfinished_poll_stages_fail(self):
        for value in ("", "0,32", "0,32,64,64,32,32,31"):
            with self.subTest(value=value), self.assertRaises(AssertionError):
                self.validate(dict(self.row, gids_poll_async_stage_completed=value))

    def test_device_byte_conservation_and_tail_pressure_fail(self):
        for text in (self.stdout.replace("read_bytes=16384", "read_bytes=2048"),
                     self.stdout.replace("tails=15", "tails=0"), self.stdout + self.stdout):
            with self.subTest(stdout=text), self.assertRaises(AssertionError):
                self.validate(stdout=text)

    def test_capacity_and_reordering_pressure_fail(self):
        for key, value in (("gids_max_sq_occupancy", "5"), ("gids_ssd_array_max_inflight", "5"),
                           ("gids_total_sq_out_of_order_completions", "0")):
            with self.subTest(key=key), self.assertRaises(AssertionError):
                self.validate(dict(self.row, **{key: value}))

    def test_valid_cold_and_chunk_mismatch_fail(self):
        row = dict(self.row)
        for key in ("gids_total_accesses", "gids_total_misses", "gids_total_cache_slot_replay_requests",
                    "gids_total_cache_slot_replay_completions"):
            row[key] = "32"
        row["gids_total_dram_cache_fill_native_write_requests"] = "256"
        self.assertEqual(self.validate(row, case=runner.CASES[3])["exact_requests"], 32)
        row["gids_total_dram_cache_fill_native_write_requests"] = "32"
        with self.assertRaises(AssertionError):
            self.validate(row, case=runner.CASES[3])


if __name__ == "__main__":
    unittest.main()
