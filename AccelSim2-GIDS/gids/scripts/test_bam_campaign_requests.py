import csv
from dataclasses import replace
import gzip
from pathlib import Path
import tempfile
import unittest

from analyze_bam_campaign_requests import (
    Access,
    attributed,
    check_logical_counters,
    decode_page,
    finish_metadata,
    run,
    track_ownership,
)


ARCHIVED = (
    Path(__file__).resolve().parents[3]
    / "docs"
    / "data"
    / "bam_request_latency_20261123"
)


class CampaignRequestTests(unittest.TestCase):
    def test_counter_free_build_reports_unavailable_range_counts(self):
        with tempfile.TemporaryDirectory() as temp:
            trace = Path(temp)
            (trace / "stdout.log").write_text("BaM range statistics disabled\n")
            counts = check_logical_counters(trace, [], "bfs", {})
            self.assertEqual(counts["reported_counter_scope"], "disabled")
            self.assertIsNone(counts["reported_lane_misses"])
            self.assertIsNone(counts["reported_lane_hits"])

    def test_real_trace_matches_accepted_probe_for_every_request(self):
        with tempfile.TemporaryDirectory() as temp:
            dest = Path(temp)
            report = run(ARCHIVED, "probe", 4096, 1, dest, True)
            with gzip.open(dest / "requests.csv.gz", "rt") as f, (
                ARCHIVED / "requests.csv"
            ).open() as g:
                got = {r["request_id"]: r for r in csv.DictReader(f)}
                expected = {r["request_id"]: r for r in csv.DictReader(g)}
            self.assertEqual(got.keys(), expected.keys())
            for key, request in got.items():
                for col in (
                    "total_cycles",
                    "dram_cache_cycles",
                    "gpu_io_stack_cycles",
                    "storage_wait_cycles",
                    "path",
                    "fill_owner_id",
                ):
                    self.assertEqual(request[col], expected[key][col])
            self.assertEqual(report["coverage"]["joined_demand_commands"], 4)

    def test_pinned_store_is_separate_and_has_no_storage_wait(self):
        a = Access((1, 0, 3), 7, 5, 0xFF, "request_store")
        r = decode_page(a, 0xFF, 0x1000, "store_issue", 12, 12)
        row = next(attributed([r]))
        self.assertEqual(
            (row["endpoint"], row["path"], row["subtype"]),
            ("store_issue", "immediate_hit", "pinned_reuse"),
        )
        self.assertEqual((row["dram_cache_cycles"], row["storage_wait_cycles"]), (7, 0))

    def test_metadata_only_reports_leaders_without_payload_address(self):
        a = Access((1, 0, 7), 2, 20, 0b111, "request")
        a.events = [("lookup", 22, 0b101, {0: 0x80, 2: 0xD0}), ("hit", 23, 0b101, None)]
        out = []
        finish_metadata(a, 0b111, 28, out)
        self.assertEqual(
            [(r.mask, r.state, r.slot, r.end) for r in out],
            [(1, 0x80, None, 28), (4, 0xD0, None, 28)],
        )

    def test_union_of_dirty_and_read_windows_clipped_for_waiter(self):
        a = Access((3, 1, 5), 7, 0, 1, "request")
        a.events = [
            ("lookup", 1, 1, {0: 0x80}),
            ("fill_owner", 3, 1, None),
            ("evict_begin", 5, 1, None),
            ("evict_begin", 7, 1, None),
            ("evict_done", 18, 1, None),
            ("evict_begin", 20, 1, None),
            ("evict_done", 27, 1, None),
            ("io_begin", 30, 1, None),
            ("io_done", 80, 1, None),
            ("publish", 88, 1, {0: 0x80}),
        ]
        owner = decode_page(a, 1, 0x1000, "data_ready", 90, 100)
        owner.commands = [
            {"doorbell_cycle": 10, "post_cycle": 15},
            {"doorbell_cycle": 23, "post_cycle": 25},
            {"doorbell_cycle": 40, "post_cycle": 65},
        ]
        b = Access((3, 1, 6), 1, 21, 1, "request")
        b.events = [
            ("lookup", 22, 1, {0: 0x80}),
            ("fill_wait", 24, 1, None),
            ("hit", 90, 1, None),
        ]
        # The state read and its BUSY branch both execute while a owns BUSY.
        live = {}
        for access, name, cycle in (
            (a, "lookup", 1),
            (a, "fill_owner", 3),
            (b, "lookup", 22),
            (b, "fill_wait", 24),
        ):
            track_ownership(access, name, cycle, 1, {0: 0x80}, live)
        waiter = decode_page(b, 1, 0x1000, "data_ready", 91, 101)
        result = list(attributed([owner, waiter]))
        self.assertEqual([r["storage_wait_cycles"] for r in result], [32, 26])
        self.assertEqual([r["gpu_io_stack_cycles"] for r in result], [38, 27])
        self.assertEqual([r["dram_cache_cycles"] for r in result], [30, 27])
        self.assertEqual(result[1]["fill_owner_id"], result[0]["request_id"])

        # Reuse of the logical page or physical slot can hide which generation
        # satisfied the wait. Fetches from different generations are not added.
        intervening = replace(owner, seq=9, slot=0x3000, publish=60)
        ambiguous = list(attributed([owner, intervening, waiter]))[-1]
        self.assertEqual(ambiguous["path"], "unresolved_busy")
        self.assertIsNone(ambiguous["storage_wait_cycles"])

        no_proof = replace(waiter, confirmed_retries={})
        self.assertEqual(
            list(attributed([owner, no_proof]))[-1]["unresolved_reason"],
            "no_busy_observation_during_proven_ownership",
        )
        # A post-grant retry cannot prove time already spent inside the IO call.
        late_proof = replace(waiter, confirmed_retries={(a.warp, a.seq): 26})
        self.assertEqual(
            list(attributed([owner, late_proof]))[-1]["unresolved_reason"],
            "io_precedes_first_proven_busy",
        )


if __name__ == "__main__":
    unittest.main()
