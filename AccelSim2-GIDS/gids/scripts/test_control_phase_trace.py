#!/usr/bin/env python3
"""Strict trace contract and standalone C++11 observer tests; no GPU needed."""

import copy
import json
import os
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

import analyze_control_phase_trace as trace


ROOT = Path(__file__).resolve().parents[3]
HEADER = {
    "type": "header", "schema_version": 1, "clock": "gpu_core_cycle",
    "ordering": "observation_sequence", "sample_every": 1, "max_records": 1000,
    "request_spine": "only_explicitly_observed_links",
    "pending_scope": "selected_entities_with_recorded_nonterminal_edges",
}


def event(seq, stage, cycle, entity=1, domain="control", terminal=False, **extra):
    return dict(type="event", seq=seq, domain=domain, id=entity, stage=stage,
                cycle=cycle, observation_cycle=cycle, partition=0, related_id=0,
                address=4096, detail=0, terminal=terminal, diagnostic=False, **extra)


def simple_rows():
    events = [event(1, "created", 1), event(2, "admitted", 2),
              event(3, "first_issue", 2), event(4, "complete", 9),
              event(5, "retire", 10, terminal=True)]
    return [copy.deepcopy(HEADER), *events, dict(
        type="footer", cycle=10, observed=5, records=5, sampled_out=0,
        dropped_cap=0, invalid=0, write_errors=0, pending=0)]


class TraceParserTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)

    def write(self, rows, name="trace.jsonl"):
        path = self.root / name
        path.write_text("".join(json.dumps(row) + "\n" for row in rows))
        return path

    def test_complete_and_observed_histogram(self):
        result = trace.parse_trace(self.write(simple_rows()), require_complete=True)
        self.assertTrue(result["complete"])
        rows = result["phases"]["intervals"]
        measured = next(r for r in rows if r["begin"] == "first_issue")
        self.assertEqual(measured["histogram"]["p99"], 7)
        self.assertFalse(result["phases"]["request_spine"]["complete"])
        self.assertIn("device_complete", result["phases"]["request_spine"]["missing_stages"])

    def test_exact_comparison_keeps_same_cycle_order(self):
        left = simple_rows()
        right = copy.deepcopy(left)
        right[2], right[3] = right[3], right[2]
        right[2]["seq"], right[3]["seq"] = 2, 3
        result = trace.compare_traces(self.write(left, "a"), self.write(right, "b"))
        self.assertEqual(result["status"], "FAIL")
        self.assertEqual(result["first_mismatch_index"], 1)

    def test_retry_diagnostics_do_not_change_modeled_sequence(self):
        left = simple_rows()
        right = copy.deepcopy(left)
        diagnostic = event(3, "retry", 2)
        diagnostic["diagnostic"] = True
        right.insert(3, diagnostic)
        for i, row in enumerate(right[1:-1], 1):
            row["seq"] = i
        right[-1]["observed"] = right[-1]["records"] = 6
        result = trace.compare_traces(self.write(left, "a"), self.write(right, "b"))
        self.assertEqual(result["status"], "PASS")
        self.assertTrue(result["full_equivalence_validated"])

    def test_modeled_edge_cannot_masquerade_as_diagnostic(self):
        rows = simple_rows()
        rows[3]["diagnostic"] = True
        with self.assertRaises(trace.TraceError):
            trace.parse_trace(self.write(rows))

    def test_diagnostic_cannot_fabricate_terminal_drain(self):
        rows = simple_rows()
        rows[-2]["stage"] = "wake"
        rows[-2]["diagnostic"] = True
        with self.assertRaises(trace.TraceError):
            trace.parse_trace(self.write(rows))

    def test_sampled_equal_never_full_equivalence(self):
        rows = simple_rows()
        rows[0]["sample_every"] = 2
        for row in rows[1:-1]:
            row["id"] = 2
        result = trace.compare_traces(self.write(rows, "a"), self.write(rows, "b"))
        self.assertTrue(result["exact_modeled_edges_equal"])
        self.assertFalse(result["full_equivalence_validated"])
        self.assertEqual(result["status"], "INCOMPLETE")

    def test_cap_equal_never_full_equivalence(self):
        rows = simple_rows()
        rows[0]["max_records"] = 5
        rows[-1]["observed"] += 1
        rows[-1]["dropped_cap"] = 1
        result = trace.compare_traces(self.write(rows, "a"), self.write(rows, "b"))
        self.assertEqual(result["status"], "INCOMPLETE")

    def test_missing_footer_and_truncated_tail_are_censored(self):
        path = self.write(simple_rows()[:-1])
        with path.open("a") as stream:
            stream.write('{"type":"footer"')
        result = trace.parse_trace(path)
        self.assertFalse(result["complete"])
        self.assertTrue(result["censoring"]["truncated_last_line"])
        with self.assertRaises(trace.TraceError):
            trace.parse_trace(path, require_complete=True)

    def test_malformed_complete_line_is_rejected(self):
        path = self.write(simple_rows()[:-1])
        with path.open("a") as stream:
            stream.write("{broken}\n")
        with self.assertRaises(trace.TraceError):
            trace.parse_trace(path)

    def test_duplicate_json_keys_rejected(self):
        path = self.root / "bad"
        path.write_text('{"type":"header","type":"header"}\n')
        with self.assertRaises(trace.TraceError):
            trace.parse_trace(path)

    def test_bool_is_not_cycle(self):
        rows = simple_rows()
        rows[1]["cycle"] = True
        with self.assertRaises(trace.TraceError):
            trace.parse_trace(self.write(rows))

    def test_footer_conservation_and_pending_checked(self):
        for key in ("observed", "pending", "records"):
            with self.subTest(key=key):
                rows = simple_rows()
                rows[-1][key] += 1
                with self.assertRaises(trace.TraceError):
                    trace.parse_trace(self.write(rows, key))

    def test_events_after_footer_rejected(self):
        with self.assertRaises(trace.TraceError):
            trace.parse_trace(self.write(simple_rows() + [event(6, "created", 15)]))

    def test_nonconsecutive_sequence_rejected(self):
        rows = simple_rows()
        rows[3]["seq"] = 99
        with self.assertRaises(trace.TraceError):
            trace.parse_trace(self.write(rows))

    def test_pending_entity_blocks_full_equivalence(self):
        rows = simple_rows()
        rows[-2]["terminal"] = False
        rows[-1]["pending"] = 1
        result = trace.parse_trace(self.write(rows))
        self.assertIn("pending=1", result["incomplete_reasons"])

    def test_negative_interval_blocks_complete(self):
        rows = simple_rows()
        rows[4]["cycle"] = 0
        self.assertFalse(trace.parse_trace(self.write(rows))["complete"])

    def test_repeated_stage_is_ambiguous_not_first_last_roi(self):
        rows = simple_rows()
        rows.insert(3, event(3, "admitted", 2))
        for i, row in enumerate(rows[1:-1], 1):
            row["seq"] = i
        rows[-1]["observed"] = rows[-1]["records"] = 6
        result = trace.parse_trace(self.write(rows))
        measured = next(r for r in result["phases"]["intervals"] if r["begin"] == "admitted")
        self.assertEqual(measured["ambiguous_repeated_stage"], 1)
        self.assertFalse(measured["supported"])

    def test_historical_model_cycle_and_observation_both_compared(self):
        rows = simple_rows()
        changed = copy.deepcopy(rows)
        changed[4]["observation_cycle"] = 10
        result = trace.compare_traces(self.write(rows, "a"), self.write(changed, "b"))
        self.assertEqual(result["status"], "FAIL")

    def test_storage_ready_not_relabeled_device_complete(self):
        rows = simple_rows()
        for row in rows[1:-1]:
            row["domain"] = "io_token"
        for row, stage in zip(rows[1:-1], ("created", "submission", "storage_ready", "dma_visible", "cid_release")):
            row["stage"] = stage
        result = trace.parse_trace(self.write(rows))
        measured = next(r for r in result["phases"]["intervals"] if r["end"] == "storage_ready")
        self.assertIn("not pure device completion", measured["boundary_note"])
        self.assertIn("device_complete", result["phases"]["request_spine"]["missing_stages"])

    def test_many_parent_links_not_collapsed(self):
        rows = simple_rows()
        rows[2]["stage"], rows[2]["related_id"] = "link_parent", 101
        rows[3]["stage"], rows[3]["related_id"] = "link_parent", 102
        result = trace.parse_trace(self.write(rows))
        self.assertEqual([r["related_id"] for r in result["events"] if r["stage"] == "link_parent"], [101, 102])

    def test_resource_release_without_cid_closes_token_not_cid_interval(self):
        rows = simple_rows()
        for row in rows[1:-1]:
            row["domain"] = "io_token"
        for row, stage in zip(rows[1:-1], (
                "created", "submission", "sqhd", "cq_resource_release",
                "resources_released_without_cid")):
            row["stage"] = stage
        result = trace.parse_trace(self.write(rows), require_complete=True)
        cid = next(r for r in result["phases"]["intervals"] if r["end"] == "cid_release")
        self.assertFalse(cid["supported"])
        self.assertEqual(cid["missing_end"], 1)

    def test_poll_owner_link_is_not_complete_coalesced_membership(self):
        rows = simple_rows()
        for row in rows[1:-1]:
            row["domain"] = "io_token"
        rows[2]["stage"], rows[2]["related_id"] = "link_poll_owner", 17
        result = trace.parse_trace(self.write(rows))
        links = result["phases"]["ownership_links"]
        self.assertEqual(links["recorded_edges"], 1)
        self.assertFalse(links["all_coalesced_parent_membership_supported"])

    def test_status_counter_regression_rejected(self):
        rows = simple_rows()
        snapshot = copy.deepcopy(rows[-1])
        snapshot["type"] = "snapshot"
        snapshot["invalid"] = 1
        snapshot["observed"] += 1
        rows.insert(-1, snapshot)
        with self.assertRaises(trace.TraceError):
            trace.parse_trace(self.write(rows))


@unittest.skipUnless(shutil.which("g++"), "g++ required for C++11 observer contract")
class TraceHeaderTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.root = Path(cls.tmp.name)
        cls.binary = cls.root / "trace-helper"
        subprocess.run([
            "g++", "-std=c++11", "-Wall", "-Wextra", "-Werror",
            "-I", str(ROOT / "AccelSim2-GIDS/gpu-simulator/gpgpu-sim/src/gpgpu-sim"),
            str(ROOT / "AccelSim2-GIDS/gids/tests/gids_control_phase_trace_test.cc"),
            "-o", str(cls.binary),
        ], check=True, capture_output=True, text=True)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def invoke(self, name, *args, **env_updates):
        path = self.root / name
        env = {k: v for k, v in os.environ.items() if not k.startswith("GIDS_CONTROL_TRACE_")}
        env["GIDS_CONTROL_TRACE_FILE"] = str(path)
        env.update(env_updates)
        process = subprocess.run([str(self.binary), *args], env=env, capture_output=True, text=True)
        return path, process

    def test_complete_cpp_trace_and_exact_histogram(self):
        path, process = self.invoke("full")
        self.assertEqual(process.returncode, 0, process.stderr)
        parsed = trace.parse_trace(path, require_complete=True)
        self.assertEqual(parsed["footer"]["records"], 36)
        self.assertEqual(parsed["footer"]["pending"], 0)
        self.assertEqual(len(parsed["snapshots"]), 4)

    def test_disabled_never_creates_file(self):
        env = {k: v for k, v in os.environ.items() if not k.startswith("GIDS_CONTROL_TRACE_")}
        process = subprocess.run([str(self.binary)], env=env, capture_output=True)
        self.assertEqual(process.returncode, 3)

    def test_output_is_exclusive(self):
        path, process = self.invoke("exclusive")
        before = path.read_bytes()
        self.assertEqual(process.returncode, 0)
        _, second = self.invoke("exclusive")
        self.assertEqual(second.returncode, 3)
        self.assertEqual(path.read_bytes(), before)

    def test_cap_dropped_and_remaining_pending_are_explicit(self):
        path, process = self.invoke("cap", GIDS_CONTROL_TRACE_MAX_RECORDS="5")
        self.assertEqual(process.returncode, 0)
        parsed = trace.parse_trace(path)
        self.assertEqual(parsed["footer"]["dropped_cap"], 31)
        self.assertEqual(parsed["footer"]["pending"], 0)
        self.assertFalse(parsed["complete"])

    def test_entity_sampling_preserves_selected_lifecycles(self):
        path, process = self.invoke("sample", GIDS_CONTROL_TRACE_SAMPLE_EVERY="2")
        self.assertEqual(process.returncode, 0)
        parsed = trace.parse_trace(path)
        self.assertEqual({e["id"] for e in parsed["events"]}, {2, 4})
        self.assertEqual(parsed["footer"]["sampled_out"], 18)
        self.assertEqual(parsed["footer"]["pending"], 0)
        self.assertFalse(parsed["complete"])

    def test_invalid_env_is_not_silently_defaulted(self):
        for i, value in enumerate(("-1", "0", "1x", "", "18446744073709551616")):
            with self.subTest(value=value):
                path, process = self.invoke(f"bad_env_{i}", GIDS_CONTROL_TRACE_SAMPLE_EVERY=value)
                self.assertEqual(process.returncode, 3)
                self.assertFalse(path.exists())

    def test_invalid_label_is_counted_not_json_injected(self):
        path, process = self.invoke("invalid_label", "invalid")
        self.assertEqual(process.returncode, 0)
        parsed = trace.parse_trace(path)
        self.assertEqual(parsed["footer"]["invalid"], 1)
        self.assertFalse(parsed["complete"])

    def test_pending_is_reported(self):
        path, process = self.invoke("pending", "pending")
        self.assertEqual(process.returncode, 0)
        parsed = trace.parse_trace(path)
        self.assertEqual(parsed["footer"]["pending"], 4)
        self.assertFalse(parsed["complete"])


if __name__ == "__main__":
    unittest.main()
