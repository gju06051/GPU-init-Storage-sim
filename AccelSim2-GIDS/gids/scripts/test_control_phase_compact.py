#!/usr/bin/env python3
"""Compact schema conservation, projection, and bounded-reader contract tests."""
import copy
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest
from unittest import mock

import analyze_control_phase_trace as trace


ROOT = Path(__file__).resolve().parents[3]


def header():
    return dict(
        type="header", schema_version=2, mode="compact", clock="gpu_core_cycle",
        ordering="entity_terminal_observation_order", full_event_equivalence=False,
        sample_every=1, max_records=1000, max_bytes=1024 * 1024,
        max_active_entities=65536, control_stage_names=list(trace.COMPACT_CONTROL_STAGES),
        control_kind_count=31, entity_stage_names=list(trace.COMPACT_ENTITY_STAGES))


def summary(seq=1, entity=1, start=2, end=9):
    n = len(trace.COMPACT_ENTITY_STAGES)
    row = dict(type="entity_summary", seq=seq, domain="request", id=entity, partition=0,
               address=4096, terminal_stage="complete", observed_edges=2,
               stage_counts=[0] * n, stage_cycles=[None] * n,
               stage_observation_cycles=[None] * n, stage_details=[None] * n, links=[])
    for stage, cycle in (("admission", start), ("complete", end)):
        i = trace.COMPACT_ENTITY_STAGES.index(stage)
        row["stage_counts"][i] = 1
        row["stage_cycles"][i] = row["stage_observation_cycles"][i] = cycle
        row["stage_details"][i] = 0
    return row


def rows(summaries=None):
    entities = [summary()] if summaries is None else summaries
    control = [0] * len(trace.COMPACT_CONTROL_STAGES)
    for stage in ("created", "admitted", "first_issue", "complete", "retire"):
        control[trace.COMPACT_CONTROL_STAGES.index(stage)] = 1
    matrix = [[value] + [0] * 30 for value in control]
    n = len(entities)
    footer = dict(
        type="footer", cycle=9, observed=5 + 2 * n, records=n,
        output_bytes_before_status=0, invalid=0, write_errors=0,
        domain_observed=[5, 2 * n, 0], domain_started=[1, n, 0],
        domain_terminal=[1, n, 0], control_stage_counts=control,
        control_stage_kind_counts=matrix, pending=[0, 0, 0], active_peak=n,
        dropped_active_observations=0, dropped_links=0, dropped_record_cap=0,
        dropped_byte_cap=0, snapshots_suppressed=0, lifecycle_errors=0)
    return [header(), *entities, footer]


class CompactParserTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix="gids-compact-parser-")
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)

    def write(self, records, name="trace"):
        path = self.root / name
        prefix = b""
        for source in records:
            row = copy.deepcopy(source)
            if row.get("type") in ("snapshot", "footer"):
                row["output_bytes_before_status"] = len(prefix)
            prefix += (json.dumps(row) + "\n").encode()
        path.write_bytes(prefix)
        return path

    def test_exact_histogram_all_summaries_not_reservoir(self):
        samples = [summary(i, i, 2, 2 + i) for i in range(1, 101)]
        result = trace.parse_trace(self.write(rows(samples)), require_complete=True)
        self.assertNotIn("events", result)
        self.assertEqual(result["summary_populations"], {"request": 100, "io_token": 0})
        histogram = result["phases"]["intervals"][0]["histogram"]
        self.assertEqual((histogram["count"], histogram["p50"], histogram["p95"], histogram["p99"]),
                         (100, 50, 95, 99))
        self.assertFalse(result["coverage"]["full_event_equivalence"])
        self.assertFalse(result["phases"]["request_spine"]["complete"])

    def test_identical_compact_only_claims_summary_equivalence(self):
        result = trace.compare_traces(self.write(rows(), "a"), self.write(rows(), "b"))
        self.assertEqual(result["status"], "PASS")
        self.assertTrue(result["complete_compact_summary_equivalence"])
        self.assertTrue(result["compact_summary_equivalence"])
        self.assertFalse(result["full_equivalence_validated"])
        self.assertFalse(result["full_event_equivalence"])
        self.assertFalse(result["exact_modeled_edges_equal"])

    def test_actual_summary_timing_and_observation_are_compared(self):
        for key in ("stage_cycles", "stage_observation_cycles", "stage_details"):
            with self.subTest(key=key):
                changed = rows()
                changed[1][key][1] += 1
                result = trace.compare_traces(self.write(rows(), "a"), self.write(changed, "b"))
                self.assertEqual(result["status"], "FAIL")

    def test_terminal_observation_order_is_compared(self):
        left = rows([summary(1, 10), summary(2, 11)])
        right = rows([summary(1, 11), summary(2, 10)])
        self.assertEqual(trace.compare_traces(self.write(left, "a"), self.write(right, "b"))["status"], "FAIL")

    def test_host_status_cadence_does_not_change_equality(self):
        right = rows()
        right[-1]["cycle"] = 999
        right[-1]["active_peak"] = 42
        right[-1]["snapshots_suppressed"] = 7
        snapshot = copy.deepcopy(right[-1])
        snapshot["type"] = "snapshot"
        right.insert(-1, snapshot)
        result = trace.compare_traces(self.write(rows(), "a"), self.write(right, "b"))
        self.assertEqual(result["status"], "PASS")

    def test_control_kind_count_difference_is_not_hidden(self):
        right = rows()
        for vector in right[-1]["control_stage_kind_counts"]:
            vector[1], vector[0] = vector[0], vector[1]
        result = trace.compare_traces(self.write(rows(), "a"), self.write(right, "b"))
        self.assertEqual(result["status"], "FAIL")
        self.assertFalse(result["control_and_population_counters_equal"])

    def test_duplicate_completed_entity_rejected(self):
        with self.assertRaisesRegex(trace.TraceError, "duplicate completed"):
            trace.parse_trace(self.write(rows([summary(1, 1), summary(2, 1)])))

    def test_duplicate_json_keys_rejected(self):
        path = self.write(rows())
        path.write_bytes(path.read_bytes().replace(b'"seq": 1', b'"seq": 1, "seq": 1', 1))
        with self.assertRaisesRegex(trace.TraceError, "duplicate JSON key"):
            trace.parse_trace(path)

    def test_bool_counts_and_nonconsecutive_seq_rejected(self):
        for mutate in (
            lambda r: r[1].update(seq=True),
            lambda r: r[1].update(seq=2),
            lambda r: r[1]["stage_counts"].__setitem__(0, True),
            lambda r: r[0].update(full_event_equivalence=0)):
            with self.subTest(mutate=mutate):
                changed = rows()
                mutate(changed)
                with self.assertRaises(trace.TraceError):
                    trace.parse_trace(self.write(changed))

    def test_missing_summary_cannot_pass_balanced_footer(self):
        changed = rows()
        del changed[1]
        changed[-1]["records"] = 0
        with self.assertRaisesRegex(trace.TraceError, "omits summaries"):
            trace.parse_trace(self.write(changed))

    def test_unaccounted_edges_rejected(self):
        changed = rows()
        changed[-1]["observed"] += 1
        changed[-1]["domain_observed"][1] += 1
        with self.assertRaisesRegex(trace.TraceError, "omit summary edges"):
            trace.parse_trace(self.write(changed))

    def test_control_atomic_conservation_rejected(self):
        changed = rows()
        i = trace.COMPACT_CONTROL_STAGES.index("atomic_acquire")
        changed[-1]["control_stage_counts"][i] += 1
        changed[-1]["control_stage_kind_counts"][i][0] += 1
        changed[-1]["domain_observed"][0] += 1
        changed[-1]["observed"] += 1
        with self.assertRaisesRegex(trace.TraceError, "atomic RMW"):
            trace.parse_trace(self.write(changed))

    def test_censor_flags_never_equivalence(self):
        for flag in trace.COMPACT_CENSOR_KEYS:
            with self.subTest(flag=flag):
                changed = rows()
                changed[-1][flag] = 1
                if flag == "invalid":
                    changed[-1]["observed"] += 1
                result = trace.compare_traces(self.write(changed, "a"), self.write(changed, "b"))
                self.assertEqual(result["status"], "INCOMPLETE")
                self.assertFalse(result["complete_compact_summary_equivalence"])
                with self.assertRaises(trace.TraceError):
                    trace.parse_trace(self.root / "a", require_complete=True)

    def test_pending_population_is_incomplete(self):
        changed = rows()
        changed[-1]["pending"][1] = 1
        changed[-1]["domain_started"][1] += 1
        changed[-1]["domain_observed"][1] += 1
        changed[-1]["observed"] += 1
        self.assertFalse(trace.parse_trace(self.write(changed))["complete"])

    def test_missing_footer_and_truncated_suffix_are_incomplete(self):
        path = self.write(rows()[:-1])
        with path.open("ab") as stream:
            stream.write(b'{"type":"footer"')
        result = trace.parse_trace(path)
        self.assertFalse(result["complete"])
        self.assertTrue(result["censoring"]["truncated_last_line"])

    def test_malformed_full_line_rejected(self):
        path = self.write(rows()[:-1])
        with path.open("ab") as stream:
            stream.write(b"{bad}\n")
        with self.assertRaises(trace.TraceError):
            trace.parse_trace(path)

    def test_footer_bytes_are_verified(self):
        path = self.write(rows())
        text = path.read_text()
        footer = json.loads(text.splitlines()[-1])
        footer["output_bytes_before_status"] += 1
        path.write_text("\n".join(text.splitlines()[:-1]) + "\n" + json.dumps(footer) + "\n")
        with self.assertRaisesRegex(trace.TraceError, "prefix record/byte"):
            trace.parse_trace(path)

    def test_line_budget_rejects_unbounded_input(self):
        path = self.write(rows())
        with mock.patch.object(trace, "MAX_COMPACT_LINE_BYTES", 1024):
            with self.assertRaisesRegex(trace.TraceError, "bounded"):
                trace.parse_trace(path)

    def test_second_pass_detects_changed_file(self):
        path = self.write(rows())
        parsed = trace.parse_trace(path)
        path.write_bytes(path.read_bytes() + b" ")
        with self.assertRaisesRegex(trace.TraceError, "changed"):
            list(trace._stream_compact_summaries(parsed))

    def test_uint64_interval_exact_ordering_above_signed_sqlite_limit(self):
        value = 1 << 63
        result = trace.parse_trace(self.write(rows([summary(1, 1, 0, value)])), require_complete=True)
        self.assertEqual(result["phases"]["intervals"][0]["histogram"]["p99"], value)

    def test_active_limits_and_reported_peak_are_bounded(self):
        for key, value in (("max_active_entities", 1048577), ("active_peak", 65537)):
            with self.subTest(key=key):
                changed = rows()
                changed[0 if key == "max_active_entities" else -1][key] = value
                with self.assertRaisesRegex(trace.TraceError, "active"):
                    trace.parse_trace(self.write(changed))

    def test_status_only_suffix_cannot_exceed_total_byte_budget(self):
        changed = rows()
        changed[0]["max_bytes"] = 65536
        snapshot = copy.deepcopy(changed[-1])
        snapshot["type"] = "snapshot"
        changed[-1:-1] = [copy.deepcopy(snapshot) for _ in range(100)]
        with self.assertRaisesRegex(trace.TraceError, "byte cap"):
            trace.parse_trace(self.write(changed))

    def test_second_pass_also_enforces_bounded_read(self):
        path = self.write(rows())
        parsed = trace.parse_trace(path)
        with path.open("ab") as stream:
            stream.write(b"x" * 8192)
        with mock.patch.object(trace, "MAX_COMPACT_LINE_BYTES", 4096):
            with self.assertRaisesRegex(trace.TraceError, "bounded"):
                list(trace._stream_compact_summaries(parsed))


@unittest.skipUnless(shutil.which("g++"), "g++ required")
class CompactRuntimeHeaderTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory(prefix="gids-compact-cpp-")
        cls.root = Path(cls.tmp.name)
        cls.binary = cls.root / "driver"
        subprocess.run([
            "g++", "-std=c++11", "-Wall", "-Wextra", "-Werror",
            "-I", str(ROOT / "AccelSim2-GIDS/gpu-simulator/gpgpu-sim/src/gpgpu-sim"),
            str(ROOT / "AccelSim2-GIDS/gids/tests/gids_control_phase_trace_test.cc"),
            "-o", str(cls.binary)], check=True, capture_output=True, text=True)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def invoke(self, name, mode="entities", compact=True, **updates):
        path = self.root / name
        env = {k: v for k, v in os.environ.items() if not k.startswith("GIDS_CONTROL_TRACE_")}
        env.update(GIDS_CONTROL_TRACE_FILE=str(path), GIDS_CONTROL_TRACE_MODE="compact" if compact else "full")
        env.update(updates)
        process = subprocess.run([str(self.binary), mode], env=env, capture_output=True, text=True)
        self.assertEqual(process.returncode, 0, process.stderr)
        return path

    def test_runtime_all_entities_and_full_projection(self):
        compact = self.invoke("entities")
        parsed = trace.parse_trace(compact, require_complete=True)
        self.assertEqual(parsed["summary_populations"], {"request": 4, "io_token": 4})
        self.assertEqual(parsed["footer"]["observed"], 100)
        full = self.invoke("entities_full", compact=False)
        result = trace.compare_full_to_compact(full, compact)
        self.assertEqual(result["status"], "PASS", result)
        self.assertTrue(result["compact_projection_equivalence_validated"])
        self.assertFalse(result["full_equivalence_validated"])

    def test_runtime_repeated_stage_null_not_first_or_last_latency(self):
        path = self.invoke("repeat", "duplicate_stage")
        parsed = trace.parse_trace(path, require_complete=True)
        interval = next(row for row in parsed["phases"]["intervals"] if row["end"] == "position_lock")
        self.assertEqual(interval["ambiguous_repeated_stage"], 4)
        self.assertFalse(interval["supported"])
        full = self.invoke("repeat_full", "duplicate_stage", compact=False)
        self.assertEqual(trace.compare_full_to_compact(full, path)["status"], "PASS")

    def test_runtime_capped_populations_are_incomplete(self):
        cases = (
            ("record_cap", "entities", {"GIDS_CONTROL_TRACE_MAX_RECORDS": "1"}, "dropped_record_cap"),
            ("byte_cap", "many_entities", {"GIDS_CONTROL_TRACE_MAX_BYTES": "65536"}, "dropped_byte_cap"),
            ("active_cap", "entities", {"GIDS_CONTROL_TRACE_MAX_ACTIVE_ENTITIES": "1"}, "dropped_active_observations"),
            ("links_cap", "links_overflow", {}, "dropped_links"),
            ("invalid_stage", "invalid_stage", {}, "invalid"),
            ("invalid_kind", "invalid_kind", {}, "invalid"),
        )
        for name, mode, updates, flag in cases:
            with self.subTest(name=name):
                path = self.invoke(name, mode, **updates)
                parsed = trace.parse_trace(path)
                self.assertFalse(parsed["complete"])
                self.assertGreater(parsed["footer"][flag], 0)
                self.assertLessEqual(path.stat().st_size, parsed["header"]["max_bytes"])

    def test_runtime_interruption_flushes_completed_summaries_and_pending(self):
        path = self.invoke("interrupted", "interrupted")
        parsed = trace.parse_trace(path)
        self.assertEqual(parsed["summary_records"], 8)
        self.assertIsNone(parsed["footer"])
        self.assertEqual(parsed["censoring"]["last_status"]["pending"], [0, 1, 0])
        self.assertFalse(parsed["complete"])

    def test_control_stress_is_fixed_aggregate_not_full_control_evidence(self):
        path = self.invoke("stress", "control_stress")
        parsed = trace.parse_trace(path)
        self.assertEqual(parsed["footer"]["domain_observed"][0], 600036)
        self.assertEqual(parsed["summary_records"], 0)
        self.assertFalse(parsed["complete"])
        self.assertLess(path.stat().st_size, 16000)

    def test_full_projection_rejects_changed_compact_control_aggregate(self):
        full = self.invoke("projection_full", compact=False)
        compact = self.invoke("projection_compact")
        records = [json.loads(line) for line in compact.read_text().splitlines()]
        for status in records:
            if status["type"] not in ("snapshot", "footer"):
                continue
            for vector in status["control_stage_kind_counts"]:
                vector[0], vector[1] = vector[1], vector[0]
        # Prefix is unchanged: same-width footer counters only.
        compact.write_text("\n".join(json.dumps(row, separators=(",", ":")) for row in records) + "\n")
        result = trace.compare_full_to_compact(full, compact)
        self.assertEqual(result["status"], "FAIL")
        self.assertFalse(result["control_and_population_counters_equal"])


if __name__ == "__main__":
    unittest.main()
