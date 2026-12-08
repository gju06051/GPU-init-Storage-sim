"""No simulator subprocesses: strict planning, exclusions, drift and failure gates."""
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import run_stage1_atomic_campaign as campaign


class PlanningTests(unittest.TestCase):
    def test_pilot_and_ladder_shapes(self):
        for suite, count in (("pilot", 14), ("ladder", 26)):
            values = campaign.conditions(suite, Path("/tmp/atomic-unit-plan"))
            self.assertEqual(len(values), count)
            self.assertEqual(len({row["condition_id"] for row in values}), count)

    def test_ladder_fixed_geometry(self):
        values = campaign.conditions("ladder", Path("/tmp/atomic-unit-plan"))
        self.assertEqual({row["item"]["requests"] for row in values}, {256, 1024, 4096})
        for row in values:
            self.assertEqual(row["item"]["workload_window"]["cache_capacity_bytes"], 16777216)
            self.assertEqual(row["item"]["plan_row"]["total_queue_pairs"], 128)
            self.assertEqual(row["item"]["plan_row"]["queue_depth_per_qp"], 1024)

    def test_command_pair_only_allowed_changes(self):
        for row in campaign.conditions("pilot", Path("/tmp/atomic-unit-plan")):
            left = campaign.command_for(row, "baseline", True, Path("/tmp/left"))
            right = campaign.command_for(row, "optimized", True, Path("/tmp/right"))
            import shlex
            self.assertEqual(campaign.normalize_command(shlex.join(left)),
                             campaign.normalize_command(shlex.join(right)))
            self.assertIn("GIDS_METADATA_ATOMIC_SERIALIZATION=1", left)
            self.assertEqual(left[left.index("--timeout")+1], "0")
            self.assertEqual(left[left.index("--jobs")+1], "1")

    def test_no_trace_in_cost_and_pristine_rows(self):
        row = campaign.conditions("pilot", Path("/tmp/atomic-unit-plan"))[0]
        for variant, traced in (("baseline", False), ("optimized", False), ("pristine", True)):
            command = campaign.command_for(row, variant, traced, Path("/tmp/row"))
            self.assertFalse(any("GIDS_CONTROL_TRACE_FILE=" in token for token in command))
            self.assertEqual(command[command.index("--gids-progress") + 1],
                             "off" if variant == "pristine" else "on")

    def test_native_4k_input_corrected(self):
        row = next(value for value in campaign.conditions("pilot", Path("/tmp/atomic-unit-plan"))
                   if value["kind"] == "native")
        command = campaign.command_for(row, "baseline", True, Path("/tmp/row"))
        self.assertEqual(command[command.index("--gids-target-unit-bytes")+1], "4096")
        self.assertEqual(command[command.index("--gids-target-miops")+1], "1.5")

    def test_api_benchmark_matches_generated_manifest(self):
        for row in campaign.conditions("pilot", Path("/tmp/atomic-unit-plan")):
            if row["kind"] != "api":
                continue
            command = campaign.command_for(row, "baseline", True, Path("/tmp/row"))
            case = campaign.bam.Case(**row["case"])
            self.assertEqual(command[command.index("--benchmarks") + 1], case.key)

    def test_physical_cpu_dedup(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            for cpu, core in ((0, 0), (32, 0), (1, 1), (33, 1)):
                target = root / f"cpu{cpu}/topology"
                target.mkdir(parents=True)
                (target / "physical_package_id").write_text("0")
                (target / "core_id").write_text(str(core))
            self.assertEqual(campaign.physical_cpus([0, 1, 32, 33], root), [0, 1])

    def test_worker_bounds_and_unique_cpu_gate(self):
        with patch.object(campaign, "physical_cpus", return_value=[0, 1]):
            for jobs in (0, 33, True):
                with self.assertRaises(ValueError):
                    campaign.selected_cpus(jobs)
            with self.assertRaises(ValueError):
                campaign.selected_cpus(2, [0, 0])
            self.assertEqual(campaign.selected_cpus(2), [0, 1])

    def test_systemd_incidental_environment_ignored(self):
        with patch.dict(os.environ, {"PATH": "/bin", "INVOCATION_ID": "one"}, clear=True):
            first = campaign.clean_environment(Path("/runtime/libcudart.so"))
        with patch.dict(os.environ, {"PATH": "/bin", "INVOCATION_ID": "two", "JOURNAL_STREAM": "123"}, clear=True):
            second = campaign.clean_environment(Path("/runtime/libcudart.so"))
        self.assertEqual(first, second)

    def test_inherited_model_environment_removed(self):
        with patch.dict(os.environ, {"GIDS_METADATA_ATOMIC_SERIALIZATION": "0",
                                     "LD_PRELOAD": "/bad.so", "PYTHONPATH": "/bad"}, clear=True):
            value = campaign.clean_environment(Path("/runtime/libcudart.so"))
        self.assertNotIn("LD_PRELOAD", value)
        self.assertNotIn("PYTHONPATH", value)
        self.assertNotIn("GIDS_METADATA_ATOMIC_SERIALIZATION", value)
        self.assertEqual(value["GIDS_GPGPU_BUILD"], "/runtime")


class ComparisonTests(unittest.TestCase):
    def test_architectural_cycles_and_waits_never_ignored(self):
        for key in ("tot_sim_cycles", "gids_global_sq_occupancy_entry_cycles",
                    "gids_native_backend[0]_metadata_atomic_wait_cycles",
                    "gids_native_backend[0]_metadata_atomic_contended_events",
                    "gids_native_backend[0]_native_admission_rejections"):
            self.assertFalse(campaign.compare_values({key: "1"}, {key: "2"})["equal"], key)

    def test_host_exact_names_only(self):
        for key in ("gids_total_control_event_scan_visits",
                    "gids_native_backend[0]_metadata_atomic_contentions",
                    "gids_native_backend[0]_control_response_estimated_checks_avoided"):
            self.assertTrue(campaign.compare_values({key: "1"}, {key: "2"})["equal"])
        self.assertFalse(campaign.host_field("gids_total_unknown_skips"))
        self.assertFalse(campaign.host_field("gids_total_ssd_wait_cycles"))

    def test_unknown_or_missing_metrics_fail(self):
        self.assertFalse(campaign.compare_values({"new_metric": "1"}, {})["equal"])
        self.assertFalse(campaign.compare_values({"new_metric": "1"}, {"new_metric": "2"})["equal"])

    def test_progress_only_explicit_observation_fields_ignored(self):
        for key in ("gids_progress_last_wall_seconds", "gids_progress_path",
                    "gids_progress_records", "gids_progress_last_record_line",
                    "gids_progress_last_sequence", "gids_progress_last_kernel_cycle"):
            self.assertTrue(campaign.compare_values({key: "a"}, {key: "b"})["equal"])
        for key in ("gids_progress_last_cycle", "gids_progress_errors",
                    "gids_progress_last_transactions_completed", "sim_cycles",
                    "tot_sim_cycles", "gids_completion_drain_limit_hit"):
            self.assertFalse(campaign.compare_values({key: "1"}, {key: "2"})["equal"])

    def coverage_counters(self, contended="1", waited="7", slept="2"):
        return {"gids_native_sidecar[0]_" + key: value for key, value in (
            ("metadata_atomic_contended_events", contended),
            ("metadata_atomic_wait_cycles", waited),
            ("control_response_cohort_sleeps", slept))}

    def test_api_coverage_requires_real_address_contention(self):
        _, errors = campaign.api_contention_coverage(self.coverage_counters(contended="0"), "baseline")
        self.assertTrue(errors)

    def test_api_coverage_requires_positive_architectural_wait(self):
        _, errors = campaign.api_contention_coverage(self.coverage_counters(waited="0"), "baseline")
        self.assertTrue(errors)

    def test_optimized_api_must_exercise_wakeup_sleep(self):
        _, errors = campaign.api_contention_coverage(self.coverage_counters(slept="0"), "optimized")
        self.assertTrue(errors)
        _, errors = campaign.api_contention_coverage(self.coverage_counters(slept="0"), "baseline")
        self.assertFalse(errors)

    def test_api_positive_coverage(self):
        totals, errors = campaign.api_contention_coverage(self.coverage_counters(), "optimized")
        self.assertFalse(errors)
        self.assertEqual(totals["metadata_atomic_wait_cycles"], 7)

    def test_pristine_new_counters_only_explicit_exception(self):
        key = "gids_native_backend[0]_metadata_atomic_wait_cycles"
        self.assertFalse(campaign.compare_values({}, {key: "1"})["equal"])
        self.assertTrue(campaign.compare_values({}, {key: "1"}, pristine=True)["equal"])
        self.assertFalse(campaign.compare_values({}, {"new_unknown_counter": "1"}, pristine=True)["equal"])

    def test_partial_pair_never_passes(self):
        left = {"row_id": "a", "status": "FAIL"}
        right = {"row_id": "b", "status": "PASS"}
        self.assertEqual(campaign.pair_report(left, right)["status"], "FAIL")

    def test_trace_off_does_not_claim_event_equivalence(self):
        left = {"row_id": "a", "status": "PASS", "summary": {"tot_sim_cycles": "4"},
                "modeled_counters": {"x": "1"}}
        right = dict(left, row_id="b")
        value = campaign.pair_report(left, right)
        self.assertEqual(value["status"], "PASS")
        self.assertFalse(value["full_event_equivalence"])

    def test_single_epoch_duplicate_rejected(self):
        text = "gids_native_backend[0]_foo = 1\ngids_native_backend[0]_foo = 2\n"
        with self.assertRaises(ValueError):
            campaign.final_counters(text)
        self.assertEqual(campaign.final_counters(text, cumulative=True)["gids_native_backend[0]_foo"], "2")

    def test_normalization_keeps_model_knobs(self):
        a = "python runner --manifest /a --out-dir /a --extra-env GIDS_CONTROL_RESPONSE_WAKEUP=0 --gids-cid-count 32"
        b = "python runner --manifest /b --out-dir /b --extra-env GIDS_CONTROL_RESPONSE_WAKEUP=1 --gids-cid-count 64"
        self.assertNotEqual(campaign.normalize_command(a), campaign.normalize_command(b))

    def test_duplicate_and_nonfinite_json_rejected(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "input.json"
            for value in ('{"x":1,"x":2}', '{"x":NaN}'):
                path.write_text(value)
                with self.assertRaises(ValueError):
                    campaign.read_json(path)

    def test_immutable_rejects_existing(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "input.json"
            campaign.immutable(path, {"value": 1})
            with self.assertRaises(FileExistsError):
                campaign.immutable(path, {"value": 2})
            self.assertEqual(campaign.read_json(path), {"value": 1})

    def test_input_content_drift_rejected(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "input.json"
            path.write_text("before")
            payload = {"inputs": [campaign.review.scaling.file_record(path)]}
            prepared = {"payload": payload, "digest": campaign.digest(payload)}
            campaign.verify_inputs(prepared, environment=False)
            path.write_text("after")
            with self.assertRaisesRegex(ValueError, "input drift"):
                campaign.verify_inputs(prepared, environment=False)

    def test_archived_bytes_survive_live_source_edits(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            path = root / "source.py"
            path.write_text("original")
            record = campaign.review.scaling.file_record(path)
            archived = campaign.archive_inputs(root, [record])
            path.write_text("modified")
            self.assertEqual(Path(archived[0]["path"]).read_text(), "original")
            self.assertEqual(archived[0]["original_path"], str(path))
            self.assertEqual(campaign.read_json(root / "input_archive/index.json")["files"], archived)

    def test_archive_rejects_drift_during_capture(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            path = root / "source.py"
            path.write_text("original")
            record = campaign.review.scaling.file_record(path)
            path.write_text("modified")
            with self.assertRaisesRegex(ValueError, "during archival"):
                campaign.archive_inputs(root, [record])

    def test_no_hardware_claim(self):
        self.assertIsNone(campaign.NO_HW["hardware_mse"])
        self.assertFalse(campaign.NO_HW["hardware_calibration"])
        self.assertFalse(campaign.NO_HW["full_size_acceptance"])


class ProgressIntegrityTests(unittest.TestCase):
    def valid_progress(self):
        return {"gids_progress_enabled": "on", "gids_progress_status": "partial",
                "gids_progress_errors": "0", "gids_progress_truncated_last_line": "0",
                "gids_progress_last_reason": "end", "gids_progress_last_signal": "0",
                "gids_progress_interrupt_snapshot_present": "0", "gids_progress_partial": "1",
                "gids_progress_evidence_class": "diagnostic_partial", "gids_progress_records": "2",
                "gids_progress_last_sequence": "2", "gids_progress_partitions": "80",
                "gids_progress_last_cycle": "50", "tot_sim_cycles": "50"}

    def test_good_progress_remains_diagnostic_partial(self):
        self.assertFalse(campaign.progress_integrity_errors(self.valid_progress()))

    def test_corrupt_or_interrupted_progress_rejected(self):
        for key, value in (("gids_progress_errors", "1"), ("gids_progress_truncated_last_line", "1"),
                           ("gids_progress_status", "partial_truncated"),
                           ("gids_progress_last_reason", "periodic"),
                           ("gids_progress_last_signal", "15"),
                           ("gids_progress_interrupt_snapshot_present", "1")):
            row = self.valid_progress()
            row[key] = value
            self.assertTrue(campaign.progress_integrity_errors(row), key)

    def test_progress_final_total_cycle_must_match(self):
        row = self.valid_progress()
        row["gids_progress_last_cycle"] = "49"
        self.assertIn("progress_final_total_cycle_mismatch", campaign.progress_integrity_errors(row))

    def test_progress_missing_fields_rejected(self):
        for key in self.valid_progress():
            row = self.valid_progress()
            row.pop(key)
            self.assertTrue(campaign.progress_integrity_errors(row), key)

    def test_pristine_disabled_progress_gate(self):
        row = {"gids_progress_enabled": "off", "gids_progress_status": "disabled",
               "gids_progress_errors": "0", "gids_progress_truncated_last_line": "0",
               "gids_progress_records": "0", "gids_progress_path": ""}
        self.assertFalse(campaign.progress_integrity_errors(row, enabled=False))
        self.assertTrue(campaign.progress_integrity_errors(row))
        row["gids_progress_errors"] = "1"
        self.assertTrue(campaign.progress_integrity_errors(row, enabled=False))

    def test_trace_flag_must_be_observed_for_both_modes(self):
        key = "gids_native_sidecar[0]_control_phase_trace_enabled"
        self.assertFalse(campaign.trace_capability_errors({key: "1"}, True))
        self.assertFalse(campaign.trace_capability_errors({key: "0"}, False))
        self.assertTrue(campaign.trace_capability_errors({key: "1"}, False))
        self.assertTrue(campaign.trace_capability_errors({key: "0"}, True))
        self.assertTrue(campaign.trace_capability_errors({}, True))

    def test_pristine_only_progress_observer_exception(self):
        a = {"gids_progress_status": "disabled", "gids_progress_last_cycle": "", "tot_sim_cycles": "20"}
        b = {"gids_progress_status": "partial", "gids_progress_last_cycle": "20", "tot_sim_cycles": "20"}
        self.assertFalse(campaign.compare_values(a, b)["equal"])
        self.assertTrue(campaign.compare_values(a, b, pristine=True)["equal"])
        b["tot_sim_cycles"] = "21"
        self.assertFalse(campaign.compare_values(a, b, pristine=True)["equal"])

    def test_pristine_only_command_observer_exception(self):
        a = "python runner --gids-progress off --max-cycle 2000"
        b = "python runner --gids-progress on --max-cycle 2000"
        self.assertNotEqual(campaign.normalize_command(a), campaign.normalize_command(b))
        self.assertEqual(campaign.normalize_command(a, pristine=True), campaign.normalize_command(b, pristine=True))
        self.assertNotEqual(campaign.normalize_command(a, pristine=True),
                            campaign.normalize_command(b.replace("2000", "3000"), pristine=True))


class OrchestrationCacheTests(unittest.TestCase):
    def pair_inputs(self):
        return ({"row_id": "c__trace__baseline", "status": "PASS", "summary": {"tot_sim_cycles": "3"}},
                {"row_id": "c__trace__optimized", "status": "PASS", "summary": {"tot_sim_cycles": "3"}})

    def test_cached_pair_binds_full_results_and_flags(self):
        left, right = self.pair_inputs()
        cache = {}
        with patch.object(campaign, "pair_report", return_value={"status": "PASS"}) as compare:
            campaign.cached_pair_report(left, right, traced=True, cache=cache)
            campaign.cached_pair_report(left, right, traced=True, cache=cache)
            self.assertEqual(compare.call_count, 1)
            right["summary"]["tot_sim_cycles"] = "4"
            campaign.cached_pair_report(left, right, traced=True, cache=cache)
            self.assertEqual(compare.call_count, 2)
            campaign.cached_pair_report(left, right, traced=False, cache=cache)
            self.assertEqual(compare.call_count, 3)
            campaign.cached_pair_report(left, right, pristine=True, cache=cache)
            self.assertEqual(compare.call_count, 4)

    def test_cached_report_is_not_mutable_by_callers(self):
        left, right = self.pair_inputs()
        cache = {}
        with patch.object(campaign, "pair_report", return_value={"status": "FAIL", "errors": ["mismatch"]}):
            first = campaign.cached_pair_report(left, right, cache=cache)
            first["errors"].clear()
            second = campaign.cached_pair_report(left, right, cache=cache)
            self.assertEqual(second["errors"], ["mismatch"])

    def test_pair_evidence_exception_fails_closed(self):
        left, right = self.pair_inputs()
        with patch.object(campaign, "pair_report", side_effect=ValueError("truncated trace")):
            value = campaign.cached_pair_report(left, right, traced=True, cache={})
        self.assertEqual(value["status"], "FAIL")
        self.assertFalse(value["full_event_equivalence"])

    def test_32_cost_dispatches_verify_barrier_once(self):
        report = {"pairs": [{"status": "PASS"} for _ in range(26)], "issues": [], "failed_rows": []}
        barrier = campaign.TraceStageBarrier(26)
        with patch.object(campaign, "analyze", return_value=report) as analyze:
            for _ in range(32):
                self.assertEqual(barrier.check(Path("/unused"), {}), [])
            self.assertEqual(analyze.call_count, 1)

    def test_barrier_rejects_missing_pair_or_drift(self):
        for report in ({"pairs": [], "issues": [], "failed_rows": []},
                       {"pairs": [{"status": "PASS"}], "issues": ["input drift"], "failed_rows": []},
                       {"pairs": [{"status": "FAIL"}], "issues": [], "failed_rows": []}):
            barrier = campaign.TraceStageBarrier(1)
            with patch.object(campaign, "analyze", return_value=report):
                self.assertTrue(barrier.check(Path("/unused"), {}))
            self.assertFalse(barrier.verified)

    def analysis_fixture(self, root):
        rows = []
        for result in self.pair_inputs():
            directory = root / result["row_id"]
            directory.mkdir()
            raw = directory / "trace.jsonl"
            raw.write_text("immutable artifact")
            result["artifacts"] = {"trace": campaign.review.scaling.file_record(raw)}
            campaign.immutable(directory / "result.json", result)
            rows.append({"row_id": result["row_id"], "out_dir": str(directory)})
        payload = {"rows": rows, "conditions": [{"condition_id": "c"}], "pristine_runtime": None}
        return {"payload": payload, "digest": "test-prepared"}

    def test_cached_analysis_still_rehashes_inputs_and_artifacts(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            prepared = self.analysis_fixture(root)
            cache = {}
            with patch.object(campaign, "load_prepared", return_value=prepared), \
                 patch.object(campaign, "verify_inputs") as inputs, \
                 patch.object(campaign.review.scaling, "file_record", wraps=campaign.review.scaling.file_record) as artifacts, \
                 patch.object(campaign, "pair_report", return_value={"status": "PASS"}) as pairs:
                campaign.analyze(root, publish=False, pair_cache=cache)
                campaign.analyze(root, publish=False, pair_cache=cache)
                self.assertEqual(inputs.call_count, 2)
                self.assertEqual(artifacts.call_count, 4)
                self.assertEqual(pairs.call_count, 1)
                campaign.analyze(root, publish=False)  # Final/standalone path is uncached.
                self.assertEqual(pairs.call_count, 2)

    def test_artifact_drift_cannot_borrow_cached_pass(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            prepared = self.analysis_fixture(root)
            cache = {}
            with patch.object(campaign, "load_prepared", return_value=prepared), \
                 patch.object(campaign, "verify_inputs"), \
                 patch.object(campaign, "pair_report", return_value={"status": "PASS"}) as pairs:
                campaign.analyze(root, publish=False, pair_cache=cache)
                (Path(prepared["payload"]["rows"][0]["out_dir"]) / "trace.jsonl").write_text("changed artifact")
                report = campaign.analyze(root, publish=False, pair_cache=cache)
                self.assertEqual(report["status"], "FAIL")
                self.assertTrue(any("result_artifact_drift" in issue for issue in report["issues"]))
                self.assertEqual(pairs.call_count, 2)

    def test_input_drift_fails_even_when_pair_is_cached(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            prepared = self.analysis_fixture(root)
            cache = {}
            with patch.object(campaign, "load_prepared", return_value=prepared), \
                 patch.object(campaign, "verify_inputs", side_effect=[None, ValueError("input drift")]), \
                 patch.object(campaign, "pair_report", return_value={"status": "PASS"}) as pairs:
                campaign.analyze(root, publish=False, pair_cache=cache)
                report = campaign.analyze(root, publish=False, pair_cache=cache)
                self.assertEqual(report["status"], "FAIL")
                self.assertIn("input drift", report["issues"])
                self.assertEqual(pairs.call_count, 2)

    def test_run_uses_cached_interims_but_uncached_final_analysis(self):
        import inspect
        source = inspect.getsource(campaign.run)
        self.assertIn("trace_barrier.check(out, pair_cache)", source)
        self.assertIn("interim = analyze(out, pair_cache=pair_cache)", source)
        self.assertIn("report = analyze(out)", source)

    def test_global_drift_blocks_admission_despite_equal_pairs(self):
        passing = {"issues": [], "failed_rows": [], "pairs": [{"status": "PASS"}]}
        self.assertFalse(campaign.analysis_blocks_admission(passing))
        for key, value in (("issues", ["result_artifact_drift"]),
                           ("failed_rows", ["failed_row"]),
                           ("pairs", [{"status": "FAIL"}])):
            report = dict(passing, **{key: value})
            self.assertTrue(campaign.analysis_blocks_admission(report), key)

    def test_run_blocks_on_global_interim_integrity_gate(self):
        import inspect
        self.assertIn("if analysis_blocks_admission(interim):", inspect.getsource(campaign.run))


class CompactObservationTests(unittest.TestCase):
    def test_smoke_shape_is_bounded_without_changing_ladder(self):
        values = campaign.conditions("smoke", Path("/tmp/compact-unit-plan"))
        self.assertEqual(len(values), 14)
        self.assertEqual(sum(row["kind"] == "review" for row in values), 8)
        self.assertEqual(sum(row["kind"] == "api" for row in values), 4)
        self.assertEqual(sum(row["kind"] == "native" for row in values), 2)
        scada = [row["item"] for row in values if row["kind"] == "review"]
        self.assertEqual({row["requests"] for row in scada}, {16})
        self.assertEqual({row["plan_row"]["profile"] for row in scada}, set(campaign.PROFILES))
        self.assertEqual({row["plan_row"]["product"] for row in scada},
                         {"bam_optane_512b_read", "bam_samsung_4kb_read"})
        self.assertEqual({row["workload_window"]["cache_capacity_bytes"] for row in scada}, {16777216})
        self.assertTrue(all(row["case"]["workload"] == "random_read"
                            for row in values if row["kind"] == "api"))

    def test_full_default_commands_omit_compact_settings(self):
        row = campaign.conditions("smoke", Path("/tmp/compact-unit-plan"))[0]
        full = campaign.command_for(row, "baseline", True, Path("/tmp/row"))
        self.assertFalse(any(token.startswith("GIDS_CONTROL_TRACE_MODE=") for token in full))
        compact = campaign.command_for(row, "baseline", True, Path("/tmp/row"), "compact")
        for key, value in campaign.COMPACT_SETTINGS.items():
            self.assertIn(key + "=" + value, compact)
        cost = campaign.command_for(row, "baseline", False, Path("/tmp/row"), "compact")
        self.assertFalse(any(token.startswith("GIDS_CONTROL_TRACE_") for token in cost))
        with self.assertRaises(ValueError):
            campaign.command_for(row, "baseline", True, Path("/tmp/row"), "sampled")

    def test_compact_mode_header_is_explicit(self):
        header = {"schema_version": 2, "mode": "compact", "full_event_equivalence": False}
        self.assertFalse(campaign.observation_header_errors({"header": header}, "compact"))
        self.assertTrue(campaign.observation_header_errors({"header": header}, "full"))
        self.assertTrue(campaign.observation_header_errors({"header": {"schema_version": 1}}, "compact"))
        header["full_event_equivalence"] = True
        self.assertTrue(campaign.observation_header_errors({"header": header}, "compact"))

    def pair(self, mode="compact", observation=False):
        left = {"row_id": "c__trace__baseline", "condition_id": "c", "variant": "baseline",
                "stage": "trace", "trace_enabled": True, "trace_mode": mode, "status": "PASS",
                "summary": {"tot_sim_cycles": "8"}, "modeled_counters": {"modeled_wait_cycles": "5"},
                "artifacts": {"trace": {"path": "/unused/a"}}}
        right = {**left, "row_id": "c__cost__baseline" if observation else "c__trace__optimized",
                 "variant": "baseline" if observation else "optimized",
                 "stage": "cost" if observation else "trace", "trace_enabled": not observation,
                 "artifacts": {"trace": {"path": "/unused/b"}}}
        return left, right

    def compact_comparison(self):
        return {"status": "PASS", "complete_compact_summary_equivalence": True,
                "full_equivalence_validated": False, "full_event_equivalence": False}

    def test_compact_pass_never_claims_full_event_equivalence(self):
        left, right = self.pair()
        with patch("analyze_control_phase_trace.compare_traces", return_value=self.compact_comparison()):
            report = campaign.pair_report(left, right, traced=True)
        self.assertEqual(report["status"], "PASS")
        self.assertTrue(report["compact_summary_equivalence"])
        self.assertFalse(report["full_event_equivalence"])
        self.assertEqual(report["evidence_scope"], campaign.COMPACT_SCOPE)

    def test_compact_incomplete_or_false_full_claim_rejected(self):
        left, right = self.pair()
        for key, value in (("status", "INCOMPLETE"), ("complete_compact_summary_equivalence", False),
                           ("full_event_equivalence", True), ("full_equivalence_validated", True)):
            result = dict(self.compact_comparison(), **{key: value})
            with patch("analyze_control_phase_trace.compare_traces", return_value=result):
                self.assertEqual(campaign.pair_report(left, right, traced=True)["status"], "FAIL")

    def test_compact_summary_does_not_override_cycle_difference(self):
        left, right = self.pair()
        right["summary"] = {"tot_sim_cycles": "9"}
        with patch("analyze_control_phase_trace.compare_traces", return_value=self.compact_comparison()):
            report = campaign.pair_report(left, right, traced=True)
        self.assertEqual(report["status"], "FAIL")
        self.assertFalse(report["full_event_equivalence"])

    def test_full_campaign_rejects_compact_only_proof(self):
        left, right = self.pair("full")
        with patch("analyze_control_phase_trace.compare_traces", return_value=self.compact_comparison()):
            self.assertEqual(campaign.pair_report(left, right, traced=True)["status"], "FAIL")

    def test_observation_pair_requires_same_variant(self):
        left, right = self.pair(observation=True)
        report = campaign.pair_report(left, right, observation=True)
        self.assertEqual(report["status"], "PASS")
        self.assertTrue(report["observation_timing_equivalence"])
        self.assertFalse(report["full_event_equivalence"])
        right["variant"] = "optimized"
        self.assertEqual(campaign.pair_report(left, right, observation=True)["status"], "FAIL")

    def test_same_variant_observation_compares_host_algorithm_counters_too(self):
        key = "gids_total_control_event_scan_visits"
        self.assertTrue(campaign.compare_values({key: "1"}, {key: "2"})["equal"])
        self.assertFalse(campaign.compare_values({key: "1"}, {key: "2"}, observation=True)["equal"])

    def test_compact_environment_exception_only_in_observer_or_pristine_pair(self):
        observed = "python runner --extra-env GIDS_CONTROL_TRACE_MODE=compact --gids-cid-count 1024"
        cost = "python runner --gids-cid-count 1024"
        self.assertNotEqual(campaign.normalize_command(observed), campaign.normalize_command(cost))
        self.assertEqual(campaign.normalize_command(observed, observation=True),
                         campaign.normalize_command(cost, observation=True))
        self.assertNotEqual(campaign.normalize_command(observed, observation=True),
                            campaign.normalize_command(cost.replace("1024", "32"), observation=True))

    def test_prepare_freezes_compact_contract_and_exact_subset(self):
        with tempfile.TemporaryDirectory() as temporary:
            out = Path(temporary) / "new"
            condition = campaign.conditions("smoke", out)[0]["condition_id"]
            with patch.object(campaign, "selected_cpus", return_value=[0]), \
                 patch.object(campaign, "runtime_files", return_value=[]), \
                 patch.object(campaign, "input_records", return_value=[]):
                prepared = campaign.prepare(out, Path(temporary) / "runtime/libcudart.so",
                                            jobs=1, suite="smoke", trace_mode="compact",
                                            selected_conditions=[condition])
            payload = prepared["payload"]
            self.assertEqual(len(payload["rows"]), 4)
            self.assertEqual(payload["selected_condition_ids"], [condition])
            self.assertEqual(payload["observation_settings"], campaign.COMPACT_SETTINGS)
            self.assertTrue(payload["verify_observation_timing"])
            self.assertTrue(all(row["trace_mode"] == "compact" for row in payload["rows"]))
            loaded = campaign.load_prepared(out, verify=False)
            self.assertEqual(loaded, prepared)
            with self.assertRaises(FileExistsError), \
                 patch.object(campaign, "selected_cpus", return_value=[0]), \
                 patch.object(campaign, "runtime_files", return_value=[]):
                campaign.prepare(out, Path("/runtime/libcudart.so"), jobs=1, suite="smoke")

    def test_prepare_rejects_invalid_mode_and_condition_before_mkdir(self):
        with tempfile.TemporaryDirectory() as temporary:
            out = Path(temporary) / "new"
            with patch.object(campaign, "selected_cpus", return_value=[0]), \
                 patch.object(campaign, "runtime_files", return_value=[]):
                for keywords in ({"trace_mode": "sampled"}, {"selected_conditions": []},
                                 {"selected_conditions": ["unknown"]}):
                    with self.assertRaises(ValueError):
                        campaign.prepare(out, Path("/runtime/libcudart.so"), jobs=1, **keywords)
                    self.assertFalse(out.exists())

    def test_historical_prepared_keeps_implicit_full_contract(self):
        with tempfile.TemporaryDirectory() as temporary:
            out = Path(temporary)
            payload = {"out_dir": str(out), "jobs": 1, "timeout_seconds": 0, "cpus": [0]}
            prepared = {"payload": payload, "digest": campaign.digest(payload)}
            campaign.immutable(out / "prepared.json", prepared)
            self.assertEqual(campaign.load_prepared(out, verify=False), prepared)
            self.assertNotIn("trace_mode", campaign.read_json(out / "prepared.json")["payload"])

    def test_analyze_new_contract_adds_two_same_variant_observation_pairs(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            rows = []
            for stage in ("trace", "cost"):
                for variant in ("baseline", "optimized"):
                    row_id = f"c__{stage}__{variant}"
                    directory = root / row_id
                    directory.mkdir()
                    result = {"row_id": row_id, "condition_id": "c", "variant": variant,
                              "stage": stage, "status": "PASS", "trace_mode": "compact",
                              "trace_enabled": stage == "trace", "artifacts": {}}
                    campaign.immutable(directory / "result.json", result)
                    rows.append({"row_id": row_id, "out_dir": str(directory),
                                 "trace_enabled": stage == "trace"})
            payload = {"rows": rows, "conditions": [{"condition_id": "c"}], "pristine_runtime": None,
                       "trace_mode": "compact", "verify_observation_timing": True}
            prepared = {"payload": payload, "digest": "prepared"}
            with patch.object(campaign, "load_prepared", return_value=prepared), \
                 patch.object(campaign, "verify_inputs"), \
                 patch.object(campaign, "pair_report", return_value={"status": "PASS"}) as pairs:
                report = campaign.analyze(root, publish=False)
            self.assertEqual(report["expected_pairs"], 4)
            self.assertEqual(pairs.call_count, 4)
            self.assertEqual(sum(call.kwargs.get("observation", False) for call in pairs.call_args_list), 2)
            self.assertEqual(report["status"], "BOUNDED_COMPACT_OBSERVATION_VALIDATED")
            self.assertFalse(report["full_event_equivalence"])

    def test_host_timing_components_have_separate_names(self):
        import inspect
        source = inspect.getsource(campaign.run)
        self.assertIn("runner_process_wall_seconds=process_finished - started", source)
        self.assertIn("row_validation_wall_seconds=validation_finished - process_finished", source)


if __name__ == "__main__":
    unittest.main()
