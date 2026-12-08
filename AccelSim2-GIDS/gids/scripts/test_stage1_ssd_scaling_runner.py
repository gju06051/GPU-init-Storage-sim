#!/usr/bin/env python3
"""Fail-closed regression tests for Stage-1 execution and evidence handling."""

from __future__ import annotations

import json
import contextlib
import io
import subprocess
import shlex
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import run_stage1_ssd_scaling_matrix as runner
import check_stage1_ssd_scaling_plan as plan_checker


MANIFEST = runner.load_manifest(runner.DEFAULT_MANIFEST)
ROWS = runner.build_plan(MANIFEST)


def sample_row(mode: str = "full_cold_storage") -> runner.PlanRow:
    return next(row for row in ROWS if row.campaign == "ssd_scaling"
                and row.profile == "bam_a100_pcie4" and row.product == "bam_optane_512b_read"
                and row.ssd_count == 10 and row.mode == mode)


def clean_summary(row: runner.PlanRow, requests: int = 256) -> dict[str, str]:
    values = dict.fromkeys((*runner.ZERO_DRAIN_FIELDS, *runner.COUNT_FIELDS), "0")
    values.update({"status": "OK", "exit_code": "0", "timed_out": "0", "max_cycle_hit": "0",
                   "gids_completion_drain_limit_hit": "0", "summary_recovered_from_logs": "0",
                   "final_sim_stats_present": "1", "backend_runtime_stats_present": "1",
                   "gids_runtime_stats_present": "1", "tot_sim_cycles": "1000000",
                   "stage1_ssd_scheduler": "per_device", "stage1_ssd_device_count": str(row.ssd_count),
                   "stage1_ssd_device_ids": ",".join(map(str, range(row.ssd_count))),
                   "gids_total_transactions_created": str(requests),
                   "gids_total_transactions_completed": str(requests)})
    distribution = (runner.replicated_round_robin_requests_per_ssd(requests, row.total_queue_pairs, row.ssd_count)
                    if row.mode != "cache_api_only" else [0] * row.ssd_count)
    for name in runner.ARRAY_FIELDS:
        values["stage1_ssd_array_" + name] = "0"
    for name in ("attempts", "accepted", "completed"):
        values["stage1_ssd_array_" + name] = str(sum(distribution))
    values["stage1_ssd_array_max_inflight"] = str(min(sum(distribution), row.controller_queue_depth * row.ssd_count))
    for name in runner.DEVICE_FIELDS:
        fields = [0] * row.ssd_count
        if name in {"accepted", "completed", "reads"}:
            fields = distribution
        elif name == "read_bytes":
            fields = [count * row.request_bytes for count in distribution]
        elif name == "max_inflight":
            fields = [min(count, row.controller_queue_depth) for count in distribution]
        elif name == "sampled_latency_cycles":
            fields = [count * row.latency_cycles for count in distribution]
        elif name == "max_sampled_latency":
            fields = [row.latency_cycles if count else 0 for count in distribution]
        values["stage1_ssd_device_" + name] = ",".join(map(str, fields))
    if row.mode != "cache_api_only":
        values["gids_total_storage_read_requests"] = str(requests)
        values["gids_total_storage_read_completions"] = str(requests)
    if row.mode == "direct_raw":
        values["gids_total_direct_io_completions"] = str(requests)
    else:
        for name in ("gids_total_accesses", "gids_total_cache_slot_replay_requests",
                     "gids_total_cache_slot_replay_completions", "gids_total_cache_slot_ref_acquires",
                     "gids_total_cache_slot_ref_releases", "gids_total_dram_cache_requests",
                     "gids_total_dram_cache_native_completions"):
            values[name] = str(requests)
        values["gids_total_hits" if row.mode == "cache_api_only" else "gids_total_misses"] = str(requests)
    return values


class SemanticGateTests(unittest.TestCase):
    def test_clean_three_modes_and_exact_full_count(self):
        for mode in runner.VALID_MODES:
            row = sample_row(mode)
            self.assertEqual(runner.semantic_check(row, clean_summary(row), 256), "ok")
            self.assertNotEqual(runner.semantic_check(row, clean_summary(row)), "ok")
            self.assertEqual(runner.semantic_check(row, clean_summary(row, row.logical_requests)), "ok")

    def test_bounded_and_error_status_never_pass(self):
        row = sample_row()
        for status in ("MAX_CYCLE_OK", "TIMEBOX_OK", "TIMEOUT", "CRASH", "", "BACKEND_STARTED_ERROR"):
            summary = clean_summary(row)
            summary["status"] = status
            self.assertNotEqual(runner.semantic_check(row, summary, 256), "ok", status)

    def test_execution_and_runtime_flags_fail_closed(self):
        row = sample_row()
        for name, bad in (("exit_code", "1"), ("timed_out", "1"), ("max_cycle_hit", "1"),
                          ("gids_completion_drain_limit_hit", "1"), ("summary_recovered_from_logs", "1"),
                          ("final_sim_stats_present", "0"), ("gids_runtime_stats_present", "0"),
                          ("backend_runtime_stats_present", "0"), ("tot_sim_cycles", "0")):
            summary = clean_summary(row)
            summary[name] = bad
            self.assertNotEqual(runner.semantic_check(row, summary, 256), "ok", name)

    def test_missing_and_malformed_metrics_never_become_zero(self):
        row = sample_row()
        fields = (*runner.ZERO_DRAIN_FIELDS, *runner.COUNT_FIELDS, "stage1_ssd_array_nonmonotonic",
                  "stage1_ssd_device_completed", "stage1_ssd_device_inflight")
        for name in fields:
            for invalid in (None, "", "NaN", "inf", "-1", "0.5", "garbage"):
                summary = clean_summary(row)
                if invalid is None:
                    summary.pop(name)
                else:
                    summary[name] = invalid
                self.assertNotEqual(runner.semantic_check(row, summary, 256), "ok", (name, invalid))

    def test_every_transient_resource_must_drain(self):
        row = sample_row()
        for name in runner.ZERO_DRAIN_FIELDS:
            summary = clean_summary(row)
            summary[name] = "1"
            self.assertNotEqual(runner.semantic_check(row, summary, 256), "ok", name)

    def test_partial_requests_and_replay_rejected(self):
        for mode in runner.VALID_MODES:
            row = sample_row(mode)
            self.assertNotEqual(runner.semantic_check(row, clean_summary(row, 128), 256), "ok")
            for name in ("gids_total_transactions_created", "gids_total_transactions_completed"):
                summary = clean_summary(row)
                summary[name] = "255"
                self.assertNotEqual(runner.semantic_check(row, summary, 256), "ok")
        row = sample_row("cache_api_only")
        summary = clean_summary(row)
        summary["gids_total_cache_slot_replay_completions"] = "255"
        self.assertNotEqual(runner.semantic_check(row, summary, 256), "ok")

    def test_per_device_drain_bytes_latency_and_capacity(self):
        row = sample_row()
        for name in ("completed", "inflight", "reads", "read_bytes", "writes", "write_bytes",
                     "sampled_latency_cycles", "max_sampled_latency", "tails"):
            summary = clean_summary(row)
            key = "stage1_ssd_device_" + name
            values = summary[key].split(",")
            values[0] = str(int(values[0]) + 1)
            summary[key] = ",".join(values)
            self.assertNotEqual(runner.semantic_check(row, summary, 256), "ok", name)
        summary = clean_summary(row)
        summary["stage1_ssd_device_max_inflight"] = ",".join(["1025"] * row.ssd_count)
        self.assertEqual(runner.semantic_check(row, summary, 256), "per_device_controller_capacity_exceeded")

    def test_array_errors_and_mapping_rejected(self):
        row = sample_row()
        for name in ("invalid_queue", "nonmonotonic", "completed", "inflight", "attempts"):
            summary = clean_summary(row)
            key = "stage1_ssd_array_" + name
            summary[key] = str(int(summary[key]) + 1)
            self.assertNotEqual(runner.semantic_check(row, summary, 256), "ok", name)
        summary = clean_summary(row)
        summary["stage1_ssd_device_ids"] = ",".join(["0"] * row.ssd_count)
        self.assertNotEqual(runner.semantic_check(row, summary, 256), "ok")

    def test_no_stale_device_snapshot_fallback(self):
        array = "GIDS SSD array: scheduler=per_device attempts=1 accepted=1 completed=1 inflight=0 max_inflight=1 invalid_queue=0 controller_full=0 nonmonotonic=0\n"
        device = "GIDS SSD device 0: accepted=1 completed=1 reads=1 writes=0 read_bytes=512 write_bytes=0 inflight=0 max_inflight=1 queue_cycles=0 max_queue=0 sampled_latency_cycles=15510 max_sampled_latency=15510 tails=0 iops_limited=1 bandwidth_limited=0\n"
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "stdout.log"
            path.write_text(array + device + array, encoding="utf-8")
            result = runner.extract_per_device_ssd_stats({"stdout": str(path)})
            self.assertEqual(result["stage1_ssd_device_count"], "0")
            path.write_text(array + device + device, encoding="utf-8")
            self.assertEqual(runner.extract_per_device_ssd_stats({"stdout": str(path)}),
                             {"stage1_ssd_stats_error": "duplicate_final_device_id"})


class BudgetTests(unittest.TestCase):
    def test_full_rows_have_workload_sized_caps_and_no_wall_timeout(self):
        for row in ROWS:
            budget = runner.execution_budget(row, 1)
            self.assertGreater(budget["max_cycle"], budget["storage_cycle_lower_bound"])
            self.assertGreaterEqual(budget["drain_extra_cycle"], budget["max_cycle"])
            self.assertGreaterEqual(budget["max_cycle"], row.logical_requests * 1024)
            self.assertEqual(budget["timeout_seconds"], 0)
            self.assertEqual(budget["budget_below_storage_lower_bound"], 0)
        optane = replace(sample_row(), ssd_count=1, target_miops=5.1)
        self.assertGreater(runner.execution_budget(optane, 1)["storage_cycle_lower_bound"], 72_000_000)

    def test_explicit_caps_remain_diagnostics(self):
        row = sample_row()
        budget = runner.execution_budget(row, 1, max_cycle=1, drain_extra_cycle=7, timeout=60)
        self.assertEqual(budget["max_cycle"], 1)
        self.assertEqual(budget["drain_extra_cycle"], 7)
        self.assertEqual(budget["timeout_seconds"], 60)
        self.assertEqual(budget["budget_below_storage_lower_bound"], 1)
        self.assertEqual(runner.execution_budget(row, 1, 0, 0)["budget_below_storage_lower_bound"], 0)


class DirectRequestSizeTests(unittest.TestCase):
    def test_command_freezes_transfer_separately_from_lba_and_hbm(self):
        with tempfile.TemporaryDirectory() as directory:
            for row in ROWS:
                command = shlex.join(runner.runner_command(row, MANIFEST, runner.DEFAULT_MANIFEST,
                                     Path(directory), 1024, 2_000_000, 2_000_000, 900))
                self.assertEqual(plan_checker.request_size_contract_errors(command, row.request_bytes), [])
                for malformed in (
                    command.replace(f"--extra-env GIDS_DIRECT_IO_REQUEST_BYTES={row.request_bytes}", ""),
                    command.replace(f"GIDS_DIRECT_IO_REQUEST_BYTES={row.request_bytes}", "GIDS_DIRECT_IO_REQUEST_BYTES=64"),
                    command.replace("GIDS_STORAGE_BLOCK_SIZE=512", "GIDS_STORAGE_BLOCK_SIZE=4096"),
                    command + " --extra-env GIDS_DIRECT_IO_REQUEST_BYTES=512",
                ):
                    self.assertTrue(plan_checker.request_size_contract_errors(malformed, row.request_bytes))

    def test_four_kib_direct_cannot_pass_as_a_512_byte_transfer(self):
        row = next(row for row in ROWS if row.mode == "direct_raw" and row.request_bytes == 4096)
        summary = clean_summary(row)
        self.assertEqual(runner.semantic_check(row, summary, 256), "ok")
        accepted = list(map(int, summary["stage1_ssd_device_accepted"].split(",")))
        summary["stage1_ssd_device_read_bytes"] = ",".join(str(count * 512) for count in accepted)
        self.assertEqual(runner.semantic_check(row, summary, 256), "per_device_read_byte_conservation_mismatch")


class ProvenanceTests(unittest.TestCase):
    def make_record(self, directory: Path):
        row = sample_row()
        artifacts = {}
        for name, filename in (("summary", "summary.csv"), ("stdout", "stdout.log"),
                               ("stderr", "stderr.log"), ("config", "gpgpusim.config")):
            path = directory / filename
            path.write_text(name + "\n", encoding="utf-8")
            artifacts[name] = runner.file_record(path)
        files = [artifacts["config"]]
        inputs = {"source_files": files, "source_digest": runner.canonical_digest(files),
                  "config_files": files, "binary_files": files, "inherited_environment": {}}
        command = ["python3", "runner.py", "--example", "1"]
        identity = runner.row_identity(row, MANIFEST, 256, command, inputs)
        record = {"schema_version": 1, "state": "complete", "identity": identity,
                  "identity_digest": runner.canonical_digest(identity), "artifacts": artifacts,
                  "git_commit_at_start": "old-commit-not-an-input-identity",
                  "result": {"runner_exit": 0, "status": "OK", "semantic_check": "ok"}}
        path = directory / "provenance.json"
        runner.write_json(path, record)
        return path, record, command

    def test_valid_and_changed_artifacts(self):
        with tempfile.TemporaryDirectory() as directory:
            path, record, command = self.make_record(Path(directory))
            with patch.dict(runner.os.environ, {}, clear=True):
                self.assertEqual(runner.verify_row_provenance(path, sample_row(), MANIFEST, 256, command, True), [])
            (path.parent / "stdout.log").write_text("changed\n", encoding="utf-8")
            self.assertIn("provenance_artifact_mismatch:stdout",
                          runner.verify_row_provenance(path, sample_row(), MANIFEST, 256, command))

    def test_stale_plan_command_or_partial_record(self):
        with tempfile.TemporaryDirectory() as directory:
            path, record, command = self.make_record(Path(directory))
            self.assertIn("provenance_plan_mismatch", runner.verify_row_provenance(path, sample_row(), MANIFEST, 262144, command))
            self.assertIn("provenance_command_mismatch", runner.verify_row_provenance(path, sample_row(), MANIFEST, 256, ["other"]))
            record["state"] = "running"
            runner.write_json(path, record)
            self.assertIn("provenance_run_incomplete", runner.verify_row_provenance(path, sample_row(), MANIFEST, 256, command))
            path.write_text("{truncated", encoding="utf-8")
            self.assertTrue(runner.verify_row_provenance(path, sample_row(), MANIFEST, 256, command))

    def test_summary_requires_exactly_one_row(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "summary.csv"
            path.write_text("status\nOK\nOK\n", encoding="utf-8")
            self.assertEqual(runner.read_first_csv_row(path), {})


class ResumeIntegrationTests(unittest.TestCase):
    """Exercise the orchestrator without launching the cycle simulator."""

    def test_resume_checks_hashes_and_retains_incomplete_attempt(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "campaign"
            source = Path(directory) / "input.bin"
            source.write_text("runtime input", encoding="utf-8")
            files = [runner.file_record(source)]
            inputs = {"source_files": files, "source_digest": runner.canonical_digest(files),
                      "config_files": files, "binary_files": files, "inherited_environment": {}}
            row = sample_row()
            row_out = output / "rows" / row.row_id
            arguments = ["runner", "--profiles", row.profile, "--products", row.product,
                         "--counts", "10", "--modes", row.mode, "--campaigns", "ssd_scaling",
                         "--request-scale-divisor", "1024", "--out-dir", str(output)]
            calls = []

            def execute(command, **kwargs):
                calls.append(command)
                summary = clean_summary(row)
                array = "GIDS SSD array: scheduler=per_device " + " ".join(
                    name + "=" + summary["stage1_ssd_array_" + name] for name in runner.ARRAY_FIELDS)
                order = ("accepted", "completed", "reads", "writes", "read_bytes", "write_bytes",
                         "inflight", "max_inflight", "queue_cycles", "max_queue", "sampled_latency_cycles",
                         "max_sampled_latency", "tails", "iops_limited", "bandwidth_limited",
                         "shared_iops_limited", "direction_iops_limited", "shared_bandwidth_limited",
                         "direction_bandwidth_limited")
                devices = ["GIDS SSD device " + str(index) + ": " + " ".join(
                    name + "=" + summary["stage1_ssd_device_" + name].split(",")[index] for name in order)
                           for index in range(row.ssd_count)]
                for key, filename, content in (("stdout", "stdout.log", array + "\n" + "\n".join(devices)),
                                               ("stderr", "stderr.log", ""),
                                               ("gpgpusim_config_run", "gpgpusim.config", "test config")):
                    path = row_out / filename
                    path.write_text(content, encoding="utf-8")
                    summary[key] = str(path)
                runner.write_csv(row_out / "summary.csv", [summary])
                return subprocess.CompletedProcess(command, 0)

            with patch.object(runner, "capture_inputs", return_value=inputs), \
                 patch.object(runner, "git_revision", return_value="test-head"), \
                 patch.object(runner.subprocess, "run", side_effect=execute), \
                 patch.dict(runner.os.environ, {}, clear=True), \
                 contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                with patch.object(runner.sys, "argv", arguments):
                    self.assertEqual(runner.main(), 0)
                    self.assertEqual(runner.main(), 2)  # No silent overwrite.
                with patch.object(runner.sys, "argv", arguments + ["--resume"]):
                    self.assertEqual(runner.main(), 0)
                    self.assertEqual(len(calls), 1)  # Verified reuse performs no simulation.
                    (row_out / "stdout.log").write_text("corrupted evidence", encoding="utf-8")
                    self.assertEqual(runner.main(), 0)
                    self.assertEqual(len(calls), 2)
                    archives = list((output / "attempts").iterdir())
                    self.assertEqual(len(archives), 1)
                    self.assertEqual((archives[0] / "stdout.log").read_text(), "corrupted evidence")
                with patch.object(runner.sys, "argv", arguments + ["--resume", "--timeout", "3"]):
                    self.assertEqual(runner.main(), 2)  # Command identity changed.
                    self.assertEqual(len(calls), 2)


if __name__ == "__main__":
    unittest.main()
