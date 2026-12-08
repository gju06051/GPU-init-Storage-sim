#!/usr/bin/env python3
"""Storage-family plans and fail-closed runtime/provenance checks (no GPU)."""

import copy
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import run_stage1_storage_families as runner
import test_stage1_ssd_scaling_runner as fixtures


MANIFEST = runner.scaling.load_manifest(runner.scaling.DEFAULT_MANIFEST)
CLOCKS = {name: value["core_clock_mhz"] for name, value in MANIFEST["gpu_profiles"].items()}


def plan(device="intel_optane_p5800x", count=2, size=4096, mode="full_cold_storage", gpu="bam_a100_pcie4"):
    return runner.build_plan(MANIFEST, [device], [gpu], [count], [mode], size, CLOCKS)[0]


def environment(command):
    entries = [command[i + 1] for i, value in enumerate(command) if value == "--extra-env"]
    return dict(value.split("=", 1) for value in entries), entries


def runtime_fixture(row, resolved, config):
    summary = fixtures.clean_summary(row, 256)
    summary.update({"gpgpusim_config_run": str(config), "gids_config_sq_depth": "1024",
        "gids_config_cq_depth": "1024", "gids_config_cid_count": "1024", "queue_limit": "1024",
        "gids_config_storage_queue_depth": "0", "latency": str(row.latency_cycles),
        "gids_progress_errors": "0", "gids_progress_truncated_last_line": "0",
        "gids_progress_records": "2"})
    lines = ["GPGPU-Sim: *** exit detected ***"]
    for device in range(row.ssd_count):
        marker = {"device": device, "id": resolved["profile_id"], "media": resolved["media_family"],
            "request_bytes": row.request_bytes, "read_only": 1,
            "latency_semantics": resolved["latency_semantics"], "core_clock_hz": row.core_clock_mhz * 1000000,
            "controllers": 1, "controller_qdepth": 1024, "shared_iops": 0,
            "read_iops": resolved["read_miops_per_ssd"] * 1000000, "write_iops": 0,
            "shared_bandwidth_bytes_per_second": 0, "read_bandwidth_bytes_per_second": 0,
            "write_bandwidth_bytes_per_second": 0, "read_latency": row.latency_cycles, "write_latency": 0}
        lines.append(runner.PROFILE_PREFIX + " ".join(f"{key}={value}" for key, value in marker.items()))
    backend = {"partition": 0, "queues": 128, "qdepth": 0, "active_ssds": row.ssd_count,
        "sq_depth": 1024, "cq_depth": 1024, "cid_count": 1024, "page": row.request_bytes,
        "block": 512, "target_unit": row.request_bytes, "target_miops": 0, "target_partitions": 1,
        "storage_latency": row.latency_cycles, "storage_model": "target_ssd_envelope",
        "sched_instances": 8, "service_units": 4, "workers_per_su": 1, "worker_q": 4096,
        "control_path": "native", "control_qdepth": 1024, "control_native_req": 32,
        "dram_cache_path": "native", "dram_cache_native_req": 64,
        "pcie_bpc": row.pcie_bytes_per_core_cycle, "pcie_base": 0,
        "direct_io": int(row.mode == "direct_raw"), "cache_prepopulate_windows": int(row.mode == "cache_api_only"),
        "direct_io_request_bytes": row.request_bytes, "direct_io_queue_policy": "bam_qp_interleaved",
        "poll_async_explicit_stages": 1}
    lines.append(runner.BACKEND_PREFIX + " ".join(f"{key}={value}" for key, value in backend.items()))
    return summary, "\n".join(lines)


class PlanTests(unittest.TestCase):
    def test_both_products_rates_latencies_and_gpu_clocks(self):
        for gpu, clock in CLOCKS.items():
            for size, optane_rate in ((512, 5.1), (4096, 1.5)):
                optane, optane_profile = plan(size=size, gpu=gpu)
                nand, nand_profile = plan("samsung_980pro", size=size, gpu=gpu)
                self.assertEqual(optane_profile["read_miops_per_ssd"], optane_rate)
                self.assertEqual(nand_profile["read_miops_per_ssd"], 0.8)
                self.assertEqual(optane.latency_cycles, 11000 * clock // 1000)
                self.assertEqual(nand.latency_cycles, 324000 * clock // 1000)
                self.assertEqual(optane.request_bytes, nand.request_bytes)

    def test_linear_per_device_envelope_not_45_8_miops_array_cap(self):
        row, resolved = plan(count=10, size=512)
        self.assertEqual(row.target_miops, 51.0)
        command, _ = runner.command_for(row, resolved, MANIFEST, Path("/tmp/family-plan-test"), 1024, 0)
        env, entries = environment(command)
        self.assertEqual(command[command.index("--gids-target-miops") + 1], "0")
        self.assertEqual(env["GIDS_STORAGE_TARGET_MIOPS"], "0")
        self.assertEqual(env["GIDS_STORAGE_READ_MIOPS_PER_SSD"], "5.1")
        self.assertEqual(len(entries), len(env))
        self.assertNotIn("45.8", " ".join(command))

    def test_fixed_shape_and_three_way_modes_do_not_mutate_manifest(self):
        before = copy.deepcopy(MANIFEST)
        rows = runner.build_plan(MANIFEST, list(runner.devices.PROFILE_PATHS), list(CLOCKS), [1, 2],
                                 list(runner.MODES), 4096, CLOCKS)
        self.assertEqual(len(rows), 24)
        for row, _ in rows:
            self.assertEqual((row.logical_requests, row.total_queue_pairs, row.queue_depth_per_qp), (262144, 128, 1024))
            self.assertEqual((row.sq_depth, row.cq_depth, row.cid_count), (1024, 1024, 1024))
            self.assertEqual((row.control_native_request_bytes, row.hbm_request_bytes), (32, 64))
        self.assertEqual(MANIFEST, before)

    def test_shape_override_is_rejected(self):
        changed = copy.deepcopy(MANIFEST)
        changed["fixed_shape"]["sq_depth"] = 2048
        with self.assertRaisesRegex(ValueError, "shape"):
            runner.build_plan(changed, ["intel_optane_p5800x"], ["bam_a100_pcie4"], [1], ["direct_raw"], 4096, CLOCKS)

    def test_unsupported_sizes_counts_and_clocks_rejected(self):
        for counts, size, clocks in (([129], 4096, CLOCKS), ([0], 4096, CLOCKS), ([1, 1], 4096, CLOCKS),
                                     ([1], 1024, CLOCKS), ([1], 4096, {"bam_a100_pcie4": 1980})):
            with self.subTest(counts=counts, size=size, clocks=clocks), self.assertRaises(ValueError):
                runner.build_plan(MANIFEST, ["intel_optane_p5800x"], ["bam_a100_pcie4"], counts, ["direct_raw"], size, clocks)

    def test_execution_budget_retains_full_requests(self):
        row, resolved = plan("samsung_980pro")
        _, budget = runner.command_for(row, resolved, MANIFEST, Path("/tmp/family-plan-test"), 1, 0)
        self.assertEqual(budget["timeout_seconds"], 0)
        self.assertGreater(budget["max_cycle"], budget["storage_cycle_lower_bound"])

    def test_inherited_model_and_path_environment_is_removed(self):
        polluted = {"GIDS_STORAGE_TARGET_MIOPS": "45.8", "GIDS_STORAGE_WRITE_TAIL_PPM": "1000000",
                    "GIDS_GPGPU_BUILD": "/bad/binary", "GIDS_PROGRESS_FILE": "/bad/snapshot",
                    "PATH": "/usr/bin", "CUDA_HOME": "/opt/cuda"}
        self.assertEqual(runner.sanitized_environment(polluted), {"PATH": "/usr/bin", "CUDA_HOME": "/opt/cuda"})

    def test_environment_assignments_replace_without_duplicates(self):
        command = ["python", "script", "--extra-env", "GIDS_A=old", "--extra-env", "GIDS_B=kept"]
        runner.set_environment(command, {"GIDS_A": "new", "GIDS_C": "added"})
        env, entries = environment(command)
        self.assertEqual(env, {"GIDS_A": "new", "GIDS_B": "kept", "GIDS_C": "added"})
        self.assertEqual(len(env), len(entries))
        with self.assertRaises(ValueError):
            runner.set_environment(["--extra-env", "GIDS_A=1", "--extra-env", "GIDS_A=2"], {})

    def test_generate_then_read_effective_config_clock(self):
        with tempfile.TemporaryDirectory() as directory:
            path = runner.generated_config(Path(directory) / "config", MANIFEST, "bam_a100_pcie4", 100, 200)
            self.assertTrue(runner.decimal_equal(runner.fixed.extract_clock_domains(path)[0], 1410))
            with patch.object(runner.fixed, "extract_clock_domains", return_value=("1980", "0", "0", "0")):
                with self.assertRaisesRegex(ValueError, "clock mismatch"):
                    runner.generated_config(Path(directory) / "wrong", MANIFEST, "bam_a100_pcie4", 100, 200)


class RuntimeTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.config = runner.generated_config(Path(self.temporary.name) / "config", MANIFEST, "bam_a100_pcie4", 100, 200)
        self.row, self.resolved = plan()
        self.summary, self.text = runtime_fixture(self.row, self.resolved, self.config)

    def tearDown(self):
        self.temporary.cleanup()

    def errors(self, summary=None, text=None):
        return runner.runtime_errors(self.row, self.resolved, summary or self.summary,
                                     text if text is not None else self.text, 256, self.config)

    def test_clean_three_modes_and_both_products(self):
        for product in runner.devices.PROFILE_PATHS:
            for mode in runner.MODES:
                row, resolved = plan(product, mode=mode)
                summary, text = runtime_fixture(row, resolved, self.config)
                self.assertEqual(runner.runtime_errors(row, resolved, summary, text, 256, self.config), [])

    def test_timeout_partial_snapshot_never_passes(self):
        self.summary.update(timed_out="1", exit_code="124", gids_progress_records="50")
        self.assertIn("semantic:incomplete_execution", self.errors())

    def test_missing_or_duplicate_product_marker_is_rejected(self):
        removed = "\n".join(line for line in self.text.splitlines() if not line.startswith(runner.PROFILE_PREFIX))
        self.assertIn("profile_marker_device_ids_missing_or_duplicate", self.errors(text=removed))
        extra = next(line for line in self.text.splitlines() if line.startswith(runner.PROFILE_PREFIX))
        self.assertIn("profile_marker_device_ids_missing_or_duplicate", self.errors(text=self.text + "\n" + extra))

    def test_wrong_profile_size_rate_latency_and_shared_cap_are_rejected(self):
        for before, after, key in (("id=intel_optane_p5800x", "id=samsung_980pro", "id"),
                ("request_bytes=4096", "request_bytes=512", "request_bytes"),
                ("read_iops=1500000.0", "read_iops=5100000", "read_iops"),
                ("shared_iops=0", "shared_iops=4580000", "shared_iops"),
                ("read_latency=15510", "read_latency=21780", "read_latency")):
            self.assertIn("runtime_profile_mismatch:" + key, self.errors(text=self.text.replace(before, after)))

    def test_control_hbm_qp_shape_is_verified_at_runtime(self):
        for before, after, key in (("queues=128", "queues=64", "queues"),
                ("control_qdepth=1024", "control_qdepth=0", "control_qdepth"),
                ("dram_cache_native_req=64", "dram_cache_native_req=4096", "dram_cache_native_req")):
            self.assertIn("runtime_backend_shape:" + key, self.errors(text=self.text.replace(before, after)))

    def test_pending_bytes_writes_and_completion_counts_fail(self):
        for name, value in (("gids_total_control_memory_pending", "1"),
                ("gids_total_transactions_completed", "255"),
                ("stage1_ssd_device_read_bytes", "0,0"), ("stage1_ssd_device_writes", "1,0")):
            summary = dict(self.summary, **{name: value})
            self.assertTrue(any(item.startswith("semantic:") for item in self.errors(summary=summary)))

    def test_bad_marker_and_nonfinite_fields_rejected(self):
        with self.assertRaises(ValueError):
            runner.marker_records("GIDS SSD profile: id=a id=b", runner.PROFILE_PREFIX)
        self.assertIn("runtime_profile_mismatch:read_iops", self.errors(text=self.text.replace("read_iops=1500000.0", "read_iops=nan")))

    def test_runtime_config_substitution_rejected(self):
        other = Path(self.temporary.name) / "other.config"
        other.write_text(self.config.read_text() + "\n-gpgpu_clock_domains 1980:1980:1980:1593\n")
        self.summary["gpgpusim_config_run"] = str(other)
        self.assertIn("runtime_config_differs_from_planned_config", self.errors())
        self.assertIn("runtime_core_clock_mismatch", self.errors())


class ProvenanceAndCliTests(unittest.TestCase):
    def test_input_and_artifact_hash_changes_fail(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "evidence"
            path.write_text("before")
            record = runner.scaling.file_record(path)
            inputs = {name: [record] for name in ("source_files", "config_files", "binary_files")}
            inputs["source_digest"] = runner.scaling.canonical_digest(inputs["source_files"])
            self.assertEqual(runner.input_errors(inputs), [])
            path.write_text("after")
            self.assertTrue(runner.input_errors(inputs))
            self.assertTrue(runner.artifact_errors([{"artifacts": {"summary": record}}]))
        self.assertTrue(runner.input_errors({}))

    def test_invalid_cli_and_existing_output_are_rejected(self):
        for arguments in (("--devices", "unknown"), ("--profiles", "unknown"),
                          ("--counts", "0"), ("--jobs", "0"), ("--request-bytes", "1024"),
                          ("--extra-env", "GIDS_STORAGE_TARGET_MIOPS=45.8")):
            process = subprocess.run([sys.executable, str(runner.SCRIPT), "--dry-run", "--out-dir", "/tmp/unused-families-invalid",
                                      *arguments], capture_output=True, text=True)
            self.assertEqual(process.returncode, 2, process.stderr)
        with tempfile.TemporaryDirectory() as directory:
            process = subprocess.run([sys.executable, str(runner.SCRIPT), "--dry-run", "--out-dir", directory], capture_output=True, text=True)
            self.assertEqual(process.returncode, 2)

    def test_dry_run_preserves_provenance_and_no_hardware_fit_claim(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "new"
            env = dict(os.environ, GIDS_GPGPU_BUILD="/bad/binary", GIDS_STORAGE_TARGET_MIOPS="45.8")
            process = subprocess.run([sys.executable, str(runner.SCRIPT), "--dry-run", "--out-dir", str(output),
                "--devices", "samsung_980pro", "--profiles", "bam_a100_pcie4", "--counts", "1", "--modes", "direct_raw",
                "--request-scale-divisor", "1024"], env=env, capture_output=True, text=True)
            self.assertEqual(process.returncode, 0, process.stderr)
            report = json.loads((output / "report.json").read_text())
            inputs = json.loads((output / "inputs.json").read_text())
            self.assertEqual(report["status"], "DRY_RUN")
            self.assertEqual(report["evidence_class"], "PRODUCT_PROFILE_MECHANISM_SMOKE")
            self.assertFalse(report["measured_hardware_fit"])
            self.assertFalse(report["extends_frozen_108_acceptance"])
            self.assertEqual(report["completed_rows"], 0)
            self.assertIn("GIDS_GPGPU_BUILD", report["sanitized_inherited_variable_names"])
            self.assertEqual(runner.input_errors(inputs), [])
            paths = {Path(item["path"]).name for item in inputs["source_files"]}
            self.assertTrue({runner.SCRIPT.name, "storage_device_profiles.py"} <= paths)
            self.assertIn("samsung_980pro.json", {Path(item["path"]).name for item in inputs["config_files"]})
            self.assertFalse(any(output.rglob("summary.csv")))


if __name__ == "__main__":
    unittest.main()
