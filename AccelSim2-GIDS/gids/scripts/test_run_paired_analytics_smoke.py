"""Offline collector gates; never launch hardware or a simulator."""
import copy
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import run_paired_analytics_smoke as smoke


def fixture():
    return {"schema_version": 1, "oracle_ok": True, "op": "gather", "rows": 129, "seed": 29,
            "dataset_hash": "dddddddddddddddd", "workload_hash": "aaaaaaaaaaaaaaaa", "output_hash": "bbbbbbbbbbbbbbbb",
            "expected_output_hash": "bbbbbbbbbbbbbbbb", "selected_rows": 129, "reference_sum": 99,
            "result_sum": 99, "execution_kind": "hardware_cuda_native", "placement": "memory",
            "warmup": 0, "repetitions": 1, "completed_warmup": 0, "completed_repetitions": 1,
            "logical_input_reads": 258, "logical_storage_reads": 0,
            "timing": {"source": "cuda_events_hardware", "samples_ms": [0.1]}}


class SmokeCollectorTests(unittest.TestCase):
    def test_exact_result_record_and_oracle(self):
        record = fixture()
        line = smoke.PREFIX + json.dumps(record)
        self.assertEqual(smoke.result_from_text("noise\n" + line), record)
        for text in ("", line + "\n" + line, smoke.PREFIX + '{"schema_version":1,"oracle_ok":false}'):
            with self.assertRaises(ValueError):
                smoke.result_from_text(text)

    def test_nonfinite_json_rejected(self):
        with self.assertRaises(ValueError):
            smoke.result_from_text(smoke.PREFIX + '{"schema_version":1,"oracle_ok":true,"value":NaN}')
        record = fixture()
        record["unscored_extra"] = float("inf")
        with self.assertRaises(ValueError):
            smoke.result_from_text(smoke.PREFIX + json.dumps(record).replace("Infinity", "1e309"))

    def test_json_wrong_shape_duplicate_keys_and_untyped_schema_rejected(self):
        for payload in ("null", "[]", "1", '{"schema_version":1,"schema_version":1}',
                        '{"schema_version":true,"oracle_ok":true}'):
            with self.subTest(payload=payload), self.assertRaises(ValueError):
                smoke.result_from_text(smoke.PREFIX + payload)

    def test_required_field_types_fail_closed(self):
        for field, value in (("rows", True), ("seed", 29.0), ("selected_rows", 130),
                             ("logical_storage_reads", "0"), ("dataset_hash", ""),
                             ("timing", None), ("timing", []), ("oracle_ok", 1)):
            with self.subTest(field=field, value=value):
                bad = copy.deepcopy(fixture())
                bad[field] = value
                with self.assertRaises(ValueError):
                    smoke.result_from_text(smoke.PREFIX + json.dumps(bad))

    def test_timing_boolean_nonfinite_and_negative_rejected(self):
        for value in (True, "0.1", -1, float("inf")):
            with self.subTest(value=value):
                bad = copy.deepcopy(fixture())
                bad["timing"]["samples_ms"] = [value]
                self.assertTrue(smoke.validate_result(bad, fixture(), "hardware-native", "memory"))

    def test_hardware_correctness_and_native_gate(self):
        ref = fixture()
        self.assertEqual(smoke.validate_result(ref, ref, "hardware-native", "memory"), [])
        for field, value in (("output_hash", "wrong"), ("completed_repetitions", 0),
                             ("execution_kind", "simulator"), ("logical_storage_reads", 1),
                             ("placement", "storage")):
            bad = copy.deepcopy(ref)
            bad[field] = value
            self.assertTrue(smoke.validate_result(bad, ref, "hardware-native", "memory"), field)

    def test_simulator_event_walltime_cannot_pass(self):
        ref = fixture()
        sim = copy.deepcopy(ref)
        sim["execution_kind"] = "simulator"
        self.assertIn("simulator_host_time_must_not_be_scored", smoke.validate_result(sim, ref, "simulator", "memory"))
        sim["timing"] = {"source": "external_simulator_cycle_log_required", "samples_ms": []}
        self.assertEqual(smoke.validate_result(sim, ref, "simulator", "memory"), [])

    def test_commanded_storage_placement_cannot_return_native_result(self):
        sim = fixture()
        sim["execution_kind"] = "simulator"
        sim["timing"] = {"source": "external_simulator_cycle_log_required", "samples_ms": []}
        for placement in ("mixed", "storage"):
            errors = smoke.validate_result(sim, fixture(), "simulator", placement)
            self.assertIn("commanded_placement_mismatch", errors)
            self.assertIn("logical_storage_read_count_mismatch", errors)

    def test_derived_storage_counts_cover_both_operators(self):
        record = fixture()
        self.assertEqual([smoke.expected_storage_reads(record, p) for p in ("memory", "mixed", "storage")], [0, 129, 129])
        record.update(op="filter_reduce", selected_rows=13)
        self.assertEqual([smoke.expected_storage_reads(record, p) for p in ("memory", "mixed", "storage")], [0, 13, 142])

    def test_logical_scalar_read_count_not_trusted(self):
        record = fixture()
        record["logical_input_reads"] = 0
        self.assertIn("logical_input_read_count_mismatch", smoke.validate_result(record, fixture(), "hardware-native", "memory"))

    def test_zero_storage_summary_cannot_cover_a_storage_command(self):
        row = {field: "0" for field in ("exit_code", "timed_out", "max_cycle_hit", "summary_recovered_from_logs",
               "gids_completion_drain_limit_hit", *smoke.native.ZERO_FIELDS, *smoke.native.PARENT_FIELDS,
               "gids_total_storage_read_requests", "gids_total_storage_read_completions")}
        row.update(status="OK", tot_sim_cycles="1", final_sim_stats_present="1",
                   backend_runtime_stats_present="1", gids_runtime_stats_present="1")
        errors = smoke.simulation_errors(row, "mode = explicit", fixture(), "mixed")
        self.assertIn("storage_case_did_not_reach_backend", errors)
        self.assertIn("commanded_placement_mismatch", errors)

    def test_native_child_conservation_gate_called_for_storage_parents(self):
        row = {field: "0" for field in ("exit_code", "timed_out", "max_cycle_hit", "summary_recovered_from_logs",
               "gids_completion_drain_limit_hit", *smoke.native.ZERO_FIELDS)}
        row.update({field: "2" for field in smoke.native.PARENT_FIELDS})
        row.update(status="OK", tot_sim_cycles="1", final_sim_stats_present="1",
                   backend_runtime_stats_present="1", gids_runtime_stats_present="1",
                   gids_total_storage_read_requests="1", gids_total_storage_read_completions="1")
        result = fixture()
        result.update(placement="mixed", logical_storage_reads=129)
        with patch.object(smoke, "final_native_snapshot", return_value="validated-final-epoch"), \
                patch.object(smoke.native, "native_replay_errors", return_value=["native_child_not_drained"]) as gate:
            errors = smoke.simulation_errors(row, "mode = explicit", result, "mixed")
        gate.assert_called_once_with(row, "validated-final-epoch", 2)
        self.assertIn("native_child_not_drained", errors)

    @staticmethod
    def epoch_fixture():
        result = fixture()
        result.update(op="filter_reduce", placement="mixed")
        result["timing"]["kernels_per_repetition"] = 2
        counters = {"hierarchy_level": "native_l2_icnt", "issued": 2, "completed": 2, "pending": 0,
                    "l2_hits": 0, "l2_misses": 2, "admission_rejections": 0,
                    "return_callback_count": 2, "sector_transport_bytes": 64, "parent_local_returns": 1}
        native_text = "\n".join(f"gids_native_replay[0]_{key} = {value}" for key, value in counters.items())
        epochs = []
        for index, name in enumerate(("_Z13filter_reduce8ReadViewIjES_ImEPjPmS3_j", "_Z15reduce_partialsPKmPmj")):
            epochs.append(f"kernel_name = {name}\nkernel_launch_uid = {index + 1}\nkernel_stream_id = 0\n"
                          f"gpu_sim_cycle = 100\ngpu_tot_sim_cycle = {(index + 1) * 100}\n"
                          + native_text + "\ngpgpu_simulation_time = 1 sec\n")
        text = 'GIDS_ANALYTICS_ROI_BEGIN {"phase":"measured","iteration":0}\n' + "".join(epochs) + \
               'GIDS_ANALYTICS_ROI_END {"phase":"measured","iteration":0}\n'
        row = {"backend_runtime_print_partitions": "1", "backend_enabled_partitions": "1",
               "tot_sim_cycles": "200", "gids_total_transactions_created": "1"}
        return result, row, text

    def test_multikernel_snapshot_selects_validated_cumulative_final_not_sum(self):
        result, row, text = self.epoch_fixture()
        final = smoke.final_native_snapshot(text, result, row)
        self.assertIn("kernel_launch_uid = 2", final)
        self.assertNotIn("kernel_launch_uid = 1", final)
        self.assertEqual(smoke.native.native_partition_stats(final)[0]["issued"], 2)

    def test_duplicate_or_missing_counter_inside_any_epoch_is_rejected(self):
        result, row, text = self.epoch_fixture()
        for field in ("hierarchy_level = native_l2_icnt", "issued = 2"):
            line = "gids_native_replay[0]_" + field + "\n"
            for modified in (text.replace(line, line + line, 1), text.replace(line, "", 1)):
                with self.subTest(field=field), self.assertRaises(ValueError):
                    smoke.final_native_snapshot(modified, result, row)

    def test_epoch_count_uid_order_completion_and_partition_gates(self):
        result, row, text = self.epoch_fixture()
        mutations = [
            text.replace("kernel_launch_uid = 2", "kernel_launch_uid = 1"),
            text.replace("_Z15reduce_partialsPKmPmj", "unexpected_kernel"),
            text.replace("gpgpu_simulation_time = 1 sec\n", "", 1),
            text.replace("gpu_tot_sim_cycle = 200", "gpu_tot_sim_cycle = 100"),
            text.replace('GIDS_ANALYTICS_ROI_END {"phase":"measured","iteration":0}', ""),
            "gids_native_replay[0]_issued = 2\n" + text,
            text.replace("gids_native_replay[0]_pending = 0", "gids_native_replay[0]_pending = 1", 1),
        ]
        for modified in mutations:
            with self.subTest(modified=modified[:70]), self.assertRaises(ValueError):
                smoke.final_native_snapshot(modified, result, row)
        for field, value in (("backend_runtime_print_partitions", "2"), ("tot_sim_cycles", "201"),
                             ("gids_total_transactions_created", "2")):
            with self.subTest(field=field), self.assertRaises(ValueError):
                smoke.final_native_snapshot(text, result, dict(row, **{field: value}))

    def test_lifetime_counters_must_not_reset_between_kernels(self):
        result, row, text = self.epoch_fixture()
        first, second = text.split("kernel_name = _Z15reduce_partialsPKmPmj", 1)
        second = second.replace("= 2\n", "= 1\n").replace("sector_transport_bytes = 64", "sector_transport_bytes = 32")
        second = second.replace("kernel_launch_uid = 1", "kernel_launch_uid = 2")
        with self.assertRaisesRegex(ValueError, "lifetime_counter_decreased"):
            smoke.final_native_snapshot(first + "kernel_name = _Z15reduce_partialsPKmPmj" + second, result, row)

    def test_parent_owner_may_differ_from_physical_child_partition(self):
        result, row, text = self.epoch_fixture()
        other = {field: 0 for field in smoke.native.NATIVE_FIELDS}
        other.update(hierarchy_level="native_l2_icnt", parent_local_returns=1)
        other_lines = "\n".join(f"gids_native_replay[1]_{field} = {value}" for field, value in other.items()) + "\n"
        text = text.replace("gids_native_replay[0]_parent_local_returns = 1", "gids_native_replay[0]_parent_local_returns = 0")
        text = text.replace("gpgpu_simulation_time =", other_lines + "gpgpu_simulation_time =")
        row.update(backend_runtime_print_partitions="2", backend_enabled_partitions="2")
        final = smoke.final_native_snapshot(text, result, row)
        counters = smoke.native.native_partition_stats(final)
        self.assertEqual(counters[1]["issued"], 0)
        self.assertEqual(counters[1]["parent_local_returns"], 1)

    def test_native_environment_cannot_inherit_simulator_preload(self):
        with patch.dict(os.environ, {"LD_PRELOAD": "fake.so", "GIDS_STORAGE_API_MODE": "explicit",
                                     "GPGPUSIM_ROOT": "/sim", "LD_LIBRARY_PATH": "/sim/lib"}):
            env = smoke.safe_environment("hardware-native", Path("/cuda"), "5")
        self.assertNotIn("LD_PRELOAD", env)
        self.assertNotIn("GIDS_STORAGE_API_MODE", env)
        self.assertNotIn("GPGPUSIM_ROOT", env)
        self.assertEqual(env["LD_LIBRARY_PATH"], "/cuda/lib64")
        self.assertEqual(env["CUDA_VISIBLE_DEVICES"], "5")

    def test_reference_hides_gpus(self):
        self.assertEqual(smoke.safe_environment("reference", Path("/cuda"), None)["CUDA_VISIBLE_DEVICES"], "")

    def test_simulator_command_explicit_normal_cache_size_and_no_512b_iops_reuse(self):
        command = smoke.simulator_command("test", Path("/new"), Path("/manifest.tsv"), 10)
        for flag, value in (("--gids-storage-api", "explicit"), ("--gids-cache-capacity", "1048576"),
                            ("--gids-num-queues", "128"), ("--gids-target-miops", "1.5"),
                            ("--gids-target-unit-bytes", "4096")):
            self.assertEqual(command[command.index(flag) + 1], value)

    def test_simulator_provenance_captures_runtime_config_and_helpers(self):
        with patch.object(smoke, "file_record", side_effect=lambda path: {"path": str(path), "sha256": "fixture"}):
            records = smoke.capture_inputs(Path("/fixture.bin"), "simulator")
        self.assertTrue({"simulator_config", "simulator_runtime", "matrix_runner", "native_validation_helper",
                         "scaling_helper"}.issubset(records))

    def test_execute_success_and_launch_failure_leave_hashed_logs(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            result = smoke.execute([sys.executable, "-c", "print('CPU-only helper')"], root / "ok.log",
                                   dict(os.environ), root, 2)
            self.assertEqual(result["returncode"], 0)
            self.assertFalse(result["timed_out"])
            self.assertEqual(len(result["stdout"]["sha256"]), 64)
            failed = smoke.execute([str(root / "missing")], root / "failed.log", dict(os.environ), root, 2)
            self.assertIn("launch_or_cleanup_error", failed)
            self.assertTrue((root / "failed.log").exists())

    @unittest.skipUnless(sys.platform.startswith("linux"), "owned-session cleanup uses Linux procfs")
    def test_timeout_cleans_new_child_process_group_without_touching_other_session(self):
        child = "import os,signal,time;signal.signal(signal.SIGINT,signal.SIG_IGN);print('child',os.getpid(),flush=True);time.sleep(30)"
        parent = ("import os,signal,subprocess,sys,time;signal.signal(signal.SIGINT,signal.SIG_IGN);"
                  f"subprocess.Popen([sys.executable,'-c',{child!r}],preexec_fn=os.setpgrp);"
                  "print('parent',os.getpid(),flush=True);time.sleep(30)")
        unrelated = subprocess.Popen([sys.executable, "-c", "import time;time.sleep(30)"], start_new_session=True)
        try:
            with tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                result = smoke.execute([sys.executable, "-c", parent], root / "timeout.log",
                                       dict(os.environ), root, 1)
                self.assertTrue(result["timed_out"])
                self.assertTrue(result["cleanup"]["complete"], result)
                self.assertEqual(result["cleanup"]["remaining_live_pids"], [])
                self.assertGreaterEqual(len(result["cleanup"]["initial_live_pids"]), 2)
                self.assertIn("child", (root / "timeout.log").read_text())
                self.assertIsNone(unrelated.poll())
        finally:
            unrelated.kill()
            unrelated.wait(timeout=2)

    def test_cleanup_refuses_our_own_session(self):
        with self.assertRaises(ValueError):
            smoke.signal_session(os.getsid(0), signal.SIGINT)

    def test_reference_and_measured_execution_gates_reject_zero_exit_timeout(self):
        good = {"returncode": 0, "timed_out": False}
        self.assertFalse(smoke.execution_failed(good))
        for field, value in (("timed_out", True), ("unexpected_live_descendants", True),
                             ("launch_or_cleanup_error", "failure"), ("cleanup", {"complete": False})):
            with self.subTest(field=field):
                self.assertTrue(smoke.execution_failed(dict(good, **{field: value})))


if __name__ == "__main__":
    unittest.main()
