"""CPU-only deterministic reference and fail-closed CLI checks.

These tests never launch CUDA kernels or simulate storage. They exercise the
compiled fixture's --reference-only path against an independent Python oracle;
actual hardware/simulator value and timing agreement is a separate run gate.
"""

import json
import os
from pathlib import Path
import subprocess
import unittest


ROOT = Path(__file__).resolve().parents[2]
BINARY = ROOT / "gpu_benchmark/benchmarks/prepare/bin/gids_analytics_workloads"
MASK = (1 << 64) - 1
OFFSET = 14695981039346656037


def mix64(value):
    value = (value + 0x9E3779B97F4A7C15) & MASK
    value = ((value ^ (value >> 30)) * 0xBF58476D1CE4E5B9) & MASK
    value = ((value ^ (value >> 27)) * 0x94D049BB133111EB) & MASK
    return value ^ (value >> 31)


def hash_word(state, value):
    for byte in value.to_bytes(8, "little"):
        state = ((state ^ byte) * 1099511628211) & MASK
    return state


def hash_vector(state, values):
    for value in [len(values), *values]:
        state = hash_word(state, value)
    return state


def reference(op, rows, seed):
    filtered = op == "filter_reduce"
    values = [mix64(seed ^ i ^ 0xA0761D6478BD642F) % 1000000 + 1 for i in range(rows)]
    selectors = [mix64(seed ^ i ^ 0xE7037ED1A0B428DB) % (10000 if filtered else rows)
                 for i in range(rows)]
    flags = [int(value < 1000) for value in selectors] if filtered else []
    output = [values[i] if flags[i] else 0 for i in range(rows)] if filtered else [values[i] for i in selectors]
    partials = [sum(output[i:i + 256]) for i in range(0, rows, 256)] if filtered else []
    dataset_hash = OFFSET
    for value in (1 if filtered else 2, rows, seed):
        dataset_hash = hash_word(dataset_hash, value)
    dataset_hash = hash_vector(hash_vector(dataset_hash, values), selectors)
    workload_hash = OFFSET
    for value in (1, 1 if filtered else 2, dataset_hash, 256, 1000 if filtered else 0):
        workload_hash = hash_word(workload_hash, value)
    output_hash = hash_word(hash_vector(hash_vector(hash_vector(OFFSET, output), flags), partials), sum(output))
    return {"dataset_hash": f"{dataset_hash:016x}", "workload_hash": f"{workload_hash:016x}",
            "output_hash": f"{output_hash:016x}", "selected_rows": sum(flags) if filtered else rows,
            "result_sum": sum(output)}


@unittest.skipUnless(BINARY.is_file(), "build gids_analytics_workloads before CLI tests")
class PairedAnalyticsFixtureTests(unittest.TestCase):
    def invoke(self, *arguments):
        environment = {key: value for key, value in os.environ.items()
                       if key != "LD_PRELOAD" and not key.startswith("GIDS_")}
        environment["CUDA_VISIBLE_DEVICES"] = ""
        cuda = Path(environment.get("CUDA_INSTALL_PATH", "/usr/local/cuda-12.3"))
        if (cuda / "lib64").is_dir():
            environment["LD_LIBRARY_PATH"] = str(cuda / "lib64")
        return subprocess.run([str(BINARY), *arguments], capture_output=True,
                              text=True, timeout=15, env=environment)

    def reference_result(self, op="filter_reduce", rows=257, seed=1, placement="memory", *extra):
        result = self.invoke("--reference-only", "--op", op, "--rows", str(rows),
                             "--seed", str(seed), "--placement", placement, *extra)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        lines = result.stdout.splitlines()
        self.assertEqual(len(lines), 1)
        self.assertTrue(lines[0].startswith("GIDS_ANALYTICS_RESULT "))
        return json.loads(lines[0].split(" ", 1)[1])

    def test_complete_reference_against_independent_oracle(self):
        for op in ("filter_reduce", "gather"):
            for rows in (1, 255, 256, 257, 4096):
                for seed in (0, 1, MASK):
                    with self.subTest(op=op, rows=rows, seed=seed):
                        result = self.reference_result(op, rows, seed)
                        for field, value in reference(op, rows, seed).items():
                            self.assertEqual(result[field], value, field)
                        self.assertEqual(result["expected_output_hash"], result["output_hash"])
                        self.assertEqual(result["reference_sum"], result["result_sum"])

    def test_reference_is_not_device_validation_or_timing(self):
        result = self.reference_result()
        self.assertEqual(result["execution_kind"], "host_reference")
        self.assertEqual(result["oracle_scope"], "CPU_reference_only_no_device_validation")
        self.assertEqual(result["timing"]["source"], "none_cpu_reference")
        self.assertEqual(result["timing"]["roi"],
                         "operator_pipeline_span_excludes_upload_download_oracle")
        self.assertEqual(result["timing"]["caveat"],
                         "hardware events include device idle/host launch gaps; simulator cycles require audited matching ROI")
        self.assertEqual(result["timing"]["samples_ms"], [])
        self.assertIsNone(result["timing"]["simulated_cycles"])
        self.assertEqual(result["completed_warmup"], 0)
        self.assertEqual(result["completed_repetitions"], 0)
        self.assertFalse(result["hardware_GIDS_implemented"])

    def test_placement_does_not_change_logical_data_or_oracle(self):
        for op in ("filter_reduce", "gather"):
            results = [self.reference_result(op=op, placement=p)
                       for p in ("memory", "storage", "mixed")]
            for key in ("dataset_hash", "workload_hash", "output_hash", "result_sum"):
                self.assertEqual(len({result[key] for result in results}), 1, key)

    def test_filter_allocation_ledger_counts_all_six_arrays(self):
        rows, blocks = 257, 2
        for placement in ("memory", "storage", "mixed"):
            result = self.reference_result(rows=rows, placement=placement)
            ledger = result["memory_accounting"]
            self.assertEqual(ledger["immutable_input_bytes"], 12 * rows)
            self.assertEqual(ledger["mutable_state_bytes"], 12 * rows + 8 * blocks + 8)
            self.assertEqual(ledger["workload_allocation_bytes"], 24 * rows + 8 * blocks + 8)
            arrays = {item["name"]: item for item in ledger["arrays"]}
            self.assertEqual(set(arrays), {"predicate", "measure", "mask", "contributions",
                                          "reduction_partials", "reduction_total"})
            for name in ("mask", "contributions", "reduction_partials", "reduction_total"):
                self.assertEqual(arrays[name]["placement"], "native")
                self.assertFalse(arrays[name]["immutable"])
            storage_bytes = {"memory": 0, "storage": 12 * rows, "mixed": 8 * rows}[placement]
            backing = {"memory": 0, "storage": 1152 + 2176, "mixed": 2176}[placement]
            self.assertEqual(ledger["storage_logical_bytes"], storage_bytes)
            self.assertEqual(ledger["storage_functional_backing_bytes"], backing)
            self.assertEqual(ledger["native_resident_bytes"], ledger["workload_allocation_bytes"] - storage_bytes)
            self.assertFalse(ledger["global_capacity_enforced"])
            self.assertFalse(ledger["cache_and_runtime_overhead_included"])

    def test_gather_indices_always_native_and_alias_mapping_explicit(self):
        for placement in ("memory", "storage", "mixed"):
            result = self.reference_result(op="gather", placement=placement)
            ledger = result["memory_accounting"]
            arrays = {item["name"]: item for item in ledger["arrays"]}
            self.assertEqual(arrays["indices"]["placement"], "native")
            self.assertEqual(arrays["output"]["placement"], "native")
            self.assertEqual(ledger["workload_allocation_bytes"], 257 * 20)
            self.assertEqual(result["logical_reads_by_array"], {"indices": 257, "values": 257})
            self.assertEqual(result["logical_storage_reads"], 0 if placement == "memory" else 257)

    def test_read_counts_are_dependent_and_per_repetition(self):
        for placement in ("memory", "storage", "mixed"):
            result = self.reference_result("filter_reduce", 257, 1, placement,
                                           "--warmup", "2", "--repetitions", "3")
            selected = result["selected_rows"]
            self.assertGreater(selected, 0)
            self.assertLess(selected, result["rows"])
            self.assertEqual(result["logical_reads_by_array"], {"predicate": 257, "measure": selected})
            self.assertEqual(result["logical_input_reads"], 257 + selected)
            self.assertEqual(result["logical_storage_reads"],
                             {"memory": 0, "mixed": selected, "storage": 257 + selected}[placement])

    def test_hardware_storage_rejected_before_cuda_access(self):
        for placement in ("storage", "mixed"):
            result = self.invoke("--placement", placement, "--rows", "1")
            self.assertEqual(result.returncode, 2, result.stdout + result.stderr)
            self.assertIn("hardware GIDS is not implemented", result.stderr)
            self.assertNotIn("GIDS_ANALYTICS_RESULT", result.stdout)

    def test_invalid_cli_is_rejected_before_device_access(self):
        for args in (("--rows", "0"), ("--rows", "16777217"), ("--rows", "-1"),
                     ("--rows", "1.0"), ("--seed", "18446744073709551616"),
                     ("--rows",), ("--op", "join"), ("--placement", "uvm"),
                     ("--warmup", "10001"), ("--repetitions", "0"),
                     ("--rows", "1", "--rows", "2"), ("--unknown", "1"),
                     ("--reference-only", "--reference-only")):
            with self.subTest(args=args):
                result = self.invoke(*args)
                self.assertEqual(result.returncode, 2, result.stdout + result.stderr)
                self.assertNotIn("GIDS_ANALYTICS_RESULT", result.stdout)
                self.assertNotIn("native allocate", result.stderr)

    def test_help_discloses_model_boundaries(self):
        result = self.invoke("--help")
        self.assertEqual(result.returncode, 0)
        for boundary in ("NOT libcudf", "no hardware GIDS fallback", "indices always native",
                         "All mutable", "--reference-only"):
            self.assertIn(boundary, result.stdout)


if __name__ == "__main__":
    unittest.main()
