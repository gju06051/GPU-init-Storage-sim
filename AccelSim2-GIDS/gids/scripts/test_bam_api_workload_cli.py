"""CPU-only fail-closed CLI checks for the compiled BaM API workload proxy.

Only --help and invalid invocations are executed. No CUDA allocation, kernel,
simulated timing, or hardware storage behavior is exercised by these tests.
"""

import os
from pathlib import Path
import subprocess
import unittest


WORKSPACE = Path(__file__).resolve().parents[2]
BINARY = WORKSPACE / "gpu_benchmark/benchmarks/prepare/bin/gids_bam_api_workloads"


@unittest.skipUnless(BINARY.is_file(), "build gids_bam_api_workloads before its CLI tests")
class BamApiWorkloadCliTests(unittest.TestCase):
    def run_cli(self, *arguments):
        environment = os.environ.copy()
        # Never run an inherited simulator preload or expose real GPUs. CUDA's
        # shared runtime may load, but the tested CLI paths must exit before any
        # CUDA allocation or API registry call.
        environment.pop("LD_PRELOAD", None)
        environment["CUDA_VISIBLE_DEVICES"] = ""
        environment.pop("GIDS_STORAGE_API_MODE", None)
        for key in list(environment):
            if key.startswith("GIDS_"):
                environment.pop(key)
        environment["GIDS_CACHE_CAPACITY_BYTES"] = "1048576"
        environment["GIDS_CACHE_PAGE_SIZE"] = "4096"
        cuda_root = Path(environment.get("CUDA_INSTALL_PATH", "/usr/local/cuda-12.3"))
        if (cuda_root / "lib64").is_dir():
            environment["LD_LIBRARY_PATH"] = str(cuda_root / "lib64")
        result = subprocess.run([str(BINARY), *arguments], capture_output=True,
                                text=True, timeout=15, env=environment)
        self.assertNotIn("GIDS_API_WORKLOAD_RESULT", result.stdout)
        return result

    def rejected(self, arguments, diagnostic):
        result = self.run_cli(*arguments)
        self.assertEqual(result.returncode, 2, result.stdout + result.stderr)
        self.assertIn(diagnostic, result.stderr)
        self.assertNotIn("allocation", result.stderr)

    def test_help_documents_readonly_mapping_boundary(self):
        result = self.run_cli("--help")
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        for text in ("vector_add", "sequential_read", "random_read", "bfs", "cc",
                     "--storage-arrays", "reverse_mixed", "row_offsets,col_indices",
                     "All mutable outputs/state remain native", "convergence cap"):
            self.assertIn(text, result.stdout)

    def test_duplicate_options_are_rejected(self):
        for arguments in (("--workload", "cc", "--workload", "bfs"),
                          ("--placement", "memory", "--placement", "storage"),
                          ("--seed", "1", "--seed", "2")):
            with self.subTest(arguments=arguments):
                self.rejected(arguments, "duplicate option")

    def test_placement_and_custom_arrays_are_mutually_exclusive(self):
        for arguments in (("--placement", "mixed", "--storage-arrays", "values_a"),
                          ("--storage-arrays", "none", "--placement", "memory")):
            with self.subTest(arguments=arguments):
                self.rejected(arguments, "mutually exclusive")

    def test_unknown_workload_placement_and_option_are_rejected(self):
        for arguments, diagnostic in (
                (("--workload", "pagerank"), "unsupported workload"),
                (("--placement", "managed"), "unsupported placement"),
                (("--not-an-option", "1"), "unknown option")):
            with self.subTest(arguments=arguments):
                self.rejected(arguments, diagnostic)

    def test_missing_value_is_rejected(self):
        self.rejected(("--elements",), "missing value")

    def test_malformed_numbers_are_rejected(self):
        for text in ("", "-1", "+1", "1.5", "0x20", " 32", "32 ", "abc"):
            with self.subTest(text=text):
                self.rejected(("--elements", text), "unsigned decimal integer")

    def test_zero_sizes_and_iteration_caps_are_rejected(self):
        for option in ("--elements", "--vertices", "--degree", "--iterations"):
            with self.subTest(option=option):
                self.rejected((option, "0"), "must be in [1, UINT_MAX]")

    def test_integer_and_resource_overflow_are_rejected(self):
        for arguments, diagnostic in (
                (("--seed", "18446744073709551616"), "out of range"),
                (("--elements", "4294967296"), "must be in [1, UINT_MAX]"),
                (("--elements", "16777217"), "limits:"),
                (("--vertices", "3"), "limits:"),
                (("--vertices", "1048577"), "limits:"),
                (("--degree", "65"), "limits:"),
                (("--iterations", "1048577"), "limits:"),
                (("--vertices", "1048576", "--degree", "64"), "limits:")):
            with self.subTest(arguments=arguments):
                self.rejected(arguments, diagnostic)

    def test_mutable_arrays_cannot_be_mapped_to_storage(self):
        for workload, name in (("vector_add", "output"), ("bfs", "frontier"),
                               ("bfs", "visited"), ("bfs", "state_current"),
                               ("cc", "labels"), ("cc", "state_next")):
            with self.subTest(workload=workload, name=name):
                self.rejected(("--workload", workload, "--storage-arrays", name),
                              "unknown or mutable storage array")

    def test_unknown_cross_workload_and_empty_csv_names_are_rejected(self):
        for workload, names in (("vector_add", "values"), ("bfs", "indices"),
                                ("random_read", "row_offsets"),
                                ("vector_add", "values_a,"),
                                ("vector_add", "values_a,,values_b"),
                                ("vector_add", "values_a, values_b")):
            with self.subTest(workload=workload, names=names):
                self.rejected(("--workload", workload, "--storage-arrays", names),
                              "unknown or mutable storage array")

    def test_duplicate_array_mapping_is_rejected(self):
        self.rejected(("--storage-arrays", "values_a,values_a"), "duplicate storage array")

    def test_budget_flags_are_all_or_none_and_zero_reserve_is_valid(self):
        flags = ("--hbm-budget-bytes", "--cache-bytes", "--reserved-hbm-bytes")
        for selected in ((flags[0],), (flags[1],), (flags[2],), flags[:2], flags[1:], flags[::2]):
            arguments = tuple(value for flag in selected for value in (flag, "1048576"))
            with self.subTest(selected=selected):
                self.rejected(arguments, "must be supplied together")
        for bad in ("-1", "1.5", "18446744073709551616"):
            result = self.run_cli("--hbm-budget-bytes", bad, "--cache-bytes", "1048576", "--reserved-hbm-bytes", "0")
            self.assertEqual(result.returncode, 2, result.stderr)

    def test_budget_exceeded_before_any_cuda_allocation(self):
        # Native vector_add has three arrays of128 uint64 values (3072B).
        # The normal1MiB mechanism cache remains fixed; only admission varies.
        result = self.run_cli("--workload", "vector_add", "--placement", "memory", "--elements", "128",
                              "--hbm-budget-bytes", str(1048576 + 3072 - 1),
                              "--cache-bytes", "1048576", "--reserved-hbm-bytes", "0")
        self.assertEqual(result.returncode, 2, result.stderr)
        self.assertIn("HBM frontend budget exceeded before CUDA allocation", result.stderr)
        self.assertIn("required=1051648", result.stderr)
        self.assertNotIn("CUDA error", result.stderr)

    def test_declared_cache_cannot_understate_effective_slot_capacity(self):
        result = self.run_cli("--hbm-budget-bytes", "1073741824", "--cache-bytes", "8192",
                              "--reserved-hbm-bytes", "0")
        self.assertEqual(result.returncode, 2, result.stderr)
        self.assertIn("differs from effective GIDS cache-slot capacity", result.stderr)


if __name__ == "__main__":
    unittest.main()
