#!/usr/bin/env python3
"""CPU-only frontend byte-ledger tests; not global GPU allocation enforcement."""

from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest


GIDS = Path(__file__).resolve().parent.parent
HEADERS = GIDS.parent / "gpu_benchmark/benchmarks/prepare/src"


@unittest.skipUnless(shutil.which("g++"), "g++ required for capacity ledger tests")
class BamApiCapacityTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temporary = tempfile.TemporaryDirectory(prefix="gids-bam-capacity-")
        cls.addClassCleanup(cls.temporary.cleanup)
        cls.binary = Path(cls.temporary.name) / "bam_api_capacity_unit"
        command = ["g++", "-std=c++14", "-Wall", "-Wextra", "-Werror", "-pedantic",
                   "-I", str(HEADERS), str(GIDS / "tests/bam_api_capacity_unit.cc"),
                   "-o", str(cls.binary)]
        result = subprocess.run(command, capture_output=True, text=True, timeout=60)
        if result.returncode:
            raise RuntimeError("Capacity test compilation failed:\n" + result.stderr)

    def run_case(self, scenario):
        result = subprocess.run([str(self.binary), scenario], capture_output=True,
                                text=True, timeout=15)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

    def test_checked_arithmetic_and_rounding(self):
        self.run_case("arithmetic")

    def test_memory_only_counts_both_graph_states(self):
        self.run_case("memory")

    def test_mixed_separates_native_from_storage(self):
        self.run_case("mixed")

    def test_storage_inputs_count_padding_per_array(self):
        self.run_case("storage")

    def test_logical_pages_and_backing_pages_are_distinct(self):
        self.run_case("short_backing")

    def test_budget_boundary_and_zero_reserve(self):
        self.run_case("admission_boundary")

    def test_storage_functional_backing_does_not_consume_modeled_residency(self):
        self.run_case("storage_excluded_from_residency")

    def test_cache_rounding_override_and_overflow(self):
        self.run_case("cache_configuration")

    def test_cache_mismatch_and_invalid_budget_fail_closed(self):
        self.run_case("invalid_budget")

    def test_mutable_storage_empty_and_duplicate_arrays_rejected(self):
        self.run_case("invalid_array")

    def test_overflow_does_not_leave_partial_ledger(self):
        self.run_case("overflow_is_transactional")

    def test_no_budget_is_not_a_capacity_admission(self):
        self.run_case("unconfigured")


if __name__ == "__main__":
    unittest.main()
