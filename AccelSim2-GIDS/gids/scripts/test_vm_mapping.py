#!/usr/bin/env python3
"""Run mapping regressions against a built simulator runtime, without a GPU.

VM_TEST_BUILD selects the directory containing libcudart.so; by default use
this worktree's release build. CUDA_INSTALL_PATH selects CUDA headers.
"""
import os
from pathlib import Path
import resource
import subprocess
import tempfile
import unittest

GIDS = Path(__file__).resolve().parents[1]
CORE = GIDS.parent / "gpu-simulator/gpgpu-sim/src/gpgpu-sim"
BUILD = Path(os.environ.get("VM_TEST_BUILD", GIDS.parent / "gpu-simulator/build/release/gpgpu-sim")).resolve()
CUDA = Path(os.environ.get("CUDA_INSTALL_PATH", "/usr/local/cuda-12.3"))


def no_core_dump():
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))


class MappingRegressionTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not (BUILD / "libcudart.so").is_file():
            raise RuntimeError(f"Build the simulator runtime first: {BUILD}")
        cls.tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.tmp.cleanup)
        cls.driver = Path(cls.tmp.name) / "vm_mapping_test"
        subprocess.run(["g++", "-std=c++17", "-I" + str(CORE), "-I" + str(CUDA / "include"),
                        str(GIDS / "tests/vm_mapping_test.cc"), "-L" + str(BUILD),
                        "-Wl,-rpath," + str(BUILD), "-lcudart", "-o", str(cls.driver)], check=True)

    def run_case(self, name):
        return subprocess.run([str(self.driver), name], capture_output=True, text=True,
                              timeout=5, preexec_fn=no_core_dump,
                              env=dict(os.environ, LD_LIBRARY_PATH=str(BUILD)))

    def test_valid_mapping_and_existing_selftests(self):
        for case in ("selftest", "ranges", "collision", "last-free", "numeric-mode", "topology-clipping",
                     "large-sm-group", "ideal-queue", "same-cycle-lru", "untouched-owner", "wide-64k"):
            with self.subTest(case=case):
                result = self.run_case(case)
                self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

    def test_exhaustion_fails_promptly(self):
        for case in ("exhaust", "exhaust-chunk", "exhaust-page"):
            with self.subTest(case=case):
                result = self.run_case(case)
                self.assertNotEqual(result.returncode, 0)
                self.assertIn("physical frame capacity exhausted", result.stderr)

    def test_raw_identity_mapping_cannot_be_relocated(self):
        result = self.run_case("identity-alias")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("must not alias physical frames", result.stderr)

    def test_identity_mapping_cannot_retarget_existing_translation(self):
        result = self.run_case("identity-retarget")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("already translated", result.stderr)

    def test_unsupported_addresses_fail_without_aliasing(self):
        for case in ("wide-pte", "wide-identity", "outside-va-format", "raw-namespace-overlap"):
            with self.subTest(case=case):
                result = self.run_case(case)
                self.assertNotEqual(result.returncode, 0)
                self.assertIn("GPU VM configuration error", result.stderr)

    def test_overflowing_ranges_are_rejected(self):
        for case in ("range-overflow", "rounding-overflow", "identity-overflow", "identity-pa-overflow"):
            with self.subTest(case=case):
                result = self.run_case(case)
                self.assertNotEqual(result.returncode, 0)
                self.assertIn("range", result.stderr)

    def test_malformed_config_is_rejected(self):
        for case in ("empty-mode", "negative-tpcs", "overflow-tpcs", "huge-tpcs"):
            with self.subTest(case=case):
                result = self.run_case(case)
                self.assertNotEqual(result.returncode, 0)
                self.assertIn("GPU VM configuration error", result.stderr)


if __name__ == "__main__":
    unittest.main()
