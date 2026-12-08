#!/usr/bin/env python3
"""Compile/run the actual v2 header contracts, not a Python reimplementation."""

from pathlib import Path
import resource
import shutil
import subprocess
import tempfile
import unittest


GIDS = Path(__file__).resolve().parent.parent
CORE = GIDS.parent / "gpu-simulator/gpgpu-sim/src/gpgpu-sim"


def no_core_dump():
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))


@unittest.skipUnless(shutil.which("g++"), "g++ required for compiled v2 contract tests")
class CompiledV2ModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temporary = tempfile.TemporaryDirectory(prefix="gids-v2-model-unit-")
        cls.binary = Path(cls.temporary.name) / "v2_model_unit"
        subprocess.run(["g++", "-std=c++11", "-Wall", "-Wextra", "-Werror", "-pedantic",
                        "-I", str(CORE), str(GIDS / "tests/v2_model_unit.cc"),
                        "-o", str(cls.binary)], check=True, capture_output=True, text=True)

    @classmethod
    def tearDownClass(cls):
        cls.temporary.cleanup()

    def test_actual_header_out_of_order_traffic_and_address_exclusion(self):
        result = subprocess.run([str(self.binary)], capture_output=True, text=True,
                                preexec_fn=no_core_dump)
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_actual_header_rejects_duplicate_or_wrong_completions(self):
        for mode in ("duplicate_completion", "excess_completion_bytes", "wrong_release_owner",
                     "null_owner", "duplicate_release"):
            with self.subTest(mode=mode):
                result = subprocess.run([str(self.binary), mode], capture_output=True,
                                        text=True, preexec_fn=no_core_dump)
                self.assertLess(result.returncode, 0, "expected assertion signal for " + mode)
                self.assertIn("Assertion", result.stderr)


if __name__ == "__main__":
    unittest.main()
