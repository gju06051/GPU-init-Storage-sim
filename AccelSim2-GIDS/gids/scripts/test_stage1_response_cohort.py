#!/usr/bin/env python3
"""Compile the actual response-cohort/index headers and compare reference edges."""
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

GIDS = Path(__file__).resolve().parent.parent
CORE = GIDS.parent / "gpu-simulator/gpgpu-sim/src/gpgpu-sim"


@unittest.skipUnless(shutil.which("g++"), "g++ required")
class ResponseCohortTests(unittest.TestCase):
    def test_reference_edges_across_response_order_capacity_and_arrivals(self):
        with tempfile.TemporaryDirectory(prefix="gids-response-cohort-") as temp:
            binary = Path(temp) / "response_cohort_unit"
            subprocess.run(
                ["g++", "-std=c++11", "-Wall", "-Wextra", "-Werror", "-pedantic",
                 "-I", str(CORE), str(GIDS / "tests/response_cohort_unit.cc"),
                 "-o", str(binary)], check=True, capture_output=True, text=True)
            result = subprocess.run([str(binary)], capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stderr)


if __name__ == "__main__":
    unittest.main()
