"""Exercise the simulated interconnect with persistently contending inputs."""
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

GIDS = Path(__file__).resolve().parents[1]
CORE = GIDS.parent / "gpu-simulator/gpgpu-sim/src/gpgpu-sim"
CUDA = Path(os.environ.get("CUDA_INSTALL_PATH", "/usr/local/cuda-12.3"))


class IslipFairness(unittest.TestCase):
    @unittest.skipUnless(shutil.which("g++") and (CUDA / "include/vector_types.h").exists(),
                         "C++ compiler and CUDA headers required")
    def test_rotating_grants(self):
        with tempfile.TemporaryDirectory() as tmp:
            driver = Path(tmp) / "router_test"
            subprocess.run(["g++", "-std=c++17", "-I" + str(CORE), "-I" + str(CUDA / "include"),
                            str(GIDS / "tests/islip_fairness_unit.cc"),
                            str(CORE / "local_interconnect.cc"), "-o", str(driver)], check=True)
            subprocess.run([driver], check=True)


if __name__ == "__main__":
    unittest.main()
