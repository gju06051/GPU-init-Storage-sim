"""Compile and exercise the NVMe controller with synthetic queues, CPU-only."""
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

GIDS = Path(__file__).resolve().parents[1]
CORE = GIDS.parent / "gpu-simulator/gpgpu-sim/src/gpgpu-sim"
CUDA = Path(os.environ.get("CUDA_INSTALL_PATH", "/usr/local/cuda-12.3"))


class EmulatedNvmeWorkers(unittest.TestCase):
    @unittest.skipUnless(shutil.which("g++") and (CUDA / "include/vector_types.h").exists(),
                         "C++ compiler and CUDA headers required")
    def test_shared_workers_and_default_device(self):
        with tempfile.TemporaryDirectory() as tmp:
            driver = Path(tmp) / "worker_test"
            subprocess.run(["g++", "-std=c++17", "-I" + str(CORE), "-I" + str(CUDA / "include"),
                            str(GIDS / "tests/nvme_emu_workers_unit.cc"),
                            str(CORE / "gids_nvme_device.cc"), "-o", str(driver)], check=True)
            subprocess.run([str(driver)], check=True, timeout=10)


if __name__ == "__main__":
    unittest.main()
