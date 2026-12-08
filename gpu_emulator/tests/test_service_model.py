"""Compile and test the actual host/device service arithmetic without CUDA."""
import os
from pathlib import Path
import shutil
import subprocess

import pytest

from conftest import ROOT


@pytest.fixture(scope="module")
def service_test(tmp_path_factory):
    compiler = shutil.which("g++") or shutil.which("clang++")
    if not compiler:
        pytest.skip("host C++ compiler is unavailable")
    binary = tmp_path_factory.mktemp("service") / "test"
    subprocess.run([compiler, "-std=c++17", "-O2", "-Wall", "-Wextra", "-Werror",
                    "-I" + str(Path(ROOT) / "include"), "-I" + str(Path(ROOT) / "bam_emu"),
                    str(Path(ROOT) / "tests/emu_service_test.cc"), "-o", str(binary)], check=True)
    return binary


@pytest.mark.parametrize("mode", ["schedule", "config", "env", "requests", "images"])
def test_service_envelope(service_test, mode, tmp_path):
    env = {k: v for k, v in os.environ.items() if not k.startswith("GPU_UBENCH_")}
    if mode == "env":
        env.update(GPU_UBENCH_SSD_WRITE_LAT_NS="90000", GPU_UBENCH_SSD_WRITE_MIOPS="0.25",
                   GPU_UBENCH_SSD_WRITE_PS_PER_BYTE="0")
    subprocess.run([str(service_test), mode, str(tmp_path / "image")], env=env, check=True, timeout=10)


@pytest.mark.parametrize("key,value", [
    ("LAT_NS", "junk"), ("LAT_NS", "-1"), ("MIOPS", "nan"), ("MIOPS", "-1"), ("MIOPS", "3junk"),
    ("PS_PER_BYTE", "18446744073709551614"), ("WRITE_PS_PER_BYTE", "18446744073709551614"),
    ("LBA", "0"), ("LBA", "513"), ("LBA", "4294967808"), ("QUEUES", "0"), ("QUEUES", "65536"),
    ("CAPACITY", "0"), ("CAPACITY", "513"), ("CAPACITY", "9999999999999999999999"),
])
def test_invalid_environment_is_rejected(service_test, key, value):
    env = {k: v for k, v in os.environ.items() if not k.startswith("GPU_UBENCH_")}
    env["GPU_UBENCH_SSD_" + key] = value
    subprocess.run([str(service_test), "reject_env"], env=env, check=True, timeout=10)
