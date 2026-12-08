#!/usr/bin/env python3
"""Build a selected component from this checkout or a source archive."""
import argparse
import os
from pathlib import Path
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
FRAMEWORK = ROOT / "AccelSim2-GIDS"
PYBIND = FRAMEWORK / "gpu-simulator/extern/pybind11"
PYBIND_REV = "5e9611aacc0bdd2054aa36800055014ebcd8e805"


def run(*args, **kwargs):
    print("+", " ".join(map(str, args)), flush=True)
    subprocess.run(list(map(str, args)), cwd=ROOT, check=True, **kwargs)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("component", choices=("simulator", "emulator", "io-software", "tools", "native", "docs"))
    p.add_argument("--software-mode", choices=("bam", "agile"), help="GPU I/O stack to build for io-software")
    p.add_argument("--agile-source", type=Path, help="offline Git checkout of the pinned AGILE revision")
    p.add_argument("--cuda", type=Path, help="CUDA toolkit root; otherwise CUDA_INSTALL_PATH or nvcc on PATH")
    p.add_argument("--jobs", type=int, default=4)
    p.add_argument("--arch", default="80", help="emulator CUDA architecture (default: A100 sm_80)")
    p.add_argument("--legacy-backend", action="store_true",
                   help="also build the retired BaM shim and tools for historical reproduction")
    p.add_argument("--check", action="store_true", help="report prerequisites without installing or building")
    a = p.parse_args()
    if a.legacy_backend and a.component != "simulator":
        p.error("--legacy-backend only applies to simulator")
    if a.component == "io-software" and not a.software_mode:
        p.error("io-software requires --software-mode bam or --software-mode agile")
    if a.software_mode and a.component != "io-software":
        p.error("--software-mode only applies to io-software")
    if a.agile_source and a.software_mode != "agile":
        p.error("--agile-source requires --software-mode agile")
    if a.jobs < 1:
        p.error("--jobs must be positive")
    required = {"simulator": ["git", "cmake", "make", "g++", "bison", "flex", "patch"],
                "emulator": ["make", "g++", "patch"], "tools": ["cmake", "g++"],
                "io-software": ["git", "tar", "g++", "patch"] if a.software_mode == "agile"
                               else ["make", "g++", "patch"],
                "native": [], "docs": []}[a.component]
    missing = [x for x in required if not shutil.which(x)]
    cuda = a.cuda or (Path(os.environ["CUDA_INSTALL_PATH"]) if os.environ.get("CUDA_INSTALL_PATH") else None)
    if cuda is None and shutil.which("nvcc"):
        cuda = Path(shutil.which("nvcc")).resolve().parent.parent
    if a.component in ("simulator", "emulator", "io-software") and (cuda is None or not (cuda / "bin/nvcc").is_file()):
        missing.append("CUDA toolkit (--cuda /path/to/cuda)")
    if missing:
        p.exit(1, "Missing prerequisites: " + ", ".join(missing) + "\nSee docs/getting-started/README.md.\n")
    if a.check:
        if a.agile_source:
            from build_io_software import verify_agile_checkout
            verify_agile_checkout(a.agile_source)
        print("Tool prerequisites found.")
        if a.component == "simulator":
            print("pybind11:", "present" if (PYBIND / "CMakeLists.txt").is_file() else "will fetch pinned commit " + PYBIND_REV)
        return
    env = os.environ.copy()
    if cuda:
        cuda = cuda.resolve()
        env.update(CUDA_INSTALL_PATH=str(cuda), NVCC=str(cuda / "bin/nvcc"))
        env["PATH"] = str(cuda / "bin") + os.pathsep + env.get("PATH", "")
    if a.component == "simulator":
        if not (PYBIND / "CMakeLists.txt").is_file():
            if PYBIND.exists():
                p.error(f"incomplete dependency directory: {PYBIND}; move it aside before retrying")
            PYBIND.parent.mkdir(parents=True, exist_ok=True)
            run("git", "clone", "--no-checkout", "https://github.com/pybind/pybind11.git", PYBIND)
            run("git", "-C", PYBIND, "checkout", "--detach", PYBIND_REV)
        if (PYBIND / ".git").exists():
            actual = subprocess.check_output(["git", "-C", str(PYBIND), "rev-parse", "HEAD"], text=True).strip()
            if actual != PYBIND_REV:
                p.error(f"pybind11 is {actual}; expected {PYBIND_REV}; existing dependency was not changed")
        else:
            p.error("pybind11 must retain its Git metadata to verify the pinned dependency")
        run(FRAMEWORK / "gids/scripts/build_runtime_artifacts.sh", "--jobs", a.jobs, "--cuda", cuda,
            *([] if a.legacy_backend else ["--skip-gids-tools"]), env=env)
        sim_build = ROOT / "gpu_emulator/build/sim"
        run("make", "-C", ROOT / "gpu_emulator", f"BUILD={sim_build}", "-j", a.jobs, "simbam", env=env)
        if a.legacy_backend:
            run("make", "-C", FRAMEWORK / "gpu_benchmark/benchmarks/prepare", "-j", a.jobs,
                "bam_compat", "bam_compat_inputs", env=env)
    elif a.component == "io-software":
        if a.software_mode == "bam":
            run("make", "-C", ROOT / "gpu_emulator", "BUILD=build/io_software", "-j", a.jobs,
                "build/io_software/bam/page_read", env=env)
        else:
            from build_io_software import build_agile
            build_agile(cuda / "bin/nvcc", a.agile_source)
    elif a.component == "emulator":
        run("make", "-C", ROOT / "gpu_emulator", f"ARCHS={a.arch}", "-j", a.jobs, "all", "bam", env=env)
    elif a.component == "tools":
        env["JOBS"] = str(a.jobs)
        run(FRAMEWORK / "gids/scripts/build_gids_tools.sh", env=env)
    elif a.component == "native":
        run("bash", ROOT / "benchmarks/scripts/setup_native.sh", env=env)
    else:
        venv = ROOT / ".venvs/docs"
        run(sys.executable, "-m", "venv", venv)
        run(venv / "bin/python", "-m", "pip", "install", "-r", ROOT / "docs/requirements.txt",
            "-r", ROOT / "requirements-dev.txt")
        print("Run .venvs/docs/bin/python scripts/check_release.py")


if __name__ == "__main__":
    main()
