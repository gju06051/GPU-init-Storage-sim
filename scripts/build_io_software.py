"""Build the simulator's AGILE page-read workload from pinned upstream sources."""
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shlex
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[1]
EMU = ROOT / "gpu_emulator"
AGILE = json.loads((ROOT / "third_party/dependencies.json").read_text())["agile"]


def verify_agile_checkout(source, ref="HEAD"):
    try:
        revision = subprocess.check_output(
            ["git", "-C", source, "rev-parse", "--verify", ref + "^{commit}"], text=True
        ).strip()
    except subprocess.CalledProcessError:
        raise SystemExit(f"Could not verify the AGILE Git revision in {source}") from None
    if revision != AGILE["commit"]:
        raise SystemExit(f"AGILE revision is {revision}, expected {AGILE['commit']}")


def build_agile(nvcc, source):
    patch = (ROOT / AGILE["simulator_patch"]).read_bytes()
    patch_sha = hashlib.sha256(patch).hexdigest()
    if patch_sha != AGILE["patch_sha256"]:
        raise SystemExit("AGILE simulator patch differs from third_party/dependencies.json")

    output = EMU / "build/io_software/agile"
    output.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".build-", dir=output) as tmp:
        stage = Path(tmp)
        if source is None:
            source = stage / "upstream.git"
            subprocess.run(["git", "init", "--quiet", "--bare", source], check=True)
            subprocess.run(["git", "-C", source, "fetch", "--depth=1", "--no-tags",
                            AGILE["url"], AGILE["commit"]], check=True)
            verify_agile_checkout(source, "FETCH_HEAD")
        else:
            verify_agile_checkout(source)

        # Archive committed files, including the two driver headers linked by include/.
        # An offline checkout may contain uncommitted experiments.
        archive = subprocess.check_output([
            "git", "-C", source, "archive", "--format=tar", AGILE["commit"],
            "LICENSE", "include", "benchmarks/common", "driver/agile_gpu-linux-6.8.0/common",
            "driver/agile_nvme_driver/common",
        ])
        subprocess.run(["tar", "-xf", "-", "-C", stage], input=archive, check=True)
        subprocess.run(["patch", "--batch", "--fuzz=0", "-p1"], cwd=stage, input=patch, check=True)

        # Match the BaM page_read target's A100, optimizer and host compiler settings.
        default_host = next((path for path in ("/usr/bin/g++-12", "/usr/bin/g++-11") if Path(path).is_file()), "")
        host = os.environ.get("HOST_CXX", default_host)
        flags = []
        if host:
            flags.extend(["-ccbin", host])
        nvcc_flags = shlex.split(os.environ.get("NVCCFLAGS", "-O3 -std=c++17 -lineinfo"))
        flags.extend(flag for flag in nvcc_flags if flag != "-lineinfo")
        flags.extend(["-arch=compute_80", "-code=compute_80,sm_80", "--cudart", "shared"])
        binary = stage / "page_read"
        subprocess.run([nvcc, *flags, "-I", "include", "-I", "benchmarks/common",
                        "-I", ROOT / "AccelSim2-GIDS/gids/include", "-I", EMU / "io_software",
                        EMU / "agile/page_read.cu", EMU / "agile/sim_transport.cpp",
                        "-ldl", "-o", binary.name], cwd=stage, check=True)
        record = {
            "upstream_commit": AGILE["commit"],
            "patch_sha256": patch_sha,
            "binary_sha256": hashlib.sha256(binary.read_bytes()).hexdigest(),
            "nvcc": str(nvcc),
            "nvcc_version": subprocess.check_output([nvcc, "--version"], text=True).strip(),
            "nvcc_flags": flags,
            "host_cxx": host or "nvcc default",
        }
        metadata = stage / "page_read.build.json"
        metadata.write_text(json.dumps(record, indent=2) + "\n")
        # Publish only completed builds and serialize concurrent publishers.
        with (output / ".build.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            (stage / "LICENSE").replace(output / "AGILE.LICENSE")
            binary.replace(output / binary.name)
            metadata.replace(output / metadata.name)
        print(f"Built {output / binary.name}")
