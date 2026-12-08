"""Scaled AGILE SC'25 Figure 8 DLRM embedding/feature slice on GPU-init-Storage-sim."""
import argparse
import concurrent.futures
import csv
import hashlib
import json
import os
from pathlib import Path
import re
import signal
import struct
import subprocess
import sys
import tarfile
from io import BytesIO

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
EMU = ROOT / "gpu_emulator"
SIM = ROOT / "AccelSim2-GIDS"
sys.path.insert(0, str(ROOT / "scripts"))
from build_io_software import AGILE, verify_agile_checkout


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def extract_kernel(source, name):
    start = source.index("__global__ void " + name + "(")
    brace = source.index("{", start)
    depth = 1
    for stop in range(brace + 1, len(source)):
        if source[stop] == "{":
            depth += 1
        if source[stop] == "}":
            depth -= 1
            if not depth:
                return source[start:stop + 1]
    raise ValueError(f"unterminated kernel {name}")


def build(args):
    verify_agile_checkout(args.source)
    patch = ROOT / AGILE["simulator_patch"]
    if sha(patch) != AGILE["patch_sha256"]:
        raise ValueError("AGILE simulator patch differs from manifest")
    builddir = args.output / "build"
    builddir.mkdir(parents=True, exist_ok=True)
    stage = builddir / "upstream"
    stage.mkdir(exist_ok=True)
    archive = subprocess.check_output(["git", "-C", args.source, "archive", AGILE["commit"],
                                      "LICENSE", "include", "benchmarks/common", "driver/agile_gpu-linux-6.8.0/common"])
    with tarfile.open(fileobj=BytesIO(archive)) as archive_file:
        archive_file.extractall(stage, filter="data")
    subprocess.run(["patch", "--batch", "--fuzz=0", "-p1"], cwd=stage, input=patch.read_bytes(), check=True)
    # Use BaM's normal simulator header staging (including the pointer/index fix).
    bam_headers = EMU / "build/io_software/sim_bam/bam_include"
    subprocess.run(["make", "-C", EMU, "BUILD=build/io_software",
                    "build/io_software/sim_bam/bam_include/provenance.h"], check=True)
    flags = [args.cuda / "bin/nvcc", "-ccbin", args.cxx, "-O3", "-std=c++17",
             "-arch=compute_80", "-code=compute_80,sm_80", "--cudart", "shared"]
    paths = {
        "agile": "benchmarks/app-dlrm-criteo-async/dlrm.h",
        "agile_sync": "benchmarks/app-dlrm-criteo-sync/dlrm.h",
        "bam": "baseline/benchmarks/dlrm-criteo-bam/dlrm.h",
    }
    src = {k: subprocess.check_output(["git", "-C", args.source, "show", AGILE["commit"] + ":" + path],
                                      text=True) for k, path in paths.items()}
    for name in ("mean_embedding_kernel", "concate_kernel"):
        if extract_kernel(src["agile"], name).split() != extract_kernel(src["agile_sync"], name).split():
            raise ValueError(f"AGILE synchronous and asynchronous {name} bodies differ")
    configs = {
        "agile": ["-DDLRM_AGILE=1", "-I", HERE.parent / "graph", "-I", EMU / "agile",
                  "-I", stage / "include", "-I", stage / "benchmarks/common"],
        "bam": ["-DDLRM_AGILE=0", "-DGPU_UBENCH_SIM_DEVICE", "-I", bam_headers,
                "-I", EMU / "include"],
    }
    manifest = {"agile_commit": AGILE["commit"], "patch_sha256": sha(patch), "binaries": {},
                "driver_sha256": sha(HERE / "experiment.cu"), "files": paths}
    for stack, options in configs.items():
        directory = builddir / stack
        directory.mkdir(exist_ok=True)
        names = ["mean_embedding_kernel", "concate_kernel"]
        if stack == "agile":
            names.insert(0, "prefetch_embedding_kernel")
        header = directory / "dlrm_kernels.cuh"
        header.write_text("\n\n".join(extract_kernel(src[stack], name) for name in names) + "\n")
        transport = EMU / ("agile/sim_transport.cpp" if stack == "agile" else "src/sim_device.cu")
        binary = directory / "dlrm"
        command = [*flags, *options, "-I", directory, "-I", SIM / "gids/include", HERE / "experiment.cu",
                   transport, "-ldl", "-o", binary]
        with (directory / "build.log").open("w") as log:
            subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=True)
        manifest["binaries"][stack] = {"sha256": sha(binary), "kernels_sha256": sha(header),
                                       "compile": list(map(str, command))}
    manifest["bam_header_provenance"] = (bam_headers / "provenance.h").read_text()
    manifest["bam_build_config"] = json.loads((bam_headers.parent / "build_config.json").read_text())
    (args.output / "build.json").write_text(json.dumps(manifest, indent=2) + "\n")


def save_measurement(output, runtime, rows):
    builds = json.loads((output / "build.json").read_text())
    records = []
    for row in rows:
        stack = "bam" if row["mode"] == "bam" else "agile"
        directory = output / f"b{row['batch']}-{row['mode']}"
        binary_sha = sha(output / "build" / stack / "dlrm")
        if binary_sha != builds["binaries"][stack]["sha256"]:
            raise ValueError("binary changed since build")
        reads, byte_count = row["reads"], row["transferred_bytes"]
        # The fixture requests 4 KiB pages; BaM may add 512-byte ordering reads.
        pages, remainder = divmod(byte_count - reads * 512, 4096 - 512)
        required = {((epoch * 8 + (sample % 2) * 4 + 3 * i % 4) * row["width"] * 4) // 4096
                    for epoch in range(2) for sample in range(row["batch"]) for i in range(26)}
        if remainder or pages != len(required) or not 0 <= pages <= reads:
            raise ValueError(f"unexpected SSD traffic for {directory}")
        records.append({**row, "page_reads": pages, "ordering_reads": reads - pages,
                        "exit_code": 0, "binary_sha256": binary_sha,
                        "config_sha256": sha(directory / "gpgpusim.config"),
                        "stdout_sha256": sha(directory / "stdout.log")})
    (output / "measurement.json").write_text(json.dumps({
        "runtime_sha256": sha(runtime / "libcudart.so"), "image_sha256": sha(output / "embeddings.bin"),
        "epochs": 2, "embedding_rows": 16, "sparse_ids_per_sample": 26, "dense_features": 13,
        "cache_pages": 32, "page_bytes": 4096, "queues": 1, "depth": 64, "rows": records,
    }, indent=2) + "\n")


def measure(args, batch, mode):
    directory = args.output / f"b{batch}-{mode}"
    binary = args.output / "build" / ("bam" if mode == "bam" else "agile") / "dlrm"
    run_script = SIM / "gids/ubench/run_sim_probe.sh"
    config = SIM / "gids/configs/accelsim/canonical/a100_hbm2e_full_40ch.gpgpusim.config"
    options = "-gpgpu_max_cycle 150000000;-gpgpu_nvme_fetch_ns 900;-gpgpu_nvme_post_ns 1700"
    env = {k: v for k, v in os.environ.items() if not k.startswith("GPU_UBENCH_SSD_")}
    env.update(CUDA_INSTALL_PATH=str(args.cuda), CUDA_VISIBLE_DEVICES="", CUDA_LAUNCH_BLOCKING="0",
               GIDS_ENABLE="0", GPU_UBENCH_SSD_IMAGE=f"0={args.output / 'embeddings.bin'}:0",
               GPU_UBENCH_SSD_DATA="copy", GPU_UBENCH_SSD_PROFILE="optane", GPU_UBENCH_SSD_LAT_MODEL="sum")
    command = ["bash", run_script, args.runtime, config, directory, "-o", options, "--",
               binary, mode, str(batch), str(args.width)]
    with subprocess.Popen(command, env=env, start_new_session=True) as proc:
        try:
            status = proc.wait(timeout=args.timeout)
        except subprocess.TimeoutExpired:
            os.killpg(proc.pid, signal.SIGKILL)
            proc.wait()
            raise
        if status:
            raise subprocess.CalledProcessError(status, command)
    log = (directory / "stdout.log").read_text()
    result = re.search(r"^DLRM_RESULT mode=(\w+) batch=(\d+) width=(\d+) checked=(\d+) errors=(\d+) cycles=(\d+)$", log, re.M)
    controllers = re.findall(r"^gids_nvme_device\[[^\n]+$", log, re.M)
    if not result or result[1] != mode or int(result[2]) != batch or int(result[3]) != args.width:
        raise ValueError(f"missing DLRM result in {directory}")
    if int(result[4]) != 2 * batch * 2 * args.width or int(result[5]) or not int(result[6]):
        raise ValueError(f"DLRM output failed verification in {directory}")
    c = dict(re.findall(r"(\w+)=(\d+)", controllers[-1])) if controllers else {}
    if not c or int(c["completed"]) != int(c["reads"]) or int(c["writes"]) or not int(c["bytes"]):
        raise ValueError(f"incomplete read-only SSD workload in {directory}")
    row = dict(mode=mode, batch=batch, width=args.width, checked=int(result[4]), cycles=int(result[6]),
               reads=int(c["reads"]), transferred_bytes=int(c["bytes"]), max_inflight=int(c["max_inflight_per_queue"]))
    print(row, flush=True)
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True, help="pinned upstream AGILE git checkout")
    parser.add_argument("--output", type=Path, default=ROOT / "results/agile_sc25_20261201/dlrm")
    parser.add_argument("--runtime", type=Path, default=SIM / "gpu-simulator/build/release/gpgpu-sim")
    parser.add_argument("--cuda", type=Path, default=Path("/usr/local/cuda-12.3"))
    parser.add_argument("--cxx", default="/usr/bin/g++-11")
    parser.add_argument("--batches", nargs="+", type=int, choices=[1, 2, 16], default=[1, 2, 16])
    parser.add_argument("--width", type=int, choices=[64, 1024], default=1024)
    parser.add_argument("--jobs", type=int, default=3)
    parser.add_argument("--timeout", type=int, default=2400, help="wall-clock seconds per simulator run")
    args = parser.parse_args()
    args.output = args.output.resolve()
    args.output.mkdir(parents=True, exist_ok=True)
    build(args)
    with (args.output / "embeddings.bin").open("wb") as image:
        for row in range(16):
            for col in range(args.width):
                image.write(struct.pack("<f", ((row * 47 + col * 7) % 101 - 50) * 0.125))
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.jobs) as pool:
        futures = [pool.submit(measure, args, batch, mode) for batch in args.batches
                   for mode in ("bam", "agile_sync", "agile_async")]
        rows = [task.result() for task in futures]
    baselines = {row["batch"]: row["cycles"] for row in rows if row["mode"] == "bam"}
    for row in rows:
        row["speedup_vs_bam"] = baselines[row["batch"]] / row["cycles"]
    with (args.output / "comparison.csv").open("w") as target:
        writer = csv.DictWriter(target, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    save_measurement(args.output, args.runtime, rows)


if __name__ == "__main__":
    main()
