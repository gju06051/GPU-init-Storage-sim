"""Measure the effect of AGILE's device logger on the scale-7 Kronecker SpMV."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import re
import subprocess
import threading
from types import SimpleNamespace

from graph import run as graph


# The regular simulator host adapter expects ENABLE_LOGGING=0. Connect the
# upstream device symbol to a zeroed logger, as the author's host does. All
# allocation, pointer verification and readback occur outside measured kernels.
LOGGER_SETUP = """
#if ENABLE_LOGGING
    AgileLogger* device_logger = nullptr;
    check(cudaMalloc(&device_logger, sizeof(AgileLogger)));
    if (!device_logger) throw std::runtime_error("null AGILE device logger");
    check(cudaMemset(device_logger, 0, sizeof(AgileLogger)));
    check(cudaMemcpyToSymbol(logger, &device_logger, sizeof(device_logger)));
    AgileLogger* linked_logger = nullptr;
    check(cudaMemcpyFromSymbol(&linked_logger, logger, sizeof(linked_logger)));
    if (linked_logger != device_logger) throw std::runtime_error("logger pointer mismatch");
    AgileLogger initial{};
    check(cudaMemcpy(&initial, device_logger, sizeof(initial), cudaMemcpyDeviceToHost));
    if (initial.gpu_cache_hit || initial.gpu_cache_miss || initial.issued_read)
        throw std::runtime_error("logger counters did not start at zero");
#endif
"""
LOGGER_REPORT = r"""
#if ENABLE_LOGGING
        AgileLogger counts{};
        check(cudaMemcpy(&counts, device_logger, sizeof(counts), cudaMemcpyDeviceToHost));
        std::printf("AGILE_COUNTER pass=%u hit=%u miss=%u issued=%u finished=%u\n",
                    pass, counts.gpu_cache_hit, counts.gpu_cache_miss,
                    counts.issued_read, counts.finished_read);
#endif
"""


def add_host_logger(source):
    setup = "    unsigned* done = upload(std::vector<unsigned>{0});"
    report = "        passed = passed && !mismatches && norm_ok;"
    if source.count(setup) != 1 or source.count(report) != 1:
        raise ValueError("SpMV host wrapper changed; verify the logger instrumentation sites")
    return source.replace(setup, setup + LOGGER_SETUP).replace(report, LOGGER_REPORT + report)


def inspect_ptx(binary, nvcc):
    ptx = subprocess.check_output([nvcc.with_name("cuobjdump"), "--dump-ptx", binary], text=True)
    # CUDA embeds the source-level name in the mangled kernel symbol.
    kernels = list(re.finditer(r"^(?:\.visible )?\.entry \S*agile_spmv\S*\(", ptx, re.M))
    if len(kernels) != 1:
        raise ValueError(f"expected one agile_spmv PTX kernel, found {len(kernels)}")
    kernel = ptx[kernels[0].start() :]
    kernel = re.split(r"^(?:\.visible )?\.(?:entry|func)\s", kernel[1:], maxsplit=1, flags=re.M)[0]
    return {
        "atom_or_red_sites": len(re.findall(r"^\s*(?:@!?%\w+\s+)?(?:atom|red)\.", kernel, re.M)),
        "logger_symbol_load_sites": len(
            re.findall(r"^\s*ld\.global\.u64\s+[^\n]*\[logger\]", kernel, re.M)
        ),
    }


def run_variant(name, state, out, src, staged, manifest, fixture, sim, config):
    work = out / name
    work.mkdir(exist_ok=True)
    binary = work / "spmv"
    cmd = list(manifest["command"])
    cmd[cmd.index(str(graph.HERE / "spmv.cu"))] = str(src)
    # Both builds use this host source and otherwise identical original flags.
    cmd[1:1] = [f"-DENABLE_LOGGING={state}", "-I", str(graph.HERE)]
    cmd[-1] = str(binary)
    with (work / "build.log").open("w") as log:
        subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, check=True)
    ptx = inspect_ptx(binary, Path(cmd[0]))
    if bool(ptx["logger_symbol_load_sites"]) != bool(state):
        raise ValueError(f"{name} logger symbol loads do not match build flags: {ptx}")
    (work / "build.json").write_text(
        json.dumps(
            {
                "command": cmd,
                "binary_sha256": graph.sha(binary),
                "ptx": ptx,
                "kernel_sha256": graph.sha(staged / "figure11_kernel.cuh"),
                "source_sha256": graph.sha(src),
                "upstream": manifest["upstream"],
            },
            indent=2,
        )
        + "\n"
    )
    args = SimpleNamespace(
        dest=work, timeout=1800, kind="spmv", thread_counts={"agile": 32}, sim=sim, config=config
    )
    result = graph.execute(args, "agile", fixture, binary, threading.Event())
    return result, ptx


def read_counters(log, record):
    values = []
    for line in log.read_text().splitlines():
        if line.startswith("AGILE_COUNTER "):
            values.append({k: int(v) for k, v in re.findall(r"(\w+)=(\d+)", line)})
    reads = record["cold_nvme"]["reads"]
    if len(values) != 3 or [c["pass"] for c in values] != [0, 1, 2]:
        raise ValueError(f"missing logger readback: {values}")
    if not all(c["issued"] == c["finished"] == reads and c["miss"] and c["hit"] for c in values):
        raise ValueError(f"logger readback disagrees with storage counters: {values}")
    if not all(b["hit"] > a["hit"] and a["miss"] == b["miss"] for a, b in zip(values, values[1:])):
        raise ValueError(f"unexpected warm-cache counters: {values}")
    return values


def ratios(bam, agile, raw):
    bc, bw = bam["cycles"][:2]
    ac, aw = agile["cycles"][:2]
    return {
        "bam_cycles": [bc, bw],
        "agile_cycles": [ac, aw],
        "raw_cycles": raw,
        "cold_speedup": bc / ac,
        "warm_speedup": bw / aw,
        "cache_segment_ratio": (bw - raw) / (aw - raw),
        "io_segment_ratio": (bc - bw) / (ac - aw),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--runs",
        required=True,
        type=Path,
        help="campaign root containing graph/release_spmv and graph/bam_stats_on",
    )
    parser.add_argument("--bam-on", type=Path, help="alternate BaM counters-on summary.json")
    parser.add_argument("--out", type=Path, help="output directory; defaults to RUNS/agile_logging_on")
    parser.add_argument(
        "--sim", type=Path, default=graph.ROOT / "AccelSim2-GIDS/gpu-simulator/build/release/gpgpu-sim"
    )
    opts = parser.parse_args()
    runs = opts.runs.resolve()
    base = runs / "graph/release_spmv"
    out = opts.out.resolve() if opts.out else runs / "agile_logging_on"
    out.mkdir(parents=True, exist_ok=True)
    bam_path = opts.bam_on or runs / "graph/bam_stats_on/summary.json"
    reference = {
        r["mode"]: r
        for r in json.loads((base / "summary.json").read_text())
        if r["dataset"] == "kronecker"
    }
    (bam,) = [
        r for r in json.loads(bam_path.read_text()) if r["dataset"] == "kronecker" and r["mode"] == "bam"
    ]
    fixture = runs / "graph/kronecker/ssd.img"
    staged = base / "build/agile"
    manifest = json.loads((staged / "build.json").read_text())
    if graph.sha(staged / "figure11_kernel.cuh") != manifest["kernel_sha256"]:
        raise ValueError("staged application kernel does not match baseline")
    src = out / "spmv.cu"
    src.write_text(add_host_logger((graph.HERE / "spmv.cu").read_text()))
    sim = opts.sim.resolve()
    config = (
        graph.ROOT
        / "AccelSim2-GIDS/gids/configs/accelsim/canonical/a100_hbm2e_full_40ch.gpgpusim.config"
    )
    with ThreadPoolExecutor(max_workers=2) as pool:
        jobs = [
            pool.submit(run_variant, name, state, out, src, staged, manifest, fixture, sim, config)
            for name, state in [("off", 0), ("on", 1)]
        ]
        (off, ptx_off), (on, ptx_on) = [job.result() for job in jobs]
    for r in (off, on, reference["bam"], reference["raw"], bam):
        for field in ["image_sha256", "runtime_sha256", "effective_config_sha256"]:
            if r[field] != reference["agile"][field]:
                raise ValueError(f'mismatched {field} for {r["mode"]}')
    if ptx_off["atom_or_red_sites"] >= ptx_on["atom_or_red_sites"]:
        raise ValueError("logging on did not increase static PTX atomic/reduction sites")
    if off["cold_nvme"] != on["cold_nvme"] or bam["cold_nvme"] != reference["bam"]["cold_nvme"]:
        raise ValueError("counter setting changed cold storage traffic")
    counts = read_counters(out / "on/runs/kronecker/agile/stdout.log", on)
    raw = reference["raw"]["cycles"][0]
    paired = {"off": ratios(reference["bam"], off, raw), "on": ratios(bam, on, raw)}
    report = {
        "agile_off": off,
        "agile_on": on,
        "cold_warm_cycles_canonical_agile": reference["agile"]["cycles"][:2],
        "cumulative_logging_counters": counts,
        "ptx": {"off": ptx_off, "on": ptx_on},
        "paired": paired,
    }
    (out / "summary.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(paired, indent=2))


if __name__ == "__main__":
    main()
