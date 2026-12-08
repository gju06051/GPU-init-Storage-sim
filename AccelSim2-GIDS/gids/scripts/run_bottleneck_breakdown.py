#!/usr/bin/env python3
"""Bottleneck breakdown campaign: the main workloads on the simulated A100 with
SSDs whose service capacity fills one PCIe Gen4 x16 link.

The simulator does not time PCIe transport (docs/architecture/io_model.md):
payload movement is functional, so the SSDs' aggregate service envelope is
the link cap. Both configurations use BaM's Optane P5800X profile (11 us,
5.1 MIOPS at 512 B, 1.5 MIOPS at 4 KiB per SSD) and enough SSDs to reach
about 25 GB/s, the A100 PCIe Gen4 x16 effective payload rate (31.5 GB/s raw
per direction):

  4k   BaM page 4 KiB,  4 SSDs x 6.13 GB/s = 24.5 GB/s (6.0 MIOPS)
  512  BaM page 512 B, 10 SSDs x 2.61 GB/s = 26.1 GB/s (51 MIOPS)

Each SSD has 16 queue pairs of depth 1,024 (the framework validation's
queues), so the offered concurrency is not the cap. The A100 canonical
config runs with the emulator's 900 ns fetch / 1,700 ns completion
turnaround and -gpgpu_pc_sample_period (warp state x PC every N cycles).

Workloads:
  frameworks  the 13 variants that need GPU-initiated storage (README), as in
              the device-code validation: their fixtures, 2 passes, 64 MiB
              cache, blocks of 128 over 106 SMs (bam_workloads simdev)
  bam         bfs (source 0), cc, sssp (source 1: both reject 0), pagerank
              on uni_v65536_d8_s1 (8 MiB of edges,
              2 MiB cache, BaM artifact options), and block (raw queues,
              16,384 random requests) as the I/O ceiling

    python3 run_bottleneck_breakdown.py --label bottleneck_20261119 [--configs 4k,512]
        [--only NAME,...] [--jobs 36] [--period 64] [--list]

Runs land in gids/results/<label>/<config>/<name>/ (record.json, stdout.log,
gids_pc_samples.tsv and .map); runs with a record are skipped.
"""
from __future__ import annotations

import argparse
import glob
import importlib.util
import json
import os
import re
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

GIDS = Path(__file__).resolve().parent.parent
ROOT = GIDS.parent.parent
RESULTS = GIDS / "results"
PROBE = GIDS / "ubench" / "run_sim_probe.sh"
CONFIG = GIDS / "configs/accelsim/canonical/a100_hbm2e_full_40ch.gpgpusim.config"
BUILD = ROOT / "AccelSim2-GIDS/gpu-simulator/build/bottleneck_20261119/gpgpu-sim"
SIMDEV = ROOT / "benchmarks/build_bottleneck_20261119/simdev/bam_workloads"
SIMBAM = ROOT / "gpu_emulator/build/bottleneck_20261119/simbam"
GRAPH = "uni_v65536_d8_s1"
WOFFSET = 16 << 20  # sssp weights on the SSD
CONFIGS = {"4k": {"page": 4096, "ssds": 4}, "512": {"page": 512, "ssds": 10}}
FRAMEWORKS = ["01_cuvs_refine/refine", "02_cuvs_ivf_flat/ivf_flat", "03_cuvs_cagra/graph_search",
              "11_faiss_ivfpq/ivf_pq", "25_cuvs_ivf_build/ivf_build", "06_cugraph_sample_gather/online",
              "06_cugraph_sample_gather/replay", "15_cugraph_bfs/bfs", "28_cugraph_triangle_jaccard/triangles",
              "28_cugraph_triangle_jaccard/jaccard", "04_cudf_filter_gather/filter_gather",
              "05_cudf_join_gather/join_gather", "12_cudf_sort/sort_gather"]
BAM = ["bfs", "cc", "sssp", "pagerank", "block"]
KERNEL_RE = re.compile(r"kernel_name = (\S+)\s*\nkernel_launch_uid = ([\d ]+)\s*\n(?:.*\n){0,12}?gpu_sim_cycle = (\d+)")

sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "benchmarks/bam"))
from run_simulator import clean_environment  # noqa: E402


def load_output_parser():
    spec = importlib.util.spec_from_file_location("bam_output", ROOT / "gpu_emulator/ubench/bam/output.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def bundle_dir(case, variant):
    hits = sorted(glob.glob(str(ROOT / "benchmarks/results" / case / "gids" / "*" / f"bundle_{variant}" / "image.bin")))
    return Path(hits[-1]).parent if hits else None


def plan(label, inputs, queues=16):
    """[(config, name, kind, program argv, environment overrides)]; queues: I/O queue pairs per SSD"""
    jobs = []
    g = inputs / GRAPH
    for cfg, c in CONFIGS.items():
        page, ssds = c["page"], c["ssds"]
        for fw in FRAMEWORKS:
            case, variant = fw.split("/")
            jobs.append((cfg, f"{case}__{variant}", "framework", {"case": case, "variant": variant}, None))
        common = ["--memalloc", "6", "--n_ctrls", str(ssds), "-p", str(page), "--gpu", "0", "--threads", "128",
                  "-M", str(2 << 20), "--queue_depth", "1024", "--num_queues", str(queues)]
        img = f"0={g}.bel.dst:16"
        jobs.append((cfg, "bam_bfs", "bam", {"bench": "bfs", "args": [
            "--input", f"{g}.bel", "--loffset", "0", "--impl_type", "20", "--src", "0", "--repeat", "1",
            "-C", "8"] + common}, {"GPU_UBENCH_SSD_DATA": "copy", "GPU_UBENCH_SSD_IMAGE": img}))
        jobs.append((cfg, "bam_cc", "bam", {"bench": "cc", "args": [
            "--input", f"{g}.bel", "--loffset", "0", "--impl_type", "20", "--src", "1", "-P", "128",
            "-C", "8"] + common}, {"GPU_UBENCH_SSD_DATA": "copy", "GPU_UBENCH_SSD_IMAGE": img}))
        jobs.append((cfg, "bam_sssp", "bam", {"bench": "sssp", "args": [
            "--input", f"{g}.bel", "--loffset", "0", "--woffset", str(WOFFSET), "--impl_type", "4", "--src", "1",
            "--repeat", "1"] + common},
            {"GPU_UBENCH_SSD_DATA": "copy", "GPU_UBENCH_SSD_IMAGE": f"{img};{WOFFSET}={g}.bel.val:16"}))
        jobs.append((cfg, "bam_pagerank", "bam", {"bench": "pagerank", "args": [
            "--input", f"{g}.bel", "--loffset", "0", "--impl_type", "4"] + common},
            {"GPU_UBENCH_SSD_DATA": "copy", "GPU_UBENCH_SSD_IMAGE": img}))
        jobs.append((cfg, "bam_block", "bam", {"bench": "block", "args": [
            "--threads=16384", "--blk_size=64", "--reqs=1", "--pages=16384", "--queue_depth=1024",
            f"--page_size={page}", "--num_blks=2097152", "--gpu=0", f"--n_ctrls={ssds}", f"--num_queues={queues}",
            "--random=true"]}, {"GPU_UBENCH_SSD_DATA": "pattern"}))
        # eight reads one after another: one thread (the anatomy of a read with nothing else running),
        # and two warps of 32 lanes (block rounds --threads up to --blk_size; a warp's lanes share a queue)
        for name, threads, blk in (("bam_block_1t", 1, 1), ("bam_block_2w", 64, 64)):
            jobs.append((cfg, name, "bam", {"bench": "block", "args": [
                f"--threads={threads}", f"--blk_size={blk}", "--reqs=8", "--pages=64", "--queue_depth=1024",
                f"--page_size={page}", "--num_blks=2097152", "--gpu=0", f"--n_ctrls={ssds}",
                f"--num_queues={queues}", "--random=true"]}, {"GPU_UBENCH_SSD_DATA": "pattern"}))
    return jobs


def run_one(job, a, parser):
    cfg, name, kind, spec, env_over = job
    c = CONFIGS[cfg]
    run = RESULTS / a.label / cfg / name
    if (run / "record.json").exists():
        return json.loads((run / "record.json").read_text())
    rec = {"config": cfg, "name": name, "kind": kind, "status": "FAIL", **c}
    if kind == "framework":
        bdir = bundle_dir(spec["case"], spec["variant"])
        if not bdir:
            rec["error"] = "no bundle"
            return rec
        run.mkdir(parents=True, exist_ok=True)
        (run / "out").mkdir(exist_ok=True)
        prog = [str(a.simdev), f"--bundle={bdir}", f"--out={run / 'out'}", "--mode=bam", "--passes=2",
                f"--page={c['page']}", f"--cache={64 << 20}", f"--queues={a.queues}", "--qdepth=1024", "--block=128",
                "--grid-sms=106", f"--ctrls={c['ssds']}"]
        # as gpu_emulator/a100/run_simdev_frameworks.py: the program loads its bundle onto the SSD
        env = {k: v for k, v in os.environ.items() if not k.startswith(("GIDS_", "GPU_UBENCH_"))}
        env.update(GPU_UBENCH_SSD_PROFILE="optane", GPU_UBENCH_SSD_QUEUES="1024")
        rec["bundle"] = str(bdir)
    else:
        run.mkdir(parents=True, exist_ok=True)
        prog = [str(Path(a.simbam) / spec["bench"])] + spec["args"]
        env = clean_environment(env_over)
        env.update(GPU_UBENCH_SSD_PROFILE="optane", GPU_UBENCH_SSD_QUEUES="1024")
    opts = (f"-gpgpu_max_cycle {a.max_cycle};-gpgpu_nvme_fetch_ns 900;-gpgpu_nvme_post_ns 1700;"
            f"-gpgpu_pc_sample_period {a.period}")
    cmd = ["bash", str(PROBE), str(BUILD), str(CONFIG), str(run), "-o", opts, "--"] + prog
    rec.update(command=cmd, ssd_env={k: v for k, v in env.items() if k.startswith("GPU_UBENCH_")})
    t0 = time.monotonic()
    try:
        rc = subprocess.run(cmd, env=env, timeout=a.timeout, capture_output=True, text=True).returncode
    except subprocess.TimeoutExpired:
        rc = "timeout"
    rec["wall_s"] = round(time.monotonic() - t0, 1)
    rec["rc"] = rc
    text = (run / "stdout.log").read_text(errors="replace") if (run / "stdout.log").exists() else ""
    rec["kernels"] = [{"kernel": n, "uid": u.strip(), "cycles": int(cy)} for n, u, cy in KERNEL_RE.findall(text)]
    if kind == "framework":
        try:
            import bundle  # benchmarks/bam/bundle.py
            ok, ver = bundle.verify(Path(rec["bundle"]), run / "out", 2)
        except Exception as exc:  # noqa: BLE001 - recorded
            ok, ver = False, {"error": str(exc)}
        rec["verified"], rec["verification"] = bool(ok), ver
    else:
        out = parser.parse_output(spec["bench"], text)
        rec["output"] = out
        ref = json.loads((Path(a.inputs) / f"{GRAPH}.ref.json").read_text()) if spec["bench"] != "block" else {}
        if spec["bench"] == "cc":
            ok = bool(out.get("runs")) and out["runs"][0]["components"] == ref["cc"]["component_count"]
        elif spec["bench"] in ("bfs", "sssp"):
            ok = bool(out.get("runs"))
        else:
            ok = bool(out.get("runs") or out.get("total_ms"))
        rec["verified"] = ok
    rec["status"] = "PASS" if rc == 0 and rec["kernels"] and rec.get("verified") else "FAIL"
    (run / "record.json").write_text(json.dumps(rec, indent=1, default=str) + "\n")
    return rec


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--label", default="bottleneck_20261119")
    ap.add_argument("--configs", default="4k,512")
    ap.add_argument("--only", default="", help="names to run (comma separated), default all")
    ap.add_argument("--jobs", type=int, default=36)
    ap.add_argument("--period", type=int, default=64)
    ap.add_argument("--max-cycle", type=int, default=4_000_000_000)
    ap.add_argument("--timeout", type=float, default=72 * 3600)
    ap.add_argument("--inputs", default=str(RESULTS / "bottleneck_20261119" / "inputs"))
    ap.add_argument("--simdev", default=str(SIMDEV), help="bam_workloads binary (default: %(default)s)")
    ap.add_argument("--simbam", default=str(SIMBAM), help="simbam build directory (default: %(default)s)")
    ap.add_argument("--queues", type=int, default=16, help="I/O queue pairs per SSD (default 16)")
    ap.add_argument("--list", action="store_true")
    a = ap.parse_args()
    cfgs = a.configs.split(",")
    only = set(filter(None, a.only.split(",")))
    jobs = [j for j in plan(a.label, Path(a.inputs), a.queues) if j[0] in cfgs and (not only or j[1] in only)]
    # longest first keeps the pool busy (28 and 03/12 took hours in the validation)
    order = {"28_": 0, "03_": 1, "12_": 1, "25_": 2, "02_": 2, "bam_": 2}
    jobs.sort(key=lambda j: (min((v for k, v in order.items() if j[1].startswith(k)), default=3), j[0] != "512"))
    if a.list:
        for j in jobs:
            print(j[0], j[1], j[2])
        return 0
    parser = load_output_parser()
    with ThreadPoolExecutor(a.jobs) as pool:
        futs = {pool.submit(run_one, j, a, parser): j for j in jobs}
        for f in as_completed(futs):
            r = f.result()
            print(f"{time.strftime('%H:%M:%S')} {r['status']} {r['config']}/{r['name']} wall={r.get('wall_s')}s "
                  f"cycles={sum(k['cycles'] for k in r.get('kernels', []))}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
