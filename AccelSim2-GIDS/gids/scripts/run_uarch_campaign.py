#!/usr/bin/env python3
"""Run BaM on the calibrated full A100 with independent page-size and SSD-count axes.

    python3 run_uarch_campaign.py --configs 4k --ssds 1,2,4,10 --tiers fixture --list

Campaign settings and workload rows live in configs/campaigns/bam_a100/; --campaign FILE selects another campaign
file (configs/campaigns/bam_a100_eighth/campaign.json: the 1/8 A100 with its 1/8 input tiers).
Results use <label>/<page>-<count>ssd/<tier>/<name>/. Rerunning skips jobs
with a final record. PAUSE stops new launches and --status reports progress. SIGTERM stops
the runner and its simulations. Scheduling uses historical wall-time estimates.
"""
from __future__ import annotations

import argparse
import fcntl
import glob
import json
import os
import shutil
import signal
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

GIDS = Path(__file__).resolve().parent.parent
ROOT = GIDS.parent.parent
RESULTS = GIDS / "results"
PROBE = GIDS / "ubench" / "run_sim_probe.sh"
CONFIG_DIR = GIDS / "configs"
# --campaign FILE (read here, before the settings below are taken from it)
CAMPAIGN_FILE = (Path(sys.argv[sys.argv.index("--campaign") + 1]).resolve() if "--campaign" in sys.argv[:-1]
                 else CONFIG_DIR / "campaigns/bam_a100/campaign.json")
CAMPAIGN = json.loads(CAMPAIGN_FILE.read_text())
LABEL = CAMPAIGN["label"]
SIM = CAMPAIGN["simulator"]
SSD = CAMPAIGN["ssd"]
FW = CAMPAIGN["framework"]
PAGES = CAMPAIGN["page_bytes"]
BAM_PLAN = CAMPAIGN_FILE.parent / CAMPAIGN["bam_rows"]
SCALED = ROOT / "benchmarks/results/scaled_sim"
# hours on 2026-11-19's fixtures at 4 KiB (run_bottleneck_breakdown.py records), for longest-first order
HOURS_4K = {"28_cugraph_triangle_jaccard__triangles": 5.6, "28_cugraph_triangle_jaccard__jaccard": 5.4,
            "03_cuvs_cagra__graph_search": 2.2, "25_cuvs_ivf_build__ivf_build": 1.6, "12_cudf_sort__sort_gather": 1.3,
            "02_cuvs_ivf_flat__ivf_flat": 0.8, "bam_pagerank": 70.0, "bam_cc": 9.5, "bam_sssp": 8.9,
            "bam_block": 2.8, "bam_bfs": 2.5}
TIER_SCALE = {"fixture": 1, "sim32m": 4, "sim128m": 16, "sim512m": 64,
              "sim4m": 0.5, "sim16m": 2, "sim64m": 8}  # 1/8 tiers on the 1/8 GPU: 1/8 of the work
PAGE_SCALE = {"4k": 1.0, "2k": 1.4, "1k": 2.0, "512": 3.0}

sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "benchmarks/bam"))
from bam_campaign_rows import render_bam_rows  # noqa: E402
from run_simulator import bam_build_profile, clean_environment, inspect_log, sha256  # noqa: E402


def git(*args) -> str:
    return subprocess.run(["git", "-C", str(ROOT), *args], capture_output=True, text=True).stdout.strip()


def write_json(path, value):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, indent=1, sort_keys=True, default=str) + "\n")
    tmp.replace(path)


def a100_config_text(options=None) -> str:
    gpu = CONFIG_DIR / SIM["gpu_config"]
    vm = CONFIG_DIR / SIM["vm_profile"]
    return (gpu.read_text() + "\n-vm_mode " + SIM["vm_mode"] + "\n" + vm.read_text()
            + "\n" + "\n".join(f"{key} {value}" for key, value in (SIM["options"] if options is None else options).items()) + "\n")


def simulator_options(gpu2_emulator, copy_service=False):
    if not gpu2_emulator and not copy_service:
        return SIM["options"]
    profile = CAMPAIGN["gpu2_emulator"]
    options = {**SIM["options"], **profile["options"]}
    if copy_service:
        options.update(profile["copy_service"]["options"])
    return options


def campaign_config(args) -> Path:
    """Save the effective model and the settings used to resume this result label."""
    directory = RESULTS / args.label / "config"
    directory.mkdir(parents=True, exist_ok=True)
    gpu = CONFIG_DIR / SIM["gpu_config"]
    vm = CONFIG_DIR / SIM["vm_profile"]
    out = directory / "a100.gpgpusim.config"
    effective_sim = {**SIM, "options": simulator_options(args.gpu2_emulator, args.gpu2_copy_service)}
    effective = a100_config_text(effective_sim["options"])
    sources = {
        "a100_config": str(gpu.relative_to(ROOT)), "a100_config_sha256": sha256(gpu),
        "vm_profile": str(vm.relative_to(ROOT)), "vm_profile_sha256": sha256(vm),
        "simulator": effective_sim, "page_bytes": PAGES,
        "ssd": {k: v for k, v in SSD.items() if k not in ("default_count", "counts")},
        "framework": {k: v for k, v in FW.items() if k not in ("tiers", "workloads")},
        "bam_rows_sha256": sha256(BAM_PLAN), "build_label": args.build_label,
        "simdev": str(args.simdev), "simbam": str(args.simbam), "inputs": str(args.inputs),
    }
    build_manifest = RESULTS / args.build_label / "build.json"
    if build_manifest.is_file():
        sources["build_manifest_sha256"] = sha256(build_manifest)
    manifest = directory / "sources.json"
    if manifest.exists():
        previous = json.loads(manifest.read_text())
        if any(previous.get(k) != v for k, v in sources.items()) or not out.is_file() or out.read_text() != effective:
            raise ValueError(f"settings differ from {directory}; choose a new --label for this campaign")
    else:
        out.write_text(effective)
        sources.update(git_head=git("rev-parse", "HEAD"), git_dirty=bool(git("status", "--porcelain", "--untracked-files=no")))
        # The label lock serializes writers. Publish the completed manifest last.
        write_json(manifest, sources)
    return out


def service_env():
    keys = {"miops": "MIOPS", "ps_per_byte": "PS_PER_BYTE", "latency_ns": "LAT_NS"}
    env = {"GPU_UBENCH_SSD_PROFILE": SSD["profile"], "GPU_UBENCH_SSD_QUEUES": str(SSD["max_queue_pairs"])}
    for key, value in SSD["service_overrides"].items():
        if key not in keys:
            raise ValueError(f"unknown SSD service override: {key}")
        if value is not None:
            if not isinstance(value, (int, float)) or value < 0 or (key != "miops" and not isinstance(value, int)):
                raise ValueError(f"invalid SSD service override {key}: {value}")
            env["GPU_UBENCH_SSD_" + keys[key]] = str(value)
    return env


def fixture_bundle(case, variant):
    hits = sorted(glob.glob(str(ROOT / "benchmarks/results" / case / "gids" / "*" / f"bundle_{variant}" / "image.bin")))
    return Path(hits[-1]).parent if hits else None


def scaled_bundle(tier, case, variant):
    d = SCALED / tier / case / variant
    return d if (d / "image.bin").exists() else None


def fill(value: str, inputs: Path, run: Path) -> str:
    return value.replace("{INPUTS}", str(inputs)).replace("{RUN_DIR}", str(run))


SIM_PAIR = {"sim32m": "middle", "sim128m": "large", "sim512m": "xlarge"}  # same storage / cache ratio


def _estimates():
    """Hours per (config, tier, name) for the scaled tiers: the A100's two-pass time at the paired tier
    (gpu_emulator/docs/data/scaled_tiers_20261026, bam x1) in core cycles over 64, at the simulation
    speed and 512 B / 4 KiB cycle ratio of the variant's 2026-11-19 fixture runs. For ordering only."""
    import csv
    out = {}
    runs = ROOT / "gpu_emulator/docs/data/scaled_tiers_20261026/runs.csv"
    rec = RESULTS / "bottleneck_20261119"
    if not runs.exists() or not rec.exists():
        return out
    a100 = {}
    for r in csv.DictReader(open(runs)):
        if r["mode"] == "bam" and r["factor"] == "1":
            ms = sum(float(x) for x in r["pass_ms"].split(";")[:2] if x)
            k = (r["tier"], f"{r['case']}__{r['variant']}")
            a100[k] = min(a100.get(k, ms), ms)
    speed = {}
    for cfg in ("4k", "512"):
        for f in rec.glob(f"{cfg}/*/record.json"):
            r = json.loads(f.read_text())
            if r.get("wall_s"):
                speed.setdefault(r["name"], {})[cfg] = (sum(k["cycles"] for k in r.get("kernels", [])), r["wall_s"])
    for tier, paired in SIM_PAIR.items():
        for (t, name), ms in a100.items():
            if t != paired or "4k" not in speed.get(name, {}):
                continue
            c4, w4 = speed[name]["4k"]
            c5 = speed[name].get("512", (c4, w4))[0]
            hours_4k = ms * 1.41e6 / 64 / (c4 / w4) / 3600
            r512 = c5 / c4 if c4 else 1
            for cfg, w in (("4k", 0), ("2k", 0.33), ("1k", 0.66), ("512", 1)):
                out[(cfg, tier, name)] = hours_4k * (1 + (r512 - 1) * w)
    return out


ESTIMATES = _estimates()


def estimate(cfg, tier, name):
    if (cfg, tier, name) in ESTIMATES:
        return ESTIMATES[(cfg, tier, name)]
    base = HOURS_4K.get(name, 0.5)
    return base * TIER_SCALE.get(tier, 1) * PAGE_SCALE.get(cfg, 1)


def plan(cfgs, counts, tiers, limit_hours):
    jobs = []
    ssd_env = service_env()
    for page_label in cfgs:
        page = PAGES[page_label]
        for count in counts:
            point = {"config": f"{page_label}-{count}ssd", "page_label": page_label, "page": page, "ssds": count}
            for tier in tiers:
                for fw in FW["workloads"]:
                    case, variant = fw.split("/")
                    jobs.append({**point, "tier": tier, "name": f"{case}__{variant}", "kind": "framework",
                                 "case": case, "variant": variant})
            if "fixture" in tiers:
                rows = render_bam_rows(BAM_PLAN, page=page, ssds=count, queues=SSD["queues_per_ssd"],
                                       qdepth=SSD["queue_depth"], ssd_env=ssd_env)
                for name, prog, argv, env, prepare in rows:
                    jobs.append({**point, "tier": "fixture", "name": name, "kind": "bam", "program": prog,
                                 "argv": argv, "env": env, "prepare": prepare})
    for j in jobs:
        j["est_hours"] = round(estimate(j["page_label"], j["tier"], j["name"]), 2)
    # longest first among the runs expected to finish within the limit, so they all complete; the runs
    # expected to exceed it take the cores left over and are stopped at the deadline (partial: every finished
    # kernel's statistics are kept). Those go shortest first: the ones just over the limit may still finish,
    # while the longest would reach a few percent at most and, holding their cores until the deadline, would
    # keep the others from starting.
    jobs.sort(key=lambda j: (j["est_hours"] > limit_hours,
                             j["est_hours"] if j["est_hours"] > limit_hours else -j["est_hours"]))
    return jobs


class Status:
    def __init__(self, path: Path):
        self.path, self.lock = path, threading.Lock()
        self.state = json.loads(path.read_text()) if path.exists() else {}

    def set(self, key, **kw):
        with self.lock:
            self.state.setdefault(key, {}).update(kw)
            write_json(self.path, self.state)


def run_one(job, a, status: Status, config: Path):
    cfg, tier, name = job["config"], job["tier"], job["name"]
    key = f"{cfg}/{tier}/{name}"
    run = RESULTS / a.label / cfg / tier / name
    if (run / "record.json").exists():
        rec = json.loads((run / "record.json").read_text())
        status.set(key, state=rec.get("status", "?"), wall_s=rec.get("wall_s"))
        return rec
    if (RESULTS / a.label / "PAUSE").exists():
        status.set(key, state="paused")
        return {"config": cfg, "tier": tier, "name": name, "status": "PAUSED"}
    rec = {key: job[key] for key in ("config", "page_label", "page", "ssds", "tier", "name", "kind", "est_hours")}
    rec.update(status="FAIL", queues=SSD["queues_per_ssd"], qdepth=SSD["queue_depth"])
    run.mkdir(parents=True, exist_ok=True)
    if job["kind"] == "framework":
        rec["cache"] = FW["cache_bytes"]
        bdir = fixture_bundle(job["case"], job["variant"]) if tier == "fixture" else \
            scaled_bundle(tier, job["case"], job["variant"])
        if not bdir:
            rec["error"] = "no bundle"
            write_json(run / "record.json", rec)
            status.set(key, state="FAIL", error="no bundle")
            return rec
        (run / "out").mkdir(exist_ok=True)
        prog = [str(a.simdev), f"--bundle={bdir}", f"--out={run / 'out'}", "--mode=bam", f"--passes={FW['passes']}",
                f"--page={job['page']}", f"--cache={rec['cache']}", f"--queues={rec['queues']}", f"--qdepth={rec['qdepth']}",
                f"--block={FW['block_threads']}", f"--grid-sms={FW['grid_sms']}", f"--ctrls={job['ssds']}"]
        # as gpu_emulator/a100/run_simdev_frameworks.py: the program loads its bundle onto the SSD
        env = {k: v for k, v in os.environ.items() if not k.startswith(("GIDS_", "GPU_UBENCH_"))}
        env.update(service_env())
        rec["bundle"] = str(bdir)
        rec["bundle_bytes"] = (bdir / "image.bin").stat().st_size
        rec["workload_sha256"] = sha256(Path(a.simdev))
    else:
        inputs = Path(a.inputs)
        for op in job.get("prepare") or []:
            if "copy" in op:
                shutil.copy2(fill(op["copy"], inputs, run), fill(op["to"], inputs, run))
            elif "zero_file" in op:
                with open(fill(op["zero_file"], inputs, run), "wb") as f:
                    f.truncate(int(op["bytes"]))
        prog = [str(Path(a.simbam) / job["program"])] + [fill(x, inputs, run) for x in job["argv"]]
        env = clean_environment({k: fill(v, inputs, run) for k, v in job["env"].items()})
        rec["workload_sha256"] = sha256(Path(a.simbam) / job["program"])
        rec["program"] = job["program"]
    rec["bam_range_statistics"], hoist = bam_build_profile(prog)
    if (a.gpu2_emulator or a.build_label == CAMPAIGN["artifacts"]["build_label"]) and rec["bam_range_statistics"] != "off":
        raise ValueError(f"Expected a stats-off BaM build for {prog[0]}; check its .build.json")
    env["CUDA_VISIBLE_DEVICES"] = ""  # the simulator's libcudart; no physical GPU
    node = take_node() if a.numa else None
    numa = ["numactl", f"--cpunodebind={node}", f"--membind={node}"] if node is not None else []
    rec["numa_node"] = node
    scheduling = []
    if hoist is not None and "-gpgpu_ptx_hoist_mem" not in simulator_options(a.gpu2_emulator, a.gpu2_copy_service):
        scheduling = ["-o", f"-gpgpu_ptx_hoist_mem {hoist}"]
    cmd = numa + ["nice", "-n", str(a.nice), "bash", str(PROBE), str(a.build), str(config), str(run),
                  *scheduling, "--"] + prog
    rec.update(command=cmd, ssd_env={k: v for k, v in env.items() if k.startswith("GPU_UBENCH_")},
               simulator_sha256=sha256(a.build / "libcudart.so"), git_head=git("rev-parse", "HEAD"))
    timeout = max(60.0, min(a.timeout_days * 86400, a.deadline - time.time()))
    rec["timeout_s"] = round(timeout)
    status.set(key, state="running", started=time.strftime("%Y-%m-%d %H:%M:%S"), est_hours=job["est_hours"])
    t0 = time.monotonic()
    try:
        rc = run_group(cmd, env, timeout)
    finally:
        give_node(node)
    if rc == "stopped" or STOPPING.is_set():  # the campaign is being stopped: leave no record
        status.set(key, state="stopped")
        return {"config": cfg, "tier": tier, "name": name, "status": "STOPPED"}
    rec["wall_s"] = round(time.monotonic() - t0, 1)
    rec["rc"] = rc
    text = (run / "stdout.log").read_text(errors="replace") if (run / "stdout.log").exists() else ""
    rec["kernels"], rec["controllers"], rec["errors"] = inspect_log(text, rc)
    if len(rec["controllers"]) != job["ssds"]:
        rec["errors"].append(f"expected {job['ssds']} SSD controllers, observed {len(rec['controllers'])}")
    if job["kind"] == "framework":
        try:
            import bundle  # benchmarks/bam/bundle.py
            ok, ver = bundle.verify(Path(rec["bundle"]), run / "out", FW["passes"])
        except Exception as exc:  # noqa: BLE001 - recorded
            ok, ver = False, {"error": str(exc)}
        rec["verified"], rec["verification"] = bool(ok), ver
    else:
        rec["verified"] = not rec["errors"]
    if rc == "timeout":  # stopped at the deadline: the finished kernels' statistics are kept
        rec["status"] = "PARTIAL" if rec["kernels"] else "FAIL"
    else:
        rec["status"] = "PASS" if not rec["errors"] and rec["verified"] else "FAIL"
    write_json(run / "record.json", rec)
    status.set(key, state=rec["status"], wall_s=rec["wall_s"],
               cycles=sum(k["cycles"] for k in rec["kernels"]))
    return rec


RUNNING: dict = {}
RUN_LOCK = threading.Lock()
STOPPING = threading.Event()  # set by stop_all: launch nothing more, record nothing interrupted
# NUMA nodes of this host; each run's CPU and memory are bound to the node with the fewest runs (a run on
# remote memory took 2.2x as long: docs/simulator_speed_20261121.md)
NODES = sorted(int(p.name[4:]) for p in Path("/sys/devices/system/node").glob("node[0-9]*")) \
    if shutil.which("numactl") else []
NODE_RUNS = {n: 0 for n in NODES}


def take_node():
    with RUN_LOCK:
        if not NODE_RUNS:
            return None
        n = min(NODE_RUNS, key=lambda k: (NODE_RUNS[k], k))
        NODE_RUNS[n] += 1
        return n


def give_node(n):
    if n is not None:
        with RUN_LOCK:
            NODE_RUNS[n] -= 1


def run_group(cmd, env, timeout):
    """Run cmd in its own process group (the wrapper's simulated program included); kill the whole group
    at the timeout. Returns the exit code, or "timeout"."""
    with RUN_LOCK:
        if STOPPING.is_set():
            return "stopped"
        p = subprocess.Popen(cmd, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                             start_new_session=True)
        RUNNING[p.pid] = p
    try:
        return p.wait(timeout=timeout)
    except subprocess.TimeoutExpired:
        kill_group(p)
        return "timeout"
    finally:
        with RUN_LOCK:
            RUNNING.pop(p.pid, None)


def kill_group(p):
    for sig, wait in ((signal.SIGTERM, 60), (signal.SIGKILL, 60)):
        try:
            os.killpg(p.pid, sig)
        except ProcessLookupError:
            return
        try:
            p.wait(timeout=wait)
            return
        except subprocess.TimeoutExpired:
            continue


def stop_all(signum, frame):
    """SIGTERM / SIGINT: launch nothing more, stop every running simulation's process group, then exit
    without recording the interrupted runs (rerun the same command to resume them)."""
    with RUN_LOCK:
        STOPPING.set()
        procs = list(RUNNING.values())
    for sig, grace in ((signal.SIGTERM, 30), (signal.SIGKILL, 10)):
        for p in procs:
            try:
                os.killpg(p.pid, sig)
            except ProcessLookupError:
                pass
        deadline = time.time() + grace
        while time.time() < deadline and any(p.poll() is None for p in procs):
            time.sleep(0.5)
    os._exit(128 + signum)


def live_cycle(run: Path):
    """The latest cycle a running simulation has reached (its perf_counter.csv.gz, sampled every 500)."""
    import gzip
    f = run / "perf_counter.csv.gz"
    if not f.exists():
        return None
    last = None
    try:
        with gzip.open(f, "rt", errors="replace") as fh:
            for line in fh:
                head = line.split(",", 1)[0]
                if head.isdigit():
                    last = int(head)
    except (OSError, EOFError):  # a file still being written ends mid-member
        pass
    return last


def show_status(label: str):
    path = RESULTS / label / "STATUS.json"
    st = json.loads(path.read_text()) if path.exists() else {}
    counts = {}
    for v in st.values():
        counts[v.get("state", "?")] = counts.get(v.get("state", "?"), 0) + 1
    print(f"{label}: {len(st)} runs: " + ", ".join(f"{k} {n}" for k, n in sorted(counts.items())))
    if (RESULTS / label / "PAUSE").exists():
        print("PAUSE file present: no new launches")
    for key, v in sorted(st.items()):
        if v.get("state") == "running":
            cyc = live_cycle(RESULTS / label / key)
            print(f"  running {key:60} since {v.get('started')} est {v.get('est_hours')} h "
                  f"cycle {cyc if cyc is not None else '?'}")
    for key, v in sorted(st.items()):
        if v.get("state") == "FAIL":
            print(f"  FAIL    {key} {v.get('error', '')}")


def selection(value, choices, flag):
    lookup = {str(k): k for k in choices}
    items = [v.strip() for v in value.split(",")]
    if any(v not in lookup for v in items) or len(set(items)) != len(items):
        raise ValueError(f"{flag} expects distinct values from {', '.join(lookup)}")
    return [lookup[v] for v in items]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--campaign", type=Path, default=CAMPAIGN_FILE,
                    help="campaign file (default configs/campaigns/bam_a100/campaign.json)")
    ap.add_argument("--label", help="result label, defaults to the selected reference profile")
    ap.add_argument("--gpu2-emulator", action="store_true",
                    help="use the GPU-resident SSD controller calibration for A100 GPU 2")
    ap.add_argument("--gpu2-copy-service", action="store_true",
                    help="use GPU 2 calibration with measured queue-service timing for copy-mode controllers")
    ap.add_argument("--configs", default=",".join(PAGES), help="comma-separated BaM page presets")
    ap.add_argument("--ssds", default=str(SSD["default_count"]),
                    help=f"SSD counts per GPU, comma-separated: {SSD['counts']} (default {SSD['default_count']})")
    ap.add_argument("--tiers", default=",".join(FW["tiers"]))
    ap.add_argument("--only", default="", help="names to run (comma separated), default all")
    ap.add_argument("--jobs", type=int, default=56)
    ap.add_argument("--nice", type=int, default=10)
    ap.add_argument("--no-numa", dest="numa", action="store_false",
                    help="do not bind each run's CPU and memory to one NUMA node")
    ap.add_argument("--timeout-days", type=float, default=21, help="per run (default 21)")
    ap.add_argument("--deadline", default="", help="YYYY-MM-DD HH:MM: stop every run by then "
                    "(default: launch + --timeout-days, recorded in <label>/DEADLINE)")
    ap.add_argument("--build-label",
                    help="build_uarch_campaign.sh label for the simulator and workload binaries")
    ap.add_argument("--inputs", type=Path, default=ROOT / CAMPAIGN["artifacts"]["inputs"])
    ap.add_argument("--simdev", type=Path, help="override the framework workload binary")
    ap.add_argument("--simbam", type=Path, help="override the BaM binary directory")
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--status", action="store_true", help="print the label's run states and exit")
    a = ap.parse_args()
    if a.gpu2_copy_service:
        a.gpu2_emulator = True
    profile = CAMPAIGN["gpu2_emulator"]
    profile_label = profile["build_label"] if a.gpu2_emulator else None
    if a.gpu2_copy_service:
        profile_label = profile["copy_service"]["build_label"]
    a.label = a.label or profile_label or LABEL
    a.build_label = a.build_label or profile_label or CAMPAIGN["artifacts"]["build_label"]
    if a.status:
        show_status(a.label)
        return 0
    a.build = ROOT / "AccelSim2-GIDS/gpu-simulator/build" / a.build_label / "gpgpu-sim"
    a.simdev = (a.simdev or ROOT / f"benchmarks/build_{a.build_label}/simdev/bam_workloads").resolve()
    a.simbam = (a.simbam or ROOT / "gpu_emulator/build" / a.build_label / "simbam").resolve()
    a.inputs = a.inputs.resolve()
    try:
        cfgs = selection(a.configs, PAGES, "--configs")
        counts = selection(a.ssds, SSD["counts"], "--ssds")
        tiers = selection(a.tiers, FW["tiers"], "--tiers")
        if not 0 < SSD["queues_per_ssd"] <= min(1024, SSD["max_queue_pairs"]) or not 0 < SSD["max_queue_pairs"] <= 65535:
            raise ValueError("invalid SSD queue limits: request at most 1024 pairs and stay within max_queue_pairs")
        depth = SSD["queue_depth"]
        if not 2 <= depth <= 65536 or depth & (depth - 1):
            raise ValueError("SSD queue_depth must be a power of two between 2 and 65536")
        if any(count < 1 or count > 10 for count in counts):
            raise ValueError("the BaM programs support 1 to 10 controllers")
        if any(FW["cache_bytes"] <= 0 or FW["cache_bytes"] % PAGES[cfg] for cfg in cfgs):
            raise ValueError("framework cache_bytes must be a positive multiple of each selected page size")
        jobs = plan(cfgs, counts, tiers, a.timeout_days * 24)
        if a.only:
            names = selection(a.only, sorted({j["name"] for j in jobs}), "--only")
            jobs = [j for j in jobs if j["name"] in names]
    except ValueError as exc:
        ap.error(str(exc))
    if a.list:
        for j in jobs:
            print(f"{j['config']:4} {j['tier']:8} {j['name']:45} est {j['est_hours']:7.1f} h")
        print(f"{len(jobs)} runs, {sum(j['est_hours'] for j in jobs):.0f} estimated core-hours")
        return 0
    directory = RESULTS / a.label
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / ".runner.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            ap.error(f"a campaign is already writing to {directory}")
        try:
            config = campaign_config(a)
        except ValueError as exc:
            ap.error(str(exc))
        return run_jobs(a, jobs, config)


def run_jobs(a, jobs, config):
    dl_file = RESULTS / a.label / "DEADLINE"
    if a.deadline:
        a.deadline = time.mktime(time.strptime(a.deadline, "%Y-%m-%d %H:%M"))
    elif dl_file.exists():  # a resumed campaign keeps its first launch's deadline
        a.deadline = float(dl_file.read_text().split()[0])
    else:
        a.deadline = time.time() + a.timeout_days * 86400
    dl_file.write_text(f"{a.deadline:.0f} {time.strftime('%Y-%m-%d %H:%M', time.localtime(a.deadline))}\n")
    signal.signal(signal.SIGTERM, stop_all)
    signal.signal(signal.SIGINT, stop_all)
    status = Status(RESULTS / a.label / "STATUS.json")
    with ThreadPoolExecutor(a.jobs) as pool:
        futs = [pool.submit(run_one, j, a, status, config) for j in jobs]
        for f in as_completed(futs):
            r = f.result()
            print(f"{time.strftime('%F %T')} {r['status']} {r['config']}/{r['tier']}/{r['name']} "
                  f"wall={r.get('wall_s')}s cycles={sum(k['cycles'] for k in r.get('kernels', []))}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
