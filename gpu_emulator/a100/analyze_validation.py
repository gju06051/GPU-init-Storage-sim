#!/usr/bin/env python3
"""Emulator (A100 + emulated SSD) against simulator (GPU-init-Storage-sim, 108-SM A100 config) validation tables
(docs/a100_results_20261009.md#emulator-vs-simulator-validation). Prints Markdown; --snapshot writes the
paired points to docs/data/a100_20261009/validation/points.json so the tables rebuild from the archive.

Time, every workload both run (the emulator unprofiled, in-flight series off, median of three runs; the
simulator's cycles at 1410 MHz):
  frameworks  benchmarks' 47 BaM-port variants, bam and direct mode, cold and warm pass (--grid-sms 106 both)
  probe       the hit probe's cells: warm cycles per step
  suite       BaM's suite rows (cache/pattern per pass; the rest BaM's own timer against all kernels)
  block       the low-load (us per read) and 16 k-request (whole run) block rows
Per group: relative MSE = mean((sim/emu - 1)^2) (the README's measure), MAPE, median sim/emu, Pearson r of
log times, n.

Internal metrics, direct mode, every kernel of the warm pass: Nsight Compute (profiling/metrics/
validation.txt) against the simulator's stdout.log, Accel-Sim's pairs (AccelSim2-GIDS/util/plotting/
correl_mappings.py): cycles, warp and thread instructions, L1 global-load sectors and hits (HIT + MSHR_HIT),
L2 read sectors and hits (ncu's read + atom + red sectors: the simulator's GLOBAL_ACC_R holds atomics; atomics
count as hits on the ncu side), DRAM read/write sectors, occupancy; per metric Pearson r, MAE % and NRMSE.

Performance comparisons leave BaM's statistics counters out (they only print metrics): --counters off takes the
A100's references built with no_stats.patch, --sim-label-bam the simulator's BaM runs with GIDS_BAM_STAT_ATOMICS=0.

    python3 a100/analyze_validation.py [--snapshot]     # from the runs (benchmarks/results, results/a100_20261009)
    python3 a100/analyze_validation.py --from-snapshot   # from docs/data/a100_20261009/validation/points.json
    python3 a100/analyze_validation.py --sim-label v108calib_20261011 --sim-label-bam v108calibns_20261011 \
        --counters off --snapshot                        # the current configs, counters off (2026-10-11)
"""
import argparse
import csv
import functools
import glob
import json
import math
import os
import re
import statistics

HERE = os.path.dirname(os.path.abspath(__file__))
EMU = os.path.normpath(os.path.join(HERE, ".."))
REPO = os.path.normpath(os.path.join(EMU, ".."))
BENCH = os.path.join(REPO, "benchmarks")
GIDS = os.path.join(REPO, "AccelSim2-GIDS/gids")
A100 = os.path.join(EMU, "results/a100_20261009")
MHZ = 1410.0
LABEL = "a100_20261009_v_r"
SIM_LABEL = "v108_20261009"
DATED_LABEL = SIM_LABEL  # the 2026-10-09 runs; other labels take their own suite and raw-queue reruns
# --sim-label-bam: the simulator's BaM runs (the frameworks' bam mode, the hit probe, BaM's programs) under another
# label (BaM's statistics counters off, GIDS_BAM_STAT_ATOMICS=0); --counters off: the A100's references measured
# again on 2026-10-11 (the emulator of that day, campaign steps 29 and 30), BaM built without the counters
# (no_stats.patch) wherever it runs
SIM_LABEL_BAM = None
CASE_LABEL_BAM = {}  # case -> label of its bam-mode runs (--case-label-bam)
DEVICE_LABEL = None  # BaM's own device code on the simulator: results/<label> (--device-label)
BLOCK_LABEL = None  # the raw-queue sweeps' label when it is not SIM_LABEL (--block-label)
DEVICE_DIR = "its_20261011/final9"  # BaM's own code: block rows, hit probe (--device-dir, under gpu_emulator/results)
EMU_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # gpu_emulator/
COUNTERS = "on"
NOSTATS_FW_LABEL = "a100_20261009_bd4_optane_r"  # the breakdown's eight runs, both modes
NOSTATS_NSYS = "vprof_fw_{mode}_nostats_nsys"  # kernel times, each mode
NOSTATS_PROBE_LABEL = "a100_20261009_v1011_nostats_r"  # the hit probe, three runs
NOSTATS_SUITE = ("v_bam_nostats_r1", "v_bam_nostats_r2", "v_bam_nostats_r3")  # BaM's programs
NOSTATS_SUITE_NSYS = "vprof_suite_nostats_nsys"
NOSTATS_RAW = "v1011_{kind}_r{i}"  # the raw-queue rows (no cache, so no counters): low_load, block_t16k


def raw_runs(kind):
    """The A100's three runs of a raw-queue validation set (low_load, block_t16k)."""
    return [NOSTATS_RAW.format(kind=kind, i=i) if COUNTERS == "off" else f"v_{kind}_r{i}" for i in (1, 2, 3)]


def fw_dirs():
    """(label directory, variant directory, variant, mode) of the simulator's framework runs: bam mode under
    SIM_LABEL_BAM when it is set (a case of CASE_LABEL_BAM under its own label), the rest under SIM_LABEL."""
    out = []
    for mode in ("bam", "direct"):
        label = SIM_LABEL_BAM if mode == "bam" and SIM_LABEL_BAM else SIM_LABEL
        dirs = glob.glob(os.path.join(BENCH, "results", "*", "gids", f"*_{label}"))
        if mode == "bam" and CASE_LABEL_BAM:
            dirs = [d for d in dirs if d.split(os.sep)[-3] not in CASE_LABEL_BAM]
            for case, own in CASE_LABEL_BAM.items():
                dirs += glob.glob(os.path.join(BENCH, "results", case, "gids", f"*_{own}"))
        for d in dirs:
            for vd in glob.glob(os.path.join(d, f"*_{mode}")):
                out.append((d, vd, os.path.basename(vd)[:-len(mode) - 1], mode))
    return out


def probe_runs():
    """The simulator's hit-probe runs (bam and direct cells) under SIM_LABEL_BAM, else SIM_LABEL."""
    return sorted(glob.glob(os.path.join(BENCH, "results", "90_bam_hit_probe", f"*_{SIM_LABEL_BAM or SIM_LABEL}")))
KERNEL_RE = re.compile(r"kernel_name = (\S+)\s*\nkernel_launch_uid = ([\d ]+)\s*\n(?:.*\n){0,12}?gpu_sim_cycle = (\d+)")
# BaM's own timer per program and its scale to us (docs/scripts/render_readme_comparison.py)
EMU_TIME_US = {"bfs": ("ms", 1e3), "sssp": ("ms", 1e3), "sssp_float": ("ms", 1e3), "cc": ("total_ms", 1e3),
               "pagerank": ("total_ms", 1e3), "reduction": ("total_ms", 1e3), "scan": ("total_ms", 1e3),
               "vectoradd": ("total_ms", 1e3), "block": ("elapsed_us", 1), "iodepth-block": ("elapsed_us", 1),
               "array": ("elapsed_us", 1)}
SUITE_EXCLUDED = {"pattern_random_warp_pc_impl7": "no per-pass split in the simulator",
                  "readwrite_write": "BaM times each cache step with an event pair",
                  "readwrite_read": "BaM times each cache step with an event pair"}


def load(p):
    return json.load(open(p)) if os.path.exists(p) else None


def jsonl(p):
    return [json.loads(l) for l in open(p) if l.strip()] if os.path.exists(p) else []


def num(x, spec=".3f"):
    return format(x, spec) if isinstance(x, (int, float)) and math.isfinite(x) else "–"


def table(head, rows):
    return "\n".join(["| " + " | ".join(head) + " |", "| --- |" + " ---: |" * (len(head) - 1)] +
                     ["| " + " | ".join(str(c) for c in r) + " |" for r in rows])


def med(xs):
    xs = [x for x in xs if isinstance(x, (int, float))]
    return statistics.median(xs) if xs else None


def cv(xs):
    xs = [x for x in xs if isinstance(x, (int, float))]
    return statistics.stdev(xs) / statistics.mean(xs) if len(xs) > 1 and statistics.mean(xs) else None


# ------------------------------------------------------------------------------------------- simulator


def sim_log(dirpath):
    logs = glob.glob(os.path.join(dirpath, "**", "stdout.log"), recursive=True)
    return logs[0] if logs else None


STAT_RE = {
    "w_icount": re.compile(r"^gpgpu_n_tot_w_icount\s*=\s*(\d+)"),
    "l1_acc": re.compile(r"^\s+Total_core_cache_stats_breakdown\[GLOBAL_ACC_R\]\[TOTAL_ACCESS\]\s*=\s*(\d+)"),
    "l1_hit": re.compile(r"^\s+Total_core_cache_stats_breakdown\[GLOBAL_ACC_R\]\[HIT\]\s*=\s*(\d+)"),
    "l1_mshr_hit": re.compile(r"^\s+Total_core_cache_stats_breakdown\[GLOBAL_ACC_R\]\[MSHR_HIT\]\s*=\s*(\d+)"),
    "l2_rd": re.compile(r"^\s+L2_cache_stats_breakdown\[GLOBAL_ACC_R\]\[TOTAL_ACCESS\]\s*=\s*(\d+)"),
    "l2_rd_hit": re.compile(r"^\s+L2_cache_stats_breakdown\[GLOBAL_ACC_R\]\[HIT\]\s*=\s*(\d+)"),
    "dram_rd": re.compile(r"^total dram reads\s*=\s*(\d+)"),
    "dram_wr": re.compile(r"^total dram writes\s*=\s*(\d+)"),
    # the L2 halves (-gpgpu_l2_far_latency): SM sectors and those that crossed (runs since 2026-10-10)
    "numa_sectors": re.compile(r"^L2_numa_sectors = (\d+)"),
    "numa_crossed": re.compile(r"^L2_numa_crossed_sectors = (\d+)"),
}
CUMULATIVE = ("w_icount", "l1_acc", "l1_hit", "l1_mshr_hit", "l2_rd", "l2_rd_hit", "dram_rd", "dram_wr",
              "numa_sectors", "numa_crossed")


def sim_kernels(path):
    """Per kernel launch of a simulator stdout.log: name, cycles, thread instructions, occupancy, and the
    cumulative counters turned into per-kernel differences (Accel-Sim's collect_aggregate)."""
    kernels, cur = [], None
    for line in open(path, errors="replace"):
        if line.startswith("kernel_name = "):
            cur = {"name": line.split("=", 1)[1].strip()}
            kernels.append(cur)
            continue
        if cur is None:
            continue
        if line.startswith("kernel_launch_uid = ") and "uids" not in cur:
            cur["uids"] = [int(x) for x in line.split("=", 1)[1].split()]
        elif line.startswith("gpu_sim_cycle = "):
            cur["cycles"] = int(line.split("=")[1])
        elif line.startswith("gpu_sim_insn = "):
            cur["thread_insts"] = int(line.split("=")[1])
        elif line.startswith("gpu_occupancy = "):
            cur["occupancy"] = float(line.split("=")[1].strip().rstrip("%"))
        else:
            for k, rx in STAT_RE.items():
                m = rx.match(line)
                if m and k not in cur:  # the first after the kernel: the run's total so far
                    cur[k] = int(m.group(1))
    prev = {k: 0 for k in CUMULATIVE}
    for k in kernels:
        for c in CUMULATIVE:
            if c in k:
                k[c], prev[c] = k[c] - prev[c], k[c]
        if "l1_hit" in k:
            k["l1_hits"] = k["l1_hit"] + k.get("l1_mshr_hit", 0)
    return kernels


def split_passes(ks, passes=2):
    """A run's kernel launches per pass: at the repeats of the first launch's function when it starts each pass
    and nowhere else (16 components, bam: 4 propagation rounds in pass 0, 5 in pass 1), else evenly; by launch
    number where GPGPU-Sim printed two launches as one block ("kernel_launch_uid = 233 234": the host had launched
    the next kernel when the statistics were printed; pagerank direct on 2026-10-12)."""
    starts = [i for i, k in enumerate(ks) if k["name"] == ks[0]["name"]] if ks else []
    if len(starts) == passes:
        return [ks[a:b] for a, b in zip(starts, starts[1:] + [len(ks)])]
    if ks and len(ks) % passes == 0:
        n = len(ks) // passes
        return [ks[i * n:(i + 1) * n] for i in range(passes)]
    if ks and all(k.get("uids") for k in ks):
        first = min(ks[0]["uids"])
        launches = max(max(k["uids"]) for k in ks) - first + 1
        if launches % passes == 0:
            n = launches // passes
            parts = [[k for k in ks if (min(k["uids"]) - first) // n == i] for i in range(passes)]
            if all(parts) and all((max(k["uids"]) - first) // n == (min(k["uids"]) - first) // n for k in ks):
                return parts
    return None


@functools.lru_cache(maxsize=None)
def sim_frameworks():
    """(case, variant, mode) -> {cold_us, warm_us, kernels (warm pass), verified}."""
    out = {}
    for d, vd, variant, mode in fw_dirs():
        case = d.split(os.sep)[-3]
        res = load(os.path.join(d, "result.json"))
        status = {(r["variant"], r["mode"]): r.get("status") for r in (res or {}).get("rows", [])}
        log = sim_log(vd)
        if not log or not os.path.exists(os.path.join(vd, "raw/summary.csv")):
            continue
        ks = sim_kernels(log)
        parts = split_passes(ks)
        if not parts or any("cycles" not in k for k in ks):
            continue
        out[(case, variant, mode)] = {
            "cold_us": sum(k["cycles"] for k in parts[0]) / MHZ, "warm_us": sum(k["cycles"] for k in parts[1]) / MHZ,
            "kernels": parts[1], "status": status.get((variant, mode), "unverified")}
    return out


PROBE_NOTES = {}  # (variant, mode) -> why the cell is not the warm pass's last kernel


def sim_probe():
    """(variant, mode) -> cycles per step of the last pass. A run the 2-hour time box cut after the warm-up and
    pass 0 (the contended 32-page bam cells at 108 SMs) gives pass 0; finished runs' two passes differ by < 1.1 %."""
    root = probe_runs()
    out = {}
    if not root:
        return out
    base = load(os.path.join(BENCH, "results/90_bam_hit_probe/20261008T044516Z_main_c6bd985/summary.json"))
    iters = {r["variant"]: r["iters"] for r in (base or {}).get("rows", [])}
    for vd in glob.glob(os.path.join(root[-1], "gids", "*_*")):
        name = os.path.basename(vd)
        if name.startswith("bundle_"):
            continue
        variant, mode = name.rsplit("_", 1)
        log = sim_log(vd)
        if not log or variant not in iters:
            continue
        ks = sim_kernels(log)
        if len(ks) >= 2 and "cycles" in ks[-1]:
            out[(variant, mode)] = ks[-1]["cycles"] / iters[variant]
            if len(ks) == 2:
                PROBE_NOTES[(variant, mode)] = "pass 0: pass 1 cut by the 2-hour time box"
    return out


def suite_dirs(plan):
    """The 108-SM BaM-program runs: the device-profile rows of the 2026-10-06 suite and the 2026-10-09 reruns, or
    for another label (--sim-label-bam, else --sim-label) the rows gids/scripts/rerun_validation_suite.py ran again
    under that label."""
    label = SIM_LABEL_BAM or SIM_LABEL
    if label != DATED_LABEL:
        return sorted(d for d in glob.glob(os.path.join(GIDS, f"results/validation_suite108_*_{label}", "*"))
                      if os.path.isdir(d))
    dirs = [os.path.join(GIDS, "results/bam_artifact_suite_20261006", n) for n, r in plan.items()
            if "sm22" not in n and r.get("device")]  # the device profile's 108-SM config
    dirs += glob.glob(os.path.join(GIDS, "results/validation_suite108_func_20261009", "*"))
    dirs += glob.glob(os.path.join(GIDS, "results/validation_suite108_sm22_20261009", "*"))
    return dirs


def sim_suite():
    """Suite rows that ran on the 108-SM A100 config: name -> {bench, launches_us, total_us}."""
    rows = {}
    plan = {r["name"]: r for r in (load(os.path.join(REPO, "docs/data/bam_artifact_suite_20261006.json")) or {}).get("rows", [])}
    for d in suite_dirs(plan):
        name = os.path.basename(d)
        v = load(os.path.join(d, "verdict.json"))
        log = sim_log(d)
        if not v or v.get("status") != "PASS" or not log:
            continue
        ks = sim_kernels(log)
        bench = (plan.get(name) or {}).get("bench") or (v.get("benchmark") or "")
        rows[name] = {"bench": bench, "launches_us": [k["cycles"] / MHZ for k in ks if "cycles" in k],
                      "total_us": sum(k.get("cycles", 0) for k in ks) / MHZ,
                      "kernels": [{"name": k["name"], "cycles": k["cycles"]} for k in ks if "cycles" in k]}
    return rows


# -------------------------------------------------------------------------------------------- emulator


def emu_frameworks():
    runs = {}
    label = NOSTATS_FW_LABEL if COUNTERS == "off" else LABEL  # off: the breakdown's eight runs, both modes
    for p in glob.glob(os.path.join(BENCH, "results", "*", "ubench", f"*_{label}[0-9]", "result.json")):
        r = load(p)
        for row in r["rows"]:
            if row.get("status") == "PASS":
                runs.setdefault((r["case"], row["variant"], row["mode"]), []).append(row["pass_ms"])
    return {k: {"cold_us": med(x[0] for x in v) * 1e3, "warm_us": med(x[1] for x in v) * 1e3,
                "warm_cv": cv(x[1] for x in v), "n": len(v)} for k, v in runs.items()}


def io_pairs():
    """bam mode: storage reads, the emulator's BaM counters (read_io over ranges and passes; median of the
    runs) and its device commands against the simulator's gids_total_storage_read_requests."""
    emu = {}
    for p in glob.glob(os.path.join(BENCH, "results", "*", "ubench", f"*_{LABEL}[0-9]", "result.json")):
        r = load(p)
        for row in r["rows"]:
            if row.get("status") == "PASS" and row["mode"] == "bam":
                reads = sum(c.get("read_io", 0) for pp in row.get("range_counts_per_pass") or [] for c in pp.values())
                emu.setdefault((r["case"], row["variant"]), []).append((reads, (row.get("emu") or {}).get("completed")))
    out = []
    for d, vd, variant, mode in fw_dirs():
        case = d.split(os.sep)[-3]
        if mode != "bam":
            continue
        if True:
            summary = os.path.join(vd, "raw/summary.csv")
            if (case, variant) not in emu or not os.path.exists(summary):
                continue
            rec = list(csv.DictReader(open(summary)))[0]
            e = emu[(case, variant)]
            out.append({"row": f"{case}/{variant}", "emu_read_io": med(x[0] for x in e),
                        "emu_device_commands": med(x[1] for x in e if x[1] is not None),
                        "sim_storage_reads": float(rec.get("gids_total_storage_read_requests") or 0)})
    return out


def emu_runs_frameworks():
    """(case, variant, mode) -> {run index: [cold_us, warm_us]} for the noise floor."""
    out = {}
    label = NOSTATS_FW_LABEL if COUNTERS == "off" else LABEL
    for p in glob.glob(os.path.join(BENCH, "results", "*", "ubench", f"*_{label}[0-9]", "result.json")):
        i = int(os.path.basename(os.path.dirname(p))[-1])
        r = load(p)
        for row in r["rows"]:
            if row.get("status") == "PASS":
                out.setdefault((r["case"], row["variant"], row["mode"]), {})[i] = [x * 1e3 for x in row["pass_ms"]]
    return out


def noise_floor():
    """The emulator against itself: run 2 and run 3 against run 1, as relative MSE, per mode and pass."""
    out = {}
    for (case, variant, mode), runs in emu_runs_frameworks().items():
        for j in (2, 3):
            if 1 in runs and j in runs:
                for idx, name in enumerate(("cold", "warm")):
                    out.setdefault(f"frameworks, {mode}, {name} pass", []).append((runs[1][idx], runs[j][idx]))
    return {g: errors(v) for g, v in out.items()}


def emulator_reference():
    """Every emulator reference value of the validation set (median of the runs, CV, n), simulator or not."""
    ref = {"emulator": "A100 80GB PCIe (gpu1 GPU 2, 108 SMs, 2 for the emulator), 1410 MHz, in-flight series off",
           "frameworks": {f"{c}/{v}/{m}": x for (c, v, m), x in emu_frameworks().items()},
           "hit_probe_cycles_per_step": {f"{v}/{m}": {"median": x[0], "cv": x[1], "n": x[2]} for (v, m), x in emu_probe().items()},
           "suite": {}}
    for name, recs in emu_suite().items():
        keys = sorted({k for r in recs for k, v in (r.get("metrics") or {}).items() if isinstance(v, (int, float))})
        ref["suite"][name] = {"bench": recs[0]["bench"], "n": len(recs),
                              **{k: {"median": med(r["metrics"].get(k) for r in recs), "cv": cv(r["metrics"].get(k) for r in recs)}
                                 for k in keys}}
    for kind in ("low_load", "block_t16k"):
        rows = {}
        for run in raw_runs(kind):
            for r in jsonl(os.path.join(A100, run, "rows.jsonl")):
                if r.get("rc") == 0:
                    rows.setdefault(r["name"], []).append(r["metrics"]["elapsed_us"])
        ref[kind] = {n: {"elapsed_us": med(v), "cv": cv(v), "n": len(v)} for n, v in rows.items()}
    return ref


def simulator_reference():
    """Every 108-SM simulator run of the validation set, per kernel launch (cycles, warp and thread
    instructions, occupancy, L1/L2/DRAM differences), without the multi-megabyte stdout logs."""
    keep = ("name", "cycles", "thread_insts", "occupancy", "w_icount", "l1_acc", "l1_hits", "l2_rd", "l2_rd_hit",
            "dram_rd", "dram_wr")
    ref = {"simulator": "GPU-init-Storage-sim a100_hbm2e_full_40ch (108 SMs, 40 channels, 40 MiB L2, 1410 MHz)", "frameworks": {},
           "hit_probe": {}, "suite": {}}
    for d, vd, variant, mode in sorted(fw_dirs()):
        case = d.split(os.sep)[-3]
        res = load(os.path.join(d, "result.json"))
        status = {(r["variant"], r["mode"]): r.get("status") for r in (res or {}).get("rows", [])}
        if True:
            log, summary = sim_log(vd), os.path.join(vd, "raw/summary.csv")
            if log and os.path.exists(summary):
                rec = list(csv.DictReader(open(summary)))[0]
                ref["frameworks"][f"{case}/{variant}/{mode}"] = {
                    "status": status.get((variant, mode), "unverified"), "run": os.path.relpath(vd, REPO),
                    "storage_reads": rec.get("gids_total_storage_read_requests"),
                    "kernels": [{k: x.get(k) for k in keep} for x in sim_kernels(log)]}
    runs = probe_runs()
    for vd in (glob.glob(os.path.join(runs[-1], "gids", "*_*")) if runs else []):
        if os.path.basename(vd).startswith("bundle_") or not sim_log(vd):
            continue
        ref["hit_probe"][os.path.basename(vd)] = [{k: x.get(k) for k in keep} for x in sim_kernels(sim_log(vd))]
    for name, row in sim_suite().items():
        ref["suite"][name] = row
    return ref


def emu_probe():
    runs = {}
    label = NOSTATS_PROBE_LABEL if COUNTERS == "off" else LABEL  # off: three runs without the counters
    for p in glob.glob(os.path.join(BENCH, "results/90_bam_hit_probe", f"*_{label}[0-9]", "summary.json")):
        for r in load(p)["rows"]:
            if r.get("ubench_cycles_per_step"):
                runs.setdefault((r["variant"], r["mode"] if r["mode"] in ("bam", "direct") else "direct"), []).append(
                    r["ubench_cycles_per_step"])
    return {k: (med(v), cv(v), len(v)) for k, v in runs.items()}


def emu_suite():
    runs = {}
    for step in NOSTATS_SUITE if COUNTERS == "off" else ("bam_untraced", "v_bam_untraced_r2", "v_bam_untraced_r3"):
        for r in jsonl(os.path.join(A100, step, "rows.jsonl")):
            if r.get("rc") == 0:
                runs.setdefault(r["name"], []).append(r)
    return runs


# ------------------------------------------------------------------------------------------------ stats


def errors(pairs):
    """pairs: [(emu, sim)] -> relative MSE, MAPE %, median sim/emu, Pearson r of logs, n."""
    pairs = [(e, s) for e, s in pairs if e and s and e > 0 and s > 0]
    if not pairs:
        return None
    rel = [s / e - 1 for e, s in pairs]
    out = {"n": len(pairs), "rel_mse": statistics.mean(r * r for r in rel), "mape": 100 * statistics.mean(abs(r) for r in rel),
           "median_ratio": statistics.median(s / e for e, s in pairs)}
    if len(pairs) > 2:
        lx, ly = [math.log(e) for e, _ in pairs], [math.log(s) for _, s in pairs]
        out["r_log"] = statistics.correlation(lx, ly) if len(set(lx)) > 1 and len(set(ly)) > 1 else None
    return out


def accel_stats(pairs):
    """Accel-Sim's per-statistic measures over kernels: Pearson r, MAE % (mean |sim-hw|/hw), NRMSE."""
    pairs = [(h, s) for h, s in pairs if h is not None and s is not None]
    if len(pairs) < 2:
        return None
    hw, sim = [h for h, _ in pairs], [s for _, s in pairs]
    nz = [(h, s) for h, s in pairs if h > 0]
    out = {"n": len(pairs), "hw_sum": sum(hw), "sim_sum": sum(sim),
           "mae_pct": 100 * statistics.mean(abs(s - h) / h for h, s in nz) if nz else None,
           "nrmse": math.sqrt(statistics.mean((s - h) ** 2 for h, s in pairs)) / statistics.mean(hw) if statistics.mean(hw) else None}
    out["r"] = statistics.correlation(hw, sim) if len(set(hw)) > 1 and len(set(sim)) > 1 else None
    return out


# ------------------------------------------------------------------------------------------------ tables


def time_points():
    pts = []
    ef, sf = emu_frameworks(), sim_frameworks()
    for k, e in ef.items():
        s = sf.get(k)
        if not s:
            continue
        case, variant, mode = k
        for p in ("cold", "warm"):
            pts.append({"group": f"frameworks, {mode}, {p} pass", "row": f"{case}/{variant}", "emu_us": e[f"{p}_us"],
                        "sim_us": s[f"{p}_us"], "emu_cv": e["warm_cv"] if p == "warm" else None, "sim_status": s["status"]})
    # the same variants, kernels only: the emulator's nsys kernel time against the simulator's cycles over the
    # kernel functions both ran (both passes); the pass times above include the host's launches and syncs
    for mode in ("bam", "direct"):
        per = {}
        for x in nsys_pairs(mode):
            a = per.setdefault(x["row"], [0.0, 0.0])
            a[0] += x["emu_us"]
            a[1] += x["sim_us"]
        for row, (e, s_) in per.items():
            pts.append({"group": f"frameworks, {mode}, kernels only (nsys, both passes)", "row": row, "emu_us": e, "sim_us": s_})
    ep, sp = emu_probe(), sim_probe()
    for k, (e, c, n) in ep.items():
        if k in sp:
            pts.append({"group": f"hit probe, {k[1]}", "row": k[0], "emu_us": e / MHZ, "sim_us": sp[k] / MHZ, "emu_cv": c,
                        "unit_note": "cycles per step / 1410", **({"sim_note": PROBE_NOTES[k]} if k in PROBE_NOTES else {})})
    es, ss = emu_suite(), sim_suite()
    for name, recs in es.items():
        s = ss.get(name)
        if not s or name in SUITE_EXCLUDED:
            continue
        bench = recs[0]["bench"]
        if bench in ("cache", "pattern") and len(s["launches_us"]) >= 2:
            for i, key in enumerate(("itr0_us", "itr1_us") if bench == "cache" else ("p0_us", "p1_us")):
                vals = [r["metrics"].get(key) for r in recs]
                pts.append({"group": "BaM suite, one kernel", "row": f"{name}/{key}", "emu_us": med(vals),
                            "sim_us": s["launches_us"][i], "emu_cv": cv(vals)})
        elif bench in EMU_TIME_US:
            key, scale = EMU_TIME_US[bench]
            vals = [r["metrics"].get(key) for r in recs]
            n = len(s["launches_us"])
            # the program prints its first run (cc and scan run twice): that run's launches where the A100's
            # timeline lines them up, else all of them
            run0 = suite_runs().get(name)
            sim_us = sum(k["cycles"] for k in run0[1]) / MHZ if run0 else s["total_us"]
            pts.append({"group": "BaM suite, one kernel" if n == 1 else "BaM suite, several kernels", "row": name,
                        "emu_us": med(vals) * scale if med(vals) else None, "sim_us": sim_us, "emu_cv": cv(vals)})
    # block rows: low load (16 reads per thread) and 16 k requests
    tag = BLOCK_LABEL or ("20261009" if SIM_LABEL == DATED_LABEL else SIM_LABEL)  # run_bam_block_future_sweep.py --results
    low_sim = os.path.join(GIDS, f"results/block_lowload_{tag}")
    t16_sim = os.path.join(GIDS, f"results/block_future_t16k_{tag}/future_sweep.json")
    lows = {}
    for run in raw_runs("low_load"):
        for r in jsonl(os.path.join(A100, run, "rows.jsonl")):
            if r.get("rc") == 0:
                lows.setdefault(r["name"], []).append(r["metrics"]["elapsed_us"])
    names = {"blk512_ideal_t32_r16": "blk_ideal512_t32_r16_n1_pcie18", "blk512_optane_t32_r16": "blk_optane512_t32_r16_n1_pcie18",
             "blk512_ideal_t1024_r16": "blk_ideal512_t1024_r16_n1_pcie18", "blk512_optane_t1024_r16": "blk_optane512_t1024_r16_n1_pcie18"}
    for en, sn in names.items():
        summary = os.path.join(low_sim, sn, "raw/summary.csv")
        if en in lows and os.path.exists(summary):
            cyc = float(list(csv.DictReader(open(summary)))[0]["tot_sim_cycles"])
            pts.append({"group": "block, low load", "row": en, "emu_us": med(lows[en]), "sim_us": cyc / MHZ, "emu_cv": cv(lows[en])})
    t16 = {}
    for run in raw_runs("block_t16k"):
        for r in jsonl(os.path.join(A100, run, "rows.jsonl")):
            if r.get("rc") == 0:
                t16.setdefault(r["name"], []).append(r["metrics"]["elapsed_us"])
    # The emulator moves no payload over PCIe: take the simulator without the link where it ran so, else its
    # Gen4 row only where the offered bandwidth stays under the link (18 B/cycle x 1410 MHz = 25.4 GB/s).
    sweep = {r["name"]: r for r in (load(t16_sim) or {"rows": []})["rows"]}
    for en, vals in t16.items():
        off, gen4 = sweep.get(en + "_pcieoff"), sweep.get(en + "_pcie18")
        row = off if off and off["status"] == "PASS" else gen4
        if not row or row["status"] != "PASS" or not (row.get("measurement") or {}).get("cycles"):
            continue
        if row is gen4 and row["per_ssd_miops"] * row["ssd_count"] * row["request_bytes"] / 1e3 > 18 * MHZ / 1e3:
            continue  # link-bound in the simulator, no link on the emulator
        pts.append({"group": "block, 16 k requests", "row": row["name"], "emu_us": med(vals),
                    "sim_us": row["measurement"]["cycles"] / MHZ, "emu_cv": cv(vals)})
    if DEVICE_LABEL:
        pts += device_points(lows)
    pts += host_replay_points()
    pts += suite_replay_points()
    return pts


HOST_TIMELINES = os.path.join(EMU, "docs/data/a100_20261009/host_gaps")  # a100/nsys_host_timeline.py


def host_replay_points():
    """Pass times with the host (a100/host_replay.py): each pass's host timeline on the A100 (Nsight Systems,
    BaM's counters off: tl_<mode>.jsonl) replayed with the simulator's kernel times, against the A100's
    unprofiled pass time (the breakdown's eight runs). a100_replay_us replays the A100's own kernel times (the
    trace's time, profiler included). BaM's own device code (--device-label) replays with its kernels too."""
    if COUNTERS != "off":
        return []
    import host_replay as hr
    pts = []
    ef = emu_frameworks()
    for mode in ("direct", "bam"):
        tl = os.path.join(HOST_TIMELINES, f"tl_{mode}.jsonl")
        if not os.path.exists(tl):
            continue
        recs = hr.load([tl])
        c = hr.constants(recs)
        sims = [("", {k: v for k, v in sim_frameworks_all(mode).items()})]
        if mode == "bam" and DEVICE_LABEL:
            dev = {}
            for path in glob.glob(os.path.join(EMU_ROOT, "results", DEVICE_LABEL, "*", "record.json")):
                r = load(path)
                if r.get("status") == "PASS" and r.get("kernels"):
                    dev[(r["case"], r["variant"])] = [{"name": k["kernel"], "cycles": k["cycles"]} for k in r["kernels"]]
            sims.append((", BaM's own code", dev))
        by_file = {}
        for r in recs:
            by_file.setdefault(r["file"], []).append(r)
        for tag, sim in sims:
            cases = {k[0] for k in sim}
            for f, rs in by_file.items():
                name = f[:-len(".sqlite")] if f.endswith(".sqlite") else f
                case = next((x for x in cases if name.startswith(x + "_")), None)
                if case is None or not name.endswith("_" + mode):
                    continue
                variant = name[len(case) + 1:-len(mode) - 1]
                ks, e = sim.get((case, variant)), ef.get((case, variant, mode))
                if not ks or not e:
                    continue
                pos = 0
                for r in sorted(rs, key=lambda x: x["range"]):
                    names = hr.kernel_names(r)
                    mine = ks[pos:pos + len(names)]
                    pos += len(names)
                    if len(mine) != len(names) or any(kernel_base(a["name"]) != kernel_base(b)
                                                      for a, b in zip(mine, names)):
                        break  # the launches do not line up: no replay for this variant
                    p = int(r["range"].split()[-1])
                    sim_ns = hr.replay(r, c, [k["cycles"] / MHZ * 1e3 for k in mine], window="events",
                                       host_scale=hr.HOST_SCALE)
                    own_ns = hr.replay(r, c, window="events", host_scale=hr.HOST_SCALE)
                    if not sim_ns or not own_ns:
                        continue
                    pts.append({"group": f"frameworks, {mode}{tag}, {'cold' if p == 0 else 'warm'} pass (host replay)",
                                "row": f"{case}/{variant}", "emu_us": e["cold_us"] if p == 0 else e["warm_us"],
                                "sim_us": sim_ns / 1e3, "a100_replay_us": own_ns / 1e3})
    return pts


# the simulator's compatibility shim flushes BaM's page cache with its own kernel
SUITE_KERNEL_ALIAS = {"gids_bam_compat_flush_kernel": "__flush"}


@functools.lru_cache(maxsize=None)
def suite_runs():
    """BaM's programs on the A100 (tl_suite_multi.jsonl: Nsight Systems, counters off, one range per run each
    program times with its event pair): the first run's host timeline and the simulator's launches of that run (the
    same kernel functions in the same order, found in the simulator's launches): name -> (timeline, kernels)."""
    tl = os.path.join(HOST_TIMELINES, "tl_suite_multi.jsonl")
    if COUNTERS != "off" or not os.path.exists(tl):
        return {}
    import host_replay as hr
    ss, out = sim_suite(), {}
    base = lambda n: SUITE_KERNEL_ALIAS.get(kernel_base(n), kernel_base(n))
    for r in hr.load([tl]):
        name = os.path.basename(r["file"]).removeprefix("nsys_").removesuffix(".sqlite")
        s = ss.get(name)
        if r["range"] != "run 0" or not s:
            continue
        want = [base(n) for n in hr.kernel_names(r)]
        have = [base(k["name"]) for k in s["kernels"]]
        pos = next((i for i in range(len(have) - len(want) + 1) if have[i:i + len(want)] == want), None)
        if want and pos is not None:
            out[name] = (r, s["kernels"][pos:pos + len(want)])
    return out


def suite_replay_points():
    """BaM's programs with the host (a100/host_replay.py): the first run's host timeline on the A100 replayed with
    the simulator's kernels of that run, against the time the program prints on the A100 (the suite's three
    counters-off runs, unprofiled). a100_replay_us replays the A100's own kernel times."""
    runs = suite_runs()
    if not runs:
        return []
    import host_replay as hr
    c = hr.constants([r for r, _ in runs.values()])
    es, pts = emu_suite(), []
    for name, (r, ks) in sorted(runs.items()):
        recs = es.get(name)
        if not recs or name in SUITE_EXCLUDED or recs[0]["bench"] not in EMU_TIME_US:
            continue
        key, scale = EMU_TIME_US[recs[0]["bench"]]
        vals = [x["metrics"].get(key) for x in recs]
        sim_ns = hr.replay(r, c, [k["cycles"] / MHZ * 1e3 for k in ks], window="events", host_scale=hr.HOST_SCALE)
        own_ns = hr.replay(r, c, window="events", host_scale=hr.HOST_SCALE)
        if not sim_ns or not own_ns or not med(vals):
            continue
        pts.append({"group": f"BaM suite, {'one kernel' if len(ks) == 1 else 'several kernels'} (host replay)",
                    "row": name, "emu_us": med(vals) * scale, "sim_us": sim_ns / 1e3, "a100_replay_us": own_ns / 1e3,
                    "emu_cv": cv(vals), "kernels_us": sum(k["cycles"] for k in ks) / MHZ})
    return pts


def device_points(lows):
    """BaM's own device code on the simulated SMs (docs/bam_device_code_20261011.md): the framework workloads in
    bam mode (a100/run_simdev_frameworks.py under results/DEVICE_LABEL) against the same A100 references, kernels
    only (nsys, both passes) and warm pass; BaM's block at low load and the hit probe's one-warp cell
    (results/its_20261011/final9)."""
    pts = []
    ef = emu_frameworks()
    nsys = {}
    prof = NOSTATS_NSYS.format(mode="bam") if COUNTERS == "off" else "vprof_fw_bam_nsys"
    for rec in jsonl(os.path.join(A100, prof, "profile.jsonl")):
        if rec.get("rc") != 0 or not rec["name"].endswith("_bam"):
            continue
        ks = {}
        for name, k in ((rec.get("summary") or {}).get("kernels") or {}).items():
            if not k.get("emulator"):
                ks[kernel_base(name)] = ks.get(kernel_base(name), 0) + k["total_ms"] * 1e3
        nsys[rec["name"][:-len("_bam")]] = ks
    for path in sorted(glob.glob(os.path.join(EMU_ROOT, "results", DEVICE_LABEL, "*", "record.json"))):
        r = load(path)
        if r.get("status") != "PASS" or not r.get("pass_cycles"):
            continue
        row = f"{r['case']}/{r['variant']}"
        sim = {}
        for k in r.get("kernels") or []:
            sim[kernel_base(k["kernel"])] = sim.get(kernel_base(k["kernel"]), 0) + k["cycles"] / MHZ
        emu = nsys.get(f"{r['case']}_{r['variant']}", {})
        both = emu.keys() & sim.keys()
        if both:
            pts.append({"group": "frameworks, bam, BaM's own code, kernels only (nsys, both passes)", "row": row,
                        "emu_us": sum(emu[b] for b in both), "sim_us": sum(sim[b] for b in both)})
        e = ef.get((r["case"], r["variant"], "bam"))
        if e:
            pts.append({"group": "frameworks, bam, BaM's own code, warm pass", "row": row, "emu_us": e["warm_us"],
                        "sim_us": r["pass_cycles"][-1] / MHZ, "emu_cv": e["warm_cv"]})
    final = os.path.join(EMU_ROOT, "results", DEVICE_DIR)
    for en in ("blk512_ideal_t32_r16", "blk512_optane_t32_r16", "blk512_ideal_t1024_r16", "blk512_optane_t1024_r16"):
        log = os.path.join(final, en, "stdout.log")
        cyc = re.findall(r"gpu_tot_sim_cycle = (\d+)", open(log, errors="replace").read()) if os.path.exists(log) else []
        if en in lows and cyc:
            pts.append({"group": "block, low load, BaM's own code", "row": en, "emu_us": med(lows[en]),
                        "sim_us": int(cyc[-1]) / MHZ, "emu_cv": cv(lows[en])})
    hit = os.path.join(final, "hit", "stdout.log")
    ep = emu_probe()
    if os.path.exists(hit) and ("chase_p1_w1", "bam") in ep:
        ks = [int(m[2]) for m in KERNEL_RE.findall(open(hit, errors="replace").read())]
        if len(ks) >= 2:
            pts.append({"group": "hit probe, bam, BaM's own code", "row": "chase_p1_w1",
                        "emu_us": ep[("chase_p1_w1", "bam")][0] / MHZ, "sim_us": ks[1] / 256 / MHZ})
    return pts


def l2_rd_atom(m, key):
    """ncu read sectors plus atomic and reduction sectors: the simulator counts atomics and reductions under
    L2 GLOBAL_ACC_R (groupby_agg: 32,768 read + 198,554 atom + 131,020 red = its 362,381)."""
    if m.get(key) is None:
        return None
    return m[key] + (m.get("lts__t_sectors_srcunit_tex_op_atom.sum") or 0) + (m.get("lts__t_sectors_srcunit_tex_op_red.sum") or 0)


def metric_pairs(m, k):
    return {
        "cycles": (m.get("gpc__cycles_elapsed.avg"), k.get("cycles")),
        "warp instructions": (m.get("smsp__inst_executed.sum"), k.get("w_icount")),
        "thread instructions": (m.get("smsp__thread_inst_executed.sum"), k.get("thread_insts")),
        "L1 global-load sectors": (m.get("l1tex__t_sectors_pipe_lsu_mem_global_op_ld.sum"), k.get("l1_acc")),
        "L1 global-load hits": (m.get("l1tex__t_sectors_pipe_lsu_mem_global_op_ld_lookup_hit.sum"), k.get("l1_hits")),
        "L2 read + atomic sectors": (l2_rd_atom(m, "lts__t_sectors_srcunit_tex_op_read.sum"), k.get("l2_rd")),
        "L2 read + atomic hits": (l2_rd_atom(m, "lts__t_sectors_srcunit_tex_op_read_lookup_hit.sum"), k.get("l2_rd_hit")),
        "DRAM read sectors": (m.get("dram__sectors_read.sum"), k.get("dram_rd")),
        "DRAM write sectors": (m.get("dram__sectors_write.sum"), k.get("dram_wr")),
        "occupancy %": (m.get("sm__warps_active.avg.pct_of_peak_sustained_active"), k.get("occupancy"))}


def probe_kernel_pairs():
    """The hit probe's direct and software-path cells, the warm pass's one kernel on both sides."""
    runs = probe_runs()
    out = []
    if not runs:
        return out
    for rec in jsonl(os.path.join(A100, "vprof_probe_direct", "profile.jsonl")):
        if rec.get("rc") != 0 or len(rec.get("rows") or []) != 1:
            continue
        variant = rec["name"][len("probe_"):-len("_direct")]
        vd = os.path.join(runs[-1], "gids", f"{variant}_direct")
        log = sim_log(vd)
        ks = sim_kernels(log) if log and os.path.exists(os.path.join(vd, "raw/summary.csv")) else []
        # a finished run: warm-up launch and two passes, the last one the same function ncu measured
        if len(ks) >= 3 and "cycles" in ks[-1] and kernel_base(ks[-1]["name"]) == kernel_base(rec["rows"][0]["kernel"]):
            out.append({"row": f"hit probe/{variant}", "kernel": ks[-1]["name"], "hw_kernel": rec["rows"][0]["kernel"][:80],
                        "pairs": metric_pairs(rec["rows"][0]["metrics"], ks[-1])})
    return out


def kernel_pairs():
    """Direct mode, warm pass: ncu rows (vprof_fw_direct) against the simulator's kernels, in launch order."""
    recs = jsonl(os.path.join(A100, "vprof_fw_direct", "profile.jsonl"))
    sf = sim_frameworks()
    out, skipped = probe_kernel_pairs(), []
    for rec in recs:
        name = rec["name"].replace("_direct_kreplay", "_direct")  # kernel replay where application replay failed
        if not name.endswith("_direct") or rec.get("rc") != 0:
            continue
        case = next((c for c in {k[0] for k in sf} if name.startswith(c + "_")), None)
        if case is None:
            continue
        variant = name[len(case) + 1:-len("_direct")]
        s = sf.get((case, variant, "direct"))
        hw = rec.get("rows") or []
        if not s or len(hw) != len(s["kernels"]):
            skipped.append((name, len(hw), len(s["kernels"]) if s else None))
            continue
        for h, k in zip(hw, s["kernels"]):
            out.append({"row": f"{case}/{variant}", "kernel": k["name"], "hw_kernel": h["kernel"][:80],
                        "pairs": metric_pairs(h["metrics"], k)})
    return out, skipped


MANGLED = re.compile(r"_ZN2bw(\d+)(\w+)")
MANGLED_GLOBAL = re.compile(r"_Z(\d+)(\w+)")
DEMANGLED = re.compile(r"bw::(\w+)")


def kernel_base(name):
    """refine_distances from '_ZN2bw16refine_distancesINS_6...' or 'void bw::refine_distances<bw::Bam<float>>(...)';
    DeviceScanKernel from '_ZN3cub17CUB_200200_900_NS16DeviceScanKernelI...' (a nested name's last part)."""
    m = MANGLED.match(name) or MANGLED_GLOBAL.match(name)
    if m:
        return m.group(2)[:int(m.group(1))]
    if name.startswith("_ZN"):
        i, last = 3, None
        while i < len(name) and name[i].isdigit():
            j = i
            while j < len(name) and name[j].isdigit():
                j += 1
            last, i = name[j:j + int(name[i:j])], j + int(name[i:j])
        if last:
            return last
    m = DEMANGLED.search(name)
    return m.group(1) if m else name.split("(")[0].split("<")[0].split()[-1]


def nsys_pairs(mode):
    """Per variant and kernel function, both passes: the emulator's kernel time (nsys) against the simulator's
    cycles at 1410 MHz."""
    sf = sim_frameworks_all(mode)
    out = []
    prof = NOSTATS_NSYS.format(mode=mode) if COUNTERS == "off" else f"vprof_fw_{mode}_nsys"
    for rec in jsonl(os.path.join(A100, prof, "profile.jsonl")):
        if rec.get("rc") != 0 or not rec["name"].endswith(f"_{mode}"):
            continue
        case = next((c for c in {k[0] for k in sf} if rec["name"].startswith(c + "_")), None)
        if case is None:
            continue
        variant = rec["name"][len(case) + 1:-len(mode) - 1]
        ks = sf.get((case, variant))
        if not ks:
            continue
        emu, launches = {}, {}
        for name, k in ((rec.get("summary") or {}).get("kernels") or {}).items():
            if k.get("emulator"):
                continue
            emu[kernel_base(name)] = emu.get(kernel_base(name), 0) + k["total_ms"] * 1e3
            launches[kernel_base(name)] = launches.get(kernel_base(name), 0) + k.get("count", 0)
        sim = {}
        for k in ks:
            sim[kernel_base(k["name"])] = sim.get(kernel_base(k["name"]), 0) + k.get("cycles", 0) / MHZ
        for base in emu.keys() & sim.keys():
            out.append({"row": f"{case}/{variant}", "kernel": base, "emu_us": emu[base], "sim_us": sim[base],
                        "emu_launches": launches[base]})
    return out


@functools.lru_cache(maxsize=None)
def sim_frameworks_all(mode):
    """(case, variant) -> every kernel launch of the simulator's run in this mode (both passes)."""
    out = {}
    for d, vd, variant, m in fw_dirs():
        if m != mode:
            continue
        case = d.split(os.sep)[-3]
        log = sim_log(vd)
        if log and os.path.exists(os.path.join(vd, "raw/summary.csv")):
            out[(case, variant)] = sim_kernels(log)
    return out


def suite_nsys_pairs():
    """BaM's suite rows (vprof_suite_nsys): per kernel function, the emulator's kernel time against the
    simulator's cycles at 1410 MHz over the same launches."""
    sims = {}
    label = SIM_LABEL_BAM or SIM_LABEL
    if label != DATED_LABEL:
        dirs = glob.glob(os.path.join(GIDS, f"results/validation_suite108_*_{label}", "*"))
    else:
        dirs = [os.path.join(GIDS, "results/bam_artifact_suite_20261006", n) for n in os.listdir(
                os.path.join(GIDS, "results/bam_artifact_suite_20261006"))] + glob.glob(
                os.path.join(GIDS, "results/validation_suite108_*_20261009", "*"))
    for d in dirs:
        name = os.path.basename(d)
        if "sm22" in name and "validation_suite108" not in d:
            continue  # the 22-SM originals; the 108-SM reruns stand in
        log = sim_log(d) if os.path.isdir(d) else None
        if log:
            sims[name] = sim_kernels(log)
    out = []
    for rec in jsonl(os.path.join(A100, NOSTATS_SUITE_NSYS if COUNTERS == "off" else "vprof_suite_nsys", "profile.jsonl")):
        name = rec["name"].removeprefix("nsys_")
        ks = sims.get(name)
        if rec.get("rc") != 0 or not ks:
            continue
        emu, sim = {}, {}
        for kn, k in ((rec.get("summary") or {}).get("kernels") or {}).items():
            if not k.get("emulator"):
                emu[kernel_base(kn)] = emu.get(kernel_base(kn), 0) + k["total_ms"] * 1e3
        for k in ks:
            sim[kernel_base(k["name"])] = sim.get(kernel_base(k["name"]), 0) + k.get("cycles", 0) / MHZ
        for base in emu.keys() & sim.keys():
            out.append({"row": name, "kernel": base, "emu_us": emu[base], "sim_us": sim[base]})
    return out


def range_pairs():
    """bam mode, whole run (both passes): the emulator's app-range totals minus an emulator-alone baseline of the
    same shape (2 CTAs x 8 warps, 16 queues; per ns of the range) against the simulator's totals over all kernels.
    The simulator runs BaM's queue protocol as backend micro-ops, not instructions, so the instruction gap includes
    the protocol's code; the emulator's per-command work stays in (small next to the workloads)."""
    if COUNTERS == "off":  # the range profiles ran with BaM's statistics counters
        return []
    recs = jsonl(os.path.join(A100, "vprof_fw_bam_range", "profile.jsonl"))
    base = next((r for r in recs if r["name"].startswith("idle_baseline") and r.get("rows")), None)
    if not base:
        return []
    bm = base["rows"][0]["metrics"]
    bdur = bm["gpu__time_duration.sum"]
    rate = {k: bm.get(k, 0) / bdur for k in ("smsp__inst_executed.sum", "lts__t_sectors_srcunit_tex_op_read.sum",
                                             "lts__t_sectors_srcunit_tex_op_atom.sum", "lts__t_sectors_srcunit_tex_op_red.sum",
                                             "l1tex__t_sectors_pipe_lsu_mem_global_op_ld.sum")}
    sims = sim_frameworks_all("bam")
    out = []
    for rec in recs:
        if rec.get("rc") != 0 or not rec.get("rows") or not rec["name"].endswith("_bam"):
            continue
        case = next((c for c in {k[0] for k in sims} if rec["name"].startswith(c + "_")), None)
        if case is None:
            continue
        variant = rec["name"][len(case) + 1:-len("_bam")]
        ks = sims.get((case, variant))
        if not ks:
            continue
        m = rec["rows"][0]["metrics"]
        dur = m["gpu__time_duration.sum"]
        emu = {k: m.get(k, 0) - rate[k] * dur for k in rate}
        out.append({"row": f"{case}/{variant}", "range_ns": dur,
                    "warp instructions": (emu["smsp__inst_executed.sum"], sum(k.get("w_icount", 0) for k in ks)),
                    "L1 global-load sectors": (emu["l1tex__t_sectors_pipe_lsu_mem_global_op_ld.sum"],
                                               sum(k.get("l1_acc", 0) for k in ks)),
                    "L2 read + atomic sectors": (emu["lts__t_sectors_srcunit_tex_op_read.sum"] + emu["lts__t_sectors_srcunit_tex_op_atom.sum"]
                                                 + emu["lts__t_sectors_srcunit_tex_op_red.sum"], sum(k.get("l2_rd", 0) for k in ks))})
    return out


def collect():
    """Every paired point behind the tables (what --snapshot archives and --from-snapshot reads back)."""
    kp, skipped = kernel_pairs()
    return {"time": time_points(), "kernels": kp, "unpaired": skipped, "storage_reads": io_pairs(),
            "emulator_noise_floor": noise_floor(), "bam_range": range_pairs(), "suite_kernels": suite_nsys_pairs(),
            "nsys": {mode: nsys_pairs(mode) for mode in ("bam", "direct")}}


def render(d):
    pts = d["time"]
    groups = {}
    for p in pts:
        groups.setdefault(p["group"], []).append(p)
    rows = []
    for g in sorted(groups):
        e = errors([(p["emu_us"], p["sim_us"]) for p in groups[g]])
        if e:
            rows.append([g, e["n"], num(e["rel_mse"]), num(e["mape"], ".1f"), num(e["median_ratio"], ".2f"), num(e.get("r_log"), ".3f")])
    print("### Time: simulator against emulator\n")
    print(table(["group", "n", "relative MSE", "MAPE %", "median sim/emu", "r (log)"], rows))
    notes = [f"{p['group']} {p['row']} ({p['sim_note']})" for p in pts if p.get("sim_note")]
    if notes:
        print("\nSimulator cells from another pass: " + "; ".join(notes))
    nf = d["emulator_noise_floor"]
    if nf:
        print("\nThe emulator against itself (runs 2 and 3 against run 1):\n")
        print(table(["group", "n", "relative MSE", "MAPE %", "median ratio"],
                    [[g, e["n"], num(e["rel_mse"], ".4f"), num(e["mape"], ".2f"), num(e["median_ratio"], ".3f")]
                     for g, e in sorted(nf.items()) if e]))
    kp, skipped = d["kernels"], d["unpaired"]
    print(f"\n### Internal metrics, direct mode, warm-pass kernels ({len(kp)} kernels; {len(skipped)} variants unpaired)\n")
    mrows = []
    for metric in (kp[0]["pairs"] if kp else {}):
        st = accel_stats([p["pairs"][metric] for p in kp])
        if st:
            mrows.append([metric, st["n"], num(st.get("r"), ".3f"), num(st.get("mae_pct"), ".1f"), num(st.get("nrmse"), ".2f"),
                          num(st["sim_sum"] / st["hw_sum"] if st["hw_sum"] else None, ".2f")])
    print(table(["statistic", "kernels", "Pearson r", "MAE %", "NRMSE", "sim / hw (sum)"], mrows))
    if skipped:
        print("\nunpaired (ncu kernels, simulator kernels):", skipped[:20])
    for mode in ("bam", "direct"):
        st = errors([(x["emu_us"], x["sim_us"]) for x in d["nsys"][mode]])
        if st:
            print(f"\n### Kernel time by function, {mode} mode, both passes (nsys against simulator cycles)\n")
            print(f"{st['n']} kernel functions: relative MSE {num(st['rel_mse'])}, MAPE {num(st['mape'], '.1f')} %, "
                  f"median sim/emu {num(st['median_ratio'], '.2f')}, r (log) {num(st.get('r_log'), '.3f')}")
    sp = d["suite_kernels"]
    st = errors([(x["emu_us"], x["sim_us"]) for x in sp])
    if st:
        print(f"\n### Kernel time by function, BaM's suite rows (nsys against simulator cycles)\n")
        print(f"{st['n']} kernel functions over {len({x['row'] for x in sp})} rows: relative MSE {num(st['rel_mse'])}, "
              f"MAPE {num(st['mape'], '.1f')} %, median sim/emu {num(st['median_ratio'], '.2f')}, r (log) {num(st.get('r_log'), '.3f')}")
        print(table(["row", "kernel", "emulator us", "simulator us", "sim/emu"],
                    [[x["row"], x["kernel"], num(x["emu_us"], ".1f"), num(x["sim_us"], ".1f"), num(x["sim_us"] / x["emu_us"], ".2f")]
                     for x in sp]))
    rp = d["bam_range"]
    if rp:
        print(f"\n### bam mode, whole run: emulator range minus the emulator alone, against the simulator ({len(rp)} variants)\n")
        rows = []
        for metric in ("warp instructions", "L1 global-load sectors", "L2 read + atomic sectors"):
            st = accel_stats([x[metric] for x in rp])
            rows.append([metric, st["n"], num(st.get("r"), ".3f"), num(st.get("mae_pct"), ".1f"),
                         num(st["sim_sum"] / st["hw_sum"] if st["hw_sum"] else None, ".2f"),
                         num(statistics.median(x[metric][1] / x[metric][0] for x in rp if x[metric][0] > 0), ".2f")])
        print(table(["statistic", "variants", "Pearson r", "MAE %", "sim / emu (sum)", "median sim / emu"], rows))
    io = d["storage_reads"]
    if io:
        exact = sum(1 for x in io if x["emu_read_io"] == x["sim_storage_reads"])
        st = errors([(x["emu_read_io"], x["sim_storage_reads"]) for x in io])
        print(f"\n### Storage reads, bam mode ({len(io)} variants)\n")
        print(f"BaM's read_io counters on the emulator against the simulator's storage read requests: {exact} of "
              f"{len(io)} equal; " + (f"MAPE {num(st['mape'], '.2f')} %, median sim/emu {num(st['median_ratio'], '.3f')}"
                                      if st else "no nonzero pairs"))
        print(table(["variant", "emulator read_io", "emulator device commands", "simulator storage reads"],
                    [[x["row"], num(x["emu_read_io"], ".0f"), num(x["emu_device_commands"], ".0f"),
                      num(x["sim_storage_reads"], ".0f")] for x in sorted(io, key=lambda x: x["row"])]))


SNAPSHOT = os.path.join(EMU, "docs/data/a100_20261009/validation")


def main():
    global SIM_LABEL, SIM_LABEL_BAM, COUNTERS, CASE_LABEL_BAM, DEVICE_LABEL, BLOCK_LABEL, DEVICE_DIR
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--snapshot", action="store_true",
                    help=f"also write the points and references to {SNAPSHOT} (validation_<sim-label> for another label)")
    ap.add_argument("--from-snapshot", action="store_true", help="the tables from the archived points.json alone")
    ap.add_argument("--snapshot-name", default=None,
                    help="the snapshot's directory next to validation/ (default: validation_<sim-label>), for "
                         "another set of device-code runs on the same simulator labels")
    ap.add_argument("--sim-label", default=SIM_LABEL,
                    help="the simulator runs' label (v108cfg_20261010: the A100-measured configs, direct mode)")
    ap.add_argument("--sim-label-bam", default=None,
                    help="the simulator's BaM runs (frameworks' bam mode, hit probe, BaM's programs) under this label")
    ap.add_argument("--case-label-bam", action="append", default=[], metavar="CASE=LABEL",
                    help="one case's bam-mode framework runs under their own label (repeatable)")
    ap.add_argument("--device-label", default=None,
                    help="also BaM's own device code on the simulator: framework records under "
                         "gpu_emulator/results/<label> (a100/run_simdev_frameworks.py), block and hit-probe "
                         "runs under results/its_20261011/final9")
    ap.add_argument("--device-dir", default=DEVICE_DIR,
                    help="BaM's own code's block rows and hit probe under gpu_emulator/results (default %(default)s)")
    ap.add_argument("--block-label", default=None,
                    help="the raw-queue sweeps (results/block_lowload_<label>, block_future_t16k_<label>) under this "
                         "label; default the --sim-label's")
    ap.add_argument("--counters", choices=["on", "off"], default="on",
                    help="off: the A100's references measured again on 2026-10-11, BaM without its statistics "
                         f"counters (no_stats.patch): {NOSTATS_FW_LABEL}1-8, {NOSTATS_NSYS.format(mode='{mode}')}, "
                         f"{NOSTATS_PROBE_LABEL}1-3, {', '.join(NOSTATS_SUITE)}, {NOSTATS_SUITE_NSYS}, "
                         f"{NOSTATS_RAW.format(kind='{kind}', i='1-3')}")
    a = ap.parse_args()
    snapshot = SNAPSHOT if a.sim_label == SIM_LABEL else f"{SNAPSHOT}_{a.sim_label}"
    if a.snapshot_name:
        snapshot = os.path.join(os.path.dirname(SNAPSHOT), a.snapshot_name)
    SIM_LABEL, SIM_LABEL_BAM, COUNTERS = a.sim_label, a.sim_label_bam, a.counters
    CASE_LABEL_BAM = dict(x.split("=", 1) for x in a.case_label_bam)
    DEVICE_LABEL = a.device_label
    BLOCK_LABEL = a.block_label
    DEVICE_DIR = a.device_dir
    if a.from_snapshot:
        render(load(os.path.join(snapshot, "points.json")))
        return
    d = collect()
    d["settings"] = {"sim_label": SIM_LABEL, "sim_label_bam": SIM_LABEL_BAM or SIM_LABEL, "counters": COUNTERS,
                     "case_label_bam": CASE_LABEL_BAM, "device_label": DEVICE_LABEL,
                     "block_label": BLOCK_LABEL, "device_dir": DEVICE_DIR}
    render(d)
    if a.snapshot:
        os.makedirs(snapshot, exist_ok=True)
        with open(os.path.join(snapshot, "points.json"), "w") as f:
            json.dump(d, f, indent=1)
        if snapshot == SNAPSHOT:
            with open(os.path.join(snapshot, "emulator_reference.json"), "w") as f:
                json.dump(emulator_reference(), f, indent=1)
        with open(os.path.join(snapshot, f"simulator_{SIM_LABEL.split('_')[0]}.json"), "w") as f:
            json.dump(simulator_reference(), f, indent=1)


if __name__ == "__main__":
    main()
