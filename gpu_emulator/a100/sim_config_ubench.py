#!/usr/bin/env python3
"""The config microbenchmarks on the simulator, next to the A100's (a100/analyze_config_ubench.py): the
simulator side of the A100 config calibration (docs/a100_results_20261009.md#the-a100-configs).

  l2    gids/ubench/memory_order/l2map_sim: L2 hit latency per line, from SM 0 and from an SM on the L2's
        side B (the first id of -gpgpu_l2_far_sms, else 70)
  tlb   gids_vm_translation_probe chases with 2 MiB pages: L1 TLB hit, GPC TLB hit (8 regions x 3 pages in one
        GPC set), shared TLB hit (9 regions: the 8-way GPC set overflows) from SM 0 and the side-B SM, and a
        walk (4,608 regions, beyond the GPC and shared TLBs; two rounds)
  mo    gids/ubench/memory_order/{mo,mo_fence,mo_extra}_sim (MO_TP_WARPS=1; mo's single-thread tests on the side-B
        SM, MO_SM)

Every run goes through gids/ubench/run_sim_probe.sh into OUT/<run>/; --opts adds config lines to every run,
--vm-profile adds a translation profile (with -vm_mode full) to the tlb runs. --report prints the comparison
of OUT with the A100 values without running anything.

    python3 a100/sim_config_ubench.py --build ../AccelSim2-GIDS/gpu-simulator/build/release/gpgpu-sim \\
        --config ../AccelSim2-GIDS/gids/configs/accelsim/canonical/a100_hbm2e_full_40ch.gpgpusim.config \\
        --vm-profile ../AccelSim2-GIDS/gids/configs/vm/ampere_a100.vm.config --out results/sim_cfg/<tag>
"""
import argparse
import concurrent.futures as futures
import json
import os
import re
import statistics
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.normpath(os.path.join(HERE, "../.."))
GIDS = os.path.join(REPO, "AccelSim2-GIDS/gids")
RUN = os.path.join(GIDS, "ubench/run_sim_probe.sh")
MO = os.path.join(GIDS, "ubench/memory_order")
VM_PROBE = os.path.join(REPO, "AccelSim2-GIDS/gpu_benchmark/benchmarks/prepare/bin/gids_vm_translation_probe")
ARCHIVE = os.path.join(REPO, "gpu_emulator/docs/data/a100_20261009/config_ubench")

CH2M = "--mode chase --chase-page-bytes 2097152"
GPC_SET = "--chase-region-bytes 33554432 --chase-set-lines 8 --chase-set-start 25 --chase-set 5"
TLB_LINES = "-vm_page_size 2097152;-vm_phys_mem_size 274877906944"
# The A100 (docs/data/a100_20261009/config_ubench, SM cycles): extra cycles over an L1 TLB hit for a GPC TLB hit
# (l1_reach), a shared TLB hit from an SM on each L2 side (median of the sweeps from SMs 0, 2 and 14) and a walk
# (reach2m past 2,304 ranges); L2 hits of a pointer chase (l2_map: same side, other side at far latency, all)
A100 = {"gpc": 10.2, "shared_a": 121.0, "shared_b": 174.0, "walk": 461.0,
        "l2_near": 216.0, "l2_far": 370.0, "l2_far_mean": 334.0, "l2_mean": 274.0}


def config_value(text, key):
    m = None
    for m in re.finditer(rf"^{re.escape(key)}\s+(\S+)", text, re.M):
        pass
    return m.group(1) if m else None


def side_b_sm(config, opts):
    lines = open(config).read() + "\n" + opts.replace(";", "\n")
    far = config_value(lines, "-gpgpu_l2_far_sms")
    return int(re.match(r"\d+", far).group(0)) if far else 70


def profile_lines(path):
    if not path:
        return ""
    return ";".join(l.split("#", 1)[0].strip() for l in open(path) if l.split("#", 1)[0].strip())


def jobs(a):
    sb = side_b_sm(a.config, a.opts)
    out = []
    if "l2" in a.groups:
        for sm in (0, sb):
            out.append((f"l2map_sm{sm}", "", [os.path.join(MO, "l2map_sim"), "--sm", str(sm), "--lines", "256",
                                               "--reps", "16", "--dump"], {}))
    if "tlb" in a.groups:
        tlb = ";".join(x for x in ("-vm_mode full", profile_lines(a.vm_profile), TLB_LINES) if x)
        cases = {"tlb_l1_sm0": f"{CH2M} --chase-region-bytes 2097152 --chase-sms 0 --chase-regions 16 --bytes 67108864 --iters 6",
                 "tlb_gpc_sm0": f"{CH2M} {GPC_SET} --chase-sms 0 --chase-regions 8 --chase-pages 3 --bytes 103079215104 --iters 6",
                 "tlb_shared_sm0": f"{CH2M} {GPC_SET} --chase-sms 0 --chase-regions 9 --chase-pages 3 --bytes 103079215104 --iters 6",
                 f"tlb_l1_sm{sb}": f"{CH2M} --chase-region-bytes 2097152 --chase-sms {sb} --chase-regions 16 --bytes 67108864 --iters 6",
                 f"tlb_shared_sm{sb}": f"{CH2M} {GPC_SET} --chase-sms {sb} --chase-regions 9 --chase-pages 3 --bytes 103079215104 --iters 6",
                 "tlb_walk_sm0": f"{CH2M} --chase-region-bytes 33554432 --chase-sms 0 --chase-regions 4608 --chase-pages 1 --bytes 154618822656 --iters 2"}
        for name, args in cases.items():
            out.append((name, tlb, [VM_PROBE] + args.split(), {}))
    if "mo" in a.groups:
        # mo_ubench's single-thread tests on the side-B SM (MO_SM): one block per kernel would otherwise land on
        # the next SM each time, alternating L2 halves, while the A100 ran them all remote from the probe's line
        # (its atomics at the far latency, 379 cycles)
        out += [("mo", "", [os.path.join(MO, "mo_sim"), "256", "64"], {"MO_TP_WARPS": "1", "MO_SM": str(sb)}),
                ("mo_fence", "", [os.path.join(MO, "mo_fence_sim")], {}),
                ("mo_extra", "", [os.path.join(MO, "mo_extra_sim")], {})]
    return out


def run_one(a, name, lines, cmd, env):
    opts = ";".join(x for x in (a.opts, lines) if x)
    full = [RUN, a.build, a.config, os.path.join(a.out, name)] + (["-o", opts] if opts else []) + ["--"] + cmd
    r = subprocess.run(full, env={**os.environ, **env}, capture_output=True, text=True, timeout=a.timeout)
    return name, r.returncode


# ------------------------------------------------------------------------------------------------- report


def stdout(out, name):
    p = os.path.join(out, name, "stdout.log")
    return open(p, errors="replace").read() if os.path.exists(p) else ""


def chase(out, name):
    m = re.findall(r"VM_PROBE_CHASE chain=\d+ sm=-?\d+ placed=(-?\d+) accesses=\d+ rounds=\d+ last_round_cycles=\d+ "
                   r"per_access=(\S+)", stdout(out, name))
    return float(m[0][1]) / 4.0 if m else None  # %clock64 is 4 x the core cycles


def l2map(out, name):
    m = re.search(r"L2MAP_LINES sm=\d+ pass=0 cycles=(.*)", stdout(out, name))
    return [int(x) / 4.0 for x in m.group(1).split(",")] if m else []


def mo_values(out):
    v = {}
    for line in stdout(out, "mo").splitlines():
        m = re.match(r"MO_UBENCH (\S+) warps=1 iters=\d+ cyc=([\d.]+)", line)
        if m:
            v[m.group(1)] = float(m.group(2)) / 4.0
    for line in stdout(out, "mo_fence").splitlines():
        m = re.match(r"MO_FENCE (\S+) (\S+) gap=\d+ fence_cyc=([\d.]+)", line)
        if m:
            v.setdefault(f"one {m.group(1)} after {m.group(2)}", []).append(float(m.group(3)) / 4.0)
    for line in stdout(out, "mo_extra").splitlines():
        m = re.match(r"MO_EXTRA neighbor_loads=(\d) fence_cyc=([\d.]+)", line)
        if m:
            v[f"fence .gpu, neighbour loads {m.group(1)}"] = float(m.group(2)) / 4.0
    return {k: (statistics.median(x) if isinstance(x, list) else x) for k, x in v.items()}


def hw_mo(directory):
    """The same probes on a GPU (median of the repetitions)."""
    import glob
    v = {}
    for f in glob.glob(os.path.join(directory, "gpu_rep*.txt")):
        for line in open(f):
            m = re.match(r"MO_UBENCH (\S+) warps=1 iters=\d+ cyc=([\d.]+)", line)
            if m:
                v.setdefault(m.group(1), []).append(float(m.group(2)))
    for f in glob.glob(os.path.join(directory, "gpu_fence_rep*.txt")):
        for line in open(f):
            m = re.match(r"MO_FENCE (\S+) (\S+) gap=\d+ fence_cyc=([\d.]+)", line)
            if m:
                v.setdefault(f"one {m.group(1)} after {m.group(2)}", []).append(float(m.group(3)))
    p = os.path.join(directory, "gpu_extra.txt")
    if os.path.exists(p):
        for line in open(p):
            m = re.match(r"MO_EXTRA neighbor_loads=(\d) fence_cyc=([\d.]+)", line)
            if m:
                v[f"fence .gpu, neighbour loads {m.group(1)}"] = [float(m.group(2))]
    return {k: statistics.median(x) for k, x in v.items()}


def num(x, spec=".1f"):
    return format(x, spec) if isinstance(x, (int, float)) else "–"


def report(out, config, opts):
    sb = side_b_sm(config, opts)
    rows = []
    near, far = [], []
    for sm in (0, sb):
        v = l2map(out, f"l2map_sm{sm}")
        if v:
            cut = min(v) + 60
            near += [x for x in v if x <= cut]
            far += [x for x in v if x > cut]
    if near:
        allv = near + far
        rows += [["L2 hit, same side (median)", num(statistics.median(near)), num(A100["l2_near"])],
                 ["L2 hit, other side (median)", num(statistics.median(far) if far else None),
                  f"{A100['l2_far']:.0f} (mean with the near-latency returns {A100['l2_far_mean']:.0f})"],
                 ["L2 hit, every line from both SMs (mean)", num(statistics.mean(allv)), num(A100["l2_mean"])]]
    l1, l1b = chase(out, "tlb_l1_sm0"), chase(out, f"tlb_l1_sm{sb}")
    t = {k: chase(out, n) for k, n in (("gpc", "tlb_gpc_sm0"), ("shared_a", "tlb_shared_sm0"),
                                        ("shared_b", f"tlb_shared_sm{sb}"), ("walk", "tlb_walk_sm0"))}
    if l1 is not None:
        rows.append(["2 MiB chase, L1 TLB hit (cycles per load)", num(l1), "–"])
        for k, label in (("gpc", "GPC TLB hit, over L1"), ("shared_a", "shared TLB hit, SM on side A, over L1"),
                         ("shared_b", f"shared TLB hit, SM {sb} on side B, over L1")):
            base = l1b if k == "shared_b" and l1b is not None else l1
            rows.append([label, num(t[k] - base if t[k] is not None else None), num(A100[k])])
    # The walk chase's data are 32 MiB apart in distinct physical pages, so they also miss in L2 (one set);
    # the A100's reach2m aliases one physical page. Compare the translation latency of an L1 TLB miss instead.
    m = re.search(r"^gpu_vm_l1_miss_latency_avg = (\S+)", stdout(out, "tlb_walk_sm0"), re.M)
    if m:
        rows.append(["walk: translation latency of an L1 TLB miss", num(float(m.group(1))), num(A100["walk"])])
        if t["walk"] is not None and l1 is not None:
            rows.append(["walk chase over L1 (with the data's L2 conflict misses)", num(t["walk"] - l1), "–"])
    sim = mo_values(out)
    a100 = hw_mo(os.path.join(ARCHIVE, "cfg_mo"))
    keys = ["ld_relaxed_gpu", "ld_acquire_gpu", "atom_relaxed_gpu", "atom_acquire_gpu", "atom_release_gpu",
            "st_release_gpu", "fence_sc_cta", "fence_sc_gpu", "fence_sc_sys", "one fence_sc_gpu after none",
            "one fence_sc_gpu after st", "one fence_sc_gpu after ld_cg", "one fence_sc_gpu after atom",
            "fence .gpu, neighbour loads 0", "fence .gpu, neighbour loads 1"]
    for k in keys:
        if k in sim or k in a100:
            rows.append([k, num(sim.get(k)), num(a100.get(k))])
    print("| measurement | simulator | A100 |\n| --- | ---: | ---: |")
    for r in rows:
        print("| " + " | ".join(r) + " |")
    return rows


KEEP = re.compile(r"^(L2MAP|VM_PROBE_CHASE|MO_UBENCH|MO_FENCE|MO_EXTRA|gpu_vm_l1_miss_latency_avg|"
                  r"gpu_vm_walk_service_latency_avg|gpu_tot_sim_cycle)")


def archive(out, dest):
    """The lines --report reads, per run, with the run's command and calibration_run.json, into dest (the
    GPGPU-Sim logs are tens of megabytes; --report --out dest reads these copies)."""
    import shutil
    os.makedirs(dest, exist_ok=True)
    for name in sorted(os.listdir(out)):
        src = os.path.join(out, name)
        if os.path.isdir(src) and os.path.exists(os.path.join(src, "stdout.log")):
            os.makedirs(os.path.join(dest, name), exist_ok=True)
            with open(os.path.join(dest, name, "stdout.log"), "w") as f:
                f.writelines(l for l in open(os.path.join(src, "stdout.log"), errors="replace") if KEEP.match(l))
            for extra in ("command.txt",):
                if os.path.exists(os.path.join(src, extra)):
                    shutil.copy(os.path.join(src, extra), os.path.join(dest, name, extra))
        elif name == "calibration_run.json":
            shutil.copy(src, os.path.join(dest, name))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--build", required=True)
    ap.add_argument("--config", required=True)
    ap.add_argument("--vm-profile", default=None)
    ap.add_argument("--opts", default="", help="config lines for every run, ';'-separated")
    ap.add_argument("--groups", default="l2,tlb,mo")
    ap.add_argument("--out", required=True)
    ap.add_argument("--jobs", type=int, default=12)
    ap.add_argument("--timeout", type=int, default=6 * 3600)
    ap.add_argument("--report", action="store_true", help="only print the comparison of OUT")
    ap.add_argument("--archive", default=None, help="with --report: also copy what the report reads to this dir")
    a = ap.parse_args()
    a.groups = a.groups.split(",")
    if not a.report:
        os.makedirs(a.out, exist_ok=True)
        with open(os.path.join(a.out, "calibration_run.json"), "w") as f:
            json.dump({"build": os.path.abspath(a.build), "config": os.path.abspath(a.config),
                       "vm_profile": a.vm_profile and os.path.abspath(a.vm_profile), "opts": a.opts,
                       "groups": a.groups}, f, indent=1)
        with futures.ThreadPoolExecutor(a.jobs) as pool:
            for name, rc in pool.map(lambda j: run_one(a, *j), jobs(a)):
                print(f"{name}: rc={rc}", flush=True)
    report(a.out, a.config, a.opts)
    if a.archive:
        archive(a.out, a.archive)
    return 0


if __name__ == "__main__":
    sys.exit(main())
