#!/usr/bin/env python3
"""GA100's L2 NUMA halves on the A100 and in the simulator: gids/ubench/memory_order/numa_probe.cu, the same cases
on both (DGNA, arXiv 2607.19922: who touched a line first, then home or remote SM accesses by kind).

Each step's median is taken relative to the source's own near L2 latency (a home SM's weak load of a line its
half filled: case home_first, last step), so the per-access clock overhead, which differs between the A100 and the
simulator, cancels. A step is near (< 75 cycles over that), across the halves (< 210) or a DRAM fill.

    python3 a100/analyze_numa_probe.py [--a100 DIR] [--sim RUN_DIR ...] [--archive DIR] [--json FILE]

--a100 holds the A100 runs' outputs (numa_gpu ... > a<A>_b<B>_r<N>.txt); --sim names simulator run directories
(gids/ubench/run_sim_probe.sh, stdout.log; %clock64 counts 4 per core cycle). --archive copies the A100 outputs and
the simulator summary there.
"""
import argparse
import glob
import json
import os
import re
import shutil
import statistics

HERE = os.path.dirname(os.path.abspath(__file__))
EMU = os.path.normpath(os.path.join(HERE, ".."))
STEP_RE = re.compile(r"NUMA_STEP case=(\S+) step=(\d+) role=(\S+) op=(\S+) n=(\d+) med=(\d+) p10=(\d+) p90=(\d+)")
NEAR_KEY = ("home_first", 4, "home", "ld")


def steps(path, div=1.0):
    out = {}
    for line in open(path, errors="replace"):
        m = STEP_RE.match(line)
        if m:
            out[(m.group(1), int(m.group(2)), m.group(3), m.group(4))] = int(m.group(6)) / div
    return out


def l2_options(config):
    """The last value of each -gpgpu_l2_* option in a run's gpgpusim.config."""
    out = {}
    if os.path.exists(config):
        for line in open(config):
            f = line.split("#", 1)[0].split()
            if len(f) >= 2 and f[0].startswith("-gpgpu_l2_"):
                out[f[0]] = " ".join(f[1:])
    return out


def kind(rel):
    return "near" if rel < 75 else "across" if rel < 210 else "DRAM"


def a100_runs(d):
    # the first run of 2026-10-10 (a0_b2_r1) predates the follow-up cases and shares its file with the build log
    return [p for p in sorted(glob.glob(os.path.join(d, "a*_b*_r*.txt"))) if not p.endswith("a0_b2_r1.txt")]


def compare(a100_dir, sim_dirs):
    runs = [steps(p) for p in a100_runs(a100_dir)]
    keys = list(dict.fromkeys(k for r in runs for k in r))  # cases added later are in the later runs only
    a100 = {k: statistics.median(r[k] for r in runs if k in r) for k in keys}
    sims = {os.path.basename(d.rstrip("/")): steps(os.path.join(d, "stdout.log"), 4.0) for d in sim_dirs}
    base_a = a100[NEAR_KEY]
    rows = []
    for k in keys:
        rel_a = a100[k] - base_a
        row = {"case": k[0], "step": k[1], "role": k[2], "op": k[3], "a100": rel_a, "a100_kind": kind(rel_a),
               "a100_runs": [r[k] - r[NEAR_KEY] for r in runs if k in r]}
        for name, s in sims.items():
            if k in s:
                rel = s[k] - s[NEAR_KEY]
                row[name] = rel
                row[name + "_kind"] = kind(rel)
        rows.append(row)
    summary = {"a100_runs": len(runs), "steps": len(rows), "a100_near_cycles": base_a,
               "a100_runs_per_step": {"min": min(len(r["a100_runs"]) for r in rows),
                                      "max": max(len(r["a100_runs"]) for r in rows)},
               "sim": {name: {"near_cycles": s[NEAR_KEY],
                              "kind_agrees": sum(r.get(name + "_kind") == r["a100_kind"] for r in rows)}
                       for name, s in sims.items()}}
    return rows, summary


SWEEP_RE = re.compile(r"L2SWEEP sm=(\d+) ld=(\S+) mb=(\S+) lines=\d+ steps=\d+ cycles_per_load=(\S+)"
                      r"(?: warm=(\S+))?")
SWEEP_WARM = "lanes32"  # the warm-up both sides ran (the first A100 sweep, one thread, chased in another order)


def sweep(a100_dir, sim_root):
    """The working-set sweep (gids/ubench/memory_order/l2_sweep.cu): one SM's chase latency by size on the A100
    (l2_sweep/sweep_*.txt) and in the simulator runs sim_root/sweep_mode<M>[_cg]_<MB>mb (copies mode M) or
    sim_root/sweep_<config>_<MB>mb (an ablation config), cycles / 4."""
    rows = {}
    for p in sorted(glob.glob(os.path.join(a100_dir, "sweep_*.txt"))):
        for line in open(p):
            m = SWEEP_RE.match(line)
            if m and m.group(1) == "0" and m.group(5) == SWEEP_WARM:
                rows.setdefault(float(m.group(3)), {})["a100_" + m.group(2)] = float(m.group(4))
    for d in sorted(glob.glob(os.path.join(sim_root, "sweep_*mb"))):
        # sweep_mode<M>[_cg]_<MB>mb (-gpgpu_l2_numa_copies M), sweep_<config>_<MB>mb (an earlier config)
        m = re.match(r"sweep_(?:mode)?(\w+?)(_cg)?_(\d+)mb$", os.path.basename(d))
        log = os.path.join(d, "stdout.log")
        if not m or not os.path.exists(log):
            continue
        for line in open(log, errors="replace"):
            r = SWEEP_RE.match(line)
            if r and r.group(5) == SWEEP_WARM:
                rows.setdefault(float(m.group(3)), {})[f"sim{m.group(1)}_{r.group(2)}"] = float(r.group(4)) / 4.0
    return dict(sorted(rows.items()))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--a100", default=os.path.join(EMU, "results/a100_20261009/numa_probe"))
    ap.add_argument("--sim", nargs="*", default=[])
    ap.add_argument("--archive", default=None)
    ap.add_argument("--json", default=None)
    ap.add_argument("--sweep-a100", default=os.path.join(EMU, "results/a100_20261009/l2_sweep"))
    ap.add_argument("--sweep-sim", default=None, help="directory holding the simulator's sweep_mode* runs")
    a = ap.parse_args()
    rows, summary = compare(a.a100, a.sim)
    names = list(summary["sim"])
    print(f"A100: {summary['a100_runs']} runs, near L2 {summary['a100_near_cycles']:.0f} cycles (with the probe's "
          f"clock overhead); cycles over each source's near L2:")
    print("| case | step | role | access | A100 | " + " | ".join(names) + " |")
    print("| --- | ---: | --- | --- | ---: |" + " ---: |" * len(names))
    for r in rows:
        cells = []
        for n in names:
            v = r.get(n)
            cells.append("–" if v is None else f"{v:.0f}" + ("" if r.get(n + "_kind") == r["a100_kind"] else " ≠"))
        print(f"| {r['case']} | {r['step']} | {r['role']} | {r['op']} | {r['a100']:.0f} | " + " | ".join(cells) + " |")
    for n, s in summary["sim"].items():
        print(f"\n{n}: near L2 {s['near_cycles']:.0f} cycles; near / across / DRAM as on the A100 in "
              f"{s['kind_agrees']} of {summary['steps']} steps")
    sw = sweep(a.sweep_a100, a.sweep_sim) if a.sweep_sim else {}
    if sw:
        cols = ["a100_weak", "sima100_20261009_weak", "sima100_far_average_ba9b922_weak", "sim1_weak", "sim2_weak",
                "simfollowups_weak", "a100_cg", "sim2_cg"]
        print("\nOne SM's chase latency by working set (cycles; simulator: the 2026-10-09 config, the average far "
              "latency, -gpgpu_l2_numa_copies 1 and 2, the A100 configs of 2026-10-11)")
        print("| MB | A100 weak | 2026-10-09 | average | copies 1 | copies 2 | 2026-10-11 | A100 .cg | copies 2, .cg |")
        print("| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
        for mb, v in sw.items():
            print(f"| {mb:g} | " + " | ".join(f"{v[c]:.0f}" if c in v else "–" for c in cols) + " |")
    if a.json or a.archive:
        doc = {"source": "gpu_emulator/a100/analyze_numa_probe.py", "probe": "gids/ubench/memory_order/numa_probe.cu",
               "summary": summary, "rows": rows, "sweep": {str(k): v for k, v in sw.items()}}
        if a.archive:
            os.makedirs(a.archive, exist_ok=True)
            for p in a100_runs(a.a100) + sorted(glob.glob(os.path.join(a.sweep_a100, "sweep_*.txt"))):
                dst = os.path.basename(p) if "/numa_probe/" in p else "a100_" + os.path.basename(p)
                shutil.copy(p, os.path.join(a.archive, dst))
            for d in a.sim:  # the probe's lines and the run's last L2-halves counters, not the 16 MB log
                keep = [l for l in open(os.path.join(d, "stdout.log"), errors="replace")
                        if l.startswith(("NUMA_", "L2_numa_", "gpu_tot_sim_cycle"))]
                with open(os.path.join(a.archive, "sim_" + os.path.basename(d.rstrip("/")) + ".txt"), "w") as f:
                    f.writelines(l for l in keep if l.startswith("NUMA_"))
                    f.writelines(keep[-7:])
                with open(os.path.join(d, "command.txt")) as src, \
                        open(os.path.join(a.archive, "sim_" + os.path.basename(d.rstrip("/")) + ".command.txt"), "w") as dst:
                    dst.write(src.read())
                    dst.write("# effective L2 options (the run's gpgpusim.config; the canonical file has changed since)\n")
                    dst.writelines(f"{k} {v}\n" for k, v in l2_options(os.path.join(d, "gpgpusim.config")).items())
            for d in sorted(glob.glob(os.path.join(a.sweep_sim or "", "sweep_*mb"))):  # the sweeps' result lines
                log, cmd = os.path.join(d, "stdout.log"), os.path.join(d, "command.txt")
                keep = [l for l in open(log, errors="replace") if l.startswith(("L2SWEEP", "gpu_tot_sim_cycle"))]
                if os.path.exists(cmd) and any(l.startswith("L2SWEEP ") for l in keep):
                    with open(os.path.join(a.archive, "sim_" + os.path.basename(d) + ".txt"), "w") as f:
                        f.write(open(cmd).read())
                        f.writelines(f"# {k} {v}\n" for k, v in l2_options(os.path.join(d, "gpgpusim.config")).items())
                        f.writelines([l for l in keep if l.startswith("L2SWEEP")] +
                                     [l for l in keep if l.startswith("gpu_tot_sim_cycle")][-1:])
            with open(os.path.join(a.archive, "comparison.json"), "w") as f:
                json.dump(doc, f, indent=1)
        if a.json:
            with open(a.json, "w") as f:
                json.dump(doc, f, indent=1)


if __name__ == "__main__":
    main()
