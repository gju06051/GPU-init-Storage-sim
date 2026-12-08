#!/usr/bin/env python3
"""The 2026-10-26 launch-latency check (docs/validation/launch_latency_20261026.md): framework variants under
benchmarks/bam/run_gids.py (device code) with the A100 config as fixed (-gpgpu_kernel_launch_latency 0) and as
before (5000), against the m13 snapshot's runs.

  python3 gpu_emulator/a100/analyze_launch_check.py [--fixed LABEL] [--control LABEL] [--m13-root TREE] \
      [--json OUT.json]

The new runs are benchmarks/results/<case>/simdev/<stamp>_<label>/<variant>_<mode>/sim (bam and direct with the
fixed config, bam with the control). Under --m13-root, the m13 device-code runs are
gpu_emulator/results/simdev_m13_20261012/<case>__<variant> (a100/run_simdev_frameworks.py) and its direct runs
benchmarks/results/<case>/gids/*_m13d_20261012 (the legacy runner, which zeroed the launch latency). Per variant:
whether the control and the direct run repeat m13 cycle for cycle, each kernel's change under the fixed config,
and the published device-code ratio (validation_m13d_20261012, kernels only, both passes) before and after.
"""
import argparse
import glob
import json
import os
import re
import statistics

HERE = os.path.dirname(os.path.abspath(__file__))
TREE = os.path.dirname(os.path.dirname(HERE))
POINTS = os.path.join(TREE, "gpu_emulator/docs/data/a100_20261009/validation_m13d_20261012/points.json")
DEVICE_GROUP = "frameworks, bam, BaM's own code, kernels only (nsys, both passes)"
MHZ = 1410.0
KERNEL_RE = re.compile(r"kernel_name = (\S+)\s*\nkernel_launch_uid = ([\d ]+)\s*\n(?:.*\n){0,12}?gpu_sim_cycle = (\d+)")


def kernels(stdout):
    """[(kernel, cycles)] of a finished run, else None."""
    if not os.path.isfile(stdout):
        return None
    text = open(stdout, errors="replace").read()
    if "GPGPU-Sim: *** exit detected ***" not in text:
        return None
    return [(name, int(cycles)) for name, _, cycles in KERNEL_RE.findall(text)]


def m13_direct(root, case, variant):
    for path in glob.glob(os.path.join(root, "benchmarks/results", case, "gids", "*_m13d_20261012", "result.json")):
        for row in json.load(open(path))["rows"]:
            if row["variant"] == variant and row["mode"] == "direct":
                return [(k["kernel"], k["cycles"]) for k in row["kernels"]]
    return None


def hashes(sim_dirs):
    """{field: sorted distinct values} of the runs' run_simulator.py records."""
    out = {}
    for d in sim_dirs:
        record = json.load(open(os.path.join(d, "result.json")))
        for field in ("effective_config_sha256", "binary_sha256", "runtime_sha256"):
            out.setdefault(field, set()).add(record.get(field))
    return {k: sorted(v) for k, v in out.items()}


def check(fixed, control, root):
    points = {p["row"]: p for p in json.load(open(POINTS))["time"] if p["group"] == DEVICE_GROUP}
    rows = []
    for run in sorted(glob.glob(os.path.join(TREE, "benchmarks/results", "*", "simdev", f"*_{fixed}"))):
        case = run.split(os.sep)[-3]
        for bundle in sorted(glob.glob(os.path.join(run, "bundle_*"))):
            variant = os.path.basename(bundle)[len("bundle_"):]
            record = json.load(open(os.path.join(root, "gpu_emulator/results/simdev_m13_20261012",
                                                 f"{case}__{variant}", "record.json")))
            m13 = [(k["kernel"], k["cycles"]) for k in record["kernels"]]
            row = {"row": f"{case}/{variant}", "kernels": len(m13), "m13_cycles": sum(c for _, c in m13)}
            ctl = glob.glob(os.path.join(TREE, "benchmarks/results", case, "simdev", f"*_{control}",
                                         f"{variant}_bam", "sim", "stdout.log"))
            got = kernels(ctl[0]) if ctl else None
            if got is not None:
                row["control_identical"] = got == m13
            got = kernels(os.path.join(run, f"{variant}_bam", "sim", "stdout.log"))
            if got is not None and len(got) == len(m13):
                deltas = [b - a for (_, a), (_, b) in zip(m13, got)]
                row.update(fixed_cycles=sum(c for _, c in got), kernel_deltas=deltas,
                           delta_per_kernel=sum(deltas) / len(deltas))
                p = points.get(row["row"])
                # the point sums the kernel functions both sides ran: shift it only when that is every kernel
                if p and abs(p["sim_us"] * MHZ - row["m13_cycles"]) < 1:
                    row["device_ratio_m13"] = p["sim_us"] / p["emu_us"]
                    row["device_ratio_fixed"] = (p["sim_us"] + sum(deltas) / MHZ) / p["emu_us"]
            direct, old = kernels(os.path.join(run, f"{variant}_direct", "sim", "stdout.log")), m13_direct(root, case, variant)
            if direct is not None and old is not None:
                row.update(direct_cycles=sum(c for _, c in direct), direct_identical=direct == old)
            rows.append(row)
    done = [r for r in rows if "fixed_cycles" in r]
    summary = {"variants": len(rows),
               "control_identical": sum(r.get("control_identical", False) for r in rows),
               "direct_identical": sum(r.get("direct_identical", False) for r in rows),
               "kernel_deltas_of_minus_5000": sum(d == -5000 for r in done for d in r["kernel_deltas"]),
               "kernels": sum(len(r["kernel_deltas"]) for r in done),
               "median_delta_per_kernel": statistics.median(r["delta_per_kernel"] for r in done) if done else None}
    runs = os.path.join(TREE, "benchmarks/results", "*", "simdev")
    provenance = {label: hashes(glob.glob(os.path.join(runs, f"*_{label}", "*", "sim"))) for label in (fixed, control)}
    return {"fixed_label": fixed, "control_label": control, "summary": summary, "provenance": provenance,
            "rows": rows}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--fixed", default="launch0_20261026", help="run label with the fixed config")
    ap.add_argument("--control", default="launch5000_20261026", help="run label with the previous config")
    ap.add_argument("--m13-root", default=TREE, help="tree whose results hold the m13 runs")
    ap.add_argument("--json", help="write the check here")
    a = ap.parse_args()
    out = check(a.fixed, a.control, a.m13_root)
    for r in out["rows"]:
        ratio = (f"{r['device_ratio_m13']:.3f} -> {r['device_ratio_fixed']:.3f}"
                 if "device_ratio_fixed" in r else "-")
        print(f"{r['row']:46s} kernels={r['kernels']:3d} control_same={r.get('control_identical', '-')!s:5s} "
              f"per_kernel={r.get('delta_per_kernel', float('nan')):9.1f} ratio={ratio:15s} "
              f"direct_same={r.get('direct_identical', '-')}")
    print(json.dumps(out["summary"]))
    if a.json:
        with open(a.json, "w") as f:
            json.dump(out, f, indent=1)
            f.write("\n")


if __name__ == "__main__":
    main()
