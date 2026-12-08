#!/usr/bin/env python3
"""The 2026-10-27 rerun behind docs/validation/launch_latency_20261026.md: BaM's own device code on the simulator
with the corrected A100 config (-gpgpu_kernel_launch_latency 0) against the m13 snapshot's runs
(validation_m13d_20261012), kernel by kernel and as analyze_validation.py's device-code points.

  python3 gpu_emulator/a100/analyze_launch_rerun.py [--label simdev_launch0_20261027] \
      [--device-dir launch0_20261027/dev] [--control-dir launch0_20261027/control5000] [--m13-root TREE] \
      [--check-label launch0_20261026] [--json OUT.json]

The new runs are gpu_emulator/results/<label>/<case>__<variant> (a100/run_simdev_frameworks.py) and
results/<device-dir>/{hit,blk512_*} (the hit probe's one-warp cell and BaM's block at low load, as
m13_20261012/run_dev.sh ran them). --m13-root is the tree that holds m13's runs (results/simdev_m13_20261012,
results/m13_20261012/dev) and the A100 references analyze_validation.py reads (results/a100_20261009,
docs/data/a100_20261009/host_gaps, benchmarks/results). The m13 points are recomputed the same way and must
equal the snapshot's. --check-label: the 2026-10-26 check's run_gids.py runs of the same variants in this tree,
which the new records should repeat cycle for cycle. --control-dir: rows of --device-dir run again on the same build
with m13's config (launch latency 5000), which should repeat m13's cycles.
"""
import argparse
import glob
import json
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
TREE = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)
import analyze_validation as av  # noqa: E402

SNAPSHOT = os.path.join(TREE, "gpu_emulator/docs/data/a100_20261009/validation_m13d_20261012/points.json")
M13_LABEL, M13_DEVICE_DIR = "simdev_m13_20261012", "m13_20261012/dev"
OWN = "BaM's own code"
DEV_ROWS = ("hit", "blk512_ideal_t32_r16", "blk512_optane_t32_r16", "blk512_ideal_t1024_r16", "blk512_optane_t1024_r16")


def records(root, label):
    out = {}
    for path in glob.glob(os.path.join(root, "gpu_emulator/results", label, "*", "record.json")):
        r = json.load(open(path))
        out[f"{r['case']}/{r['variant']}"] = r
    return out


def nvme(rec, key):
    m = re.search(rf"\b{key}=(\d+)", rec.get("nvme") or "")
    return int(m.group(1)) if m else None


def kernel_rows(new, old, check):
    rows = []
    for row in sorted(old):
        a, b = old[row], new.get(row)
        out = {"row": row, "kernels": len(a["kernels"]), "m13_cycles": sum(k["cycles"] for k in a["kernels"])}
        if not b:
            out["status"] = "missing"
            rows.append(out)
            continue
        out.update(status=b["status"], verified=b.get("verified"), wall_s=b.get("wall_s"),
                   m13_wall_s=a.get("wall_s"))
        same_launches = [k["kernel"] for k in a["kernels"]] == [k["kernel"] for k in b["kernels"]]
        out["same_launches"] = same_launches
        if same_launches:
            deltas = [y["cycles"] - x["cycles"] for x, y in zip(a["kernels"], b["kernels"])]
            out.update(new_cycles=sum(k["cycles"] for k in b["kernels"]), kernel_deltas=deltas,
                       minus_5000=sum(d == -5000 for d in deltas), near_5000=sum(abs(d + 5000) <= 130 for d in deltas),
                       pass_cycles_m13=a.get("pass_cycles"), pass_cycles=b.get("pass_cycles"))
        for key in ("reads", "sq_doorbells"):
            out[f"{key}_m13"], out[key] = nvme(a, key), nvme(b, key)
        if row in check:
            out["check_identical"] = [(k["kernel"], k["cycles"]) for k in b["kernels"]] == check[row]
        rows.append(out)
    return rows


def check_runs(label):
    """case/variant -> [(kernel, cycles)] of the 2026-10-26 check's run_gids.py device-code runs in this tree."""
    out = {}
    for log in glob.glob(os.path.join(TREE, "benchmarks/results", "*", "simdev", f"*_{label}", "*_bam", "sim",
                                      "stdout.log")):
        parts = log.split(os.sep)
        text = open(log, errors="replace").read()
        if "GPGPU-Sim: *** exit detected ***" in text:
            out[f"{parts[-6]}/{parts[-3][:-len('_bam')]}"] = [(n, int(c)) for n, _, c in av.KERNEL_RE.findall(text)]
    return out


def run_stats(path):
    """Kernel cycles and the last NVMe device line's counts of a finished stdout.log, else None."""
    if not os.path.isfile(path):
        return None
    text = open(path, errors="replace").read()
    if "GPGPU-Sim: *** exit detected ***" not in text:
        return None
    dev = re.findall(r"gids_nvme_device\[\d+\] (.*)", text)
    counts = dict(re.findall(r"(\w+)=([\d.]+)", dev[-1])) if dev else {}
    return {"kernels": [(n, int(c)) for n, _, c in av.KERNEL_RE.findall(text)],
            **{k: float(counts[k]) if k in counts else None for k in ("reads", "sq_doorbells", "mean_service_ns")}}


def dev_rows(m13_root, device_dir, control_dir):
    """The hit probe's one-warp cell and BaM's block rows: m13 against the rerun, and the control against m13."""
    rows = []
    for row in DEV_ROWS:
        a = run_stats(os.path.join(m13_root, "gpu_emulator/results", M13_DEVICE_DIR, row, "stdout.log"))
        b = run_stats(os.path.join(TREE, "gpu_emulator/results", device_dir, row, "stdout.log"))
        c = run_stats(os.path.join(TREE, "gpu_emulator/results", control_dir, row, "stdout.log"))
        out = {"row": row}
        for key, s in (("m13", a), ("rerun", b), ("control", c)):
            if s:
                out[key] = {"cycles": [cy for _, cy in s["kernels"]], **{k: v for k, v in s.items() if k != "kernels"}}
        if a and b and len(a["kernels"]) == len(b["kernels"]):
            out["kernel_deltas"] = [y - x for (_, x), (_, y) in zip(a["kernels"], b["kernels"])]
        if a and c:
            out["control_identical"] = a == c
        rows.append(out)
    return rows


def device_points(m13_root, emu_root, label, device_dir):
    """analyze_validation.py's points for BaM's own code (--counters off, the m13d snapshot's settings) with the
    device-code runs under emu_root."""
    av.COUNTERS = "off"
    av.SIM_LABEL, av.SIM_LABEL_BAM = "m13d_20261012", "m13ns_20261012"
    av.BENCH = os.path.join(m13_root, "benchmarks")
    av.A100 = os.path.join(m13_root, "gpu_emulator/results/a100_20261009")
    av.HOST_TIMELINES = os.path.join(m13_root, "gpu_emulator/docs/data/a100_20261009/host_gaps")
    av.EMU_ROOT = os.path.join(emu_root, "gpu_emulator")
    av.DEVICE_LABEL, av.DEVICE_DIR = label, device_dir
    lows = {}
    for run in av.raw_runs("low_load"):
        for r in av.jsonl(os.path.join(av.A100, run, "rows.jsonl")):
            if r.get("rc") == 0:
                lows.setdefault(r["name"], []).append(r["metrics"]["elapsed_us"])
    pts = av.device_points(lows) + [p for p in av.host_replay_points() if OWN in p["group"]]
    return {(p["group"], p["row"]): p for p in pts}


def group_errors(pts):
    groups = {}
    for (g, _), p in pts.items():
        groups.setdefault(g, []).append((p["emu_us"], p["sim_us"]))
    return {g: av.errors(v) for g, v in sorted(groups.items())}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--label", default="simdev_launch0_20261027", help="run_simdev_frameworks.py label of the rerun")
    ap.add_argument("--device-dir", default="launch0_20261027/dev", help="the hit probe and block rows, under results")
    ap.add_argument("--control-dir", default="launch0_20261027/control5000",
                    help="device rows on this build with m13's config, under results")
    ap.add_argument("--m13-root", default=TREE, help="tree with m13's runs and the A100 references")
    ap.add_argument("--check-label", default="launch0_20261026", help="the 2026-10-26 check's run label")
    ap.add_argument("--json", help="write the comparison here")
    a = ap.parse_args()

    old, new = records(a.m13_root, M13_LABEL), records(TREE, a.label)
    rows = kernel_rows(new, old, check_runs(a.check_label))
    dev = dev_rows(a.m13_root, a.device_dir, a.control_dir)
    m13 = device_points(a.m13_root, a.m13_root, M13_LABEL, M13_DEVICE_DIR)
    fixed = device_points(a.m13_root, TREE, a.label, a.device_dir)
    snap = {(p["group"], p["row"]): p for p in json.load(open(SNAPSHOT))["time"] if OWN in p["group"]}
    reproduced = sorted(snap) == sorted(m13) and all(
        abs(snap[k]["sim_us"] - m13[k]["sim_us"]) < 1e-6 and abs(snap[k]["emu_us"] - m13[k]["emu_us"]) < 1e-6
        for k in snap)

    points = []
    for k in sorted(m13.keys() | fixed.keys()):
        p, q = m13.get(k), fixed.get(k)
        points.append({"group": k[0], "row": k[1], "emu_us": (p or q)["emu_us"],
                       "sim_us_m13": p and p["sim_us"], "sim_us": q and q["sim_us"]})
    complete = {k for k in m13 if k in fixed}
    errs = {"m13": group_errors(m13), "fixed": group_errors(fixed),
            "m13_same_rows": group_errors({k: m13[k] for k in complete})}

    done = [r for r in rows if r.get("kernel_deltas") is not None]
    summary = {"variants": len(rows), "pass": sum(r.get("status") == "PASS" for r in rows),
               "same_launches": sum(bool(r.get("same_launches")) for r in rows),
               "kernels": sum(len(r["kernel_deltas"]) for r in done),
               "kernel_deltas_of_minus_5000": sum(r["minus_5000"] for r in done),
               "kernel_deltas_within_130_of_minus_5000": sum(r["near_5000"] for r in done),
               "reads_changed": sum(r.get("reads") != r.get("reads_m13") for r in done),
               "check_identical": sum(r.get("check_identical", False) for r in rows),
               "check_variants": sum("check_identical" in r for r in rows),
               "device_rows": sum("kernel_deltas" in r for r in dev),
               "control_identical": sum(r.get("control_identical", False) for r in dev),
               "control_rows": sum("control_identical" in r for r in dev),
               "m13_points_reproduce_snapshot": reproduced}

    for r in rows:
        d = r.get("kernel_deltas")
        print(f"{r['row']:52s} {r.get('status', '-'):7s} kernels={r['kernels']:3d} "
              + (f"-5000:{r['minus_5000']:3d} near:{r['near_5000']:3d} "
                 f"delta={sum(d):+11d} ({100 * sum(d) / r['m13_cycles']:+6.2f} %) reads {r['reads_m13']}->{r['reads']}"
                 if d is not None else "")
              + (f" check_same={r['check_identical']}" if "check_identical" in r else ""))
    print()
    for r in dev:
        if "kernel_deltas" in r:
            m, n = r["m13"], r["rerun"]
            print(f"{r['row']:26s} deltas={r['kernel_deltas']} ({100 * sum(r['kernel_deltas']) / sum(m['cycles']):+.2f} %) "
                  f"doorbells {m['sq_doorbells']:.0f}->{n['sq_doorbells']:.0f} reads {m['reads']:.0f}->{n['reads']:.0f} "
                  f"service {m['mean_service_ns']:.0f}->{n['mean_service_ns']:.0f} ns"
                  + (f" control_same={r['control_identical']}" if "control_identical" in r else ""))
    print()
    for g in sorted(errs["m13"]):
        a_, b_ = errs["m13"][g], errs["fixed"].get(g)
        fmt = lambda e: f"n={e['n']:2d} median={e['median_ratio']:.3f} relMSE={e['rel_mse']:.4f} MAPE={e['mape']:5.1f}" \
            if e else "-"
        print(f"{g:62s} m13 {fmt(a_)}  ->  {fmt(b_)}")
    print(json.dumps(summary))
    if a.json:
        with open(a.json, "w") as f:
            json.dump({"label": a.label, "device_dir": a.device_dir, "control_dir": a.control_dir, "summary": summary,
                       "errors": errs, "points": points, "rows": rows, "device_rows": dev}, f, indent=1)
            f.write("\n")


if __name__ == "__main__":
    main()
