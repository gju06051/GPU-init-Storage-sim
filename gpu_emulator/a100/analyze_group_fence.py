#!/usr/bin/env python3
"""The 2026-11-02 runs behind docs/validation/group_fence_20261102.md: the simulator with the group-fence fix (a
fence that finds nothing of its warp's in flight puts its thread group to sleep until it is done) against the
2026-10-27 runs before the fix, kernel by kernel, and the probes that run fences.

  python3 gpu_emulator/a100/analyze_group_fence.py [--label simdev_groupfence_20261102] \
      [--before-label simdev_launch0_20261027] [--device-dir groupfence_20261102/dev] \
      [--before-device-dir launch0_20261027/dev] [--json OUT.json]

Framework runs are gpu_emulator/results/<label>/<case>__<variant> (a100/run_simdev_frameworks.py), BaM's device
rows results/<device-dir>/<row> (the hit probe's one-warp cell, BaM's block at low load, queue_bench). Each run's
fence_holds is the its_simt_stack line's count of groups a fence put to sleep. The lone fences are mo_ubench's
loops in the archived config probes (sim_config_ubench.py --archive), the scan its_probe's lines (analyze_its.py).
"""
import argparse
import glob
import importlib.util
import json
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
TREE = os.path.dirname(os.path.dirname(HERE))
RESULTS = os.path.join(TREE, "gpu_emulator/results")
DATA = os.path.join(TREE, "gpu_emulator/docs/data/a100_20261009")
sys.path.insert(0, HERE)
import analyze_validation as av  # noqa: E402
import sim_config_ubench as sc  # noqa: E402

DEV_ROWS = ("hit", "blk512_ideal_t1_r16", "blk512_ideal_t32_r16", "blk512_optane_t32_r16", "blk512_ideal_t1024_r16",
            "blk512_optane_t1024_r16", "qb_lane1", "qb_warp1q32")
# mo_ubench before the fix (main b58bcdd, 2026-10-27) and with it
PROBES = {"before": "sim_config/main_b58bcdd_full_40ch", "fixed": "sim_config/group_fence_full_40ch"}
FENCES = ("fence_sc_cta", "fence_sc_gpu", "fence_sc_sys")
# its_probe on the canonical config: before the fix (b58bcdd), fixed, and the fixed build with the option off
# (scan only)
ITS = {"before": "its/its_sim_b58bcdd_20261102.txt", "fixed": "its/its_sim_20261102.txt",
       "option_off": "its/its_sim_fenceoff_20261102.txt"}
SCAN = "ITS scan_seen work=fence_atom k=4 rep=0"
HOLDS_RE = re.compile(r"its_simt_stack: .*fence_holds=(\d+)")


def fence_holds(path):
    """The last its_simt_stack line's fence_holds (the count is cumulative), None if the run has none."""
    if not os.path.isfile(path):
        return None
    holds = HOLDS_RE.findall(open(path, errors="replace").read())
    return int(holds[-1]) if holds else None


def records(label):
    out = {}
    for path in glob.glob(os.path.join(RESULTS, label, "*", "record.json")):
        r = json.load(open(path))
        out[f"{r['case']}/{r['variant']}"] = dict(r, dir=os.path.dirname(path))
    return out


def framework_rows(before, after):
    rows = []
    for row in sorted(before.keys() | after.keys()):
        a, b = before.get(row), after.get(row)
        out = {"row": row, "status": b and b["status"]}
        if a and b:
            ka, kb = [(k["kernel"], k["cycles"]) for k in a["kernels"]], [(k["kernel"], k["cycles"]) for k in b["kernels"]]
            out.update(kernels=len(kb), identical=ka == kb, pass_cycles_before=a.get("pass_cycles"),
                       pass_cycles=b.get("pass_cycles"))
            if not out["identical"] and len(ka) == len(kb):
                out["kernel_deltas"] = [y[1] - x[1] for x, y in zip(ka, kb)]
        out["fence_holds"] = b and fence_holds(os.path.join(b["dir"], "stdout.log"))
        rows.append(out)
    return rows


def kernels(path):
    if not os.path.isfile(path):
        return None
    text = open(path, errors="replace").read()
    if "GPGPU-Sim: *** exit detected ***" not in text:
        return None
    return [(n, int(c)) for n, _, c in av.KERNEL_RE.findall(text)]


def device_rows(before_dir, after_dir):
    rows = []
    for row in DEV_ROWS:
        a = kernels(os.path.join(RESULTS, before_dir, row, "stdout.log"))
        b = kernels(os.path.join(RESULTS, after_dir, row, "stdout.log"))
        out = {"row": row}
        if a and b:
            out.update(cycles_before=[c for _, c in a], cycles=[c for _, c in b], identical=a == b)
        out["fence_holds"] = fence_holds(os.path.join(RESULTS, after_dir, row, "stdout.log"))
        rows.append(out)
    return rows


def lone_fences():
    a100 = sc.hw_mo(os.path.join(sc.ARCHIVE, "cfg_mo"))
    sim = {k: sc.mo_values(os.path.join(DATA, d)) for k, d in PROBES.items()}
    return {f: {"a100": a100.get(f), **{k: v.get(f) for k, v in sim.items()}} for f in FENCES}


def scan():
    spec = importlib.util.spec_from_file_location(
        "analyze_its", os.path.join(TREE, "AccelSim2-GIDS/gids/ubench/its/analyze_its.py"))
    its = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(its)
    files = {"a100": sorted(glob.glob(os.path.join(DATA, "its", "its_a100*.txt")))}
    files.update({k: [os.path.join(DATA, f)] for k, f in ITS.items()})
    out = {}
    for model, paths in files.items():
        s = its.summary(its.parse(paths))
        out[model] = {k: v for k, v in s.items() if k.startswith("scan ")}
        for line in open(paths[-1]):  # the detections of the first k = 4 run (the A100: the later file)
            if line.startswith(SCAN + " "):
                lanes = [int(x) for x in line.split("lanes=")[1].split(",")]
                out[model]["fence_atom k=4 rep=0: gaps between lanes' detections"] = [
                    y - x for x, y in zip(lanes, lanes[1:])]
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--label", default="simdev_groupfence_20261102", help="run_simdev_frameworks.py label, fixed")
    ap.add_argument("--before-label", default="simdev_launch0_20261027", help="the same runs before the fix")
    ap.add_argument("--device-dir", default="groupfence_20261102/dev", help="BaM's device rows, under results")
    ap.add_argument("--before-device-dir", default="launch0_20261027/dev")
    ap.add_argument("--json", help="write the comparison here")
    a = ap.parse_args()

    fw = framework_rows(records(a.before_label), records(a.label))
    dev = device_rows(a.before_device_dir, a.device_dir)
    summary = {"variants": len(fw), "pass": sum(r["status"] == "PASS" for r in fw),
               "identical": sum(bool(r.get("identical")) for r in fw),
               "fence_holds": sum(r["fence_holds"] or 0 for r in fw),
               "device_rows": len(dev), "device_rows_identical": sum(bool(r.get("identical")) for r in dev),
               "device_fence_holds": sum(r["fence_holds"] or 0 for r in dev)}
    fences, its = lone_fences(), scan()

    for r in fw:
        print(f"{r['row']:52s} {r['status'] or '-':5s} kernels={r.get('kernels', 0):3d} "
              f"identical={r.get('identical')} fence_holds={r['fence_holds']}")
    for r in dev:
        print(f"{r['row']:52s} identical={r.get('identical')} fence_holds={r['fence_holds']}")
    print()
    for f, v in fences.items():
        print(f"{f:14s} " + " ".join(f"{k} {x:.1f}" for k, x in v.items() if x is not None))
    key = "scan fence_atom k=4: cycles/lane seen"
    print(f"{key}: " + ", ".join(f"{m} {s[key]:.1f}" for m, s in its.items() if key in s))
    print(json.dumps(summary))
    if a.json:
        with open(a.json, "w") as f:
            json.dump({"source": "gpu_emulator/a100/analyze_group_fence.py", "labels": [a.before_label, a.label],
                       "device_dirs": [a.before_device_dir, a.device_dir], "summary": summary,
                       "frameworks": fw, "device_rows": dev, "lone_fences_cycles": fences, "its_probe_scan": its},
                      f, indent=1)
            f.write("\n")


if __name__ == "__main__":
    main()
