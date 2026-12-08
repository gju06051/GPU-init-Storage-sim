#!/usr/bin/env python3
"""BaM's own device code on the simulated SMs against the A100 (docs/bam_device_code_20261011.md).

Collects, next to the A100's references (BaM's statistics counters off everywhere):
  - queue_bench phases, one lane and one warp of 32 lanes on one queue (raw path, ideal device);
  - BaM's block program at low load (16 reads a thread: 1, 32 and 1,024 threads, ideal and Optane);
  - the warm-hit probe (one warp on one page) and the framework workloads' warm pass in bam mode;
for the simulator with the post-dominator stack (the first runs, results/bamdev_20261011) and with
independent thread scheduling, the A100's nanosleep and the emulator's turnaround (results/its_20261011/final9,
run_simdev_frameworks.py). Writes docs/data/a100_20261009/bam_device/bam_device_20261011.json (--name) and the
markdown tables next to it.

  python3 a100/analyze_bam_device.py [--fw-label simdev_its_20261011] [--final DIR] [--write [--name FILE]]
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import re
import statistics
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
EMU = os.path.dirname(HERE)
TREE = os.path.dirname(EMU)
RES = os.path.join(EMU, "results")
A100 = os.path.join(RES, "a100_20261009")
OUT = os.path.join(EMU, "docs", "data", "a100_20261009", "bam_device")
MHZ = 1410.0
ITS_DIR = os.path.join(RES, "its_20261011")
FINAL = os.path.join(ITS_DIR, "final9")  # the final ITS build (build/its9): block rows, queue_bench, hit probe
IPDOM_DIR = os.path.join(RES, "bamdev_20261011")
BLOCK_ROWS = ("blk512_ideal_t32_r16", "blk512_optane_t32_r16", "blk512_ideal_t1024_r16", "blk512_optane_t1024_r16")
PHASES = ("cid", "submit", "db_to_fetch", "device", "poll_detect", "dequeue", "cid_release", "total")

sys.path.insert(0, HERE)


def med(xs):
    xs = [x for x in xs if x is not None]
    return statistics.median(xs) if xs else None


def jsonl(path):
    return [json.loads(l) for l in open(path)] if os.path.exists(path) else []


def tot_cycles(run_dir):
    p = os.path.join(run_dir, "stdout.log")
    if not os.path.exists(p):
        return None
    m = re.findall(r"gpu_tot_sim_cycle = (\d+)", open(p, errors="replace").read())
    return int(m[-1]) if m else None


def qb_phases(run_dir):
    p = os.path.join(run_dir, "stdout.log")
    if not os.path.exists(p):
        return None
    for line in open(p, errors="replace"):
        if line.startswith("{") and '"bench":"queue_bench"' in line:
            return {k: round(v / 1e3, 2) for k, v in json.loads(line)["result"]["mean_ns"].items()}
    return None


def a100_qb():
    out = {}
    for r in jsonl(os.path.join(A100, "v1011_single_default", "one.jsonl")):
        if r.get("label") == "one_raw_lat0_lane1":
            out["lane1"] = {k: round(v / 1e3, 2) for k, v in r["result"]["mean_ns"].items()}
        if r.get("label") == "one_bam_lat0_lane1":
            out["read_data_us"] = r["result"]["mean_ns"]["total"] / 1e3 if "mean_ns" in r["result"] else None
    traced = os.path.join(EMU, "docs", "data", "a100_20261009", "its", "raw_warp1q32.json")
    if os.path.exists(traced):
        line = next(l for l in open(traced) if l.startswith("{"))  # the program prints before its record
        out["warp1q32"] = {k: round(v / 1e3, 2) for k, v in json.loads(line)["result"]["mean_ns"].items()}
    return out


def a100_low_load():
    rows = {}
    for i in (1, 2, 3):
        for r in jsonl(os.path.join(A100, f"v1011_low_load_r{i}", "rows.jsonl")):
            if r.get("rc") == 0:
                rows.setdefault(r["name"], []).append(r["metrics"]["elapsed_us"])
    return {k: {"us": med(v), "runs": v} for k, v in rows.items()}


def a100_hit():
    vals = []
    for p in glob.glob(os.path.join(TREE, "benchmarks/results/90_bam_hit_probe", "*_a100_20261009_v1011_nostats_r[0-9]",
                                    "summary.json")):
        for r in json.load(open(p))["rows"]:
            if r.get("variant") == "chase_p1_w1" and r.get("mode") == "bam" and r.get("ubench_cycles_per_step"):
                vals.append(r["ubench_cycles_per_step"])
    return med(vals)


def sim_hit(run_dir, iters=256):
    p = os.path.join(run_dir, "stdout.log")
    if not os.path.exists(p):
        return None
    cyc = [int(x) for x in re.findall(r"kernel_name = \S+\s*\nkernel_launch_uid = [\d ]+\s*\n(?:.*\n){0,12}?gpu_sim_cycle = (\d+)",
                                      open(p, errors="replace").read())]
    return cyc[1] / iters if len(cyc) >= 2 else None


def a100_kernel_us():
    """(case, variant) -> {kernel base name: us}: the A100's kernel time in bam mode without the counters
    (Nsight Systems, both passes, the emulator's kernels left out), as analyze_validation.py pairs them."""
    import analyze_validation as av
    out = {}
    for rec in jsonl(os.path.join(A100, av.NOSTATS_NSYS.format(mode="bam"), "profile.jsonl")):
        if rec.get("rc") != 0 or not rec["name"].endswith("_bam"):
            continue
        ks = {}
        for name, k in ((rec.get("summary") or {}).get("kernels") or {}).items():
            if not k.get("emulator"):
                ks[av.kernel_base(name)] = ks.get(av.kernel_base(name), 0) + k["total_ms"] * 1e3
        out[rec["name"][:-len("_bam")]] = ks
    return out


def frameworks(label):
    import analyze_validation as av
    import run_simdev_frameworks as fw
    a100 = fw.a100_rows()
    nsys = a100_kernel_us()
    out = []
    for p in sorted(glob.glob(os.path.join(RES, label, "*", "record.json"))):
        r = json.load(open(p))
        ref = a100.get((r["case"], r["variant"]))
        warm = r["pass_cycles"][-1] if r.get("pass_cycles") else None
        sim_k = {}
        for k in r.get("kernels") or []:
            sim_k[av.kernel_base(k["kernel"])] = sim_k.get(av.kernel_base(k["kernel"]), 0) + k["cycles"] / MHZ
        emu_k = nsys.get(f"{r['case']}_{r['variant']}", {})
        both = emu_k.keys() & sim_k.keys()
        out.append({"row": f"{r['case']}/{r['variant']}", "status": r["status"],
                    "sim_us": warm / MHZ if warm else None, "a100_us": med(ref) * 1e3 if ref else None,
                    "sim_kernel_us": sum(sim_k[b] for b in both) if both else None,
                    "a100_kernel_us": sum(emu_k[b] for b in both) if both else None,
                    "wall_s": r.get("wall_s")})
    return out


def ratio(a, b):
    return round(a / b, 3) if a and b else None


def main():
    global FINAL, OUT
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--fw-label", default="simdev_its_20261011")
    ap.add_argument("--final", default=FINAL, help="the ITS runs' directory (block rows, queue_bench, hit probe)")
    ap.add_argument("--out", default=OUT, help="where --write puts the tables")
    ap.add_argument("--write", action="store_true")
    ap.add_argument("--name", default="bam_device_20261011.json", help="--write's JSON file name under --out")
    ap.add_argument("--tables", default="bam_device_tables.md", help="--write's markdown file name under --out")
    a = ap.parse_args()
    FINAL, OUT = a.final, a.out
    qb = a100_qb()
    low = a100_low_load()
    data = {
        "a100_note": "GPU 2 of the shared A100 80GB PCIe, the emulator of 2026-10-11; BaM's counters off",
        "sim_note": "a100_hbm2e_full_40ch; ipdom: build of 2026-10-11 14:00 (results/bamdev_20261011); "
                    "its: -gpgpu_simt_its 1, -gpgpu_its_loop_joins 1, -gpgpu_nanosleep_min_ns 997, "
                    "-gpgpu_nanosleep_scale 1.99, -gpgpu_nvme_fetch_ns 900, -gpgpu_nvme_post_ns 1700",
        "queue_bench_us": {
            "lane1": {"a100": qb.get("lane1"), "ipdom": qb_phases(os.path.join(ITS_DIR, "simqb", "off_lane1")),
                      "its": qb_phases(os.path.join(FINAL, "qb_lane1"))},
            "warp1q32": {"a100": qb.get("warp1q32"), "ipdom": qb_phases(os.path.join(ITS_DIR, "simqb", "off_warp1q32")),
                         "its": qb_phases(os.path.join(FINAL, "qb_warp1q32"))},
        },
        "block_us": {},
        "hit_cycles_per_step": {"a100": a100_hit(), "ipdom": sim_hit(os.path.join(IPDOM_DIR, "hit_chase_p1_w1")),
                                "its": sim_hit(os.path.join(FINAL, "hit"))},
        "frameworks_warm_us": frameworks(a.fw_label),
    }
    t1_a = qb.get("read_data_us")
    t1_i = tot_cycles(os.path.join(IPDOM_DIR, "blk512_ideal_t1_r16"))
    t1_s = tot_cycles(os.path.join(FINAL, "blk512_ideal_t1_r16"))
    data["block_us"]["blk512_ideal_t1_r16 (per read_data)"] = {
        "a100": t1_a, "ipdom": t1_i / MHZ / 16 if t1_i else None, "its": t1_s / MHZ / 16 if t1_s else None}
    for name in BLOCK_ROWS:
        i, s = tot_cycles(os.path.join(IPDOM_DIR, name)), tot_cycles(os.path.join(FINAL, name))
        data["block_us"][name] = {"a100": (low.get(name) or {}).get("us"), "a100_runs": (low.get(name) or {}).get("runs"),
                                  "ipdom": i / MHZ if i else None, "its": s / MHZ if s else None}
    md = ["| Row | A100 | Post-dominator stack | ITS |", "| --- | ---: | ---: | ---: |"]
    for name, v in data["block_us"].items():
        md.append(f"| `{name}` | {v['a100']:,.1f} µs | {v['ipdom']:,.1f} ({ratio(v['ipdom'], v['a100'])}) | "
                  f"{v['its']:,.1f} ({ratio(v['its'], v['a100'])}) |" if v["a100"] and v["ipdom"] and v["its"] else
                  f"| `{name}` | {v['a100']} | {v['ipdom']} | {v['its']} |")
    q = data["queue_bench_us"]
    md += ["", "| queue_bench, µs a command | A100 | Post-dominator stack | ITS |", "| --- | ---: | ---: | ---: |"]
    for case in ("lane1", "warp1q32"):
        for ph in ("submit", "poll_detect", "dequeue", "total"):
            vals = [(q[case].get(k) or {}).get(ph) for k in ("a100", "ipdom", "its")]
            md.append(f"| {case}, {ph} | " + " | ".join("-" if x is None else f"{x:,.1f}" for x in vals) + " |")
    h = data["hit_cycles_per_step"]
    fmt = lambda x: "-" if x is None else f"{x:,.0f}"
    md += ["", f"Hit probe (one warp, one page), cycles a step: A100 {fmt(h['a100'])}, post-dominator stack "
               f"{fmt(h['ipdom'])}, ITS {fmt(h['its'])}."]
    fws = [x for x in data["frameworks_warm_us"] if x["status"] == "PASS" and x["sim_us"] and x["a100_us"]]
    if fws:
        rs = [x["sim_us"] / x["a100_us"] for x in fws]
        ks = [x["sim_kernel_us"] / x["a100_kernel_us"] for x in fws if x["sim_kernel_us"] and x["a100_kernel_us"]]
        data["frameworks_summary"] = {
            "n": len(rs), "warm_pass_median": round(statistics.median(rs), 3),
            "warm_pass_geomean": round(statistics.geometric_mean(rs), 3),
            "kernel_n": len(ks), "kernel_median": round(statistics.median(ks), 3) if ks else None,
            "kernel_geomean": round(statistics.geometric_mean(ks), 3) if ks else None}
        md += ["", "| Framework variant, bam mode | A100 kernels µs (nsys, both passes) | Simulator µs | Ratio | "
                   "Warm pass ratio |", "| --- | ---: | ---: | ---: | ---: |"]
        for x in fws:
            k = (f"{x['a100_kernel_us']:,.1f} | {x['sim_kernel_us']:,.1f} | {x['sim_kernel_us'] / x['a100_kernel_us']:.2f}"
                 if x["sim_kernel_us"] and x["a100_kernel_us"] else "- | - | -")
            md.append(f"| {x['row']} | {k} | {x['sim_us'] / x['a100_us']:.2f} |")
        md.append(f"| {len(rs)} variants, median / geomean | | | "
                  + (f"{statistics.median(ks):.2f} / {statistics.geometric_mean(ks):.2f}" if ks else "-")
                  + f" | {statistics.median(rs):.2f} / {statistics.geometric_mean(rs):.2f} |")
    text = "\n".join(md) + "\n"
    print(text)
    if a.write:
        os.makedirs(OUT, exist_ok=True)
        json.dump(data, open(os.path.join(OUT, a.name), "w"), indent=1)
        open(os.path.join(OUT, a.tables), "w").write(text)
        print("wrote", OUT)


if __name__ == "__main__":
    main()
