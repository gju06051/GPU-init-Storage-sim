#!/usr/bin/env python3
"""Each L2 half's warps in the 2026-10-26 far-L2 campaign (a100/far_l2_a100.sh).

  python3 gpu_emulator/a100/analyze_far_l2.py RESULT_DIR [--json OUT.json] [--md OUT.md]
  python3 gpu_emulator/a100/analyze_far_l2.py --sim SIM_DIR [SIM_DIR ...] [--config CONFIG] [--json ...] [--md ...]

The halves come from the campaign's own l2_map (l2map.out; analyze_config_ubench.l2_structure): side a holds
SM 0. The targets' home half at each offset comes from the home step (one warp per SM, one dependent add at a
time): the side whose warps take fewer cycles an iteration. For every atomic_probe record: each side's cycles
per iteration (mean, max over its warps), the cell's throughput (lane operations per SM cycle), the far / near
ratio, and how fast the far side progresses while the near side still runs and after it has finished (from the
warps' chunk timestamps). For every cache_bench hit run: each side's mean cycles per step; there the slower side
is the far one (the run places BaM's page states itself). The ncu step's reports, exported as CSV next to them
(`ncu --import X.ncu-rep --page raw --csv > X.csv`, no GPU needed), give each profiled cell's L2 counters.
The gap step's records (pair_gap_weak; its control) and, with --sim, the pair_gap_weak records get a table of
their own, with the far side's cycles less the spin; so do the page step's (pair_page_weak; its control) and,
with --sim, the records of the runs with pair_page_weak cells, with the far side's cycles per far warp (each
warp access to a line waits for the far warps' accesses before it). The page step's BaM hit runs (nostats, nopage) join the hit table.
With --sim, each SIM_DIR comes from a100/far_l2_sim.sh (one or more runs of one model): the sides are the config's -gpgpu_l2_far_sms (side b), the
targets' home half follows their address (-gpgpu_l2_numa_home_stride), clock64 counts 4 a cycle there, and the
throughput comes from the slowest warp's span (the simulator's CUDA events measure host time).
"""
import argparse
import csv
import glob
import json
import os
import re
import statistics
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from analyze_config_ubench import l2_structure, l2map_rows  # noqa: E402


def load(path):
    if not os.path.exists(path):
        return []
    return [json.loads(line) for line in open(path) if line.strip()]


def sides(result_dir):
    """{sm: 'a' | 'b'} from the campaign's l2_map dump (l2map.out)."""
    rows = l2map_rows(os.path.join(result_dir, "l2map.out"))
    if not rows:
        raise SystemExit(f"no L2MAP_LINES in {result_dir}/l2map.out")
    a, b, _, _, _ = l2_structure(rows)
    return {s: "a" for s in a} | {s: "b" for s in b}


def config_sides(config):
    """{sm: 'a' | 'b'} and the home stride from a gpgpusim.config: side b is -gpgpu_l2_far_sms."""
    text = open(config).read()
    n = int(re.search(r"^-gpgpu_n_clusters\s+(\d+)", text, re.M).group(1)) * \
        int(re.search(r"^-gpgpu_n_cores_per_cluster\s+(\d+)", text, re.M).group(1))
    far = set()
    for part in re.search(r"^-gpgpu_l2_far_sms\s+(\S+)", text, re.M).group(1).split(","):
        a, _, b = part.partition("-")
        far.update(range(int(a), int(b or a) + 1))
    stride = int(re.search(r"^-gpgpu_l2_numa_home_stride\s+(\d+)", text, re.M).group(1))
    return {s: "b" if s in far else "a" for s in range(n)}, stride


def clock_scale(r):
    """clock64 counts per cycle: GPGPU-Sim's counts 4 a cycle."""
    return 4.0 if "GPGPU-Sim" in str(r.get("gpu", "")) else 1.0


def _list(v):
    if isinstance(v, list):
        return v
    s = str(v)
    return json.loads(s) if s.startswith("[") else [float(x) for x in s.split(",") if x]


def per_side(values, sms, side_of):
    """{'a': [...], 'b': [...]} of per-warp values by the side of each warp's SM."""
    out = {"a": [], "b": []}
    for v, s in zip(values, sms):
        out[side_of[int(s)]].append(float(v))
    return out


def stats(v):
    return {"n": len(v), "mean": statistics.mean(v), "max": max(v)} if v else {"n": 0}


def cell_key(r):
    return (r["target"], r["op"], r["lanes_per_warp"], r["warps"], r.get("block", 256), r.get("offset_bytes", 0))


def homes(records, side_of):
    """{(target, offset_bytes): {'near': side, 'a': mean, 'b': mean}} from the home step's records."""
    out = {}
    for r in records:
        if "warp_cycles" not in r:
            continue
        cyc = [c / r["iters"] / clock_scale(r) for c in _list(r["warp_cycles"])]
        g = per_side(cyc, _list(r["warp_sm"]), side_of)
        ma, mb = statistics.mean(g["a"]), statistics.mean(g["b"])
        out[(r["target"], r.get("offset_bytes", 0))] = {"near": "a" if ma <= mb else "b", "a": ma, "b": mb,
                                                        "far_minus_near": abs(ma - mb)}
    return out


def far_progress(r, side_of, near):
    """The far side's rate (iterations per ns over all its warps) before and after the near side's last warp
    finished, from each warp's kChunks + 1 timestamps (start, after each equal part of its iterations)."""
    ns = _list(r.get("warp_ns", []))
    if not ns:
        return None
    sms = _list(r["warp_sm"])
    k = len(ns[0]) - 1
    per_chunk = r["iters"] / k
    near_end = max(t[-1] for t, s in zip(ns, sms) if side_of[int(s)] == near)
    far = [t for t, s in zip(ns, sms) if side_of[int(s)] != near]
    if not far:
        return None
    far_end = max(t[-1] for t in far)
    done = 0.0  # far iterations completed by near_end (linear inside a chunk)
    for t in far:
        for c in range(k):
            if t[c + 1] <= near_end:
                done += per_chunk
            elif t[c] < near_end:
                done += per_chunk * (near_end - t[c]) / max(t[c + 1] - t[c], 1)
    total = per_chunk * k * len(far)
    before = done / near_end if near_end > 0 else 0.0
    after = (total - done) / (far_end - near_end) if far_end > near_end else None
    return {"near_end_ns": near_end, "far_end_ns": far_end, "far_done_by_near_end": done / total,
            "rate_before": before, "rate_after": after,
            "after_over_before": after / before if after is not None and before > 0 else None}


def probe_rows(records, side_of, home, near_of=None):
    """One row per atomic_probe record; near_of(record) names the near side when no home step applies."""
    rows = []
    for r in records:
        if "warp_cycles" not in r:
            continue
        spans = [c / clock_scale(r) for c in _list(r["warp_cycles"])]
        cyc = [c / r["iters"] for c in spans]
        g = per_side(cyc, _list(r["warp_sm"]), side_of)
        if near_of:
            near = near_of(r)
        else:
            h = home.get((r["target"], r.get("offset_bytes", 0)))
            near = h["near"] if h else None
        cpn = r.get("sm_cycles_per_ns") or 0
        lane_ops = r["warps"] * r["lanes_per_warp"] * r["iters"]
        row = {"target": r["target"], "op": r["op"], "lanes": r["lanes_per_warp"], "warps": r["warps"],
               "block": r.get("block", 256), "offset_kib": r.get("offset_bytes", 0) >> 10,
               "gap_cycles": r.get("gap_cycles", 0), "label": r.get("label"),
               "ops_per_cycle": r["ops_per_ns"] / cpn if cpn and clock_scale(r) == 1 else lane_ops / max(spans),
               "ops_per_cycle_span": lane_ops / max(spans), "near": near,
               "a": stats(g["a"]), "b": stats(g["b"])}
        if near:
            far = "b" if near == "a" else "a"
            row["near_mean"], row["far_mean"] = row[near].get("mean"), row[far].get("mean")
            if row["near_mean"] and row["far_mean"]:
                row["far_over_near"] = row["far_mean"] / row["near_mean"]
            row["progress"] = far_progress(r, side_of, near)
        rows.append(row)
    return rows


def hit_rows(records, side_of):
    rows = []
    for r in records:
        res, cfg = r["result"], r["config"]
        if "probe_warp_cycles_per_step" not in res:
            continue
        scale = 4.0 if "GPGPU-Sim" in r.get("device", {}).get("name", "") else 1.0
        cyc = [c / scale for c in _list(res["probe_warp_cycles_per_step"])]
        g = per_side(cyc, _list(res["probe_warp_sm"]), side_of)
        row = {"label": r.get("label"), "warps": cfg["probe_warps"], "spread": cfg["probe_spread"],
               "chase": cfg["probe_chase"], "a": stats(g["a"]), "b": stats(g["b"]),
               "kernel_step": res["probe_bam_cycles_per_step"] / scale}
        if g["a"] and g["b"]:
            slow = "a" if row["a"]["mean"] > row["b"]["mean"] else "b"
            fast = "b" if slow == "a" else "a"
            row["slow_side"], row["slow_over_fast"] = slow, row[slow]["mean"] / row[fast]["mean"]
        rows.append(row)
    return rows


NCU_METRICS = {
    "us": "gpu__time_duration.sum",
    "atom_sectors": "lts__t_sectors_srcunit_tex_op_atom_dot_alu.sum",
    "red_sectors": "lts__t_sectors_srcunit_tex_op_red.sum",
    "read_sectors": "lts__t_sectors_srcunit_tex_op_read.sum",
    "fabric_requests": "lts__t_requests_srcunit_ltcfabric.sum",
    "fabric_sectors": "lts__t_sectors_srcunit_ltcfabric.sum",
    "atomic_input_max": "lts__d_atomic_input_cycles_active.max",
    "lts_cycles": "lts__cycles_elapsed.avg",
}


def ncu_rows(result_dir):
    """One row per exported ncu report: its cell (the file name) and L2 counters; atomic_input_busy is the
    busiest slice's atomic input active over the kernel's L2 cycles."""
    rows = []
    for path in sorted(glob.glob(os.path.join(result_dir, "ncu", "*.csv"))):
        table = list(csv.reader(open(path)))
        if len(table) < 3:
            continue
        head, units, data = table[0], table[1], table[2]
        row = {"cell": os.path.basename(path)[:-4]}
        for key, metric in NCU_METRICS.items():
            if metric in head:
                i = head.index(metric)
                v = float(data[i].replace(",", ""))
                if key == "us":
                    v *= {"nsecond": 1e-3, "usecond": 1.0, "msecond": 1e3}[units[i]]
                row[key] = v
        if row.get("lts_cycles"):
            row["atomic_input_busy"] = row.get("atomic_input_max", 0) / row["lts_cycles"]
        rows.append(row)
    return rows


def fmt(v, f="{:.0f}"):
    return "–" if v is None else f.format(v)


def markdown(home, matrix, ladder, hits, side_of, ncu=(), gap=(), page=()):
    n_a = sum(1 for s in side_of.values() if s == "a")
    out = [f"L2 sides: a = {n_a} SMs (SM 0's), b = {len(side_of) - n_a} SMs.", ""]
    if home:
        out += ["### Home half of the targets (one warp per SM, dependent adds; cycles an iteration)", "",
                "| Target | Offset KiB | Side a | Side b | Near |", "| --- | ---: | ---: | ---: | --- |"]
        for (t, off), h in sorted(home.items()):
            out.append(f"| {t} | {off >> 10} | {h['a']:.0f} | {h['b']:.0f} | {h['near']} |")
    for title, rows in (("Matrix", matrix), ("Ladder", ladder)):
        if not rows:
            continue
        out += ["", f"### {title} (cycles an iteration per warp; far / near; lane ops per SM cycle)", "",
                "| Target | Op | Lanes | Warps | Block | Off | Near mean | Far mean | Far max | Far/near | Ops/cycle"
                " | Far after/before |",
                "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
        for r in rows:
            far = ("b" if r["near"] == "a" else "a") if r["near"] else None
            p = r.get("progress") or {}
            out.append(f"| {r['target']} | {r['op']} | {r['lanes']} | {r['warps']} | {r['block']} | {r['offset_kib']} "
                       f"| {fmt(r.get('near_mean'))} | {fmt(r.get('far_mean'))} "
                       f"| {fmt(r[far].get('max') if far else None)} | {fmt(r.get('far_over_near'), '{:.2f}')} "
                       f"| {fmt(r['ops_per_cycle'], '{:.3f}')} | {fmt(p.get('after_over_before'), '{:.2f}')} |")
    if gap:
        out += ["", "### Gap sweep (cycles an iteration per warp, the spin included; far / near)", "",
                "| Target | Op | Warps | Block | Off | Gap | Run | Near mean | Far mean | Far − gap | Far/near |",
                "| --- | --- | ---: | ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: |"]
        for r in sorted(gap, key=lambda r: (r["offset_kib"], r["op"], r["gap_cycles"], r.get("label") or "")):
            less = r["far_mean"] - r["gap_cycles"] if r.get("far_mean") is not None else None
            out.append(f"| {r['target']} | {r['op']} | {r['warps']} | {r['block']} | {r['offset_kib']} "
                       f"| {r['gap_cycles']} | {r.get('label') or ''} | {fmt(r.get('near_mean'))} "
                       f"| {fmt(r.get('far_mean'))} | {fmt(less)} | {fmt(r.get('far_over_near'), '{:.2f}')} |")
    if page:
        out += ["", "### Page reads (cycles an iteration per warp; far / near; the far side's per far warp)", "",
                "| Target | Op | Warps | Block | Off | Run | Near mean | Far mean | Far warps | Far / far warp "
                "| Far/near |",
                "| --- | --- | ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: |"]
        for r in sorted(page, key=lambda r: (r["offset_kib"], r["op"], r.get("label") or "")):
            n = r[{"a": "b", "b": "a"}[r["near"]]]["n"] if r["near"] else 0
            per = r["far_mean"] / n if n and r.get("far_mean") is not None else None
            out.append(f"| {r['target']} | {r['op']} | {r['warps']} | {r['block']} | {r['offset_kib']} "
                       f"| {r.get('label') or ''} | {fmt(r.get('near_mean'))} | {fmt(r.get('far_mean'))} | {n} "
                       f"| {fmt(per)} | {fmt(r.get('far_over_near'), '{:.2f}')} |")
    if hits:
        out += ["", "### BaM's hit path (cache_bench --mode=probe; cycles a step per warp)", "",
                "| Run | Warps | Spread | Chase | Side a | Side b | Slow side | Slow/fast | Kernel step |",
                "| --- | ---: | ---: | ---: | ---: | ---: | --- | ---: | ---: |"]
    for r in hits:
        out.append(f"| {r['label']} | {r['warps']} | {int(r['spread'])} | {int(r['chase'])} | {fmt(r['a'].get('mean'))} "
                   f"| {fmt(r['b'].get('mean'))} | {r.get('slow_side', '–')} | {fmt(r.get('slow_over_fast'), '{:.2f}')} "
                   f"| {r['kernel_step']:.0f} |")
    if ncu:
        out += ["", "### Nsight Compute, one cell's measured launch (L2 sectors; busiest slice's atomic input)", "",
                "| Cell | µs | Atomic | Read | Fabric requests | Fabric sectors | Atomic input busy |",
                "| --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
        for r in ncu:
            out.append(f"| {r['cell']} | {r['us']:.1f} | {r['atom_sectors'] + r['red_sectors']:.0f} "
                       f"| {r['read_sectors']:.0f} | {r['fabric_requests']:.0f} | {r['fabric_sectors']:.0f} "
                       f"| {r['atomic_input_busy']:.0%} |")
    return "\n".join(out) + "\n"


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("result_dir", nargs="+", help="the campaign's OUT_DIR (A100: one)")
    ap.add_argument("--sim", action="store_true", help="the directories come from a100/far_l2_sim.sh")
    ap.add_argument("--config", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../AccelSim2-GIDS/"
                                                     "gids/configs/accelsim/canonical/a100_hbm2e_full_40ch.gpgpusim.config"),
                    help="with --sim: the simulator config (its L2 sides and home stride)")
    ap.add_argument("--json")
    ap.add_argument("--md")
    a = ap.parse_args()
    d = a.result_dir[0]
    if a.sim:
        side_of, stride = config_sides(a.config)

        def near_of(r):
            return "b" if (int(r["target_base"], 16) // stride) & 1 else "a"

        records = []
        for d in a.result_dir:  # a record's label names its run: SIM_DIR/cell
            for p in sorted(glob.glob(os.path.join(d, "*", "atomic.jsonl"))):
                for x in load(p):
                    x["label"] = f"{os.path.basename(os.path.normpath(d))}/{os.path.basename(os.path.dirname(p))}"
                    records.append(x)
        matrix = probe_rows(records, side_of, {}, near_of)
        hits = []
        for d in a.result_dir:  # SIM_DIR/cell too: the hit cells of several runs share their names
            for p in sorted(glob.glob(os.path.join(d, "hit_*", "cache_bench.jsonl"))):
                for r in hit_rows(load(p), side_of):
                    r["label"] = f"{os.path.basename(os.path.normpath(d))}/{os.path.basename(os.path.dirname(p))}"
                    hits.append(r)
        summary = {"sides": {s: side_of[s] for s in sorted(side_of)}, "matrix": matrix, "hit": hits}
        # a run with pair_page_weak cells is a page step: its control goes to the page table too
        page_runs = {r["label"].split("/")[0] for r in matrix if r["op"] == "pair_page_weak"}
        page = [r for r in matrix if r["op"] == "pair_page_weak" or r["label"].split("/")[0] in page_runs]
        md = markdown({}, [r for r in matrix if r["op"] != "pair_gap_weak" and r not in page], [], hits, side_of,
                      gap=[r for r in matrix if r["op"] == "pair_gap_weak"], page=page)
        write(a, summary, md)
        return
    side_of = sides(d)
    home = homes(load(os.path.join(d, "home.jsonl")), side_of)
    matrix = probe_rows(load(os.path.join(d, "matrix.jsonl")), side_of, home)
    ladder = probe_rows(load(os.path.join(d, "ladder.jsonl")), side_of, home)
    gap = probe_rows(load(os.path.join(d, "gap.jsonl")), side_of, home)
    page = probe_rows(load(os.path.join(d, "page.jsonl")), side_of, home)
    hits = []
    for v in ("nostats", "relrel", "relboth", "nopage"):
        for r in hit_rows(load(os.path.join(d, f"hit_{v}.jsonl")), side_of):
            r["build"] = v
            r["label"] = f"{v}/{r['label']}"
            hits.append(r)
    ncu = ncu_rows(d)
    summary = {"sides": {s: side_of[s] for s in sorted(side_of)},
               "home": [{"target": t, "offset_bytes": off, **h} for (t, off), h in sorted(home.items())],
               "matrix": matrix, "ladder": ladder, "hit": hits, "ncu": ncu, "gap": gap, "page": page}
    md = markdown(home, matrix, ladder, hits, side_of, ncu, gap, page)
    write(a, summary, md)


def write(a, summary, md):
    if a.json:
        with open(a.json, "w") as f:
            json.dump(summary, f, indent=1)
    if a.md:
        with open(a.md, "w") as f:
            f.write(md)
    if not a.json and not a.md:
        sys.stdout.write(md)


if __name__ == "__main__":
    main()
