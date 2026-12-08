#!/usr/bin/env python3
"""Tables of the 2026-10-09 calibration sensitivity study (docs/a100_results_20261009.md#sensitivity-study).

The A100's response to one setting at a time (a100/campaign.sh steps 18-20, in docs/data/a100_20261009/) next to
the simulator's response to its own settings (AccelSim2-GIDS/gids/scripts/run_sim_sensitivity_20261009.sh and
run_bam_block_future_sweep.py --low-queues 1). The simulator's numbers are read from its result directories when
they exist and snapshotted into docs/data/a100_20261009/sim_sensitivity.json (--snapshot), so the tables can be
rebuilt from the archive alone. Prints Markdown.

    python3 a100/analyze_sensitivity.py [--snapshot]
"""
import argparse
import collections
import csv
import glob
import json
import os
import re
import statistics

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.normpath(os.path.join(HERE, "../.."))
SIM_MHZ = 1410.0
KERNEL_RE = re.compile(r"kernel_name = (\S+)\s*\nkernel_launch_uid = ([\d ]+)\s*\n(?:.*\n){0,12}?gpu_sim_cycle = (\d+)")
SUITE_ROWS = ("cache_wave1_sm22_calibrated", "pattern_wave1_sm22_calibrated", "cache_wave1_sm108_calibrated",
              "pattern_wave1_sm108_calibrated")


def jsonl(path):
    if not os.path.exists(path):
        return []
    return [json.loads(line) for line in open(path) if line.strip()]


def labelled(path):
    return {r["label"]: r for r in jsonl(path)}


def num(x, spec=".1f"):
    return format(x, spec) if isinstance(x, (int, float)) else "–"


def table(head, rows):
    out = ["| " + " | ".join(head) + " |", "| --- |" + " ---: |" * (len(head) - 1)]
    return "\n".join(out + ["| " + " | ".join(str(c) for c in r) + " |" for r in rows])


def us_per_cmd(rec):
    return rec["result"]["mean_ns"]["total"] / 1e3 if rec and rec["result"].get("commands") else None


# ------------------------------------------------------------------------------------------------ A100


def one_command(a):
    """queue_bench --lanes / --queue-map=thread (sens_lanes): one queue's contenders, raw and bam paths."""
    r = labelled(os.path.join(a, "sens_lanes/sens.jsonl"))

    def cell(tag, path="raw"):
        return num(us_per_cmd(r.get(f"ln_{path}_lat0_{tag}{'_untraced' if path == 'raw' else ''}")))
    rows = []
    for n in (1, 2, 4, 8, 16, 32):
        rows.append([n, cell(f"warp1q_n{n}"), cell(f"warpsq_n{n}") if n > 1 else "", cell(f"warp_nq_n{n}") if n > 1 else "",
                     cell("warps_nq_n32") if n == 32 else "", cell(f"warp1q_n{n}", "bam"), cell(f"warpsq_n{n}", "bam") if n > 1 else ""])
    for tag, name in (("t1024_1q", "1,024: 32 warps, one queue"), ("t1024_lanes1_1q", "1,024 one-lane warps, one queue"),
                      ("t1024_thread", "1,024: 8 per queue, other warps")):
        rows.append([name, cell(tag), "", "", "", cell(tag, "bam"), ""])
    return table(["contenders", "lanes of one warp, one queue", "one-lane warps, one queue", "lanes of one warp, own queues",
                  "one-lane warps, own queues", "read_data: lanes, one queue", "read_data: warps, one queue"], rows)


def one_command_phases(a):
    r = labelled(os.path.join(a, "sens_lanes/sens.jsonl"))
    rows = []
    for tag, name in (("warp1q_n1", "one lane"), ("warps_nq_n32", "32 one-lane warps, own queues"),
                      ("warp_nq_n32", "32 lanes of one warp, own queues"), ("warpsq_n32", "32 one-lane warps, one queue"),
                      ("warp1q_n32", "32 lanes of one warp, one queue")):
        m = (r.get(f"ln_raw_lat0_{tag}") or {}).get("result", {}).get("mean_ns", {})
        rows.append([name] + [num(m.get(k, 0) / 1e3) for k in ("cid", "submit", "db_to_fetch", "device", "poll_detect",
                                                                  "dequeue", "cid_release", "total")])
    return table(["access_data, ideal device (µs)", "get_cid", "sq_enqueue", "doorbell→fetch", "device", "CQE→poll",
                  "cq_dequeue", "put_cid", "total"], rows)


def single_builds(a):
    builds = [("default", "single_default"), ("exact-ns spin", "single_backoff_exact"), ("no back-off", "single_backoff_none"),
              ("no second read", "single_no_second_read"), ("no counters", "single_no_stats")]
    data = {k: labelled(os.path.join(a, d, "one.jsonl")) for k, d in builds}
    rows = []
    for lbl, name in (("one_raw_lat0_lane1_untraced", "one lane, access_data"), ("one_bam_lat0_lane1", "one lane, read_data"),
                      ("one_raw_lat11000_lane1_untraced", "one lane, access_data, 11 µs device"),
                      ("one_bam_lat11000_lane1", "one lane, read_data, 11 µs device"),
                      ("one_raw_lat0_warps_nq32", "32 one-lane warps, own queues"),
                      ("one_bam_lat0_warps_nq32", "the same, read_data"),
                      ("one_raw_lat0_warp1q32", "one warp, one queue"), ("one_bam_lat0_warp1q32", "the same, read_data")):
        rows.append([name] + [num(us_per_cmd(data[k].get(lbl))) for k, _ in builds])
    return table(["µs per command"] + [k for k, _ in builds], rows)


def protocol_threads(a):
    r = labelled(os.path.join(a, "sens_protocol/sens.jsonl"))

    def c(lbl):
        x = r.get(lbl)
        return f"{num(x['result']['miops'], '.2f')} / {num(us_per_cmd(x), '.0f')}" if x else "–"
    rows = []
    for t in (32, 64, 128, 256, 1024, 4096, 16384, 65536, 131072):
        q = (r.get(f"thr_raw_lat0_t{t}") or {}).get("emu", {}).get("queues_used")
        rows.append([f"{t:,}", q] + [c(f"thr_{p}_lat{lat}_t{t}_untraced") for lat in (0, 11000) for p in ("raw", "bam")])
    for q in (1, 4, 16, 64):
        used = (r.get(f"q_raw_lat0_q{q}") or {}).get("emu", {}).get("queues_used")
        rows.append([f"4,096 on {q} queue{'s' if q > 1 else ''}", used] +
                    [c(f"q_{p}_lat{lat}_q{q}_untraced") for lat in (0, 11000) for p in ("raw", "bam")])
    return table(["threads", "queues used", "access_data, ideal: MIOPS / µs", "read_data, ideal", "access_data, 11 µs",
                  "read_data, 11 µs"], rows)


def backoff(a):
    sets = [("nanosleep (BaM)", "sens_backoff_default"), ("exact-ns spin", "sens_backoff_exact"), ("none", "sens_backoff_none")]
    data = {k: labelled(os.path.join(a, d, "sens.jsonl")) for k, d in sets}
    rows = []
    for path, name in (("raw", "access_data"), ("bam", "read_data")):
        for t in (32, 1024, 4096, 16384, 131072):
            rows.append([f"{name}, {t:,} threads"] +
                        [num((data[k].get(f"bo_{path}_t{t}_untraced") or {}).get("result", {}).get("miops"), ".2f") for k, _ in sets])
    return table(["ideal device, untraced (MIOPS)"] + [k for k, _ in sets], rows)


def block_fixed(a):
    by = {}
    for r in jsonl(os.path.join(a, "sens_block_fixed/rows.jsonl")):
        if r.get("rc") != 0:
            continue
        n = r["name"]
        t, q = int(n.split("_t")[1].split("_")[0]), int(n.split("_r")[1].split("_")[0])
        by[(n.split("_")[1], n.endswith("_untraced"), t, q)] = (r["metrics"]["elapsed_us"], r["emu"]["device_window_ms"] * 1e3)
    out = []
    for ssd in ("ideal", "optane"):
        for t in (256, 1024, 4096, 16384, 65536):
            e1, w1 = by.get((ssd, True, t, 1), (None, None))
            e4, w4 = by.get((ssd, True, t, 4), (None, None))
            if e1 is None or e4 is None:
                continue
            out.append([f"{ssd}, {t:,} threads", num(e1), num(e1 - w1), num(e4), num(e4 - w4), num((e4 - e1) / 3)])
    return table(["BaM block, one SSD, untraced (µs)", "1 read per thread", "outside the device window", "4 reads per thread",
                  "outside the window", "per added read"], out)


def hit_concurrency(a):
    def load(p):
        return {r["label"]: r["result"]["bam_ms_median"] for r in jsonl(p)}
    on, off = load(os.path.join(a, "sens_hit_counters/sens.jsonl")), load(os.path.join(a, "sens_hit_no_stats/sens.jsonl"))
    rows = []
    for mode, name in (("elem_seq", "8 B elements, sequential"), ("elem_uni", "8 B elements, uniform"),
                       ("seqread4k", "seq_read, 4 KiB rows"), ("bamptr4k", "bam_ptr, 4 KiB rows")):
        cells = []
        for c in (1, 2, 4, 8, 16):
            x, y = on.get(f"{mode}_cps{c}"), off.get(f"{mode}_cps{c}")
            cells.append(f"{num(x, '.1f')} / {num(y, '.1f')}" if x and y else "–")
        rows.append([name] + cells)
    return table(["warm pass (ms), counters / none", "4 warps/SM", "8", "16", "32", "64"], rows)


def hit_probe(a, sim):
    runs = {k: json.load(open(os.path.join(a, "hit_probe", f))) for k, f in
            (("counters", "20261009T040018Z.summary.json"), ("none", "20261009T062200Z_no_stats.summary.json"),
             ("repeat", "20261009T062213Z_rep.summary.json")) if os.path.exists(os.path.join(a, "hit_probe", f))}
    cyc = {k: {(r["variant"], r["mode"]): r.get("ubench_cycles_per_step") for r in v["rows"]} for k, v in runs.items()}
    probes = ["chase_p1_w1", "chase_p1_w352", "chase_p32_w352", "indep_p32_w352"]
    rows = []
    for k, name in (("counters", "A100, BaM"), ("repeat", "A100, BaM, rerun"), ("none", "A100, BaM without counters")):
        if k in cyc:
            rows.append([name] + [num(cyc[k].get((p, "bam")), ".0f") for p in probes])
    if "counters" in cyc:
        rows.append(["A100, software-path model (sw2)"] + [num(cyc["counters"].get((p + "_sw2", "sw2")), ".0f") for p in probes])
    names = {"baseline": "bam_artifact_calibrated", "count": "shim 64-bit access counter", "unit4": "metadata atomic unit 4",
             "fence4": "fence latency ×4", "nostat": "no statistics RMWs", "count_unit4": "counter + unit 4"}
    for tag in ("baseline", "count", "unit4", "count_unit4", "nostat", "fence4"):
        d = (sim.get("hit") or {}).get(tag)
        if d:
            rows.append([f"simulator, {names[tag]}"] + [num(d.get(p), ".0f") for p in probes])
    return table(["cycles per hit", "one warp, one page", "352 warps, one page each", "352 warps, 32 pages each",
                  "independent, 32 pages"], rows)


def tracing(a):
    rows = []
    for name, tr, un in (("latency set", "latency/lat.jsonl", "latency_untraced/lat.jsonl"),
                         ("future SSDs", "future_ssd/fut.jsonl", "future_ssd_untraced/fut.jsonl"),
                         ("future SSDs, wide", "future_ssd_wide/fut.jsonl", "future_ssd_wide_untraced/fut.jsonl"),
                         ("protocol", "sens_protocol/sens.jsonl", "sens_protocol/sens.jsonl"),
                         ("one queue's contenders", "sens_lanes/sens.jsonl", "sens_lanes/sens.jsonl")):
        x, y = labelled(os.path.join(a, tr)), labelled(os.path.join(a, un))
        rs = [y[k]["result"]["miops"] / x[k[:-9]]["result"]["miops"] for k in y
              if k.endswith("_untraced") and k[:-9] in x and x[k[:-9]]["result"]["miops"] and "dbhost" not in k]
        if rs:
            rows.append([name, len(rs), num(statistics.median(rs), ".3f"), f"{num(min(rs), '.2f')}–{num(max(rs), '.2f')}"])
    for name, tr, un in (("BaM rows (time)", "bam", "bam_untraced"), ("BaM rows, sum model (time)", "bam_sum", "bam_sum_untraced")):
        x = {r["name"]: r for r in jsonl(os.path.join(a, tr, "rows.jsonl")) if r.get("rc") == 0}
        y = {r["name"]: r for r in jsonl(os.path.join(a, un, "rows.jsonl")) if r.get("rc") == 0}
        rs = []
        for n in x:
            for k in ("elapsed_us", "itr1_us", "p1_us", "ms", "total_ms", "time_us"):
                u, v = (x[n].get("metrics") or {}).get(k), ((y.get(n) or {}).get("metrics") or {}).get(k)
                if isinstance(u, (int, float)) and isinstance(v, (int, float)) and v > 0:
                    rs.append(u / v)  # traced time / untraced time: speed of the untraced run
        if rs:
            rows.append([name, len(rs), num(statistics.median(rs), ".3f"), f"{num(min(rs), '.2f')}–{num(max(rs), '.2f')}"])
    return table(["set (untraced speed / traced)", "pairs", "median", "range"], rows)


def repeats(a):
    rows = collections.defaultdict(list)
    for r in jsonl(os.path.join(a, "sens_repeat/rep.jsonl")):
        rows[r["label"].rsplit("_r", 1)[0]].append(r["result"]["miops"])
    out = []
    for k, v in rows.items():
        m = statistics.mean(v)
        out.append([k, len(v), num(m), num(statistics.stdev(v)), num(100 * statistics.stdev(v) / m),
                    f"{num(min(v))}–{num(max(v))}"])
    return table(["row (MIOPS)", "runs", "mean", "sd", "CV %", "range"], out)


# ------------------------------------------------------------------------------------------- simulator


def kernels(path):
    logs = glob.glob(os.path.join(path, "**", "stdout.log"), recursive=True)
    if not logs:
        return []
    return [int(c) for _, _, c in KERNEL_RE.findall(open(logs[0], errors="replace").read())]


def sim_collect(gids_results, hit_root):
    snap = {"lowload": {}, "suite": {}, "hit": {}}
    dirs = {"baseline": "block_lowload_20261009"}
    for d in sorted(glob.glob(os.path.join(gids_results, "sens_lowload_*_20261009"))):
        dirs[os.path.basename(d)[len("sens_lowload_"):-len("_20261009")]] = os.path.basename(d)
    for tag, d in dirs.items():
        for row in sorted(os.listdir(os.path.join(gids_results, d))):
            p = os.path.join(gids_results, d, row)
            v, s = os.path.join(p, "verdict.json"), os.path.join(p, "raw/summary.csv")
            if not (os.path.isdir(p) and os.path.exists(v) and os.path.exists(s)) or json.load(open(v)).get("status") != "PASS":
                continue
            rec = list(csv.DictReader(open(s)))[0]
            sel = [int(x) for x in (rec.get("gids_direct_io_queue_selections") or "0").split(",") if x]
            cyc = float(rec["tot_sim_cycles"])
            snap["lowload"].setdefault(tag, {})[row] = {
                "cycles": cyc, "us_per_read": cyc / SIM_MHZ / 16, "queues_used": sum(1 for x in sel if x),
                "lock_retries": int(rec.get("gids_total_bam_queue_lock_retries") or 0)}
    for d in ["suite_countaccess_20261009"] + sorted(os.path.basename(x) for x in glob.glob(os.path.join(gids_results, "sens_suite_*_20261009"))):
        tag = "count_accesses" if d.startswith("suite_count") else d[len("sens_suite_"):-len("_20261009")]
        for row in SUITE_ROWS:
            p = os.path.join(gids_results, d, row)
            v, stopped = os.path.join(p, "verdict.json"), os.path.join(p, "STOPPED.txt")
            passed = os.path.exists(v) and json.load(open(v)).get("status") == "PASS"
            if passed or os.path.exists(stopped):  # a run stopped on purpose (STOPPED.txt) gives its finished launches
                ks = kernels(p)
                if len(ks) >= 2:
                    rec = {"first_us": ks[0] / SIM_MHZ, "warm_us": ks[1] / SIM_MHZ}
                    if not passed:
                        rec.update(stopped=open(stopped).readline().strip(), launches_done=len(ks))
                    snap["suite"].setdefault(tag, {})[row] = rec
    for r in json.load(open(os.path.join(REPO, "docs/data/bam_artifact_suite_20261006.json")))["rows"]:
        ls = (r.get("comparison") or {}).get("launches") or []
        if r["name"] in SUITE_ROWS and len(ls) >= 2:
            snap["suite"].setdefault("baseline", {})[r["name"]] = {"first_us": ls[0]["sim_us"], "warm_us": ls[1]["sim_us"]}
    iters = {}
    base_hit = os.path.join(hit_root, "20261008T044516Z_main_c6bd985/summary.json")
    if os.path.exists(base_hit):
        for r in json.load(open(base_hit))["rows"]:
            iters[r["variant"]] = r["iters"]
            if r["mode"] == "bam" and r.get("gids_cycles_per_step"):
                snap["hit"].setdefault("baseline", {})[r["variant"]] = r["gids_cycles_per_step"]
    for d in sorted(glob.glob(os.path.join(hit_root, "*_sens_*"))):
        tag = os.path.basename(d).split("_sens_", 1)[1]
        for p in glob.glob(os.path.join(d, "gids", "*_bam")):
            v = os.path.basename(p)[:-4]
            ks = kernels(p)  # warm-up launch, then two passes: the last kernel is the warm pass
            if len(ks) == 3 and v in iters and os.path.exists(os.path.join(p, "raw/summary.csv")):
                snap["hit"].setdefault(tag, {})[v] = ks[-1] / iters[v]
    return snap


def sim_lowload(sim):
    cols = [("blk_ideal512_t1_r16_n1_pcie18", "one lane, ideal"), ("blk_optane512_t1_r16_n1_pcie18", "one lane, Optane"),
            ("blk_ideal512_t32_r16_n1_pcie18", "one warp, ideal"), ("blk_optane512_t32_r16_n1_pcie18", "one warp, Optane"),
            ("blk_ideal512_t1024_r16_n1_pcie18", "1,024 threads, ideal")]
    names = {"baseline": "native_l2_v2 (block rows)", "gpuside": "bam_gpu_side", "calibrated": "bam_artifact_calibrated",
             "cqpoll30": "CQ poll 30 cycles", "cqpoll300": "CQ poll 300 cycles", "sqdb200": "SQ doorbell 200 cycles",
             "sleepns": "nanosleep in ns", "lockretry": "lock retry reads", "fence4": "fence latency ×4",
             "t1": "native_l2_v2", "t1_gpuside": "bam_gpu_side", "smmod": "queue policy bam_sm_mod",
             "smmod_gpuside": "bam_sm_mod + bam_gpu_side", "q1": "one queue (num_queues=1)"}
    rows = []
    for tag in names:
        d = sim["lowload"].get(tag)
        if not d:
            continue
        cells = []
        for row, _ in cols:
            x = d.get(row + ("_q1" if tag == "q1" else ""))
            cells.append(f"{num(x['us_per_read'])} ({x['queues_used']} q)" if x else "")
        rows.append([names[tag]] + cells)
    rows.append(["A100, BaM block (low_load)", "", "", "215.9 (1 q)", "239.9 (1 q)", "303.8 (32 q)"])
    rows.append(["A100, queue_bench read_data", "32.8", "53.7", "236.9 (1 q)", "261.3 (1 q)", "1524.3 (1 q)"])
    return table(["simulator setting: µs per read (queues used)"] + [n for _, n in cols], rows)


def sim_suite(a, sim):
    names = {"baseline": "bam_artifact_calibrated", "nostat": "no statistics RMWs (STAT_ATOMICS=0)",
             "unit2": "metadata atomic unit 2 cycles", "unit4": "metadata atomic unit 4 cycles",
             "count_accesses": "shim 64-bit access counter (COUNT_ACCESSES=1)", "count_unit4": "counter + unit 4",
             "fence4": "fence latency ×4"}
    rows, notes = [], []
    for tag in names:
        d = sim["suite"].get(tag)
        if d:
            cells = []
            for r in SUITE_ROWS:
                x = d.get(r) or {}
                cells.append(num(x.get("warm_us")) + ("*" if x.get("stopped") else ""))
                if x.get("stopped"):
                    notes.append(f"\\* {names[tag]}, {r}: {x['stopped']}.")
            rows.append([names[tag]] + cells)
    for step, name in (("bam", "A100, with counters"), ("bam_no_stats", "A100, without counters")):
        m = {r["name"]: r["metrics"] for r in jsonl(os.path.join(a, step, "rows.jsonl")) if r.get("rc") == 0}
        rows.append([name] + [num((m.get(r) or {}).get("itr1_us") or (m.get(r) or {}).get("p1_us")) for r in SUITE_ROWS])
    return table(["setting: warm pass (µs)", "ORIG cache Itr1, 22 SMs", "pattern P1, 22 SMs", "cache Itr1, 108 SMs",
                  "pattern P1, 108 SMs"], rows) + ("\n\n" + "\n".join(notes) if notes else "")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--a100", default=os.path.join(HERE, "../docs/data/a100_20261009"))
    ap.add_argument("--gids-results", default=os.path.join(REPO, "AccelSim2-GIDS/gids/results"))
    ap.add_argument("--hit-results", default=os.path.join(REPO, "benchmarks/results/90_bam_hit_probe"))
    ap.add_argument("--snapshot", action="store_true", help="write the simulator numbers into the archive")
    a = ap.parse_args()
    snap_path = os.path.join(a.a100, "sim_sensitivity.json")
    if os.path.isdir(a.gids_results):
        sim = sim_collect(a.gids_results, a.hit_results)
        if a.snapshot:
            with open(snap_path, "w") as f:
                json.dump(sim, f, indent=1)
    else:
        sim = json.load(open(snap_path))
    parts = [("One command: one queue's contenders (A100, ideal device, µs per command)", one_command(a.a100)),
             ("Where one command's time goes (A100, traced)", one_command_phases(a.a100)),
             ("One command on each build (A100)", single_builds(a.a100)),
             ("Threads and queues (A100, one SSD, untraced)", protocol_threads(a.a100)),
             ("Back-off (A100)", backoff(a.a100)),
             ("BaM block: outside the device window (A100)", block_fixed(a.a100)),
             ("Simulator: BaM block at low load", sim_lowload(sim)),
             ("Warm hits against warps per SM (A100, cache_bench)", hit_concurrency(a.a100)),
             ("Hit probe (cycles per hit)", hit_probe(a.a100, sim)),
             ("Simulator: ORIG cache and pattern rows", sim_suite(a.a100, sim)),
             ("Profiling off (A100)", tracing(a.a100)),
             ("Run-to-run spread (A100, five runs, untraced)", repeats(a.a100))]
    print("\n\n".join(f"### {t}\n\n{body}" for t, body in parts))


if __name__ == "__main__":
    main()
