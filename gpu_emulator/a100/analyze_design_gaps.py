#!/usr/bin/env python3
"""Where the simulator's design, not its parameters, keeps it from the A100 emulator: the quantitative evidence
behind docs/simulator_design_gaps_20261010.md, from the archived A100 runs and the 108-SM simulator runs only.

  bam path        frameworks in bam mode, warm pass: the simulator / A100 split into BaM's statistics counters
                  (A100 with / without them, frameworks_ubench/no_stats) and the rest; a counters-off snapshot
                  (2026-10-11) compares both sides without them and takes their cost from step 27 (bd3)
  host time       share of a pass the A100 spends outside kernels (pass time vs nsys kernel time)
  divergence      kernels whose active threads per warp instruction fall well below the A100's (IPDOM)
  instructions    PTX (simulator) against SASS (A100) instruction counts per kernel
  cold pass       first pass against the warm one; DRAM traffic
  configs         the 2026-10-10 calibration on the 108-SM config before / after (direct mode, hit probe)
  L2 halves       the share of the frameworks' L2 sectors that crossed GA100's two L2 halves (campaign step 25)
                  against the simulator's far-half charge, with the far-latency and fence ablations

    python3 a100/analyze_design_gaps.py [--md FILE] [--json FILE]
    python3 a100/analyze_design_gaps.py --archive-l2-fabric   # copy step 25 and the simulator runs into DATA
"""
import argparse
import glob
import json
import math
import os
import re
import statistics

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.normpath(os.path.join(HERE, "../docs/data/a100_20261009"))
# the whole validation rerun on the 2026-10-11 configs, BaM's counters off on both sides (analyze_validation.py
# --snapshot): on the post-dominator stack (BEFORE_ITS); on the current simulator, with independent thread scheduling,
# BaM's own device code next to the backend model and the 2026-10-12 model (atomic units, a fence per thread group,
# loads issued ahead: docs/calibration_residuals_20261012.md) (CURRENT: its direct and device-code runs again on
# 2026-11-30 with the A100 store path and stack lines, docs/validation/storepath_20261130.md; before that on
# 2026-11-03 with the atomic units refitted per operation, docs/validation/atomic_units_20261103.md); validation/
# keeps the 2026-10-09 runs
BEFORE_ITS = "validation_v108calib_20261011"
CURRENT = "validation_storepath_20261130"
# BaM's own device code on the simulated SMs against the A100 (analyze_bam_device.py --write)
DEVICE = "bam_device/bam_device_20261130.json"
# the config probes on the current model (sim_config_ubench.py --archive): with the A100 store path and stack lines,
# 2026-11-30, which repeat the group-fence fix's values of 2026-11-02 (docs/validation/group_fence_20261102.md) line
# for line, as the refitted atomic units of 2026-11-03 did; one
# SM's weak chase at 4 and 32 MB (l2_sweep, numa_probe/sim_sweep_<SWEEP>_<MB>mb.txt), which runs no fence and no
# atomic: main at b58bcdd, 2026-10-27
PROBES = "sim_config/storepath_full_40ch"
SWEEP = "main_b58bcdd"
# one command alone on the current simulator (run_bam_block_future_sweep.py --low-load --low-threads 1, the 2026-10-12
# model) next to the A100's (campaign step 30, v1011_single_default)
ONE_COMMAND = "one_command_20261012.json"
# this round's probes (docs/calibration_residuals_20261012.md), the 2026-10-11 model against this round's: the
# simulator's atomic_probe per operation (analyze_atomic.py --per-op: each side without its launches' fixed time;
# the 2026-10-11 runs and the refitted model's, analyze_atomic_refit.py --export), its_probe's lines, the snapshot
# before for the kernels; its_probe's lines after: the current model (its_sim_20261130.txt, 2026-11-30, the same lines
# as the refitted model's its_sim_20261103.txt)
PREV_ROUND = "validation_its9d_20261011"
ATOMIC_RUNS = ("atomic_sim/base_per_op.json", "atomic_sim/storepath_20261130_per_op.json")
ITS_RUNS = ("its/its_sim_20261011.txt", "its/its_sim_20261130.txt")
ITS_ANALYZE = os.path.normpath(os.path.join(HERE, "../../AccelSim2-GIDS/gids/ubench/its/analyze_its.py"))


def load(p):
    return json.load(open(p)) if os.path.exists(p) else None


def med(xs):
    xs = [x for x in xs if x is not None and math.isfinite(x)]
    return statistics.median(xs) if xs else None


def q(xs, f):
    xs = sorted(x for x in xs if x is not None and math.isfinite(x))
    if not xs:
        return None
    return xs[min(len(xs) - 1, int(f * len(xs)))]


def num(x, spec=".2f"):
    return format(x, spec) if isinstance(x, (int, float)) and math.isfinite(x) else "–"


def table(head, rows):
    return "\n".join(["| " + " | ".join(head) + " |", "| --- |" + " ---: |" * (len(head) - 1)] +
                     ["| " + " | ".join(str(c) for c in r) + " |" for r in rows])


def gmean(xs):
    xs = [x for x in xs if x and x > 0]
    return math.exp(sum(math.log(x) for x in xs) / len(xs)) if xs else None


# ---------------------------------------------------------------------------------------------- sections


def counters_off(points):
    """A snapshot that runs BaM without its statistics counters on both sides (analyze_validation.py --counters off)."""
    return (points.get("settings") or {}).get("counters") == "off"


def bd_warm(run_prefix):
    """case/variant -> median warm pass (us) in bam mode over a breakdown set's eight runs (frameworks_ubench)."""
    runs = {}
    for p in glob.glob(os.path.join(DATA, "frameworks_ubench", f"{run_prefix}_r[0-9]", "*.json")):
        r = load(p)
        for row in r["rows"]:
            if row.get("status") == "PASS" and row["mode"] == "bam" and row.get("pass_ms"):
                runs.setdefault(f"{r['case']}/{row['variant']}", []).append(row["pass_ms"][1] * 1e3)
    return {k: med(v) for k, v in runs.items()}


def bam_path(points):
    """Warm pass in bam mode: simulator / A100 with BaM's counters, / A100 without them (no_stats.patch). A
    counters-off snapshot compares both sides without them; their cost on the A100 then comes from campaign step 27
    (bd3: eight runs with and eight without, interleaved in one session)."""
    if counters_off(points):
        warm = [p for p in points["time"] if p["group"] == "frameworks, bam, warm pass"]
        f = [p["sim_us"] / p["emu_us"] for p in warm]
        on, off = bd_warm("bd3_optane"), bd_warm("bd3_no_stats")
        c = [off[k] / on[k] for k in on if k in off and on[k]]
        out = table(["warm pass, bam mode", "n", "median", "geomean", "p10", "p90"], [
            ["simulator / A100, both without BaM's counters", len(f), num(med(f)), num(gmean(f)), num(q(f, .1)),
             num(q(f, .9))],
            ["A100 without counters / with (step 27, one session)", len(c), num(med(c)), num(gmean(c)), num(q(c, .1)),
             num(q(c, .9))]])
        return out, {"sim_over_a100": med(f), "counter_share": med(c), "counter_share_gmean": gmean(c), "n": len(f)}
    nostat = {}
    for p in glob.glob(os.path.join(DATA, "frameworks_ubench/no_stats/*.json")):
        r = load(p)
        for row in r["rows"]:
            if row.get("status") == "PASS" and row["mode"] == "bam":
                nostat[f"{r['case']}/{row['variant']}"] = row["pass_ms"][1] * 1e3
    rows, f_all, f_cnt, f_rest = [], [], [], []
    for p in points["time"]:
        if p["group"] != "frameworks, bam, warm pass" or p["row"] not in nostat:
            continue
        a, a0, s = p["emu_us"], nostat[p["row"]], p["sim_us"]
        f_all.append(s / a)
        f_cnt.append(a0 / a)
        f_rest.append(s / a0)
        rows.append((p["row"], a, a0, s))
    worst = sorted(rows, key=lambda r: r[2] / r[1])[:6]
    out = table(["warm pass, bam mode (n = %d)" % len(rows), "median", "geomean", "p10", "p90"], [
        ["simulator / A100", num(med(f_all)), num(gmean(f_all)), num(q(f_all, .1)), num(q(f_all, .9))],
        ["A100 without counters / with", num(med(f_cnt)), num(gmean(f_cnt)), num(q(f_cnt, .1)), num(q(f_cnt, .9))],
        ["simulator / A100 without counters", num(med(f_rest)), num(gmean(f_rest)), num(q(f_rest, .1)), num(q(f_rest, .9))]])
    out += "\n\nThe variants where the counters weigh most (A100 warm pass, µs):\n\n" + table(
        ["variant", "A100", "A100 without counters", "simulator"],
        [[r[0], num(r[1], ".1f"), num(r[2], ".1f"), num(r[3], ".1f")] for r in worst])
    return out, {"sim_over_a100": med(f_all), "counter_share": med(f_cnt), "sim_over_nostat": med(f_rest), "n": len(rows)}


def hit_probe(points):
    """The hit probe in bam mode (cycles per step): simulator / A100, with and without BaM's counters (a
    counters-off snapshot: the A100's runs of 2026-10-11, three without the counters and three with them)."""
    def rows_of(path):
        d = load(path) or {"rows": []}
        return {r["variant"]: r["ubench_cycles_per_step"] for r in d["rows"]
                if r.get("mode") == "bam" and r.get("ubench_cycles_per_step")}
    if counters_off(points):
        runs = [rows_of(p) for p in sorted(glob.glob(os.path.join(DATA, "hit_probe/*_a100_20261009_v1011_stats_r*.summary.json")))]
        offs = [rows_of(p) for p in sorted(glob.glob(os.path.join(DATA, "hit_probe/*_a100_20261009_v1011_nostats_r*.summary.json")))]
        nostat = {v: med([r.get(v) for r in offs]) for v in set().union(*offs)} if offs else {}
    else:
        runs = [rows_of(p) for p in sorted(glob.glob(os.path.join(DATA, "hit_probe/*_a100_20261009_v_r*.summary.json")))]
        nostat = rows_of(os.path.join(DATA, "hit_probe/20261009T062200Z_no_stats.summary.json"))
    sim = {p["row"]: p["sim_us"] * 1410 for p in points["time"] if p["group"] == "hit probe, bam"}
    out = []
    for v in sorted(sim):
        a = med([r.get(v) for r in runs])
        out.append([v, num(a, ".0f"), num(nostat.get(v), ".0f"), num(sim[v], ".0f"),
                    num(sim[v] / a if a else None), num(sim[v] / nostat[v] if nostat.get(v) else None)])
    note = ("The simulator runs without BaM's counters (GIDS_BAM_STAT_ATOMICS=0): compare it with the A100 without "
            "them.\n\n" if counters_off(points) else "")
    return note + table(["cell (cycles per step)", "A100", "A100 without counters", "simulator", "sim / A100",
                         "sim / A100 without counters"], out), {"nostat": nostat}


def block_scaling(points):
    rows = []
    for p in points["time"]:
        if p["group"] in ("block, 16 k requests", "block, low load"):
            n = 16384 if "16k" in p["row"] else None
            rows.append([p["row"], num(p["emu_us"], ".0f"), num(p["sim_us"], ".0f"),
                         num(n / p["emu_us"] if n else None, ".1f"), num(n / p["sim_us"] if n else None, ".1f"),
                         num(p["sim_us"] / p["emu_us"])])
    return table(["block row", "A100 µs", "simulator µs", "A100 MIOPS", "simulator MIOPS", "sim / A100"], rows), {}


def host_time(points):
    out_rows, res = [], {}
    for mode in ("direct", "bam"):
        k = {p["row"]: p for p in points["time"] if p["group"] == f"frameworks, {mode}, kernels only (nsys, both passes)"}
        c = {p["row"]: p for p in points["time"] if p["group"] == f"frameworks, {mode}, cold pass"}
        w = {p["row"]: p for p in points["time"] if p["group"] == f"frameworks, {mode}, warm pass"}
        share = sorted((1 - k[r]["emu_us"] / (c[r]["emu_us"] + w[r]["emu_us"]), r) for r in k if r in c and r in w)
        res[mode] = med([s for s, _ in share])
        out_rows.append([mode, len(share), num(med([s for s, _ in share])), num(q([s for s, _ in share], .9)),
                         ", ".join(f"{r.split('/')[1]} {s:.0%}" for s, r in share[::-1][:3])])
    return table(["mode", "variants", "median share of a pass outside kernels", "p90", "largest"], out_rows), res


def divergence(points):
    rows, eff = [], []
    for p in points["kernels"]:
        pr = p["pairs"]
        hw_w, sim_w = pr["warp instructions"]
        hw_t, sim_t = pr["thread instructions"]
        hw_c, sim_c = pr["cycles"]
        if not all([hw_w, sim_w, hw_t, sim_t, hw_c, sim_c]):
            continue
        e = (sim_t / sim_w) / (hw_t / hw_w)
        eff.append(e)
        if e < 0.5:
            rows.append([p["row"], p["kernel"].split("INS")[0].replace("_ZN2bw", "")[:28], num(hw_t / hw_w, ".1f"),
                         num(sim_t / sim_w, ".1f"), num(sim_w / hw_w), num(sim_c / hw_c)])
    seen, uniq = set(), []
    for r in rows:
        if (r[0], r[1]) not in seen:
            seen.add((r[0], r[1]))
            uniq.append(r)
    out = (f"{len(eff)} kernels; active threads per warp instruction, simulator / A100: median {num(med(eff))}, "
           f"{sum(1 for e in eff if e < 0.8)} below 0.8.\n\n" +
           table(["variant", "kernel", "A100 threads / warp instr.", "simulator", "warp instr. sim / A100",
                  "cycles sim / A100"], uniq))
    return out, {"median_efficiency_ratio": med(eff), "below_half": len(uniq)}


def instructions(points):
    t = [p["pairs"]["thread instructions"] for p in points["kernels"]]
    w = [p["pairs"]["warp instructions"] for p in points["kernels"]]
    rt = [s / h for h, s in t if h and s]
    rw = [s / h for h, s in w if h and s]
    return table(["simulator (PTX) / A100 (SASS)", "kernels", "median", "p10", "p90", "sum ratio"], [
        ["thread instructions", len(rt), num(med(rt)), num(q(rt, .1)), num(q(rt, .9)),
         num(sum(s for h, s in t if h and s) / sum(h for h, s in t if h and s))],
        ["warp instructions", len(rw), num(med(rw)), num(q(rw, .1)), num(q(rw, .9)),
         num(sum(s for h, s in w if h and s) / sum(h for h, s in w if h and s))]]), {"thread_median": med(rt)}


def cold_pass(points):
    rows = []
    for mode in ("direct", "bam"):
        for p_ in ("cold", "warm"):
            g = [p["sim_us"] / p["emu_us"] for p in points["time"] if p["group"] == f"frameworks, {mode}, {p_} pass"]
            rows.append([f"{mode}, {p_} pass", len(g), num(med(g))])
    dram = [p["pairs"]["DRAM read sectors"] for p in points["kernels"]]
    hw = sum(h for h, s in dram if h is not None)
    sim = sum(s for h, s in dram if s is not None)
    return (table(["frameworks, simulator / A100", "variants", "median"], rows) +
            f"\n\nDRAM read sectors over the {len(dram)} direct-mode warm-pass kernels: A100 {hw:.3g}, simulator {sim:.3g}."), {}


def configs():
    """Direct mode and the hit probe on the 108-SM config: the configs until 2026-10-09 (before), the 2026-10-10
    A100 values with the average far-half latency (average) and with the L2 halves' copies (copies): the same
    variants on all."""
    snaps = {"before": load(os.path.join(DATA, "validation/points.json")),
             "average": load(os.path.join(DATA, "validation_v108cfg_20261010/points.json")),
             "copies": load(os.path.join(DATA, "validation_v108room_20261010/points.json")),
             "2026-10-11": load(os.path.join(DATA, "validation_v108fix6_20261011/points.json")),
             "+ launch, fences": load(os.path.join(DATA, BEFORE_ITS, "points.json")),
             "+ ITS": load(os.path.join(DATA, CURRENT, "points.json"))}
    snaps = {k: v for k, v in snaps.items() if v}
    if len(snaps) < 2:
        return "no rerun on the new configs archived", {}
    rows, res = [], {}
    mse = lambda rs: statistics.mean((r - 1) ** 2 for r in rs) if rs else None
    for g in ("frameworks, direct, kernels only (nsys, both passes)", "hit probe, direct",
              "frameworks, direct, warm pass"):
        by = {k: {p["row"]: p for p in v["time"] if p["group"] == g} for k, v in snaps.items()}
        common = sorted(set.intersection(*(set(x) for x in by.values())))
        ratios = {k: [by[k][r]["sim_us"] / by[k][r]["emu_us"] for r in common] for k in by}
        no28 = {k: [x for r, x in zip(common, v) if not r.startswith("28_")] for k, v in ratios.items()}
        rows.append([g, len(common)] + [num(med(ratios[k])) for k in snaps] + [num(mse(no28[k]), ".3f") for k in snaps])
        res[g] = {k: {"median": med(ratios[k]), "mse_no28": mse(no28[k]), "n": len(common)} for k in snaps}
    head = (["group", "n"] + [f"median, {k}" for k in snaps] + [f"rel. MSE w/o case 28, {k}" for k in snaps])
    return table(head, rows), res


FABRIC_METRICS = ("lts__t_sectors_srcunit_tex.sum", "lts__t_sectors_srcunit_tex_op_read.sum",
                  "lts__t_sectors_srcunit_tex_op_atom.sum", "lts__t_sectors_srcunit_tex_op_red.sum",
                  "lts__t_sectors_srcunit_tex_lookup_hit.sum", "lts__t_sectors_srcunit_ltcfabric.sum",
                  "lts__t_sectors_srcunit_ltcfabric_op_read.sum", "lts__t_sectors_srcunit_ltcfabric_lookup_hit.sum",
                  "gpc__cycles_elapsed.max")
# simulator runs of the frameworks in direct mode on the 108-SM config (run_gids.py --label)
SIM_CONFIGS = {"before": "v108_20261009", "after": "v108cfg_20261010",
               "far 0": "abl_far0_20261010", "old fences": "abl_oldfence_20261010",
               "copies 1": "v108copies1_20261010", "copies 2": "v108room_20261010",
               # 2026-10-11: copies 2 plus one change each (block placement, the L1 path, 64-byte DRAM fills), and all
               "+ placement": "ablplace_20261011", "+ L1 path": "abll1_20261011", "+ 64-B fills": "ablfill6_20261011",
               "2026-10-11": "v108fix6_20261011",
               # the kernel launch and fences by access kind on top (calibration_gaps_20261011.md)
               "+ launch, fences": "v108calib_20261011"}
# -gpgpu_l2_numa_copies 1 (latency only), 2 (copies take room) and the configs on top of 2: they count the crossings
COPIES = ("copies 1", "copies 2", "+ placement", "+ L1 path", "+ 64-B fills", "2026-10-11", "+ launch, fences")
LATEST = "+ launch, fences"  # the A100 configs now
# the configs whose runs print the L2-halves counters (L2_numa_*): the crossing share per variant


def archive_l2_fabric():
    """DATA/l2_fabric: the A100's step-25 counters per warm-pass kernel (results/a100_20261009/l2fabric_fw_direct)
    and the simulator's direct-mode kernel time per variant against the A100's (kernels only, both passes) for the
    configs before / after and the two ablations of the after config (-gpgpu_l2_far_latency 0; the RTX 3090
    fence and CCTL values)."""
    import sys
    sys.path.insert(0, HERE)
    import analyze_validation as av
    out = os.path.join(DATA, "l2_fabric")
    os.makedirs(out, exist_ok=True)
    variants = []
    for line in open(os.path.join(av.A100, "l2fabric_fw_direct", "profile.jsonl")):
        rec = json.loads(line)
        if rec.get("rc") == 0:
            variants.append({"name": rec["name"], "kernels": [
                {"kernel": k["kernel"], **{m: k["metrics"].get(m) for m in FABRIC_METRICS}} for k in rec["rows"]]})
    with open(os.path.join(out, "a100_kernels.json"), "w") as f:
        json.dump({"source": "a100/campaign.sh step 25 (l2fabric_fw_direct, ncu application replay, warm direct pass)",
                   "variants": variants}, f, indent=0)
    configs = {}
    for key, label in SIM_CONFIGS.items():
        av.SIM_LABEL = label
        av.sim_frameworks_all.cache_clear()
        av.sim_frameworks.cache_clear()
        per = {}
        for x in av.nsys_pairs("direct"):
            acc = per.setdefault(x["row"], [0.0, 0.0])
            acc[0] += x["emu_us"]
            acc[1] += x["sim_us"]
        rows = {r: {"a100_us": e, "sim_us": s} for r, (e, s) in sorted(per.items())}
        for (case, variant, mode), v in av.sim_frameworks().items():  # warm pass, as step 25 profiles it
            row = rows.get(f"{case}/{variant}")
            sec = sum(k.get("numa_sectors", 0) for k in v["kernels"])
            if mode == "direct" and row is not None and sec:
                row["sim_sectors"] = sec
                row["sim_crossed"] = sum(k.get("numa_crossed", 0) for k in v["kernels"]) / sec
        configs[key] = {"label": label, "rows": rows}
    with open(os.path.join(out, "sim_direct_kernel_time.json"), "w") as f:
        json.dump({"source": "a100/analyze_validation.py nsys_pairs('direct') per simulator label; 1410 MHz",
                   "configs": configs}, f, indent=1)
    print(f"archived {len(variants)} A100 variants, simulator configs {', '.join(configs)} into {out}")


def l2_halves():
    """GA100's L2 halves under the frameworks' warm direct kernels: the share of the SMs' L2 sectors that a slice
    of the other half served over the fabric, against the simulator: the 2026-10-10 average model charges
    -gpgpu_l2_far_latency on every access to the other half's slices (about half of them), the copies model
    (-gpgpu_l2_numa_copies) only what crosses (its L2_numa_* counters)."""
    hw = load(os.path.join(DATA, "l2_fabric/a100_kernels.json"))
    sim = load(os.path.join(DATA, "l2_fabric/sim_direct_kernel_time.json"))
    if not hw or not sim:
        return "no L2 fabric run archived", {}
    cfg = sim["configs"]
    ablation = [c for c in ("before", "after", "far 0", "old fences") if c in cfg]
    modes = [c for c in COPIES if c in cfg]
    rowname = {f"{r.replace('/', '_')}_direct": r for r in cfg["after"]["rows"]}
    data = []
    for v in hw["variants"]:
        row = rowname.get(v["name"])
        tot = lambda m: sum(k.get(m) or 0 for k in v["kernels"])
        tex = tot("lts__t_sectors_srcunit_tex.sum")
        if not row or not tex:
            continue
        ratio = {c: (cfg[c]["rows"][row]["sim_us"] / cfg[c]["rows"][row]["a100_us"]) if row in cfg[c]["rows"] else None
                 for c in cfg}
        data.append({"row": row, "sectors": tex, "crossed": tot("lts__t_sectors_srcunit_ltcfabric.sum") / tex,
                     "reads": tot("lts__t_sectors_srcunit_tex_op_read.sum") / tex,
                     "atomics": (tot("lts__t_sectors_srcunit_tex_op_atom.sum") +
                                 tot("lts__t_sectors_srcunit_tex_op_red.sum")) / tex,
                     **{f"crossed, {c}": cfg[c]["rows"].get(row, {}).get("sim_crossed") for c in modes}, **ratio})
    data.sort(key=lambda d: d["crossed"])
    head = (["variant", "L2 sectors", "crossed", "reads", "atomics"] + [f"sim crossed, {c}" for c in modes] +
            [f"sim / A100, {c}" for c in cfg])
    rows = [[d["row"], f"{d['sectors']:,.0f}", num(d["crossed"]), num(d["reads"]), num(d["atomics"])] +
            [num(d[f"crossed, {c}"]) for c in modes] + [num(d[c]) for c in cfg] for d in data]
    reads = [d["crossed"] for d in data if d["reads"] >= .8]
    rest = [d["crossed"] for d in data if d["reads"] < .8]
    weighted = sum(d["crossed"] * d["sectors"] for d in data) / sum(d["sectors"] for d in data)
    res = {"n": len(data), "median": med(d["crossed"] for d in data), "weighted": weighted,
           "reads_n": len(reads), "reads_median": med(reads), "reads_min": min(reads, default=None),
           "reads_max": max(reads, default=None), "rest_n": len(rest), "rest_median": med(rest)}
    abl = [d for d in data if all(d[c] is not None for c in ablation)]
    for c in ablation:
        res[f"ablation_{c}"] = med(d[c] for d in abl)
    res["ablation_n"] = len(abl)
    for c in modes:  # the simulator's crossing share per variant against the A100's
        both = [d for d in data if d[f"crossed, {c}"] is not None]
        if not both:
            continue
        xs, ys = [d["crossed"] for d in both], [d[f"crossed, {c}"] for d in both]
        mx, my = statistics.mean(xs), statistics.mean(ys)
        sxy = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
        sxx, syy = sum((x - mx) ** 2 for x in xs), sum((y - my) ** 2 for y in ys)
        res[c] = {"n": len(both), "a100_median": med(xs), "sim_median": med(ys),
                  "r": sxy / math.sqrt(sxx * syy) if sxx and syy else None,
                  "mae": statistics.mean(abs(x - y) for x, y in zip(xs, ys)),
                  "reads_sim_median": med(d[f"crossed, {c}"] for d in both if d["reads"] >= .8),
                  "rest_sim_median": med(d[f"crossed, {c}"] for d in both if d["reads"] < .8),
                  "kernel_time_median": med(d[c] for d in data if d[c] is not None)}
    summary = table(["", "variants", "median crossed, A100"] + [f"simulator, {c}" for c in modes],
                    [["all", len(data), num(res["median"])] + [num(res.get(c, {}).get("sim_median")) for c in modes],
                     ["reads ≥ 80 % of sectors", len(reads), num(res["reads_median"])] +
                     [num(res.get(c, {}).get("reads_sim_median")) for c in modes],
                     ["more writes or atomics", len(rest), num(res["rest_median"])] +
                     [num(res.get(c, {}).get("rest_sim_median")) for c in modes],
                     ["sector-weighted, all", len(data), num(weighted)] + ["–"] * len(modes)])
    for c in modes:
        if c in res:
            summary += (f"\n\n{c}: per variant ({res[c]['n']}) r {num(res[c]['r'])}, mean absolute difference "
                        f"{num(res[c]['mae'])} of the sectors; direct kernel time median sim / A100 "
                        f"{num(res[c]['kernel_time_median'], '.3f')}.")
    abl_t = table(["direct kernels, sim / A100 (median)", "variants"] + ablation,
                  [["ablation set", len(abl)] + [num(res[f"ablation_{c}"], ".3f") for c in ablation]])
    return f"{summary}\n\n{abl_t}\n\n{table(head, rows)}", res


def residual_rows(current):
    """This round's calibrated rows, the 2026-10-11 model -> this round's: atomics on few lines (atomic_probe, time
    an atomic at 1,024 warps without the launches' fixed time, reductions and returning adds), a fence before each
    atomic (its_probe scan) and the FP64 reductions' kernels (Nsight Compute cycles of the warm pass)."""
    import importlib.util
    import analyze_atomic as aa
    rows = []
    paths = [os.path.join(DATA, f) for f in ATOMIC_RUNS]
    if all(os.path.exists(f) for f in paths):
        hw, (sb, sa) = aa.a100(per_op=True), (aa.sim(f) for f in paths)
        for label, targets in (("Atomics on one word or line", ("same", "line")),
                               ("Atomics on 8–32 adjacent lines", ("lines8", "lines32"))):
            keys = [k for k in hw if k[0] in targets and k[1] in ("red", "add") and k[3] == 1024 and k in sb and k in sa]
            if keys:
                rows.append({"section": "calibrated", "label": f"{label} (atomic_probe, {len(keys)} cells)",
                             "before": med([hw[k] / sb[k] for k in keys]), "after": med([hw[k] / sa[k] for k in keys]),
                             "unit": "ratio"})
    its_files = [os.path.join(DATA, f) for f in ITS_RUNS]
    if all(os.path.exists(f) for f in its_files) and os.path.exists(ITS_ANALYZE):
        spec = importlib.util.spec_from_file_location("analyze_its", ITS_ANALYZE)
        its = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(its)
        key = "scan fence_atom k=4: cycles/lane seen"
        hw = its.summary(its.parse(sorted(glob.glob(os.path.join(DATA, "its", "its_a100*.txt"))))).get(key)
        b, a = (its.summary(its.parse([f])).get(key) for f in its_files)
        if hw and b and a:
            rows.append(cal_row("Fence before each atomic (its_probe scan)", b, a, hw))
    prev = load(os.path.join(DATA, PREV_ROUND, "points.json"))
    if prev and current:
        fp64 = ("reduce_partials", "column_chunk_sums", "covariance_chunks")
        pick = lambda pts: {(p["row"], p["kernel"]): p["pairs"]["cycles"] for p in pts["kernels"]
                            if any(f in p["kernel"] for f in fp64) and all(p["pairs"]["cycles"])}
        b, a = pick(prev), pick(current)
        common = sorted(set(b) & set(a))
        if common:
            rows.append({"section": "calibrated", "label": f"FP64 reduction kernels (median of {len(common)})",
                         "before": med([b[k][1] / b[k][0] for k in common]),
                         "after": med([a[k][1] / a[k][0] for k in common]), "unit": "ratio"})
    return rows


def sweep_cycles(path):
    """One SM's chase latency (cycles a load) in an archived l2_sweep run (analyze_numa_probe.py --archive)."""
    import analyze_numa_probe as anp
    if not os.path.exists(path):
        return None
    for line in open(path):
        m = anp.SWEEP_RE.match(line)
        if m and m.group(5) == anp.SWEEP_WARM:
            return float(m.group(4)) / 4.0
    return None


def cal_row(label, b, a, hw, unit="cycles"):
    return {"section": "calibrated", "label": label, "sim_before": b, "sim_after": a, "a100": hw, "unit": unit,
            "before": b / hw, "after": a / hw}


def components(points, current=None):
    """Simulator / A100 per component, for the README's right panel: the probes the A100 configs (2026-10-10/11)
    calibrated (before -> after, 108-SM config; after on the current model) and the workload-level gaps no config
    reaches (current)."""
    import sys
    sys.path.insert(0, HERE)
    import analyze_sensitivity as sens
    import sim_config_ubench as sc
    # before: the configs until 2026-10-09; after: the current model (PROBES: the A100 configs of 2026-10-11, the L2
    # halves' copies, block placement, the L1 path, 64-byte DRAM fills, with independent thread scheduling and the
    # 2026-10-12 model; side-B SM 2)
    before, after = os.path.join(DATA, "sim_config/before_full_40ch"), os.path.join(DATA, PROBES)

    def l2(out, sms):
        near, far = [], []
        for sm in sms:
            v = sc.l2map(out, f"l2map_sm{sm}")
            cut = min(v) + 60 if v else 0
            near += [x for x in v if x <= cut]
            far += [x for x in v if x > cut]
        return statistics.median(near), statistics.median(far) if far else statistics.median(near)

    def tlb(out, sb):
        l1, l1b = sc.chase(out, "tlb_l1_sm0"), sc.chase(out, f"tlb_l1_sm{sb}")
        walk = float(re.search(r"^gpu_vm_l1_miss_latency_avg = (\S+)", sc.stdout(out, "tlb_walk_sm0"), re.M).group(1))
        return {"gpc": sc.chase(out, "tlb_gpc_sm0") - l1, "shared_b": sc.chase(out, f"tlb_shared_sm{sb}") - l1b,
                "walk": walk}

    def cal(label, b, a, hw, unit="cycles"):
        return {"section": "calibrated", "label": label, "sim_before": b, "sim_after": a, "a100": hw, "unit": unit,
                "before": b / hw, "after": a / hw}

    def gap(label, sim, hw, unit, note=""):
        return {"section": "design", "label": label, "sim": sim, "a100": hw, "unit": unit, "value": sim / hw, "note": note}

    def device(row, sim, hw, note):
        """the same gap with BaM's own device code on the simulated SMs and independent thread scheduling"""
        if sim and hw:
            row.update({"device_sim": sim, "device_a100": hw, "device": sim / hw, "device_note": note})
        return row

    rows = []
    (bn, bf), (an, af) = l2(before, (0, 70)), l2(after, (0, 2))
    # the l2map chase is a .cg (STRONG.GPU) load: no copies on either; the A100's far mode (its near-latency
    # returns are strong-load copies the model does not make)
    rows += [cal("L2 hit, the SM's half", bn, an, sc.A100["l2_near"]),
             cal("L2 hit, the other half (.cg)", bf, af, sc.A100["l2_far"])]
    # one SM's weak-load chase over 32 MB against 4 MB (l2_sweep): the copies take room in the SM's half; the
    # ratio leaves out most of the simulator's weak-load L1 offset (+39 cycles at every size); after: the current
    # model's sweep (SWEEP)
    sweep = (load(os.path.join(DATA, "numa_probe/comparison.json")) or {}).get("sweep", {})
    big, small = sweep.get("32.0", {}), sweep.get("4.0", {})
    now = {mb: sweep_cycles(os.path.join(DATA, f"numa_probe/sim_sweep_{SWEEP}_{mb}mb.txt")) for mb in (4, 32)}
    keys = ("a100_weak", "sima100_20261009_weak")
    if all(k in big and k in small for k in keys) and all(now.values()):
        r = lambda k: big[k] / small[k]
        rows.append(cal("One SM's chase, 32 MB over 4 MB", r("sima100_20261009_weak"), now[32] / now[4],
                        r("a100_weak"), "ratio of cycles"))
    tb, ta = tlb(before, 70), tlb(after, 2)
    rows += [cal("GPC TLB hit, over L1", tb["gpc"], ta["gpc"], sc.A100["gpc"]),
             cal("Shared TLB hit, side-B SM", tb["shared_b"], ta["shared_b"], sc.A100["shared_b"]),
             cal("Page walk", tb["walk"], ta["walk"], sc.A100["walk"])]
    mb, ma = sc.mo_values(before), sc.mo_values(after)
    hw = sc.hw_mo(os.path.join(DATA, "config_ubench/cfg_mo"))
    after_access = statistics.median(hw[f"one fence_sc_gpu after {k}"] for k in
                                     ("atom", "ld_ca_hit", "ld_ca_miss", "ld_cg", "ld_cg_inflight", "red", "st"))
    rows += [cal(".gpu fence after an access", mb["one fence_sc_gpu after ld_cg"], ma["one fence_sc_gpu after ld_cg"],
                 after_access),
             cal(".gpu fence after an atomic", mb["one fence_sc_gpu after atom"], ma["one fence_sc_gpu after atom"],
                 hw["one fence_sc_gpu after atom"]),
             cal(".gpu fence after stores", mb["one fence_sc_gpu after st"], ma["one fence_sc_gpu after st"],
                 hw["one fence_sc_gpu after st"]),
             cal(".gpu fence, other warp loading", mb["fence .gpu, neighbour loads 1"], ma["fence .gpu, neighbour loads 1"],
                 hw["fence .gpu, neighbour loads 1"]),
             cal(".sys fence", mb["fence_sc_sys"], ma["fence_sc_sys"], hw["fence_sc_sys"]),
             cal("Acquire over relaxed load", mb["ld_acquire_gpu"] - mb["ld_relaxed_gpu"],
                 ma["ld_acquire_gpu"] - ma["ld_relaxed_gpu"], hw["ld_acquire_gpu"] - hw["ld_relaxed_gpu"])]
    _, l2h = l2_halves()
    if l2h.get(LATEST):
        # before: the 2026-10-10 average model (the far latency on every access to the other half's slices)
        c2 = l2h[LATEST]  # the variants both have, median over them
        rows.append({"section": "calibrated", "label": "Share of L2 sectors crossing the halves (frameworks)",
                     "before": .5 / c2["a100_median"], "after": c2["sim_median"] / c2["a100_median"],
                     "unit": "ratio"})
    cfg = current
    if cfg:
        g = "frameworks, direct, kernels only (nsys, both passes)"
        b = {p["row"]: p for p in points["time"] if p["group"] == g}
        a = {p["row"]: p for p in cfg["time"] if p["group"] == g}
        common = sorted(set(a) & set(b))
        if common:
            rb = med([b[r]["sim_us"] / b[r]["emu_us"] for r in common])
            ra = med([a[r]["sim_us"] / a[r]["emu_us"] for r in common])
            rows.append({"section": "calibrated", "label": f"Frameworks without storage, kernel time (median of {len(common)})",
                         "before": rb, "after": ra, "unit": "ratio"})
        # the kernel launch (calibration_gaps_20261011.md): kernel functions under 3 us a launch on the A100
        nb = {(p["row"], p["kernel"]): p for p in points["nsys"]["direct"]}
        na = {(p["row"], p["kernel"]): p for p in cfg["nsys"]["direct"]}
        short = [k for k, p in na.items() if k in nb and p.get("emu_launches") and p["emu_us"] / p["emu_launches"] < 3]
        if short:
            rows.append({"section": "calibrated",
                         "label": f"Framework kernels under 3 µs on the A100 (median of {len(short)})",
                         "before": med(nb[k]["sim_us"] / nb[k]["emu_us"] for k in short),
                         "after": med(na[k]["sim_us"] / na[k]["emu_us"] for k in short), "unit": "ratio"})
    rows += residual_rows(current)
    # workload-level gaps of the design (108-SM config): the current runs where they exist. A counters-off
    # snapshot (2026-10-11) takes the A100's one command and hit probe measured again that day, and the simulator's
    # one-thread block row on the current build (ONE_COMMAND); BaM's own code and ITS (DEVICE, the snapshot's
    # device groups) where they ran
    ipdom = load(os.path.join(DATA, BEFORE_ITS, "points.json")) or points
    points = current or points
    dev = load(os.path.join(DATA, DEVICE)) or {}
    off = counters_off(points)
    if off:
        one = load(os.path.join(DATA, ONE_COMMAND))
        one_a100 = sens.us_per_cmd(sens.labelled(os.path.join(DATA, "v1011_single_default/one.jsonl")).get(
            "one_raw_lat0_lane1_untraced"))
        one_sim = one["sim"]["blk_ideal512_t1_r16_n1_pcie18"]["us_per_read"]
    else:
        lanes = sens.labelled(os.path.join(DATA, "sens_lanes/sens.jsonl"))
        one_a100 = sens.us_per_cmd(lanes.get("ln_raw_lat0_warp1q_n1_untraced"))
        one_sim = load(os.path.join(DATA, "sim_sensitivity.json"))["lowload"]["t1"]["blk_ideal512_t1_r16_n1_pcie18"]["us_per_read"]
    q1 = (dev.get("queue_bench_us") or {}).get("lane1") or {}
    rows.append(device(gap("One NVMe command alone", one_sim, one_a100, "us", "queue protocol as backend steps"),
                       (q1.get("its") or {}).get("total"), (q1.get("a100") or {}).get("total"),
                       "BaM's queue code (queue_bench, one lane)"))
    _, hp = hit_probe(points)
    hit_sim = next(p["sim_us"] * 1410 for p in points["time"] if p["group"] == "hit probe, bam" and p["row"] == "chase_p1_w1")
    hd = dev.get("hit_cycles_per_step") or {}
    rows.append(device(gap("One cached hit, one warp (BaM without counters)", hit_sim, hp["nostat"]["chase_p1_w1"],
                           "cycles", "page-cache steps as a backend lookup"), hd.get("its"), hd.get("a100"),
                       "BaM's cache code"))
    ceil = next(p for p in points["time"] if p["row"] == "blk_ideal512_t16k_n16_pcieoff")
    rows.append(gap("Raw queues, 16 ideal SSDs (16 k reads)", ceil["sim_us"], ceil["emu_us"], "us", "no GPU-side ceiling"))
    _, bam = bam_path(points)
    gmed = lambda g: med([p["sim_us"] / p["emu_us"] for p in points["time"] if p["group"] == g])
    if off:  # both sides without the counters: kernel time, the backend model and BaM's own code
        row = {"section": "design", "label": "Frameworks, BaM path, kernel time", "unit": "ratio", "note": "median",
               "value": gmed("frameworks, bam, kernels only (nsys, both passes)")}
        own = gmed("frameworks, bam, BaM's own code, kernels only (nsys, both passes)")
        if own:
            row.update({"device": own, "device_note": "BaM's own code, median"})
        rows.append(row)
    else:
        rows.append({"section": "design", "label": "Frameworks, BaM path, warm pass", "value": bam["sim_over_a100"],
                     "unit": "ratio", "note": "median"})
        rows.append({"section": "design", "label": "Frameworks, BaM path, vs the A100 without counters",
                     "value": bam["sim_over_nostat"], "unit": "ratio", "note": "median"})
    pw = med([p["sim_us"] / p["emu_us"] for p in points["time"] if p["group"] == "frameworks, direct, warm pass"])
    row = {"section": "design", "label": "Frameworks without storage, pass time (host gaps)", "value": pw,
           "unit": "ratio", "note": "median"}
    replayed = gmed("frameworks, direct, warm pass (host replay)")  # a100/host_replay.py
    if replayed:
        row.update({"device": replayed, "device_note": "the A100's host calls replayed, median"})
    rows.append(row)
    jac = next(p for p in ipdom["kernels"] if p["row"].endswith("/jaccard"))
    row = gap("Divergent merge loop (Jaccard kernel)", jac["pairs"]["cycles"][1], jac["pairs"]["cycles"][0], "cycles",
              "IPDOM reconvergence")
    if ipdom is not points:
        its = next(p for p in points["kernels"] if p["row"].endswith("/jaccard"))
        device(row, its["pairs"]["cycles"][1], its["pairs"]["cycles"][0], "independent thread scheduling, loop joins")
    rows.append(row)
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--md", default=None)
    ap.add_argument("--json", default=None, help="write the per-component ratios (README right panel) here")
    ap.add_argument("--archive-l2-fabric", action="store_true",
                    help="copy campaign step 25 and the simulator's direct runs into DATA/l2_fabric, then stop")
    a = ap.parse_args()
    if a.archive_l2_fabric:
        return archive_l2_fabric()
    points = load(os.path.join(DATA, "validation/points.json"))
    current = load(os.path.join(DATA, CURRENT, "points.json"))
    now = current or points  # the design gaps on the current simulator where it ran
    parts = []
    for title, fn in (("BaM path: the statistics counters and the rest", lambda: bam_path(now)),
                      ("The hit path, one access at a time", lambda: hit_probe(now)),
                      ("Raw queues: GPU-side ceiling", lambda: block_scaling(now)),
                      ("Host time the simulator does not see", lambda: host_time(now)),
                      ("SIMT reconvergence", lambda: divergence(now)),
                      ("PTX against SASS", lambda: instructions(now)),
                      ("Cold passes", lambda: cold_pass(now)),
                      ("The A100 configs (2026-10-10), same variants", configs),
                      ("L2 halves: traffic that crossed on the A100, and the far-latency ablation", l2_halves)):
        body, _ = fn()
        parts.append(f"### {title}\n\n{body}")
    rows = components(points, current)
    parts.append("### Simulator / A100 by component (README)\n\n" + table(
        ["component", "section", "before", "after / now", "BaM's own code, ITS"],
        [[r["label"], r["section"], num(r.get("before")), num(r.get("after", r.get("value"))), num(r.get("device"))]
         for r in rows]))
    text = "\n\n".join(parts)
    print(text)
    if a.json:
        with open(a.json, "w") as f:
            json.dump({"source": "gpu_emulator/a100/analyze_design_gaps.py", "clock_mhz": 1410,
                       "rows": rows}, f, indent=1)
    if a.md:
        with open(a.md, "w") as f:
            f.write("# Simulator design gaps: evidence tables (generated by a100/analyze_design_gaps.py)\n\n" + text + "\n")


if __name__ == "__main__":
    main()
