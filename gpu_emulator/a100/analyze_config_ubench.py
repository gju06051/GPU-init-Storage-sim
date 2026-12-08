#!/usr/bin/env python3
"""Render the A100 configuration-probe archive and simulator comparison tables.

The measurement archive contains TLB, memory-order, SHFL, L2 and tuner probes.
Historical simulator probe values are labeled separately from the live config;
final calibration ratios are in docs/readme_calibration.md.

python3 a100/analyze_config_ubench.py --data docs/data/a100_20261009/config_ubench \
    --md docs/data/a100_20261009/config_ubench/config_ubench_tables.md
"""
import argparse
import collections
import glob
import json
import os
import re
import statistics

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.normpath(os.path.join(HERE, "../.."))
GIDS = os.path.join(REPO, "AccelSim2-GIDS/gids")
CANON = os.path.join(GIDS, "configs/accelsim/canonical/a100_hbm2e_full_40ch.gpgpusim.config")
VM = os.path.join(GIDS, "configs/vm/ampere_a100.vm.config")


def load(p):
    return json.load(open(p)) if os.path.exists(p) else None


def num(x, spec=".1f"):
    return format(x, spec) if isinstance(x, (int, float)) else ("–" if x is None else str(x))


def table(head, rows):
    return "\n".join(["| " + " | ".join(head) + " |", "| --- |" + " --- |" * (len(head) - 1)] +
                     ["| " + " | ".join(str(c) for c in r) + " |" for r in rows])


def config_lines(path):
    out = {}
    for line in open(path):
        line = line.split("#", 1)[0].strip()
        if line.startswith("-"):
            k, _, v = line.partition(" ")
            out[k] = v.strip()
    return out


# --------------------------------------------------------------------------------------- translation


def tlb_summary(d):
    if not d:
        return {}
    s = {"L1 TLB reach (pages)": d["l1_reach"]["entries"], "L1 miss, GPC hit (+cycles)": d["l1_reach"]["miss_penalty"]}
    share = d.get("l1_share") or []
    s["L1 TLB partners of SM 0"] = ", ".join(str(p["sm"]) for p in share[0]["partners"]) if share else None
    sub = (d.get("subfill") or {}).get("fwd") or {}
    if sub:
        s["walk (+cycles over the second touch)"] = sub["pages"][0]["extra"]
        s["pages installed by one walk"] = 1 + sum(1 for p in sub["pages"][1:] if p["extra"] < d.get("levels", [5, 40])[1])
        s["their level at first touch"] = ", ".join(sub["others_level"])
    sw = d.get("sweep") or []
    if sw:
        ex = sorted(x["extra"] for x in sw)
        s["kernel 2 on other SMs: extra cycles (min/median/max)"] = f"{ex[0]:+.0f} / {statistics.median(ex):+.0f} / {ex[-1]:+.0f}"
        groups = {}
        for x in sw:
            groups.setdefault(round(x["extra"] / 10) * 10, []).append(x["sm_2"])
        s["SMs per extra-cycle cluster (+cycles: count)"] = ", ".join(f"{k:+d}: {len(v)}" for k, v in sorted(groups.items()))
    fl = d.get("flush") or []
    if fl:
        s["launch flush (gaps that walked)"] = ", ".join(f"{x['gap']} {x['walked']}/{x['reps']}" for x in fl if x.get("walked"))\
            or f"none of {len(fl)} gaps"
    l3 = d.get("l3fill") or []
    if l3:
        s["range fill seen from kernel 2 (SM: +cycles)"] = ", ".join(f"{x['sm_2']}: {x['extra']:+.0f}" for x in l3)
    r2 = d.get("reach2m") or []
    if r2:
        knees, prev = [], None
        for x in r2:
            if prev is not None and x["extra"] - prev["extra"] > 15:
                knees.append(f"{prev['ranges']}→{x['ranges']} ({prev['extra']:+.0f}→{x['extra']:+.0f})")
            prev = x
        s["2 MiB pages: capacity steps in ranges (extra cycles)"] = "; ".join(knees) or "none"
        s["2 MiB pages: extra at 8,192 ranges"] = r2[-1]["extra"]
    return s


# The simulator's A100 profile replaying the same experiments (docs/address_translation/validation.md §6.4, §6.5,
# §7.5 and §10.2: per-level latencies over an L1 TLB hit; the 2 MiB walk from the 2 MiB chase, 567.5 - 227.5)
SIM_TLB = {"L1 TLB reach (pages)": "16", "L1 miss, GPC hit (+cycles)": "+7.5",
           "L1 TLB partners of SM 0": "1 (TPC-shared, -vm_sms_per_tpc 2)",
           "walk (+cycles over the second touch)": "+340 (2 MiB), +628 (64 KiB)",
           "pages installed by one walk": "16 (-vm_walk_fill_range 1)", "their level at first touch": "GPC",
           "launch flush (gaps that walked)": "none (-vm_flush_at_kernel_launch 0)",
           "kernel 2 on other SMs: extra cycles (min/median/max)": "GPC +7.5, shared +109.5 (one latency)",
           "SMs per extra-cycle cluster (+cycles: count)": "GPC domain: 16 SMs (-vm_gpc_tpcs 8,8,8,8,8,7,7)",
           "2 MiB pages: capacity steps in ranges (extra cycles)": "16 (L1), 2,048 (GPC), 4,096 (shared)"}


def sweep_file(path):
    """flush --sm A --sm2 B lines of a cfg_tlb_extra sweep: B -> extra cycles over the L1 hit."""
    out = {}
    if not os.path.exists(path):
        return out
    rows = {}
    for line in open(path):
        m = re.match(r"UBENCH (.*)", line)
        if not m:
            continue
        kv = dict(re.findall(r'(\w+)=("[^"]*"|\S+)', m.group(1)))
        if kv.get("test") == "flush" and "access" in kv:
            rows.setdefault(int(kv["sm_2"]), {})[kv["access"]] = float(kv["median"])
    for b, g in rows.items():
        if "again_p0" in g and "hitref_p0" in g:
            out[b] = g["again_p0"] - g["hitref_p0"]
    return out


def reach_file(path):
    rows = {}
    if os.path.exists(path):
        for line in open(path):
            m = re.match(r"UBENCH test=reach2m layout=(\w+) ranges=(\d+) stride_pages=(\d+) sm=\d+ cycles_per_access=([\d.]+)", line)
            if m:
                rows.setdefault(int(m.group(2)), {})[m.group(1)] = float(m.group(4))
    return [(n, r["spread"] - r["one"]) for n, r in sorted(rows.items()) if "spread" in r and "one" in r]


def section_tlb(data):
    a = load(os.path.join(data, "cfg_tlb/tlb.json"))
    vm = config_lines(VM) if os.path.exists(VM) else {}
    sa = tlb_summary(a)
    if a and not (a.get("l1_share") or [{}])[0].get("partners"):
        sa["L1 TLB partners of SM 0"] = "none: one L1 TLB per SM"
    keys = list(sa)
    rows = [[k, SIM_TLB.get(k, "–"), sa.get(k, "–")] for k in keys]
    extra = os.path.join(data, "cfg_tlb_extra")
    for name, label in (("reach2m_s17.txt", "2 MiB pages, stride 17 pages: extra by ranges"),
                        ("reach2m_s33.txt", "2 MiB pages, stride 33 pages: extra by ranges")):
        pts = reach_file(os.path.join(extra, name))
        if pts:
            rows.append([label, "", ", ".join(f"{n}: {e:+.0f}" for n, e in pts if n in (16, 17, 1024, 2048, 2304, 3072, 4096, 4608, 6144, 8192))])
    for sm in (0, 14, 2):
        sw = ({x["sm_2"]: x["extra"] for x in (a or {}).get("sweep") or []} if sm == 0
              else sweep_file(os.path.join(extra, f"sweep_sm{sm}.txt")))
        if sw:
            gpc = sorted(b_ for b_, e in sw.items() if 3 <= e < 40)
            rows.append([f"SMs at GPC-TLB level from SM {sm}", "", f"{len(gpc) + 1} SMs: {[sm] + gpc}"])
            l3 = sorted(e for e in sw.values() if e >= 40)
            if l3:
                q = statistics.quantiles(l3, n=4)
                rows.append([f"shared-TLB hits from SM {sm}: +cycles (min/quartiles/max)", "",
                             f"{l3[0]:+.0f} / {q[0]:+.0f} / {q[1]:+.0f} / {q[2]:+.0f} / {l3[-1]:+.0f}"])
    prof = {k: v for k, v in vm.items() if any(t in k for t in ("tlb", "page", "walk", "flush", "pwc", "gpc", "tpc"))}
    return ("### Address translation (gpu_tlb)\n\n" + table(["measurement", "historical simulator probe", "A100"], rows) +
            "\n\nThe simulator's A100 profile (`ampere_a100.vm.config`): " +
            "; ".join(f"`{k} {v}`" for k, v in prof.items()))


# --------------------------------------------------------------------------------------- memory order


def mo_tests(files, sms=None):
    """(test, warps) -> median cycles; with sms, warps above one SM's worth become warps per SM."""
    out = {}
    for f in files:
        for line in open(f):
            m = re.match(r"MO_UBENCH (\S+) warps=(\d+) iters=\d+ cyc=([\d.]+)", line)
            if m:
                w = int(m.group(2))
                if sms and m.group(1).startswith("tp_"):
                    w = f"{w // sms}/SM"
                out.setdefault((m.group(1), w), []).append(float(m.group(3)))
    return {k: statistics.median(v) for k, v in out.items()}


def fence_tests(files):
    out = {}
    for f in files:
        for line in open(f):
            m = re.match(r"MO_FENCE (\S+) (\S+) gap=(\d+) fence_cyc=([\d.]+)", line)
            if m:
                out.setdefault((m.group(1), m.group(2)), []).append(float(m.group(4)))
    return {k: statistics.median(v) for k, v in out.items()}


def extra_tests(f):
    out = {}
    if os.path.exists(f):
        for line in open(f):
            m = re.match(r"MO_EXTRA neighbor_loads=(\d) fence_cyc=([\d.]+)", line)
            if m:
                out[int(m.group(1))] = float(m.group(2))
    return out


def red_tp(files):
    out = {}
    for f in files:
        for line in open(f):
            m = re.match(r"RED_TP (\S+) warps_per_sm=(\d+) warps=\d+ issue_cyc=([\d.]+) drained_cyc=([\d.]+)", line)
            if m:
                out.setdefault((m.group(1), int(m.group(2))), []).append((float(m.group(3)), float(m.group(4))))
    return {k: (statistics.median(x[0] for x in v), statistics.median(x[1] for x in v)) for k, v in out.items()}


# The simulator on the same probes (docs/memory_order_timing_20261003.md step 2 and docs/red_nonblocking_20261003.md
# "On": the canonical A100 config with 22 SMs, %clock64 / 4; gids/results/memory_order_timing_20261003/
# analysis_20261003.json)
SIM_RED = {("one", 1): "– / 26", ("one", 32): "– / 527", ("warp", 1): "– / 11", ("warp", 32): "– / 47"}  # drained only
SIM_MO = {"ld_ca": 58.1, "ld_cg": 231.1, "ld_relaxed_gpu": 231.1, "ld_acquire_gpu": 241.1, "fence_sc_cta": 13.6,
          "fence_sc_gpu": 204.6, "fence_sc_sys": 2216.6, "red_relaxed_gpu": 8.9}


def section_mo(data):
    a_dir = os.path.join(data, "cfg_mo")
    A = mo_tests(sorted(glob.glob(os.path.join(a_dir, "gpu_rep*.txt"))))
    FA = fence_tests(sorted(glob.glob(os.path.join(a_dir, "gpu_fence_rep*.txt"))))
    EA = extra_tests(os.path.join(a_dir, "gpu_extra.txt"))
    RA = red_tp(glob.glob(os.path.join(a_dir, "red_tp_gpu_rep*.txt")))
    cfg = config_lines(CANON)
    rows = []
    for test, warps, label, key in (("ld_ca", 1, "L1 hit load (ld.ca), cycles", None),
                                    ("ld_cg", 1, "L2 hit load (ld.cg), cycles", None),
                                    ("ld_relaxed_gpu", 1, "relaxed .gpu load (STRONG.GPU)", None),
                                    ("ld_acquire_gpu", 1, "acquire .gpu load", "-gpgpu_cctl_ivall_latency"),
                                    ("fence_sc_cta", 1, "fence.sc.cta", "-gpgpu_fence_latency_cta"),
                                    ("fence_sc_gpu", 1, "fence.sc.gpu (chain)", None),
                                    ("fence_sc_sys", 1, "fence.sc.sys", "-gpgpu_fence_latency_sys"),
                                    ("red_relaxed_gpu", 1, "red.relaxed.gpu chain (cycles per RED)", "-gpgpu_red_nonblocking")):
        rows.append([label, f"`{key} {cfg.get(key, '–')}`" if key else "", num(SIM_MO.get(test)),
                     num(A.get((test, warps)))])
    rows.append(["fence .gpu, no prior memory instruction (idle)", f"`-gpgpu_fence_latency_gpu_idle {cfg.get('-gpgpu_fence_latency_gpu_idle')}`",
                 "", num(EA.get(0))])
    rows.append(["fence .gpu after a neighbour's loads", f"`-gpgpu_fence_latency_gpu {cfg.get('-gpgpu_fence_latency_gpu')}`",
                 "", num(EA.get(1))])
    for (fence, prior), v in sorted(FA.items()):
        if prior in ("none", "ld_ca", "ld_cg", "st") and fence.endswith("gpu"):
            rows.append([f"{fence} after {prior}", "", "", num(v)])
    for (shape, w), (iss, drn) in sorted(RA.items()):
        if shape in ("one", "warp") and w in (1, 32):
            rows.append([f"RED issue, {shape}, {w} warps/SM (issue / drained cycles)", "", SIM_RED.get((shape, w), ""),
                         f"{iss:.0f} / {drn:.0f}"])
    TA = mo_tests(sorted(glob.glob(os.path.join(a_dir, "gpu_rep*.txt"))), sms=108)
    tp = [[t, w, num(v)] for (t, w), v in sorted(TA.items(), key=lambda kv: str(kv[0]))
          if t.startswith("tp_")]
    out = "### Memory ordering (memory_order probes, SM cycles)\n\n" + \
        table(["measurement", "config", "historical simulator (22 SMs)", "A100"], rows)
    if tp:
        out += "\n\nIssue intervals (`tp_*`, 32 warps per SM; config `-gpgpu_fence_interval_cta/gpu " \
               f"{cfg.get('-gpgpu_fence_interval_cta')}/{cfg.get('-gpgpu_fence_interval_gpu')}`):\n\n" + \
               table(["test", "warps", "A100"], tp)
    return out


# ------------------------------------------------------------------------------------------------ SHFL


def section_shfl(data):
    f = os.path.join(data, "cfg_shfl/shfl.jsonl")
    rows = [json.loads(l) for l in open(f) if l.strip().startswith("{")] if os.path.exists(f) else []
    cfg = config_lines(CANON)
    if not rows:
        return "### SHFL\n\nno data"
    dep = statistics.median(r["shfl_dependent_cycles"] for r in rows)
    ind = statistics.median(r["shfl_independent_issue_cycles"] for r in rows)
    return ("### SHFL (shfl_probe)\n\n" + table(["measurement", "config", "A100"], [
        ["dependent __shfl_xor_sync, cycles", f"`-ptx_opcode_latency_int {cfg.get('-ptx_opcode_latency_int')}` (last)", num(dep)],
        ["independent issue interval, cycles", f"`-ptx_opcode_initiation_int {cfg.get('-ptx_opcode_initiation_int')}` (last)", num(ind)]]))


# -------------------------------------------------------------------------------------------------- L2

FAR = 300  # cycles: the gap between the A100's near (~180-250) and far (~330-400) L2 hits


def l2map_rows(path):
    """{sm: [cycles per line]} of an l2_map --dump run (its first pass)."""
    out = {}
    if os.path.exists(path):
        for line in open(path):
            m = re.match(r"L2MAP_LINES sm=(\d+)(?: pass=(\d+))? cycles=(.*)", line)
            if m and m.group(2) in (None, "0"):
                out[int(m.group(1))] = [float(x) for x in m.group(3).split(",")]
    return out


def l2_structure(rows):
    """Split the SMs into L2 sides by the lines they see far (Hamming distance to SM 0's far set); home each line
    on the side whose SMs see it faster. Returns the sides, the homes and the near / far-side samples."""
    sms = sorted(rows)
    n = len(rows[sms[0]])
    far = {s: [v > FAR for v in rows[s]] for s in sms}
    a = [s for s in sms if sum(x != y for x, y in zip(far[sms[0]], far[s])) < n / 2]
    b = [s for s in sms if s not in a]
    home = ["a" if not b or statistics.median(rows[s][i] for s in a) <= statistics.median(rows[s][i] for s in b) else "b"
            for i in range(n)]
    near, other = [], []
    for s in sms:
        side = "a" if s in a else "b"
        for i in range(n):
            (near if home[i] == side else other).append(rows[s][i])
    return a, b, home, near, other


def series_switches(path, rows, a):
    """L2MAP_SERIES of lines homed on the other side of their SM: how many stay far, stay near, or switch."""
    counts = collections.Counter()
    if not os.path.exists(path) or not rows:
        return counts
    _, b, home, _, _ = l2_structure(rows)
    for line in open(path):
        m = re.match(r"L2MAP_SERIES sm=(\d+) line=(\d+) cycles=(.*)", line)
        if not m:
            continue
        sm, i = int(m.group(1)), int(m.group(2))
        if home[i] == ("a" if sm in a else "b"):
            continue
        v = [int(x) > FAR for x in m.group(3).split(",")]
        counts["far" if all(v) else "near" if not any(v) else "switch"] += 1
    return counts


def ranges(xs):
    xs, out, i = sorted(xs), [], 0
    while i < len(xs):
        j = i
        while j + 1 < len(xs) and xs[j + 1] == xs[j] + 1:
            j += 1
        out.append(f"{xs[i]}" if i == j else f"{xs[i]}-{xs[j]}")
        i = j + 1
    return ",".join(out)


def tuner_log(data, name):
    """A tuner benchmark's output: its NAME.log, else its "running NAME" section of stats.txt / extra.txt (the
    archive keeps only those; *.log is not in git)."""
    f = os.path.join(data, "cfg_tuner", f"{name}.log")
    if os.path.exists(f):
        return open(f).read()
    for fn in ("stats.txt", "extra.txt"):
        p = os.path.join(data, "cfg_tuner", fn)
        if os.path.exists(p):
            m = re.search(rf"^running {re.escape(name)}\n(.*?)^/////", open(p).read(), re.S | re.M)
            if m:
                return m.group(1)
    return ""


def tuner_value(data, name, pattern):
    m = re.search(pattern, tuner_log(data, name))
    return float(m.group(1)) if m else None


def section_l2(data):
    A = l2map_rows(os.path.join(data, "cfg_l2map/l2map.txt"))
    if not A:
        return "### L2 hit latency by line and SM\n\nno data"
    cells = {}
    for key, rows in (("a", A),):
        if not rows:
            continue
        a, b, home, near, other = l2_structure(rows)
        allv = [v for r in rows.values() for v in r]
        sm_means = [statistics.mean(r) for r in rows.values()]
        c = {"mean": f"{statistics.mean(allv):.0f}", "sm": f"{min(sm_means):.0f}–{max(sm_means):.0f}",
             "sides": f"1 ({len(a)} SMs)" if not b else f"2 ({len(a)} + {len(b)} SMs)",
             "near": f"{statistics.median(near):.0f} (p10 {statistics.quantiles(near, n=10)[0]:.0f}, p90 {statistics.quantiles(near, n=10)[-1]:.0f})"}
        if b:
            farv = [v for v in other if v > FAR]
            c["homes"] = f"{home.count('a')} / {home.count('b')}"
            c["far"] = f"{statistics.median(farv):.0f} (p10 {statistics.quantiles(farv, n=10)[0]:.0f}, p90 {statistics.quantiles(farv, n=10)[-1]:.0f})"
            c["farfrac"] = f"{len(farv) / len(other):.0%} far; {1 - len(farv) / len(other):.0%} at {statistics.median([v for v in other if v <= FAR]):.0f}"
            sw = series_switches(os.path.join(data, "cfg_l2map_series/series.txt"), rows, a)
            if sw:
                c["series"] = f"{sw['far']} stay far, {sw['near']} stay near, {sw['switch']} switch (of {sum(sw.values())})"
            c["side_a"], c["side_b"] = ranges(a), ranges(b)
        cells[key] = c
    a_ = cells["a"]
    t = tuner_value(data, "l2_lat", r"L2 Hit Latency =\s+([\d.]+)")
    rows = [["L2 hit, mean over 1,024 lines and every SM", "one latency (`-gpgpu_l2_rop_latency 200`)", a_["mean"]],
            ["per-SM mean (min–max)", "", a_["sm"]],
            ["L2 sides (SMs that see the same lines near)", "1", a_["sides"]],
            ["lines homed on each side", "", a_.get("homes", "–")],
            ["hit on the line's side: median (p10, p90)", "", a_["near"]],
            ["hit from the other side: far latency, median (p10, p90)", "", a_.get("far", "–")],
            ["other-side samples: far vs at near latency", "", a_.get("farfrac", "–")],
            ["other-side lines, every load timed (64 loads)", "", a_.get("series", "–")],
            ["Accel-Sim tuner l2_lat (SM 0, 256 consecutive lines)", "", num(t)],
            ["mo_ubench ld_cg (one line, with address arithmetic)", f"{SIM_MO['ld_cg']} (22 SMs)", "316.9"]]
    out = "### L2 hit latency by line and SM (memory_order/l2_map.cu, pointer chase with ld.global.cg)\n\n" + \
        table(["measurement", "simulator", "A100"], rows)
    if "side_a" in a_:
        out += f"\n\nA100 L2 sides: SMs {a_['side_a']} and SMs {a_['side_b']}."
    return out


# ----------------------------------------------------------------------------------------------- tuner

# tuner benchmark -> (its measurement, the config line it sets, how)
TUNER_MEASURED = [
    ("l1_lat", r"L1 Latency\s+=\s+([\d.]+)", "L1 hit latency", "-gpgpu_l1_latency", "rounded"),
    ("shared_lat", r"Shared Memory Latency\s+=\s+([\d.]+)", "shared memory latency", "-gpgpu_smem_latency", "rounded"),
    ("l2_lat", r"L2 Hit Latency =\s+([\d.]+)", "L2 hit latency (SM 0, 256 lines)", "-gpgpu_l2_rop_latency", "L2 - L1"),
    ("mem_lat", r"Mem latency =\s+([\d.]+)", "DRAM latency", "-dram_latency", "DRAM - L2"),
    ("config_int", r"int32 latency = ([\d.]+)", "int32 latency", "-ptx_opcode_latency_int", "first fields"),
    ("config_fpu", r"FPU latency = ([\d.]+)", "fp32 latency", "-ptx_opcode_latency_fp", "first fields"),
    ("config_dpu", r"DPU latency = ([\d.]+)", "fp64 latency", "-ptx_opcode_latency_dp", "first fields"),
    ("config_sfu", r"SFU fast sqrt latency = ([\d.]+)", "SFU sqrt latency", "-ptx_opcode_latency_sfu", "rounded"),
    ("config_tensor", r"wmma latency = ([\d.]+)", "wmma latency", "-ptx_opcode_latency_tesnor", "rounded"),
    ("config_tensor", r"hmma latency = ([\d.]+)", "hmma latency (SASS)", "-trace_opcode_latency_initiation_tensor", "first field"),
    ("config_fpu", r"FLOP per SM = ([\d.]+)", "fp32 throughput (flop/clk/SM)", "-ptx_opcode_initiation_fp", "from 4 units"),
    ("config_int", r"int32 FLOP per SM = ([\d.]+)", "int32 throughput (op/clk/SM)", "-ptx_opcode_initiation_int", "from 4 units"),
    ("config_dpu", r"DPU FLOP per SM = ([\d.]+)", "fp64 throughput (flop/clk/SM)", "-ptx_opcode_initiation_dp", "from 4 units"),
    ("config_sfu", r"SFU fast sqrt bw = ([\d.]+)", "SFU throughput (op/clk/SM)", "-ptx_opcode_initiation_sfu", "from 4 units"),
    ("config_tensor", r"FMA tensor bandwidth = ([\d.]+)", "tensor throughput (FMA/clk/SM)", "-ptx_opcode_initiation_tensor", ""),
    ("atomic_add_lat", r"Atomic int32 latency = ([\d.]+)", "atomic add latency", "", ""),
    ("l2_bw_32f", r"L2 bandwidth = ([\d.]+)\(byte/clk\)", "L2 bandwidth, 32-bit loads (B/clk)", "", ""),
    ("l2_bw_128", r"L2 bandwidth = ([\d.]+)\(byte/clk\)", "L2 bandwidth, 128-bit loads (B/clk)", "", ""),
    ("mem_bw", r"Mem BW= ([\d.]+) \(GB/sec\)", "DRAM bandwidth (GB/s)", "", ""),
]


def section_tuner(data):
    stats = os.path.join(data, "cfg_tuner/stats.txt")
    if not os.path.exists(stats):
        return "### Accel-Sim tuner\n\nno data"
    cfg = config_lines(CANON)
    tuned = {}
    for line in open(stats):
        line = line.strip()
        if line.startswith("-"):
            k, _, v = line.partition(" ")
            tuned[k] = v.strip()
    rows = []
    for bench, pat, label, key, how in TUNER_MEASURED:
        v = tuner_value(data, bench, pat)
        rows.append([label, f"`{bench}`", num(v), f"`{key}` {tuned.get(key, '–')}" if key else "",
                     cfg.get(key, "(not set)") if key else "", how])
    out = "### Accel-Sim tuner (util/tuner, dev branch): measured values and the config lines they set\n\n" + \
        table(["measurement", "benchmark", "A100", "tuner's line", "simulator config", "derivation"], rows)
    differ = [[f"`{k}`", cfg.get(k, "(not set)"), v] for k, v in tuned.items()
              if cfg.get(k) != v and k not in {r[3] for r in TUNER_MEASURED}]
    same = sum(1 for k, v in tuned.items() if cfg.get(k) == v)
    out += f"\n\n{len(tuned)} lines in stats.txt; {same} equal the simulator config. The others:\n\n" + \
        table(["option", "simulator config", "A100 tuner"], differ)
    rc = os.path.join(data, "cfg_tuner/rc.txt")
    if os.path.exists(rc):
        bad = [l.split()[1] + f" ({l.split()[0]})" for l in open(rc) if not l.startswith("rc=0")]
        out += "\n\nBenchmarks that failed: " + (", ".join(bad) or "none")
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default=os.path.join(HERE, "../results/a100_20261009"),
                    help="the campaign's results, or the archive docs/data/a100_20261009/config_ubench")
    ap.add_argument("--md", help="also write the tables here")
    a = ap.parse_args()
    text = "\n\n".join([section_tlb(a.data), section_mo(a.data), section_l2(a.data), section_shfl(a.data),
                        section_tuner(a.data)])
    print(text)
    if a.md:
        with open(a.md, "w") as f:
            f.write("# Config microbenchmarks on the A100 (generated by a100/analyze_config_ubench.py)\n\n" + text + "\n")


if __name__ == "__main__":
    main()
