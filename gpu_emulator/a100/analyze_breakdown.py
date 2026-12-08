#!/usr/bin/env python3
"""Where each framework workload's time goes on the A100 emulator (BaM's own GPU code, an emulated SSD): the bam-mode
cold pass split into host work, compute, BaM's cache API and the NVMe path, from passes that differ in one thing
(campaign steps 26, 27 and 29: each configuration eight times, interleaved), with the warps' stall states and other
metrics.

Performance analyses leave BaM's statistics counters out (its range access, hit, miss and read-I/O fetch_adds exist
only to print metrics, and on the A100 the warp waits for each): the default set bd4 runs every configuration with
no_stats.patch (campaign step 29), and BaM's own counts come from bd3's runs of the same workloads with them on.
bd2 / bd3 (steps 26 / 27) keep the counters and measure their cost.

Per run (d: direct mode, b: bam mode with the Optane profile, i: bam with an ideal SSD, n: bam without BaM's statistics
counters, no_stats.patch, which in bd4 is b itself; c / w: cold / warm pass):

  host, compute   dw, split by the direct passes' share outside kernels (Nsight Systems, both passes)
  cache API       bw - dw (every access a cache hit): the counters bw - nw (bd2, bd3), the rest nw - dw (lookup,
                  page state)
  cold start      dc - dw (cold caches and TLBs, the GPU's clock ramping up from idle): no BaM
  NVMe path       (ic - iw) - (dc - dw): the misses, BaM's queue protocol and the emulated device's turnaround
  SSD device      (bc - bw) - (ic - iw): the Optane profile's latency and rate

Taking each run's own cold - warm difference cancels most of the cold pass's run-to-run variation. Components are
medians over the runs (negative ones count as 0); a stack is drawn to their sum.

    python3 a100/analyze_breakdown.py --archive        # copy steps 26, 27 and 29's runs into DATA
    python3 a100/analyze_breakdown.py [--json FILE] [--md FILE] [--svg-breakdown FILE] [--svg-stalls FILE]
"""
import argparse
import glob
import json
import os
import shutil
import statistics

HERE = os.path.dirname(os.path.abspath(__file__))
EMU = os.path.normpath(os.path.join(HERE, ".."))
REPO = os.path.normpath(os.path.join(EMU, ".."))
BENCH = os.path.join(REPO, "benchmarks")
DATA = os.path.join(EMU, "docs/data/a100_20261009")
A100 = os.path.join(EMU, "results/a100_20261009")
CAMPAIGN = "a100_20261009"
REPS = range(1, 9)
# bd2: the emulator until 2026-10-10 (step 26); bd3: the 2026-10-11 emulator, which posts what is due before fetching
# and copies two 4 KiB pages per memory round trip (campaign step 27)
SETS = {"bd2": "the emulator of 2026-10-10", "bd3": "the emulator of 2026-10-11",
        "bd4": "the emulator of 2026-10-11, BaM's statistics counters off in every run"}
SET = "bd4"
# Sets that run BaM without its statistics counters (no_stats.patch) in every configuration: performance analyses
# leave the metric counters out. BaM's own access, hit and miss counts then come from the named set's runs (the
# same workloads with the counters on: functional counts, not times).
COUNTERS_OFF = {"bd4": "bd3"}


def runs_of(set_name):
    if set_name in COUNTERS_OFF:  # the Optane runs are the counter-free ones: no counters component
        return {"optane": [f"{set_name}_optane_r{i}" for i in REPS], "ideal": [f"{set_name}_ideal_r{i}" for i in REPS],
                "no_stats": [f"{set_name}_optane_r{i}" for i in REPS]}
    return {"optane": [f"{set_name}_optane_r{i}" for i in REPS], "ideal": [f"{set_name}_ideal_r{i}" for i in REPS],
            "no_stats": [f"{set_name}_no_stats_r{i}" for i in REPS]}


def components_of(set_name):
    """The breakdown's components; without the statistics counters there is no counters component."""
    return [c for c in COMPONENTS if not (set_name in COUNTERS_OFF and c[0] == "api_counters")]


RUNS = runs_of(SET)
COMPONENTS = [("host", "host and launches", "#9AA5B1"), ("compute", "compute", "#2764B0"),
              ("api_rest", "cache API: lookup, page state", "#E8913A"),
              ("api_counters", "cache API: statistics counters", "#F4C27F"),
              ("cold", "cold start (no BaM)", "#E5E9EF"),
              ("nvme", "NVMe: misses, queue protocol", "#7B4FA3"), ("ssd", "NVMe: SSD device", "#C7B3DE")]
GROUPS = {"compute": ("compute",), "cache API": ("api_rest", "api_counters"), "NVMe": ("nvme", "ssd"),
          "host": ("host",)}
STALLS = ["long_scoreboard", "membar", "lg_throttle", "short_scoreboard", "wait", "sleeping", "barrier",
          "branch_resolving", "math_pipe_throttle", "mio_throttle", "no_instruction", "not_selected", "selected"]
STALL_COLORS = {"long_scoreboard": "#2764B0", "membar": "#C2410C", "lg_throttle": "#E8913A",
                "short_scoreboard": "#7AA6D6", "wait": "#9AA5B1", "sleeping": "#7B4FA3", "barrier": "#4C9F70",
                "branch_resolving": "#B6C2D1", "math_pipe_throttle": "#F4C27F", "mio_throttle": "#D9A0A0",
                "no_instruction": "#CBD5E1", "not_selected": "#E5E9EF", "selected": "#203047", "other": "#EEF2F6"}


def load(p):
    return json.load(open(p)) if os.path.exists(p) else None


def med(xs):
    xs = [x for x in xs if x is not None]
    return statistics.median(xs) if xs else None


# --------------------------------------------------------------------------------------------- archiving


def archive():
    """frameworks_ubench/<run>/<case>.json for every set's runs (benchmarks/results/<case>/ubench/*_<label>), and the
    stall profiles' metrics (breakdown/stalls_<mode>.json)."""
    n = 0
    for runs in [r for name in SETS for r in runs_of(name).values()]:
        for run in runs:
            out = os.path.join(DATA, "frameworks_ubench", run)
            os.makedirs(out, exist_ok=True)
            for p in sorted(glob.glob(os.path.join(BENCH, "results", "*", "ubench", f"*_{CAMPAIGN}_{run}", "result.json"))):
                r = load(p)
                if r and all(row.get("status") == "PASS" for row in r["rows"]):
                    shutil.copy(p, os.path.join(out, f"{r['case']}.json"))
                    n += 1
    os.makedirs(os.path.join(DATA, "breakdown"), exist_ok=True)
    for mode in ("bam", "direct", "bam_nostats"):  # bam_nostats: BaM without its statistics counters
        recs = []
        p = os.path.join(A100, f"bd_stalls_{mode}", "profile.jsonl")
        if not os.path.exists(p):
            continue
        for line in open(p):
            rec = json.loads(line)
            if rec.get("rc") == 0:
                m = (rec.get("rows") or [{}])[0].get("metrics", {}) if rec.get("rows") else rec.get("metrics", {})
                recs.append({"name": rec["name"],
                             "metrics": {k: v for k, v in m.items() if k.startswith(("smsp__", "gpu__", "gpc__"))}})
        step = "29" if mode == "bam_nostats" else "26"
        with open(os.path.join(DATA, "breakdown", f"stalls_{mode}.json"), "w") as f:
            json.dump({"source": f"a100/campaign.sh step {step} (bd_stalls_{mode}, ncu range, profiling/metrics/stalls.txt)",
                       "records": recs}, f, indent=0)
    print(f"archived {n} case files and the stall profiles into {DATA}")


# ------------------------------------------------------------------------------------------------- data


def pass_times(run):
    """(case/variant, mode) -> archived row of one run (frameworks_ubench/<run>/<case>.json)."""
    out = {}
    for p in glob.glob(os.path.join(DATA, "frameworks_ubench", run, "*.json")):
        r = load(p)
        for row in r["rows"]:
            if row.get("status") == "PASS" and row.get("pass_ms"):
                out[(f"{r['case']}/{row['variant']}", row["mode"])] = row
    return out


def counts(rows):
    """BaM's range counters of the cold pass (summed over ranges) and the emulated device's statistics, medians.
    The device window runs from the first fetch to the last completion; the device's busy time per command is
    max(ps_per_cmd, bytes * ps_per_byte) (the Optane profile: 5.1 MIOPS, 1.5 MIOPS of 4 KiB, 11 us)."""
    def pass0(row, key):
        rc = row.get("range_counts_per_pass") or []
        return sum(c.get(key, 0) for c in rc[0].values()) if rc else None
    emu = lambda row, key: (row.get("emu_raw") or row.get("emu") or {}).get(key)

    def util(row):
        n, b, w = emu(row, "completed"), emu(row, "bytes"), emu(row, "device_window_ms")
        if not n or not w:
            return None
        busy_ps = n * max(emu(row, "ps_per_cmd") or 0, (b / n) * (emu(row, "ps_per_byte") or 0))
        return busy_ps / (w * 1e9)

    return {"access": med(pass0(r, "access") for r in rows), "hit": med(pass0(r, "hit") for r in rows),
            "miss": med(pass0(r, "miss") for r in rows), "read_io": med(pass0(r, "read_io") for r in rows),
            "commands": med(emu(r, "completed") for r in rows), "bytes": med(emu(r, "bytes") for r in rows),
            "device_window_us": med((emu(r, "device_window_ms") or 0) * 1e3 for r in rows),
            "device_miops": med(emu(r, "device_miops") for r in rows),
            "device_utilization": med(util(r) for r in rows),
            "lat_us": med((emu(r, "lat_ns") or 0) / 1e3 for r in rows),
            "post_lag_us": med((emu(r, "post_lag_mean_ns") or 0) / 1e3 for r in rows),
            "max_inflight_per_queue": med(emu(r, "max_inflight_per_queue") for r in rows),
            "queues_used": med(emu(r, "queues_used") for r in rows)}


def stalls():
    """case/variant -> {mode: {reason: warp-cycles, ...}} from the range profiles; bam minus the emulator-only
    baseline scaled by the range's duration."""
    out = {}
    base = None
    for mode in ("bam", "direct"):
        name = "bam_nostats" if mode == "bam" and SET in COUNTERS_OFF else mode
        d = load(os.path.join(DATA, "breakdown", f"stalls_{name}.json"))
        if not d:
            continue
        for rec in d["records"]:
            m = rec["metrics"]
            if rec["name"].startswith("idle_baseline"):
                base = m
                continue
            name = rec["name"]
            if not name.endswith(f"_{mode}"):
                continue
            row = name[:-len(mode) - 1]
            out.setdefault(row, {})[mode] = m
    if base:
        dur0 = base.get("gpu__time_duration.sum") or 0
        for row, v in out.items():
            m = v.get("bam")
            if not m or not dur0:
                continue
            scale = (m.get("gpu__time_duration.sum") or 0) / dur0
            # the emulator's share of the run's active warp-cycles and of its instructions (its polling loop issues
            # far more instructions per warp-cycle than the workloads): above half, the difference is noise
            share = lambda k: scale * (base.get(k) or 0) / (m.get(k) or 1)
            v["bam_emulator_share"] = share("smsp__warps_active.sum")
            v["bam_emulator_inst_share"] = share("smsp__inst_executed.sum")
            v["bam"] = {k: (x - scale * (base.get(k) or 0)) if isinstance(x, (int, float)) and k.startswith("smsp__")
                        else x for k, x in m.items()}
    return out


def stall_shares(m):
    tot = sum(max(0.0, m.get(f"smsp__warps_issue_stalled_{r}.sum") or 0) for r in STALLS)
    allr = m.get("smsp__warps_active.sum") or tot
    if not allr:
        return None
    sh = {r: max(0.0, m.get(f"smsp__warps_issue_stalled_{r}.sum") or 0) / allr for r in STALLS}
    sh["other"] = max(0.0, 1 - sum(sh.values()))
    return sh


def breakdown():
    points = load(os.path.join(DATA, "validation/points.json"))
    grp = lambda g: {p["row"]: p["emu_us"] for p in points["time"] if p["group"] == g}
    dk = grp("frameworks, direct, kernels only (nsys, both passes)")
    dc0, dw0 = grp("frameworks, direct, cold pass"), grp("frameworks, direct, warm pass")
    runs = {fam: [pass_times(r) for r in names] for fam, names in RUNS.items()}
    st = stalls()
    rows, clipped = [], 0
    names = sorted({k[0] for rr in runs["optane"] for k in rr if k[1] == "bam"})
    for row in names:
        share = min(1.0, dk[row] / (dc0[row] + dw0[row])) if row in dk and row in dc0 else 1.0
        per, totals, used = {k: [] for k, _, _ in COMPONENTS}, [], []
        for i in range(len(REPS)):
            b, d = runs["optane"][i].get((row, "bam")), runs["optane"][i].get((row, "direct"))
            ib, nb = runs["ideal"][i].get((row, "bam")), runs["no_stats"][i].get((row, "bam"))
            if not (b and d and ib and nb):
                continue
            us = lambda x, j: x["pass_ms"][j] * 1e3
            bc, bw, dc, dw = us(b, 0), us(b, 1), us(d, 0), us(d, 1)
            ic, iw, nw = us(ib, 0), us(ib, 1), us(nb, 1)
            c = {"host": dw * (1 - share), "compute": dw * share, "api_counters": bw - nw, "api_rest": nw - dw,
                 "cold": dc - dw, "nvme": (ic - iw) - (dc - dw), "ssd": (bc - bw) - (ic - iw)}
            for k, v in c.items():
                per[k].append(v)
            totals.append(bc)
            used.append(b)
        if not totals:
            continue
        cm = {k: med(v) for k, v in per.items()}
        clipped += sum(v < 0 for v in cm.values())
        cm = {k: max(0.0, v) for k, v in cm.items()}
        drawn = sum(cm.values())
        groups = {g: sum(cm[k] for k in ks) for g, ks in GROUPS.items()}
        q = lambda xs, f: sorted(xs)[min(len(xs) - 1, int(f * len(xs)))]
        r = {"row": row, "runs": len(totals), "total_us": med(totals), "drawn_us": drawn, "components_us": cm,
             "groups_us": groups, "bottleneck": max(groups, key=groups.get), "kernel_share_direct": share,
             "nvme_iqr_us": [q(per["nvme"], .25), q(per["nvme"], .75)],
             "ssd_iqr_us": [q(per["ssd"], .25), q(per["ssd"], .75)],
             "cold_pass_range_us": [min(totals), max(totals)]}
        k = counts(used)
        if SET in COUNTERS_OFF:  # BaM's own counts from the same workloads with its counters on
            ref = [x for x in (pass_times(run).get((row, "bam")) for run in runs_of(COUNTERS_OFF[SET])["optane"]) if x]
            kc = counts(ref)
            for key in ("access", "hit", "miss", "read_io"):
                k[key] = kc[key]
        r.update(k)
        io_us = cm["nvme"] + cm["ssd"]
        if k["commands"] and io_us > 0:
            r["io_us_per_command"] = io_us / k["commands"]
        if k["commands"]:
            r["mb_s"] = (k["bytes"] or 0) / r["total_us"]  # bytes/us = MB/s over the cold pass
            r["kib_per_command"] = (k["bytes"] or 0) / k["commands"] / 1024
            r["device_window_share"] = min(1.0, (k["device_window_us"] or 0) / r["total_us"])
            # Little's law at the unloaded latency: the commands the workload keeps in flight while the device works
            r["io_in_flight"] = (k["device_miops"] or 0) * (k["lat_us"] or 0)
        if k["access"]:
            r["cold_hit_rate"] = (k["hit"] or 0) / k["access"]
            r["accesses_per_us"] = k["access"] / r["total_us"]
        dw_ = med(runs["optane"][i][(row, "direct")]["pass_ms"][1] for i in range(len(REPS))
                  if (row, "direct") in runs["optane"][i])
        dc_ = med(runs["optane"][i][(row, "direct")]["pass_ms"][0] for i in range(len(REPS))
                  if (row, "direct") in runs["optane"][i])
        bw_ = med(x["pass_ms"][1] for x in used)
        r["slowdown_cold"] = r["total_us"] / (dc_ * 1e3)  # bam cold / direct cold
        r["slowdown_warm"] = bw_ / dw_  # bam warm (every access a hit) / direct warm
        s_ = st.get(row.replace("/", "_"), {})
        r["bam_emulator_share"] = s_.get("bam_emulator_share")
        r["bam_emulator_inst_share"] = s_.get("bam_emulator_inst_share")
        bam = s_.get("bam") or {}
        # the bam profile minus the emulator's idle rate is kept where the emulator is less than half of the
        # active warp-cycles (stalls) or of the instructions (instruction count), and stays positive
        r["stalls_reliable"] = (bool(bam) and (r["bam_emulator_share"] or 1) < .5 and
                                (bam.get("smsp__warps_active.sum") or 0) > 0)
        inst_ok = bool(bam) and (r["bam_emulator_inst_share"] or 1) < .5 and (bam.get("smsp__inst_executed.sum") or 0) > 0
        if s_.get("direct"):
            r["stalls_direct"] = stall_shares(s_["direct"])
            r["inst_direct"] = s_["direct"].get("smsp__inst_executed.sum")
        if r["stalls_reliable"]:
            r["stalls_bam"] = stall_shares(bam)
        if inst_ok:
            r["inst_bam"] = bam.get("smsp__inst_executed.sum")
            if r.get("inst_direct"):
                r["inst_ratio"] = r["inst_bam"] / r["inst_direct"]
        rows.append(r)
    return rows, clipped


# ------------------------------------------------------------------------------------------------ output


def lagging(r):
    """The emulator posts completions late (the provenance checks' rule: mean lag over 5 us and a quarter of the
    latency): its warp moves each fetched command's payload before posting, so a burst on one queue waits."""
    lag, lat = r.get("post_lag_us") or 0, r.get("lat_us") or 0
    return lag > 5 and lag > .25 * lat


def summary(rows):
    n = len(rows)
    by = {g: sum(r["bottleneck"] == g for r in rows) for g in GROUPS}
    share = lambda g: med(r["groups_us"][g] / r["drawn_us"] for r in rows)
    nvme = [r for r in rows if r["bottleneck"] == "NVMe"]
    api = [r for r in rows if r["bottleneck"] == "cache API"]
    return {"variants": n, "bottleneck_counts": by, "median_share": {g: share(g) for g in GROUPS},
            "median_cold_pass_spread": med((r["cold_pass_range_us"][1] - r["cold_pass_range_us"][0]) / r["total_us"]
                                           for r in rows),
            "median_cold_hit_rate": med(r.get("cold_hit_rate") for r in rows),
            "median_slowdown_cold": med(r["slowdown_cold"] for r in rows),
            "median_slowdown_warm": med(r["slowdown_warm"] for r in rows),
            "nvme_bound": {"median_io_in_flight": med(r.get("io_in_flight") for r in nvme),
                           "median_device_utilization": med(r.get("device_utilization") for r in nvme),
                           "above_half_utilization": sum((r.get("device_utilization") or 0) > .5 for r in nvme),
                           "emulator_lagging": sum(lagging(r) for r in nvme)},
            "api_bound": {"counters_larger": None if SET in COUNTERS_OFF else
                          sum(r["components_us"]["api_counters"] > r["components_us"]["api_rest"] for r in api)},
            "lagging": [r["row"] for r in rows if lagging(r)],
            "stalls_reliable": sum(bool(r.get("stalls_bam")) for r in rows),
            "inst_ratio_variants": sum(bool(r.get("inst_ratio")) for r in rows),
            "median_inst_ratio": med(r.get("inst_ratio") for r in rows)}


def top_stall(m):
    k = max((x for x in m if x not in ("selected", "other", "not_selected")), key=m.get)
    return f"{k.replace('_', ' ')} {100 * m[k]:.0f}%"


TABLE_NAMES = {"host": "host", "compute": "compute", "api_rest": "API lookup", "api_counters": "API counters",
               "cold": "cold start", "nvme": "NVMe", "ssd": "SSD"}


def markdown(rows, clipped):
    s = summary(rows)
    f = lambda v, fmt: "–" if v is None else format(v, fmt)
    out = [f"{s['variants']} variants, {med(r['runs'] for r in rows):.0f} runs each; bottleneck (largest group): " +
           ", ".join(f"{g} {s['bottleneck_counts'][g]}" for g in GROUPS) +
           f"; {clipped} negative medians drawn as 0.\n",
           "## Time\n",
           "Shares of the components' sum; the bam cold pass is the median over the runs.\n",
           "| variant | bam cold (us) | " + " | ".join(TABLE_NAMES[k] for k, _, _ in components_of(SET)) +
           " | bottleneck |",
           "| --- | ---: | " + "---: | " * len(components_of(SET)) + "--- |"]
    for r in rows:
        c, t = r["components_us"], r["drawn_us"] or 1
        pct = lambda k: f"{100 * c[k] / t:.0f}%"
        out.append(f"| {r['row']} | {r['total_us']:,.0f} | " + " | ".join(pct(k) for k, _, _ in components_of(SET)) +
                   f" | {r['bottleneck']} |")
    out += ["\n## Metrics\n",
            "Hit rate: BaM's cold pass. IO in flight: achieved MIOPS x 11 us (the Optane profile saturates at 16.5). "
            "Utilization: the device's busy time over its window (first fetch to last completion). Lag: the "
            "emulator's mean completion lateness (* over 5 us and a quarter of the latency). ns/access: wall time "
            "of the cache API over BaM's accesses. Slowdown: bam / direct, cold and warm pass. Instructions and "
            "stalls: the ncu range minus the emulator's idle rate, where it is reliable.\n",
            "| variant | hit rate | IO cmds | IO in flight | utilization | lag (us) | lookup ns/access | "
            "counters ns/access | slowdown cold | slowdown warm | inst. bam/direct | top stall, direct | "
            "top stall, bam |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |"]
    off = SET in COUNTERS_OFF
    for r in rows:
        a = r.get("access") or 0
        c = r["components_us"]
        out.append(f"| {r['row']} | {f(r.get('cold_hit_rate'), '.3f')} | {f(r.get('commands'), ',.0f')} | "
                   f"{f(r.get('io_in_flight'), '.1f')} | {f(r.get('device_utilization'), '.2f')} | "
                   f"{f(r.get('post_lag_us'), '.1f')}{'*' if lagging(r) else ''} | "
                   f"{f(1e3 * c['api_rest'] / a if a else None, '.1f')} | "
                   f"{'off' if off else f(1e3 * c['api_counters'] / a if a else None, '.1f')} | {r['slowdown_cold']:.2f} | "
                   f"{r['slowdown_warm']:.2f} | {f(r.get('inst_ratio'), '.2f')} | "
                   f"{top_stall(r['stalls_direct']) if r.get('stalls_direct') else '–'} | "
                   f"{top_stall(r['stalls_bam']) if r.get('stalls_bam') else '–'} |")
    return "\n".join(out)


def style(salt):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "svg.fonttype": "none",
                         "svg.hashsalt": salt, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.edgecolor": "#CBD5E1", "text.color": "#203047", "xtick.color": "#52657B",
                         "ytick.color": "#52657B", "figure.facecolor": "white", "axes.facecolor": "white"})
    return plt


def save(fig, path):
    """SVG (deterministic: no date, fixed hash salt) or, for a preview, any format matplotlib infers from the name."""
    if path.endswith(".svg"):
        fig.savefig(path, format="svg", metadata={"Date": None, "Creator": "gpu_emulator/a100/analyze_breakdown.py"})
        with open(path) as f:
            content = "\n".join(line.rstrip() for line in f.read().splitlines()) + "\n"
        with open(path, "w") as f:
            f.write(content)
    else:
        fig.savefig(path, dpi=110)


def workload_label(row):
    """Case ID plus variant keeps all bars identifiable without repeating framework names."""
    return row.split("_", 1)[0] + " · " + row.rsplit("/", 1)[-1].replace("_", " ")


def figure_breakdown(rows, path):
    plt = style("gids-a100-breakdown")
    order = sorted(rows, key=lambda r: r["row"])
    split = (len(order) + 1) // 2
    fig, axes = plt.subplots(2, 1, figsize=(17, 8.6), sharey=True)
    fig.subplots_adjust(left=.065, right=.985, top=.80, bottom=.24, hspace=1.05)
    for panel, (ax, half) in enumerate(zip(axes, (order[:split], order[split:]))):
        for i, r in enumerate(half):
            bottom = 0.0
            for key, label, color in components_of(SET):
                height = r["components_us"][key] / (r["drawn_us"] or 1) * 100
                ax.bar(i, height, bottom=bottom, color=color, width=.76,
                       label=label if panel == 0 and i == 0 else None, linewidth=0)
                bottom += height
            ax.text(i, 103, f"{r['total_us']:,.0f}", ha="center", va="bottom",
                    fontsize=10, color="#52657B")
        ax.set_xticks(range(len(half)))
        ax.set_xticklabels([workload_label(r["row"]) + (" *" if lagging(r) else "") for r in half],
                           rotation=48, ha="right", rotation_mode="anchor", fontsize=11)
        ax.set_xlim(-.65, split - .35)
        ax.set_ylim(0, 115)
        ax.set_yticks([0, 25, 50, 75, 100])
        ax.set_ylabel("Cold-pass share (%)", fontsize=12)
        ax.tick_params(axis="y", labelsize=11)
        ax.grid(axis="y", color="#EEF2F6", linewidth=.8)
        ax.set_axisbelow(True)
    fig.suptitle("A100 workload time breakdown", x=.065, y=.985, ha="left",
                 fontsize=21, fontweight="bold")
    fig.text(.065, .93, f"{len(order)} variants · median of 8 runs · Optane profile · BaM statistics counters off",
             fontsize=12, color="#52657B")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper left", bbox_to_anchor=(.06, .90),
               ncol=6, frameon=False, fontsize=11)
    fig.text(.065, .04, "Numbers above bars: measured cold-pass time (µs). Shares normalize the sum of "
             "non-negative component estimates.\n* Late emulator completions inflate the NVMe share "
             "(mean lag >5 µs and >25% of device latency).", fontsize=11, color="#52657B")
    save(fig, path)
    plt.close(fig)


def figure_io(rows, path):
    """The NVMe path against the I/O concurrency the workload sustains (Little's law at the profile's 11 us)."""
    plt = style("gids-a100-io")
    colors = {"compute": "#2764B0", "cache API": "#E8913A", "NVMe": "#7B4FA3", "host": "#9AA5B1"}
    fig, ax = plt.subplots(figsize=(8.5, 5.2))
    fig.subplots_adjust(left=0.09, right=0.97, top=0.90, bottom=0.12)
    sat = 1.5 * 11  # the Optane profile: 1.5 MIOPS of 4 KiB at 11 us
    ax.axvline(sat, color="#C2410C", linewidth=1, linestyle="--")
    ax.text(sat * 1.04, 97, "device saturates\n(1.5 MIOPS x 11 us)", fontsize=8.5, color="#C2410C", va="top")
    for g, c in colors.items():
        pts = [r for r in rows if r["bottleneck"] == g and r.get("io_in_flight")]
        for lag in (False, True):
            sel = [r for r in pts if lagging(r) == lag]
            if not sel:
                continue
            ax.scatter([r["io_in_flight"] for r in sel],
                       [100 * r["groups_us"]["NVMe"] / (r["drawn_us"] or 1) for r in sel], s=46,
                       facecolors="none" if lag else c, edgecolors=c, linewidths=1.4,
                       label=f"{g}-bound" if not lag else None, zorder=3)
    named = {"partitioned": (6, -2), "sort_gather": (6, -2), "filter_gather": (-30, 7), "refine": (6, -9),
             "groupby": (6, -9), "crc32c": (6, -3), "online": (6, -2), "replay": (6, -2)}
    for r in rows:
        name = r["row"].split("/")[-1]
        if r.get("io_in_flight") and name in named:
            y = 100 * r["groups_us"]["NVMe"] / (r["drawn_us"] or 1)
            ax.annotate("crc32, crc32c" if name == "crc32c" else name, (r["io_in_flight"], y),
                        xytext=named[name], textcoords="offset points", fontsize=7.5, color="#52657B")
    ax.text(5.5, 52, "NVMe-bound at 6-10 in flight:\nquantize, transform, onehot,\njoin_gather, kmeans, single",
            fontsize=7.5, color="#52657B", ha="right", va="center")
    ax.scatter([], [], s=46, facecolors="none", edgecolors="#52657B", label="emulator lagging (hollow)")
    ax.set_xscale("log")
    ax.set_xlim(0.3, 30)
    ax.set_ylim(0, 100)
    ax.set_xlabel("I/O commands in flight while the device works (achieved MIOPS x 11 us)")
    ax.set_ylabel("NVMe path, share of the cold pass (%)")
    ax.legend(loc="upper left", frameon=False, fontsize=8.5)
    ax.grid(color="#EEF2F6", linewidth=0.8)
    ax.set_axisbelow(True)
    save(fig, path)


def figure_stalls(rows, path):
    plt = style("gids-a100-stalls")
    have = [r for r in rows if r.get("stalls_bam") and r.get("stalls_direct")]
    if not have:
        return False
    order = sorted(have, key=lambda r: r["row"])
    keys = STALLS + ["other"]
    split = (len(order) + 1) // 2
    fig, axes = plt.subplots(2, 1, figsize=(17, 8.6), sharey=True)
    fig.subplots_adjust(left=.065, right=.985, top=.78, bottom=.24, hspace=1.05)
    for panel, (ax, half) in enumerate(zip(axes, (order[:split], order[split:]))):
        for i, r in enumerate(half):
            for j, mode in enumerate(("direct", "bam")):
                bottom, x = 0.0, i + (j - .5) * .38
                for k in keys:
                    height = r[f"stalls_{mode}"].get(k, 0) * 100
                    ax.bar(x, height, bottom=bottom, width=.35, color=STALL_COLORS[k], linewidth=0,
                           label=k.replace("_", " ") if panel == i == j == 0 else None)
                    bottom += height
        ax.set_xticks(range(len(half)))
        ax.set_xticklabels([workload_label(r["row"]) for r in half], rotation=48, ha="right",
                           rotation_mode="anchor", fontsize=11)
        ax.set_xlim(-.65, split - .35)
        ax.set_ylim(0, 100)
        ax.set_ylabel("Active warp-cycles (%)", fontsize=12)
        ax.tick_params(axis="y", labelsize=11)
    fig.suptitle("A100 warp stall breakdown", x=.065, y=.985, ha="left",
                 fontsize=21, fontweight="bold")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(.52, .94),
               ncol=7, frameon=False, fontsize=11)
    fig.text(.065, .04, "Each workload: direct mode on the left, BaM mode on the right.\n"
             "BaM shares subtract the emulator's idle rate; only variants with both profiles are shown.",
             fontsize=11, color="#52657B")
    save(fig, path)
    plt.close(fig)
    return True


def main():
    global RUNS, SET
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--archive", action="store_true")
    ap.add_argument("--json", default=None)
    ap.add_argument("--from-json", help="render an existing snapshot without reanalyzing measurement archives")
    ap.add_argument("--md", default=None)
    ap.add_argument("--svg-breakdown", default=None)
    ap.add_argument("--svg-stalls", default=None)
    ap.add_argument("--svg-io", default=None)
    ap.add_argument("--set", default=SET, choices=sorted(SETS), help="which runs: " + "; ".join(
        f"{k}: {v}" for k, v in SETS.items()))
    a = ap.parse_args()
    if a.archive:
        return archive()
    snapshot = load(a.from_json) if a.from_json else None
    if a.from_json and snapshot is None:
        ap.error(f"snapshot not found: {a.from_json}")
    SET = snapshot["runs"] if snapshot else a.set
    RUNS = runs_of(SET)
    rows, clipped = (snapshot["rows"], snapshot["clipped"]) if snapshot else breakdown()
    text = markdown(rows, clipped)
    print(text)
    print("\n" + json.dumps(summary(rows), indent=1))
    if a.json:
        with open(a.json, "w") as f:
            json.dump({"source": "gpu_emulator/a100/analyze_breakdown.py", "runs": SET, "emulator": SETS[SET],
                       "summary": summary(rows), "clipped": clipped, "rows": rows}, f, indent=1)
    if a.md:
        with open(a.md, "w") as f:
            f.write("# Framework workloads on the A100 emulator: where the time goes (generated)\n\n" + text + "\n")
    if a.svg_breakdown:
        figure_breakdown(rows, a.svg_breakdown)
    if a.svg_stalls:
        figure_stalls(rows, a.svg_stalls)
    if a.svg_io:
        figure_io(rows, a.svg_io)


if __name__ == "__main__":
    main()
