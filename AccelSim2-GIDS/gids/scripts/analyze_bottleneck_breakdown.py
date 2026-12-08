#!/usr/bin/env python3
"""Analyze run_bottleneck_breakdown.py: per run and pass, the storage
throughput against the link cap, the SSDs' service state, and where the
warps spend their time (PC samples by BaM function and warp state).

    python3 analyze_bottleneck_breakdown.py [--label bottleneck_20261119] [--out DIR]

Per kernel the simulator prints its cycles and, cumulatively, each SSD's
gids_nvme_device / gids_nvme_lifecycle counters; deltas between kernels give
each pass's I/O. Framework runs split into passes where their first kernel
repeats (as gpu_emulator/a100/run_simdev_frameworks.py); BaM programs are
one pass. PC samples (-gpgpu_pc_sample_period) are counts of warps in a
state at a PC; ptx_lineinfo_map.py resolves each PC to the first project
(non-CUDA-header) frame of its -lineinfo twin, and category() groups those
functions into the BaM software path's steps.

Writes DIR/summary.json, DIR/passes.csv and DIR/TABLES.md (default
gids/results/<label>/analysis).
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import ptx_lineinfo_map as plm  # noqa: E402

RESULTS = HERE.parent / "results"
SM_HZ = 1.41e9
# Optane P5800X profile (gpu_emulator/bam_emu/emu_config.h): ps per command, ps per byte
PS_CMD, PS_BYTE = 196078, 163
STATES = ["eligible", "long_scoreboard", "short_scoreboard", "no_instruction", "branch", "barrier", "membar",
          "mem_order", "atomic", "nanosleep", "async_wait", "storage_blocked", "drain", "issue_gate"]
KV = re.compile(r"(\w+)=(\S+)")


def link_bps(page, ssds):
    return ssds * page / (max(PS_CMD, page * PS_BYTE) * 1e-12)


def parse_kernels(text):
    """[{name, uid, cycles, occupancy, l2_bw, mflat, nvme: {ctrl: {...}}, life: {ctrl: {...}}}] in order."""
    blocks = re.split(r"(?m)^kernel_name = ", text)[1:]
    out = []
    for b in blocks:
        name = b.split()[0]
        uid = re.search(r"kernel_launch_uid = (\d+)", b)
        cyc = re.search(r"^gpu_sim_cycle = (\d+)", b, re.M)
        tot = re.search(r"^gpu_tot_sim_cycle = (\d+)", b, re.M)
        if not (uid and cyc):
            continue
        # tot: cumulative core cycles at the kernel's end, the NVMe devices' time base
        k = {"name": name, "uid": int(uid.group(1)), "cycles": int(cyc.group(1)),
             "tot": int(tot.group(1)) if tot else None, "nvme": {}, "life": {}}
        for key, pat in (("occupancy", r"gpu_occupancy = ([\d.]+)%"), ("l2_bw", r"L2_BW\s+=\s+([\d.]+) GB/Sec"),
                         ("mflat", r"averagemflatency = (\d+)")):
            m = re.search(pat, b)
            k[key] = float(m.group(1)) if m else None
        for cid, rest in re.findall(r"gids_nvme_device\[(\d+)\] ([^\n]+)", b):
            k["nvme"][cid] = {a: _num(v) for a, v in KV.findall(rest)}
        for cid, rest in re.findall(r"gids_nvme_lifecycle\[(\d+)\] ([^\n]+)", b):
            k["life"][cid] = {a: _num(v) for a, v in KV.findall(rest)}
        out.append(k)
    return out


def _num(v):
    try:
        return int(v)
    except ValueError:
        try:
            return float(v)
        except ValueError:
            return v


def passes_of(kernels, kind):
    """Kernel index -> pass index."""
    if kind != "framework" or not kernels:
        return [0] * len(kernels)
    starts = [i for i, k in enumerate(kernels) if k["name"] == kernels[0]["name"]]
    if len(starts) == 2:
        return [0 if i < starts[1] else 1 for i in range(len(kernels))]
    half = len(kernels) // 2
    return [0 if i < half else 1 for i in range(len(kernels))]


def io_deltas(kernels):
    """Per kernel: summed-over-SSDs deltas of the cumulative counters printed after it."""
    prev = defaultdict(lambda: defaultdict(float))
    out = []
    for k in kernels:
        d = defaultdict(float)
        for src in ("nvme", "life"):
            for cid, vals in k[src].items():
                for a, v in vals.items():
                    if isinstance(v, (int, float)) and a not in ("queues", "max_inflight_per_queue",
                                                                 "mean_service_ns", "mean_post_lag_ns",
                                                                 "max_post_lag_ns", "area_at_ps", "in_device",
                                                                 "first_fetch_ps", "last_post_ps"):
                        d[a] += v - prev[(src, cid)][a]
                        prev[(src, cid)][a] = v
        out.append(d)
    return out


def io_marks(kernels):
    """Per kernel: (earliest first_fetch_ps, latest last_post_ps) over the SSDs, as printed after it.

    Both are absolute device times (cumulative core cycles); first_fetch_ps is
    the run's first fetch, so it bounds only the pass that holds it."""
    out = []
    for k in kernels:
        ff = [v.get("first_fetch_ps") for v in k["life"].values() if v.get("first_fetch_ps")]
        lp = [v.get("last_post_ps") for v in k["life"].values() if v.get("last_post_ps")]
        out.append((min(ff) if ff else None, max(lp) if lp else None))
    return out


def category(func, file, callers=()):
    """The BaM software path's step for a resolved frame (function name, source file)
    and its project callers (function names, innermost first)."""
    f = (file or "").split("/")[-1]
    n = func or ""
    callers = [c or "" for c in callers]
    # read_data() ends in enqueue_second(): a ticket, then a wait until a later 1-LBA read issued by
    # the holder of the page cache's single q_lock completes (bam_emu/patches/experiments/no_second_read.patch)
    if "enqueue_second" in n or any("enqueue_second" in c for c in callers):
        return "queue: second-read barrier"
    if "write_data" in n or any("write_data" in c for c in callers):
        return "cache: write-back"
    if f == "page_cache.h":
        for key, cat in (("acquire_page", "cache: acquire page"), ("coalesce_page", "cache: coalesce"),
                         ("release_page", "cache: release"), ("find_range", "cache: lookup"),
                         ("find_slot", "cache: lookup"), ("get_cache_page", "cache: lookup")):
            if key in n:
                return cat
        if "read_data" in n:
            return "queue: submit"
        if any(key in n for key in ("seq_read", "operator[]", "memcpy", "update_page")):
            return "cache: data access"
        return "cache: other"
    if f == "nvm_parallel_queue.h":
        if any(key in n for key in ("sq_enqueue", "move_tail", "get_cid", "put_cid", "sq_")):
            return "queue: submit"
        if any(key in n for key in ("cq_poll", "cq_dequeue", "move_head", "cq_")):
            return "queue: completion"
        return "queue: other"
    if f.startswith("nvm_") or f in ("queue.h", "ctrl.h", "util.h"):
        return "queue: command"
    if f in ("bam_workloads.cuh", "workloads.cu", "main.cu") or f.startswith(("k_", "host_")):
        return "application"
    return "other: " + (f or "?")


class Resolver:
    def __init__(self, lineinfo: Path):
        self.dir, self.cache, self.pc = lineinfo, {}, {}
        self.pairs = json.loads((lineinfo / "pairs.json").read_text())

    def mapper(self, prog):
        if prog not in self.cache:
            pairs = [(self.dir / s, self.dir / t) for s, t in self.pairs.items() if s.startswith(prog + ".")]
            self.cache[prog] = plm.Mapper(pairs)
        return self.cache[prog]

    def frame(self, prog, ptx_file, line):
        """(function, file, line, callers' function names) of a simulated PTX line."""
        key = (prog, ptx_file, line)
        if key not in self.pc:
            func, name, f, ln, chain = self.mapper(prog).resolve_chain(ptx_file, line)
            self.pc[key] = (name or func or "?", f, ln, tuple(c[0] for c in chain))
        return self.pc[key]


def analyze_run(run: Path, resolver: Resolver):
    rec = json.loads((run / "record.json").read_text()) if (run / "record.json").exists() else {}
    text = (run / "stdout.log").read_text(errors="replace") if (run / "stdout.log").exists() else ""
    kind = rec.get("kind", "framework" if "__" in run.name else "bam")
    kernels = parse_kernels(text)
    pidx = passes_of(kernels, kind)
    io = io_deltas(kernels)
    marks = io_marks(kernels)
    page = rec.get("page") or (4096 if run.parent.name == "4k" else 512)
    ssds = rec.get("ssds") or (4 if run.parent.name == "4k" else 10)
    cap = link_bps(page, ssds)
    uid_pass = {k["uid"]: p for k, p in zip(kernels, pidx)}
    # bam_<program>[_<probe>]: the simbam program whose twins map the PCs
    prog = "bam_workloads" if kind == "framework" else run.name[len("bam_"):].split("_")[0]
    # PC samples
    samples = defaultdict(Counter)       # pass -> (category, state) -> samples
    funcs = defaultdict(Counter)         # pass -> (function, file:line, state) -> samples
    sfile, mfile = run / "gids_pc_samples.tsv", run / "gids_pc_samples.tsv.map"
    if sfile.exists() and mfile.exists():
        pcmap = {}
        for line in mfile.read_text(errors="replace").splitlines()[1:]:
            parts = line.split("\t")
            if len(parts) >= 3:
                pcmap[int(parts[0])] = (parts[1], int(parts[2]))
        for line in sfile.read_text(errors="replace").splitlines():
            if not line or line.startswith(("#", "kernel_uid")):
                continue
            uid, _kname, pc, state, n = line.split("\t")
            p = uid_pass.get(int(uid), 0)
            ptx_file, ptx_line = pcmap.get(int(pc), ("?", 0))
            name, f, ln, callers = resolver.frame(prog, ptx_file, ptx_line)
            cat = category(name, f, callers)
            samples[p][(cat, state)] += int(n)
            funcs[p][(name[:90], f"{(f or '?').split('/')[-1]}:{ln}", state, cat)] += int(n)
    rows = []
    for p in sorted(set(pidx)) or [0]:
        ks = [i for i, q in enumerate(pidx) if q == p]
        cycles = sum(kernels[i]["cycles"] for i in ks)
        t_s = cycles / SM_HZ
        d = defaultdict(float)
        for i in ks:
            for a, v in io[i].items():
                d[a] += v
        t_ps = t_s * 1e12
        total = sum(samples[p].values())
        cmds = d.get("reads", 0) + d.get("writes", 0)  # the lifecycle counters count both
        # the pass's I/O span: its first fetch to its last post, in the devices' time base
        ps_per_cycle = 1e12 / SM_HZ
        start_ps = (kernels[ks[0]]["tot"] - kernels[ks[0]]["cycles"]) * ps_per_cycle \
            if ks and kernels[ks[0]]["tot"] is not None else None
        end_ps = kernels[ks[-1]]["tot"] * ps_per_cycle if ks and kernels[ks[-1]]["tot"] is not None else None
        ff, lp = marks[ks[-1]] if ks else (None, None)
        span = None
        if cmds and None not in (ff, lp, start_ps, end_ps) and start_ps <= ff <= lp <= end_ps * 1.000001:
            span = {"lead_in_us": (ff - start_ps) / 1e6, "span_us": (lp - ff) / 1e6, "tail_us": (end_ps - lp) / 1e6}
            span["span_gbps"] = d["bytes"] / ((lp - ff) * 1e-12) / 1e9 if lp > ff else 0.0
            span["span_link"] = span["span_gbps"] * 1e9 / cap
        row = {
            "config": run.parent.name, "run": run.name, "kind": kind, "pass": p, "status": rec.get("status"),
            "kernels": len(ks), "cycles": cycles, "time_us": t_s * 1e6,
            "reads": d.get("reads", 0), "writes": d.get("writes", 0), "bytes": d.get("bytes", 0),
            "gbps": d.get("bytes", 0) / t_s / 1e9 if t_s else 0.0,
            "link_gbps": cap / 1e9,
            "link_util": d.get("bytes", 0) / t_s / cap if t_s else 0.0,
            "ssd_busy": d.get("busy_ps", 0) / (ssds * t_ps) if t_ps else 0.0,
            "rate_bound": d.get("rate_bound", 0) / cmds if cmds else 0.0,
            "rate_wait_us": d.get("rate_wait_ps", 0) / cmds / 1e6 if cmds else 0.0,
            "in_device": d.get("area_ps", 0) / t_ps if t_ps else 0.0,
            "consume_lag_us": d.get("consume_lag_ps", 0) / d["consumed"] / 1e6 if d.get("consumed") else 0.0,
            # Little's law: mean fetch-to-post time of a command, and its service-envelope share
            "residence_us": d.get("area_ps", 0) / cmds / 1e6 if cmds else 0.0,
            "service_us": d.get("busy_ps", 0) / cmds / 1e6 if cmds else 0.0,
            "span": span,
            "cmds_per_fetch": cmds / d["fetches"] if d.get("fetches") else 0.0,
            "occupancy": max((kernels[i]["occupancy"] or 0) for i in ks) if ks else None,
            "samples": total,
            "states": {s: sum(v for (c, st), v in samples[p].items() if st == s) / total if total else 0.0
                       for s in STATES},
            "categories": _shares(samples[p], total),
            "top_frames": [{"function": fn, "where": w, "state": st, "category": cat, "share": v / total}
                           for (fn, w, st, cat), v in funcs[p].most_common(25)] if total else [],
            # every frame with at least 0.05 % of the pass's samples (frames.csv)
            "frames": [(fn, w, st, cat, v) for (fn, w, st, cat), v in funcs[p].most_common()
                       if v >= 5e-4 * total] if total else [],
        }
        # the kernels that read: their time, and the SSDs' service share during it
        io_ks = [i for i in ks if io[i].get("reads") or io[i].get("writes")]
        io_t_ps = sum(kernels[i]["cycles"] for i in io_ks) * ps_per_cycle
        row["io_kernels"] = len(io_ks)
        row["io_kernel_us"] = io_t_ps / 1e6
        row["io_kernel_busy"] = d.get("busy_ps", 0) / (ssds * io_t_ps) if io_t_ps else 0.0
        rows.append(row)
    return rows


def _shares(c: Counter, total):
    cats = defaultdict(lambda: defaultdict(float))
    for (cat, st), v in c.items():
        cats[cat][st] += v / total if total else 0.0
    return {cat: dict(sorted(sts.items(), key=lambda kv: -kv[1])) for cat, sts in
            sorted(cats.items(), key=lambda kv: -sum(kv[1].values()))}


def tables(rows):
    lines = ["# Bottleneck breakdown", "",
             "Per run and pass: time, storage bytes and throughput against the link cap (the SSDs' summed",
             "service envelope), the time of the kernels that read and the SSDs' busy share during them, the",
             "completions the service clock set (rate-bound), mean commands in the devices, a command's mean",
             "fetch-to-post time (residence), the mean CQE-to-doorbell consume lag, and the warps' state shares.", "",
             "| Config | Run | Pass | Time µs | MiB moved | Writes % | GB/s | Link % | I/O kernels µs | Link % in them | "
             "Rate-bound % | In-device cmds | Residence µs | Consume lag µs | Top warp states |",
             "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |"]
    for r in rows:
        top = ", ".join(f"{s} {v:.0%}" for s, v in sorted(r["states"].items(), key=lambda kv: -kv[1])[:3] if v)
        span_us = f"{r['io_kernel_us']:.1f}" if r["io_kernels"] else "–"
        span_link = f"{100 * r['io_kernel_busy']:.1f}" if r["io_kernels"] else "–"
        wshare = r["writes"] / (r["reads"] + r["writes"]) if r["reads"] + r["writes"] else 0.0
        lines.append(f"| {r['config']} | {r['run']} | {r['pass']} | {r['time_us']:.1f} | {r['bytes'] / 2**20:.2f} | "
                     f"{100 * wshare:.0f} | "
                     f"{r['gbps']:.2f} | {100 * r['link_util']:.1f} | {span_us} | {span_link} | "
                     f"{100 * r['rate_bound']:.1f} | {r['in_device']:.1f} | {r['residence_us']:.2f} | "
                     f"{r['consume_lag_us']:.2f} | {top} |")
    lines += ["", "## Where the warps are (share of samples by BaM step)", ""]
    for r in rows:
        if not r["samples"]:
            continue
        cats = "; ".join(f"{c} {sum(v.values()):.0%} ({', '.join(f'{s} {x:.0%}' for s, x in list(v.items())[:3])})"
                         for c, v in list(r["categories"].items())[:6])
        lines.append(f"- **{r['config']} {r['run']} pass {r['pass']}:** {cats}")
    return "\n".join(lines) + "\n"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--label", default="bottleneck_20261119")
    ap.add_argument("--out", default=None)
    ap.add_argument("--only-complete", action="store_true", help="skip runs without record.json")
    a = ap.parse_args()
    base = RESULTS / a.label
    out = Path(a.out) if a.out else base / "analysis"
    out.mkdir(parents=True, exist_ok=True)
    resolver = Resolver(base / "lineinfo")
    rows = []
    for cfg in ("4k", "512"):
        for run in sorted((base / cfg).glob("*")):
            if not run.is_dir() or (a.only_complete and not (run / "record.json").exists()):
                continue
            rows.extend(analyze_run(run, resolver))
    with (out / "frames.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["config", "run", "pass", "category", "function", "where", "state", "samples", "share"])
        for r in rows:
            for fn, where, st, cat, v in r.pop("frames"):
                w.writerow([r["config"], r["run"], r["pass"], cat, fn, where, st, v, v / r["samples"]])
    (out / "summary.json").write_text(json.dumps(rows, indent=1) + "\n")
    keys = ["config", "run", "kind", "pass", "status", "kernels", "cycles", "time_us", "reads", "writes", "bytes", "gbps",
            "link_gbps", "link_util", "ssd_busy", "rate_bound", "rate_wait_us", "in_device", "consume_lag_us",
            "residence_us", "service_us", "cmds_per_fetch", "occupancy", "samples"] + \
        ["io_kernels", "io_kernel_us", "io_kernel_busy"] + \
        ["lead_in_us", "span_us", "tail_us", "span_gbps", "span_link"] + [f"state_{s}" for s in STATES]
    with (out / "passes.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(keys)
        for r in rows:
            sp = r.get("span") or {}
            w.writerow([r["states"][k[6:]] if k.startswith("state_") else sp.get(k) if k in
                        ("lead_in_us", "span_us", "tail_us", "span_gbps", "span_link") else r.get(k) for k in keys])
    (out / "TABLES.md").write_text(tables(rows))
    print(tables(rows))
    return 0


if __name__ == "__main__":
    sys.exit(main())
