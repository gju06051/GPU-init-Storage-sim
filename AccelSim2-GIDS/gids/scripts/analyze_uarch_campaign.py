#!/usr/bin/env python3
"""Analyze run_uarch_campaign.py runs (or any run directory with the
-gpgpu_pc_sample_period / -gpgpu_uarch_trace files):

  1. where the warps are, by the BaM software path's step: cache, storage
     (queue), compute (application), other; with each sample's warp state
  2. what stalled warps wait for in hardware: the stage of the blocking
     request, grouped into address translation, SM/L1, interconnect, L2,
     atomic, DRAM and none
  3. where the memory requests spend their lives, per request class: the
     stage groups' shares and address translation's share of the lifetime

    python3 analyze_uarch_campaign.py [--label LABEL] [--runs DIR ...] [--out DIR]
        [--lineinfo DIR]

Per run it writes <out>/runs/<config>/<tier>/<name>.json, with an extra
campaign directory under runs/ when --runs selects multiple campaigns. Over all runs
<out>/summary.json, <out>/tables.csv and <out>/TABLES.md. Runs still in
progress are analyzed from the kernels finished so far (both files are
appended at each kernel's statistics).
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
RESULTS = HERE.parent / "results"
CAMPAIGN = HERE.parent / "configs/campaigns/bam_a100/campaign.json"

# hardware stage groups of uarch_trace's stage names (mem_fetch_status names and uarch_trace.h)
STAGE_GROUPS = [
    ("translation", ("pre_xlat", "xlat", "xlat_l1_miss", "xlat_gpc_tlb", "xlat_l2_tlb", "xlat_walk_queue",
                     "xlat_walk", "xlat_ready")),
    ("sm_l1", ("sm_local", "MEM_FETCH_INITIALIZED", "IN_L1I_MISS_QUEUE", "IN_L1D_MISS_QUEUE",
               "IN_L1T_MISS_QUEUE", "IN_L1C_MISS_QUEUE", "IN_L1TLB_MISS_QUEUE", "IN_VM_MANAGER_QUEUE",
               "IN_SHADER_FETCHED", "IN_SHADER_L1T_ROB")),
    ("l1_mshr", ("l1_mshr_merged",)),  # a secondary L1 miss waiting for another request's fill
    ("interconnect", ("IN_ICNT_TO_MEM", "IN_ICNT_TO_SHADER", "IN_CLUSTER_TO_SHADER_QUEUE",
                      "IN_SHADER_LDST_RESPONSE_FIFO", "IN_PARTITION_L2_TO_CHIPLET_REQUEST_QUEUE",
                      "IN_PARTITION_L2_TO_CHIPLET_REPLY_QUEUE")),
    # the ROP delay queue is GPGPU-Sim's fixed L2 access pipeline in front of the L2 banks
    ("l2", ("IN_PARTITION_ROP_DELAY", "IN_PARTITION_ICNT_TO_L2_QUEUE", "IN_PARTITION_L2_MISS_QUEUE",
            "IN_PARTITION_L2_FILL_QUEUE", "IN_PARTITION_L2_TO_ICNT_QUEUE")),
    ("dram", ("IN_PARTITION_L2_TO_DRAM_QUEUE", "IN_PARTITION_DRAM_LATENCY_QUEUE", "IN_PARTITION_MC_INTERFACE_QUEUE",
              "IN_PARTITION_MC_INPUT_QUEUE", "IN_PARTITION_MC_BANK_ARB_QUEUE", "IN_PARTITION_DRAM",
              "IN_PARTITION_MC_RETURNQ", "IN_PARTITION_DRAM_TO_L2_QUEUE")),
    ("no_request", ("no_request",)),
    ("unaccounted", ("unaccounted",)),  # requests: lifetime no stage covers (expected 0)
]
GROUP_OF = {s: g for g, names in STAGE_GROUPS for s in names}
SW_GROUPS = ("cache", "storage", "compute", "other")
STALL_GROUPS = [g for g, _ in STAGE_GROUPS] + ["fence_timed", "other"]


def stall_group(state: str, stage: str) -> str:
    # a membar / memory-order wait with no request in flight waits for the timed fence model
    # (-gpgpu_memory_order_model), not for a request
    if stage == "no_request" and state in ("membar", "mem_order"):
        return "fence_timed"
    return GROUP_OF.get(stage, "other")


def sw_group(cat: str) -> str:
    if cat.startswith("cache"):
        return "cache"
    if cat.startswith("queue"):
        return "storage"
    if cat == "application":
        return "compute"
    return "other"


def read_tsv(path: Path):
    if not path.exists():
        return []
    with open(path, newline="") as f:
        rows = [r for r in csv.reader(f, delimiter="\t") if r and not r[0].startswith("#")]
    if not rows:
        return []
    head = rows[0]
    return [dict(zip(head, r)) for r in rows[1:] if len(r) == len(head)]


class Mapper:
    """PC -> BaM software step, through the -lineinfo twins (analyze_bottleneck_breakdown.py)."""

    def __init__(self, lineinfo: Path | None):
        self.resolver = None
        if lineinfo and (lineinfo / "pairs.json").exists():
            import analyze_bottleneck_breakdown as abb  # noqa: E402
            self.abb = abb
            self.resolver = abb.Resolver(lineinfo)
        self.cache = {}

    def category(self, prog, ptx_file, line):
        if not self.resolver:
            return "unmapped"
        key = (prog, ptx_file, line)
        if key not in self.cache:
            try:
                func, f, _, callers = self.resolver.frame(prog, ptx_file, int(line))
                self.cache[key] = self.abb.category(func, f, callers)
            except Exception:  # noqa: BLE001 - an unmapped PC stays visible
                self.cache[key] = "unmapped"
        return self.cache[key]


def analyze_run(run: Path, mapper: Mapper) -> dict:
    rec = json.loads((run / "record.json").read_text()) if (run / "record.json").exists() else {}
    # A running job has trace files before it has a record. Keep its variant and tier
    # so concurrent SSD-count runs of the same workload get distinct output files.
    path_config = run.parent.parent.name
    variant = re.fullmatch(r"(.+)-(\d+)ssd", path_config)
    campaign_dir = variant or re.fullmatch(r"\d+[kK]?", path_config)  # older page-only layout
    config = rec.get("config", path_config if campaign_dir else None)
    tier = rec.get("tier", run.parent.name if campaign_dir else None)
    page_label = rec.get("page_label", variant[1] if variant else config)
    ssds = rec.get("ssds", int(variant[2]) if variant else None)
    prog = "bam_workloads" if rec.get("kind", "framework") == "framework" else rec.get("program") or run.name
    pcmap = {r["pc"]: r for r in read_tsv(run / "gids_pc_samples.tsv.map")}
    states, stages, sw, sw_stage = Counter(), Counter(), Counter(), Counter()
    total = 0
    for r in read_tsv(run / "gids_pc_samples.tsv"):
        n = int(r["samples"])
        total += n
        m = pcmap.get(r["pc"], {})
        cat = mapper.category(prog, m.get("ptx_file", "?"), m.get("ptx_line", "0"))
        g = sw_group(cat) if cat != "unmapped" else "unmapped"
        states[r["state"]] += n
        sw[g] += n
        stage = r.get("stage", "-")
        if stage != "-":
            sg = stall_group(r["state"], stage)
            stages[(r["state"], stage)] += n
            sw_stage[(g, sg)] += n
    req = defaultdict(lambda: {"stage": Counter()})
    for r in read_tsv(run / "gids_uarch_requests.tsv"):
        c = req[r["class"]]
        v = int(r["value"])
        if r["field"] == "stage_cycles":
            c["stage"][r["key"]] += v
        elif r["key"] == "-":
            c[r["field"]] = c.get(r["field"], 0) + v
    requests = {}
    for cls, c in req.items():
        life = c.get("life_cycles", 0)
        groups = Counter()
        for s, v in c["stage"].items():
            groups[GROUP_OF.get(s, "other")] += v
        requests[cls] = {
            "count": c.get("count", 0), "life_cycles": life,
            "mean_life": life / c["count"] if c.get("count") else None,
            "xlat_share": c.get("xlat_cycles", 0) / life if life else None,
            "stage_group_share": {g: v / life for g, v in groups.items()} if life else {},
            "stage_cycles": dict(c["stage"]),
        }
    stalled = sum(v for (st, _), v in stages.items())
    return {
        "run": str(run), "config": config, "page_label": page_label, "ssds": ssds,
        "tier": tier, "name": rec.get("name", run.name),
        "status": rec.get("status", "running"), "samples": total,
        "state_share": {k: v / total for k, v in states.items()} if total else {},
        "software_share": {k: v / total for k, v in sw.items()} if total else {},
        "stalled_samples": stalled,
        "stall_stage_share": {f"{st}|{s}": v / stalled for (st, s), v in stages.items()} if stalled else {},
        "stall_group_share": {g: sum(v for (st, s), v in stages.items() if stall_group(st, s) == g) / stalled
                              for g in STALL_GROUPS} if stalled else {},
        "software_x_stage": {f"{a}|{b}": v / stalled for (a, b), v in sw_stage.items()} if stalled else {},
        "requests": requests,
    }


def default_lineinfo(base: Path, campaign: dict) -> Path:
    local = base / "lineinfo"
    if (local / "pairs.json").is_file():
        return local
    sources = base / "config/sources.json"
    build_label = json.loads(sources.read_text()).get("build_label") if sources.is_file() else None
    if build_label or base.name == campaign["label"]:
        return RESULTS / (build_label or campaign["artifacts"]["build_label"]) / "lineinfo"
    return local


def source_campaign(run: Path, fallback: Path) -> Path:
    variant = run.resolve().parent.parent
    base = variant.parent
    if (base.parent == RESULTS or (base / "config/sources.json").is_file()
            or re.fullmatch(r".+-\d+ssd|\d+[kK]?", variant.name)):
        return base
    return fallback


def main():
    campaign = json.loads(CAMPAIGN.read_text())
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--label", help=f"campaign result label (default: {campaign['label']})")
    ap.add_argument("--runs", nargs="*", help="run directories (default: every run of the label)")
    ap.add_argument("--out", default=None)
    ap.add_argument("--lineinfo", default=None, help="PTX lineinfo directory (default: result label, then its build label)")
    a = ap.parse_args()
    base = RESULTS / (a.label or campaign["label"])
    runs = [Path(r) for r in a.runs] if a.runs else sorted(p.parent for p in base.glob("*/*/*/gids_pc_samples.tsv"))
    out = Path(a.out) if a.out else base / "analysis"
    sources = {run: source_campaign(run, base) if a.runs else base for run in runs}
    campaigns = set(sources.values())
    multi_campaign = len(campaigns) > 1
    if multi_campaign:
        # Keep distinct names even when external result roots contain the same label.
        common = Path(os.path.commonpath([p.parent for p in campaigns]))
        labels = {p: str(p.relative_to(common)) for p in campaigns}
    else:
        labels = {p: p.name for p in campaigns}
    mappers, rows, summary = {}, [], []
    for run in runs:
        source = sources[run]
        run_base = base if a.label or a.lineinfo else source
        if run_base not in mappers:
            mappers[run_base] = Mapper(Path(a.lineinfo) if a.lineinfo else default_lineinfo(run_base, campaign))
        res = analyze_run(run, mappers[run_base])
        res["campaign"] = labels[source]
        summary.append(res)
        reports = out / "runs"
        if multi_campaign:
            reports /= res["campaign"]
        dest = reports / f"{res['config'] or 'x'}" / f"{res['tier'] or 'x'}" / f"{res['name']}.json"
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(json.dumps(res, indent=1) + "\n")
        load = res["requests"].get("load", {})
        rows.append({"campaign": res["campaign"], "config": res["config"],
                     "page_label": res["page_label"], "ssds": res["ssds"],
                     "tier": res["tier"], "name": res["name"], "status": res["status"],
                     **{f"sw_{g}": round(res["software_share"].get(g, 0), 4) for g in SW_GROUPS},
                     **{f"stall_{g}": round(res["stall_group_share"].get(g, 0), 4) for g, _ in STAGE_GROUPS},
                     "load_mean_life": round(load.get("mean_life") or 0, 1),
                     "load_xlat_share": round(load.get("xlat_share") or 0, 4)})
    out.mkdir(parents=True, exist_ok=True)
    (out / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    if rows:
        with open(out / "tables.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
        lines = ["| campaign | config | page | SSDs | tier | run | status | cache | storage | compute | xlat | "
                 "sm/l1 | icnt | l2 | dram | load life | load xlat |", "|" + " --- |" * 17]
        for r in rows:
            lines.append(f"| {r['campaign']} | {r['config']} | {r['page_label'] or ''} | {r['ssds'] or ''} | {r['tier']} | "
                         f"{r['name']} | {r['status']} | {r['sw_cache']:.2f} | "
                         f"{r['sw_storage']:.2f} | {r['sw_compute']:.2f} | {r['stall_translation']:.2f} | "
                         f"{r['stall_sm_l1']:.2f} | {r['stall_interconnect']:.2f} | {r['stall_l2']:.2f} | "
                         f"{r['stall_dram']:.2f} | {r['load_mean_life']:.0f} | {r['load_xlat_share']:.3f} |")
        (out / "TABLES.md").write_text(
            "Software columns: shares of all warp samples. Stall columns: shares of the samples whose warp "
            "waits for a request (long_scoreboard, atomic, membar, mem_order), by the request's stage. "
            "Load columns: mean lifetime in core cycles and address translation's share of it.\n\n"
            + "\n".join(lines) + "\n")
    print(f"{len(runs)} runs -> {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
