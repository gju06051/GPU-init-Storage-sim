#!/usr/bin/env python3
"""Tables for bam/hit_cost_analysis.md from hit-probe runs (bam/hit_probe.py).

--ubench names the run whose real-GPU rows to use (one clean run of every variant);
--gids names the runs whose simulator rows to use. A probe pass is a prewarm kernel
(first pass only) plus the probe kernel, so the warm cycles are the last kernel's.
"""
import argparse
import json
from pathlib import Path

import bundle
import probes
import run_gids

RESULTS = bundle.BENCH / "results" / probes.PROBE
SIM_GHZ = 1.41
MODES = ("bam", "direct", "sw", "sw2")


def ubench_rows(run):
    s = json.loads((RESULTS / run / "summary.json").read_text())
    return s["ubench_sm_ghz_median"], {(r["variant"], r["mode"]): r for r in s["rows"]}


def gids_cycles(runs):
    """(variant, mode) -> warm cycles of the probe kernel, read from each simulator run's stdout."""
    out = {}
    for run in runs:
        for d in sorted((RESULTS / run / "gids").glob("*_*")):
            if d.name.startswith("bundle_"):
                continue
            logs = list(d.rglob("stdout.log"))
            text = logs[0].read_text(errors="replace") if logs else ""
            if "exit detected" not in text:
                continue
            variant, mode = d.name.rsplit("_", 1)
            cfg = probes.CONFIGS[variant]
            kernels = run_gids.kernel_cycles(text)
            if kernels:
                out[(variant, ("", "sw", "sw2")[cfg["sw"]] or mode)] = kernels[-1]["cycles"]
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--ubench", required=True)
    p.add_argument("--gids", nargs="+", required=True)
    p.add_argument("--json", type=Path)
    a = p.parse_args()
    ghz, urows = ubench_rows(a.ubench)
    gcyc = gids_cycles(a.gids)
    table = []
    for chase in (1, 0):
        for spread in (0, 1):
            for warps in (1, 352):
                base = probes.variant(chase, spread, warps, 0)
                iters = probes.CONFIGS[base]["iters"]
                row = {"shape": base, "iters": iters}
                for mode in MODES:
                    v = probes.variant(chase, spread, warps, MODES.index(mode) - 1 if mode.startswith("sw") else 0)
                    u = urows.get((v, mode))
                    row[f"real_{mode}"] = round(u["ubench_ns_per_step"] * ghz) if u and u["ubench_ns_per_step"] else None
                    g = gcyc.get((v, mode))
                    row[f"gids_{mode}"] = round(g / iters) if g else None
                table.append(row)
    print(f"real GPU SM clock {ghz:.3f} GHz, simulator {SIM_GHZ} GHz; cycles per step (one read per lane)")
    head = "| shape | " + " | ".join(f"{m} real / GIDS" for m in MODES) + " | BaM real÷GIDS |"
    print(head)
    print("|" + " --- |" * (len(MODES) + 2))
    for r in table:
        cells = [f"{r[f'real_{m}'] if r[f'real_{m}'] is not None else '-'} / "
                 f"{r[f'gids_{m}'] if r[f'gids_{m}'] is not None else '-'}" for m in MODES]
        ratio = (f"{r['real_bam'] / r['gids_bam']:.1f}" if r["real_bam"] and r["gids_bam"] else "-")
        print(f"| {r['shape']} | " + " | ".join(cells) + f" | {ratio} |")
    if a.json:
        a.json.write_text(json.dumps({"ubench_run": a.ubench, "gids_runs": a.gids, "real_ghz": ghz,
                                      "sim_ghz": SIM_GHZ, "rows": table}, indent=2) + "\n")


if __name__ == "__main__":
    main()
