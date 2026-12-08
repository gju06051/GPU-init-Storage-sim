#!/usr/bin/env python3
"""Validate a run_scaled_tiers.py snapshot and export its tables (CSV, Korean Markdown, summary JSON).

Per tier, case and variant: the storage and GPU footprint, direct and BaM pass times (cold = pass 0, warm = the
median of the later passes; the median of the repeats, with their range), BaM's speedup over SSD x1, BaM / direct,
and the emulated SSD's traffic (bytes read, commands, throughput over the emulator's device window).

    python3 gpu_emulator/a100/analyze_scaled_tiers.py gpu_emulator/results/<run>/snapshot \
        --out gpu_emulator/docs/data/<run> [--partial]

--partial summarizes what has finished (a running campaign); otherwise every planned run must be there.
"""
import argparse
import json
import math
from pathlib import Path
from statistics import median

from analyze_memory_resident import csv_file, load, markdown_table, require
from analyze_ssd_scaling import check_service
from run_ssd_scaling import envelope

GIB = 1 << 30
LAUNCH = {"page": 4096, "cache": 4 * GIB, "queues": 16, "qdepth": 1024, "ctrls": 1, "block": 128, "grid_sms": 106}


def check_run(run, manifest):
    """One accepted run: the planned launch, the GPU alone, outputs equal to the references."""
    name, r = run["name"], run["record"]
    require(run["status"] == "PASS" and run["returncode"] == 0, f"failed run {name}")
    require(all(all(v.values()) for v in run["verification"]["checks"].values()), f"outputs differ: {name}")
    require(sorted(int(p[4:]) for p in run["verification"]["checks"]) == run["saved_passes"], f"unchecked pass: {name}")
    require(run["command"][0] == manifest["build"]["binary"], f"other binary: {name}")
    require(r["mode"] == run["mode"] and r["passes"] == manifest["options"]["passes"], f"mode/passes: {name}")
    require(all(r[k] == v for k, v in LAUNCH.items()), f"launch configuration changed: {name}")
    require(r["env"]["CUDA_VISIBLE_DEVICES"] == manifest["gpu_uuid"], f"wrong GPU: {name}")
    require(all(math.isfinite(t) and t > 0 for t in r["pass_ms"]), f"bad pass times: {name}")
    if run["mode"] == "bam":
        check_service(r["emu"], envelope("optane", run["factor"]))
        require(r["emu"]["image_bytes"] == r["emu"]["image_loaded_bytes"], f"image not loaded: {name}")


def covered(root, manifest):
    """The (tier, case) pairs a snapshot has runs of."""
    return {(t, c) for t in manifest["options"]["tiers"] for c in manifest["tiers"].get(t, {})
            if (root / "runs" / t / f"{c}.json").exists()}


def runs(root, manifest, partial, superseded=frozenset()):
    """{(tier, case, variant): {(mode, factor): [run, ...]}} with every planned run once (or what exists).
    superseded: (tier, case) pairs a later snapshot measured again (a rerun after a failure); skipped here."""
    opts = manifest["options"]
    out, inputs = {}, {}
    for tier in opts["tiers"]:
        for case, state in manifest["tiers"].get(tier, {}).items():
            if (tier, case) in superseded:
                continue
            path = root / "runs" / tier / f"{case}.json"
            if not path.exists():
                require(partial or state in ("no generator", "no scaled tiers"), f"no runs for {tier}/{case}")
                continue
            inputs[tier, case] = load(root / "inputs" / tier / f"{case}.json")
            seen = set()
            for run in load(path):
                if run["status"] != "PASS" and partial:
                    continue
                check_run(run, manifest)
                key = (run["variant"], run["mode"], run["factor"], run["rep"])
                require(key not in seen, f"duplicate run {run['name']}")
                seen.add(key)
                out.setdefault((tier, case, run["variant"]), {}).setdefault((run["mode"], run["factor"]), []).append(run)
            if not partial:
                modes = opts.get("modes", ["direct", "bam"])
                planned = ([("direct", None)] if "direct" in modes else []) + \
                    ([("bam", f) for f in opts["factors"]] if "bam" in modes else [])
                for variant in inputs[tier, case]["variants"]:
                    reps = 1 if f"{tier}/{case}/{variant}" in manifest.get("reduced", {}) else opts["repeats"]
                    for mode, factor in planned:
                        got = {k[3] for k in seen if k[:3] == (variant, mode, factor)}
                        require(got == set(range(1, reps + 1)), f"missing runs {tier}/{case}/{variant}/"
                                                                f"{mode} {factor}: {sorted(got)}")
    return out, inputs


def run_rows(groups, run_name):
    """One row per accepted run (runs.csv): the pass times and the emulator's counters, for the docs."""
    out = []
    for (tier, case, variant), by in sorted(groups.items()):
        for (mode, factor), rs in sorted(by.items(), key=lambda kv: (kv[0][0] != "direct", kv[0][1] or 0)):
            for r in sorted(rs, key=lambda r: r["rep"]):
                emu = r["record"].get("emu", {})
                out.append({"run": run_name, "tier": tier, "case": case, "variant": variant, "mode": mode,
                            "factor": factor or "", "rep": r["rep"],
                            "pass_ms": ";".join(f"{t:.4f}" for t in r["pass_ms"]), "wall_s": r["wall_s"],
                            "gpu_peak_mib": r["gpu_peak_mib"], "ssd_bytes": emu.get("bytes", ""),
                            "commands": emu.get("completed", ""), "device_window_ms": emu.get("device_window_ms", ""),
                            "inflight_mean": emu.get("inflight", {}).get("mean", ""),
                            "emu_warp_busy": emu.get("warp_busy_fraction", {}).get("mean", ""),
                            "checked_passes": ";".join(map(str, r["saved_passes"]))})
    return out


def spread(values):
    return {"median": median(values), "min": min(values), "max": max(values), "n": len(values)}


def summarize(groups, inputs, factors):
    rows = []
    for (tier, case, variant), by in sorted(groups.items()):
        entry = inputs[tier, case]
        var = entry["variants"][variant]
        storage = var["storage_total"]
        row = {"tier": tier, "case": case, "variant": variant, "storage_bytes": storage,
               "image_bytes": var.get("image_bytes"), "cache_ratio": var["cache_ratio"],
               "note": (entry["parameters"] or {}).get("note") or "", "generate_s": entry.get("generate_wall_s")}
        for (mode, factor), rs in sorted(by.items(), key=lambda kv: (kv[0][0] != "direct", kv[0][1] or 0)):
            tag = "direct" if mode == "direct" else f"x{factor}"
            cold = spread([r["pass_ms"][0] for r in rs])
            warm = spread([median(r["pass_ms"][1:]) for r in rs])
            row.update({f"{tag}_cold_ms": cold["median"], f"{tag}_cold_min_ms": cold["min"],
                        f"{tag}_cold_max_ms": cold["max"], f"{tag}_warm_ms": warm["median"],
                        f"{tag}_warm_min_ms": warm["min"], f"{tag}_warm_max_ms": warm["max"], f"{tag}_n": cold["n"],
                        f"{tag}_gpu_peak_mib": max(r["gpu_peak_mib"] for r in rs),
                        f"{tag}_wall_s": median(r["wall_s"] for r in rs)})
            if mode == "bam":
                emu = [r["record"]["emu"] for r in rs]
                byts = median(e["bytes"] for e in emu)
                window = median(e["device_window_ms"] for e in emu)
                row.update({f"{tag}_ssd_bytes": byts, f"{tag}_commands": median(e["completed"] for e in emu),
                            f"{tag}_device_window_ms": window,
                            f"{tag}_ssd_GBps": byts / (window * 1e6) if window else 0.0,
                            f"{tag}_device_miops": median(e["device_miops"] for e in emu),
                            f"{tag}_inflight_mean": median(e["inflight"]["mean"] for e in emu),
                            f"{tag}_emu_warp_busy": median(e["warp_busy_fraction"]["mean"] for e in emu)})
        for f in factors:
            if f"x{f}_cold_ms" in row and "x1_cold_ms" in row:
                row[f"x{f}_cold_speedup"] = row["x1_cold_ms"] / row[f"x{f}_cold_ms"]
                row[f"x{f}_warm_speedup"] = row["x1_warm_ms"] / row[f"x{f}_warm_ms"]
            if f"x{f}_cold_ms" in row and "direct_cold_ms" in row:
                row[f"x{f}_cold_vs_direct"] = row[f"x{f}_cold_ms"] / row["direct_cold_ms"]
                row[f"x{f}_warm_vs_direct"] = row[f"x{f}_warm_ms"] / row["direct_warm_ms"]
        rows.append(row)
    return rows


def ms(v):
    return f"{v:,.1f}" if v >= 100 else f"{v:.2f}" if v >= 1 else f"{v:.3f}"


def tables(rows, manifest, factors, partial):
    passes = manifest["options"]["passes"]
    lines = ["# A100 scaled input tiers: 수치", "",
             f"`run_scaled_tiers.py`의 `{manifest['run']}`. BaM cache 4 GiB, Optane envelope ×1·2·4·8, "
             f"설정마다 독립 실행 {manifest['options']['repeats']}회, 실행마다 {passes} passes. Cold는 pass 0, warm은 "
             "pass 1 이후의 median이고, 표의 값은 반복 실행의 median이다. 시간은 ms, speedup은 ×1 시간 / 해당 설정 시간.",
             "" if not partial else "\n**진행 중인 campaign의 부분 집계다.**", ""]
    if manifest.get("replaced"):
        lines += ["다른 run의 값으로 바꾼 case: " + ", ".join(f"`{k}` (`{v}`)" for k, v in sorted(
            manifest["replaced"].items())) + ".", ""]
    reduced = manifest.get("reduced", {})
    if reduced:
        lines += ["첫 반복(direct와 BaM ×1·2·4·8 한 번씩)이 기준 시간을 넘어 1회만 잰 variant: " +
                  ", ".join(f"`{k}` ({v['first_repetition_s'] / 60:.0f}분 > {v['threshold_s'] / 60:.0f}분)"
                            for k, v in sorted(reduced.items())) + ".", ""]
    for tier in manifest["options"]["tiers"]:
        tr = [r for r in rows if r["tier"] == tier]
        if not tr:
            continue
        label = lambda r: f"{r['case']} / {r['variant']}"  # noqa: E731
        lines += [f"## {tier}", "", "### 크기", "",
                  markdown_table(["case / variant", "storage GiB", "cache 대비", "GPU peak GiB (direct / BaM)",
                                  "SSD 읽기 GiB/실행 (×1)", "note"],
                                 [[label(r), f"{r['storage_bytes'] / GIB:.2f}", f"{r['cache_ratio']:.2f}×",
                                   f"{r.get('direct_gpu_peak_mib', 0) / 1024:.1f} / "
                                   f"{max(r.get(f'x{f}_gpu_peak_mib', 0) for f in factors) / 1024:.1f}",
                                   f"{r.get('x1_ssd_bytes', 0) / GIB:.2f}", r["note"]] for r in tr]), ""]
        for kind in ("cold", "warm"):
            lines += [f"### {kind}", "",
                      markdown_table(["case / variant", "direct"] + [f"BaM ×{f}" for f in factors] +
                                     [f"×{factors[-1]} speedup", f"BaM ×{factors[-1]} / direct"],
                                     [[label(r), ms(r[f"direct_{kind}_ms"])] +
                                      [ms(r[f"x{f}_{kind}_ms"]) for f in factors] +
                                      [f"{r.get(f'x{factors[-1]}_{kind}_speedup', float('nan')):.2f}×",
                                       f"{r.get(f'x{factors[-1]}_{kind}_vs_direct', float('nan')):.2f}×"]
                                      for r in tr if all(f"x{f}_{kind}_ms" in r for f in factors) and
                                      f"direct_{kind}_ms" in r]), ""]
        env = {f: envelope("optane", f)["bandwidth_GBps"] for f in factors}
        lines += ["### emulated SSD 처리량", "",
                  "실행 하나의 SSD 읽기 bytes / emulator가 명령을 처리한 구간(첫 fetch–마지막 completion). 설정 bandwidth: " +
                  ", ".join(f"×{f} {env[f]:.1f} GB/s" for f in factors) + ".", "",
                  markdown_table(["case / variant"] + [f"×{f} GB/s" for f in factors] +
                                 ["×1 명령 수", f"in-flight 평균 ×1 / ×{factors[-1]}",
                                  f"emulator warp busy ×{factors[-1]}"],
                                 [[label(r)] + [f"{r.get(f'x{f}_ssd_GBps', 0):.2f}" for f in factors] +
                                  [f"{r.get('x1_commands', 0):,.0f}",
                                   f"{r.get('x1_inflight_mean', 0):,.0f} / {r.get(f'x{factors[-1]}_inflight_mean', 0):,.0f}",
                                   f"{r.get(f'x{factors[-1]}_emu_warp_busy', 0):.2f}"]
                                  for r in tr]), ""]
    return "\n".join(lines)


TIER_COLORS = {"small": "#86b6ef", "middle": "#3987e5", "large": "#1c5cab", "xlarge": "#0d366b"}  # ordinal ramp


def quartiles(values):
    v = sorted(values)
    q = lambda f: v[min(len(v) - 1, max(0, round(f * (len(v) - 1))))]  # noqa: E731
    return q(0.25), median(v), q(0.75)


def plot(rows, factors, out):
    """Two panels over the SSD factor: BaM's cold-pass speedup and the emulated SSD's throughput, per tier the
    median over variants with the interquartile band (each variant weighs the same)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ink, ink2, muted, grid, axis, surface = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7", "#fcfcfb"
    tiers = [t for t in TIER_COLORS if any(r["tier"] == t for r in rows)]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4), facecolor=surface)
    panels = (("cold_speedup", "BaM cold-pass speedup over SSD x1", "speedup (x1 time / time)"),
              ("ssd_GBps", "Emulated SSD throughput while busy", "GB/s"))
    for ax, (key, title, ylabel) in zip(axes, panels):
        ax.set_facecolor(surface)
        placed = []  # log2 heights of the end labels so far: a label too close to one is left to the legend
        for t in tiers:
            tr = [r for r in rows if r["tier"] == t]
            pts = [(f, quartiles([r[f"x{f}_{key}"] for r in tr if f"x{f}_{key}" in r])) for f in factors
                   if any(f"x{f}_{key}" in r for r in tr)]
            if not pts:
                continue
            xs = [f for f, _ in pts]
            lo, mid, hi = ([q[i] for _, q in pts] for i in range(3))
            ax.fill_between(xs, lo, hi, color=TIER_COLORS[t], alpha=0.14, linewidth=0)
            ax.plot(xs, mid, color=TIER_COLORS[t], lw=2, solid_capstyle="round", marker="o", ms=7,
                    mec=surface, mew=2, label=f"{t} ({len(tr)} variants)")
            if all(abs(math.log2(mid[-1]) - y) > 0.12 for y in placed):
                ax.annotate(t, (xs[-1], mid[-1]), xytext=(8, 0), textcoords="offset points", va="center",
                            fontsize=8.5, color=ink2)
                placed.append(math.log2(mid[-1]))
        if key == "cold_speedup":
            ideal = [envelope("optane", f)["actual_bandwidth_factor"] for f in factors]
            ax.plot(factors, ideal, color=muted, lw=1, ls=(0, (4, 3)), label="configured bandwidth factor")
        else:
            ax.plot(factors, [envelope("optane", f)["bandwidth_GBps"] for f in factors], color=muted, lw=1,
                    ls=(0, (4, 3)), label="configured bandwidth")
        ax.set_xscale("log", base=2)
        ax.set_yscale("log", base=2)
        ax.set_xticks(factors, [f"x{f}" for f in factors])
        lo, hi = ax.get_ylim()
        ticks = [v for v in (0.5, 1, 2, 4, 8, 16, 32, 64, 128) if lo <= v <= hi]
        ax.set_yticks(ticks, [f"{v:g}x" if key == "cold_speedup" else f"{v:g}" for v in ticks])
        ax.minorticks_off()
        ax.set_xlim(factors[0] / 1.15, factors[-1] * 1.45)
        ax.set_title(title, fontsize=10.5, color=ink, loc="left")
        ax.set_xlabel("SSD bandwidth and IOPS setting", fontsize=9, color=ink2)
        ax.set_ylabel(ylabel, fontsize=9, color=ink2)
        ax.grid(color=grid, lw=0.8)
        ax.tick_params(colors=muted, labelcolor=ink2, labelsize=8.5)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color(axis)
        ax.legend(fontsize=8, frameon=False, labelcolor=ink2, loc="upper left")
    fig.text(0.01, 0.01, "A100 80GB, emulated Optane envelope (11 us latency), 4 GiB BaM cache; line = median over "
             "variants, band = interquartile range. SSD data stays in GPU memory (no PCIe).", fontsize=7.5,
             color=muted)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    for ext in ("png", "svg"):
        fig.savefig(out / f"scaled_tiers.{ext}", dpi=160, facecolor=surface)
    svg = out / "scaled_tiers.svg"
    svg.write_text("\n".join(line.rstrip() for line in svg.read_text().splitlines()) + "\n")
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("snapshot", type=Path, nargs="+",
                   help="snapshots of one GPU and run options; a later one's (tier, case) replaces an earlier one's "
                        "(a rerun after a failure)")
    p.add_argument("--out", type=Path, help="directory for the CSVs, TABLES.ko.md and summary.json (default: the "
                                              "first snapshot)")
    p.add_argument("--partial", action="store_true", help="summarize a campaign that has not finished")
    p.add_argument("--plot", action="store_true", help="also scaled_tiers.{png,svg} (needs matplotlib)")
    a = p.parse_args()
    out = a.out or a.snapshot[0]
    loaded = [(root, load(root / "manifest.json")) for root in a.snapshot]
    rows, manifests, replaced, per_run = [], [], {}, []
    for i, (root, manifest) in enumerate(loaded):
        later = set().union(*(covered(r, m) for r, m in loaded[i + 1:]))
        superseded = covered(root, manifest) & later
        if not a.partial:  # a failed campaign counts when every failure was measured again later
            open_ = [f["run"] for f in manifest.get("failures", [])
                     if not any(f["run"].startswith(f"{t}_{c}_") for t, c in superseded)]
            require(manifest["status"] == "PASS" or (manifest["status"] == "FAIL" and not open_),
                    f"{root}: campaign status {manifest['status']}, failures {open_}")
        if manifests:
            first = manifests[0]
            require(manifest["gpu_uuid"] == first["gpu_uuid"] and
                    all(manifest["options"][k] == first["options"][k] for k in ("repeats", "passes", "factors")),
                    f"{root}: another GPU or run options than {a.snapshot[0]}")
        groups, inputs = runs(root, manifest, a.partial, superseded)
        rows += summarize(groups, inputs, manifest["options"]["factors"])
        per_run += run_rows(groups, manifest["run"])
        manifests.append(manifest)
        replaced.update({f"{t}/{c}": manifest["run"] for t, c in covered(root, manifest)
                         if any((t, c) in covered(r, m) for r, m in loaded[:i])})
    require(rows, "no finished runs")
    order = {t: i for i, t in enumerate(("small", "tiny", "middle", "large", "xlarge"))}
    rows.sort(key=lambda r: (order[r["tier"]], r["case"], r["variant"]))
    manifest = dict(manifests[0], run=", ".join(m["run"] for m in manifests), replaced=replaced,
                    reduced={k: v for m in manifests for k, v in m.get("reduced", {}).items()})
    manifest["options"] = dict(manifest["options"], tiers=sorted({r["tier"] for r in rows}, key=order.get))
    factors = manifest["options"]["factors"]
    out.mkdir(parents=True, exist_ok=True)
    keys = list(dict.fromkeys(k for r in rows for k in r))
    csv_file(out / "scaled_tiers.csv", [{k: r.get(k, "") for k in keys} for r in rows])
    csv_file(out / "runs.csv", per_run)
    summary = {"runs": [m["run"] for m in manifests], "status": [m["status"] for m in manifests],
               "partial": a.partial, "gpu_uuid": manifest["gpu_uuid"],
               "binary_sha256": {m["run"]: m["build"]["binary_sha256"] for m in manifests},
               "replaced_by_later_run": replaced, "repeats": manifest["options"]["repeats"],
               "passes": manifest["options"]["passes"], "tiers": {}}
    for tier in manifest["options"]["tiers"]:
        tr = [r for r in rows if r["tier"] == tier]
        if not tr:
            continue
        s = {"variants": len(tr), "storage_GiB": [round(min(r["storage_bytes"] for r in tr) / GIB, 2),
                                                 round(max(r["storage_bytes"] for r in tr) / GIB, 2)]}
        for f in factors[1:]:
            for kind in ("cold", "warm"):
                vals = [r[f"x{f}_{kind}_speedup"] for r in tr if f"x{f}_{kind}_speedup" in r]
                if vals:
                    s[f"x{f}_{kind}_speedup_median"] = median(vals)
        for f in factors:
            for kind in ("cold", "warm"):
                vals = [r[f"x{f}_{kind}_vs_direct"] for r in tr if f"x{f}_{kind}_vs_direct" in r]
                if vals:
                    s[f"x{f}_{kind}_vs_direct_median"] = median(vals)
        summary["tiers"][tier] = s
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    (out / "TABLES.ko.md").write_text(tables(rows, manifest, factors, a.partial))
    if a.plot:
        plot(rows, factors, out)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
