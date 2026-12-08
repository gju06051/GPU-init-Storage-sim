#!/usr/bin/env python3
"""Validate and summarize the existing-emulator SSD bandwidth+IOPS sweep."""
import argparse
import json
import math
from pathlib import Path
from statistics import median

from analyze_memory_resident import csv_file, load, markdown_table, require


def check_service(emu, envelope):
    for key in ("ps_per_cmd", "ps_per_byte", "latency_ns", "lat_model"):
        require(emu[key] == envelope[key], f"unexpected service field {key}")
    for key in ("ps_per_cmd", "ps_per_byte", "latency_ns"):
        require(emu["write_" + key] == envelope[key], f"unexpected write service field {key}")


def timed_phases(record):
    """Preserve every printed timed run. Only cache/pattern explicitly label passes."""
    out = {}
    for i, run in enumerate(record["metrics"]["runs"]):
        if "ms" in run:
            ms = run["ms"]
        elif "us" in run:
            ms = run["us"] / 1000
        elif "elapsed_us" in run:
            ms = run["elapsed_us"] / 1000
        else:
            continue
        if "itr" in run:
            name = f"itr{run['itr']}"
        elif "pass" in run:
            name = f"p{run['pass']}"
        elif "step" in run:
            name = f"step{run['step']}"
        else:
            name = f"run{run.get('run', i)}"
        require(name not in out, f"duplicate phase {name}")
        require(math.isfinite(ms) and ms > 0, f"invalid time {name}")
        out[name] = ms
    require(out, f"no timed phases: {record['name']}")
    return out


def frameworks(root, manifest):
    count = manifest["options"]["repeats"]
    passes = manifest["options"]["passes"]
    expected = {(r["case"], r["variant"]) for r in load(root / "framework_inputs.json")}
    all_runs = {}
    for factor in manifest["factors"]:
        for rep in range(1, count + 1):
            records = load(root / "framework" / f"r{rep}_x{factor}.json")
            index = {(r["case"], r["variant"]): r for r in records}
            require(len(index) == len(records) and set(index) == expected, "missing/duplicate framework rows")
            for key, row in index.items():
                r = row["record"]
                require(row["status"] == "PASS" and row["factor"] == factor and row["rep"] == rep,
                        f"bad framework result {key}")
                require(r["mode"] == "bam" and (r["block"], r["max_blocks"], r["page"], r["cache"],
                        r["queues"], r["qdepth"], r["ctrls"]) == (128, 424, 4096, 67108864, 16, 1024, 1),
                        "changed launch or cache configuration")
                require(r["env"]["CUDA_VISIBLE_DEVICES"] == manifest["gpu_uuid"], "wrong framework GPU")
                require(len(r["pass_ms"]) == passes and all(math.isfinite(t) and t > 0 for t in r["pass_ms"]), "bad pass times")
                check_service(r["emu"], manifest["envelopes"]["optane"][str(factor)])
            all_runs[factor, rep] = index
    rows = []
    for case, variant in sorted(expected):
        for factor in manifest["factors"]:
            cold, warm = [], []
            for rep in range(1, count + 1):
                samples = all_runs[factor, rep][case, variant]["record"]["pass_ms"]
                cold.append(samples[0])
                warm.append(median(samples[1:]))
            base_cold = median(all_runs[1, rep][case, variant]["record"]["pass_ms"][0] for rep in range(1, count + 1))
            base_warm = median(median(all_runs[1, rep][case, variant]["record"]["pass_ms"][1:]) for rep in range(1, count + 1))
            rows.append({"case": case, "variant": variant, "nominal_factor": factor,
                         "actual_bandwidth_factor": manifest["envelopes"]["optane"][str(factor)]["actual_bandwidth_factor"],
                         "cold_ms": median(cold), "cold_run_min_ms": min(cold), "cold_run_max_ms": max(cold),
                         "warm_ms": median(warm), "warm_run_min_ms": min(warm), "warm_run_max_ms": max(warm),
                         "cold_speedup": base_cold / median(cold), "warm_speedup": base_warm / median(warm),
                         **{f"r{i}_cold_ms": t for i, t in enumerate(cold, 1)},
                         **{f"r{i}_warm_ms": t for i, t in enumerate(warm, 1)}})
    return rows


def bam(root, manifest):
    count = manifest["options"]["repeats"]
    expected = {r["name"] for r in load(root / "bam_plan.json")}
    builds = load(root / "bam_builds.json")
    all_runs = {}
    signatures = {}
    for factor in manifest["factors"]:
        for rep in range(1, count + 1):
            records = load(root / "bam" / f"r{rep}_x{factor}.json")
            index = {r["name"]: r for r in records}
            require(set(index) == expected and len(index) == len(records), "missing/duplicate BaM rows")
            for name, record in index.items():
                require(record["verdict"] in ("VERIFIED", "RAN") and record["rc"] == 0 and not record["timed_out"], f"bad BaM row {name}")
                check_service(record["emu"], manifest["envelopes"][record["ssd"]][str(factor)])
                require(record["binary_sha256"] == builds[record["bench"]]["sha256"], f"unexpected BaM binary: {name}")
                signature = (record["binary_sha256"], record["ssd"], record["backing"], record["verdict"],
                             json.dumps(record["inputs"], sort_keys=True))
                require(signature == signatures.setdefault(name, signature), f"changed binary/profile/checks: {name}")
            all_runs[factor, rep] = index
    rows, primary = [], []
    for name in sorted(expected):
        phases = [timed_phases(all_runs[1, rep][name]) for rep in range(1, count + 1)]
        keys = list(phases[0])
        for factor in manifest["factors"]:
            scaled = [timed_phases(all_runs[factor, rep][name]) for rep in range(1, count + 1)]
            require(all(list(p) == keys for p in phases + scaled), f"changed phases: {name}")
            record = all_runs[factor, 1][name]
            for key in keys:
                values = [p[key] for p in scaled]
                row = {"name": name, "bench": record["bench"], "ssd": record["ssd"], "verdict": record["verdict"],
                       "phase": key, "nominal_factor": factor, "median_ms": median(values),
                       "run_min_ms": min(values), "run_max_ms": max(values),
                       "speedup": median(p[key] for p in phases) / median(values),
                       **{f"r{i}_ms": value for i, value in enumerate(values, 1)}}
                rows.append(row)
                if key == keys[0]:
                    primary.append(row)
    return primary, rows


def plot_scaling(root, framework, primary):
    """Show the workload distribution, without treating unlike rows as throughput."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator

    fig, axes = plt.subplots(1, 3, figsize=(12, 4.3), sharey=True)
    panels = ((framework, "cold_speedup", "Framework cold (47 variants)"),
              (framework, "warm_speedup", "Framework warm (47 variants)"),
              (primary, "speedup", "BaM first timed run (40 rows)"))
    for ax, (rows, key, title) in zip(axes, panels):
        for factor, color in ((2, "#2274a5"), (4, "#b45f06"), (8, "#227444")):
            values = sorted(r[key] for r in rows if r["nominal_factor"] == factor)
            ax.step(values, [100 * (i + 1) / len(values) for i in range(len(values))],
                    where="post", color=color, label=f"SSD {factor}x: median {median(values):.2f}x")
        ax.axvline(1, color="#6b7280", lw=1, ls="--")
        ax.xaxis.set_major_locator(MaxNLocator(nbins=5))
        ax.set_title(title, fontsize=10)
        ax.set_xlabel("Speedup: baseline time / scaled time")
        ax.grid(alpha=0.18)
        ax.legend(fontsize=8, loc="lower right")
    axes[0].set_ylabel("Share of workloads at or below speedup (%)")
    fig.suptitle("A100: SSD bandwidth + IOPS scaling with fixed latency", x=0.06, ha="left", fontsize=13)
    fig.text(0.06, 0.015, "Three independent processes per setting; ratio of medians. Each workload has equal weight.\n"
             "Existing emulator and PCIe behavior retained. Actual bandwidth factors differ slightly due to integer ps/B settings.",
             fontsize=8, color="#4b5563")
    fig.tight_layout(rect=(0, 0.09, 1, 0.95))
    for ext in ("png", "svg"):
        fig.savefig(root / f"speedup_distributions.{ext}", dpi=160)
    svg = root / "speedup_distributions.svg"
    svg.write_text("\n".join(line.rstrip() for line in svg.read_text().splitlines()) + "\n")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("snapshot", type=Path)
    parser.add_argument("--plot", action="store_true", help="export PNG/SVG distributions (requires matplotlib)")
    args = parser.parse_args()
    root = args.snapshot
    manifest = load(root / "manifest.json")
    require(manifest["status"] == "PASS", "campaign incomplete or failed")
    fw = frameworks(root, manifest)
    primary, phases = bam(root, manifest)
    csv_file(root / "framework_scaling.csv", fw)
    csv_file(root / "bam_scaling.csv", primary)
    csv_file(root / "bam_phases.csv", phases)
    summary = {"framework_variants": manifest["framework_count"], "bam_rows": manifest["bam_count"],
               "repeats": manifest["options"]["repeats"], "factors": {}}
    for factor in manifest["factors"]:
        frows = [r for r in fw if r["nominal_factor"] == factor]
        brows = [r for r in primary if r["nominal_factor"] == factor]
        summary["factors"][str(factor)] = {"framework_cold_speedup_median": median(r["cold_speedup"] for r in frows),
                                           "framework_warm_speedup_median": median(r["warm_speedup"] for r in frows),
                                           "bam_primary_speedup_median": median(r["speedup"] for r in brows)}
    (root / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    fidx = {(r["case"], r["variant"], r["nominal_factor"]): r for r in fw}
    bidx = {(r["name"], r["nominal_factor"]): r for r in primary}
    lines = ["# A100 SSD bandwidth + IOPS scaling 수치", "", "기존 emulator와 PCIe 설정 그대로. "
             "[측정 조건과 해석](../../a100_ssd_scaling_20261014.md). 시간은 ms, 배율은 1× 시간 / 해당 설정 시간.",
             "", "## Framework: cold", "",
             markdown_table(["case / variant", "1× ms", "2× ms / speedup", "4× ms / speedup", "8× ms / speedup"],
                            [[f"{c} / {v}", f"{fidx[c,v,1]['cold_ms']:.5f}"] +
                             [f"{fidx[c,v,f]['cold_ms']:.5f} / {fidx[c,v,f]['cold_speedup']:.2f}×" for f in (2,4,8)]
                             for c,v in sorted({(r['case'],r['variant']) for r in fw})]),
             "", "## Framework: warm", "",
             markdown_table(["case / variant", "1× ms", "2× ms / speedup", "4× ms / speedup", "8× ms / speedup"],
                            [[f"{c} / {v}", f"{fidx[c,v,1]['warm_ms']:.5f}"] +
                             [f"{fidx[c,v,f]['warm_ms']:.5f} / {fidx[c,v,f]['warm_speedup']:.2f}×" for f in (2,4,8)]
                             for c,v in sorted({(r['case'],r['variant']) for r in fw})]),
             "", "## BaM suite + artifact: 각 명령의 첫 timed run", "",
             "`VERIFIED`는 runner의 결과 검사를 통과, `RAN`은 실행/프로토콜 검사를 통과했으나 결과 oracle이 없는 행이다. "
             "cold/warm을 섞어 평균내지 않는다. 나머지 in-process pass는 bam_phases.csv와 원자료에 있다.", "",
             markdown_table(["row / phase", "check", "1× ms", "2× ms / speedup", "4× ms / speedup", "8× ms / speedup"],
                            [[f"{n} / {bidx[n,1]['phase']}", bidx[n,1]['verdict'], f"{bidx[n,1]['median_ms']:.5f}"] +
                             [f"{bidx[n,f]['median_ms']:.5f} / {bidx[n,f]['speedup']:.2f}×" for f in (2,4,8)]
                             for n in sorted({r['name'] for r in primary})]), ""]
    (root / "TABLES.ko.md").write_text("\n".join(lines))
    if args.plot:
        plot_scaling(root, fw, primary)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
