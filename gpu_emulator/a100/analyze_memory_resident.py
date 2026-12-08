#!/usr/bin/env python3
"""Validate a run_memory_resident snapshot; export CSVs and Korean Markdown tables.

The only speed ratios are paired BaM/direct ports. Native framework API times
are listed separately because algorithms and timing boundaries differ.
"""
import argparse
import csv
import json
import math
from pathlib import Path
from statistics import median


def load(path):
    return json.loads(path.read_text())


def require(ok, message):
    if not ok:
        raise ValueError(message)


def repeated_timings(record):
    """Use canonical timing fields, avoiding the duplicate engine timing objects."""
    out = {}

    def walk(value, path):
        if not isinstance(value, dict):
            return
        if "median" in value and "repeats" in value:
            out[path] = value
        else:
            for key, child in value.items():
                walk(child, f"{path}.{key}" if path else key)
    walk(record.get("timing", {}), "timing")
    for i, row in enumerate(record.get("rows", [])):
        name = row.get("input", str(i))
        walk(row.get("timing", {}), f"rows[{name}].timing")
    return out


def native_scope(case, timing, record):
    n = int(case[:2])
    if n == 11:
        return "gpu_index_host_queries", "GPU index 상주; query H2D + search + 결과 D2H 포함"
    if n == 14:
        if timing.endswith("read_csv_file"):
            return "host_file_page_cache", "방금 쓴 CSV의 OS page-cache read + H2D + parse"
        return "host_memory_input", "host BytesIO CSV + H2D + GPU parse"
    if n == 22:
        engine = timing.split(".")[-1]
        if engine == "pandas_cpu":
            return "cpu_reference", "CPU pandas 기준값; GPU 성능에 포함하지 않음"
        if engine == "spark_rapids":
            return "host_file_page_cache", "Spark SQL planning + page-cache Parquet scan + GPU + collect"
        if engine == "polars_gpu":
            return "host_memory_input", "host LazyFrame → GPU copy/IR/실행 → host 결과"
        workers = record["engines"][engine]["details"]["workers"]
        return "gpu_resident_distributed_api", f"{workers} GPU worker에 persist; graph/scheduler/compute/결과 회수 포함"
    if n == 24:
        return "host_memory_input", "DALI host external_source H2D + resize + normalize + pipeline 비용"
    return "gpu_resident_api", "GPU 입력/구조 준비 후 framework API; Python/launch/allocation/sync 포함"


def port_rows(root, manifest):
    rows = []
    count = manifest["options"]["repeats"]
    passes = manifest["options"]["passes"]
    for case in manifest["cases"]:
        records = [load(root / "port" / f"r{r}" / f"{case}.json") for r in range(1, count + 1)]
        by_run = []
        for record in records:
            require(record["status"] == "PASS", f"failed port case: {case}")
            require(record["gpu_uuid"] == manifest["gpu_uuid"], f"wrong GPU: {case}")
            require(record["build"]["binary_sha256"] == manifest["build"]["binary_sha256"], f"different build: {case}")
            require(record["bundles"] == records[0]["bundles"], f"different inputs: {case}")
            opts = record["options"]
            require((opts["grid_sms"], opts["block"], opts["passes"], opts["page"], opts["cache"],
                     opts["queues"], opts["qdepth"], opts["emu_sms"], opts["ssd"]) ==
                    (106, 128, passes, 4096, 64 << 20, 16, 1024, 2, "optane"), f"different options: {case}")
            index = {(row["variant"], row["mode"]): row for row in record["rows"]}
            expected = {(v, m) for v in manifest["variants"][case] for m in ("bam", "direct")}
            require(set(index) == expected and len(index) == len(record["rows"]), f"missing/duplicate port rows: {case}")
            for key, row in index.items():
                require(row["status"] == "PASS" and row["returncode"] == 0, f"failed port row: {case}/{key}")
                require(len(row["pass_ms"]) == passes and all(math.isfinite(t) and t > 0 for t in row["pass_ms"]),
                        f"invalid timings: {case}/{key}")
                require(row["launch"]["max_blocks"] == 424 and row["launch"]["block"] == 128,
                        f"different launch cap: {case}/{key}")
                require(key[1] != "direct" or "emu" not in row, f"emulator in direct: {case}/{key}")
            by_run.append(index)
        for variant in manifest["variants"][case]:
            meta = records[0]["bundles"][variant]
            result = {"case": case, "variant": variant, "process_repeats": count, "warm_passes_per_process": passes - 1,
                      "storage_payload_bytes": sum(v["bytes"] for v in meta["layout"].values()),
                      "image_bytes_with_padding": meta["params"]["image_bytes"], "image_sha256": meta["image_sha256"]}
            for mode in ("direct", "bam"):
                first = [r[(variant, mode)]["pass_ms"][0] * 1000 for r in by_run]
                warm = [median(r[(variant, mode)]["pass_ms"][1:]) * 1000 for r in by_run]
                result.update({f"{mode}_first_us": median(first), f"{mode}_warm_us": median(warm),
                               f"{mode}_warm_run_min_us": min(warm), f"{mode}_warm_run_max_us": max(warm)})
                for i, value in enumerate(warm, 1):
                    result[f"{mode}_r{i}_warm_us"] = value
            result["bam_warm_over_direct"] = result["bam_warm_us"] / result["direct_warm_us"]
            result["bam_cold_over_direct"] = result["bam_first_us"] / result["direct_warm_us"]
            rows.append(result)
    return rows


def native_rows(root, manifest):
    rows, phases = [], []
    count = manifest["options"]["repeats"]
    for case in manifest["cases"]:
        records = [load(root / "native" / f"r{r}" / f"{case}.json") for r in range(1, count + 1)]
        timings = [repeated_timings(r) for r in records]
        for i, record in enumerate(records, 1):
            require(record["status"] == "PASS", f"failed native: {case}/r{i}")
            require(record.get("config") == records[0].get("config") and
                    record.get("inputs") == records[0].get("inputs"), f"different native inputs/config: {case}")
            require(set(timings[i - 1]) == set(timings[0]) and timings[0], f"different native timings: {case}")
            # Native runners record the selected physical device under environment.gpu.
            require(record["environment"]["gpu"]["uuid"] == manifest["gpu_uuid"], f"wrong native GPU: {case}")
            for phase, value in record.get("phases_ms", {}).items():
                phases.append({"case": case, "run": i, "phase": phase, "ms": value})
        for key in timings[0]:
            cells = [t[key] for t in timings]
            for cell in cells:
                require(cell["unit"] == "ms" and len(cell["samples"]) == cell["repeats"], f"bad sample count: {case}/{key}")
                require(all(math.isfinite(s) and s > 0 for s in cell["samples"]), f"invalid samples: {case}/{key}")
                require(abs(median(cell["samples"]) - cell["median"]) <= 0.000011, f"bad median: {case}/{key}")
            require(len({(c["clock"], c["warmup"], c["repeats"]) for c in cells}) == 1, f"different timing protocol: {case}/{key}")
            values = [c["median"] for c in cells]
            scope, note = native_scope(case, key, records[0])
            result = {"case": case, "timing": key, "scope": scope, "scope_note": note, "clock": cells[0]["clock"],
                      "process_repeats": count, "warmup": cells[0]["warmup"], "samples_per_process": cells[0]["repeats"],
                      "median_ms": median(values), "run_min_ms": min(values), "run_max_ms": max(values)}
            result.update({f"r{i}_median_ms": value for i, value in enumerate(values, 1)})
            rows.append(result)
    return rows, phases


def csv_file(path, rows):
    with path.open("w", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def markdown_table(headers, rows):
    def cell(value):
        return str(value).replace("|", "\\|").replace("\n", " ")
    return "\n".join(["| " + " | ".join(map(cell, headers)) + " |",
                      "| " + " | ".join(["---"] * len(headers)) + " |"] +
                     ["| " + " | ".join(map(cell, row)) + " |" for row in rows])


def plot_ports(root, rows):
    """Optional standalone scientific figure; the CSV-only path uses stdlib."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import ScalarFormatter

    fig, ax = plt.subplots(figsize=(9, 12))
    for y, row in enumerate(rows):
        ratio = row["bam_warm_over_direct"]
        paired = [row[f"bam_r{i}_warm_us"] / row[f"direct_r{i}_warm_us"]
                  for i in range(1, row["process_repeats"] + 1)]
        ax.plot([min(paired), max(paired)], [y, y], color="#6386a4", lw=1.5)
        ax.scatter([ratio], [y], color="#175a87", s=20, zorder=3)
        ax.annotate(f"{ratio:.2f}", (max(paired), y), xytext=(5, 0), textcoords="offset points",
                    va="center", fontsize=7, color="#374151")
    ax.set_yticks(range(len(rows)), [f"{r['case'][:2]}  {r['variant']}" for r in rows], fontsize=8)
    ax.invert_yaxis()
    ax.set_xscale("log")
    ax.set_xlim(0.6, max(r["bam_warm_over_direct"] for r in rows) * 1.7)
    ax.set_xticks([1, 2, 5, 10, 20, 50, 100, 200])
    ax.xaxis.set_major_formatter(ScalarFormatter())
    ax.axvline(1, color="#6b7280", lw=1, ls="--")
    ax.grid(axis="x", which="major", alpha=0.18)
    ax.set_xlabel("BaM warm time / direct warm time (log scale)")
    ax.set_title("A100: same CUDA workload, BaM vs resident GPU memory", loc="left", fontsize=12, pad=14)
    fig.text(0.03, 0.015, "2026-10-14 | 47 fixture variants | BaM statistics counters disabled\n"
             "Dots: ratio of process medians. Lines: min-max paired ratios across three processes; not confidence intervals.\n"
             "CUDA-event workload spans include launch gaps and resets. Native framework API times are reported separately.",
             fontsize=8, color="#4b5563")
    fig.tight_layout(rect=(0, 0.065, 1, 1))
    for ext in ("png", "svg"):
        fig.savefig(root / f"port_warm_ratios.{ext}", dpi=160)
    svg = root / "port_warm_ratios.svg"
    svg.write_text("\n".join(line.rstrip() for line in svg.read_text().splitlines()) + "\n")
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("snapshot", type=Path)
    p.add_argument("--plot", action="store_true", help="also export PNG/SVG (requires matplotlib)")
    args = p.parse_args()
    root = args.snapshot
    manifest = load(root / "manifest.json")
    require(manifest["status"] == "PASS", "campaign incomplete or failed")
    ports = port_rows(root, manifest)
    native, phases = native_rows(root, manifest)
    csv_file(root / "port_comparison.csv", ports)
    csv_file(root / "native_timings.csv", native)
    csv_file(root / "native_phases.csv", phases)
    summary = {"cases": len(manifest["cases"]), "port_variants": len(ports), "native_timings_including_cpu_reference": len(native),
               "native_gpu_api_timings": sum(r["scope"] != "cpu_reference" for r in native),
               "native_gpu_resident_input_timings": sum(r["scope"] in ("gpu_resident_api", "gpu_resident_distributed_api") for r in native),
               "repeats": manifest["options"]["repeats"],
               "port_warm_bam_over_direct_median": median(r["bam_warm_over_direct"] for r in ports),
               "port_warm_bam_over_direct_min": min(r["bam_warm_over_direct"] for r in ports),
               "port_warm_bam_over_direct_max": max(r["bam_warm_over_direct"] for r in ports),
               "port_cold_bam_over_direct_median": median(r["bam_cold_over_direct"] for r in ports),
               "direct_warm_run_spread_median": median(r["direct_warm_run_max_us"] / r["direct_warm_run_min_us"] for r in ports),
               "native_run_spread_median": median(r["run_max_ms"] / r["run_min_ms"] for r in native)}
    (root / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    count, passes = manifest["options"]["repeats"], manifest["options"]["passes"]
    lines = ["# A100 메모리 상주 측정 수치", "", "생성: `gpu_emulator/a100/analyze_memory_resident.py`. 단위와 범위는 "
             "[측정 보고서](../../a100_memory_resident_20261014.md) 참고.",
             "", "## 같은 port: direct vs BaM+emulator", "",
             f"각 프로세스의 pass 1–{passes - 1} median을 구한 뒤 {count}개 프로세스 median. 범위는 프로세스별 warm median의 min–max. "
             "cold는 각 프로세스의 BaM pass 0 median. 배율은 BaM 시간 / direct warm 시간.", "",
             markdown_table(["case / variant", "storage KiB", "direct warm µs", "direct 범위 µs", "BaM warm µs", "BaM cold µs", "warm 배율"],
                            [[f"{r['case']} / {r['variant']}", f"{r['storage_payload_bytes']/1024:.1f}", f"{r['direct_warm_us']:.3f}",
                              f"{r['direct_warm_run_min_us']:.3f}–{r['direct_warm_run_max_us']:.3f}", f"{r['bam_warm_us']:.3f}",
                              f"{r['bam_first_us']:.3f}", f"{r['bam_warm_over_direct']:.2f}×"] for r in ports]),
             "", "## 원래 framework API", "", f"단위 ms. 각 API의 warmup/반복 횟수는 native_timings.csv에 기록. 프로세스별 median을 구한 뒤 {count}개 프로세스 median. "
             "원래 framework와 port는 알고리즘·범위가 달라 일괄 속도 배율을 만들지 않습니다. `cpu_reference`는 CPU 기준값입니다.", "",
             markdown_table(["case", "API timing", "median ms", "run 범위 ms", "입력/실행 범위"],
                            [[r['case'], r['timing'], f"{r['median_ms']:.5f}", f"{r['run_min_ms']:.5f}–{r['run_max_ms']:.5f}",
                              r['scope_note']] for r in native]), ""]
    (root / "TABLES.ko.md").write_text("\n".join(lines))
    if args.plot:
        plot_ports(root, ports)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
