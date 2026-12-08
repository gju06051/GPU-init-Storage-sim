#!/usr/bin/env python3
"""Run every BaM artifact benchmark on the simulator (bounded parallel) and report.

The 14 benchmark programs of github.com/ZaidQureshi/bam/tree/master/benchmarks
(byte-identical to the vendored third_party/bam copy) run unmodified through the
bam_compat shim. This campaign covers each of them at least once and, where an
artifact-evaluation log exists, at an artifact-shaped configuration that
compare_bam_artifact_run.py can put next to the log:

* raw-queue benchmarks with the real binaries at 1/16 of the artifact's
  thread count on the 108-SM A100 config (block Optane x1, Samsung x1 / x2;
  an iodepth-block depth ladder);
* cache / pattern / array under `bam_artifact_calibrated` at the 108-SM
  config -- one resident wave (the geometry the 2026-09-18 refit is fitted
  on) and, for cache and array, the artifact's full thread count -- and at
  the 22-SM one-wave shape as the reduced-SM reference (the first campaign
  used it with a rescaled proxy unit; that assumption failed the 108-SM test,
  gids/docs/bam_artifact_suite.md);
* the graph and reduction / scan / vectoradd / readwrite programs on the
  synthetic inputs (functional rows: no artifact log applies).

Rows already present (verdict.json) are kept; concurrency is bounded (--jobs,
at most 32). `--report` aggregates verdicts and artifact comparisons into
docs/data/bam_artifact_suite_<date>.json and prints a markdown table.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time

import compare_bam_artifact_run as compare
import run_bam_artifact_calibration_campaign as campaign

GIDS = Path(__file__).resolve().parent.parent
LAUNCHER = GIDS / "scripts/run_bam_benchmark.py"
GENERATOR = GIDS / "scripts/make_emogi_graph.py"
INPUTS = GIDS.parent / "gpu_benchmark/generated_inputs/bam_compat"
DEFAULT_RESULTS = GIDS / "results/bam_artifact_suite_20260917"
CFG_22SM = campaign.CFG_22SM
EVIDENCE = "BAM_ARTIFACT_SUITE_COVERAGE_NOT_HARDWARE_CALIBRATION"
CALIBRATED = "bam_artifact_calibrated"
# The 2026-09-17 fit's 22-SM proxy unit (`unit x 108 / SMs`).  Obsolete since the
# 2026-09-18 refit at the artifact geometry: the profile knobs are hardware
# constants (one same-sector RMW per cycle) and the 22-SM rows run them as-is;
# kept so the first suite's plan (results/bam_artifact_suite_20260917) stays
# reproducible from this file's history.
PROXY_UNIT_22SM = {"GIDS_METADATA_ATOMIC_UNIT_CYCLES": "5"}
SM22_ENV: dict[str, str] | None = None
OPTANE_4K = "bam_a100_pcie4:gids_optane_4kb_read"
OPTANE_512 = "bam_a100_pcie4:bam_optane_512b_read"
SAMSUNG_4K = "bam_a100_pcie4:bam_samsung_4kb_read"
WAVE_22 = 22 * 2048
WAVE_108 = 108 * 2048
ARTIFACT_CACHE_THREADS = 1048576
ARTIFACT_ARRAY_THREADS = 1048576


def payload(elements: int) -> Path:
    """The raw u64 .dst payload (16-byte header + arange) pattern / reduction / scan / vectoradd read."""
    stem = INPUTS / f"seq_u64_n{elements}"
    path = stem.with_suffix(".dst")
    if not path.is_file():
        import struct
        INPUTS.mkdir(parents=True, exist_ok=True)
        with path.open("wb") as out:
            out.write(struct.pack("<QQ", elements, 8))
            block = 1 << 16
            for start in range(0, elements, block):
                end = min(elements, start + block)
                out.write(struct.pack(f"<{end - start}Q", *range(start, end)))
    return stem


def graph(stem_name: str, vertices: int, weights: str) -> Path:
    stem = INPUTS / stem_name
    if not (stem.with_suffix(".bel.col").is_file() and stem.with_suffix(".bel.val").is_file()):
        INPUTS.mkdir(parents=True, exist_ok=True)
        subprocess.run([sys.executable, str(GENERATOR), "--vertices", str(vertices), "--degree", "4", "--seed", "1",
                        "--weights", weights, "--out", str(stem)], check=True, cwd=GIDS)
    return stem


def row(name: str, bench: str, profile: str, device: str | None, args: list[str], env: dict[str, str] | None,
        results: Path, timeout: int, config: Path | None = None, ref_json: Path | None = None,
        reference_log: str | None = None, kind: str = "functional") -> dict:
    command = [sys.executable, str(LAUNCHER), bench, "--profile", profile, "--timeout", str(timeout),
               "--out-dir", str(results / name)]
    if device:
        command += ["--device-profile", device]
    if config:
        command += ["--gpgpusim-config", str(config)]
    if ref_json:
        command += ["--ref-json", str(ref_json)]
    for key, value in sorted((env or {}).items()):
        command += ["--gids-env", f"{key}={value}"]
    command += ["--"] + args
    return {"name": name, "bench": bench, "profile": profile, "device": device, "env": env or {},
            "config": str(config) if config else None, "reference_log": reference_log, "kind": kind,
            "command": command, "out_dir": str(results / name), "done_marker": str(results / name / "verdict.json")}


def with_gpgpu_build(plan: list[dict], gpgpu_build: Path | None) -> list[dict]:
    """Point every row's launcher at a simulator build tree (run_bam_benchmark.py --gpgpu-build)."""
    if gpgpu_build is None:
        return plan
    for r in plan:
        separator = r["command"].index("--")
        r["command"][separator:separator] = ["--gpgpu-build", str(gpgpu_build.resolve())]
        r["gpgpu_build"] = str(gpgpu_build.resolve())
    return plan


def build_plan(results: Path, timeout: int) -> list[dict]:
    rows: list[dict] = []
    p1 = str(payload(1441792))
    p5 = str(payload(7208960))   # 108-SM one wave of pattern (221,184 threads x 32 elements)
    p64k = str(payload(65536))
    ring512 = graph("ring_v512_d4_s1", 512, "u32")
    ring512f = graph("ring_v512_d4_s1_f32", 512, "f32")
    ref512 = ring512.with_suffix(".ref.json")

    # --- raw-queue benchmarks, artifact shape at 1/16 of the threads (108-SM config from the device profile)
    block_common = ["--blk_size=64", "--reqs=1", "--queue_depth=1024", "--num_blks=2097152", "--gpu=0",
                    "--num_queues=128", "--random=true"]
    rows.append(row("block_optane_ssd1_t16384", "block", "native_l2_v2", OPTANE_512,
                    ["--threads=16384", "--pages=16384", "--page_size=512", "--n_ctrls=1", "-S", "1"] + block_common,
                    None, results, timeout, reference_log="nvm_block_bench_1_intel.log", kind="artifact"))
    rows.append(row("block_samsung_ssd1_t16384", "block", "native_l2_v2", SAMSUNG_4K,
                    ["--threads=16384", "--pages=16384", "--page_size=4096", "--n_ctrls=1"] + block_common,
                    None, results, timeout, reference_log="nvm_block_bench_1_sam.log", kind="artifact"))
    rows.append(row("block_samsung_ssd2_t16384", "block", "native_l2_v2", SAMSUNG_4K,
                    ["--threads=16384", "--pages=16384", "--page_size=4096", "--n_ctrls=2"] + block_common,
                    None, results, timeout, reference_log="nvm_block_bench_2_sam.log", kind="artifact"))
    # iodepth-block keeps --reqs async commands of one thread in flight together, which the
    # request-level async API (2026-09-21) rejects; the ladder runs the explicit legacy
    # traffic-only proxy, the semantics the 2026-09-18 suite measured.
    for depth in (1, 2, 3, 4):
        rows.append(row(f"iodepth_optane_t4096_n{depth}", "iodepth-block", "native_l2_v2", OPTANE_512,
                        ["--threads=4096", "--pages=4096", "--page_size=512", "--n_ctrls=1", "--blk_size=64",
                         f"--reqs={depth}", "--queue_depth=1024", "--num_blks=2097152", "--gpu=0", "--num_queues=128",
                         "--random=true"], {"GIDS_BAM_ALLOW_ASYNC_PROXY": "1"}, results, timeout, kind="ladder"))

    # --- page-cache benchmarks under the calibrated profile
    cache_args = ["-k", "1", "-p", "65536", "-P", "4096", "-n", "1", "-b", "64", "-d", "1024", "-q", "135", "-T", "0",
                  "-e", "8589934592", "--gpu", "0", "-r", "0"]
    pattern_args = ["--memalloc", "6", "--impl_type", "3", "--blk_size", "128", "--queue_depth", "1024",
                    "--num_queues", "135", "--page_size", "4096", "--n_ctrls", "1", "-M", "268435456", "--gpu", "0"]
    array_args = ["--blk_size", "64", "--reqs", "1", "--pages", "1048576", "--queue_depth", "1024", "--page_size", "512",
                  "--gpu", "0", "--n_ctrls", "1", "--num_queues", "128", "--random", "false"]
    # 22-SM one wave, profile as-is: the reduced-SM reference next to the 108-SM rows (its hot
    # statistics sector sees 1/4.9 of the demand, so the hit path is not RMW-bound there).
    rows.append(row("cache_wave1_sm22_calibrated", "cache", CALIBRATED, OPTANE_4K, cache_args + ["-t", str(WAVE_22)],
                    SM22_ENV, results, timeout, CFG_22SM, reference_log="nvm_cache_bench.log", kind="artifact"))
    rows.append(row("pattern_wave1_sm22_calibrated", "pattern", CALIBRATED, OPTANE_4K,
                    ["--input_a", p1, "--threads", str(WAVE_22), "--n_elems", "1441792"] + pattern_args,
                    SM22_ENV, results, timeout, CFG_22SM, reference_log="nvm_pattern_bench.log", kind="artifact"))
    rows.append(row("array_optane_wave1_sm22_calibrated", "array", CALIBRATED, OPTANE_512,
                    ["--threads", str(WAVE_22)] + array_args, SM22_ENV, results, timeout, CFG_22SM,
                    reference_log="nvm_array_bench_1_intel.log", kind="artifact"))
    # 108-SM config (the device profile's), the artifact's geometry: the rows the profile is fitted on.
    rows.append(row("cache_wave1_sm108_calibrated", "cache", CALIBRATED, OPTANE_4K, cache_args + ["-t", str(WAVE_108)],
                    None, results, timeout, reference_log="nvm_cache_bench.log", kind="artifact"))
    rows.append(row("cache_full_sm108_calibrated", "cache", CALIBRATED, OPTANE_4K,
                    cache_args + ["-t", str(ARTIFACT_CACHE_THREADS)], None, results, timeout,
                    reference_log="nvm_cache_bench.log", kind="artifact"))
    rows.append(row("pattern_wave1_sm108_calibrated", "pattern", CALIBRATED, OPTANE_4K,
                    ["--input_a", p5, "--threads", str(WAVE_108), "--n_elems", "7208960"] + pattern_args,
                    None, results, timeout, reference_log="nvm_pattern_bench.log", kind="artifact"))
    rows.append(row("array_optane_wave1_sm108_calibrated", "array", CALIBRATED, OPTANE_512,
                    ["--threads", str(WAVE_108)] + array_args, None, results, timeout,
                    reference_log="nvm_array_bench_1_intel.log", kind="artifact"))
    rows.append(row("array_optane_full_sm108_calibrated", "array", CALIBRATED, OPTANE_512,
                    ["--threads", str(ARTIFACT_ARRAY_THREADS)] + array_args, None, results, timeout,
                    reference_log="nvm_array_bench_1_intel.log", kind="artifact"))

    # --- graph programs on the synthetic EMOGI graph (functional; bfs / cc checked against the reference)
    graph_common = ["--memalloc", "6", "--repeat", "1", "--threads", "128", "--gpu", "0", "--queue_depth", "128",
                    "--num_queues", "4", "--maxPCSize", "1048576"]
    for impl in (4, 8, 9):
        rows.append(row(f"bfs_ring512_impl{impl}", "bfs", CALIBRATED, None,
                        ["--input", str(ring512.with_suffix(".bel")), "--loffset", "0", "--impl_type", str(impl)] + graph_common,
                        None, results, timeout, ref_json=ref512))
    rows.append(row("cc_ring512_impl4", "cc", CALIBRATED, None,
                    ["--input", str(ring512.with_suffix(".bel")), "--loffset", "0", "--impl_type", "4"] + graph_common,
                    None, results, timeout, ref_json=ref512))
    for impl in (4, 5):
        rows.append(row(f"sssp_ring512_impl{impl}", "sssp", CALIBRATED, None,
                        ["--input", str(ring512.with_suffix(".bel")), "--loffset", "0", "--woffset", "1048576",
                         "--impl_type", str(impl), "--src", "1"] + graph_common, None, results, timeout))
    rows.append(row("sssp_float_ring512_impl4", "sssp_float", CALIBRATED, None,
                    ["--input", str(ring512f.with_suffix(".bel")), "--loffset", "0", "--woffset", "1048576",
                     "--impl_type", "4", "--src", "1"] + graph_common, None, results, timeout))
    for impl in (4, 10):
        rows.append(row(f"pagerank_ring512_impl{impl}", "pagerank", CALIBRATED, None,
                        ["--input", str(ring512.with_suffix(".bel")), "--loffset", "0", "--impl_type", str(impl)] + graph_common,
                        None, results, timeout))

    # --- array-style programs on the u64 payload (functional)
    small_pc = ["--memalloc", "6", "--n_elems", "65536", "--threads", "64", "-p", "4096", "-M", "4194304", "-d", "128",
                "-q", "4"]
    rows.append(row("reduction_impl3", "reduction", CALIBRATED, None,
                    ["--input_a", p64k, "-A", "0", "--impl_type", "3"] + small_pc, None, results, timeout))
    rows.append(row("scan_impl3", "scan", CALIBRATED, None,
                    ["--input_a", p64k, "-A", "0", "--impl_type", "3"] + small_pc, None, results, timeout))
    rows.append(row("vectoradd_impl3", "vectoradd", CALIBRATED, None,
                    ["--input_a", p64k, "--input_b", p64k, "-A", "0", "-B", "1048576", "--impl_type", "3"] + small_pc,
                    None, results, timeout))
    rows.append(row("pattern_random_warp_pc_impl7", "pattern", CALIBRATED, None,
                    ["--input_a", p64k, "--memalloc", "6", "--n_elems", "65536", "--threads", "128", "--impl_type", "7",
                     "-p", "4096", "-M", "1048576", "-d", "128", "-q", "4"], None, results, timeout))
    rw = INPUTS / "rw_pattern_32k.bin"
    if not rw.is_file():
        import struct
        rw.write_bytes(b"".join(struct.pack("<Q", (i * 0x9e3779b97f4a7c15) & 0xffffffffffffffff) for i in range(4096)))
    for access, tag in ((1, "write"), (0, "read")):
        rows.append(row(f"readwrite_{tag}", "readwrite", "native_l2_v2", None,
                        ["-f", str(rw), "-l", "4096", "-o", str(access), "-p", "8", "-P", "4096", "-t", "64", "-b", "64",
                         "-q", "4", "-d", "128"], None, results, timeout))
    return rows


ARTIFACT_BLOCK_MIOPS = {"nvm_block_bench_1_intel.log": 4.90356, "nvm_block_bench_1_sam.log": 0.798519,
                        "nvm_block_bench_2_sam.log": 1.52355}


def direct_raw_iops_from_run(out_dir: Path, reference_log: str | None) -> dict | None:
    """Completion-window IOPS of a launcher run of a raw-queue benchmark (the artifact's Ops/sec definition)."""
    import csv
    summary = out_dir / "raw/summary.csv"
    if not summary.is_file():
        return None
    record = list(csv.DictReader(summary.open(encoding="utf-8")))[0]
    result = {"status": record.get("status"), "cycles": float(record.get("tot_sim_cycles") or 0),
              "commands": float(record.get("gids_total_storage_read_requests") or 0) +
                          float(record.get("gids_total_storage_writeback_requests") or 0)}
    value = record.get("analysis_gids_direct_io_completion_window_miops")
    if value not in (None, "", "None"):
        result["sim_miops"] = float(value)
    elif result["cycles"] and result["commands"]:
        result["sim_miops"] = result["commands"] / (result["cycles"] / 1.41e9) / 1e6
        result["sim_miops_source"] = "whole_run"
    if reference_log in ARTIFACT_BLOCK_MIOPS:
        result["reference_miops"] = ARTIFACT_BLOCK_MIOPS[reference_log]
        if "sim_miops" in result:
            result["ratio_sim_over_reference"] = result["sim_miops"] / result["reference_miops"]
    return result


def is_done(r: dict) -> bool:
    return Path(r["done_marker"]).is_file()


def run_row(r: dict, results: Path) -> dict:
    out_dir = Path(r["out_dir"])
    log_path = results / f"{r['name']}.launch.log"
    started = time.time()
    if is_done(r):
        return {"name": r["name"], "status": "kept", "wall_seconds": 0.0}
    if out_dir.exists():
        out_dir.rename(results / f"{r['name']}.partial_{int(started)}")
    environment = {k: v for k, v in os.environ.items() if not k.startswith("GIDS_")}
    with log_path.open("a", encoding="utf-8") as log:
        log.write(f"# {time.strftime('%Y-%m-%d %H:%M:%S')} {' '.join(r['command'])}\n")
        log.flush()
        process = subprocess.run(r["command"], cwd=GIDS, env=environment, stdout=log, stderr=subprocess.STDOUT, check=False)
    return {"name": r["name"], "status": "ran", "returncode": process.returncode,
            "wall_seconds": round(time.time() - started, 1), "done": is_done(r)}


def run_facts(out_dir: Path) -> dict | None:
    """The simulator a row ran on: SM count and core clock from the run's gpgpusim.config, and the base config."""
    configs = sorted(out_dir.glob("raw/canonical/*/*/gpgpusim.config"))
    if not configs:
        return None
    text = configs[0].read_text(encoding="utf-8", errors="replace")
    facts = compare.config_facts(text)
    base = re.search(r"^# base_config: (\S+)", text, re.M)
    return {"sms": facts["sms"], "core_clock_mhz": facts["core_clock_mhz"],
            "base_config": Path(base.group(1)).name if base else None}


def report(results: Path, plan: list[dict], references: dict) -> dict:
    rows = []
    for r in plan:
        out_dir = Path(r["out_dir"])
        entry = {"name": r["name"], "bench": r["bench"], "profile": r["profile"], "device": r["device"],
                 "kind": r["kind"], "env": r["env"], "reference_log": r["reference_log"]}
        verdict_path = out_dir / "verdict.json"
        if not verdict_path.is_file():
            entry["status"] = "INCOMPLETE" if out_dir.exists() else "NOT_RUN"
            rows.append(entry)
            continue
        verdict = json.loads(verdict_path.read_text(encoding="utf-8"))
        entry["status"] = verdict.get("status")
        entry["errors"] = verdict.get("errors")
        entry["wall_seconds"] = verdict.get("wall_seconds")
        summary = (verdict.get("results") or {}).get("summary") or {}
        entry["summary"] = summary
        entry["libcudart"] = (verdict.get("artifacts") or {}).get("libcudart")
        facts = run_facts(out_dir)
        if facts:
            entry["sim"] = facts
        if r["kind"] in ("artifact", "ladder") and r["bench"] in ("block", "iodepth-block"):
            entry["direct_raw"] = direct_raw_iops_from_run(out_dir, r["reference_log"])
        if r["reference_log"] and entry["status"] == "PASS":
            try:
                comparison = compare.compare(out_dir, references, r["reference_log"])
                entry["comparison"] = {"sms": comparison["sms"], "sim_threads": comparison["sim_threads"],
                                       "launches": comparison["launches"], "ssd_floor": comparison.get("ssd_floor")}
            except (ValueError, KeyError, FileNotFoundError) as exc:
                entry["compare_error"] = str(exc)
        rows.append(entry)
    return {"schema_version": 1, "evidence_class": EVIDENCE, "hardware_calibration": False,
            "results_dir": str(results), "rows": rows}


def markdown(document: dict) -> str:
    lines = ["| row | bench | profile | status | cycles | accesses | storage reads | artifact comparison |",
             "| --- | --- | --- | --- | ---: | ---: | ---: | --- |"]
    for r in document["rows"]:
        s = r.get("summary") or {}
        cmp_text = ""
        if r.get("direct_raw") and r["direct_raw"].get("sim_miops") is not None:
            cmp_text = f"{r['direct_raw']['sim_miops']:.3f} MIOPS"
            if r.get("direct_raw", {}).get("reference_miops"):
                cmp_text += f" vs {r['direct_raw']['reference_miops']:.3f}"
        if r.get("comparison"):
            parts = []
            for l in r["comparison"]["launches"]:
                if l.get("reference_us"):
                    parts.append(f"{l['reference_label']} {l.get('sim_cycles_per_warp_iteration_per_sm', 0):.0f}/"
                                 f"{l.get('reference_cycles_per_warp_iteration_per_sm', 0):.0f} cyc "
                                 f"({l.get('per_sm_throughput_ratio_sim_over_reference', 0):.2f}x)")
            floor = r["comparison"].get("ssd_floor") or {}
            if floor.get("sim_over_floor"):
                parts.append(f"floor {floor['sim_over_floor']:.2f}" +
                             (f" vs {floor['reference_over_floor']:.2f}" if floor.get("reference_over_floor") else ""))
            cmp_text = "; ".join(parts)
        lines.append(f"| {r['name']} | {r['bench']} | {r['profile']} | {r.get('status')} | {s.get('tot_sim_cycles', '')} | "
                     f"{s.get('gids_total_accesses', '')} | {s.get('gids_total_storage_read_requests', '')} | {cmp_text} |")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--results", type=Path, default=DEFAULT_RESULTS)
    parser.add_argument("--jobs", type=int, default=32)
    parser.add_argument("--timeout", type=int, default=86400, help="per-run wall timeout in seconds")
    parser.add_argument("--only", action="append", default=[], help="row name prefix filter (may repeat)")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--report", action="store_true", help="skip launching; aggregate what exists")
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--references", type=Path, default=compare.DEFAULT_REFERENCES)
    parser.add_argument("--gpgpu-build", type=Path, default=None,
                        help="simulator build tree for every row (run_bam_benchmark.py --gpgpu-build)")
    args = parser.parse_args(argv)
    if args.jobs < 1 or args.jobs > 32:
        parser.error("--jobs must be within 1..32 (host policy)")
    # The launcher runs with cwd=GIDS, so a relative --results must be made absolute here.
    results = args.results.resolve()
    results.mkdir(parents=True, exist_ok=True)
    plan = with_gpgpu_build(build_plan(results, args.timeout), args.gpgpu_build)
    if args.only:
        plan = [r for r in plan if any(r["name"].startswith(prefix) for prefix in args.only)]
    (results / "suite_plan.json").write_text(json.dumps(plan, indent=1) + "\n", encoding="utf-8")
    references = json.loads(args.references.read_text(encoding="utf-8"))
    if not args.report:
        running = [r for r in plan if campaign.in_progress(r)]
        pending = [r for r in plan if not is_done(r) and not campaign.in_progress(r)]
        print(f"plan: {len(plan)} rows, {len(plan) - len(pending) - len(running)} already done, "
              f"{len(running)} in progress elsewhere (kept), {len(pending)} to run, jobs={args.jobs}", flush=True)
        if args.dry_run:
            for r in pending:
                print("  ", r["name"], "->", " ".join(r["command"][:8]), "...")
            return 0
        outcomes = []
        with ThreadPoolExecutor(max_workers=args.jobs) as pool:
            futures = {pool.submit(run_row, r, results): r for r in pending}
            for future in as_completed(futures):
                outcome = future.result()
                outcomes.append(outcome)
                print(f"{time.strftime('%H:%M:%S')} {outcome['name']}: {outcome['status']} "
                      f"rc={outcome.get('returncode')} done={outcome.get('done')} wall={outcome['wall_seconds']}s", flush=True)
        (results / "suite_outcomes.json").write_text(json.dumps(outcomes, indent=1) + "\n", encoding="utf-8")
    document = report(results, plan, references)
    # Evidence is named after the results directory's date suffix (a re-run in a
    # new directory gets its own file; a re-aggregation keeps the campaign's name).
    stamp = re.search(r"(\d{8})$", results.name)
    out = args.out or (GIDS.parent.parent / "docs/data" /
                       f"bam_artifact_suite_{stamp.group(1) if stamp else time.strftime('%Y%m%d')}.json")
    out.write_text(json.dumps(document, indent=1) + "\n", encoding="utf-8")
    print(markdown(document))
    print(f"evidence: {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
