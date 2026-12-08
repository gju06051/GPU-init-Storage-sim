#!/usr/bin/env python3
"""Calibrate the integrated GIDS model against the BaM artifact logs (bounded parallel campaign).

Rows (all one resident wave on the 22-SM A100 config unless noted, so BaM's
`__launch_bounds__(64, 32)` occupancy matches the artifact machine's):

* `cache` (nvm_cache_bench Itr0 cold / Itr1 hot) x GIDS_METADATA_ATOMIC_UNIT_CYCLES
  sweep under `bam_gpu_side`, plus the M3 knobs at the sweep's centre and
  `native_l2_v2` with and without the unit knob;
* `pattern` impl_type 3 (P0 cold / P1..P10 pinned hot) x unit sweep + `native_l2_v2`;
* `array` Optane 512 B (50 % lane misses) x unit sweep + `native_l2_v2` + a
  doorbell/poll-cycle variant;
* direct-raw block rows (nvm_block_bench Optane x1, Samsung x1 / x2) through
  run_stage1_ssd_scaling_matrix.py at 1/16 of the artifact request count on the
  full 108-SM A100 config (the raw-queue path is not a shim path).

Rows already present in the results directory (verdict.json / summary.csv) are
kept, not re-run.  Concurrency is bounded (--jobs, default 32).  After the
campaign, `fit` picks the anchor-knob setting (control hierarchy, atomic-unit
service time, gate granularity) that minimises the `cache` Itr1 hit-path error
(cycles per warp-iteration per SM against the artifact) among settings that
also have a `pattern` row, reports the pattern P1..P10 ratio at that setting as
the validation residual, and rescales the 22-SM unit value to the artifact
machine's 108 SMs (`hardware_scale_knobs`).

Evidence class: BAM_ARTIFACT_INTEGRATED_CALIBRATION_INPUT_NOT_HELD_OUT_ACCURACY.
The artifact machine's GPU is assumed to be an A100; each artifact row is one
measurement; nothing here is held-out validation.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import csv
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
import time

import bam_artifact_calibration_summary as summary_tool
import compare_bam_artifact_run as compare

GIDS = Path(__file__).resolve().parent.parent
SCRIPTS = GIDS / "scripts"
LAUNCHER = SCRIPTS / "run_bam_benchmark.py"
SCALING = SCRIPTS / "run_stage1_ssd_scaling_matrix.py"
CFG_22SM = GIDS / "configs/accelsim/canonical/a100_hbm2e_1stack_8ch.gpgpusim.config"
PAYLOAD = GIDS.parent / "gpu_benchmark/generated_inputs/bam_compat/seq_u64_n1441792"
DEFAULT_RESULTS = GIDS / "results/bam_artifact_calibration_20260916"
EVIDENCE = compare.EVIDENCE
WAVE_THREADS = 22 * 2048  # one resident wave of 64-thread CTAs, 32 CTAs per SM

UNIT_SWEEP = (1, 2, 3, 4, 6, 8, 16)
# Atomic-unit service times swept under GIDS_CONTROL_HIERARCHY=native_l2_icnt (unit 2 and 4 already in the plan).
CTL_L2_UNIT_SWEEP = (8, 16, 32, 64)
CACHE_ARGS = ["-k", "1", "-p", "65536", "-P", "4096", "-n", "1", "-t", str(WAVE_THREADS), "-b", "64", "-d", "1024",
              "-q", "135", "-T", "0", "-e", "8589934592", "--gpu", "0", "-r", "0"]
PATTERN_ARGS = ["--input_a", str(PAYLOAD), "--memalloc", "6", "--threads", str(WAVE_THREADS), "--n_elems", "1441792",
                "--impl_type", "3", "--blk_size", "128", "--queue_depth", "1024", "--num_queues", "135",
                "--page_size", "4096", "--n_ctrls", "1", "-M", "268435456", "--gpu", "0"]
ARRAY_ARGS = ["--threads", str(WAVE_THREADS), "--blk_size", "64", "--reqs", "1", "--pages", "1048576",
              "--queue_depth", "1024", "--page_size", "512", "--gpu", "0", "--n_ctrls", "1", "--num_queues", "128",
              "--random", "false"]


def shim_row(name: str, bench: str, device: str, profile: str, bam_args: list[str], env: dict[str, str],
             timeout: int, results: Path) -> dict:
    command = [sys.executable, str(LAUNCHER), bench, "--device-profile", device, "--gpgpusim-config", str(CFG_22SM),
               "--profile", profile, "--timeout", str(timeout), "--out-dir", str(results / name)]
    for key, value in sorted(env.items()):
        command += ["--gids-env", f"{key}={value}"]
    command += ["--"] + bam_args
    return {"name": name, "kind": "shim", "bench": bench, "profile": profile, "env": env, "command": command,
            "out_dir": str(results / name), "done_marker": str(results / name / "verdict.json")}


def direct_raw_row(name: str, product: str, count: int, divisor: int, results: Path) -> dict:
    out_dir = results / name
    command = [sys.executable, str(SCALING), "--profiles", "bam_a100_pcie4", "--products", product,
               "--modes", "direct_raw", "--counts", str(count), "--request-scale-divisor", str(divisor),
               "--out-dir", str(out_dir)]
    return {"name": name, "kind": "direct_raw", "product": product, "count": count, "divisor": divisor,
            "command": command, "out_dir": str(out_dir), "done_marker": str(out_dir / "plan.csv")}


def build_plan(results: Path, timeout: int, units: tuple[int, ...] = UNIT_SWEEP, divisor: int = 16) -> list[dict]:
    rows: list[dict] = []
    optane4k = "bam_a100_pcie4:gids_optane_4kb_read"
    optane512 = "bam_a100_pcie4:bam_optane_512b_read"
    # cache: unit sweep + M3 knobs at the centre + native_l2_v2 with/without the unit knob
    # cache type ORIG reads through seq_read: the launcher's accessor rule forces
    # GIDS_BAM_PAGE_PIN=0 (BaM re-acquires the page on every access). Earlier
    # rows without the _seqread suffix ran with the profile's pin=1 and are kept
    # in the table as superseded pin semantics.
    for unit in (0, *units):
        env = {"GIDS_METADATA_ATOMIC_UNIT_CYCLES": str(unit)} if unit else {}
        rows.append(shim_row(f"cache_wave1_sm22_bam_gpu_side_seqread_unit{unit}", "cache", optane4k, "bam_gpu_side",
                             CACHE_ARGS, env, timeout, results))
    rows.append(shim_row("cache_wave1_sm22_native_l2_v2", "cache", optane4k, "native_l2_v2", CACHE_ARGS, {}, timeout, results))
    rows.append(shim_row("cache_wave1_sm22_native_l2_v2_unit4", "cache", optane4k, "native_l2_v2", CACHE_ARGS,
                         {"GIDS_METADATA_ATOMIC_UNIT_CYCLES": "4"}, timeout, results))
    for tag, env in (("blocking", {"GIDS_STORAGE_CALL_MODEL": "blocking"}),
                     ("steal", {"GIDS_CONTROL_ISSUE_ACCOUNTING": "steal_slots"}),
                     ("blocking_steal", {"GIDS_STORAGE_CALL_MODEL": "blocking", "GIDS_CONTROL_ISSUE_ACCOUNTING": "steal_slots"})):
        rows.append(shim_row(f"cache_wave1_sm22_bam_gpu_side_seqread_unit2_{tag}", "cache", optane4k, "bam_gpu_side", CACHE_ARGS,
                             {"GIDS_METADATA_ATOMIC_UNIT_CYCLES": "2", **env}, timeout, results))
    # pattern: cold P0 + pinned hot P1..P10
    rows.append(shim_row("pattern_wave1_sm22_bam_gpu_side", "pattern", optane4k, "bam_gpu_side", PATTERN_ARGS, {}, timeout, results))
    rows.append(shim_row("pattern_wave1_sm22_native_l2_v2", "pattern", optane4k, "native_l2_v2", PATTERN_ARGS, {}, timeout, results))
    for unit in (2, 4, 8):
        rows.append(shim_row(f"pattern_wave1_sm22_bam_gpu_side_unit{unit}", "pattern", optane4k, "bam_gpu_side", PATTERN_ARGS,
                             {"GIDS_METADATA_ATOMIC_UNIT_CYCLES": str(unit)}, timeout, results))
    # array Optane 512 B: miss path + SSD envelope
    rows.append(shim_row("array_optane_wave1_sm22_bam_gpu_side", "array", optane512, "bam_gpu_side", ARRAY_ARGS, {}, timeout, results))
    rows.append(shim_row("array_optane_wave1_sm22_native_l2_v2", "array", optane512, "native_l2_v2", ARRAY_ARGS, {}, timeout, results))
    for unit in (2, 4):
        rows.append(shim_row(f"array_optane_wave1_sm22_bam_gpu_side_unit{unit}", "array", optane512, "bam_gpu_side", ARRAY_ARGS,
                             {"GIDS_METADATA_ATOMIC_UNIT_CYCLES": str(unit)}, timeout, results))
    rows.append(shim_row("array_optane_wave1_sm22_bam_gpu_side_unit4_nodoorbell", "array", optane512, "bam_gpu_side", ARRAY_ARGS,
                         {"GIDS_METADATA_ATOMIC_UNIT_CYCLES": "4", "GIDS_SQ_DOORBELL_CYCLES": "0", "GIDS_CQ_POLL_CYCLES": "0"},
                         timeout, results))
    # control words through the requesting cluster's L2 slice (M4 anchor knob
    # GIDS_CONTROL_HIERARCHY=native_l2_icnt): the seq_read hit path's
    # per-access control words were DRAM round trips under the sidecar.
    ctl_l2 = {"GIDS_CONTROL_HIERARCHY": "native_l2_icnt"}
    for unit in (2, 4):
        rows.append(shim_row(f"cache_wave1_sm22_bam_gpu_side_seqread_ctl_l2_unit{unit}", "cache", optane4k, "bam_gpu_side",
                             CACHE_ARGS, {"GIDS_METADATA_ATOMIC_UNIT_CYCLES": str(unit), **ctl_l2}, timeout, results))
    rows.append(shim_row("pattern_wave1_sm22_bam_gpu_side_ctl_l2_unit2", "pattern", optane4k, "bam_gpu_side", PATTERN_ARGS,
                         {"GIDS_METADATA_ATOMIC_UNIT_CYCLES": "2", **ctl_l2}, timeout, results))
    rows.append(shim_row("array_optane_wave1_sm22_bam_gpu_side_ctl_l2_unit2", "array", optane512, "bam_gpu_side", ARRAY_ARGS,
                         {"GIDS_METADATA_ATOMIC_UNIT_CYCLES": "2", **ctl_l2}, timeout, results))
    # Under the L2 hierarchy both hit paths run faster than the artifact
    # (cache 0.59x, pattern 0.33x at unit 2) and unit 2 vs 4 no longer moves
    # them: at 22 SMs the same-word RMW demand on BaM's two statistics words is
    # 22/108 of the artifact machine's, so the atomic unit only binds at a
    # proportionally longer service time. Sweep it, and let the gate cover a
    # whole 32-byte sector (GIDS_METADATA_ATOMIC_GATE_BYTES) so the adjacent
    # hit_cnt / access_cnt words and neighbouring page-state words serialize
    # together as they would in one L2 atomic unit.
    for unit in CTL_L2_UNIT_SWEEP:
        rows.append(shim_row(f"cache_wave1_sm22_bam_gpu_side_seqread_ctl_l2_unit{unit}", "cache", optane4k, "bam_gpu_side",
                             CACHE_ARGS, {"GIDS_METADATA_ATOMIC_UNIT_CYCLES": str(unit), **ctl_l2}, timeout, results))
        rows.append(shim_row(f"pattern_wave1_sm22_bam_gpu_side_ctl_l2_unit{unit}", "pattern", optane4k, "bam_gpu_side", PATTERN_ARGS,
                             {"GIDS_METADATA_ATOMIC_UNIT_CYCLES": str(unit), **ctl_l2}, timeout, results))
    # Refinement around the cache-row crossing (word gate between 8 and 16,
    # sector gate between 4 and 6) plus the miss path at the sector candidate.
    for unit in (10, 12):
        rows.append(shim_row(f"cache_wave1_sm22_bam_gpu_side_seqread_ctl_l2_unit{unit}", "cache", optane4k, "bam_gpu_side",
                             CACHE_ARGS, {"GIDS_METADATA_ATOMIC_UNIT_CYCLES": str(unit), **ctl_l2}, timeout, results))
        rows.append(shim_row(f"pattern_wave1_sm22_bam_gpu_side_ctl_l2_unit{unit}", "pattern", optane4k, "bam_gpu_side", PATTERN_ARGS,
                             {"GIDS_METADATA_ATOMIC_UNIT_CYCLES": str(unit), **ctl_l2}, timeout, results))
    sector = {"GIDS_METADATA_ATOMIC_GATE_BYTES": "32", **ctl_l2}
    rows.append(shim_row("array_optane_wave1_sm22_bam_gpu_side_ctl_l2_sector_unit5", "array", optane512, "bam_gpu_side", ARRAY_ARGS,
                         {"GIDS_METADATA_ATOMIC_UNIT_CYCLES": "5", **sector}, timeout, results))
    for unit in (2, 4, 5, 6, *CTL_L2_UNIT_SWEEP):
        rows.append(shim_row(f"cache_wave1_sm22_bam_gpu_side_seqread_ctl_l2_sector_unit{unit}", "cache", optane4k, "bam_gpu_side",
                             CACHE_ARGS, {"GIDS_METADATA_ATOMIC_UNIT_CYCLES": str(unit), **sector}, timeout, results))
        rows.append(shim_row(f"pattern_wave1_sm22_bam_gpu_side_ctl_l2_sector_unit{unit}", "pattern", optane4k, "bam_gpu_side", PATTERN_ARGS,
                             {"GIDS_METADATA_ATOMIC_UNIT_CYCLES": str(unit), **sector}, timeout, results))
    # direct-raw block rows (108-SM config, artifact request count / divisor)
    rows.append(direct_raw_row("block_direct_raw_optane_ssd1", "bam_optane_512b_read", 1, divisor, results))
    rows.append(direct_raw_row("block_direct_raw_samsung_ssd1", "bam_samsung_4kb_read", 1, divisor, results))
    rows.append(direct_raw_row("block_direct_raw_samsung_ssd2", "bam_samsung_4kb_read", 2, divisor, results))
    return rows


IN_PROGRESS_SECONDS = 1800


def is_done(row: dict) -> bool:
    if row["kind"] == "direct_raw":
        return any(Path(row["out_dir"]).glob("rows/*/summary.csv"))
    return Path(row["done_marker"]).is_file()


def in_progress(row: dict) -> bool:
    """A run started outside this campaign (or by an earlier invocation) that is still writing."""
    out_dir = Path(row["out_dir"])
    if is_done(row) or not out_dir.exists():
        return False
    newest = max((p.stat().st_mtime for p in out_dir.rglob("*") if p.is_file()), default=out_dir.stat().st_mtime)
    return time.time() - newest < IN_PROGRESS_SECONDS


def run_row(row: dict, results: Path) -> dict:
    out_dir = Path(row["out_dir"])
    log_path = results / f"{row['name']}.campaign.log"
    started = time.time()
    if is_done(row):
        return {"name": row["name"], "status": "kept", "wall_seconds": 0.0}
    if out_dir.exists():
        # A dead partial run (no verdict, nothing written for a while) blocks the
        # launcher's fresh-directory rule: keep it aside as evidence of the attempt.
        stale = results / f"{row['name']}.partial_{int(started)}"
        out_dir.rename(stale)
    environment = {k: v for k, v in os.environ.items() if not k.startswith("GIDS_")}
    with log_path.open("a", encoding="utf-8") as log:
        log.write(f"# {time.strftime('%Y-%m-%d %H:%M:%S')} {' '.join(row['command'])}\n")
        log.flush()
        process = subprocess.run(row["command"], cwd=GIDS, env=environment, stdout=log, stderr=subprocess.STDOUT, check=False)
    return {"name": row["name"], "status": "ran", "returncode": process.returncode,
            "wall_seconds": round(time.time() - started, 1), "done": is_done(row)}


def direct_raw_iops(row_dir: Path) -> dict | None:
    """Completion-window IOPS of a direct-raw scaling row from its summary.csv."""
    summaries = sorted(row_dir.glob("rows/*/summary.csv"))
    if not summaries:
        return None
    record = list(csv.DictReader(summaries[0].open(encoding="utf-8")))[0]
    cycles = float(record.get("tot_sim_cycles") or 0)
    completions = float(record.get("gids_total_storage_read_completions") or 0)
    if not cycles or not completions:
        return {"status": record.get("status"), "cycles": cycles, "completions": completions}
    seconds = cycles / 1.41e9
    result = {"status": record.get("status"), "cycles": cycles, "completions": completions,
              "sim_whole_run_miops": completions / seconds / 1e6}
    # The scaling matrix's provenance check: `inputs_changed_during_run` means
    # the simulator sources / binary were rebuilt while this multi-hour row ran
    # (the row itself used the binary loaded at its start); carried as evidence.
    aggregate = row_dir / "aggregate_summary.csv"
    if aggregate.is_file():
        rows = list(csv.DictReader(aggregate.open(encoding="utf-8")))
        if rows:
            result["semantic_check"] = rows[0].get("semantic_check")
            result["provenance_path"] = rows[0].get("provenance_path")
    # The runner's completion-window rate (first to last completion) is the
    # steady-state figure the artifact's Ops/sec corresponds to.
    for key in ("analysis_gids_direct_io_completion_window_miops", "analysis_gids_storage_completion_window_miops"):
        value = record.get(key)
        if value not in (None, "", "None"):
            result["sim_miops"] = float(value)
            result["sim_miops_source"] = key
            break
    else:
        result["sim_miops"] = result["sim_whole_run_miops"]
        result["sim_miops_source"] = "whole_run"
    return result


# The one-wave rows run on 22 of the artifact machine's 108 SMs, so the demand
# on a GPU-wide hot sector (BaM's hit_cnt / access_cnt statistics words) is
# 22/108 of the artifact's at equal per-SM throughput: a fitted atomic-unit
# service time is a 22-SM proxy, and the hardware-scale value is 22/108 of it.
SWEEP_SMS = 22
ARTIFACT_SMS = 108


def hardware_scale_unit(unit: int) -> int:
    """A 22-SM proxy service time rescaled to the artifact machine's SM count (never below one cycle)."""
    return max(1, round(unit * SWEEP_SMS / ARTIFACT_SMS))


def hit_ratio(row: dict) -> float | None:
    """Geometric-mean sim/artifact throughput ratio of a row's hot launches (cache Itr1, pattern P1..P10)."""
    logs = []
    for launch in row["launches"]:
        ratio = launch.get("per_sm_throughput_ratio_sim_over_reference")
        label = launch.get("reference_label", "")
        if ratio and (label == "Itr1" or (label.startswith("P") and label != "P0")):
            logs.append(math.log(ratio))
    return math.exp(sum(logs) / len(logs)) if logs else None


def fit(results: Path, references: dict) -> dict:
    """Fit the anchor knobs on the RMW-dense cache row; report the pinned pattern row as validation.

    Only `bam_gpu_side` rows whose extra knobs are the anchor knobs alone take
    part, at one resident wave, with the accessor's pin semantics (cache type
    ORIG is seq_read -> pin 0; pattern impl_type 3 is bam_ptr -> pin 1).  A
    setting is eligible only when both hit-path benchmarks ran under it, so
    the pattern residual is always on record next to the fitted value.  The
    atomic-unit knob models the L2 atomic unit that BaM's per-access
    statistics RMWs saturate on the cache row (2 RMWs per warp-iteration on
    one sector); the pinned pattern row issues 1/16 of that RMW density per
    warp-iteration, so its hardware cost is not this mechanism and fitting on
    the mean of both would only hide the residual in a compromise value.
    """
    rows = summary_tool.summarize(results, references, {})
    ratios: dict[str, dict[str, float]] = {}
    per_row: dict[str, dict] = {}
    for row in rows:
        if "launches" not in row:
            continue
        unit = int(row["knobs"].get("GIDS_METADATA_ATOMIC_UNIT_CYCLES", "0"))
        hierarchy = row["knobs"].get("GIDS_CONTROL_HIERARCHY", "sidecar")
        gate_bytes = int(row["knobs"].get("GIDS_METADATA_ATOMIC_GATE_BYTES", "0"))
        per_row[row["run"]] = {"profile": row["profile"], "unit": unit, "control_hierarchy": hierarchy,
                               "gate_bytes": gate_bytes,
                               "page_pin": row.get("page_pin"), "launches": row["launches"],
                               "ssd_floor": row.get("ssd_floor"), "hit_ratio": hit_ratio(row)}
        if row["profile"] != "bam_gpu_side" or set(row["knobs"]) - {"GIDS_METADATA_ATOMIC_UNIT_CYCLES",
                                                                        "GIDS_CONTROL_HIERARCHY",
                                                                        "GIDS_METADATA_ATOMIC_GATE_BYTES"}:
            continue
        setting = f"{hierarchy}:unit{unit}" + (f":gate{gate_bytes}" if gate_bytes else "")
        expected_pin = {"cache": "0", "pattern": "1"}.get(row["benchmark"])
        if expected_pin is not None and row.get("page_pin") != expected_pin:
            continue
        # Only runs that fill the GPU (one resident wave or more) compare
        # throughput with the artifact; smaller probes are latency-bound.
        if not all(l.get("sim_resident_waves", 0) >= 1.0 for l in row["launches"]):
            continue
        ratio = hit_ratio(row)
        if ratio:
            ratios.setdefault(setting, {})[row["benchmark"]] = ratio
    settings = {}
    for setting, by_bench in ratios.items():
        entry = {"hit_ratio_by_benchmark": by_bench,
                 "abs_log_error_by_benchmark": {b: abs(math.log(r)) for b, r in by_bench.items()},
                 "mean_abs_log_error": sum(abs(math.log(r)) for r in by_bench.values()) / len(by_bench)}
        settings[setting] = entry
    eligible = [s for s, e in settings.items() if {"cache", "pattern"} <= set(e["hit_ratio_by_benchmark"])]
    # Ties (a word-keyed gate at 2N behaves like the sector-keyed gate at N)
    # go to the sector gate, the physically closer model, then to the smaller unit.
    def rank(setting: str) -> tuple:
        return (round(settings[setting]["abs_log_error_by_benchmark"]["cache"], 6),
                0 if ":gate" in setting else 1, int(re.search(r"unit(\d+)", setting).group(1)))
    best = min(eligible, key=rank) if eligible else None
    result = {"fit_target": "cache Itr1 (seq_read hit path, 2 statistics RMWs per warp-iteration); "
                            "pattern P1..P10 reported as validation, not fitted",
              "settings": settings, "best_setting": best,
              "best_setting_by_mean_of_both": (min(eligible, key=lambda s: settings[s]["mean_abs_log_error"])
                                               if eligible else None)}
    if best:
        unit = int(re.search(r"unit(\d+)", best).group(1))
        gate = re.search(r"gate(\d+)", best)
        result["best_setting_knobs_at_sweep_scale"] = {
            "GIDS_CONTROL_HIERARCHY": best.split(":")[0],
            "GIDS_METADATA_ATOMIC_UNIT_CYCLES": str(unit),
            "GIDS_METADATA_ATOMIC_GATE_BYTES": gate.group(1) if gate else "0"}
        # The 22-SM proxy value rescaled to the artifact machine's SM count (>= 1).
        hardware_unit = hardware_scale_unit(unit)
        result["hardware_scale_knobs"] = {**result["best_setting_knobs_at_sweep_scale"],
                                          "GIDS_METADATA_ATOMIC_UNIT_CYCLES": str(hardware_unit)}
        result["hardware_scale_note"] = (f"unit {unit} fitted on {SWEEP_SMS} SMs = unit {unit} x {SWEEP_SMS}/{ARTIFACT_SMS} "
                                         f"~ {unit * SWEEP_SMS / ARTIFACT_SMS:.2f} cycles at {ARTIFACT_SMS} SMs (same-sector RMW demand "
                                         "scales with the SM count at equal per-SM throughput)")
        result["validation_residual"] = {b: r for b, r in settings[best]["hit_ratio_by_benchmark"].items() if b != "cache"}
    block = {}
    refs = {"block_direct_raw_optane_ssd1": 4.90356, "block_direct_raw_samsung_ssd1": 0.798519,
            "block_direct_raw_samsung_ssd2": 1.52355}
    for name, ref_miops in refs.items():
        # A row set aside (e.g. `<name>.rebuilt_during_run`, kept while its
        # clean re-run is in flight) still carries the measurement, flagged by
        # its own semantic_check; the fresh directory wins once it has finished.
        candidates = [results / name] + sorted(d for d in results.glob(f"{name}.*") if d.is_dir())
        measured = None
        for candidate in candidates:
            measured = direct_raw_iops(candidate)
            if measured:
                measured["source_dir"] = candidate.name
                break
        if measured:
            measured["reference_miops"] = ref_miops
            if "sim_miops" in measured:
                measured["ratio_sim_over_reference"] = measured["sim_miops"] / ref_miops
        block[name] = measured
    result["block_rows"] = block
    result["rows"] = per_row
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--results", type=Path, default=DEFAULT_RESULTS)
    parser.add_argument("--jobs", type=int, default=32)
    parser.add_argument("--timeout", type=int, default=43200, help="per-run wall timeout in seconds")
    parser.add_argument("--divisor", type=int, default=16, help="direct-raw request-count divisor (16 -> 16384 requests)")
    parser.add_argument("--only", action="append", default=[], help="row name prefix filter (may repeat)")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--fit-only", action="store_true", help="skip launching; aggregate + fit what exists")
    parser.add_argument("--out", type=Path, default=None, help="evidence JSON (default docs/data/bam_artifact_calibration_<date>.json)")
    args = parser.parse_args(argv)
    if args.jobs < 1 or args.jobs > 32:
        parser.error("--jobs must be within 1..32 (host policy)")
    results = args.results
    results.mkdir(parents=True, exist_ok=True)
    plan = build_plan(results, args.timeout, divisor=args.divisor)
    if args.only:
        plan = [row for row in plan if any(row["name"].startswith(prefix) for prefix in args.only)]
    (results / "campaign_plan.json").write_text(json.dumps(plan, indent=1) + "\n", encoding="utf-8")
    running = [row for row in plan if in_progress(row)]
    pending = [row for row in plan if not is_done(row) and not in_progress(row)]
    print(f"plan: {len(plan)} rows, {len(plan) - len(pending) - len(running)} already done, "
          f"{len(running)} in progress elsewhere (kept), {len(pending)} to run, jobs={args.jobs}")
    for row in running:
        print("   in progress:", row["name"])
    if args.dry_run:
        for row in pending:
            print("  ", row["name"], "->", " ".join(row["command"][:6]), "...")
        return 0
    if not args.fit_only and pending:
        outcomes = []
        with ThreadPoolExecutor(max_workers=args.jobs) as pool:
            futures = {pool.submit(run_row, row, results): row for row in pending}
            for future in as_completed(futures):
                outcome = future.result()
                outcomes.append(outcome)
                print(f"{time.strftime('%H:%M:%S')} {outcome['name']}: {outcome['status']} rc={outcome.get('returncode')} "
                      f"done={outcome.get('done')} wall={outcome['wall_seconds']}s", flush=True)
        (results / "campaign_outcomes.json").write_text(json.dumps(outcomes, indent=1) + "\n", encoding="utf-8")
    references = json.loads(compare.DEFAULT_REFERENCES.read_text(encoding="utf-8"))
    fitted = fit(results, references)
    rows = summary_tool.summarize(results, references, {})
    document = {"schema_version": 1, "evidence_class": EVIDENCE, "hardware_calibration": False,
                "gpu_model_assumption": references.get("gpu_model_assumption"),
                "results_dir": str(results), "plan_rows": len(plan), "fit": fitted, "rows": rows}
    out = args.out or (GIDS.parent.parent / "docs/data" / f"bam_artifact_calibration_{time.strftime('%Y%m%d')}.json")
    out.write_text(json.dumps(document, indent=1) + "\n", encoding="utf-8")
    print(summary_tool.markdown(rows))
    print(json.dumps({"best_setting": fitted["best_setting"],
                      "hardware_scale_knobs": fitted.get("hardware_scale_knobs"),
                      "validation_residual": fitted.get("validation_residual"),
                      "hit_ratio_by_setting": {s: e["hit_ratio_by_benchmark"] for s, e in fitted["settings"].items()},
                      "block_rows": fitted["block_rows"]}, indent=1))
    print(f"evidence: {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
