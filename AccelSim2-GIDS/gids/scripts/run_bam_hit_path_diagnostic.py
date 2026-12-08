#!/usr/bin/env python3
"""Attribute the 108-SM warm-iteration (RMW-dense hit path) gap to mechanisms.

The artifact suite showed that `bam_artifact_calibrated`, fitted at the 22-SM
proxy (unit 5 -> 1.05x of the artifact's cache Itr1), does not transfer to the
108-SM A100 config with the profile's own unit 1: cache Itr1 lands at 2.17x
(476,291 cycles vs 219,136) while the miss/SSD path is anchored (Itr0 1.03x).

This driver runs BaM's cache benchmark (one resident wave on 108 SMs, the
artifact's geometry) with GIDS_CACHE_PREPOPULATE_WINDOWS=1 so both kernel
launches are warm iterations -- the 7-hour SSD-bound cold iteration is skipped
-- and toggles one modelled mechanism per row. Each 108-SM row is ~1 h of
wall time; the 22-SM rows check the shortcut against the suite's Itr1 figure.
`--report` prints cycles per warp-iteration per SM (cycles * SMs / (warps *
16)) next to the artifact's 214 and writes docs/data/bam_hit_path_diagnostic_<date>.json.
Nothing here is hardware calibration; it is the evidence for the next fit.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import math
from pathlib import Path
import re
import sys
import time

import compare_bam_artifact_run as compare
import run_bam_artifact_calibration_campaign as campaign
import run_bam_artifact_suite as suite

GIDS = Path(__file__).resolve().parent.parent
DEFAULT_RESULTS = GIDS / "results/bam_hit_path_diag_20260918"
ARTIFACT_ITR1 = 214.0          # nvm_cache_bench.log Itr1, cycles per warp-iteration per SM
ARTIFACT_ITR0 = 6202.0
INNER_ITERATIONS = 16          # 512 elements per page / 32 lanes
PREPOPULATE = {"GIDS_CACHE_PREPOPULATE_WINDOWS": "1"}
CACHE_ARGS = ["-k", "1", "-p", "65536", "-P", "4096", "-n", "1", "-b", "64", "-d", "1024", "-q", "135", "-T", "0",
              "-e", "8589934592", "--gpu", "0", "-r", "0"]
KERNEL_CYCLE_RE = re.compile(r"^gpu_sim_cycle = (\d+)\s*$", re.MULTILINE)
PATTERN_ARGS = ["--memalloc", "6", "--impl_type", "3", "--blk_size", "128", "--queue_depth", "1024",
                "--num_queues", "135", "--page_size", "4096", "--n_ctrls", "1", "-M", "268435456", "--gpu", "0"]
FIFO = {"GIDS_METADATA_ATOMIC_UNIT_HANDOFF": "fifo"}
ONE_PHASE = {"GIDS_METADATA_ATOMIC_SINGLE_PHASE": "1"}
CALIBRATION_EVIDENCE = GIDS.parent.parent / "docs/data/bam_artifact_calibration_20260918.json"
PREVIOUS_EVIDENCE = "bam_artifact_calibration_20260917.json"

# name -> (sms, env overrides on top of bam_artifact_calibrated + prepopulate)
VARIANTS: dict[str, tuple[int, dict[str, str]]] = {
    "sm108_calibrated": (108, {}),
    "sm108_unit5": (108, {"GIDS_METADATA_ATOMIC_UNIT_CYCLES": "5"}),
    "sm108_no_gate": (108, {"GIDS_METADATA_ATOMIC_SERIALIZATION": "0", "GIDS_METADATA_ATOMIC_UNIT_CYCLES": "0",
                            "GIDS_METADATA_ATOMIC_GATE_BYTES": "0"}),
    "sm108_gate8": (108, {"GIDS_METADATA_ATOMIC_GATE_BYTES": "8"}),
    "sm108_control_sidecar": (108, {"GIDS_CONTROL_HIERARCHY": "sidecar"}),
    "sm108_replay_sidecar": (108, {"GIDS_CACHE_REPLAY_HIERARCHY": "sidecar"}),
    "sm108_no_stat_atomics": (108, {"GIDS_BAM_STAT_ATOMICS": "0"}),
    "sm108_poll_single": (108, {"GIDS_BUSY_POLL_MODEL": "single"}),
    "sm108_no_lock_retry_reads": (108, {"GIDS_BAM_LOCK_RETRY_READS": "0"}),
    "sm108_no_gate_control_sidecar": (108, {"GIDS_METADATA_ATOMIC_SERIALIZATION": "0",
                                            "GIDS_METADATA_ATOMIC_UNIT_CYCLES": "0",
                                            "GIDS_METADATA_ATOMIC_GATE_BYTES": "0",
                                            "GIDS_CONTROL_HIERARCHY": "sidecar"}),
    "sm22_unit5": (22, {"GIDS_METADATA_ATOMIC_UNIT_CYCLES": "5"}),
    "sm22_unit1": (22, {}),
    # GIDS_METADATA_ATOMIC_UNIT_HANDOFF=fifo (the fix the first ten rows motivated): unit N = N cycles per
    # same-word RMW regardless of the partition count.  Needs a build that has the knob.
    "sm108_unit1_fifo": (108, {**FIFO}),
    "sm108_unit2_fifo": (108, {**FIFO, "GIDS_METADATA_ATOMIC_UNIT_CYCLES": "2"}),
    "sm22_unit1_fifo": (22, {**FIFO}),
    "sm22_unit5_fifo": (22, {**FIFO, "GIDS_METADATA_ATOMIC_UNIT_CYCLES": "5"}),
    # GIDS_METADATA_ATOMIC_SINGLE_PHASE=1: a gated RMW is one L2-slice access (the fifo rows showed the
    # two-phase split caps the statistics line's sub-partition at 0.5 RMW per cycle).
    "sm108_unit1_fifo_1phase": (108, {**FIFO, **ONE_PHASE}),
    "sm108_unit2_fifo_1phase": (108, {**FIFO, **ONE_PHASE, "GIDS_METADATA_ATOMIC_UNIT_CYCLES": "2"}),
    "sm22_unit1_fifo_1phase": (22, {**FIFO, **ONE_PHASE}),
}
# The pinned bam_ptr hit path (pattern P1..P10) under the same settings: the
# validation residual the refit reports next to its fitted value.
PATTERN_VARIANTS: dict[str, tuple[int, dict[str, str]]] = {
    "pattern_sm108_unit1_fifo": (108, {**FIFO}),
    "pattern_sm22_unit1_fifo": (22, {**FIFO}),
    "pattern_sm108_unit1_fifo_1phase": (108, {**FIFO, **ONE_PHASE}),
}


def build_plan(results: Path, timeout: int, gpgpu_build: Path | None = None) -> list[dict]:
    plan = []
    for bench, variants in (("cache", VARIANTS), ("pattern", PATTERN_VARIANTS)):
        for name, (sms, overrides) in variants.items():
            env = dict(PREPOPULATE)
            env.update(overrides)
            config = suite.CFG_22SM if sms == 22 else None
            threads = sms * 2048
            if bench == "cache":
                args = CACHE_ARGS + ["-t", str(threads)]
                reference_log = "nvm_cache_bench.log"
            else:
                # The suite's payloads: 22-SM one wave = threads x 32 elements; the 108-SM one is the
                # suite's seq_u64_n7208960 (14,080 pages), reused so the rows compare like for like.
                elements = 7208960 if sms == 108 else threads * 32
                args = ["--input_a", str(suite.payload(elements)), "--threads", str(threads),
                        "--n_elems", str(elements)] + PATTERN_ARGS
                reference_log = "nvm_pattern_bench.log"
            r = suite.row(name, bench, suite.CALIBRATED, suite.OPTANE_4K, args, env, results, timeout, config,
                          reference_log=reference_log, kind="diagnostic")
            if gpgpu_build is not None:
                # Insert before the benchmark arguments separator.
                separator = r["command"].index("--")
                r["command"][separator:separator] = ["--gpgpu-build", str(gpgpu_build.resolve())]
            r["sms"] = sms
            r["overrides"] = overrides
            r["gpgpu_build"] = str(gpgpu_build.resolve()) if gpgpu_build else None
            plan.append(r)
    return plan


def kernel_cycles(out_dir: Path) -> list[int]:
    logs = sorted(out_dir.glob("raw/canonical/bam_*/*/stdout.log"))
    if not logs:
        return []
    return [int(m.group(1)) for m in KERNEL_CYCLE_RE.finditer(logs[0].read_text(encoding="utf-8", errors="replace"))]


def per_warp_iteration_per_sm(cycles: int, sms: int) -> float:
    warps = sms * 2048 // 32
    return cycles * sms / (warps * INNER_ITERATIONS)


def pattern_hit_ratio(out_dir: Path, references: dict) -> dict | None:
    """P1..P10 per-SM throughput ratio (sim / artifact) from compare_bam_artifact_run; P0 is a warm launch here."""
    try:
        comparison = compare.compare(out_dir, references, "nvm_pattern_bench.log")
    except (ValueError, KeyError, FileNotFoundError):
        return None
    ratios = [l["per_sm_throughput_ratio_sim_over_reference"] for l in comparison["launches"][1:]
              if l.get("per_sm_throughput_ratio_sim_over_reference")]
    if not ratios:
        return None
    return {"launches": len(ratios), "mean_ratio": sum(ratios) / len(ratios),
            "sim_cycles_per_warp_iteration_per_sm": [round(l["sim_cycles_per_warp_iteration_per_sm"], 1)
                                                     for l in comparison["launches"][1:]],
            "reference_cycles_per_warp_iteration_per_sm": comparison["launches"][1]["reference_cycles_per_warp_iteration_per_sm"]}


def report(results: Path, plan: list[dict], references: dict | None = None) -> dict:
    rows = []
    for r in plan:
        out_dir = Path(r["out_dir"])
        verdict_path = out_dir / "verdict.json"
        verdict = json.loads(verdict_path.read_text(encoding="utf-8")) if verdict_path.is_file() else None
        cycles = kernel_cycles(out_dir)
        entry = {"name": r["name"], "bench": r["bench"], "sms": r["sms"], "overrides": r["overrides"],
                 "status": verdict["status"] if verdict else ("RUNNING" if campaign.in_progress(r) else "INCOMPLETE"),
                 "kernel_cycles": cycles, "wall_seconds": verdict.get("wall_seconds") if verdict else None}
        if cycles and r["bench"] == "cache":
            metrics = [per_warp_iteration_per_sm(c, r["sms"]) for c in cycles]
            entry["cycles_per_warp_iteration_per_sm"] = [round(m, 1) for m in metrics]
            entry["ratio_to_artifact_itr1"] = [round(m / ARTIFACT_ITR1, 3) for m in metrics]
        if r["bench"] == "pattern" and verdict and verdict.get("status") == "PASS" and references is not None:
            entry["pattern_hit"] = pattern_hit_ratio(out_dir, references)
        if verdict:
            entry["summary"] = (verdict.get("results") or {}).get("summary", {})
            entry["libcudart"] = (verdict.get("artifacts") or {}).get("libcudart")
        rows.append(entry)
    return {"schema_version": 1, "evidence_class": "BAM_HIT_PATH_MECHANISM_ATTRIBUTION_NOT_HARDWARE_CALIBRATION",
            "results_dir": str(results), "artifact_itr1_cycles_per_warp_iteration_per_sm": ARTIFACT_ITR1,
            "method": "GIDS_CACHE_PREPOPULATE_WINDOWS=1: both launches are warm iterations; "
                      "metric = gpu_sim_cycle * SMs / (warps * 16)", "rows": rows}


def fit(document: dict) -> dict:
    """Refit the anchor knobs at the artifact geometry (108 SMs) under the FIFO hand-off.

    Candidates are the 108-SM cache rows with GIDS_METADATA_ATOMIC_UNIT_HANDOFF=fifo
    (one setting per unit value); the score is |log(mean of both warm launches /
    artifact Itr1)|.  The pinned pattern row under the best setting is the
    validation residual, as in the 22-SM campaign.  No SM-count rescaling: the
    unit is the L2 atomic unit's same-word service time, a hardware constant.
    """
    rows = {r["name"]: r for r in document["rows"]}
    settings = {}
    for r in document["rows"]:
        if r["bench"] != "cache" or r["sms"] != 108 or r["overrides"].get("GIDS_METADATA_ATOMIC_UNIT_HANDOFF") != "fifo":
            continue
        if r.get("status") != "PASS" or not r.get("ratio_to_artifact_itr1"):
            continue
        unit = int(r["overrides"].get("GIDS_METADATA_ATOMIC_UNIT_CYCLES", "1"))
        gate = int(r["overrides"].get("GIDS_METADATA_ATOMIC_GATE_BYTES", "32"))
        single_phase = r["overrides"].get("GIDS_METADATA_ATOMIC_SINGLE_PHASE") == "1"
        mean_ratio = sum(r["ratio_to_artifact_itr1"]) / len(r["ratio_to_artifact_itr1"])
        settings[f"fifo{':1phase' if single_phase else ''}:native_l2_icnt:unit{unit}:gate{gate}"] = {
            "row": r["name"], "unit": unit, "gate_bytes": gate, "single_phase": single_phase,
            "hit_ratio_by_launch": r["ratio_to_artifact_itr1"], "hit_ratio": mean_ratio,
            "abs_log_error": abs(math.log(mean_ratio))}
    best = min(settings, key=lambda k: (round(settings[k]["abs_log_error"], 6), settings[k]["unit"])) if settings else None
    result = {"fit_target": "cache Itr1 at the artifact geometry (108 SMs, one resident wave, both launches warm) "
                            "under GIDS_METADATA_ATOMIC_UNIT_HANDOFF=fifo; pattern P1..P10 reported as validation, not fitted",
              "settings": settings, "best_setting": best}
    if best:
        knobs = {"GIDS_CONTROL_HIERARCHY": "native_l2_icnt",
                 "GIDS_METADATA_ATOMIC_GATE_BYTES": str(settings[best]["gate_bytes"]),
                 "GIDS_METADATA_ATOMIC_UNIT_CYCLES": str(settings[best]["unit"]),
                 "GIDS_METADATA_ATOMIC_UNIT_HANDOFF": "fifo"}
        if settings[best]["single_phase"]:
            knobs["GIDS_METADATA_ATOMIC_SINGLE_PHASE"] = "1"
        result["best_setting_knobs_at_sweep_scale"] = knobs
        result["hardware_scale_knobs"] = knobs
        result["hardware_scale_note"] = ("fitted at the artifact's 108 SMs directly; the 22-SM proxy of the 2026-09-17 "
                                         "campaign is not statistics-RMW-bound (offered load 0.34 RMW/cycle on the hot "
                                         "sector) and no longer rescales the unit")
        # The pattern row run under the best setting's phase model (unit 1 rows only are run for pattern).
        pattern_row = "pattern_sm108_unit1_fifo" + ("_1phase" if settings[best]["single_phase"] else "")
        pattern = rows.get(pattern_row, {}).get("pattern_hit")
        result["validation_residual_row"] = pattern_row
        result["validation_residual"] = {"pattern": pattern["mean_ratio"] if pattern else None}
        result["validation_residual_detail"] = pattern
    return result


def write_calibration_evidence(document: dict, out: Path) -> dict:
    fitted = fit(document)
    evidence = {"schema_version": 1,
                "evidence_class": "BAM_ARTIFACT_INTEGRATED_CALIBRATION_INPUT_NOT_HELD_OUT_ACCURACY",
                "supersedes": PREVIOUS_EVIDENCE,
                "why": "the 22-SM fit (unit 5 -> unit 1 by SM-count rescaling) landed at 2.17x of the artifact's cache "
                       "Itr1 on the 108-SM config; the hand-off order of the RMW gate, not the unit value, was the "
                       "SM-count term (gids/docs/bam_artifact_suite.md)",
                "artifact_geometry": {"sms": 108, "threads": 108 * 2048, "warps": 108 * 64,
                                      "inner_iterations": INNER_ITERATIONS},
                "artifact_itr1_cycles_per_warp_iteration_per_sm": ARTIFACT_ITR1,
                "fit": fitted, "attribution": document}
    out.write_text(json.dumps(evidence, indent=1) + "\n", encoding="utf-8")
    return evidence


def markdown(document: dict) -> str:
    lines = ["| row | SMs | overrides | status | kernel cycles | cyc/warp-iter/SM | x artifact |",
             "| --- | ---: | --- | --- | ---: | ---: | ---: |"]
    for r in document["rows"]:
        overrides = ", ".join(f"{k}={v}" for k, v in r["overrides"].items()) or "(profile as-is)"
        cycles = ", ".join(str(c) for c in r["kernel_cycles"])
        metric = ", ".join(str(m) for m in r.get("cycles_per_warp_iteration_per_sm", []))
        ratio = ", ".join(f"{x:.2f}" for x in r.get("ratio_to_artifact_itr1", []))
        if r.get("pattern_hit"):
            p = r["pattern_hit"]
            metric = f"P1..P{p['launches']} mean {sum(p['sim_cycles_per_warp_iteration_per_sm']) / p['launches']:.1f}"
            ratio = f"{p['mean_ratio']:.2f} (P1..P10 vs 97)"
        lines.append(f"| {r['name']} | {r['sms']} | {overrides} | {r['status']} | {cycles} | {metric} | {ratio} |")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--results", type=Path, default=DEFAULT_RESULTS)
    parser.add_argument("--jobs", type=int, default=12)
    parser.add_argument("--timeout", type=int, default=43200)
    parser.add_argument("--only", action="append", default=[])
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--report", action="store_true")
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--gpgpu-build", type=Path, default=None,
                        help="simulator build tree for the rows (run_bam_benchmark.py --gpgpu-build)")
    parser.add_argument("--fit", action="store_true",
                        help=f"also write the 108-SM refit as {CALIBRATION_EVIDENCE.name} (fit.hardware_scale_knobs "
                             "is what run_stage1_v2_native_validation.CALIBRATED_ANCHOR_KNOBS must equal)")
    parser.add_argument("--references", type=Path, default=compare.DEFAULT_REFERENCES)
    args = parser.parse_args(argv)
    if args.jobs < 1 or args.jobs > 32:
        parser.error("--jobs must be within 1..32 (host policy)")
    # The launcher runs with cwd=GIDS, so a relative --results must be made absolute here.
    results = args.results.resolve()
    results.mkdir(parents=True, exist_ok=True)
    plan = build_plan(results, args.timeout, args.gpgpu_build)
    if args.only:
        plan = [r for r in plan if any(r["name"].startswith(prefix) for prefix in args.only)]
    (results / "diag_plan.json").write_text(json.dumps(plan, indent=1) + "\n", encoding="utf-8")
    if not args.report:
        pending = [r for r in plan if not suite.is_done(r) and not campaign.in_progress(r)]
        print(f"plan: {len(plan)} rows, {len(pending)} to run, jobs={args.jobs}", flush=True)
        if args.dry_run:
            for r in pending:
                print("  ", r["name"], "->", " ".join(r["command"]))
            return 0
        with ThreadPoolExecutor(max_workers=args.jobs) as pool:
            futures = {pool.submit(suite.run_row, r, results): r for r in pending}
            for future in as_completed(futures):
                outcome = future.result()
                print(f"{time.strftime('%H:%M:%S')} {outcome['name']}: {outcome['status']} rc={outcome.get('returncode')} "
                      f"done={outcome.get('done')} wall={outcome['wall_seconds']}s", flush=True)
    references = json.loads(args.references.read_text(encoding="utf-8"))
    document = report(results, plan, references)
    out = args.out or (GIDS.parent.parent / "docs/data" / f"bam_hit_path_diagnostic_{time.strftime('%Y%m%d')}.json")
    out.write_text(json.dumps(document, indent=1) + "\n", encoding="utf-8")
    print(markdown(document))
    print(f"evidence: {out}")
    if args.fit:
        evidence = write_calibration_evidence(document, CALIBRATION_EVIDENCE)
        print(f"fit: best_setting={evidence['fit'].get('best_setting')} knobs={evidence['fit'].get('hardware_scale_knobs')} "
              f"pattern residual={evidence['fit'].get('validation_residual')}")
        print(f"calibration evidence: {CALIBRATION_EVIDENCE}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
