#!/usr/bin/env python3
"""Aggregate bam_compat artifact-calibration runs into one portable evidence file.

Walks a results directory of run_bam_benchmark.py runs (each with mapping.json,
verdict.json, raw/summary.csv and the simulator stdout), compares every run to
its BaM artifact-log reference with compare_bam_artifact_run.compare, and
writes docs/data/<name>.json plus a markdown table.

Run directories are matched to reference logs by benchmark name and the run's
device profile (cache -> nvm_cache_bench.log, pattern -> nvm_pattern_bench.log,
array + optane 512 B -> nvm_array_bench_1_intel.log, array + samsung 4 KiB ->
nvm_array_bench_{1,2}_sam.log by n_ctrls); --map overrides.

Every row carries the run's profile, the knob overrides that differ from the
profile (GIDS_METADATA_ATOMIC_UNIT_CYCLES etc.), the runtime sha256 recorded
at launch when the launcher knew it, and the evidence class
BAM_ARTIFACT_INTEGRATED_CALIBRATION_INPUT_NOT_HELD_OUT_ACCURACY.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path

import compare_bam_artifact_run as compare

GIDS = Path(__file__).resolve().parent.parent
RUNTIME = GIDS.parent / "gpu-simulator/build/release/gpgpu-sim/libcudart.so"
DEFAULT_REFERENCES = compare.DEFAULT_REFERENCES
ENV_RE = re.compile(r"^(GIDS_[A-Z0-9_]+)=(.*)$")


def reference_for(mapping: dict) -> str | None:
    bench = mapping["benchmark"]
    device = (mapping.get("device_profile") or {}).get("product", "")
    n_ctrls = int(mapping["mapping"]["n_ctrls"])
    if bench == "cache":
        return "nvm_cache_bench.log"
    if bench == "pattern":
        return "nvm_pattern_bench.log"
    if bench == "array":
        if "optane_512b" in device:
            return "nvm_array_bench_1_intel.log" if n_ctrls == 1 else "nvm_array_bench_two_asymetrical_ssds.log"
        if "samsung_4kb" in device:
            return f"nvm_array_bench_{n_ctrls}_sam.log"
    return None


def knob_overrides(mapping: dict) -> dict[str, str]:
    """--extra-env values of the recorded runner command (the profile + overrides)."""
    command = mapping.get("runner_command", [])
    env: dict[str, str] = {}
    for index, token in enumerate(command[:-1]):
        if token == "--extra-env":
            match = ENV_RE.match(command[index + 1])
            if match:
                env[match.group(1)] = match.group(2)
    return env


def summarize(results_dir: Path, references: dict, overrides: dict[str, str]) -> list[dict]:
    rows = []
    for mapping_path in sorted(results_dir.glob("*/mapping.json")):
        run_dir = mapping_path.parent
        mapping = json.loads(mapping_path.read_text(encoding="utf-8"))
        verdict_path = run_dir / "verdict.json"
        if not verdict_path.is_file():
            rows.append({"run": run_dir.name, "status": "INCOMPLETE", "note": "no verdict.json (still running or aborted)"})
            continue
        verdict = json.loads(verdict_path.read_text(encoding="utf-8"))
        log_file = overrides.get(run_dir.name) or reference_for(mapping)
        row = {"run": run_dir.name, "benchmark": mapping["benchmark"], "profile": mapping.get("profile"),
               "status": verdict.get("status"), "wall_seconds": verdict.get("wall_seconds"),
               "knobs": {k: v for k, v in knob_overrides(mapping).items()
                         if k in ("GIDS_METADATA_ATOMIC_UNIT_CYCLES", "GIDS_STORAGE_CALL_MODEL",
                                  "GIDS_CONTROL_ISSUE_ACCOUNTING", "GIDS_SM_MAX_OUTSTANDING",
                                  "GIDS_SQ_DOORBELL_CYCLES", "GIDS_CQ_POLL_CYCLES",
                                  "GIDS_CONTROL_HIERARCHY", "GIDS_METADATA_ATOMIC_GATE_BYTES")},
               "page_pin": knob_overrides(mapping).get("GIDS_BAM_PAGE_PIN", "0"),
               "accessor": mapping.get("accessor"),
               "reference_log": log_file}
        if log_file and verdict.get("status") == "PASS":
            try:
                comparison = compare.compare(run_dir, references, log_file)
                row["gpgpusim_config"] = Path(comparison["gpgpusim_config"]).name
                row["sms"] = comparison["sms"]
                row["sim_threads"] = comparison["sim_threads"]
                row["launches"] = comparison["launches"]
                row["summary"] = comparison["summary"]
                row["ssd_floor"] = comparison.get("ssd_floor")
            except (ValueError, KeyError, FileNotFoundError) as exc:
                row["compare_error"] = str(exc)
        rows.append(row)
    return rows


def markdown(rows: list[dict]) -> str:
    lines = ["| run | profile | knobs | SMs | threads | launch | sim us | ref us | sim cyc/warp-iter/SM | ref cyc/warp-iter/SM | sim/ref | sim/SSD-floor vs ref/SSD-floor |",
             "| --- | --- | --- | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | --- |"]
    for r in rows:
        if "launches" not in r:
            lines.append(f"| {r['run']} | {r.get('profile', '')} | | | | {r.get('status')} | | | | | | |")
            continue
        for l in r["launches"]:
            if "reference_us" not in l or l.get("reference_us") is None:
                continue
            knobs = ",".join(f"{k.replace('GIDS_', '').lower()}={v}" for k, v in r["knobs"].items())
            knobs = (knobs + "," if knobs else "") + f"pin={r.get('page_pin', '?')}"
            floor = r.get("ssd_floor") or {}
            floor_text = (f"{floor['sim_over_floor']:.2f} vs {floor['reference_over_floor']:.2f}"
                          if floor.get("reference_over_floor") else "")
            lines.append(f"| {r['run']} | {r['profile']} | {knobs} | "
                         f"{r['sms']} | {r['sim_threads']} | {l['reference_label']} | {l['sim_us']:.1f} | {l['reference_us']:.1f} | "
                         f"{l.get('sim_cycles_per_warp_iteration_per_sm', 0):.0f} | {l.get('reference_cycles_per_warp_iteration_per_sm', 0):.0f} | "
                         f"{l.get('per_sm_throughput_ratio_sim_over_reference', 0):.2f} | {floor_text} |")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("results_dir", type=Path)
    parser.add_argument("--references", type=Path, default=DEFAULT_REFERENCES)
    parser.add_argument("--map", action="append", default=[], metavar="RUN=LOG", help="override run -> reference log")
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--markdown", action="store_true")
    args = parser.parse_args(argv)
    references = json.loads(args.references.read_text(encoding="utf-8"))
    overrides = dict(item.split("=", 1) for item in args.map)
    rows = summarize(args.results_dir, references, overrides)
    document = {"schema_version": 1, "evidence_class": compare.EVIDENCE, "hardware_calibration": False,
                "references_file": str(args.references), "references_sha256": hashlib.sha256(args.references.read_bytes()).hexdigest(),
                "runtime_at_summary": {"path": str(RUNTIME), "sha256": hashlib.sha256(RUNTIME.read_bytes()).hexdigest() if RUNTIME.is_file() else None},
                "results_dir": str(args.results_dir), "rows": rows}
    if args.out:
        args.out.write_text(json.dumps(document, indent=1) + "\n", encoding="utf-8")
    if args.markdown or not args.out:
        print(markdown(rows))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
