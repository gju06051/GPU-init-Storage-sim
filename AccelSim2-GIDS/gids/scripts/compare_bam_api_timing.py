#!/usr/bin/env python3
"""Exact, hash-bound simulated-counter equivalence for completed API campaigns.

Both parent campaigns must PASS, have the identical case set and use an identical
simulator runtime and GPU configurations. Source/header/proxy binary identities
may differ because host-only implementation changes are the subject of the test.
Current files are not substituted for their historical frozen input identities.
Every summary column is compared exactly except the enumerated host-only fields
and artifact paths below. No simulated cycle/counter namespace is excluded.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
from decimal import Decimal, InvalidOperation
import json
from pathlib import Path
import sys

import analyze_bam_api_results as evidence

HOST_PHASES = ("clock", "core_icnt", "mem_to_icnt", "dram", "l2", "icnt_transfer", "core_pipeline",
               "power_model", "core_bookkeeping", "runtime_stats", "total")
EXCLUSIONS = {
    "seconds": "runner host wall time",
    "timeout_seconds": "host wall-time safety limit; completed clean-drain status is still required",
    "gids_progress_last_wall_seconds": "host wall time of final diagnostic snapshot",
    "gids_progress_records": "number of host-wall-clock-triggered diagnostic snapshots",
    "gids_progress_last_sequence": "sequence number of host-wall-clock-triggered diagnostic snapshots",
    "gids_progress_last_record_line": "file line number of host-wall-clock-triggered diagnostic snapshots",
    "gpgpusim_config_run": "per-run config output path; actual config bytes are compared separately",
    "gids_progress_path": "per-run diagnostic output path",
    "stdout": "per-run stdout artifact path; hash verified before comparison",
    "stderr": "per-run stderr artifact path",
    "gpgpusim_result": "per-run simulator report output path",
    "core_granularity_profile_csv": "per-run auxiliary profile output path; summary metrics remain compared",
}
EXCLUSIONS.update({f"gpgpusim_host_timing_{phase}_{suffix}": "host code-path instrumentation, not simulated GPU timing"
                   for phase in HOST_PHASES for suffix in ("us", "calls", "pct")})
COMMAND_PATH_OPTIONS = {"--manifest", "--out-dir", "--timeout"}


def canonical_case(case: dict) -> dict:
    return {name: value for name, value in case.items()
            if name not in evidence.OPTIONAL_CASE_FIELDS or value is not None}


def finite_numeric(value: str) -> bool:
    """Classify numeric scalars/partition vectors; equality itself stays exact."""
    try:
        return bool(value) and all(Decimal(part).is_finite() for part in value.split(","))
    except (InvalidOperation, ValueError):
        return False


def summary_comparison(baseline: dict, candidate: dict) -> dict:
    evidence.require(set(baseline) == set(candidate), "summary field schema mismatch; do not silently intersect columns")
    fields = sorted(set(baseline) - set(EXCLUSIONS))
    evidence.require("tot_sim_cycles" in fields and "gids_total_transactions_completed" in fields,
                     "missing essential timing/traffic counters")
    mismatches = [{"field": field, "baseline": baseline[field], "candidate": candidate[field]}
                  for field in fields if baseline[field] != candidate[field]]
    base_values = {field: baseline[field] for field in fields}
    candidate_values = {field: candidate[field] for field in fields}
    numeric_fields = [field for field in fields if finite_numeric(baseline[field]) or finite_numeric(candidate[field])]
    return {"status": "FAIL" if mismatches else "PASS", "compared_fields": fields,
            "compared_field_count": len(fields), "numeric_counter_field_count": len(numeric_fields),
            "numeric_counter_fields": numeric_fields, "mismatches": mismatches,
            "baseline_compared_values_sha256": evidence.digest(base_values),
            "candidate_compared_values_sha256": evidence.digest(candidate_values),
            "excluded_fields": {field: EXCLUSIONS[field] for field in sorted(set(baseline) & set(EXCLUSIONS))}}


def frozen_inputs(prepared: dict) -> dict:
    native = prepared["inputs"]["native"]
    evidence.require(evidence.digest(native["files"]) == native["digest"], "frozen native input digest mismatch")
    records = {}
    for item in [*native["files"], *prepared["inputs"]["campaign"]]:
        path = str(Path(item["path"]).resolve())
        evidence.require(len(item["sha256"]) == 64 and all(ch in "0123456789abcdef" for ch in item["sha256"]),
                         "invalid frozen input hash")
        evidence.require(path not in records or records[path] == item["sha256"], "conflicting frozen input identity")
        records[path] = item["sha256"]
    return records


def runtime_record(records: dict) -> dict:
    items = [{"path": path, "sha256": sha} for path, sha in records.items() if Path(path).name == "libcudart.so"]
    evidence.require(len(items) == 1, "expected exactly one frozen simulator runtime")
    return items[0]


def normalize_command(command: list[str]) -> list[str]:
    """Keep all simulator settings, excluding only run-local paths/wall timeout."""
    output = []
    iterator = iter(command)
    for value in iterator:
        if value in COMMAND_PATH_OPTIONS:
            evidence.require(next(iterator, None) is not None, "malformed command option")
        else:
            output.append(value)
    return output


def load_campaign(directory: Path) -> dict:
    directory = directory.resolve()
    # Includes parent/row PASS, full CPU oracle, raw artifact hashes, clean drain,
    # physical SSD conservation and prepared->report->row identity admission.
    admitted = evidence.analyze(directory)
    evidence.require(admitted["historical_campaign_status"] == "PASS" and
                     admitted["counts"]["intentionally_cancelled"] == 0, "timing comparison requires fully passed campaigns")
    prepared = evidence.read_json(directory / "prepared.json")
    report = evidence.read_json(directory / "report.json")
    records = frozen_inputs(prepared)
    plans = {row["key"]: row for row in prepared["rows"]}
    rows = {}
    for run in report["runs"]:
        key = run["key"]
        summary = evidence.read_summary(Path(run["summary"]["path"]))
        config_source = str(Path(summary["gpgpusim_config_source"]).resolve())
        evidence.require(config_source in records, "GPU config not bound by frozen input capture")
        config_run = Path(summary["gpgpusim_config_run"]).resolve()
        evidence.require(config_run.is_relative_to(directory / "rows" / key), "run config escapes case identity")
        rows[key] = {"case": canonical_case(run["case"]), "summary": summary,
                     "workload": {name: value for name, value in run["workload_result"].items() if name != "memory_accounting"},
                     "config_source": {"path": config_source, "sha256": records[config_source]},
                     "config_run": evidence.record(config_run), "command": normalize_command(plans[key]["command"]),
                     "summary_artifact": run["summary"], "stdout_artifact": run["stdout"],
                     "result_artifact": evidence.record(directory / "rows" / key / "result.json")}
    return {"rows": rows, "inputs": records, "runtime": runtime_record(records), "sources": admitted["sources"]}


def compare(baseline_dir: Path, candidate_dir: Path) -> dict:
    baseline, candidate = load_campaign(baseline_dir), load_campaign(candidate_dir)
    evidence.require(set(baseline["rows"]) == set(candidate["rows"]), "case key set mismatch; no subset equivalence")
    evidence.require(baseline["runtime"]["sha256"] == candidate["runtime"]["sha256"], "simulator runtime identity mismatch")
    pairs = []
    for key in sorted(baseline["rows"]):
        before, after = baseline["rows"][key], candidate["rows"][key]
        evidence.require(before["case"] == after["case"], "case parameters mismatch: " + key)
        evidence.require(before["workload"] == after["workload"], "workload metadata mismatch: " + key)
        evidence.require(before["command"] == after["command"], "simulator command mismatch: " + key)
        evidence.require(before["config_source"]["sha256"] == after["config_source"]["sha256"] and
                         before["config_run"]["sha256"] == after["config_run"]["sha256"], "GPU config identity mismatch: " + key)
        comparison = summary_comparison(before["summary"], after["summary"])
        pairs.append({"key": key, "case": before["case"], **comparison,
                      "baseline_artifacts": {name: before[name] for name in
                          ("summary_artifact", "stdout_artifact", "result_artifact", "config_run", "config_source")},
                      "candidate_artifacts": {name: after[name] for name in
                          ("summary_artifact", "stdout_artifact", "result_artifact", "config_run", "config_source")}})
    changed_inputs = [{"path": path, "baseline_sha256": baseline["inputs"].get(path),
                       "candidate_sha256": candidate["inputs"].get(path)}
                      for path in sorted(set(baseline["inputs"]) | set(candidate["inputs"]))
                      if baseline["inputs"].get(path) != candidate["inputs"].get(path)]
    mismatches = sum(len(pair["mismatches"]) for pair in pairs)
    return {"schema_version": 1, "status": "FAIL" if mismatches else "PASS",
            "evidence_class": "EXACT_SIMULATED_COUNTER_EQUIVALENCE_NOT_HARDWARE_CALIBRATION",
            "hardware_mse": None, "hardware_accuracy_validated": False,
            "pair_count": len(pairs), "passed_pair_count": sum(pair["status"] == "PASS" for pair in pairs),
            "mismatched_fields": mismatches,
            "total_field_comparisons": sum(pair["compared_field_count"] for pair in pairs),
            "total_numeric_counter_comparisons": sum(pair["numeric_counter_field_count"] for pair in pairs),
            "runtime_identity": {"baseline": baseline["runtime"], "candidate": candidate["runtime"]},
            "baseline_sources": baseline["sources"], "candidate_sources": candidate["sources"],
            "changed_frozen_input_records": changed_inputs,
            "identity_policy": "Raw result hashes and frozen input digests are checked; current working-tree source files are not historical build attestations.",
            "workload_metadata_exclusion": {"memory_accounting": "new host-side allocation ledger only; all existing workload metadata compared exactly"},
            "summary_exclusion_policy": EXCLUSIONS, "pairs": pairs}


def write_report(report: dict, out: Path, baseline: Path, candidate: Path) -> None:
    out = out.resolve()
    evidence.require(not out.exists(), "output exists; choose a fresh evidence directory")
    evidence.require(not out.is_relative_to(baseline.resolve()) and not out.is_relative_to(candidate.resolve()),
                     "comparison output must not modify either historical campaign")
    out.mkdir(parents=True)
    (out / "report.json").write_text(json.dumps(dict(report, compared_utc=datetime.now(timezone.utc).isoformat()),
                                                indent=2, sort_keys=True, allow_nan=False) + "\n")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline-dir", type=Path, required=True)
    parser.add_argument("--candidate-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()
    try:
        evidence.require(not args.out_dir.exists(), "output exists; choose a fresh evidence directory")
        report = compare(args.baseline_dir, args.candidate_dir)
        write_report(report, args.out_dir, args.baseline_dir, args.candidate_dir)
        print(json.dumps({key: report[key] for key in ("status", "pair_count", "passed_pair_count", "mismatched_fields",
                                                       "total_field_comparisons", "total_numeric_counter_comparisons")}))
        return 0 if report["status"] == "PASS" else 1
    except (OSError, ValueError, KeyError, TypeError) as exc:
        parser.error(str(exc))
    return 2


if __name__ == "__main__":
    sys.exit(main())
