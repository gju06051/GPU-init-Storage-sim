#!/usr/bin/env python3
"""Describe validated SSD results without turning input envelopes into HW MSE.

Raw summaries are rechecked, not trusted because an aggregate says 'ok'.
Missing/full-size coverage and pressure evidence remain explicit. Causal
counter classes overlap and are never summed into an exclusive time pie.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import shlex
from dataclasses import fields
from pathlib import Path

import run_stage1_ssd_scaling_matrix as scaling
from run_stage1_knee_sweep import (DEFAULT_MANIFEST as KNEE_MANIFEST, read_frozen,
                                 load_inputs as knee_inputs, derived_manifest)

PRESSURE = {
    "pcie_bytes_per_core_cycle": "gids_total_pcie_fabric_queue_delay",
    "control_queue_depth": "gids_total_control_admission_wait_cycles",
    "sq_depth": "gids_total_bam_sq_admission_blocks",
    "cq_depth": "gids_total_bam_cq_admission_blocks",
    "cid_count": "gids_total_bam_cid_admission_blocks",
    "native_hbm_buswidth_bytes": "gids_native_hbm_issue_rejections",
    "hbm_request_bytes": "gids_total_dram_cache_fill_native_write_requests",
}


def number(row: dict, name: str) -> float:
    value = float(row[name])
    if not math.isfinite(value) or value < 0:
        raise ValueError(f"invalid {name}: {row[name]}")
    return value


def plan_from_record(record: dict) -> scaling.PlanRow:
    # The dataclass uses postponed annotations. Convert using its existing defaults/types.
    values = {}
    for field in fields(scaling.PlanRow):
        kind = {"int": int, "float": float, "str": str}.get(field.type, field.type)
        values[field.name] = kind(record[field.name])
    return scaling.PlanRow(**values)


def load_rows(paths: list[Path]) -> tuple[list[dict], list[str]]:
    results, failures = [], []
    seen = set()
    for path in paths:
        with path.open(newline="") as source:
            records = list(csv.DictReader(source))
        for record in records:
            label = record.get("row_id", "missing-row-id")
            try:
                if label in seen:
                    raise ValueError("duplicate row; replicas must be analyzed separately")
                seen.add(label)
                row = plan_from_record(record)
                if int(record["runner_exit"]) != 0 or record["semantic_check"] != "ok":
                    raise ValueError("aggregate execution/semantic gate did not pass")
                provenance_path = path.parent / "rows" / label / "provenance.json"
                provenance = json.loads(provenance_path.read_text())
                identity = provenance["identity"]
                manifests = []
                for config in identity["inputs"]["config_files"]:
                    config_path = Path(config["path"])
                    if config_path.suffix != ".json" or config_path.name.endswith(".lock.json"):
                        continue
                    candidate = json.loads(config_path.read_text())
                    if scaling.canonical_digest(candidate) == identity["manifest_digest"]:
                        manifests.append((config_path, candidate))
                if len(manifests) != 1:
                    raise ValueError("missing unique authoritative manifest")
                manifest_path, manifest = manifests[0]
                read_frozen(manifest_path)
                manifest_errors = scaling.validate_manifest(manifest, manifest_path)
                canonical = {item.row_id: item for item in scaling.build_plan(manifest)}
                if manifest_errors or canonical.get(label) != row:
                    raise ValueError("aggregate settings differ from canonical frozen row")
                knee_spec, knee_base = knee_inputs(KNEE_MANIFEST)
                if row.product == knee_spec["synthetic_product"]:
                    expected_manifest = derived_manifest(knee_spec, knee_base, row.ssd_count)
                    if (row.ssd_count not in knee_spec["ssd_counts"] or
                            scaling.canonical_digest(manifest) != scaling.canonical_digest(expected_manifest)):
                        raise ValueError("synthetic manifest differs from the frozen knee extension")
                summary_path = path.parent / "rows" / label / "summary.csv"
                summary = scaling.read_first_csv_row(summary_path)
                summary.update(scaling.extract_per_device_ssd_stats(summary))
                divisor = int(record["request_scale_divisor"])
                if divisor <= 0:
                    raise ValueError("invalid request scale divisor")
                expected = scaling.scaled_requests(row, divisor)
                if int(record["simulated_logical_requests"]) != expected:
                    raise ValueError("aggregate request count differs from planned shape")
                provenance_errors = scaling.verify_row_provenance(
                    provenance_path, row, manifest, expected,
                    shlex.split(record["command"]), verify_current_inputs=True)
                if provenance_errors:
                    raise ValueError(";".join(provenance_errors))
                # Always enforce the requested shape locally, including with older runners.
                accesses = number(summary, "gids_total_direct_io_completions" if row.mode == "direct_raw"
                                  else "gids_total_accesses")
                if summary.get("status") != "OK" or accesses != expected:
                    raise ValueError(f"not exact successful work: {accesses}/{expected}")
                check = scaling.semantic_check(row, summary, expected_requests=expected)
                if check != "ok":
                    raise ValueError(check)
                cycles = number(summary, "sim_cycles")
                if cycles == 0:
                    raise ValueError("zero execution cycles")
                record = dict(record, summary=summary,
                              whole_run_miops=expected * row.core_clock_mhz / cycles,
                              full_size=divisor == 1 and expected == row.logical_requests)
                results.append(record)
            except (OSError, ValueError, KeyError, TypeError) as error:
                failures.append(f"{label}: {error}")
    return results, failures


def paired_effect(reference: dict, changed: dict) -> dict:
    factor = changed["changed_factor"]
    key = PRESSURE.get(factor)
    speedup = number(reference["summary"], "sim_cycles") / number(changed["summary"], "sim_cycles")
    result = {"reference": reference["row_id"], "row_id": changed["row_id"],
              "factor": factor, "whole_run_speedup": speedup,
              "pressure_counter": key, "evidence": "missing_pressure_counter"}
    if key and key in reference["summary"] and key in changed["summary"]:
        before, after = number(reference["summary"], key), number(changed["summary"], key)
        result.update(pressure_before=before, pressure_after=after)
        result["evidence"] = ("traffic_count_changed_not_pressure" if factor == "hbm_request_bytes" else
                              "inactive_reference_resource" if before == 0 else
                              "pressure_reduced" if after < before else "no_pressure_reduction")
    return result


def discrete_knee(rows: list[dict], threshold: float) -> int | None:
    # First sampled count at which end-to-end efficiency falls below threshold.
    # Require a preceding unsaturated point; all-saturated means left-censored.
    previously_unsaturated = False
    for row in sorted(rows, key=lambda x: int(x["ssd_count"])):
        ratio = row["whole_run_miops"] / float(row["target_miops"])
        if ratio >= threshold:
            previously_unsaturated = True
        elif previously_unsaturated:
            return int(row["ssd_count"])
    return None


def analyze(rows: list[dict], knee_spec: dict) -> dict:
    pairs, granularity, knees, controls = [], [], [], []
    groups = {}
    equivalent = {}
    for row in rows:
        key = (row["profile"], row["product"], row["ssd_count"], row["mode"])
        groups.setdefault(key, []).append(row)
        settings = tuple(str(row[field.name]) for field in fields(scaling.PlanRow)
                         if field.name not in {"row_id", "campaign", "variation", "changed_factor"})
        settings += (str(row["simulated_logical_requests"]),)
        equivalent.setdefault(settings, []).append(row)
        if row["campaign"] == "hbm_granularity":
            observed = number(row["summary"], "gids_total_dram_cache_fill_native_write_requests")
            expected = (int(row["simulated_logical_requests"]) *
                        math.ceil(int(row["request_bytes"]) / int(row["hbm_request_bytes"]))
                        if row["mode"] == "full_cold_storage" else 0)
            granularity.append({"row_id": row["row_id"], "fill_native_writes": observed,
                                "expected_fill_native_writes": expected, "match": observed == expected})
    for group in equivalent.values():
        if len(group) < 2:
            continue
        cycles = [number(row["summary"], "sim_cycles") for row in group]
        controls.append({"rows": [row["row_id"] for row in group], "cycles": cycles,
                         "deterministic_match": len(set(cycles)) == 1})
    for key, group in groups.items():
        refs = [r for r in group if r["campaign"] == "one_factor_ablation" and r["variation"] == "reference"]
        if len(refs) == 1:
            for row in group:
                if row["campaign"] == "one_factor_ablation" and row["variation"] != "reference":
                    excluded = {"row_id", "variation", "changed_factor", row["changed_factor"]}
                    same_settings = all(str(refs[0][field.name]) == str(row[field.name])
                                        for field in fields(scaling.PlanRow) if field.name not in excluded)
                    same_work = refs[0]["simulated_logical_requests"] == row["simulated_logical_requests"]
                    if same_settings and same_work:
                        pairs.append(paired_effect(refs[0], row))
                    else:
                        pairs.append({"row_id": row["row_id"], "reference": refs[0]["row_id"],
                                      "evidence": "unmatched_settings_or_work"})
    for profile in knee_spec["profiles"]:
        selected = [r for r in rows if r["profile"] == profile and
                    r["product"] == knee_spec["synthetic_product"]]
        by_variation = {}
        for row in selected:
            by_variation.setdefault(row["variation"], []).append(row)
        for variation in knee_spec["relief_variations"]:
            ref, relieved = by_variation.get("reference", []), by_variation.get(variation, [])
            complete = all({int(r["ssd_count"]) for r in group} == set(knee_spec["ssd_counts"])
                           for group in (ref, relieved))
            full = complete and all(r["full_size"] for r in ref + relieved)
            threshold = knee_spec["knee_target_ratio_threshold"]
            base_knee = discrete_knee(ref, threshold) if complete else None
            new_knee = discrete_knee(relieved, threshold) if complete else None
            supported = [p for p in pairs if p["row_id"] in {r["row_id"] for r in relieved}
                         and p["evidence"] == "pressure_reduced"
                         and p["whole_run_speedup"] >= knee_spec["minimum_relief_speedup"]]
            crossing_support = [p for p in supported if p["row_id"] in
                                {r["row_id"] for r in relieved if int(r["ssd_count"]) == base_knee}]
            knees.append({"profile": profile, "variation": variation,
                          "complete_counts": complete, "full_size": full,
                          "reference_discrete_knee": base_knee,
                          "relieved_discrete_knee": new_knee,
                          "supported_relief_points": len(supported),
                          "supported_crossing_points": len(crossing_support),
                          "claim": "observed_knee_moves_right" if full and crossing_support and
                          base_knee is not None and new_knee is not None and new_knee > base_knee
                          else "inconclusive_or_no_observed_shift"})
    return {"valid_rows": len(rows), "full_size_rows": sum(r["full_size"] for r in rows),
            "independent_configurations": len(equivalent), "repeated_controls": controls,
            "hardware_mse": None, "evidence_class": "integrated_mechanism_validation",
            "interpretation": "Whole-run throughput counts logical requests (million/s), including cache hits, and includes startup/drain; cache-only logical throughput is not SSD IOPS. Input-envelope error is not hardware error. Missing pressure or inactive resources do not establish causality. Knees are discrete and may be outside the sampled range.",
            "one_factor_pairs": pairs, "hbm_granularity": granularity, "knees": knees,
            "throughput": [{"row_id": r["row_id"], "whole_run_miops": r["whole_run_miops"],
                            "full_size": r["full_size"]} for r in rows]}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("aggregates", nargs="+", type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--require-full-size", action="store_true")
    args = parser.parse_args()
    rows, failures = load_rows(args.aggregates)
    report = analyze(rows, read_frozen(KNEE_MANIFEST))
    if not rows:
        failures.append("no validated rows")
    if args.require_full_size and any(not row["full_size"] for row in rows):
        failures.append("smoke rows cannot satisfy full-size analysis")
    if any(not row["match"] for row in report["hbm_granularity"]):
        failures.append("HBM fill granularity accounting mismatch")
    if any(not row["deterministic_match"] for row in report["repeated_controls"]):
        failures.append("equivalent cross-campaign controls have different cycle counts")
    report["failures"] = failures
    report["status"] = "FAIL" if failures else "DESCRIPTIVE_ONLY"
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n")
    print(f"{report['status']}: {len(rows)} validated rows, {report['full_size_rows']} full-size; {args.out}")
    return int(bool(failures))


if __name__ == "__main__":
    raise SystemExit(main())
