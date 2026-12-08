#!/usr/bin/env python3
"""Revalidate v2 raw evidence and report 3-way/one-resource sensitivity.

Input-envelope agreement is never hardware MSE. System observations remain
context-only until independent, workload-matched hardware samples exist.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import analyze_stage1_ssd_scaling as native_analysis
import run_stage1_fidelity_v2 as v2
import run_stage1_ssd_scaling_matrix as scaling


def read_stdout_tail(path: str, limit: int = 8 * 1024 * 1024) -> str:
    """Read only the final stats tail, not multi-day progress histories."""
    with Path(path).open("rb") as source:
        source.seek(0, 2)
        source.seek(max(0, source.tell() - limit))
        return source.read().decode("utf-8", errors="replace")


def runtime_errors(row, summary, feature_profile, expected):
    # Missing validator/config evidence is failure, never 'unsupported but PASS'.
    try:
        from run_stage1_v2_native_validation import feature_profile_errors
        return feature_profile_errors(summary, read_stdout_tail(summary["stdout"]),
                                      feature_profile, expected, row.mode)
    except (ImportError, AttributeError, KeyError, OSError, ValueError) as error:
        return ["missing_v2_runtime_evidence:" + str(error)]


def load_campaign(root: Path):
    plan = json.loads((root / "plan.json").read_text())
    spec, base = v2.load_inputs(Path(plan["extension"]))
    if plan["extension_digest"] != v2.digest(spec):
        raise ValueError("v2 extension changed since planning")
    if plan["feature_profiles"] != {
            name: v2.feature_environment(name) for name in plan["feature_profiles"]}:
        raise ValueError("feature profile definitions changed since planning")
    # Rebuild the canonical superset, then validate each selected group exactly.
    canonical = {group["group_id"]: group for group in v2.build_groups(
        spec, base, root, feature_profiles=list(plan["feature_profiles"]),
        full=plan["full_size"])}
    seen, rows, failures, incomplete = set(), [], [], []
    if plan["expected_rows"] != sum(group["expected_rows"] for group in plan["groups"]):
        raise ValueError("planned row count mismatch")
    for group in plan["groups"]:
        group_id = group["group_id"]
        if group_id in seen or canonical.get(group_id) != group:
            raise ValueError(f"duplicate/noncanonical group: {group_id}")
        seen.add(group_id)
        manifest_path = Path(group["manifest"])
        expected_manifest = v2.derived_manifest(spec, base, group["product"], group["ssd_count"])
        if v2.read_frozen(manifest_path) != expected_manifest:
            raise ValueError(f"derived manifest differs from fixed device inputs: {group_id}")
        aggregate = Path(group["out_dir"]) / "aggregate_summary.csv"
        if not aggregate.is_file():
            incomplete.append(group_id)
            continue
        with v2.native_adapter(group["feature_profile"]):
            valid, failed = native_analysis.load_rows([aggregate])
        failures.extend(f"{group_id}: {error}" for error in failed)
        if {record["row_id"] for record in valid} != set(group["expected_row_ids"]):
            incomplete.append(group_id)
        for record in valid:
            row = native_analysis.plan_from_record(record)
            expected = int(record["simulated_logical_requests"])
            if expected != group["logical_requests_per_row"]:
                failures.append(f"{group_id}/{row.row_id}: work shape differs from v2 plan")
                continue
            runtime = runtime_errors(row, record["summary"], group["feature_profile"], expected)
            if runtime:
                failures.extend(f"{group_id}/{row.row_id}: {error}" for error in runtime)
                continue
            ledger = v2.io_ledger(row, record["summary"], expected)
            if ledger["errors"]:
                failures.extend(f"{group_id}/{row.row_id}: {error}" for error in ledger["errors"])
                continue
            record.update(group_id=group_id, feature_profile=group["feature_profile"],
                          io_ledger=ledger, independent_hardware_sample=False)
            rows.append(record)
    return rows, spec, plan, failures, incomplete


def describe(rows, spec):
    groups, triples, effects, comparisons, knees = {}, [], [], [], []
    for row in rows:
        key = (row["feature_profile"], row["profile"], row["product"], int(row["ssd_count"]))
        groups.setdefault(key, []).append(row)
    for key, group in groups.items():
        baseline = {row["mode"]: row for row in group if row["campaign"] == "ssd_scaling"}
        common = dict(zip(("feature_profile", "profile", "product", "ssd_count"), key))
        complete = set(baseline) == set(spec["modes"])
        triples.append(dict(common, complete_three_way=complete,
                            full_size=complete and all(row["full_size"] for row in baseline.values()),
                            results={mode: {"cycles": float(row["summary"]["sim_cycles"]),
                                            "whole_run_miops": row["whole_run_miops"],
                                            "io_ledger": row["io_ledger"]}
                                     for mode, row in baseline.items()},
                            interpretation="Paired end-to-end paths; cycles are not an additive exclusive cost breakdown"))
        refs = [row for row in group if row["campaign"] == "one_factor_ablation" and row["variation"] == "reference"]
        if len(refs) == 1:
            for row in group:
                if row["campaign"] == "one_factor_ablation" and row["variation"] != "reference":
                    effects.append(dict(common, **native_analysis.paired_effect(refs[0], row)))
    # Feature-pair comparisons retain the same resource and work settings.
    for row in rows:
        if row["feature_profile"] == "sidecar_baseline":
            continue
        matching = [ref for ref in rows if ref["feature_profile"] == "sidecar_baseline"
                    and all(ref[name] == row[name] for name in
                            ("profile", "product", "ssd_count", "mode", "campaign", "variation", "simulated_logical_requests"))]
        if len(matching) == 1:
            comparisons.append({"profile": row["profile"], "product": row["product"],
                                "ssd_count": int(row["ssd_count"]), "mode": row["mode"],
                                "variation": row["variation"], "feature_profile": row["feature_profile"],
                                "baseline_cycles": float(matching[0]["summary"]["sim_cycles"]),
                                "changed_cycles": float(row["summary"]["sim_cycles"]),
                                "speedup": float(matching[0]["summary"]["sim_cycles"]) / float(row["summary"]["sim_cycles"]),
                                "full_size": row["full_size"] and matching[0]["full_size"]})
    for feature, profile, product in sorted({key[:3] for key in groups}):
        selected = [row for row in rows if
                    (row["feature_profile"], row["profile"], row["product"]) == (feature, profile, product)
                    and row["campaign"] == "one_factor_ablation"]
        required = set(spec["device_service_inputs"][product]["ssd_counts"])
        reference = [row for row in selected if row["variation"] == "reference"]
        for variation in spec["relief_variations"]:
            changed = [row for row in selected if row["variation"] == variation]
            complete = all({int(row["ssd_count"]) for row in group} == required for group in (reference, changed))
            full = complete and all(row["full_size"] for row in reference + changed)
            first = native_analysis.discrete_knee(reference, .9) if complete else None
            second = native_analysis.discrete_knee(changed, .9) if complete else None
            support = [effect for effect in effects if effect["feature_profile"] == feature
                       and effect["profile"] == profile and effect["product"] == product
                       and effect["ssd_count"] == first and effect["evidence"] == "pressure_reduced"
                       and effect["whole_run_speedup"] >= 1.02
                       and effect["row_id"] in {row["row_id"] for row in changed}]
            knees.append({"feature_profile": feature, "profile": profile, "product": product,
                          "variation": variation, "required_ssd_counts": sorted(required),
                          "complete_counts": complete, "full_size": full,
                          "efficiency_threshold": .9, "reference_knee": first,
                          "relieved_knee": second,
                          "claim": "observed_knee_moves_right" if full and support and first is not None
                          and second is not None and second > first else "inconclusive_or_no_observed_shift"})
    return {"valid_rows": len(rows), "full_size_rows": sum(row["full_size"] for row in rows),
            "three_way": triples, "one_factor_effects": effects,
            "feature_comparisons": comparisons, "knees": knees,
            "hardware_mse": None,
            "hardware_mse_reason": "Effective device inputs and paper observations are not independent workload-matched hardware samples",
            "system_observations": spec["system_observations"],
            "observation_usage": "context only; never passed to simulator and not fitted",
            "evidence_class": spec["evidence_class"]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--campaign", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    try:
        rows, spec, plan, failures, incomplete = load_campaign(args.campaign.resolve())
        report = describe(rows, spec)
        report.update(expected_rows=plan["expected_rows"], failures=failures, incomplete_groups=incomplete,
                      status="VALIDATED_MECHANISM_ONLY" if not failures and not incomplete and len(rows) == plan["expected_rows"]
                      else "INCOMPLETE_OR_INVALID")
    except (OSError, ValueError, KeyError, TypeError) as error:
        report = {"status": "INVALID", "hardware_mse": None, "failures": [str(error)]}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({key: report[key] for key in ("status", "hardware_mse", "failures")}))
    return int(report["status"] != "VALIDATED_MECHANISM_ONLY")


if __name__ == "__main__":
    raise SystemExit(main())
