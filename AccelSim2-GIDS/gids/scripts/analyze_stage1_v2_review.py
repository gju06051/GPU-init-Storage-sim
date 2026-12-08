#!/usr/bin/env python3
"""Strict review evidence, address-stable causal contrasts and startup trends."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import analyze_stage1_ssd_scaling as original_analysis
import run_stage1_ssd_scaling_matrix as scaling
import run_stage1_v2_review as review
import run_stage1_fidelity_v2 as v2


def stdout_tail(path):
    with Path(path).open("rb") as source:
        source.seek(0, 2)
        source.seek(max(0, source.tell() - 8 * 1024 * 1024))
        return source.read().decode("utf-8", errors="replace")


def verify_row(item, spec_path):
    from stage1_v2_review_validation import review_runtime_stats
    row = scaling.PlanRow(**item["plan_row"])
    manifest = v2.read_frozen(Path(item["manifest"]))
    command, budget = review.command_for(item, manifest)
    out = Path(item["out_dir"])
    provenance_path = out / "provenance.json"
    provenance = json.loads(provenance_path.read_text())
    errors = scaling.verify_row_provenance(provenance_path, row, manifest, item["requests"], command, verify_current_inputs=True)
    # Verifying only files listed by a record permits an accidentally omitted
    # dependency to go unnoticed. Reconstruct the complete required input set.
    current_inputs = review.capture_inputs(manifest, Path(item["manifest"]), spec_path)
    if provenance.get("identity", {}).get("inputs") != current_inputs:
        errors.append("required_input_dependency_set_mismatch")
    if json.loads((out / "review_row.json").read_text()) != dict(item, command=command, budget=budget):
        errors.append("executed_review_descriptor_mismatch")
    summary = scaling.read_first_csv_row(out / "summary.csv")
    summary.update(scaling.extract_per_device_ssd_stats(summary))
    errors += review.semantic_errors(item, summary)
    if errors:
        raise ValueError(";".join(sorted(set(errors))))
    cycles = scaling.strict_nonnegative_integer(summary.get("sim_cycles"), "sim_cycles")
    if cycles <= 0:
        raise ValueError("zero completed cycles")
    runtime = review_runtime_stats(stdout_tail(summary["stdout"]))
    fingerprints = {str(partition): fields["control_layout_fingerprint"] for partition, fields in runtime.items()}
    record = dict(item, summary=summary, runtime=runtime, layout_fingerprint=fingerprints,
                  cycles=cycles, whole_run_miops=item["requests"] * row.core_clock_mhz / cycles,
                  completion_window_miops=float(summary["analysis_gids_storage_completion_window_miops"])
                  if summary.get("analysis_gids_storage_completion_window_miops") else None,
                  source_digest=current_inputs["source_digest"], binaries=current_inputs["binary_files"],
                  identity_digest=provenance["identity_digest"],
                  full_size=item["requests"] == row.logical_requests,
                  io_ledger=v2.io_ledger(row, summary, item["requests"]))
    return record


def load_campaigns(roots):
    records, failures, missing, campaigns, seen = [], [], [], [], set()
    authoritative_spec = None
    for root in roots:
        root = Path(root).resolve()
        plan = json.loads((root / "plan.json").read_text())
        spec_path = Path(plan["manifest"])
        spec, parent, base = review.load_inputs(spec_path)
        if plan["schema_version"] != 3 or plan["manifest_digest"] != v2.digest(spec):
            raise ValueError("review manifest identity changed")
        if authoritative_spec is not None and authoritative_spec != spec:
            raise ValueError("mixed review specifications cannot be merged")
        authoritative_spec = spec
        expected = review.build_plan(spec, parent, base, root, **plan["selection"])
        if plan["rows"] != expected or plan["expected_rows"] != len(expected):
            raise ValueError("noncanonical or truncated review plan")
        campaigns.append({"path": str(root), "expected_rows": len(expected), "selection": plan["selection"]})
        for item in expected:
            label = item["review_id"]
            if label in seen:
                raise ValueError("duplicate row across campaigns; replicas must be analyzed separately: " + label)
            seen.add(label)
            row = item["plan_row"]
            expected_manifest = review.derived_manifest(spec, parent, base, row["product"], row["ssd_count"])
            if v2.read_frozen(Path(item["manifest"])) != expected_manifest:
                raise ValueError("derived service/geometry input differs from frozen review")
            if not (Path(item["out_dir"]) / "provenance.json").is_file():
                missing.append(label)
                continue
            try:
                records.append(verify_row(item, spec_path))
            except (OSError, ValueError, KeyError, TypeError, ImportError) as error:
                failures.append({"review_id": label, "error": str(error)})
    if authoritative_spec is None:
        raise ValueError("no campaigns selected")
    return records, authoritative_spec, campaigns, failures, missing


def pair_key(record):
    row = record["plan_row"]
    return (row["profile"], row["product"], row["ssd_count"], record["requests"], row["mode"])


def compatible_work(before, after):
    ignored = {"row_id", "campaign", "variation", "changed_factor"}
    return (before["requests"] == after["requests"]
            and before["workload_window"] == after["workload_window"]
            and before["source_digest"] == after["source_digest"]
            and before["binaries"] == after["binaries"]
            and all(before["plan_row"][key] == after["plan_row"][key]
                    for key in before["plan_row"] if key not in ignored))


def feature_effects(records, spec):
    groups = {}
    for record in records:
        if record["kind"] in {"scaling", "feature_ablation"}:
            groups.setdefault(pair_key(record), {})[record["feature"]] = record
    effects = []
    for key, group in groups.items():
        if key[-1] != "full_cold_storage":
            continue
        for contrast in spec["feature_contrasts"]:
            before, after = group.get(contrast["reference"]), group.get(contrast["changed"])
            if before is None or after is None:
                continue
            changed = {name for name in before["feature_environment"]
                       if before["feature_environment"][name] != after["feature_environment"][name]}
            flags_ok = changed == {contrast["only_environment_change"]}
            geometry_ok = (contrast["only_environment_change"] == "GIDS_CONTROL_SHARED_ADDRESSES"
                           or before["layout_fingerprint"] == after["layout_fingerprint"])
            eligible = flags_ok and geometry_ok and compatible_work(before, after)
            effects.append({"profile": key[0], "product": key[1], "ssd_count": key[2], "requests": key[3],
                            "contrast": contrast["id"], "reference": before["review_id"], "changed": after["review_id"],
                            "one_flag_changed": flags_ok, "geometry_compatible": geometry_ok,
                            "reference_cycles": before["cycles"], "changed_cycles": after["cycles"],
                            "speedup": before["cycles"] / after["cycles"] if eligible else None,
                            "claim": "isolated_model_feature_effect_at_this_workload" if eligible else "invalid_pair",
                            "mechanism_isolation": (
                                "coupled_gate_and_rmw_traffic_not_serialization_only"
                                if contrast["only_environment_change"] == "GIDS_METADATA_ATOMIC_SERIALIZATION"
                                and before["feature_environment"].get("GIDS_METADATA_ATOMIC_TRAFFIC", "legacy") == "legacy"
                                else "explicit_feature_comparison"),
                            "shared_alias_note": "Address alias change is intentional; atomic serialization is held off"
                            if contrast["only_environment_change"] == "GIDS_CONTROL_SHARED_ADDRESSES" else None})
    return effects


def resource_effects(records):
    groups, effects = {}, []
    for record in records:
        if record["kind"] == "relief":
            groups.setdefault(pair_key(record), []).append(record)
    for key, group in groups.items():
        refs = [row for row in group if row["plan_row"]["variation"] == "reference"]
        if len(refs) != 1:
            continue
        before = refs[0]
        for after in group:
            factor = after["plan_row"]["changed_factor"]
            if after is before:
                continue
            ignored = {"row_id", "variation", "changed_factor", factor}
            one_factor = all(before["plan_row"][field] == after["plan_row"][field]
                             for field in before["plan_row"] if field not in ignored)
            geometry = before["layout_fingerprint"] == after["layout_fingerprint"]
            same_features = before["feature_environment"] == after["feature_environment"]
            same_window = before["workload_window"] == after["workload_window"]
            same_inputs = before["source_digest"] == after["source_digest"] and before["binaries"] == after["binaries"]
            raw = original_analysis.paired_effect(
                {"row_id": before["review_id"], "summary": before["summary"]},
                {"row_id": after["review_id"], "summary": after["summary"], "changed_factor": factor})
            eligible = one_factor and geometry and same_features and same_inputs and same_window
            effects.append(dict(raw, profile=key[0], product=key[1], ssd_count=key[2], requests=key[3],
                                identical_physical_layout=geometry, one_resource_changed=one_factor,
                                causal_pair_valid=eligible,
                                claim="invalid_geometry_or_input_pair" if not eligible else
                                "resource_sensitivity_with_pressure" if raw["evidence"] == "pressure_reduced" and raw["whole_run_speedup"] >= 1.02 else
                                "inactive_resource_negative_control" if raw["evidence"] == "inactive_reference_resource" else
                                "no_material_supported_relief"))
    return effects


def startup_ladder(records):
    groups = {}
    for record in records:
        if record["feature"] == "native_full" and record["kind"] in {"scaling", "size_ladder", "pilot4096"}:
            key = pair_key(record)
            # Full runs intentionally use a different fixed cache/window. They
            # are never another point on the bounded16MiB startup ladder.
            groups.setdefault(key[:3] + key[4:] + (record["workload_window"]["series"],), []).append(record)
    results = []
    for key, group in groups.items():
        if len(group) < 2:
            continue
        group.sort(key=lambda item: item["requests"])
        fixed_windows = {v2.digest(row["workload_window"]) for row in group}
        same_runtime = len({row["source_digest"] for row in group}) == 1 and len({v2.digest(row["binaries"]) for row in group}) == 1
        same_window = len(fixed_windows) == 1
        samples = [{"requests": row["requests"], "cycles": row["cycles"],
                    "cycles_per_request": row["cycles"] / row["requests"],
                    "whole_run_miops": row["whole_run_miops"], "completion_window_miops": row["completion_window_miops"]}
                   for row in group]
        results.append({"profile": key[0], "product": key[1], "ssd_count": key[2], "mode": key[3],
                        "cache_series": key[4],
                        "fixed_cache_window": same_window, "same_runtime_inputs": same_runtime,
                        "cache_window": group[0]["workload_window"] if same_window else None,
                        "samples": samples, "whole_run_throughput_ratio_last_over_first": samples[-1]["whole_run_miops"] / samples[0]["whole_run_miops"] if same_window and same_runtime else None,
                        "claim": "workload_size_dependence_only_not_steady_state_or_full_size_acceptance" if same_window and same_runtime else "invalid_mixed_cache_or_runtime_series"})
    return results


def describe(records, spec):
    triples = {}
    for record in records:
        if record["kind"] in {"scaling", "size_ladder", "pilot4096"}:
            key = pair_key(record)
            group = triples.setdefault(key[:4], {})
            group[key[-1]] = {"cycles": record["cycles"], "whole_run_miops": record["whole_run_miops"],
                              "completion_window_miops": record["completion_window_miops"], "io_ledger": record["io_ledger"]}
    return {"valid_rows": len(records), "full_size_rows": sum(row["full_size"] for row in records),
            "request_counts_executed": sorted({row["requests"] for row in records}),
            "three_way": [{"profile": key[0], "product": key[1], "ssd_count": key[2], "requests": key[3],
                            "complete": set(modes) == set(spec["modes"]), "results": modes}
                           for key, modes in triples.items()],
            "feature_effects": feature_effects(records, spec), "resource_effects": resource_effects(records),
            "startup_ladder": startup_ladder(records),
            "hardware_mse": None, "knee_claim": None,
            "hardware_accuracy_eligibility": {"eligible": False, "reason": "No independent condition-matched integrated hardware evidence supplied",
                                               "known_mismatches": ["256/1024/4096 bounded work differs from262144 hardware observations",
                                                                    "published two-Samsung raw observation uses totalQP256 versus this fixedQP128 design",
                                                                    "whole-kernel time is not interchangeable with SSD completion-window throughput",
                                                                    "effective paper-derived service inputs are not an independent unloaded-device holdout",
                                                                    "H100/Gen5 is exploration, not BaM A100/Gen4 reproduction"]},
            "evidence_class": spec["evidence_class"]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--campaign", type=Path, action="append", required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    try:
        records, spec, campaigns, failures, missing = load_campaigns(args.campaign)
        report = describe(records, spec)
        invalid_pairs = [pair for pair in report["feature_effects"] if pair["claim"] == "invalid_pair"]
        invalid_pairs += [pair for pair in report["resource_effects"] if not pair["causal_pair_valid"]]
        invalid_pairs += [pair for pair in report["startup_ladder"] if pair["claim"] == "invalid_mixed_cache_or_runtime_series"]
        report.update(campaigns=campaigns, expected_rows=sum(campaign["expected_rows"] for campaign in campaigns),
                      failures=failures, missing_rows=missing, invalid_pairs=invalid_pairs,
                      status="VALIDATED_BOUNDED_REVIEW_ONLY" if not failures and not missing and not invalid_pairs else "INCOMPLETE_OR_INVALID")
    except (OSError, ValueError, KeyError, TypeError, ImportError) as error:
        report = {"status": "INVALID", "hardware_mse": None, "failures": [str(error)]}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    scaling.write_json(args.out, report)
    print(json.dumps({key: report[key] for key in ("status", "hardware_mse", "failures")}))
    return int(report["status"] != "VALIDATED_BOUNDED_REVIEW_ONLY")


if __name__ == "__main__":
    raise SystemExit(main())
