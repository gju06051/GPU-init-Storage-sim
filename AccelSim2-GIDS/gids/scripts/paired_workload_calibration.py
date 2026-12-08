#!/usr/bin/env python3
"""Offline, predeclared physical/simulator workload comparisons; never launch or fit.

The plan is the comparison contract, not an executable benchmark manifest. Both
run bundles bind to canonical_digest(plan). A template/unfrozen plan is valid but
cannot produce calibration scores. Ready cases pin common workload/data artifacts;
backend-specific binary artifacts may differ. Each physical repetition needs its
own raw artifact (a shared multi-run log must first be exported per repetition).

All relative artifact paths resolve against base_dir (CLI: the plan directory).
Hashes establish integrity, not truthful measurement, causality, timing equivalence
or repeat independence. Physical provenance, counter mapping and correctness still
require human review. READY_FOR_REVIEW never means hardware calibrated.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
import json
import math
from pathlib import Path
import statistics
import sys

from compare_stage1_v2_metrics import canonical_digest, group_metrics, read_bundle


SIGNATURE_FIELDS = ("workload", "dataset", "parameters", "placement", "roi", "cache",
                    "profile", "measurement_protocol")
DESCRIPTORS = ("unit", "window", "population")
PHYSICAL_IO_PATHS = {"bam_gpu_initiated", "gids_gpu_initiated", "native_gpu_memory",
                     "host_initiated_gds", "host_posix", "cpu_reference",
                     "external_storage_io"}
REQUIRED_SOURCE_ROLES = {"workload_source", "dataset"}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def text(value, name):
    require(isinstance(value, str) and bool(value.strip()), "missing_text:" + name)
    return value


def digest(value, name):
    require(isinstance(value, str) and len(value) == 64 and
            all(char in "0123456789abcdef" for char in value), "invalid_sha256:" + name)
    return value


def number(value, name):
    require(type(value) in (int, float) and math.isfinite(value) and value >= 0,
            "nonfinite_negative_or_nonnumeric:" + name)
    return float(value)


def finite_json(value, name):
    # Reject booleans masquerading as numbers later, and nonfinite nested values now.
    try:
        json.dumps(value, allow_nan=False, sort_keys=True)
    except (TypeError, ValueError) as error:
        raise ValueError("invalid_json:" + name) from error


def populated(value):
    """Explicit 'not_applicable' is permitted; empty/null semantic fields are not."""
    if value is None:
        return False
    if isinstance(value, str):
        return bool(value.strip())
    if isinstance(value, dict):
        return bool(value) and all(isinstance(key, str) and key.strip() and populated(item)
                                   for key, item in value.items())
    if isinstance(value, list):
        return bool(value) and all(populated(item) for item in value)
    return type(value) in (bool, int, float)


def artifact_registry(artifacts, name):
    require(isinstance(artifacts, list), "invalid_artifact_list:" + name)
    result = {}
    for artifact in artifacts:
        require(isinstance(artifact, dict), "invalid_artifact:" + name)
        role = text(artifact.get("role"), name + ".role")
        require(role not in result, "duplicate_artifact_role:" + role)
        result[role] = digest(artifact.get("sha256"), name + ".sha256")
    return result


def metric_registry(metrics, name):
    require(isinstance(metrics, list) and bool(metrics), "empty_or_invalid_metrics:" + name)
    result = {}
    for metric in metrics:
        require(isinstance(metric, dict), "invalid_metric:" + name)
        metric_id = text(metric.get("metric_id"), "metric_id")
        require(metric_id not in result, "duplicate_metric_id:" + metric_id)
        result[metric_id] = tuple(text(metric.get(field), field) for field in DESCRIPTORS)
    return result


def validate_plan(plan):
    """Validate structure/split isolation, raising ValueError for unsafe contracts."""
    require(isinstance(plan, dict) and type(plan.get("schema_version")) is int and
            plan.get("schema_version") == 1 and plan.get("kind") == "paired_workload_calibration_plan",
            "invalid_plan_schema")
    finite_json(plan, "plan")
    require(type(plan.get("frozen")) is bool, "plan_frozen_must_be_boolean")
    repeats = plan.get("min_hardware_repeats")
    require(type(repeats) is int and repeats >= 3, "at_least_three_hardware_repeats_required")
    require(isinstance(plan.get("cases"), list), "invalid_plan_cases")
    ids, split_groups, signatures = set(), {}, {}
    ready_count = 0
    for case in plan["cases"]:
        require(isinstance(case, dict), "invalid_case")
        case_id = text(case.get("case_id"), "case_id")
        require(case_id not in ids, "duplicate_case_id:" + case_id)
        ids.add(case_id)
        text(case.get("candidate_id"), "candidate_id")
        split = case.get("split")
        require(split in {"fit", "holdout"}, "invalid_fit_holdout_split:" + case_id)
        split_group = text(case.get("split_group"), "split_group")
        require(split_groups.get(split_group, split) == split,
                "split_group_leaks_across_fit_holdout:" + split_group)
        split_groups[split_group] = split
        require(type(case.get("ready_to_run")) is bool, "ready_to_run_must_be_boolean")
        issues = case.get("readiness_issues")
        require(isinstance(issues, list) and all(isinstance(item, str) and item.strip() for item in issues),
                "invalid_readiness_issues:" + case_id)
        signature = case.get("signature")
        require(isinstance(signature, dict), "invalid_signature:" + case_id)
        require(all(isinstance(signature.get(field), dict) and bool(signature[field])
                    for field in SIGNATURE_FIELDS), "missing_signature_section:" + case_id)
        # Even differently named cases cannot put one exact condition in both splits.
        signature_id = canonical_digest(signature)
        require(signatures.get(signature_id, split) == split,
                "condition_leaks_across_fit_holdout:" + case_id)
        signatures[signature_id] = split
        sources = artifact_registry(case.get("source_artifacts"), "plan_source_artifacts")
        metric_registry(case.get("metrics"), "plan_metrics")
        if case["ready_to_run"]:
            ready_count += 1
            require(not issues, "ready_case_has_readiness_issues:" + case_id)
            require(populated(signature), "ready_signature_contains_unresolved_values:" + case_id)
            require(REQUIRED_SOURCE_ROLES.issubset(sources), "ready_case_missing_workload_or_dataset_digest:" + case_id)
            require(signature["placement"].get("io_path") in PHYSICAL_IO_PATHS,
                    "unsupported_physical_io_path:" + case_id)
            profile = signature["profile"]
            text(profile.get("gpu_model"), "profile.gpu_model")
            text(profile.get("storage_device_model"), "profile.storage_device_model")
            count = profile.get("storage_device_count")
            require(type(count) is int and count >= 0, "invalid_storage_device_count:" + case_id)
            require((count == 0) == (profile["storage_device_model"] == "not_applicable"),
                    "storage_model_count_inconsistent:" + case_id)
    return {"status": "VALID_PLAN", "plan_digest": canonical_digest(plan),
            "frozen": plan["frozen"], "case_count": len(ids), "ready_case_count": ready_count,
            "template_case_count": len(ids) - ready_count,
            "experiment_ready": plan["frozen"] and bool(ids) and ready_count == len(ids)}


def hash_artifact(artifact, base_dir, cache):
    require(isinstance(artifact, dict), "invalid_run_artifact")
    expected = digest(artifact.get("sha256"), "artifact.sha256")
    name = text(artifact.get("path"), "artifact.path")
    path = Path(name)
    path = ((Path(base_dir) / path) if not path.is_absolute() else path).resolve()
    require(path.is_file(), "artifact_not_regular_file:" + str(path))
    stat = path.stat()
    stamp = (str(path), stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns)
    if stamp not in cache:
        hasher = hashlib.sha256()
        with path.open("rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                hasher.update(chunk)
        after = path.stat()
        require((after.st_dev, after.st_ino, after.st_size, after.st_mtime_ns, after.st_ctime_ns) == stamp[1:],
                "artifact_changed_during_hash:" + str(path))
        cache[stamp] = hasher.hexdigest()
    require(cache[stamp] == expected, "artifact_hash_mismatch:" + str(path))
    return {"path": str(path), "sha256": expected}


def validate_runs(bundle, run_kind, plan, cases, base_dir, cache):
    require(isinstance(bundle, dict) and type(bundle.get("schema_version")) is int and
            bundle.get("schema_version") == 1 and bundle.get("kind") == "paired_workload_runs" and
            bundle.get("run_kind") == run_kind, "invalid_run_bundle_schema:" + run_kind)
    finite_json(bundle, run_kind)
    require(bundle.get("plan_digest") == canonical_digest(plan), "run_plan_digest_mismatch:" + run_kind)
    require(isinstance(bundle.get("runs"), list), "invalid_runs:" + run_kind)
    result, ids, raw_paths, raw_hashes = [], set(), set(), set()
    for run in bundle["runs"]:
        require(isinstance(run, dict), "invalid_run")
        run_id = text(run.get("run_id"), "run_id")
        require(run_id not in ids, "duplicate_run_id:" + run_id)
        ids.add(run_id)
        case_id = run.get("case_id")
        require(case_id in cases, "unknown_run_case:" + str(case_id))
        case = cases[case_id]
        require(run.get("split") == case["split"], "run_split_mismatch:" + run_id)
        # Python equality aliases True with 1 and 1 with 1.0; the predeclared
        # contract uses canonical JSON and must preserve those distinctions.
        require(canonical_digest(run.get("signature")) == canonical_digest(case["signature"]),
                "run_signature_mismatch:" + run_id)
        backend = run.get("backend")
        require(isinstance(backend, dict), "missing_run_backend:" + run_id)
        require(backend.get("kind") == ("physical" if run_kind == "hardware" else "simulation"),
                "wrong_backend_kind:" + run_id)
        require(type(backend.get("synthetic_backing")) is bool, "synthetic_backing_must_be_boolean:" + run_id)
        io_path = case["signature"]["placement"].get("io_path")
        require(backend.get("io_path") == io_path, "run_io_path_mismatch:" + run_id)
        if run_kind == "hardware":
            require(backend["synthetic_backing"] is False, "hardware_synthetic_backing_forbidden:" + run_id)
            require(io_path in PHYSICAL_IO_PATHS, "hardware_io_path_not_physical:" + run_id)
        evidence = run.get("evidence")
        require(isinstance(evidence, dict), "missing_run_evidence:" + run_id)
        gates = ["complete", "clean_drain", "correctness_passed", "mapping_reviewed"]
        if run_kind == "hardware":
            gates += ["independent_hardware", "condition_verified"]
        for gate in gates:
            require(type(evidence.get(gate)) is bool, "missing_boolean_evidence:" + gate + ":" + run_id)
        text(evidence.get("tool_version"), "tool_version")
        require(populated(evidence.get("protocol")), "missing_measurement_protocol:" + run_id)
        raw = hash_artifact(evidence.get("raw_artifact"), base_dir, cache)
        if run_kind == "hardware":
            require(raw["path"] not in raw_paths and raw["sha256"] not in raw_hashes,
                    "duplicate_hardware_raw_evidence:" + run_id)
        raw_paths.add(raw["path"])
        raw_hashes.add(raw["sha256"])
        sources = artifact_registry(evidence.get("source_artifacts"), "run_source_artifacts")
        planned_sources = artifact_registry(case["source_artifacts"], "plan_source_artifacts")
        require(all(sources.get(role) == expected for role, expected in planned_sources.items()),
                "shared_source_artifact_mismatch:" + run_id)
        verified_sources = [dict(hash_artifact(artifact, base_dir, cache), role=artifact["role"])
                            for artifact in evidence["source_artifacts"]]
        planned_metrics = metric_registry(case["metrics"], "plan_metrics")
        observed_metrics = metric_registry(run.get("metrics"), "run_metrics")
        require(observed_metrics == planned_metrics, "metric_descriptor_or_coverage_mismatch:" + run_id)
        values = {}
        for metric in run["metrics"]:
            metric_id = metric["metric_id"]
            require("value" in metric, "metric_value_missing_use_null:" + metric_id)
            if metric["value"] is not None:
                number(metric["value"], metric_id)
                text(metric.get("raw_counter_name"), "raw_counter_name")
            values[metric_id] = metric["value"]
        result.append({"run_id": run_id, "case_id": case_id, "raw_artifact": raw,
                       "source_artifacts": verified_sources, "values": values,
                       "failed_gates": [gate for gate in gates if not evidence[gate]]})
    return result


def compare(plan, simulation_runs, hardware_runs, base_dir=Path(".")):
    """Return grouped statistics only for matched, complete, reviewed observations."""
    report = {"schema_version": 1, "kind": "paired_workload_calibration_report", "status": "NOT_READY",
              "hardware_mse": None, "hardware_mse_scope": "No pooled score; see exact-signature per-group metrics",
              "hardware_calibrated": False, "hardware_accuracy_established": False,
              "automatic_fitting_performed": False, "errors": [], "readiness_issues": [],
              "groups": [], "per_condition": [],
              "limitations": [
                  "Hashes verify supplied bytes, not physical provenance or truthful measurement values.",
                  "Counter mapping, output correctness, condition alignment and repeat independence require human review.",
                  "At least three raw repetition artifacts are required; this is not proof of statistical independence.",
                  "Simulator means are references, not independent hardware repetitions.",
                  "No confidence interval, unobserved percentile, acceptance threshold or calibration claim is inferred.",
                  "Metrics with different signatures, units, ROI windows, populations or fit/holdout splits are never pooled."]}
    try:
        summary = validate_plan(plan)
        report["plan"] = summary
        cases = {case["case_id"]: case for case in plan["cases"]}
        cache = {}
        sim = validate_runs(simulation_runs, "simulation", plan, cases, base_dir, cache)
        hardware = validate_runs(hardware_runs, "hardware", plan, cases, base_dir, cache)
        forbidden_hashes = {artifact["sha256"] for run in sim
                            for artifact in [run["raw_artifact"], *run["source_artifacts"]]}
        forbidden_paths = {artifact["path"] for run in sim
                           for artifact in [run["raw_artifact"], *run["source_artifacts"]]}
        require(not any(run["raw_artifact"]["sha256"] in forbidden_hashes or
                        run["raw_artifact"]["path"] in forbidden_paths for run in hardware),
                "hardware_raw_reuses_simulator_evidence")
        report["input_digests"] = {"simulation": canonical_digest(simulation_runs),
                                   "hardware": canonical_digest(hardware_runs)}
        if not plan["frozen"]:
            report["readiness_issues"].append({"reason": "plan_not_frozen_no_scores"})
        if not cases:
            report["readiness_issues"].append({"reason": "plan_has_no_cases"})
        by_kind = {}
        for kind, runs in (("simulation", sim), ("hardware", hardware)):
            by_kind[kind] = defaultdict(list)
            for run in runs:
                by_kind[kind][run["case_id"]].append(run)
                if run["failed_gates"]:
                    report["readiness_issues"].append({"reason": "run_evidence_gate_failed", "run_kind": kind,
                        "case_id": run["case_id"], "run_id": run["run_id"], "failed_gates": run["failed_gates"]})
        groups = defaultdict(list)
        expected = sum(len(case["metrics"]) for case in cases.values())
        for case_id, case in cases.items():
            if not case["ready_to_run"]:
                report["readiness_issues"].append({"case_id": case_id, "reason": "case_not_ready",
                                                    "details": case["readiness_issues"]})
                continue
            if not plan["frozen"]:
                continue
            sim_case, hw_case = by_kind["simulation"][case_id], by_kind["hardware"][case_id]
            # A failed run is evidence of an unresolved condition, never silently dropped.
            if any(run["failed_gates"] for run in sim_case + hw_case):
                continue
            for metric in case["metrics"]:
                metric_id = metric["metric_id"]
                sim_samples = [run for run in sim_case if run["values"][metric_id] is not None]
                hw_samples = [run for run in hw_case if run["values"][metric_id] is not None]
                if len(sim_samples) != len(sim_case) or len(hw_samples) != len(hw_case):
                    report["readiness_issues"].append({"case_id": case_id, "metric_id": metric_id,
                                                      "reason": "unavailable_metric_value"})
                    continue
                if not sim_samples or len(hw_samples) < plan["min_hardware_repeats"]:
                    report["readiness_issues"].append({"case_id": case_id, "metric_id": metric_id,
                        "reason": "missing_simulation_or_insufficient_hardware_repeats",
                        "simulation_runs": len(sim_samples), "hardware_repeats": len(hw_samples)})
                    continue
                sim_values = [number(run["values"][metric_id], metric_id) for run in sim_samples]
                hw_values = [number(run["values"][metric_id], metric_id) for run in hw_samples]
                sim_mean, hw_mean = statistics.fmean(sim_values), statistics.fmean(hw_values)
                stdev = statistics.stdev(hw_values)
                row = {"case_id": case_id, "condition_id": canonical_digest(case["signature"]),
                       "candidate_id": case["candidate_id"], "metric_id": metric_id, "split": case["split"],
                       "simulation_mean": sim_mean, "hardware_mean": hw_mean, "delta": sim_mean - hw_mean,
                       "hardware_n": len(hw_values), "hardware_sample_stdev": stdev,
                       "hardware_mean_standard_error": stdev / math.sqrt(len(hw_values)),
                       "simulation_observation_count": len(sim_values),
                       "simulation_run_ids": [run["run_id"] for run in sim_samples],
                       "hardware_run_ids": [run["run_id"] for run in hw_samples],
                       "hardware_artifacts": [run["raw_artifact"] for run in hw_samples]}
                group = dict(candidate_id=case["candidate_id"], signature=case["signature"],
                             split=case["split"], **metric)
                group_id = canonical_digest(group)
                groups[group_id].append((group, row))
                report["per_condition"].append(row)
        for group_id, entries in sorted(groups.items()):
            report["groups"].append({"group_id": group_id, "group": entries[0][0],
                                     "metrics": group_metrics([row for _, row in entries])})
        report["coverage"] = {"planned_case_metrics": expected,
                              "scored_case_metrics": len(report["per_condition"]),
                              "unscored_case_metrics": expected - len(report["per_condition"])}
        if expected and len(report["per_condition"]) == expected and not report["readiness_issues"]:
            report["status"] = "READY_FOR_REVIEW"
        json.dumps(report, allow_nan=False)
    except (OSError, ValueError, KeyError, TypeError, AttributeError, OverflowError, statistics.StatisticsError) as error:
        report.update(status="INVALID", hardware_mse=None, groups=[], per_condition=[], errors=[str(error)])
        report.pop("coverage", None)
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    validation = subparsers.add_parser("validate", help="Validate a preparation plan without executing it")
    validation.add_argument("--plan", type=Path, required=True)
    comparison = subparsers.add_parser("compare", help="Compare existing, condition-matched evidence offline")
    comparison.add_argument("--plan", type=Path, required=True)
    comparison.add_argument("--sim", type=Path, required=True)
    comparison.add_argument("--hardware", type=Path, required=True)
    comparison.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.command == "compare" and args.out.exists():
        parser.error("output already exists; preserve previous comparison")
    try:
        plan = read_bundle(args.plan)
        if args.command == "validate":
            result = validate_plan(plan)
        else:
            result = compare(plan, read_bundle(args.sim), read_bundle(args.hardware), args.plan.parent)
    except (OSError, ValueError, TypeError) as error:
        result = {"schema_version": 1, "status": "INVALID", "hardware_mse": None, "errors": [str(error)], "groups": []}
    if args.command == "compare":
        args.out.parent.mkdir(parents=True, exist_ok=True)
        with args.out.open("x", encoding="utf-8") as stream:
            json.dump(result, stream, indent=2, sort_keys=True, ensure_ascii=False, allow_nan=False)
            stream.write("\n")
        print(json.dumps({"status": result["status"], "hardware_mse": result["hardware_mse"], "out": str(args.out)}))
    else:
        print(json.dumps(result, sort_keys=True))
    return 1 if result["status"] == "INVALID" else 2 if result["status"] == "NOT_READY" else 0


if __name__ == "__main__":
    sys.exit(main())
