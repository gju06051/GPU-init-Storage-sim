#!/usr/bin/env python3
"""Offline, condition-matched metric comparisons; never tune a running model.

API: compare(sim, hardware, base_dir=Path('.'), min_hardware_repeats=3).
Both bundles must be sealed with canonical_digest(payload_without_bundle_digest).
Artifact paths are relative to the hardware JSON's directory (or absolute).
Populated hardware observations require raw_counter_name naming the exact
exported counter or explicit derivation formula, plus tool/protocol/configuration.
READY_FOR_REVIEW is not a calibrated/PASS claim; physical provenance, mapping
and statistical independence remain explicit human attestations. Confidence
intervals and unobserved tails are not invented from aggregate counters.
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

DESCRIPTORS = ("unit", "window", "population")
GROUP_SETTINGS = ("profile", "product", "request_bytes", "mode", "cache_series")
STATUSES = {"available", "missing", "not_applicable", "unsupported"}
ROLES = {"hardware_candidate", "mechanism", "diagnostic"}


def canonical_digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                    ensure_ascii=False, allow_nan=False).encode()).hexdigest()


def fail_if(condition, message):
    if condition:
        raise ValueError(message)


def number(value, name):
    fail_if(type(value) not in (int, float) or not math.isfinite(value) or value < 0,
            "nonfinite_negative_or_nonnumeric:" + name)
    return float(value)


def nonempty(value, name):
    fail_if(not isinstance(value, str) or not value.strip(), "missing_text:" + name)
    return value


def read_bundle(path):
    def unique(items):
        result = {}
        for key, value in items:
            fail_if(key in result, "duplicate_json_key:" + key)
            result[key] = value
        return result
    def invalid(value):
        raise ValueError("nonfinite_json_constant:" + value)
    return json.loads(Path(path).read_text(), object_pairs_hook=unique, parse_constant=invalid)


def validate_bundle(bundle, kind):
    fail_if(not isinstance(bundle, dict) or type(bundle.get("schema_version")) is not int or
            bundle.get("schema_version") != 1 or bundle.get("bundle_kind") != kind,
            "invalid_bundle_schema_or_kind")
    payload = {key: value for key, value in bundle.items() if key != "bundle_digest"}
    fail_if(bundle.get("bundle_digest") != canonical_digest(payload), "bundle_digest_mismatch")
    nonempty(bundle.get("catalog_digest"), "catalog_digest")
    fail_if(not isinstance(bundle.get("conditions"), dict) or not isinstance(bundle.get("observations"), list),
            "invalid_conditions_or_observations")
    for condition_id, settings in bundle["conditions"].items():
        fail_if(not isinstance(settings, dict) or canonical_digest(settings) != condition_id, "condition_digest_mismatch")
        for field in GROUP_SETTINGS:
            fail_if(field not in settings, "missing_condition_group_setting:" + field)


def simulation_registry(sim):
    validate_bundle(sim, "gids_v2_metric_observations")
    evidence = sim.get("evidence", {})
    fail_if(evidence.get("complete") is not True, "simulation_evidence_incomplete")
    nonempty(evidence.get("source_digest"), "simulation_source_digest")
    registry, seen = {}, set()
    for observation in sim["observations"]:
        condition_id, metric = observation["condition_id"], nonempty(observation["metric_id"], "metric_id")
        fail_if(condition_id not in sim["conditions"], "unknown_simulation_condition")
        identity = (observation["row_id"], metric)
        nonempty(observation["row_id"], "row_id")
        fail_if(identity in seen, "duplicate_simulation_row_metric")
        seen.add(identity)
        descriptor = tuple(nonempty(observation[field], field) for field in DESCRIPTORS)
        fail_if(observation["status"] not in STATUSES or observation["role"] not in ROLES, "invalid_simulation_status_or_role")
        fail_if(observation.get("hardware_mapping_review_required") is not True, "simulation_mapping_review_marker_missing")
        if observation["status"] == "available":
            number(observation["value"], "simulation_value")
        else:
            fail_if(observation["value"] is not None, "unavailable_metric_must_be_null")
        key = (condition_id, metric)
        group = registry.setdefault(key, {"descriptor": descriptor, "candidate_values": [], "rows": [], "candidate": False})
        fail_if(group["descriptor"] != descriptor, "simulation_metric_descriptor_conflict")
        if observation["role"] == "hardware_candidate":
            group["candidate"] = True
            if observation["status"] == "available":
                group["candidate_values"].append(number(observation["value"], "simulation_value"))
                group["rows"].append(observation["row_id"])
    return registry


def artifact_hash(artifact, base_dir, forbidden, cache):
    nonempty(artifact.get("path"), "hardware_artifact_path")
    expected = nonempty(artifact.get("sha256"), "hardware_artifact_sha256")
    fail_if(expected in forbidden, "hardware_artifact_reuses_simulator_evidence")
    path = Path(artifact["path"])
    path = (Path(base_dir) / path).resolve() if not path.is_absolute() else path.resolve()
    stat = path.stat()
    fail_if(not path.is_file(), "hardware_artifact_not_regular_file")
    stamp = (str(path), stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns)
    if stamp not in cache:
        hasher = hashlib.sha256()
        with path.open("rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                hasher.update(chunk)
        after = path.stat()
        fail_if((after.st_dev, after.st_ino, after.st_size, after.st_mtime_ns) != stamp[1:], "hardware_artifact_changed_during_hash")
        cache[stamp] = hasher.hexdigest()
    fail_if(cache[stamp] != expected, "hardware_artifact_hash_mismatch")
    fail_if(cache[stamp] in forbidden, "hardware_artifact_reuses_simulator_evidence")
    return {"path": str(path), "sha256": expected}


def group_metrics(rows):
    errors = [row["delta"] for row in rows]
    references = [row["hardware_mean"] for row in rows]
    relatives = [row["delta"] / row["hardware_mean"] for row in rows if row["hardware_mean"] != 0]
    mse = math.fsum(error * error for error in errors) / len(errors)
    rmse = math.sqrt(mse)
    mean_abs_reference = math.fsum(abs(value) for value in references) / len(references)
    relative_rmse = math.sqrt(math.fsum(value * value for value in relatives) / len(relatives)) if relatives else None
    return {"n_conditions": len(rows), "weighting": "equal_weight_per_condition_not_per_repeat_or_request",
            "mean_signed_error": math.fsum(errors) / len(errors),
            "mae": math.fsum(abs(value) for value in errors) / len(errors), "mse": mse, "rmse": rmse,
            "nrmse_mean_abs_reference": rmse / mean_abs_reference if mean_abs_reference else None,
            "nrmse_denominator_mean_abs_reference": mean_abs_reference,
            "relative_rmse": relative_rmse,
            "relative_rmse_percent": 100 * relative_rmse if relative_rmse is not None else None,
            "mape_percent": 100 * math.fsum(abs(value) for value in relatives) / len(relatives) if relatives else None,
            "wape_percent": 100 * math.fsum(abs(value) for value in errors) / math.fsum(abs(value) for value in references)
                            if mean_abs_reference else None,
            "relative_nonzero_reference_conditions": len(relatives),
            "relative_zero_reference_conditions": len(rows) - len(relatives),
            "relative_excluded_condition_ids": [row["condition_id"] for row in rows if row["hardware_mean"] == 0],
            "confidence_interval": None, "confidence_interval_method": "not_computed_no_sampling_model_asserted",
            "r_squared": None, "acceptance_threshold": None}


def compare(sim, hardware, base_dir=Path("."), min_hardware_repeats=3):
    report = {"schema_version": 1, "status": "NOT_READY", "hardware_mse": None,
              "hardware_mse_scope": "No pooled MSE across heterogeneous groups; see per-group metrics",
              "hardware_accuracy_established": False, "hardware_calibrated": False,
              "min_hardware_repeats": min_hardware_repeats, "errors": [], "readiness_issues": [],
              "groups": [], "per_condition": [],
              "limitations": ["Condition/mapping/physical provenance and repeat independence are human attestations, not proven by hashes.",
                              "Simulator reference repeats are averaged, not treated as independent hardware samples.",
                              "Three repeats are a minimum readiness rule, not proof of precision, normality or independent sampling.",
                              "No CI, unobserved tail quantile, universal accuracy threshold or calibration claim is inferred."]}
    try:
        fail_if(type(min_hardware_repeats) is not int or min_hardware_repeats < 3, "at_least_three_hardware_repeats_required")
        registry = simulation_registry(sim)
        validate_bundle(hardware, "gids_v2_hardware_observations")
        fail_if(sim["catalog_digest"] != hardware["catalog_digest"], "catalog_digest_mismatch")
        for condition_id, settings in hardware["conditions"].items():
            fail_if(condition_id not in sim["conditions"] or settings != sim["conditions"][condition_id], "hardware_condition_alignment_mismatch")
        forbidden = sim["evidence"].get("artifact_hashes")
        fail_if(not isinstance(forbidden, list) or any(not isinstance(value, str) or len(value) != 64 or
                any(char not in "0123456789abcdef" for char in value) for value in forbidden),
                "invalid_simulation_artifact_hash_registry")
        forbidden, cache = set(forbidden), {}
        measurements, repeat_keys, condition_splits = defaultdict(list), set(), defaultdict(set)
        for observation in hardware["observations"]:
            condition_id, metric = observation["condition_id"], observation["metric_id"]
            key = (condition_id, metric)
            fail_if(condition_id not in hardware["conditions"] or key not in registry, "unknown_hardware_condition_or_metric")
            reference = registry[key]
            fail_if(tuple(observation[field] for field in DESCRIPTORS) != reference["descriptor"], "hardware_metric_descriptor_mismatch")
            fail_if(not reference["candidate"], "metric_or_condition_is_not_hardware_candidate")
            if observation["value"] is None:
                report["readiness_issues"].append({"condition_id": condition_id, "metric_id": metric, "reason": "hardware_value_missing"})
                continue
            value = number(observation["value"], "hardware_value")
            repeat = nonempty(observation["repeat_id"], "repeat_id")
            split = observation["split"]
            fail_if(split not in {"fit", "holdout"}, "invalid_fit_holdout_split")
            repeat_key = (condition_id, metric, repeat)
            fail_if(repeat_key in repeat_keys, "duplicate_hardware_repeat_key")
            repeat_keys.add(repeat_key)
            condition_splits[condition_id].add(split)
            fail_if(len(condition_splits[condition_id]) != 1, "condition_leaks_across_fit_and_holdout")
            if any(observation.get(field) is not True for field in ("independent_hardware", "condition_verified", "mapping_verified")):
                report["readiness_issues"].append({"condition_id": condition_id, "metric_id": metric, "reason": "human_hardware_alignment_attestation_missing"})
                continue
            for field in ("raw_counter_name", "tool_version", "measurement_protocol", "hardware_configuration"):
                fail_if(not observation.get(field), "missing_hardware_measurement_metadata:" + field)
            for field in ("raw_counter_name", "tool_version"):
                nonempty(observation[field], field)
            for field in ("measurement_protocol", "hardware_configuration"):
                fail_if(not isinstance(observation[field], (str, dict)), "invalid_hardware_measurement_metadata:" + field)
                if isinstance(observation[field], str):
                    nonempty(observation[field], field)
            artifact = artifact_hash(observation["artifact"], base_dir, forbidden, cache)
            measurements[(condition_id, metric, split)].append({"value": value, "repeat_id": repeat, "artifact": artifact})
        scores = defaultdict(list)
        for (condition_id, metric, split), samples in sorted(measurements.items()):
            reference = registry[(condition_id, metric)]
            if not reference["candidate_values"] or len(samples) < min_hardware_repeats:
                report["readiness_issues"].append({"condition_id": condition_id, "metric_id": metric,
                    "reason": "simulation_value_missing" if not reference["candidate_values"] else "insufficient_independent_hardware_repeats",
                    "hardware_repeats": len(samples)})
                continue
            observed = [sample["value"] for sample in samples]
            hardware_mean, simmean = statistics.fmean(observed), statistics.fmean(reference["candidate_values"])
            stdev = statistics.stdev(observed)
            row = {"condition_id": condition_id, "metric_id": metric, "split": split,
                   "hardware_mean": hardware_mean, "hardware_sample_stdev": stdev,
                   "hardware_mean_standard_error": stdev / math.sqrt(len(samples)), "hardware_n": len(samples),
                   "simulation_mean": simmean, "simulation_observation_count": len(reference["candidate_values"]),
                   "simulation_row_ids": reference["rows"], "delta": simmean - hardware_mean,
                   "hardware_repeat_ids": [sample["repeat_id"] for sample in samples],
                   "hardware_artifacts": [sample["artifact"] for sample in samples]}
            settings = sim["conditions"][condition_id]
            group = dict(zip(DESCRIPTORS, reference["descriptor"]), split=split, metric_id=metric,
                         **{field: settings[field] for field in GROUP_SETTINGS})
            scores[canonical_digest(group)].append((group, row))
            report["per_condition"].append(row)
        for group_id, entries in sorted(scores.items()):
            group, _ = entries[0]
            report["groups"].append({"group_id": group_id, "group": group,
                                     "metrics": group_metrics([row for _, row in entries])})
        expected = {key for key, row in registry.items() if row["candidate"] and row["candidate_values"]}
        scored = {(row["condition_id"], row["metric_id"]) for row in report["per_condition"]}
        report["coverage"] = {"available_simulation_candidate_condition_metrics": len(expected),
                              "scored_condition_metrics": len(scored), "unscored_condition_metrics": len(expected - scored)}
        report["catalog_digest"] = sim["catalog_digest"]
        report["input_bundle_digests"] = {"simulation": sim["bundle_digest"], "hardware": hardware["bundle_digest"]}
        report["status"] = ("READY_FOR_REVIEW" if scored == expected and not report["readiness_issues"] else "PARTIAL_READY") if scored else "NOT_READY"
        # Reject overflow in derived errors rather than publishing JSON Infinity.
        json.dumps(report, allow_nan=False)
    except (OSError, ValueError, KeyError, TypeError, AttributeError, OverflowError, statistics.StatisticsError) as error:
        report.update(status="INVALID", groups=[], per_condition=[], errors=[str(error)])
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sim", type=Path, required=True)
    parser.add_argument("--hardware", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--min-hardware-repeats", type=int, default=3)
    args = parser.parse_args(argv)
    if args.out.exists():
        parser.error("output already exists; preserve previous comparison")
    try:
        report = compare(read_bundle(args.sim), read_bundle(args.hardware), args.hardware.parent, args.min_hardware_repeats)
    except (OSError, ValueError, TypeError) as error:
        report = {"schema_version": 1, "status": "INVALID", "hardware_mse": None, "errors": [str(error)], "groups": []}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x") as stream:
        json.dump(report, stream, indent=2, sort_keys=True, ensure_ascii=False, allow_nan=False)
        stream.write("\n")
    print(json.dumps({"status": report["status"], "hardware_mse": report["hardware_mse"], "out": str(args.out)}))
    return 1 if report["status"] == "INVALID" else 2 if report["status"] == "NOT_READY" else 0


if __name__ == "__main__":
    raise SystemExit(main())
