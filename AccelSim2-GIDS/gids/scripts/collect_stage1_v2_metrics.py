#!/usr/bin/env python3
"""Offline detailed-metric extraction from strictly accepted review campaigns.

Never launches a simulator, changes its configuration, or treats partial progress
as a measurement. Outputs are new-only. Hardware templates contain no values.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import sys
from collections import Counter
from contextlib import contextmanager
from decimal import Decimal, InvalidOperation
from pathlib import Path

import analyze_stage1_v2_review as analysis
import run_stage1_ssd_scaling_matrix as scaling
import run_stage1_v2_native_validation as native
import stage1_v2_metric_catalog as definitions
from stage1_v2_native_metric_parser import parse_native_scalars


class MissingMetric(ValueError):
    pass


class NotApplicable(ValueError):
    pass


def number(value, label):
    if value is None or value == "":
        raise MissingMetric("missing:" + label)
    if isinstance(value, bool):
        raise ValueError("boolean_numeric:" + label)
    try:
        result = Decimal(str(value))
    except InvalidOperation as error:
        raise ValueError("invalid_numeric:" + label) from error
    if not result.is_finite() or result < 0:
        raise ValueError("nonfinite_or_negative:" + label)
    if result == result.to_integral_value():
        return int(result)
    numeric = float(result)
    if not math.isfinite(numeric):
        raise ValueError("numeric_overflow:" + label)
    if result != 0 and numeric == 0:
        raise ValueError("numeric_underflow:" + label)
    return numeric


def divide(numerator, denominator):
    if denominator == 0:
        raise NotApplicable("zero_denominator")
    value = numerator / denominator
    if not math.isfinite(value):
        raise ValueError("derived_nonfinite")
    return value


def device_vector(record, field):
    summary = record["summary"]
    key = "stage1_ssd_device_" + field
    raw = summary.get(key)
    if raw is None or raw == "":
        raise MissingMetric("missing:" + key)
    values = [number(part, key) for part in raw.split(",")]
    if (len(values) != record["plan_row"]["ssd_count"]
            or any(type(value) is not int for value in values)):
        raise ValueError("invalid_device_vector:" + key)
    return values


def metric_value(spec, record, scalars, replay):
    adapter = spec["adapter"]
    kind = adapter["kind"]
    summary = record["summary"]
    field = lambda name: number(summary.get(name), name)
    if kind == "summary":
        return field(adapter["field"])
    if kind == "ratio":
        return divide(field(adapter["numerator"]), field(adapter["denominator"]))
    if kind == "elapsed_ns":
        return divide(field("sim_cycles") * 1000, record["plan_row"]["core_clock_mhz"])
    if kind == "logical_rate":
        return divide(record["requests"] * record["plan_row"]["core_clock_mhz"], field("sim_cycles"))
    if kind == "active_scheduler_fraction":
        denominator = field("scheduler_samples") - field("scheduler_no_active_samples")
        if denominator < 0:
            raise ValueError("invalid_scheduler_denominator")
        return divide(field("scheduler_no_eligible_active_samples"), denominator)
    if kind == "cache_hit_fraction":
        hits, misses = field("gids_total_hits"), field("gids_total_misses")
        return divide(hits, hits + misses)
    if kind in {"device_sum", "device_mean"}:
        total = sum(device_vector(record, adapter["field"]))
        return total if kind == "device_sum" else divide(total, sum(device_vector(record, "accepted")))
    if kind in {"completion_window_rate", "completion_window_bandwidth"}:
        # The reviewed collector defines this as N-1 completion intervals.
        completions = field("gids_ssd_array_completed")
        if completions <= 1:
            raise NotApplicable("fewer_than_two_completions")
        span = field("gids_last_storage_completion_cycle") - field("gids_first_storage_completion_cycle")
        if span < 0:
            raise ValueError("nonmonotonic_completion_window")
        value = divide((completions - 1) * record["plan_row"]["core_clock_mhz"], span)
        return value if kind.endswith("rate") else value * record["plan_row"]["request_bytes"] / 1000
    if kind == "native_scalar":
        return number(scalars.get(adapter["field"]), adapter["field"])
    if kind in {"runtime_sum", "replay_sum"}:
        if kind == "replay_sum" and record["feature_environment"]["GIDS_CACHE_REPLAY_HIERARCHY"] != "native_l2_icnt":
            raise NotApplicable("native_replay_disabled")
        partitions = record["runtime"] if kind == "runtime_sum" else replay
        expected = field("backend_enabled_partitions")
        if set(partitions) != set(range(expected)):
            raise MissingMetric("partition_coverage:" + adapter["field"])
        return sum(number(bucket.get(adapter["field"]), adapter["field"]) for bucket in partitions.values())
    raise ValueError("unknown_adapter:" + kind)


def condition(record):
    # Modeling settings are a signature, not measured hardware observations.
    ignored = {"row_id", "campaign", "variation", "changed_factor", "provenance"}
    settings = {name: value for name, value in record["plan_row"].items() if name not in ignored}
    settings.update(actual_requests=record["requests"], workload_window=record["workload_window"],
                    cache_series=record["workload_window"]["series"],
                    feature_environment=record["feature_environment"],
                    workload="scada_random_read_one_logical_request_per_thread",
                    threads_per_cta=256)
    return scaling.canonical_digest(settings), settings


def extract_record(record, specs):
    # Read the complete final stdout to detect repeated native epochs, rather
    # than dropping earlier known counters with a tail-only parser.
    scalars = parse_native_scalars(Path(record["summary"]["stdout"]).read_text(errors="strict"))
    replay = (native.native_partition_stats(analysis.stdout_tail(record["summary"]["stdout"]))
              if record["feature_environment"]["GIDS_CACHE_REPLAY_HIERARCHY"] == "native_l2_icnt" else {})
    cid, settings = condition(record)
    observations = []
    for spec in specs:
        value, status, reason = None, "available", None
        if spec["adapter"] is None:
            status, reason = "unsupported", spec["readiness"]
        elif record["plan_row"]["mode"] not in spec["modes"]:
            status, reason = "not_applicable", "path_bypasses_metric_population"
        else:
            try:
                value = metric_value(spec, record, scalars, replay)
                value = number(value, spec["id"])
                if spec["unit"] == "fraction" and value > 1:
                    raise ValueError("fraction_exceeds_one:" + spec["id"])
            except MissingMetric as error:
                status, reason = "missing", str(error)
            except NotApplicable as error:
                status, reason = "not_applicable", str(error)
        role = spec["role"]
        # Counterfactual toggles and resource changes do not acquire a hardware
        # counterpart merely because a CSV with the same label is supplied.
        if record["feature"] != "native_full" or record["plan_row"]["variation"] not in {"baseline", "reference"}:
            role = "mechanism" if role == "hardware_candidate" else role
        observations.append({"condition_id": cid, "row_id": record["review_id"],
                             "metric_id": spec["id"], "value": value, "status": status,
                             "reason": reason, "unit": spec["unit"], "window": spec["window"],
                             "population": spec["population"], "role": role,
                             "hardware_mapping_review_required": True,
                             "provenance_identity": record["identity_digest"]})
    return cid, settings, observations


@contextmanager
def recorded_environment(roots):
    """Restore only provenance-scoped variables for read-only source validation.

    No subprocess is started in this context. Exact dirty source/binary/config
    hashes are still validated by the existing reviewer. Historical launch
    environment differences are not silently treated as a new execution.
    """
    environments, interpreters = [], set()
    for root in roots:
        plan = json.loads((root / "plan.json").read_text())
        for item in plan["rows"]:
            path = Path(item["out_dir"]) / "provenance.json"
            if path.exists():
                identity = json.loads(path.read_text())["identity"]
                environments.append(identity["inputs"]["inherited_environment"])
                interpreters.add(identity["command"][0])
                break
    if interpreters != {sys.executable}:
        raise ValueError("use_recorded_python_interpreter_for_strict_command_identity:" + ",".join(sorted(interpreters)))
    if not environments or any(value != environments[0] for value in environments):
        raise ValueError("missing_or_mixed_recorded_environments")
    relevant = lambda key: key.startswith(("GIDS_", "GPGPUSIM_", "ACCELSIM_", "CUDA_")) or key == "LD_LIBRARY_PATH"
    saved = {key: value for key, value in os.environ.items() if relevant(key)}
    if any(not relevant(key) or not isinstance(value, str) for key, value in environments[0].items()):
        raise ValueError("invalid_recorded_environment")
    try:
        for key in saved:
            del os.environ[key]
        os.environ.update(environments[0])
        yield
    finally:
        for key in list(os.environ):
            if relevant(key):
                del os.environ[key]
        os.environ.update(saved)


def seal(value):
    value = {key: item for key, item in value.items() if key != "bundle_digest"}
    json.dumps(value, allow_nan=False)
    return dict(value, bundle_digest=scaling.canonical_digest(value))


def extraction_tools():
    directory = Path(__file__).resolve().parent
    return [scaling.file_record(directory / name) for name in (
        "collect_stage1_v2_metrics.py", "stage1_v2_metric_catalog.py", "stage1_v2_native_metric_parser.py")]


def collect(roots):
    tool_identity = extraction_tools()
    roots = [Path(root).resolve() for root in roots]
    with recorded_environment(roots):
        records, _, campaigns, failures, missing = analysis.load_campaigns(roots)
    if failures or missing or len(records) != sum(item["expected_rows"] for item in campaigns):
        raise ValueError("campaign_not_fully_accepted:" + json.dumps({"failures": failures, "missing": missing}))
    source_digests = {record["source_digest"] for record in records}
    binaries = {scaling.canonical_digest(record["binaries"]) for record in records}
    if len(source_digests) != 1 or len(binaries) != 1:
        raise ValueError("mixed_simulator_versions")
    catalog = definitions.catalog()
    conditions, observations, artifact_hashes, device_statistics = {}, [], set(), []
    for record in records:
        cid, settings, values = extract_record(record, catalog["metrics"])
        if cid in conditions and conditions[cid] != settings:
            raise ValueError("condition_identity_collision")
        conditions[cid] = settings
        observations.extend(values)
        provenance = json.loads((Path(record["out_dir"]) / "provenance.json").read_text())
        for artifact in provenance["artifacts"].values():
            if scaling.file_record(Path(artifact["path"])) != artifact:
                raise ValueError("artifact_changed_during_extraction:" + record["review_id"])
        artifact_hashes.update(item["sha256"] for item in provenance["artifacts"].values())
        fields = ("ids", "accepted", "completed", "reads", "writes", "read_bytes", "write_bytes",
                  "inflight", "max_inflight", "queue_cycles", "max_queue", "sampled_latency_cycles",
                  "max_sampled_latency", "tails", "iops_limited", "bandwidth_limited",
                  "shared_iops_limited", "direction_iops_limited", "shared_bandwidth_limited", "direction_bandwidth_limited")
        device_statistics.append({"condition_id": cid, "row_id": record["review_id"],
                                  "source": "verified_final_stdout_device_array_snapshot",
                                  "clock_domain": "gpu_core_cycle", "byte_unit": "B",
                                  "fields": {field: device_vector(record, field) for field in fields}})
    if extraction_tools() != tool_identity:
        raise ValueError("metric_extraction_tools_changed_during_collection")
    bundle = seal({"schema_version": 1, "bundle_kind": "gids_v2_metric_observations",
                   "catalog_digest": scaling.canonical_digest(catalog), "conditions": conditions,
                   "observations": observations, "device_statistics": device_statistics,
                   "evidence": {"complete": True, "source_digest": next(iter(source_digests)),
                                "binary_files": records[0]["binaries"], "campaigns": campaigns,
                                "execution_rows": len(records), "distinct_conditions": len(conditions),
                                "request_counts": sorted({record["requests"] for record in records}),
                                "full_size_rows": sum(record["full_size"] for record in records),
                                "artifact_hashes": sorted(artifact_hashes),
                                "extraction_tools": tool_identity,
                                "hardware_accuracy_eligible": False,
                                "validation_environment": "recorded_provenance_variables_read_only"}})
    return bundle, catalog


def hardware_template(bundle):
    observations, seen = [], set()
    for metric in bundle["observations"]:
        key = metric["condition_id"], metric["metric_id"]
        if metric["role"] != "hardware_candidate" or metric["status"] != "available" or key in seen:
            continue
        seen.add(key)
        observations.append({**{name: metric[name] for name in ("condition_id", "metric_id", "unit", "window", "population")},
                             "value": None, "repeat_id": "REPLACE_WITH_PHYSICAL_RUN_ID", "split": "holdout",
                             "independent_hardware": False, "condition_verified": False, "mapping_verified": False,
                             "artifact": {"path": "", "sha256": ""}, "tool_version": "",
                             "measurement_protocol": "", "hardware_configuration": "", "raw_counter_name": ""})
    selected = {metric["condition_id"] for metric in observations}
    return seal({"schema_version": 1, "bundle_kind": "gids_v2_hardware_observations",
                 "catalog_digest": bundle["catalog_digest"],
                 "conditions": {key: bundle["conditions"][key] for key in sorted(selected)},
                 "observations": observations,
                 "instructions": "NOT MEASURED. Replace placeholders with independent raw measurements and >=3 physical repeats per condition/metric; verify window/population and reseal. Never copy simulated values."})


def write_new(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2, sort_keys=True, ensure_ascii=False, allow_nan=False)
        stream.write("\n")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    export = sub.add_parser("collect")
    export.add_argument("--campaign", type=Path, action="append", required=True)
    export.add_argument("--out-dir", type=Path, required=True)
    reseal = sub.add_parser("seal-hardware", help="Update only integrity digest; does NOT validate or approve hardware evidence")
    reseal.add_argument("--input", type=Path, required=True)
    reseal.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        if args.action == "seal-hardware":
            value = json.loads(args.input.read_text())
            if value.get("bundle_kind") != "gids_v2_hardware_observations":
                raise ValueError("not_hardware_observation_bundle")
            write_new(args.out, seal(value))
            return 0
        if args.out_dir.exists():
            raise ValueError("output_directory_exists")
        bundle, catalog = collect(args.campaign)
        args.out_dir.mkdir(parents=True, exist_ok=False)
        write_new(args.out_dir / "catalog.json", catalog)
        write_new(args.out_dir / "simulation.json", bundle)
        write_new(args.out_dir / "hardware.template.json", hardware_template(bundle))
        counts = dict(Counter(item["status"] for item in bundle["observations"]))
        coverage = {"schema_version": 1, "status": "SIMULATOR_METRICS_EXTRACTED_NOT_HARDWARE_CALIBRATED",
                    "catalog_digest": bundle["catalog_digest"], "simulation_bundle_digest": bundle["bundle_digest"],
                    "metrics": len(catalog["metrics"]), "evidence": bundle["evidence"], "observation_status_counts": counts,
                    "per_metric": {spec["id"]: dict(Counter(item["status"] for item in bundle["observations"]
                                                               if item["metric_id"] == spec["id"])) for spec in catalog["metrics"]},
                    "hardware_mse": None}
        write_new(args.out_dir / "coverage.json", coverage)
        with (args.out_dir / "simulation.csv").open("x", newline="") as stream:
            columns = ("condition_id", "row_id", "metric_id", "value", "status", "unit", "window", "population", "role", "reason")
            writer = csv.DictWriter(stream, fieldnames=columns, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(bundle["observations"])
        print(json.dumps({"status": coverage["status"], "metrics": coverage["metrics"], "observations": counts,
                          "rows": bundle["evidence"]["execution_rows"], "out_dir": str(args.out_dir)}))
        return 0
    except (OSError, ValueError, KeyError, TypeError) as error:
        print(json.dumps({"status": "INVALID_OR_INCOMPLETE_INPUT", "error": str(error)}))
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
