#!/usr/bin/env python3
"""Cross-mode smoke audit, not a launcher or full compact-event-order proof.

Only writes the explicitly requested new report. Source/trace evidence is never
modified. Completed full and compact campaigns must use the same built runtime
and the same modeled workloads. Their observer-off rows are compared as well.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import analyze_control_phase_trace as trace
import run_stage1_atomic_campaign as campaign


def compare_rows(full_rows, compact_rows, *, projection=None):
    projection = projection or trace.compare_full_to_compact
    left = {row["row_id"]: row for row in full_rows if row.get("variant") != "pristine"}
    right = {row["row_id"]: row for row in compact_rows if row.get("variant") != "pristine"}
    errors, comparisons = [], []
    if not left or set(left) != set(right):
        errors.append("nonempty_identical_condition_stage_variant_set_required")
    if len(left) != sum(row.get("variant") != "pristine" for row in full_rows):
        errors.append("duplicate_full_row_identity")
    if len(right) != sum(row.get("variant") != "pristine" for row in compact_rows):
        errors.append("duplicate_compact_row_identity")
    for key in sorted(set(left) & set(right)):
        a, b = left[key], right[key]
        record = {"row_id": key, "errors": [], "compared_fields": 0}
        if any(a.get(name) != b.get(name) for name in ("condition_id", "variant", "stage")):
            record["errors"].append("row_identity_fields_differ")
        if a.get("status") != "PASS" or b.get("status") != "PASS":
            record["errors"].append("requires_two_validated_clean_rows")
        else:
            for population in ("summary", "modeled_counters"):
                result = campaign.compare_values(a[population], b[population], observation=True)
                record[population + "_comparison"] = result
                record["compared_fields"] += len(result["compared_fields"])
                record["errors"].extend(population + ":" + issue for issue in result["issues"])
            if a["stage"] == "trace":
                result = projection(a["artifacts"]["trace"]["path"], b["artifacts"]["trace"]["path"])
                record["projection"] = result
                if (result.get("status") != "PASS" or
                        result.get("compact_projection_equivalence_validated") is not True or
                        result.get("full_equivalence_validated") is not False):
                    record["errors"].append("compact_projection_not_validated_with_correct_scope")
        record["status"] = "PASS" if not record["errors"] else "FAIL"
        comparisons.append(record)
    errors.extend("row_failed:" + item["row_id"] for item in comparisons if item["errors"])
    projected_pairs = sum("projection" in item for item in comparisons)
    return {"schema_version": 1, "status": "PASS" if not errors else "FAIL",
            "scope": "FULL_TO_COMPACT_PROJECTION_AND_SAME_VARIANT_MODELED_RESULTS",
            "full_event_equivalence": False,
            "compact_projection_equivalence_validated": not errors and projected_pairs > 0,
            "hardware_calibration": False, "hardware_mse": None,
            "full_size_acceptance": False,
            "compared_rows": len(comparisons),
            "compared_fields": sum(item["compared_fields"] for item in comparisons),
            "projected_trace_pairs": projected_pairs,
            "errors": errors, "comparisons": comparisons}


def load_completed(directory, expected_mode):
    prepared = campaign.load_prepared(directory)
    payload = prepared["payload"]
    if payload.get("trace_mode", "full") != expected_mode:
        raise ValueError("wrong declared trace mode:" + expected_mode)
    analysis = campaign.read_json(Path(directory) / "analysis.json")
    expected_status = ("BOUNDED_TIMING_EQUIVALENCE_VALIDATED" if expected_mode == "full" else
                       "BOUNDED_COMPACT_OBSERVATION_VALIDATED")
    expected_pairs = len(payload["conditions"]) * (
        (3 if payload.get("pristine_runtime") else 2) +
        (2 if payload.get("verify_observation_timing") else 0))
    if (analysis.get("status") != expected_status or
            analysis.get("prepared_digest") != prepared["digest"] or
            not payload["rows"] or
            analysis.get("issues") or analysis.get("failed_rows") or
            analysis.get("completed_rows") != len(payload["rows"]) or
            analysis.get("expected_pairs") != expected_pairs or
            len(analysis.get("pairs", [])) != expected_pairs or
            any(pair.get("status") != "PASS" for pair in analysis.get("pairs", []))):
        raise ValueError("campaign not completely validated:" + str(directory))
    rows = []
    for expected in payload["rows"]:
        row = campaign.read_json(Path(expected["out_dir"]) / "result.json")
        if (any(row.get(key) != expected.get(key) for key in (
                "row_id", "condition_id", "variant", "stage", "trace_mode", "trace_enabled")) or
                row.get("status") != "PASS" or
                row.get("errors") or row.get("runner_exit_code") != 0):
            raise ValueError("invalid completed row:" + expected["row_id"])
        required = {"summary", "stdout", "stderr", "gpgpusim_config_run"}
        if expected["variant"] != "pristine":
            required.add("progress")
        if expected["trace_enabled"]:
            required.add("trace")
        if not required <= set(row.get("artifacts", {})):
            raise ValueError("required artifact missing:" + expected["row_id"])
        for artifact in row.get("artifacts", {}).values():
            if campaign.review.scaling.file_record(Path(artifact["path"])) != artifact:
                raise ValueError("artifact drift:" + artifact["path"])
        rows.append(row)
    return prepared, rows


def audit(full_dir, compact_dir):
    full, left = load_completed(full_dir, "full")
    compact, right = load_completed(compact_dir, "compact")
    left_runtime = campaign.review.scaling.file_record(Path(full["payload"]["runtime"]))
    right_runtime = campaign.review.scaling.file_record(Path(compact["payload"]["runtime"]))
    if left_runtime["sha256"] != right_runtime["sha256"]:
        raise ValueError("cross-mode smoke requires identical instrumented runtime bytes")
    report = compare_rows(left, right)
    if not report["projected_trace_pairs"]:
        report["errors"].append("cross_mode_smoke_requires_observed_trace_pairs")
        report["status"] = "FAIL"
    report.update(full_campaign=str(Path(full_dir).resolve()),
                  compact_campaign=str(Path(compact_dir).resolve()),
                  full_prepared_digest=full["digest"], compact_prepared_digest=compact["digest"],
                  runtime_sha256=left_runtime["sha256"],
                  checked_at=campaign.utc_now())
    sizes = {}
    for mode, rows in (("full", left), ("compact", right)):
        sizes[mode] = sum(Path(row["artifacts"]["trace"]["path"]).stat().st_size
                          for row in rows if "trace" in row.get("artifacts", {}))
    report["trace_bytes"] = sizes
    report["volume_reduction_fraction"] = 1 - sizes["compact"] / sizes["full"] if sizes["full"] else None
    report["host_speedup_claim"] = None
    report["host_timing_note"] = "Paired concurrent smoke runs are not isolated observer-overhead measurements."
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--full-dir", type=Path, required=True)
    parser.add_argument("--compact-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        result = audit(args.full_dir, args.compact_dir)
        campaign.immutable(args.out, result)
        print(json.dumps({key: result[key] for key in (
            "status", "compared_rows", "compared_fields", "projected_trace_pairs", "trace_bytes", "errors")}))
        return 0 if result["status"] == "PASS" else 1
    except (OSError, ValueError, KeyError, TypeError) as error:
        print(json.dumps({"status": "FAIL", "error": str(error)}))
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
