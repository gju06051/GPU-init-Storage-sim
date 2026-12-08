#!/usr/bin/env python3
"""Strict audit around unchanged frozen component-calibration evidence.

The legacy component harness fits effective paper/artifact envelopes. Its
reported errors are not independent hardware accuracy or native-v2 calibration.
This additive checker rejects nonfinite data, duplicate schemas/scenarios and
incomplete scenario sets before applying the existing frozen contracts.
"""

from __future__ import annotations

import argparse
import csv
from decimal import Decimal, InvalidOperation
import json
from pathlib import Path

import check_stage1_calibration_freeze as freeze
import run_stage1_ssd_scaling_matrix as scaling


GIDS = Path(__file__).resolve().parent.parent
TEXT_FIELDS = {"scenario", "kind", "source", "status", "validation_role", "storage_op"}
REQUIRED_FIELDS = TEXT_FIELDS | {
    "ref_elapsed_us", "storage_elapsed_us", "storage_only_error_pct", "stack_overhead_us",
    "sim_elapsed_us", "elapsed_error_pct", "ref_ops_per_sec", "sim_ops_per_sec",
    "storage_requests", "logical_ops", "request_bytes", "target_miops", "latency_ns",
    "controllers", "queues_per_controller", "queue_depth", "page_cache_accesses",
    "page_cache_misses", "page_cache_hits", "stack_overhead_ns_per_cache_access",
}
SIGNED_FIELDS = {"storage_only_error_pct", "elapsed_error_pct", "unmodeled_us",
                 "unmodeled_ns_per_storage_request", "unmodeled_ns_per_logical_op"}


def finite_number(value: str, field: str) -> Decimal:
    try:
        number = Decimal(value)
    except (InvalidOperation, TypeError, ValueError):
        raise ValueError("invalid_numeric_field:" + field) from None
    if not number.is_finite():
        raise ValueError("nonfinite_numeric_field:" + field)
    if field not in SIGNED_FIELDS and number < 0:
        raise ValueError("negative_numeric_field:" + field)
    return number


def read_rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as source:
        reader = csv.reader(source)
        header = next(reader, [])
        if not header or any(not field for field in header) or len(set(header)) != len(header):
            raise ValueError("missing_or_duplicate_csv_header")
        missing = REQUIRED_FIELDS - set(header)
        if missing:
            raise ValueError("missing_required_csv_fields:" + ",".join(sorted(missing)))
        rows: list[dict[str, str]] = []
        seen: set[str] = set()
        for line, values in enumerate(reader, 2):
            if len(values) != len(header):
                raise ValueError(f"invalid_csv_row_width:{line}")
            row = dict(zip(header, values))
            scenario = row["scenario"]
            if not scenario or scenario in seen:
                raise ValueError("empty_or_duplicate_scenario:" + scenario)
            seen.add(scenario)
            for field, value in row.items():
                if field not in TEXT_FIELDS:
                    finite_number(value, field)
            rows.append(row)
    if not rows:
        raise ValueError("empty_summary")
    return rows


def audit_rows(manifest: dict, rows: list[dict[str, str]], max_error_pct: Decimal) -> dict:
    if not max_error_pct.is_finite() or max_error_pct < 0:
        raise ValueError("invalid_error_threshold")
    by_id = {row["scenario"]: row for row in rows}
    if len(by_id) != len(rows):
        raise ValueError("duplicate_scenario")
    enforced = manifest["calibration_rows"]
    diagnostic = set(manifest.get("diagnostic_rows", []))
    if set(enforced) & diagnostic:
        raise ValueError("enforced_diagnostic_overlap")
    if set(by_id) != set(enforced) | diagnostic:
        raise ValueError("scenario_set_mismatch")
    errors: list[str] = []
    squared: list[Decimal] = []
    for scenario, row in by_id.items():
        numbers = {field: finite_number(value, field) for field, value in row.items()
                   if field not in TEXT_FIELDS}
        for field in ("stack_overhead_us", "stack_overhead_ns_per_cache_access"):
            if numbers[field] != 0:
                errors.append(scenario + ":forbidden_workload_residual:" + field)
        for field in ("ref_elapsed_us", "sim_elapsed_us", "storage_elapsed_us"):
            # The frozen all-hot component diagnostic executes no storage and
            # contains no GPU/API time model. Zero modeled time is intentional
            # diagnostic evidence of that omission, never an enforced fit.
            zero_storage_diagnostic = (scenario in diagnostic and numbers["storage_requests"] == 0
                                       and field in {"sim_elapsed_us", "storage_elapsed_us"})
            if numbers[field] <= 0 and not zero_storage_diagnostic:
                errors.append(scenario + ":nonpositive_time:" + field)
        if scenario in diagnostic:
            if row["validation_role"] != "diagnostic" or row["status"] != "DIAG":
                errors.append(scenario + ":diagnostic_reclassified_as_calibration")
            continue
        if row["validation_role"] != "enforced" or row["status"] != "PASS":
            errors.append(scenario + ":enforced_row_did_not_pass")
        for field, expected in enforced[scenario].items():
            if field not in row or not freeze.equal_value(row[field], expected):
                errors.append(scenario + ":frozen_parameter_mismatch:" + field)
        for field in ("elapsed_error_pct", "storage_only_error_pct"):
            if abs(numbers[field]) > max_error_pct:
                errors.append(scenario + ":error_threshold_exceeded:" + field)
        if numbers["ref_elapsed_us"] > 0:
            for reported, elapsed in (("elapsed_error_pct", "sim_elapsed_us"),
                                       ("storage_only_error_pct", "storage_elapsed_us")):
                recomputed = (numbers[elapsed] / numbers["ref_elapsed_us"] - 1) * 100
                if abs(recomputed) > max_error_pct:
                    errors.append(scenario + ":recomputed_error_threshold_exceeded:" + reported)
                # CSV exports nine decimal places. This tolerance permits only
                # representation rounding, not a fabricated passing percentage.
                if abs(recomputed - numbers[reported]) > Decimal("0.000001"):
                    errors.append(scenario + ":reported_error_disagrees_with_elapsed:" + reported)
        # A checksum of reported fitted envelopes only; never hardware MSE.
        error = numbers["sim_elapsed_us"] - numbers["ref_elapsed_us"]
        squared.append(error * error)
    if not squared:
        errors.append("no_enforced_rows")
    return {"status": "PASS" if not errors else "FAIL", "errors": errors,
            "rows": len(rows), "enforced_rows": len(enforced), "diagnostic_rows": len(diagnostic),
            "legacy_component_fit_elapsed_mse_us2": float(sum(squared) / len(squared)) if squared else None}


def audit_group(manifest_path: Path, summary_path: Path, threshold: Decimal) -> dict:
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    lock_path = manifest_path.with_suffix(".lock.json")
    lock = json.loads(lock_path.read_text(encoding="utf-8"))
    digest = freeze.canonical_digest(manifest)
    if manifest.get("frozen") is not True or lock.get("manifest_digest") != digest:
        raise ValueError("frozen_manifest_lock_mismatch")
    sources = []
    for source in manifest["sources"]:
        path = (GIDS.parent / source["path"]).resolve()
        record = scaling.file_record(path)
        if record["sha256"] != source["sha256"]:
            raise ValueError("frozen_source_hash_mismatch:" + source["id"])
        sources.append(record)
    result = audit_rows(manifest, read_rows(summary_path), threshold)
    result.update(manifest=scaling.file_record(manifest_path), lock=scaling.file_record(lock_path),
                  summary=scaling.file_record(summary_path), sources=sources, manifest_digest=digest,
                  error_threshold_pct=float(threshold))
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--component-summary", type=Path, required=True)
    parser.add_argument("--research-summary", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        parser.error("output exists; preserve the previous audit")
    report = {"schema_version": 1, "status": "RUNNING",
              "evidence_class": "strict_legacy_component_fit_regression_not_native_v2_hardware_calibration",
              "hardware_calibration": False, "native_v2_calibration": False, "mse_eligible": False,
              "frozen_manifests_modified": False, "groups": {}, "errors": []}
    for name, filename, summary, threshold in (
        ("component", "stage1_manifest.json", args.component_summary, Decimal("10")),
        ("research_addendum", "stage1_research_manifest.json", args.research_summary, Decimal("5")),
    ):
        try:
            report["groups"][name] = audit_group(GIDS / "calibration" / filename, summary, threshold)
        except (OSError, ValueError, KeyError, TypeError) as exc:
            report["errors"].append(name + ":" + str(exc))
    report["status"] = "PASS" if (not report["errors"] and len(report["groups"]) == 2
                                      and all(group["status"] == "PASS" for group in report["groups"].values())) else "FAIL"
    args.out.parent.mkdir(parents=True, exist_ok=True)
    scaling.write_json(args.out, report)
    print(report["status"] + ": " + str(args.out))
    return 0 if report["status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
