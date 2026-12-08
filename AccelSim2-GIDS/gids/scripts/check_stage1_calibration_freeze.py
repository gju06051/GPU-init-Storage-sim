#!/usr/bin/env python3
"""Verify the frozen Stage 1 calibration manifest and produced evidence."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import sys
from pathlib import Path
from typing import Any


def canonical_digest(manifest: dict[str, Any]) -> str:
    frozen = {
        key: manifest[key]
        for key in (
            "schema_version",
            "cycle_time_ns",
            "methodology",
            "sources",
            "frozen_parameters",
            "calibration_rows",
            "diagnostic_rows",
            "validation_workloads",
        )
    }
    # Research addenda carry relationship-level guards that are not individual
    # simulator rows.  Include them in the lock when present without changing
    # the canonical digest of the original Stage 1 manifest.
    if "research_guards" in manifest:
        frozen["research_guards"] = manifest["research_guards"]
    payload = json.dumps(
        frozen, sort_keys=True, separators=(",", ":"), ensure_ascii=False
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def file_digest(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_csv(path: Path) -> dict[str, dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as csv_file:
        return {row["scenario"]: row for row in csv.DictReader(csv_file)}


def equal_value(actual: str, expected: Any) -> bool:
    if isinstance(expected, str):
        return actual == expected
    try:
        value = float(actual)
    except ValueError:
        return False
    return math.isclose(value, float(expected), rel_tol=1e-9, abs_tol=1e-9)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--manifest",
        type=Path,
        default=Path(__file__).resolve().parents[1]
        / "calibration"
        / "stage1_manifest.json",
    )
    parser.add_argument(
        "--lock",
        type=Path,
        default=Path(__file__).resolve().parents[1]
        / "calibration"
        / "stage1_manifest.lock.json",
    )
    parser.add_argument("--artifact-summary", type=Path)
    parser.add_argument("--print-digest", action="store_true")
    args = parser.parse_args()

    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    lock = json.loads(args.lock.read_text(encoding="utf-8"))
    digest = canonical_digest(manifest)
    if args.print_digest:
        print(digest)

    failures: list[str] = []
    if not manifest.get("frozen"):
        failures.append("manifest is not marked frozen")
    if lock.get("manifest_digest") != digest:
        failures.append(
            "manifest digest changed; recalibration and an explicit lock update are required"
        )

    repo_root = Path(__file__).resolve().parents[2]
    for source in manifest.get("sources", []):
        path = (repo_root / source["path"]).resolve()
        if not path.is_file():
            failures.append(f"missing calibration source {source['id']}: {path}")
            continue
        actual = file_digest(path)
        if actual != source["sha256"]:
            failures.append(
                f"source digest changed for {source['id']}: {actual}"
            )

    calibration_ids = set(manifest.get("calibration_rows", {}))
    diagnostic_ids = set(manifest.get("diagnostic_rows", []))
    validation_ids = set(manifest.get("validation_workloads", []))
    if calibration_ids & diagnostic_ids:
        failures.append("calibration and diagnostic row IDs overlap")
    if calibration_ids & validation_ids:
        failures.append("calibration and validation IDs overlap")
    if (
        manifest.get("frozen_parameters", {}).get(
            "workload_stack_overhead_ns_per_access"
        )
        != 0.0
    ):
        failures.append("workload-specific stack residual is not zero")

    if args.artifact_summary:
        rows = read_csv(args.artifact_summary)
        expected_ids = calibration_ids | diagnostic_ids
        if set(rows) != expected_ids:
            failures.append(
                "artifact scenario set differs from manifest: "
                f"missing={sorted(expected_ids - set(rows))} "
                f"extra={sorted(set(rows) - expected_ids)}"
            )
        for scenario, expected in manifest["calibration_rows"].items():
            row = rows.get(scenario)
            if row is None:
                continue
            if row.get("validation_role") != "enforced" or row.get("status") != "PASS":
                failures.append(f"{scenario}: calibration row did not pass")
            for key, expected_value in expected.items():
                if not equal_value(row.get(key, ""), expected_value):
                    failures.append(
                        f"{scenario}: {key}={row.get(key)!r}, expected {expected_value!r}"
                    )
        for scenario in diagnostic_ids:
            row = rows.get(scenario)
            if row and (
                row.get("validation_role") != "diagnostic"
                or row.get("status") != "DIAG"
            ):
                failures.append(f"{scenario}: diagnostic row was treated as calibrated")
        for scenario, row in rows.items():
            try:
                residual = float(row.get("stack_overhead_us", "nan"))
            except ValueError:
                residual = math.nan
            if not math.isfinite(residual) or residual != 0.0:
                failures.append(f"{scenario}: nonzero or invalid workload residual")

    if failures:
        print("FAIL: Stage 1 calibration freeze gate")
        for failure in failures:
            print(f"- {failure}")
        return 1

    print(f"PASS: Stage 1 calibration manifest frozen at {digest}")
    if not args.artifact_summary:
        print("NOTE: manifest/source integrity checked; no result CSV was supplied")
    return 0


if __name__ == "__main__":
    sys.exit(main())
