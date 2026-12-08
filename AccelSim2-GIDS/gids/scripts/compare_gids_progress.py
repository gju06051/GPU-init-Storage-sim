#!/usr/bin/env python3
"""Compare diagnostic snapshots at identical positive periodic total cycles.

This proves only equality of the recorded common prefix, never clean drain,
complete simulation timing, hardware calibration, or experiment-input identity.
An incomplete final JSONL line is excluded with an explicit warning; malformed
complete records and all modeled differences fail closed.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import sys
from typing import Any

import run_fixed_backend_matrix as runner


SCRIPT = Path(__file__).resolve()
IGNORED_TOP_LEVEL = frozenset({"wall_seconds", "sequence", "reason", "signal"})
REQUIRED_EXTRA_COUNTERS = frozenset({"control_oldest_dispatch_age_cycles"})
PARTIAL_STATUS = "PREFIX_EQUIVALENT_PARTIAL"


@dataclass
class ProgressFile:
    path: Path
    sha256: str
    size_bytes: int
    complete_records: int
    periodic: dict[int, dict[str, Any]]
    warnings: list[str]
    errors: list[str]

    def summary(self) -> dict[str, Any]:
        return {"path": str(self.path), "sha256": self.sha256, "size_bytes": self.size_bytes,
                "valid_complete_records": self.complete_records,
                "positive_periodic_records": len(self.periodic),
                "periodic_cycles": sorted(self.periodic), "warnings": self.warnings, "errors": self.errors}


def modeled_record(record: dict[str, Any]) -> dict[str, Any]:
    """Partition IDs define identity; JSON object / partition-list order does not."""
    result = {key: value for key, value in record.items() if key not in IGNORED_TOP_LEVEL}
    result["partitions"] = {partition["partition"]: dict(partition) for partition in record["partitions"]}
    return result


def validate_extended_record(record: dict[str, Any]) -> dict[str, Any]:
    runner.validate_progress_record(record)
    known_top = {"schema_version", "evidence_class", "partial", "partitions", *IGNORED_TOP_LEVEL}
    for name, value in record.items():
        if name not in known_top:
            runner._progress_integer(value, name)
    for partition in record["partitions"]:
        for name in REQUIRED_EXTRA_COUNTERS:
            runner._progress_integer(partition.get(name), name)
        # No new or diagnostic partition field may silently disappear from the
        # comparison. Schema 1 partitions contain unsigned modeled counters.
        for name, value in partition.items():
            runner._progress_integer(value, name)
    if record["reason"] == "periodic" and record["cycle"] > 0 and not record["partitions"]:
        raise ValueError("positive periodic snapshot has no partitions")
    return record


def schema(record: dict[str, Any]) -> tuple[Any, ...]:
    return (tuple(sorted(record)), tuple((partition["partition"], tuple(sorted(partition)))
                                        for partition in sorted(record["partitions"], key=lambda item: item["partition"])))


def read_progress(path: Path) -> ProgressFile:
    result = ProgressFile(path.resolve(), "", 0, 0, {}, [], [])
    hasher = hashlib.sha256()
    previous: dict[str, Any] | None = None
    first_schema = None
    seen_periodic_cycles: set[int] = set()
    try:
        with path.open("rb") as source:
            for line_number, raw in enumerate(source, 1):
                hasher.update(raw)
                result.size_bytes += len(raw)
                if not raw.endswith(b"\n"):
                    result.warnings.append(f"line {line_number}: truncated final JSONL line excluded; complete prefix only")
                    break
                try:
                    record = validate_extended_record(json.loads(
                        raw.decode("utf-8"), object_pairs_hook=runner._progress_object,
                        parse_constant=runner._progress_invalid_constant))
                    current_schema = schema(record)
                    if first_schema is None:
                        first_schema = current_schema
                    elif current_schema != first_schema:
                        raise ValueError("snapshot schema or partition IDs changed within file")
                    if previous is not None:
                        if record["sequence"] <= previous["sequence"]:
                            raise ValueError("snapshot sequence did not strictly increase")
                        if record["cycle"] < previous["cycle"]:
                            raise ValueError("snapshot total cycle moved backwards")
                        if record["wall_seconds"] < previous["wall_seconds"]:
                            raise ValueError("snapshot wall time moved backwards")
                        if record["cycle"] == previous["cycle"] and modeled_record(record) != modeled_record(previous):
                            raise ValueError("conflicting modeled records at the same total cycle")
                    if record["reason"] == "periodic":
                        if record["cycle"] in seen_periodic_cycles:
                            raise ValueError("duplicate periodic snapshot at the same total cycle")
                        seen_periodic_cycles.add(record["cycle"])
                        if record["cycle"] > 0:
                            result.periodic[record["cycle"]] = modeled_record(record)
                    previous = record
                    result.complete_records += 1
                except (ValueError, TypeError, OverflowError, AttributeError) as exc:
                    result.errors.append(f"line {line_number}: {exc}")
    except OSError as exc:
        result.errors.append("cannot read sidecar: " + str(exc))
    result.sha256 = hasher.hexdigest()
    return result


def differences(left: Any, right: Any, prefix: str = "") -> list[str]:
    """Return every schema/value difference, including previously unknown uints."""
    if isinstance(left, dict) and isinstance(right, dict):
        errors = []
        for key in sorted(set(left) | set(right), key=str):
            location = prefix + "." + str(key) if prefix else str(key)
            if key not in left:
                errors.append(location + ": only in candidate")
            elif key not in right:
                errors.append(location + ": missing from candidate")
            else:
                errors.extend(differences(left[key], right[key], location))
        return errors
    if type(left) is not type(right) or left != right:
        return [f"{prefix}: baseline={left!r}, candidate={right!r}"]
    return []


def file_hash(path: Path) -> dict[str, Any]:
    hasher = hashlib.sha256()
    size = 0
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1 << 20), b""):
            size += len(block)
            hasher.update(block)
    return {"path": str(path.resolve()), "sha256": hasher.hexdigest(), "size_bytes": size}


def compare_files(baseline: Path, candidate: Path) -> dict[str, Any]:
    left, right = read_progress(baseline), read_progress(candidate)
    common = sorted(set(left.periodic) & set(right.periodic))
    errors = ["baseline:" + error for error in left.errors] + ["candidate:" + error for error in right.errors]
    matched = []
    for cycle in common:
        issues = differences(left.periodic[cycle], right.periodic[cycle], f"cycle[{cycle}]")
        errors.extend(issues)
        if not issues:
            matched.append(cycle)
    if errors:
        status = "MISMATCH"
    elif not common:
        status = "NO_COMMON_PROGRESS"
    else:
        status = PARTIAL_STATUS
    field_sets = {tuple(sorted(partition)) for cycle in common for partition in left.periodic[cycle]["partitions"].values()}
    report = {
        "schema_version": 1, "status": status, "evidence_class": "diagnostic_partial", "partial": True,
        "clean_drain_proven": False, "full_timing_equivalence_proven": False, "hardware_calibration_proven": False,
        "scope": "exact_common_positive_periodic_snapshot_prefix_only",
        "limitations": ["Unobserved cycles and the non-common suffix are not compared.",
                        "These sidecars do not establish identical workload/config/source/binary inputs.",
                        "Final simulator statistics and exact full-workload drain remain required."],
        "ignored_top_level_fields": sorted(IGNORED_TOP_LEVEL),
        "compared_cycles": common, "compared_cycle_count": len(common),
        "matching_cycles": matched, "matching_cycle_count": len(matched),
        "compared_partition_count_by_cycle": {str(cycle): len(left.periodic[cycle]["partitions"]) for cycle in common},
        "compared_partition_field_sets": [list(fields) for fields in sorted(field_sets)],
        "baseline": left.summary(), "candidate": right.summary(),
        "warnings": ["baseline:" + item for item in left.warnings] + ["candidate:" + item for item in right.warnings],
        "errors": errors,
        "comparator_sources": [file_hash(SCRIPT), file_hash(Path(runner.__file__))],
    }
    # Record hashes of the simulator output actually consumed above. Detect
    # concurrent appends/rewrites rather than attributing a moving file to a
    # stable prefix comparison; a preserved torn tail is not such a rewrite.
    for label, data in (("baseline", left), ("candidate", right)):
        try:
            current = file_hash(data.path)
            if current["sha256"] != data.sha256 or current["size_bytes"] != data.size_bytes:
                report["errors"].append(label + ": sidecar changed during comparison")
        except OSError as exc:
            report["errors"].append(label + ": cannot verify output hash: " + str(exc))
    if report["errors"]:
        report["status"] = "MISMATCH"
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("--out", type=Path, help="fresh JSON report path; existing files are never overwritten")
    args = parser.parse_args()
    if args.out and args.out.exists():
        parser.error("output already exists: " + str(args.out))
    report = compare_files(args.baseline, args.candidate)
    text = json.dumps(report, indent=2, sort_keys=True) + "\n"
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        with args.out.open("x", encoding="utf-8") as output:
            output.write(text)
        print(f"{report['status']}: {report['compared_cycle_count']} common positive periodic cycles; {args.out.resolve()}")
    else:
        sys.stdout.write(text)
    return 0 if report["status"] == PARTIAL_STATUS else 2


if __name__ == "__main__":
    raise SystemExit(main())
