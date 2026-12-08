#!/usr/bin/env python3
"""Bounded integrated address-width regression with the full 262K-page footprint.

Only 32 producers execute, but the storage/cache allocations, Samsung latency,
QP128/QD1024 and 64 B native HBM path remain the full-run settings. This tests
large virtual addresses; it is neither a full-size run nor calibration evidence.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict
import os
from pathlib import Path
import sys

import run_stage1_storage_families as families


SCRIPT = Path(__file__).resolve()
REQUESTS = 32
FOOTPRINT_PAGES = 262144
EVIDENCE = "BOUNDED_LARGE_ADDRESS_REGRESSION_NOT_CALIBRATION"
ADDRESS_PREFIX = "GIDS SCADA host address stream: "


def command_for(row, resolved, manifest, output: Path, timeout: int):
    # Generate the *full* allocation first, then reduce only the producer count.
    command, budget = families.command_for(row, resolved, manifest, output, 1, timeout)
    families.set_environment(command, {"GIDS_SCADA_THREADS": str(REQUESTS)})
    return command, budget


def address_errors(text: str) -> list[str]:
    """Host intent plus the existing runtime miss/drain gates prove this case."""
    try:
        markers = families.marker_records(text, ADDRESS_PREFIX)
        if len(markers) != 1:
            return ["missing_or_duplicate_host_address_marker"]
        values = {key: int(value, 0) for key, value in markers[0].items()}
        expected = {"indices": REQUESTS, "unique_pages": REQUESTS,
                    "total_pages": FOOTPRINT_PAGES, "storage_bytes": FOOTPRINT_PAGES * 4096}
        errors = ["host_address_shape:" + key for key, value in expected.items()
                  if values.get(key) != value]
        if values["storage_end"] != values["storage_base"] + values["storage_bytes"]:
            errors.append("storage_address_extent_mismatch")
        if not (0 <= values["storage_base"] < (1 << 32) <= values["storage_end"]
                <= values["sink_base"] < values["indices_base"] < (1 << 64)):
            errors.append("did_not_exercise_above_4gib_indices_and_sink")
        return errors
    except (KeyError, ValueError, TypeError) as exc:
        return ["invalid_host_address_marker:" + str(exc)]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--jobs", type=int, default=2)
    parser.add_argument("--timeout", type=int, default=600)
    args = parser.parse_args()
    if args.jobs < 1 or args.timeout < 1:
        parser.error("jobs and bounded timeout must be positive")
    output = args.out_dir.resolve()
    if output.exists():
        parser.error("output already exists; preserve evidence and choose a new path")
    environment = families.sanitized_environment(dict(os.environ))
    manifest = families.scaling.load_manifest(families.scaling.DEFAULT_MANIFEST)
    manifest_errors = families.scaling.validate_manifest(manifest, families.scaling.DEFAULT_MANIFEST)
    if manifest_errors:
        parser.error("invalid frozen template: " + "; ".join(manifest_errors))
    output.mkdir(parents=True, exist_ok=False)
    gpu = "bam_a100_pcie4"
    rows = families.build_plan(manifest, ["samsung_980pro"], [gpu], [1, 2],
                               list(families.MODES), 4096,
                               {gpu: manifest["gpu_profiles"][gpu]["core_clock_mhz"]})
    jobs, configs = [], []
    for row, resolved in rows:
        destination = output / row.row_id
        destination.mkdir()
        command, budget = command_for(row, resolved, manifest, destination / "raw", args.timeout)
        config = families.generated_config(destination / "planned_config", manifest, gpu,
                                           budget["max_cycle"], budget["drain_extra_cycle"])
        families.scaling.write_json(destination / "plan.json", {
            "plan": asdict(row), "command": command, "simulated_logical_requests": REQUESTS,
            "allocation_logical_pages": FOOTPRINT_PAGES, "evidence_class": EVIDENCE,
            "full_size_acceptance": False, **budget})
        families.scaling.write_json(destination / "resolved_profile.json", resolved)
        configs.extend((config, destination / "plan.json", destination / "resolved_profile.json"))
        jobs.append({"row": row, "resolved": resolved, "output": destination, "command": command,
                     "planned_config": config, "expected_requests": REQUESTS, "evidence_class": EVIDENCE})
    inputs = families.capture_inputs(manifest, environment, configs, ["samsung_980pro"])
    inputs["source_files"].append(families.scaling.file_record(SCRIPT))
    inputs["source_files"].sort(key=lambda entry: entry["path"])
    inputs["source_digest"] = families.scaling.canonical_digest(inputs["source_files"])
    families.scaling.write_json(output / "inputs.json", inputs)
    report = {"schema_version": 1, "evidence_class": EVIDENCE, "status": "RUNNING",
              "full_size_acceptance": False, "hardware_calibration": False,
              "requests_per_case": REQUESTS, "allocation_pages": FOOTPRINT_PAGES,
              "requested_rows": len(jobs), "completed_rows": 0, "runs": [], "errors": []}
    families.scaling.write_json(output / "report.json", report)
    with ThreadPoolExecutor(max_workers=args.jobs) as executor:
        futures = {executor.submit(families.run_one, job, inputs, environment): job for job in jobs}
        for future in as_completed(futures):
            job = futures[future]
            try:
                result = future.result()
                stdout_path = Path(result.get("summary", {}).get("stdout", ""))
                result["errors"].extend(address_errors(stdout_path.read_text(encoding="utf-8")))
                result["errors"] = sorted(set(result["errors"]))
                result["status"] = "PASS" if not result["errors"] else "FAIL"
                result["state"] = "complete" if not result["errors"] else "incomplete"
            except Exception as exc:
                result = {"row_id": job["row"].row_id, "status": "FAIL", "state": "incomplete",
                          "evidence_class": EVIDENCE, "errors": ["preflight_error:" + str(exc)]}
            families.scaling.write_json(job["output"] / "run.json", result)
            report["runs"].append(result)
            report["completed_rows"] = len(report["runs"])
            families.scaling.write_json(output / "report.json", report)
            print(f"{result['status']}: {result['row_id']} ({report['completed_rows']}/{len(jobs)})", flush=True)
    report["errors"] = families.input_errors(inputs) + families.artifact_errors(report["runs"])
    report["status"] = ("PASS" if not report["errors"] and len(report["runs"]) == len(jobs)
                        and all(run["status"] == "PASS" for run in report["runs"]) else "FAIL")
    families.scaling.write_json(output / "report.json", report)
    print(f"{report['status']}: {output / 'report.json'}", flush=True)
    return 0 if report["status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
