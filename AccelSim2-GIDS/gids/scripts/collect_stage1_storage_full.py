#!/usr/bin/env python3
"""Read-only full-work storage-family progress and fail-closed final collection.

JSONL snapshots remain diagnostic_partial, even when their reason is ``end``.
No process liveness is inferred from a runner's possibly stale RUNNING label.
PASS means every selected 262144-request row was independently revalidated; it
does not establish hardware accuracy or extend the frozen 108-row acceptance.
"""

from __future__ import annotations

import argparse
import json
import os
import shlex
import sys
import tempfile
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import run_stage1_storage_families as family


COLLECTOR = "stage1_storage_full"
FULL_REQUESTS = 262144
FULL_EVIDENCE = "FULL_CONFIGURED_ENVELOPE_VALIDATION"
scaling = family.scaling
fixed = family.fixed
OPTIONAL_PROGRESS_COUNTERS = (
    "cache_probe_wait_dependencies", "cache_probe_wait_metadata", "cache_probe_wait_retry",
    "cache_probe_wait_state", "cid_admission_blocks", "control_native_completions",
    "control_native_rejections", "control_retained_ready", "control_scan_cycles",
    "control_scan_visits", "control_warp_skips", "control_warp_wakeups",
    "cq_admission_blocks", "cq_poll_pending", "cq_release_pending", "direct_commands_pending",
    "direct_producers_dormant", "dram_native_completions", "fills_pending",
    "sq_admission_blocks", "ssd_controller_full_waits",
)


def read_object(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"),
                       object_pairs_hook=fixed._progress_object,
                       parse_constant=fixed._progress_invalid_constant)
    if not isinstance(value, dict):
        raise ValueError("expected JSON object: " + str(path))
    return value


def expected_plan(report: dict[str, Any]) -> list[tuple[scaling.PlanRow, dict[str, Any]]]:
    if (type(report.get("schema_version")) is not int or report["schema_version"] != 1
            or report.get("campaign") != "storage_device_families"
            or report.get("evidence_class") != FULL_EVIDENCE):
        raise ValueError("not a full-work storage-family campaign")
    selected = report["selection"]
    if not isinstance(selected, dict):
        raise ValueError("selection must be an object")
    if type(selected.get("request_scale_divisor")) is not int or selected["request_scale_divisor"] != 1:
        raise ValueError("request_scale_divisor must be exactly 1")
    for field, allowed in (("devices", set(family.devices.PROFILE_PATHS)),
                           ("profiles", family.GPU_PROFILES), ("modes", set(family.MODES))):
        values = selected.get(field)
        if not isinstance(values, list) or not values or any(type(value) is not str for value in values):
            raise ValueError("invalid nonempty selection: " + field)
        family.selection(",".join(values), allowed, field)
    if type(selected.get("request_bytes")) is not int:
        raise ValueError("request_bytes must be an integer")
    manifest = scaling.load_manifest(scaling.DEFAULT_MANIFEST)
    errors = scaling.validate_manifest(manifest, scaling.DEFAULT_MANIFEST)
    if errors:
        raise ValueError("invalid frozen template: " + "; ".join(errors))
    clocks = {name: value["core_clock_mhz"] for name, value in manifest["gpu_profiles"].items()}
    rows = family.build_plan(manifest, selected["devices"], selected["profiles"],
                             selected["counts"], selected["modes"], selected["request_bytes"], clocks)
    if not rows or type(report.get("requested_rows")) is not int or report["requested_rows"] != len(rows):
        raise ValueError("requested row count differs from exact nonempty selection")
    return rows


def progress_snapshot(path: Path) -> dict[str, Any]:
    """Stream complete lines; a concurrent torn append is diagnostic, not final."""
    stats = fixed.extract_gids_progress_stats(path)
    prefix = "gids_progress_"
    result = {"path": str(path), "evidence_class": "diagnostic_partial", "partial": True,
            "status": stats[prefix + "status"], "records": stats[prefix + "records"],
            "errors": stats[prefix + "errors"], "error_detail": stats[prefix + "error_detail"],
            "truncated_last_line": stats[prefix + "truncated_last_line"],
            **{name: stats[prefix + "last_" + name] for name in
               ("sequence", "cycle", "kernel_cycle", "wall_seconds", "reason", "signal")},
            "partitions": stats[prefix + "partitions"],
            "partition_totals": {name: stats[prefix + "total_" + name]
                                 for name in fixed.GIDS_PROGRESS_COUNTERS},
            "wait_inventory_note": "wait/pending inventories overlap; do not sum them into a total or percentages",
            "partition_diagnostics": {}, "max_control_oldest_dispatch_age_cycles": None,
            "optional_counter_errors": []}
    # The common parser deliberately owns a small stable schema. Read optional
    # newer telemetry only from the SAME complete line/sequence it validated.
    if stats[prefix + "records"]:
        try:
            found = False
            with path.open("rb") as stream:
                for line_number, raw in enumerate(stream, 1):
                    if line_number != stats[prefix + "last_record_line"]:
                        continue
                    if not raw.endswith(b"\n"):
                        raise ValueError("selected progress line changed during read")
                    record = fixed.validate_progress_record(json.loads(raw.decode("utf-8"),
                        object_pairs_hook=fixed._progress_object, parse_constant=fixed._progress_invalid_constant))
                    if record["sequence"] != result["sequence"] or record["cycle"] != result["cycle"]:
                        raise ValueError("selected progress snapshot changed during read")
                    found = True
                    for name in (*OPTIONAL_PROGRESS_COUNTERS, "control_oldest_dispatch_age_cycles"):
                        present = [name in partition for partition in record["partitions"]]
                        if not any(present):
                            continue
                        if not all(present):
                            raise ValueError("optional counter missing from some partitions: " + name)
                        values = [fixed._progress_integer(partition[name], name) for partition in record["partitions"]]
                        if name == "control_oldest_dispatch_age_cycles":
                            result["max_control_oldest_dispatch_age_cycles"] = max(values, default=0)
                        else:
                            result["partition_diagnostics"][name] = sum(values)
                    break
            if not found:
                raise ValueError("selected progress line disappeared during read")
        except (OSError, ValueError, TypeError, KeyError, OverflowError) as exc:
            result["optional_counter_errors"].append(str(exc))
    return result


def raw_directory(output: Path, row: scaling.PlanRow) -> Path:
    return output / "raw/canonical/gids_scada_random_read_env" / f"gids_lat{row.latency_cycles}_q1024"


def row_paths(output: Path, row: scaling.PlanRow) -> dict[str, Path]:
    raw = raw_directory(output, row)
    return {"summary": output / "raw/summary.csv", "runner_stdout": output / "runner.stdout.log",
            "runner_stderr": output / "runner.stderr.log", "plan": output / "plan.json",
            "resolved_profile": output / "resolved_profile.json",
            "planned_config": output / "planned_config/gpgpusim.config",
            "stdout": raw / "stdout.log", "stderr": raw / "stderr.log",
            "gpgpusim_config_run": raw / "gpgpusim.config", "gids_progress_path": raw / "gids_progress.jsonl"}


def final_row_errors(row: scaling.PlanRow, resolved: dict[str, Any], output: Path,
                     run: dict[str, Any], inputs_digest: str,
                     plan: dict[str, Any]) -> tuple[list[str], dict[str, Any]]:
    errors: list[str] = []
    if (run.get("state") != "complete" or run.get("status") != "PASS"
            or type(run.get("runner_exit")) is not int or run["runner_exit"] != 0 or run.get("errors") != []):
        errors.append("run_not_complete_and_clean")
    for field, expected in (("row_id", row.row_id), ("plan", asdict(row)),
                            ("resolved_profile", resolved), ("inputs_digest", inputs_digest),
                            ("evidence_class", FULL_EVIDENCE),
                            ("command", shlex.split(plan["command"]))):
        if run.get(field) != expected:
            errors.append("run_mismatch:" + field)
    paths = row_paths(output, row)
    artifacts = run.get("artifacts", {})
    if not isinstance(artifacts, dict) or set(artifacts) != set(paths):
        return errors + ["missing_or_unexpected_artifact_set"], {}
    for name, path in paths.items():
        if artifacts[name] != scaling.file_record(path):
            errors.append("changed_or_misplaced_artifact:" + name)
    # Also use the runner's shared contract rather than inventing a weaker one.
    errors.extend(family.artifact_errors([run]))
    summary = scaling.read_first_csv_row(paths["summary"])
    for field in ("stdout", "stderr", "gpgpusim_config_run", "gids_progress_path"):
        if summary.get(field) != str(paths[field]):
            errors.append("summary_artifact_path_mismatch:" + field)
    text = paths["stdout"].read_text(encoding="utf-8", errors="replace")
    # Never let cached per-device values survive a missing/truncated raw block.
    summary = {name: value for name, value in summary.items() if not name.startswith("stage1_ssd_")}
    summary.update(scaling.extract_per_device_ssd_stats({"stdout": str(paths["stdout"])}))
    if run.get("summary") != summary:
        errors.append("stored_summary_differs_from_raw_summary")
    fresh = fixed.extract_gids_partition_stats(text)
    fresh.update(fixed.extract_gids_progress_stats(paths["gids_progress_path"]))
    fresh.update({"sim_cycles": fixed.extract_last_numeric(text, "gpu_sim_cycle"),
                  "tot_sim_cycles": fixed.extract_last_numeric(text, "gpu_tot_sim_cycle")})
    for name in (*scaling.ZERO_DRAIN_FIELDS, *scaling.COUNT_FIELDS,
                 "sim_cycles", "tot_sim_cycles", *fixed.GIDS_PROGRESS_FIELDS):
        if name not in fresh:
            # Backend counters not owned by the GIDS parser are checked below.
            continue
        actual, expected = summary.get(name), fresh[name]
        if str(actual) != str(expected) and not family.decimal_equal(actual, expected):
            errors.append("raw_counter_mismatch:" + name)
    enabled = fixed.extract_enabled_partitions(text)
    printed = {int(value) for value in fixed.BACKEND_PRINT_RE.findall(text)}
    backend = fixed.extract_backend_partition_stats(text, enabled | printed)
    for name in (*scaling.ZERO_DRAIN_FIELDS, *scaling.COUNT_FIELDS):
        if name in backend and not family.decimal_equal(summary.get(name), backend[name]):
            errors.append("raw_counter_mismatch:" + name)
    errors.extend(family.runtime_errors(row, resolved, summary, text, FULL_REQUESTS, paths["planned_config"]))
    errors.extend("invalid_optional_progress:" + error for error in
                  progress_snapshot(paths["gids_progress_path"])["optional_counter_errors"])
    errors.extend(family.artifact_errors([run]))
    if errors:
        return sorted(set(errors)), {}
    cycles = scaling.strict_nonnegative_integer(summary["tot_sim_cycles"], "tot_sim_cycles")
    kernel_cycles = scaling.strict_nonnegative_integer(summary["sim_cycles"], "sim_cycles")
    launches = scaling.strict_nonnegative_integer(summary.get("kernel_launches"), "kernel_launches")
    metrics = {"logical_requests": FULL_REQUESTS, "request_bytes": row.request_bytes,
               "total_sim_cycles": cycles, "core_clock_hz": row.core_clock_mhz * 1000000,
               "simulated_whole_run_seconds": cycles / (row.core_clock_mhz * 1000000),
               "kernel_sim_cycles": kernel_cycles, "kernel_launches": launches,
               "single_kernel_elapsed_us": kernel_cycles / row.core_clock_mhz if launches == 1 else None,
               "kernel_timing_scope": "last kernel cycles; elapsed_us exposed only for a single-kernel run",
               "host_elapsed_seconds": run.get("host_elapsed_seconds"),
               "hardware_comparable_timing": False,
               "timing_scope": "whole simulated run, not a measured hardware I/O-only window",
               "transactions_completed": summary["gids_total_transactions_completed"],
               "storage_completed": summary["stage1_ssd_array_completed"]}
    return [], metrics


def collect_row(campaign: Path, row: scaling.PlanRow, resolved: dict[str, Any],
                inputs_digest: str, recorded_run: dict[str, Any] | None) -> dict[str, Any]:
    output = campaign / row.row_id
    result = {"row_id": row.row_id, "product": row.product, "gpu_profile": row.profile,
              "mode": row.mode, "ssd_count": row.ssd_count, "request_bytes": row.request_bytes,
              "expected_requests": FULL_REQUESTS, "status": "UNSTARTED", "errors": [],
              "process_liveness": "not_checked", "final_metrics": None,
              "progress": progress_snapshot(raw_directory(output, row) / "gids_progress.jsonl")}
    try:
        plan = read_object(output / "plan.json")
        for name, expected in asdict(row).items():
            if plan.get(name) != expected:
                result["errors"].append("plan_mismatch:" + name)
        for name, expected in (("request_scale_divisor", 1), ("simulated_logical_requests", FULL_REQUESTS),
                               ("evidence_class", FULL_EVIDENCE)):
            if type(plan.get(name)) is not type(expected) or plan[name] != expected:
                result["errors"].append("not_full_work:" + name)
        if read_object(output / "resolved_profile.json") != resolved:
            result["errors"].append("resolved_profile_mismatch")
        if not isinstance(plan.get("command"), str) or not plan["command"]:
            result["errors"].append("missing_plan_command")
        timeout = plan.get("timeout_seconds")
        if type(timeout) is not int or timeout < 0:
            result["errors"].append("invalid_plan_timeout")
        else:
            manifest = scaling.load_manifest(scaling.DEFAULT_MANIFEST)
            command, budget = family.command_for(row, resolved, manifest, output / "raw", 1, timeout)
            expected = {**scaling.plan_record(row, command, 1), **budget, "evidence_class": FULL_EVIDENCE}
            if scaling.canonical_digest(plan) != scaling.canonical_digest(expected):
                result["errors"].append("plan_differs_from_generated_full_work_command")
        run_path = output / "run.json"
        if not run_path.exists():
            if result["progress"]["records"]:
                result["status"] = "IN_PROGRESS_OR_INTERRUPTED"
                result["run_metadata_note"] = "partial progress exists but run.json is absent"
            if recorded_run is not None:
                result["errors"].append("reported_run_missing_on_disk")
            if result["errors"]:
                result["status"] = "INVALID"
            return result
        run = read_object(run_path)
        if recorded_run is not None and run != recorded_run:
            result["errors"].append("parent_run_differs_from_run_file")
        if run.get("row_id") != row.row_id or run.get("inputs_digest") != inputs_digest:
            result["errors"].append("run_identity_mismatch")
        if run.get("state") == "running":
            result["status"] = "IN_PROGRESS_OR_INTERRUPTED"
        elif run.get("state") == "complete" and run.get("status") == "PASS":
            errors, metrics = final_row_errors(row, resolved, output, run, inputs_digest, plan)
            result["errors"].extend(errors)
            result["status"] = "CLEAN" if not result["errors"] else "INVALID"
            if not result["errors"]:
                result["final_metrics"] = metrics
        else:
            result["status"] = "INCOMPLETE"
            result["runner_errors"] = run.get("errors", [])
        if result["errors"]:
            result["status"] = "INVALID"
    except (OSError, ValueError, TypeError, KeyError, OverflowError) as exc:
        result["errors"].append("unreadable_or_invalid_row:" + str(exc))
        result["status"] = "INVALID"
    return result


def collect_campaign(path: Path) -> dict[str, Any]:
    path = path.resolve()
    result: dict[str, Any] = {"path": str(path), "status": "INVALID", "errors": [], "rows": [],
                              "expected_rows": 0, "clean_rows": 0, "process_liveness": "not_checked"}
    try:
        report = read_object(path / "report.json")
        result["reported_status"] = report.get("status")
        result["reported_state"] = report.get("state")
        rows = expected_plan(report)
        result["expected_rows"] = len(rows)
        expected_ids = {row.row_id for row, _ in rows}
        disk_ids = {item.parent.name for item in path.glob("*/plan.json")}
        if disk_ids != expected_ids:
            result["errors"].append("disk_plan_row_set_mismatch")
        if report.get("inputs_file") != str(path / "inputs.json"):
            result["errors"].append("inputs_file_path_mismatch")
        inputs = read_object(path / "inputs.json")
        digest = scaling.canonical_digest(inputs)
        if report.get("inputs_digest") != digest:
            result["errors"].append("inputs_digest_mismatch")
        result["errors"].extend(family.input_errors(inputs))
        indexed = {record["path"] for record in inputs.get("config_files", [])}
        for row, _ in rows:
            for name in ("plan", "resolved_profile", "planned_config"):
                if str(row_paths(path / row.row_id, row)[name]) not in indexed:
                    result["errors"].append("untracked_row_input:" + row.row_id + ":" + name)
        runs = report.get("runs")
        if not isinstance(runs, list) or any(not isinstance(item, dict) for item in runs):
            raise ValueError("runs must be a list of objects")
        run_ids = [item.get("row_id") for item in runs]
        if len(run_ids) != len(set(run_ids)) or set(run_ids) - expected_ids:
            raise ValueError("duplicate or unexpected reported row")
        if type(report.get("completed_rows")) is not int or report["completed_rows"] != len(runs):
            result["errors"].append("reported_completed_count_mismatch")
        indexed_runs = {item["row_id"]: item for item in runs}
        for row, resolved in rows:
            item = collect_row(path, row, resolved, digest, indexed_runs.get(row.row_id))
            result["rows"].append(item)
        planned_commands = [read_object(path / row.row_id / "plan.json").get("command") for row, _ in rows]
        if report.get("commands") != planned_commands:
            result["errors"].append("reported_commands_differ_from_plans")
        result["clean_rows"] = sum(item["status"] == "CLEAN" for item in result["rows"])
        if report.get("status") == "PASS" or report.get("state") == "finished":
            if set(run_ids) != expected_ids:
                result["errors"].append("finished_report_missing_expected_rows")
            if result["clean_rows"] != len(rows):
                result["errors"].append("finished_report_contains_unclean_rows")
        if report.get("errors") != []:
            result["errors"].append("runner_report_errors")
        if result["errors"] or any(item["status"] == "INVALID" for item in result["rows"]):
            result["status"] = "INVALID"
        elif any(item["status"] == "INCOMPLETE" for item in result["rows"]) or report.get("status") == "FAIL":
            result["status"] = "INCOMPLETE"
        elif (result["clean_rows"] == len(rows) and set(run_ids) == expected_ids
              and report.get("state") == "finished" and report.get("status") == "PASS"):
            # Catch input mutation during final parsing, not just before it.
            result["errors"].extend(family.input_errors(inputs))
            result["status"] = "PASS" if not result["errors"] else "INVALID"
        else:
            result["status"] = "IN_PROGRESS_OR_INTERRUPTED"
        result["inputs_digest"] = digest
        result["selection"] = report["selection"]
        result["inputs_unchanged"] = not family.input_errors(inputs)
    except (OSError, ValueError, TypeError, KeyError, OverflowError) as exc:
        result["errors"].append("invalid_campaign:" + str(exc))
        result["status"] = "INVALID"
    return result


def collect(campaigns: list[Path]) -> dict[str, Any]:
    paths = [path.resolve() for path in campaigns]
    if not paths or len(paths) != len(set(paths)):
        raise ValueError("at least one distinct campaign path is required")
    results = [collect_campaign(path) for path in paths]
    rows = [row for campaign in results for row in campaign["rows"]]
    row_ids = [row["row_id"] for row in rows]
    errors = [] if len(row_ids) == len(set(row_ids)) else ["overlapping_campaign_rows"]
    statuses = [item["status"] for item in results]
    status = ("INVALID" if errors or "INVALID" in statuses else "INCOMPLETE" if "INCOMPLETE" in statuses
              else "PASS" if all(item == "PASS" for item in statuses) else "IN_PROGRESS_OR_INTERRUPTED")
    return {"schema_version": 1, "collector": COLLECTOR, "status": status,
            "collected_at_utc": datetime.now(timezone.utc).isoformat(),
            "process_liveness": "not_checked", "measured_hardware_fit": False,
            "extends_frozen_108_acceptance": False, "required_logical_requests_per_row": FULL_REQUESTS,
            "expected_rows": sum(item["expected_rows"] for item in results),
            "clean_rows": sum(item["clean_rows"] for item in results),
            "row_status_counts": {name: sum(row["status"] == name for row in rows) for name in
                                  ("CLEAN", "UNSTARTED", "IN_PROGRESS_OR_INTERRUPTED", "INCOMPLETE", "INVALID")},
            "errors": errors, "campaigns": results,
            "scope": "selected full-work product-family campaigns only; partial snapshots cannot satisfy final gates"}


def write_output(path: Path, report: dict[str, Any]) -> None:
    """Atomic replace of collector-owned reports only; never touch run evidence."""
    if path.is_symlink() or (path.exists() and not path.is_file()):
        raise ValueError("output must not be a symlink or non-file")
    target = path.resolve()
    for campaign in report["campaigns"]:
        source = Path(campaign["path"])
        if target == source or source in target.parents:
            raise ValueError("output must be outside input campaign directories")
        inputs_path = source / "inputs.json"
        if inputs_path.is_file():
            inputs = read_object(inputs_path)
            for category in ("source_files", "config_files", "binary_files"):
                for record in inputs.get(category, []):
                    original = Path(record["path"])
                    if target == original.resolve() or (target.exists() and original.exists() and os.path.samefile(target, original)):
                        raise ValueError("output would overwrite an input artifact")
    if target.exists():
        previous = read_object(target)
        if (previous.get("collector") != COLLECTOR or target.stat().st_nlink != 1
                or {item["path"] for item in previous.get("campaigns", [])}
                   != {item["path"] for item in report["campaigns"]}):
            raise ValueError("refusing to overwrite nonmatching existing evidence")
    target.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(prefix="." + target.name + ".", dir=target.parent)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
            json.dump(report, stream, indent=2, sort_keys=True, allow_nan=False)
            stream.write("\n")
        os.replace(temporary, target)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--campaign", action="append", type=Path, required=True)
    parser.add_argument("--out", type=Path, help="optional collector JSON outside campaign input directories")
    parser.add_argument("--require-complete", action="store_true",
                        help="nonzero exit unless every selected 262144-request row independently passes")
    parser.add_argument("--json", action="store_true", help="print full JSON instead of compact row status")
    args = parser.parse_args()
    try:
        report = collect(args.campaign)
        if args.out:
            write_output(args.out, report)
        if args.json:
            print(json.dumps(report, indent=2, sort_keys=True, allow_nan=False))
        else:
            print(f"{report['status']}: {report['clean_rows']}/{report['expected_rows']} clean; liveness not checked")
            for campaign in report["campaigns"]:
                for row in campaign["rows"]:
                    progress = row["progress"]
                    counters = progress["partition_totals"]
                    label = f"{row['product']} {row['request_bytes']}B {row['ssd_count']}SSD {row['mode']}: {row['status']}"
                    if row["final_metrics"] is not None:
                        metrics = row["final_metrics"]
                        print(f"{label} final_cycles={metrics['total_sim_cycles']} "
                              f"final_completed={metrics['transactions_completed']} "
                              f"host_s={metrics['host_elapsed_seconds']}")
                    else:
                        print(f"{label} partial_cycle={progress['cycle']} completed={counters['transactions_completed']} "
                              f"direct={counters['direct_completions']} control={counters['control_pending']} "
                              f"native={counters['native_hbm_pending']} wall_s={progress['wall_seconds']}")
                    for error in row["errors"]:
                        print("  ERROR: " + error)
                for error in campaign["errors"]:
                    print("ERROR: " + campaign["path"] + ": " + error)
            for error in report["errors"]:
                print("ERROR: " + error)
    except (OSError, ValueError, TypeError, KeyError) as exc:
        print("ERROR: " + str(exc), file=sys.stderr)
        return 2
    return int(report["status"] in {"INVALID", "INCOMPLETE"}
               or (args.require_complete and report["status"] != "PASS"))


if __name__ == "__main__":
    raise SystemExit(main())
