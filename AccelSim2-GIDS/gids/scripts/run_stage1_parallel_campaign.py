#!/usr/bin/env python3
"""Durable-launcher child: weighted, timeout-free Stage-1 experiment queue.

Preparation uses the native dry-run validators, never a simulator. Execution
requires an unchanged prepared plan and virgin raw output directories. Native
row gates and separate descriptive analysis retain authority over acceptance.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import shlex
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

import run_stage1_qp_current_regression as qp
import run_stage1_ssd_scaling_matrix as scaling
import stage1_parallel_plan as planner
from stage1_host_telemetry import snapshot

SCRIPT_DIR = Path(__file__).resolve().parent
ROOT = SCRIPT_DIR.parents[2]


def now() -> str:
    return datetime.now(timezone.utc).isoformat()


def write_json(path: Path, value: dict) -> None:
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n")
    temporary.replace(path)


def campaign_inputs() -> dict:
    inputs = qp.capture_inputs()
    extras = [Path(__file__), SCRIPT_DIR / "stage1_parallel_plan.py",
              SCRIPT_DIR / "stage1_host_telemetry.py", SCRIPT_DIR / "launch_stage1_campaign.py",
              SCRIPT_DIR / "run_stage1_knee_sweep.py", SCRIPT_DIR / "collect_stage1_campaign.py",
              SCRIPT_DIR / "analyze_stage1_ssd_scaling.py", SCRIPT_DIR / "check_summary.py",
              SCRIPT_DIR / "check_stage1_acceptance.py"]
    files = {record["path"]: record for record in inputs["source_files"]}
    for path in extras:
        record = scaling.file_record(path)
        files[record["path"]] = record
    inputs["source_files"] = [files[key] for key in sorted(files)]
    inputs["source_digest"] = scaling.canonical_digest(inputs["source_files"])
    knee = scaling.INTEGRATION_ROOT / "calibration/stage1_knee_manifest.json"
    inputs["config_files"].extend(scaling.file_record(path) for path in (
        knee, knee.with_suffix(".lock.json"), qp.HISTORICAL_CONFIG.parent / "config_hopper_islip.icnt"))
    inputs["reference_files"] = [scaling.file_record(scaling.INTEGRATION_ROOT / "results" / name / "qd_saturation_summary.csv")
                                for name in sorted(qp.checker.CASES)]
    return inputs


def ready_index(pending: list[dict], occupied: int, capacity: int) -> int | None:
    return next((i for i, task in enumerate(pending) if occupied + task["slots"] <= capacity), None)


def aggregate_paths(task: dict) -> list[Path]:
    root = Path(task["out_dir"])
    return sorted(root.glob("ssd*/aggregate_summary.csv")) if task["kind"] == "knee" else [root / "aggregate_summary.csv"]


def task_outcome(task: dict, returncode: int) -> dict:
    """Do not equate a zero wrapper exit with experiment completion."""
    errors = [] if returncode == 0 else [f"runner_exit:{returncode}"]
    completed = 0
    try:
        if task["kind"] == "qp":
            report_path = Path(task["out_dir"]) / "report.json"
            errors.extend(qp.verify_report(report_path))
            report = json.loads(report_path.read_text())
            completed = sum(case.get("state") == "complete" for case in report.get("cases", []))
        else:
            paths = aggregate_paths(task)
            if len(paths) != 1:
                errors.append("missing_or_ambiguous_aggregate")
            rows = []
            for path in paths:
                with path.open(newline="") as stream:
                    rows.extend(csv.DictReader(stream))
            expected_ids = {row.row_id for row in planner.task_rows(planner.CampaignTask(**task))}
            if {row["row_id"] for row in rows} != expected_ids or len(rows) != len(expected_ids):
                errors.append("aggregate_coverage_mismatch")
            for row in rows:
                if row.get("runner_exit") == "0" and row.get("semantic_check") == "ok" and row.get("request_scale_divisor") == "1":
                    completed += 1
                else:
                    errors.append("native_row_gate:" + row.get("row_id", "missing"))
        if completed != task["expected_rows"]:
            errors.append(f"completed_rows:{completed}/{task['expected_rows']}")
    except (OSError, ValueError, KeyError, TypeError) as exc:
        errors.append("result_check:" + str(exc))
    return {"state": "COMPLETE_NATIVE_GATES" if not errors else "FAILED_OR_INCOMPLETE",
            "runner_exit": returncode, "completed_rows": completed, "errors": errors,
            "acceptance": "Native row gates checked; final raw/provenance analysis remains separate."}


def prepare(output: Path, slots: int, observed_roots: list[Path]) -> dict:
    if slots < 3:
        raise ValueError("at least three slots required for the exact QP regression")
    tasks, coverage = planner.make_tasks(output / "experiments")
    inputs_before = campaign_inputs()
    output.mkdir(parents=True, exist_ok=False)
    (output / "logs").mkdir()

    def dry_run(task):
        command = planner.dry_run_command(task)
        if command is None:
            return {"task_id": task.task_id, "method": "canonical_qp_plan_validation", "exit": 0}
        with (output / "logs" / (task.task_id + ".prepare.log")).open("w") as log:
            result = subprocess.run(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, check=False)
        return {"task_id": task.task_id, "method": "native_dry_run", "exit": result.returncode}

    with ThreadPoolExecutor(max_workers=8) as pool:
        checks = list(pool.map(dry_run, tasks))
    failures = [check for check in checks if check["exit"]]
    if campaign_inputs() != inputs_before:
        failures.append({"error": "inputs_changed_during_preparation"})
    # Retain exact generated plans/derived manifests. Native runners may only
    # rewrite these to identical contents; no raw run has been created yet.
    artifacts = [scaling.file_record(path) for path in sorted((output / "experiments").rglob("*"))
                 if path.is_file() and (path.name in {"plan.csv", "commands.sh"} or path.parent.name == "manifests")]
    record = {"schema_version": 1, "prepared_utc": now(), "state": "INVALID" if failures else "PREPARED",
              "out_dir": str(output), "simulator_slots": slots, "reserved_existing_slots": 4,
              "wall_timeout_seconds": 0, "coverage": coverage,
              "tasks": [task.to_dict() for task in tasks], "inputs": inputs_before,
              "prepared_artifacts": artifacts, "preflight": checks, "failures": failures,
              "observed_roots": [str(path.resolve()) for path in observed_roots],
              "policy": "Stage-1 full-size mechanism validation; no hardware-MSE claim. No automatic retry, resume, or source rebuild. Simulated correctness budgets remain enabled."}
    record["plan_digest"] = scaling.canonical_digest(record)
    write_json(output / "plan.json", record)
    (output / "commands.sh").write_text("\n".join(shlex.join(task.command) for task in tasks) + "\n")
    if failures:
        raise ValueError("native preparation failed; see plan.json and logs/*.prepare.log")
    return record


def read_prepared(output: Path) -> dict:
    record = json.loads((output / "plan.json").read_text())
    digest = record.pop("plan_digest")
    if scaling.canonical_digest(record) != digest:
        raise ValueError("plan digest mismatch")
    record["plan_digest"] = digest
    if record["state"] != "PREPARED" or record["out_dir"] != str(output):
        raise ValueError("not the prepared output directory")
    tasks, coverage = planner.make_tasks(output / "experiments")
    if record["tasks"] != [task.to_dict() for task in tasks] or record["coverage"] != coverage:
        raise ValueError("plan differs from canonical frozen tasks")
    if record["inputs"] != campaign_inputs():
        raise ValueError("source/config/binary/environment changed since preparation")
    for artifact in record["prepared_artifacts"]:
        if scaling.file_record(Path(artifact["path"])) != artifact:
            raise ValueError("prepared artifact changed: " + artifact["path"])
    for task in record["tasks"]:
        directory = Path(task["out_dir"])
        if (task["kind"] == "qp" and directory.exists()) or any(directory.rglob("summary.csv")) or any(directory.rglob("provenance.json")) or any(directory.rglob("gids_progress.jsonl")) or any(directory.rglob("rows")):
            raise ValueError("refusing to reuse raw task output: " + str(directory))
    return record


def finish_analysis(output: Path, record: dict) -> list[dict]:
    results = []
    for kind in ("frozen", "knee"):
        shards = record["coverage"][kind + "_shards"]
        collected = output / "analysis" / kind
        commands = [
            [sys.executable, str(SCRIPT_DIR / "collect_stage1_campaign.py"), *shards, "--out-dir", str(collected)],
            [sys.executable, str(SCRIPT_DIR / "analyze_stage1_ssd_scaling.py"), str(collected / "aggregate_summary.csv"),
             "--require-full-size", "--out", str(collected / "analysis.json")],
        ]
        for index, command in enumerate(commands):
            with (output / "logs" / f"{kind}.analysis{index}.log").open("w") as log:
                result = subprocess.run(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, check=False)
            results.append({"kind": kind, "command": command, "exit": result.returncode})
            if result.returncode:
                break
    return results


def run(output: Path) -> int:
    record = read_prepared(output)
    # Exclusive creation protects against two launchers racing on one plan.
    with (output / "started.json").open("x") as stream:
        json.dump({"started_utc": now(), "pid": os.getpid(), "plan_digest": record["plan_digest"]}, stream)
    capacity = record["simulator_slots"]
    pending = list(record["tasks"])
    active: dict[str, tuple] = {}
    outcomes: dict[str, dict] = {}
    previous = None
    last_sample = 0.0
    drift = False
    state = {"schema_version": 1, "state": "RUNNING", "started_utc": now(),
             "simulator_slot_limit": capacity, "reserved_existing_slots": 4,
             "wall_timeout_seconds": 0, "coverage": record["coverage"],
             "policy": "Diagnostic scheduler state, not Stage-1 acceptance or hardware accuracy."}

    def persist():
        state.update(updated_utc=now(), queued_tasks=len(pending),
                     occupied_simulator_slots=sum(item[0]["slots"] for item in active.values()),
                     active_tasks=[dict(task_id=key, kind=item[0]["kind"], slots=item[0]["slots"],
                                        pid=item[1].pid, started_utc=item[4], out_dir=item[0]["out_dir"])
                                   for key, item in active.items()],
                     finished_tasks=outcomes, queued_task_ids=[task["task_id"] for task in pending])
        write_json(output / "status.json", state)

    try:
        while pending or active:
            for task_id, item in list(active.items()):
                task, process, stdout, stderr, started = item
                code = process.poll()
                if code is not None:
                    stdout.close()
                    stderr.close()
                    outcomes[task_id] = dict(task_outcome(task, code), started_utc=started, finished_utc=now())
                    del active[task_id]
                    print(f"{now()} {task_id}: {outcomes[task_id]['state']} exit={code}", flush=True)
            occupied = sum(item[0]["slots"] for item in active.values())
            index = ready_index(pending, occupied, capacity)
            if index is not None and not drift:
                # Check once per dispatch wave; native runners also check each
                # row before/after. A dirty-source change blocks future tasks.
                drift = campaign_inputs() != record["inputs"]
                if drift:
                    state["state"] = "INPUT_DRIFT_DRAINING_ACTIVE"
                    state["error"] = "source/config/binary/environment drift; no further tasks launched"
                while index is not None and not drift:
                    task = pending.pop(index)
                    stdout = (output / "logs" / (task["task_id"] + ".stdout.log")).open("x")
                    stderr = (output / "logs" / (task["task_id"] + ".stderr.log")).open("x")
                    try:
                        process = subprocess.Popen(task["command"], cwd=ROOT, stdout=stdout, stderr=stderr)
                    except OSError as exc:
                        stdout.close()
                        stderr.close()
                        outcomes[task["task_id"]] = {"state": "LAUNCH_FAILED", "errors": [str(exc)], "finished_utc": now()}
                    else:
                        active[task["task_id"]] = (task, process, stdout, stderr, now())
                        occupied += task["slots"]
                        print(f"{now()} started {task['task_id']} pid={process.pid} slots={task['slots']}", flush=True)
                    index = ready_index(pending, occupied, capacity)
            persist()
            if time.monotonic() - last_sample >= 60:
                try:
                    previous = snapshot([output / "experiments", *(Path(path) for path in record["observed_roots"])], previous)
                    write_json(output / "host_latest.json", previous)
                    with (output / "host_telemetry.jsonl").open("a") as stream:
                        stream.write(json.dumps(previous, separators=(",", ":")) + "\n")
                except (OSError, ValueError) as exc:
                    state["telemetry_error"] = str(exc)
                last_sample = time.monotonic()
            if drift and not active:
                state["state"] = "BLOCKED_INPUT_DRIFT"
                persist()
                return 2
            if pending or active:
                time.sleep(2)
        state["state"] = "ANALYZING"
        persist()
        state["analysis"] = finish_analysis(output, record)
        state["inputs_stable_at_end"] = campaign_inputs() == record["inputs"]
        failed = (any(item["state"] != "COMPLETE_NATIVE_GATES" for item in outcomes.values()) or
                  any(item["exit"] for item in state["analysis"]) or not state["inputs_stable_at_end"])
        state["state"] = "FINISHED_WITH_FAILURES" if failed else "FINISHED_DESCRIPTIVE_ONLY"
        state["finished_utc"] = now()
        persist()
        return int(failed)
    except BaseException as exc:
        state.update(state="INTERRUPTED_OR_SCHEDULER_ERROR", error=f"{type(exc).__name__}: {exc}")
        persist()
        raise


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "run"))
    parser.add_argument("--out-dir", required=True, type=Path)
    parser.add_argument("--slots", type=int, default=44)
    parser.add_argument("--observe-root", action="append", type=Path, default=[])
    args = parser.parse_args()
    try:
        if args.action == "prepare":
            result = prepare(args.out_dir.resolve(), args.slots, args.observe_root)
            print(f"PREPARED: {result['coverage']['planned_rows']} rows / {len(result['tasks'])} tasks; {args.slots} simulator slots; timeout=0")
            return 0
        return run(args.out_dir.resolve())
    except (OSError, ValueError, KeyError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    raise SystemExit(main())
