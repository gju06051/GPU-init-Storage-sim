#!/usr/bin/env python3
"""Plan disjoint full-size Stage-1 jobs without changing native runner inputs.

Frozen HBM chunk groups and reference/ablation groups remain whole so the
existing native validators run unchanged. Planning does not create files or
start subprocesses; the separate campaign scheduler owns execution.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from itertools import zip_longest
from pathlib import Path
import sys
from typing import Any, Iterable

import check_stage1_qp_scaling as qp_checker
import run_stage1_knee_sweep as knee
import run_stage1_ssd_scaling_matrix as scaling


@dataclass(frozen=True)
class CampaignTask:
    task_id: str
    kind: str
    slots: int
    command: tuple[str, ...]
    out_dir: str
    expected_rows: int

    def to_dict(self) -> dict[str, Any]:
        record = asdict(self)
        record["command"] = list(self.command)
        return record


def command_options(task: CampaignTask) -> dict[str, str]:
    """Parse our native CLI subset, rejecting ambiguous or duplicate options."""
    options: dict[str, str] = {}
    tokens = task.command[2:]
    if len(tokens) % 2:
        raise ValueError(f"{task.task_id}: expected option/value pairs")
    for option, value in zip(tokens[::2], tokens[1::2]):
        if not option.startswith("--") or option in options:
            raise ValueError(f"{task.task_id}: malformed or duplicate option {option}")
        options[option] = value
    return options


def dry_run_command(task: CampaignTask) -> tuple[str, ...] | None:
    """QP has no native dry-run; its three cases are validated structurally."""
    return None if task.kind == "qp" else (*task.command, "--dry-run")


def task_rows(task: CampaignTask) -> tuple[scaling.PlanRow, ...]:
    """Resolve native selections to actual frozen rows, with their validators."""
    options = command_options(task)
    if task.kind == "qp":
        return ()
    manifest_path = Path(options["--manifest"])
    if task.kind == "knee":
        extension, base = knee.load_inputs(manifest_path)
        counts = scaling.csv_int_set(options["--counts"])
        profiles = scaling.csv_set(options["--profiles"])
        if len(counts) != 1 or not counts <= set(extension["ssd_counts"]):
            raise ValueError(f"{task.task_id}: knee shard must select one frozen count")
        if len(profiles) != 1 or not profiles <= set(extension["profiles"]):
            raise ValueError(f"{task.task_id}: knee shard must select one frozen profile")
        manifest = knee.derived_manifest(extension, base, next(iter(counts)))
        rows = scaling.build_plan(manifest, profiles=profiles,
                                  products={extension["synthetic_product"]},
                                  campaigns={"one_factor_ablation"})
    elif task.kind == "frozen":
        manifest = knee.read_frozen(manifest_path)
        selections = {name: (scaling.csv_int_set(options["--" + name]) if name == "counts"
                            else scaling.csv_set(options["--" + name]))
                      for name in ("profiles", "products", "modes", "counts", "campaigns")
                      if "--" + name in options}
        rows = scaling.build_plan(manifest, **selections)
    else:
        raise ValueError(f"unknown task kind: {task.kind}")
    errors = scaling.validate_manifest(manifest, manifest_path) + scaling.validate_plan(rows, manifest)
    if errors:
        raise ValueError(f"{task.task_id}: " + "; ".join(errors))
    return tuple(rows)


def validate_tasks(tasks: Iterable[CampaignTask]) -> dict[str, Any]:
    """Require exact full coverage and account for every child simulator slot."""
    tasks = tuple(tasks)
    if len({task.task_id for task in tasks}) != len(tasks):
        raise ValueError("duplicate task ID")
    outputs = [Path(task.out_dir).resolve() for task in tasks]
    if len(set(outputs)) != len(outputs):
        raise ValueError("duplicate task output directory")
    for index, output in enumerate(outputs):
        if any(output in other.parents or other in output.parents for other in outputs[index + 1:]):
            raise ValueError("overlapping task output directories")
    expected_frozen = scaling.build_plan(knee.read_frozen(scaling.DEFAULT_MANIFEST))
    extension, base = knee.load_inputs(knee.DEFAULT_MANIFEST)
    expected_knee = [row for count in extension["ssd_counts"] for row in scaling.build_plan(
        knee.derived_manifest(extension, base, count), products={extension["synthetic_product"]},
        campaigns={"one_factor_ablation"})]
    expected = {"frozen": {row.row_id: row for row in expected_frozen},
                "knee": {row.row_id: row for row in expected_knee},
                "qp": {name: None for name in qp_checker.CASES}}
    seen: dict[str, dict[str, Any]] = {kind: {} for kind in expected}
    scripts = {"frozen": "run_stage1_ssd_scaling_matrix.py",
               "knee": "run_stage1_knee_sweep.py", "qp": "run_stage1_qp_current_regression.py"}
    kind_tasks = dict.fromkeys(expected, 0)
    for task in tasks:
        if task.kind not in expected:
            raise ValueError(f"unknown task kind: {task.kind}")
        if len(task.command) < 2 or Path(task.command[1]).resolve() != scaling.SCRIPT_DIR / scripts[task.kind]:
            raise ValueError(f"{task.task_id}: command is not the native runner")
        options = command_options(task)
        allowed = {"--out-dir", "--timeout", "--jobs"} if task.kind == "qp" else {
            "--out-dir", "--timeout", "--manifest", "--request-scale-divisor", "--profiles", "--counts"}
        if task.kind == "frozen":
            allowed |= {"--campaigns", "--products", "--modes"}
        if options.keys() - allowed:
            raise ValueError(f"{task.task_id}: unexpected options {sorted(options.keys() - allowed)}")
        if options.get("--out-dir") != task.out_dir or options.get("--timeout") != "0":
            raise ValueError(f"{task.task_id}: output or zero-timeout contract changed")
        required_slots = 3 if task.kind == "qp" else 1
        if task.slots != required_slots or int(options.get("--jobs", "1")) > task.slots:
            raise ValueError(f"{task.task_id}: child concurrency exceeds declared slots")
        if task.kind == "qp":
            if options.get("--jobs") != "3":
                raise ValueError("QP must reserve and run three slots")
            actual = {name: None for name in qp_checker.CASES}
        else:
            if options.get("--request-scale-divisor") != "1":
                raise ValueError(f"{task.task_id}: full request count changed")
            manifest_path = scaling.DEFAULT_MANIFEST if task.kind == "frozen" else knee.DEFAULT_MANIFEST
            if Path(options["--manifest"]).resolve() != manifest_path.resolve():
                raise ValueError(f"{task.task_id}: canonical manifest changed")
            rows = task_rows(task)
            actual = {row.row_id: row for row in rows}
            if len(actual) != len(rows) or not rows:
                raise ValueError(f"{task.task_id}: empty or duplicated row selection")
        if len(actual) != task.expected_rows:
            raise ValueError(f"{task.task_id}: expected row count differs from native selection")
        overlap = seen[task.kind].keys() & actual.keys()
        if overlap:
            raise ValueError(f"overlapping {task.kind} rows: {sorted(overlap)}")
        seen[task.kind].update(actual)
        kind_tasks[task.kind] += 1
    for kind in expected:
        if seen[kind] != expected[kind]:
            raise ValueError(f"{kind}: coverage differs from the canonical frozen plan")
    return {"schema_version": 1, "planned_tasks": len(tasks),
            "planned_rows": sum(len(rows) for rows in seen.values()),
            "kind_tasks": kind_tasks, "kind_rows": {kind: len(rows) for kind, rows in seen.items()},
            "row_ids": {kind: sorted(rows) for kind, rows in seen.items()},
            "frozen_shards": [task.out_dir for task in tasks if task.kind == "frozen"],
            "knee_shards": [str(Path(task.out_dir) / ("ssd" + command_options(task)["--counts"]))
                            for task in tasks if task.kind == "knee"],
            "qp_report": next(str(Path(task.out_dir) / "report.json") for task in tasks if task.kind == "qp")}


def make_tasks(output_root: Path | str) -> tuple[tuple[CampaignTask, ...], dict[str, Any]]:
    """Return 77 immutable jobs covering 108 frozen, 84 knee and three QP rows."""
    root = Path(output_root).resolve()
    tasks: list[CampaignTask] = []

    def add(task_id: str, kind: str, expected_rows: int, *selection: str) -> None:
        output = root / kind / "shards" / task_id if kind != "qp" else root / "qp"
        script = {"frozen": "run_stage1_ssd_scaling_matrix.py", "knee": "run_stage1_knee_sweep.py",
                  "qp": "run_stage1_qp_current_regression.py"}[kind]
        command = [sys.executable, str(scaling.SCRIPT_DIR / script), *selection,
                   "--timeout", "0", "--out-dir", str(output)]
        if kind == "qp":
            command.extend(("--jobs", "3"))
        else:
            manifest = scaling.DEFAULT_MANIFEST if kind == "frozen" else knee.DEFAULT_MANIFEST
            command.extend(("--manifest", str(manifest), "--request-scale-divisor", "1"))
        tasks.append(CampaignTask(task_id, kind, 3 if kind == "qp" else 1,
                                  tuple(command), str(output), expected_rows))

    add("qp_current", "qp", len(qp_checker.CASES))
    extension, _ = knee.load_inputs(knee.DEFAULT_MANIFEST)
    for count in extension["ssd_counts"]:
        for profile in extension["profiles"]:
            add(f"{profile}__ssd{count}", "knee", 1 + len(extension["relief_variations"]),
                "--counts", str(count), "--profiles", profile)
    manifest = knee.read_frozen(scaling.DEFAULT_MANIFEST)
    for profile in manifest["gpu_profiles"]:
        add(f"ablation__{profile}", "frozen", 1 + len(manifest["one_factor_ablations"]),
            "--campaigns", "one_factor_ablation", "--profiles", profile)
    for selection in manifest["hbm_granularity_points"]:
        for profile in manifest["gpu_profiles"]:
            for mode in ("cache_api_only", "full_cold_storage"):
                add(f"hbm__{profile}__{selection['product']}__{mode}", "frozen", 3,
                    "--campaigns", "hbm_granularity", "--profiles", profile,
                    "--products", selection["product"], "--counts", str(selection["ssd_count"]),
                    "--modes", mode)
    # Interleave profile/path series, with the largest storage budgets first
    # inside each series, so slow Samsung singletons enter the worker pool early.
    baselines = scaling.build_plan(manifest, campaigns={"ssd_scaling"})
    series = [sorted((row for row in baselines if row.profile == profile and row.mode == mode),
                     key=lambda row: scaling.execution_budget(row, 1)["max_cycle"], reverse=True)
              for profile in manifest["gpu_profiles"] for mode in manifest["fixed_shape"]["modes"]]
    for group in zip_longest(*series):
        for row in group:
            if row is not None:
                add(row.row_id, "frozen", 1, "--campaigns", "ssd_scaling",
                    "--profiles", row.profile, "--products", row.product,
                    "--counts", str(row.ssd_count), "--modes", row.mode)
    frozen_tasks = tuple(tasks)
    return frozen_tasks, validate_tasks(frozen_tasks)
