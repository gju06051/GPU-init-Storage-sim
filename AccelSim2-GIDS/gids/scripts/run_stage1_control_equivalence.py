#!/usr/bin/env python3
"""Same-binary control-host optimization / progress-observation equivalence.

These are bounded mechanism regressions, not hardware calibration or full-size
QP acceptance. Every successful pair must finish and cleanly drain exactly the
declared work. Identical timeboxed/partial runs are never equivalent evidence.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
import re
import shlex
import subprocess
import sys
import time
from typing import Any

import compare_summary_equivalence as exact
import run_stage1_integrated_adversarial as adversarial
import run_stage1_ssd_scaling_matrix as scaling


SCRIPT = Path(__file__).resolve()
DEFAULT_OUT = scaling.INTEGRATION_ROOT / "results/stage1_control_equivalence"
SCOPE = "bounded_mechanism_equivalence_not_hardware_or_full_qp_calibration"
HOST_FLAG = "GIDS_CONTROL_HOST_OPTIMIZATION"
VARIANTS = {
    "reference": {"optimization": 0, "progress": "off"},
    "observed": {"optimization": 0, "progress": "on"},
    "optimized": {"optimization": 1, "progress": "on"},
}
PAIRS = {"observation": ("reference", "observed"),
         "optimization": ("observed", "optimized")}
HOST_VALUE_OPTIONS = frozenset({"--gids-progress", "--gids-progress-interval-ms"})
HOST_ENV = frozenset({HOST_FLAG, "GIDS_PROGRESS_FILE", "GIDS_PROGRESS_INTERVAL_MS"})
ZERO_FIELDS = tuple(dict.fromkeys((
    "exit_code", "timed_out", "max_cycle_hit", "summary_recovered_from_logs",
    "gids_completion_drain_limit_hit", *scaling.ZERO_DRAIN_FIELDS,
    *adversarial.ZERO_FIELDS,
)))
ONE_FIELDS = ("final_sim_stats_present", "backend_runtime_stats_present", "gids_runtime_stats_present")
REQUIRED_COLUMNS = frozenset({
    "status", "sim_cycles", "tot_sim_cycles", "runner_command", *ZERO_FIELDS,
    *ONE_FIELDS, "gids_total_transactions_created", "gids_total_transactions_completed",
    "gids_total_control_memory_requests", "gids_total_control_native_completions",
    "gids_total_dram_cache_requests", "gids_total_dram_cache_native_completions",
    "gids_total_cache_slot_ref_acquires", "gids_total_cache_slot_ref_releases",
    "gids_poll_async_stage_scheduled", "gids_poll_async_stage_completed",
})


@dataclass(frozen=True)
class Case:
    name: str
    mode: str
    requests: int
    queue_pairs: int
    controller_depth: int
    kind: str = "adversarial"
    storage_backend_model: str = "target_ssd_envelope"


CASES = {
    "direct_qd1": Case("direct_qd1", "direct_raw", 32, 1, 1),
    "direct_qd2": Case("direct_qd2", "direct_raw", 32, 1, 2),
    "direct_qd4": Case("direct_qd4", "direct_raw", 32, 1, 4),
    "cold_qd4": Case("cold_qd4", "full_cold_storage", 32, 1, 4),
    "cache_4096": Case("cache_4096", "cache_api_only", 4096, 128, 1024, "cache"),
    **{f"qp{qp}_scaled": Case(f"qp{qp}_scaled", "direct_raw", 256, qp, 1024, "qp",
                              "swarmio_artifact" if qp == 256 else "target_ssd_envelope")
       for qp in (64, 128, 256)},
}
DEFAULT_CASES = ("direct_qd1", "direct_qd2", "direct_qd4", "cold_qd4", "cache_4096")


def set_option(command: list[str], option: str, value: str) -> None:
    positions = [index for index, token in enumerate(command) if token == option]
    if len(positions) > 1:
        raise ValueError("duplicate option: " + option)
    if positions:
        if positions[0] + 1 >= len(command):
            raise ValueError("missing option value: " + option)
        command[positions[0] + 1] = value
    else:
        command.extend((option, value))


def set_environment(command: list[str], name: str, value: str) -> None:
    positions = [index + 1 for index, token in enumerate(command[:-1])
                 if token == "--extra-env" and command[index + 1].split("=", 1)[0] == name]
    if len(positions) > 1:
        raise ValueError("duplicate environment override: " + name)
    if positions:
        command[positions[0]] = name + "=" + value
    else:
        command.extend(("--extra-env", name + "=" + value))


def command_for(case: Case, variant: str, output: Path, timeout: int,
                progress_interval_ms: int = 1000) -> list[str]:
    if case.kind == "cache":
        manifest = scaling.load_manifest(scaling.DEFAULT_MANIFEST)
        candidates = scaling.build_plan(manifest, profiles={"bam_a100_pcie4"},
                                        modes={"cache_api_only"}, counts={10}, campaigns={"ssd_scaling"})
        selected = [row for row in candidates if "optane" in row.product.lower()]
        if len(selected) != 1:
            raise ValueError("expected one canonical A100 Optane SSD10 cache-only row")
        row = selected[0]
        budget = scaling.execution_budget(row, 64, timeout=timeout)
        command = scaling.runner_command(row, manifest, scaling.DEFAULT_MANIFEST, output, 64,
                                         budget["max_cycle"], budget["drain_extra_cycle"], timeout)
        if scaling.scaled_requests(row, 64) != case.requests:
            raise ValueError("canonical cache shape no longer has 4096 scaled requests")
    else:
        command = adversarial.command_for({"name": case.name, "mode": case.mode,
                                            "controller_depth": case.controller_depth}, output, timeout)
        for option, value in {"--latencies": "60", "--max-cycle": "2000000",
                              "--gids-completion-drain-max-extra-cycle": "2000000"}.items():
            set_option(command, option, value)
        for name, value in {"GIDS_STORAGE_READ_LATENCY": "60",
                            "GIDS_STORAGE_READ_JITTER_CYCLES": "31",
                            "GIDS_STORAGE_READ_TAIL_EXTRA_CYCLES": "500",
                            "GIDS_STORAGE_BLOCK_SIZE": "512"}.items():
            set_environment(command, name, value)
        if case.kind == "qp":
            # Reduced one-SSD physical-producer mechanism workload. This is
            # deliberately NOT the 262K logical-producer full-shape QP gate.
            for option, value in {"--gids-num-queues": str(case.queue_pairs),
                                  "--queue-limits": "1024", "--gids-sq-depth": "1024",
                                  "--gids-cq-depth": "1024", "--gids-cid-count": "1024",
                                  "--gids-control-queue-depth": "16",
                                  "--gids-storage-queue-depth": "0",
                                  "--gids-cache-capacity": str(case.requests * 512)}.items():
                set_option(command, option, value)
            for name, value in {"GIDS_SCADA_THREADS": str(case.requests),
                                "GIDS_SCADA_QUEUE_PAIRS": str(case.queue_pairs),
                                "GIDS_SCADA_QUEUE_PAIRS_PER_SSD": str(case.queue_pairs),
                                "GIDS_QUEUE_PAIRS_PER_SSD": str(case.queue_pairs),
                                "GIDS_SCADA_LOCALITY_PAGES": str(case.requests),
                                "GIDS_STORAGE_PAGES_PER_SSD": str(case.requests)}.items():
                set_environment(command, name, value)
            if case.storage_backend_model == "swarmio_artifact":
                set_option(command, "--gids-storage-backend-model", case.storage_backend_model)
                set_option(command, "--gids-swarmio-worker-queue-size", "32768")
    spec = VARIANTS[variant]
    set_environment(command, HOST_FLAG, str(spec["optimization"]))
    set_option(command, "--gids-progress", str(spec["progress"]))
    set_option(command, "--gids-progress-interval-ms", str(progress_interval_ms))
    return command


def normalize_command(command: str | list[str]) -> str:
    """Remove only explicit observation / host-algorithm selector tokens.

    Model CLI/env tokens retain exact order and values; the shared comparator
    additionally canonicalizes its narrowly defined host paths/timeouts.
    """
    tokens = shlex.split(command) if isinstance(command, str) else list(command)
    kept: list[str] = []
    index = 0
    while index < len(tokens):
        token = tokens[index]
        if token in HOST_VALUE_OPTIONS:
            if index + 1 >= len(tokens):
                raise ValueError("missing host option value: " + token)
            index += 2
            continue
        if any(token.startswith(option + "=") for option in HOST_VALUE_OPTIONS):
            index += 1
            continue
        if token == "--extra-env":
            if index + 1 >= len(tokens):
                raise ValueError("missing --extra-env value")
            if tokens[index + 1].split("=", 1)[0] in HOST_ENV:
                index += 2
                continue
        if token.startswith("--extra-env=") and token.split("=", 2)[1] in HOST_ENV:
            index += 1
            continue
        kept.append(token)
        index += 1
    return exact.canonicalize_runner_command(shlex.join(kept))


def clean_errors(case: Case, row: dict[str, str]) -> list[str]:
    errors: list[str] = []

    def number(name: str) -> int:
        try:
            return scaling.strict_nonnegative_integer(row.get(name), name)
        except ValueError as exc:
            errors.append(str(exc))
            return -1

    if row.get("status") != "OK":
        errors.append("status_not_ok:" + row.get("status", "missing"))
    for name in required_zero_fields(case):
        if number(name) != 0:
            errors.append("not_clean_zero:" + name)
    for name in ONE_FIELDS:
        if number(name) != 1:
            errors.append("missing_final_stats:" + name)
    if number("sim_cycles") <= 0 or number("tot_sim_cycles") <= 0:
        errors.append("missing_positive_final_cycles")
    for name in ("gids_total_transactions_created", "gids_total_transactions_completed"):
        if number(name) != case.requests:
            errors.append("inexact_work:" + name)
    for left, right in (("gids_total_control_memory_requests", "gids_total_control_native_completions"),
                        ("gids_total_dram_cache_requests", "gids_total_dram_cache_native_completions"),
                        ("gids_total_cache_slot_ref_acquires", "gids_total_cache_slot_ref_releases")):
        if number(left) != number(right):
            errors.append("not_conserved:" + left)
    storage = 0 if case.mode == "cache_api_only" else case.requests
    storage_fields = ("gids_total_storage_read_requests", "gids_total_storage_read_completions")
    if case.storage_backend_model == "target_ssd_envelope":
        storage_fields += ("gids_ssd_array_accepted", "gids_ssd_array_completed")
    for name in storage_fields:
        if number(name) != storage:
            errors.append("inexact_storage_work:" + name)
    for name in ("gids_total_storage_writeback_requests", "gids_total_storage_writeback_completions"):
        if number(name) != 0:
            errors.append("read_only_wrote_storage:" + name)
    if case.mode == "direct_raw":
        if number("gids_total_direct_io_completions") != case.requests:
            errors.append("inexact_direct_completions")
    else:
        for name in ("gids_total_accesses", "gids_total_cache_slot_replay_requests",
                     "gids_total_cache_slot_replay_completions"):
            if number(name) != case.requests:
                errors.append("inexact_cache_work:" + name)
        for name, expected in (("gids_total_hits", case.requests if storage == 0 else 0),
                               ("gids_total_misses", storage)):
            if number(name) != expected:
                errors.append("unexpected_cache_path:" + name)
    stages: list[list[int]] = []
    for name in ("gids_poll_async_stage_scheduled", "gids_poll_async_stage_completed"):
        value = row.get(name, "")
        if not re.fullmatch(r"\d+(,\d+){6}", value):
            errors.append("missing_poll_graph:" + name)
        else:
            stages.append(list(map(int, value.split(","))))
    if len(stages) == 2:
        if stages[0] != stages[1]:
            errors.append("poll_graph_not_drained")
        if stages[0][1] != storage or stages[0][-1] != storage:
            errors.append("inexact_poll_command_boundaries")
    return errors


def required_zero_fields(case: Case) -> tuple[str, ...]:
    # SwarmIO artifact scheduling has no per-device SSD array. This removes
    # only inapplicable array fields; storage / worker / commit / SQ/CQ/CID /
    # control / HBM / shader-resource drain and exact requests remain required.
    return tuple(name for name in ZERO_FIELDS
                 if case.storage_backend_model == "target_ssd_envelope" or not name.startswith("gids_ssd_array_"))


def comparison(case: Case, baseline: dict[str, str], candidate: dict[str, str],
               baseline_command: list[str], candidate_command: list[str]) -> dict[str, Any]:
    errors = ["baseline:" + error for error in clean_errors(case, baseline)]
    errors += ["candidate:" + error for error in clean_errors(case, candidate)]
    tables = []
    for label, row, command in (("baseline", baseline, baseline_command),
                                ("candidate", candidate, candidate_command)):
        converted = dict(row)
        converted["runner_command"] = normalize_command(command)
        tables.append(exact.CsvTable(Path(label), tuple(converted), (converted,)))
    try:
        result = exact.compare_tables(
            *tables, use_default_ignores=False,
            extra_ignored_columns=set(exact.DEFAULT_IGNORED_COLUMNS) - {"summary_recovered_from_logs"},
            extra_ignored_prefixes=(*exact.DEFAULT_IGNORED_PREFIXES, "gids_progress_"),
            required_columns=(set(REQUIRED_COLUMNS) - (set(ZERO_FIELDS) - set(required_zero_fields(case)))))
        errors.extend(result.issues)
        compared, ignored = list(result.compared_columns), list(result.ignored_columns)
    except (exact.InputError, ValueError) as exc:
        errors.append("comparison_error:" + str(exc))
        compared, ignored = [], []
    return {"status": "PASS" if not errors else "FAIL", "errors": errors,
            "compared_columns": compared, "ignored_columns": ignored,
            "sim_cycles": baseline.get("sim_cycles", "")}


def capture_inputs(commands: list[list[str]]) -> dict[str, Any]:
    manifest = scaling.load_manifest(scaling.DEFAULT_MANIFEST)
    captured = scaling.capture_inputs(manifest, scaling.DEFAULT_MANIFEST)
    sources = {item["path"]: item for item in captured["source_files"]}
    for path in (SCRIPT, Path(adversarial.__file__), Path(exact.__file__)):
        item = scaling.file_record(path)
        sources[item["path"]] = item
    captured["source_files"] = [sources[key] for key in sorted(sources)]
    captured["source_digest"] = scaling.canonical_digest(captured["source_files"])
    configs = {item["path"]: item for item in captured["config_files"]}
    for command in commands:
        for option in ("--manifest", "--gpgpusim-config"):
            item = scaling.file_record(Path(command[command.index(option) + 1]))
            configs[item["path"]] = item
    captured["config_files"] = [configs[key] for key in sorted(configs)]
    return captured


def current_input_errors(inputs: dict[str, Any]) -> list[str]:
    errors = []
    for category in ("source_files", "binary_files", "config_files"):
        for record in inputs[category]:
            try:
                if scaling.file_record(Path(record["path"])) != record:
                    errors.append("changed_input:" + record["path"])
            except OSError as exc:
                errors.append("unreadable_input:" + str(exc))
    return errors


def run_variant(case: Case, variant: str, output: Path, command: list[str],
                inputs: dict[str, Any], allow_unimplemented_reference: bool) -> dict[str, Any]:
    output.mkdir(parents=True, exist_ok=False)
    result: dict[str, Any] = {"case": asdict(case), "variant": variant, "command": command,
                              "inputs_digest": scaling.canonical_digest(inputs), "state": "running"}
    scaling.write_json(output / "run.json", result)
    errors = current_input_errors(inputs)
    started = time.monotonic()
    if errors:
        result.update(status="FAIL", errors=errors, state="not_started_input_changed")
        scaling.write_json(output / "run.json", result)
        return result
    with (output / "runner.stdout.log").open("w") as stdout, (output / "runner.stderr.log").open("w") as stderr:
        process = subprocess.run(command, cwd=scaling.INTEGRATION_ROOT, stdout=stdout, stderr=stderr, check=False)
    result["host_elapsed_seconds"] = time.monotonic() - started
    result["runner_exit"] = process.returncode
    if process.returncode != 0:
        errors.append("runner_exit:" + str(process.returncode))
    summary = output / "summary.csv"
    row: dict[str, str] = {}
    try:
        table = exact.read_table(summary)
        if len(table.rows) != 1:
            raise ValueError("expected exactly one summary row")
        row = dict(table.rows[0])
        errors.extend(clean_errors(case, row))
    except (exact.InputError, ValueError) as exc:
        errors.append("summary_error:" + str(exc))
    marker_verified = False
    if row:
        try:
            text = Path(row["stdout"]).read_text(encoding="utf-8", errors="replace")
            if "GPGPU-Sim: *** exit detected ***" not in text:
                errors.append("missing_normal_exit_marker")
            markers = re.findall(r"^GIDS control host optimization: enabled=([01]) partition=\d+$", text, re.MULTILINE)
            marker_verified = bool(markers) and all(int(value) == VARIANTS[variant]["optimization"] for value in markers)
            if not marker_verified and not (allow_unimplemented_reference and not markers and
                                             VARIANTS[variant]["optimization"] == 0):
                errors.append("host_optimization_runtime_marker_missing_or_wrong")
        except (KeyError, OSError) as exc:
            errors.append("stdout_error:" + str(exc))
        if VARIANTS[variant]["progress"] == "on":
            try:
                if scaling.strict_nonnegative_integer(row.get("gids_progress_records"), "progress_records") <= 0:
                    errors.append("enabled_progress_did_not_record")
                if scaling.strict_nonnegative_integer(row.get("gids_progress_errors"), "progress_errors") != 0:
                    errors.append("progress_parse_errors")
                if scaling.strict_nonnegative_integer(row.get("gids_progress_truncated_last_line"), "progress_truncated") != 0:
                    errors.append("clean_run_progress_truncated")
                if row.get("gids_progress_enabled") != "on":
                    errors.append("enabled_progress_not_acknowledged")
            except ValueError as exc:
                errors.append(str(exc))
        elif row.get("gids_progress_enabled") != "off":
            errors.append("disabled_progress_not_acknowledged")
    artifacts = {}
    for name, path in (("summary", summary), ("runner_stdout", output / "runner.stdout.log"),
                       ("runner_stderr", output / "runner.stderr.log"),
                       *((name, Path(row[name])) for name in ("stdout", "stderr", "gpgpusim_config_run", "gids_progress_path")
                         if row.get(name))):
        if path.is_file():
            artifacts[name] = scaling.file_record(path)
    errors.extend(current_input_errors(inputs))
    result.update(state="complete", status="PASS" if not errors else "FAIL", errors=errors,
                  summary_path=str(summary), artifacts=artifacts,
                  host_optimization_runtime_marker_verified=marker_verified)
    scaling.write_json(output / "run.json", result)
    print(f"{result['status']}: {case.name}/{variant} ({result['host_elapsed_seconds']:.2f}s)", flush=True)
    return result


def finalize_report(report: dict[str, Any]) -> None:
    runs = {(run["case"]["name"], run["variant"]): run for run in report["runs"]}
    pairs = []
    for name in report["selected_cases"]:
        for purpose, (left, right) in PAIRS.items():
            pair: dict[str, Any] = {"case": name, "purpose": purpose, "baseline": left, "candidate": right}
            if (name, left) not in runs or (name, right) not in runs:
                pair.update(status="NOT_RUN", errors=["both_variants_required"])
            else:
                baseline, candidate = runs[name, left], runs[name, right]
                if baseline["status"] != "PASS" or candidate["status"] != "PASS":
                    pair.update(status="FAIL", errors=["both_clean_variants_required"])
                elif baseline["inputs_digest"] != candidate["inputs_digest"]:
                    pair.update(status="FAIL", errors=["same_source_config_binary_required"])
                elif purpose == "optimization" and not (baseline["host_optimization_runtime_marker_verified"] and
                                                          candidate["host_optimization_runtime_marker_verified"]):
                    pair.update(status="FAIL", errors=["runtime_optimization_switch_not_verified"])
                else:
                    pair.update(comparison(CASES[name], scaling.read_first_csv_row(Path(baseline["summary_path"])),
                                           scaling.read_first_csv_row(Path(candidate["summary_path"])),
                                           baseline["command"], candidate["command"]))
                    pair["baseline_host_seconds"] = baseline["host_elapsed_seconds"]
                    pair["candidate_host_seconds"] = candidate["host_elapsed_seconds"]
                    pair["observed_host_speedup_single_pair"] = (baseline["host_elapsed_seconds"] /
                                                                candidate["host_elapsed_seconds"])
                    pair["host_timing_note"] = "one pair; not a statistically established speedup"
            pairs.append(pair)
    report["pairs"] = pairs
    selected_pairs = [pair for pair in pairs if pair["baseline"] in report["selected_variants"] and
                      pair["candidate"] in report["selected_variants"]]
    report["status"] = ("FAIL" if report["errors"] or any(run["status"] != "PASS" for run in report["runs"])
                        or any(pair["status"] != "PASS" for pair in selected_pairs)
                        else "PASS_SELECTED_PAIRS" if selected_pairs else "CLEAN_RUNS_NO_EQUIVALENCE_PAIR")
    report["all_cases_all_pairs_complete"] = (set(report["selected_cases"]) == set(CASES) and
                                               all(pair["status"] == "PASS" for pair in pairs))


def artifact_errors(runs: list[dict[str, Any]]) -> list[str]:
    errors = []
    for run in runs:
        for record in run.get("artifacts", {}).values():
            try:
                if scaling.file_record(Path(record["path"])) != record:
                    errors.append("changed_output:" + record["path"])
            except OSError as exc:
                errors.append("unreadable_output:" + str(exc))
    return errors


def selections(value: str, choices: dict[str, Any]) -> list[str]:
    names = value.split(",")
    if not names or any(name not in choices for name in names) or len(names) != len(set(names)):
        raise ValueError("selection must contain unique names from " + ",".join(choices))
    return names


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--cases", default=",".join(DEFAULT_CASES), help=",".join(CASES))
    parser.add_argument("--variants", default=",".join(VARIANTS), help=",".join(VARIANTS))
    parser.add_argument("--timeout", type=int, default=600, help="positive per-simulator wall cap; timeout never passes")
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument("--progress-interval-ms", type=int, default=1000)
    parser.add_argument("--allow-unimplemented-reference", action="store_true",
                        help="observation-only pre-optimization proof; cannot select optimized")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    try:
        cases, variants = selections(args.cases, CASES), selections(args.variants, VARIANTS)
        if args.timeout <= 0 or args.jobs <= 0 or args.progress_interval_ms < 0:
            raise ValueError("timeout/jobs must be positive; progress interval must be nonnegative")
        if args.allow_unimplemented_reference and "optimized" in variants:
            raise ValueError("unimplemented reference exception cannot include optimized")
        root = args.out_dir.resolve()
        if root.exists():
            raise ValueError("output already exists; use a fresh evidence directory: " + str(root))
        jobs = [(CASES[name], variant, root / name / variant,
                 command_for(CASES[name], variant, root / name / variant, args.timeout, args.progress_interval_ms))
                for name in cases for variant in variants]
        inputs = capture_inputs([job[3] for job in jobs])
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    root.mkdir(parents=True)
    scaling.write_json(root / "inputs.json", inputs)
    report = {"schema_version": 1, "scope": SCOPE, "created_utc": datetime.now(timezone.utc).isoformat(),
              "selected_cases": cases, "selected_variants": variants, "jobs": args.jobs,
              "allow_unimplemented_reference": args.allow_unimplemented_reference,
              "inputs_digest": scaling.canonical_digest(inputs), "inputs_file": str(root / "inputs.json"),
              "plan": [{"case": asdict(case), "variant": variant, "output": str(output), "command": command}
                       for case, variant, output, command in jobs], "runs": [], "errors": [], "status": "PLANNED"}
    scaling.write_json(root / "report.json", report)
    if args.dry_run:
        print(f"PLANNED: {len(jobs)} runs; no simulator execution: {root}")
        return 0
    started = time.monotonic()
    with ThreadPoolExecutor(max_workers=args.jobs) as executor:
        futures = {executor.submit(run_variant, case, variant, output, command, inputs,
                                   args.allow_unimplemented_reference): (case.name, variant)
                   for case, variant, output, command in jobs}
        for future in as_completed(futures):
            name, variant = futures[future]
            try:
                report["runs"].append(future.result())
            except Exception as exc:
                report["runs"].append({"case": asdict(CASES[name]), "variant": variant, "status": "FAIL",
                                       "state": "exception", "errors": [type(exc).__name__ + ":" + str(exc)]})
            scaling.write_json(root / "report.json", report)
    report["errors"].extend(current_input_errors(inputs))
    report["errors"].extend(artifact_errors(report["runs"]))
    report["elapsed_seconds"] = time.monotonic() - started
    finalize_report(report)
    scaling.write_json(root / "report.json", report)
    print(f"{report['status']}: {root / 'report.json'}")
    return 0 if report["status"] == "PASS_SELECTED_PAIRS" else 2


if __name__ == "__main__":
    raise SystemExit(main())
