#!/usr/bin/env python3
"""Compare an isolated old runtime with the new runtime's explicit legacy mode.

New origin counters must not change modeled timing when all timing features are
off. Both variants execute the same command/config/benchmark in this tree;
only the runtime library directory differs. No running main-tree job is used.

The frozen reference runtime cannot parse option lines the canonical config
gained after it was built. --reference-config-rev runs the reference on the
canonical config of an older revision instead; the two configs may then differ
only in REFERENCE_CONFIG_TOLERATED_OPTIONS, and the comparison still requires
every modeled result to be identical.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import os
import shlex
import subprocess
import time

import compare_summary_equivalence as exact
import generate_canonical_accelsim_configs as canonical
import run_stage1_ssd_scaling_matrix as scaling
import run_stage1_v2_native_validation as native


SCRIPT = Path(__file__).resolve()
EVIDENCE = "ISOLATED_LEGACY_MODE_TIMING_EQUIVALENCE_NOT_HARDWARE_CALIBRATION"
REPOSITORY = native.GIDS.parents[1]
# Options the canonical configs gained after the frozen 2026-09-13 reference
# runtime: the SHFL fields of the integer opcode tables (2026-10-02), PTX
# memory-order costs and non-blocking reductions (2026-10-03).
REFERENCE_CONFIG_TOLERATED_OPTIONS = frozenset(
    line.split()[0] for line in (*canonical.OPCODE_OVERRIDES, *canonical.MEMORY_ORDER_OVERRIDES,
                                 *canonical.ATOMIC_OVERRIDES))


def config_options(text: str) -> dict[str, str]:
    """Option -> value of a GPGPU-Sim config; comments are dropped and the last setting wins."""
    options: dict[str, str] = {}
    for line in text.splitlines():
        fields = line.split("#", 1)[0].split(None, 1)
        if fields:
            options[fields[0]] = fields[1].strip() if len(fields) > 1 else ""
    return options


def config_differences(reference: str, candidate: str) -> list[str]:
    """Options set differently (or only) in one of two configs."""
    old, new = config_options(reference), config_options(candidate)
    return sorted(name for name in old.keys() | new.keys() if old.get(name) != new.get(name))


def config_at_revision(revision: str, config: Path = native.CONFIG) -> str:
    relative = config.resolve().relative_to(REPOSITORY).as_posix()
    return subprocess.run(["git", "-C", str(REPOSITORY), "show", f"{revision}:{relative}"],
                          check=True, capture_output=True, text=True).stdout


def with_config(command: list[str], config: Path) -> list[str]:
    """The same launcher command with only its --gpgpusim-config value replaced."""
    changed = list(command)
    changed[changed.index("--gpgpusim-config") + 1] = str(config)
    return changed


def clean_errors(case: native.Case, row: dict[str, str]) -> list[str]:
    errors: list[str] = []
    if row.get("status") != "OK":
        errors.append("incomplete_status")
    try:
        for field in ("exit_code", "timed_out", "max_cycle_hit", "summary_recovered_from_logs",
                      "gids_completion_drain_limit_hit", *native.ZERO_FIELDS):
            if native.integer(row.get(field), field):
                errors.append("incomplete_execution:" + field)
        for field in ("final_sim_stats_present", "backend_runtime_stats_present", "gids_runtime_stats_present"):
            if native.integer(row.get(field), field) != 1:
                errors.append("missing_runtime_stats:" + field)
        for field in native.PARENT_FIELDS:
            if native.integer(row.get(field), field) != case.requests:
                errors.append("inexact_parent_count:" + field)
        expected = {"gids_total_accesses": case.requests, "gids_total_hits": case.software_hits,
                    "gids_total_misses": case.storage_reads,
                    "gids_total_storage_read_requests": case.storage_reads,
                    "gids_total_storage_read_completions": case.storage_reads,
                    "gids_total_hbm_fill_bytes": case.storage_reads * 4096}
        for field, value in expected.items():
            if native.integer(row.get(field), field) != value:
                errors.append("inexact_fixture_shape:" + field)
        if not native.integer(row.get("tot_sim_cycles"), "tot_sim_cycles"):
            errors.append("zero_cycles")
        for start, end in (("gids_total_cache_slot_ref_acquires", "gids_total_cache_slot_ref_releases"),
                           ("gids_total_cache_slot_replay_requests", "gids_total_cache_slot_replay_completions"),
                           ("gids_total_dram_cache_requests", "gids_total_dram_cache_native_completions"),
                           ("gids_total_control_memory_requests", "gids_total_control_native_completions")):
            if native.integer(row.get(start), start) != native.integer(row.get(end), end):
                errors.append("incomplete_native_dependency:" + start)
    except ValueError as exc:
        errors.append(str(exc))
    return errors


def compare(case: native.Case, baseline: dict[str, str], candidate: dict[str, str],
            candidate_stdout: str, baseline_command: list[str], candidate_command: list[str],
            extra_knobs: dict[str, str] | None = None) -> dict:
    errors = ["baseline:" + error for error in clean_errors(case, baseline)]
    errors.extend("candidate:" + error for error in clean_errors(case, candidate))
    errors.extend(native.feature_profile_errors(candidate, candidate_stdout, "sidecar_baseline",
                                               case.requests, "full_cold_storage", case.storage_reads))
    # An --extra-env knob registered in KNOB_ECHOES must be echoed (and drained)
    # by the candidate runtime; the frozen reference is not checked.
    extra = {name: value for name, value in (extra_knobs or {}).items() if name in native.KNOB_ECHOES}
    if extra:
        try:
            partitions = set(native.feature_partition_stats(candidate_stdout))
            errors.extend("candidate:" + error for error in native.knob_echo_errors(candidate_stdout, extra, partitions))
        except ValueError as exc:
            errors.append("candidate:knob_evidence_unreadable:" + str(exc))
    tables = []
    for name, original, command in (("old_runtime", baseline, baseline_command),
                                    ("new_runtime_legacy", candidate, candidate_command)):
        row = dict(original)
        row["runner_command"] = shlex.join(command)
        tables.append(exact.CsvTable(Path(name), tuple(row), (row,)))
    try:
        result = exact.compare_tables(
            *tables, use_default_ignores=False,
            extra_ignored_columns=set(exact.DEFAULT_IGNORED_COLUMNS) - {"summary_recovered_from_logs"},
            extra_ignored_prefixes=(*exact.DEFAULT_IGNORED_PREFIXES, "gids_progress_"),
            required_columns={"status", "sim_cycles", "tot_sim_cycles", "runner_command", *native.PARENT_FIELDS,
                              *native.ZERO_FIELDS})
        errors.extend(result.issues)
        compared = list(result.compared_columns)
        ignored = list(result.ignored_columns)
    except (exact.InputError, ValueError) as exc:
        errors.append("comparison_error:" + str(exc))
        compared, ignored = [], []
    return {"case": case.name, "status": "PASS" if not errors else "FAIL", "errors": errors,
            "evidence_class": EVIDENCE, "compared_columns": compared, "ignored_columns": ignored,
            "old_cycles": baseline.get("tot_sim_cycles"), "new_cycles": candidate.get("tot_sim_cycles")}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference-runtime-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--cases", default="same_page_native_hit,cold_post_fill")
    parser.add_argument("--jobs", type=int, choices=(1, 2), default=2)
    parser.add_argument("--extra-env", action="append", default=[], metavar="GIDS_NAME=VALUE",
                        help="Additional GIDS_* setting exported to both the reference and the candidate run "
                             "(repeatable; may not override a sidecar_baseline knob). The frozen reference "
                             "runtime ignores a knob it does not know, so a new knob's default-equivalent "
                             "value can be gated against it.")
    parser.add_argument("--reference-config-rev", metavar="GIT_REVISION",
                        help="Run the reference on the canonical config as of this revision (746be72~1 is the "
                             "config of the September gates) when the current one sets options the frozen "
                             "runtime rejects. The configs may differ only in the October SHFL, memory-order "
                             "and RED options; every modeled result must still be identical.")
    args = parser.parse_args()
    selected = set(args.cases.split(","))
    if not selected or selected - {case.name for case in native.CASES}:
        parser.error("unknown or empty fixture selection")
    try:
        extra_env = native.parse_extra_env(args.extra_env)
    except ValueError as exc:
        parser.error(str(exc))
    if set(extra_env) & set(native.PROFILE_FLAGS["sidecar_baseline"]):
        parser.error("--extra-env may not override a sidecar_baseline knob")
    feature_env = dict(native.PROFILE_FLAGS["sidecar_baseline"], **extra_env)
    reference = args.reference_runtime_dir.resolve()
    current = native.RUNTIME.parent.resolve()
    if reference == current or not (reference / "libcudart.so").is_file():
        parser.error("reference must be an existing different isolated runtime directory")
    if not reference.is_relative_to(native.GIDS / "results"):
        parser.error("copy the reference runtime under this isolated tree's results directory")
    output = args.out_dir.resolve()
    if output.exists():
        parser.error("output already exists; preserve evidence and choose a new directory")
    reference_config_text, differences = None, []
    if args.reference_config_rev:
        try:
            reference_config_text = config_at_revision(args.reference_config_rev)
        except (OSError, ValueError, subprocess.CalledProcessError) as exc:
            parser.error(f"cannot read the canonical config at {args.reference_config_rev}: {exc}")
        differences = config_differences(reference_config_text, native.CONFIG.read_text(encoding="utf-8"))
        unexpected = [name for name in differences if name not in REFERENCE_CONFIG_TOLERATED_OPTIONS]
        if unexpected:
            parser.error(f"the config at {args.reference_config_rev} also differs in {', '.join(unexpected)}")
    cases = [case for case in native.CASES if case.name in selected]
    inputs = {"candidate": native.capture_inputs(), "reference": scaling.file_record(reference / "libcudart.so"),
              "comparison_script": scaling.file_record(SCRIPT), "comparator": scaling.file_record(Path(exact.__file__))}
    output.mkdir(parents=True, exist_ok=False)
    reference_config = None
    if reference_config_text is not None:
        reference_config = output / "reference.gpgpusim.config"
        reference_config.write_text(reference_config_text, encoding="utf-8")
        inputs["reference_config"] = {"revision": args.reference_config_rev,
                                      **scaling.file_record(reference_config),
                                      "differs_from_candidate_in": differences}
    scaling.write_json(output / "inputs.json", inputs)
    report = {"schema_version": 1, "status": "RUNNING", "evidence_class": EVIDENCE,
              "hardware_calibration": False, "full_size_acceptance": False, "extra_environment": extra_env,
              "reference_config_revision": args.reference_config_rev,
              "reference_config_differences": differences, "runs": [], "pairs": [], "errors": []}
    scaling.write_json(output / "report.json", report)
    environment = {name: value for name, value in os.environ.items() if not name.startswith("GIDS_")}
    commands = {}
    for case in cases:
        for variant in ("reference", "candidate"):
            command = native.command_for(case, output / case.name / variant / "raw", feature_env)
            if variant == "reference" and reference_config is not None:
                command = with_config(command, reference_config)
            commands[case.name + ":" + variant] = command
    scaling.write_json(output / "commands.json", commands)

    def run(case: native.Case, variant: str) -> dict:
        destination = output / case.name / variant
        destination.mkdir(parents=True)
        child_environment = dict(environment, GIDS_GPGPU_BUILD=str(reference if variant == "reference" else current))
        start = time.monotonic()
        with (destination / "runner.log").open("w", encoding="utf-8") as log:
            process = subprocess.run(commands[case.name + ":" + variant], cwd=native.GIDS,
                                     env=child_environment, stdout=log, stderr=subprocess.STDOUT, check=False)
        result = {"case": case.name, "variant": variant, "exit_code": process.returncode,
                  "wall_seconds": time.monotonic() - start, "summary": str(destination / "raw/summary.csv")}
        scaling.write_json(destination / "run.json", result)
        return result

    with ThreadPoolExecutor(max_workers=args.jobs) as executor:
        futures = [executor.submit(run, case, variant) for case in cases for variant in ("reference", "candidate")]
        for future in futures:
            try:
                report["runs"].append(future.result())
            except Exception as exc:
                report["errors"].append("execution_error:" + str(exc))
            scaling.write_json(output / "report.json", report)
    for case in cases:
        try:
            rows = [native.read_row(output / case.name / variant / "raw/summary.csv")
                    for variant in ("reference", "candidate")]
            text = Path(rows[1]["stdout"]).read_text(encoding="utf-8", errors="replace")
            # The reference config path is the one argument allowed to differ; its content
            # difference is checked above and recorded in inputs.json.
            reference_command = commands[case.name + ":reference"]
            if reference_config is not None:
                reference_command = with_config(reference_command, native.CONFIG)
            pair = compare(case, *rows, text, reference_command, commands[case.name + ":candidate"], extra_env)
        except (OSError, ValueError, KeyError) as exc:
            pair = {"case": case.name, "status": "FAIL", "errors": ["invalid_result:" + str(exc)]}
        report["pairs"].append(pair)
        print(f"{pair['status']}: {case.name}", flush=True)
    if native.capture_inputs() != inputs["candidate"] or scaling.file_record(reference / "libcudart.so") != inputs["reference"]:
        report["errors"].append("runtime_or_sources_changed")
    report["status"] = "PASS" if (not report["errors"] and len(report["pairs"]) == len(cases)
                                     and all(pair["status"] == "PASS" for pair in report["pairs"])
                                     and len(report["runs"]) == 2 * len(cases)
                                     and all(run["exit_code"] == 0 for run in report["runs"])) else "FAIL"
    scaling.write_json(output / "report.json", report)
    print(f"{report['status']}: {output / 'report.json'}", flush=True)
    return 0 if report["status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
