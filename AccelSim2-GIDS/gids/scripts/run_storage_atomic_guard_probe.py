#!/usr/bin/env python3
"""Run the storage atomic guard probe under the simulator in its three policy resolutions.

`GIDS_STORAGE_ATOMIC_POLICY` guards atomics the pre-L2 intercept would divert
into storage (docs/archive/development/bam_compat_plan.md). Its default follows
`GIDS_STORAGE_API_MODE`: `abort` under the typed API (`explicit`), `count_only`
under `legacy`, because legacy `range_all` diverted every global atomic before
the guard existed and that evidence must stay reproducible. An explicit env
value always wins. This runner executes `gids_storage_atomic_guard_probe` once
per resolution and checks the observable contract of each:

* `explicit_default_abort`: explicit mode, no env value. The control (load-only)
  kernel passes, the atomic launch terminates the simulator with the documented
  stderr message, no normal exit marker, nonzero exit code, no count_only warning.
* `explicit_count_only_env`: explicit mode, `GIDS_STORAGE_ATOMIC_POLICY=count_only`.
  Normal exit, `gids_storage_atomic_diverts` > 0, policy source `env`, exactly one
  count_only warning line on stderr.
* `legacy_default_count_only`: legacy mode, no env value, the buffer covered by a
  legacy window (TSV window file by default, or `GIDS_STORAGE_BASE/SIZE` range_all
  with `--legacy-window range_all`). Normal exit, diverts > 0, policy source
  `default`, exactly one warning line.

The runner builds nothing. The binary comes from
`make -C gpu_benchmark/benchmarks/prepare gids_storage_atomic_guard_probe`
(OFFICIAL_MEMORY_NVCCFLAGS, `-I../../../gids/include`, `-ldl`). The embedded
PTX is inspected so the regression cannot become vacuous: exactly one
`atom.global.add.u32` and no `red.*`. Each case is one
`run_fixed_backend_matrix.py` launch composed the way
`run_stage1_v2_native_validation.command_for` composes the `native_l2_v2`
profile. This is a guard-behaviour regression, not calibration; the atomic's
RMW outcome is recorded but not judged (count_only documents that it may be
dropped).
"""
from __future__ import annotations

import argparse
import csv
from dataclasses import asdict, dataclass
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time

import run_stage1_v2_native_validation as native
from run_stage1_ptx_atomic_probe import FRAMEWORK, ROOT, RUNTIME, sha256

PREPARE = FRAMEWORK / "gpu_benchmark/benchmarks/prepare"
MAKE_TARGET = "gids_storage_atomic_guard_probe"
BINARY = PREPARE / "bin" / MAKE_TARGET
SOURCE = PREPARE / "src" / (MAKE_TARGET + ".cu")
BACKEND_SOURCE = FRAMEWORK / "gpu-simulator/gpgpu-sim/src/gpgpu-sim/gids_backend.cc"
SHADER_SOURCE = FRAMEWORK / "gpu-simulator/gpgpu-sim/src/gpgpu-sim/shader.cc"
EVIDENCE_ROLE = "storage_atomic_guard_policy_resolution"
MARKER = "GIDS_STORAGE_ATOMIC_GUARD_PROBE"
EXIT_MARKER = "GPGPU-Sim: *** exit detected ***"
# Backend messages (gids_backend.cc). The warning is matched on its prefix so a
# wording change in the explanatory tail does not silently break the gate.
ABORT_RE = re.compile(
    r"^GIDS: atomic (?P<opcode>\S+) to storage-backed address 0x(?P<addr>[0-9a-f]+) "
    r"from SM (?P<sm>\d+) warp (?P<warp>\d+); storage atomics are not modeled by the "
    r"typed API \(see docs/bam_compat_plan\.md", re.M)
WARNING_PREFIX = ("GIDS: storage atomics are counted, not modeled "
                  "(GIDS_STORAGE_ATOMIC_POLICY=count_only); under "
                  "GIDS_CACHE_REPLAY_HIERARCHY=native_l2_icnt their RMW result is dropped")
POLICY_RE = re.compile(r"^gids_storage_atomic_policy\[(\d+)\] = (\w+)\s*$", re.M)
SOURCE_RE = re.compile(r"^gids_storage_atomic_policy_source\[(\d+)\] = (\w+)\s*$", re.M)
DIVERTS_RE = re.compile(r"^gids_storage_atomic_diverts\[(\d+)\] = (\d+)\s*$", re.M)
# Probe output.
CASE_RE = re.compile(r"^" + MARKER + r"_CASE name=(\w+) status=(PASS|FAIL)", re.M)
FINAL_RE = re.compile(r"^" + MARKER + r" (PASS|FAIL) cases=(\d+) failures=(\d+)\s*$", re.M)
REGISTRATION_RE = re.compile(r"^" + MARKER + r"_REGISTRATION mode=(\w+) ", re.M)
ATOMIC_LAUNCH_RE = re.compile(r"^" + MARKER + r"_ATOMIC_LAUNCH lanes=(\d+)", re.M)
OBSERVED_RE = re.compile(r"^" + MARKER + r"_ATOMIC_OBSERVED lanes=(\d+) incremented=(\d+) "
                         r"returned_old=(\d+) untouched_tail=(\d+) of (\d+)", re.M)
REQUIRED_PTX = r"atom\.global\.add\.u32"
FORBIDDEN_PTX = r"red\.global\."


@dataclass(frozen=True)
class GuardCase:
    name: str
    storage_api: str            # explicit | legacy (--gids-storage-api)
    policy_env: str | None      # GIDS_STORAGE_ATOMIC_POLICY, None for the default
    expect_abort: bool
    expected_policy: str        # value of gids_storage_atomic_policy[*]
    expected_source: str        # value of gids_storage_atomic_policy_source[*]
    expected_warnings: int      # count_only warning lines on stderr
    expected_probe_cases: int   # cases the probe records when it completes


CASES = (
    GuardCase("explicit_default_abort", "explicit", None, True, "abort", "default", 0, 0),
    GuardCase("explicit_count_only_env", "explicit", "count_only", False, "count_only", "env", 1, 2),
    GuardCase("legacy_default_count_only", "legacy", None, False, "count_only", "default", 1, 1),
)
CASES_BY_NAME = {case.name: case for case in CASES}


def validate_probe_ptx(ptx: str) -> list[str]:
    """The probe must lower to exactly one atom.global.add.u32 and no red.*."""
    errors = []
    atoms = re.findall(r"^\s*" + REQUIRED_PTX + r"\b", ptx, re.M)
    if len(atoms) != 1:
        errors.append(f"embedded PTX has {len(atoms)} atom.global.add.u32 instructions, expected 1")
    if re.search(r"^\s*" + FORBIDDEN_PTX, ptx, re.M):
        errors.append("embedded PTX contains a result-less red.* form the probe does not intend")
    return errors


def parse_guard_stats(stdout: str) -> dict:
    """Last exported value per memory partition of the three guard statistics."""
    def last(regex: re.Pattern, convert) -> dict[int, object]:
        values: dict[int, object] = {}
        for match in regex.finditer(stdout):
            values[int(match.group(1))] = convert(match.group(2))
        return values
    policy = last(POLICY_RE, str)
    source = last(SOURCE_RE, str)
    diverts = last(DIVERTS_RE, int)
    return {"policy": policy, "source": source, "diverts": diverts,
            "diverts_total": sum(diverts.values())}


def observe(stdout: str, stderr: str) -> dict:
    """Everything the gate looks at, extracted once from the raw logs."""
    cases = {name: status for name, status in CASE_RE.findall(stdout)}
    final = FINAL_RE.findall(stdout)
    registration = None
    for match in REGISTRATION_RE.finditer(stdout):
        registration = match.group(1)
    observed = OBSERVED_RE.search(stdout)
    return {
        "abort_messages": [match.groupdict() for match in ABORT_RE.finditer(stderr)],
        "warning_lines": stderr.count(WARNING_PREFIX),
        "exit_detected": EXIT_MARKER in stdout,
        "registration_mode": registration,
        "probe_cases": cases,
        "atomic_launched": bool(ATOMIC_LAUNCH_RE.search(stdout)),
        "atomic_observed": (dict(zip(("lanes", "incremented", "returned_old", "untouched_tail", "tail_words"),
                                     map(int, observed.groups()))) if observed else None),
        "final_marker": ({"status": final[-1][0], "cases": int(final[-1][1]), "failures": int(final[-1][2])}
                         if final else None),
        "final_marker_count": len(final),
        "stats": parse_guard_stats(stdout),
    }


def evaluate_case(case: GuardCase, stdout: str, stderr: str, exit_code: str | None,
                  max_cycle_hit: str | None = "0") -> tuple[dict, list[str]]:
    """Return (observations, errors) for one case; an empty error list is a pass."""
    seen = observe(stdout, stderr)
    errors: list[str] = []
    if seen["registration_mode"] != case.storage_api:
        errors.append(f"probe registration mode {seen['registration_mode']!r} != {case.storage_api!r}")
    if seen["probe_cases"].get("control_load_sum") != "PASS":
        errors.append("control load kernel did not pass through the storage path")
    if not seen["atomic_launched"]:
        errors.append("probe never reached the atomic launch")
    stats = seen["stats"]
    if not stats["policy"] or not stats["source"]:
        errors.append("guard statistics missing from stdout")
    if any(value != case.expected_policy for value in stats["policy"].values()):
        errors.append(f"gids_storage_atomic_policy != {case.expected_policy}")
    if any(value != case.expected_source for value in stats["source"].values()):
        errors.append(f"gids_storage_atomic_policy_source != {case.expected_source}")
    if seen["warning_lines"] != case.expected_warnings:
        errors.append(f"{seen['warning_lines']} count_only warning lines on stderr, expected {case.expected_warnings}")
    if case.expect_abort:
        if not seen["abort_messages"]:
            errors.append("missing storage atomic abort message on stderr")
        elif any(message["opcode"] != "atom" for message in seen["abort_messages"]):
            errors.append("abort message names an unexpected opcode")
        if seen["exit_detected"]:
            errors.append("simulator exited normally although policy abort was expected")
        if exit_code == "0":
            errors.append("exit code 0 although policy abort was expected")
        if seen["final_marker"] is not None:
            errors.append("probe printed its final marker although policy abort was expected")
    else:
        if seen["abort_messages"]:
            errors.append("abort message printed although policy count_only was expected")
        if not seen["exit_detected"]:
            errors.append("missing normal simulator exit marker")
        if exit_code != "0":
            errors.append(f"simulator exit code {exit_code!r}, expected 0")
        if max_cycle_hit != "0":
            errors.append("simulator hit its cycle budget")
        final = seen["final_marker"]
        if seen["final_marker_count"] != 1 or final is None:
            errors.append("missing unique probe final marker")
        elif final != {"status": "PASS", "cases": case.expected_probe_cases, "failures": 0}:
            errors.append(f"probe final marker {final} != PASS cases={case.expected_probe_cases} failures=0")
        if stats["diverts_total"] <= 0:
            errors.append("gids_storage_atomic_diverts is zero: no atomic was diverted into storage")
    return seen, errors


def runner_command(case: GuardCase, manifest: Path, row_name: str, out_dir: Path, timeout: int,
                   max_cycle: int, legacy_window: str = "tsv") -> list[str]:
    """One run_fixed_backend_matrix.py launch in the native_l2_v2 profile."""
    if legacy_window not in ("tsv", "range_all"):
        raise ValueError("legacy_window must be tsv or range_all")
    if max_cycle <= 0:
        raise ValueError("max_cycle must be positive")
    spec = native.Case(case.name, row_name, 0, 0, 0, 1 << 20)
    command = native.command_for(spec, out_dir, native.PROFILE_FLAGS["native_l2_v2"], timeout)

    def set_option(option: str, value: str) -> None:
        if option in command:
            command[command.index(option) + 1] = value
        else:
            command.extend([option, value])

    set_option("--manifest", str(manifest))
    set_option("--benchmarks", row_name)
    set_option("--max-cycle", str(max_cycle))
    set_option("--gids-completion-drain-max-extra-cycle", str(max_cycle))
    set_option("--gids-storage-api", case.storage_api)
    set_option("--gids-storage-base", "0")
    set_option("--gids-storage-size", "0")
    if case.storage_api == "explicit" or legacy_window == "range_all":
        # Explicit mode forbids TSV windows; range_all is base 0 / size 0 with
        # no window file (every address storage-backed, the pre-window default).
        set_option("--gids-storage-window-file", "")
    else:
        set_option("--gids-storage-window-file", "auto")
    if case.policy_env is not None:
        command.extend(["--extra-env", f"GIDS_STORAGE_ATOMIC_POLICY={case.policy_env}"])
    return command


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--cuda", type=Path, default=Path("/usr/local/cuda-12.3"))
    parser.add_argument("--timeout", type=int, default=900, help="Per-launch simulator wall timeout (seconds)")
    parser.add_argument("--max-cycle", type=int, default=2_000_000)
    parser.add_argument("--cases", default=",".join(case.name for case in CASES),
                        help="Comma-separated subset of: " + ", ".join(case.name for case in CASES))
    parser.add_argument("--legacy-window", choices=("tsv", "range_all"), default="tsv",
                        help="How the legacy case covers the buffer: the runner's TSV window file or range_all")
    return parser


def run_case(case: GuardCase, args: argparse.Namespace, out: Path, environment: dict[str, str]) -> dict:
    case_dir = out / case.name
    case_dir.mkdir()
    row_name = MAKE_TARGET + "_" + case.name
    manifest = case_dir / "manifest.tsv"
    with manifest.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=["name", "suite", "command", "workdir"], delimiter="\t")
        writer.writeheader()
        writer.writerow(dict(name=row_name, suite="stage1-guard", command=str(BINARY), workdir="."))
    command = runner_command(case, manifest, row_name, case_dir / "raw", args.timeout, args.max_cycle,
                             args.legacy_window)
    record = {"case": asdict(case), "command": command, "errors": [], "status": "FAIL"}
    with (case_dir / "runner.log").open("w", encoding="utf-8") as log:
        # The matrix runner applies the wall timeout to the simulator itself.
        result = subprocess.run(command, cwd=ROOT, env=environment, stdout=log, stderr=subprocess.STDOUT,
                                check=False)
    record["runner_returncode"] = result.returncode
    stdout_logs = list((case_dir / "raw").rglob("stdout.log"))
    stderr_logs = list((case_dir / "raw").rglob("stderr.log"))
    if len(stdout_logs) != 1 or len(stderr_logs) != 1:
        record["errors"].append("expected one raw simulator stdout/stderr pair")
        return record
    record["raw_stdout"], record["raw_stderr"] = str(stdout_logs[0]), str(stderr_logs[0])
    record["raw_stdout_sha256"] = sha256(stdout_logs[0])
    record["raw_stderr_sha256"] = sha256(stderr_logs[0])
    summary = case_dir / "raw/summary.csv"
    exit_code = max_cycle_hit = None
    if summary.exists():
        with summary.open(newline="", encoding="utf-8") as stream:
            rows = list(csv.DictReader(stream))
        if len(rows) == 1:
            exit_code, max_cycle_hit = rows[0].get("exit_code"), rows[0].get("max_cycle_hit")
            record["simulated_cycles"] = rows[0].get("tot_sim_cycles")
            record["summary_status"] = rows[0].get("status")
        else:
            record["errors"].append("expected one simulator summary row")
    else:
        record["errors"].append("summary.csv missing")
    record["simulator_exit_code"] = exit_code
    seen, errors = evaluate_case(case, stdout_logs[0].read_text(encoding="utf-8", errors="replace"),
                                 stderr_logs[0].read_text(encoding="utf-8", errors="replace"),
                                 exit_code, max_cycle_hit)
    record["observations"] = seen
    record["errors"].extend(errors)
    if not record["errors"]:
        record["status"] = "PASS"
    return record


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    if args.timeout < 1:
        parser.error("--timeout must be positive")
    selected = [name for name in args.cases.split(",") if name]
    unknown = sorted(set(selected) - set(CASES_BY_NAME))
    if not selected or unknown:
        parser.error("unknown cases: " + ", ".join(unknown) if unknown else "no cases selected")
    out = args.out_dir.resolve()
    if out.exists():
        raise SystemExit("--out-dir must not exist; preserve previous evidence")
    out.mkdir(parents=True)
    tracked = (SOURCE, BACKEND_SOURCE, SHADER_SOURCE, RUNTIME, native.CONFIG, native.RUNNER,
               Path(native.__file__).resolve(), Path(__file__).resolve())
    report = dict(schema_version=1, status="FAIL", evidence_role=EVIDENCE_ROLE, make_target=MAKE_TARGET,
                  binary=str(BINARY), legacy_window=args.legacy_window, cases=[], errors=[], commands=[])
    start = time.monotonic()
    environment = {key: value for key, value in os.environ.items() if not key.startswith("GIDS_")}
    try:
        missing = [str(path) for path in (BINARY, *tracked) if not path.exists()]
        if missing:
            report["status"] = "BLOCKED"
            raise RuntimeError("missing inputs (build the probe with `make -C gpu_benchmark/benchmarks/prepare "
                               f"{MAKE_TARGET}` and the runtime with the cudart target): " + ", ".join(missing))
        initial = {str(path): sha256(path) for path in tracked}
        report["source_and_runtime_sha256"] = initial
        report["benchmark_sha256"] = sha256(BINARY)
        ptx_command = [str(args.cuda / "bin/cuobjdump"), "-ptx", str(BINARY)]
        report["commands"].append(ptx_command)
        result = subprocess.run(ptx_command, cwd=ROOT, env=environment, text=True, stdout=subprocess.PIPE,
                                stderr=subprocess.STDOUT, timeout=args.timeout, check=False)
        (out / "embedded.ptx").write_text(result.stdout, encoding="utf-8")
        if result.returncode != 0:
            raise RuntimeError(f"cuobjdump -ptx failed: {result.returncode}")
        report["errors"].extend(validate_probe_ptx(result.stdout))
        for name in selected:
            record = run_case(CASES_BY_NAME[name], args, out, environment)
            report["commands"].append(record["command"])
            report["cases"].append(record)
            if record["errors"]:
                report["errors"].append(f"{name}: " + "; ".join(record["errors"]))
        if initial != {str(path): sha256(path) for path in tracked}:
            report["errors"].append("source, configuration, or runtime changed during regression")
        if not report["errors"]:
            report["status"] = "PASS"
    except (OSError, RuntimeError, subprocess.TimeoutExpired) as error:
        report["errors"].append(str(error))
    report["elapsed_seconds"] = time.monotonic() - start
    (out / "report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"status": report["status"], "report": str(out / "report.json"), "errors": report["errors"]}))
    return 0 if report["status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
