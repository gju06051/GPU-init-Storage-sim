#!/usr/bin/env python3
"""Run the native-PTX atomic probe (atom.* and result-less red.*) under the simulator.

The probe covers 64-bit min/max (u64/s64), f32/u32/s32 reductions and per-lane
distinct addresses in both the `atom` (result used) and `red` (result
discarded) forms nvcc emits. This is a functional correctness regression, not
calibration. Besides the value checks, the PTX embedded in the built binary is
inspected so the regression cannot silently become vacuous if nvcc changes how
it lowers discarded atomics.

The orchestration (`run_probe`) is shared with the other self-verifying
`prepare/` probe binaries that print `<MARKER>_CASE name=... status=PASS|FAIL`
lines and one final `<MARKER> PASS cases=N failures=0` line.
"""
from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass, field
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[3]
FRAMEWORK = ROOT / "AccelSim2-GIDS"
PREPARE_SRC = FRAMEWORK / "gpu_benchmark/benchmarks/prepare/src"
CORE = FRAMEWORK / "gpu-simulator/gpgpu-sim/src/cuda-sim/instructions.cc"
RUNTIME = FRAMEWORK / "gpu-simulator/build/release/gpgpu-sim/libcudart.so"
CONFIG = FRAMEWORK / "gids/configs/accelsim/canonical/a100_hbm2e_full_40ch.gpgpusim.config"
MATRIX_RUNNER = FRAMEWORK / "gids/scripts/run_fixed_backend_matrix.py"


@dataclass(frozen=True)
class ProbeSpec:
    name: str                      # binary / manifest row name
    source: Path                   # .cu under prepare/src
    marker: str                    # stdout marker prefix
    evidence_role: str
    required_cases: tuple[str, ...]
    # Regex fragments that must appear at the start of a PTX instruction in
    # the embedded PTX (empty: skip the PTX inspection).
    required_ptx: tuple[str, ...] = ()
    # Sources whose sha256 is recorded and checked for drift during the run.
    tracked_sources: tuple[Path, ...] = field(default_factory=tuple)


REQUIRED_CASES = (
    "atom_min_u64_value", "atom_min_u64_returned",
    "atom_max_u64_value", "atom_max_u64_returned",
    "red_min_u64_value", "red_max_u64_value",
    "atom_min_s64_value", "atom_min_s64_returned", "red_max_s64_value",
    "red_add_f32_value",
    "red_min_u32_value", "red_max_u32_value",
    "red_add_s32_value", "atom_add_s32_value", "atom_add_s32_returned",
    "red_add_u32_per_lane_address",
)
# Opcode/operation/type triples the probe kernel must be lowered to.
REQUIRED_PTX = (
    r"atom\.global\.min\.u64", r"atom\.global\.max\.u64",
    r"red\.global\.min\.u64", r"red\.global\.max\.u64",
    r"atom\.global\.min\.s64", r"red\.global\.max\.s64",
    r"red\.global\.add\.f32",
    r"red\.global\.min\.u32", r"red\.global\.max\.u32",
    r"red\.global\.add\.u32", r"atom\.global\.add\.u32",
)
ATOMIC_PROBE = ProbeSpec(
    name="gids_ptx_atomic_probe",
    source=PREPARE_SRC / "gids_ptx_atomic_probe.cu",
    marker="GIDS_PTX_ATOMIC_PROBE",
    evidence_role="native_ptx_atomic_correctness",
    required_cases=REQUIRED_CASES,
    required_ptx=REQUIRED_PTX,
    tracked_sources=(CORE,),
)


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def validate_ptx(ptx: str, required: tuple[str, ...] = REQUIRED_PTX) -> list[str]:
    """Return the required instruction forms that do not appear in `ptx`."""
    return [pattern for pattern in required
            if not re.search(r"^\s*" + pattern + r"\b", ptx, re.M)]


def validate_output(stdout: str, spec: ProbeSpec = ATOMIC_PROBE) -> tuple[list[dict], list[str]]:
    cases = [dict(name=name, status=status) for name, status in re.findall(
        r"^" + re.escape(spec.marker) + r"_CASE name=(\w+) status=(PASS|FAIL)", stdout, re.M)]
    errors = []
    if [row["name"] for row in cases] != list(spec.required_cases):
        errors.append("missing, duplicate, or reordered probe cases")
    if any(row["status"] != "PASS" for row in cases):
        errors.append("probe case failed")
    marker = f"{spec.marker} PASS cases={len(spec.required_cases)} failures=0\n"
    if stdout.count(marker) != 1:
        errors.append("missing unique final PASS marker")
    if "GPGPU-Sim: *** exit detected ***" not in stdout:
        errors.append("missing normal simulator exit marker")
    return cases, errors


def build_parser(description: str) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--cuda", type=Path, default=Path("/usr/local/cuda-12.3"))
    parser.add_argument("--timeout", type=int, default=600)
    parser.add_argument("--max-cycle", type=int, default=2000000)
    return parser


def run_probe(spec: ProbeSpec, args: argparse.Namespace) -> int:
    out = args.out_dir.resolve()
    if out.exists():
        raise SystemExit("--out-dir must not exist; preserve previous evidence")
    out.mkdir(parents=True)
    inputs = (spec.source, *spec.tracked_sources, RUNTIME, CONFIG, MATRIX_RUNNER, Path(__file__).resolve())
    initial = {str(path): sha256(path) for path in inputs}
    report = dict(schema_version=1, status="FAIL", evidence_role=spec.evidence_role,
                  source_and_runtime_sha256=initial, cases=[], errors=[], commands=[])
    start = time.monotonic()
    environment = {key: value for key, value in os.environ.items() if not key.startswith("GIDS_")}
    binary = out / spec.name
    compile_command = [str(args.cuda / "bin/nvcc"), "-O3", "-std=c++17", "-ccbin", "/usr/bin/g++-11",
                       "-gencode", "arch=compute_90,code=sm_90", "-gencode", "arch=compute_90,code=compute_90",
                       "--cudart", "shared", str(spec.source), "-o", str(binary)]
    try:
        report["commands"].append(compile_command)
        result = subprocess.run(compile_command, cwd=ROOT, env=environment, text=True,
                                stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                timeout=args.timeout, check=False)
        (out / "build.log").write_text(result.stdout, encoding="utf-8")
        if result.returncode != 0:
            raise RuntimeError(f"benchmark build failed: {result.returncode}")
        report["benchmark_sha256"] = sha256(binary)
        if spec.required_ptx:
            ptx_command = [str(args.cuda / "bin/cuobjdump"), "-ptx", str(binary)]
            report["commands"].append(ptx_command)
            result = subprocess.run(ptx_command, cwd=ROOT, env=environment, text=True,
                                    stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                    timeout=args.timeout, check=False)
            (out / "embedded.ptx").write_text(result.stdout, encoding="utf-8")
            if result.returncode != 0:
                raise RuntimeError(f"cuobjdump -ptx failed: {result.returncode}")
            missing = validate_ptx(result.stdout, spec.required_ptx)
            report["missing_ptx_forms"] = missing
            if missing:
                report["errors"].append("embedded PTX lacks required instruction forms: " + ", ".join(missing))
        manifest = out / "manifest.tsv"
        with manifest.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=["name", "suite", "command", "workdir"], delimiter="\t")
            writer.writeheader()
            writer.writerow(dict(name=spec.name, suite="stage1-correctness", command=str(binary), workdir="."))
        command = [sys.executable, str(MATRIX_RUNNER), "--backend", "native", "--manifest", str(manifest),
                   "--benchmarks", spec.name, "--gpgpusim-config", str(CONFIG),
                   "--config-variant", "canonical", "--latencies", "1", "--queue-limits", "1024",
                   "--max-cycle", str(args.max_cycle), "--timeout", str(args.timeout), "--jobs", "1",
                   "--summary-check", "off", "--core-granularity-profile", "off", "--out-dir", str(out / "raw")]
        report["commands"].append(command)
        with (out / "runner.log").open("w", encoding="utf-8") as log:
            # The matrix runner applies timeout to the simulator itself, which
            # is the potentially long-lived child; no wrapper-only timeout.
            result = subprocess.run(command, cwd=ROOT, env=environment, stdout=log,
                                    stderr=subprocess.STDOUT, check=False)
        report["runner_returncode"] = result.returncode
        logs = list((out / "raw").rglob("stdout.log"))
        if len(logs) != 1:
            raise RuntimeError("expected one raw simulator stdout")
        report["raw_stdout"] = str(logs[0])
        report["raw_stdout_sha256"] = sha256(logs[0])
        report["cases"], errors = validate_output(logs[0].read_text(encoding="utf-8", errors="replace"), spec)
        report["errors"].extend(errors)
        summary = out / "raw/summary.csv"
        with summary.open(newline="", encoding="utf-8") as stream:
            rows = list(csv.DictReader(stream))
        if len(rows) != 1:
            raise RuntimeError("expected one native simulator summary row")
        report["simulator_exit_code"] = rows[0].get("exit_code")
        report["simulated_cycles"] = rows[0].get("tot_sim_cycles")
        report["summary_sha256"] = sha256(summary)
        if rows[0].get("exit_code") != "0" or rows[0].get("max_cycle_hit") != "0":
            report["errors"].append("simulator did not exit successfully within its cycle budget")
        if result.returncode:
            report["errors"].append(f"matrix runner failed: {result.returncode}")
        if initial != {str(path): sha256(path) for path in inputs}:
            report["errors"].append("source, configuration, or runtime changed during regression")
        if not report["errors"]:
            report["status"] = "PASS"
    except (OSError, RuntimeError, subprocess.TimeoutExpired) as error:
        report["errors"].append(str(error))
    report["elapsed_seconds"] = time.monotonic() - start
    (out / "report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"status": report["status"], "report": str(out / "report.json"), "errors": report["errors"]}))
    return 0 if report["status"] == "PASS" else 1


def main() -> int:
    parser = build_parser(__doc__)
    args = parser.parse_args()
    if args.timeout < 1:
        parser.error("--timeout must be positive")
    return run_probe(ATOMIC_PROBE, args)


if __name__ == "__main__":
    raise SystemExit(main())
