#!/usr/bin/env python3
"""Run a sparse, native-PTX load/store regression below and above 4 GiB.

The eight value-level cases cover scalar/vector data and explicit 32-bit shared
addresses. This is a functional correctness regression, not calibration.
"""
from __future__ import annotations

import argparse
import csv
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
SOURCE = FRAMEWORK / "gpu_benchmark/benchmarks/prepare/src/ptx_address_width_proxy.cu"
CORE = FRAMEWORK / "gpu-simulator/gpgpu-sim/src/cuda-sim/instructions.cc"
RUNTIME = FRAMEWORK / "gpu-simulator/build/release/gpgpu-sim/libcudart.so"
CONFIG = FRAMEWORK / "gids/configs/accelsim/canonical/a100_hbm2e_full_40ch.gpgpusim.config"
MATRIX_RUNNER = FRAMEWORK / "gids/scripts/run_fixed_backend_matrix.py"
REQUIRED_CASES = (
    "low_scalar32", "low_scalar64", "low_vector4", "low_address32",
    "high_scalar32", "high_scalar64", "high_vector4", "high_untouched_control",
)


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def validate_output(stdout: str) -> tuple[list[dict], list[str]]:
    cases = [dict(name=name, status=status) for name, status in re.findall(
        r"^PTX_ADDRESS_WIDTH_CASE name=(\w+) status=(PASS|FAIL)$", stdout, re.M)]
    errors = []
    if [row["name"] for row in cases] != list(REQUIRED_CASES):
        errors.append("missing, duplicate, or reordered address-width cases")
    if any(row["status"] != "PASS" for row in cases):
        errors.append("value-level load/store mismatch")
    if stdout.count("PTX_ADDRESS_WIDTH_RESULT status=PASS cases=8 failures=0\n") != 1:
        errors.append("missing unique final PASS marker")
    layouts = re.findall(r"^PTX_ADDRESS_WIDTH_LAYOUT low_input=(0x[0-9a-f]+) "
                         r"low_output=(0x[0-9a-f]+) high_input=(0x[0-9a-f]+) "
                         r"high_output=(0x[0-9a-f]+) padding_bytes=(\d+)$", stdout, re.M)
    if len(layouts) != 1:
        errors.append("missing unique allocation layout")
    else:
        low_input, low_output, high_input, high_output = (
            int(item, 16) for item in layouts[0][:4])
        if not (low_input < low_output < 2**32 == high_input < high_output):
            errors.append("allocation layout did not cross the 4-GiB boundary")
    if "GPGPU-Sim: *** exit detected ***" not in stdout:
        errors.append("missing normal simulator exit marker")
    return cases, errors


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--cuda", type=Path, default=Path("/usr/local/cuda-12.3"))
    parser.add_argument("--timeout", type=int, default=180)
    args = parser.parse_args()
    if args.timeout < 1:
        parser.error("--timeout must be positive")
    out = args.out_dir.resolve()
    if out.exists():
        parser.error("--out-dir must not exist; preserve previous evidence")
    out.mkdir(parents=True)
    inputs = (SOURCE, CORE, RUNTIME, CONFIG, MATRIX_RUNNER, Path(__file__).resolve())
    initial = {str(path): sha256(path) for path in inputs}
    report = dict(schema_version=1, status="FAIL", evidence_role="native_ptx_address_correctness",
                  source_and_runtime_sha256=initial, cases=[], errors=[], commands=[])
    start = time.monotonic()
    environment = {key: value for key, value in os.environ.items() if not key.startswith("GIDS_")}
    binary = out / "ptx_address_width_proxy"
    compile_command = [str(args.cuda / "bin/nvcc"), "-O3", "-std=c++17", "-ccbin", "/usr/bin/g++-11",
                       "-gencode", "arch=compute_90,code=sm_90", "-gencode", "arch=compute_90,code=compute_90",
                       "--cudart", "shared", str(SOURCE), "-o", str(binary)]
    try:
        report["commands"].append(compile_command)
        result = subprocess.run(compile_command, cwd=ROOT, env=environment, text=True,
                                stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                timeout=args.timeout, check=False)
        (out / "build.log").write_text(result.stdout, encoding="utf-8")
        if result.returncode != 0:
            raise RuntimeError(f"benchmark build failed: {result.returncode}")
        report["benchmark_sha256"] = sha256(binary)
        manifest = out / "manifest.tsv"
        with manifest.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=["name", "suite", "command", "workdir"], delimiter="\t")
            writer.writeheader()
            writer.writerow(dict(name="ptx_address_width", suite="stage1-correctness",
                                 command=str(binary), workdir="."))
        command = [sys.executable, str(MATRIX_RUNNER), "--backend", "native", "--manifest", str(manifest),
                   "--benchmarks", "ptx_address_width", "--gpgpusim-config", str(CONFIG),
                   "--config-variant", "canonical", "--latencies", "1", "--queue-limits", "1024",
                   "--max-cycle", "100000", "--timeout", str(args.timeout), "--jobs", "1",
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
        report["cases"], errors = validate_output(logs[0].read_text(encoding="utf-8", errors="replace"))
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


if __name__ == "__main__":
    raise SystemExit(main())
