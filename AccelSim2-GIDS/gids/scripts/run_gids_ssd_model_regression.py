#!/usr/bin/env python3
"""Build/test the production per-device SSD model and retain source-bound evidence.

These component regressions verify simulator mechanisms, not product-specific
hardware calibration. The report records every named case and hashes the exact
production model, test, build definition, and runner used by the execution.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
import subprocess
import time


REPO_ROOT = Path(__file__).resolve().parents[3]
INTEGRATION_ROOT = REPO_ROOT / "AccelSim2-GIDS" / "gids"
SOURCE_FILES = (
    "AccelSim2-GIDS/gpu-simulator/gpgpu-sim/src/gpgpu-sim/gids_ssd_model.h",
    "AccelSim2-GIDS/gpu-simulator/gpgpu-sim/src/gpgpu-sim/gids_ssd_model.cc",
    "AccelSim2-GIDS/gids/bridge/gids_ssd_model_smoke.cc",
    "AccelSim2-GIDS/gids/bridge/CMakeLists.txt",
    "AccelSim2-GIDS/gids/scripts/run_gids_ssd_model_regression.py",
)
REQUIRED_CASES = (
    "device_parallelism_and_aggregate_fallback",
    "mixed_read_write_shared_iops_and_asymmetry",
    "mixed_read_write_shared_bandwidth_and_asymmetry",
    "explicit_mapping_and_independent_limits",
    "controller_queue_depth",
    "deterministic_tail_latency",
    "nonmonotonic_dispatch_guard",
    "latency_iops_independence",
    "finite_admission_has_no_rejection_side_effects",
    "controller_local_capacity_and_rate",
    "multidevice_scaling_and_drain",
    "sequential_tags_preserve_tail_entropy",
    "tail_boundaries_and_out_of_order_retirement",
    "device_interleaving_does_not_change_samples",
    "iops_and_byte_cap_orthogonality",
    "aggregate_inheritance_and_disabled_devices",
    "observed_time_prevents_retroactive_admission",
    "all_explicit_aggregate_validation",
    "named_profile_applicability_and_no_side_effects",
    "named_profile_config_validation",
    "invalid_configuration_is_rejected",
    "cycle_saturation_and_fractional_rate",
)


def source_hashes() -> dict[str, str]:
    return {
        name: hashlib.sha256((REPO_ROOT / name).read_bytes()).hexdigest()
        for name in SOURCE_FILES
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out-dir", type=Path,
        default=INTEGRATION_ROOT / "results" / "stage1_ssd_model_regression",
    )
    parser.add_argument("--build-dir", type=Path)
    parser.add_argument("--jobs", type=int, default=2)
    parser.add_argument("--timeout", type=int, default=300)
    parser.add_argument("--sanitizers", action="store_true")
    args = parser.parse_args()
    if args.jobs < 1 or args.timeout < 1:
        parser.error("--jobs and --timeout must be positive")

    out_dir = args.out_dir.resolve()
    build_dir = (args.build_dir or out_dir / "build").resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    initial_hashes = source_hashes()
    revision = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, text=True,
        stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, check=False,
    ).stdout.strip()
    report: dict = {
        "schema_version": 1,
        "status": "FAIL",
        "evidence_role": "component_mechanism_regression_not_hardware_calibration",
        "started_at_utc": datetime.now(timezone.utc).isoformat(),
        "git_revision": revision,
        "source_sha256": initial_hashes,
        "sanitizers": args.sanitizers,
        "required_cases": list(REQUIRED_CASES),
        "test_cases": [],
        "commands": [],
        "errors": [],
    }

    def run_step(name: str, command: list[str]) -> str:
        start = time.monotonic()
        log = out_dir / f"{name}.log"
        command_record = {
            "name": name, "argv": command, "log": str(log),
        }
        report["commands"].append(command_record)
        try:
            result = subprocess.run(
                command, cwd=REPO_ROOT, text=True, stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT, check=False, timeout=args.timeout,
            )
        except subprocess.TimeoutExpired as error:
            output = error.stdout or ""
            if isinstance(output, bytes):
                output = output.decode("utf-8", errors="replace")
            log.write_text(output, encoding="utf-8")
            command_record.update(returncode=None, timed_out=True)
            raise RuntimeError(f"{name} exceeded {args.timeout}s; see {log}") from error
        finally:
            command_record["elapsed_seconds"] = time.monotonic() - start
        command_record.update(returncode=result.returncode, timed_out=False)
        log.write_text(result.stdout, encoding="utf-8")
        if result.returncode != 0:
            raise RuntimeError(f"{name} failed ({result.returncode}); see {log}")
        return result.stdout

    try:
        compiler_flags = "-fsanitize=address,undefined -fno-omit-frame-pointer" if args.sanitizers else ""
        configure = [
            "cmake", "-S", str(INTEGRATION_ROOT / "bridge"), "-B", str(build_dir),
            "-DCMAKE_BUILD_TYPE=Debug" if args.sanitizers else "-DCMAKE_BUILD_TYPE=Release",
            f"-DCMAKE_CXX_FLAGS={compiler_flags}",
            f"-DCMAKE_EXE_LINKER_FLAGS={compiler_flags}",
        ]
        run_step("configure", configure)
        run_step("build", [
            "cmake", "--build", str(build_dir), "--target", "gids_ssd_model_smoke",
            "--parallel", str(args.jobs),
        ])
        output = run_step("cases", [str(build_dir / "gids_ssd_model_smoke")])
        cases = [
            {"name": name, "status": status}
            for status, name in re.findall(r"^(PASS|FAIL): ([a-z0-9_]+)$", output, re.MULTILINE)
        ]
        report["test_cases"] = cases
        if (
            sorted(case["name"] for case in cases) != sorted(REQUIRED_CASES)
            or any(case["status"] != "PASS" for case in cases)
            or "gids_ssd_model_smoke: PASS" not in output
        ):
            raise RuntimeError("test cases are missing, duplicated, unexpected, or failed")
        run_step("ctest", [
            "ctest", "--test-dir", str(build_dir), "--output-on-failure",
            "-R", "^gids_ssd_model_smoke$", "--no-tests=error",
        ])
        if source_hashes() != initial_hashes:
            raise RuntimeError("source changed during regression; rerun before accepting evidence")
        report["status"] = "PASS"
    except (OSError, RuntimeError) as error:
        report["errors"].append(str(error))
    finally:
        report["elapsed_seconds"] = time.monotonic() - started
        (out_dir / "report.json").write_text(
            json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8",
        )

    print(f"{report['status']}: SSD model regression ({len(report['test_cases'])} named cases)")
    print(f"report: {out_dir / 'report.json'}")
    for error in report["errors"]:
        print(f"ERROR: {error}")
    return 0 if report["status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
