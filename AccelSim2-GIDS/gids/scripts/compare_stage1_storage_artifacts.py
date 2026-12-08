#!/usr/bin/env python3
"""Compare full production SSD-service runs with exactly three real BaM logs.

This is a descriptive component-envelope residual, not integrated GPU/hardware
accuracy, a new physical measurement, or independent held-out validation. No
rate, latency, old MSE population, or frozen campaign input is fitted/rewritten.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import shlex
import shutil
import subprocess
import sys
import time
from decimal import Decimal, ROUND_CEILING
from pathlib import Path
from typing import Any

import storage_device_profiles as profiles

ROOT = profiles.REPO_ROOT
GIDS = Path(__file__).resolve().parents[1]
CORE = ROOT / "AccelSim2-GIDS/gpu-simulator/gpgpu-sim/src/gpgpu-sim"
DRIVER = GIDS / "bridge/gids_storage_artifact_service.cc"
SCENARIOS = (
    ("bam_one_optane", "intel_optane_p5800x", 512, 1),
    ("bam_one_samsung", "samsung_980pro", 4096, 1),
    ("bam_two_samsung", "samsung_980pro", 4096, 2),
)
EXPECTED_IDS = frozenset(row[0] for row in SCENARIOS)
EXPECTED_REQUESTS = 262144
QUALIFICATIONS = [
    "Measured elapsed references are the three retained BaM AoE raw logs, not elapsed times derived from configured throughput.",
    "The model executes production SSD service only. GPU instructions, PCIe, cache API, SQ/CQ/CID work, and producer occupancy are absent.",
    "Hardware elapsed is a CUDA-event interval around the BaM kernel; model elapsed starts at controller admission cycle zero and ends at final SSD retirement. Timing boundaries differ.",
    "AoE logs do not identify the GPU model/clock or prove that the mini-prototype is the paper's A100 platform. Simulator clock is a numerical model setting, not a measured clock match.",
    "BaM --num_queues=128 means per controller: two Samsung SSDs use 256 total QPs. Service queue labels match 128 per SSD, but this component has no SQ/CQ/CID timing or capacity model.",
    "The separate fixed-total-QP128 integrated scaling campaign is deliberately not equated to the two-Samsung hardware QP256 condition.",
    "The integrated proxy is not the original BaM kernel: raw launches use 64-thread blocks, warp-level controller/QP assignment and random pages with replacement, unlike the proxy's 256-thread default, request mapping and unique pages.",
    "Controller admission QD1024 is a model experiment setting; hardware --queue_depth=1024 is per NVMe queue, not a measured aggregate controller limit.",
    "The profile's 11/324 us input is measured loaded mean latency. Queueing in the model can double-count parts of observed latency.",
    "Single-device envelopes come from the same paper family as the retained observations. These are calibration-family residuals, not unseen holdout prediction accuracy.",
    "Each hardware point has one retained observation, without repeat variance, latency CDF, capacity/firmware, thermal state, or full PCIe-topology provenance.",
    "No new physical device benchmark was run. PASS means exact source population, profile execution, work conservation, and clean service drain, not an accuracy threshold.",
]


def file_record(path: Path) -> dict[str, Any]:
    raw = path.read_bytes()
    return {"path": str(path.resolve()), "sha256": hashlib.sha256(raw).hexdigest(), "bytes": len(raw)}


def positive(value: Any, label: str) -> float:
    if isinstance(value, bool):
        raise ValueError(label + " must be positive and finite")
    try:
        result = float(value)
    except (ValueError, TypeError) as error:
        raise ValueError(label + " must be numeric") from error
    if not math.isfinite(result) or result <= 0:
        raise ValueError(label + " must be positive and finite")
    return result


def parse_log_text(text: str) -> dict[str, Any]:
    commands = [line.strip() for line in text.splitlines()
                if line.strip().startswith("sudo ./bin/nvm-block-bench ")]
    if len(commands) != 1:
        raise ValueError("expected exactly one raw benchmark command")
    arguments = shlex.split(commands[0])[2:]
    options: dict[str, str] = {}
    index = 0
    while index < len(arguments):
        item = arguments[index]
        if item == "-S" and index + 1 < len(arguments):
            key, value = "ssd", arguments[index + 1]
            index += 2
        elif item.startswith("--") and "=" in item:
            key, value = item[2:].split("=", 1)
            index += 1
        else:
            raise ValueError("unrecognized raw benchmark argument: " + item)
        if key in options or not value:
            raise ValueError("duplicate/empty raw benchmark option: " + key)
        options[key] = value
    required = {"threads", "blk_size", "reqs", "pages", "queue_depth", "page_size",
                "num_blks", "gpu", "n_ctrls", "num_queues", "random"}
    if not required <= options.keys() or options.keys() - required - {"ssd"}:
        raise ValueError("missing or unexpected raw benchmark options")
    numeric: dict[str, int] = {}
    for key in required - {"random"}:
        if not re.fullmatch(r"[0-9]+", options[key]):
            raise ValueError("invalid raw integer: " + key)
        numeric[key] = int(options[key])
        if numeric[key] <= 0 and key != "gpu":
            raise ValueError("nonpositive raw integer: " + key)
    if options["random"] != "true" or options.get("ssd", "0") not in {"0", "1"}:
        raise ValueError("unsupported random/product selector")
    measurements = re.findall(
        r"^Elapsed Time: ([0-9.eE+-]+)\s+Number of Ops: (\d+)\s+Data Size \(bytes\): (\d+)\s*$",
        text, re.MULTILINE)
    rates = re.findall(r"^Ops/sec: ([0-9.eE+-]+)\s+Effective Bandwidth\(GB/S\): ([0-9.eE+-]+)\s*$",
                       text, re.MULTILINE)
    if len(measurements) != 1 or len(rates) != 1:
        raise ValueError("expected exactly one raw elapsed/throughput record")
    elapsed = positive(measurements[0][0], "raw elapsed")
    operations, total_bytes = map(int, measurements[0][1:])
    rate, gibps = (positive(value, "raw rate") for value in rates[0])
    if operations != numeric["threads"] * numeric["reqs"]:
        raise ValueError("raw operations disagree with producer shape")
    if total_bytes != operations * numeric["page_size"]:
        raise ValueError("raw byte count disagrees with request size")
    expected_rate = operations * 1e6 / elapsed
    if abs(rate / expected_rate - 1) > 1e-5:
        raise ValueError("raw rounded IOPS disagree with requests/elapsed")
    # The source's GB/S label is actually GiB/s (main.cu divides by 1024^3).
    expected_gibps = total_bytes * 1e6 / elapsed / 2**30
    if abs(gibps / expected_gibps - 1) > 1e-5:
        raise ValueError("raw bandwidth disagrees with source's GiB/s convention")
    queue_records = re.findall(r"^SQs: (\d+)\s+CQs: (\d+)\s+n_qps: (\d+)\s*$", text, re.MULTILINE)
    if len(queue_records) != numeric["n_ctrls"] or any(
            int(qps) != numeric["num_queues"] for _, _, qps in queue_records):
        raise ValueError("raw per-controller queue records disagree with command")
    if numeric["threads"] % numeric["blk_size"]:
        raise ValueError("non-exact producer launch shape")
    return {"command": commands[0], "options": options,
            "requests": operations, "request_bytes": numeric["page_size"], "bytes": total_bytes,
            "ssd_count": numeric["n_ctrls"], "threads": numeric["threads"],
            "threads_per_block": numeric["blk_size"], "requests_per_thread": numeric["reqs"],
            "blocks": numeric["threads"] // numeric["blk_size"],
            "queues_per_controller": numeric["num_queues"],
            "total_queue_pairs": numeric["num_queues"] * numeric["n_ctrls"],
            "queue_depth_per_qp": numeric["queue_depth"],
            "lba_page_domain": numeric["num_blks"], "pattern": "random_with_replacement",
            "operation": "read", "operation_basis": "BaM block/settings.h access_type default 0 (READ)",
            "gpu_ordinal": numeric["gpu"], "gpu_model": None, "gpu_clock_mhz": None,
            "pcie_topology": None, "ssd_capacity_gb": None, "ssd_firmware": None,
            "repeat_count": 1, "reference_elapsed_us": elapsed,
            "reported_ops_per_second": rate, "reference_ops_per_second": expected_rate,
            "reported_bandwidth_value": gibps, "reported_bandwidth_actual_unit": "GiB/s",
            "timing_boundary": "CUDA events before and after the BaM random_access_kernel"}


def load_references() -> list[dict[str, Any]]:
    loaded = {identity: profiles.load_profile(path) for identity, path in profiles.PROFILE_PATHS.items()}
    rows = []
    for scenario, identity, size, count in SCENARIOS:
        profile = loaded[identity]
        source = profile["sources"][scenario]
        path = ROOT / source["local_path"]
        raw = parse_log_text(path.read_text(encoding="utf-8"))
        if raw["requests"] != EXPECTED_REQUESTS or raw["request_bytes"] != size or raw["ssd_count"] != count:
            raise ValueError("raw benchmark scenario shape changed:" + scenario)
        if (raw["threads_per_block"], raw["requests_per_thread"], raw["queues_per_controller"],
                raw["queue_depth_per_qp"], raw["lba_page_domain"]) != (64, 1, 128, 1024, 2097152):
            raise ValueError("raw benchmark launch/queue shape changed:" + scenario)
        observed = [point for point in profile["observations"] if point["source"] == scenario]
        if len(observed) != 1 or positive(observed[0]["elapsed_us"], "profile observation") != raw["reference_elapsed_us"]:
            raise ValueError("profile metadata does not preserve raw elapsed:" + scenario)
        rows.append({"scenario": scenario, "profile_id": identity, "profile": profile,
                     "raw_reference": raw, "source": {**file_record(path), "url": source["url"]}})
    return rows


def residual_metrics(rows: list[dict[str, Any]]) -> dict[str, Any]:
    ids = [row.get("scenario") for row in rows]
    if len(ids) != len(EXPECTED_IDS) or set(ids) != EXPECTED_IDS:
        raise ValueError("MSE requires the exact three-observation population, without duplicates or filtering")
    squared, relative = [], []
    for row in rows:
        if row.get("status") != "PASS":
            raise ValueError("MSE cannot include an incomplete/failed service run")
        reference = positive(row.get("reference_elapsed_us"), "reference elapsed")
        simulated = positive(row.get("service_elapsed_us"), "service elapsed")
        squared.append((simulated - reference) ** 2)
        relative.append(((simulated - reference) / reference) ** 2)
    mse, rel = math.fsum(squared) / len(rows), math.fsum(relative) / len(rows)
    return {"n": len(rows), "mse_us_squared": mse, "rmse_us": math.sqrt(mse),
            "relative_mse": rel, "relative_rmse_percent": 100 * math.sqrt(rel),
            "weighting": "one equal weight per each of the exact three raw observations",
            "meaning": "descriptive production SSD-service envelope residual against BaM kernel elapsed",
            "hardware_accuracy_established": False, "independent_holdout": False}


def validate_service(result: dict[str, Any], reference: dict[str, Any], interval: int) -> None:
    target, count, size = reference["requests"], reference["ssd_count"], reference["request_bytes"]
    if (result.get("status") != "PASS" or result.get("evidence_class") != "production_ssd_service_only"
            or result.get("accepted") != target or result.get("completed") != target
            or result.get("inflight") != 0 or result.get("interval_cycles") != interval
            or result.get("queue_labels_total") != reference["total_queue_pairs"]
            or result.get("queue_labels_per_ssd") != reference["queues_per_controller"]
            or not isinstance(result.get("devices"), list) or len(result["devices"]) != count):
        raise ValueError("service result lacks exact full-work profile execution and drain")
    positive(result.get("cycle"), "service cycle")
    positive(result.get("controller_full_rejections"), "finite-admission rejections")
    ids = [entry.get("id") for entry in result["devices"]]
    if sorted(ids) != list(range(count)):
        raise ValueError("service device IDs missing or duplicated")
    for entry in result["devices"]:
        if (any(entry.get(key) != target // count for key in ("accepted", "completed", "reads"))
                or entry.get("bytes_read") != target // count * size
                or any(entry.get(key) != 0 for key in ("writes", "bytes_written", "inflight"))
                or entry.get("inflight_max") != 1024 or entry.get("last_ready") != result["cycle"]):
            raise ValueError("per-device full-work conservation failed")


def compile_driver(directory: Path) -> tuple[Path, dict[str, Any]]:
    compiler = shutil.which("g++")
    if compiler is None:
        raise ValueError("g++ is required for the actual production SSD model")
    binary = directory / "gids_storage_artifact_service"
    command = [compiler, "-std=c++17", "-O2", "-Wall", "-Wextra", "-Werror", "-I", str(CORE),
               str(DRIVER), str(CORE / "gids_ssd_model.cc"), "-o", str(binary)]
    process = subprocess.run(command, capture_output=True, text=True, timeout=60)
    (directory / "build.stdout.log").write_text(process.stdout, encoding="utf-8")
    (directory / "build.stderr.log").write_text(process.stderr, encoding="utf-8")
    if process.returncode:
        raise ValueError("production SSD driver build failed:" + process.stderr)
    version = subprocess.run([compiler, "--version"], capture_output=True, text=True, check=True, timeout=10)
    return binary, {"command": command, "compiler": file_record(Path(compiler)),
                    "compiler_version": version.stdout, "binary": file_record(binary)}


def run_reference(binary: Path, row: dict[str, Any], clock: Decimal, directory: Path) -> dict[str, Any]:
    raw = row["raw_reference"]
    resolved = profiles.resolve_profile(row["profile"], request_bytes=raw["request_bytes"],
        core_clock_mhz=clock, ssd_count=raw["ssd_count"], controller_queue_depth=1024)
    environment = resolved["environment"]
    hz = int(clock * 1000000)
    rate = Decimal(environment["GIDS_STORAGE_READ_MIOPS_PER_SSD"]) * 1000000
    interval = int((Decimal(hz) / rate).to_integral_value(rounding=ROUND_CEILING))
    command = [str(binary), row["profile_id"], environment["GIDS_STORAGE_PROFILE_MEDIA"],
               environment["GIDS_STORAGE_PROFILE_LATENCY_SEMANTICS"], str(hz), str(raw["ssd_count"]),
               "1024", str(raw["request_bytes"]), str(rate), str(resolved["latency_cycles"]),
               str(EXPECTED_REQUESTS), str(raw["queues_per_controller"]), str(interval)]
    started = time.monotonic()
    process = subprocess.run(command, capture_output=True, text=True, timeout=60)
    wall = time.monotonic() - started
    output = directory / (row["scenario"] + ".stdout.json")
    output.write_text(process.stdout, encoding="utf-8")
    stderr = directory / (row["scenario"] + ".stderr.log")
    stderr.write_text(process.stderr, encoding="utf-8")
    if process.returncode:
        raise ValueError(row["scenario"] + ": production service execution failed:" + process.stderr)
    service = json.loads(process.stdout)
    validate_service(service, raw, interval)
    elapsed = service["cycle"] / float(clock)
    return {"scenario": row["scenario"], "profile_id": row["profile_id"], "status": "PASS",
            "source": row["source"], "raw_reference": raw, "resolved_profile": resolved,
            "command": command, "wall_seconds": wall, "service": service,
            "artifacts": [file_record(output), file_record(stderr)],
            "reference_elapsed_us": raw["reference_elapsed_us"], "service_elapsed_us": elapsed,
            "signed_elapsed_error_percent": 100 * (elapsed / raw["reference_elapsed_us"] - 1),
            "service_ops_per_second": EXPECTED_REQUESTS * 1e6 / elapsed,
            "service_timing_boundary": "first controller admission at cycle zero to final SSD retirement",
            "modeled_clock_mhz": str(clock), "hardware_clock_match_established": False,
            "integrated_hardware_accuracy_established": False,
            "reference_class": "measured_raw_elapsed_calibration_family_not_holdout"}


def capture_inputs(references: list[dict[str, Any]]) -> list[dict[str, Any]]:
    source_paths = [Path(__file__), Path(profiles.__file__), DRIVER,
                    CORE / "gids_ssd_model.cc", CORE / "gids_ssd_model.h",
                    ROOT / "third_party/bam/asplosaoe/README.md",
                    ROOT / "third_party/bam/benchmarks/block/main.cu",
                    ROOT / "third_party/bam/benchmarks/block/settings.h", ROOT / "third_party/bam/include/event.h"]
    source_paths.extend(profiles.PROFILE_PATHS.values())
    source_paths.extend(Path(row["source"]["path"]) for row in references)
    return [file_record(path) for path in sorted(set(source_paths))]


def execute(directory: Path, clock: Decimal) -> dict[str, Any]:
    # Resolve/validate all three real references before any execution; do not
    # produce a subset MSE when a source is absent or invalid.
    references = load_references()
    profiles.ns_to_cycles(11000, clock)
    before = capture_inputs(references)
    directory.mkdir(parents=True, exist_ok=False)
    report: dict[str, Any] = {"schema_version": 1, "status": "RUNNING",
        "evidence_scope": "FULL_262K_PRODUCTION_SSD_SERVICE_DESCRIPTIVE_ARTIFACT_COMPARISON",
        "expected_reference_ids": sorted(EXPECTED_IDS), "requests_per_scenario": EXPECTED_REQUESTS,
        "integrated_run": False, "new_physical_measurement": False,
        "hardware_accuracy_established": False, "independent_holdout": False,
        "qualifications": QUALIFICATIONS, "inputs_before": before, "rows": [], "metrics": None,
        "old_frozen_manifest_and_21_point_mse_modified": False}
    path = directory / "report.json"
    try:
        binary, build = compile_driver(directory)
        report["build"] = build
        for row in references:
            report["rows"].append(run_reference(binary, row, clock, directory))
            path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        after = capture_inputs(references)
        report["inputs_after"] = after
        report["inputs_unchanged"] = before == after
        if before != after or file_record(binary) != build["binary"]:
            raise ValueError("comparison inputs or binary changed during execution")
        report["metrics"] = residual_metrics(report["rows"])
        report["status"] = "PASS"
    except (OSError, ValueError, subprocess.SubprocessError) as error:
        report["status"] = "FAIL"
        report["error"] = str(error)
        report["metrics"] = None
    path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--core-clock-mhz", default="1410",
                        help="numerical model clock, not a verified AoE GPU clock (default: 1410)")
    args = parser.parse_args()
    try:
        report = execute(args.out_dir.resolve(), Decimal(args.core_clock_mhz))
    except (OSError, ValueError, ArithmeticError) as error:
        print("FAIL:", error, file=sys.stderr)
        return 1
    print(json.dumps({"status": report["status"], "scope": report["evidence_scope"],
                      "rows": len(report["rows"]), "metrics": report["metrics"],
                      "report": str(args.out_dir.resolve() / "report.json")}, indent=2))
    return 0 if report["status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
