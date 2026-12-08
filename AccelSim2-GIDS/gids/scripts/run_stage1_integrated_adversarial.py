#!/usr/bin/env python3
"""Run bounded SSD/controller/control stress outside the frozen calibration matrix.

The H100 one-stack configuration and artificial tail distribution deliberately
stress mechanisms; these rows are not product-specific calibration observations.
"""

from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time


REPO_ROOT = Path(__file__).resolve().parents[3]
ACCELSIM = REPO_ROOT / "AccelSim2-GIDS"
GIDS = ACCELSIM / "gids"
SCRIPT = Path(__file__).resolve()
RUNNER = GIDS / "scripts" / "run_fixed_backend_matrix.py"
CONTROL_CHECKER = GIDS / "scripts" / "check_gids_control_admission.py"
CONFIG = GIDS / "configs" / "accelsim" / "canonical" / "h100_sxm_hbm3sid_1stack_16ch.gpgpusim.config"
MANIFEST = ACCELSIM / "gpu_benchmark" / "benchmarks" / "prepare" / "gids_scada_manifest.tsv"
BINARY = ACCELSIM / "gpu-simulator" / "build" / "release" / "gpgpu-sim" / "libcudart.so"
BENCHMARK_BINARY = ACCELSIM / "gpu_benchmark" / "benchmarks" / "prepare" / "bin" / "gids_scada_random_read_proxy"
CASES = (
    {"name": "direct_controller_qd1", "mode": "direct_raw", "controller_depth": 1},
    {"name": "direct_controller_qd2", "mode": "direct_raw", "controller_depth": 2},
    {"name": "direct_controller_qd4", "mode": "direct_raw", "controller_depth": 4},
    {"name": "cold_controller_qd4", "mode": "full_cold_storage", "controller_depth": 4},
)
REQUESTS = 32
ZERO_FIELDS = (
    "gids_total_pending_fills", "gids_total_inflight_storage",
    "gids_global_storage_inflight", "gids_global_sq_occupancy_current",
    "gids_global_cq_occupancy_current", "gids_global_cid_occupancy_current",
    "gids_global_request_table_current", "gids_global_storage_mshr_current",
    "gids_global_ldst_outstanding_current", "gids_global_retained_warps_current",
    "gids_global_retained_ctas_current", "gids_global_scoreboard_entries_current",
    "gids_global_cache_metadata_busy_current", "gids_native_hbm_queue_current",
    "gids_total_pending_work_estimate", "gids_total_transactions_inflight",
    "gids_total_dram_cache_pending", "gids_total_control_memory_pending",
    "gids_total_control_admission_waiting", "gids_total_control_pre_admission",
    "gids_total_control_pre_admission_timed", "gids_total_control_live_events",
    "gids_total_storage_issue_pending", "gids_total_cq_release_pending",
    "gids_total_direct_io_pending_commands", "gids_total_direct_io_poll_tokens_pending",
    "gids_total_direct_io_cq_poll_wait_pending",
    "gids_total_direct_io_cq_poll_wait_pending_native_reads",
    "gids_total_direct_io_cq_release_pending",
    "gids_total_direct_io_cq_release_pending_dependencies",
    "gids_total_direct_io_dormant_producers", "gids_total_direct_io_poll_groups_open",
    "gids_total_direct_io_poll_group_release_wait_open",
    "gids_ssd_array_inflight", "gids_ssd_array_invalid_queue",
    "gids_ssd_array_nonmonotonic", "gids_completion_drain_limit_hit",
)


def hashes() -> dict[str, str]:
    core = ACCELSIM / "gpu-simulator" / "gpgpu-sim" / "src" / "gpgpu-sim"
    paths = [SCRIPT, RUNNER, CONTROL_CHECKER, CONFIG, MANIFEST, BINARY, BENCHMARK_BINARY]
    paths += [core / name for name in ("gids_ssd_model.cc", "gids_ssd_model.h", "gids_backend.cc", "gids_backend.h")]
    return {str(path.relative_to(REPO_ROOT)): hashlib.sha256(path.read_bytes()).hexdigest() for path in paths}


def command_for(case: dict, row_dir: Path, timeout: int) -> list[str]:
    options = {
        "backend": "gids", "gids-base-backend": "native", "manifest": str(MANIFEST),
        "benchmarks": "gids_scada_random_read_env", "latencies": "21780",
        "queue-limits": "4", "gpgpusim-config": str(CONFIG), "config-variant": "canonical",
        "max-cycle": "5000000", "completion-driven-gids-drain": "on",
        "gids-completion-drain-max-extra-cycle": "1000000", "timeout": str(timeout),
        "timeout-signal": "auto", "jobs": "1", "summary-check-mode": "bounded",
        "summary-check-fail-on": "never", "summary-check-expected-partitions": "none",
        "core-granularity-profile": "off", "gids-storage-window-file": "auto",
        "gids-storage-window-fallback": "none", "gids-page-size": "512",
        "gids-cache-capacity": "65536", "gids-num-queues": "1",
        "gids-storage-queue-depth": "8", "gids-sq-depth": "4", "gids-cq-depth": "4",
        "gids-cid-count": "4", "gids-cache-metadata-bytes": "64",
        "gids-cache-replacement": "clock", "gids-write-allocate": "1",
        "gids-direct-io-mode": "1" if case["mode"] == "direct_raw" else "0",
        "gids-intercept-path": "pre_l2_pseudo_op", "gids-completion-path": "cache_slot_replay",
        "gids-micro-op-stream-policy": "unified", "gids-dram-cache-path": "native",
        "gids-dram-cache-native-req-bytes": "64", "gids-dram-cache-queue-depth": "4",
        "gids-control-path": "native", "gids-control-queue-depth": "2",
        "gids-control-native-req-bytes": "32", "gids-target-miops": "5.1",
        "gids-target-partitions": "1", "gids-target-unit-bytes": "512",
        "gids-storage-backend-model": "target_ssd_envelope", "gids-sched-instances": "8",
        "gids-swarmio-io-unit-bytes": "512", "gids-swarmio-service-units": "4",
        "gids-swarmio-workers-per-service-unit": "1", "gids-swarmio-worker-queue-size": "4096",
        "gids-swarmio-commit-queue-size": "0", "gids-sq-doorbell-cycles": "2",
        "gids-cq-poll-cycles": "3", "gids-pcie-fabric-bytes-per-cycle": "32",
        "gids-pcie-fabric-base-cycles": "0", "gids-pcie-fabric-g2d-lanes": "1",
        "gids-pcie-fabric-d2g-lanes": "1", "gids-pcie-fabric-mmio-lanes": "1",
        "out-dir": str(row_dir),
    }
    extra = {
        "GIDS_SCADA_MODE": "read", "GIDS_SCADA_ALLOC_MODE": "gids",
        "GIDS_SCADA_THREADS": str(REQUESTS), "GIDS_SCADA_READS_PER_THREAD": "1",
        "GIDS_SCADA_PASSES": "1", "GIDS_SCADA_ACTIVE_SSDS": "1", "GIDS_ACTIVE_SSDS": "1",
        "GIDS_NUM_CONTROLLERS": "1", "GIDS_STORAGE_DEVICE_MODEL": "per_device",
        "GIDS_STORAGE_CONTROLLERS_PER_SSD": "1",
        "GIDS_STORAGE_CONTROLLER_QUEUE_DEPTH": str(case["controller_depth"]),
        "GIDS_STORAGE_READ_LATENCY": "21780", "GIDS_STORAGE_READ_JITTER_CYCLES": "32767",
        "GIDS_STORAGE_READ_TAIL_EXTRA_CYCLES": "100000", "GIDS_STORAGE_READ_TAIL_PPM": "500000",
        "GIDS_STORAGE_TAIL_SEED": "7", "GIDS_SCADA_QUEUE_PAIRS": "1",
        "GIDS_SCADA_QUEUE_PAIRS_PER_SSD": "1", "GIDS_QUEUE_PAIRS_PER_SSD": "1",
        "GIDS_SCADA_RECORD_BYTES": "512", "GIDS_SCADA_LOCALITY_PAGES": "128",
        "GIDS_SCADA_PRODUCER_MODE": "bounded", "GIDS_SCADA_PARTITION_SPREAD": "on",
        "GIDS_SCADA_QUEUE_MAPPING": "round_robin", "GIDS_SCADA_DATA_MAPPING": "replicated",
        "GIDS_STORAGE_QUEUE_MAPPING": "ssd_data_mapping", "GIDS_STORAGE_DATA_MAPPING": "replicated",
        "GIDS_STORAGE_PAGES_PER_SSD": "128", "GIDS_CACHE_PREPOPULATE_WINDOWS": "0",
        "GIDS_DIRECT_IO_EARLY_SHADER_RELEASE": "0", "GIDS_DIRECT_IO_ASYNC_DEPTH": "1",
        "GIDS_DIRECT_IO_PRODUCER_COMMANDS": "0", "GIDS_DIRECT_IO_PRODUCER_RESIDENCY": "1",
        "GIDS_DIRECT_IO_BATCH_POLL": "0", "GIDS_DIRECT_IO_EAGER_SQ": "0",
        "GIDS_DIRECT_IO_REQUEST_BYTES": "512",
        "GIDS_DIRECT_IO_POLL_GROUP_POLICY": "virtual_warp",
        "GIDS_DIRECT_IO_QUEUE_POLICY": "bam_qp_interleaved", "GIDS_DIRECT_IO_DRAIN_MODE": "quiesce",
        "GIDS_POLL_ASYNC_EXPLICIT_STAGES": "1",
    }
    command = [sys.executable, str(RUNNER)]
    for key, value in options.items():
        command += ["--" + key, value]
    for key, value in extra.items():
        command += ["--extra-env", key + "=" + value]
    return command


def validate(case: dict, summary: Path) -> dict:
    with summary.open(newline="") as source:
        reader = csv.DictReader(source)
        if not reader.fieldnames or len(reader.fieldnames) != len(set(reader.fieldnames)):
            raise AssertionError("missing or duplicate CSV field names")
        rows = list(reader)
    if len(rows) != 1:
        raise AssertionError("expected one summary row")
    row = rows[0]
    def number(key: str) -> int:
        value = row.get(key, "")
        if not re.fullmatch(r"\d+", value):
            raise AssertionError(f"missing/non-integer field {key}={value!r}")
        return int(value)
    if row.get("status") != "OK":
        raise AssertionError(f"summary status is {row.get('status')}")
    exact = ("gids_total_storage_read_requests", "gids_total_storage_read_completions",
             "gids_total_transactions_created", "gids_total_transactions_completed",
             "gids_ssd_array_accepted", "gids_ssd_array_completed")
    for key in exact:
        if number(key) != REQUESTS:
            raise AssertionError(f"{key} != exact requested work {REQUESTS}")
    for key in ZERO_FIELDS:
        if number(key) != 0:
            raise AssertionError(f"nonzero transient {key}={row[key]}")
    if row.get("gids_ssd_array_scheduler") != "per_device":
        raise AssertionError("per-device scheduler missing")
    stages = {}
    for key in ("gids_poll_async_stage_scheduled", "gids_poll_async_stage_completed"):
        if not re.fullmatch(r"\d+(,\d+){6}", row.get(key, "")):
            raise AssertionError(f"missing seven poll stages: {key}")
        stages[key] = list(map(int, row[key].split(",")))
    if stages["gids_poll_async_stage_scheduled"] != stages["gids_poll_async_stage_completed"] or any(v <= 0 for v in stages["gids_poll_async_stage_scheduled"][1:]):
        raise AssertionError("explicit poll graph did not execute and drain every stage")
    for resource in ("sq", "cq", "cid"):
        if not 0 < number(f"gids_max_{resource}_occupancy") <= 4:
            raise AssertionError(f"{resource} occupancy exceeds finite configured depth")
    if not 0 < number("gids_ssd_array_max_inflight") <= case["controller_depth"]:
        raise AssertionError("controller admitted beyond its depth")
    if case["controller_depth"] < 4 and number("gids_ssd_array_controller_full") == 0:
        raise AssertionError("controller was never pressured")
    if case["mode"] == "direct_raw":
        if number("gids_total_direct_io_completions") != REQUESTS:
            raise AssertionError("direct completions do not match work")
    else:
        for key in ("gids_total_accesses", "gids_total_misses", "gids_total_cache_slot_replay_requests", "gids_total_cache_slot_replay_completions"):
            if number(key) != REQUESTS:
                raise AssertionError(f"cold native-cache path incomplete: {key}")
        if number("gids_total_dram_cache_fill_native_write_requests") != REQUESTS * 8:
            raise AssertionError("512-byte fills did not split into eight 64-byte writes")
    stdout_path = Path(row["stdout"])
    text = stdout_path.read_text(encoding="utf-8", errors="replace")
    matches = re.findall(r"^GIDS SSD device 0: (.+)$", text, re.MULTILINE)
    if len(matches) != 1:
        raise AssertionError("expected exactly one authoritative device row")
    device = dict(re.findall(r"(\w+)=(\d+)", matches[0]))
    required_device = {"accepted": REQUESTS, "completed": REQUESTS, "reads": REQUESTS,
                       "writes": 0, "read_bytes": REQUESTS * 512, "write_bytes": 0, "inflight": 0}
    if any(int(device.get(k, "-1")) != v for k, v in required_device.items()):
        raise AssertionError("SSD device operation/byte conservation failed")
    if not 0 < int(device.get("tails", "0")) < REQUESTS:
        raise AssertionError("tail stream did not exercise body and tail")
    reorders = number("gids_total_sq_out_of_order_completions")
    if case["controller_depth"] > 1 and reorders == 0:
        raise AssertionError("nonzero tails did not exercise completion reordering")
    return {
        "exact_requests": REQUESTS, "sim_cycles": number("sim_cycles"),
        "control_peak": number("gids_max_control_memory_pending"),
        "control_full": number("gids_total_control_memory_full"),
        "controller_peak": number("gids_ssd_array_max_inflight"),
        "controller_full": number("gids_ssd_array_controller_full"),
        "sq_out_of_order_completions": reorders, "device": device,
        "poll_stages": stages["gids_poll_async_stage_completed"],
        "drained_fields": list(ZERO_FIELDS), "stdout": str(stdout_path),
        "benchmark_command": row["command"],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=GIDS / "results" / "stage1_integrated_adversarial")
    parser.add_argument("--cases", help="Comma-separated case names; omitted runs all four")
    parser.add_argument("--timeout", type=int, default=300)
    args = parser.parse_args()
    selected = set(args.cases.split(",")) if args.cases else {c["name"] for c in CASES}
    if not selected or selected - {c["name"] for c in CASES} or args.timeout <= 0:
        parser.error("invalid case selection or timeout")
    out_dir = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    initial_hashes = hashes()
    started = time.monotonic()
    report = {
        "schema_version": 1, "status": "FAIL", "evidence_role": "synthetic_integrated_mechanism_stress",
        "started_at_utc": datetime.now(timezone.utc).isoformat(), "source_sha256": initial_hashes,
        "requested_cases": sorted(selected), "cases": [], "errors": [],
        "profile": "H100 one-stack native HBM, not full-GPU calibration",
        "tail_profile": {"base_cycles": 21780, "jitter_cycles": 32767, "tail_extra_cycles": 100000, "tail_ppm": 500000, "seed": 7},
    }
    report["git_revision"] = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, text=True,
        stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, check=False,
    ).stdout.strip()
    (out_dir / "report.json").write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    # Do not inherit unrelated GIDS tuning variables from the caller.
    environment = {key: value for key, value in os.environ.items() if not key.startswith("GIDS_")}
    for case in CASES:
        if case["name"] not in selected:
            continue
        row_dir = out_dir / case["name"]
        row_dir.mkdir(parents=True, exist_ok=True)
        command = command_for(case, row_dir, args.timeout)
        record = dict(case, status="FAIL", argv=command, summary=str(row_dir / "summary.csv"))
        report["cases"].append(record)
        print(f"RUN: {case['name']}", flush=True)
        row_started = time.monotonic()
        interrupted = False
        try:
            with (row_dir / "runner.log").open("w") as log:
                result = subprocess.run(command, cwd=ACCELSIM, env=environment, stdout=log,
                                        stderr=subprocess.STDOUT, check=False, timeout=args.timeout + 30)
            record["returncode"] = result.returncode
            if result.returncode != 0:
                raise AssertionError(f"fixed runner exited {result.returncode}")
            record["metrics"] = validate(case, row_dir / "summary.csv")
            checker = subprocess.run([sys.executable, str(CONTROL_CHECKER), str(row_dir / "summary.csv"), "--depth", "2"],
                                     cwd=ACCELSIM, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, check=False)
            record["control_checker"] = {"returncode": checker.returncode, "output": checker.stdout}
            if checker.returncode or "PASS:" not in checker.stdout:
                raise AssertionError("finite native-control admission checker failed")
            record["summary_sha256"] = hashlib.sha256((row_dir / "summary.csv").read_bytes()).hexdigest()
            record["status"] = "PASS"
        except (OSError, ValueError, KeyError, AssertionError, subprocess.TimeoutExpired) as error:
            record["error"] = str(error)
            report["errors"].append(case["name"] + ": " + str(error))
        except KeyboardInterrupt:
            interrupted = True
            record["error"] = "interrupted before a complete result"
            report["errors"].append(case["name"] + ": " + record["error"])
        record["elapsed_seconds"] = time.monotonic() - row_started
        print(f"{record['status']}: {case['name']} ({record['elapsed_seconds']:.2f}s)", flush=True)
        report["elapsed_seconds"] = time.monotonic() - started
        (out_dir / "report.json").write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
        if interrupted:
            break
    if hashes() != initial_hashes:
        report["errors"].append("sources/binary changed during the run; repeat before accepting evidence")
    if not report["errors"] and len(report["cases"]) == len(selected):
        report["status"] = "PASS"
    report["elapsed_seconds"] = time.monotonic() - started
    (out_dir / "report.json").write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    print(f"{report['status']}: integrated adversarial report {out_dir / 'report.json'}")
    for error in report["errors"]:
        print("ERROR: " + error)
    return 0 if report["status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
