#!/usr/bin/env python3
"""Check the frozen Stage-1 SSD scaling manifest and generated plan."""

from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.util
import json
import shlex
import sys
from pathlib import Path
from typing import Any


SCRIPT_DIR = Path(__file__).resolve().parent
INTEGRATION_ROOT = SCRIPT_DIR.parent
DEFAULT_MANIFEST = INTEGRATION_ROOT / "calibration" / "stage1_ssd_scaling_manifest.json"
DEFAULT_LOCK = (
    INTEGRATION_ROOT / "calibration" / "stage1_ssd_scaling_manifest.lock.json"
)
RUNNER_PATH = SCRIPT_DIR / "run_stage1_ssd_scaling_matrix.py"


def canonical_digest(manifest: dict[str, Any]) -> str:
    payload = json.dumps(
        manifest, sort_keys=True, separators=(",", ":"), ensure_ascii=False
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def load_runner_module():
    spec = importlib.util.spec_from_file_location(
        "stage1_ssd_scaling_runner", RUNNER_PATH
    )
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot import {RUNNER_PATH}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def read_plan(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as source:
        return list(csv.DictReader(source))


def command_options(command: str) -> dict[str, tuple[str, ...]]:
    """Parse the generated fixed-runner command into comparable option values."""

    tokens = shlex.split(command)
    options: dict[str, list[str]] = {}
    index = 2  # Python executable and run_fixed_backend_matrix.py.
    while index < len(tokens):
        option = tokens[index]
        if not option.startswith("--") or index + 1 >= len(tokens):
            raise ValueError(f"malformed command near {option!r}")
        options.setdefault(option, []).append(tokens[index + 1])
        index += 2
    options.pop("--out-dir", None)
    return {name: tuple(values) for name, values in options.items()}


def request_size_contract_errors(command: str, request_bytes: int) -> list[str]:
    """Keep NVMe transfer size separate from LBA and native-HBM granularity."""
    options = command_options(command)
    extra_env = options.get("--extra-env", ())
    errors = []
    for name, expected in (("GIDS_STORAGE_BLOCK_SIZE", 512),
                           ("GIDS_DIRECT_IO_REQUEST_BYTES", request_bytes)):
        values = [value.split("=", 1)[1] for value in extra_env if value.startswith(name + "=")]
        # Duplicate conflicting assignments must not pass a substring check.
        if values != [str(expected)]:
            errors.append(f"{name} must be explicitly set exactly once to {expected}; got {values}")
    return errors


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--lock", type=Path, default=DEFAULT_LOCK)
    parser.add_argument(
        "--plan-csv",
        type=Path,
        help="Optionally validate plan.csv emitted by the matrix dry-run.",
    )
    parser.add_argument("--print-digest", action="store_true")
    args = parser.parse_args()

    failures: list[str] = []
    try:
        manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
        lock = json.loads(args.lock.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        print(f"FAIL: cannot read scaling manifest/lock: {exc}")
        return 1
    digest = canonical_digest(manifest)
    if args.print_digest:
        print(digest)
    if not manifest.get("frozen"):
        failures.append("manifest is not marked frozen")
    if lock.get("manifest_digest") != digest:
        failures.append(
            f"manifest digest changed: expected {lock.get('manifest_digest')}, got {digest}"
        )

    runner = load_runner_module()
    failures.extend(runner.validate_manifest(manifest, args.manifest.resolve()))
    rows = runner.build_plan(manifest)
    failures.extend(runner.validate_plan(rows, manifest))

    baseline = [row for row in rows if row.campaign == "ssd_scaling"]
    granularity = [row for row in rows if row.campaign == "hbm_granularity"]
    ablations = [row for row in rows if row.campaign == "one_factor_ablation"]
    if len(baseline) != 54:
        failures.append(f"expected 54 SSD scaling rows, found {len(baseline)}")
    if len(granularity) != 24:
        failures.append(f"expected 24 HBM granularity rows, found {len(granularity)}")
    if len(ablations) != 30:
        failures.append(f"expected 30 one-factor rows, found {len(ablations)}")
    required_evidence = manifest.get("fixed_shape", {}).get(
        "required_per_device_evidence", []
    )
    if len(required_evidence) < 5:
        failures.append("per-device result evidence requirements are incomplete")
    expected_granularity_products = {
        (point["product"], int(point["ssd_count"]))
        for point in manifest.get("hbm_granularity_points", [])
    }
    for profile in manifest.get("gpu_profiles", {}):
        for product, ssd_count in expected_granularity_products:
            for mode in ("cache_api_only", "full_cold_storage"):
                selected = [
                    row
                    for row in granularity
                    if row.profile == profile
                    and row.product == product
                    and row.ssd_count == ssd_count
                    and row.mode == mode
                ]
                chunks = {row.hbm_request_bytes for row in selected}
                if chunks != {32, 64, 128}:
                    failures.append(
                        f"{profile}/{product}/ssd{ssd_count}/{mode}: HBM chunks "
                        f"are {sorted(chunks)}, expected 32/64/128"
                    )
                controls = [row for row in selected if row.hbm_request_bytes == 64]
                scaling_controls = [
                    row
                    for row in baseline
                    if row.profile == profile
                    and row.product == product
                    and row.ssd_count == ssd_count
                    and row.mode == mode
                ]
                if len(controls) != 1 or len(scaling_controls) != 1:
                    failures.append(
                        f"{profile}/{product}/ssd{ssd_count}/{mode}: missing unique "
                        "64 B cross-campaign control"
                    )
                else:
                    ignored = {"row_id", "campaign", "variation", "changed_factor"}
                    differences = {
                        name
                        for name, value in vars(controls[0]).items()
                        if name not in ignored
                        and value != vars(scaling_controls[0])[name]
                    }
                    if differences:
                        failures.append(
                            f"{profile}/{product}/ssd{ssd_count}/{mode}: 64 B "
                            f"control differs from scaling baseline in {sorted(differences)}"
                        )
    if not any(row.request_bytes == 4096 for row in granularity):
        failures.append("HBM granularity campaign is missing 4 KiB storage/page rows")
    for row in granularity:
        if row.product == "gids_optane_4kb_read" and row.request_bytes != 4096:
            failures.append(f"{row.row_id}: 4 KiB granularity point changed page size")

    for source in manifest.get("source_manifests", []):
        source_path = args.manifest.parent / source["path"]
        source_lock = source_path.with_name(source_path.stem + ".lock.json")
        try:
            source_lock_value = json.loads(source_lock.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            failures.append(f"cannot read source lock {source_lock}: {exc}")
            continue
        if source_lock_value.get("manifest_digest") != source["manifest_digest"]:
            failures.append(f"source lock digest mismatch for {source['path']}")

    if args.plan_csv:
        try:
            plan = read_plan(args.plan_csv)
        except OSError as exc:
            failures.append(f"cannot read plan CSV: {exc}")
            plan = []
        if not plan:
            failures.append("generated plan CSV is empty")
        for row in plan:
            command = row.get("command", "")
            row_id = row.get("row_id", "unknown")
            latency = row.get("latency_cycles", "")
            chunk = row.get("hbm_request_bytes", "")
            request_bytes = row.get("request_bytes", "")
            try:
                failures.extend(f"{row_id}: {error}" for error in
                                request_size_contract_errors(command, int(request_bytes)))
            except (TypeError, ValueError) as exc:
                failures.append(f"{row_id}: cannot validate NVMe request-size contract: {exc}")
            if row.get("storage_block_bytes") != "512" or row.get("direct_io_request_bytes") != request_bytes:
                failures.append(f"{row_id}: LBA/direct-request audit fields are inconsistent")
            try:
                simulated_requests = int(row.get("simulated_logical_requests", "0"))
                total_queue_pairs = int(row.get("total_queue_pairs", "0"))
                ssd_count = int(row.get("ssd_count", "0"))
                distribution = runner.replicated_round_robin_requests_per_ssd(
                    simulated_requests, total_queue_pairs, ssd_count
                )
                expected_locality_pages = max(distribution)
            except (TypeError, ValueError):
                failures.append(f"{row_id}: invalid request/QP/SSD plan fields")
                expected_locality_pages = 0
            required_fragments = (
                f"--latencies {latency}",
                "--queue-limits 1024",
                "--gids-num-queues 128",
                "GIDS_DIRECT_IO_QUEUE_POLICY=bam_qp_interleaved",
                "--gids-sq-depth " + row.get("sq_depth", ""),
                "--gids-cq-depth " + row.get("cq_depth", ""),
                "--gids-cid-count " + row.get("cid_count", ""),
                f"--gids-page-size {request_bytes}",
                "--gids-storage-backend-model target_ssd_envelope",
                f"--gids-dram-cache-native-req-bytes {chunk}",
                "--gids-dram-cache-queue-depth 1024",
                f"--gids-target-unit-bytes {request_bytes}",
                f"--gids-swarmio-io-unit-bytes {request_bytes}",
                "--gids-swarmio-service-units 4",
                "--gids-sched-instances 8",
                "--extra-env GIDS_STORAGE_DEVICE_MODEL=per_device",
                "--extra-env GIDS_STORAGE_BLOCK_SIZE=512",
                f"--extra-env GIDS_DIRECT_IO_REQUEST_BYTES={request_bytes}",
                "--extra-env GIDS_STORAGE_CONTROLLERS_PER_SSD=1",
                "--extra-env GIDS_STORAGE_CONTROLLER_QUEUE_DEPTH=1024",
                f"--extra-env GIDS_STORAGE_READ_LATENCY={latency}",
                "--extra-env GIDS_STORAGE_READ_MIOPS_PER_SSD=0",
                "--extra-env GIDS_STORAGE_READ_BANDWIDTH_GBPS_PER_SSD=0.000000",
                "--extra-env GIDS_SCADA_READS_PER_THREAD=1",
                "--extra-env GIDS_SCADA_PASSES=1",
                "--extra-env GIDS_SCADA_QUEUE_PAIRS=128",
                f"--extra-env GIDS_SCADA_RECORD_BYTES={request_bytes}",
                f"--extra-env GIDS_SCADA_LOCALITY_PAGES={expected_locality_pages}",
                "--extra-env GIDS_SCADA_QUEUE_MAPPING=round_robin",
                "--extra-env GIDS_SCADA_DATA_MAPPING=replicated",
                f"--extra-env GIDS_STORAGE_PAGES_PER_SSD={expected_locality_pages}",
            )
            for fragment in required_fragments:
                if fragment not in command:
                    failures.append(f"{row_id}: command missing {fragment!r}")
            if "--latencies 20 " in command or "native-req-bytes record" in command:
                failures.append(f"{row_id}: inherited integration smoke default")
            if "GIDS_STORAGE_READ_TARGET_MIOPS=" in command:
                failures.append(
                    f"{row_id}: read target duplicates the aggregate target envelope"
                )
            if (
                row.get("total_queue_pairs") != "128"
                or row.get("queue_depth_per_qp") != "1024"
            ):
                failures.append(f"{row_id}: generated plan is not QP128/QD1024")
            try:
                if (
                    int(row.get("locality_pages_per_ssd", "0"))
                    != expected_locality_pages
                ):
                    failures.append(
                        f"{row_id}: locality pages do not cover the busiest SSD"
                    )
                if int(row.get("requests_per_ssd_max", "0")) != expected_locality_pages:
                    failures.append(
                        f"{row_id}: max per-SSD request audit field is wrong"
                    )
                if int(row.get("cold_unique_page_capacity_ok", "0")) != 1:
                    failures.append(
                        f"{row_id}: cold unique-page capacity is not certified"
                    )
            except ValueError:
                failures.append(f"{row_id}: invalid cold unique-page audit fields")
            if (
                row.get("campaign") == "hbm_granularity"
                and row.get("product") == "gids_optane_4kb_read"
            ):
                if request_bytes != "4096" or chunk not in {"32", "64", "128"}:
                    failures.append(
                        f"{row_id}: HBM chunk is not independent of the 4 KiB page"
                    )
            expected_pcie = "18" if row.get("profile") == "bam_a100_pcie4" else "32"
            if row.get("variation") not in {"pcie_bw_half", "pcie_bw_double"}:
                fragment = f"--gids-pcie-fabric-bytes-per-cycle {expected_pcie}"
                if fragment not in command:
                    failures.append(f"{row_id}: nominal PCIe profile missing")

        factor_options = {
            "pcie_bytes_per_core_cycle": "--gids-pcie-fabric-bytes-per-cycle",
            "control_queue_depth": "--gids-control-queue-depth",
            "sq_depth": "--gids-sq-depth",
            "cq_depth": "--gids-cq-depth",
            "cid_count": "--gids-cid-count",
            "native_hbm_buswidth_bytes": "--config-overrides",
            "hbm_request_bytes": "--gids-dram-cache-native-req-bytes",
        }
        one_factor_plan = [
            row for row in plan if row.get("campaign") == "one_factor_ablation"
        ]
        one_factor_profiles = {
            row.get("profile", "") for row in one_factor_plan if row.get("profile")
        }
        for profile in sorted(one_factor_profiles):
            profile_rows = [
                row for row in one_factor_plan if row.get("profile") == profile
            ]
            references = [
                row for row in profile_rows if row.get("variation") == "reference"
            ]
            if len(references) != 1:
                failures.append(f"{profile}: generated one-factor reference missing")
                continue
            try:
                reference_options = command_options(references[0]["command"])
            except (KeyError, ValueError) as exc:
                failures.append(f"{profile}: cannot parse reference command: {exc}")
                continue
            for row in profile_rows:
                if row.get("variation") == "reference":
                    continue
                try:
                    options = command_options(row["command"])
                except (KeyError, ValueError) as exc:
                    failures.append(f"{row.get('row_id')}: cannot parse command: {exc}")
                    continue
                changed_options = {
                    name
                    for name in set(reference_options) | set(options)
                    if reference_options.get(name) != options.get(name)
                }
                expected_option = factor_options.get(row.get("changed_factor", ""))
                if changed_options != {expected_option}:
                    failures.append(
                        f"{row.get('row_id')}: one-factor command changed "
                        f"{sorted(changed_options)}, expected only {expected_option}"
                    )

    if failures:
        print("FAIL: Stage-1 SSD scaling calibration plan")
        for failure in failures:
            print("- " + failure)
        return 1
    print(
        "PASS: Stage-1 SSD scaling plan is frozen and orthogonal "
        f"({len(rows)} rows, digest {digest})"
    )
    if not args.plan_csv:
        print("NOTE: manifest/in-memory plan checked; no generated plan CSV supplied")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
