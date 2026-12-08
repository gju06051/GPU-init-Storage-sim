#!/usr/bin/env python3
"""Run the orthogonal Stage-1 SSD scaling and bottleneck matrix.

This is an experiment orchestrator over ``run_fixed_backend_matrix.py``.  It
does not add a second storage model.  The generated rows deliberately keep the
BaM QP128/QD1024 producer/API shape fixed while SSD count and aggregate target
IOPS change. Direct-raw, all-HBM cache-API, and cold full-path rows share the
same SCADA proxy request stream.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import re
import shlex
import subprocess
import sys
from dataclasses import asdict, dataclass, replace
from datetime import datetime, timezone
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any, Iterable


SCRIPT_DIR = Path(__file__).resolve().parent
INTEGRATION_ROOT = SCRIPT_DIR.parent
ACCELSIM_ROOT = INTEGRATION_ROOT.parent
RUNNER = SCRIPT_DIR / "run_fixed_backend_matrix.py"
DEFAULT_MANIFEST = INTEGRATION_ROOT / "calibration" / "stage1_ssd_scaling_manifest.json"
SCADA_MANIFEST = (
    ACCELSIM_ROOT
    / "gpu_benchmark"
    / "benchmarks"
    / "prepare"
    / "gids_scada_manifest.tsv"
)
SCADA_BENCHMARK = "gids_scada_random_read_env"
VALID_MODES = {
    "direct_raw",
    "cache_api_only",
    "full_cold_storage",
}
VALID_CAMPAIGNS = {"ssd_scaling", "hbm_granularity", "one_factor_ablation"}
SETTING_FIELDS = (
    "pcie_bytes_per_core_cycle",
    "control_queue_depth",
    "sq_depth",
    "cq_depth",
    "cid_count",
    "native_hbm_buswidth_bytes",
    "hbm_request_bytes",
)

PROVENANCE_SCHEMA_VERSION = 1


def execution_budget(
    row: "PlanRow", request_scale_divisor: int, max_cycle: int | None = None,
    drain_extra_cycle: int | None = None, timeout: int = 0,
) -> dict[str, int]:
    """Size safety caps from workload size; caps are not performance predictions.

    The old 2M-cycle/600-second caps could not complete the frozen 262K rows.
    A per-controller rate interval is rounded up exactly as in the SSD model.
    Keep explicit caps for bounded diagnostics, which still cannot pass the
    completion gate. A zero explicit cycle or wall cap means unbounded.
    """
    requests = scaled_requests(row, request_scale_divisor)
    lower_bound = 0
    if row.mode != "cache_api_only":
        busiest = max(replicated_round_robin_requests_per_ssd(
            requests, row.total_queue_pairs, row.ssd_count
        ))
        interval = math.ceil(row.core_clock_mhz * row.ssd_count / row.target_miops)
        iops_floor = max(0, busiest - 1) * interval + max(interval, row.latency_cycles)
        # One controller per SSD is frozen; allow generic configuration here.
        controller_capacity = row.controllers_per_ssd * row.controller_queue_depth
        qd_floor = (math.ceil(busiest / controller_capacity) * row.latency_cycles
                    if controller_capacity else 0)
        pcie_floor = (math.ceil(requests * row.request_bytes / row.pcie_bytes_per_core_cycle)
                      if row.pcie_bytes_per_core_cycle else 0)
        bandwidth_floor = (math.ceil(busiest * row.request_bytes * row.core_clock_mhz /
                                    (row.read_bandwidth_gbps_per_ssd * 1000))
                           if row.read_bandwidth_gbps_per_ssd else 0)
        lower_bound = max(iops_floor, qd_floor, pcie_floor, bandwidth_floor)
    selected_max = (max_cycle if max_cycle is not None else
                    max(2_000_000, requests * 1024, 8 * lower_bound + 2_000_000))
    selected_drain = (drain_extra_cycle if drain_extra_cycle is not None
                      else max(2_000_000, selected_max))
    return {
        "storage_cycle_lower_bound": lower_bound,
        "max_cycle": selected_max,
        "drain_extra_cycle": selected_drain,
        "timeout_seconds": timeout,
        "budget_below_storage_lower_bound": int(0 < selected_max < lower_bound),
    }


def csv_set(text: str) -> set[str]:
    values = {item.strip() for item in text.split(",") if item.strip()}
    if not values:
        raise argparse.ArgumentTypeError("comma-separated selection must not be empty")
    return values


def csv_int_set(text: str) -> set[int]:
    try:
        values = {int(item.strip()) for item in text.split(",") if item.strip()}
    except ValueError as exc:
        raise argparse.ArgumentTypeError(
            "count selection must contain integers"
        ) from exc
    if not values or any(value <= 0 for value in values):
        raise argparse.ArgumentTypeError(
            "count selection must contain positive integers"
        )
    return values


def ns_to_cycles(latency_ns: int, core_clock_mhz: int) -> int:
    """Convert physical nanoseconds to GPU-core cycles without truncation."""

    return math.ceil(latency_ns * core_clock_mhz / 1_000)


def resolve_relative(manifest_path: Path, value: str) -> Path:
    path = Path(value)
    if not path.is_absolute():
        path = (manifest_path.parent / path).resolve()
    return path


def load_manifest(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as source:
        value = json.load(source)
    if not isinstance(value, dict):
        raise ValueError("calibration manifest root must be an object")
    return value


def validate_manifest(manifest: dict[str, Any], manifest_path: Path) -> list[str]:
    errors: list[str] = []
    if manifest.get("schema_version") != 1:
        errors.append("schema_version must be 1")
    profiles = manifest.get("gpu_profiles", {})
    required_profiles = {
        "bam_a100_pcie4": (1410, 18, {11000: 15510, 324000: 456840}),
        "h100_pcie5": (1980, 32, {11000: 21780, 324000: 641520}),
    }
    if set(profiles) != set(required_profiles):
        errors.append("gpu_profiles must be exactly bam_a100_pcie4 and h100_pcie5")
    for name, (clock, pcie, expected_cycles) in required_profiles.items():
        profile = profiles.get(name, {})
        if profile.get("core_clock_mhz") != clock:
            errors.append(f"{name}: core_clock_mhz must be {clock}")
        if profile.get("pcie_bytes_per_core_cycle") != pcie:
            errors.append(f"{name}: integer PCIe rate must be {pcie} B/core-cycle")
        config_text = profile.get("gpgpusim_config", "")
        if (
            not config_text
            or not resolve_relative(manifest_path, config_text).is_file()
        ):
            errors.append(f"{name}: gpgpusim_config is missing: {config_text}")
        configured = {
            int(latency): int(cycles)
            for latency, cycles in profile.get("expected_latency_cycles", {}).items()
        }
        if configured != expected_cycles:
            errors.append(f"{name}: expected_latency_cycles do not match frozen values")
        for latency_ns, expected in expected_cycles.items():
            actual = ns_to_cycles(latency_ns, clock)
            if actual != expected:
                errors.append(
                    f"{name}: {latency_ns} ns converts to {actual}, expected {expected}"
                )

    fixed = manifest.get("fixed_shape", {})
    frozen_values = {
        "logical_requests": 262144,
        "total_queue_pairs": 128,
        "queue_depth_per_qp": 1024,
        "sq_depth": 1024,
        "cq_depth": 1024,
        "cid_count": 1024,
        "target_partitions": 1,
        "storage_backend_model": "target_ssd_envelope",
        "ssd_device_model": "per_device",
        "controllers_per_ssd": 1,
        "controller_queue_depth": 1024,
        "direct_io_queue_policy": "bam_qp_interleaved",
        "scheduler_instances": 8,
        "service_units": 4,
        "workers_per_service_unit": 1,
        "baseline_hbm_request_bytes": 64,
    }
    for key, expected in frozen_values.items():
        if fixed.get(key) != expected:
            errors.append(f"fixed_shape.{key} must be {expected!r}")
    if set(fixed.get("hbm_request_bytes_sweep", [])) != {32, 64, 128}:
        errors.append("HBM request chunk sweep must be exactly 32,64,128 B")
    if set(fixed.get("modes", [])) != VALID_MODES:
        errors.append("fixed_shape.modes must contain the three calibrated path modes")

    products = manifest.get("ssd_products", {})
    if not products:
        errors.append("ssd_products must not be empty")
    for product_name, product in products.items():
        latency_ns = product.get("latency_ns")
        request_bytes = product.get("request_bytes")
        if not isinstance(latency_ns, int) or latency_ns <= 0:
            errors.append(f"{product_name}: latency_ns must be positive")
        if not isinstance(request_bytes, int) or request_bytes <= 0:
            errors.append(f"{product_name}: request_bytes must be positive")
        bandwidth = product.get("read_bandwidth_gbps_per_ssd")
        if not isinstance(bandwidth, (int, float)) or bandwidth < 0:
            errors.append(
                f"{product_name}: read_bandwidth_gbps_per_ssd must be non-negative"
            )
        bandwidth_provenance = product.get("read_bandwidth_cap_provenance")
        if bandwidth == 0 and bandwidth_provenance != (
            "unbounded_no_independent_bandwidth_anchor"
        ):
            errors.append(
                f"{product_name}: an unset bandwidth cap must be explicitly marked unbounded"
            )
        points = product.get("points", [])
        counts: list[int] = []
        targets: list[float] = []
        for point in points:
            count = point.get("ssd_count")
            target = point.get("target_miops")
            if not isinstance(count, int) or count <= 0:
                errors.append(f"{product_name}: SSD counts must be positive integers")
                continue
            if not isinstance(target, (int, float)) or target <= 0:
                errors.append(f"{product_name}: targets must be positive")
                continue
            if point.get("provenance") not in {"measured_anchor", "linear_projection"}:
                errors.append(f"{product_name}: unknown point provenance")
            counts.append(count)
            targets.append(float(target))
        if not points or len(counts) != len(set(counts)):
            errors.append(f"{product_name}: points must have unique SSD counts")
        if counts != sorted(counts):
            errors.append(f"{product_name}: SSD counts must be sorted")
        if len(counts) > 1 and len(set(targets)) == 1:
            errors.append(f"{product_name}: count sweep must also change target_miops")

    representative = manifest.get("representative_crossover_point", {})
    representative_product = products.get(representative.get("product"), {})
    representative_counts = {
        point.get("ssd_count") for point in representative_product.get("points", [])
    }
    if representative.get("ssd_count") not in representative_counts:
        errors.append("representative_crossover_point does not select a product point")
    if representative.get("mode") != "full_cold_storage":
        errors.append("representative crossover mode must be full_cold_storage")

    granularity_points = manifest.get("hbm_granularity_points", [])
    seen_granularity_points: set[tuple[str, int]] = set()
    has_4k_granularity_point = False
    for selection in granularity_points:
        product_name = selection.get("product")
        try:
            ssd_count = int(selection.get("ssd_count"))
        except (TypeError, ValueError):
            errors.append("hbm_granularity_points SSD counts must be integers")
            continue
        key = (str(product_name), ssd_count)
        if key in seen_granularity_points:
            errors.append(f"duplicate HBM granularity point {key}")
        seen_granularity_points.add(key)
        product = products.get(product_name, {})
        counts = {point.get("ssd_count") for point in product.get("points", [])}
        if ssd_count not in counts:
            errors.append(
                f"HBM granularity point {key} does not select a product point"
            )
        if product.get("request_bytes") == 4096:
            has_4k_granularity_point = True
    if not granularity_points:
        errors.append("hbm_granularity_points must not be empty")
    if not has_4k_granularity_point:
        errors.append("HBM granularity sweep must include a 4 KiB storage/page point")

    seen_ablation_ids: set[str] = set()
    for ablation in manifest.get("one_factor_ablations", []):
        ablation_id = ablation.get("id")
        if not ablation_id or ablation_id in seen_ablation_ids:
            errors.append("one_factor_ablations must have unique non-empty ids")
        seen_ablation_ids.add(str(ablation_id))
        if ablation.get("factor") not in SETTING_FIELDS:
            errors.append(f"{ablation_id}: unsupported factor {ablation.get('factor')}")
        if ablation.get("operation") not in {"set", "scale"}:
            errors.append(f"{ablation_id}: operation must be set or scale")
        if not isinstance(ablation.get("value"), (int, float)):
            errors.append(f"{ablation_id}: value must be numeric")
    return errors


@dataclass(frozen=True)
class PlanRow:
    row_id: str
    campaign: str
    variation: str
    changed_factor: str
    profile: str
    product: str
    provenance: str
    mode: str
    ssd_count: int
    target_miops: float
    request_bytes: int
    latency_ns: int
    latency_cycles: int
    core_clock_mhz: int
    logical_requests: int
    total_queue_pairs: int
    queue_depth_per_qp: int
    sq_depth: int
    cq_depth: int
    cid_count: int
    target_partitions: int
    storage_backend_model: str
    ssd_device_model: str
    controllers_per_ssd: int
    controller_queue_depth: int
    direct_io_queue_policy: str
    read_bandwidth_gbps_per_ssd: float
    read_bandwidth_cap_provenance: str
    scheduler_instances: int
    service_units: int
    workers_per_service_unit: int
    worker_queue_size: int
    control_queue_depth: int
    control_native_request_bytes: int
    hbm_request_bytes: int
    native_hbm_buswidth_bytes: int
    pcie_bytes_per_core_cycle: int
    pcie_generation: int
    pcie_width: int
    sq_doorbell_cycles: int
    cq_poll_cycles: int

    def settings(self) -> dict[str, int]:
        return {name: int(getattr(self, name)) for name in SETTING_FIELDS}


def safe_id(text: str) -> str:
    return "".join(character if character.isalnum() else "_" for character in text)


def find_product_point(
    manifest: dict[str, Any], product_name: str, ssd_count: int
) -> tuple[dict[str, Any], dict[str, Any]]:
    product = manifest["ssd_products"][product_name]
    for point in product["points"]:
        if point["ssd_count"] == ssd_count:
            return product, point
    raise KeyError(f"missing {product_name} SSD-count point {ssd_count}")


def baseline_row(
    manifest: dict[str, Any],
    profile_name: str,
    product_name: str,
    point: dict[str, Any],
    mode: str,
    campaign: str,
    variation: str,
    changed_factor: str = "",
) -> PlanRow:
    fixed = manifest["fixed_shape"]
    profile = manifest["gpu_profiles"][profile_name]
    product = manifest["ssd_products"][product_name]
    row_id = safe_id(
        f"{campaign}__{profile_name}__{product_name}__ssd{point['ssd_count']}"
        f"__{mode}__{variation}"
    )
    return PlanRow(
        row_id=row_id,
        campaign=campaign,
        variation=variation,
        changed_factor=changed_factor,
        profile=profile_name,
        product=product_name,
        provenance=point["provenance"],
        mode=mode,
        ssd_count=int(point["ssd_count"]),
        target_miops=float(point["target_miops"]),
        request_bytes=int(product["request_bytes"]),
        latency_ns=int(product["latency_ns"]),
        latency_cycles=ns_to_cycles(
            int(product["latency_ns"]), int(profile["core_clock_mhz"])
        ),
        core_clock_mhz=int(profile["core_clock_mhz"]),
        logical_requests=int(fixed["logical_requests"]),
        total_queue_pairs=int(fixed["total_queue_pairs"]),
        queue_depth_per_qp=int(fixed["queue_depth_per_qp"]),
        sq_depth=int(fixed["sq_depth"]),
        cq_depth=int(fixed["cq_depth"]),
        cid_count=int(fixed["cid_count"]),
        target_partitions=int(fixed["target_partitions"]),
        storage_backend_model=str(fixed["storage_backend_model"]),
        ssd_device_model=str(fixed["ssd_device_model"]),
        controllers_per_ssd=int(fixed["controllers_per_ssd"]),
        controller_queue_depth=int(fixed["controller_queue_depth"]),
        direct_io_queue_policy=str(fixed["direct_io_queue_policy"]),
        read_bandwidth_gbps_per_ssd=float(product["read_bandwidth_gbps_per_ssd"]),
        read_bandwidth_cap_provenance=str(product["read_bandwidth_cap_provenance"]),
        scheduler_instances=int(fixed["scheduler_instances"]),
        service_units=int(fixed["service_units"]),
        workers_per_service_unit=int(fixed["workers_per_service_unit"]),
        worker_queue_size=int(fixed["worker_queue_size"]),
        control_queue_depth=int(fixed["control_queue_depth"]),
        control_native_request_bytes=int(fixed["control_native_request_bytes"]),
        hbm_request_bytes=int(fixed["baseline_hbm_request_bytes"]),
        native_hbm_buswidth_bytes=int(profile["native_hbm_buswidth_bytes"]),
        pcie_bytes_per_core_cycle=int(profile["pcie_bytes_per_core_cycle"]),
        pcie_generation=int(profile["pcie_generation"]),
        pcie_width=int(profile["pcie_width"]),
        sq_doorbell_cycles=int(fixed["sq_doorbell_cycles"]),
        cq_poll_cycles=int(fixed["cq_poll_cycles"]),
    )


def apply_ablation(row: PlanRow, ablation: dict[str, Any]) -> PlanRow:
    factor = str(ablation["factor"])
    old_value = int(getattr(row, factor))
    if ablation["operation"] == "scale":
        new_value = max(1, int(round(old_value * float(ablation["value"]))))
    else:
        new_value = int(ablation["value"])
    return replace(
        row,
        row_id=safe_id(row.row_id.rsplit("__", 1)[0] + "__" + ablation["id"]),
        variation=str(ablation["id"]),
        changed_factor=factor,
        **{factor: new_value},
    )


def build_plan(
    manifest: dict[str, Any],
    profiles: set[str] | None = None,
    products: set[str] | None = None,
    modes: set[str] | None = None,
    counts: set[int] | None = None,
    campaigns: set[str] | None = None,
) -> list[PlanRow]:
    selected_profiles = profiles or set(manifest["gpu_profiles"])
    selected_products = products or set(manifest["ssd_products"])
    selected_modes = modes or set(manifest["fixed_shape"]["modes"])
    selected_campaigns = campaigns or set(VALID_CAMPAIGNS)
    rows: list[PlanRow] = []

    if "ssd_scaling" in selected_campaigns:
        for profile_name in manifest["gpu_profiles"]:
            if profile_name not in selected_profiles:
                continue
            for product_name, product in manifest["ssd_products"].items():
                if product_name not in selected_products:
                    continue
                for point in product["points"]:
                    if counts and int(point["ssd_count"]) not in counts:
                        continue
                    for mode in manifest["fixed_shape"]["modes"]:
                        if mode not in selected_modes:
                            continue
                        rows.append(
                            baseline_row(
                                manifest,
                                profile_name,
                                product_name,
                                point,
                                mode,
                                "ssd_scaling",
                                "baseline",
                            )
                        )

    representative = manifest["representative_crossover_point"]
    representative_product, representative_point = find_product_point(
        manifest, representative["product"], int(representative["ssd_count"])
    )
    _ = representative_product
    representative_selected = representative["product"] in selected_products and (
        not counts or int(representative["ssd_count"]) in counts
    )

    if "hbm_granularity" in selected_campaigns:
        for selection in manifest["hbm_granularity_points"]:
            product_name = str(selection["product"])
            ssd_count = int(selection["ssd_count"])
            if product_name not in selected_products or (
                counts and ssd_count not in counts
            ):
                continue
            _, point = find_product_point(manifest, product_name, ssd_count)
            for profile_name in manifest["gpu_profiles"]:
                if profile_name not in selected_profiles:
                    continue
                for mode in ("cache_api_only", "full_cold_storage"):
                    if mode not in selected_modes:
                        continue
                    for request_bytes in manifest["fixed_shape"][
                        "hbm_request_bytes_sweep"
                    ]:
                        row = baseline_row(
                            manifest,
                            profile_name,
                            product_name,
                            point,
                            mode,
                            "hbm_granularity",
                            f"hbm_request_{request_bytes}b",
                            "hbm_request_bytes",
                        )
                        rows.append(replace(row, hbm_request_bytes=int(request_bytes)))

    if (
        "one_factor_ablation" in selected_campaigns
        and representative_selected
        and representative["mode"] in selected_modes
    ):
        for profile_name in manifest["gpu_profiles"]:
            if profile_name not in selected_profiles:
                continue
            reference = baseline_row(
                manifest,
                profile_name,
                representative["product"],
                representative_point,
                representative["mode"],
                "one_factor_ablation",
                "reference",
            )
            rows.append(reference)
            for ablation in manifest["one_factor_ablations"]:
                rows.append(apply_ablation(reference, ablation))
    return rows


def validate_plan(rows: Iterable[PlanRow], manifest: dict[str, Any]) -> list[str]:
    rows = list(rows)
    errors: list[str] = []
    row_ids = [row.row_id for row in rows]
    if len(row_ids) != len(set(row_ids)):
        errors.append("plan row IDs are not unique")
    for row in rows:
        if row.mode not in VALID_MODES:
            errors.append(f"{row.row_id}: unknown mode")
        if row.total_queue_pairs != 128 or row.queue_depth_per_qp != 1024:
            errors.append(f"{row.row_id}: QP128/QD1024 invariant changed")
        if row.storage_backend_model != "target_ssd_envelope":
            errors.append(f"{row.row_id}: storage backend must isolate SSD envelope")
        if (
            row.ssd_device_model != "per_device"
            or row.controllers_per_ssd != 1
            or row.controller_queue_depth != 1024
            or row.direct_io_queue_policy != "bam_qp_interleaved"
        ):
            errors.append(f"{row.row_id}: per-device SSD scheduler shape changed")
        if (
            row.read_bandwidth_gbps_per_ssd == 0
            and row.read_bandwidth_cap_provenance
            != "unbounded_no_independent_bandwidth_anchor"
        ):
            errors.append(f"{row.row_id}: unbounded bandwidth is not labeled")
        if row.hbm_request_bytes not in {32, 64, 128}:
            errors.append(f"{row.row_id}: HBM request chunk must be explicit")
        expected_latency = ns_to_cycles(row.latency_ns, row.core_clock_mhz)
        if row.latency_cycles != expected_latency or row.latency_cycles == 20:
            errors.append(f"{row.row_id}: physical latency conversion is invalid")

    by_ablation_profile: dict[str, list[PlanRow]] = {}
    for row in rows:
        if row.campaign == "one_factor_ablation":
            by_ablation_profile.setdefault(row.profile, []).append(row)
    for profile_name, profile_rows in by_ablation_profile.items():
        references = [row for row in profile_rows if row.variation == "reference"]
        if len(references) != 1:
            errors.append(f"{profile_name}: ablation campaign needs one reference")
            continue
        reference_values = asdict(references[0])
        metadata_fields = {"row_id", "variation", "changed_factor"}
        for row in profile_rows:
            if row.variation == "reference":
                continue
            row_values = asdict(row)
            changed = {
                name
                for name, value in row_values.items()
                if name not in metadata_fields and value != reference_values[name]
            }
            if changed != {row.changed_factor}:
                errors.append(
                    f"{row.row_id}: expected only {row.changed_factor}, changed {sorted(changed)}"
                )

    granularity_groups: dict[tuple[str, str, str, int], list[PlanRow]] = {}
    for row in rows:
        if row.campaign == "hbm_granularity":
            granularity_groups.setdefault(
                (row.profile, row.product, row.mode, row.ssd_count), []
            ).append(row)
    for key, group in granularity_groups.items():
        chunks = {row.hbm_request_bytes for row in group}
        if chunks != {32, 64, 128}:
            errors.append(f"{key}: incomplete HBM request chunk sweep {sorted(chunks)}")
        reference_values = asdict(group[0])
        metadata_fields = {"row_id", "variation", "hbm_request_bytes"}
        for row in group[1:]:
            row_values = asdict(row)
            changed = {
                name
                for name, value in row_values.items()
                if name not in metadata_fields and value != reference_values[name]
            }
            if changed:
                errors.append(f"{key}: HBM chunk sweep also changed {sorted(changed)}")
    fixed_api = (
        "scheduler_instances",
        "service_units",
        "workers_per_service_unit",
        "worker_queue_size",
        "direct_io_queue_policy",
    )
    scaling_groups: dict[tuple[str, str, str], list[PlanRow]] = {}
    for row in rows:
        if row.campaign == "ssd_scaling":
            scaling_groups.setdefault((row.profile, row.product, row.mode), []).append(
                row
            )
    for key, group in scaling_groups.items():
        reference = group[0]
        for row in group[1:]:
            for name in fixed_api:
                if getattr(row, name) != getattr(reference, name):
                    errors.append(
                        f"{key}: API/service knob {name} changed with SSD count"
                    )
            fixed_names = (
                "total_queue_pairs",
                "queue_depth_per_qp",
                "sq_depth",
                "cq_depth",
                "cid_count",
                "hbm_request_bytes",
                "control_queue_depth",
                "pcie_bytes_per_core_cycle",
                "logical_requests",
            )
            for name in fixed_names:
                if getattr(row, name) != getattr(reference, name):
                    errors.append(f"{key}: fixed scaling dimension {name} changed")
    return errors


def scaled_requests(row: PlanRow, divisor: int) -> int:
    return max(row.ssd_count, math.ceil(row.logical_requests / divisor))


def replicated_round_robin_requests_per_ssd(
    requests: int, total_queue_pairs: int, ssd_count: int
) -> tuple[int, ...]:
    """Return the exact SCADA request distribution for round-robin QP mapping."""

    if requests <= 0 or total_queue_pairs <= 0 or ssd_count <= 0:
        raise ValueError("request, QP, and SSD counts must be positive")

    qp_rounds, partial_qps = divmod(requests, total_queue_pairs)

    def residues_below(limit: int, residue: int) -> int:
        if residue >= limit:
            return 0
        return 1 + (limit - 1 - residue) // ssd_count

    return tuple(
        qp_rounds * residues_below(total_queue_pairs, ssd)
        + residues_below(partial_qps, ssd)
        for ssd in range(ssd_count)
    )


def locality_pages_per_ssd(row: PlanRow, divisor: int) -> int:
    """Allocate enough per-SSD pages that every one-pass request is unique."""

    distribution = replicated_round_robin_requests_per_ssd(
        scaled_requests(row, divisor), row.total_queue_pairs, row.ssd_count
    )
    return max(distribution)


def runner_command(
    row: PlanRow,
    manifest: dict[str, Any],
    manifest_path: Path,
    row_out_dir: Path,
    request_scale_divisor: int,
    max_cycle: int,
    drain_extra_cycle: int,
    timeout: int,
) -> list[str]:
    profile = manifest["gpu_profiles"][row.profile]
    requests = scaled_requests(row, request_scale_divisor)
    locality_pages = locality_pages_per_ssd(row, request_scale_divisor)
    cache_capacity = locality_pages * row.ssd_count * row.request_bytes
    queue_pairs_per_ssd = math.ceil(row.total_queue_pairs / row.ssd_count)
    direct_raw = row.mode == "direct_raw"
    prepopulate = row.mode == "cache_api_only"
    backend = "gids"
    alloc_mode = "gids"
    config_path = resolve_relative(manifest_path, profile["gpgpusim_config"])

    cmd = [
        sys.executable,
        str(RUNNER),
        "--backend",
        backend,
        "--gids-base-backend",
        "native",
        "--manifest",
        str(SCADA_MANIFEST),
        "--benchmarks",
        SCADA_BENCHMARK,
        "--latencies",
        str(row.latency_cycles),
        "--queue-limits",
        str(row.queue_depth_per_qp),
        "--gpgpusim-config",
        str(config_path),
        "--config-variant",
        "canonical",
        "--max-cycle",
        str(max_cycle),
        "--completion-driven-gids-drain",
        "on",
        "--gids-completion-drain-max-extra-cycle",
        str(drain_extra_cycle),
        "--timeout",
        str(timeout),
        "--timeout-signal",
        "auto",
        "--jobs",
        "1",
        "--summary-check-mode",
        "bounded",
        "--summary-check-fail-on",
        "never",
        "--summary-check-expected-partitions",
        "none",
        "--core-granularity-profile",
        "off",
        "--gids-storage-window-file",
        "auto",
        "--gids-storage-window-fallback",
        "none",
        "--gids-page-size",
        str(row.request_bytes),
        "--gids-cache-capacity",
        str(cache_capacity),
        "--gids-num-queues",
        str(row.total_queue_pairs),
        "--gids-storage-queue-depth",
        "0",
        "--gids-sq-depth",
        str(row.sq_depth),
        "--gids-cq-depth",
        str(row.cq_depth),
        "--gids-cid-count",
        str(row.cid_count),
        "--gids-cache-metadata-bytes",
        "64",
        "--gids-cache-replacement",
        "clock",
        "--gids-write-allocate",
        "1",
        "--gids-direct-io-mode",
        "1" if direct_raw else "0",
        "--gids-intercept-path",
        "pre_l2_pseudo_op",
        "--gids-completion-path",
        "cache_slot_replay",
        "--gids-micro-op-stream-policy",
        "unified",
        "--gids-dram-cache-path",
        "native",
        "--gids-dram-cache-native-req-bytes",
        str(row.hbm_request_bytes),
        "--gids-dram-cache-queue-depth",
        str(row.queue_depth_per_qp),
        "--gids-control-path",
        "native",
        "--gids-control-queue-depth",
        str(row.control_queue_depth),
        "--gids-control-native-req-bytes",
        str(row.control_native_request_bytes),
        "--gids-target-miops",
        f"{row.target_miops:.6f}",
        "--gids-target-partitions",
        str(row.target_partitions),
        "--gids-target-unit-bytes",
        str(row.request_bytes),
        "--gids-storage-backend-model",
        row.storage_backend_model,
        "--gids-sched-instances",
        str(row.scheduler_instances),
        "--gids-swarmio-io-unit-bytes",
        str(row.request_bytes),
        "--gids-swarmio-service-units",
        str(row.service_units),
        "--gids-swarmio-workers-per-service-unit",
        str(row.workers_per_service_unit),
        "--gids-swarmio-worker-queue-size",
        str(row.worker_queue_size),
        "--gids-swarmio-commit-queue-size",
        "0",
        "--gids-sq-doorbell-cycles",
        str(row.sq_doorbell_cycles),
        "--gids-cq-poll-cycles",
        str(row.cq_poll_cycles),
        "--gids-pcie-fabric-bytes-per-cycle",
        str(row.pcie_bytes_per_core_cycle),
        "--gids-pcie-fabric-base-cycles",
        "0",
        "--gids-pcie-fabric-g2d-lanes",
        "1",
        "--gids-pcie-fabric-d2g-lanes",
        "1",
        "--gids-pcie-fabric-mmio-lanes",
        "1",
    ]
    extra_env = (
        f"GIDS_SCADA_MODE=read",
        f"GIDS_SCADA_ALLOC_MODE={alloc_mode}",
        f"GIDS_SCADA_THREADS={requests}",
        "GIDS_SCADA_READS_PER_THREAD=1",
        "GIDS_SCADA_PASSES=1",
        f"GIDS_SCADA_ACTIVE_SSDS={row.ssd_count}",
        f"GIDS_ACTIVE_SSDS={row.ssd_count}",
        f"GIDS_NUM_CONTROLLERS={row.ssd_count}",
        "GIDS_STORAGE_BLOCK_SIZE=512",
        f"GIDS_STORAGE_DEVICE_MODEL={row.ssd_device_model}",
        f"GIDS_STORAGE_CONTROLLERS_PER_SSD={row.controllers_per_ssd}",
        f"GIDS_STORAGE_CONTROLLER_QUEUE_DEPTH={row.controller_queue_depth}",
        f"GIDS_STORAGE_READ_LATENCY={row.latency_cycles}",
        "GIDS_STORAGE_READ_JITTER_CYCLES=0",
        "GIDS_STORAGE_READ_TAIL_EXTRA_CYCLES=0",
        "GIDS_STORAGE_READ_TAIL_PPM=0",
        "GIDS_STORAGE_TAIL_SEED=1",
        "GIDS_STORAGE_READ_MIOPS_PER_SSD=0",
        f"GIDS_STORAGE_READ_BANDWIDTH_GBPS_PER_SSD={row.read_bandwidth_gbps_per_ssd:.6f}",
        f"GIDS_SCADA_QUEUE_PAIRS={row.total_queue_pairs}",
        f"GIDS_SCADA_QUEUE_PAIRS_PER_SSD={queue_pairs_per_ssd}",
        f"GIDS_QUEUE_PAIRS_PER_SSD={queue_pairs_per_ssd}",
        f"GIDS_SCADA_RECORD_BYTES={row.request_bytes}",
        f"GIDS_SCADA_LOCALITY_PAGES={locality_pages}",
        "GIDS_SCADA_PRODUCER_MODE=bounded",
        "GIDS_SCADA_PARTITION_SPREAD=on",
        "GIDS_SCADA_QUEUE_MAPPING=round_robin",
        "GIDS_SCADA_DATA_MAPPING=replicated",
        "GIDS_STORAGE_QUEUE_MAPPING=ssd_data_mapping",
        "GIDS_STORAGE_DATA_MAPPING=replicated",
        f"GIDS_STORAGE_PAGES_PER_SSD={locality_pages}",
        f"GIDS_CACHE_PREPOPULATE_WINDOWS={1 if prepopulate else 0}",
        # A scalar proxy load triggers one logical NVMe command. Its transfer
        # size must not collapse to the 512 B LBA or the GPU/HBM request chunk.
        f"GIDS_DIRECT_IO_REQUEST_BYTES={row.request_bytes}",
        "GIDS_DIRECT_IO_EARLY_SHADER_RELEASE=0",
        "GIDS_DIRECT_IO_ASYNC_DEPTH=1",
        "GIDS_DIRECT_IO_PRODUCER_COMMANDS=0",
        "GIDS_DIRECT_IO_PRODUCER_RESIDENCY=1",
        "GIDS_DIRECT_IO_BATCH_POLL=0",
        "GIDS_DIRECT_IO_EAGER_SQ=0",
        "GIDS_DIRECT_IO_POLL_GROUP_POLICY=virtual_warp",
        f"GIDS_DIRECT_IO_QUEUE_POLICY={row.direct_io_queue_policy}",
        "GIDS_DIRECT_IO_DRAIN_MODE=quiesce",
        "GIDS_POLL_ASYNC_EXPLICIT_STAGES=1",
    )
    for value in extra_env:
        cmd.extend(("--extra-env", value))
    if row.native_hbm_buswidth_bytes != int(profile["native_hbm_buswidth_bytes"]):
        cmd.extend(
            (
                "--config-overrides",
                f"-gpgpu_dram_buswidth {row.native_hbm_buswidth_bytes}",
            )
        )
    cmd.extend(("--out-dir", str(row_out_dir)))
    return cmd


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fields: list[str] = []
    seen: set[str] = set()
    for row in rows:
        for key in row:
            if key not in seen:
                seen.add(key)
                fields.append(key)
    with path.open("w", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(output, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def read_first_csv_row(path: Path) -> dict[str, str]:
    if not path.is_file():
        return {}
    with path.open(newline="", encoding="utf-8", errors="replace") as source:
        rows = list(csv.DictReader(source))
    # This runner executes exactly one fixed-runner row per directory.
    return rows[0] if len(rows) == 1 else {}


def canonical_digest(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                     ensure_ascii=False).encode("utf-8")).hexdigest()


def file_record(path: Path) -> dict[str, str]:
    path = path.resolve()
    hasher = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            hasher.update(block)
    return {"path": str(path), "sha256": hasher.hexdigest()}


def capture_inputs(manifest: dict[str, Any], manifest_path: Path) -> dict[str, Any]:
    """Content identity, including dirty source and the actual simulator binary.

    Git HEAD alone is insufficient: integrated experiments often run a rebuilt
    simulator from uncommitted sources. Source and binary hashes are evidence,
    not a claim that a particular compiler invocation connected the two.
    """
    workspace = Path(os.environ.get("GIDS_WORKSPACE_ROOT", ACCELSIM_ROOT)).resolve()
    gpgpu = Path(os.environ.get("GIDS_GPGPU_ROOT", workspace / "gpu-simulator/gpgpu-sim")).resolve()
    build = Path(os.environ.get("GIDS_GPGPU_BUILD", workspace / "gpu-simulator/build/release/gpgpu-sim")).resolve()
    benchmarks = Path(os.environ.get("GIDS_GPU_BENCHMARK_ROOT", workspace / "gpu_benchmark")).resolve()
    sources = {Path(__file__).resolve(), RUNNER.resolve(), gpgpu / "setup"}
    for directory in (gpgpu / "src", gpgpu / "libcuda", gpgpu / "libopencl",
                      benchmarks / "benchmarks/prepare/src"):
        sources.update(path for path in directory.rglob("*") if path.is_file()
                       and path.suffix in {".c", ".cc", ".cpp", ".h", ".hpp", ".cu", ".cuh"})
    source_files = [file_record(path) for path in sorted(sources)]
    config_paths = {manifest_path.resolve(), SCADA_MANIFEST.resolve()}
    config_paths.update(resolve_relative(manifest_path, profile["gpgpusim_config"])
                        for profile in manifest["gpu_profiles"].values())
    lock = manifest_path.with_suffix(".lock.json")
    if lock.is_file():
        config_paths.add(lock)
    for source in manifest.get("source_manifests", []):
        path = resolve_relative(manifest_path, source["path"])
        config_paths.update((path, path.with_suffix(".lock.json")))
    config_files = [file_record(path) for path in sorted(config_paths)]
    binary_files = [file_record(build / "libcudart.so"),
                    file_record(benchmarks / "benchmarks/prepare/bin/gids_scada_random_read_proxy")]
    return {
        "source_digest": canonical_digest(source_files), "source_files": source_files,
        "binary_files": binary_files, "config_files": config_files,
        "inherited_environment": {name: value for name, value in sorted(os.environ.items())
                                  if name.startswith(("GIDS_", "GPGPUSIM_", "ACCELSIM_", "CUDA_"))
                                  or name == "LD_LIBRARY_PATH"},
    }


def git_revision() -> str:
    commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ACCELSIM_ROOT,
                            capture_output=True, text=True, check=False)
    return commit.stdout.strip() if commit.returncode == 0 else "unavailable"


def row_identity(row: PlanRow, manifest: dict[str, Any], expected_requests: int,
                 command: list[str], inputs: dict[str, Any]) -> dict[str, Any]:
    return {"manifest_digest": canonical_digest(manifest), "plan": asdict(row),
            "expected_requests": expected_requests, "command": command, "inputs": inputs}


def verify_row_provenance(
    path: Path, row: PlanRow, manifest: dict[str, Any], expected_requests: int,
    command: list[str] | None = None, verify_current_inputs: bool = False,
) -> list[str]:
    errors: list[str] = []
    try:
        record = json.loads(path.read_text(encoding="utf-8"))
        identity = record["identity"]
        if record.get("schema_version") != PROVENANCE_SCHEMA_VERSION:
            errors.append("provenance_schema_mismatch")
        if record.get("identity_digest") != canonical_digest(identity):
            errors.append("provenance_identity_digest_mismatch")
        if identity.get("manifest_digest") != canonical_digest(manifest):
            errors.append("provenance_manifest_mismatch")
        if identity.get("plan") != asdict(row) or identity.get("expected_requests") != expected_requests:
            errors.append("provenance_plan_mismatch")
        if command is not None and identity.get("command") != command:
            errors.append("provenance_command_mismatch")
        result = record.get("result", {})
        if (record.get("state") != "complete" or result.get("runner_exit") != 0
                or result.get("status") != "OK" or result.get("semantic_check") != "ok"):
            errors.append("provenance_run_incomplete")
        artifacts = record.get("artifacts", {})
        for name in ("summary", "stdout", "stderr", "config"):
            artifact = artifacts.get(name)
            if not isinstance(artifact, dict) or file_record(Path(artifact["path"])) != artifact:
                errors.append("provenance_artifact_mismatch:" + name)
        if artifacts.get("summary", {}).get("path") != str((path.parent / "summary.csv").resolve()):
            errors.append("provenance_summary_path_mismatch")
        inputs = identity["inputs"]
        if inputs.get("source_digest") != canonical_digest(inputs["source_files"]):
            errors.append("provenance_source_digest_mismatch")
        for name in ("source_files", "binary_files", "config_files"):
            files = inputs.get(name)
            if not isinstance(files, list) or not files:
                errors.append("provenance_missing_inputs:" + name)
                continue
            if verify_current_inputs:
                for artifact in files:
                    if file_record(Path(artifact["path"])) != artifact:
                        errors.append("provenance_current_input_mismatch:" + artifact["path"])
        if verify_current_inputs:
            current_env = {name: value for name, value in sorted(os.environ.items())
                           if name.startswith(("GIDS_", "GPGPUSIM_", "ACCELSIM_", "CUDA_"))
                           or name == "LD_LIBRARY_PATH"}
            if inputs.get("inherited_environment") != current_env:
                errors.append("provenance_current_environment_mismatch")
    except (OSError, ValueError, KeyError, TypeError) as exc:
        errors.append("invalid_provenance:" + str(exc))
    return errors


def write_json(path: Path, value: Any) -> None:
    # An interrupted process must not leave a truncated reusable PASS record.
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    temporary.replace(path)


SSD_ARRAY_RE = re.compile(
    r"GIDS SSD array: scheduler=(?P<scheduler>\S+) "
    r"attempts=(?P<attempts>\d+) accepted=(?P<accepted>\d+) "
    r"completed=(?P<completed>\d+) inflight=(?P<inflight>\d+) "
    r"max_inflight=(?P<max_inflight>\d+) "
    r"invalid_queue=(?P<invalid_queue>\d+) "
    r"controller_full=(?P<controller_full>\d+)"
    r"(?: nonmonotonic=(?P<nonmonotonic>\d+))?"
)
SSD_DEVICE_RE = re.compile(
    r"GIDS SSD device (?P<device_id>\d+): "
    r"accepted=(?P<accepted>\d+) completed=(?P<completed>\d+) "
    r"reads=(?P<reads>\d+) writes=(?P<writes>\d+) "
    r"read_bytes=(?P<read_bytes>\d+) write_bytes=(?P<write_bytes>\d+) "
    r"inflight=(?P<inflight>\d+) max_inflight=(?P<max_inflight>\d+) "
    r"queue_cycles=(?P<queue_cycles>\d+) max_queue=(?P<max_queue>\d+) "
    r"sampled_latency_cycles=(?P<sampled_latency_cycles>\d+) "
    r"max_sampled_latency=(?P<max_sampled_latency>\d+) "
    r"tails=(?P<tails>\d+) iops_limited=(?P<iops_limited>\d+) "
    r"bandwidth_limited=(?P<bandwidth_limited>\d+)"
    r"(?: shared_iops_limited=(?P<shared_iops_limited>\d+)"
    r" direction_iops_limited=(?P<direction_iops_limited>\d+)"
    r" shared_bandwidth_limited=(?P<shared_bandwidth_limited>\d+)"
    r" direction_bandwidth_limited=(?P<direction_bandwidth_limited>\d+))?"
)


def extract_per_device_ssd_stats(summary: dict[str, str]) -> dict[str, str]:
    stdout_text = summary.get("stdout", "")
    if not stdout_text:
        return {}
    stdout_path = Path(stdout_text)
    if not stdout_path.is_file():
        return {}
    text = stdout_path.read_text(encoding="utf-8", errors="replace")
    array_matches = list(SSD_ARRAY_RE.finditer(text))
    if not array_matches:
        return {}
    array_values = array_matches[-1].groupdict()
    result = {
        "stage1_ssd_scheduler": array_values["scheduler"],
        **{
            f"stage1_ssd_array_{name}": value if value is not None else ""
            for name, value in array_values.items()
            if name != "scheduler"
        },
    }
    devices: dict[int, dict[str, str]] = {}
    # Never mix an earlier complete device snapshot with a truncated final one.
    for match in SSD_DEVICE_RE.finditer(text, array_matches[-1].end()):
        values = match.groupdict()
        if int(values["device_id"]) in devices:
            return {"stage1_ssd_stats_error": "duplicate_final_device_id"}
        devices[int(values["device_id"])] = values
    result["stage1_ssd_device_count"] = str(len(devices))
    result["stage1_ssd_device_ids"] = ",".join(
        str(device_id) for device_id in sorted(devices)
    )
    for field in (
        "accepted",
        "completed",
        "reads",
        "writes",
        "read_bytes",
        "write_bytes",
        "inflight",
        "max_inflight",
        "queue_cycles",
        "max_queue",
        "sampled_latency_cycles",
        "max_sampled_latency",
        "tails",
        "iops_limited",
        "bandwidth_limited",
        "shared_iops_limited",
        "direction_iops_limited",
        "shared_bandwidth_limited",
        "direction_bandwidth_limited",
    ):
        result[f"stage1_ssd_device_{field}"] = ",".join(
            devices[device_id][field] if devices[device_id][field] is not None else ""
            for device_id in sorted(devices)
        )
    return result


ZERO_DRAIN_FIELDS = (
    "gids_total_control_memory_pending", "gids_total_control_admission_waiting",
    "gids_total_control_pre_admission", "gids_total_control_pre_admission_timed",
    "gids_total_control_live_events", "gids_total_pending_fills",
    "gids_total_inflight_storage", "gids_total_pending_work_estimate",
    "gids_global_storage_inflight", "gids_global_worker_occupancy",
    "gids_global_commit_occupancy", "gids_global_sq_occupancy_current",
    "gids_global_cq_occupancy_current", "gids_global_cid_occupancy_current",
    "gids_global_request_table_current", "gids_global_storage_mshr_current",
    "gids_global_ldst_outstanding_current", "gids_global_retained_warps_current",
    "gids_global_retained_ctas_current", "gids_global_scoreboard_entries_current",
    "gids_global_cache_metadata_busy_current", "gids_native_hbm_queue_current",
    "gids_total_busy_pages", "gids_total_refcounted_pages", "gids_total_live_page_refs",
    "gids_total_transactions_inflight", "gids_total_storage_issue_pending",
    "gids_total_direct_io_pending_commands", "gids_total_direct_io_poll_tokens_pending",
    "gids_total_direct_io_cq_poll_wait_pending",
    "gids_total_direct_io_cq_poll_wait_pending_native_reads",
    "gids_total_direct_io_cq_release_pending",
    "gids_total_direct_io_cq_release_pending_dependencies",
    "gids_total_direct_io_poll_groups_open", "gids_total_direct_io_poll_group_release_wait_open",
    "gids_total_cache_slot_replay_orphan_requests", "gids_total_cache_slot_replay_orphan_completions",
)
COUNT_FIELDS = (
    "gids_total_accesses", "gids_total_hits", "gids_total_misses",
    "gids_total_storage_read_requests", "gids_total_storage_read_completions",
    "gids_total_storage_writeback_requests", "gids_total_storage_writeback_completions",
    "gids_total_direct_io_completions", "gids_total_transactions_created",
    "gids_total_transactions_completed", "gids_total_cache_slot_replay_requests",
    "gids_total_cache_slot_replay_completions", "gids_total_cache_slot_ref_acquires",
    "gids_total_cache_slot_ref_releases", "gids_total_dram_cache_requests",
    "gids_total_dram_cache_native_completions",
)
ARRAY_FIELDS = ("attempts", "accepted", "completed", "inflight", "max_inflight",
                "invalid_queue", "controller_full", "nonmonotonic")
DEVICE_FIELDS = ("accepted", "completed", "reads", "writes", "read_bytes",
                 "write_bytes", "inflight", "max_inflight", "sampled_latency_cycles",
                 "max_sampled_latency", "tails", "queue_cycles", "max_queue",
                 "iops_limited", "bandwidth_limited", "shared_iops_limited",
                 "direction_iops_limited", "shared_bandwidth_limited", "direction_bandwidth_limited")


def strict_nonnegative_integer(value: Any, field: str) -> int:
    if value is None or str(value).strip() == "":
        raise ValueError("missing_metric:" + field)
    try:
        parsed = Decimal(str(value))
        if not parsed.is_finite() or parsed < 0 or parsed != parsed.to_integral_value():
            raise InvalidOperation
        return int(parsed)
    except (InvalidOperation, ValueError, OverflowError):
        raise ValueError("invalid_metric:" + field) from None


def semantic_check(
    row: PlanRow, summary: dict[str, str], expected_requests: int | None = None,
) -> str:
    """Fail closed on incomplete, bounded, missing, or non-conserving evidence.

    Callers running a plumbing smoke must pass the *scaled* expected count;
    absent that argument the frozen full workload is required.
    """
    if not summary:
        return "missing_summary"
    if summary.get("status") != "OK":
        return "incomplete_status:" + summary.get("status", "missing")
    expected_requests = row.logical_requests if expected_requests is None else expected_requests
    if not isinstance(expected_requests, int) or expected_requests <= 0:
        return "invalid_expected_requests"
    fields = ("exit_code", "timed_out", "max_cycle_hit", "gids_completion_drain_limit_hit", "summary_recovered_from_logs",
              "final_sim_stats_present", "backend_runtime_stats_present", "gids_runtime_stats_present",
              "stage1_ssd_device_count", "tot_sim_cycles", *ZERO_DRAIN_FIELDS, *COUNT_FIELDS,
              *("stage1_ssd_array_" + name for name in ARRAY_FIELDS))
    try:
        values = {name: strict_nonnegative_integer(summary.get(name), name) for name in fields}
        lists = {name: [strict_nonnegative_integer(value, name) for value in
                       str(summary.get(name, "")).split(",")]
                 for name in ("stage1_ssd_device_ids", *(
                     "stage1_ssd_device_" + field for field in DEVICE_FIELDS))}
    except ValueError as exc:
        return str(exc)
    def number(name: str) -> int:
        return values[name]
    if any(number(name) for name in ("exit_code", "timed_out", "max_cycle_hit",
                                     "gids_completion_drain_limit_hit", "summary_recovered_from_logs")):
        return "incomplete_execution"
    if any(number(name) != 1 for name in ("final_sim_stats_present", "backend_runtime_stats_present",
                                          "gids_runtime_stats_present")) or not number("tot_sim_cycles"):
        return "missing_final_runtime_stats"
    if summary.get("stage1_ssd_scheduler") != "per_device":
        return "per_device_scheduler_stats_missing"
    if number("stage1_ssd_device_count") != row.ssd_count:
        return "per_device_stat_count_mismatch"
    device_ids = lists["stage1_ssd_device_ids"]
    if device_ids != list(range(row.ssd_count)):
        return "per_device_id_mapping_mismatch"
    if any(len(value) != row.ssd_count for value in lists.values()):
        return "per_device_stat_length_mismatch"
    device_accepted = lists["stage1_ssd_device_accepted"]
    if (
        len(device_accepted) != row.ssd_count
        or sum(device_accepted) != number("stage1_ssd_array_accepted")
    ):
        return "per_device_accept_count_mismatch"
    if (
        number("stage1_ssd_array_accepted") != number("stage1_ssd_array_completed")
        or number("stage1_ssd_array_inflight") != 0
    ):
        return "per_device_ssd_not_cleanly_drained"
    if (lists["stage1_ssd_device_completed"] != device_accepted
            or any(lists["stage1_ssd_device_inflight"])):
        return "per_device_ssd_not_cleanly_drained"
    if (lists["stage1_ssd_device_reads"] != device_accepted
            or any(lists["stage1_ssd_device_writes"])
            or any(lists["stage1_ssd_device_write_bytes"])
            or lists["stage1_ssd_device_read_bytes"] != [count * row.request_bytes for count in device_accepted]):
        return "per_device_read_byte_conservation_mismatch"
    if lists["stage1_ssd_device_sampled_latency_cycles"] != [count * row.latency_cycles for count in device_accepted]:
        return "per_device_latency_mismatch"
    if (lists["stage1_ssd_device_max_sampled_latency"] != [row.latency_cycles if count else 0 for count in device_accepted]
            or any(lists["stage1_ssd_device_tails"])):
        return "per_device_latency_profile_mismatch"
    capacity = row.controllers_per_ssd * row.controller_queue_depth
    if capacity and any(peak > capacity for peak in lists["stage1_ssd_device_max_inflight"]):
        return "per_device_controller_capacity_exceeded"
    if number("stage1_ssd_array_invalid_queue"):
        return "per_device_ssd_invalid_queue"
    if number("stage1_ssd_array_nonmonotonic") != 0:
        return "per_device_ssd_nonmonotonic_dispatch"
    if number("stage1_ssd_array_attempts") != number("stage1_ssd_array_accepted") + number("stage1_ssd_array_controller_full"):
        return "per_device_ssd_attempt_conservation_mismatch"
    for name in ZERO_DRAIN_FIELDS:
        if number(name):
            return "not_cleanly_drained:" + name
    for name in ("gids_total_transactions_created", "gids_total_transactions_completed"):
        if number(name) != expected_requests:
            return "request_count_mismatch:" + name
    if number("gids_total_storage_writeback_requests") or number("gids_total_storage_writeback_completions"):
        return "read_only_workload_wrote_storage"
    if number("gids_total_dram_cache_requests") != number("gids_total_dram_cache_native_completions"):
        return "native_hbm_events_not_drained"
    if number("gids_total_cache_slot_ref_acquires") != number("gids_total_cache_slot_ref_releases"):
        return "cache_slot_refs_not_drained"
    if row.mode == "direct_raw":
        direct = number("gids_total_direct_io_completions")
        storage = number("gids_total_storage_read_completions")
        if direct != expected_requests or storage != expected_requests or number("gids_total_storage_read_requests") != expected_requests:
            return "direct_request_count_mismatch"
        if number("stage1_ssd_array_accepted") != storage:
            return "direct_ssd_completion_mismatch"
        expected = list(
            replicated_round_robin_requests_per_ssd(
                expected_requests, row.total_queue_pairs, row.ssd_count
            )
        )
        if device_accepted != expected:
            return "direct_qp_to_ssd_distribution_mismatch"
        return "ok"
    if row.mode == "cache_api_only":
        accesses = number("gids_total_accesses")
        hits = number("gids_total_hits")
        misses = number("gids_total_misses")
        storage_requests = number("gids_total_storage_read_requests")
        storage_completions = number("gids_total_storage_read_completions")
        if accesses != expected_requests or hits != accesses or misses != 0:
            return "not_all_hbm_hit"
        if (
            storage_requests != 0
            or storage_completions != 0
            or number("stage1_ssd_array_attempts") != 0
            or number("stage1_ssd_array_accepted") != 0
            or number("stage1_ssd_array_completed") != 0
            or len(device_accepted) != row.ssd_count
            or any(device_accepted)
        ):
            return "cache_api_only_touched_ssd"
        return ("ok" if number("gids_total_cache_slot_replay_requests") == expected_requests
                and number("gids_total_cache_slot_replay_completions") == expected_requests
                else "cache_replay_request_count_mismatch")

    accesses = number("gids_total_accesses")
    misses = number("gids_total_misses")
    storage_requests = number("gids_total_storage_read_requests")
    storage_completions = number("gids_total_storage_read_completions")
    if accesses != expected_requests or misses != accesses or number("gids_total_hits"):
        return "cold_stream_not_unique_miss"
    if storage_requests != misses or storage_completions != misses:
        return "cold_storage_request_mismatch"
    if number("stage1_ssd_array_accepted") != storage_completions:
        return "cold_ssd_completion_mismatch"
    expected = list(
        replicated_round_robin_requests_per_ssd(
            expected_requests, row.total_queue_pairs, row.ssd_count
        )
    )
    if device_accepted != expected:
        return "cold_qp_to_ssd_distribution_mismatch"
    return ("ok" if number("gids_total_cache_slot_replay_requests") == expected_requests
            and number("gids_total_cache_slot_replay_completions") == expected_requests
            else "cache_replay_request_count_mismatch")


SUMMARY_COLUMNS = tuple(dict.fromkeys((
    "status",
    "exit_code", "timed_out", "max_cycle_hit", "gids_completion_drain_limit_hit",
    "final_sim_stats_present", "backend_runtime_stats_present", "gids_runtime_stats_present",
    "summary_recovered_from_logs", "seconds", "stdout", "stderr", "gpgpusim_config_run",
    "tot_sim_cycles",
    "sim_cycles",
    "ipc",
    "gids_total_accesses",
    "gids_total_hits",
    "gids_total_misses",
    "gids_total_storage_read_requests",
    "gids_total_storage_read_completions",
    "gids_total_direct_io_completions",
    "analysis_gids_storage_completion_window_miops",
    "analysis_gids_storage_queue_wait_cycles",
    "analysis_gids_control_memory_queue_delay_per_access",
    "analysis_gids_control_native_reject_per_chunk",
    "analysis_gids_dram_cache_service_cycles_per_access",
    "gids_total_pcie_fabric_queue_delay",
    "gids_max_sq_occupancy",
    "gids_max_cq_occupancy",
    "gids_max_cid_occupancy",
    "gids_native_hbm_queue_max",
    "gids_native_hbm_issue_rejections",
    "gids_global_request_table_max",
    "gids_global_ldst_outstanding_max",
    "stage1_ssd_scheduler",
    "stage1_ssd_array_attempts",
    "stage1_ssd_array_accepted",
    "stage1_ssd_array_completed",
    "stage1_ssd_array_inflight",
    "stage1_ssd_array_max_inflight",
    "stage1_ssd_array_invalid_queue",
    "stage1_ssd_array_controller_full",
    "stage1_ssd_array_nonmonotonic",
    "stage1_ssd_device_count",
    "stage1_ssd_device_ids",
    "stage1_ssd_device_accepted",
    "stage1_ssd_device_completed",
    "stage1_ssd_device_reads",
    "stage1_ssd_device_writes",
    "stage1_ssd_device_read_bytes",
    "stage1_ssd_device_write_bytes",
    "stage1_ssd_device_inflight",
    "stage1_ssd_device_max_inflight",
    "stage1_ssd_device_queue_cycles",
    "stage1_ssd_device_max_queue",
    "stage1_ssd_device_sampled_latency_cycles",
    "stage1_ssd_device_max_sampled_latency",
    "stage1_ssd_device_tails",
    "stage1_ssd_device_iops_limited",
    "stage1_ssd_device_bandwidth_limited",
    "stage1_ssd_device_shared_iops_limited",
    "stage1_ssd_device_direction_iops_limited",
    "stage1_ssd_device_shared_bandwidth_limited",
    "stage1_ssd_device_direction_bandwidth_limited",
    "gids_total_control_memory_pending",
    "gids_total_control_admission_waiting",
    "gids_total_control_pre_admission",
    "gids_total_control_pre_admission_timed",
    "gids_total_control_live_events",
    *ZERO_DRAIN_FIELDS, *COUNT_FIELDS,
)))


def plan_record(
    row: PlanRow, command: list[str], request_scale_divisor: int
) -> dict[str, Any]:
    record = asdict(row)
    simulated_requests = scaled_requests(row, request_scale_divisor)
    distribution = replicated_round_robin_requests_per_ssd(
        simulated_requests, row.total_queue_pairs, row.ssd_count
    )
    locality_pages = max(distribution)
    record["simulated_logical_requests"] = simulated_requests
    record["request_scale_divisor"] = request_scale_divisor
    record["requests_per_ssd_min"] = min(distribution)
    record["requests_per_ssd_max"] = max(distribution)
    record["locality_pages_per_ssd"] = locality_pages
    record["cold_unique_page_capacity_ok"] = int(locality_pages >= max(distribution))
    record["storage_page_bytes"] = row.request_bytes
    record["storage_block_bytes"] = 512
    record["direct_io_request_bytes"] = row.request_bytes
    record["native_hbm_request_bytes"] = row.hbm_request_bytes
    record["command"] = shlex.join(command)
    return record


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--profiles", type=csv_set, default=None)
    parser.add_argument("--products", type=csv_set, default=None)
    parser.add_argument("--modes", type=csv_set, default=None)
    parser.add_argument("--counts", type=csv_int_set, default=None)
    parser.add_argument("--campaigns", type=csv_set, default=None)
    parser.add_argument(
        "--request-scale-divisor",
        type=int,
        default=1,
        help="Scale only the request count for plumbing smoke runs; calibration uses 1.",
    )
    parser.add_argument("--max-rows", type=int, default=0)
    parser.add_argument("--max-cycle", type=int, default=None,
                        help="Cycle cap; default is workload-sized (8x SSD lower bound plus GPU margin); 0 is unbounded.")
    parser.add_argument("--drain-extra-cycle", type=int, default=None,
                        help="Completion-drain safety cap; default matches the workload-sized cycle cap; 0 is unbounded.")
    parser.add_argument("--timeout", type=int, default=0,
                        help="Wall timeout in seconds; default 0 is unbounded. Timeboxed rows never pass calibration.")
    parser.add_argument("--resume", action="store_true",
                        help="Reuse only exact-input, hash-verified, clean completed rows; archive and rerun matching incomplete rows.")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument(
        "--check-plan",
        action="store_true",
        help="Validate manifest/plan invariants and exit without invoking AccelSim.",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=INTEGRATION_ROOT / "results" / "stage1_ssd_scaling",
    )
    args = parser.parse_args()

    manifest_path = args.manifest.resolve()
    try:
        manifest = load_manifest(manifest_path)
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        print(f"failed to read manifest: {exc}", file=sys.stderr)
        return 2
    errors = validate_manifest(manifest, manifest_path)
    lock_path = manifest_path.with_suffix(".lock.json")
    if manifest.get("frozen"):
        try:
            lock = json.loads(lock_path.read_text(encoding="utf-8"))
            if lock.get("manifest_digest") != canonical_digest(manifest):
                errors.append("frozen manifest lock digest mismatch")
        except (OSError, ValueError) as exc:
            errors.append(f"cannot validate frozen manifest lock {lock_path}: {exc}")
    if args.request_scale_divisor <= 0:
        errors.append("--request-scale-divisor must be positive")
    if args.max_rows < 0:
        errors.append("--max-rows must be non-negative")
    for name in ("max_cycle", "drain_extra_cycle", "timeout"):
        value = getattr(args, name)
        if value is not None and value < 0:
            errors.append("--" + name.replace("_", "-") + " must be non-negative")
    if args.profiles and not args.profiles <= set(manifest["gpu_profiles"]):
        errors.append(
            "unknown profile selection: "
            + ",".join(sorted(args.profiles - set(manifest["gpu_profiles"])))
        )
    if args.products and not args.products <= set(manifest["ssd_products"]):
        errors.append(
            "unknown product selection: "
            + ",".join(sorted(args.products - set(manifest["ssd_products"])))
        )
    if args.modes and not args.modes <= VALID_MODES:
        errors.append(
            "unknown mode selection: " + ",".join(sorted(args.modes - VALID_MODES))
        )
    if args.campaigns and not args.campaigns <= VALID_CAMPAIGNS:
        errors.append(
            "unknown campaign selection: "
            + ",".join(sorted(args.campaigns - VALID_CAMPAIGNS))
        )
    if errors:
        for error in errors:
            print("ERROR: " + error, file=sys.stderr)
        return 2

    rows = build_plan(
        manifest,
        profiles=args.profiles,
        products=args.products,
        modes=args.modes,
        counts=args.counts,
        campaigns=args.campaigns,
    )
    errors = validate_plan(rows, manifest)
    if not rows:
        errors.append("selection produced no rows")
    if errors:
        for error in errors:
            print("ERROR: " + error, file=sys.stderr)
        return 2
    if args.max_rows:
        rows = rows[: args.max_rows]

    out_dir = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    plan_rows: list[dict[str, Any]] = []
    commands: list[list[str]] = []
    for row in rows:
        row_out = out_dir / "rows" / row.row_id
        budget = execution_budget(row, args.request_scale_divisor, args.max_cycle,
                                  args.drain_extra_cycle, args.timeout)
        command = runner_command(
            row,
            manifest,
            manifest_path,
            row_out,
            args.request_scale_divisor,
            budget["max_cycle"],
            budget["drain_extra_cycle"],
            budget["timeout_seconds"],
        )
        record = plan_record(row, command, args.request_scale_divisor)
        record.update(budget)
        record["evidence_scope"] = "full_workload" if args.request_scale_divisor == 1 else "scaled_smoke"
        record["manifest_digest"] = canonical_digest(manifest)
        plan_rows.append(record)
        commands.append(command)
    write_csv(out_dir / "plan.csv", plan_rows)
    (out_dir / "commands.sh").write_text(
        "#!/usr/bin/env bash\nset -euo pipefail\n\n"
        + "\n".join(shlex.join(command) for command in commands)
        + "\n",
        encoding="utf-8",
    )
    print(
        f"plan OK: {len(rows)} rows, QP128/QD1024, explicit HBM chunks; "
        f"wrote {out_dir / 'plan.csv'}"
    )
    if args.check_plan:
        return 0

    aggregate: list[dict[str, Any]] = []
    for row, plan_row, command in zip(rows, plan_rows, commands):
        print(f"\n### {row.row_id}")
        print(shlex.join(command), flush=True)
        if args.dry_run:
            continue
        row_out = out_dir / "rows" / row.row_id
        expected_requests = scaled_requests(row, args.request_scale_divisor)
        try:
            inputs = capture_inputs(manifest, manifest_path)
        except OSError as exc:
            print(f"ERROR: cannot fingerprint run inputs: {exc}", file=sys.stderr)
            return 2
        identity = row_identity(row, manifest, expected_requests, command, inputs)
        provenance_path = row_out / "provenance.json"
        reused = False
        if row_out.exists() and any(row_out.iterdir()):
            if not args.resume:
                print(f"ERROR: {row_out} already contains results; use --resume or a new output directory", file=sys.stderr)
                return 2
            try:
                previous = json.loads(provenance_path.read_text(encoding="utf-8"))
            except (OSError, ValueError) as exc:
                print(f"ERROR: cannot resume unprovenanced row {row.row_id}: {exc}; use a new output directory", file=sys.stderr)
                return 2
            if previous.get("identity") != identity or previous.get("identity_digest") != canonical_digest(identity):
                print(f"ERROR: resume input identity changed for {row.row_id}; use a new output directory", file=sys.stderr)
                return 2
            failures = verify_row_provenance(provenance_path, row, manifest, expected_requests,
                                             command, verify_current_inputs=True)
            prior_summary = read_first_csv_row(row_out / "summary.csv")
            prior_summary.update(extract_per_device_ssd_stats(prior_summary))
            reused = not failures and semantic_check(row, prior_summary, expected_requests) == "ok"
            if not reused:
                # Preserve failed/interrupted evidence instead of overwriting its logs.
                archive = out_dir / "attempts" / (row.row_id + "__" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ"))
                archive.parent.mkdir(parents=True, exist_ok=True)
                row_out.rename(archive)
                print(f"retained incomplete attempt at {archive}")
        provenance: dict[str, Any] = {
            "schema_version": PROVENANCE_SCHEMA_VERSION, "identity": identity,
            "identity_digest": canonical_digest(identity), "state": "running",
            "git_commit_at_start": git_revision(),
            "started_at": datetime.now(timezone.utc).isoformat(),
        }
        if reused:
            runner_exit = 0
            print("reused verified clean row", flush=True)
        else:
            if plan_row["budget_below_storage_lower_bound"]:
                print("WARNING: explicit max-cycle is below the SSD workload lower bound; this is a bounded diagnostic", file=sys.stderr)
            row_out.mkdir(parents=True, exist_ok=True)
            write_json(provenance_path, provenance)
            proc = subprocess.run(command, cwd=INTEGRATION_ROOT, check=False)
            runner_exit = proc.returncode
        summary = read_first_csv_row(row_out / "summary.csv")
        summary.update(extract_per_device_ssd_stats(summary))
        result: dict[str, Any] = dict(plan_row)
        result["runner_exit"] = runner_exit
        result["semantic_check"] = semantic_check(row, summary, expected_requests)
        result["reused"] = int(reused)
        result["provenance_path"] = str(provenance_path)
        result["identity_digest"] = canonical_digest(identity)
        if not reused:
            artifacts: dict[str, Any] = {}
            artifact_paths = {"summary": row_out / "summary.csv", "stdout": summary.get("stdout"),
                              "stderr": summary.get("stderr"), "config": summary.get("gpgpusim_config_run")}
            for name, value in artifact_paths.items():
                if value and Path(value).is_file():
                    artifacts[name] = file_record(Path(value))
            if len(artifacts) != len(artifact_paths):
                result["semantic_check"] = "missing_result_artifacts"
            try:
                if capture_inputs(manifest, manifest_path) != inputs:
                    result["semantic_check"] = "inputs_changed_during_run"
            except OSError:
                result["semantic_check"] = "inputs_changed_during_run"
            provenance.update({"state": "complete" if runner_exit == 0 and result["semantic_check"] == "ok" else "incomplete",
                               "finished_at": datetime.now(timezone.utc).isoformat(), "artifacts": artifacts,
                               "result": {"runner_exit": runner_exit, "status": summary.get("status", ""),
                                          "semantic_check": result["semantic_check"]}})
            write_json(provenance_path, provenance)
        for name in SUMMARY_COLUMNS:
            result[name] = summary.get(name, "")
        aggregate.append(result)
        write_csv(out_dir / "aggregate_summary.csv", aggregate)
    if not args.dry_run:
        write_csv(out_dir / "aggregate_summary.csv", aggregate)
        failures = [
            row
            for row in aggregate
            if row["runner_exit"] != 0 or row["semantic_check"] != "ok"
        ]
        print(f"wrote {out_dir / 'aggregate_summary.csv'}")
        if failures:
            print(
                f"{len(failures)} row(s) failed execution/semantic checks",
                file=sys.stderr,
            )
            return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
