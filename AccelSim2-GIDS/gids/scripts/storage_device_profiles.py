#!/usr/bin/env python3
"""Resolve source-backed read-only NVMe profiles; never refit frozen anchors.

Loaded mean latency is an explicitly qualified effective input. Missing write,
CDF and byte-cap evidence is not inferred from read throughput or media type.
"""
from __future__ import annotations

import hashlib
import json
import re
from decimal import Decimal, InvalidOperation, ROUND_CEILING
from pathlib import Path
from typing import Any, Mapping

REPO_ROOT = Path(__file__).resolve().parents[3]
PROFILE_DIR = Path(__file__).resolve().parents[1] / "configs/storage"
PROFILE_PATHS = {name: PROFILE_DIR / (name + ".json") for name in (
    "intel_optane_p5800x", "samsung_980pro")}
FAMILIES = {"intel_optane_p5800x": "optane_3d_xpoint", "samsung_980pro": "nand_flash"}
LATENCY_SEMANTICS = "loaded_mean_effective_anchor"
EVIDENCE_CLASS = "configured_effective_envelope_not_hardware_validation"


def _object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("duplicate profile key: " + key)
        result[key] = value
    return result


def _invalid_constant(value: str) -> None:
    raise ValueError("nonfinite profile value: " + value)


def _fields(value: Any, required: set[str], optional: set[str] | None = None) -> None:
    if not isinstance(value, dict) or not required <= value.keys():
        raise ValueError("missing required profile fields: " + ",".join(sorted(required)))
    unknown = value.keys() - required - (optional or set())
    if unknown:
        raise ValueError("unknown profile fields: " + ",".join(sorted(unknown)))


def _positive_integer(value: Any, name: str) -> int:
    if type(value) is not int or not 0 < value <= 2**63 - 1:
        raise ValueError(name + " must be a positive signed-64-bit integer")
    return value


def _source_reference(value: Any, sources: dict[str, Any]) -> None:
    if not isinstance(value, str) or value not in sources:
        raise ValueError("unknown or malformed source reference")


def _positive_decimal(value: Any, name: str) -> Decimal:
    if isinstance(value, bool) or not isinstance(value, (int, float, str, Decimal)):
        raise ValueError(name + " must be a finite positive number")
    try:
        number = Decimal(str(value))
    except InvalidOperation as error:
        raise ValueError(name + " must be numeric") from error
    if not number.is_finite() or number <= 0 or number > Decimal(2**63 - 1):
        raise ValueError(name + " must be finite, positive and bounded")
    return number


def ns_to_cycles(latency_ns: int, core_clock_mhz: Any) -> int:
    ns = _positive_integer(latency_ns, "latency_ns")
    mhz = _positive_decimal(core_clock_mhz, "core_clock_mhz")
    hz = mhz * 1_000_000
    if hz != hz.to_integral_value():
        raise ValueError("core clock must resolve to integral Hz")
    cycles = int((Decimal(ns) * mhz / 1000).to_integral_value(rounding=ROUND_CEILING))
    return _positive_integer(cycles, "latency_cycles")


def validate_profile(profile: dict[str, Any]) -> None:
    _fields(profile, {"schema_version", "profile_id", "product", "media_family", "transport",
                     "scope", "interface", "controller", "latency", "read_points",
                     "write_reference_points", "bandwidth", "observations", "sources", "limitations"},
            {"_profile_path", "_profile_sha256"})
    identity = profile["profile_id"]
    if type(profile["schema_version"]) is not int or profile["schema_version"] != 1:
        raise ValueError("unsupported profile schema")
    if not isinstance(identity, str) or identity not in FAMILIES:
        raise ValueError("unsupported product identity")
    if profile["media_family"] != FAMILIES[identity] or profile["transport"] != "nvme_pcie":
        raise ValueError("product media/transport mismatch; PM DIMMs are not NVMe SSDs")
    if profile["scope"] != "homogeneous_read_only_effective_envelope":
        raise ValueError("unsupported profile scope")
    if not isinstance(profile["product"], str) or not profile["product"].strip():
        raise ValueError("product display name is required")
    _fields(profile["interface"], {"pcie_generation", "lanes", "capacity_gb"})
    if (type(profile["interface"]["pcie_generation"]) is not int
            or type(profile["interface"]["lanes"]) is not int
            or profile["interface"]["pcie_generation"] != 4 or profile["interface"]["lanes"] != 4
            or profile["interface"]["capacity_gb"] is not None):
        raise ValueError("profiles specify Gen4 x4, with unestablished BaM capacity")
    controller = profile["controller"]
    _fields(controller, {"count", "queue_depth", "basis"})
    if _positive_integer(controller["count"], "controllers") != 1:
        raise ValueError("current family profiles require one controller per device")
    if _positive_integer(controller["queue_depth"], "controller queue depth") > 2**32 - 1:
        raise ValueError("controller queue depth exceeds model uint32")
    if controller["basis"] != "experiment_setting_not_hardware_maximum":
        raise ValueError("controller QD must not be presented as measured hardware capacity")
    sources = profile["sources"]
    if not isinstance(sources, dict) or not sources:
        raise ValueError("source provenance is required")
    for key, source in sources.items():
        _fields(source, {"url"}, {"location", "local_path", "sha256"})
        if not isinstance(source["url"], str) or not source["url"].startswith("https://"):
            raise ValueError("source must have a primary-source HTTPS URL: " + key)
        if ("local_path" in source) != ("sha256" in source):
            raise ValueError("local source requires both path and hash")
        if "local_path" in source:
            if not isinstance(source["local_path"], str) or not isinstance(source["sha256"], str):
                raise ValueError("local source path/hash must be strings")
            local = (REPO_ROOT / source["local_path"]).resolve()
            if not local.is_relative_to(REPO_ROOT) or not re.fullmatch(r"[a-f0-9]{64}", source["sha256"]):
                raise ValueError("invalid local source provenance")
            if hashlib.sha256(local.read_bytes()).hexdigest() != source["sha256"]:
                raise ValueError("local source hash mismatch: " + str(local))
    latency = profile["latency"]
    _fields(latency, {"effective_read_ns", "semantics", "source", "unloaded_read_ns", "write_ns", "distribution"})
    _positive_integer(latency["effective_read_ns"], "effective_read_ns")
    _source_reference(latency["source"], sources)
    if latency["semantics"] != LATENCY_SEMANTICS:
        raise ValueError("loaded-latency semantics/source is required")
    if any(latency[key] is not None for key in ("unloaded_read_ns", "write_ns", "distribution")):
        raise ValueError("unloaded/write/CDF calibration is not supported by these profiles")
    for collection in ("read_points", "write_reference_points"):
        points = profile[collection]
        if not isinstance(points, dict) or not points:
            raise ValueError(collection + " must contain sourced points")
        for size, point in points.items():
            if size not in {"512", "4096"}:
                raise ValueError("unsupported calibrated request size: " + str(size))
            _fields(point, {"miops", "source"} | ({"basis"} if collection == "read_points" else set()),
                    {"reported_range_miops"})
            value = _positive_decimal(point["miops"], "miops")
            _source_reference(point["source"], sources)
            if collection == "read_points" and (not isinstance(point["basis"], str) or point["basis"] not in {
                    "paper_single_device_envelope", "paper_range_upper_envelope_not_raw_observation"}):
                raise ValueError("rate provenance is not an accepted envelope classification")
            if "reported_range_miops" in point:
                bounds = point["reported_range_miops"]
                if not isinstance(bounds, list) or len(bounds) != 2:
                    raise ValueError("rate range must have two bounds")
                low, high = (_positive_decimal(v, "rate bound") for v in bounds)
                if not low <= value <= high:
                    raise ValueError("selected envelope is outside its source range")
    bandwidth = profile["bandwidth"]
    _fields(bandwidth, {"read_gbps", "write_gbps", "shared_gbps", "basis"})
    if (any(bandwidth[key] is not None for key in ("read_gbps", "write_gbps", "shared_gbps"))
            or bandwidth["basis"] != "unbounded_no_independent_same_device_measurement"):
        raise ValueError("independent bandwidth calibration is not established for these profiles")
    if not isinstance(profile["observations"], list):
        raise ValueError("observations must be separate from envelope settings")
    for observation in profile["observations"]:
        _fields(observation, {"source", "ssd_count", "request_bytes", "reported_miops"},
                {"requests", "elapsed_us"})
        _source_reference(observation["source"], sources)
        for key in ("ssd_count", "request_bytes"):
            _positive_integer(observation[key], key)
        measured = _positive_decimal(observation["reported_miops"], "observed MIOPS")
        if ("requests" in observation) != ("elapsed_us" in observation):
            raise ValueError("raw observation requires both requests and elapsed_us")
        if "requests" in observation:
            count = _positive_integer(observation["requests"], "observed requests")
            elapsed = _positive_decimal(observation["elapsed_us"], "observed elapsed_us")
            if abs(Decimal(count) / elapsed - measured) / measured > Decimal("0.00001"):
                raise ValueError("reported throughput disagrees with raw request/time observation")
    if not isinstance(profile["limitations"], list) or not profile["limitations"] or any(
            not isinstance(item, str) or not item for item in profile["limitations"]):
        raise ValueError("profile limitations must be explicit")


def load_profile(path: Path | str) -> dict[str, Any]:
    path = Path(path).resolve()
    raw = path.read_bytes()
    profile = json.loads(raw, object_pairs_hook=_object, parse_constant=_invalid_constant)
    validate_profile(profile)
    profile["_profile_path"] = str(path)
    profile["_profile_sha256"] = hashlib.sha256(raw).hexdigest()
    return profile


def resolve_profile(profile: dict[str, Any], *, request_bytes: int, core_clock_mhz: Any,
                    ssd_count: int, controller_queue_depth: int | None = None,
                    operation: str = "read") -> dict[str, Any]:
    validate_profile(profile)
    if "_profile_path" in profile or "_profile_sha256" in profile:
        if not all(isinstance(profile.get(key), str) and profile[key]
                   for key in ("_profile_path", "_profile_sha256")):
            raise ValueError("incomplete loaded profile identity")
        current = load_profile(profile["_profile_path"])
        if current != profile:
            raise ValueError("loaded profile changed in memory or on disk; reload before resolving")
    if operation != "read":
        raise ValueError("write/mixed profiles need independently established write latency")
    _positive_integer(request_bytes, "request_bytes")
    point = profile["read_points"].get(str(request_bytes))
    if point is None:
        raise ValueError("no calibrated point for request bytes " + str(request_bytes))
    _positive_integer(ssd_count, "ssd_count")
    if ssd_count > 128:
        raise ValueError("active devices exceed fixed QP128 topology")
    if controller_queue_depth is None:
        controller_queue_depth = profile["controller"]["queue_depth"]
    _positive_integer(controller_queue_depth, "controller_queue_depth")
    if controller_queue_depth > 2**32 - 1:
        raise ValueError("controller queue depth exceeds model uint32")
    rate = _positive_decimal(point["miops"], "read_miops_per_ssd")
    latency_ns = profile["latency"]["effective_read_ns"]
    cycles = ns_to_cycles(latency_ns, core_clock_mhz)
    # Explicit zeroes prevent older generic values (especially write/tail caps)
    # from leaking into the selected product. No second cap is fabricated from
    # IOPS times bytes, and the measured ten-device endpoint is never imposed.
    env = {key: "0" for key in (
        "GIDS_STORAGE_TARGET_MIOPS", "GIDS_STORAGE_READ_TARGET_MIOPS", "GIDS_STORAGE_WRITE_TARGET_MIOPS",
        "GIDS_STORAGE_WRITE_MIOPS_PER_SSD", "GIDS_STORAGE_BANDWIDTH_GBPS",
        "GIDS_STORAGE_READ_BANDWIDTH_GBPS", "GIDS_STORAGE_WRITE_BANDWIDTH_GBPS",
        "GIDS_STORAGE_BANDWIDTH_GBPS_PER_SSD", "GIDS_STORAGE_READ_BANDWIDTH_GBPS_PER_SSD",
        "GIDS_STORAGE_WRITE_BANDWIDTH_GBPS_PER_SSD", "GIDS_STORAGE_WRITE_LATENCY",
        "GIDS_STORAGE_JITTER_CYCLES", "GIDS_STORAGE_READ_JITTER_CYCLES", "GIDS_STORAGE_WRITE_JITTER_CYCLES",
        "GIDS_STORAGE_TAIL_EXTRA_CYCLES", "GIDS_STORAGE_READ_TAIL_EXTRA_CYCLES", "GIDS_STORAGE_WRITE_TAIL_EXTRA_CYCLES",
        "GIDS_STORAGE_TAIL_PPM", "GIDS_STORAGE_READ_TAIL_PPM", "GIDS_STORAGE_WRITE_TAIL_PPM")}
    env.update({
        "GIDS_STORAGE_DEVICE_MODEL": "per_device",
        "GIDS_STORAGE_BACKEND_MODEL": "target_ssd_envelope",
        "GIDS_STORAGE_TARGET_PARTITIONS": "1",
        "GIDS_STORAGE_READ_MIOPS_PER_SSD": str(rate),
        "GIDS_STORAGE_TARGET_UNIT_BYTES": str(request_bytes),
        "GIDS_STORAGE_LATENCY": str(cycles), "GIDS_STORAGE_READ_LATENCY": str(cycles),
        "GIDS_STORAGE_CONTROLLERS_PER_SSD": "1",
        "GIDS_STORAGE_CONTROLLER_QUEUE_DEPTH": str(controller_queue_depth),
        "GIDS_STORAGE_TAIL_SEED": "1", "GIDS_STORAGE_BLOCK_SIZE": "512",
        "GIDS_ACTIVE_SSDS": str(ssd_count), "GIDS_DIRECT_IO_REQUEST_BYTES": str(request_bytes),
        "GIDS_STORAGE_PROFILE_ID": profile["profile_id"],
        "GIDS_STORAGE_PROFILE_MEDIA": profile["media_family"],
        "GIDS_STORAGE_PROFILE_LATENCY_SEMANTICS": LATENCY_SEMANTICS,
        "GIDS_STORAGE_PROFILE_REQUEST_BYTES": str(request_bytes),
        "GIDS_STORAGE_PROFILE_READ_ONLY": "1",
    })
    return {"profile_id": profile["profile_id"], "product": profile["product"],
            "media_family": profile["media_family"], "transport": profile["transport"],
            "request_bytes": request_bytes, "operation": operation, "ssd_count": ssd_count,
            "core_clock_mhz": str(core_clock_mhz), "latency_ns": latency_ns, "latency_cycles": cycles,
            "read_miops_per_ssd": float(rate), "target_miops": float(rate * ssd_count),
            "controller_queue_depth": controller_queue_depth, "environment": env,
            "evidence_class": EVIDENCE_CLASS, "latency_semantics": LATENCY_SEMANTICS,
            "rate_basis": point["basis"], "independent_bandwidth_cap": False,
            "scaling_basis": "fixed_per_device_linear_envelope_not_array_observation_fit",
            "profile_path": profile.get("_profile_path", ""),
            "profile_sha256": profile.get("_profile_sha256", ""),
            "sources": profile["sources"], "observations": profile["observations"],
            "limitations": profile["limitations"]}


def clean_profile_environment(inherited: Mapping[str, str]) -> dict[str, str]:
    """Dedicated family runs own all GIDS controls; retain unrelated toolchain env."""
    return {key: value for key, value in inherited.items() if not key.startswith("GIDS_")}


def reject_profile_overrides(extra_env: list[str], resolved: dict[str, Any]) -> None:
    for entry in extra_env:
        if "=" not in entry:
            raise ValueError("extra environment must use KEY=VALUE")
        key = entry.split("=", 1)[0]
        if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", key):
            raise ValueError("invalid environment key")
        if key in resolved["environment"]:
            raise ValueError("profile-owned control cannot be overridden: " + key)
