#!/usr/bin/env python3
"""Additive Stage-1 v2 3-way and resource-relief experiments.

Default work is a 256-request plumbing smoke, not calibration acceptance.
Use --full explicitly for the frozen 262144-request shape. Each subgroup
delegates scheduling, budgets, raw artifacts and exact drain to the unchanged
v1 scaling runner through a scoped, content-hashed command adapter. Historical
manifests and results are never rewritten. No wall timeout is imposed.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import subprocess
import sys
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

import run_stage1_ssd_scaling_matrix as scaling
from run_stage1_knee_sweep import digest, read_frozen

DEFAULT_MANIFEST = scaling.INTEGRATION_ROOT / "calibration/stage1_fidelity_v2_manifest.json"
FEATURE_PROFILES = {
    "sidecar_baseline": {
        "GIDS_CACHE_REPLAY_HIERARCHY": "sidecar",
        "GIDS_CONTROL_SHARED_ADDRESSES": "0",
        "GIDS_METADATA_ATOMIC_SERIALIZATION": "0",
        "GIDS_DMA_VISIBILITY": "legacy_post_cq",
        "GIDS_BAM_IO_CONSISTENCY_SECOND_READ": "0",
    },
    "origin_visibility_v2": {
        "GIDS_CACHE_REPLAY_HIERARCHY": "sidecar",
        "GIDS_CONTROL_SHARED_ADDRESSES": "1",
        "GIDS_METADATA_ATOMIC_SERIALIZATION": "1",
        "GIDS_DMA_VISIBILITY": "data_before_cq",
        "GIDS_BAM_IO_CONSISTENCY_SECOND_READ": "0",
    },
    "native_l2_v2": {
        "GIDS_CACHE_REPLAY_HIERARCHY": "native_l2_icnt",
        "GIDS_CONTROL_SHARED_ADDRESSES": "1",
        "GIDS_METADATA_ATOMIC_SERIALIZATION": "1",
        "GIDS_DMA_VISIBILITY": "data_before_cq",
        "GIDS_BAM_IO_CONSISTENCY_SECOND_READ": "0",
    },
    # native_l2_v2 plus every M2 knob at its BaM-faithful value; mirrors
    # run_stage1_v2_native_validation.PROFILE_FLAGS["bam_gpu_side"], whose
    # feature_profile_errors also gates this profile's knob evidence lines.
    "bam_gpu_side": {
        "GIDS_CACHE_REPLAY_HIERARCHY": "native_l2_icnt",
        "GIDS_CONTROL_SHARED_ADDRESSES": "1",
        "GIDS_METADATA_ATOMIC_SERIALIZATION": "1",
        "GIDS_DMA_VISIBILITY": "data_before_cq",
        "GIDS_BAM_IO_CONSISTENCY_SECOND_READ": "0",
        "GIDS_STORAGE_QUEUE_MAPPING": "bam_smid",
        "GIDS_BAM_NANOSLEEP_UNIT": "ns",
        "GIDS_BUSY_POLL_MODEL": "repeat",
        "GIDS_BAM_LOCK_RETRY_READS": "1",
        "GIDS_BAM_PUBLISH_EVENTS": "1",
        "GIDS_BAM_STAT_ATOMICS": "1",
        "GIDS_BAM_CTRL_ROUND_ROBIN": "1",
        "GIDS_BAM_PROBE_GROUPING": "warp_page",
        "GIDS_BAM_PAGE_PIN": "1",
    },
}
# bam_gpu_side plus the M4 anchor knobs at their BaM artifact-log-fitted
# values; mirrors run_stage1_v2_native_validation.PROFILE_FLAGS["bam_artifact_calibrated"].
FEATURE_PROFILES["bam_artifact_calibrated"] = {
    **FEATURE_PROFILES["bam_gpu_side"],
    "GIDS_CONTROL_HIERARCHY": "native_l2_icnt",
    "GIDS_METADATA_ATOMIC_GATE_BYTES": "32",
    "GIDS_METADATA_ATOMIC_UNIT_CYCLES": "1",
    "GIDS_METADATA_ATOMIC_UNIT_HANDOFF": "fifo",
    "GIDS_METADATA_ATOMIC_SINGLE_PHASE": "1",
}


def feature_environment(profile: str) -> dict[str, str]:
    """Typed profiles only: reject misspellings instead of ignoring new flags."""
    if profile not in FEATURE_PROFILES:
        raise ValueError(f"unsupported feature profile: {profile}")
    return dict(FEATURE_PROFILES[profile])


def load_inputs(path: Path = DEFAULT_MANIFEST) -> tuple[dict, dict]:
    path = path.resolve()
    spec = read_frozen(path)
    base_path = scaling.resolve_relative(path, spec["base_manifest"])
    base = read_frozen(base_path)
    if spec["schema_version"] != 2 or digest(base) != spec["base_manifest_digest"]:
        raise ValueError("v2 schema/base digest mismatch")
    if set(spec["profiles"]) != set(base["gpu_profiles"]):
        raise ValueError("A100 reproduction and H100 exploration must remain separate")
    if spec["smoke_logical_requests"] != 256 or spec["full_logical_requests"] != 262144:
        raise ValueError("v2 logical work shape changed")
    if set(spec["modes"]) != scaling.VALID_MODES:
        raise ValueError("all three path modes are required")
    available_relief = {row["id"] for row in base["one_factor_ablations"]}
    if not set(spec["relief_variations"]) <= available_relief:
        raise ValueError("unknown resource-relief variation")
    for name, device in spec["device_service_inputs"].items():
        if name not in base["ssd_products"]:
            raise ValueError(f"unknown product template: {name}")
        rate = device["per_ssd_miops"]
        if not isinstance(rate, (float, int)) or not math.isfinite(rate) or rate <= 0:
            raise ValueError(f"invalid per-device service rate: {name}")
        counts = device["ssd_counts"]
        if counts != sorted(set(counts)) or not counts or any(type(n) is not int or n < 1 or n > 128 for n in counts):
            raise ValueError(f"invalid SSD count selection: {name}")
        for key in ("rate_provenance", "latency_provenance", "bandwidth_provenance"):
            if not device.get(key):
                raise ValueError(f"missing {key}: {name}")
    for gpu in base["gpu_profiles"].values():
        gpu["gpgpusim_config"] = str(scaling.resolve_relative(base_path, gpu["gpgpusim_config"]))
    for source in base.get("source_manifests", []):
        source["path"] = str(scaling.resolve_relative(base_path, source["path"]))
    return spec, base


def derived_manifest(spec: dict, base: dict, product: str, count: int) -> dict:
    """Build only from service inputs: observations cannot influence commands."""
    if product not in spec["device_service_inputs"] or count not in spec["device_service_inputs"][product]["ssd_counts"]:
        raise ValueError("product/count selection is outside the frozen v2 inputs")
    value = copy.deepcopy(base)
    value["name"] = "gids-stage1-fidelity-v2-device-inputs"
    for name, device in spec["device_service_inputs"].items():
        target = value["ssd_products"][name]
        target.update(source=device["source"], request_bytes=device["request_bytes"],
                      latency_ns=device["effective_latency_ns"],
                      read_bandwidth_gbps_per_ssd=device["read_bandwidth_gb_s_per_ssd"],
                      read_bandwidth_cap_provenance=device["bandwidth_provenance"])
        target["points"] = [
            {"ssd_count": n, "target_miops": device["per_ssd_miops"] * n,
             "provenance": "linear_projection"} for n in device["ssd_counts"]
        ]
    value["methodology"]["anchor_policy"] = "All v2 points are explicit effective-device service assumptions/projections; system observations are never SSD inputs."
    value["methodology"]["target_semantics"] = "Constant per-device service multiplied by device count; no external system observation clamp."
    value["representative_crossover_point"] = {
        "product": product, "ssd_count": count, "mode": "full_cold_storage"}
    value["one_factor_ablations"] = [row for row in base["one_factor_ablations"]
                                      if row["id"] in spec["relief_variations"]]
    value["v2_service_inputs"] = {
        "device_input_digest": digest(spec["device_service_inputs"]),
        "evidence_class": spec["evidence_class"],
        "per_ssd_miops": spec["device_service_inputs"][product]["per_ssd_miops"],
        "system_observation_dependency": "none",
    }
    return value


def v2_runner_command(row, manifest, manifest_path, row_out_dir,
                      request_scale_divisor, max_cycle, drain_extra_cycle,
                      timeout, feature_profile):
    command = scaling.runner_command(
        row, manifest, manifest_path, row_out_dir, request_scale_divisor,
        max_cycle, drain_extra_cycle, timeout)
    for name, value in sorted(feature_environment(feature_profile).items()):
        command.extend(("--extra-env", f"{name}={value}"))
    return command


def io_ledger(row, summary: dict, expected_requests: int) -> dict:
    """Separate logical work from physical traffic; never relabel physical I/O.

    The current primary comparison deliberately disables optional second reads.
    Nonzero ordering traffic fails closed until per-device ordering attribution
    and its semantic checker are available; it must not be normalized away.
    """
    def integer(name):
        return scaling.strict_nonnegative_integer(summary.get(name), name)
    logical = integer("gids_total_direct_io_completions" if row.mode == "direct_raw" else "gids_total_accesses")
    ordering = integer("gids_total_bam_second_reads")
    physical = integer("gids_total_storage_read_requests")
    completed = integer("gids_total_storage_read_completions")
    if ordering > physical:
        raise ValueError("ordering reads exceed physical reads")
    physical_bytes = sum(scaling.strict_nonnegative_integer(n, "per-device read bytes")
                         for n in str(summary.get("stage1_ssd_device_read_bytes", "")).split(","))
    primary = physical - ordering
    errors = []
    expected_primary = 0 if row.mode == "cache_api_only" else expected_requests
    if logical != expected_requests or primary != expected_primary:
        errors.append("logical_primary_request_count_mismatch")
    if physical != completed or physical != primary + ordering:
        errors.append("physical_read_conservation_mismatch")
    if physical_bytes != physical * row.request_bytes:
        errors.append("physical_read_byte_conservation_mismatch")
    if ordering:
        errors.append("ordering_traffic_not_enabled_in_primary_profiles")
    return {"application_logical_requests": logical, "primary_ssd_reads": primary,
            "ordering_ssd_reads": ordering, "physical_ssd_reads": physical,
            "physical_ssd_read_completions": completed,
            "physical_ssd_read_bytes": physical_bytes,
            "primary_storage_transfer_bytes": expected_primary * row.request_bytes,
            "storage_record_bytes_per_logical_request": row.request_bytes,
            "ordering_enabled": False, "errors": errors}


def validate_runtime(row, summary, feature_profile, expected_requests):
    """Require emitted capability/counter evidence, not just accepted env vars."""
    try:
        from run_stage1_v2_native_validation import feature_profile_errors
        with Path(summary["stdout"]).open("rb") as source:
            source.seek(0, 2)
            source.seek(max(0, source.tell() - 8 * 1024 * 1024))
            stdout = source.read().decode("utf-8", errors="replace")
        return feature_profile_errors(summary, stdout, feature_profile,
                                      expected_requests, row.mode)
    except (ImportError, AttributeError, KeyError, OSError, ValueError) as error:
        return ["missing_v2_runtime_evidence:" + str(error)]


@contextmanager
def native_adapter(feature_profile: str):
    """Scope explicit flags and provenance to v2; never alter v1 source files."""
    environment = feature_environment(feature_profile)
    native_command = scaling.runner_command
    native_capture = scaling.capture_inputs
    native_semantic = scaling.semantic_check
    def command(*args, **kwargs):
        value = native_command(*args, **kwargs)
        for name, setting in sorted(environment.items()):
            value.extend(("--extra-env", f"{name}={setting}"))
        return value
    def capture(*args, **kwargs):
        value = native_capture(*args, **kwargs)
        for path in (Path(__file__).resolve(), scaling.SCRIPT_DIR / "run_stage1_v2_native_validation.py"):
            value["source_files"].append(scaling.file_record(path))
        value["source_files"].sort(key=lambda item: item["path"])
        value["source_digest"] = digest(value["source_files"])
        value["v2_feature_profile"] = feature_profile
        value["v2_feature_environment"] = environment
        return value
    def semantic(row, summary, expected_requests=None):
        expected = row.logical_requests if expected_requests is None else expected_requests
        result = native_semantic(row, summary, expected)
        if result != "ok":
            return result
        try:
            ledger = io_ledger(row, summary, expected)
        except ValueError as error:
            return "v2_io_ledger:" + str(error)
        if ledger["errors"]:
            return "v2_io_ledger:" + ";".join(ledger["errors"])
        runtime = validate_runtime(row, summary, feature_profile, expected)
        return "v2_runtime:" + ";".join(runtime) if runtime else "ok"
    with patch.object(scaling, "runner_command", command), \
            patch.object(scaling, "capture_inputs", capture), \
            patch.object(scaling, "semantic_check", semantic):
        yield


def write_immutable(path: Path, value: dict) -> None:
    payload = json.dumps(value, indent=2) + "\n"
    if path.exists() and path.read_text() != payload:
        raise ValueError(f"refusing to overwrite different experiment input: {path}")
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(payload)


def build_groups(spec, base, out, profiles=None, products=None, counts=None,
                 feature_profiles=None, full=False):
    features = feature_profiles or ["sidecar_baseline", "native_l2_v2"]
    selected_profiles = profiles or set(spec["profiles"])
    selected_products = products or set(spec["device_service_inputs"])
    if not selected_profiles <= set(spec["profiles"]) or not selected_products <= set(spec["device_service_inputs"]):
        raise ValueError("unknown GPU profile/product selection")
    if len(features) != len(set(features)):
        raise ValueError("duplicate feature profiles")
    for feature in features:
        feature_environment(feature)
    known_counts = {n for p in selected_products for n in spec["device_service_inputs"][p]["ssd_counts"]}
    if counts and not counts <= known_counts:
        raise ValueError("unknown SSD count selection")
    divisor = 1 if full else spec["full_logical_requests"] // spec["smoke_logical_requests"]
    groups = []
    for feature in features:
        for profile in spec["profiles"]:
            if profile not in selected_profiles:
                continue
            for product, device in spec["device_service_inputs"].items():
                if product not in selected_products:
                    continue
                for count in device["ssd_counts"]:
                    if counts and count not in counts:
                        continue
                    manifest = derived_manifest(spec, base, product, count)
                    group_id = f"{feature}/{profile}/{product}/ssd{count}"
                    group_out = out / "groups" / group_id
                    path = out / "manifests" / f"{product}_ssd{count}.json"
                    rows = scaling.build_plan(manifest, profiles={profile}, products={product},
                                              counts={count}, campaigns={"ssd_scaling", "one_factor_ablation"})
                    errors = scaling.validate_manifest(manifest, path) + scaling.validate_plan(rows, manifest)
                    if errors:
                        raise ValueError("; ".join(errors))
                    command = [sys.executable, str(Path(__file__).resolve()), "--native-group", feature,
                               "--", "--manifest", str(path), "--profiles", profile,
                               "--products", product, "--counts", str(count),
                               "--campaigns", "ssd_scaling,one_factor_ablation",
                               "--request-scale-divisor", str(divisor), "--timeout", "0",
                               "--out-dir", str(group_out)]
                    groups.append({"group_id": group_id, "feature_profile": feature,
                                   "profile": profile, "product": product, "ssd_count": count,
                                   "manifest": str(path), "manifest_digest": digest(manifest),
                                   "out_dir": str(group_out), "command": command,
                                   "logical_requests_per_row": spec["full_logical_requests"] // divisor,
                                   "expected_rows": len(rows), "expected_row_ids": [r.row_id for r in rows],
                                   "service_input_miops": device["per_ssd_miops"] * count,
                                   "per_ssd_input_miops": device["per_ssd_miops"]})
    if not groups:
        raise ValueError("empty selection")
    return groups


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if argv[:1] == ["--native-group"]:
        if len(argv) < 4 or argv[2] != "--":
            raise ValueError("native group expects FEATURE -- NATIVE_ARGS")
        with native_adapter(argv[1]), patch.object(sys, "argv", [str(scaling.SCRIPT_DIR / "run_stage1_ssd_scaling_matrix.py"), *argv[3:]]):
            return scaling.main()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--profiles", type=scaling.csv_set)
    parser.add_argument("--products", type=scaling.csv_set)
    parser.add_argument("--counts", type=scaling.csv_int_set)
    parser.add_argument("--feature-profiles", type=lambda text: text.split(","),
                        default=["sidecar_baseline", "native_l2_v2"])
    parser.add_argument("--full", action="store_true", help="Explicitly run262144 requests per row; default256 is plumbing smoke")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args(argv)
    try:
        spec, base = load_inputs(args.manifest)
        out = args.out_dir.resolve()
        groups = build_groups(spec, base, out, args.profiles, args.products,
                              args.counts, args.feature_profiles, args.full)
        for group in groups:
            manifest = derived_manifest(spec, base, group["product"], group["ssd_count"])
            path = Path(group["manifest"])
            write_immutable(path, manifest)
            write_immutable(path.with_suffix(".lock.json"), {
                "schema_version": 1, "manifest_digest": digest(manifest),
                "device_input_digest": digest(spec["device_service_inputs"]),
                "system_observation_dependency": "none"})
        index = {"schema_version": 2, "state": "PLANNED_NOT_VALIDATED",
                 "extension": str(args.manifest.resolve()), "extension_digest": digest(spec),
                 "feature_profiles": {name: feature_environment(name) for name in args.feature_profiles},
                 "full_size": args.full, "timeout_seconds": 0,
                 "evidence_class": spec["evidence_class"], "groups": groups,
                 "expected_rows": sum(group["expected_rows"] for group in groups)}
        write_immutable(out / "plan.json", index)
    except (OSError, KeyError, ValueError) as error:
        parser.error(str(error))
    results = []
    for group in groups:
        command = group["command"] + (["--dry-run"] if args.dry_run else []) + (["--resume"] if args.resume else [])
        print(json.dumps({"group": group["group_id"], "command": command}), flush=True)
        result = subprocess.run(command, cwd=scaling.INTEGRATION_ROOT, check=False)
        results.append({"group_id": group["group_id"], "exit_code": result.returncode,
                        "aggregate": str(Path(group["out_dir"]) / "aggregate_summary.csv")})
        (out / "execution.json").write_text(json.dumps({
            "state": "DRY_RUN" if args.dry_run else "EXECUTED_NOT_ACCEPTED",
            "groups": results}, indent=2) + "\n")
    return int(any(row["exit_code"] for row in results))


if __name__ == "__main__":
    raise SystemExit(main())
