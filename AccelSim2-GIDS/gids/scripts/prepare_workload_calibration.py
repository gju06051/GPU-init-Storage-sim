#!/usr/bin/env python3
"""Prepare new-only, unmeasured hardware/simulator pairing templates.

This tool never installs, profiles, generates benchmark data, runs commands, or
touches a storage device. Templates are deliberately unfrozen and unready.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import re
import stat
import sys

from paired_workload_calibration import canonical_digest, read_bundle, validate_plan

REPO = Path(__file__).resolve().parents[3]
CATALOG = REPO / "docs/data/gids_benchmark_candidates_20260914.json"
PROFILES = {
    "a100_gen4": {"gpu_family": "A100", "pcie_generation": 4},
    "h100_gen5": {"gpu_family": "H100", "pcie_generation": 5},
    "custom": {"gpu_family": None, "pcie_generation": None},
}
FIXTURE = "AccelSim2-GIDS/gpu_benchmark/benchmarks/prepare/src/gids_analytics_workloads.cu"


def require_regular_file(path: Path) -> None:
    # Refuse accidental device/FIFO input before parsing or hashing; also do
    # not resolve a user-supplied symlink into a different input silently.
    path = path.absolute()
    if any(parent.is_symlink() for parent in (path, *path.parents)):
        raise ValueError("input symlinks are not accepted: " + str(path))
    if not stat.S_ISREG(path.lstat().st_mode):
        raise ValueError("input must be a regular file: " + str(path))


def artifact(path: Path, role: str) -> dict:
    require_regular_file(path)
    return {"role": role, "path": str(path.resolve()),
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}


def load_catalog(path: Path) -> dict:
    require_regular_file(path)
    catalog = read_bundle(path)
    if not isinstance(catalog, dict):
        raise ValueError("catalog must be an object")
    candidates = catalog.get("candidates")
    if not isinstance(candidates, list) or not candidates or not all(isinstance(c, dict) for c in candidates):
        raise ValueError("catalog must have candidates")
    ids = [c.get("id") for c in candidates]
    if any(not isinstance(cid, str) or not re.fullmatch(r"[a-z][a-z0-9_]*", cid) for cid in ids):
        raise ValueError("invalid candidate id")
    if len(set(ids)) != len(ids) or catalog.get("candidate_count") != len(ids):
        raise ValueError("duplicate candidate or catalog count mismatch")
    return catalog


def intended_path(candidate: dict) -> str | None:
    role = candidate.get("role", "")
    if role == "host_io_control":
        return "host_initiated_gds"
    if role == "external_contender":
        return "external_storage_io"
    if role in ("gpu_foreground", "derived_gpu_operator"):
        return "gids_gpu_initiated"
    # A methodology/distribution/system reference is not an executable I/O
    # adapter. Streaming controls also need an explicit host-vs-GPU choice.
    return None


def metrics(window: str, population: str) -> list[dict]:
    return [
        {"metric_id": "elapsed_ns", "unit": "ns", "window": window, "population": population},
        {"metric_id": "completed_work", "unit": "count", "window": window, "population": population},
    ]


def profile_template(profile: str, native: bool = False) -> dict:
    return {"family": profile, **PROFILES[profile], "gpu_model": None,
            "gpu_memory_bytes": None, "core_clock_mhz": None,
            "storage_device_model": "not_applicable" if native else None,
            "storage_device_count": 0 if native else None,
            "storage_firmware": "not_applicable" if native else None,
            "topology_identity": None}


def candidate_case(candidate: dict, profile: str) -> dict:
    cid = candidate["id"]
    window, population = "declared_complete_workload_roi", cid + "_declared_work_units"
    result = {
        "case_id": cid + "__holdout_template", "candidate_id": cid,
        "split": "holdout", "split_group": cid + "__unbound_dataset",
        "ready_to_run": False,
        "readiness_issues": [
            "Select and review a narrow workload and its physical/simulator adapters",
            "Bind source and dataset artifacts, full-value oracle and exact ROI",
            "Verify matched hardware profile, clocks, storage history and topology",
            "Declare memory budget, cache preparation, units and origin boundaries",
            "Freeze fit/holdout before independent acquisition; this is not an executable row",
            candidate.get("implementation_gap", "adapter_not_selected"),
        ],
        "signature": {
            "workload": {"candidate_id": cid, "semantics_id": None, "version": None},
            "dataset": {"identity": None, "sha256": None, "layout": None},
            "parameters": {"query_or_operation": None, "seed": None, "work_units": None},
            "placement": {"io_path": intended_path(candidate), "arrays": None,
                          "hbm_budget_bytes": None, "reserve_bytes": None},
            "roi": {"name": window, "start": None, "end": None, "population": population},
            "cache": {"preparation": None, "capacity_bytes": None,
                      "page_bytes": None, "warmup_policy": None},
            "profile": profile_template(profile),
            "measurement_protocol": {"version": "paired-v1", "boundary": None,
                                     "profiler_replay_review": None},
        },
        "source_artifacts": [], "metrics": metrics(window, population),
    }
    if intended_path(candidate) is None:
        result["readiness_issues"].append("I/O path unresolved: reference role is not a selected executable adapter")
    return result


def fixture_cases(profile: str) -> list[dict]:
    cases = []
    for op, seed, split in (("filter_reduce", 17, "fit"), ("gather", 29, "holdout")):
        for placement in ("memory", "mixed"):
            native = placement == "memory"
            case = candidate_case({"id": "libcudf_operators", "role": "gpu_foreground"}, profile)
            case.update(case_id=f"analytics_{op}_{placement}", split=split,
                        split_group=f"analytics_{op}_seed{seed}")
            signature = case["signature"]
            signature["workload"] = {"candidate_id": "libcudf_operators",
                "semantics_id": "gids_analytics_numeric_v1_" + op,
                "version": "1", "relationship": "derived_operator_not_libcudf_instruction_replay"}
            signature["dataset"] = {"identity": "deterministic_fixture_reference",
                                    "sha256": None,
                                    "layout": "uint32_selector_uint64_values_v1",
                                    "columns": ({"predicate": "uint32", "measure": "uint64"}
                                                if op == "filter_reduce" else
                                                {"indices": "uint32", "values": "uint64"})}
            signature["parameters"] = {"op": op, "rows": 129, "seed": seed,
                                       "warmup": 0, "repetitions": 1}
            signature["placement"] = {"io_path": "native_gpu_memory" if native else "gids_gpu_initiated",
                                       "arrays": placement, "hbm_budget_bytes": None,
                                       "reserve_bytes": None}
            signature["roi"] = {"name": "one_complete_operator_pipeline", "start": "before_first_kernel",
                                 "end": "after_last_kernel_completed", "population": "one_operator_invocation"}
            signature["cache"] = {"preparation": "must_declare_native_and_software_cache_state",
                                   "capacity_bytes": 0 if native else None,
                                   "page_bytes": 0 if native else 4096, "warmup_policy": "none"}
            signature["profile"] = profile_template(profile, native)
            signature["measurement_protocol"] = {"version": "paired-v1", "boundary": "gpu_operator_pipeline",
                "profiler_replay_review": "no_profiler_replay_in_fixture",
                "simulator_time": "audited_roi_cycles_divided_by_core_clock_not_cuda_event_walltime",
                "hardware_time": "unprofiled_cuda_event_span_per_independent_process"}
            case["metrics"] = metrics("one_complete_operator_pipeline", "one_operator_invocation")
            case["readiness_issues"] = [
                "Capture reference-only artifact and pin source plus dataset roles",
                "Bind exact GPU profile and physical memory/cache budget",
                "Audit simulator ROI cycle extraction and full clean drain",
                "Match hardware event span and simulator interval, including host launch gaps or excluding them on both sides",
                "Collect at least three independent physical runs with raw artifacts",
            ]
            if not native:
                case["readiness_issues"].append(
                    "Physical BaM/GIDS adapter missing: simulator backing on CUDA is not real SSD IO")
            cases.append(case)
    return cases


def plan(cases: list[dict]) -> dict:
    value = {"schema_version": 1, "kind": "paired_workload_calibration_plan",
             "frozen": False, "min_hardware_repeats": 3, "cases": cases}
    validate_plan(value)
    return value


def empty_runs(value: dict, kind: str) -> dict:
    return {"schema_version": 1, "kind": "paired_workload_runs", "run_kind": kind,
            "plan_digest": canonical_digest(value), "runs": []}


def prepare(catalog: dict, profile: str, selected: list[str] | None = None) -> dict[str, dict]:
    if profile not in PROFILES:
        raise ValueError("unknown profile")
    by_id = {c["id"]: c for c in catalog["candidates"]}
    ids = list(by_id) if selected is None else selected
    if not ids or len(set(ids)) != len(ids) or set(ids) - by_id.keys():
        raise ValueError("unknown, empty or duplicate candidate selection")
    candidate_plan = plan([candidate_case(by_id[cid], profile) for cid in ids])
    analytics_plan = plan(fixture_cases(profile))
    matrix = {"schema_version": 1, "status": "PREPARED_NOT_CALIBRATED",
              "candidate_count": len(ids), "hardware_mse": None,
              "candidate_catalog_digest": canonical_digest(catalog), "profile_family": profile,
              "execution_authorized_by_this_file": False,
              "rows": [{"candidate_id": cid, "name": by_id[cid]["name"],
                        "role": by_id[cid]["role"], "intended_io_path": intended_path(by_id[cid]),
                        "physical_adapter": "selection_and_validation_required",
                        "simulator_adapter": "selection_and_validation_required",
                        "full_workload_ready": False,
                        "source_urls": by_id[cid]["source_urls"],
                        "gap": by_id[cid]["implementation_gap"]} for cid in ids],
              "note": "The two local numeric analytics fixtures are derived slices, not implementations of all candidates."}
    return {"candidate_matrix.json": matrix, "plan.template.json": candidate_plan,
            "simulation.template.json": empty_runs(candidate_plan, "simulation"),
            "hardware.template.json": empty_runs(candidate_plan, "hardware"),
            "analytics.plan.template.json": analytics_plan,
            "analytics.simulation.template.json": empty_runs(analytics_plan, "simulation"),
            "analytics.hardware.template.json": empty_runs(analytics_plan, "hardware")}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--catalog", type=Path, default=CATALOG)
    parser.add_argument("--profile", choices=PROFILES, required=True)
    parser.add_argument("--candidates", nargs="+")
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()
    try:
        if args.out_dir.exists() or args.out_dir.is_symlink():
            raise ValueError("output exists; choose a new directory")
        catalog = load_catalog(args.catalog)
        files = prepare(catalog, args.profile, args.candidates)
        files["provenance.json"] = {"schema_version": 1, "preparation_only": True,
            "input_artifacts": [artifact(args.catalog, "candidate_catalog"), artifact(Path(__file__), "preparation_tool")],
            "template_digests": {name: canonical_digest(value) for name, value in files.items()}}
        args.out_dir.mkdir(parents=True, exist_ok=False)
        for name, payload in files.items():
            with (args.out_dir / name).open("x") as stream:
                json.dump(payload, stream, indent=2, sort_keys=True, allow_nan=False)
                stream.write("\n")
        print(f"Prepared {files['candidate_matrix.json']['candidate_count']} candidate contracts and 4 analytics pairing templates: {args.out_dir}")
        print("NOT_READY: unfrozen plans, no measurements, no automatic execution; hardware MSE is null")
        return 0
    except (OSError, ValueError, KeyError, TypeError) as exc:
        print(f"preparation failed: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
