#!/usr/bin/env python3
"""Address-stable v2 review: causal features, resource relief and startup ladder.

Default expanded plan: 84 rows, including twelve 1024-request executions.
--suite causal_focus selects twelve A100/Optane10 cold mechanism rows first.
--include-4096-pilot adds three explicit A100/Optane10 larger-work rows.
Full262144 work requires --full and an explicitly non-ladder suite.
No wall timeout is imposed; native workload-sized cycle/drain limits remain.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor, wait, FIRST_COMPLETED
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path

import run_stage1_fidelity_v2 as v2
import run_stage1_ssd_scaling_matrix as scaling

DEFAULT_MANIFEST = scaling.INTEGRATION_ROOT / "calibration/stage1_v2_review_manifest.json"
SUITES = ("expanded", "causal_focus", "remainder", "scaling", "feature_ablation", "relief", "size_ladder", "pilot4096")
FEATURE_KEYS = {"GIDS_CONTROL_SHARED_ADDRESSES", "GIDS_METADATA_ATOMIC_SERIALIZATION",
                "GIDS_DMA_VISIBILITY", "GIDS_CACHE_REPLAY_HIERARCHY"}


def load_inputs(path=DEFAULT_MANIFEST):
    path = Path(path).resolve()
    spec = v2.read_frozen(path)
    parent_path = scaling.resolve_relative(path, spec["parent_manifest"])
    parent, base = v2.load_inputs(parent_path)
    if spec["schema_version"] != 3 or v2.digest(parent) != spec["parent_manifest_digest"]:
        raise ValueError("review schema/parent lock mismatch")
    if spec["profiles"] != parent["profiles"] or spec["modes"] != parent["modes"]:
        raise ValueError("GPU profiles/three-way modes changed")
    if spec["fixed_control_layout_reserve_depth"] != 4096:
        raise ValueError("review physical layout reserve must remain4096")
    if spec["logical_requests"] != {"smoke": 256, "default_ladder": [1024], "optional_pilot": 4096, "full": 262144}:
        raise ValueError("review request ladder changed")
    if spec["cache_window_series"] != {
            "bounded": {"cache_capacity_bytes": 16777216, "logical_universe_requests": 4096},
            "full": {"cache_capacity_bytes": 1073741824, "logical_universe_requests": 262144}}:
        raise ValueError("review fixed cache/window series changed")
    if set(spec["feature_environments"]) != {"native_full", "atomic_off", "dma_off", "native_off", "shared_off_atomic_off"}:
        raise ValueError("unknown/missing feature profile")
    for name, environment in spec["feature_environments"].items():
        if set(environment) != FEATURE_KEYS:
            raise ValueError(f"feature profile fields changed: {name}")
        if environment["GIDS_CONTROL_SHARED_ADDRESSES"] not in {"0", "1"} or environment["GIDS_METADATA_ATOMIC_SERIALIZATION"] not in {"0", "1"}:
            raise ValueError("feature boolean is not explicit")
        if environment["GIDS_DMA_VISIBILITY"] not in {"legacy_post_cq", "data_before_cq"} or environment["GIDS_CACHE_REPLAY_HIERARCHY"] not in {"sidecar", "native_l2_icnt"}:
            raise ValueError("unknown feature capability")
        if environment["GIDS_METADATA_ATOMIC_SERIALIZATION"] == "1" and environment["GIDS_CONTROL_SHARED_ADDRESSES"] != "1":
            raise ValueError("atomic serialization requires shared addresses")
    for contrast in spec["feature_contrasts"]:
        before = spec["feature_environments"][contrast["reference"]]
        after = spec["feature_environments"][contrast["changed"]]
        if {key for key in before if before[key] != after[key]} != {contrast["only_environment_change"]}:
            raise ValueError("feature contrast does not change exactly one valid flag")
    for product, selection in spec["products"].items():
        allowed = parent["device_service_inputs"][product]["ssd_counts"]
        for label in ("default_ssd_counts", "optional_ssd_counts"):
            values = selection[label]
            if values != sorted(set(values)) or not set(values) <= set(allowed):
                raise ValueError("review count selection is not supported by parent product")
        if selection["contrast_ssd_count"] not in selection["default_ssd_counts"]:
            raise ValueError("contrast point is absent from default scaling")
    if spec["products"]["bam_samsung_4kb_read"]["default_ssd_counts"] != [1, 2] or spec["products"]["bam_samsung_4kb_read"]["optional_ssd_counts"]:
        raise ValueError("Samsung count projections require a separate explicit design")
    return spec, parent, base


def feature_environment(spec, feature):
    if feature not in spec["feature_environments"]:
        raise ValueError(f"unsupported review feature: {feature}")
    return dict(spec["feature_environments"][feature],
                GIDS_CONTROL_LAYOUT_RESERVE_DEPTH=str(spec["fixed_control_layout_reserve_depth"]),
                GIDS_BAM_IO_CONSISTENCY_SECOND_READ="0")


def derived_manifest(spec, parent, base, product, count):
    selection = spec["products"][product]
    if count not in selection["default_ssd_counts"] + selection["optional_ssd_counts"]:
        raise ValueError("unsupported review product/count")
    value = v2.derived_manifest(parent, base, product, count)
    value["name"] = "stage1-v2-review-address-stable-device-service"
    value["one_factor_ablations"] = [row for row in value["one_factor_ablations"] if row["id"] in spec["relief_variations"]]
    value["review_geometry"] = {"control_layout_reserve_depth": spec["fixed_control_layout_reserve_depth"],
                                 "logical_capacity_is_separate": True,
                                 "system_observation_dependency": "none"}
    value["review_cache_window_series"] = spec["cache_window_series"]
    return value


def _row_key(kind, feature, row, requests):
    return "__".join((kind, feature, row.profile, row.product, f"ssd{row.ssd_count}",
                       f"n{requests}", row.mode, row.variation))


def build_plan(spec, parent, base, out, suite="expanded", include_4096_pilot=False,
               include_ssd16=False, full=False, profiles=None, products=None,
               counts=None):
    if suite not in SUITES:
        raise ValueError("unknown review suite")
    if full and suite not in {"scaling", "feature_ablation", "relief", "causal_focus"}:
        raise ValueError("--full requires scaling/feature_ablation/relief/causal_focus; a full-size startup ladder is meaningless")
    profiles = set(spec["profiles"]) if profiles is None else set(profiles)
    products = set(spec["products"]) if products is None else set(products)
    counts = None if counts is None else set(counts)
    if not profiles <= set(spec["profiles"]) or not products <= set(spec["products"]):
        raise ValueError("unknown review profile/product")
    known_counts = {n for product in products for n in spec["products"][product]["default_ssd_counts"] +
                    (spec["products"][product]["optional_ssd_counts"] if include_ssd16 else [])}
    if counts and not counts <= known_counts:
        raise ValueError("unknown SSD count; optional16 requires --include-ssd16")
    output = []
    def append(kind, feature, row, requests, manifest):
        if row.profile not in profiles or row.product not in products or (counts and row.ssd_count not in counts):
            return
        if full:
            requests = spec["logical_requests"]["full"]
        series = "full" if full else "bounded"
        window = dict(spec["cache_window_series"][series], series=series)
        distribution = scaling.replicated_round_robin_requests_per_ssd(
            window["logical_universe_requests"], row.total_queue_pairs, row.ssd_count)
        window["locality_pages_per_ssd"] = max(distribution)
        window["replicated_window_bytes"] = window["locality_pages_per_ssd"] * row.ssd_count * row.request_bytes
        if requests > window["logical_universe_requests"] or window["replicated_window_bytes"] > window["cache_capacity_bytes"]:
            raise ValueError("fixed page universe does not fit requested work/cache capacity")
        key = _row_key(kind, feature, row, requests)
        output.append({"review_id": key, "kind": kind, "feature": feature,
                       "requests": requests, "plan_row": asdict(row),
                       "manifest": str(out / "manifests" / f"{row.product}_ssd{row.ssd_count}.json"),
                       "manifest_digest": v2.digest(manifest), "out_dir": str(out / "rows" / key),
                       "workload_window": window,
                       "feature_environment": feature_environment(spec, feature)})
    for profile in spec["profiles"]:
        for product, selection in spec["products"].items():
            selected_counts = selection["default_ssd_counts"] + (selection["optional_ssd_counts"] if include_ssd16 else [])
            for count in selected_counts:
                manifest = derived_manifest(spec, parent, base, product, count)
                errors = scaling.validate_manifest(manifest, DEFAULT_MANIFEST)
                if errors:
                    raise ValueError("; ".join(errors))
                three_way = scaling.build_plan(manifest, profiles={profile}, products={product}, counts={count}, campaigns={"ssd_scaling"})
                for row in three_way:
                    append("scaling", "native_full", row, spec["logical_requests"]["smoke"], manifest)
                if count == selection["contrast_ssd_count"]:
                    cold = next(row for row in three_way if row.mode == "full_cold_storage")
                    for feature in spec["feature_environments"]:
                        if feature != "native_full":
                            append("feature_ablation", feature, cold, spec["logical_requests"]["smoke"], manifest)
                    for requests in spec["logical_requests"]["default_ladder"]:
                        for row in three_way:
                            append("size_ladder", "native_full", row, requests, manifest)
                    if (include_4096_pilot or suite == "pilot4096") and profile == "bam_a100_pcie4" and product == "bam_optane_512b_read":
                        for row in three_way:
                            append("pilot4096", "native_full", row, spec["logical_requests"]["optional_pilot"], manifest)
                if product == spec["resource_product"] and count == spec["resource_ssd_count"]:
                    resources = scaling.build_plan(manifest, profiles={profile}, products={product}, counts={count}, campaigns={"one_factor_ablation"})
                    errors = scaling.validate_plan(resources, manifest)
                    if errors:
                        raise ValueError("; ".join(errors))
                    for row in resources:
                        append("relief", "native_full", row, spec["logical_requests"]["smoke"], manifest)
    def focus(item):
        row = item["plan_row"]
        return row["profile"] == "bam_a100_pcie4" and row["product"] == "bam_optane_512b_read" and row["ssd_count"] == 10 and row["mode"] == "full_cold_storage" and item["kind"] in {"scaling", "feature_ablation", "relief"}
    if suite == "causal_focus":
        output = [item for item in output if focus(item)]
    elif suite == "remainder":
        output = [item for item in output if not focus(item)]
    elif suite != "expanded":
        output = [item for item in output if item["kind"] == suite]
    if not output or len({item["review_id"] for item in output}) != len(output):
        raise ValueError("empty/duplicate review plan")
    # Run short causal checks before potentially slow Samsung/ladder work.
    output.sort(key=lambda item: (not focus(item), item["requests"], item["plan_row"]["product"], item["review_id"]))
    return output


def command_for(item, manifest):
    row = scaling.PlanRow(**item["plan_row"])
    if row.logical_requests % item["requests"] or item["requests"] <= 0:
        raise ValueError("request count must divide the fixed logical producer shape")
    divisor = row.logical_requests // item["requests"]
    budget = scaling.execution_budget(row, divisor, timeout=0)
    command = scaling.runner_command(row, manifest, Path(item["manifest"]), Path(item["out_dir"]),
                                      divisor, budget["max_cycle"], budget["drain_extra_cycle"], 0)
    window = item["workload_window"]
    command[command.index("--gids-cache-capacity") + 1] = str(window["cache_capacity_bytes"])
    for name in ("GIDS_SCADA_LOCALITY_PAGES", "GIDS_STORAGE_PAGES_PER_SSD"):
        indices = [index for index, argument in enumerate(command) if argument.startswith(name + "=")]
        if len(indices) != 1:
            raise ValueError("inherited native command has ambiguous page-window override: " + name)
        command[indices[0]] = name + "=" + str(window["locality_pages_per_ssd"])
    for name, value in sorted(item["feature_environment"].items()):
        command.extend(("--extra-env", f"{name}={value}"))
    return command, budget


def capture_inputs(manifest, path, review_path=DEFAULT_MANIFEST):
    result = scaling.capture_inputs(manifest, path)
    # Record all non-core Python dependencies of planning and the result gate.
    dependencies = (Path(__file__), scaling.SCRIPT_DIR / "stage1_v2_review_validation.py",
                    scaling.SCRIPT_DIR / "run_stage1_fidelity_v2.py",
                    scaling.SCRIPT_DIR / "run_stage1_v2_native_validation.py",
                    scaling.SCRIPT_DIR / "run_stage1_knee_sweep.py")
    sources = {record["path"]: record for record in result["source_files"]}
    sources.update({str(path.resolve()): scaling.file_record(path.resolve()) for path in dependencies})
    result["source_files"] = [sources[key] for key in sorted(sources)]
    result["source_digest"] = v2.digest(result["source_files"])
    spec = v2.read_frozen(Path(review_path))
    parent_path = scaling.resolve_relative(Path(review_path), spec["parent_manifest"])
    parent = v2.read_frozen(parent_path)
    base_path = scaling.resolve_relative(parent_path, parent["base_manifest"])
    configs = {record["path"]: record for record in result["config_files"]}
    for source in (Path(review_path).resolve(), parent_path, base_path):
        for file in (source, source.with_suffix(".lock.json")):
            configs[str(file)] = scaling.file_record(file)
    result["config_files"] = [configs[key] for key in sorted(configs)]
    return result


def semantic_errors(item, summary):
    row = scaling.PlanRow(**item["plan_row"])
    base_gate = scaling.semantic_check(row, summary, item["requests"])
    if base_gate != "ok":
        return [base_gate]
    try:
        from stage1_v2_review_validation import review_feature_errors
        with Path(summary["stdout"]).open("rb") as source:
            source.seek(0, 2)
            source.seek(max(0, source.tell() - 8 * 1024 * 1024))
            stdout = source.read().decode("utf-8", errors="replace")
        errors = v2.io_ledger(row, summary, item["requests"])["errors"]
        errors += review_feature_errors(summary, stdout, item["feature_environment"], item["requests"], row.mode,
                                        expected_logical_depths={"sq": row.sq_depth, "cq": row.cq_depth, "cid": row.cid_count},
                                        expected_page_bytes=row.request_bytes)
        return sorted(set(errors))
    except (ImportError, OSError, ValueError, KeyError, TypeError) as error:
        return ["review_runtime_evidence_missing:" + str(error)]


def execute_row(item, review_path, resume=False):
    row = scaling.PlanRow(**item["plan_row"])
    manifest_path = Path(item["manifest"])
    manifest = v2.read_frozen(manifest_path)
    command, budget = command_for(item, manifest)
    out = Path(item["out_dir"])
    inputs = capture_inputs(manifest, manifest_path, review_path)
    identity = scaling.row_identity(row, manifest, item["requests"], command, inputs)
    provenance_path = out / "provenance.json"
    if out.exists() and any(out.iterdir()):
        if not resume:
            raise ValueError(f"refusing to overwrite row: {out}; select a new output directory or --resume")
        previous = json.loads(provenance_path.read_text())
        if previous.get("identity") != identity or previous.get("identity_digest") != v2.digest(identity):
            raise ValueError("resume input identity differs; preserve old evidence and select a new output directory")
        errors = scaling.verify_row_provenance(provenance_path, row, manifest, item["requests"], command, verify_current_inputs=True)
        summary = scaling.read_first_csv_row(out / "summary.csv")
        summary.update(scaling.extract_per_device_ssd_stats(summary))
        if not errors and not semantic_errors(item, summary):
            return {"review_id": item["review_id"], "state": "PASS", "runner_exit": 0, "reused": True,
                    "semantic_errors": [], "provenance": str(provenance_path), "cycles": int(summary["sim_cycles"])}
        archive = out.parent.parent / "attempts" / (item["review_id"] + "__" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ"))
        archive.parent.mkdir(parents=True, exist_ok=True)
        out.rename(archive)
    out.mkdir(parents=True, exist_ok=True)
    record = {"schema_version": scaling.PROVENANCE_SCHEMA_VERSION, "identity": identity,
              "identity_digest": v2.digest(identity), "state": "running", "git_commit_at_start": scaling.git_revision(),
              "started_at": datetime.now(timezone.utc).isoformat()}
    scaling.write_json(provenance_path, record)
    scaling.write_json(out / "review_row.json", dict(item, command=command, budget=budget))
    with (out / "runner.log").open("w") as log:
        process = subprocess.run(command, cwd=scaling.INTEGRATION_ROOT, stdout=log, stderr=subprocess.STDOUT, check=False)
    summary = scaling.read_first_csv_row(out / "summary.csv")
    summary.update(scaling.extract_per_device_ssd_stats(summary))
    errors = semantic_errors(item, summary)
    artifacts = {}
    for name, value in {"summary": out / "summary.csv", "stdout": summary.get("stdout"),
                         "stderr": summary.get("stderr"), "config": summary.get("gpgpusim_config_run")}.items():
        if value and Path(value).is_file():
            artifacts[name] = scaling.file_record(Path(value))
        else:
            errors.append("missing_result_artifact:" + name)
    try:
        if capture_inputs(manifest, manifest_path, review_path) != inputs:
            errors.append("inputs_changed_during_run")
    except OSError:
        errors.append("inputs_changed_during_run")
    gate = "ok" if not errors else ";".join(errors)
    passed = process.returncode == 0 and gate == "ok"
    record.update(state="complete" if passed else "incomplete", finished_at=datetime.now(timezone.utc).isoformat(),
                  artifacts=artifacts, result={"runner_exit": process.returncode, "status": summary.get("status", ""), "semantic_check": gate})
    scaling.write_json(provenance_path, record)
    result = {"review_id": item["review_id"], "state": "PASS" if passed else "FAIL", "runner_exit": process.returncode,
              "reused": False, "semantic_errors": errors, "provenance": str(provenance_path), "cycles": summary.get("sim_cycles")}
    scaling.write_json(out / "result.json", result)
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--suite", choices=SUITES, default="expanded")
    parser.add_argument("--include-4096-pilot", action="store_true")
    parser.add_argument("--include-ssd16", action="store_true")
    parser.add_argument("--full", action="store_true")
    parser.add_argument("--profiles", type=scaling.csv_set)
    parser.add_argument("--products", type=scaling.csv_set)
    parser.add_argument("--counts", type=scaling.csv_int_set)
    parser.add_argument("--jobs", type=int, choices=range(1, 9), default=1)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args(argv)
    try:
        spec, parent, base = load_inputs(args.manifest)
        out = args.out_dir.resolve()
        selection = {"suite": args.suite, "include_4096_pilot": args.include_4096_pilot, "include_ssd16": args.include_ssd16,
                     "full": args.full, "profiles": sorted(args.profiles) if args.profiles else None,
                     "products": sorted(args.products) if args.products else None, "counts": sorted(args.counts) if args.counts else None}
        rows = build_plan(spec, parent, base, out, **selection)
        for item in rows:
            row = item["plan_row"]
            manifest = derived_manifest(spec, parent, base, row["product"], row["ssd_count"])
            path = Path(item["manifest"])
            v2.write_immutable(path, manifest)
            v2.write_immutable(path.with_suffix(".lock.json"), {"schema_version": 1, "manifest_digest": v2.digest(manifest),
                                                              "review_manifest_digest": v2.digest(spec)})
            command_for(item, manifest)
        plan = {"schema_version": 3, "manifest": str(args.manifest.resolve()), "manifest_digest": v2.digest(spec),
                "evidence_class": spec["evidence_class"], "selection": selection,
                "timeout_seconds": 0, "expected_rows": len(rows), "rows": rows}
        v2.write_immutable(out / "plan.json", plan)
        if args.dry_run:
            print(json.dumps({"state": "DRY_RUN_NOT_EXECUTED", "expected_rows": len(rows), "plan": str(out / "plan.json")}))
            return 0
    except (ValueError, OSError, KeyError) as error:
        parser.error(str(error))
    results, pending, active = [], list(rows), {}
    def status():
        value = {"state": "RUNNING" if pending or active else "EXECUTED_NOT_ANALYZED",
                 "expected_rows": len(rows), "completed_rows": len(results), "pass_rows": sum(r["state"] == "PASS" for r in results),
                 "fail_rows": sum(r["state"] != "PASS" for r in results), "queued_rows": len(pending),
                 "running": [item["review_id"] for item in active.values()], "jobs": args.jobs,
                 "updated_at": datetime.now(timezone.utc).isoformat(), "results": results}
        scaling.write_json(out / "status.json", value)
    with ThreadPoolExecutor(max_workers=args.jobs) as executor:
        while pending or active:
            while pending and len(active) < args.jobs:
                item = pending.pop(0)
                active[executor.submit(execute_row, item, args.manifest.resolve(), args.resume)] = item
            status()
            completed, _ = wait(active, timeout=10, return_when=FIRST_COMPLETED)
            for future in completed:
                item = active.pop(future)
                try:
                    result = future.result()
                except Exception as error:
                    result = {"review_id": item["review_id"], "state": "FAIL", "semantic_errors": [str(error)]}
                results.append(result)
                print(json.dumps(result), flush=True)
            status()
    return int(any(result["state"] != "PASS" for result in results))


if __name__ == "__main__":
    raise SystemExit(main())
