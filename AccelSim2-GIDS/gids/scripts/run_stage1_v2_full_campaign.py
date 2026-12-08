#!/usr/bin/env python3
"""Frozen full262144 v2 queue; launch `run` with launch_stage1_campaign.py.

Only orchestration is new: canonical review planning, row execution and strict
analysis are reused without changing their model or bounded-review evidence.
No wall timeout, resume, retry, binary rebuild or existing-job management.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import resource
import signal
import subprocess
import sys
import time
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from pathlib import Path

import run_stage1_v2_review as review
from launch_stage1_campaign import atomic_json, utc_now
from stage1_host_telemetry import snapshot

SCRIPT = Path(__file__).resolve()
SUITES = {"scaling": 42, "feature_ablation": 16, "relief": 14}
EXPECTED_ROWS = sum(SUITES.values())
REQUESTS = 262144
ANALYZER = SCRIPT.with_name("analyze_stage1_v2_review.py")


def dispatch_key(item):
    """Start both product families plus a three-way/feature/resource contrast."""
    row = item["plan_row"]
    initial = [
        ("scaling", "native_full", "bam_a100_pcie4", "bam_optane_512b_read", 10, "cache_api_only", "baseline"),
        ("scaling", "native_full", "bam_a100_pcie4", "bam_optane_512b_read", 10, "direct_raw", "baseline"),
        ("scaling", "native_full", "bam_a100_pcie4", "bam_optane_512b_read", 10, "full_cold_storage", "baseline"),
        ("relief", "native_full", "bam_a100_pcie4", "bam_optane_512b_read", 10, "full_cold_storage", "pcie_bw_double"),
        ("feature_ablation", "atomic_off", "bam_a100_pcie4", "bam_optane_512b_read", 10, "full_cold_storage", "baseline"),
        ("scaling", "native_full", "h100_pcie5", "bam_optane_512b_read", 10, "full_cold_storage", "baseline"),
        ("scaling", "native_full", "bam_a100_pcie4", "bam_samsung_4kb_read", 2, "full_cold_storage", "baseline"),
        ("scaling", "native_full", "h100_pcie5", "bam_samsung_4kb_read", 2, "full_cold_storage", "baseline"),
    ]
    key = (item["kind"], item["feature"], row["profile"], row["product"],
           row["ssd_count"], row["mode"], row["variation"])
    focus = (row["profile"] == "bam_a100_pcie4"
             and row["product"] == "bam_optane_512b_read" and row["ssd_count"] == 10)
    order = {"reference": 0, "pcie_bw_double": 1, "hbm_buswidth_double": 2,
             "control_admission_4096": 3, "sq_depth_4096": 4,
             "cq_depth_4096": 5, "cid_count_4096": 6}
    return (initial.index(key) if key in initial else len(initial),
            not focus, row["product"], -row["ssd_count"],
            {"relief": 0, "scaling": 1, "feature_ablation": 2}[item["kind"]],
            order.get(row["variation"], 0), row["profile"], item["review_id"])


def capture_campaign_inputs(out, rows):
    first = rows[0]
    manifest = review.v2.read_frozen(Path(first["manifest"]))
    value = review.capture_inputs(manifest, Path(first["manifest"]))
    extras = {SCRIPT, ANALYZER, SCRIPT.with_name("analyze_stage1_ssd_scaling.py"),
              SCRIPT.with_name("launch_stage1_campaign.py"),
              SCRIPT.with_name("stage1_host_telemetry.py")}
    for suite in SUITES:
        extras.add(out / "campaigns" / suite / "plan.json")
    for item in rows:
        path = Path(item["manifest"])
        extras.update((path, path.with_suffix(".lock.json")))
    value["orchestration_and_plan_files"] = [review.scaling.file_record(path)
                                               for path in sorted(extras)]
    value["execution_environment"] = {
        name: os.environ.get(name) for name in
        ("PATH", "PYTHONPATH", "PYTHONHOME", "LD_PRELOAD", "ASAN_OPTIONS", "UBSAN_OPTIONS")}
    return value


def canonical_rows(out):
    spec, parent, base = review.load_inputs()
    rows = []
    for suite, count in SUITES.items():
        path = out / "campaigns" / suite
        plan = json.loads((path / "plan.json").read_text())
        selection = {"suite": suite, "include_4096_pilot": False,
                     "include_ssd16": False, "full": True, "profiles": None,
                     "products": None, "counts": None}
        expected = review.build_plan(spec, parent, base, path, **selection)
        if (plan["selection"] != selection or plan["rows"] != expected
                or plan["expected_rows"] != count or len(expected) != count
                or plan["manifest_digest"] != review.v2.digest(spec)
                or plan["timeout_seconds"] != 0
                or plan["manifest"] != str(review.DEFAULT_MANIFEST)):
            raise ValueError("canonical full plan mismatch: " + suite)
        rows.extend(expected)
    if len(rows) != EXPECTED_ROWS or len({row["review_id"] for row in rows}) != EXPECTED_ROWS:
        raise ValueError("full campaign row count/identity mismatch")
    for item in rows:
        row, window = item["plan_row"], item["workload_window"]
        if (item["requests"] != REQUESTS or row["logical_requests"] != REQUESTS
                or row["total_queue_pairs"] != 128 or row["queue_depth_per_qp"] != 1024
                or window["series"] != "full" or window["cache_capacity_bytes"] != 1073741824
                or window["logical_universe_requests"] != REQUESTS
                or item["feature_environment"]["GIDS_CONTROL_LAYOUT_RESERVE_DEPTH"] != "4096"):
            raise ValueError("full workload geometry mismatch: " + item["review_id"])
    return rows


def prepare(out, jobs):
    if type(jobs) is not int or not 1 <= jobs <= 8:
        raise ValueError("jobs must be between1 and8")
    out = Path(out).resolve()
    out.mkdir(parents=True, exist_ok=False)
    for suite in SUITES:
        command = [sys.executable, str(Path(review.__file__).resolve()), "--full",
                   "--suite", suite, "--out-dir", str(out / "campaigns" / suite), "--dry-run"]
        with (out / (suite + ".prepare.log")).open("x") as log:
            subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=True)
    rows = canonical_rows(out)
    payload = {"schema_version": 1, "out_dir": str(out), "prepared_at": utc_now(),
               "jobs": jobs, "expected_rows": EXPECTED_ROWS, "requests_per_row": REQUESTS,
               "suite_counts": SUITES, "timeout_seconds": 0, "rows": rows,
               "dispatch_order": [row["review_id"] for row in sorted(rows, key=dispatch_key)],
               "inputs": capture_campaign_inputs(out, rows)}
    prepared = {"payload": payload, "digest": review.v2.digest(payload)}
    review.v2.write_immutable(out / "prepared.json", prepared)
    atomic_json(out / "status.json", {"state": "PREPARED_NOT_EXECUTED", "jobs": jobs,
                                      "expected_rows": EXPECTED_ROWS, "hardware_mse": None,
                                      "prepared_digest": prepared["digest"], "updated_at": utc_now()})
    return prepared


def load_prepared(out):
    out = Path(out).resolve()
    prepared = json.loads((out / "prepared.json").read_text())
    payload = prepared["payload"]
    if prepared["digest"] != review.v2.digest(payload):
        raise ValueError("prepared digest mismatch")
    rows = canonical_rows(out)
    if (payload["out_dir"] != str(out) or payload["rows"] != rows
            or payload["expected_rows"] != EXPECTED_ROWS or payload["suite_counts"] != SUITES
            or payload["requests_per_row"] != REQUESTS or payload["timeout_seconds"] != 0
            or type(payload["jobs"]) is not int or not 1 <= payload["jobs"] <= 8
            or payload["dispatch_order"] != [r["review_id"] for r in sorted(rows, key=dispatch_key)]):
        raise ValueError("prepared full queue mismatch")
    if capture_campaign_inputs(out, rows) != payload["inputs"]:
        raise ValueError("prepared source/binary/config/environment drift")
    return prepared


def full_acceptance(report, expected=EXPECTED_ROWS):
    """Upstream's conservative BOUNDED label is not a full-size or hardware gate."""
    required = {"status", "expected_rows", "valid_rows", "full_size_rows",
                "request_counts_executed", "failures", "missing_rows", "invalid_pairs",
                "hardware_mse", "knee_claim", "startup_ladder", "hardware_accuracy_eligibility",
                "three_way", "feature_effects", "resource_effects"}
    if not isinstance(report, dict) or not required <= report.keys():
        return False
    header = (expected == EXPECTED_ROWS
            and report.get("status") == "VALIDATED_BOUNDED_REVIEW_ONLY"
            and report.get("expected_rows") == expected
            and report.get("valid_rows") == expected and report.get("full_size_rows") == expected
            and report.get("request_counts_executed") == [REQUESTS]
            and report.get("failures") == [] and report.get("missing_rows") == []
            and report.get("invalid_pairs") == []
            and report.get("hardware_mse") is None
            and report.get("knee_claim") is None
            and report.get("startup_ladder") == []
            and report.get("hardware_accuracy_eligibility", {}).get("eligible") is False)
    if not header:
        return False
    try:
        spec, _, _ = review.load_inputs()
        def keyed(rows, fields):
            values = {tuple(row[field] for field in fields): row for row in rows}
            if len(values) != len(rows):
                raise ValueError("duplicate full-size descriptive identity")
            return values
        def positive(value):
            return (type(value) in (int, float) and math.isfinite(value) and value > 0)
        triples = keyed(report["three_way"], ("profile", "product", "ssd_count", "requests"))
        expected_triples = {(profile, product, count, REQUESTS)
                            for profile in spec["profiles"]
                            for product, product_spec in spec["products"].items()
                            for count in product_spec["default_ssd_counts"]}
        if set(triples) != expected_triples:
            return False
        for row in triples.values():
            if row["complete"] is not True or set(row["results"]) != set(spec["modes"]):
                return False
            if any(type(result["cycles"]) is not int or result["cycles"] <= 0
                   or not positive(result["whole_run_miops"])
                   for result in row["results"].values()):
                return False
        features = keyed(report["feature_effects"],
                         ("profile", "product", "ssd_count", "requests", "contrast"))
        expected_features = {(profile, product, product_spec["contrast_ssd_count"], REQUESTS, contrast["id"])
                             for profile in spec["profiles"]
                             for product, product_spec in spec["products"].items()
                             for contrast in spec["feature_contrasts"]}
        if set(features) != expected_features:
            return False
        if any(row["one_flag_changed"] is not True or row["geometry_compatible"] is not True
               or row["claim"] != "isolated_model_feature_effect_at_this_workload"
               or not positive(row["speedup"]) for row in features.values()):
            return False
        resources = keyed(report["resource_effects"],
                          ("profile", "product", "ssd_count", "requests", "factor"))
        factors = {"pcie_bytes_per_core_cycle", "control_queue_depth", "sq_depth", "cq_depth",
                   "cid_count", "native_hbm_buswidth_bytes"}
        expected_resources = {(profile, spec["resource_product"], spec["resource_ssd_count"], REQUESTS, factor)
                              for profile in spec["profiles"] for factor in factors}
        if set(resources) != expected_resources:
            return False
        return all(row["causal_pair_valid"] is True and row["identical_physical_layout"] is True
                   and row["one_resource_changed"] is True and positive(row["whole_run_speedup"])
                   for row in resources.values())
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        return False


def run(out):
    out = Path(out).resolve()
    # The user manager does not inherit shell ulimit; set it in the actual child.
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    prepared = load_prepared(out)
    payload = prepared["payload"]
    rows = payload["rows"]
    for item in rows:
        path = Path(item["out_dir"])
        if path.exists() and any(path.iterdir()):
            raise ValueError("refusing existing row output: " + str(path))
    with (out / "started.json").open("x") as marker:
        json.dump({"pid": os.getpid(), "started_at": utc_now(),
                   "prepared_digest": prepared["digest"]}, marker)
        marker.flush()
        os.fsync(marker.fileno())
    by_id = {item["review_id"]: item for item in rows}
    pending = [by_id[name] for name in payload["dispatch_order"]]
    active, results, blocked = {}, [], []
    stopping = []
    previous_sample, next_sample = None, 0.0
    previous_handlers = {}
    for sig in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP):
        previous_handlers[sig] = signal.signal(sig, lambda number, frame: stopping.append(number))

    def publish(state):
        nonlocal previous_sample, next_sample
        atomic_json(out / "status.json", {
            "state": state, "updated_at": utc_now(), "pid": os.getpid(),
            "prepared_digest": prepared["digest"], "jobs": payload["jobs"],
            "expected_rows": EXPECTED_ROWS, "requests_per_row": REQUESTS,
            "completed_rows": len(results), "pass_rows": sum(r["state"] == "PASS" for r in results),
            "fail_rows": sum(r["state"] != "PASS" for r in results), "queued_rows": len(pending),
            "running": [item["review_id"] for item in active.values()], "blocked_reasons": blocked,
            "stop_signals": stopping, "results": results, "timeout_seconds": 0,
            "hardware_mse": None, "acceptance_status":
                "FULL_SIZE_MECHANISM_ONLY" if state == "FULL_SIZE_MECHANISM_VALIDATED"
                else "INCOMPLETE_OR_INVALID" if state == "INCOMPLETE_OR_INVALID"
                else "NOT_EVALUATED"})
        if time.monotonic() >= next_sample:
            try:
                sample = snapshot([out / "campaigns"], previous_sample)
                atomic_json(out / "host_latest.json", sample)
                with (out / "host_telemetry.jsonl").open("a") as stream:
                    stream.write(json.dumps(sample, allow_nan=False) + "\n")
                previous_sample = sample
            except (OSError, ValueError) as error:
                print(json.dumps({"telemetry_error": str(error)}), flush=True)
            next_sample = time.monotonic() + 60

    try:
        with ThreadPoolExecutor(max_workers=payload["jobs"]) as executor:
            while pending or active:
                while pending and len(active) < payload["jobs"] and not blocked and not stopping:
                    # Also re-read the prepared file: in-memory identity is not
                    # silently replaced if a caller edits a queued campaign.
                    try:
                        if (json.loads((out / "prepared.json").read_text()) != prepared
                                or capture_campaign_inputs(out, rows) != payload["inputs"]):
                            raise ValueError("campaign inputs changed after preparation")
                    except (OSError, ValueError, KeyError) as error:
                        blocked.append(str(error))
                        break
                    item = pending.pop(0)
                    active[executor.submit(review.execute_row, item, review.DEFAULT_MANIFEST, False)] = item
                    print(json.dumps({"event": "dispatch", "review_id": item["review_id"],
                                      "at": utc_now()}), flush=True)
                state = "DRAINING_AFTER_INPUT_DRIFT" if blocked else "STOPPING" if stopping else "RUNNING"
                publish(state)
                if not active:
                    break
                completed, _ = wait(active, timeout=10, return_when=FIRST_COMPLETED)
                for future in completed:
                    item = active.pop(future)
                    try:
                        result = future.result()
                    except Exception as error:
                        result = {"review_id": item["review_id"], "state": "FAIL",
                                  "semantic_errors": [str(error)]}
                    results.append(result)
                    print(json.dumps(result), flush=True)
        publish("EXECUTED_NOT_ANALYZED" if not pending and not stopping and not blocked else "INCOMPLETE")
        # Analyze all canonical rows even after a partial failure: missing rows
        # remain explicit and are never promoted from a progress snapshot.
        command = [sys.executable, str(ANALYZER), "--out", str(out / "analysis.json")]
        for suite in SUITES:
            command.extend(("--campaign", str(out / "campaigns" / suite)))
        with (out / "analysis.log").open("x") as log:
            process = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=False)
        report = json.loads((out / "analysis.json").read_text())
        try:
            unchanged = load_prepared(out) == prepared
        except (OSError, ValueError, KeyError):
            unchanged = False
        passed = (not pending and not blocked and not stopping and unchanged
                  and len(results) == EXPECTED_ROWS and all(r["state"] == "PASS" for r in results)
                  and process.returncode == 0 and full_acceptance(report))
        final_state = "FULL_SIZE_MECHANISM_VALIDATED" if passed else "INCOMPLETE_OR_INVALID"
        atomic_json(out / "completion.json", {
            "state": final_state, "finished_at": utc_now(), "prepared_digest": prepared["digest"],
            "expected_rows": EXPECTED_ROWS, "valid_rows": report.get("valid_rows", 0),
            "full_size_rows": report.get("full_size_rows", 0), "inputs_unchanged": unchanged,
            "analysis": str(out / "analysis.json"), "upstream_status": report.get("status"),
            "hardware_mse": None, "hardware_accuracy_eligible": False,
            "claim": "Full-size mechanism checks only; independent matched hardware measurements still required."})
        publish(final_state)
        return 0 if passed else 1
    finally:
        for sig, handler in previous_handlers.items():
            signal.signal(sig, handler)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "run"))
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--jobs", type=int, choices=range(1, 9), default=8,
                        help="prepare only; run uses the frozen slot count")
    args = parser.parse_args(argv)
    try:
        if args.action == "prepare":
            result = prepare(args.out_dir, args.jobs)
            print(json.dumps({"state": "PREPARED_NOT_EXECUTED", "expected_rows": EXPECTED_ROWS,
                              "jobs": args.jobs, "prepared_digest": result["digest"]}))
            return 0
        return run(args.out_dir)
    except (OSError, ValueError, KeyError, subprocess.SubprocessError) as error:
        print(json.dumps({"state": "COORDINATOR_ERROR", "error": str(error)}), file=sys.stderr, flush=True)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
