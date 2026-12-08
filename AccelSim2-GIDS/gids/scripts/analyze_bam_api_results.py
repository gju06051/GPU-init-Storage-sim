#!/usr/bin/env python3
"""Read-only admission and matched comparisons of finalized BaM API campaigns.

This is bounded synthetic mechanism evidence, not BaM application reproduction,
larger-than-HBM validation, or measured hardware calibration. A cancelled parent
campaign is never relabeled PASS. Historical source files may legitimately have
changed after termination: admission binds the frozen plan and raw artifacts,
not today's working tree. No historical result is rewritten.
"""
from __future__ import annotations

import argparse
from collections import Counter
import csv
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import re
import sys

import run_stage1_v2_native_validation as native

SCRIPT = Path(__file__).resolve()
REPO = SCRIPT.parents[3]
DEFAULT_RETIREMENT = REPO / "docs/data/bam_api_campaign_retirement_20260914.json"
CLOCKS_MHZ = {"bam_a100_pcie4": 1410, "h100_pcie5": 1980, "h100_smoke": 1980}
INPUTS = {"bfs": ("row_offsets", "col_indices"), "cc": ("row_offsets", "col_indices"),
          "vector_add": ("values_a", "values_b"), "sequential_read": ("values",),
          "random_read": ("values", "indices")}
CASE_FIELDS = {"workload", "placement", "elements", "vertices", "degree", "seed", "profile",
               "product", "ssds", "cache_mode", "cache_bytes", "hbm_chunk", "storage_arrays"}
OPTIONAL_CASE_FIELDS = {"hbm_budget_bytes", "reserved_hbm_bytes"}
EVIDENCE = "API_FUNCTIONAL_AND_BOUNDED_SYNTHETIC_MECHANISM_NOT_HBM_OUT_OF_CORE"


def digest(value: object) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                     ensure_ascii=False, allow_nan=False).encode()).hexdigest()


def record(path: Path) -> dict:
    path = path.resolve()
    hasher = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            hasher.update(block)
    return {"path": str(path), "sha256": hasher.hexdigest()}


def integer(value: object, field: str) -> int:
    if isinstance(value, bool) or not re.fullmatch(r"[0-9]+", str(value)):
        raise ValueError("invalid nonnegative integer: " + field)
    return int(value)


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def read_json(path: Path) -> dict:
    def unique(pairs):
        result = {}
        for key, value in pairs:
            require(key not in result, "duplicate JSON key: " + key)
            result[key] = value
        return result
    value = json.loads(path.read_text(), object_pairs_hook=unique,
                       parse_constant=lambda value: (_ for _ in ()).throw(ValueError(value)))
    require(isinstance(value, dict), "expected JSON object: " + str(path))
    return value


def checked_artifact(item: dict, expected: Path, boundary: Path) -> Path:
    path = Path(item["path"]).resolve()
    require(path == expected.resolve() and path.is_relative_to(boundary.resolve()),
            "artifact path escapes or disagrees with prepared identity: " + str(path))
    require(record(path)["sha256"] == item.get("sha256"), "artifact hash mismatch: " + str(path))
    return path


def case_key(case: dict) -> str:
    require(CASE_FIELDS <= set(case) <= CASE_FIELDS | OPTIONAL_CASE_FIELDS, "unsupported/missing case fields")
    identity = {key: value for key, value in case.items() if key not in OPTIONAL_CASE_FIELDS or value is not None}
    return f"{case['workload']}_{case['placement']}_v{case['vertices']}_{digest(identity)[:12]}"


def selected_arrays(case: dict) -> list[str]:
    names = INPUTS[case["workload"]]
    if case["storage_arrays"] is not None:
        selected = [] if case["storage_arrays"] == "none" else case["storage_arrays"].split(",")
        require(len(selected) == len(set(selected)) and set(selected) <= set(names),
                "invalid selected storage arrays")
        return sorted(selected)
    require(case["placement"] in ("memory", "storage", "mixed", "reverse_mixed"), "invalid placement")
    primary = names[-1] if case["workload"] in ("bfs", "cc") else names[0]
    return sorted(name for name in names if case["placement"] == "storage" or
                  (case["placement"] == "mixed" and name == primary) or
                  (case["placement"] == "reverse_mixed" and name != primary))


def retired_keys(retirement: Path | None, campaign: Path, prepared: dict, report: dict) -> tuple[set, dict | None]:
    failed = {run["key"] for run in report["runs"] if run["status"] != "PASS"}
    if not failed:
        require(report["status"] == "PASS" and report["errors"] == [], "non-PASS parent without admitted cancellation")
        return set(), None
    require(retirement is not None, "non-PASS rows require explicit, hash-bound retirement evidence")
    value = read_json(retirement)
    require(value.get("supervisor_status") == "CANCELLED" and value.get("hardware_mse") is None,
            "invalid retirement status or hardware claim")
    # Retirement paths are portable, relative to this repository. Only the two
    # immutable parent artifacts are needed, not transient supervisor state.
    artifacts = {Path(item["path"]).name: item for item in value["artifacts"]}
    for filename in ("prepared.json", "report.json"):
        item = artifacts[filename]
        expected = campaign / filename
        require((REPO / item["path"]).resolve() == expected.resolve(), "retirement campaign identity mismatch")
        require(item["sha256"] == record(expected)["sha256"], "retirement artifact hash mismatch: " + filename)
    cancelled = value["cancelled_rows"]
    require(len(cancelled) == len({row["key"] for row in cancelled}), "duplicate cancellation")
    require({row["key"] for row in cancelled} == failed, "retirement does not cover exact failed set")
    originals = {row["key"]: row for row in report["runs"]}
    for row in cancelled:
        require(row.get("evidence_status") == "INTENTIONALLY_CANCELLED_NOT_CLEAN_DRAIN" and
                row["case"] == originals[row["key"]]["case"], "invalid cancellation identity")
    retained = value["retained_rows"]
    passed = {row["key"] for row in report["runs"] if row["status"] == "PASS"}
    require(len(retained) == len(passed) and {row["key"] for row in retained} == passed,
            "retirement retained set mismatch")
    for row in retained:
        require(row["status"] == "PASS", "invalid retirement retained status")
        result_path = campaign / "rows" / row["key"] / "result.json"
        require((REPO / row["result"]["path"]).resolve() == result_path.resolve(), "retired result identity mismatch")
        require(row["result"]["sha256"] == record(result_path)["sha256"], "retired result hash mismatch")
    require(integer(value["original_conditions"], "original_conditions") == len(prepared["rows"]) and
            integer(value["retained_completed_conditions"], "retained") == len(passed) and
            integer(value["intentionally_cancelled_conditions"], "cancelled") == len(failed),
            "retirement count mismatch")
    require(report["status"] == "FAIL" and report["errors"] == ["interrupted_or_dispatch_stopped"],
            "parent has unrelated errors; do not admit a successful subset")
    return failed, record(retirement)


def read_summary(path: Path) -> dict:
    with path.open(newline="") as stream:
        reader = csv.DictReader(stream)
        require(reader.fieldnames is not None and len(reader.fieldnames) == len(set(reader.fieldnames)),
                "missing or duplicate summary columns")
        rows = list(reader)
    require(len(rows) == 1 and None not in rows[0], "expected exactly one well-formed summary row")
    return rows[0]


def admitted_row(run: dict, plan: dict, campaign: Path) -> dict:
    case, key = run["case"], run["key"]
    require(key == case_key(case) == plan["key"] and case == plan["case"], "case identity mismatch: " + key)
    destination = campaign / "rows" / key
    require(Path(plan["destination"]).resolve() == destination.resolve(), "prepared destination mismatch")
    checked_artifact(plan["manifest"], destination / "workload.tsv", campaign)
    require(read_json(destination / "result.json") == run, "row report/result mismatch: " + key)
    require(run["status"] == "PASS" and run["errors"] == [] and run["runner_exit"] == 0,
            "row not cleanly passed: " + key)
    summary_path = checked_artifact(run["summary"], destination / "raw/summary.csv", destination)
    summary = read_summary(summary_path)
    stdout_path = checked_artifact(run["stdout"], Path(summary["stdout"]), destination)
    text = stdout_path.read_text(errors="strict")
    echoes = re.findall(r"^GIDS_API_WORKLOAD_RESULT (\{.*\})$", text, re.M)
    require(len(echoes) == 1 and json.loads(echoes[0]) == run["workload_result"], "workload stdout identity mismatch")
    result = run["workload_result"]
    graph = case["workload"] in ("bfs", "cc")
    identity = {"workload": case["workload"], "placement": "custom" if case["storage_arrays"] is not None else case["placement"],
                "vertices": case["vertices"] if graph else 0, "elements": 0 if graph else case["elements"],
                "requested_degree": case["degree"] if graph else 0, "seed": case["seed"],
                "model_scope": "deterministic_algorithm_proxy"}
    require(all(result.get(name) == expected for name, expected in identity.items()), "workload identity disagreement")
    require(result.get("oracle_ok") is True and result.get("converged") is True, "missing CPU oracle or convergence")
    selected = selected_arrays(case)
    mutable = ("state_current", "state_next") if graph else ("output",)
    require(sorted(result["storage_arrays"]) == selected and
            sorted(result["native_arrays"]) == sorted((set(INPUTS[case["workload"]]) - set(selected)) | set(mutable)),
            "allocation placement disagreement")
    iterations, edges = integer(result["iterations"], "iterations"), integer(result["edges"], "edges")
    require(1 <= iterations <= case["vertices"] if graph else iterations == 1 and edges == 0,
            "invalid algorithm iterations")
    expected_reads = {"row_offsets": iterations * case["vertices"] * 2, "col_indices": iterations * edges} if graph else {
        name: case["elements"] for name in INPUTS[case["workload"]]}
    require(result["logical_reads_by_array"] == expected_reads and
            integer(result["logical_input_reads"], "logical_input_reads") == sum(expected_reads.values()) and
            integer(result["logical_storage_reads"], "logical_storage_reads") == sum(expected_reads[name] for name in selected),
            "logical workload read conservation")
    require(summary["status"] == "OK", "summary not OK")
    for field in ("exit_code", "timed_out", "max_cycle_hit", "summary_recovered_from_logs",
                  "gids_completion_drain_limit_hit", *native.ZERO_FIELDS):
        require(integer(summary.get(field), field) == 0, "incomplete drain: " + field)
    for field in ("final_sim_stats_present", "backend_runtime_stats_present", "gids_runtime_stats_present"):
        require(integer(summary.get(field), field) == 1, "missing final statistics: " + field)
    values = {}
    for short, field in {"cycles": "tot_sim_cycles", "parents": "gids_total_transactions_completed",
                         "storage_reads": "gids_total_storage_read_completions", "cache_hits": "gids_total_hits",
                         "cache_misses": "gids_total_misses"}.items():
        values[short] = integer(summary[field], field)
        require(values[short] == integer(run[short], short), "summary/report metric mismatch: " + short)
    for field in native.PARENT_FIELDS:
        require(integer(summary[field], field) == values["parents"], "parent conservation: " + field)
    for begin, end in (("gids_total_storage_read_requests", "gids_total_storage_read_completions"),
                       ("gids_total_cache_slot_ref_acquires", "gids_total_cache_slot_ref_releases"),
                       ("gids_total_cache_slot_replay_requests", "gids_total_cache_slot_replay_completions"),
                       ("gids_total_dram_cache_requests", "gids_total_dram_cache_native_completions"),
                       ("gids_total_control_memory_requests", "gids_total_control_native_completions")):
        require(integer(summary[begin], begin) == integer(summary[end], end), "request/completion conservation: " + begin)
    require(values["cycles"] > 0 and bool(values["parents"]) == bool(selected), "invalid cycles or native/storage routing")
    busy = integer(summary["gids_total_busy_waits"], "busy_waits")
    require(values["parents"] == values["cache_hits"] + values["cache_misses"] + busy,
            "cache probe outcomes do not conserve parents")
    require(values["storage_reads"] == values["cache_misses"], "read-only primary miss/device request mismatch")
    if case["cache_mode"] == "cache_only" or not selected:
        require(values["storage_reads"] == 0, "unexpected storage IO")
    else:
        require(values["storage_reads"] > 0, "cold storage not exercised")
    modes = re.findall(r"^gids_storage_api\[\d+\]_mode\s*=\s*(\S+)", text, re.M)
    require(modes and set(modes) == {"explicit"}, "explicit storage routing missing")
    clocks = re.findall(r"^-gpgpu_clock_domains\s+([0-9.]+):", text, re.M)
    mhz = CLOCKS_MHZ[case["profile"]]
    require(clocks and all(float(clock) == mhz for clock in clocks), "GPU core clock/profile mismatch")
    # Read the final cumulative physical ledger, not repeated per-kernel sums.
    snapshot = text[text.rfind("GIDS SSD array: "):]
    arrays = re.findall(r"^GIDS SSD array: (.*)$", snapshot, re.M)
    require(len(arrays) == 1, "missing physical SSD array ledger")
    array = dict(re.findall(r"([a-z_]+)=(\S+)", arrays[0]))
    require(array.get("scheduler") == "per_device" and
            all(integer(array.get(name), name) == values["storage_reads"] for name in ("accepted", "completed")) and
            all(integer(array.get(name), name) == 0 for name in ("inflight", "invalid_queue", "nonmonotonic")),
            "physical SSD array not conserved/drained")
    devices = re.findall(r"^GIDS SSD device (\d+): (.*)$", snapshot, re.M)
    require(len(devices) == case["ssds"] and {int(identity) for identity, _ in devices} == set(range(case["ssds"])),
            "physical SSD count disagreement")
    device_reads = device_bytes = 0
    for _, line in devices:
        counters = dict(re.findall(r"([a-z_]+)=(\S+)", line))
        reads = integer(counters["reads"], "device reads")
        transferred = integer(counters["read_bytes"], "device bytes")
        require(transferred == reads * 4096, "physical SSD transfer is not 4 KiB")
        require(all(integer(counters[name], name) == reads for name in ("accepted", "completed")) and
                all(integer(counters[name], name) == 0 for name in ("inflight", "writes", "write_bytes")),
                "physical SSD ledger not drained/read-only")
        device_reads += reads
        device_bytes += transferred
    require(device_reads == values["storage_reads"], "device vs parent storage ledger mismatch")
    bytes_by_array = {"row_offsets": (case["vertices"] + 1) * 8, "col_indices": edges * 8} if graph else {
        name: case["elements"] * 8 for name in INPUTS[case["workload"]]}
    storage_bytes = sum(bytes_by_array[name] for name in selected)
    storage_pages = sum((bytes_by_array[name] + 4095) // 4096 for name in selected)
    parents = values["parents"]
    host_seconds = run["host_seconds"]
    require(not isinstance(host_seconds, bool) and math.isfinite(host_seconds) and host_seconds >= 0,
            "invalid host elapsed time")
    return {"key": key, **case, **values, "clock_mhz": mhz, "simulated_us": values["cycles"] / mhz,
            "host_seconds": host_seconds, "edges": edges, "iterations": iterations,
            "topology_hash": result["topology_hash"], "checksum": result["checksum"],
            "logical_input_reads": result["logical_input_reads"], "logical_storage_reads": result["logical_storage_reads"],
            "busy_coalesced_waits": busy, "resident_hit_fraction": values["cache_hits"] / parents if parents else None,
            "primary_miss_fraction": values["cache_misses"] / parents if parents else None,
            "busy_coalesced_fraction": busy / parents if parents else None,
            "evictions": integer(summary["gids_total_evictions"], "evictions"),
            "ssd_read_bytes": device_bytes, "ssd_transfer_bytes": 4096,
            "storage_arrays": selected, "storage_selection_override": case["storage_arrays"],
            "immutable_dataset_bytes": sum(bytes_by_array.values()),
            "storage_dataset_bytes": storage_bytes, "storage_dataset_pages": storage_pages,
            "storage_dataset_to_cache_ratio": storage_bytes / case["cache_bytes"],
            "storage_page_footprint_to_cache_ratio": storage_pages * 4096 / case["cache_bytes"],
            "dataset_fits_cache": storage_pages * 4096 <= case["cache_bytes"],
            "hardware_mse": None, "larger_than_hbm_validated": False}


def comparisons(rows: list[dict], dimension: str, baseline: object, variants: tuple) -> list[dict]:
    """Match every other planned parameter and the deterministic input identity."""
    groups = {}
    identity_fields = sorted((CASE_FIELDS | OPTIONAL_CASE_FIELDS) - {dimension})
    for row in rows:
        identity = {name: row.get("storage_selection_override") if name == "storage_arrays" else row.get(name)
                    for name in identity_fields}
        key = digest(identity)
        group = groups.setdefault(key, {})
        require(row[dimension] not in group, "ambiguous matched comparison")
        group[row[dimension]] = row
    output = []
    for group in groups.values():
        if baseline not in group:
            continue
        base = group[baseline]
        for variant in variants:
            if variant not in group:
                continue
            row = group[variant]
            invariant = ("topology_hash", "edges")
            if dimension != "workload":
                invariant += ("iterations", "logical_input_reads", "checksum")
            require(all(base[name] == row[name] for name in invariant), "matched workload signature disagreement")
            output.append({"dimension": dimension, "baseline": baseline, "variant": variant,
                           "baseline_key": base["key"], "variant_key": row["key"],
                           "workload": base["workload"], "profile": base["profile"],
                           "product": base["product"], "vertices": base["vertices"], "degree": base["degree"],
                           "placement": base["placement"], "cache_mode": base["cache_mode"], "ssds": base["ssds"],
                           "baseline_cycles": base["cycles"], "variant_cycles": row["cycles"],
                           "baseline_us": base["simulated_us"], "variant_us": row["simulated_us"],
                           "speedup_baseline_over_variant": base["simulated_us"] / row["simulated_us"],
                           "variant_time_change_percent": (row["simulated_us"] / base["simulated_us"] - 1) * 100,
                           "baseline_storage_reads": base["storage_reads"], "variant_storage_reads": row["storage_reads"],
                           "identical_cycles": base["cycles"] == row["cycles"],
                           "identical_logical_work_signature": all(base[name] == row[name] for name in
                               ("iterations", "logical_input_reads")),
                           "identical_parent_io_signature": all(base[name] == row[name] for name in
                               ("parents", "storage_reads", "cache_hits", "cache_misses", "busy_coalesced_waits"))})
    return sorted(output, key=lambda row: (row["baseline_key"], str(row["variant"])))


def analyze(campaign: Path, retirement: Path | None = None) -> dict:
    campaign = campaign.resolve()
    report, prepared = read_json(campaign / "report.json"), read_json(campaign / "prepared.json")
    require(digest({key: value for key, value in prepared.items() if key != "digest"}) == prepared["digest"],
            "prepared digest mismatch")
    require(report.get("prepared_digest") == prepared["digest"], "report/prepared digest mismatch")
    require(report.get("hardware_mse") is None and prepared.get("hardware_mse") is None and
            report.get("paper_dataset_reproduction") is False, "unsupported hardware or paper reproduction claim")
    require(report.get("active") == [] and report.get("queued") == 0 and report.get("finished_utc"),
            "campaign is not finalized")
    plans = {row["key"]: row for row in prepared["rows"]}
    require(len(plans) == len(prepared["rows"]), "duplicate prepared row")
    runs = report["runs"]
    require(len(runs) == len({run["key"] for run in runs}) and {run["key"] for run in runs} == set(plans),
            "report/prepared row set mismatch")
    require(integer(report["total"], "total") == integer(report["completed"], "completed") == len(runs),
            "parent report count mismatch")
    for run in runs:
        require(run["status"] in ("PASS", "FAIL") and run["case"] == plans[run["key"]]["case"] and
                run["key"] == case_key(run["case"]), "invalid terminal run identity")
    cancelled, retirement_record = retired_keys(retirement, campaign, prepared, report)
    rows = [admitted_row(run, plans[run["key"]], campaign) for run in runs if run["key"] not in cancelled]
    require(rows, "no admissible completed rows")
    tables = {
        "ssd_scaling": comparisons(rows, "ssds", 1, (2,)),
        "cache_cold_vs_prepopulated": comparisons(rows, "cache_mode", "cold", ("cache_only",)),
        "dma_fill_transfer_granularity": comparisons(rows, "hbm_chunk", 64, (32, 128)),
        "placements": comparisons(rows, "placement", "memory", ("mixed", "reverse_mixed", "storage")),
        "gpu_profiles": comparisons(rows, "profile", "bam_a100_pcie4", ("h100_pcie5",)),
        "bfs_vs_cc_shared_proxy": comparisons(rows, "workload", "bfs", ("cc",)),
    }
    shared = tables["bfs_vs_cc_shared_proxy"]
    limitations = [
        "No matching hardware measurements: hardware_mse=null; no accuracy or paper reproduction claim.",
        "BFS/CC use the same synchronous full-edge-scan pull relaxation kernel, not independent BaM frontier implementations.",
        "CPU output oracles establish functionality, not instruction-trace or hardware timing equivalence.",
        "cache_only means prepopulated GIDS data pages; native L2 is not asserted warm and preparation is untimed.",
        "Storage allocation placement covers immutable inputs only; mutable graph state/output remain native HBM.",
        "GPU elapsed time uses core cycles/core MHz; cross-GPU cycle counts alone are not speedups.",
        "One deterministic timing observation per condition; no statistical confidence interval is inferred.",
        "A100/H100 timing differences include GPU topology/control partition mapping, not only HBM bandwidth.",
        "The 32/64/128 B knob changes DMA fill native request granularity, not storage API replay width (32 B).",
        "Native control traffic is a timing sidecar issuing into the DRAM path, not a complete replay of BaM control instructions through GPU SM/L1/L2.",
    ]
    if all(row["dataset_fits_cache"] for row in rows):
        limitations.append("All admitted storage page footprints fit the fixed fixture cache: SSD sensitivity measures cold-fill overhead, not steady-state out-of-core scaling.")
    return {"schema_version": 1, "analysis_status": "ADMITTED_COMPLETED_SUBSET" if cancelled else "ADMITTED_COMPLETED_CAMPAIGN",
            "historical_campaign_status": report["status"], "evidence_class": EVIDENCE,
            "hardware_mse": None, "paper_dataset_reproduction": False, "larger_than_hbm_validated": False,
            "counts": {"planned": len(plans), "admitted_pass": len(rows), "intentionally_cancelled": len(cancelled),
                       "cancelled_not_clean_drain": len(cancelled)},
            "excluded_cancelled_keys": sorted(cancelled),
            "sources": {"prepared": record(campaign / "prepared.json"), "report": record(campaign / "report.json"),
                        "retirement": retirement_record, "prepared_digest": prepared["digest"]},
            "historical_input_identity_policy": "Frozen prepared identities retained; finalized raw artifact hashes verified. Current source hashes are not substituted for historical inputs.",
            "metric_definitions": {"simulated_us": "total cumulative GPU core cycles / core MHz",
                "resident_hit_fraction": "resident cache hit parents / all GIDS parents",
                "primary_miss_fraction": "new page-fill miss parents / all GIDS parents",
                "busy_coalesced_fraction": "parents joining an in-flight page fill / all GIDS parents; not additional SSD IO",
                "outcomes": "parents = resident hits + primary page misses + busy coalesced waits",
                "ssd_read_bytes": "physical completed SSD reads * 4096; not scalar logical read bytes",
                "storage_dataset_pages": "sum of individually page-rounded immutable storage arrays",
                "host_seconds": "wall time of each runner (includes initialization), not simulated application time"},
            "aggregate": {"all_storage_footprints_fit_cache": all(row["dataset_fits_cache"] for row in rows),
                "maximum_immutable_dataset_bytes": max(row["immutable_dataset_bytes"] for row in rows),
                "maximum_storage_dataset_pages": max(row["storage_dataset_pages"] for row in rows),
                "maximum_storage_to_cache_ratio": max(row["storage_dataset_to_cache_ratio"] for row in rows),
                "evictions_total": sum(row["evictions"] for row in rows),
                "matched_bfs_cc_pairs": len(shared),
                "bfs_cc_identical_cycle_pairs": sum(row["identical_cycles"] for row in shared),
                "bfs_cc_identical_parent_io_pairs": sum(row["identical_parent_io_signature"] for row in shared),
                "profile_counts": dict(Counter(row["profile"] for row in rows))},
            "limitations": limitations, "rows": sorted(rows, key=lambda row: row["key"]), "comparisons": tables}


def write_analysis(value: dict, out: Path, campaign: Path) -> None:
    out = out.resolve()
    require(not out.exists(), "output already exists; preserve evidence and choose a fresh directory")
    require(not out.is_relative_to(campaign.resolve()), "analysis output must not modify the historical campaign")
    out.mkdir(parents=True)
    value = dict(value, analyzed_utc=datetime.now(timezone.utc).isoformat())
    (out / "summary.json").write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n")
    for name, rows in {"rows": value["rows"], **value["comparisons"]}.items():
        with (out / (name + ".csv")).open("w", newline="") as stream:
            if not rows:
                stream.write("no_matched_pairs\n")
                continue
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows({key: json.dumps(item) if isinstance(item, (dict, list)) else item
                              for key, item in row.items()} for row in rows)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--campaign-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--retirement-file", type=Path,
                        help="Hash-bound intentional-cancellation record (auto for the historical Sep 13 campaign)")
    args = parser.parse_args()
    retirement = args.retirement_file
    if retirement is None and args.campaign_dir.resolve().name == "bam_api_graph_20260913":
        retirement = DEFAULT_RETIREMENT
    try:
        require(not args.out_dir.exists(), "output already exists; choose a fresh directory")
        result = analyze(args.campaign_dir, retirement)
        write_analysis(result, args.out_dir, args.campaign_dir)
        print(json.dumps({"analysis_status": result["analysis_status"], **result["counts"],
                          "hardware_mse": None, "summary": str(args.out_dir.resolve() / "summary.json")}))
    except (OSError, ValueError, KeyError, TypeError) as exc:
        parser.error(str(exc))
    return 0


if __name__ == "__main__":
    sys.exit(main())
