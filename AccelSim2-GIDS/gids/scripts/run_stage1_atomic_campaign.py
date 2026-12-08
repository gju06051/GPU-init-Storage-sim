#!/usr/bin/env python3
"""Frozen atomic wakeup timing/phase campaigns; never hardware calibration.

prepare is new-only; run never resumes/retries/rebuilds. At most32 simulator
processes run concurrently, each pinned to one distinct physical core. Full
traces compare modeled edges; opt-in compact observations compare completion
summaries, never full event ordering. Trace-off rows also gate observer timing.
"""
from __future__ import annotations

import argparse
import copy
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from dataclasses import asdict, replace
import hashlib
import json
import os
from pathlib import Path
import re
import resource
import shutil
import signal
import subprocess
import sys
import time

import compare_summary_equivalence as exact
import run_bam_api_campaign as bam
import run_stage1_control_equivalence as control
import run_stage1_v2_native_validation as native
import run_stage1_v2_review as review
from launch_stage1_campaign import atomic_json, progress_inventory, utc_now

SCRIPT = Path(__file__).resolve()
SCOPE = "BOUNDED_ATOMIC_TIMING_PHASE_AND_HOST_COST_NOT_HARDWARE_CALIBRATION"
COMPACT_SCOPE = "BOUNDED_COMPACT_COMPLETION_SUMMARY_AND_MODELED_COUNTERS_NOT_FULL_EVENT_EQUIVALENCE"
SUCCESS_STATES = frozenset({"BOUNDED_TIMING_EQUIVALENCE_VALIDATED", "BOUNDED_COMPACT_OBSERVATION_VALIDATED"})
TRACE_MODES = ("full", "compact")
COMPACT_SETTINGS = {"GIDS_CONTROL_TRACE_MODE": "compact",
                    "GIDS_CONTROL_TRACE_MAX_BYTES": "67108864",
                    "GIDS_CONTROL_TRACE_MAX_ACTIVE_ENTITIES": "65536"}
PROFILES = ("bam_a100_pcie4", "h100_pcie5")
HOST_FIELDS = frozenset({
    "control_event_scan_cycles", "control_event_scan_visits",
    "control_event_future_skips", "control_event_blocked_warp_skips",
    "control_event_blocked_warp_dormant", "control_event_blocked_warp_wakeups",
    "control_event_issue_wait_skips", "control_kind_scan_visits",
    "control_kind_issue_wait_skips", "metadata_atomic_contentions",
    "control_response_cohort_sleeps", "control_response_cohort_wakeups",
    "control_response_quiet_cycles", "control_response_estimated_checks_avoided",
})
FLAG_FIELDS = frozenset({"control_response_wakeup", "control_phase_trace_enabled"})
HOST_PROGRESS_FIELDS = frozenset({
    "gids_progress_last_wall_seconds", "gids_progress_path",
    "gids_progress_records", "gids_progress_last_record_line",
    "gids_progress_last_sequence", "gids_progress_last_kernel_cycle",
})
# Periodic progress emission follows host wall time. Its last kernel-relative
# sample may include an additional empty end/reset observation (kernel0) at the
# exact same total modeled cycle. Final simulated cycles, final total-progress
# cycle, status/errors/drain, and modeled trace edges remain compared.
NEW_ARCH_FIELDS = frozenset({"metadata_atomic_contended_events",
                             "metadata_atomic_wait_cycles", "control_response_dormant"})
COUNTER_RE = re.compile(r"^(gids_[a-z_]+\[\d+\]_([a-z0-9_]+))\s*=\s*(.*?)\s*$", re.M)
NO_HW = {"hardware_calibration": False, "hardware_mse": None,
         "full_size_acceptance": False}


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                    allow_nan=False).encode()).hexdigest()


def read_json(path):
    def pairs(values):
        result = {}
        for key, value in values:
            if key in result:
                raise ValueError("duplicate JSON key:" + key)
            result[key] = value
        return result
    def invalid(value):
        raise ValueError("nonfinite JSON:" + value)
    return json.loads(Path(path).read_text(), object_pairs_hook=pairs, parse_constant=invalid)


def immutable(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x") as stream:
        json.dump(value, stream, sort_keys=True, indent=2, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())


def physical_cpus(allowed=None, sysroot=Path("/sys/devices/system/cpu")):
    allowed = sorted(os.sched_getaffinity(0) if allowed is None else allowed)
    found = {}
    for cpu in allowed:
        topology = sysroot / f"cpu{cpu}" / "topology"
        identity = ((topology / "physical_package_id").read_text().strip(),
                    (topology / "core_id").read_text().strip())
        found.setdefault(identity, cpu)
    return sorted(found.values())


def selected_cpus(jobs, requested=None):
    if type(jobs) is not int or not 1 <= jobs <= 32:
        raise ValueError("jobs must be1..32 total simulator workers")
    available = physical_cpus()
    cpus = available[:jobs] if requested is None else requested
    if (len(cpus) != jobs or len(set(cpus)) != jobs
            or any(type(cpu) is not int or cpu not in available for cpu in cpus)):
        raise ValueError("need exactly jobs allowed, distinct physical-core CPUs")
    return cpus


def conditions(suite, out):
    if suite not in {"smoke", "pilot", "ladder"}:
        raise ValueError("unknown suite")
    spec, parent, base = review.load_inputs()
    output = []
    sizes = (256,) if suite == "pilot" else (16,) if suite == "smoke" else (256, 1024, 4096)
    products = ("bam_optane_512b_read",) if suite == "pilot" else tuple(spec["products"])
    for profile in PROFILES:
        for product in products:
            manifest = review.derived_manifest(spec, parent, base, product, 1)
            rows = review.scaling.build_plan(manifest, profiles={profile}, products={product},
                    counts={1}, campaigns={"ssd_scaling"},
                    modes={"cache_api_only", "full_cold_storage"})
            for row in rows:
                for requests in sizes:
                    key = f"scada__{profile}__{product}__{row.mode}__n{requests}"
                    item = {
                        "review_id": key, "kind": "atomic_timing", "feature": "native_full",
                        "requests": requests, "plan_row": asdict(row),
                        "manifest": str(out / "manifests" / (product + ".json")),
                        "manifest_digest": review.v2.digest(manifest),
                        "out_dir": "",
                        "workload_window": {
                            "cache_capacity_bytes": 16777216, "logical_universe_requests": 4096,
                            "series": "bounded", "locality_pages_per_ssd": 4096,
                            "replicated_window_bytes": 4096 * row.request_bytes},
                        "feature_environment": review.feature_environment(spec, "native_full"),
                    }
                    output.append({"condition_id": key, "kind": "review", "item": item,
                                   "manifest_content": manifest, "coverage":
                                   "canonical random-record independent producers; address/warp coverage measured from trace"})
    if suite in {"pilot", "smoke"}:
        for profile in PROFILES:
            workloads = ("sequential_read", "random_read") if suite == "pilot" else ("random_read",)
            for workload in workloads:
                for mode in ("cold", "cache_only"):
                    case = bam.Case(workload, "mixed" if workload == "random_read" else "storage",
                                    elements=256, profile=profile, cache_mode=mode,
                                    cache_bytes=16777216)
                    output.append({"condition_id": f"api__{profile}__{workload}__{mode}",
                                   "kind": "api", "case": asdict(case),
                                   "coverage": "contiguous values vs indexed gather; not unmodified BaM"})
            case = replace(native.CASES[-1], capacity_bytes=16777216)
            output.append({"condition_id": f"native__{profile}__mixed_warp",
                           "kind": "native", "case": asdict(case), "profile": profile,
                           "coverage": "existing alternating native/storage lanes in one warp instruction"})
    else:
        # Exactly one admission resource changes; preserve physical address layout.
        for condition in list(output):
            item = condition["item"]
            row = item["plan_row"]
            if (item["requests"] == 1024 and row["product"] == "bam_optane_512b_read"
                    and row["mode"] == "full_cold_storage"):
                alternate = json.loads(json.dumps(condition))
                alternate["condition_id"] += "__control_admission32"
                alternate["admission_depth"] = 32
                alternate["coverage"] = "finite control admission one-factor mechanism sensitivity"
                output.append(alternate)
    return output


def command_for(condition, variant, traced, out, trace_mode="full"):
    if trace_mode not in TRACE_MODES:
        raise ValueError("trace mode must be full or compact")
    raw = out / "raw"
    if condition["kind"] == "review":
        item = dict(condition["item"], out_dir=str(raw))
        command, _ = review.command_for(item, condition["manifest_content"])
    elif condition["kind"] == "api":
        case = bam.Case(**condition["case"])
        command = bam.command_for(case, out, 0)
        # The generated per-row manifest uses the content-derived fixture key.
        control.set_option(command, "--benchmarks", case.key)
    else:
        case = native.Case(**condition["case"])
        command = native.command_for(case, raw, native.PROFILE_FLAGS["native_l2_v2"], 0)
        profiles = read_json(bam.BASE_MANIFEST)["gpu_profiles"]
        profile = profiles[condition["profile"]]
        config = (bam.BASE_MANIFEST.parent / profile["gpgpusim_config"]).resolve()
        for key, value in {"--gpgpusim-config": str(config), "--gids-num-queues": "128",
                            "--queue-limits": "1024", "--gids-target-miops": "1.5",
                            "--gids-target-unit-bytes": "4096"}.items():
            control.set_option(command, key, value)
        control.set_environment(command, "GIDS_CONTROL_LAYOUT_RESERVE_DEPTH", "4096")
    if "admission_depth" in condition:
        control.set_option(command, "--gids-control-queue-depth", str(condition["admission_depth"]))
    # The historical runtime has a known shutdown observer race. Keep its
    # immutable GPU model reference, but do not invoke that obsolete observer.
    control.set_option(command, "--gids-progress", "off" if variant == "pristine" else "on")
    control.set_option(command, "--gids-progress-interval-ms", "5000")
    control.set_option(command, "--timeout", "0")
    control.set_option(command, "--jobs", "1")
    control.set_environment(command, "GIDS_CONTROL_RESPONSE_WAKEUP",
                            "1" if variant == "optimized" else "0")
    if traced and variant != "pristine":
        control.set_environment(command, "GIDS_CONTROL_TRACE_FILE", str(out / "control_trace.jsonl"))
        control.set_environment(command, "GIDS_CONTROL_TRACE_SAMPLE_EVERY", "1")
        control.set_environment(command, "GIDS_CONTROL_TRACE_MAX_RECORDS", "2000000")
        if trace_mode == "compact":
            for key, value in COMPACT_SETTINGS.items():
                control.set_environment(command, key, value)
    return command


def runtime_files(path):
    path = Path(path).absolute()
    if path.name != "libcudart.so" or not path.is_file():
        raise ValueError("runtime must be an existing libcudart.so")
    # Freeze soname siblings as well as their resolved targets.
    return sorted({path.resolve(), *(p.resolve() for p in path.parent.glob("*.so*") if p.is_file())})


def runtime_bindings(runtime, pristine_runtime=None):
    return {str(path.absolute()): str(path.resolve())
            for value in (runtime, pristine_runtime) if value
            for path in Path(value).absolute().parent.glob("*.so*") if path.is_file()}


def input_records(out, rows, runtime, pristine_runtime, pristine_evidence):
    paths = {SCRIPT, Path(sys.executable).resolve(), bam.PROXY, native.BENCHMARK,
             native.MICRO_MANIFEST, bam.PREPARE / "Makefile",
             *runtime_files(runtime)}
    # Root's runtime snapshots retain a historical source archive alongside
    # runtime/gpgpu-sim. Preserve that build-context evidence independently of
    # the current live source hashes (which do not attest the build relation).
    runtime_snapshot = Path(runtime).absolute().parents[2]
    if (runtime_snapshot / "capture.json").is_file():
        if not (runtime_snapshot / "runtime_sources.tar.gz").is_file():
            raise ValueError("instrumented runtime source archive missing")
        paths.update((runtime_snapshot / "capture.json", runtime_snapshot / "runtime_sources.tar.gz"))
    if pristine_runtime:
        paths.update(runtime_files(pristine_runtime))
        if not pristine_evidence:
            raise ValueError("pristine runtime requires separately captured source/build evidence")
        evidence_path = Path(pristine_evidence).resolve()
        paths.add(evidence_path)
        archive = evidence_path.parent / "runtime_sources.tar.gz"
        if not archive.is_file():
            raise ValueError("pristine source archive is missing beside capture evidence")
        paths.add(archive)
    for directory in (SCRIPT.parent, native.FRAMEWORK / "gpu-simulator/gpgpu-sim/src",
                      native.FRAMEWORK / "gpu-simulator/gpgpu-sim/libcuda",
                      bam.PREPARE / "src", native.GIDS / "include"):
        paths.update(p.resolve() for p in directory.rglob("*") if p.is_file()
                     and p.suffix in {".py", ".cc", ".cpp", ".h", ".hpp", ".cu", ".cuh", ".c"})
    paths.update(p.resolve() for p in (native.GIDS / "calibration").glob("*.json"))
    paths.update(p.resolve() for p in (native.GIDS / "configs/accelsim/canonical").glob("*") if p.is_file())
    paths.update(p.resolve() for p in (out / "manifests").glob("*") if p.is_file())
    for row in rows:
        tokens = row["command"]
        paths.add(Path(tokens[tokens.index("--gpgpusim-config") + 1]).resolve())
        paths.add(Path(tokens[tokens.index("--manifest") + 1]).resolve())
    # SCADA executable is selected by canonical manifest; hash every local proxy binary.
    paths.update(p.resolve() for p in (bam.PREPARE / "bin").glob("gids_*") if p.is_file())
    return [review.scaling.file_record(p) for p in sorted(paths)]


def clean_environment(runtime):
    # Explicit execution inputs survive shell -> systemd handoff. Incidental
    # INVOCATION_ID/JOURNAL_STREAM/SHLVL/_ neither affect nor invalidate rows.
    selected = {"PATH", "HOME", "USER", "LANG", "LC_ALL", "LC_CTYPE", "TZ",
                "CUDA_HOME", "CUDA_PATH", "CUDA_INSTALL_PATH", "TMPDIR"}
    environment = {name: os.environ[name] for name in selected if name in os.environ}
    environment.update(GIDS_GPGPU_BUILD=str(Path(runtime).absolute().parent),
                       OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
    return environment


def archive_inputs(out, records):
    """Retain the actual bytes, not just hashes of later editable live files.

    Execution remains fail-closed on live-input drift. This content-addressed
    evidence copy allows a stopped campaign to be audited after development
    continues; it is not an automatic resume or an alternate execution path.
    """
    directory = Path(out) / "input_archive"
    directory.mkdir(exist_ok=False)
    archived = []
    for record in records:
        target = directory / record["sha256"]
        if not target.exists():
            with Path(record["path"]).open("rb") as source, target.open("xb") as destination:
                shutil.copyfileobj(source, destination, 1024 * 1024)
                destination.flush()
                os.fsync(destination.fileno())
        actual = review.scaling.file_record(target)
        if actual["sha256"] != record["sha256"]:
            raise ValueError("input changed during archival:" + record["path"])
        archived.append({"original_path": record["path"], **actual})
    immutable(directory / "index.json", {"schema_version": 1, "files": archived})
    return archived


def prepare(out, runtime, jobs=32, suite="ladder", pristine_runtime=None,
            pristine_evidence=None, cpus=None, min_free_gib=50, min_available_gib=32,
            trace_mode="full", selected_conditions=None):
    out = Path(out).resolve()
    cpus = selected_cpus(jobs, cpus)
    if not 1 <= min_free_gib <= 100000 or not 1 <= min_available_gib <= 100000:
        raise ValueError("memory/disk guards must be positive GiB")
    runtime_files(runtime)
    if pristine_runtime:
        runtime_files(pristine_runtime)
    if trace_mode not in TRACE_MODES:
        raise ValueError("trace mode must be full or compact")
    selected = conditions(suite, out)
    if selected_conditions is not None:
        known = {condition["condition_id"] for condition in selected}
        if (not selected_conditions or len(set(selected_conditions)) != len(selected_conditions)
                or not set(selected_conditions) <= known):
            raise ValueError("empty, duplicate or unknown selected condition")
        selected = [condition for condition in selected if condition["condition_id"] in selected_conditions]
    out.mkdir(parents=True, exist_ok=False)
    rows = []
    for condition in selected:
        if condition["kind"] == "review":
            manifest = Path(condition["item"]["manifest"])
            if not manifest.exists():
                immutable(manifest, condition["manifest_content"])
                immutable(manifest.with_suffix(".lock.json"),
                          {"manifest_digest": review.v2.digest(condition["manifest_content"])})
        for traced in (True, False):
            variants = ("baseline", "optimized", "pristine") if pristine_runtime and traced else ("baseline", "optimized")
            for variant in variants:
                row_id = condition["condition_id"] + ("__trace__" if traced else "__cost__") + variant
                row_out = out / "rows" / row_id
                row_out.mkdir(parents=True)
                if condition["kind"] == "api":
                    case = bam.Case(**condition["case"])
                    import shlex
                    with (row_out / "workload.tsv").open("x") as stream:
                        stream.write("name\tsuite\texpected_class\tworkdir\tcommand\tmain_reason\n")
                        stream.write(case.key + "\tgids-micro\tIrregular\t.\t"
                                     + shlex.join(bam.workload_command(case)) + "\tatomic timing proxy\n")
                rows.append({"row_id": row_id, "condition_id": condition["condition_id"],
                             "variant": variant, "trace_enabled": traced and variant != "pristine",
                             "trace_mode": trace_mode,
                             "stage": "trace" if traced else "cost", "condition": condition,
                             "runtime": str(Path(pristine_runtime if variant == "pristine" else runtime).absolute()),
                             "out_dir": str(row_out),
                             "command": command_for(condition, variant, traced, row_out, trace_mode)})
    payload = {"schema_version": 1, "scope": COMPACT_SCOPE if trace_mode == "compact" else SCOPE,
               "trace_mode": trace_mode, "verify_observation_timing": True,
               "observation_settings": dict(COMPACT_SETTINGS) if trace_mode == "compact" else {},
               "selected_condition_ids": [condition["condition_id"] for condition in selected],
               "out_dir": str(out),
               "created_at": utc_now(), "suite": suite, "jobs": jobs, "cpus": cpus,
               "timeout_seconds": 0, "min_free_gib": min_free_gib,
               "min_available_gib": min_available_gib,
               "runtime": str(Path(runtime).absolute()),
               "pristine_runtime": str(Path(pristine_runtime).absolute()) if pristine_runtime else None,
               "pristine_evidence": str(Path(pristine_evidence).resolve()) if pristine_evidence else None,
               "runtime_bindings": runtime_bindings(runtime, pristine_runtime),
               "conditions": selected, "rows": rows,
               "source_binary_relation": "content identity only; pristine has separate historical source evidence",
               "host_fields_excluded": sorted(HOST_FIELDS | HOST_PROGRESS_FIELDS),
               "parallel_wall_cost": "observational only; concurrent rows are not isolated host-speedup experiments",
               **NO_HW}
    payload["inputs"] = input_records(out, rows, runtime, pristine_runtime, pristine_evidence)
    payload["archived_inputs"] = archive_inputs(out, payload["inputs"])
    payload["execution_environment"] = clean_environment(runtime)
    prepared = {"payload": payload, "digest": digest(payload)}
    immutable(out / "prepared.json", prepared)
    atomic_json(out / "status.json", {"state": "PREPARED_NOT_EXECUTED", "rows": len(rows),
                                     "conditions": len(selected), "jobs": jobs,
                                     "trace_mode": trace_mode, **NO_HW})
    return prepared


def verify_inputs(prepared, *, environment=True):
    payload = prepared["payload"]
    if prepared["digest"] != digest(payload):
        raise ValueError("prepared digest mismatch")
    for record in payload["inputs"]:
        actual = review.scaling.file_record(Path(record["path"]))
        if actual != record:
            raise ValueError("input drift:" + record["path"])
    if "runtime_bindings" in payload and runtime_bindings(
            payload["runtime"], payload["pristine_runtime"]) != payload["runtime_bindings"]:
        raise ValueError("runtime soname/symlink target drift")
    # Workers consume the frozen minimal environment, not the service manager's
    # ambient environment. A different PATH in systemd cannot select new tools.
    if environment and payload["execution_environment"].get("GIDS_GPGPU_BUILD") != str(
            Path(payload["runtime"]).absolute().parent):
        raise ValueError("frozen execution runtime mismatch")


def load_prepared(out, *, verify=True):
    out = Path(out).resolve()
    value = read_json(out / "prepared.json")
    if value["payload"]["out_dir"] != str(out) or value["digest"] != digest(value["payload"]):
        raise ValueError("prepared identity mismatch")
    payload = value["payload"]
    if (type(payload["jobs"]) is not int or not 1 <= payload["jobs"] <= 32
            or payload["timeout_seconds"] != 0 or len(payload["cpus"]) != payload["jobs"]):
        raise ValueError("invalid concurrency/timeout")
    if payload.get("trace_mode", "full") not in TRACE_MODES:
        raise ValueError("unknown prepared observation mode")
    if "trace_mode" in payload:
        if (type(payload.get("verify_observation_timing")) is not bool
                or payload["verify_observation_timing"] is not True
                or any(row.get("trace_mode") != payload["trace_mode"] for row in payload["rows"])
                or payload.get("observation_settings") != (
                    COMPACT_SETTINGS if payload["trace_mode"] == "compact" else {})):
            raise ValueError("invalid frozen observation contract")
    if verify:
        verify_inputs(value)
    return value


def field_suffix(name):
    if "]_" in name:
        return name.split("]_", 1)[1]
    return name.removeprefix("analysis_gids_").removeprefix("gids_total_").removeprefix("gids_")


def host_field(name):
    return field_suffix(name) in HOST_FIELDS or (
        name in HOST_PROGRESS_FIELDS or
        name in exact.DEFAULT_IGNORED_COLUMNS or
        any(name.startswith(prefix) for prefix in exact.DEFAULT_IGNORED_PREFIXES))


def compare_values(left, right, *, pristine=False, observation=False):
    issues, compared, excluded = [], [], []
    keys = set(left) | set(right)
    for key in sorted(keys):
        suffix = field_suffix(key)
        if pristine and key.startswith("gids_progress_"):
            # Only the historical runtime comparison lacks this observer.
            # All ordinary GPU/model totals, queues and waits remain compared.
            excluded.append(key)
            continue
        if (host_field(key) and (not observation or suffix not in HOST_FIELDS)) or suffix in FLAG_FIELDS:
            excluded.append(key)
            continue
        if pristine and suffix in NEW_ARCH_FIELDS:
            # Old runtime cannot attest these new counters; full new/new pair must.
            excluded.append(key)
            continue
        if key not in left or key not in right:
            issues.append("missing_field:" + key)
        elif key == "runner_command":
            if normalize_command(left[key], pristine=pristine, observation=observation) != normalize_command(
                    right[key], pristine=pristine, observation=observation):
                issues.append("changed:" + key)
            compared.append(key)
        elif left[key] != right[key]:
            issues.append("changed:" + key)
            compared.append(key)
        else:
            compared.append(key)
    return {"equal": not issues, "issues": issues, "compared_fields": compared,
            "excluded_fields": excluded}


def normalize_command(value, *, pristine=False, observation=False):
    import shlex
    tokens = shlex.split(value)
    cleaned = []
    index = 0
    # Paths point to separately frozen identical manifests; semantic fields retained.
    path_options = {"--manifest"}
    env_names = {"GIDS_CONTROL_RESPONSE_WAKEUP", "GIDS_CONTROL_TRACE_FILE",
                 "GIDS_CONTROL_TRACE_SAMPLE_EVERY", "GIDS_CONTROL_TRACE_MAX_RECORDS"}
    if pristine or observation:
        env_names.update(COMPACT_SETTINGS)
    while index < len(tokens):
        token = tokens[index]
        if pristine and token == "--gids-progress":
            if index + 1 >= len(tokens) or tokens[index + 1] not in {"on", "off"}:
                raise ValueError("invalid pristine observer setting")
            index += 2
            continue
        if token in path_options:
            if index + 1 >= len(tokens):
                raise ValueError("missing path option")
            cleaned.extend((token, "<frozen-equivalent-manifest>"))
            index += 2
        elif token == "--extra-env" and index + 1 < len(tokens) and tokens[index + 1].split("=", 1)[0] in env_names:
            index += 2
        else:
            cleaned.append(token)
            index += 1
    return exact.canonicalize_runner_command(shlex.join(cleaned))


def final_counters(text, *, cumulative=False):
    counters = {}
    for match in COUNTER_RE.finditer(text):
        if match[1] in counters and not cumulative:
            raise ValueError("duplicate single-kernel counter:" + match[1])
        counters[match[1]] = match[3]
    if not counters:
        raise ValueError("missing final modeled native counters")
    return counters


def api_contention_coverage(counters, variant):
    """The API pilot must actually exercise address contention, not infer it."""
    fields = ("metadata_atomic_contended_events", "metadata_atomic_wait_cycles",
              "control_response_cohort_sleeps")
    totals, errors = {}, []
    for suffix in fields:
        values = [value for key, value in counters.items() if field_suffix(key) == suffix]
        if not values or any(not re.fullmatch(r"\d+", value) for value in values):
            errors.append("missing_contention_coverage_counter:" + suffix)
            continue
        totals[suffix] = sum(map(int, values))
    for suffix in fields[:2]:
        if totals.get(suffix, 0) <= 0:
            errors.append("api_same_address_contention_not_exercised:" + suffix)
    if variant == "optimized" and totals.get("control_response_cohort_sleeps", 0) <= 0:
        errors.append("api_response_wakeup_sleep_not_exercised")
    return totals, errors


def progress_integrity_errors(summary, *, enabled=True):
    """A progress snapshot is diagnostic, but corrupt diagnostics cannot pass.

    Completion/drain still comes from modeled final counters. Even a complete
    end snapshot retains the parser's truthful diagnostic_partial classification.
    """
    errors = []
    expected = {"gids_progress_enabled": "on" if enabled else "off",
                "gids_progress_status": "partial" if enabled else "disabled",
                "gids_progress_errors": "0", "gids_progress_truncated_last_line": "0"}
    if enabled:
        expected.update(gids_progress_last_reason="end", gids_progress_last_signal="0",
                        gids_progress_interrupt_snapshot_present="0",
                        gids_progress_partial="1",
                        gids_progress_evidence_class="diagnostic_partial")
    else:
        expected.update(gids_progress_records="0", gids_progress_path="")
    for field, value in expected.items():
        if summary.get(field) != value:
            errors.append("progress_integrity:" + field)
    if enabled:
        try:
            for field in ("gids_progress_records", "gids_progress_last_sequence", "gids_progress_partitions"):
                if native.integer(summary.get(field), field) <= 0:
                    errors.append("progress_missing_final_observation:" + field)
            if native.integer(summary.get("gids_progress_last_cycle"), "last_progress_cycle") != native.integer(
                    summary.get("tot_sim_cycles"), "tot_sim_cycles"):
                errors.append("progress_final_total_cycle_mismatch")
        except (ValueError, TypeError) as error:
            errors.append("progress_integrity:" + str(error))
    return errors


def trace_capability_errors(counters, expected):
    values = [value for key, value in counters.items() if field_suffix(key) == "control_phase_trace_enabled"]
    if not values or any(value != ("1" if expected else "0") for value in values):
        return ["phase_trace_capability_flag_missing_or_wrong"]
    return []


def observation_header_errors(parsed, mode):
    header = parsed.get("header", {})
    if mode == "full":
        if header.get("schema_version") != 1:
            return ["full_trace_requires_legacy_full_schema"]
    elif mode == "compact":
        if (header.get("schema_version") != 2 or header.get("mode") != "compact"
                or header.get("full_event_equivalence") is not False):
            return ["compact_trace_requires_explicit_summary_schema"]
    else:
        return ["unknown_observation_mode"]
    return []


def validate_row(row, exit_code):
    out = Path(row["out_dir"])
    result = {"row_id": row["row_id"], "condition_id": row["condition_id"],
              "variant": row["variant"], "stage": row["stage"], "status": "FAIL",
              "trace_mode": row.get("trace_mode", "full"),
              "trace_enabled": row["trace_enabled"],
              "errors": [], **NO_HW}
    try:
        if exit_code != 0:
            result["errors"].append("runner_exit:" + str(exit_code))
        summary_path = out / "raw/summary.csv"
        summary = native.read_row(summary_path)
        text = Path(summary["stdout"]).read_text(errors="replace")
        progress_enabled = row["variant"] != "pristine"
        result["errors"].extend(progress_integrity_errors(summary, enabled=progress_enabled))
        condition = row["condition"]
        if condition["kind"] == "review":
            summary.update(review.scaling.extract_per_device_ssd_stats(summary))
            errors = review.semantic_errors(condition["item"], summary)
        elif condition["kind"] == "api":
            errors, _ = bam.validate(bam.Case(**condition["case"]), summary, text,
                                    require_memory_accounting=True)
        else:
            errors = native.validate(native.Case(**condition["case"]), summary, text)["errors"]
        result["errors"].extend(errors)
        counters = final_counters(text, cumulative=condition["kind"] == "api")
        result["counter_snapshot_policy"] = (
            "last cumulative per-key snapshot; BaM API validator gates final drain" if condition["kind"] == "api"
            else "single kernel duplicate keys rejected")
        if row["variant"] != "pristine":
            result["errors"].extend(trace_capability_errors(counters, row["trace_enabled"]))
            selected = {key: value for key, value in counters.items()
                        if field_suffix(key) == "control_response_wakeup"}
            if not selected or any(value != ("1" if row["variant"] == "optimized" else "0")
                                   for value in selected.values()):
                result["errors"].append("wakeup_capability_flag_missing_or_wrong")
            for suffix in NEW_ARCH_FIELDS:
                entries = [value for key, value in counters.items() if field_suffix(key) == suffix]
                if not entries or any(not re.fullmatch(r"\d+", value) for value in entries):
                    result["errors"].append("missing_new_architectural_counter:" + suffix)
                if suffix == "control_response_dormant" and any(value != "0" for value in entries):
                    result["errors"].append("response_cohort_not_drained")
            if condition["kind"] == "api":
                coverage, coverage_errors = api_contention_coverage(counters, row["variant"])
                result["atomic_contention_coverage"] = coverage
                result["errors"].extend(coverage_errors)
        result["summary"] = summary
        result["modeled_counters"] = counters
        result["simulated_cycles"] = summary.get("tot_sim_cycles")
        result["artifacts"] = {"summary": review.scaling.file_record(summary_path)}
        for key in ("stdout", "stderr", "gpgpusim_config_run"):
            result["artifacts"][key] = review.scaling.file_record(Path(summary[key]))
        if progress_enabled:
            # Re-read and hash the finished file rather than trusting stale CSV
            # values produced before a concurrent shutdown writer was done.
            import run_fixed_backend_matrix as fixed
            progress_path = Path(summary["gids_progress_path"])
            progress = fixed.extract_gids_progress_stats(progress_path, enabled="on", interval_ms=5000)
            for key, value in progress.items():
                if summary.get(key) != str(value):
                    result["errors"].append("progress_artifact_summary_mismatch:" + key)
            result["artifacts"]["progress"] = review.scaling.file_record(progress_path)
        if row["trace_enabled"]:
            from analyze_control_phase_trace import parse_trace, summarize_trace
            trace_path = out / "control_trace.jsonl"
            result["phase_trace"] = summarize_trace(parse_trace(trace_path, require_complete=True))
            result["errors"].extend(observation_header_errors(result["phase_trace"], result["trace_mode"]))
            result["artifacts"]["trace"] = review.scaling.file_record(trace_path)
            if result["phase_trace"].get("complete") is not True:
                result["errors"].append("trace_incomplete_or_invalid")
        result["status"] = "PASS" if not result["errors"] else "FAIL"
    except (OSError, ValueError, KeyError, TypeError) as error:
        result["errors"].append("invalid_or_missing_artifact:" + str(error))
    return result


def pair_report(left, right, *, pristine=False, traced=False, observation=False):
    report = {"left": left["row_id"], "right": right["row_id"], "status": "FAIL",
              "full_event_equivalence": False, "compact_summary_equivalence": False,
              "observation_timing_equivalence": False,
              "comparison_kind": "observation_timing" if observation else
                                 "pristine_model_reference" if pristine else "wakeup_equivalence",
              "errors": []}
    if left.get("status") != "PASS" or right.get("status") != "PASS":
        report["errors"].append("pair_requires_two_complete_clean_rows")
        return report
    mode = left.get("trace_mode", "full")
    if mode not in TRACE_MODES or right.get("trace_mode", "full") != mode:
        report["errors"].append("declared_observation_mode_mismatch")
    if observation and (pristine or traced or left.get("condition_id") != right.get("condition_id")
            or left.get("variant") not in {"baseline", "optimized"}
            or left.get("variant") != right.get("variant")
            or left.get("stage") != "trace" or right.get("stage") != "cost"
            or left.get("trace_enabled") is not True or right.get("trace_enabled") is not False):
        report["errors"].append("observer_pair_must_match_same_variant_and_condition")
    for label in ("summary", "modeled_counters"):
        comparison = compare_values(left[label], right[label], pristine=pristine, observation=observation)
        report[label + "_comparison"] = comparison
        report["errors"] += [label + ":" + issue for issue in comparison["issues"]]
    if traced and not pristine:
        from analyze_control_phase_trace import compare_traces
        comparison = compare_traces(Path(left["artifacts"]["trace"]["path"]),
                                     Path(right["artifacts"]["trace"]["path"]),
                                     require_complete=True)
        report["trace_comparison"] = comparison
        if mode == "compact":
            if (comparison.get("status") != "PASS"
                    or comparison.get("complete_compact_summary_equivalence") is not True
                    or comparison.get("full_equivalence_validated") is not False
                    or comparison.get("full_event_equivalence") is not False):
                report["errors"].append("compact_completion_summary_mismatch_or_incomplete")
            else:
                report["compact_summary_equivalence"] = True
            report["evidence_scope"] = COMPACT_SCOPE
        elif comparison.get("status") != "PASS" or comparison.get("full_equivalence_validated") is not True:
            report["errors"].append("modeled_trace_order_mismatch_or_incomplete")
        else:
            report["full_event_equivalence"] = True
    report["status"] = "PASS" if not report["errors"] else "FAIL"
    if observation:
        report["evidence_scope"] = "SAME_VARIANT_OBSERVED_VS_OFF_MODELED_TIMING_AND_HOST_ALGORITHM_COUNTER_PARITY"
        report["observation_timing_equivalence"] = not report["errors"]
    report["wall_seconds_ratio_baseline_over_candidate"] = (
        left["wall_seconds"] / right["wall_seconds"]
        if left.get("wall_seconds", 0) > 0 and right.get("wall_seconds", 0) > 0 else None)
    report["wall_cost_claim"] = "observational_parallel_host_cost_only"
    return report


def cached_pair_report(left, right, *, pristine=False, traced=False, observation=False, cache=None):
    """Reuse only after the caller re-verifies every immutable artifact hash.

    The full result digests bind modeled values, flags, provenance and artifact
    identities. This is in-memory orchestration caching, never resume evidence.
    """
    def calculate():
        try:
            return pair_report(left, right, pristine=pristine, traced=traced, observation=observation)
        except (OSError, ValueError, KeyError, TypeError) as error:
            return {"left": left["row_id"], "right": right["row_id"], "status": "FAIL",
                    "full_event_equivalence": False,
                    "errors": ["invalid_pair_evidence:" + str(error)]}
    if cache is None:
        return calculate()
    key = digest({"left": left, "right": right, "pristine": pristine,
                  "traced": traced, "observation": observation})
    if key not in cache:
        cache[key] = calculate()
    return copy.deepcopy(cache[key])


def analysis_blocks_admission(report):
    """Semantic equality never overrides a global integrity or row failure."""
    return bool(report["issues"] or report["failed_rows"] or
                any(pair["status"] != "PASS" for pair in report["pairs"]))


class TraceStageBarrier:
    """Verify the completed trace stage once before a burst of cost dispatches."""
    def __init__(self, expected_pairs):
        self.expected_pairs = expected_pairs
        self.verified = False

    def check(self, out, pair_cache):
        if self.verified:
            return []
        report = analyze(out, pair_cache=pair_cache)
        if (analysis_blocks_admission(report)
                or len(report["pairs"]) != self.expected_pairs):
            return ["trace_or_pristine_baseline_pair_failed_or_missing"]
        self.verified = True
        return []


def analyze(out, *, publish=True, pair_cache=None):
    prepared = load_prepared(out, verify=False)
    payload = prepared["payload"]
    mode = payload.get("trace_mode", "full")
    require_observation = payload.get("verify_observation_timing", False)
    issues, results, pairs = [], {}, []
    try:
        verify_inputs(prepared, environment=False)
    except (OSError, ValueError) as error:
        issues.append(str(error))
    for row in payload["rows"]:
        path = Path(row["out_dir"]) / "result.json"
        if path.exists():
            result = read_json(path)
            if result.get("row_id") != row["row_id"]:
                issues.append("result_identity_mismatch:" + row["row_id"])
            if "trace_mode" in payload and (result.get("trace_mode") != mode
                    or result.get("trace_enabled") is not row["trace_enabled"]):
                issues.append("result_observation_contract_mismatch:" + row["row_id"])
            results[row["row_id"]] = result
            for record in result.get("artifacts", {}).values():
                try:
                    actual = review.scaling.file_record(Path(record["path"]))
                except (OSError, ValueError) as error:
                    issues.append("result_artifact_unreadable:" + record["path"] + ":" + str(error))
                    continue
                if actual != record:
                    issues.append("result_artifact_drift:" + record["path"])
    # Hash verification stays unconditional. A drifted input/artifact cannot
    # borrow a previously passing pair report, even if result.json is unchanged.
    verified_cache = pair_cache if not issues else None
    for condition in payload["conditions"]:
        for stage in ("trace", "cost"):
            prefix = condition["condition_id"] + "__" + stage + "__"
            baseline, optimized = results.get(prefix + "baseline"), results.get(prefix + "optimized")
            if baseline and optimized:
                pairs.append(cached_pair_report(baseline, optimized, traced=stage == "trace",
                                                cache=verified_cache))
            if stage == "trace" and payload["pristine_runtime"]:
                pristine = results.get(prefix + "pristine")
                if pristine and baseline:
                    pairs.append(cached_pair_report(pristine, baseline, pristine=True,
                                                    cache=verified_cache))
        if require_observation:
            for variant in ("baseline", "optimized"):
                observed = results.get(condition["condition_id"] + "__trace__" + variant)
                unobserved = results.get(condition["condition_id"] + "__cost__" + variant)
                if observed and unobserved:
                    pairs.append(cached_pair_report(observed, unobserved, observation=True,
                                                    cache=verified_cache))
    expected_pairs = len(payload["conditions"]) * (
        (3 if payload["pristine_runtime"] else 2) + (2 if require_observation else 0))
    failed = [r["row_id"] for r in results.values() if r.get("status") != "PASS"]
    invalid_pairs = [pair for pair in pairs if pair["status"] != "PASS"]
    complete = len(results) == len(payload["rows"]) and len(pairs) == expected_pairs
    status = ("FAIL" if issues or failed or invalid_pairs else
              ("BOUNDED_COMPACT_OBSERVATION_VALIDATED" if mode == "compact" else
               "BOUNDED_TIMING_EQUIVALENCE_VALIDATED") if complete else "INCOMPLETE")
    report = {"schema_version": 1, "status": status,
              "scope": COMPACT_SCOPE if mode == "compact" else SCOPE,
              "trace_mode": mode, "verify_observation_timing": require_observation,
              "full_event_equivalence": status == "BOUNDED_TIMING_EQUIVALENCE_VALIDATED",
              "prepared_digest": prepared["digest"], "expected_rows": len(payload["rows"]),
              "completed_rows": len(results), "failed_rows": failed,
              "expected_pairs": expected_pairs, "pairs": pairs, "issues": issues,
              "host_fields_excluded": sorted(HOST_FIELDS | HOST_PROGRESS_FIELDS),
              "timing_equivalence_requires": (
                  "all modeled summaries/counters and complete compact completion/control summaries; NOT full event order"
                  if mode == "compact" else "all modeled summary/counters and complete ordered trace"),
              **NO_HW}
    if publish:
        atomic_json(Path(out) / "analysis.json", report)
    return report


def resource_errors(out, min_free_gib, min_available_gib):
    errors = []
    if shutil.disk_usage(out).free < min_free_gib * 1024**3:
        errors.append("disk_free_below_guard")
    memory = dict(line.split(":", 1) for line in Path("/proc/meminfo").read_text().splitlines())
    available = int(memory["MemAvailable"].split()[0]) * 1024
    if available < min_available_gib * 1024**3:
        errors.append("available_memory_below_guard")
    return errors


def run(out):
    out = Path(out).resolve()
    prepared = load_prepared(out)
    payload = prepared["payload"]
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    if any((Path(row["out_dir"]) / "result.json").exists() or
           (Path(row["out_dir"]) / "raw").exists() for row in payload["rows"]):
        raise ValueError("existing row evidence; no resume or retry")
    # No process starts before exclusive marker creation.
    immutable(out / "started.json", {"pid": os.getpid(), "created_at": utc_now(),
                                    "prepared_digest": prepared["digest"]})
    if not set(payload["cpus"]) <= set(physical_cpus()):
        raise ValueError("prepared physical CPUs no longer available")
    pending = sorted(payload["rows"], key=lambda row: (
        row["stage"] != "trace", row["condition_id"], row["variant"]))
    active, results, blocked, stopping = {}, [], [], []
    pair_cache = {}
    trace_barrier = TraceStageBarrier(len(payload["conditions"]) *
                                     (2 if payload["pristine_runtime"] else 1))
    previous = {}
    for sig in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP):
        previous[sig] = signal.signal(sig, lambda number, frame: stopping.append(number))

    def execute(row, cpu):
        row_out = Path(row["out_dir"])
        started = time.monotonic()
        command = ["taskset", "--cpu-list", str(cpu), *row["command"]]
        environment = dict(payload["execution_environment"],
                           GIDS_GPGPU_BUILD=str(Path(row["runtime"]).absolute().parent))
        with (row_out / "runner.log").open("x") as log:
            process = subprocess.run(command, env=environment, cwd=native.GIDS,
                                     stdout=log, stderr=subprocess.STDOUT, check=False)
        process_finished = time.monotonic()
        result = validate_row(row, process.returncode)
        validation_finished = time.monotonic()
        result.update(cpu=cpu, wall_seconds=time.monotonic() - started,
                      runner_process_wall_seconds=process_finished - started,
                      row_validation_wall_seconds=validation_finished - process_finished,
                      host_timing_scope="runner process includes its setup/extraction; row validation is separately timed; both include scheduling",
                      runner_exit_code=process.returncode, finished_at=utc_now())
        atomic_json(row_out / "result.json", result)
        return result

    def publish(state):
        atomic_json(out / "status.json", {
            "state": state, "updated_at": utc_now(), "pid": os.getpid(), "jobs": payload["jobs"],
            "expected_rows": len(payload["rows"]), "completed_rows": len(results),
            "pass_rows": sum(row["status"] == "PASS" for row in results),
            "fail_rows": sum(row["status"] != "PASS" for row in results),
            "queued_rows": len(pending),
            "running": [{"row_id": row["row_id"], "cpu": cpu} for row, cpu in active.values()],
            "blocked_reasons": blocked, "stop_signals": stopping, "timeout_seconds": 0,
            "trace_mode": payload.get("trace_mode", "full"),
            "prepared_digest": prepared["digest"], **NO_HW})
        atomic_json(out / "progress_latest.json", progress_inventory([str(out / "rows")]))

    try:
        with ThreadPoolExecutor(max_workers=payload["jobs"]) as executor:
            while pending or active:
                if pending and not blocked and not stopping:
                    try:
                        if read_json(out / "prepared.json") != prepared:
                            raise ValueError("prepared file changed")
                        verify_inputs(prepared)
                        blocked.extend(resource_errors(out, payload["min_free_gib"],
                                                       payload["min_available_gib"]))
                    except (OSError, ValueError) as error:
                        blocked.append(str(error))
                used_cpus = {cpu for _, cpu in active.values()}
                for cpu in payload["cpus"]:
                    if not pending or blocked or stopping or cpu in used_cpus:
                        continue
                    # Stage barrier: full modeled-edge pairs must validate before trace-OFF work.
                    if pending[0]["stage"] == "cost":
                        if any(row["stage"] == "trace" for row, _ in active.values()):
                            break
                        barrier_errors = trace_barrier.check(out, pair_cache)
                        if barrier_errors:
                            blocked.extend(barrier_errors)
                            break
                    row = pending.pop(0)
                    active[executor.submit(execute, row, cpu)] = (row, cpu)
                publish("STOPPING" if stopping else "DRAINING_BLOCKED" if blocked else "RUNNING")
                if not active:
                    break
                done, _ = wait(active, timeout=5, return_when=FIRST_COMPLETED)
                for future in done:
                    row, cpu = active.pop(future)
                    try:
                        result = future.result()
                    except Exception as error:
                        result = {"row_id": row["row_id"], "status": "FAIL",
                                  "errors": ["worker_exception:" + repr(error)], "cpu": cpu}
                        atomic_json(Path(row["out_dir"]) / "result.json", result)
                    results.append(result)
                    if result["status"] != "PASS":
                        blocked.append("row_failed:" + row["row_id"])
                # Detect paired modeled mismatch before admitting further new work.
                if done:
                    interim = analyze(out, pair_cache=pair_cache)
                    if analysis_blocks_admission(interim):
                        blocked.append("paired_equivalence_or_artifact_validation_failed")
        report = analyze(out)
        state = report["status"] if not blocked and not stopping else "INCOMPLETE_OR_INVALID"
        publish(state)
        return 0 if state in SUCCESS_STATES else 1
    finally:
        for sig, handler in previous.items():
            signal.signal(sig, handler)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    prep = commands.add_parser("prepare")
    prep.add_argument("--out-dir", type=Path, required=True)
    prep.add_argument("--runtime", type=Path, required=True)
    prep.add_argument("--pristine-runtime", type=Path)
    prep.add_argument("--pristine-evidence", type=Path)
    prep.add_argument("--suite", choices=("smoke", "pilot", "ladder"), default="ladder")
    prep.add_argument("--trace-mode", choices=TRACE_MODES, default="full",
                      help="Compact proves completion/control-summary parity, never complete event ordering")
    prep.add_argument("--condition", action="append", dest="selected_conditions",
                      help="Select an exact condition ID; repeat for a bounded subset (no fuzzy matching)")
    prep.add_argument("--jobs", type=int, default=32)
    prep.add_argument("--cpus", help="comma-separated one SMT thread per physical core")
    prep.add_argument("--min-free-gib", type=int, default=50)
    prep.add_argument("--min-available-gib", type=int, default=32)
    for action in ("run", "analyze", "status"):
        commands.add_parser(action).add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()
    try:
        if args.action == "prepare":
            cpus = [int(value) for value in args.cpus.split(",")] if args.cpus else None
            result = prepare(args.out_dir, args.runtime, args.jobs, args.suite,
                             args.pristine_runtime, args.pristine_evidence, cpus,
                             args.min_free_gib, args.min_available_gib,
                             args.trace_mode, args.selected_conditions)
            print(json.dumps({"status": "PREPARED", "digest": result["digest"],
                              "rows": len(result["payload"]["rows"]),
                              "conditions": len(result["payload"]["conditions"])}))
            return 0
        if args.action == "run":
            return run(args.out_dir)
        if args.action == "analyze":
            result = analyze(args.out_dir)
            print(json.dumps({"status": result["status"], "completed_rows": result["completed_rows"]}))
            return 0 if result["status"] in SUCCESS_STATES else 1
        print(json.dumps(read_json(args.out_dir / "status.json"), indent=2))
        return 0
    except (OSError, ValueError, KeyError, TypeError) as error:
        print(json.dumps({"status": "BLOCKED", "error": str(error)}), file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
