#!/usr/bin/env python3
"""Bounded numeric-operator bring-up, never an automatic hardware calibration.

Reference mode makes no CUDA calls. Hardware mode only uses native GPU memory;
no SSD is accessed. Simulator mode uses the existing explicit-storage runner.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import time

import run_stage1_v2_native_validation as native

FRAMEWORK = Path(__file__).resolve().parents[2]
GIDS = FRAMEWORK / "gids"
BINARY = FRAMEWORK / "gpu_benchmark/benchmarks/prepare/bin/gids_analytics_workloads"
SOURCE = BINARY.parent.parent / "src/gids_analytics_workloads.cu"
PREFIX = "GIDS_ANALYTICS_RESULT "


def file_record(path: Path) -> dict:
    return {"path": str(path.resolve()), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}


def write_new(path: Path, value: dict) -> None:
    with path.open("x") as stream:
        json.dump(value, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")


def validate_record(value: dict) -> None:
    if (not isinstance(value, dict) or type(value.get("schema_version")) is not int or
            value["schema_version"] != 1 or value.get("oracle_ok") is not True):
        raise ValueError("result schema or full-value oracle failed")
    json.dumps(value, allow_nan=False)
    if value.get("op") not in ("filter_reduce", "gather") or value.get("placement") not in ("memory", "mixed", "storage"):
        raise ValueError("invalid operation or placement")
    for field in ("rows", "seed", "warmup", "repetitions", "completed_warmup", "completed_repetitions",
                  "selected_rows", "reference_sum", "result_sum", "logical_input_reads", "logical_storage_reads"):
        if type(value.get(field)) is not int or value[field] < 0:
            raise ValueError("invalid nonnegative integer:" + field)
    if value["rows"] <= 0 or value["selected_rows"] > value["rows"]:
        raise ValueError("invalid row counts")
    if value["op"] == "gather" and value["selected_rows"] != value["rows"]:
        raise ValueError("gather must select every output row")
    for field in ("dataset_hash", "workload_hash", "output_hash", "expected_output_hash"):
        if not isinstance(value.get(field), str) or not re.fullmatch(r"[0-9a-f]{16}", value[field]):
            raise ValueError("invalid functional hash:" + field)
    if value["output_hash"] != value["expected_output_hash"] or value["result_sum"] != value["reference_sum"]:
        raise ValueError("reported oracle values disagree")
    timing = value.get("timing")
    if not isinstance(timing, dict) or not isinstance(timing.get("source"), str) or not isinstance(timing.get("samples_ms"), list):
        raise ValueError("invalid timing record")
    if any(type(sample) not in (int, float) or not math.isfinite(sample) or sample < 0 for sample in timing["samples_ms"]):
        raise ValueError("invalid timing sample")
    if value.get("execution_kind") not in ("host_reference", "hardware_cuda_native", "simulator"):
        raise ValueError("invalid execution kind")


def result_from_text(text: str) -> dict:
    lines = [line[len(PREFIX):] for line in text.splitlines() if line.startswith(PREFIX)]
    if len(lines) != 1:
        raise ValueError("expected exactly one complete analytics result")
    def unique(items):
        value = {}
        for key, item in items:
            if key in value:
                raise ValueError("duplicate result JSON key:" + key)
            value[key] = item
        return value
    value = json.loads(lines[0], object_pairs_hook=unique,
                       parse_constant=lambda value: (_ for _ in ()).throw(ValueError(value)))
    validate_record(value)
    return value


def expected_storage_reads(result: dict, placement: str) -> int:
    if placement == "memory":
        return 0
    if placement not in ("mixed", "storage"):
        raise ValueError("invalid commanded placement")
    if result["op"] == "gather":
        return result["rows"]
    return result["selected_rows"] + (result["rows"] if placement == "storage" else 0)


def validate_result(result: dict, reference: dict, mode: str, expected_placement: str) -> list[str]:
    errors = []
    try:
        validate_record(result)
        validate_record(reference)
    except (ValueError, TypeError, OverflowError) as exc:
        return ["invalid_result_record:" + str(exc)]
    for field in ("op", "rows", "seed", "dataset_hash", "workload_hash", "output_hash",
                  "expected_output_hash", "selected_rows", "reference_sum", "result_sum"):
        if result.get(field) != reference.get(field):
            errors.append("reference_mismatch:" + field)
    if result["placement"] != expected_placement:
        errors.append("commanded_placement_mismatch")
    if result["logical_storage_reads"] != expected_storage_reads(reference, expected_placement):
        errors.append("logical_storage_read_count_mismatch")
    logical_input_reads = reference["rows"] + (reference["selected_rows"] if reference["op"] == "filter_reduce" else reference["rows"])
    if result["logical_input_reads"] != logical_input_reads:
        errors.append("logical_input_read_count_mismatch")
    expected_kind = {"reference": "host_reference", "hardware-native": "hardware_cuda_native",
                     "simulator": "simulator"}[mode]
    if result.get("execution_kind") != expected_kind:
        errors.append("wrong_execution_kind")
    if result.get("warmup") != 0 or result.get("repetitions") != 1:
        errors.append("unexpected_roi_iterations")
    if result.get("completed_warmup") != 0 or result.get("completed_repetitions") != (0 if mode == "reference" else 1):
        errors.append("incomplete_iterations")
    timing = result.get("timing", {})
    if mode == "simulator":
        if timing.get("source") != "external_simulator_cycle_log_required" or timing.get("samples_ms") != []:
            errors.append("simulator_host_time_must_not_be_scored")
    elif mode == "hardware-native":
        samples = timing.get("samples_ms", [])
        if (timing.get("source") != "cuda_events_hardware" or len(samples) != 1 or
                any(type(x) not in (int, float) or not math.isfinite(x) or x < 0 for x in samples)):
            errors.append("invalid_hardware_event_samples")
        if result.get("placement") != "memory" or result.get("logical_storage_reads") != 0:
            errors.append("hardware_smoke_must_not_use_storage")
    elif timing["source"] != "none_cpu_reference" or timing["samples_ms"]:
        errors.append("reference_must_not_publish_device_time")
    return errors


def safe_environment(mode: str, cuda_root: Path, gpu: str | None) -> dict:
    environment = {k: v for k, v in os.environ.items()
                   if not k.startswith(("GIDS_", "GPGPUSIM_", "ACCELSIM_")) and k != "LD_PRELOAD"}
    if mode != "simulator":
        environment["LD_LIBRARY_PATH"] = str(cuda_root / "lib64")
        environment["CUDA_VISIBLE_DEVICES"] = "" if mode == "reference" else str(gpu)
    return environment


def simulator_command(name: str, out: Path, manifest: Path, timeout: int) -> list[str]:
    # Only a reduced-H100 mechanism fixture. Never use this config to label RTX
    # observations as matched H100 hardware or to close a full-profile gate.
    case = native.Case(name, name, 1, 1, 0, 1048576)
    command = native.command_for(case, out, native.PROFILE_FLAGS["native_l2_v2"], timeout)
    overrides = {"--manifest": str(manifest), "--gids-storage-window-file": "",
                 "--gids-num-queues": "128", "--gids-target-miops": "1.5",
                 "--gids-target-unit-bytes": "4096"}
    for flag, value in overrides.items():
        command[command.index(flag) + 1] = value
    return command + ["--gids-storage-api", "explicit"]


def final_native_snapshot(text: str, result: dict, row: dict) -> str:
    """Validate complete kernel epochs before selecting lifetime replay counters.

    l2cache.cc initializes replay counters only in memory_partition_unit's
    constructor; gpu_print_stat prints them after each kernel. Summing epochs
    double-counts work, while blindly keeping the last duplicate hides bad logs.
    This selector is deliberately limited to this one-iteration numeric fixture.
    """
    def require(condition, message):
        if not condition:
            raise ValueError("native_snapshot:" + message)

    require(result.get("warmup") == 0 and result.get("repetitions") == 1,
            "unsupported_iteration_contract")
    names = (["_Z13filter_reduce8ReadViewIjES_ImEPjPmS3_j", "_Z15reduce_partialsPKmPmj"]
             if result["op"] == "filter_reduce" else ["_Z6gather8ReadViewImEPKjPmj"])
    kernel_count = result["timing"].get("kernels_per_repetition")
    require(type(kernel_count) is int and kernel_count == len(names), "kernel_count_contract_mismatch")
    markers = list(re.finditer(r"^GIDS_ANALYTICS_ROI_(BEGIN|END) (.+)$", text, re.M))
    require(len(markers) == 2 and [m[1] for m in markers] == ["BEGIN", "END"], "roi_marker_count_or_order")
    for marker in markers:
        # This exact emitter contract also rejects duplicate keys or extra phases.
        require(marker[2].strip() == '{"phase":"measured","iteration":0}', "roi_marker_contract")
    starts = list(re.finditer(r"^kernel_name\s*=\s*([^\n]+)$", text, re.M))
    require(len(starts) == len(names), "kernel_epoch_count")
    require(all(markers[0].end() < start.start() < markers[1].start() for start in starts),
            "kernel_epoch_outside_roi")
    require(len(re.findall(r"^kernel_launch_uid\s*=", text, re.M)) == len(names), "kernel_uid_count")
    require(len(re.findall(r"^gpgpu_simulation_time\s*=", text, re.M)) == len(names), "completion_epoch_count")
    expected_partitions = native.integer(row.get("backend_runtime_print_partitions"), "backend_runtime_print_partitions")
    require(expected_partitions > 0 and expected_partitions == native.integer(
        row.get("backend_enabled_partitions"), "backend_enabled_partitions"), "partition_count_mismatch")
    previous, total_cycle, final, spans = None, 0, "", []
    for index, (start, expected_name) in enumerate(zip(starts, names)):
        end = starts[index + 1].start() if index + 1 < len(starts) else markers[1].start()
        epoch = text[start.start():end]
        require(start[1].strip() == expected_name, "kernel_name_or_order")
        def scalar(field):
            values = re.findall(r"^" + re.escape(field) + r"\s*=\s*([^\n]+)$", epoch, re.M)
            require(len(values) == 1, "missing_or_duplicate_epoch_field:" + field)
            return native.integer(values[0].strip(), field)
        require(scalar("kernel_launch_uid") == index + 1, "kernel_uid_or_order")
        require(scalar("kernel_stream_id") == 0, "unexpected_kernel_stream")
        cycle, cumulative = scalar("gpu_sim_cycle"), scalar("gpu_tot_sim_cycle")
        require(cycle > 0 and cumulative == total_cycle + cycle, "noncumulative_kernel_cycles")
        total_cycle = cumulative
        endings = list(re.finditer(r"^gpgpu_simulation_time\s*=.*$", epoch, re.M))
        require(len(endings) == 1, "missing_or_duplicate_epoch_completion")
        native_lines = list(native.NATIVE_RE.finditer(epoch))
        require(all(match.start() < endings[0].start() for match in native_lines),
                "native_counter_after_epoch_completion")
        partitions = native.native_partition_stats(epoch)  # Reject every within-epoch duplicate.
        require(set(partitions) == set(range(expected_partitions)), "missing_or_extra_partition")
        for partition, counters in partitions.items():
            require(counters["pending"] == 0, "epoch_native_not_drained")
            require(counters["issued"] == counters["completed"] == counters["return_callback_count"],
                    "epoch_child_completion_conservation")
            require(counters["l2_hits"] + counters["l2_misses"] == counters["issued"],
                    "epoch_l2_probe_conservation")
            require(counters["sector_transport_bytes"] == 32 * counters["issued"], "epoch_bytes_conservation")
            if previous is not None:
                require(all(counters[field] >= previous[partition][field] for field in native.NATIVE_FIELDS
                            if field != "pending"), "lifetime_counter_decreased")
        # Parent proxy ownership and physical cache-slot child routing can land
        # in different partitions; only their global count relation is valid.
        require(sum(counters["parent_local_returns"] for counters in partitions.values()) <=
                sum(counters["issued"] for counters in partitions.values()), "epoch_global_parent_conservation")
        previous, final = partitions, epoch
        spans.append((start.start(), end))
    require(all(any(start <= match.start() < end for start, end in spans)
                for match in native.NATIVE_RE.finditer(text)), "native_counter_outside_kernel_epoch")
    require(total_cycle == native.integer(row.get("tot_sim_cycles"), "tot_sim_cycles"),
            "final_cycle_summary_mismatch")
    require(sum(counters["parent_local_returns"] for counters in previous.values()) ==
            native.integer(row.get("gids_total_transactions_created"), "gids_total_transactions_created"),
            "final_parent_summary_mismatch")
    return final


def simulation_errors(row: dict, text: str, result: dict, expected_placement: str) -> list[str]:
    errors = []
    if row.get("status") != "OK":
        errors.append("simulation_not_complete")
    try:
        for field in ("exit_code", "timed_out", "max_cycle_hit", "summary_recovered_from_logs",
                      "gids_completion_drain_limit_hit", *native.ZERO_FIELDS):
            if native.integer(row.get(field), field):
                errors.append("not_clean:" + field)
        for field in ("final_sim_stats_present", "backend_runtime_stats_present", "gids_runtime_stats_present"):
            if native.integer(row.get(field), field) != 1:
                errors.append("missing_final_evidence:" + field)
        if native.integer(row.get("tot_sim_cycles"), "tot_sim_cycles") <= 0:
            errors.append("missing_simulated_cycles")
        parents = [native.integer(row.get(field), field) for field in native.PARENT_FIELDS]
        if len(set(parents)) != 1:
            errors.append("parent_completion_not_conserved")
        requests = native.integer(row.get("gids_total_storage_read_requests"), "storage_requests")
        completions = native.integer(row.get("gids_total_storage_read_completions"), "storage_completions")
        if requests != completions:
            errors.append("storage_completion_not_conserved")
        if result["placement"] != expected_placement:
            errors.append("commanded_placement_mismatch")
        if expected_placement == "memory":
            if any(parents) or requests:
                errors.append("native_case_touched_storage")
        elif expected_storage_reads(result, expected_placement) and (not parents[0] or not requests):
            errors.append("storage_case_did_not_reach_backend")
        if parents[0] > 0:
            final_snapshot = final_native_snapshot(text, result, row)
            errors.extend(native.native_replay_errors(row, final_snapshot, parents[0]))
        if "mode = explicit" not in text:
            errors.append("explicit_routing_not_observed")
    except (ValueError, TypeError, KeyError) as exc:
        errors.append(str(exc))
    return errors


def session_members(session_id: int) -> dict[int, tuple[int, str]]:
    """Live Linux members of our session, including GNU timeout's child groups.

    A descendant explicitly escaping with setsid is outside this bounded smoke
    runner's ownership scope; this is not a general service supervisor.
    """
    members = {}
    for path in Path("/proc").iterdir():
        if not path.name.isdecimal():
            continue
        try:
            fields = (path / "stat").read_text().rsplit(")", 1)[1].split()
            if int(fields[3]) == session_id and fields[0] not in ("Z", "X"):
                members[int(path.name)] = (int(fields[2]), fields[19])
        except (OSError, ValueError, IndexError):
            continue
    return members


def signal_session(session_id: int, signum: int) -> None:
    # Recheck each member's session/start stamp before signalling its group.
    # We never signal our caller's session or a PID found only in a stale scan.
    if session_id == os.getsid(0):
        raise ValueError("refusing to signal collector session")
    snapshot = session_members(session_id)
    current = session_members(session_id)
    groups = set()
    for pid, (group, start) in snapshot.items():
        if current.get(pid) == (group, start):
            groups.add(group)
    for group in groups:
        try:
            os.killpg(group, signum)
        except ProcessLookupError:
            pass


def cleanup_session(process: subprocess.Popen, grace_seconds: float = 2.0) -> dict:
    session_id = process.pid
    initial = session_members(session_id)
    if initial:
        signal_session(session_id, signal.SIGINT)
        deadline = time.monotonic() + grace_seconds
        while time.monotonic() < deadline and session_members(session_id):
            process.poll()
            time.sleep(0.05)
        if session_members(session_id):
            signal_session(session_id, signal.SIGKILL)
    try:
        process.wait(timeout=2)
    except subprocess.TimeoutExpired:
        process.kill()
        process.wait(timeout=2)
    deadline = time.monotonic() + 2
    while time.monotonic() < deadline and session_members(session_id):
        time.sleep(0.05)
    remaining = session_members(session_id)
    return {"scope": "owned_linux_session_including_child_process_groups_not_setsid_escape",
            "session_id": session_id, "initial_live_pids": sorted(initial),
            "remaining_live_pids": sorted(remaining), "complete": not remaining}


def execute(argv: list[str], path: Path, env: dict, cwd: Path, timeout: int) -> dict:
    outcome = {"argv": argv, "started_at_utc": datetime.now(timezone.utc).isoformat(),
               "returncode": None, "timed_out": False}
    with path.open("x") as stream:
        try:
            process = subprocess.Popen(argv, cwd=cwd, env=env, stdin=subprocess.DEVNULL,
                                       stdout=stream, stderr=subprocess.STDOUT,
                                       start_new_session=True, shell=False)
            try:
                process.wait(timeout=timeout)
            except subprocess.TimeoutExpired:
                outcome["timed_out"] = True
                outcome["cleanup"] = cleanup_session(process)
            except BaseException:
                cleanup_session(process)
                raise
            else:
                if session_members(process.pid):
                    outcome["unexpected_live_descendants"] = True
                    outcome["cleanup"] = cleanup_session(process)
            outcome["returncode"] = process.returncode
        except OSError as exc:
            outcome["launch_or_cleanup_error"] = str(exc)
    outcome["finished_at_utc"] = datetime.now(timezone.utc).isoformat()
    outcome["stdout"] = file_record(path)
    return outcome


def capture_inputs(binary: Path, mode: str) -> dict:
    paths = {"binary": binary, "workload_source": SOURCE, "runner": Path(__file__)}
    if mode == "simulator":
        paths.update(native_validation_helper=native.SCRIPT, matrix_runner=native.RUNNER,
                     simulator_config=native.CONFIG, simulator_runtime=native.RUNTIME,
                     scaling_helper=Path(native.scaling.__file__))
    return {role: file_record(path) for role, path in paths.items()}


def execution_failed(outcome: dict) -> bool:
    return (outcome.get("returncode") != 0 or outcome.get("timed_out") is not False or
            bool(outcome.get("unexpected_live_descendants")) or "launch_or_cleanup_error" in outcome or
            ("cleanup" in outcome and outcome["cleanup"].get("complete") is not True))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("reference", "hardware-native", "simulator"), required=True)
    parser.add_argument("--binary", type=Path, default=BINARY)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--rows", type=int, default=129)
    parser.add_argument("--process-repeats", type=int, default=1)
    parser.add_argument("--gpu", help="Explicit physical GPU index; required for hardware-native")
    parser.add_argument("--cuda-root", type=Path, default=Path("/usr/local/cuda-12.3"))
    parser.add_argument("--timeout", type=int, default=180)
    args = parser.parse_args()
    if not 1 <= args.rows <= 4096 or not 1 <= args.process_repeats <= 5 or not 1 <= args.timeout <= 3600:
        parser.error("bounded smoke requires rows 1..4096, process repeats 1..5, timeout 1..3600")
    if args.mode == "hardware-native" and (args.gpu is None or not args.gpu.isdecimal()):
        parser.error("hardware-native requires an explicit numeric --gpu")
    if args.out_dir.exists() or args.out_dir.is_symlink():
        parser.error("output exists; use a fresh evidence directory")
    if not args.binary.is_file():
        parser.error("build the fixture for the target GPU architecture first")
    output = args.out_dir.resolve()
    output.mkdir(parents=True, exist_ok=False)
    binary = args.binary.resolve()
    identity = capture_inputs(binary, args.mode)
    write_new(output / "inputs.json", identity)
    report = {"schema_version": 1, "status": "RUNNING", "mode": args.mode, "runs": [],
              "evidence_class": "BOUNDED_PAIRED_OPERATOR_BRINGUP_NOT_CALIBRATION",
              "hardware_mse": None, "matched_hardware_profile": False,
              "physical_ssd_access": False, "full_workload_or_out_of_core_validation": False,
              "execution_context": {"requested_cuda_visible_devices": args.gpu if args.mode == "hardware-native" else None,
                                    "requested_cuda_root": str(args.cuda_root.resolve()),
                                    "hardware_identity_attested_by_this_runner": False},
              "input_identity_scope": "captured_artifact_roles_in_inputs_json_not_entire_environment",
              "simulation_profile": "reduced_h100_1stack_mechanism_only" if args.mode == "simulator" else None}
    references, commands = {}, {}
    for op, seed in (("filter_reduce", 17), ("gather", 29)):
        base = [str(binary), "--op", op, "--rows", str(args.rows), "--seed", str(seed),
                "--warmup", "0", "--repetitions", "1"]
        reference_log = output / (op + ".reference.log")
        ref_run = execute(base + ["--placement", "memory", "--reference-only"], reference_log,
                          safe_environment("reference", args.cuda_root, None), FRAMEWORK, args.timeout)
        if execution_failed(ref_run):
            parser.error("CPU reference failed; partial log retained at " + str(reference_log))
        references[op] = result_from_text(reference_log.read_text())
        reference_errors = validate_result(references[op], references[op], "reference", "memory")
        if any(references[op][field] != value for field, value in (("op", op), ("rows", args.rows), ("seed", seed))):
            reference_errors.append("reference_command_mismatch")
        if reference_errors:
            parser.error("CPU reference contract failed: " + str(reference_errors))
        for placement in (("memory", "mixed", "storage") if args.mode == "simulator" else ("memory",)):
            commands[op + "_" + placement] = base + ["--placement", placement]
    manifest = output / "analytics.tsv"
    with manifest.open("x") as stream:
        stream.write("name\tsuite\tclass\tworkdir\tcommand\tnote\n")
        import shlex
        for name, command in commands.items():
            stream.write(f"{name}\tpaired-analytics\tStreaming\t.\t{shlex.join(command)}\tbounded mechanism fixture\n")
    for name, command in commands.items():
        op = "filter_reduce" if name.startswith("filter_reduce") else "gather"
        for repeat in range(args.process_repeats):
            run_dir = output / f"{name}.repeat{repeat}"
            run_dir.mkdir()
            argv = command + (["--reference-only"] if args.mode == "reference" else [])
            if args.mode == "simulator":
                argv = simulator_command(name, run_dir / "simulation", manifest, args.timeout)
            outcome = execute(argv, run_dir / "process.log", safe_environment(args.mode, args.cuda_root, args.gpu),
                              GIDS if args.mode == "simulator" else FRAMEWORK,
                              args.timeout + 30 if args.mode == "simulator" else args.timeout)
            errors = ["process_failed_or_timed_out"] if execution_failed(outcome) else []
            try:
                if args.mode == "simulator":
                    row = native.read_row(run_dir / "simulation/summary.csv")
                    stdout = Path(row["stdout"])
                    outcome["simulator_stdout"] = file_record(stdout)
                    outcome["summary"] = file_record(run_dir / "simulation/summary.csv")
                    outcome["simulated_cycles"] = row.get("tot_sim_cycles")
                else:
                    stdout = run_dir / "process.log"
                text = stdout.read_text()
                result = result_from_text(text)
                outcome["result"] = result
                expected_placement = command[command.index("--placement") + 1]
                errors += validate_result(result, references[op], args.mode, expected_placement)
                if args.mode == "simulator":
                    errors += simulation_errors(row, text, result, expected_placement)
            except (OSError, ValueError, KeyError, TypeError, OverflowError) as exc:
                errors.append("missing_or_invalid_final_result:" + str(exc))
            outcome.update(case=name, repeat=repeat, errors=errors, status="FAIL" if errors else "PASS")
            write_new(run_dir / "result.json", outcome)
            report["runs"].append(outcome)
            print(outcome["status"] + ": " + name + f" repeat={repeat}: " + str(errors), flush=True)
    report["input_identity_unchanged"] = identity == capture_inputs(binary, args.mode)
    report["status"] = "PASS" if report["input_identity_unchanged"] and all(r["status"] == "PASS" for r in report["runs"]) else "FAIL"
    write_new(output / "report.json", report)
    return 0 if report["status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
