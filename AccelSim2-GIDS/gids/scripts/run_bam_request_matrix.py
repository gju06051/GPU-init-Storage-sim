#!/usr/bin/env python3
"""Replay the 224 archived BaM measurements with passive request tracing and per-cell validation."""
import argparse
from collections import Counter
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
import csv
import fcntl
import gzip
import hashlib
import json
import os
import re
from pathlib import Path
import shutil
import subprocess
import sys
import time

from run_uarch_campaign import (
    GIDS,
    ROOT,
    PROBE,
    clean_environment,
    inspect_log,
    sha256,
    write_json,
)

RAW = {"block", "iodepth-block", "readwrite"}
SCRIPTS = GIDS / "scripts"
NTHREAD_ENV = dict(
    OPENBLAS_NUM_THREADS="1",
    OMP_NUM_THREADS="1",
    MKL_NUM_THREADS="1",
    NUMEXPR_NUM_THREADS="1",
    CUDA_VISIBLE_DEVICES="",
)
TRACE_FILES = ("warp_events.tsv", "nvme.tsv")
FLOOR = 16 * 1024**3


def read(path):
    return json.loads(path.read_text())


def require(check, message):
    if not check:
        raise ValueError(message)


def cpu_mask(ids):
    identifiers = []
    for cpu in ids:
        topo = Path(f"/sys/devices/system/cpu/cpu{cpu}/topology")
        identifiers.append(
            tuple(
                int((topo / f).read_text()) for f in ("physical_package_id", "core_id")
            )
        )
    require(
        len(ids) == len(set(identifiers)) == 8,
        "Eight distinct physical cores are required",
    )
    require(
        set(ids) <= os.sched_getaffinity(0), "CPU mask is outside the process affinity"
    )
    os.sched_setaffinity(0, ids)
    return identifiers


def load_jobs(base):
    previous = read(base / "provenance.json")
    inputs = base.parent / "uarch_20261121/inputs"
    for filename, digest in previous["input_sha256"].items():
        require(
            sha256(inputs / filename) == digest,
            f"Input fingerprint differs: {filename}",
        )
    jobs = {}
    with (base / "execution_breakdown/cells.csv").open() as stream:
        for cell in csv.DictReader(stream):
            if cell["mode"] != "ssd":
                continue
            program = cell["workload"]
            old = base / cell["measurement_path"]
            require(old.resolve().is_relative_to(base), f"Unexpected path {old}")
            origin = read(old / "record.json")
            require(
                origin["status"] == "PASS" and origin["program"] == program,
                f"Incomplete source: {old}",
            )
            require(
                (program == "sssp_float") == ("sssp_float_fixed" in old.parts),
                f"FP32 source selection: {old}",
            )
            binary = Path(origin["command"][origin["command"].index("--") + 1])
            require(
                sha256(binary) == origin["workload_sha256"],
                f"Binary hash mismatch: {binary}",
            )
            require(
                sha256(old / "gpgpusim.config")
                == sha256(base / "config/a100.gpgpusim.config"),
                f"Config differs: {old}",
            )
            key = f"{cell['page_bytes']}B-{cell['ssds']}ssd/{program}"
            require(key not in jobs, f"Duplicate {key}")
            jobs[key] = dict(
                origin=origin,
                old=old,
                inputs=inputs,
                binary=binary,
                program=program,
                page=int(cell["page_bytes"]),
                ssds=int(cell["ssds"]),
                ref_check=cell["check"],
                vectoradd_c_status=cell["vectoradd_c_status"],
            )
    require(len(jobs) == 224, "Missing historical conditions")
    return jobs


def map_files(out, program):
    directory = out / "maps" / program
    manifest = directory / ("map.json" if program in RAW else "metadata.json")
    points = directory / "warp_points.tsv"
    if not manifest.exists() or not points.exists():
        return None
    meta = read(manifest)
    if meta.get("status") not in (None, "ready", "not_applicable"):
        return None
    digest = hashlib.sha256(manifest.read_bytes() + points.read_bytes()).hexdigest()
    return manifest, points, digest


def output_validation(job, run, result):
    old = job["old"]
    app = job["program"]
    # Expensive output checks and their fixed FP32 variant live alongside the frozen inputs.
    if app == "sssp_float":
        before = [
            s.strip()
            for s in (old / "stdout.log").open()
            if s.startswith("GDIO_SSSP_FLOAT_VERIFY PASS")
        ]
        after = [
            s.strip()
            for s in (run / "stdout.log").open()
            if s.startswith("GDIO_SSSP_FLOAT_VERIFY PASS")
        ]
        require(
            before and after == before,
            "Corrected FP32 output verification did not reproduce",
        )
        return dict(status="verified", detail=after[0])
    import check_outputs

    status, detail = check_outputs.check(run, result)
    require(
        status == job["ref_check"],
        f'Output oracle: {status}: {detail}; expected {job["ref_check"]}',
    )
    if app == "pattern":
        before = [
            s.strip()
            for s in (old / "stdout.log").open()
            if s.startswith("val in gpu:")
        ]
        after = [
            s.strip()
            for s in (run / "stdout.log").open()
            if s.startswith("val in gpu:")
        ]
        require(len(before) == 11 and after == before, "Observed pattern sums differ")
        return dict(
            status="verified",
            detail="11 printed GPU sums match the independently checked reference run",
        )
    if app == "vectoradd":
        require(
            job["vectoradd_c_status"] == "PASS",
            "Missing historical vectoradd output replay",
        )
        detail += "; C-array verification on separate historical diagnostic"
    return dict(status=status, detail=detail)


def traced_process(cmd, run, env):
    # Hold one temporary writer open until the simulator exits. If a kernel
    # never creates a trace, the gzip drains still see EOF and can be checked.
    anchors = []
    with ThreadPoolExecutor(len(TRACE_FILES)) as drains:
        workers = []

        def compress(pipe):
            with pipe.open("rb", buffering=1024**2) as source, gzip.open(
                str(pipe) + ".gz", "wb", compresslevel=1
            ) as target:
                shutil.copyfileobj(source, target, 1024**2)

        try:
            for name in TRACE_FILES:
                pipe = run / name
                os.mkfifo(pipe)
                anchors.append(os.open(pipe, os.O_RDWR | os.O_NONBLOCK))
                workers.append(drains.submit(compress, pipe))
            with subprocess.Popen(cmd, env=env, start_new_session=True) as proc:
                try:
                    while proc.poll() is None:
                        for f in workers:
                            if f.done():
                                f.result()
                        if shutil.disk_usage(run).free < FLOOR:
                            raise OSError("Free disk below the 16 GiB reserve")
                        time.sleep(2)
                    rc = proc.returncode
                finally:
                    if proc.poll() is None:
                        import signal

                        os.killpg(proc.pid, signal.SIGKILL)
        finally:
            for fd in anchors:
                os.close(fd)
            for f in workers:
                f.result()
            for name in TRACE_FILES:
                if (run / name).is_fifo():
                    (run / name).unlink()
    return rc


def replay_command(job, run, runtime):
    def expand(arg):
        return arg.replace("{INPUTS}", str(job["inputs"])).replace(
            "{RUN_DIR}", str(run)
        )

    origin = job["origin"]
    command = [
        "bash",
        str(PROBE),
        str(runtime),
        str(job["old"] / "gpgpusim.config"),
        str(run),
        "--",
        str(job["binary"]),
        *map(expand, origin["argv"]),
    ]
    env = clean_environment({k: expand(v) for k, v in origin["env"].items()})
    env.update(NTHREAD_ENV)
    return command, env


def stage_inputs(job, run):
    for act in job["origin"]["prepare"]:

        def path(value):
            return Path(
                value.replace("{INPUTS}", str(job["inputs"])).replace(
                    "{RUN_DIR}", str(run)
                )
            )

        if "copy" in act:
            shutil.copyfile(path(act["copy"]), path(act["to"]))
        else:
            with path(act["zero_file"]).open("wb") as target:
                target.truncate(act["bytes"])


def signature(run, rc=0):
    log = (run / "stdout.log").read_text(errors="replace")
    kernels, controllers, errors = inspect_log(log, rc)
    require(not errors, f"Incomplete simulator output in {run}: {errors}")
    cumulative = re.findall(r"^gpu_tot_sim_cycle = (\d+)[ \t]*$", log, re.MULTILINE)
    headers = re.findall(r"^kernel_launch_uid = ([^\n]+)", log, re.MULTILINE)
    require(
        len(kernels) == len(headers) == len(cumulative),
        f"Unparsed timing intervals in {run}",
    )
    cycles = 0
    seen_uids = set()
    for window, printed, reported in zip(kernels, headers, cumulative):
        uids = [int(token) for token in printed.split()]
        require(
            window["uid"].split() == printed.split()
            and len(window["kernel"].split()) == len(uids),
            f"Incomplete launch identities: {run}",
        )
        require(
            len(set(uids)) == len(uids) and seen_uids.isdisjoint(uids),
            f"Duplicate launch IDs in {run}: {uids}",
        )
        seen_uids.update(uids)
        cycles += window["cycles"]
        require(cycles == int(reported), f"Cumulative time mismatch: {run}")
    return kernels, controllers


def write_measurement(
    job, run, points_hash, runtime, runtime_hash, wall_s, counterpart
):
    kernels, controllers = signature(run)
    origin = job["origin"]
    archive = signature(job["old"])
    expected = archive if counterpart is None else signature(counterpart)
    require(
        (kernels, controllers) == expected,
        "No exact untraced scheduling and controller counterpart",
    )
    command, env = replay_command(job, run, runtime)
    historical = dict(
        kernel_intervals_equal=kernels == archive[0],
        controllers_equal=controllers == archive[1],
        archived_total_cycles=sum(k["cycles"] for k in archive[0]),
        traced_total_cycles=sum(k["cycles"] for k in kernels),
    )
    result = dict(
        validation_schema=2,
        validation_scope="all launch UIDs/names, complete reporting-window cycles, all cumulative-cycle checkpoints and controller counters",
        program=job["program"],
        page=job["page"],
        ssds=job["ssds"],
        status="PASS",
        reference=str(job["old"]),
        validation_reference="historical" if counterpart is None else "fresh_off",
        matched_reference=str(counterpart or job["old"]),
        historical_comparison=historical,
        command=command,
        kernels=kernels,
        controllers=controllers,
        wall_s=wall_s,
        rc=0,
        workload_sha256=origin["workload_sha256"],
        simulator_sha256=runtime_hash,
        map_sha256=points_hash,
        config_sha256=sha256(run / "gpgpusim.config"),
        ssd_env={k: v for k, v in env.items() if k.startswith("GPU_UBENCH_SSD_")},
    )
    result["output_check"] = output_validation(job, run, result)
    if counterpart:
        control_command, _ = replay_command(job, counterpart, runtime)
        control_check = output_validation(
            job, counterpart, dict(result, command=control_command)
        )
        require(
            control_check["status"] == result["output_check"]["status"],
            "Control output oracle differs",
        )
        result["control_output_check"] = control_check
    for name in TRACE_FILES:
        with gzip.open(run / (name + ".gz"), "rt") as stream:
            require(bool(stream.readline()), f"Missing {name} header")
    write_json(run / "record.json", result)
    return result


def replay_control(job, control, runtime):
    if control.is_dir():
        try:
            return signature(control)
        except (FileNotFoundError, ValueError):
            control.rename(
                control.with_name(f"{control.name}.incomplete.{time.time_ns()}")
            )
    control.mkdir(parents=True)
    stage_inputs(job, control)
    command, env = replay_command(job, control, runtime)
    rc = subprocess.run(command, env=env).returncode
    require(rc == 0, f"Trace-OFF replay exited {rc}: {control}")
    return signature(control)


def capture_trace(job, run, points, manifest, runtime):
    stage_inputs(job, run)
    shutil.copyfile(points, run / "warp_points.tsv")
    shutil.copyfile(manifest, run / manifest.name)
    cmd, env = replay_command(job, run, runtime)
    env["GIDS_BAM_REQUEST_TRACE_DIR"] = str(run)
    begin = time.time()
    rc = traced_process(cmd, run, env)
    sig = signature(run, rc)
    return sig, round(time.time() - begin, 2)


def signature_id(result):
    return hashlib.sha256(json.dumps(result, sort_keys=True).encode()).hexdigest()


def certify_trace(
    job, run, points, manifest, fingerprint, runtime, runtime_hash, traced, wall_s
):
    # A host may submit consecutive kernels in different simulation intervals.
    # Preserve each complete ON and OFF execution. Accept only a pair with
    # identical kernel identities, all cycle counts and controller counters.
    out = run.parents[2]
    baseline = signature(job["old"])
    prior_trials = (
        out
        / "schedule_replays"
        / run.parent.name
        / job["program"]
        / (fingerprint + "-" + runtime_hash)
    )
    if traced == baseline and not prior_trials.exists():
        return write_measurement(
            job, run, fingerprint, runtime, runtime_hash, wall_s, None
        )
    controls = out / "controls" / run.parent.name / job["program"]
    trials = prior_trials
    trials.mkdir(parents=True, exist_ok=True)
    catalog = trials / "catalog.json"
    on_signatures = {run: traced}
    for prior in sorted(trials.glob("trace_*")):
        if (prior / "stdout.log").exists():
            on_signatures[prior] = signature(prior)
    off_signatures = {job["old"]: baseline}
    for ctrl in sorted(controls.glob("[0-9]*")):
        if ctrl.name.isdecimal():
            try:
                off_signatures[ctrl] = signature(ctrl)
            except (FileNotFoundError, ValueError):
                pass

    def persist():
        write_json(
            catalog,
            {
                mode: {
                    str(path): dict(
                        signature=signature_id(sig),
                        intervals=len(sig[0]),
                        cycles=sum(k["cycles"] for k in sig[0]),
                    )
                    for path, sig in values.items()
                }
                for mode, values in (("on", on_signatures), ("off", off_signatures))
            },
        )

    def match():
        for on, onsig in on_signatures.items():
            for off, offsig in off_signatures.items():
                if onsig == offsig:
                    return on, off
        return None

    def save_current():
        dest = trials / f"trace_{time.time_ns()}"
        run.rename(dest)
        on_signatures[dest] = on_signatures.pop(run)
        return dest

    def commit_pair(pair):
        nonlocal wall_s
        on, off = pair
        if on != run:
            save_current()
            on.rename(run)
            on_signatures[run] = on_signatures.pop(on)
            wall_s = None
        persist()
        write_json(
            run / "schedule_validation.json",
            dict(
                catalog=str(catalog),
                selected_off=str(off),
                unmodified_configuration=True,
                trace_candidates=len(on_signatures),
                reference_candidates=len(off_signatures),
            ),
        )
        return write_measurement(
            job,
            run,
            fingerprint,
            runtime,
            runtime_hash,
            wall_s,
            None if off == job["old"] else off,
        )

    pair = match()
    if pair:
        return commit_pair(pair)
    for index in range(1, 5):
        ctrl = controls / str(index)
        if ctrl not in off_signatures:
            off_signatures[ctrl] = replay_control(job, ctrl, runtime)
            pair = match()
            if pair:
                return commit_pair(pair)
    # Four identical OFF candidates cannot validate a distinct ON sequence.
    # Gather new ON evidence using exactly the original workload and config.
    # After two additional ON attempts also sample OFF anew for each attempt.
    while len(on_signatures) < 14:
        save_current()
        persist()
        run.mkdir()
        traced, wall_s = capture_trace(job, run, points, manifest, runtime)
        on_signatures[run] = traced
        persist()
        pair = match()
        if pair:
            return commit_pair(pair)
        if len(on_signatures) >= 3:
            ctrl = controls / str(
                1 + max(int(c.name) for c in off_signatures if c.parent == controls)
            )
            off_signatures[ctrl] = replay_control(job, ctrl, runtime)
            persist()
            pair = match()
            if pair:
                return commit_pair(pair)
    raise ValueError(
        f"No exact paired launch after {len(on_signatures)} trace candidates: {catalog}"
    )


def simulate(job, run, points, manifest, fingerprint, runtime, runtime_hash):
    traced, wall_s = capture_trace(job, run, points, manifest, runtime)
    return certify_trace(
        job, run, points, manifest, fingerprint, runtime, runtime_hash, traced, wall_s
    )


def analyzer(job):
    return SCRIPTS / (
        "bam_direct_request_trace.py"
        if job["program"] in RAW
        else "analyze_bam_campaign_requests.py"
    )


def analysis_hash(job):
    path = analyzer(job)
    if not path.exists():
        return None
    dep = SCRIPTS / "analyze_bam_request_trace.py"
    return hashlib.sha256(path.read_bytes() + dep.read_bytes()).hexdigest()


def execute(job, run, maps, cpu, runtime, runtime_hash, step, version):
    os.sched_setaffinity(0, {cpu})
    manifest, points, fingerprint = maps
    if step == "recertify":
        rec = read(run / "record.json")
        sig = signature(run)
        certify_trace(
            job,
            run,
            points,
            manifest,
            fingerprint,
            runtime,
            runtime_hash,
            sig,
            rec.get("wall_s"),
        )
        return
    if step == "recover":
        # A predecessor may have finished a full warp trace but found a
        # different asynchronous launch grouping in the archived reference.
        try:
            sig = signature(run)
        except (OSError, ValueError):
            step = "simulate"
        else:
            certify_trace(
                job,
                run,
                points,
                manifest,
                fingerprint,
                runtime,
                runtime_hash,
                sig,
                None,
            )
            return
    if step == "simulate":
        if run.exists():
            archive = (
                run.parents[2]
                / "attempts"
                / (run.parent.name + "_" + run.name + "_" + str(time.time_ns()))
            )
            archive.parent.mkdir(exist_ok=True)
            run.rename(archive)
        run.mkdir(parents=True)
        meta = read(manifest)
        if meta.get("workload_sha256"):
            require(
                meta["workload_sha256"] == job["origin"]["workload_sha256"],
                "Map and workload hash differ",
            )
        simulate(job, run, points, manifest, fingerprint, runtime, runtime_hash)
        return
    source = analyzer(job)
    cmd = [sys.executable, str(source)]
    if job["program"] in RAW:
        cmd.append("analyze")
    cmd += [
        str(run),
        "--program",
        job["program"],
        "--page-bytes",
        str(job["page"]),
        "--ssds",
        str(job["ssds"]),
        "--out",
        str(run),
    ]
    env = dict(os.environ, **NTHREAD_ENV)
    with (run / "analysis.log").open("w") as stream:
        rv = subprocess.run(cmd, stdout=stream, stderr=subprocess.STDOUT, env=env)
    if rv.returncode:
        raise ValueError(
            "Analysis: " + (run / "analysis.log").read_text(errors="replace")[-1200:]
        )
    require(
        (run / "path_summary.csv").stat().st_size > 0
        and (run / "request_latency.json").stat().st_size > 0,
        "Missing analyzer outputs",
    )
    require(analysis_hash(job) == version, "Analysis code changed mid-run; recompute")
    rec = read(run / "record.json")
    write_json(
        run / "verified.json",
        dict(
            status="completed",
            reference=rec["reference"],
            map_sha256=fingerprint,
            simulator_sha256=runtime_hash,
            analyzer_sha256=version,
            output_check=rec["output_check"],
            validation_reference=rec.get("validation_reference", "historical"),
            matched_reference=rec.get("matched_reference", rec["reference"]),
            historical_comparison=rec.get("historical_comparison"),
            validation_schema=rec.get("validation_schema", 1),
            timing_scope="exact complete reporting windows; individual launches inside a shared window have no independent cycle checkpoint",
            kernel_cycles_match=True,
            controllers_match=True,
            checked_at=time.time(),
            summary_sha256=sha256(run / "path_summary.csv"),
        ),
    )


def inherited_workers(handoff):
    if not handoff:
        return set()
    proc = Path("/proc") / str(handoff["pid"])
    try:
        # pid alone can be reused after a long-running simulation.
        if (
            proc.joinpath("stat").read_text().rsplit(")", 1)[1].split()[19]
            != handoff["process_start"]
        ):
            return set()
        held = set()
        for thread in (proc / "task").iterdir():
            try:
                affinity = os.sched_getaffinity(int(thread.name))
                if len(affinity) == 1:
                    held.update(affinity)
            except ProcessLookupError:
                pass
        return held
    except FileNotFoundError:
        return set()


def choose_cell(candidates, active, jobs):
    # Long tails progress throughout, without letting small workloads or SSD
    # endpoints wait for eight multi-hour pattern simulations to finish.
    analysis = [c for c in candidates if c[1] == "analyze"]
    if analysis:
        return analysis[0]
    load = Counter(jobs[k]["program"] for k in active)
    heavy = sum(jobs[k]["origin"]["wall_s"] >= 1500 for k in active)

    def score(item):
        key, step, _ = item
        j = jobs[key]
        name = j["program"]
        seconds = j["origin"]["wall_s"]
        if step == "recover":
            return (-4, 0, seconds)
        if step == "recertify":
            return (-3, 0, seconds)
        if j["page"] == 4096 and j["ssds"] == 1:
            return (-2, 0, seconds)
        if seconds >= 1500 and heavy < 3:
            return (-1, min(2, load[name]), -seconds)
        if name == "bfs" and load[name] < 2:
            return (0, 0, seconds)
        if name == "readwrite" and load[name] < 1:
            return (1, 0, seconds)
        corner = j["page"] in (512, 4096) and j["ssds"] in (1, 10)
        if seconds < 1500:
            return (2 + int(not corner), load[name], seconds)
        return (4, load[name], -seconds)

    return min(candidates, key=score)


def schedule(args):
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=True)
    runtime = args.runtime.resolve()
    runtime_hash = sha256(runtime / "libcudart.so")
    lock = (out / ".supervisor.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    cores = args.cpus
    identities = cpu_mask(cores)
    base = args.reference.resolve()
    jobs = load_jobs(base)
    sys.path.insert(0, str(base))
    progress_file = out / "progress.json"
    old = read(progress_file) if progress_file.exists() else {}
    started = old.get("started_at", time.time())
    handoff = read(out / "handoff.json") if (out / "handoff.json").exists() else None
    running = {}
    failures = {}
    write_json(
        out / "provenance.json",
        dict(
            reference=str(base),
            runtime=str(runtime),
            runtime_sha256=runtime_hash,
            cpus=cores,
            physical_socket_core=identities,
            source_grid=224,
            compression="gzip level 1; same core as simulator",
        ),
    )
    with ThreadPoolExecutor(len(cores) + 1) as pool:
        while True:
            now = time.time()
            for key, (future, cpu, step, stamp, _) in list(running.items()):
                if not future.done():
                    continue
                try:
                    future.result()
                    failures.pop(key, None)
                    print(time.strftime("%F %T"), step, key, "OK", flush=True)
                except Exception as e:
                    earlier = failures.get(key, ())
                    n = earlier[1] + 1 if earlier and earlier[0] == stamp else 1
                    failures[key] = (stamp, n, now, str(e))
                    print(
                        time.strftime("%F %T"), step, key, "ERROR", repr(e), flush=True
                    )
                del running[key]

            inherited = {}
            held = set()
            for generation in (
                [] if not handoff else [*handoff.get("predecessors", []), handoff]
            ):
                active_cpus = inherited_workers(generation)
                held.update(active_cpus)
                inherited.update(
                    {
                        key: v
                        for key, v in generation.get("active", {}).items()
                        if v["cpu"] in active_cpus
                    }
                )
            free = [
                c
                for c in cores
                if c not in held and all(x[1] != c for x in running.values())
            ]
            maps = {p: map_files(out, p) for p in {j["program"] for j in jobs.values()}}
            versions = {
                p: analysis_hash(next(j for j in jobs.values() if j["program"] == p))
                for p in maps
            }
            candidates = []
            state = {}
            finished = 0
            for key, job in jobs.items():
                run = out / "cells" / key
                m = maps[job["program"]]
                version = versions[job["program"]]
                if key in inherited:
                    state[key] = dict(inherited[key], inherited=True)
                    continue
                rec = (
                    read(run / "record.json") if (run / "record.json").is_file() else {}
                )
                sim_ok = bool(
                    m
                    and rec.get("map_sha256") == m[2]
                    and rec.get("simulator_sha256") == runtime_hash
                )
                finished += sim_ok
                if key in running:
                    _, cpu, step, _, start = running[key]
                    state[key] = dict(
                        status="running",
                        phase=step,
                        cpu=cpu,
                        started_at=start,
                        simulation_finished=sim_ok,
                    )
                    continue
                if not m:
                    state[key] = dict(status="pending", phase="awaiting_map")
                    continue
                valid = (
                    read(run / "verified.json")
                    if (run / "verified.json").exists()
                    else {}
                )
                if (
                    sim_ok
                    and version
                    and valid.get("map_sha256") == m[2]
                    and rec.get("validation_schema") == 2
                    and valid.get("validation_schema") == 2
                    and valid.get("analyzer_sha256") == version
                ):
                    state[key] = dict(
                        status="completed",
                        validation_reference=rec.get(
                            "validation_reference", "historical"
                        ),
                    )
                    continue
                if valid:
                    (run / "verified.json").unlink()
                if sim_ok and not version:
                    state[key] = dict(
                        status="pending",
                        phase="awaiting_analysis",
                        simulation_finished=True,
                    )
                    continue
                step = "analyze" if sim_ok else "simulate"
                if sim_ok and rec.get("validation_schema") != 2:
                    step = "recertify"
                if (
                    not sim_ok
                    and not rec
                    and (run / "stdout.log").exists()
                    and (run / "warp_events.tsv.gz").exists()
                    and not (run / "warp_events.tsv").exists()
                ):
                    saved = run / m[0].name
                    if saved.is_file() and (run / "warp_points.tsv").is_file():
                        if (
                            hashlib.sha256(
                                saved.read_bytes()
                                + (run / "warp_points.tsv").read_bytes()
                            ).hexdigest()
                            == m[2]
                        ):
                            step = "recover"
                stamp = (step, m[2], version if sim_ok else runtime_hash)
                failure = failures.get(key)
                if (
                    failure
                    and failure[0] == stamp
                    and (failure[1] >= 2 or now - failure[2] < 45)
                ):
                    state[key] = dict(
                        status="failed",
                        phase=step,
                        error=failure[3],
                        attempts=failure[1],
                        simulation_finished=sim_ok,
                    )
                    continue
                state[key] = dict(
                    status="pending", phase=step, simulation_finished=sim_ok
                )
                candidates.append((key, step, stamp))

            def dispatch(item, cpu):
                key, step, stamp = item
                job = jobs[key]
                running[key] = (
                    pool.submit(
                        execute,
                        job,
                        out / "cells" / key,
                        maps[job["program"]],
                        cpu,
                        runtime,
                        runtime_hash,
                        step,
                        versions[job["program"]],
                    ),
                    cpu,
                    step,
                    stamp,
                    now,
                )
                state[key] = dict(
                    status="running",
                    phase=step,
                    cpu=cpu,
                    started_at=now,
                    simulation_finished=(step == "analyze"),
                )
                candidates.remove(item)

            active = list(inherited) + list(running)
            for cpu in free:
                if not candidates:
                    break
                item = choose_cell(candidates, active, jobs)
                dispatch(item, cpu)
                active.append(item[0])
            # A single CPU-sharing analysis slot keeps the chart current when
            # all eight physical cores already have long-running simulations.
            if not any(x[2] in ("analyze", "recertify") for x in running.values()):
                item = next(
                    (c for c in candidates if c[1] in ("analyze", "recertify")), None
                )
                if item:
                    dispatch(item, cores[0])
            totals = Counter(r["status"] for r in state.values())
            counts = {
                k: totals[k] for k in ("completed", "running", "pending", "failed")
            }
            write_json(
                progress_file,
                dict(
                    started_at=started,
                    updated_at=now,
                    cpus=cores,
                    physical_socket_core=identities,
                    summary=counts,
                    simulation_finished=finished,
                    running_simulations=sum(
                        r.get("phase") in ("simulate", "recover")
                        for r in state.values()
                        if r["status"] == "running"
                    ),
                    running_analyses=sum(
                        r.get("phase") in ("analyze", "recertify")
                        for r in state.values()
                        if r["status"] == "running"
                    ),
                    incumbent_cpus=sorted(held),
                    cells=state,
                ),
            )
            if counts["completed"] == len(jobs):
                write_json(
                    out / "complete.json",
                    dict(status="completed", cells=len(jobs), updated_at=now),
                )
                if refresh_report(out, final=True):
                    return
            if running:
                wait(
                    [entry[0] for entry in running.values()],
                    timeout=3,
                    return_when=FIRST_COMPLETED,
                )
            else:
                time.sleep(3)


def refresh_report(out, final=False):
    if final and not (out / "complete.json").exists():
        return True
    if (
        not (out / "progress.json").exists()
        or not (SCRIPTS / "plot_bam_request_campaign.py").exists()
    ):
        return False
    completed = read(out / "progress.json")["summary"]["completed"]
    if not completed:
        return False
    with (out / "plots.log").open("a") as log:
        command = [
            sys.executable,
            str(SCRIPTS / "plot_bam_request_campaign.py"),
            str(out),
        ]
        result = subprocess.run(
            command,
            stdout=log,
            stderr=subprocess.STDOUT,
            env=dict(os.environ, **NTHREAD_ENV),
        )
    if result.returncode:
        return False
    if final:
        marker = out / "report" / "complete.json"
        published = read(marker) if marker.exists() else {}
        return published.get("cells") == 224 and published.get("complete") is True
    return True


def watch_report(out):
    # This sibling stays inside the experiment service's affinity/cgroup.
    # ExecReload can install it into a running service without restarting workers.
    if os.fork():
        return
    lock = (out / ".plot-watch.lock").open("a")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        os._exit(0)
    os.sched_setaffinity(0, {min(os.sched_getaffinity(0))})
    last_snapshot = None
    last_render = 0
    while True:
        try:
            progress = out / "progress.json"
            if progress.exists():
                done = read(progress)["summary"]["completed"]
                should_render = done and (
                    done == 224
                    or (done != last_snapshot and time.time() - last_render >= 600)
                )
                if should_render and refresh_report(out):
                    last_snapshot, last_render = done, time.time()
                    if done == 224:
                        break
        except (OSError, ValueError, KeyError) as exc:
            print("Plot refresh will retry:", exc, flush=True)
        time.sleep(20)
    os._exit(0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--reference", type=Path, default=GIDS / "results/bam_hw_20261122"
    )
    parser.add_argument(
        "--output", type=Path, default=GIDS / "results/bam_request_20261123"
    )
    parser.add_argument(
        "--runtime",
        type=Path,
        default=ROOT / "AccelSim2-GIDS/gpu-simulator/build/bam_request_probe/gpgpu-sim",
    )
    parser.add_argument(
        "--cpus", type=int, nargs=8, default=[2, 4, 8, 10, 18, 21, 26, 30]
    )
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--start-report-watcher", action="store_true")
    action.add_argument("--final-report-if-ready", action="store_true")
    args = parser.parse_args()
    if args.start_report_watcher:
        watch_report(args.output.resolve())
    elif args.final_report_if_ready:
        sys.exit(0 if refresh_report(args.output.resolve(), final=True) else 1)
    else:
        schedule(args)


if __name__ == "__main__":
    main()
