#!/usr/bin/env python3
"""Profile gpu_emulator programs with Nsight Compute and Nsight Systems.

    profiling/profile.py check [--gpu N]                  tools, permissions, metric names
    profiling/profile.py ncu   [opts] -- PROGRAM ARGS...  kernel replay (no emulator running)
    profiling/profile.py range [opts] -- PROGRAM ARGS...  app-range replay over the emulator's life
    profiling/profile.py nsys  [opts] -- PROGRAM ARGS...  timeline + GPU metrics sampling
    profiling/profile.py suite {hit,atomic,range,nsys,all} --gpu N
    profiling/profile.py extract REPORT...                .ncu-rep / .nsys-rep / .sqlite -> JSON
    profiling/profile.py summarize DIR [--format md]

PROGRAM is a path or a name under build/ (queue_bench, cache_bench,
atomic_probe, bam/<bench>; --build and --binary as in run_bam_suite.py).
Every run appends one record to <out>/profile.jsonl: tool, exact command and
environment, the program's own JSON record or parsed BaM output, the report
and log paths relative to <out>, the extracted metrics (or extract_error),
run_id, rep, cmd_id and the GPU state. The run directory also gets
environment_<run_id>.json (tool versions, GPU, the driver's profiling
permission, provenance), manifest.jsonl and commands.txt; the reports
(*.ncu-rep, *.nsys-rep) open in the Nsight UIs. Exit status 1 if a run failed
or its report could not be extracted. See profiling/README.md.
"""
import argparse
import datetime
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import nsight  # noqa: E402  (profiling/, the script's directory)
from ubench import ROOT, checks, report, runio  # noqa: E402
from ubench.bam import output as bam_output, plan as bam_plan, rows as bam_rows  # noqa: E402
from ubench.records import g, num  # noqa: E402
from ubench.report import Table, fmt  # noqa: E402

CHIPS = "ga100,ga102"
EMU_PROGS = ("queue_bench", "cache_bench")


def profiling_admin_only():
    """RmProfilingAdminOnly from the driver: 1 = only root may read GPU counters."""
    try:
        for line in open("/proc/driver/nvidia/params"):
            if line.startswith("RmProfilingAdminOnly"):
                return int(line.split(":")[1])
    except (OSError, ValueError):
        pass
    return None


def session(a, label):
    """A runio.Session with the profilers: s.ncu, s.nsys, s.nsys_flag, s.build, s.overrides."""
    ncu, ncu_v = nsight.find_tool("ncu")
    nsys, nsys_v = nsight.find_tool("nsys")
    flag = nsight.nsys_metrics_flag(nsys, nsys_v)
    build = a.build if os.path.isabs(a.build) else os.path.join(ROOT, a.build)
    bins = [os.path.join(d, f) for d in (build, os.path.join(build, "bam")) if os.path.isdir(d)
            for f in sorted(os.listdir(d)) if os.path.isfile(os.path.join(d, f)) and os.access(os.path.join(d, f), os.X_OK)]
    extra = {"ncu": {"path": ncu, "version": nsight.version_str(ncu_v)},
             "nsys": {"path": nsys, "version": nsight.version_str(nsys_v), "gpu_metrics_flag": flag},
             "installed": {t: [[nsight.version_str(v), p] for v, p in nsight.find_tools(t)] for t in ("ncu", "nsys")},
             "profiling_admin_only": profiling_admin_only()}
    s = runio.Session(a, script="profile.py", label=label, binaries=bins, build=build, extra=extra)
    s.ncu, s.nsys, s.nsys_flag, s.build = ncu, nsys, flag, build
    s.overrides = dict(b.split("=", 1) for b in a.binary)
    # GPU metrics only for our own GPU, found by PCI bus in nsys's numbering; none if it is not listed.
    s.nsys_gpu = nsight.nsys_gpu_index(nsys, s.gpu.bus_id, flag)
    print(f"ncu {extra['ncu']['version']} ({ncu})\nnsys {extra['nsys']['version']} ({nsys}), GPU metrics device "
          f"{s.nsys_gpu if s.nsys_gpu is not None else 'none (bus ' + s.gpu.bus_id + ' not listed)'}", flush=True)
    return s


def prepare(s, prog, bench=None):
    """(BaM bench or None, argv with the program resolved and --emu-sms applied)."""
    p = prog[0]
    if bench is None and (p.startswith("bam/") or os.path.basename(os.path.dirname(p)) == "bam"):
        bench = os.path.basename(p)
    cands = [p, os.path.join(s.build, p), os.path.join(s.build, "bam", p)]
    if bench and bench in s.overrides:
        o = s.overrides[bench]
        cands = [o if os.path.isabs(o) else os.path.join(ROOT, o)]
    path = next((c for c in cands if os.path.isfile(c) and os.access(c, os.X_OK)), None)
    if path is None:
        raise SystemExit(f"program not found: {p} (build it with make / make bam)")
    argv = [os.path.abspath(path)] + list(prog[1:])
    if (s.args.emu_sms is not None and not bench and os.path.basename(path) in EMU_PROGS
            and not any(x.startswith("--emu-sms") for x in argv)):
        argv.append(f"--emu-sms={s.args.emu_sms}")
    return bench, argv


def bam_row(s, name):
    """A run_bam_suite.py artifact or suite row as (argv, env, bench): pattern payload, or the image copied from
    its inputs (graphs, arrays) when they exist; not readwrite, which keeps its files in run_bam_suite.py's run
    directory."""
    row = {r["name"]: r for r in bam_rows.artifact_rows() + bam_rows.suite_rows()}[name]
    p = bam_plan.plan(row)
    if p["missing"] or p["pending"] or row["bench"] == "readwrite":
        return None, None, None
    env = bam_rows.row_env(row, p, emu_sms=s.args.emu_sms or 2)
    return [bam_rows.binary(row["bench"], s.build, s.overrides)] + row["args"], env, row["bench"]


def files_of(s, name, rep):
    """The base name of a run's files: NAME, or NAME_r<rep> when repeating."""
    return name if s.args.repeat == 1 else f"{name}_r{rep}"


def run(s, name, base, cmd, env, outputs):
    """Delete this run's old outputs, run, write <base>.log."""
    if not s.dry_run:
        for f in outputs:
            if os.path.exists(f):
                os.remove(f)
    t0 = time.time()
    r = s.run(name, cmd, env=env, timeout=s.args.timeout)
    if r is None:
        return None
    with open(s.rd.file(base + ".log"), "w", encoding="utf-8") as f:
        f.write(r["stdout"] + "\n--- stderr ---\n" + r["stderr"])
    r["t0"] = t0
    return r


def base_record(s, tool, name, base, cmd, bench, r):
    lines = (r["stdout"] + "\n" + r["stderr"]).splitlines()
    rec = {"tool": tool, "name": name, "time": datetime.datetime.now().isoformat(), "gpu_index": s.gpu.index,
           "gpu_bus_id": s.gpu.bus_id, "command": cmd, "rc": r["rc"], "timed_out": r["timed_out"],
           "wall_s": r["wall_s"], "log": base + ".log",
           "tool_errors": [l for l in lines if "==ERROR==" in l][:20],
           "tool_warnings": [l for l in lines if "==WARNING==" in l][:20]}
    if bench:
        rec["bam_output"] = bam_output.parse_last(bench, r["stdout"])
    else:
        recs = runio.program_records(r["stdout"])
        rec["program"] = recs[-1] if recs else None  # app-range replay runs the program once per pass
    if any("ERR_NVGPUCTRPERM" in l for l in rec["tool_errors"]):
        print("  ERROR: no permission for GPU performance counters: run as root, or have an admin set "
              "NVreg_RestrictProfilingToAdminUsers=0 (see profiling/README.md)", flush=True)
    return rec


def attach(s, rec, path, r, extract):
    """Record the report of THIS run (relative to the run directory; an older
    file does not count) and return what extract() makes of it; an extraction
    error goes to extract_error."""
    fresh = os.path.exists(path) and os.path.getmtime(path) >= r["t0"] - 1
    rec["report"] = os.path.relpath(path, s.rd.path) if fresh else None
    if not fresh:
        return None
    try:
        return extract()
    except Exception as e:  # any tool or parser failure: keep the record, name the error
        rec["extract_error"] = f"{type(e).__name__}: {e}"
        return None


def set_rows(rec, rows):
    """Store ncu rows with the units once per record (they repeat per row);
    rows_filter=nvtx keeps only launches inside an NVTX range."""
    if rec.get("rows_filter") == "nvtx":
        rows = [r for r in rows if r["nvtx"]]
    units = {}
    for r in rows:
        units.update(r.pop("units", {}))
    rec["units"] = units
    rec["rows"] = rows


def finish(s, rec, r, rep, has_data=True):
    """Manifest line, record, status line: failed on a non-zero exit, a timeout,
    no report of this run, an extraction error or no data in the report."""
    if r["timed_out"]:
        note = "timeout"
    elif r["rc"]:
        note = f"rc={r['rc']}"
    elif not rec.get("report"):
        note = "no report"
    else:
        note = rec.get("extract_error") or (None if has_data else "no data in the report")
    ok = note is None
    s.done(r, ok=ok, n_records=1, note=note)
    s.augment(rec, r, rep)
    runio.append_jsonl(s.rd.file("profile.jsonl"), [rec])
    print(f"  {rec['name']}: {'ok' if ok else 'FAILED ' + note} ({rec['wall_s']:.0f} s)"
          + (f" {rec['tool_errors'][:2]}" if rec["tool_errors"] else ""), flush=True)
    return rec


def run_ncu(s, name, prog, *, metrics="hit_path", sets=None, sections=None, kernel=None, clock="base", env=None,
            nvtx_only=False, rep=0, bench=None, replay="kernel", cache="all", nvtx_include=None, launch_count=None):
    """Kernel (or application) replay: every launch is serialized, so no emulator may run. Application replay
    with cache control none reruns the program once per metric pass and keeps each launch's real cache state."""
    bench, prog = prepare(s, prog, bench)
    base = files_of(s, name, rep)
    path = s.rd.file(base + ".ncu-rep")
    ml = nsight.metric_list(metrics) if metrics else None
    cmd = nsight.ncu_command(s.ncu, prog, path, metrics=None if sets or sections else ml,
                             sets=sets, sections=sections, kernel=kernel, clock=clock,
                             import_source=bool(sets or sections), replay=replay, cache=cache, nvtx_include=nvtx_include,
                             launch_count=launch_count)
    r = run(s, name, base, cmd, env, [path])
    if r is None:
        return None
    rec = base_record(s, "ncu", name, base, cmd, bench, r)
    selection = f"set:{sets}" if sets else f"sections:{','.join(sections)}" if sections else metrics
    rec.update(replay=replay, cache_control=cache, nvtx_include=nvtx_include, metrics=selection,
               clock=clock, rows_filter="nvtx" if nvtx_only else None, launch_count=launch_count)
    rows = attach(s, rec, path, r, lambda: nsight.ncu_rows(s.ncu, path)) or []
    if sets and ml:  # keep the record small; the report has everything
        keep = set(ml)
        for row in rows:
            row["metrics"] = {k: v for k, v in row["metrics"].items() if k in keep or k.startswith(("launch__", "device__"))}
            row["units"] = {k: v for k, v in row["units"].items() if k in row["metrics"]}
    set_rows(rec, rows)
    return finish(s, rec, r, rep, bool(rec["rows"]))


def run_range(s, name, prog, *, metrics="range", clock="base", env=None, rep=0, bench=None):
    """App-range replay: the program brackets the emulator's whole life with
    cudaProfilerStart/Stop; the application runs once per metric pass."""
    bench, prog = prepare(s, prog, bench)
    base = files_of(s, name, rep)
    env, outputs = dict(env or {}), []
    if bench:
        env["GPU_UBENCH_PROFILE_RANGE"] = "run"
        env["GPU_UBENCH_REPORT"] = s.rd.file(base + ".emu.jsonl")
        outputs.append(env["GPU_UBENCH_REPORT"])  # else the reports of earlier runs would count
    elif not any(x.startswith("--profile-range") for x in prog[1:]):
        prog = prog + ["--profile-range=run"]
    path = s.rd.file(base + ".ncu-rep")
    cmd = nsight.ncu_command(s.ncu, prog, path, metrics=nsight.metric_list(metrics), replay="app-range", clock=clock)
    r = run(s, name, base, cmd, env, [path] + outputs)
    if r is None:
        return None
    rec = base_record(s, "ncu-range", name, base, cmd, bench, r)
    rec.update(replay="app-range", metrics=metrics, clock=clock)
    set_rows(rec, attach(s, rec, path, r, lambda: nsight.ncu_rows(s.ncu, path)) or [])
    if bench:
        rec["emu_report"] = base + ".emu.jsonl"
        rec["emu_reports"] = runio.load_jsonl(env["GPU_UBENCH_REPORT"])[-1:]  # the last application run
    return finish(s, rec, r, rep, bool(rec["rows"]))


def run_nsys(s, name, prog, *, metrics_set=None, freq=20000, env=None, rep=0, bench=None):
    bench, prog = prepare(s, prog, bench)
    base = files_of(s, name, rep)
    out = s.rd.file(base)
    mset = metrics_set or nsight.default_metrics_set(s.gpu.name)
    cmd = nsight.nsys_command(s.nsys, prog, out, gpu_index=s.nsys_gpu, metrics_set=mset, freq=freq,
                              metrics_flag=s.nsys_flag)
    r = run(s, name, base, cmd, env, [out + ".nsys-rep", out + ".sqlite"])
    if r is None:
        return None
    rec = base_record(s, "nsys", name, base, cmd, bench, r)
    rec.update(metrics_set=mset if s.nsys_gpu is not None else None, frequency_hz=freq, nsys_gpu_index=s.nsys_gpu)
    rec["summary"] = attach(s, rec, out + ".nsys-rep", r,
                            lambda: nsight.nsys_summary(nsight.nsys_export(s.nsys, out + ".nsys-rep")))
    san = (rec["summary"] or {}).get("sanity") or {}
    if san and not san.get("ok"):
        print("  WARNING " + san["warning"], flush=True)
    return finish(s, rec, r, rep)


# ---------------------------------------------------------------------- suites

HIT_BASE = ["--cache=1g", "--dataset=4g", "--working-set=512m", "--accesses=16m", "--passes=1", "--preload=1"]
HIT_VARIANTS = [("elem", []), ("row", ["--row=4096", "--api=seq_read"]), ("row", ["--row=4096", "--api=bam_ptr"]),
                ("row", ["--row=512", "--api=bam_ptr"])]
QUEUE = ["queue_bench", "--io=4096", "--threads=16384", "--reqs=4"]
MISS = ["cache_bench", "--mode=row", "--row=4096", "--api=bam_ptr", "--dist=uniform", "--working-set=8g",
        "--cache=1g", "--dataset=16g"]
BAM_ROWS = ["artifact_block_1_intel", "artifact_cache"]


def _tag(mode, extra, dist):
    return "_".join([mode] + [e.split("=", 1)[1] for e in extra] + [dist])


def suite_hit(s, a, rep):
    """Hit path: BaM kernel vs direct kernel on a preloaded cache (F4)."""
    for mode, extra in HIT_VARIANTS:
        for dist in ("uniform", "zipf"):
            run_ncu(s, f"hit_{_tag(mode, extra, dist)}",
                    ["cache_bench", f"--mode={mode}", *extra, f"--dist={dist}", *HIT_BASE, "--label=hit"],
                    metrics="hit_path", kernel="regex:elem_kernel|row_kernel", clock=a.clock, rep=rep)
    if not a.quick:  # full sets with source counters, for the Nsight Compute UI
        for mode, extra in (HIT_VARIANTS[0], HIT_VARIANTS[2]):
            run_ncu(s, f"hitfull_{_tag(mode, extra, 'uniform')}",
                    ["cache_bench", f"--mode={mode}", *extra, "--dist=uniform", *HIT_BASE, "--label=hitfull"],
                    metrics="hit_path", sets="full", kernel="regex:elem_kernel|row_kernel", clock=a.clock, rep=rep)


def suite_atomic(s, a, rep):
    """Contended atomics per target set: slices used, rate per hot slice (F2)."""
    run_ncu(s, "atomic", ["atomic_probe", "--targets=same,sector,line,lines2,lines8,lines32,spread",
                          "--ops=red,add,cas", "--warps=full", "--iters=64", "--label=atomic"],
            metrics="atomics", kernel="regex:atomic_kernel", clock=a.clock, nvtx_only=True, rep=rep)


def suite_range(s, a, rep):
    """GPU-wide totals of runs with the emulator (miss path), plus the
    emulator-only baseline that the summary subtracts (F3, F6, BaM programs)."""
    if not a.bam_only:
        run_range(s, "range_idle_100ms", ["queue_bench", "--threads=0", "--idle-ms=100", "--label=idle"],
                  clock=a.clock, rep=rep)
        run_range(s, "range_queue_raw_optane4k", QUEUE + ["--ssd=optane", "--label=raw"], clock=a.clock, rep=rep)
        run_range(s, "range_queue_bam_optane4k", QUEUE + ["--ssd=optane", "--path=bam", "--label=bam"],
                  clock=a.clock, rep=rep)
        run_range(s, "range_queue_raw_ideal", QUEUE + ["--ssd=ideal", "--data=none", "--label=ideal"],
                  clock=a.clock, rep=rep)
        run_range(s, "range_cache_miss", MISS + ["--accesses=16m", "--passes=2", "--warmup=0", "--direct=0",
                                                 "--label=miss"], clock=a.clock, rep=rep)
    if not a.quick:
        for row in a.bam_rows.split(","):
            prog, env, bench = bam_row(s, row)
            if prog:
                run_range(s, f"range_{row}", prog, metrics=a.range_metrics, env=env, clock=a.clock, rep=rep,
                          bench=bench)


def suite_nsys(s, a, rep):
    """Timelines with GPU metrics: emulator and workload overlap, per-pass and
    per-kernel SM/DRAM activity, BaM programs' kernels."""
    if not a.bam_only:
        run_nsys(s, "nsys_queue_raw_optane4k", QUEUE + ["--ssd=optane", "--label=raw"], freq=a.freq, rep=rep)
        run_nsys(s, "nsys_cache_hit_bam_ptr_4k", ["cache_bench", "--mode=row", "--row=4096", "--api=bam_ptr",
                                                  "--dist=uniform", *HIT_BASE[:-2], "--passes=3", "--preload=1",
                                                  "--label=hit"], freq=a.freq, rep=rep)
        run_nsys(s, "nsys_cache_miss", MISS + ["--accesses=64m", "--passes=3", "--warmup=0", "--label=miss"],
                 freq=a.freq, rep=rep)
    if not a.quick:
        for row in a.bam_rows.split(","):
            prog, env, bench = bam_row(s, row)
            if prog:
                run_nsys(s, f"nsys_{row}", prog, env=env, freq=a.freq, rep=rep, bench=bench)


SUITES = {"hit": suite_hit, "atomic": suite_atomic, "range": suite_range, "nsys": suite_nsys}

# ------------------------------------------------------------------- summarize


def _m(row, k, default=None):
    """A numeric metric of an ncu row (older records kept text values in metrics)."""
    v = num((row or {}).get("metrics", {}).get(k)) if row else None
    return default if v is None else v


def _fmt(v, nd=2):
    if v is None:
        return "-"
    if isinstance(v, str):
        return v
    a = abs(v)
    return f"{v:.{nd}e}" if a and (a >= 1e6 or a < 1e-2) else f"{v:.{nd}f}"


def _run_name(r):
    return r["name"] + (f" (rep {r['rep']})" if r.get("rep") else "")


def _errors(r):
    return (r.get("tool_errors") or r.get("errors") or [])[:1] or [r.get("extract_error") or "no rows"]


STALLS = ["long_scoreboard", "lg_throttle", "membar", "branch_resolving", "sleeping", "wait", "short_scoreboard",
          "mio_throttle", "drain", "no_instruction", "not_selected", "selected", "math_pipe_throttle",
          "dispatch_stall", "misc"]


def summarize_hit(recs):
    recs = [r for r in recs if r["tool"] == "ncu" and r["name"].startswith("hit_")]
    if not recs:
        return None
    t = Table(f"Nsight Compute, hit path (kernel replay, clocks {recs[0].get('clock')}): BaM kernel vs direct kernel",
              ["run", "bam us", "direct us", "x", "inst x", "thr/ins", "atom/w", "L2rd x", "dram x", "L1hit%",
               "top BaM stalls (cycles per issue)"])
    for r in recs:
        rows = r.get("rows") or []
        bam = next((x for x in rows if any(n.startswith("bam pass") for n in x["nvtx"])), None)
        dr = next((x for x in rows if any(n.startswith("direct pass") for n in x["nvtx"])), None)
        if not bam:
            t.add(_run_name(r)[4:], *[None] * 9, f"no BaM kernel row: {_errors(r)}")
            continue
        words = g(r, "program", "result", "words_per_pass")
        ratio = lambda k: (_m(bam, k) / _m(dr, k)) if dr and _m(dr, k) and _m(bam, k) is not None else None
        st = sorted(((_m(bam, f"smsp__average_warps_issue_stalled_{n}_per_issue_active.ratio", 0), n)
                     for n in STALLS), reverse=True)[:3]
        t.add(_run_name(r)[4:], _fmt(_m(bam, "gpu__time_duration.sum", 0) / 1e3, 1),
              _fmt(_m(dr, "gpu__time_duration.sum", 0) / 1e3, 1) if dr else None,
              _fmt(ratio("gpu__time_duration.sum"), 1), _fmt(ratio("smsp__inst_executed.sum"), 1),
              _fmt(_m(bam, "smsp__thread_inst_executed_per_inst_executed.ratio"), 1),
              _fmt(_m(bam, "lts__t_sectors_op_atom.sum", 0) / words if words else None, 2),
              _fmt(ratio("lts__t_sectors_op_read.sum"), 1), _fmt(ratio("dram__bytes_read.sum"), 1),
              _fmt(_m(bam, "l1tex__t_sector_hit_rate.pct"), 1), ", ".join(f"{n} {v:.0f}" for v, n in st))
    return t


def summarize_atomic(recs):
    out = []
    for r in [r for r in recs if r["tool"] == "ncu" and r["name"].startswith("atomic")]:
        t = Table(f"Nsight Compute, atomics {_run_name(r)} (kernel replay, clocks {r.get('clock')}; measured launches)",
                  ["target/op/lanes", "us", "L2 ops", "ops/ns", "slices", "used", "ops/L2clk/hot slice",
                   "atom unit busy %"])
        for row in r.get("rows") or []:
            if not row["nvtx"]:
                continue  # warm-up launch
            d = _m(row, "gpu__time_duration.sum", 0) * 1e-9
            clk = _m(row, "lts__cycles_elapsed.avg.per_second", 0)
            tot = _m(row, "lts__t_sectors_op_atom.sum", 0) + _m(row, "lts__t_sectors_op_red.sum", 0)
            avg = _m(row, "lts__t_sectors_op_atom.avg", 0) + _m(row, "lts__t_sectors_op_red.avg", 0)
            mx = max(_m(row, "lts__t_sectors_op_atom.max", 0), _m(row, "lts__t_sectors_op_red.max", 0))
            busy = _m(row, "lts__d_atomic_input_cycles_active.max", 0)
            t.add(row["nvtx"][-1].rsplit("/warps", 1)[0], fmt(d * 1e6, ".1f"), fmt(tot, ".0f"),
                  fmt(tot / d / 1e9, ".2f") if d else None, fmt(tot / avg, ".0f") if avg else None,
                  fmt(tot / mx, ".1f") if mx else None, fmt(mx / (d * clk), ".3f") if d and clk else None,
                  fmt(100 * busy / (d * clk), ".1f") if d and clk else None)
        out.append(t)
    return out


RANGE_KEYS = [("inst", "smsp__inst_executed.sum"), ("L2atom", "lts__t_sectors_op_atom.sum"),
              ("L2red", "lts__t_sectors_op_red.sum"), ("L2rd", "lts__t_sectors_op_read.sum"),
              ("L2wr", "lts__t_sectors_op_write.sum"), ("DRAMrdB", "dram__bytes_read.sum"),
              ("DRAMwrB", "dram__bytes_write.sum")]


def _emu(r):
    return g(r, "program", "emu") or g(r, "emu_reports", -1, "emu") or {}


def _emu_config(r):
    e = _emu(r)
    return e.get("emu_ctas"), e.get("emu_warps_per_cta"), e.get("n_queues")


def summarize_range(recs):
    """Per device command. gpu_emulator programs: minus the rate x duration of an
    emulator-only baseline with the same emulator (CTAs, warps, queues). BaM's
    programs: raw totals, because their range also holds the program's setup
    (allocations, memsets), during which the emulator polls at a different rate."""
    recs = [r for r in recs if r["tool"] == "ncu-range"]
    if not recs:
        return None
    rates = {}
    for r in recs:
        if g(r, "program", "config", "idle_ms") and r.get("rows"):
            d = _m(r["rows"][0], "gpu__time_duration.sum", 0)
            if d and _emu_config(r) not in rates:
                rates[_emu_config(r)] = (r, {k: _m(r["rows"][0], k, 0) / d for _, k in RANGE_KEYS})
    t = Table("Nsight Compute, app-range: GPU-wide over the emulator's life, per device command",
              ["run", "ms", "commands"] + [n for n, _ in RANGE_KEYS] + ["basis"])
    for r in recs:
        if not r.get("rows"):
            t.add(_run_name(r), *[None] * (len(RANGE_KEYS) + 2), f"no range profiled: {_errors(r)}")
            continue
        row = r["rows"][0]
        d = _m(row, "gpu__time_duration.sum", 0)
        n = _emu(r).get("completed")
        base = rates.get(_emu_config(r))
        if base and base[0] is r:
            vals = [_m(row, k, 0) / (d / 1e6) if d else None for _, k in RANGE_KEYS]
            basis = "emulator alone: totals per ms (the baseline)"
        elif "bam_output" in r:
            vals = [_m(row, k, 0) / n if n else None for _, k in RANGE_KEYS]
            basis = "BaM program: raw totals incl. setup, not subtracted"
        elif base:
            vals = [(_m(row, k, 0) - base[1][k] * d) / n if n else None for _, k in RANGE_KEYS]
            basis = f"minus {base[0]['name']}"
        else:
            vals = [_m(row, k, 0) / n if n else None for _, k in RANGE_KEYS]
            ctas, warps, queues = _emu_config(r)
            basis = f"raw: no baseline with {ctas} emulator CTAs x {warps} warps, {queues} queues"
        t.add(_run_name(r), fmt(d / 1e6, ".2f"), n, *[_fmt(v, 1) for v in vals], basis)
    return t


GPU_KEYS = [("SM act%", "SM Active"), ("SM iss%", "SM Issue"), ("warps%", "Compute Warps in Flight [Throughput"),
            ("unalloc%", "Unallocated Warps in Active SMs [Throughput"), ("DRAMrd%", "DRAM Read Bandwidth"),
            ("DRAMwr%", "DRAM Write Bandwidth"), ("PCIeRX%", "PCIe RX"), ("GPC MHz", "GPC Clock")]


def summarize_nsys(recs):
    out = []
    for r in [r for r in recs if r["tool"] == "nsys" and r.get("summary")]:
        sm = r["summary"]
        san = sm.get("sanity") or {}
        ks = ", ".join(f"{k} x{v['count']} {v['mean_ms']:.3f} ms" for k, v in sm["kernels"].items())
        t = Table(f"nsys {_run_name(r)} (GPU metrics {r.get('metrics_set')} @ {r.get('frequency_hz')} Hz; sanity "
                  f"{'ok' if san.get('ok') else 'FAILED: ' + san.get('warning', 'no samples')})",
                  ["window", "ms"] + [n for n, _ in GPU_KEYS], notes=[f"kernels: {ks}"])
        for w in sm["windows"]:
            vals = []
            for _, prefix in GPU_KEYS:
                v = next((x for k, x in w["metrics"].items() if k.startswith(prefix)), None)
                vals.append(v / 1e6 if (v is not None and prefix == "GPC Clock" and v > 1e5) else v)
            t.add((w["name"] + (f" x{w['instances']}" if w["instances"] > 1 else ""))[:40], fmt(w["dur_ms"], ".2f"),
                  *[_fmt(v, 1) for v in vals])
        out.append(t)
    return out


def summarize_checks(recs):
    """Profile records whose run or program failed a check."""
    t = Table("profile runs with warnings", ["run", "tool", "flags"])
    fl = checks.Flags()
    for r in recs:
        ws = checks.all_warnings(r) if "run_id" in r else checks.warnings(r)  # older records: tool lines
        if ws:
            t.add(_run_name(r), r["tool"], fl.add(ws))
    t.notes += fl.notes()
    return t if t.rows else None


def locate(d, path):
    """A report path of a record: relative to the run directory, or an older
    absolute path, also found by its name when the directory moved."""
    if not path:
        return None
    for cand in (path if os.path.isabs(path) else os.path.join(d, path), os.path.join(d, os.path.basename(path))):
        if os.path.exists(cand):
            return cand
    return None


def reextract(d):
    """Recompute rows/summary of every record from its report (after a change
    of the extraction code) and rewrite profile.jsonl atomically."""
    f = os.path.join(d, "profile.jsonl")
    recs = runio.load_jsonl(f)
    ncu, nsys = nsight.find_tool("ncu")[0], nsight.find_tool("nsys")[0]
    for r in recs:
        rep = locate(d, r.get("report"))
        if not rep:
            continue
        try:
            if rep.endswith(".ncu-rep"):
                if (r.get("metrics") or "").startswith("set:"):
                    continue  # full-set rows were filtered at run time; keep them
                set_rows(r, nsight.ncu_rows(ncu, rep))
            elif rep.endswith(".nsys-rep"):
                sq = rep[:-len(".nsys-rep")] + ".sqlite"
                r["summary"] = nsight.nsys_summary(sq if os.path.exists(sq) else nsight.nsys_export(nsys, rep))
            r.pop("extract_error", None)
        except Exception as e:  # keep the others; name the error
            r["extract_error"] = f"{type(e).__name__}: {e}"
    runio.write_jsonl(f, recs)


def summarize(path, form="text"):
    f = path if path.endswith(".jsonl") else os.path.join(path, "profile.jsonl")
    if not os.path.exists(f):
        raise SystemExit(f"{f}: no profile records")
    recs = runio.load_jsonl(f)
    tables = [summarize_hit(recs), *summarize_atomic(recs), summarize_range(recs), *summarize_nsys(recs),
              summarize_checks(recs)]
    print(report.render([t for t in tables if t is not None], form), end="")


# ------------------------------------------------------------------------ main


def cmd_check(a):
    for t in ("ncu", "nsys"):
        sel = nsight.find_tool(t)
        print(f"{t}: using {nsight.version_str(sel[1])} {sel[0]}")
        for v, p in nsight.find_tools(t):
            print(f"    installed {nsight.version_str(v)} {p}")
    adm = profiling_admin_only()
    print(f"driver RmProfilingAdminOnly = {adm}"
          + ("  (non-root users may read counters)" if adm == 0 else "  (root only: see README)" if adm else ""))
    ncu = nsight.find_tool("ncu")[0]
    for name in ("hit_path", "atomics", "range"):
        bad = nsight.validate_metrics(ncu, nsight.metric_list(name), a.chips.split(","))
        print(f"metrics/{name}.txt: " + ", ".join(f"{c} {'ok' if not m else 'MISSING ' + ','.join(m)}"
                                                  for c, m in bad.items()))
    if a.gpu is None:
        return 0
    s = session(a, "profile_check")
    try:
        r1 = run_ncu(s, "check_ncu", ["atomic_probe", "--targets=same", "--ops=red", "--warps=full", "--iters=8"],
                     metrics="atomics", kernel="regex:atomic_kernel", clock=a.clock)
        r2 = run_range(s, "check_range", ["queue_bench", "--threads=0", "--idle-ms=20"], clock=a.clock)
        r3 = run_nsys(s, "check_nsys", ["atomic_probe", "--targets=spread", "--ops=add", "--warps=full",
                                        "--iters=4096"])
    finally:
        code = s.finish()
    if not s.dry_run:
        ok = [bool(r1 and r1["rows"]), bool(r2 and r2["rows"]), bool(r3 and g(r3, "summary", "sanity", "ok"))]
        print(f"kernel replay {'ok' if ok[0] else 'FAILED'}; app-range replay {'ok' if ok[1] else 'FAILED'}; "
              f"nsys GPU metrics {'ok' if ok[2] else 'FAILED'}")
        code = code or (0 if all(ok) else 1)
    return code


def main():
    argv = sys.argv[1:]
    prog = []
    if "--" in argv:
        i = argv.index("--")
        argv, prog = argv[:i], argv[i + 1:]
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    common = argparse.ArgumentParser(add_help=False)
    runio.add_common_args(common, label="profile", timeout=3600,
                          emu_help="emulator SMs: --emu-sms of queue_bench/cache_bench, GPU_UBENCH_EMU_SMS of BaM "
                                   "rows (default: the program's own; BaM rows 2)")
    common.add_argument("--name", help="report name (default from the program)")
    common.add_argument("--clock", default="base", choices=["base", "none"],
                        help="ncu --clock-control: base locks the SM clock to base (default), none leaves boost on")
    common.add_argument("--build", default="build", help="build directory of the programs (default build)")
    common.add_argument("--binary", action="append", default=[], metavar="BENCH=PATH",
                        help="run BaM's BENCH from PATH (repeatable)")
    p = sub.add_parser("check", parents=[common], help="tools, permissions, metric names; with --gpu a short run "
                                                       "of each method")
    p.add_argument("--chips", default=CHIPS)
    p = sub.add_parser("ncu", parents=[common], help="kernel replay")
    p.add_argument("--metrics", default="hit_path", help="metrics/<name>.txt or a file")
    p.add_argument("--set", help="ncu section set instead of a metric list (e.g. full)")
    p.add_argument("--section", action="append", default=[], help="ncu section instead of a metric list (repeatable)")
    p.add_argument("--kernel", help="--kernel-name filter, e.g. regex:row_kernel")
    p.add_argument("--launch-count", type=int, help="limit matching kernel launches (default: all)")
    p.add_argument("--replay", default="kernel", choices=["kernel", "application"],
                   help="ncu --replay-mode (application: one program run per metric pass)")
    p.add_argument("--cache-control", default="all", choices=["all", "none"],
                   help="ncu --cache-control (none keeps the caches as the program left them)")
    p.add_argument("--nvtx-include", action="append", default=[], metavar="PATTERN",
                   help="ncu --nvtx-include, e.g. 'direct pass 1/' (repeatable)")
    p = sub.add_parser("range", parents=[common], help="app-range replay over the emulator's life")
    p.add_argument("--metrics", default="range")
    p = sub.add_parser("nsys", parents=[common], help="timeline + GPU metrics")
    p.add_argument("--metrics-set", help="nsys --gpu-metrics-set (default from the GPU name)")
    p.add_argument("--freq", type=int, default=20000, help="GPU metrics sampling rate (Hz, <= 200000)")
    p = sub.add_parser("suite", parents=[common], help="predefined profiling runs")
    p.add_argument("suite", choices=list(SUITES) + ["all"])
    p.add_argument("--quick", action="store_true", help="skip the full-set reports and BaM programs")
    p.add_argument("--bam-rows", default=",".join(BAM_ROWS),
                   help="run_bam_suite.py rows (artifact or suite) for range and nsys (default %(default)s)")
    p.add_argument("--bam-only", action="store_true", help="range and nsys: only the BaM rows")
    p.add_argument("--range-metrics", default="range", help="metrics/<name>.txt or a file for the BaM rows' range runs")
    p.add_argument("--freq", type=int, default=20000)
    p = sub.add_parser("extract", help="report(s) -> JSON on stdout")
    p.add_argument("reports", nargs="+")
    p = sub.add_parser("summarize", help="tables from <dir>/profile.jsonl")
    p.add_argument("dir")
    p.add_argument("--reextract", action="store_true", help="recompute the records from the reports first")
    p.add_argument("--format", choices=report.FORMATS, default="text")
    p.add_argument("--markdown", action="store_const", const="md", dest="format", help="same as --format md")
    a = ap.parse_args(argv)

    if a.cmd == "check":
        sys.exit(cmd_check(a))
    if a.cmd == "summarize":
        if a.reextract:
            reextract(a.dir)
        return summarize(a.dir, a.format)
    if a.cmd == "extract":
        ncu, nsys = nsight.find_tool("ncu")[0], nsight.find_tool("nsys")[0]
        for rep in a.reports:
            if rep.endswith(".ncu-rep"):
                data = nsight.ncu_rows(ncu, rep)
            elif rep.endswith(".nsys-rep"):
                data = nsight.nsys_summary(nsight.nsys_export(nsys, rep))
            else:
                data = nsight.nsys_summary(rep)
            print(json.dumps({"report": rep, "data": data}))
        return
    if a.cmd != "suite" and not prog:
        raise SystemExit("give the program after --, e.g. profile.py ncu -- cache_bench --preload=1")
    s = session(a, "profile" if a.cmd != "suite" else f"profile_{a.suite}")
    try:
        for rep in range(a.repeat):
            if a.cmd == "suite":
                for name in (list(SUITES) if a.suite == "all" else [a.suite]):
                    SUITES[name](s, a, rep)
                continue
            name = a.name or os.path.basename(prog[0])
            if a.cmd == "ncu":
                run_ncu(s, name, prog, metrics=a.metrics, sets=a.set, sections=a.section,
                        kernel=a.kernel, clock=a.clock, rep=rep,
                        replay=a.replay, cache=a.cache_control, nvtx_include=a.nvtx_include,
                        launch_count=a.launch_count)
            elif a.cmd == "range":
                run_range(s, name, prog, metrics=a.metrics, clock=a.clock, rep=rep)
            else:
                run_nsys(s, name, prog, metrics_set=a.metrics_set, freq=a.freq, rep=rep)
    finally:
        code = s.finish()
    if not s.dry_run and os.path.exists(s.rd.file("profile.jsonl")):
        summarize(s.rd.path)
    sys.exit(code)


if __name__ == "__main__":
    main()
