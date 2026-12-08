#!/usr/bin/env python3
"""Run BaM's own benchmark programs against the emulated SSD, with the rows
the GIDS simulator runs.

    scripts/run_bam_suite.py --gpu 3                  # every row
    scripts/run_bam_suite.py --gpu 3 --only suite     # the simulator suite's 30 rows
    scripts/run_bam_suite.py --gpu 3 --only artifact  # the BaM artifact's own commands
    scripts/run_bam_suite.py --list                   # rows and their feasibility
    scripts/run_bam_suite.py --dry-run                # the commands, with their environment

Binaries: `make bam` (build/bam/<bench>: third_party/bam/benchmarks compiled
unmodified against bam_emu plus src/auto_emu.cu); --build DIR takes them from
DIR/bam, --binary BENCH=PATH replaces one.

Rows (ubench/bam/rows.py)
- suite: AccelSim2-GIDS/gids/scripts/run_bam_artifact_suite.py build_plan(),
  same BaM arguments; inputs are copies of the simulator's generated inputs
  (ring graphs with CPU references, u64 payloads) in gpu_emulator/inputs.
- artifact: the commands of the BaM artifact logs
  (AccelSim2-GIDS/gids/calibration/artifact_logs/bam_asplosaoe); the logs'
  results are recorded next to ours, run by run.

Emulated device per row: the simulator row's device envelope (Optane 512 B /
4 KiB -> `optane`, Samsung -> `samsung980`; rows without one run under the
calibrated profile's Optane); --lat-model sets the latency model of every
row. Payload: `pattern` (word w holds w) for benchmarks that do not depend
on data values; otherwise an SSD image derived with the simulator's rule
(run_bam_benchmark.py derive_ssd_image: the file BaM opens, after its
16-byte EMOGI header, at the -l/-w/-A/-B offset; readwrite stores the raw
file), in GPU memory or, with --backing host, in pinned host memory. Rows
that do not fit, whose inputs are missing (the public graphs, looked up in
the checkout named by GIDS_SIM_MAIN), or readwrite_read without a
readwrite_write that passed in the same run are NOT_RUNNABLE.

Verdicts (ubench/bam/verify.py): VERIFIED (passed a result check), RAN (no
check for that row), FAIL, NOT_RUNNABLE. Output in the run directory:
rows.jsonl, <row>.log, <row>.emu.jsonl (the emulator's reports), manifest.jsonl,
commands.txt, environment_<run_id>.json. Exit status 1 if a row failed.
"""
import argparse
import glob
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ubench import ROOT, gpu as gpumod, provenance, runio  # noqa: E402
from ubench.bam import inputs, output, plan as planmod, rows as rowsmod, verify  # noqa: E402

GIB = planmod.GIB


def _rel(path):
    path = os.path.abspath(path)
    return os.path.relpath(path, ROOT) if path.startswith(ROOT + os.sep) else path


def not_runnable(row, p, why):
    rec = {"name": row["name"], "group": row["group"], "bench": row["bench"], "verdict": "NOT_RUNNABLE",
           "reason": why, "need_gib": p["need_bytes"] / GIB, "image_gib": p["image_bytes"] / GIB, "backing": p["backing"]}
    for k in ("artifact", "artifact_log"):
        if row.get(k):
            rec[k] = row[k]
    return rec


def run_row(s, row, p, args, saved, rep, prog):
    """Run one row; its record (None in a dry run)."""
    name, bench, out = row["name"], row["bench"], s.rd.path
    base = name if args.repeat == 1 else f"{name}.rep{rep}"
    report = os.path.join(out, base + ".emu.jsonl")
    argv, rw_input, image, image_save = list(row["args"]), None, None, None
    if bench == "readwrite":  # BaM writes <input>.nvme next to its input: keep it in the run directory
        rw_input = os.path.join(out, os.path.basename(p["vals"]["input"]))
        argv = planmod.with_arg(argv, "-f", rw_input)
        if name == "readwrite_read":
            image = saved["readwrite_write"]
    if name == "readwrite_write" or bench == "vectoradd":
        image_save = os.path.join(out, base + "_image")
    if not s.dry_run:
        stale = [report] + (glob.glob(glob.escape(image_save) + ".r*") if image_save else [])
        stale += [rw_input + ".nvme"] if rw_input else []
        for f in stale:
            if os.path.exists(f):
                os.remove(f)
        if rw_input:
            inputs.copy_into(p["vals"]["input"], out)
        if name == "readwrite_read":  # BaM opens <input>.nvme with O_RDWR and no O_CREAT
            with open(rw_input + ".nvme", "wb") as f:
                f.write(b"\0" * os.path.getsize(rw_input))
    env = rowsmod.row_env(row, p, emu_sms=args.emu_sms, lat_model=args.lat_model, backing=args.backing,
                          report=report, image=image, image_save=image_save)
    cmd = [prog] + argv
    r = s.run(name, cmd, env=env, timeout=args.timeout, cwd=out)
    if r is None:
        if name == "readwrite_write":
            saved[name] = "<the image readwrite_write saves>"
        return None
    with open(os.path.join(out, base + ".log"), "w", encoding="utf-8") as f:
        f.write(r["stdout"] + "\n--- stderr ---\n" + r["stderr"])
    metrics = output.parse_output(bench, r["stdout"])
    reports = runio.load_jsonl(report)
    last = reports[-1] if reports else {}
    rec = {"name": name, "group": row["group"], "bench": bench, "ssd": row["ssd"], "data": p["data"],
           "backing": args.backing, "lat_model": r["env"].get("GPU_UBENCH_SSD_LAT_MODEL", "max"),
           "command": cmd, "binary": _rel(prog), "binary_sha256": provenance.sha256_file(prog, None),
           "image": env.get("GPU_UBENCH_SSD_IMAGE", ""), "need_gib": p["need_bytes"] / GIB,
           "image_gib": p["image_bytes"] / GIB, "inputs": {_rel(f): provenance.file_info(f) for f in p["files"]},
           "log": base + ".log", "wall_s": r["wall_s"], "rc": r["rc"], "timed_out": r["timed_out"], "metrics": metrics,
           "emu": last.get("emu"), "emu_starts": len(reports),
           "emu_total": {k: sum((x.get("emu") or {}).get(k) or 0 for x in reports)
                         for k in ("fetched", "completed", "write_commands")}}
    for k in ("git", "bam_sha256", "device", "cmdline", "env"):  # the program's own view (auto_emu's report)
        if k in last:
            rec[k] = last[k]
    errors = verify.run_errors(bench, r, metrics, reports)
    checks = [] if errors and (r["timed_out"] or r["rc"] != 0) else verify.result_checks(
        row, p, metrics, rw_input=rw_input, saved_image=last.get("saved_image"), image_save=image_save)
    rec.update(checks=checks, errors=errors + [f"{c['check']}: {c['detail']}" for c in checks if not c["ok"]],
               verdict=verify.verdict(errors, checks))
    for k in ("artifact", "artifact_log", "note"):
        if row.get(k):
            rec[k] = row[k]
    if name == "readwrite_write" and rec["verdict"] != "FAIL" and last.get("saved_image"):
        saved[name] = last["saved_image"]
    s.done(r, ok=rec["verdict"] != "FAIL", n_records=1, note=rec["verdict"])
    return s.augment(rec, r, rep)


def gpu_free(s):
    """Free memory of the session's GPU (None if unknown, e.g. a dry run without nvidia-smi)."""
    try:
        return gpumod.memory(s.gpu)[0] if s.gpu.resolved else None
    except gpumod.GpuError as e:
        if not s.dry_run:
            raise SystemExit(f"error: {e}")
        return None


def list_rows(rows, args, binaries):
    try:
        g = gpumod.resolve_gpu(args.gpu or runio.default_gpu_spec(os.environ))
        free = gpumod.memory(g)[0]
        print(f"GPU {g.index}: {g.name} {g.bus_id}, {free / GIB:.1f} GiB free; backing {args.backing}")
    except gpumod.GpuError as e:
        runio.warn(f"{e}: GPU memory not checked")
        free = None
    host = planmod.host_available()
    names = {r["name"] for r in rows}
    for row in rows:
        p = planmod.plan(row, args.backing)
        why = planmod.infeasible(p, free, host)
        if not why and row["name"] == "readwrite_read" and "readwrite_write" not in names:
            why = "needs readwrite_write in the same run"
        note = "  (inputs are generated at run time)" if p["pending"] and not why else ""
        missing = "" if os.path.exists(binaries[row["bench"]]) else f"  (no binary {_rel(binaries[row['bench']])})"
        print(f"{row['group']:<9}{row['name']:<38}{row['bench']:<14}{row['ssd']:<11}{p['data']:<8}"
              f"need {p['need_bytes'] / GIB:6.2f} GiB  {'NOT RUNNABLE: ' + why if why else 'OK'}{note}{missing}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    runio.add_common_args(ap, label="bam", timeout=1800, emu_sms=2, emu_help="emulator SMs (GPU_UBENCH_EMU_SMS; default 2)")
    ap.add_argument("--only", choices=["suite", "artifact", "custom"], help="one group")
    ap.add_argument("--extra-rows", metavar="FILE",
                    help="JSON lines of custom rows {name, bench, ssd, args[, env]} (group custom)")
    ap.add_argument("--rows", help="comma list of row names (substring match)")
    ap.add_argument("--list", action="store_true", help="print rows and feasibility only")
    ap.add_argument("--backing", choices=["gpu", "host"], default="gpu",
                    help="SSD image in GPU memory or pinned host memory (GPU_UBENCH_SSD_BACKING)")
    ap.add_argument("--lat-model", choices=["max", "sum"],
                    help="latency model of every row (GPU_UBENCH_SSD_LAT_MODEL; default the emulator's, max)")
    ap.add_argument("--build", default="build", help="build directory with bam/<bench> (default build)")
    ap.add_argument("--binary", action="append", default=[], metavar="BENCH=PATH",
                    help="run BENCH from PATH (repeatable), e.g. cache=build/exp/cache_reg32")
    args = ap.parse_args()

    overrides = {}
    for b in args.binary:
        bench, eq, path = b.partition("=")
        if not eq or not bench or not path:
            ap.error(f"--binary {b}: want BENCH=PATH")
        overrides[bench] = path
    rows = rowsmod.select(args.only, args.rows, make=not (args.list or args.dry_run), extra=args.extra_rows)
    if not rows:
        sys.exit("no rows selected")
    build = args.build if os.path.isabs(args.build) else os.path.join(ROOT, args.build)
    binaries = {b: rowsmod.binary(b, build, overrides) for b in sorted({r["bench"] for r in rows})}
    unknown = sorted(set(overrides) - set(binaries))
    if unknown:
        runio.warn(f"--binary for benches not in the selected rows: {unknown}")
    if args.list:
        return list_rows(rows, args, binaries)
    missing = [_rel(p) for p in binaries.values() if not os.path.exists(p)]
    if missing and not args.dry_run:
        sys.exit(f"missing binaries {missing}; run `make bam` in {ROOT}")

    s = runio.Session(args, script="run_bam_suite.py", label="bam", binaries=sorted(set(binaries.values())),
                      build=build, extra={"backing": args.backing, "lat_model": args.lat_model,
                                          "bam_binaries": {b: _rel(p) for b, p in binaries.items()}})
    rows_file = s.rd.file("rows.jsonl")
    counts = {}
    try:
        for rep in range(args.repeat):
            saved = {}
            for row in rows:
                p = planmod.plan(row, args.backing)
                why = planmod.infeasible(p, gpu_free(s), planmod.host_available())
                if not why and row["name"] == "readwrite_read" and "readwrite_write" not in saved:
                    why = "needs the image of a readwrite_write that passed in this run"
                if not why and row.get("ref") and not s.dry_run:
                    bad = inputs.check_graph(row["ref"][:-len(".ref.json")])
                    why = f"inputs do not match their reference sha256: {bad}" if bad else ""
                if why:
                    print(f"NOT_RUNNABLE {row['name']:<38} {why}", flush=True)
                    if not s.dry_run:
                        rec = dict(not_runnable(row, p, why), run_id=s.run_id, rep=rep)
                        runio.append_jsonl(rows_file, [rec])
                    counts["NOT_RUNNABLE"] = counts.get("NOT_RUNNABLE", 0) + 1
                    continue
                rec = run_row(s, row, p, args, saved, rep, binaries[row["bench"]])
                if rec is None:
                    continue
                runio.append_jsonl(rows_file, [rec])
                counts[rec["verdict"]] = counts.get(rec["verdict"], 0) + 1
                e = rec["emu"] or {}
                print(f"{rec['verdict']:<8} {row['name']:<38} {rec['wall_s']:7.1f}s  "
                      f"{json.dumps({k: v for k, v in rec['metrics'].items() if k != 'runs'})[:150]}"
                      f"  emu_cmds={e.get('completed')} lag_us={(e.get('post_lag_mean_ns') or 0) / 1e3:.1f}"
                      + (f"  errors={rec['errors']}" if rec["errors"] else ""), flush=True)
    finally:
        code = s.finish()
    if not s.dry_run:
        print(counts)
    sys.exit(code)


if __name__ == "__main__":
    main()
