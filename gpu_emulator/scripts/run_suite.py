#!/usr/bin/env python3
"""Run gpu_emulator suites and collect JSONL results.

    scripts/run_suite.py env                 # env_probe (run first on a new GPU)
    scripts/run_suite.py smoke               # a few minutes: every benchmark once
    scripts/run_suite.py queue               # BaM queue protocol sweeps
    scripts/run_suite.py cache               # BaM page-cache sweeps
    scripts/run_suite.py atomic              # contended atomics
    scripts/run_suite.py all                 # queue, cache and atomic
    scripts/run_suite.py commands --commands FILE   # the commands of a file (experiments)

Nsight Compute on the hit path (the retired ncu-cache suite) is
`profiling/profile.py suite hit`.

Each program writes its records to a file of its own command; they get
run_id, rep, cmd_id, gpu_state (before and after), env and warnings and are
appended to <out>/<suite>.jsonl. The run directory also gets
environment_<run_id>.json (GPU, driver, nvcc, git and source revision,
binary and staged BaM hashes, inherited variables), the nvidia-smi -q text,
manifest.jsonl (one line per command, failed ones too) and commands.txt.
Before every command the GPU must be free (no other compute process, little
memory in use: contexts time-slice, which shows up as ~2 ms stalls);
env_probe runs first and stops the run on lazy module loading, SMs the
emulator cannot hold or stalls over 100 us. --force runs anyway and marks the
records. Exit status 1 if a command failed (exit 1: data check, 2: error,
3: timeout) or timed out.
"""
import argparse
import os
import shlex
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ubench import ROOT, checks, runio  # noqa: E402
from ubench.records import g  # noqa: E402

PROGS = ("env_probe", "queue_bench", "cache_bench", "atomic_probe", "page_probe")
EMU_PROGS = ("queue_bench", "cache_bench")
EXIT = {1: "data check failed", 2: "error", 3: "timeout or abort"}


def queue_cmds(quick=False):
    # Protocol ceiling (no payload, infinitely fast device), then the two
    # reviewed device envelopes, over outstanding commands (threads).
    cmds, threads = [], [256, 4096, 65536] if quick else [32, 256, 1024, 4096, 16384, 65536, 131072]
    q = lambda params: cmds.append(("queue", "queue_bench", params))
    for path in (["raw"] if quick else ["raw", "bam"]):
        for t in threads:
            q({"path": path, "ssd": "ideal", "data": "none", "emu-sms": 4, "threads": t, "reqs": 16, "label": "ceiling"})
    for ssd, io_bytes in ([("optane", 4096)] if quick else [("optane", 512), ("optane", 4096), ("samsung980", 4096)]):
        for t in threads:
            q({"ssd": ssd, "io": io_bytes, "threads": t, "reqs": 16, "label": f"{ssd}_{io_bytes}"})
    if not quick:
        # Queue count and depth at fixed load; doorbells over PCIe.
        for n in [8, 32, 128]:
            q({"ssd": "ideal", "data": "none", "emu-sms": 4, "queues": n, "threads": 65536, "reqs": 16,
               "label": f"queues{n}"})
        for qd in [64, 256, 1024]:
            q({"ssd": "ideal", "data": "none", "emu-sms": 4, "qdepth": qd, "threads": 65536, "reqs": 16,
               "label": f"qdepth{qd}"})
        for db in ["gpu", "host"]:
            q({"ssd": "optane", "doorbells": db, "threads": 4096, "reqs": 16, "label": f"doorbells_{db}"})
    return cmds


def cache_cmds(quick=False):
    cmds = []
    c = lambda params: cmds.append(("cache", "cache_bench", params))
    base = {"cache": "1g", "dataset": "16g", "accesses": "16m", "passes": 3}
    if quick:
        base.update({"cache": "256m", "dataset": "1g", "accesses": "4m", "passes": 2})
    # Hit path: software-cache cost over direct HBM access (preloaded cache,
    # no emulator). bam_ptr rows are GIDS's feature-gather pattern.
    variants = [("elem", {}), ("row", {"row": 4096, "api": "seq_read"}), ("row", {"row": 4096, "api": "bam_ptr"}),
                ("row", {"row": 512, "api": "bam_ptr"})]
    for mode, extra in variants:
        for dist in (["uniform"] if quick else ["seq", "uniform", "zipf"]):
            c({**base, "mode": mode, **extra, "dist": dist, "working-set": "128m" if quick else "512m", "preload": 1,
               "label": "hit"})
    if quick:
        return cmds
    # Miss path with the emulated SSD: each pass reads 512 MiB of rows (its own
    # stream segment), so footprints exceed the 1 GiB cache.
    miss = {**base, "accesses": "64m", "mode": "row", "row": 4096, "warmup": 0}
    for ws in ["512m", "2g", "8g"]:
        for dist in ["uniform", "zipf"]:
            for api in ["seq_read", "bam_ptr"]:
                c({**miss, "api": api, "dist": dist, "working-set": ws, "label": "miss"})
    for page in ["4k", "16k", "64k"]:
        c({**miss, "api": "bam_ptr", "dist": "zipf", "working-set": "8g", "page": page, "label": f"page{page}"})
    return cmds


def atomic_cmds():
    return [("atomic", "atomic_probe", {"iters": 128})]


def file_cmds(path):
    """One '<suite> <program> --key=value ...' per line of PATH ('#' starts a
    comment); the records go to <suite>.jsonl."""
    cmds = []
    for n, line in enumerate(open(path, encoding="utf-8"), 1):
        words = shlex.split(line, comments=True)
        if not words:
            continue
        if len(words) < 2 or words[1] not in PROGS:
            raise SystemExit(f"{path}:{n}: want '<suite> <program> --key=value ...' with a program of {PROGS}")
        params = {}
        for w in words[2:]:
            if not w.startswith("--") or "=" not in w:
                raise SystemExit(f"{path}:{n}: want --key=value, got {w}")
            k, v = w[2:].split("=", 1)
            params[k] = v
        cmds.append((words[0], words[1], params))
    return cmds


SUITES = {"env": lambda: [], "smoke": lambda: queue_cmds(True) + cache_cmds(True) + atomic_cmds(),
          "queue": queue_cmds, "cache": cache_cmds, "atomic": atomic_cmds,
          "all": lambda: queue_cmds() + cache_cmds() + atomic_cmds()}


def run_program(s, suite, prog, params, rep):
    """One program run; its records, augmented and appended to <suite>.jsonl."""
    part = s.rd.file(f".{suite}.{os.urandom(3).hex()}.part.jsonl")
    cmd = [os.path.join(s.build, prog)] + [f"--{k}={v}" for k, v in params.items()] + [f"--out={part}"]
    r = s.run(f"{suite}/{prog}", cmd, timeout=s.args.timeout)
    if r is None:
        return []
    recs = runio.load_jsonl(part) or runio.program_records(r["stdout"])
    if os.path.exists(part):
        os.remove(part)
    for rec in recs:
        s.augment(rec, r, rep)
    runio.append_jsonl(s.rd.file(f"{suite}.jsonl"), recs)
    # env_probe exits 1 when it sees a problem; check_env judges its warnings
    # and retries, so that is not a failed command.
    clean = r["rc"] == 0 or (prog == "env_probe" and r["rc"] == 1)
    ok = clean and not r["timed_out"] and bool(recs)
    if r["timed_out"]:
        why = "timeout"
    elif r["rc"]:
        why = f"exit {r['rc']}" + (f" ({EXIT[r['rc']]})" if r["rc"] in EXIT else "")
    else:
        why = "no record"
    s.done(r, ok=ok, n_records=len(recs), note=None if ok else why)
    if not ok:
        print(f"  FAILED: {why} after {r['wall_s']:.0f} s\n{r['stderr'][-2000:]}", flush=True)
    for w in dict.fromkeys(w for rec in recs for w in rec.get("warnings", [])):
        print(f"  warning: {w}", flush=True)
    s.records.setdefault(suite, []).extend(recs)
    return recs


ENV_PROBLEMS = ("lazy_loading", "exclusivity", "stalls", "wrong_gpu")


def check_env(s, rep):
    """env_probe up to three times: a stall can be a one-off, a second
    context on the same GPU (time slicing, ~2 ms pauses) is not."""
    bad = ["env_probe produced no record"]
    for attempt in range(3):
        recs = run_program(s, "env", "env_probe", {"stall-ms": 500}, rep)
        if s.dry_run:
            return
        if not recs:
            continue
        rec = recs[-1]
        bad = [w for w in rec.get("warnings", []) if w.split(":", 1)[0] in ENV_PROBLEMS]
        print(f"env[{attempt}]: {g(rec, 'device', 'name')} {g(rec, 'device', 'pci_bus_id')}  globaltimer step "
              f"{g(rec, 'globaltimer', 'min_step_ns')} ns, {g(rec, 'globaltimer', 'sm_cycles_per_ns', default=0):.2f} "
              f"cycles/ns, max stall {g(rec, 'stalls', 'max_gap_ns')} ns, nanosleep(8) "
              f"{g(rec, 'nanosleep', '8', 'mean_ns', default=0):.0f} ns", flush=True)
        if not bad:
            return
    msg = "env_probe: " + "; ".join(bad)
    if not s.force:
        raise SystemExit(msg + " (use --force to run anyway)")
    runio.warn(msg + " (--force)")
    if msg not in s.forced:
        s.forced.append(msg)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("suite", choices=list(SUITES) + ["commands", "ncu-cache"])
    runio.add_common_args(ap, label="<suite>", timeout=900,
                          emu_help="emulator SMs of every queue_bench/cache_bench command (default: each command's "
                                   "own, 2 or 4)")
    ap.add_argument("--build", default="build", help="build directory of the programs (default build)")
    ap.add_argument("--commands", help="with the commands suite: the file of commands")
    args = ap.parse_args()
    if args.suite == "ncu-cache":
        sys.exit("run_suite.py ncu-cache is retired: use `python3 profiling/profile.py suite hit --gpu N` "
                 "(Nsight Compute on the hit path, BaM kernel against the direct kernel)")

    build = args.build if os.path.isabs(args.build) else os.path.join(ROOT, args.build)
    binaries = [os.path.join(build, p) for p in PROGS]
    missing = [os.path.basename(p) for p in binaries if not os.path.exists(p)]
    if missing and not args.dry_run:
        sys.exit(f"missing binaries {missing} in {build}; run `make` in {ROOT}")
    if args.suite == "commands":
        if not args.commands:
            ap.error("the commands suite needs --commands FILE")
        cmds = file_cmds(args.commands)
    else:
        cmds = SUITES[args.suite]()
    if args.emu_sms is not None:
        cmds = [(su, prog, dict(p, **{"emu-sms": args.emu_sms}) if prog in EMU_PROGS else p) for su, prog, p in cmds]
    s = runio.Session(args, script="run_suite.py", label=args.suite, binaries=binaries, build=build)
    s.records, s.build = {}, build
    try:
        for rep in range(args.repeat):
            check_env(s, rep)
            for suite, prog, params in cmds:
                run_program(s, suite, prog, params, rep)
        for suite, recs in s.records.items():
            for w in checks.suite_warnings(recs):
                runio.warn(f"{suite}: {w}")
                if s.info is not None:
                    s.info.setdefault("suite_warnings", {}).setdefault(suite, []).append(w)
    finally:
        code = s.finish()
    sys.exit(code)


if __name__ == "__main__":
    main()
