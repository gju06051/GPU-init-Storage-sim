#!/usr/bin/env python3
"""Compare two gpu_emulator result directories configuration by configuration.

    scripts/compare.py A B                  # every kind found in both
    scripts/compare.py A B --kind queue     # one kind: queue, cache, atomic, bam, profile
    scripts/compare.py A B --format md      # Markdown (also --markdown), or csv

A and B are result directories (results/<stamp>_*, docs/data/...) or JSONL
files of records (the programs' records in them are used): the 3090
against the A100, a run before a change against one after it. Records are
matched by configuration, not by order: queue by label, path, device profile,
io, threads, queues, queue depth, doorbells and emulator SMs; cache by label,
mode, api, row, distribution, working set, cache, page and preload; atomic by
target, op, lanes and warps, with each GPU's full warp count mapped to "full"
(3936 warps on the 3090 match 6912 on an A100); bam by row; profile by tool
and name. Repeated runs of a configuration are reduced to median [min-max],
so noise can be told from change. Configurations found in only one directory
are flagged; the differences of the two environments (GPU, SMs, emulator
SMs, SM clock, driver, git) come first. Exit status 1 if no kind is in both.
"""
import argparse
import glob
import json
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ubench import records as R, report  # noqa: E402
from ubench.records import g  # noqa: E402
from ubench.report import Table, spread  # noqa: E402


def _profile_ms(r):
    if r.get("tool") == "nsys":
        ks = [k.get("total_ms") for k in (g(r, "summary", "kernels") or {}).values() if not k.get("emulator")]
        return sum(ks) if ks else None
    d = [R.num(g(x, "metrics", "gpu__time_duration.sum")) for x in r.get("rows") or []]
    d = [v for v in d if v is not None]
    return sum(d) / 1e6 if d else None


def _profile_inst(r):
    d = [R.num(g(x, "metrics", "smsp__inst_executed.sum")) for x in r.get("rows") or []]
    d = [v for v in d if v is not None]
    return sum(d) if d else None


def _div(v, k):
    return v / k if R.num(v) is not None else None


# kind -> (key(record, full warps), label(key), [(column, value(record))])
KINDS = {
    "queue": (lambda r, _: R.queue_key(r), R.queue_label, [
        ("MIOPS", lambda r: g(r, "result", "miops")),
        ("total us", lambda r: _div(g(r, "result", "mean_ns", "total"), 1e3)),
        ("device MIOPS", lambda r: g(r, "emu", "device_miops")),
        ("lag us", lambda r: _div(g(r, "emu", "post_lag_mean_ns"), 1e3))]),
    "cache": (lambda r, _: R.cache_key(r), R.cache_label, [
        ("BaM ms", lambda r: g(r, "result", "bam_ms_median")),
        ("direct ms", lambda r: g(r, "result", "direct_ms_median") or None),
        ("write-backs", lambda r: g(r, "emu", "write_commands"))]),
    "atomic": (R.atomic_key, R.atomic_label, [("ops/ns", lambda r: r.get("ops_per_ns"))]),
    "bam": (lambda r, _: R.bam_key(r), lambda k: k[0], [
        ("headline", lambda r: R.bam_headline(r.get("metrics"))[1]),
        ("device MIOPS", lambda r: g(r, "emu", "device_miops")),
        ("in flight", lambda r: g(r, "emu", "inflight", "mean"))]),
    "profile": (lambda r, _: R.profile_key(r), lambda k: f"{k[0]} {k[1]}", [
        ("duration ms", _profile_ms), ("inst", _profile_inst)]),
}


def full_warps(d, atomic):
    env = R.load(d, "env", warn=False) + atomic  # atomic records carry their device since 2026-09-27
    full = next((R.full_warps(e.get("device")) for e in env if R.full_warps(e.get("device"))), None)
    return full or max((r.get("warps") or 0 for r in atomic), default=None)


def usable(kind, r):
    if kind == "bam" and r.get("verdict") == "NOT_RUNNABLE":
        return False
    return not R.atomic_invalid(r)


def compare(kind, a_dir, b_dir):
    """(table, found in both) of one kind; None if neither directory has it."""
    keyf, label, cols = KINDS[kind]
    a, b = (R.load(d, kind) for d in (a_dir, b_dir))
    if not a and not b:
        return None, False
    groups = []
    for d, recs in ((a_dir, a), (b_dir, b)):
        full = full_warps(d, recs) if kind == "atomic" else None
        groups.append(report.group([r for r in recs if usable(kind, r)], lambda r, f=full: keyf(r, f)))
    ga, gb = groups
    keys = list(ga) + [k for k in gb if k not in ga]
    head = ["configuration"]
    for c, _ in cols:
        head += [f"{c} A", f"{c} B", "B/A"]
    only_a, only_b = sum(1 for k in ga if k not in gb), sum(1 for k in gb if k not in ga)
    t = Table(f"{kind}: {len(keys)} configurations ({only_a} only in A, {only_b} only in B)", head + ["note"])
    for k in keys:
        line = [label(k)]
        for _, fn in cols:
            va, vb = ([fn(r) for r in grp.get(k, [])] for grp in (ga, gb))
            ma, mb = report.reduce(va), report.reduce(vb)
            line += [spread(va), spread(vb), f"{mb[0] / ma[0]:.3f}" if ma and mb and ma[0] else None]
        note = "only A" if k not in gb else "only B" if k not in ga else None
        if kind in ("queue", "cache", "bam", "profile"):
            ea = {R.service_envelope(r) for r in ga.get(k, [])}
            eb = {R.service_envelope(r) for r in gb.get(k, [])}
            if len(ea) > 1 or len(eb) > 1:
                note = "mixed SSD service settings: split runs before comparing medians"
            elif ea and eb and ea != eb:
                note = "SSD service settings differ"
        line.append(note)
        t.add(*line)
    for name, recs in (("A", a), ("B", b)):
        bad = sum(1 for r in recs if R.atomic_invalid(r))
        if bad:
            t.note(f"{name}: {bad} invalid atomic records (warps not a multiple of 8, old build) are left out")
    return t, bool(a and b)


def environment(d):
    """What the runs in D ran on: {field: text}."""
    recs = [r for k in list(KINDS) + ["env"] for r in R.load(d, k, warn=False)]
    envs = []
    for p in sorted(glob.glob(os.path.join(d if os.path.isdir(d) else os.path.dirname(d), "environment*.json"))):
        try:
            envs.append(json.load(open(p)))
        except (OSError, ValueError):
            pass
    devs = [r.get("device") for r in recs if isinstance(r.get("device"), dict)]
    vals = lambda xs: ", ".join(sorted({str(x) for x in xs if x not in (None, "")})) or None
    drivers = [e.get("driver_version") or g(e, "gpu", "driver_version") for e in envs]
    drivers += [m for e in envs for m in re.findall(r"\b\d{3}\.\d+\.\d+\b", str(e.get("nvidia_smi", "")))]
    clk = R.median([R.sm_clock(r) for r in recs])
    return {
        "GPU": vals([x.get("name") for x in devs] + [r.get("gpu") for r in recs if isinstance(r.get("gpu"), str)]
                    + [g(e, "gpu", "name") for e in envs]),
        "SMs": vals(x.get("sms") for x in devs),
        "emulator SMs": vals(g(r, "emu", "emu_ctas") for r in recs),
        "SSD service (model, read ns/ps per cmd/ps per B, write ns/ps per cmd/ps per B)":
            vals(R.service_envelope(r) for r in recs if r.get("emu")),
        "SM clock, cycles/ns (median)": f"{clk:.3f}" if clk else None,
        "CUDA driver API": vals(R.cuda_version(x.get("driver_version")) for x in devs),
        "driver": vals(drivers),
        "git (records)": vals(r.get("git") for r in recs),
        "source revision": vals(g(e, "git", "source_rev") for e in envs),
    }


def env_table(a_dir, b_dir):
    ea, eb = environment(a_dir), environment(b_dir)
    t = Table("environment", ["", "A", "B", "differs"])
    for k in ea:
        t.add(k, ea[k], eb[k], "*" if ea[k] != eb[k] else None)
    t.note(f"A = {a_dir}")
    t.note(f"B = {b_dir}")
    return t


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("a")
    ap.add_argument("b")
    ap.add_argument("--kind", choices=list(KINDS), help="one kind (default: all)")
    ap.add_argument("--format", choices=report.FORMATS, default="text")
    ap.add_argument("--markdown", action="store_const", const="md", dest="format", help="same as --format md")
    args = ap.parse_args()
    for d in (args.a, args.b):
        if not os.path.exists(d):
            sys.exit(f"{d}: no such directory or file")
    tables, both = [env_table(args.a, args.b)], False
    for kind in [args.kind] if args.kind else KINDS:
        t, in_both = compare(kind, args.a, args.b)
        if t is not None:
            tables.append(t)
            both = both or in_both
    print(report.render(tables, args.format), end="")
    if not both:
        sys.exit(f"no {args.kind or 'kind of result'} found in both {args.a} and {args.b}")


if __name__ == "__main__":
    main()
