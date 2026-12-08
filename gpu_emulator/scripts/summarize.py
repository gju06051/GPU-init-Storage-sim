#!/usr/bin/env python3
"""Tables from a gpu_emulator results directory.

    scripts/summarize.py results/<run>                 # every suite found there
    scripts/summarize.py results/<run> --format md     # Markdown (also --markdown), or csv
    scripts/summarize.py docs/data/.../fetch_cap.jsonl # the program records in one file

Repeated runs of one configuration (--repeat, --append) are reduced to
median [min-max], n is their number. "flags" names the checks a record fails
(ubench/checks.py: bad data, emulator SM overlap, truncated in-flight series,
late emulator, stale binary, ...); the messages follow the table. Missing
values print as "-". Exit status 1 if the directory holds no results.
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ubench import checks, records as R, report  # noqa: E402
from ubench.report import Table, fmt, spread  # noqa: E402
from ubench.records import g  # noqa: E402

PHASES = ["cid", "submit", "db_to_fetch", "device", "poll_detect", "dequeue", "cid_release", "total"]


def col(recs, fn, spec=".4g"):
    vals = []
    for r in recs:
        try:
            vals.append(fn(r))
        except (KeyError, TypeError, ZeroDivisionError):
            vals.append(None)
    return spread(vals, spec)


def device_side(title, groups, label):
    """The emulator's internal metrics of runs with device activity."""
    t = Table(title, ["configuration", "n", "device MIOPS", "prog/device", "elapsed-window ms", "in flight",
                      "L/lambda us", "L/(lambda W)", "lag us", "emu ns/cmd fetch", "cqe", "queues used", "zero frac",
                      "samples", "flags"])
    fl = checks.Flags()
    for k, recs in groups.items():
        if not any(g(r, "emu", "completed") for r in recs):
            continue
        t.add(label(k), len(recs), col(recs, lambda r: g(r, "emu", "device_miops"), ".3f"),
              col(recs, R.miops_ratio, ".3f"), col(recs, R.window_gap_ms, ".3f"),
              col(recs, lambda r: g(r, "emu", "inflight", "mean"), ".1f"), col(recs, lambda r: R.little(r)[0], ".1f"),
              col(recs, lambda r: R.little(r)[1], ".2f"), col(recs, lambda r: g(r, "emu", "post_lag_mean_ns") / 1e3, ".1f"),
              col(recs, lambda r: g(r, "emu", "emu_ns_per_command", "fetch_incl_payload"), ".0f"),
              col(recs, lambda r: g(r, "emu", "emu_ns_per_command", "cqe"), ".0f"),
              col(recs, lambda r: g(r, "emu", "queues_used"), ".0f"),
              col(recs, lambda r: g(r, "emu", "inflight", "zero_frac"), ".3f"),
              col(recs, lambda r: g(r, "emu", "inflight", "samples"), ".0f"), fl(recs))
    t.notes += fl.notes()
    return t if t.rows else None


def env_table(recs):
    if not recs:
        return None
    t = Table("env_probe", ["device", "bus", "SMs", "cc", "CUDA driver API", "runtime", "timer step ns", "SM cycles/ns",
                            "max stall us", "SM exclusive", "eager loading", "flags"])
    fl = checks.Flags()
    for r in recs:
        d = r.get("device") or {}
        t.add(d.get("name"), d.get("pci_bus_id"), d.get("sms"), d.get("cc"), R.cuda_version(d.get("driver_version")),
              R.cuda_version(d.get("runtime_version")), g(r, "globaltimer", "min_step_ns"),
              fmt(g(r, "globaltimer", "sm_cycles_per_ns"), ".3f"),
              fmt((g(r, "stalls", "max_gap_ns") or 0) / 1e3, ".1f"), g(r, "sm_exclusivity", "ok"),
              r.get("eager_module_loading"), fl([r]))
        ns = r.get("nanosleep") or {}
        t.note(f"{d.get('pci_bus_id')} __nanosleep(n ns) mean ns: " + ", ".join(
            f"{k}->{v.get('mean_ns', 0):.0f}" + (f" ({v['mean_cycles']} cyc)" if "mean_cycles" in v else "")
            for k, v in ns.items()))
    t.notes += fl.notes()
    return t


def queue_tables(recs):
    if not recs:
        return []
    groups = report.group(recs, R.queue_key)
    t = Table("queue_bench: MIOPS and mean ns per command", ["label", "path", "ssd", "io", "threads", "queues", "qdepth",
                                                            "doorbells", "emu SMs", "n", "MIOPS", "lag us"]
              + PHASES + ["flags"])
    fl = checks.Flags()
    for k, rs in groups.items():
        t.add(*k, len(rs), col(rs, lambda r: g(r, "result", "miops"), ".3f"),
              col(rs, lambda r: g(r, "emu", "post_lag_mean_ns") / 1e3, ".1f"),
              *[col(rs, lambda r, p=p: g(r, "result", "mean_ns", p), ".0f") for p in PHASES], fl(rs))
    t.notes += fl.notes() + checks.suite_warnings(recs)
    return [t, device_side("queue_bench: device side (emulator)", groups, R.queue_label)]


def cache_tables(recs):
    if not recs:
        return []
    groups = report.group(recs, R.cache_key)
    t = Table("cache_bench (median ms per pass)", ["label", "mode", "api", "row", "dist", "ws", "cache", "page", "preload",
                                                   "GPU pages", "n", "bam ms", "direct ms", "x", "hit rate", "reads/pass",
                                                   "write-backs", "warmup ms", "flags"])
    fl = checks.Flags()
    for k, rs in groups.items():
        label, mode, api, row, dist, ws, cache, page, preload, gpu_pages = k
        t.add(label, mode, api, row, dist, R._mib(ws), R._mib(cache), f"{page >> 10}K" if isinstance(page, int) else page,
              preload, gpu_pages, len(rs), col(rs, lambda r: g(r, "result", "bam_ms_median"), ".3f"),
              col(rs, lambda r: g(r, "result", "direct_ms_median") or None, ".3f"),
              col(rs, lambda r: g(r, "result", "bam_over_direct") or None, ".1f"),
              col(rs, lambda r: g(r, "result", "measured_hit_rate"), ".3f"),
              col(rs, lambda r: R.median(g(r, "result", "read_ios_per_pass") or []), ".0f"),
              col(rs, lambda r: g(r, "emu", "write_commands"), ".0f"),
              col(rs, lambda r: g(r, "result", "warmup_ms") or None, ".1f"), fl(rs))
    t.notes += fl.notes() + checks.suite_warnings(recs)
    return [t, device_side("cache_bench: device side (emulator)", groups, R.cache_label)]


REACH_POINTS = (16, 17, 512, 960, 1024, 1088, 1536, 2048, 2560, 3072, 4096, 8192)


def reach_table(recs):
    """page_probe --test=reach: cycles per access against the number of
    16-page ranges touched, at a few points of each curve (the records hold
    the whole curve)."""
    if not recs:
        return None
    t = Table("page_probe --test=reach: cycles per access by 16-page ranges touched",
              ["label", "alloc", "layout", "SM"] + [str(n) for n in REACH_POINTS])
    for r in recs:
        curve = dict(zip(r.get("ranges") or [], r.get("cycles_per_access") or []))
        t.add(r.get("label", ""), r.get("alloc"), r.get("layout"), r.get("sm"),
              *[fmt(curve.get(n), ".1f") if n in curve else None for n in REACH_POINTS])
    return t


def page_table(recs):
    """page_probe: the GPU page size per allocation method (cycles per access
    with 16 and 32 lines of each layout; the deltas are the L1 TLB misses)."""
    recs = [r for r in recs if r.get("test", "page") == "page"]
    if not recs:
        return None
    t = Table("page_probe: GPU page size per allocation method (median cycles per access, n = 16 / 32 lines)",
              ["alloc", "n", "s64k", "s2m (control)", "s4k", "delta s64k", "delta s2m", "delta s4k", "page size"])
    for alloc, rs in report.group(recs, lambda r: r.get("alloc")).items():
        cyc = lambda lay: f"{col(rs, lambda r: g(r, 'cycles_per_access', lay + '_n16'), '.1f')} / " \
                          f"{col(rs, lambda r: g(r, 'cycles_per_access', lay + '_n32'), '.1f')}"
        sizes = sorted({r.get("page_size") for r in rs}, key=str)
        t.add(alloc, len(rs), cyc("s64k"), cyc("s2m"), cyc("s4k"), col(rs, lambda r: r.get("delta_s64k"), "+.1f"),
              col(rs, lambda r: r.get("delta_s2m"), "+.1f"), col(rs, lambda r: r.get("delta_s4k"), "+.1f"),
              ", ".join(map(str, sizes)))
    return t


def atomic_table(recs, env_recs):
    if not recs:
        return None
    full = next((R.full_warps(e.get("device")) for e in env_recs + recs if R.full_warps(e.get("device"))), None)
    full = full or max((r.get("warps") or 0) for r in recs)
    top = [r for r in recs if r.get("warps") == full]
    cols = sorted({(r.get("op"), r.get("lanes_per_warp")) for r in top}, key=str)
    t = Table(f"atomic_probe at the full GPU ({full} warps): ops/ns per target, total ops/ns",
              ["target", "n"] + [f"{op}/{lanes}" for op, lanes in cols] + ["flags"])
    groups = report.group(top, lambda r: (r.get("target"), r.get("n_targets")))
    fl = checks.Flags()
    for (tgt, n), rs in groups.items():
        cells = []
        for op, lanes in cols:
            sel = [r for r in rs if (r.get("op"), r.get("lanes_per_warp")) == (op, lanes)]
            cells.append(f"{col(sel, lambda r: r.get('ops_per_ns_per_target'), '.3f')} / "
                         f"{col(sel, lambda r: r.get('ops_per_ns'), '.2f')}" if sel else None)
        t.add(tgt, n, *cells, fl(rs))
    t.notes += fl.notes()
    invalid = sum(1 for r in recs if R.atomic_invalid(r))
    if invalid:
        t.note(f"invalid: {invalid} records at warp counts that are not a multiple of 8 come from a build that "
               "launched whole 256-thread CTAs; they are not shown and must not be used")
    t.notes += checks.suite_warnings(recs)
    return t


def ncu_table(recs):
    """ncu_cache.jsonl of the retired run_suite.py ncu-cache suite."""
    if not recs:
        return None
    keys = [("time_ns", "gpu__time_duration.sum"), ("inst", "smsp__inst_executed.sum"),
            ("L2_atom_sec", "lts__t_sectors_op_atom.sum"), ("L2_read_sec", "lts__t_sectors_op_read.sum"),
            ("L2_hit%", "lts__t_sector_hit_rate.pct"), ("dram_rd_B", "dram__bytes_read.sum"),
            ("st_lsb", "smsp__average_warps_issue_stalled_long_scoreboard_per_issue_active.ratio"),
            ("st_membar", "smsp__average_warps_issue_stalled_membar_per_issue_active.ratio"),
            ("st_lgthr", "smsp__average_warps_issue_stalled_lg_throttle_per_issue_active.ratio")]
    t = Table("ncu (BaM kernel vs direct kernel, hit only; retired ncu-cache suite)",
              ["mode", "api", "dist", "kernel"] + [s for s, _ in keys])
    for r in recs:
        c = r.get("config") or {}
        for name in ("bam", "direct"):
            m = g(r, name, "metrics") or {}
            if m:
                t.add(c.get("mode"), c.get("api", "seq_read"), c.get("dist"), name,
                      *[fmt(R.num(m.get(key)), ".4g") for _, key in keys])
    return t


def check_text(r):
    if r.get("checks"):
        return "; ".join(f"{c['check']}{'' if c['ok'] else ' FAILED'}" for c in r["checks"])
    extra = []
    if r.get("readback_identical") is not None:
        extra.append("readback identical" if r["readback_identical"] else "readback differs")
    if r.get("c_equals_a_plus_b") is not None:
        extra.append("C == A + B" if r["c_equals_a_plus_b"] else "C != A + B")
    if r.get("bench") in ("bfs", "cc") and r.get("verdict") == "PASS" and r.get("group") == "suite":
        extra.append("matches CPU reference")
    return "; ".join(extra)


def bam_tables(recs):
    if not recs:
        return []
    groups = report.group(recs, R.bam_key)
    t = Table("BaM programs on the emulated SSD (run_bam_suite.py)",
              ["verdict", "row", "n", "ours (first run)", "headline", "artifact log", "ours/artifact", "checks, errors"])
    for (name,), rs in groups.items():
        verdicts = {}
        for r in rs:
            verdicts[r.get("verdict")] = verdicts.get(r.get("verdict"), 0) + 1
        v = ", ".join(f"{k}" + (f" x{n}" if n > 1 else "") for k, n in verdicts.items())
        ran = [r for r in rs if r.get("verdict") != "NOT_RUNNABLE"]
        if not ran:
            t.add(v, name, len(rs), None, None, R.bam_text(rs[0].get("artifact")), None, rs[0].get("reason"))
            continue
        m, a = ran[0].get("metrics") or {}, ran[0].get("artifact") or {}
        key = R.bam_headline(m)[0]
        notes = [x for x in [check_text(ran[0])] + (ran[0].get("errors") or []) if x]
        t.add(v, name, len(rs), R.bam_text(m), f"{key} {col(ran, lambda r: R.bam_headline(r.get('metrics'))[1])}"
              if key else None, R.bam_text(a), col(ran, lambda r: R.bam_vs_artifact(r.get("metrics"), a), ".3f"),
              "; ".join(notes) or None)
    e = Table("BaM programs: emulator (other reads = completed - writes - BaM's READ IOs)",
              ["row", "n", "commands", "writes", "READ IOs", "other reads", "lag us", "device MIOPS", "prog/device",
               "elapsed-window ms", "in flight", "L/lambda us", "emu ns/cmd fetch", "cqe", "queues used", "zero frac",
               "samples", "flags"])
    fl = checks.Flags()
    for (name,), rs in groups.items():
        ran = [r for r in rs if r.get("emu")]
        if ran:
            e.add(name, len(ran), col(ran, lambda r: R.emu_total(r, "completed"), ".0f"),
                  col(ran, lambda r: R.emu_total(r, "write_commands"), ".0f"), col(ran, R.read_ios, ".0f"),
                  col(ran, R.other_reads, ".0f"), col(ran, lambda r: g(r, "emu", "post_lag_mean_ns") / 1e3, ".1f"),
                  col(ran, lambda r: g(r, "emu", "device_miops"), ".3f"), col(ran, R.miops_ratio, ".3f"),
                  col(ran, R.window_gap_ms, ".3f"), col(ran, lambda r: g(r, "emu", "inflight", "mean"), ".0f"),
                  col(ran, lambda r: R.little(r)[0], ".1f"),
                  col(ran, lambda r: g(r, "emu", "emu_ns_per_command", "fetch_incl_payload"), ".0f"),
                  col(ran, lambda r: g(r, "emu", "emu_ns_per_command", "cqe"), ".0f"),
                  col(ran, lambda r: g(r, "emu", "queues_used"), ".0f"),
                  col(ran, lambda r: g(r, "emu", "inflight", "zero_frac"), ".3f"),
                  col(ran, lambda r: g(r, "emu", "inflight", "samples"), ".0f"), fl(ran))
    e.notes += fl.notes()
    return [t, e]


def summarize(path):
    """The tables of a result directory (or of the records in a JSONL file)."""
    recs = {k: R.load(path, k) for k in ("env", "queue", "cache", "atomic", "ncu", "bam", "page")}
    if not any(recs.values()):
        return None
    return [env_table(recs["env"]), *queue_tables(recs["queue"]), *cache_tables(recs["cache"]),
            atomic_table(recs["atomic"], recs["env"]), ncu_table(recs["ncu"]), *bam_tables(recs["bam"]),
            page_table(recs["page"]), reach_table([r for r in recs["page"] if r.get("test") == "reach"])]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("dir", help="result directory (results/<run>, docs/data/...), or a JSONL file of records")
    ap.add_argument("--format", choices=report.FORMATS, default="text")
    ap.add_argument("--markdown", action="store_const", const="md", dest="format", help="same as --format md")
    args = ap.parse_args()
    if not os.path.exists(args.dir):
        sys.exit(f"{args.dir}: no such directory or file")
    tables = summarize(args.dir)
    if tables is None:
        files = ", ".join(f for k, f in R.FILES.items() if k != "profile")
        sys.exit(f"{args.dir}: no gpu_emulator results ({files}; profile.jsonl: profiling/profile.py summarize)")
    print(report.render([t for t in tables if t is not None], args.format), end="")


if __name__ == "__main__":
    main()
