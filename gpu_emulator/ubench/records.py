"""What is in a record: accessors, configuration keys and derived metrics.

Records are the programs' (queue_bench, cache_bench, atomic_probe, env_probe:
field "bench"), run_bam_suite.py's BaM rows ("verdict") and profile.py's
("tool"). Older records (no run ids, BaM metrics without per-run lists,
emulator objects without the newer fields, verdict PASS) are read too.
"""
import os
import statistics

HEADLINE = ("miops", "elapsed_us", "itr1_us", "p1_us", "total_ms", "ms", "time_us")


def g(rec, *path, default=None):
    for k in path:
        if isinstance(rec, dict) and k in rec:
            rec = rec[k]
        elif isinstance(rec, list) and isinstance(k, int) and -len(rec) <= k < len(rec):
            rec = rec[k]
        else:
            return default
    return rec


def num(v):
    return float(v) if isinstance(v, (int, float)) and not isinstance(v, bool) else None


def median(vals):
    vals = [v for v in vals if num(v) is not None]
    return statistics.median(vals) if vals else None


FILES = {"env": "env.jsonl", "queue": "queue.jsonl", "cache": "cache.jsonl", "atomic": "atomic.jsonl",
         "ncu": "ncu_cache.jsonl", "bam": "rows.jsonl", "profile": "profile.jsonl", "page": "pages.jsonl"}


def kind(rec):
    """env, queue, cache, atomic, ncu, bam, profile or page (None: another record)."""
    if "tool" in rec:
        return "profile"
    if "verdict" in rec:
        return "bam"
    return {"queue_bench": "queue", "cache_bench": "cache", "atomic_probe": "atomic", "env_probe": "env",
            "ncu_cache": "ncu", "page_probe": "page"}.get(rec.get("bench"))


def load(path, k, warn=True):
    """The records of kind K: in a result directory, <its file> and the
    records of that kind in the directory's other JSONL files (the commands
    suite names its files after each line's suite); in a JSONL file (audit and
    experiment files), the records of that kind."""
    from .runio import load_jsonl, warn as _warn
    w = _warn if warn else None
    if os.path.isdir(path):
        recs = load_jsonl(os.path.join(path, FILES[k]), warn=w)
        own = set(FILES.values()) | {"manifest.jsonl"}
        for f in sorted(os.listdir(path)):
            if f.endswith(".jsonl") and f not in own and not f.endswith(".emu.jsonl") and not f.startswith("."):
                recs += [r for r in load_jsonl(os.path.join(path, f), warn=w) if kind(r) == k]
        return recs
    return [r for r in load_jsonl(path, warn=w) if kind(r) == k]


def bus_id(rec):
    return g(rec, "device", "pci_bus_id") or rec.get("pci_bus_id")


def sm_clock(rec):
    """SM cycles per ns measured while the record's work ran (program, then emulator)."""
    for path in (("result", "sm_cycles_per_ns"), ("sm_cycles_per_ns",), ("emu", "sm_cycles_per_ns"),
                 ("globaltimer", "sm_cycles_per_ns")):
        v = num(g(rec, *path))
        if v:
            return v
    return None


def cuda_version(v):
    """CUDA driver/runtime API version 13000 -> '13.0'."""
    return f"{v // 1000}.{v % 1000 // 10}" if isinstance(v, int) and v > 0 else None


# ---------------------------------------------------------- configuration keys

def service_envelope(r):
    """Effective read/write service parameters; legacy records used symmetric writes."""
    e = r.get("emu") or g(r, "program", "emu") or g(r, "emu_reports", -1, "emu") or {}
    lat = e.get("latency_ns", e.get("lat0_ns") if e.get("lat_model") == "sum" else e.get("lat_ns"))
    return (e.get("lat_model", "max"), lat, e.get("ps_per_cmd"), e.get("ps_per_byte"),
            e.get("write_latency_ns", lat), e.get("write_ps_per_cmd", e.get("ps_per_cmd")),
            e.get("write_ps_per_byte", e.get("ps_per_byte")))

def queue_key(r):
    c, e = r.get("config") or {}, r.get("emu") or {}
    return (r.get("label", ""), c.get("path"), e.get("profile"), c.get("io"), c.get("threads"), c.get("queues_per_ctrl"),
            c.get("sq_entries"), e.get("doorbells"), e.get("emu_ctas"))


def queue_label(k):
    label, path, ssd, io, thr, q, qd, db, emu = k
    return f"{label} {path} {ssd} io={io} thr={thr} q={q} qd={qd} db={db} emu={emu}"


def gpu_pages_label(c):
    """GPU page size of a cache_bench run: "2m", "64k", or the per-kind split
    ("dma=64k,buffer=2m") when BaM's createDma and createBuffer memory differ.
    Records before --gpu-pages ran on cudaMalloc (2 MiB) memory."""
    all_ = c.get("gpu_pages", "2m")
    dma, buf = c.get("gpu_pages_dma", all_), c.get("gpu_pages_buffer", all_)
    return all_ if dma == buf == all_ else f"dma={dma},buffer={buf}"


def cache_key(r):
    c = r.get("config") or {}
    return (r.get("label", ""), c.get("mode"), c.get("api", "seq_read"), c.get("row") if c.get("mode") == "row" else None,
            c.get("dist"), c.get("working_set"), c.get("cache"), c.get("page"), bool(c.get("preload")),
            gpu_pages_label(c))


def _mib(v):
    return f"{v >> 20}M" if isinstance(v, int) else str(v)


def cache_label(k):
    label, mode, api, row, dist, ws, cache, page, preload, gpu_pages = k
    return (f"{label} {mode} {api}" + (f" row={row}" if row else "") + f" {dist} ws={_mib(ws)} cache={_mib(cache)} "
            f"page={page >> 10 if isinstance(page, int) else page}K" + (" preload" if preload else "")
            + (f" gpu_pages={gpu_pages}" if gpu_pages != "2m" else ""))


def full_warps(device):
    """Warps that fill the GPU: SMs x max threads per SM / 32 (3936 on the 3090, 6912 on the A100)."""
    sms, thr = g(device, "sms"), g(device, "max_threads_per_sm")
    return sms * thr // 32 if isinstance(sms, int) and isinstance(thr, int) else None


def atomic_key(r, full=None):
    w = r.get("warps")
    return (r.get("target"), r.get("op"), r.get("lanes_per_warp"), "full" if full and w == full else w)


def atomic_label(k):
    return f"{k[0]}/{k[1]}/lanes{k[2]}/warps {k[3]}"


def atomic_invalid(r):
    """atomic_probe launched whole 256-thread CTAs before the fix, so warp
    counts that are not a multiple of 8 ran more warps than recorded; records
    of those builds have no sm_cycles_per_ns."""
    w = r.get("warps")
    return r.get("bench") == "atomic_probe" and "sm_cycles_per_ns" not in r and isinstance(w, int) and w % 8 != 0


def bam_key(r):
    return (r.get("name"),)


def profile_key(r):
    return (r.get("tool"), r.get("name"))


# ------------------------------------------------------------- derived metrics

def emu_total(rec, field):
    """An emulator counter summed over the emulator's lives (BaM programs may restart it)."""
    v = g(rec, "emu_total", field)
    return v if v is not None else g(rec, "emu", field)


def read_ios(rec):
    ios = g(rec, "metrics", "bam_read_ios")
    return sum(ios) if isinstance(ios, list) and ios else None


def other_reads(rec):
    """Device commands that are neither writes nor BaM's counted READ IOs:
    read_data()'s barrier re-reads and similar (None if BaM reports no READ IOs)."""
    done, writes, reads = emu_total(rec, "completed"), emu_total(rec, "write_commands"), read_ios(rec)
    if done is None or reads is None:
        return None
    return done - (writes or 0) - reads


def program_ms(rec):
    """The program's own elapsed time for single-phase I/O programs."""
    if rec.get("bench") == "queue_bench":
        return num(g(rec, "result", "elapsed_ms"))
    us = num(g(rec, "metrics", "elapsed_us"))
    return us / 1e3 if us is not None else None


def program_miops(rec):
    return num(g(rec, "result", "miops")) if rec.get("bench") == "queue_bench" else num(g(rec, "metrics", "miops"))


def window_gap_ms(rec):
    """Program elapsed - emulator device window (GPU-side start-up and drain)."""
    p, w = program_ms(rec), num(g(rec, "emu", "device_window_ms"))
    return p - w if p is not None and w else None


def miops_ratio(rec):
    """Program MIOPS / the emulator's device MIOPS."""
    p, d = program_miops(rec), num(g(rec, "emu", "device_miops"))
    return p / d if p is not None and d else None


def little(rec):
    """Little's law on the emulator's in-flight samples: (L / lambda in us, the
    implied mean time a command spends in the device; its ratio to the
    measured one, where the program measures it: queue_bench raw path)."""
    L, lam = num(g(rec, "emu", "inflight", "mean")), num(g(rec, "emu", "device_miops"))
    if not L or not lam:
        return None, None
    w = L / lam
    meas = num(g(rec, "result", "mean_ns", "device"))
    return w, (w / (meas / 1e3) if meas else None)


# ------------------------------------------------------------------ BaM metrics

def bam_runs(m):
    """Per-run entries of BaM metrics; older records had bfs_runs or scalars."""
    if isinstance(m.get("runs"), list):
        return m["runs"]
    if isinstance(m.get("bfs_runs"), list):
        return [dict(r, run=i) for i, r in enumerate(m["bfs_runs"])]
    if "components" in m:
        return [{"run": 0, "components": m["components"], "ms": m.get("total_ms")}]
    return []


def bam_headline(m):
    """(key, value) of the number that stands for a BaM row."""
    for k in HEADLINE:
        if num((m or {}).get(k)) is not None:
            return k, m[k]
    return None, None


def _ms(us):
    return f"{us / 1e3:.2f}" if num(us) is not None else "-"


def bam_text(m):
    """Short text of BaM metrics (ours or the artifact log's)."""
    if not m:
        return ""
    runs = bam_runs(m)
    if "miops" in m:
        return f"{m['miops']:.3f} MIOPS, {_ms(m.get('elapsed_us'))} ms"
    if "itr0_us" in m:
        return f"itr0 {_ms(m['itr0_us'])} ms, itr1 {m.get('itr1_us', 0) / 1e3:.3f} ms"
    if "p0_us" in m:
        warm = [r.get("us") for r in runs if r.get("pass", 0) >= 1]
        if len(warm) > 1:
            return f"P0 {_ms(m['p0_us'])} ms, P1-P{len(warm)} median {median(warm) / 1e3:.3f} ms"
        return f"P0 {_ms(m['p0_us'])} ms" + (f", P1 {m['p1_us'] / 1e3:.3f} ms" if num(m.get("p1_us")) else "")
    if "elapsed_us" in m:
        return f"{_ms(m['elapsed_us'])} ms"
    n = f" ({len(runs)} runs)" if len(runs) > 1 else ""
    if runs and "components" in runs[0]:
        return f"{runs[0]['components']} components, {runs[0].get('ms') or 0:.3f} ms" + n
    if runs and "src" in runs[0]:  # bfs, sssp
        r = runs[0]
        return f"src {r['src']}: {r.get('iterations')} iterations, {r.get('ms') or 0:.3f} ms" + n
    if "total_ms" in m:
        it = runs[0].get("iterations") if runs else None  # pagerank
        return f"{m['total_ms']:.3f} ms" + (f", {it} iterations" if it else "") + n
    if "avg_ms" in m:
        return f"{m['avg_ms']:.1f} ms"
    if "time_us" in m:
        return f"{m['time_us']:.1f} us"
    if m.get("times_ms"):
        return f"{m['times_ms'][0]:.3f} ms"
    return ""


def bam_vs_artifact(m, a):
    """Ours / the artifact log's headline number, at the same run (run 0)."""
    k, v = bam_headline(m)
    if k is None or not a:
        return None
    ref = a.get(k)
    if ref is None and k == "ms":
        ref = a.get("avg_ms")
    return v / ref if num(ref) else None
