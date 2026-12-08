"""The README's "checks before trusting a number", per record.

warnings(rec, ctx) returns 'code: message' strings; the runners store them in
the record ("warnings"), the summaries show the codes in a column and the
messages under the table. ctx adds checks against the run: the source
revision the binaries should carry (source_rev) and the resolved GPU (bus_id).
"""
from . import records as R
from .gpu import bus_key

LAG_FRAC, LAG_MIN_NS = 0.25, 5000.0  # a mean post lag above both: the emulator is late
STALL_NS = 100_000
CLOCK_SPREAD = 0.05


def latency_ns(emu):
    """Conservative latency reference for aggregate lag (smaller one for mixed I/O)."""
    if R.num(emu.get("latency_ns")) is not None:
        read = emu["latency_ns"]
    elif emu.get("lat_model") == "sum" and R.num(emu.get("lat0_ns")) is not None:
        read = emu["lat0_ns"]
    else:
        read = R.num(emu.get("lat_ns"))
    write = R.num(emu.get("write_latency_ns"))
    writes, fetched = R.num(emu.get("write_commands")) or 0, R.num(emu.get("fetched")) or 0
    if write is not None and writes > 0 and fetched > 0:
        return write if writes == fetched or read is None else min(read, write)
    return read


def emu_warnings(e):
    w = []
    if (e.get("data") == "copy" and (R.num(e.get("n_devices")) or 0) > 1
            and e.get("image_scope", "shared") != "per_device" and e.get("write_commands")):
        w.append("shared_image: legacy multi-controller writes shared backing memory; disk isolation was not modeled")
    inf = e.get("inflight") or {}
    if inf.get("truncated"):
        w.append(f"truncated: the in-flight series kept {inf.get('cap', '?')} of {inf.get('taken', '?')} samples "
                 f"({inf.get('sample_us', '?')} us apart): later activity is missing from emu.inflight")
    if e.get("inflight_at_stop"):
        w.append(f"inflight_at_stop: {e['inflight_at_stop']} commands were in flight when the emulator stopped")
    lag, lat = R.num(e.get("post_lag_mean_ns")), latency_ns(e) or 0
    if lag is not None and lag > max(LAG_FRAC * lat, LAG_MIN_NS):
        w.append(f"lag: mean post lag {lag / 1e3:.1f} us against a {lat / 1e3:.1f} us latency: the emulator was late "
                 "(more --emu-sms, --data=none)")
    if e.get("cq_full"):
        w.append(f"cq_full: {e['cq_full']} posts found a full completion queue")
    if e.get("fifo_full_polls"):
        w.append(f"fifo_full: {e['fifo_full_polls']} polls found the in-flight FIFO full")
    return w


def warnings(rec, ctx=None):
    w = []
    res = rec.get("result") or {}
    for k in ("bad_data_words", "warmup_bad_words", "bam_bad_words", "direct_bad_words"):
        if (R.num(res.get(k)) or 0) > 0:
            w.append(f"bad_data: result.{k} = {res[k]}")
    if (R.num(res.get("sm_overlap_with_emulator")) or 0) > 0:
        w.append(f"overlap: the workload ran on {res['sm_overlap_with_emulator']} of the emulator's SMs")
    if res.get("all_threads_resident") is False:
        w.append(f"occupancy: {res.get('workload_resident_threads', '?')} of {R.g(rec, 'config', 'threads', default='?')} "
                 f"issuing threads fit on the GPU at once ({res.get('workload_regs', '?')} registers, "
                 f"{res.get('workload_ctas_per_sm', '?')} CTAs per SM): the row is occupancy-bound")
    if isinstance(rec.get("emu"), dict):
        w += emu_warnings(rec["emu"])
    for rep in rec.get("emu_reports") or []:  # profile.py records of BaM programs
        if isinstance(rep, dict) and isinstance(rep.get("emu"), dict):
            w += emu_warnings(rep["emu"])
    if rec.get("bench") == "env_probe":
        if rec.get("eager_module_loading") is False:
            w.append("lazy_loading: CUDA module loading is lazy (CUDA_MODULE_LOADING=EAGER)")
        if R.g(rec, "sm_exclusivity", "ok") is False:
            w.append("exclusivity: a max-shared-memory CTA does not keep its SM")
        gap = R.num(R.g(rec, "stalls", "max_gap_ns"))
        if gap is not None and gap > STALL_NS:
            w.append(f"stalls: GPU stalls up to {gap / 1e3:.0f} us (time slicing or preemption)")
    if R.atomic_invalid(rec):
        w.append(f"invalid: warps={rec['warps']} is not a multiple of 8; this atomic_probe build launched whole "
                 "256-thread CTAs, so more warps ran than recorded")
    if isinstance(rec.get("program"), dict):  # profile.py records: the program's own record
        w += [x for x in warnings(rec["program"]) if x not in w]
    ctx = ctx or {}
    git = rec.get("git") or R.g(rec, "program", "git") or R.g(rec, "emu_reports", -1, "git")
    if ctx.get("source_rev") and git and git != ctx["source_rev"]:
        w.append(f"stale_binary: built from {git}, the sources are at {ctx['source_rev']} (rebuild)")
    bus = R.bus_id(rec) or R.bus_id(rec.get("program") or {}) or R.g(rec, "emu_reports", -1, "device", "pci_bus_id")
    if ctx.get("bus_id") and bus and bus_key(bus) != bus_key(ctx["bus_id"]):
        w.append(f"wrong_gpu: ran on {bus}, the run selected {ctx['bus_id']}")
    return w


def all_warnings(rec):
    """Stored warnings (with the run's context) plus the content checks of this version."""
    out = []
    for x in (rec.get("warnings") or []) + warnings(rec):
        if x not in out:
            out.append(x)
    return out


def codes(ws):
    return ",".join(dict.fromkeys(x.split(":", 1)[0] for x in ws)) or None


class Flags:
    """Flag codes of table rows; notes() gives one line per code: its first
    message and how many other rows have it."""

    def __init__(self):
        self.msgs = {}

    def __call__(self, recs):
        ws = []
        for r in recs:
            ws += [w for w in all_warnings(r) if w not in ws]
        return self.add(ws)

    def add(self, ws):
        for w in ws:
            self.msgs.setdefault(w.split(":", 1)[0], []).append(w)
        return codes(ws)

    def notes(self):
        return [m[0] + (f" (and {len(m) - 1} more)" if len(m) > 1 else "") for m in self.msgs.values()]


def suite_warnings(recs, tol=CLOCK_SPREAD):
    """Checks over the records of one suite: the measured SM clock should not
    vary more than TOL (lock clocks, or compare like with like)."""
    clk = [c for c in (R.sm_clock(r) for r in recs) if c]
    if len(clk) < 2:
        return []
    lo, hi, med = min(clk), max(clk), R.median(clk)
    if (hi - lo) / med <= tol:
        return []
    return [f"clock: the measured SM clock varies {(hi - lo) / med:.0%} over {len(clk)} records "
            f"({lo:.2f}-{hi:.2f} cycles/ns): lock clocks (--lock-clocks) or compare within one clock"]
