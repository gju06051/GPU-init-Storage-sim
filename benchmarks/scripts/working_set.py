#!/usr/bin/env python3
"""Working-set metrics of a BaM page-reference trace (bam/working_set_20261026.md).

A trace is what bam_workloads built with -DBW_PAGE_TRACE (and BaM's experiments/page_trace.patch) writes per
pass: pass<p>_trace.bin, uint64 records of the page, range << 26 | page in the range (low 32 bits), and the
clock (high 32): globaltimer >> 10, 1.024 us ticks, unwrapped here (record.json trace.time; earlier traces held
the microseconds since the pass started). BaM's coalesce_page writes one in the master lane of every
coalesced cache access, so a record is one request the cache gets (a warp's lanes on one page), for the pages
in a sample (record.json "trace", whose "ranges" name the storage array of each range). Up to three samples are
recorded at once, one per page size: sample s holds the units of 2^unit_shift pages (4 KiB, 64 KiB, 2 MiB) whose
hash fmix32((id >> unit_shift) ^ salt) has its low `bits` bits zero (R = 2^-bits; one-sample traces before
2026-10-28 had no salt). Every reference of a sampled unit is recorded, so distances measured among the sampled
units, times 1/R, estimate the full stream's (SHARDS), and distinct-unit counts scale the same way. A trace with
a sample at R = 1 holds every reference (full): any page size is then exact, or sampled here at any rate.

Per pass and page size (granularities; sizes in 4 KiB pages, a unit counts 2^unit_shift of them):
- refs, footprint F: references and distinct units (estimated).
- reuse distance d: distinct units since the unit's previous reference (LRU stack distance), cold = first
  reference; the LRU hit ratio of a C-unit cache is P(d < C).
- W: the mean number of distinct units among K consecutive requests, K = the grid's resident warps (a BaM warp
  waits for its request; req_window also has 32 K, every lane of a divergent warp). The windows are placed in
  the full stream: a record's position is its index over P(a reference is recorded), the samples' union rate.
  (Windows of K R sampled references cut the sampled units' bursts of references and overcount by about 1/R
  units.) Reuses closer than W are concurrent and hit in any cache that holds the requests in flight.
  W_time / window_pages (4 KiB): Denning's W(t, tau) over `--window-us` and 10 us .. 10 ms.
- WSS_x: the smallest LRU cache (at least W) that gets x % of the hits an unbounded cache gets, i.e. the x
  quantile of all reuse distances; wss_x_band, the quantiles 1 point either side.
- Two estimators of the hit ratios and quantiles: SHARDS_adj (no suffix; Waldspurger et al., FAST 2015: the
  sample's shortfall against the device's exact reference count goes to distance 0) and the ratio estimator
  (_ratio: hits among the sampled references). With few sampled units (64 KiB, 2 MiB) the sampled reference count
  swings with which units are in, and SHARDS_adj's correction swings with it.
- halves: the metrics of the two half samples (the hash's next bit): their spread is the sampling error.
- validation (full traces): the metrics again from samples at lower rates, against the exact ones.
- hot_by_refs: the fewest units that receive 50 / 90 / 99 % of the references (hot set by frequency).
- lru_curve: the LRU hit ratio at 2^k pages; distance_q8_hist: the sampled reuses by distance (units) in 1/8
  octaves.
- classes: the references by distance -- concurrent (d < W), up to 64 MiB, up to 4 GiB (the scaled tiers' cache),
  beyond, and cold (first in the pass) -- as fractions.
- 4 KiB only: the BaM cache's FIFO at C pages, simulated with C x R slots on the sampled stream (miniature
  simulation), and the whole run's stream through the run's cache against the emulated SSD's bytes.
- arrays: references (exact when the device counted them per range) and footprint per storage array.

    benchmarks/.venv/bin/python benchmarks/scripts/working_set.py RUN_DIR [RUN_DIR ...] --json out.json
"""
import argparse
import json
import math
from pathlib import Path

import numpy as np
from numba import njit

PAGE = 4096
RANGE_SHIFT = 26  # record: range << 26 | page in the range
WINDOWS_US = (10, 100, 1000, 10000)
FRACTIONS = (0.5, 0.9, 0.95, 0.99)
GRANULARITIES = (("4KiB", 0), ("64KiB", 4), ("2MiB", 9))  # name, log2 pages per unit
SALTS = tuple((0xF1E2D3C5 + s * 0x02D2D2D2) & 0xFFFFFFFF for s in range(3))  # bam_workloads' samples
MAX_RECORDS = 3 * 10**8  # sampled references one analysis takes (a pass, a page size); more: sampled here
VALIDATE_BITS = {0: (4, 6, 8), 4: (2, 4, 6), 9: (2, 4, 6)}  # full traces: the rates checked per page size


@njit(cache=True)
def stack_distances(ids, n_ids):
    """LRU stack distance of every reference (ids dense 0..n_ids-1, in order); -1 for a unit's first reference.
    A Fenwick tree over positions marks each unit's last reference: d = marks after the previous one."""
    n = ids.size
    tree = np.zeros(n + 1, np.int32)
    last = np.full(n_ids, -1, np.int64)
    out = np.empty(n, np.int32)
    total = 0  # marks set
    for t in range(n):
        p = ids[t]
        prev = last[p]
        if prev >= 0:
            s, i = 0, prev + 1  # marks at positions <= prev
            while i > 0:
                s += tree[i]
                i -= i & -i
            out[t] = total - s
            i = prev + 1
            while i <= n:
                tree[i] -= 1
                i += i & -i
            total -= 1
        else:
            out[t] = -1
        i = t + 1
        while i <= n:
            tree[i] += 1
            i += i & -i
        total += 1
        last[p] = t
    return out


@njit(cache=True)
def window_footprint(ids, us, n_ids, window, t_end):
    """Time-averaged |W(t, window)|: each reference keeps its page in the set until its next reference or for
    `window` microseconds, whichever is first (references in one microsecond count once)."""
    nxt = np.full(n_ids, t_end, np.int64)
    covered = 0
    for t in range(ids.size - 1, -1, -1):
        p = ids[t]
        gap = nxt[p] - us[t]
        if gap > 0:
            covered += min(gap, window)
        nxt[p] = us[t]
    return covered / max(1, t_end)


@njit(cache=True)
def request_window(ids, n_ids, k):
    """Mean distinct ids over all windows of k consecutive references: a reference is new in the windows that
    hold it but not its id's previous reference."""
    n = ids.size
    k = max(1, min(k, n))
    last = np.full(n_ids, -1, np.int64)
    total = 0
    for t in range(n):
        p = ids[t]
        lo = max(last[p] + 1, t - k + 1)
        hi = min(t, n - k)
        if hi >= lo:
            total += hi - lo + 1
        last[p] = t
    return total / (n - k + 1)


@njit(cache=True)
def window_positions(ids, pos, n_ids, k, x_end):
    """request_window over the full stream: the mean distinct ids over windows [s, s + k) of the full stream's
    positions, s uniform in [0, x_end - k], from the sampled references' positions pos (increasing): a reference
    is the first of its id in the windows that start in (max(previous one, x - k), x]."""
    last = np.full(n_ids, -1e300)
    span = max(x_end - k, 1.0)
    total = 0.0
    for t in range(ids.size):
        p = ids[t]
        x = pos[t]
        lo = max(last[p], x - k, 0.0)
        hi = min(x, span)
        if hi > lo:
            total += hi - lo
        last[p] = x
    return total / span


@njit(cache=True)
def fifo_misses(ids, n_ids, slots):
    """Misses of a FIFO cache of `slots` pages (BaM's ticket order: the oldest insertion leaves first)."""
    if slots <= 0:
        return ids.size
    where = np.full(n_ids, -1, np.int64)
    ring = np.full(slots, -1, np.int64)
    head, misses = 0, 0
    for t in range(ids.size):
        p = ids[t]
        if where[p] >= 0:
            continue
        misses += 1
        old = ring[head]
        if old >= 0:
            where[old] = -1
        ring[head] = p
        where[p] = head
        head = head + 1 if head + 1 < slots else 0
    return misses


def dense(pages):
    uniq, ids = np.unique(pages, return_inverse=True)
    return ids.astype(np.int32 if len(uniq) < 2**31 else np.int64), len(uniq)


def fmix32(x):
    """murmur3's 32-bit finalizer (bam_workloads.cuh fmix32), on uint32 arrays."""
    h = np.array(x, np.uint32)
    h ^= h >> np.uint32(16)
    h *= np.uint32(0x85EBCA6B)
    h ^= h >> np.uint32(13)
    h *= np.uint32(0xC2B2AE35)
    h ^= h >> np.uint32(16)
    return h


def in_sample(ids, bits, shift, salt):
    """The records (uint32 range << 26 | page) whose unit of 2^shift pages is in the sample at R = 2^-bits."""
    if bits >= 32:
        return np.zeros(len(ids), bool)
    if bits == 0:
        return np.ones(len(ids), bool)
    h = fmix32((np.asarray(ids, np.uint32) >> np.uint32(shift)) ^ np.uint32(salt))
    return (h & np.uint32((1 << bits) - 1)) == 0


def quantile_pages(sorted_dist, f, delta):
    """The smallest distance + 1 below which f of the reuses lie, with `delta` more reuses at distance 0
    (SHARDS_adj)."""
    need = f * (len(sorted_dist) + delta) - delta  # sampled reuses below the quantile
    if len(sorted_dist) == 0 or need <= 0:
        return 0.0
    return float(sorted_dist[min(len(sorted_dist) - 1, math.ceil(need) - 1)] + 1)


def analyze(pages, us, scale, window_us=10, caches=(1 << 14, 1 << 20), refs_exact=None, resident_warps=1696,
            pos=None, x_end=None, unit_shift=0, extras=True, ids=None, n_ids=None):
    """Metrics of one pass's sampled stream (pages, microseconds) at one page size (units of 2^unit_shift pages),
    scale = 1/R. pos: the references' positions in the full stream (default: the sample's own index times 1/R);
    x_end: the full stream's length. refs_exact, the device's count of every reference, gives SHARDS_adj its
    shortfall. extras: the time windows, FIFO and the by-reference counts too. ids, n_ids: the units already
    numbered 0..n_ids-1 (unit_ids: every unit of the storage, used or not; pages is then not read). Sizes are in
    4 KiB pages."""
    if (len(pages) if ids is None else len(ids)) == 0:
        return {"refs": 0, "footprint_pages": 0}
    up = 1 << unit_shift  # pages per unit
    if ids is None:
        ids, n_ids = dense(np.asarray(pages, np.int64) >> unit_shift)
    n = len(ids)
    counts = np.bincount(ids, minlength=n_ids)
    used = int(np.count_nonzero(counts))
    pos = (np.arange(n) + 0.5) * scale if pos is None else np.asarray(pos, np.float64)
    x_end = float(n * scale if x_end is None else x_end)
    d = stack_distances(ids, n_ids)
    reuse = np.sort(d[d >= 0])  # sampled distinct units, times scale for the estimate
    n_cold = n - len(reuse)
    del d
    req = {str(k): float(window_positions(ids, pos, n_ids, float(k), x_end)) * scale * up
           for k in (resident_warps, 32 * resident_warps)}
    w_pages = req[str(resident_warps)]  # W: the requests of the resident warps
    w_units = w_pages / up
    expected = n if refs_exact is None else refs_exact / scale  # sampled references the rate predicts
    delta = expected - n

    def below(units, adj):  # sampled reuses closer than `units` (estimated units), SHARDS_adj or not
        # d * scale < units <=> d < ceil(units / scale) for integer d; an integer key of the array's type keeps
        # searchsorted from converting the array
        key = reuse.dtype.type(min(math.ceil(units / scale), np.iinfo(reuse.dtype).max))
        b = float(np.searchsorted(reuse, key, "left"))
        return b + delta if adj else b

    def hit(units, adj):
        return min(1.0, max(0.0, below(units, adj) / (expected if adj else n)))

    def wss(f, adj):
        q = quantile_pages(reuse, f, delta if adj else 0)
        return max(w_pages, (q - 1) * scale * up + up if q else 0.0)

    out = {"unit_pages": up, "scale": scale, "refs": int(n * scale), "footprint_pages": int(used * scale) * up,
           "cold": int(n_cold * scale), "reuses": int(len(reuse) * scale), "W_pages": w_pages,
           "req_window_pages": req, "sampled_refs": n, "expected_sampled_refs": expected, "sampled_units": used,
           "concurrent_reuses": int(below(w_units, False) * scale),
           "temporal_reuses": int((len(reuse) - below(w_units, False)) * scale)}
    for f in FRACTIONS:
        x = int(round(f * 100))
        out[f"wss{x}_pages"] = wss(f, True)
        out[f"wss{x}_ratio_pages"] = wss(f, False)
        # the quantile 1 point either side: a wide band means WSS_x sits on a flat stretch of the CDF
        out[f"wss{x}_band_pages"] = [wss(g, True) for g in (f - 0.01, min(f + 0.01, 0.995))]
    keys = [k for k in range(6, 25) if k >= unit_shift]  # caches of 2^k pages, at least one unit
    out["lru_curve"] = {str(k): hit(float(1 << (k - unit_shift)), True) for k in keys}
    out["lru_curve_ratio"] = {str(k): hit(float(1 << (k - unit_shift)), False) for k in keys}
    for c in caches:
        out[f"lru_hit_{c}"] = hit(c / up, True)
        out[f"lru_hit_ratio_{c}"] = hit(c / up, False)
    # sampled reuses by distance (units), 1/8 octave: bin floor(8 log2(d + 1)) -- any quantile or class later
    out["distance_q8_hist"] = np.bincount(np.floor(8 * np.log2(reuse * scale + 1)).astype(np.int64)).tolist()
    for name, adj in (("classes", True), ("classes_ratio", False)):
        total = expected if adj else n
        edges = [min(max(below(e, adj), 0.0), total) for e in (w_units, (1 << 14) / up, (1 << 20) / up)]
        edges = np.maximum.accumulate(edges)
        out[name] = {"concurrent": edges[0] / total, "to_64MiB": (edges[1] - edges[0]) / total,
                     "to_4GiB": (edges[2] - edges[1]) / total,
                     "beyond": max(0.0, total - n_cold - edges[2]) / total, "cold": n_cold / total}
    if not extras:
        return out
    counts = counts[counts > 0]
    out["refs_per_unit"] = {"1": float((counts == 1).mean()), "2-16": float(((counts >= 2) & (counts <= 16)).mean()),
                            "17+": float((counts > 16).mean())}
    cum = np.cumsum(np.sort(counts)[::-1])
    out["hot_by_refs"] = {str(x): int((np.searchsorted(cum, x / 100 * n) + 1) * scale) * up for x in (50, 90, 99)}
    if unit_shift == 0:
        for c in caches:
            fifo = n - fifo_misses(ids, n_ids, int(round(c / scale)))
            out[f"fifo_hit_{c}"] = min(1.0, max(0.0, (fifo + delta) / expected))
        if us is not None:
            us = np.asarray(us, np.int64)
            t_end = int(us.max()) + 1
            out["duration_us"] = t_end
            out["W_time_pages"] = float(window_footprint(ids, us, n_ids, window_us, t_end)) * scale
            out["window_pages"] = {str(w): float(window_footprint(ids, us, n_ids, w, t_end)) * scale
                                   for w in WINDOWS_US}
    return out


def compact(m):
    """The metrics a half sample or a validation sample keeps."""
    keys = ["footprint_pages", "W_pages", "sampled_units"] + [f"wss{x}{s}_pages" for x in (50, 90, 99)
                                                              for s in ("", "_ratio")]
    out = {k: m[k] for k in keys if k in m}
    for k in ("14", "18", "20"):  # 64 MiB, 1 GiB, 4 GiB
        if k in m.get("lru_curve", {}):
            out[f"hit_{k}"], out[f"hit_ratio_{k}"] = m["lru_curve"][k], m["lru_curve_ratio"][k]
    return out


def unwrap_us(ticks):
    """globaltimer >> 10 (low 32 bits) in record order -> microseconds from the earliest record. Records leave
    the counter slightly out of clock order, so steps are signed 32-bit differences."""
    t = np.asarray(ticks, np.int64)
    if t.size == 0:
        return t
    step = (np.diff(t) + (1 << 31)) % (1 << 32) - (1 << 31)
    t = np.concatenate([[0], np.cumsum(step)])
    return (t - t.min()) * 1024 // 1000


def per_array(pages, scale, names, unit_shift=0, exact=None):
    """References and footprint (estimated, 4 KiB pages) of each storage array's range in one pass's sampled
    stream; exact: the device's references per range % 16 (a range alone in its slot)."""
    rng = pages >> RANGE_SHIFT
    out = {}
    for r in np.unique(rng):
        sel = pages[rng == r]
        a = {"refs": int(len(sel) * scale),
             "footprint_pages": int(len(np.unique(sel >> unit_shift)) * scale) << unit_shift}
        if exact is not None and sum(1 for x in names if x % 16 == r % 16) == 1:
            a["refs_estimate"], a["refs"] = a["refs"], int(exact[int(r) % 16])
        out[names.get(int(r), str(int(r)))] = a
    return out


def universe(tr, shift):
    """Every unit of 2^shift pages of the trace's storage arrays, numbered range by range: (offset per range id,
    {range id: (offset, units)}, units in all); None without the record's ranges."""
    ranges = tr.get("ranges")
    if not ranges:
        return None
    offsets = np.full(1 << (32 - RANGE_SHIFT), -1, np.int64)
    spans, total = {}, 0
    for rid, _, count in sorted(ranges.values()):
        units = (int(count) + (1 << shift) - 1) >> shift
        offsets[rid], spans[rid] = total, (total, units)
        total += units
    return offsets, spans, total


@njit(cache=True)
def unit_ids(ids, shift, offsets):
    """The records' units (uint32 range << 26 | page) numbered as universe() does; empty if a record's range is not
    in the record's list."""
    out = np.empty(ids.size, np.int32)
    for t in range(ids.size):
        x = ids[t]
        o = offsets[x >> 26]
        if o < 0:
            return out[:0]
        out[t] = o + ((x & 0x3FFFFFF) >> shift)
    return out


def per_array_units(units, scale, names, spans, total, unit_shift, exact=None):
    """per_array from universe-numbered units: each array's units are one span of the numbering."""
    counts = np.bincount(units, minlength=total)
    out = {}
    for r, (o, n) in spans.items():
        c = counts[o:o + n]
        refs = int(c.sum())
        if not refs:
            continue
        a = {"refs": int(refs * scale), "footprint_pages": int(np.count_nonzero(c) * scale) << unit_shift}
        if exact is not None and sum(1 for x in names if x % 16 == r % 16) == 1:
            a["refs_estimate"], a["refs"] = a["refs"], int(exact[r % 16])
        out[names.get(r, str(r))] = a
    return out


def samples_of(tr):
    """The trace's samples, (bits, unit_shift, salt); one-sample traces hashed fmix32(id >> unit_shift)."""
    if "samples" in tr:
        return [(int(s["bits"]), int(s["unit_shift"]), int(s["salt"])) for s in tr["samples"]]
    return [(int(tr["bits"]), int(tr.get("unit_shift", 0)), 0)]


def run_dir(path, window_us, max_records=MAX_RECORDS, validate=True):
    """A bam_workloads output directory: record.json and pass<p>_trace.bin. Besides the per-pass metrics (per page
    size), the run's whole 4 KiB stream (the cache keeps its pages across passes) through the run's own cache size,
    FIFO and LRU, against the bytes the emulated SSD served in that run."""
    path = Path(path)
    rec = json.loads((path / "record.json").read_text())
    tr = rec["trace"]
    samples = samples_of(tr)
    names = {v[0]: k for k, v in tr.get("ranges", {}).items()}  # range id -> storage array
    warps = int(rec.get("max_blocks", 424)) * int(rec.get("block", 128)) // 32  # the grid's resident warps
    union = 1 - math.prod(1 - 2.0**-b for b, _, _ in samples if b < 32)  # P(a reference is recorded)
    gran = {g: {"unit_pages": 1 << shift, "passes": []} for g, shift in GRANULARITIES}
    unis = {shift: universe(tr, shift) for _, shift in GRANULARITIES}
    stream = []  # the 4 KiB analysis's records per pass (raw, numbered), for the whole run
    for p, count in enumerate(tr["counts"]):
        raw = np.fromfile(path / f"pass{p}_trace.bin", np.uint64)
        ids = (raw & np.uint64(0xFFFFFFFF)).astype(np.uint32)
        ticks = (raw >> np.uint64(32)).astype(np.uint32)
        del raw
        exact = int(tr["refs"][p]) if "refs" in tr else None  # counted on the device
        by_range = tr["refs_by_range"][p] if "refs_by_range" in tr else None
        overflow = count > len(ids)
        full = not overflow and exact == count and any(b == 0 for b, _, _ in samples)
        rate = 1.0 if full else union
        pos = (np.arange(len(ids)) + 0.5) / rate  # positions in the full stream (exact when full)
        x_end = float(exact) if exact is not None else len(ids) / rate
        for i, (g, shift) in enumerate(GRANULARITIES):
            src = [(b, s) for b, u, s in samples if u == shift and b < 32]
            if full:
                bits, salt = 0, src[0][1] if src else SALTS[i]
            elif src:
                bits, salt = src[0]
            else:
                continue
            sel = in_sample(ids, bits, shift, salt)
            while sel.sum() > max_records:  # a nested subsample (same salt) bounds the analysis
                bits += 1
                sel = in_sample(ids, bits, shift, salt)
            uni = unis[shift]
            units = unit_ids(ids, shift, uni[0]) if uni else np.zeros(0, np.int32)
            if uni and len(units) != len(ids):  # a range the record does not list: number the units by sorting
                uni = None
            n_uni = uni[2] if uni else None

            def run(mask, scale, extras):
                us = None
                if extras and shift == 0:
                    us = unwrap_us(ticks[mask]) if "time" in tr else ticks[mask].astype(np.int64)
                return analyze(None if uni else ids[mask].astype(np.int64), us, scale, window_us,
                               refs_exact=exact, resident_warps=warps, pos=pos[mask], x_end=x_end,
                               unit_shift=shift, extras=extras, ids=units[mask] if uni else None, n_ids=n_uni)

            scale = float(1 << bits)
            m = run(sel, scale, True)
            arrays = per_array_units(units[sel], scale, names, uni[1], uni[2], shift, by_range) if uni else \
                per_array(ids[sel].astype(np.int64), scale, names, shift, by_range)
            m.update(pass_=p, sampled=int(count), kept=int(len(ids)), overflow=bool(overflow), full=bool(full),
                     bits=bits, salt=salt, arrays=arrays)
            if exact is not None:  # the sampled estimate swings with the hottest units
                m.update(refs_estimate=m["refs"], refs=exact)
            if bits > 0 and not overflow:  # the two half samples: the hash's next bit
                half = in_sample(ids, bits + 1, shift, salt)
                m["halves"] = [compact(run(h, 2 * scale, False)) for h in (half, sel & ~half)]
            if full and validate:  # the same pass from samples, against the exact metrics above
                m["validation"] = {}
                for vb in VALIDATE_BITS[shift]:
                    if vb <= bits:
                        continue
                    m["validation"][str(vb)] = [compact(run(in_sample(ids, vb, shift, vs), float(1 << vb), False))
                                                for vs in (salt, salt ^ 0x5BD1E995)]
            gran[g]["passes"].append(m)
            if shift == 0:
                stream.append((ids[sel], units[sel] if uni else None, bits, salt))
            del units
        del ids, ticks, pos
    out = {"run": str(path), "workload": rec["workload"], "trace": tr, "granularities": gran,
           "passes": gran["4KiB"]["passes"]}
    if stream:
        out["scale"] = float(1 << max(s[2] for s in stream))
    if stream and not any(m["overflow"] for m in gran["4KiB"]["passes"]):
        top = max(s[2] for s in stream)
        while sum(int(in_sample(r, top, 0, salt).sum()) if b < top else len(r) for r, _, b, salt in stream) \
                > max_records:
            top += 1
        keep = [in_sample(r, top, 0, salt) if b < top else np.ones(len(r), bool) for r, _, b, salt in stream]
        if all(u is not None for _, u, _, _ in stream):
            ids, n_ids = np.concatenate([u[k] for (_, u, _, _), k in zip(stream, keep)]), unis[0][2]
        else:
            ids, n_ids = dense(np.concatenate([r[k] for (r, _, _, _), k in zip(stream, keep)]).astype(np.int64))
        scale = float(1 << top)
        slots = rec["cache"] // rec["page"]
        d = stack_distances(ids, n_ids)
        lru = int(((d < 0) | (d * scale >= slots)).sum())
        fifo = fifo_misses(ids, n_ids, int(round(slots / scale)))
        out["whole_run"] = {"cache_pages": slots, "bits": top, "lru_miss_bytes": lru * scale * rec["page"],
                            "fifo_miss_bytes": fifo * scale * rec["page"],
                            "emu_bytes": rec.get("emu", {}).get("bytes")}
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="+", help="bam_workloads output directories with pass<p>_trace.bin")
    ap.add_argument("--window-us", type=int, default=10, help="W_time's window, microseconds")
    ap.add_argument("--max-records", type=int, default=MAX_RECORDS,
                    help="sampled references one analysis takes; more are sampled down here")
    ap.add_argument("--no-validate", action="store_true", help="full traces: skip the lower-rate samples")
    ap.add_argument("--json", type=Path)
    a = ap.parse_args()
    res = [run_dir(r, a.window_us, a.max_records, not a.no_validate) for r in a.runs]
    text = json.dumps(res, indent=1)
    if a.json:
        a.json.write_text(text + "\n")
    for r in res:
        for g, d in r["granularities"].items():
            for m in d["passes"]:
                print(f"{r['workload']:16s} {g:5s} pass {m['pass_']} R 1/{1 << m['bits']} refs {m['refs']:.3g} "
                      f"F {m['footprint_pages'] * PAGE / 2**30:.3f} GiB W {m['W_pages'] * PAGE / 2**20:.1f} MiB "
                      f"WSS90 {m['wss90_pages'] * PAGE / 2**20:.0f} / {m['wss90_ratio_pages'] * PAGE / 2**20:.0f} MiB "
                      f"hit64M {m['lru_curve']['14']:.3f} / {m['lru_curve_ratio']['14']:.3f}"
                      + (" FULL" if m["full"] else "") + (" OVERFLOW" if m["overflow"] else ""))


if __name__ == "__main__":
    main()
