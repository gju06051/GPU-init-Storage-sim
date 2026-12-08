"""Checks of working_set.py on synthetic page-reference streams with known answers."""
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

import working_set as ws


def naive_distances(pages):
    out, seen = [], []
    for p in pages:
        if p in seen:
            i = len(seen) - 1 - seen[::-1].index(p)
            out.append(len(set(seen[i + 1:])))
        else:
            out.append(-1)
        seen.append(p)
    return out


def naive_fifo(pages, slots):
    cache, misses = [], 0
    for p in pages:
        if p in cache:
            continue
        misses += 1
        cache.append(p)
        if len(cache) > slots:
            cache.pop(0)
    return misses


def sample(pages, us, bits):
    """The device's spatial sampling: mix64(page) & (2^bits - 1) == 0."""
    mask = (1 << bits) - 1
    keep = np.array([(mix64(int(p)) & mask) == 0 for p in pages])
    return pages[keep], us[keep]


def mix64(x):
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9 & (2**64 - 1)
    x = (x ^ (x >> 27)) * 0x94D049BB133111EB & (2**64 - 1)
    return x ^ (x >> 31)


def fmix32_ref(h):
    h ^= h >> 16
    h = h * 0x85EBCA6B & 0xFFFFFFFF
    h ^= h >> 13
    h = h * 0xC2B2AE35 & 0xFFFFFFFF
    return h ^ (h >> 16)


def write_run(d, ids, samples, total, ranges):
    """A run directory as bam_workloads writes it: the records of `ids` (uint32 range << 26 | page, the full
    stream) that bw_page_trace keeps with these samples (bits, unit_shift, salt), one tick per 100 references."""
    keep = np.zeros(len(ids), bool)
    for bits, shift, salt in samples:
        keep |= ws.in_sample(ids, bits, shift, salt)
    ticks = (np.arange(len(ids)) // 100).astype(np.uint64)
    (ids[keep].astype(np.uint64) | ticks[keep] << np.uint64(32)).tofile(Path(d) / "pass0_trace.bin")
    rec = {"workload": "t", "cache": 1 << 30, "page": ws.PAGE, "max_blocks": 4, "block": 128,
           "trace": {"bits": samples[0][0], "unit_shift": samples[0][1],
                     "samples": [{"bits": b, "unit_shift": u, "salt": s} for b, u, s in samples],
                     "counts": [int(keep.sum())], "refs": [total], "refs_by_range": [[total] + [0] * 15],
                     "time": "globaltimer >> 10, low 32 bits", "ranges": ranges}}
    (Path(d) / "record.json").write_text(json.dumps(rec))


class WorkingSetTests(unittest.TestCase):
    def test_stack_distances_match_naive(self):
        rng = np.random.default_rng(1)
        for n_pages in (3, 17, 64):
            pages = rng.integers(0, n_pages, 500)
            ids, n = ws.dense(pages)
            self.assertEqual(ws.stack_distances(ids, n).tolist(), naive_distances(pages.tolist()))

    def test_fifo_matches_naive(self):
        rng = np.random.default_rng(2)
        pages = rng.integers(0, 40, 2000)
        ids, n = ws.dense(pages)
        for slots in (1, 7, 39, 40):
            self.assertEqual(ws.fifo_misses(ids, n, slots), naive_fifo(ids.tolist(), slots))

    def test_cyclic_scan(self):
        """k passes over P pages: every reuse is at distance P - 1; LRU and FIFO hit only when P pages fit."""
        P, k = 1000, 4
        pages = np.tile(np.arange(P), k)
        us = np.arange(len(pages)) * 100  # far apart: no concurrency
        m = ws.analyze(pages, us, 1.0, window_us=10, caches=(P - 1, P), resident_warps=1)
        self.assertEqual(m["footprint_pages"], P)
        self.assertEqual(m["cold"], P)
        self.assertEqual(m["wss95_pages"], P)
        self.assertEqual(m["wss95_band_pages"], [P, P])  # one distance: no spread
        self.assertAlmostEqual(m[f"lru_hit_{P}"], (k - 1) / k)
        self.assertEqual(m[f"lru_hit_{P - 1}"], 0.0)
        self.assertAlmostEqual(m[f"fifo_hit_{P}"], (k - 1) / k)
        self.assertAlmostEqual(m["classes"]["to_64MiB"], (k - 1) / k)  # distance P - 1 < 2^14 pages

    def test_concurrent_reuses_are_not_working_set(self):
        """16 warps reading one page at once (a coalesced scan): their reuses fall inside W."""
        P, per = 512, 16
        pages = np.repeat(np.arange(P), per)
        us = np.repeat(np.arange(P) * 50, per)  # each page's 16 references in the same microsecond
        m = ws.analyze(pages, us, 1.0, window_us=10)
        self.assertEqual(m["temporal_reuses"], 0)
        self.assertEqual(m["concurrent_reuses"], P * (per - 1))
        self.assertEqual(m["wss95_pages"], max(m["W_pages"], 1.0))  # a coalesced scan needs W only

    def test_request_window(self):
        """Windows of k references over a cyclic scan of P pages hold min(k, P) pages."""
        P = 100
        ids = np.tile(np.arange(P), 30)
        for k in (1, 10, 100, 250):
            self.assertAlmostEqual(ws.request_window(ids, P, k), min(k, P))
        # 16 references a page: of the 1585 windows of 16, the 100 aligned ones hold one page, the rest two
        self.assertAlmostEqual(ws.request_window(np.repeat(np.arange(P), 16), P, 16), (100 + 1485 * 2) / 1585)

    def test_wss_stable_under_sampling(self):
        """Most reuses just around W (5 references a page, 40 pages apart) and one long reuse a page (a second
        pass): WSS95 over all reuses estimates within 15 % at R = 1/16."""
        rng = np.random.default_rng(5)
        P, per, gap = 1 << 15, 5, 40
        pos = (np.arange(P)[:, None] + gap * np.arange(per)[None, :]).ravel()
        order = np.lexsort((rng.random(pos.size), pos))
        one = np.repeat(np.arange(P), per)[order]
        pages = np.concatenate([one, one])
        us = np.concatenate([pos[order], pos[order] + pos.max() + 1])
        full = ws.analyze(pages, us, 1.0, window_us=gap)
        sp, su = sample(pages, us, 4)
        part = ws.analyze(sp, su, 16.0, window_us=gap, refs_exact=len(pages))
        self.assertLess(abs(part["wss95_pages"] / full["wss95_pages"] - 1), 0.15)

    def test_unwrap_clock(self):
        """The raw clock wraps at 2^32 ticks and records are slightly out of order: microseconds from the first."""
        ticks = (np.array([5, 3, 1000, 1 << 31, (1 << 32) - 2, 7, 9]) + (1 << 32) - 10) % (1 << 32)
        us = ws.unwrap_us(ticks)
        exact = np.array([5, 3, 1000, 1 << 31, (1 << 32) - 2, (1 << 32) + 7, (1 << 32) + 9]) - 3
        self.assertEqual(us.tolist(), (exact * 1024 // 1000).tolist())

    def test_window_footprint(self):
        """One page referenced every 5 us over 100 us: W(10 us) = 1 page; two pages alternate: 2."""
        us = np.arange(0, 100, 5)
        one = ws.window_footprint(np.zeros(len(us), np.int64), us, 1, 10, 100)
        self.assertAlmostEqual(one, 1.0)
        two = ws.window_footprint(np.arange(len(us)) % 2, us, 2, 10, 100)
        self.assertAlmostEqual(two, 1.95)  # the second page starts at 5 us

    def test_spatial_sampling_estimates(self):
        """Zipf references over 2^16 pages: R = 1/16 estimates the footprint and WSS95 within 15 % and the LRU hit
        ratio within 0.03. (The reference count itself swings with the few hottest pages: the device counts it.)"""
        rng = np.random.default_rng(3)
        n_pages = 1 << 16
        pages = (rng.zipf(1.2, 400_000) - 1) % n_pages
        us = np.arange(len(pages)) // 64
        full = ws.analyze(pages, us, 1.0, window_us=1)
        sp, su = sample(pages, us, 4)
        part = ws.analyze(sp, su, 16.0, window_us=1, refs_exact=len(pages))
        for key in ("footprint_pages", "wss95_pages"):
            self.assertLess(abs(part[key] / full[key] - 1), 0.15, key)
        self.assertLess(abs(part[f"lru_hit_{1 << 14}"] - full[f"lru_hit_{1 << 14}"]), 0.03)

    def test_spatial_sampling_uniform(self):
        """Uniform references: the sampled LRU hit ratio follows the full one at every cache size."""
        rng = np.random.default_rng(4)
        pages = rng.integers(0, 1 << 15, 300_000)
        us = np.arange(len(pages)) // 64
        caches = (1 << 10, 1 << 13, 1 << 14)
        full = ws.analyze(pages, us, 1.0, window_us=1, caches=caches)
        sp, su = sample(pages, us, 3)
        part = ws.analyze(sp, su, 8.0, window_us=1, caches=caches)
        for c in caches:
            self.assertLess(abs(part[f"lru_hit_{c}"] - full[f"lru_hit_{c}"]), 0.02, c)
            self.assertLess(abs(part[f"fifo_hit_{c}"] - full[f"fifo_hit_{c}"]), 0.02, c)

    def test_run_dir_ranges(self):
        """A run directory with records range << 26 | page: the same page number in two ranges is two pages, each
        array gets its own counts, and the whole run's FIFO through the run's cache misses each page once."""
        x = np.arange(100, dtype=np.uint64)  # range 0, pages 0..99
        y = np.arange(50, dtype=np.uint64) | np.uint64(1 << ws.RANGE_SHIFT)  # range 1, pages 0..49
        pages = np.concatenate([x, y, x])
        us = np.arange(len(pages), dtype=np.uint64)
        rec = {"workload": "t", "cache": 1 << 20, "page": ws.PAGE, "emu": {"bytes": 150 * ws.PAGE},
               "trace": {"bits": 0, "counts": [len(pages)], "refs": [len(pages)],
                         "ranges": {"x": [0, 0, 100], "y": [1, 100, 50]}}}
        with tempfile.TemporaryDirectory() as d:
            (pages | us << np.uint64(32)).tofile(Path(d) / "pass0_trace.bin")
            (Path(d) / "record.json").write_text(json.dumps(rec))
            out = ws.run_dir(d, window_us=1)
        m = out["passes"][0]
        self.assertEqual(m["footprint_pages"], 150)
        self.assertEqual(m["arrays"], {"x": {"refs": 200, "footprint_pages": 100},
                                       "y": {"refs": 50, "footprint_pages": 50}})
        self.assertEqual(out["whole_run"]["fifo_miss_bytes"], 150 * ws.PAGE)
        # a 64 KiB unit holds 16 pages: x's 100 pages are 7 units, y's 50 are 4 (sizes in 4 KiB pages)
        self.assertEqual(out["granularities"]["64KiB"]["passes"][0]["footprint_pages"], (7 + 4) * 16)

    def test_fmix32_matches_the_device(self):
        """bam_workloads' fmix32 (murmur3's finalizer; fmix32(1) = 0x514e28b7)."""
        xs = np.array([0, 1, 2, 0xDEADBEEF, 0xFFFFFFFF], np.uint32)
        self.assertEqual(ws.fmix32(xs).tolist(), [fmix32_ref(int(x)) for x in xs])
        self.assertEqual(fmix32_ref(1), 0x514E28B7)
        # the salts keep every real unit's hash input nonzero: range < 32 at 4 KiB, any unit at 64 KiB and 2 MiB
        self.assertTrue(all(s >> ws.RANGE_SHIFT >= 32 and s >> 31 for s in ws.SALTS))

    def test_unit_sample_windows_in_the_full_stream(self):
        """A scan with 2 requests a page: a 2 MiB-unit sample's W, its windows placed in the full stream, is the
        exact W times (sampled units / expected units); windows of K R sampled references cut the sampled units'
        bursts of references and overcount by about 1/R units."""
        pages = np.repeat(np.arange(1 << 18, dtype=np.uint32), 2)  # 1 GiB, 512 units of 2 MiB
        k = 1696
        ids, n = ws.dense(pages >> np.uint32(9))
        exact = ws.request_window(ids, n, k) * 512
        for salt in ws.SALTS:
            sel = ws.in_sample(pages, 3, 9, salt)
            m = ws.analyze(pages[sel], None, 8.0, pos=np.flatnonzero(sel) + 0.5, x_end=len(pages), unit_shift=9,
                           resident_warps=k, extras=False)
            drawn = m["sampled_units"] * 8 / 512  # every unit of a scan is alike: only how many are drawn counts
            self.assertLess(abs(m["W_pages"] / exact - drawn), 0.02)
            sid, sn = ws.dense(pages[sel] >> np.uint32(9))
            self.assertGreater(ws.request_window(sid, sn, round(k / 8)) * 8 * 512 / exact - drawn, 1.0)

    def test_run_dir_three_samples(self):
        """A trace with a 4 KiB, a 64 KiB and a 2 MiB sample of one stream (hot 2 MiB regions, random pages in
        them): each page size comes from its own sample and is near the full trace's metrics; a sample at R = 1
        makes the trace full; the device's per-range count is the array's exact reference count. (The hottest
        region takes ~30 % of the references, so the ratio estimator swings with whether it is drawn; SHARDS_adj,
        which the device's exact count corrects, does not.)"""
        rng = np.random.default_rng(7)
        units = (rng.zipf(1.3, 600_000) - 1) % 256  # 256 regions of 2 MiB, Zipf by region
        pages = (units * 512 + rng.integers(0, 512, units.size)).astype(np.uint32)
        ranges = {"x": [0, 0, 1 << 17]}
        with tempfile.TemporaryDirectory() as full_dir, tempfile.TemporaryDirectory() as part_dir:
            write_run(full_dir, pages, [(0, 0, ws.SALTS[0])], len(pages), ranges)
            write_run(part_dir, pages, [(2, 0, ws.SALTS[0]), (2, 4, ws.SALTS[1]), (1, 9, ws.SALTS[2])],
                      len(pages), ranges)
            full = ws.run_dir(full_dir, window_us=1, validate=False)
            part = ws.run_dir(part_dir, window_us=1)
        for g, bits in (("4KiB", 2), ("64KiB", 2), ("2MiB", 1)):
            f, p = full["granularities"][g]["passes"][0], part["granularities"][g]["passes"][0]
            self.assertTrue(f["full"])
            self.assertEqual((p["full"], p["bits"]), (False, bits), g)
            self.assertEqual(len(p["halves"]), 2)
            for key in ("footprint_pages", "wss90_pages"):
                self.assertLess(abs(p[key] / f[key] - 1), 0.15, (g, key))
            self.assertLess(abs(p["lru_curve"]["16"] - f["lru_curve"]["16"]), 0.02, g)
            self.assertEqual(p["arrays"]["x"]["refs"], len(pages))


if __name__ == "__main__":
    unittest.main()
