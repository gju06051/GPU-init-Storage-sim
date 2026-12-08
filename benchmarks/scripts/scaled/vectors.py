"""Vector cases at the scaled tiers: the fixture's standard normal vectors (dim 64) with more rows, Gaussian
clusters where an index needs them (02, 03), the native exports' index layouts built by the generator and the
fixture's trained models (10, 25, 26) on the larger data; outputs computed with the kernels' arithmetic (warp_l2's
lane order, seq_l2, (distance, key) order, fma_f64) in numba without fastmath (nothing contracted to FMA), chunk
by chunk on numba's thread count (numpy's generators and the nogil kernels release the GIL)."""
import json
import math
import mmap
from concurrent.futures import ThreadPoolExecutor

import numba
import numpy as np
from numba import njit, prange

from . import CACHE_BYTES, GPU_BUDGET, Out, case, chunk_rng, chunks, fit, test
from .common import BENCH, DERIVED

DIM, K = 64, 10        # the fixture's dim and k (_wl2 is written for dim 64)
VSTEP = 1 << 20        # vectors per generation chunk (256 MiB): fixed, so the data do not depend on the threads
F32 = np.float32
F0, INF = F32(0), F32(np.inf)
KEY_MAX = np.iinfo(np.int64).max
GROUP, VECLEN = 32, 4  # cuVS IVF-Flat lists: 32-row groups of 16 B chunks [group][dim / 4][32 rows][4]
SIGMA = 0.5            # cluster spread a component (02, 03): centers of norm 8 sit ~11 apart, members ~4 away
ROWS_PAGE = 16         # 64-float32 rows a 4 KiB BaM page (storage arrays start 64 KiB aligned)


def pmap(fn, items):
    """fn over items on numba's thread count (numpy's generators and the nogil kernels release the GIL)."""
    with ThreadPoolExecutor(numba.get_num_threads()) as ex:
        return list(ex.map(fn, items))


def random_reads(path):
    """A read-only memmap for scattered reads: MADV_RANDOM, so pages that left the page cache come back
    without read-around."""
    arr = np.load(path, mmap_mode="r")
    mm = getattr(arr, "_mmap", None)
    if mm is not None and hasattr(mmap, "MADV_RANDOM"):
        mm.madvise(mmap.MADV_RANDOM)
    return np.asarray(arr)


def affine(rng, n):
    """(a, b) of the bijection i -> (a i + b) mod n."""
    a = int(rng.integers(n // 3, 2 * n // 3)) | 1
    while math.gcd(a, n) != 1:
        a += 2
    return a, int(rng.integers(0, n))


def sphere(rng, n):
    """n centers of norm sqrt(DIM), the typical norm of a standard normal vector: with random norms the smallest
    centers are nearest to most queries (hubs), and a pass probes far fewer lists."""
    c = rng.standard_normal((n, DIM))
    return (c / np.linalg.norm(c, axis=1, keepdims=True) * np.sqrt(DIM)).astype(F32)


def write_normal(out, name, tier, salt, rows, then=None):
    """generated/<case>/vectors.npy: standard normal float32 rows (the fixture's distribution), one chunk_rng
    stream a VSTEP rows; then(index, a, b, v) runs on each chunk once written. Returns then's results."""
    with out.gen_memmap("vectors.npy", (rows, DIM), F32) as mm:
        v = np.asarray(mm)

        def one(item):
            i, (a, b) = item
            chunk_rng(name, tier, salt, i).standard_normal(out=v[a:b], dtype=F32)
            return then(i, a, b, v) if then else None
        return pmap(one, list(enumerate(chunks(rows, VSTEP))))


def merge(parts, k):
    """The k smallest (distance, key) a query over chunk partials [(distances, keys)], each (queries, k)."""
    d = np.concatenate([p[0] for p in parts], axis=1)
    keys = np.concatenate([p[1] for p in parts], axis=1)
    order = np.stack([np.lexsort((keys[q], d[q]))[:k] for q in range(len(d))])
    return np.take_along_axis(d, order, 1), np.take_along_axis(keys, order, 1)


def list_sizes(rng, lists, rows):
    """List sizes uniform within +-25 % of the mean (IVF lists are roughly balanced), summing to rows."""
    w = rng.uniform(0.75, 1.25, lists)
    sizes = np.floor(w / w.sum() * rows).astype(np.int64)
    sizes[:rows - int(sizes.sum())] += 1
    return sizes


def list_chunks(sizes, target):
    """[l0, l1) ranges of whole lists, about target rows each."""
    ends = np.searchsorted(np.cumsum(sizes), np.arange(target, int(sizes.sum()) + target, target), "left") + 1
    ends = np.unique(np.minimum(ends, len(sizes)))
    return list(zip([0, *ends[:-1].tolist()], ends.tolist()))


def probers(probes, lists):
    """The (query, rank) pairs probing each list, ascending: CSR offsets and pair ids query * n_probes + rank."""
    flat = probes.ravel()
    counts = np.bincount(flat, minlength=lists)
    return np.concatenate([[0], np.cumsum(counts)]).astype(np.int64), np.argsort(flat, kind="stable").astype(np.int64)


def budget_check(storage, gpu, what):
    if storage + CACHE_BYTES + gpu > GPU_BUDGET:
        raise ValueError(f"{what}: {(storage + CACHE_BYTES + gpu) / 2**30:.1f} GiB exceeds the GPU budget")


# ------------------------------------------------------------------ kernels (the BaM kernels' arithmetic)
@njit(inline="always")
def _wl2(a, i, b, j, acc):
    """warp_l2 of a[i] - b[j], dim 64: lane l holds (0 + d_l^2) + d_{l+32}^2 (the first add is exact), then lane
    0 of the xor butterfly; acc: 32 float32 of scratch."""
    for l in range(32):
        d0 = a[i, l] - b[j, l]
        d1 = a[i, l + 32] - b[j, l + 32]
        acc[l] = d0 * d0 + d1 * d1
    for l in range(16):
        acc[l] = acc[l] + acc[l + 16]
    for l in range(8):
        acc[l] = acc[l] + acc[l + 8]
    for l in range(4):
        acc[l] = acc[l] + acc[l + 4]
    return (acc[0] + acc[2]) + (acc[1] + acc[3])


@njit(inline="always")
def _seq_l2(a, i, b, j):
    """seq_l2 (ivf_scan): float32 sum over the components in order."""
    acc = F0
    for c in range(a.shape[1]):
        d = a[i, c] - b[j, c]
        acc = acc + d * d
    return acc


@njit(inline="always")
def _less(da, ka, db, kb):
    return da < db or (da == db and ka < kb)


@njit(inline="always")
def _push(td, tk, q, d, key):
    """Row q of (td, tk) keeps the smallest (distance, key) pairs pushed, ascending (warp_select's order)."""
    k = td.shape[1]
    if _less(d, key, td[q, k - 1], tk[q, k - 1]):
        p = k - 1
        while p > 0 and _less(d, key, td[q, p - 1], tk[q, p - 1]):
            td[q, p] = td[q, p - 1]
            tk[q, p] = tk[q, p - 1]
            p -= 1
        td[q, p] = d
        tk[q, p] = key


@njit(nogil=True)
def _cluster_rows(v, a, b, z, centers, sigma):
    """v[r] = v[r] * sigma + centers[z[r - a]] for rows a..b (v holds standard normal noise)."""
    for r in range(a, b):
        for j in range(v.shape[1]):
            v[r, j] = v[r, j] * sigma + centers[z[r - a], j]


@njit(parallel=True)
def _coarse(queries, centers, n_probes):
    """ivf_coarse: warp_l2 to every center, the n_probes smallest (distance, list) in that order."""
    probes = np.empty((queries.shape[0], n_probes), np.int64)
    for q in prange(queries.shape[0]):
        acc = np.empty(32, F32)
        td, tk = np.full((1, n_probes), INF, F32), np.full((1, n_probes), KEY_MAX, np.int64)
        for c in range(centers.shape[0]):
            _push(td, tk, 0, _wl2(queries, q, centers, c, acc), c)
        probes[q] = tk[0]
    return probes


@njit(parallel=True)
def _select_rows(dist, keys, k):
    """warp_select a row: the k smallest (distance, key) of its candidates."""
    out_d, out_k = np.empty((dist.shape[0], k), F32), np.empty((dist.shape[0], k), np.int64)
    for q in prange(dist.shape[0]):
        td, tk = np.full((1, k), INF, F32), np.full((1, k), KEY_MAX, np.int64)
        for c in range(dist.shape[1]):
            _push(td, tk, 0, dist[q, c], keys[q, c])
        out_d[q], out_k[q] = td[0], tk[0]
    return out_d, out_k


@njit(nogil=True)
def _assign_part(v, a, b, cent, labels, mind, counts):
    """kmeans_assign of rows a..b (labels, mind indexed from a): the first centroid of the smallest warp_l2
    (strict <, the lowest index on a tie); counts the rows a centroid."""
    acc = np.empty(32, F32)
    for r in range(a, b):
        best, bk = INF, 0
        for c in range(cent.shape[0]):
            d = _wl2(v, r, cent, c, acc)
            if d < best:
                best, bk = d, c
        labels[r - a] = bk
        mind[r - a] = best
        counts[bk] += 1


# ------------------------------------------------------------------ 01 refine
def size_01(tier):
    # storage: rows of 64 float32 (256 B); GPU a row (a query per 1024 rows): queries 256 B, candidates 512,
    # distances 256, outputs 120 a query
    rows, note = fit(tier, 256, gpu_per_unit=2, multiple=1024)
    return {"rows": rows, "queries": rows // 1024, "candidates": 64, "storage_bytes": rows * 256, "note": note}


def distinct_rows(rng, n_rows, n, width):
    """n rows of `width` distinct random row ids (warp_select's keys must be distinct)."""
    ids = rng.integers(0, n_rows, (n, width), dtype=np.int64)
    while True:
        s = np.sort(ids, axis=1)
        dup = np.flatnonzero((s[:, 1:] == s[:, :-1]).any(axis=1))
        if not dup.size:
            return ids
        ids[dup] = rng.integers(0, n_rows, (dup.size, width), dtype=np.int64)


@njit(nogil=True)
def _refine_part(v, queries, flat, order, n_cand, dist):
    """refine_distances of the candidates order[...] (flat index query * n_cand + slot, ascending rows)."""
    acc = np.empty(32, F32)
    for t in range(order.size):
        w = order[t]
        dist[w] = _wl2(queries, w // n_cand, v, flat[w], acc)


def refine_reference(v, queries, cands, k):
    flat = cands.ravel()
    order = np.argsort(flat, kind="stable")
    dist = np.empty(flat.size, F32)
    pmap(lambda p: _refine_part(v, queries, flat, order[p[0]:p[1]], cands.shape[1], dist),
         chunks(order.size, 1 << 18))
    return _select_rows(dist.reshape(cands.shape), cands, k)


@case("01_cuvs_refine", plan=size_01)
def refine(out: Out, tier):
    """64 random distinct rows a query as candidates, a query per 1024 rows: about one candidate a 4 KiB page."""
    name = "01_cuvs_refine"
    s = size_01(tier)
    rows, nq, nc = s["rows"], s["queries"], s["candidates"]
    write_normal(out, name, tier, 0, rows)
    queries = chunk_rng(name, tier, 1, 0).standard_normal((nq, DIM), dtype=F32)
    cands = distinct_rows(chunk_rng(name, tier, 2, 0), rows, nq, nc)
    out.gen("queries.npy", queries)
    out.gen("candidate_ids.npy", cands)
    dist, ids = refine_reference(np.asarray(np.load(out.gen_path("vectors.npy"), mmap_mode="r")), queries, cands, K)
    out.der("expected_ids", ids)
    out.der("expected_distances", dist)
    pages = int(np.unique(cands // ROWS_PAGE).size)
    out.lock({"generator": {"vectors": "standard normal float32 (the fixture's)", "queries": "standard normal",
                            "candidates": f"{nc} distinct uniform random rows a query, a query per 1024 rows"},
              "oracle": "warp_l2 of every candidate, then the k smallest (distance, id)"})
    out.config({"rows": rows, "queries": nq, "candidates": nc})
    return {**s, "pages_touched": pages, "page_fraction": round(pages / -(-rows // ROWS_PAGE), 4)}


# ------------------------------------------------------------------ 02 IVF-Flat
LISTS_02 = {"tiny": 64, "middle": 2048, "large": 4096, "xlarge": 8192,  # ~sqrt(rows)
            "sim32m": 256, "sim128m": 512, "sim512m": 1024,
            "sim4m": 32, "sim16m": 64, "sim64m": 128}  # 1/8 tiers: 1/8 of the lists, of their rows each the same
PROBES_02 = {"tiny": 8, "middle": 32, "large": 32, "xlarge": 32, "sim32m": 32, "sim128m": 32, "sim512m": 32,
             "sim4m": 32, "sim16m": 32, "sim64m": 32}
SCANS_02 = 2  # list scans a pass, queries x probes / lists: most lists probed (86 % if the probes were random)


def layout_02(tier):
    lists, probes = LISTS_02[tier], PROBES_02[tier]
    nq = SCANS_02 * lists // probes
    # storage: list data 256 B and list index 8 B a row; GPU: candidate distance and position (12 B) for queries x
    # buffer_stride slots, the stride being the probes' largest padded lists (~1.25 x the mean): 30 B a row;
    # fixed: up to 31 padding rows a list, the coarse distances, centers, list offsets and sizes, queries
    rows, note = fit(tier, 264, gpu_per_unit=12 * SCANS_02 * 5 // 4,
                     fixed=lists * (31 * 264 + 4 * nq + 256 + 12) + nq * 300, multiple=32)
    sizes = list_sizes(chunk_rng("02_cuvs_ivf_flat", tier, 1, 0), lists, rows)
    padded = -(-sizes // GROUP) * GROUP
    stride = int(np.sort(padded)[::-1][:probes].sum())
    return {"rows": rows, "lists": lists, "probes": probes, "queries": nq, "padded_rows": int(padded.sum()),
            "buffer_stride": stride, "storage_bytes": int(padded.sum()) * 264, "gpu_buffer_bytes": nq * stride * 12,
            "note": note}, sizes


@njit(nogil=True)
def _ivf_flat_part(x, l0, l1, first, sizes, offsets, centers, sigma, pa, pb, n, queries, p_off, p_pairs,
                   n_probes, k, data, indices):
    """Lists l0..l1: their rows (x holds the noise; row = noise * sigma + center) with their ids (an affine
    permutation of the rank in list order) in cuVS's interleaved groups, padding zero with id -1; and the k
    smallest (seq_l2, padded position) of every query probing them."""
    nq, dim = queries.shape[0], x.shape[1]
    td, tk = np.full((nq, k), INF, F32), np.full((nq, k), KEY_MAX, np.int64)
    base = first[l0]
    for lst in range(l0, l1):
        for t in range(first[lst] - base, first[lst + 1] - base):
            for j in range(dim):
                x[t, j] = x[t, j] * sigma + centers[lst, j]
        for i in range(offsets[lst + 1] - offsets[lst]):
            pos = offsets[lst] + i
            g = pos // GROUP * GROUP * dim + pos % GROUP * VECLEN
            valid = i < sizes[lst]
            indices[pos] = (pa * (first[lst] + i) + pb) % n if valid else -1
            for j in range(dim):
                data[g + j // VECLEN * GROUP * VECLEN + j % VECLEN] = x[first[lst] - base + i, j] if valid else F0
        for pp in range(p_off[lst], p_off[lst + 1]):
            q = p_pairs[pp] // n_probes
            for i in range(sizes[lst]):
                _push(td, tk, q, _seq_l2(queries, q, x, first[lst] - base + i), offsets[lst] + i)
    return td, tk


@case("02_cuvs_ivf_flat", plan=lambda tier: layout_02(tier)[0])
def ivf_flat(out: Out, tier):
    """An IVF-Flat index built in list order: list l's rows are Gaussian around center l (so its nearest
    center); queries drawn like the rows, each probing its nearest lists, SCANS_02 list scans a pass."""
    name = "02_cuvs_ivf_flat"
    s, sizes = layout_02(tier)
    lists, probes, nq, rows = s["lists"], s["probes"], s["queries"], s["rows"]
    budget_check(s["storage_bytes"], s["gpu_buffer_bytes"], name)
    rng = chunk_rng(name, tier, 0, 0)
    centers = sphere(rng, lists)
    pa, pb = affine(rng, rows)
    q_rng = chunk_rng(name, tier, 2, 0)
    zq = q_rng.integers(0, lists, nq)
    queries = q_rng.standard_normal((nq, DIM), dtype=F32)
    _cluster_rows(queries, 0, nq, zq, centers, F32(SIGMA))
    probe = _coarse(queries, centers, probes)
    p_off, p_pairs = probers(probe, lists)
    offsets = np.concatenate([[0], np.cumsum(-(-sizes // GROUP) * GROUP)]).astype(np.int64)
    first = np.concatenate([[0], np.cumsum(sizes)]).astype(np.int64)
    with out.der_memmap("ivf_list_data", (int(offsets[-1]) * DIM,), F32) as dm, \
            out.der_memmap("ivf_list_indices", (int(offsets[-1]),), np.int64) as im:
        data, indices = np.asarray(dm), np.asarray(im)

        def one(item):
            i, (l0, l1) = item
            x = chunk_rng(name, tier, 3, i).standard_normal((int(first[l1] - first[l0]), DIM), dtype=F32)
            return _ivf_flat_part(x, l0, l1, first, sizes, offsets, centers, F32(SIGMA), pa, pb, rows, queries,
                                  p_off, p_pairs, probes, K, data, indices)
        parts = pmap(one, list(enumerate(list_chunks(sizes, VSTEP))))
    dist, pos = merge(parts, K)
    ids = np.load(out.der_path("ivf_list_indices.npy"), mmap_mode="r")[pos]
    out.gen("queries.npy", queries)
    for nm, arr in (("ivf_centers", centers), ("ivf_list_offsets", offsets),
                    ("ivf_list_sizes", sizes.astype(np.uint32)), ("expected_ids", ids), ("expected_distances", dist),
                    ("expected_probes", probe.astype(np.uint32))):
        out.der(nm, arr)
    probed = np.unique(probe)
    out.lock({"layout": {"group_rows": GROUP, "veclen": VECLEN, "dim": DIM,
                         "list_data": "cuVS interleaved groups, lists concatenated, each padded to 32 rows (zeros)",
                         "ivf_list_offsets": "padded-row offset of each list",
                         "ivf_list_indices": "dataset id of each padded row (-1: padding)"},
              "generator": {"centers": "standard normal directions of norm 8 (sqrt(dim))",
                            "rows": f"center of their list + {SIGMA} x standard normal",
                            "list_sizes": "uniform within +-25 % of the mean", "ids": "affine permutation of the rank",
                            "queries": f"center of a random list + {SIGMA} x standard normal"},
              "oracle": "bam_reference.ivf_flat: warp_l2 probes, seq_l2 scan, (distance, padded row)"})
    out.config({"rows": rows, "n_lists": lists, "n_probes": probes, "queries": nq})
    scanned = int(sizes[probe].sum())
    return {**s, "lists_probed": int(probed.size), "list_fraction": round(probed.size / lists, 4),
            "rows_scanned": scanned, "scans_of_storage": round(scanned / rows, 3),
            "distinct_fraction": round(int(sizes[probed].sum()) / rows, 4)}


# ------------------------------------------------------------------ 03 CAGRA-graph proxy
# the proxy search converges after ~90 iterations, ~2.9K random rows a query: ~0.7x the storage's pages a pass.
# At sim32m and sim128m a cluster holds 1.4K and 5.5K rows, so a search's neighbors repeat and it reads ~1.9K and
# ~2.3K rows: their query counts (measured) keep the A100 tiers' ~0.7x page reads and ~0.45 distinct pages a pass.
NQ_03 = {"tiny": 32, "middle": 128, "large": 512, "xlarge": 2048, "sim32m": 3, "sim128m": 9, "sim512m": 32,
         "sim4m": 1, "sim16m": 1, "sim64m": 4}  # 1/8 tiers: 1/8 of the queries, at least one
CLUSTERS_03, DEGREE_03, FAR_03 = 64, 32, 4  # 28 neighbors in the row's cluster, 4 anywhere


def size_03(tier):
    nq = NQ_03[tier]
    # storage: 64 float32 and 32 uint32 neighbors (384 B) a row; GPU: the visited bitmaps (queries / 8 B a row) and
    # per query 64 candidates (12 B each), the query and outputs
    rows, note = fit(tier, 384, gpu_per_unit=-(-nq // 8), fixed=nq * (64 * 12 + 256 + 128), multiple=1024)
    return {"rows": rows, "queries": nq, "degree": DEGREE_03, "clusters": CLUSTERS_03, "storage_bytes": rows * 384,
            "gpu_buffer_bytes": nq * (-(-rows // 32)) * 4, "note": note}


@njit(inline="always")
def _mix64(x):
    x = (x ^ (x >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
    x = (x ^ (x >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
    return x ^ (x >> np.uint64(31))


@njit(inline="always")
def _visit(table, node, bits):
    """Adds node to an open-addressing set; False when it was there (the kernel's visited bitmap)."""
    mask = (1 << bits) - 1
    s = np.int64((np.uint64(node) * np.uint64(0x9E3779B97F4A7C15)) >> np.uint64(64 - bits))
    while True:
        t = table[s]
        if t == node:
            return False
        if t < 0:
            table[s] = node
            return True
        s = (s + 1) & mask


@njit(inline="always")
def _insert(cd, cid, cex, count, d, node):
    """graph_search's insertion into the (distance, id) ordered candidate list; returns the new count."""
    itopk = cd.size
    if count < itopk or _less(d, node, cd[count - 1], cid[count - 1]):
        if count < itopk:
            pos = count
            count += 1
        else:
            pos = itopk - 1
        while pos > 0 and _less(d, node, cd[pos - 1], cid[pos - 1]):
            cd[pos], cid[pos], cex[pos] = cd[pos - 1], cid[pos - 1], cex[pos - 1]
            pos -= 1
        cd[pos], cid[pos], cex[pos] = d, node, 0
    return count


@njit(parallel=True)
def _graph_search(vec, graph, queries, k, itopk, n_seeds, max_it, salt):
    """bam_workloads.cuh graph_search, a query at a time: seeds mix64(salt + q * golden + j) % rows, then expand
    the best unexplored candidate (search width 1) and score its neighbors not visited before. Also returns
    (iterations, evaluations) and the rows scored and expanded (-1 padded)."""
    nq, n_rows, degree = queries.shape[0], vec.shape[0], graph.shape[1]
    out_d, out_ids = np.empty((nq, k), F32), np.empty((nq, k), np.int64)
    stats = np.zeros((nq, 2), np.int64)
    scored = np.full((nq, n_seeds + max_it * degree), -1, np.int64)
    expanded = np.full((nq, max_it), -1, np.int64)
    bits = 1
    while (1 << bits) < 4 * scored.shape[1]:
        bits += 1
    for qi in prange(nq):
        acc = np.empty(32, F32)
        cd, cid, cex = np.empty(itopk, F32), np.empty(itopk, np.int64), np.zeros(itopk, np.uint8)
        table = np.full(1 << bits, -1, np.int64)
        count, evals = 0, 0
        for j in range(n_seeds):
            h = _mix64(np.uint64(salt) + np.uint64(qi) * np.uint64(0x9E3779B97F4A7C15) + np.uint64(j))
            node = np.int64(h % np.uint64(n_rows))
            if _visit(table, node, bits):
                count = _insert(cd, cid, cex, count, _wl2(queries, qi, vec, node, acc), node)
                scored[qi, evals] = node
                evals += 1
        it = 0
        while it < max_it:
            nxt = -1
            for i in range(count):
                if cex[i] == 0:
                    nxt = i
                    break
            if nxt < 0:
                break
            cex[nxt] = 1
            node = cid[nxt]
            expanded[qi, it] = node
            for e in range(degree):
                nb = np.int64(graph[node, e])
                if nb < n_rows and _visit(table, nb, bits):
                    count = _insert(cd, cid, cex, count, _wl2(queries, qi, vec, nb, acc), nb)
                    scored[qi, evals] = nb
                    evals += 1
            it += 1
        for i in range(k):
            out_d[qi, i], out_ids[qi, i] = cd[i], cid[i]
        stats[qi, 0], stats[qi, 1] = it, evals
    return out_d, out_ids, stats, scored, expanded


@case("03_cuvs_cagra", plan=size_03)
def cagra(out: Out, tier):
    """Gaussian clusters whose rows are scattered over the table (an affine permutation) and a fixed-degree
    graph of random same-cluster neighbors plus a few anywhere; queries drawn like the rows. The proxy search
    (config proxy) reads random rows, ~2.9K a query."""
    name = "03_cuvs_cagra"
    s = size_03(tier)
    rows, nq = s["rows"], s["queries"]
    budget_check(s["storage_bytes"], s["gpu_buffer_bytes"], name)
    csize, near = rows // CLUSTERS_03, DEGREE_03 - FAR_03
    rng = chunk_rng(name, tier, 0, 0)
    centers = sphere(rng, CLUSTERS_03)
    pa, pb = affine(rng, rows)
    pinv = pow(pa, -1, rows)  # row r is member (r - b) / a of the cluster-major order

    with out.der_memmap("cagra_graph", (rows, DEGREE_03), np.uint32) as gm:
        graph = np.asarray(gm)

        def then(i, a, b, v):
            z = (np.arange(a, b, dtype=np.int64) - pb) % rows * pinv % rows // csize
            _cluster_rows(v, a, b, z, centers, F32(SIGMA))
            g = chunk_rng(name, tier, 2, i)
            for c, d in chunks(b - a, 1 << 16):  # bounded temporaries
                member = z[c:d, None] * csize + g.integers(0, csize, (d - c, near), dtype=np.int64)
                graph[a + c:a + d, :near] = (pa * member + pb) % rows
                graph[a + c:a + d, near:] = g.integers(0, rows, (d - c, FAR_03), dtype=np.int64)
        write_normal(out, name, tier, 1, rows, then)
    q_rng = chunk_rng(name, tier, 3, 0)
    zq = q_rng.integers(0, CLUSTERS_03, nq)
    queries = q_rng.standard_normal((nq, DIM), dtype=F32)
    _cluster_rows(queries, 0, nq, zq, centers, F32(SIGMA))
    out.gen("queries.npy", queries)
    px = json.loads((BENCH / name / "config.json").read_text())["proxy"]
    dist, ids, stats, scored, expanded = _graph_search(
        random_reads(out.gen_path("vectors.npy")), random_reads(out.der_path("cagra_graph.npy")), queries, K,
        px["itopk"], px["seeds"], px["max_iterations"], np.uint64(px["salt"]))
    if stats[:, 1].min() < K:
        raise ValueError("03: a query scored fewer than k rows")
    out.der("expected_ids", ids)
    out.der("expected_distances", dist)
    vec_pages = int(np.unique(scored[scored >= 0] // ROWS_PAGE).size)
    graph_pages = int(np.unique(expanded[expanded >= 0] // 32).size)
    reads = int(stats.sum())
    out.lock({"generator": {"centers": f"{CLUSTERS_03} standard normal directions of norm 8",
                            "rows": f"center + {SIGMA} x standard normal,"
                            " cluster-major order scattered by an affine permutation of the rows",
                            "graph": f"{near} uniform members of the row's cluster and {FAR_03} uniform rows",
                            "queries": "drawn like the rows"},
              "proxy": px, "oracle": "bam_reference.graph_search (the kernel's best-first search)"})
    out.config({"rows": rows, "queries": nq})
    pages = -(-rows // ROWS_PAGE) + -(-rows // 32)
    return {**s, "iterations_mean": round(float(stats[:, 0].mean()), 1),
            "evaluations_mean": round(float(stats[:, 1].mean()), 1),
            "row_reads_a_pass": reads, "page_reads_over_storage_pages": round(reads / pages, 3),
            "distinct_page_fraction": round((vec_pages + graph_pages) / pages, 4)}


# ------------------------------------------------------------------ 08 brute-force kNN
NQ_08 = 32


def size_08(tier):
    # storage: rows of 64 float32; GPU: the distance matrix, 32 queries x rows float32
    rows, note = fit(tier, 256, gpu_per_unit=4 * NQ_08, multiple=1024)
    return {"rows": rows, "queries": NQ_08, "storage_bytes": rows * 256, "note": note}


@njit(nogil=True)
def _knn_part(v, a, b, queries, k):
    """knn_scan + knn_select over rows a..b: each query's k smallest (distance, row)."""
    td, tk = np.full((queries.shape[0], k), INF, F32), np.full((queries.shape[0], k), KEY_MAX, np.int64)
    acc = np.empty(32, F32)
    for r in range(a, b):
        for q in range(queries.shape[0]):
            _push(td, tk, q, _wl2(v, r, queries, q, acc), r)
    return td, tk


@case("08_cuvs_bruteforce_knn", plan=size_08)
def bruteforce_knn(out: Out, tier):
    name = "08_cuvs_bruteforce_knn"
    s = size_08(tier)
    queries = chunk_rng(name, tier, 1, 0).standard_normal((NQ_08, DIM), dtype=F32)
    parts = write_normal(out, name, tier, 0, s["rows"], lambda i, a, b, v: _knn_part(v, a, b, queries, K))
    dist, ids = merge(parts, K)
    out.gen("queries.npy", queries)
    out.der("expected_ids", ids)
    out.der("expected_distances", dist)
    out.lock({"generator": {"vectors": "standard normal float32 (the fixture's)", "queries": "standard normal"},
              "oracle": "warp_l2 of every row, the k smallest (distance, row)"})
    out.config({"rows": s["rows"], "queries": NQ_08})
    return s


# ------------------------------------------------------------------ 10 k-means assignment
def size_10(tier):
    rows, note = fit(tier, 256, gpu_per_unit=8, multiple=1024)  # GPU: labels and minimum distances
    return {"rows": rows, "clusters": 32, "storage_bytes": rows * 256, "note": note}


@case("10_cuml_kmeans_assign", plan=size_10)
def kmeans_assign(out: Out, tier):
    """The fixture's 32 cuML centroids (trained on standard normal rows) assigning more standard normal rows."""
    name = "10_cuml_kmeans_assign"
    s = size_10(tier)
    rows = s["rows"]
    cent = np.load(DERIVED / name / "centroids.npy").astype(F32)
    with out.der_memmap("expected_labels", (rows,), np.int32) as lm, \
            out.der_memmap("expected_min_distances", (rows,), F32) as dm:
        labels, mind = np.asarray(lm), np.asarray(dm)

        def then(i, a, b, v):
            counts = np.zeros(len(cent), np.int64)
            _assign_part(v, a, b, cent, labels[a:b], mind[a:b], counts)
            return counts
        sizes = np.sum(write_normal(out, name, tier, 0, rows, then), axis=0)
    out.der("centroids", cent)
    out.lock({"generator": {"vectors": "standard normal float32 (the fixture's)",
                            "centroids": "the fixture's cuML centroids (derived/10_cuml_kmeans_assign)"},
              "oracle": "warp_l2 to every centroid, strict < (the lowest index on a tie)"})
    out.config({"rows": rows})
    return {**s, "cluster_sizes_min_max": [int(sizes.min()), int(sizes.max())]}


# ------------------------------------------------------------------ 11 IVF-PQ
LISTS_11 = {"tiny": 256, "middle": 2048, "large": 4096, "xlarge": 8192,  # but tiny: ~sqrt(vectors) / 5.7
            "sim32m": 256, "sim128m": 512, "sim512m": 1024,
            "sim4m": 32, "sim16m": 64, "sim64m": 128}  # 1/8 tiers: 1/8 of the lists, of their vectors each the same
PROBES_11 = {"tiny": 8, "middle": 32, "large": 32, "xlarge": 32, "sim32m": 32, "sim128m": 32, "sim512m": 32,
             "sim4m": 32, "sim16m": 32, "sim64m": 32}
SCANS_11 = 1  # list scans a pass (63 % of the lists if the probes were random): the candidate slots (12 B) of more
              # scans would outgrow the storage (16 B a vector) on the GPU at xlarge
M_11, KSUB_11 = 8, 256


def layout_11(tier):
    lists, probes = LISTS_11[tier], PROBES_11[tier]
    nq = SCANS_11 * lists // probes
    # storage: an 8 B code word and an 8 B id a vector; GPU: candidate distance and position (12 B) for queries x
    # buffer_stride slots (~1.25 x the vectors); fixed: lookup tables (8 KiB a (query, probe)), coarse distances,
    # centroids, codebooks, offsets, queries
    rows, note = fit(tier, 16, gpu_per_unit=12 * SCANS_11 * 5 // 4,
                     fixed=nq * probes * 8192 + lists * (4 * nq + 256 + 8) + nq * 300 + 65536, multiple=1024)
    sizes = list_sizes(chunk_rng("11_faiss_ivfpq", tier, 1, 0), lists, rows)
    stride = int(np.sort(sizes)[::-1][:probes].sum())
    return {"vectors": rows, "lists": lists, "probes": probes, "queries": nq, "buffer_stride": stride,
            "storage_bytes": rows * 16, "gpu_buffer_bytes": nq * stride * 12 + nq * probes * 8192, "note": note}, sizes


@njit(parallel=True)
def _pq_luts(queries, centroids, pq, probes):
    """pq_tables: a (query, probe) pair's squared distances between residual sub-vectors and sub-centroids."""
    nq, n_probes = probes.shape
    m_count, ksub, dsub = pq.shape
    luts = np.empty((nq * n_probes, m_count, ksub), F32)
    for pair in prange(nq * n_probes):
        q, c = pair // n_probes, probes[pair // n_probes, pair % n_probes]
        for m in range(m_count):
            for j in range(ksub):
                acc = F0
                for d in range(dsub):
                    diff = (queries[q, m * dsub + d] - centroids[c, m * dsub + d]) - pq[m, j, d]
                    acc = acc + diff * diff
                luts[pair, m, j] = acc
    return luts


@njit(nogil=True)
def _pq_part(codes, l0, l1, offsets, p_off, p_pairs, luts, n_probes, nq, k):
    """pq_scan + pq_select over lists l0..l1: each probing query's k smallest (table sum in sub-quantizer order,
    position)."""
    td, tk = np.full((nq, k), INF, F32), np.full((nq, k), KEY_MAX, np.int64)
    for lst in range(l0, l1):
        for pp in range(p_off[lst], p_off[lst + 1]):
            pair = p_pairs[pp]
            q = pair // n_probes
            for pos in range(offsets[lst], offsets[lst + 1]):
                d = F0
                for m in range(codes.shape[1]):
                    d = d + luts[pair, m, codes[pos, m]]
                _push(td, tk, q, d, pos)
    return td, tk


@case("11_faiss_ivfpq", plan=lambda tier: layout_11(tier)[0])
def ivf_pq(out: Out, tier):
    """Random 8-bit codes (M = 8) in lists of +-25 % around the mean, ids an affine permutation of the position;
    coarse centroids of equal norm, standard normal codebooks and queries."""
    name = "11_faiss_ivfpq"
    s, sizes = layout_11(tier)
    lists, probes, nq, n = s["lists"], s["probes"], s["queries"], s["vectors"]
    budget_check(s["storage_bytes"], s["gpu_buffer_bytes"], name)
    rng = chunk_rng(name, tier, 0, 0)
    coarse = sphere(rng, lists)
    pq = rng.standard_normal((M_11, KSUB_11, DIM // M_11), dtype=F32)
    pa, pb = affine(rng, n)
    queries = chunk_rng(name, tier, 2, 0).standard_normal((nq, DIM), dtype=F32)
    probe = _coarse(queries, coarse, probes)
    luts = _pq_luts(queries, coarse, pq, probe)
    p_off, p_pairs = probers(probe, lists)
    offsets = np.concatenate([[0], np.cumsum(sizes)]).astype(np.int64)
    with out.der_memmap("list_codes", (n, M_11), np.uint8) as cm, out.der_memmap("list_ids", (n,), np.int64) as im:
        codes, ids = np.asarray(cm), np.asarray(im)

        def one(item):
            i, (l0, l1) = item
            a, b = int(offsets[l0]), int(offsets[l1])
            codes[a:b] = chunk_rng(name, tier, 3, i).integers(0, KSUB_11, (b - a, M_11), dtype=np.uint8)
            ids[a:b] = (pa * np.arange(a, b, dtype=np.int64) + pb) % n
            return _pq_part(codes, l0, l1, offsets, p_off, p_pairs, luts, probes, nq, K)
        parts = pmap(one, list(enumerate(list_chunks(sizes, 4 * VSTEP))))
    dist, pos = merge(parts, K)
    out_ids = np.load(out.der_path("list_ids.npy"), mmap_mode="r")[pos]
    out.gen("queries.npy", queries)
    for nm, arr in (("coarse_centroids", coarse), ("pq_centroids", pq), ("list_offsets", offsets),
                    ("expected_ids", out_ids), ("expected_distances", dist),
                    ("expected_probes", probe.astype(np.uint32))):
        out.der(nm, arr)
    probed = np.unique(probe)
    out.lock({"layout": {"list_codes": "[ntotal, M] uint8 (the builder's uint64 code words, byte m = sub-code m)",
                         "list_ids": "[ntotal] int64", "list_offsets": "[nlist + 1] int64"},
              "generator": {"codes": "uniform bytes", "ids": "affine permutation of the position",
                            "list_sizes": "uniform within +-25 % of the mean",
                            "coarse_centroids": "standard normal directions of norm 8 (sqrt(dim))",
                            "pq_centroids, queries": "standard normal"},
              "oracle": "ref_wave2.ivf_pq (warp_l2 probes, residual tables, sums in sub-quantizer order)"})
    out.config({"nlist": lists, "nprobe": probes, "queries": nq, "rows": n})
    scanned = int(sizes[probe].sum())
    return {**s, "lists_probed": int(probed.size), "list_fraction": round(probed.size / lists, 4),
            "scans_of_storage": round(scanned / n, 3), "distinct_fraction": round(int(sizes[probed].sum()) / n, 4)}


# ------------------------------------------------------------------ 25 IVF-Flat build
def size_25(tier):
    # storage: rows of 64 float32; GPU a row: labels 4, distances 4, sort keys and permutations 32, list indices 8,
    # list data 256, radix histogram 1 (host_ml.inc IvfBuild); fixed: up to 31 padding rows a list
    rows, note = fit(tier, 256, gpu_per_unit=305, fixed=64 * (31 * 264 + 24 + 256), multiple=1024)
    return {"rows": rows, "lists": 64, "storage_bytes": rows * 256, "note": note}


@njit(nogil=True)
def _fill_part(v, a, b, labels, cursor, indices, data):
    """ivf_fill for rows a..b: row r takes the next padded position of its list (ascending ids within a list),
    its id goes to the list indices and its components to the interleaved groups."""
    dim = v.shape[1]
    for r in range(a, b):
        pos = cursor[labels[r]]
        cursor[labels[r]] = pos + 1
        indices[pos] = r
        g = pos // GROUP * GROUP * dim + pos % GROUP * VECLEN
        for j in range(dim):
            data[g + j // VECLEN * GROUP * VECLEN + j % VECLEN] = v[r, j]


@njit(nogil=True)
def _list_pages(labels, a, b, n_lists):
    """(list, 4 KiB page) pairs among rows a..b (a page-aligned range): the pages ivf_fill reads list by list."""
    last, n = np.full(n_lists, -1, np.int64), 0
    for r in range(a, b):
        if last[labels[r]] != r // ROWS_PAGE:
            last[labels[r]] = r // ROWS_PAGE
            n += 1
    return n


@njit
def _pad_part(sizes, offsets, indices, data, dim):
    for lst in range(sizes.size):
        for pos in range(offsets[lst] + sizes[lst], offsets[lst + 1]):
            indices[pos] = -1
            g = pos // GROUP * GROUP * dim + pos % GROUP * VECLEN
            for j in range(dim):
                data[g + j // VECLEN * GROUP * VECLEN + j % VECLEN] = F0


@case("25_cuvs_ivf_build", plan=size_25)
def ivf_build(out: Out, tier):
    """The fixture's 64 cuVS centers (trained on standard normal rows) building lists of more standard normal
    rows: labels, sizes, padded offsets, ids and the interleaved data."""
    name = "25_cuvs_ivf_build"
    s = size_25(tier)
    rows = s["rows"]
    centers = np.load(DERIVED / name / "ivf_centers.npy").astype(F32)
    with out.der_memmap("expected_labels", (rows,), np.int32) as lm:
        labels = np.asarray(lm)

        def then(i, a, b, v):
            counts = np.zeros(len(centers), np.int64)
            _assign_part(v, a, b, centers, labels[a:b], np.empty(b - a, F32), counts)
            return counts
        counts = np.array(write_normal(out, name, tier, 0, rows, then))
    sizes = counts.sum(axis=0)
    offsets = np.concatenate([[0], np.cumsum(-(-sizes // GROUP) * GROUP)]).astype(np.int64)
    cursors = offsets[:-1] + np.concatenate([np.zeros((1, len(sizes)), np.int64), np.cumsum(counts, axis=0)[:-1]])
    labels = np.asarray(np.load(out.der_path("expected_labels.npy"), mmap_mode="r"))
    v = np.asarray(np.load(out.gen_path("vectors.npy"), mmap_mode="r"))
    with out.der_memmap("expected_list_indices", (int(offsets[-1]),), np.int64) as im, \
            out.der_memmap("expected_list_data", (int(offsets[-1]) * DIM,), F32) as dm:
        indices, data = np.asarray(im), np.asarray(dm)

        def fill(item):
            i, (a, b) = item
            _fill_part(v, a, b, labels, cursors[i].copy(), indices, data)
            return _list_pages(labels, a, b, len(sizes))
        touches = sum(pmap(fill, list(enumerate(chunks(rows, VSTEP)))))
        _pad_part(sizes, offsets, indices, data, DIM)
    out.der("expected_list_sizes", sizes)
    out.der("expected_list_offsets", offsets)
    out.der("ivf_centers", centers)
    out.lock({"veclen": VECLEN, "group_rows": GROUP, "n_lists": len(centers), "dim": DIM,
              "generator": {"vectors": "standard normal float32 (the fixture's)",
                            "ivf_centers": "the fixture's cuVS centers (derived/25_cuvs_ivf_build)"},
              "oracle": "ref_wave3.ivf_build: kmeans_assign, lists in ascending id, padded to 32 rows, interleaved"})
    out.config({"rows": rows})
    # ivf_fill gathers the rows list by list; each list's rows are spread over the table, so without cache hits
    # across lists it reads its pages this many times over
    return {**s, "list_sizes_min_max": [int(sizes.min()), int(sizes.max())], "padded_rows": int(offsets[-1]),
            "fill_page_reads_over_pages": round(touches / -(-rows // ROWS_PAGE), 2)}


# ------------------------------------------------------------------ 26 scalar / binary quantization
def size_26(tier):
    rows, note = fit(tier, 256, gpu_per_unit=64, multiple=1024)  # GPU: the scalar codes (binary: 8 B a row)
    return {"rows": rows, "storage_bytes": rows * 256, "note": note}


@njit(inline="always")
def _two_sum(a, b):
    s = a + b
    bv = s - a
    av = s - bv
    return s, (a - av) + (b - bv)


@njit(inline="always")
def _fma_f64(a, b, c):
    """k_ml fma_f64 operation for operation: Dekker's exact product, then the three-term sum with a round-to-odd
    step (the kernel's fused scale * x + offset)."""
    split = 134217729.0
    ca = split * a
    a1 = ca - (ca - a)
    a2 = a - a1
    cb = split * b
    b1 = cb - (cb - b)
    b2 = b - b1
    p = a * b
    e = (((a1 * b1 - p) + a1 * b2) + a2 * b1) + a2 * b2
    th, tl = _two_sum(c, p)
    v, w = _two_sum(tl, e)
    bits = np.float64(v).view(np.int64)
    if w != 0.0 and (bits & 1) == 0:
        bits += 1 if (w > 0.0) == (v > 0.0) else -1
    return th + np.int64(bits).view(np.float64)


@njit(inline="always")
def _lround(f):
    """round_half_away (lroundf) of a float32: the fraction is exact in float64."""
    x = np.float64(f)
    t = math.trunc(x)
    d = x - t
    return t + (1 if d >= 0.5 else (-1 if d <= -0.5 else 0))


@njit(nogil=True)
def _quantize_part(v, a, b, qmin, qmax, scale, offset, fused, thr, sc, bc, flagged):
    """scalar_quantize and binary_quantize of rows a..b (sc, bc indexed from a). Fused elements whose double
    value is within a few ulps of a float32 rounding boundary go to flagged (the element index; Fraction checks
    them after). Returns how many there were."""
    n, dim = 0, v.shape[1]
    for r in range(a, b):
        for j in range(dim):
            x = v[r, j]
            if not (qmin < x):
                q = -128
            elif not (x < qmax):
                q = 127
            else:
                xd = np.float64(x)
                approx = scale * xd + offset
                q = _lround(F32(_fma_f64(scale, xd, offset) if fused else approx))
                if fused:
                    m = 2.0 ** -48 * max(abs(scale * xd), abs(offset), abs(approx))
                    if F32(approx - m) != F32(approx + m):
                        if n < flagged.size:
                            flagged[n] = r * dim + j
                        n += 1
            sc[r - a, j] = q
        for byte in range(dim // 8):
            bits = 0
            for bit in range(8):
                if v[r, 8 * byte + bit] - thr[8 * byte + bit] > F0:
                    bits |= 1 << bit
            bc[r - a, byte] = bits
    return n


@njit(parallel=True)
def _sweep_26(qmin, qmax, scale, offset, cap):
    """Every float32 bit pattern x with qmin < x < qmax: counts the fused codes (fma_f64) that differ from the
    unfused ones although not flagged near a rounding boundary, and returns the flagged x with their codes."""
    blocks, width = 1 << 12, 1 << 20
    bad, n_flag = np.zeros(blocks, np.int64), np.zeros(blocks, np.int64)
    flag_x, flag_q = np.zeros((blocks, cap), F32), np.zeros((blocks, cap), np.int64)
    for blk in prange(blocks):
        for i in range(width):
            x = np.uint32(blk * width + i).view(F32)
            if qmin < x and x < qmax:
                xd = np.float64(x)
                approx = scale * xd + offset
                q = _lround(F32(_fma_f64(scale, xd, offset)))
                m = 2.0 ** -48 * max(abs(scale * xd), abs(offset), abs(approx))
                if F32(approx - m) != F32(approx + m):
                    if n_flag[blk] < cap:
                        flag_x[blk, n_flag[blk]], flag_q[blk, n_flag[blk]] = x, q
                    n_flag[blk] += 1
                elif q != _lround(F32(approx)):
                    bad[blk] += 1
    return bad.sum(), n_flag, flag_x, flag_q


def quantizer():
    """The fixture's trained quantizer: (qmin, qmax) float32, threshold, fused, scale, offset."""
    import ref_wave3 as r3
    qmin, qmax = (float(x) for x in np.load(DERIVED / "26_cuvs_quantize/scalar_minmax.npy").astype(F32))
    thr = np.load(DERIVED / "26_cuvs_quantize/binary_threshold.npy").astype(F32)
    fused = bool(json.loads((DERIVED / "26_cuvs_quantize/export.lock.json").read_text())["scalar_fma"])
    return qmin, qmax, thr, fused, *r3.quantize_params(qmin, qmax)


@case("26_cuvs_quantize", plan=size_26)
def quantize(out: Out, tier):
    """The fixture's quantizer (scalar min/max at the 0.99 quantile, zero binary threshold, fused) on more
    standard normal rows; both variants read the same vectors."""
    import ref_wave3 as r3
    name = "26_cuvs_quantize"
    s = size_26(tier)
    rows = s["rows"]
    qmin, qmax, thr, fused, scale, offset = quantizer()
    with out.der_memmap("expected_codes_scalar", (rows, DIM), np.int8) as sm, \
            out.der_memmap("expected_codes_binary", (rows, DIM // 8), np.uint8) as bm:
        sc, bc = np.asarray(sm), np.asarray(bm)

        def then(i, a, b, v):
            flagged = np.empty(1 << 16, np.int64)
            n = _quantize_part(v, a, b, F32(qmin), F32(qmax), scale, offset, fused, thr, sc[a:b], bc[a:b], flagged)
            if n > flagged.size:
                raise ValueError(f"26: {n} elements near a rounding boundary in chunk {i}")
            return v.reshape(-1)[flagged[:n]].copy(), flagged[:n].copy()
        found = write_normal(out, name, tier, 0, rows, then)
    # the flagged elements again with exact rationals (cuVS's fused value, as ref_wave3 computes it)
    x = np.concatenate([f[0] for f in found])
    at = np.concatenate([f[1] for f in found])
    exact = r3.scalar_quantize(x, qmin, qmax, scale, offset, True) if fused and x.size else x.astype(np.int8)
    bad = int((exact != np.load(out.der_path("expected_codes_scalar.npy"), mmap_mode="r").reshape(-1)[at]).sum())
    if bad:
        raise ValueError(f"26: fma_f64 differs from the exact fused value at {bad} of {x.size} elements")
    for nm, arr in (("scalar_minmax", np.array([qmin, qmax], F32)), ("binary_threshold", thr)):
        out.der(nm, arr)
    out.lock({"scalar_fma": fused, "quantile": 0.99, "threshold_kind": "zero",
              "generator": {"vectors": "standard normal float32 (the fixture's)",
                            "quantizer": "the fixture's (derived/26_cuvs_quantize: scalar_minmax, binary_threshold, "
                                         "scalar_fma)"},
              "oracle": "k_ml scalar_quantize with fma_f64's double sequence (elements near a float32 rounding "
                        "boundary checked against exact rationals) and binary_quantize",
              "near_boundary_elements_checked": int(x.size)})
    out.config({"rows": rows})
    return {**s, "near_boundary_checked": int(x.size)}


# ------------------------------------------------------------------ checks against the small tier's code (tiny tier)
def _ld(root, tier, case_name, kind, name):
    return np.asarray(np.load(root / tier / kind / case_name / name, mmap_mode="r"))


def _tie_data(seed, rows, n_q):
    """Integer-valued rows and queries: exact distance ties everywhere (tests the (distance, key) order)."""
    rng = np.random.default_rng(seed)
    return (rng.integers(-1, 2, (rows, DIM)).astype(F32), rng.integers(-1, 2, (n_q, DIM)).astype(F32))


@test("01_cuvs_refine")
def check_01(root, tier):
    import bam_reference as ref
    g = lambda n: _ld(root, tier, "01_cuvs_refine", "generated", n)  # noqa: E731
    d = lambda n: _ld(root, tier, "01_cuvs_refine", "derived", n + ".npy")  # noqa: E731
    v, q, c = g("vectors.npy"), g("queries.npy"), g("candidate_ids.npy")
    ids, dist = ref.refine(v, q, c, K)
    tv, tq = _tie_data(1, 512, 16)
    tc = distinct_rows(np.random.default_rng(2), 512, 16, 64)
    t_d, t_ids = refine_reference(tv, tq, tc, K)
    r_ids, r_d = ref.refine(tv, tq, tc, K)
    return {"ids": np.array_equal(d("expected_ids"), ids), "distances": np.array_equal(d("expected_distances"), dist),
            "distinct candidates": all(len(set(r)) == len(r) for r in c.tolist()),
            "ties": np.array_equal(t_ids, r_ids) and np.array_equal(t_d, r_d)}


@test("02_cuvs_ivf_flat")
def check_02(root, tier):
    import bam_reference as ref
    name = "02_cuvs_ivf_flat"
    d = lambda n: _ld(root, tier, name, "derived", n + ".npy")  # noqa: E731
    cfg = json.loads((root / tier / "config" / f"{name}.json").read_text())
    q = _ld(root, tier, name, "generated", "queries.npy")
    ids, dist, probes = ref.ivf_flat(q, d("ivf_centers"), d("ivf_list_offsets"), d("ivf_list_sizes"),
                                     d("ivf_list_data"), d("ivf_list_indices"), cfg["n_probes"], K, VECLEN)
    offsets, sizes, idx = d("ivf_list_offsets"), d("ivf_list_sizes"), d("ivf_list_indices")
    valid = np.concatenate([np.arange(offsets[i], offsets[i] + sizes[i]) for i in range(len(sizes))])
    tv, tq = _tie_data(3, 64, 8)
    tp = _coarse(tq, tv, 8)
    want = np.array([ref.select(ref.warp_l2(x, tv), np.arange(len(tv)), 8)[1] for x in tq])
    return {"ids": np.array_equal(d("expected_ids"), ids), "distances": np.array_equal(d("expected_distances"), dist),
            "probes": np.array_equal(d("expected_probes"), probes),
            "ids a permutation": np.array_equal(np.sort(idx[valid]), np.arange(valid.size)),
            "padding -1": bool((np.delete(idx, valid) == -1).all()), "coarse ties": np.array_equal(tp, want)}


@test("03_cuvs_cagra")
def check_03(root, tier):
    import bam_reference as ref
    name = "03_cuvs_cagra"
    px = json.loads((BENCH / name / "config.json").read_text())["proxy"]
    args = (K, px["itopk"], px["seeds"], px["max_iterations"], px["salt"])
    v, q = _ld(root, tier, name, "generated", "vectors.npy"), _ld(root, tier, name, "generated", "queries.npy")
    ids, dist, _ = ref.graph_search(v, _ld(root, tier, name, "derived", "cagra_graph.npy"), q, *args)
    tv, tq = _tie_data(4, 1024, 8)
    tg = np.random.default_rng(5).integers(0, 1024, (1024, DEGREE_03)).astype(np.uint32)
    t_ids, t_dist, _ = ref.graph_search(tv, tg, tq, *args)
    g_d, g_ids = _graph_search(tv, tg, tq, K, px["itopk"], px["seeds"], px["max_iterations"], np.uint64(px["salt"]))[:2]
    return {"ids": np.array_equal(_ld(root, tier, name, "derived", "expected_ids.npy"), ids),
            "distances": np.array_equal(_ld(root, tier, name, "derived", "expected_distances.npy"), dist),
            "ties": np.array_equal(g_ids, t_ids) and np.array_equal(g_d, t_dist)}


@test("08_cuvs_bruteforce_knn")
def check_08(root, tier):
    import bam_reference as ref
    name = "08_cuvs_bruteforce_knn"
    v, q = _ld(root, tier, name, "generated", "vectors.npy"), _ld(root, tier, name, "generated", "queries.npy")
    ids, dist = ref.knn(v, q, K)
    tv, tq = _tie_data(6, 3000, 8)
    t_d, t_ids = merge([_knn_part(tv, a, b, tq, K) for a, b in chunks(len(tv), 700)], K)
    r_ids, r_d = ref.knn(tv, tq, K)
    return {"ids": np.array_equal(_ld(root, tier, name, "derived", "expected_ids.npy"), ids),
            "distances": np.array_equal(_ld(root, tier, name, "derived", "expected_distances.npy"), dist),
            "ties": np.array_equal(t_ids, r_ids) and np.array_equal(t_d, r_d)}


@test("10_cuml_kmeans_assign")
def check_10(root, tier):
    import bam_reference as ref
    name = "10_cuml_kmeans_assign"
    labels, best = ref.kmeans_assign(_ld(root, tier, name, "generated", "vectors.npy"),
                                     _ld(root, tier, name, "derived", "centroids.npy"))
    tv, tc = _tie_data(7, 2000, 6)
    tc = np.concatenate([tc, tc[::-1]])  # duplicated centroids: every row has a tie
    t_lab, t_min = np.empty(len(tv), np.int32), np.empty(len(tv), F32)
    _assign_part(tv, 0, len(tv), tc, t_lab, t_min, np.zeros(len(tc), np.int64))
    r_lab, r_min = ref.kmeans_assign(tv, tc)
    return {"labels": np.array_equal(_ld(root, tier, name, "derived", "expected_labels.npy"), labels),
            "min_distances": np.array_equal(_ld(root, tier, name, "derived", "expected_min_distances.npy"), best),
            "ties": np.array_equal(t_lab, r_lab) and np.array_equal(t_min, r_min)}


@test("11_faiss_ivfpq")
def check_11(root, tier):
    import ref_wave2 as rw
    name = "11_faiss_ivfpq"
    d = lambda n: _ld(root, tier, name, "derived", n + ".npy")  # noqa: E731
    cfg = json.loads((root / tier / "config" / f"{name}.json").read_text())
    words = np.ascontiguousarray(d("list_codes")).view(np.uint64).reshape(-1)
    ids, dist, probes = rw.ivf_pq(_ld(root, tier, name, "generated", "queries.npy"), d("coarse_centroids"),
                                  d("pq_centroids"), d("list_offsets"), words, d("list_ids"), cfg["nprobe"], K)
    # ties: integer-valued centroids, codebooks and queries give integer table sums
    rng = np.random.default_rng(8)
    tc, tq = rng.integers(-1, 2, (16, DIM)).astype(F32), rng.integers(-1, 2, (4, DIM)).astype(F32)
    tpq = rng.integers(-1, 2, (M_11, KSUB_11, DIM // M_11)).astype(F32)
    t_off = np.concatenate([[0], np.cumsum(rng.integers(50, 150, 16))]).astype(np.int64)
    t_codes = rng.integers(0, KSUB_11, (int(t_off[-1]), M_11)).astype(np.uint8)
    t_ids = rng.permutation(int(t_off[-1])).astype(np.int64)
    tp = _coarse(tq, tc, 4)
    p_off, p_pairs = probers(tp, 16)
    t_d, t_pos = merge([_pq_part(t_codes, a, b, t_off, p_off, p_pairs, _pq_luts(tq, tc, tpq, tp), 4, 4, K)
                        for a, b in ((0, 5), (5, 16))], K)
    r_ids, r_d, r_p = rw.ivf_pq(tq, tc, tpq, t_off, t_codes.view(np.uint64).reshape(-1), t_ids, 4, K)
    return {"ids": np.array_equal(d("expected_ids"), ids), "distances": np.array_equal(d("expected_distances"), dist),
            "probes": np.array_equal(d("expected_probes"), probes),
            "ties": np.array_equal(t_ids[t_pos], r_ids) and np.array_equal(t_d, r_d) and np.array_equal(tp, r_p)}


@test("25_cuvs_ivf_build")
def check_25(root, tier):
    import ref_wave3 as r3
    name = "25_cuvs_ivf_build"
    d = lambda n: _ld(root, tier, name, "derived", n + ".npy")  # noqa: E731
    labels, sizes, padded, indices, data = r3.ivf_build(_ld(root, tier, name, "generated", "vectors.npy"),
                                                        d("ivf_centers"), VECLEN, GROUP)
    return {"labels": np.array_equal(d("expected_labels"), labels),
            "list_sizes": np.array_equal(d("expected_list_sizes"), sizes),
            "list_offsets": np.array_equal(d("expected_list_offsets"), padded),
            "list_indices": np.array_equal(d("expected_list_indices"), indices),
            "list_data": np.array_equal(d("expected_list_data"), data)}


@test("26_cuvs_quantize")
def check_26(root, tier):
    import ref_wave3 as r3
    name = "26_cuvs_quantize"
    d = lambda n: _ld(root, tier, name, "derived", n + ".npy")  # noqa: E731
    v = _ld(root, tier, name, "generated", "vectors.npy")
    qmin, qmax, thr, fused, scale, offset = quantizer()
    res = {"scalar": np.array_equal(d("expected_codes_scalar"),
                                    r3.scalar_quantize(v, qmin, qmax, scale, offset, fused).reshape(v.shape)),
           "binary": np.array_equal(d("expected_codes_binary"), r3.binary_quantize(v, thr)),
           "quantizer files": np.array_equal(d("scalar_minmax"), np.array([qmin, qmax], F32))}
    # every float32 in (qmin, qmax): the port's fused code equals the unfused one away from float32 rounding
    # boundaries (both within the margin), and the exact rational code at the flagged elements near them
    bad, n_flag, fx, fq = _sweep_26(F32(qmin), F32(qmax), scale, offset, 4096)
    if n_flag.max() > fx.shape[1]:
        raise ValueError("26 sweep: too many flagged elements in a block")
    keep = np.arange(fx.shape[1])[None, :] < n_flag[:, None]
    exact = r3.scalar_quantize(fx[keep], qmin, qmax, scale, offset, True)
    res["every float32: unflagged fused == unfused"] = bad == 0
    res[f"every float32: {int(n_flag.sum())} flagged == exact"] = bool(n_flag.sum()) and np.array_equal(exact, fq[keep])
    return res
