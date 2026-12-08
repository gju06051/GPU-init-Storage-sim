"""Graph cases at the scaled tiers (06, 15, 16, 17, 28): synthetic undirected graphs, outputs computed as the BaM
kernels (bam/k_graph.cuh; sample_hop in bam/bam_workloads.cuh) compute them.

15, 16, 17 and 28 read one CSR per tier (data/scaled/<tier>/shared/graph, hard-linked into each case); 06 has its
own, half as large, plus node features (shared/graph06). Both come from one generator: vertices in communities
(contiguous ID ranges, sizes ~ s^-2 on [1024, 32768]); expected degrees w from a truncated power law (P(w) ~ w^-2.5,
mean 32, cap 2048), ascending inside each community; a vertex starts about w/2 edges, 90 % to partners in its
community and 10 % anywhere, a partner drawn in proportion to its w (Chung-Lu), so that its degree is about w.
Both directions are stored, neighbor lists ascending, without self loops or duplicates: the entries are bucketed by
source range on disk, then each bucket is sorted and deduplicated.
"""
import io
import json
import math
import shutil
import time

import numpy as np
from numba import njit, prange, types
from numba.core import cgutils
from numba.extending import intrinsic

from . import Out, case, chunk_rng, chunks, finish_shared, fit, seed, sha256_file, shared_dir, test
from .common import BENCH

U64 = np.uint64
SENTINEL = np.uint64(0xFFFFFFFFFFFFFFFF)  # a self loop's entries, dropped when bucketed
DEGREE = 32           # mean directed entries per vertex: Graph500's edge factor 16 (ogbn-papers100M: ~29)
GAMMA = 2.5           # expected degrees ~ w^-GAMMA on [w_min, cap]
CAP = 2048            # bounds louvain_move's O(deg^2) scans and the triangle merges
INTRA = 0.9           # share of a vertex's edges inside its community
SIZES = (1024, 32768)  # community sizes ~ s^-2
DUP = 1.04            # expected degrees are raised by about what duplicate removal takes
BUCKET = 1 << 27      # directed entries per bucket file (1 GiB)
STEP = 1 << 24        # edges generated per step
FEATURE_DIM = 64      # 06 node features (float32), as the fixture
FANOUT = [10, 5]      # 06 at the scaled tiers (config override); one seed per 1024 vertices
PR_ITERATIONS = 5     # 16 pagerank at the scaled tiers (config bam_iterations)
LEVEL0_SWEEPS = 2     # 17 louvain_level0 at the scaled tiers (config max_sweeps): one up and one down sweep
LOUVAIN_THRESHOLD = 1e-7  # cases_wave2.LOUVAIN_THRESHOLD
SAMPLE = "06_cugraph_sample_gather"


# ------------------------------------------------------------------ sizes
def graph_spec(tier, storage_per_vertex, gpu_per_vertex):
    v, note = fit(tier, storage_per_vertex, gpu_per_unit=gpu_per_vertex, multiple=1024)
    smax = min(SIZES[1], v // 16)  # the tiny tier keeps a few dozen communities
    return {"vertices": v, "mean_degree": DEGREE, "gamma": GAMMA, "cap": int(min(CAP, math.sqrt(v * DEGREE) / 2)),
            "intra": INTRA, "community_sizes": [min(SIZES[0], smax // 8), smax], "note": note}


def shared_spec(tier):
    # storage: 8 B per entry; GPU: louvain_level0 holds the most (scratch 4 B per entry; per vertex offsets 8,
    # cluster and next 4 + 4, sigma, intra2 and degree 3 x 8)
    return graph_spec(tier, 8 * DEGREE, 4 * DEGREE + 40)


def sample_spec(tier):
    # storage: 8 B per entry and the vertex's features; GPU: offsets 8, bitmap 1/8 and, per seed (one per 1024
    # vertices), ~55 frontier slots (8 + 8 + 4 + 8), edges 24 and nodes with their features 264 B each
    return graph_spec(tier, 8 * DEGREE + 4 * FEATURE_DIM, 32)


def gpu_bytes(v, e, n_parts=0, n_pairs=0):
    """bam_workloads' GPU buffers per graph variant (host_graph.inc dalloc and upload_input), besides the image."""
    off = 8 * (v + 1)
    return {"bfs": off + 4 * v, "pagerank": off + 16 * v, "components": off + 8 * v,
            "modularity": off + 4 * v + 16 * n_parts, "louvain_level0": off + 32 * v + 4 * e,
            "triangles": off + 8 * v, "jaccard": off + 28 * n_pairs}


def graph_plan(tier, variants):
    sp = shared_spec(tier)
    v = sp["vertices"]
    gpu = gpu_bytes(v, v * DEGREE, n_parts=v // sp["community_sizes"][0], n_pairs=v // 2)
    return {"graph": {k: sp[k] for k in ("vertices", "mean_degree", "cap", "community_sizes")},
            "storage_bytes": 8 * v * DEGREE, "gpu_bytes": {k: gpu[k] for k in variants}, "note": sp["note"]}


def sample_plan(tier):
    sp = sample_spec(tier)
    v = sp["vertices"]
    seeds = v // 1024
    width = [seeds * FANOUT[0], seeds * FANOUT[0] * FANOUT[1]]  # frontier slots per hop (upper bounds)
    nodes = seeds + sum(width)
    # offsets, bitmap, two frontiers + counts + out_base (28 B a slot), edges (24 B), nodes and their features
    gpu = 8 * (v + 1) + v // 8 + 28 * max(width) + 24 * sum(width) + (8 + 4 * FEATURE_DIM) * nodes
    return {"graph": {k: sp[k] for k in ("vertices", "mean_degree", "cap", "community_sizes")},
            "seeds": seeds, "fanout": FANOUT, "storage_bytes": v * (8 * DEGREE + 4 * FEATURE_DIM),
            "gpu_bytes_at_most": gpu, "note": sp["note"]}


# ------------------------------------------------------------------ hashing, atomics
@njit(inline="always")
def mix64(x):
    """bam_reference.mix64 (splitmix64 finalizer) in uint64."""
    x = (x ^ (x >> U64(30))) * U64(0xBF58476D1CE4E5B9)
    x = (x ^ (x >> U64(27))) * U64(0x94D049BB133111EB)
    return x ^ (x >> U64(31))


@njit(inline="always")
def _unif(s, a, b):
    """A uniform double in [0, 1) of stream s at keys (a, b): any thread order gives the same draws."""
    h = mix64(s ^ mix64(U64(a) * U64(0x9E3779B97F4A7C15) + U64(b)))
    return np.float64(h >> U64(11)) * (1.0 / 9007199254740992.0)


@intrinsic
def _atomic_add(typingctx, arr, idx, val):
    """arr[idx] += val as one atomic read-modify-write (the triangle kernel's atomicAdd)."""
    def codegen(context, builder, sig, args):
        aryty = sig.args[0]
        ary = context.make_array(aryty)(context, builder, args[0])
        ptr = cgutils.get_item_pointer(context, builder, aryty, ary, [args[1]])
        builder.atomic_rmw("add", ptr, context.cast(builder, args[2], sig.args[2], aryty.dtype), "monotonic")
        return context.get_dummy_value()
    return types.void(arr, idx, val), codegen


# ------------------------------------------------------------------ the generator
def _w_min(mean, gamma, cap):
    """w_min of the truncated continuous power law on [w_min, cap] with this mean (bisection)."""
    def mean_of(lo):
        a = gamma - 1
        return a / (a - 1) * lo * (1 - (lo / cap) ** (a - 1)) / (1 - (lo / cap) ** a)
    lo, hi = 1e-3, float(mean)
    for _ in range(200):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if mean_of(mid) < mean else (lo, mid)
    return (lo + hi) / 2


def _community_starts(v, smin, smax, rng):
    """Community bounds: sizes ~ s^-2 on [smin, smax] (inverse CDF); the last absorbs a remainder below smin."""
    sizes = np.zeros(0, np.int64)
    while sizes.sum() < v:
        u = rng.random(1 << 16)
        sizes = np.concatenate([sizes, (smin / (1 - u * (1 - smin / smax))).astype(np.int64)])
    ends = np.cumsum(sizes)
    bounds = [0] + ends[:int(np.searchsorted(ends, v))].tolist() + [v]
    if len(bounds) > 2 and bounds[-1] - bounds[-2] < smin:
        del bounds[-2]
    return np.array(bounds, np.int64)


@njit(parallel=True)
def _weights(starts, w_min, gamma, cap, s):
    """Expected degrees (inverse CDF of the truncated power law), ascending inside each community."""
    w = np.empty(starts[-1], np.float64)
    a = gamma - 1.0
    z = 1.0 - (w_min / cap) ** a
    for c in prange(starts.size - 1):
        for i in range(starts[c], starts[c + 1]):
            w[i] = w_min * (1.0 - _unif(s, i, 0) * z) ** (-1.0 / a)
        w[starts[c]:starts[c + 1]].sort()
    return w


@njit(inline="always")
def _rround(x, s, v):
    f = np.floor(x)
    return np.int64(f) + (1 if _unif(s, v, 0) < x - f else 0)


@njit(inline="always")
def _started(w, s, v):
    """(intra-community, global) edges vertex v starts: w/2 split by INTRA, randomly rounded."""
    return _rround(INTRA * w / 2, s ^ U64(1), v), _rround((1 - INTRA) * w / 2, s ^ U64(2), v)


@njit(parallel=True)
def _edge_counts(w, s):
    n = np.empty(w.size, np.int64)
    for v in prange(w.size):
        a, b = _started(w[v], s, v)
        n[v] = a + b
    return n


@njit(inline="always")
def _bsearch(cum, lo, hi, x):
    """i in [lo, hi) with cum[i] <= x < cum[i + 1] (hi - 1 when x >= cum[hi])."""
    while hi - lo > 1:
        mid = (lo + hi) >> 1
        if cum[mid] <= x:
            lo = mid
        else:
            hi = mid
    return lo


@njit(parallel=True)
def _generate(w, cum, starts, base, c0, c1, s):
    """Directed entries (source << 32 | target, both directions) of the edges the vertices of communities c0..c1-1
    start; a self loop leaves two SENTINEL entries."""
    e0 = base[starts[c0]]
    keys = np.empty(2 * (base[starts[c1]] - e0), np.uint64)
    nv = w.size
    for c in prange(c0, c1):
        lo, hi = starts[c], starts[c + 1]
        for v in range(lo, hi):
            n_in, n_out = _started(w[v], s, v)
            p = 2 * (base[v] - e0)
            for j in range(n_in + n_out):
                r = _unif(s, v, j + 1)
                if j < n_in:
                    u = _bsearch(cum, lo, hi, cum[lo] + r * (cum[hi] - cum[lo]))
                else:
                    u = _bsearch(cum, 0, nv, r * cum[nv])
                if u == v:
                    keys[p] = SENTINEL
                    keys[p + 1] = SENTINEL
                else:
                    keys[p] = (U64(v) << U64(32)) | U64(u)
                    keys[p + 1] = (U64(u) << U64(32)) | U64(v)
                p += 2
    return keys


@njit
def _route(keys, width, n_buckets):
    """Entries grouped by bucket (source // width), sentinels dropped; returns (entries, bucket bounds)."""
    bounds = np.zeros(n_buckets + 1, np.int64)
    for k in keys:
        if k != SENTINEL:
            bounds[np.int64(k >> U64(32)) // width + 1] += 1
    bounds = np.cumsum(bounds)
    pos = bounds[:-1].copy()
    out = np.empty(bounds[-1], np.uint64)
    for k in keys:
        if k != SENTINEL:
            b = np.int64(k >> U64(32)) // width
            out[pos[b]] = k
            pos[b] += 1
    return out, bounds


@njit(parallel=True)
def _finalize(keys, lo, n):
    """One bucket (sources lo..lo+n-1): neighbor lists sorted, duplicates dropped; returns (targets, degrees)."""
    start = np.zeros(n + 1, np.int64)
    for k in keys:
        start[np.int64(k >> U64(32)) - lo + 1] += 1
    start = np.cumsum(start)
    pos = start[:-1].copy()
    rows = np.empty(keys.size, np.int64)
    for k in keys:
        r = np.int64(k >> U64(32)) - lo
        rows[pos[r]] = np.int64(k & U64(0xFFFFFFFF))
        pos[r] += 1
    deg = np.empty(n, np.int64)
    for r in prange(n):
        seg = rows[start[r]:start[r + 1]]
        seg.sort()
        m = 0
        for i in range(seg.size):
            if m == 0 or seg[i] != seg[m - 1]:
                seg[m] = seg[i]
                m += 1
        deg[r] = m
    off = np.zeros(n + 1, np.int64)
    off[1:] = np.cumsum(deg)
    out = np.empty(off[n], np.int64)
    for r in prange(n):
        out[off[r]:off[r + 1]] = rows[start[r]:start[r] + deg[r]]
    return out, deg


def _model(spec, name, tier):
    """Community bounds, expected degrees, their prefix sums, the started edges' prefix sums and the hash stream."""
    v, cap = spec["vertices"], spec["cap"]
    starts = _community_starts(v, *spec["community_sizes"], chunk_rng(name, tier, 0, 0))
    s = U64(seed(name, tier, 1))
    w = _weights(starts, _w_min(DEGREE * DUP, GAMMA, cap), GAMMA, float(cap), s ^ U64(3))
    cum = np.zeros(v + 1)
    np.cumsum(w, out=cum[1:])
    base = np.zeros(v + 1, np.int64)
    np.cumsum(_edge_counts(w, s), out=base[1:])
    return starts, w, cum, base, s


def _npy_header(n):
    buf = io.BytesIO()
    np.lib.format.write_array_header_1_0(buf, {"descr": "<i8", "fortran_order": False, "shape": (n,)})
    return buf.getvalue()


def build_graph(d, spec, name, tier):
    """d/csr_offsets.npy, d/csr_indices.npy (int64) and d/communities.npy (community bounds) through bucket files in
    d/tmp; d/graph.json holds the build statistics. Returns the files' sizes and hashes (finish_shared)."""
    t0 = time.monotonic()
    shutil.rmtree(d, ignore_errors=True)
    (d / "tmp").mkdir(parents=True)
    starts, w, cum, base, s = _model(spec, name, tier)
    v = len(w)
    n_buckets = max(4, -(-2 * int(base[-1]) // BUCKET))
    width = -(-v // n_buckets)
    edge_bounds = base[starts]
    files = [open(d / "tmp" / f"{i:04d}.bin", "wb") for i in range(n_buckets)]
    try:
        c0 = 0
        while c0 < len(starts) - 1:  # whole communities of about STEP started edges
            c1 = int(np.searchsorted(edge_bounds, edge_bounds[c0] + STEP, side="right")) - 1
            c1 = max(c0 + 1, min(len(starts) - 1, c1))
            routed, bounds = _route(_generate(w, cum, starts, base, c0, c1, s), width, n_buckets)
            for i in range(n_buckets):
                routed[bounds[i]:bounds[i + 1]].tofile(files[i])
            c0 = c1
    finally:
        for f in files:
            f.close()
    raw = sum((d / "tmp" / f"{i:04d}.bin").stat().st_size // 8 for i in range(n_buckets))
    del w, cum, base
    t1 = time.monotonic()
    deg = np.zeros(v, np.int64)
    header = _npy_header(0)
    with open(d / "csr_indices.npy", "wb") as f:
        f.write(header)  # rewritten with the length at the end (same size)
        for i in range(n_buckets):
            path = d / "tmp" / f"{i:04d}.bin"
            lo, hi = i * width, min(v, (i + 1) * width)
            out, deg[lo:hi] = _finalize(np.fromfile(path, np.uint64), lo, hi - lo)
            path.unlink()
            out.tofile(f)
        final = _npy_header(int(deg.sum()))
        assert len(final) == len(header)
        f.seek(0)
        f.write(final)
    (d / "tmp").rmdir()
    offsets = np.zeros(v + 1, np.int64)
    np.cumsum(deg, out=offsets[1:])
    np.save(d / "csr_offsets.npy", offsets)
    np.save(d / "communities.npy", starts)
    t2 = time.monotonic()
    stats = {**{k: spec[k] for k in ("vertices", "mean_degree", "gamma", "cap", "intra", "community_sizes")},
             "communities": len(starts) - 1, "entries": int(offsets[-1]), "storage_bytes": 8 * int(offsets[-1]),
             "entries_generated": int(raw), "duplicates_dropped": int(raw - offsets[-1]),
             "max_degree": int(deg.max()), "min_degree": int(deg.min()), "buckets": n_buckets,
             "generate_s": round(t1 - t0, 1), "sort_s": round(t2 - t1, 1)}
    (d / "graph.json").write_text(json.dumps(stats, indent=2) + "\n")
    return {n: {"bytes": (d / n).stat().st_size, "sha256": sha256_file(d / n)}
            for n in ("csr_offsets.npy", "csr_indices.npy", "communities.npy")}


def graph(out: Out, tier, name, spec):
    """The tier's graph `name` (built by the first case that needs it), hard-linked into the case's derived dir as
    csr_offsets.npy and csr_indices.npy. Returns (offsets, indices memory-mapped, community bounds, statistics)."""
    with shared_dir(out.base, tier, name) as (d, files):
        if files is None:
            files = build_graph(d, spec, name, tier)
            finish_shared(d, files)
    for f in ("csr_offsets.npy", "csr_indices.npy"):
        out.link(d / f, f"derived/{out.case}/{f}", files[f]["sha256"])
    return (np.load(d / "csr_offsets.npy"), np.load(d / "csr_indices.npy", mmap_mode="r"),
            np.load(d / "communities.npy"), json.loads((d / "graph.json").read_text()))


def shared_graph(out, tier):
    return graph(out, tier, "graph", shared_spec(tier))


def config(name):
    return json.loads((BENCH / name / "config.json").read_text())


# ------------------------------------------------------------------ 15 BFS, 16 components
@njit(parallel=True)
def _bfs(offsets, indices, source):
    """Hop distances from source (-1: unreachable), level by level as bfs_level."""
    dist = np.full(offsets.size - 1, -1, np.int32)
    dist[source] = 0
    frontier = np.array([source], np.int64)
    level = 0
    while frontier.size:
        for i in prange(frontier.size):
            v = frontier[i]
            for e in range(offsets[v], offsets[v + 1]):
                u = indices[e]
                if dist[u] < 0:
                    dist[u] = level + 1  # threads that find u at once store the same level
        level += 1
        frontier = np.flatnonzero(dist == level)
    return dist


@njit
def _label_rest(offsets, indices, label):
    """Unlabeled vertices in ascending order: each starts a BFS that labels its component with its ID (the
    component's smallest, as every smaller vertex is labeled)."""
    queue = np.empty(np.count_nonzero(label < 0), np.int64)
    for s in range(label.size):
        if label[s] >= 0:
            continue
        label[s] = s
        queue[0] = s
        h, t = 0, 1
        while h < t:
            v = queue[h]
            h += 1
            for e in range(offsets[v], offsets[v + 1]):
                u = indices[e]
                if label[u] < 0:
                    label[u] = s
                    queue[t] = u
                    t += 1


def components(offsets, indices, dist0=None):
    """cc_propagate's fixed point: the smallest vertex ID of each component (vertex 0's by a parallel BFS)."""
    dist0 = _bfs(offsets, indices, 0) if dist0 is None else dist0
    label = np.where(dist0 >= 0, 0, -1).astype(np.int64)
    _label_rest(offsets, indices, label)
    return label


def bfs_source(offsets, indices):
    """Vertex 0 when it is in the largest component, else that component's smallest vertex; and its distances."""
    dist = _bfs(offsets, indices, 0)
    if np.count_nonzero(dist >= 0) * 2 > len(dist):
        return 0, dist
    src = int(np.bincount(components(offsets, indices, dist)).argmax())
    return src, _bfs(offsets, indices, src)


@case("15_cugraph_bfs", plan=lambda tier: graph_plan(tier, ["bfs"]))
def bfs(out: Out, tier):
    offsets, indices, _, stats = shared_graph(out, tier)
    src, dist = bfs_source(offsets, indices)
    if src != config("15_cugraph_bfs")["source"]:
        out.config({"source": src})
    out.der("expected_distances", dist)
    out.lock({"oracle": "level-synchronous BFS distances (int32, -1 unreachable)", "source": src,
              "graph": "shared/graph (scripts/scaled/graphs.py)"})
    return {"graph": stats, "source": src, "levels": int(dist.max()), "reached": int(np.count_nonzero(dist >= 0)),
            "storage_bytes": stats["storage_bytes"], "note": None}


# ------------------------------------------------------------------ 16 PageRank, components
@njit(parallel=True)
def _pagerank(offsets, indices, alpha, iterations):
    """pagerank_contrib + pagerank_pull: per vertex 32 lane-strided float64 sums, then the xor butterfly (lanes l
    and l ^ m hold equal values, so lanes below m carry it), every operation rounded on its own."""
    n = offsets.size - 1
    rank = np.full(n, 1.0 / n)
    contrib = np.empty(n)
    teleport = (1.0 - alpha) / n
    for _ in range(iterations):
        for v in prange(n):
            contrib[v] = rank[v] / np.float64(offsets[v + 1] - offsets[v])
        for b in prange((n + 4095) // 4096):
            acc = np.empty(32)
            for v in range(b * 4096, min(n, b * 4096 + 4096)):
                first, last = offsets[v], offsets[v + 1]
                for lane in range(32):
                    x = 0.0
                    for e in range(first + lane, last, 32):
                        x = x + contrib[indices[e]]
                    acc[lane] = x
                m = 16
                while m:
                    for lane in range(m):
                        acc[lane] = acc[lane] + acc[lane + m]
                    m >>= 1
                rank[v] = teleport + alpha * acc[0]
    return rank


@case("16_cugraph_pagerank_cc", plan=lambda tier: graph_plan(tier, ["pagerank", "components"]))
def pagerank_cc(out: Out, tier):
    offsets, indices, _, stats = shared_graph(out, tier)
    alpha = float(config("16_cugraph_pagerank_cc")["alpha"])
    out.config({"bam_iterations": PR_ITERATIONS})
    out.der("expected_rank", _pagerank(offsets, indices, alpha, PR_ITERATIONS))
    dist0 = _bfs(offsets, indices, 0)
    labels = components(offsets, indices, dist0)
    out.der("expected_labels", labels)
    out.lock({"oracle": {"rank": f"{PR_ITERATIONS} float64 pull iterations in the warp's summation order",
                         "labels": "smallest vertex ID per component"},
              "alpha": alpha, "graph": "shared/graph (scripts/scaled/graphs.py)"})
    # cc_propagate (in place) needs at most vertex 0's eccentricity + 1 sweeps on the component of vertex 0
    return {"graph": stats, "iterations": PR_ITERATIONS,
            "components": int(np.count_nonzero(labels == np.arange(len(labels)))),
            "cc_sweeps_at_most": int(dist0.max()) + 1, "storage_bytes": stats["storage_bytes"], "note": None}


# ------------------------------------------------------------------ 17 modularity, Louvain level 0
@njit(parallel=True)
def _same_counts(offsets, indices, part):
    same = np.empty(offsets.size - 1, np.int32)
    for v in prange(offsets.size - 1):
        p, c = part[v], 0
        for e in range(offsets[v], offsets[v + 1]):
            if part[indices[e]] == p:
                c += 1
        same[v] = c
    return same


@njit
def _community_sums(offsets, part, same, n_parts, two_m):
    """modularity_count's intra2 and degree per community; modularity_finish's Q summed in community order."""
    intra2 = np.zeros(n_parts, np.int64)
    degree = np.zeros(n_parts, np.int64)
    for v in range(part.size):
        intra2[part[v]] += same[v]
        degree[part[v]] += offsets[v + 1] - offsets[v]
    q = 0.0
    for c in range(n_parts):
        share = np.float64(degree[c]) / two_m
        q = q + (np.float64(intra2[c]) / two_m - share * share)
    return intra2, degree, q


def modularity(offsets, indices, part, n_parts):
    return _community_sums(offsets, part, _same_counts(offsets, indices, part), n_parts, float(len(indices)))


def partitions(starts):
    """louvain: the generator's communities; leiden: consecutive pairs of them merged (half the parts, a slightly
    lower Q)."""
    planted = np.repeat(np.arange(len(starts) - 1, dtype=np.int32), np.diff(starts))
    return {"louvain": planted, "leiden": planted // 2}


@njit
def _sigma(offsets, cluster):
    sigma = np.zeros(cluster.size, np.int64)
    for v in range(cluster.size):
        sigma[cluster[v]] += offsets[v + 1] - offsets[v]
    return sigma


@njit(parallel=True)
def _louvain_sweep(offsets, indices, cluster, sigma, total_weight, min_gain, up, nxt, max_degree):
    """louvain_move: exact integer gains W (k_vC - k_vA) - k_v (Sigma_C - Sigma_A + k_v) of the neighbors' clusters,
    the best (ties to the smaller ID), moved when the gain exceeds min_gain in the sweep's direction."""
    n = offsets.size - 1
    moves = np.zeros((n + 4095) // 4096, np.int64)
    for b in prange((n + 4095) // 4096):
        buf = np.empty(max_degree, np.int32)
        for v in range(b * 4096, min(n, b * 4096 + 4096)):
            first, k = offsets[v], offsets[v + 1] - offsets[v]
            a = cluster[v]
            nxt[v] = a
            if k == 0:
                continue
            seg = buf[:k]
            k_a = 0
            for i in range(k):
                seg[i] = cluster[indices[first + i]]
                if seg[i] == a:
                    k_a += 1
            seg.sort()
            best_gain, best = -9223372036854775807 - 1, a
            i = 0
            while i < k:
                c = seg[i]
                j = i + 1
                while j < k and seg[j] == c:
                    j += 1
                gain = total_weight * (j - i - k_a) - k * (sigma[c] - sigma[a] + k)
                if gain > best_gain:
                    best_gain, best = gain, c
                i = j
            if np.float64(best_gain) > min_gain and (best > a) == up:
                nxt[v] = best
                moves[b] += 1
    return moves.sum()


def louvain_level0(offsets, indices, threshold, min_gain, max_sweeps):
    """host_graph LouvainLevel0: sweeps from singletons with alternating direction while Q improves by more than
    threshold, at most max_sweeps; returns (clusters, Q trace, moves per sweep)."""
    n = len(offsets) - 1
    cluster = np.arange(n, dtype=np.int32)
    trace, moves = [modularity(offsets, indices, cluster, n)[2]], []
    cur, up, max_degree = trace[0] - 1, True, int(np.diff(offsets).max())
    while trace[-1] > cur + threshold and len(moves) < max_sweeps:
        cur = trace[-1]
        nxt = np.empty_like(cluster)
        moves.append(int(_louvain_sweep(offsets, indices, cluster, _sigma(offsets, cluster), len(indices), min_gain,
                                        up, nxt, max_degree)))
        cluster, up = nxt, not up
        trace.append(modularity(offsets, indices, cluster, n)[2])
    return cluster, np.array(trace), moves


def louvain_min_gain(n_vertices, n_entries):
    """cases_wave2.build_cugraph_modularity's min_gain: the same float expression."""
    return max(LOUVAIN_THRESHOLD / n_vertices, 1e-15) * n_entries ** 2 / 2


@case("17_cugraph_louvain_modularity", plan=lambda tier: graph_plan(tier, ["modularity", "louvain_level0"]))
def louvain(out: Out, tier):
    offsets, indices, starts, stats = shared_graph(out, tier)
    n = len(offsets) - 1
    res = {}
    for variant, part in partitions(starts).items():
        out.der(f"{variant}_parts", part)
        n_parts = int(part.max()) + 1  # the builder's n_parts
        intra2, degree, q = modularity(offsets, indices, part, n_parts)
        out.der(f"expected_intra2_{variant}", intra2)
        out.der(f"expected_degree_{variant}", degree)
        out.der(f"expected_modularity_{variant}", np.array([q]))
        res[variant] = {"parts": n_parts, "modularity": q}
    out.config({"max_sweeps": LEVEL0_SWEEPS})
    clusters, trace, moves = louvain_level0(offsets, indices, LOUVAIN_THRESHOLD, louvain_min_gain(n, len(indices)),
                                            LEVEL0_SWEEPS)
    out.der("expected_clusters", clusters)
    out.der("expected_modularity_trace", trace)
    res["louvain_level0"] = {"sweeps": len(moves), "moves": moves, "modularity_trace": trace.tolist(),
                             "clusters": int(np.unique(clusters).size)}
    out.lock({"oracle": {"modularity": "intra2 and degree per part (int64); Q in float64 in part order",
                         "louvain_level0": f"at most {LEVEL0_SWEEPS} sweeps of louvain_move from singletons (exact "
                                           "integer gains, ties to the smaller ID, up then down), Q after each"},
              "partitions": {"louvain": "the generator's communities",
                             "leiden": "consecutive pairs of the communities merged (2c and 2c + 1)"},
              "graph": "shared/graph (scripts/scaled/graphs.py)"})
    return {"graph": stats, **res, "storage_bytes": stats["storage_bytes"], "note": None}


# ------------------------------------------------------------------ 28 triangles, Jaccard
@njit(parallel=True)
def _triangles(offsets, indices):
    """triangle_count: per vertex v and neighbor u > v, the w > u in N(v) and N(u) (merge after u's binary
    search), each triangle credited to its three vertices. Also counts the kernel's reads of indices."""
    n = offsets.size - 1
    tri = np.zeros(n, np.int64)
    reads = np.zeros((n + 1023) // 1024, np.int64)
    for blk in prange((n + 1023) // 1024):
        r = 0
        for v in range(blk * 1024, min(n, blk * 1024 + 1024)):
            v_end, mine = offsets[v + 1], 0
            for e in range(offsets[v], v_end):
                u = indices[e]
                r += 1
                if u <= v:
                    continue
                b, hi = offsets[u], offsets[u + 1]
                b_end = hi
                while b < hi:
                    mid = b + ((hi - b) >> 1)
                    r += 1
                    if indices[mid] <= u:
                        b = mid + 1
                    else:
                        hi = mid
                a, found = e + 1, 0
                if a < v_end and b < b_end:
                    x, y = indices[a], indices[b]
                    r += 2
                    while True:
                        if x < y:
                            a += 1
                            if a == v_end:
                                break
                            x = indices[a]
                            r += 1
                        elif y < x:
                            b += 1
                            if b == b_end:
                                break
                            y = indices[b]
                            r += 1
                        else:
                            _atomic_add(tri, x, 1)
                            found += 1
                            a += 1
                            b += 1
                            if a == v_end or b == b_end:
                                break
                            x, y = indices[a], indices[b]
                            r += 2
                if found:
                    _atomic_add(tri, u, found)
                    mine += found
            if mine:
                _atomic_add(tri, v, mine)
        reads[blk] = r
    return tri, reads.sum()


@njit(parallel=True)
def _pair_keys(offsets, indices, n_pairs, s):
    """Draw i: a uniform vertex u and a uniform neighbor w; the pair (u, w), or for half the draws (u, a uniform
    neighbor of w) unless that is u. As min * V + max (-1 for an isolated u)."""
    n = offsets.size - 1
    keys = np.empty(n_pairs, np.int64)
    for i in prange(n_pairs):
        u = np.int64(_unif(s, i, 0) * n)
        if offsets[u + 1] == offsets[u]:
            keys[i] = -1
            continue
        w = indices[offsets[u] + np.int64(_unif(s, i, 1) * (offsets[u + 1] - offsets[u]))]
        v = w
        if _unif(s, i, 2) < 0.5:
            x = indices[offsets[w] + np.int64(_unif(s, i, 3) * (offsets[w + 1] - offsets[w]))]
            if x != u:
                v = x
        keys[i] = min(u, v) * n + max(u, v)
    return keys


@njit(parallel=True)
def _is_edge(offsets, indices, pairs):
    out = np.empty(pairs.shape[0], np.bool_)
    for i in prange(pairs.shape[0]):
        u, v = pairs[i, 0], pairs[i, 1]
        lo, hi = offsets[u], offsets[u + 1]
        while lo < hi:
            mid = (lo + hi) >> 1
            if indices[mid] < v:
                lo = mid + 1
            else:
                hi = mid
        out[i] = lo < offsets[u + 1] and indices[lo] == v
    return out


@njit(parallel=True)
def _intersections(offsets, indices, pairs):
    """jaccard_pairs' merge: |N(u) & N(v)| per pair, and the kernel's reads of indices."""
    p = pairs.shape[0]
    inter = np.empty(p, np.int64)
    reads = np.zeros((p + 4095) // 4096, np.int64)
    for blk in prange((p + 4095) // 4096):
        r = 0
        for i in range(blk * 4096, min(p, blk * 4096 + 4096)):
            a, a_end = offsets[pairs[i, 0]], offsets[pairs[i, 0] + 1]
            b, b_end = offsets[pairs[i, 1]], offsets[pairs[i, 1] + 1]
            c = 0
            if a < a_end and b < b_end:
                x, y = indices[a], indices[b]
                r += 2
                while True:
                    if x < y:
                        a += 1
                        if a == a_end:
                            break
                        x = indices[a]
                        r += 1
                    elif y < x:
                        b += 1
                        if b == b_end:
                            break
                        y = indices[b]
                        r += 1
                    else:
                        c += 1
                        a += 1
                        b += 1
                        if a == a_end or b == b_end:
                            break
                        x, y = indices[a], indices[b]
                        r += 2
            inter[i] = c
        reads[blk] = r
    return inter, reads.sum()


def jaccard(offsets, indices, pairs):
    """c / (deg u + deg v - c) in float32 from the 32-bit integers (exact at these degrees), as jaccard_pairs."""
    inter, reads = _intersections(offsets, indices, pairs)
    deg = np.diff(offsets)
    union = deg[pairs[:, 0]] + deg[pairs[:, 1]] - inter
    return inter, inter.astype(np.float32) / union.astype(np.float32), reads


@case("28_cugraph_triangle_jaccard", plan=lambda tier: graph_plan(tier, ["triangles", "jaccard"]))
def triangle_jaccard(out: Out, tier):
    name = "28_cugraph_triangle_jaccard"
    offsets, indices, _, stats = shared_graph(out, tier)
    n, e = len(offsets) - 1, len(indices)
    tri, tri_reads = _triangles(offsets, indices)
    out.der("expected_triangles", tri)
    total = int(tri.sum()) // 3
    del tri
    keys = _pair_keys(offsets, indices, n // 2, U64(seed(name, tier, 0)))
    keys = np.unique(keys[keys >= 0])
    pairs = np.column_stack([keys // n, keys % n])
    del keys
    out.der("pairs", pairs)
    inter, coef, jac_reads = jaccard(offsets, indices, pairs)
    out.der("expected_intersections", inter)
    out.der("expected_jaccard", coef)
    out.lock({"oracle": {"triangles": "per vertex, the triangles v < u < w as triangle_count finds them",
                         "jaccard": "|N(u) & N(v)| by merge; float32(c) / float32(deg u + deg v - c)"},
              "pairs": f"{len(pairs)} distinct pairs u < v sorted by (u, v), from V/2 draws: a uniform vertex and a "
                       "uniform neighbor (adjacent) or, for half the draws, a uniform neighbor of that neighbor",
              "graph": "shared/graph (scripts/scaled/graphs.py)"})
    return {"graph": stats, "triangles": total, "pairs": len(pairs),
            "adjacent_pairs": int(np.count_nonzero(_is_edge(offsets, indices, pairs))),
            "triangle_reads": int(tri_reads), "triangle_reads_per_entry": round(tri_reads / e, 2),
            "jaccard_reads": int(jac_reads), "storage_bytes": stats["storage_bytes"], "note": None}


# ------------------------------------------------------------------ 06 sampling -> feature gather
@njit(parallel=True)
def _sample_hop(offsets, indices, frontier, fanout, hop, salt, base, edges, nxt, positions):
    """sample_hop: per frontier slot s, Floyd's distinct positions from key mix64(salt + hop K1 + s K2 + v), or all
    neighbors when the degree is at most the fanout; edges (hop, v, minor) from base[s]."""
    for blk in prange((frontier.size + 1023) // 1024):
        pos = np.empty(fanout, np.int64)
        for s in range(blk * 1024, min(frontier.size, blk * 1024 + 1024)):
            v = frontier[s]
            start = offsets[v]
            degree = offsets[v + 1] - start
            cnt = 0
            if degree <= fanout:
                for c in range(degree):
                    pos[c] = c
                cnt = degree
            else:
                key = mix64(U64(salt) + U64(hop) * U64(0xD1B54A32D192ED03) + U64(s) * U64(0x9E3779B97F4A7C15)
                            + U64(v))
                for j in range(degree - fanout, degree):
                    t = np.int64(mix64(key + U64(j)) % U64(j + 1))
                    taken = False
                    for c in range(cnt):
                        if pos[c] == t:
                            taken = True
                    pos[cnt] = j if taken else t
                    cnt += 1
            for c in range(cnt):
                i = base[s] + c
                positions[i] = start + pos[c]
                edges[i, 0] = hop
                edges[i, 1] = v
                edges[i, 2] = indices[start + pos[c]]
                nxt[i] = edges[i, 2]


def neighbor_sample(offsets, indices, seeds, fanouts, salt):
    """bam_reference.neighbor_sample: edges in frontier order per hop, nodes = sorted distinct seeds and minors;
    also the positions of indices read."""
    frontier, edges, positions = seeds, [], []
    for hop, fanout in enumerate(fanouts):
        counts = np.minimum(offsets[frontier + 1] - offsets[frontier], fanout)
        base = np.concatenate([[0], np.cumsum(counts)[:-1]]).astype(np.int64)
        e = np.empty((int(counts.sum()), 3), np.int64)
        nxt, pos = np.empty(len(e), np.int64), np.empty(len(e), np.int64)
        _sample_hop(offsets, indices, frontier, fanout, hop, salt, base, e, nxt, pos)
        edges.append(e)
        positions.append(pos)
        frontier = nxt
    edges = np.concatenate(edges)
    return edges, np.unique(np.concatenate([seeds, edges[:, 2]])), np.concatenate(positions)


@case(SAMPLE, plan=sample_plan)
def sample_gather(out: Out, tier):
    spec = sample_spec(tier)
    offsets, indices, _, stats = graph(out, tier, "graph06", spec)
    n = len(offsets) - 1
    rows = 1 << 20
    with out.gen_memmap("node_features.npy", (n, FEATURE_DIM), np.float32) as feats:
        for i, (a, b) in enumerate(chunks(n, rows)):
            feats[a:b] = chunk_rng(SAMPLE, tier, 2, i).standard_normal((b - a, FEATURE_DIM), dtype=np.float32)
    seeds = chunk_rng(SAMPLE, tier, 1, 0).choice(n, size=max(1, n // 1024), replace=False).astype(np.int64)
    out.der("seed_nodes", seeds)
    out.config({"fanout": FANOUT})
    edges, nodes, positions = neighbor_sample(offsets, indices, seeds, FANOUT,
                                              int(config(SAMPLE)["bam_sampler"]["salt"]))
    out.der("expected_edges", edges)
    out.der("expected_nodes", nodes)
    feats = np.load(out.gen_path("node_features.npy"), mmap_mode="r")
    with out.der_memmap("expected_features", (len(nodes), FEATURE_DIM), np.float32) as dst:
        for a, b in chunks(len(nodes), rows):
            dst[a:b] = feats[nodes[a:b]]
    per_page = 4096 // (4 * FEATURE_DIM)  # feature rows per 4 KiB BaM page (storage arrays start 64 KiB aligned)
    out.lock({"oracle": f"bam_reference.neighbor_sample (Floyd positions, mix64 keys), fanout {FANOUT}; features = "
                        "node_features[nodes]; replay gathers the same nodes",
              "seeds": "n_vertices // 1024 distinct uniform vertices (unsorted)",
              "features": "standard normal float32, dim 64 (the fixture's distribution)",
              "graph": "shared/graph06 (scripts/scaled/graphs.py)"})
    return {"graph": stats, "seeds": len(seeds), "fanout": FANOUT, "edges": len(edges), "nodes": len(nodes),
            "feature_pages_touched": round(np.unique(nodes // per_page).size / -(-n // per_page), 4),
            "index_pages_touched": round(np.unique(positions // 512).size / -(-len(indices) // 512), 4),
            "storage_bytes": stats["storage_bytes"] + n * 4 * FEATURE_DIM, "note": spec["note"]}


# ------------------------------------------------------------------ checks against the small tier's code (tiny tier)
def _d(root, tier, name, f):
    return np.load(root / tier / "derived" / name / f"{f}.npy")


def _tier_config(root, tier, name):
    cfg = config(name)
    path = root / tier / "config" / f"{name}.json"
    if path.exists():
        cfg.update(json.loads(path.read_text()))
    return cfg


def _native(name):
    """A native runner as a module, for its CPU oracles (its frameworks are imported in main() only)."""
    import importlib.util
    spec = importlib.util.spec_from_file_location(f"native_{name[:2]}", BENCH / name / "native/run.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _params(name, variant, tier):
    import bundle  # the builder's parameters (check_scaled.py points it at the same root)
    return bundle.build(name, variant, tier=tier).params


def _csr_checks(offsets, indices):
    n = len(offsets) - 1
    src = np.repeat(np.arange(n), np.diff(offsets))
    keys = src * n + indices
    return {"offsets": bool(offsets[0] == 0 and offsets[-1] == len(indices) and (np.diff(offsets) >= 0).all()),
            "int64": offsets.dtype == np.int64 and indices.dtype == np.int64,
            "rows ascending without duplicates": bool((np.diff(keys) > 0).all()),
            "no self loops": not bool((src == indices).any()),
            "symmetric": np.array_equal(np.sort(indices * n + src), keys),
            "no isolated vertices": bool((np.diff(offsets) > 0).all())}


def _cut(root, tier, offsets, indices):
    """The shared graph without its community-crossing edges: one or more components per community."""
    starts = np.load(root / tier / "shared/graph/communities.npy")
    n = len(offsets) - 1
    comm = np.repeat(np.arange(len(starts) - 1), np.diff(starts))
    src = np.repeat(np.arange(n), np.diff(offsets))
    keep = comm[src] == comm[indices]
    cut = np.zeros(n + 1, np.int64)
    cut[1:] = np.cumsum(np.bincount(src[keep], minlength=n))
    return cut, indices[keep]


def _in_memory(spec, name, tier):
    """The same graph without bucket files: every entry at once, np.unique."""
    starts, w, cum, base, s = _model(spec, name, tier)
    keys = _generate(w, cum, starts, base, 0, len(starts) - 1, s)
    keys = np.unique(keys[keys != SENTINEL])
    offsets = np.zeros(len(w) + 1, np.int64)
    offsets[1:] = np.cumsum(np.bincount((keys >> U64(32)).astype(np.int64), minlength=len(w)))
    return offsets, (keys & U64(0xFFFFFFFF)).astype(np.int64)


@test("15_cugraph_bfs")
def check_15(root, tier):
    name = "15_cugraph_bfs"
    offsets, indices = _d(root, tier, name, "csr_offsets"), _d(root, tier, name, "csr_indices")
    mem_offsets, mem_indices = _in_memory(shared_spec(tier), "graph", tier)
    src = int(_tier_config(root, tier, name)["source"])
    cpu_bfs = _native(name).cpu_bfs
    cut = _cut(root, tier, offsets, indices)  # no component holds half the vertices: bfs_source's other branch
    cut_src = np.repeat(np.arange(len(offsets) - 1), np.diff(cut[0]))
    labels = _native("16_cugraph_pagerank_cc").cpu_components(
        len(offsets) - 1, np.column_stack([cut_src, cut[1]])[cut_src < cut[1]])
    largest = int(np.bincount(labels).argmax())
    got_src, got_dist = bfs_source(*cut)
    return {**_csr_checks(offsets, indices),
            "bucketed build equals in-memory build": np.array_equal(mem_offsets, offsets) and
            np.array_equal(mem_indices, indices),
            "distances": np.array_equal(_d(root, tier, name, "expected_distances"), cpu_bfs(offsets, indices, src)),
            "builder source": int(_params(name, "bfs", tier)["source"]) == src,
            "communities cut apart: unreachable vertices": np.array_equal(_bfs(*cut, 0), cpu_bfs(*cut, 0)),
            "communities cut apart: source in the largest component": got_src == largest and
            np.array_equal(got_dist, cpu_bfs(*cut, largest))}


@test("16_cugraph_pagerank_cc")
def check_16(root, tier):
    import ref_wave2 as rw
    name = "16_cugraph_pagerank_cc"
    offsets, indices = _d(root, tier, name, "csr_offsets"), _d(root, tier, name, "csr_indices")
    cfg = _tier_config(root, tier, name)
    n = len(offsets) - 1
    src = np.repeat(np.arange(n), np.diff(offsets))
    rank = rw.pagerank(offsets, indices, float(cfg["alpha"]), int(cfg["bam_iterations"]))
    cpu_components = _native(name).cpu_components
    cut_offsets, cut_indices = _cut(root, tier, offsets, indices)
    cut_src = np.repeat(np.arange(n), np.diff(cut_offsets))
    cut_labels = components(cut_offsets, cut_indices)
    return {"rank": np.array_equal(_d(root, tier, name, "expected_rank"), rank),
            "builder iterations": int(_params(name, "pagerank", tier)["iterations"]) == PR_ITERATIONS,
            "labels": np.array_equal(_d(root, tier, name, "expected_labels"),
                                     cpu_components(n, np.column_stack([src, indices])[src < indices])),
            "communities cut apart: labels": len(np.unique(cut_labels)) > 1 and np.array_equal(
                cut_labels, cpu_components(n, np.column_stack([cut_src, cut_indices])[cut_src < cut_indices]))}


@test("17_cugraph_louvain_modularity")
def check_17(root, tier):
    import ref_wave2 as rw
    name = "17_cugraph_louvain_modularity"
    offsets, indices = _d(root, tier, name, "csr_offsets"), _d(root, tier, name, "csr_indices")
    res = {}
    for variant in ("louvain", "leiden"):
        parts = _d(root, tier, name, f"{variant}_parts")
        intra2, degree, q = rw.modularity(offsets, indices, parts, int(parts.max()) + 1)
        res[f"{variant} intra2"] = np.array_equal(_d(root, tier, name, f"expected_intra2_{variant}"), intra2)
        res[f"{variant} degree"] = np.array_equal(_d(root, tier, name, f"expected_degree_{variant}"), degree)
        res[f"{variant} modularity"] = np.array_equal(_d(root, tier, name, f"expected_modularity_{variant}"), [q])
    res["partitions differ"] = not np.array_equal(_d(root, tier, name, "louvain_parts"),
                                                  _d(root, tier, name, "leiden_parts"))
    params = _params(name, "louvain_level0", tier)
    min_gain, sweeps = float(params["min_gain"]), int(params["max_sweeps"])
    clusters, trace = rw.louvain_level0(offsets, indices, LOUVAIN_THRESHOLD, min_gain, sweeps)
    res["builder min_gain"] = min_gain == louvain_min_gain(len(offsets) - 1, len(indices))
    res["builder max_sweeps"] = sweeps == LEVEL0_SWEEPS
    res["level0 clusters"] = np.array_equal(_d(root, tier, name, "expected_clusters"), clusters)
    res["level0 modularity trace"] = np.array_equal(_d(root, tier, name, "expected_modularity_trace"), trace)
    return res


@test("28_cugraph_triangle_jaccard")
def check_28(root, tier):
    import ref_wave3 as r3
    name = "28_cugraph_triangle_jaccard"
    offsets, indices = _d(root, tier, name, "csr_offsets"), _d(root, tier, name, "csr_indices")
    pairs = _d(root, tier, name, "pairs")
    inter, coef = r3.jaccard(offsets, indices, pairs)
    keys = pairs[:, 0] * (len(offsets) - 1) + pairs[:, 1]
    got = _d(root, tier, name, "expected_jaccard")
    return {"triangles": np.array_equal(_d(root, tier, name, "expected_triangles"), r3.triangles(offsets, indices)),
            "intersections": np.array_equal(_d(root, tier, name, "expected_intersections"), inter),
            "jaccard": got.dtype == np.float32 and np.array_equal(got.view(np.uint32), coef.view(np.uint32)),
            "pairs u < v, sorted, distinct": bool((pairs[:, 0] < pairs[:, 1]).all() and (np.diff(keys) > 0).all()),
            "pairs adjacent or two hops apart": bool((_is_edge(offsets, indices, pairs) | (inter > 0)).all())}


@test(SAMPLE)
def check_06(root, tier):
    import bam_reference as ref
    offsets, indices = _d(root, tier, SAMPLE, "csr_offsets"), _d(root, tier, SAMPLE, "csr_indices")
    cfg = _tier_config(root, tier, SAMPLE)
    seeds = _d(root, tier, SAMPLE, "seed_nodes")
    edges, nodes = ref.neighbor_sample(offsets, indices, seeds.tolist(), cfg["fanout"], cfg["bam_sampler"]["salt"])
    feats = np.load(root / tier / "generated" / SAMPLE / "node_features.npy")
    params = _params(SAMPLE, "online", tier)
    return {**_csr_checks(offsets, indices),
            "edges": np.array_equal(_d(root, tier, SAMPLE, "expected_edges"), edges),
            "nodes": np.array_equal(_d(root, tier, SAMPLE, "expected_nodes"), nodes),
            "features": np.array_equal(_d(root, tier, SAMPLE, "expected_features"), feats[nodes]),
            "seeds distinct": len(np.unique(seeds)) == len(seeds) == (len(offsets) - 1) // 1024,
            "builder fanouts": params["fanouts"] == ",".join(map(str, FANOUT))}
