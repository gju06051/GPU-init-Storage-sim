"""CPU references with the exact arithmetic order of the BaM kernels in benchmarks/bam/.

The BaM kernels compute squared L2 with one warp per vector: lane l accumulates components
l, l+32, ... with separately rounded float32 subtract/multiply/add (__fsub_rn/__fmul_rn/
__fadd_rn), then reduces with an xor butterfly 16, 8, 4, 2, 1.  Emulating that order makes the
graph-search proxy bit-reproducible on the CPU, so its result is an exact oracle.
"""
import numpy as np

LANES = 32
MASK64 = (1 << 64) - 1


def warp_l2(query, rows):
    """Squared L2 of one float32 query against rows (M x D), in the kernels' float32 order."""
    rows = np.atleast_2d(rows).astype(np.float32, copy=False)
    query = query.astype(np.float32, copy=False)
    acc = np.zeros((rows.shape[0], LANES), np.float32)
    for base in range(0, rows.shape[1], LANES):
        width = min(LANES, rows.shape[1] - base)
        diff = query[base:base + width] - rows[:, base:base + width]
        acc[:, :width] = acc[:, :width] + diff * diff
    lane = np.arange(LANES)
    for mask in (16, 8, 4, 2, 1):
        acc = acc + acc[:, lane ^ mask]
    return acc[:, 0]


def seq_l2(query, rows):
    """Squared L2 summed component by component in float32 (one thread per row: the IVF scan)."""
    rows = np.atleast_2d(rows).astype(np.float32, copy=False)
    query = query.astype(np.float32, copy=False)
    acc = np.zeros(rows.shape[0], np.float32)
    for j in range(rows.shape[1]):
        diff = query[j] - rows[:, j]
        acc = acc + diff * diff
    return acc


def select(dist, keys, k):
    """k smallest (distance, key) pairs, the kernels' warp_select order."""
    order = np.lexsort((np.asarray(keys), np.asarray(dist)))[:k]
    return np.asarray(dist)[order], np.asarray(keys)[order]


def refine(vectors, queries, candidates, k):
    ids, dists = [], []
    for q, cand in zip(queries, candidates):
        d, i = select(warp_l2(q, vectors[cand]), cand, k)
        ids.append(i)
        dists.append(d)
    return np.array(ids, np.int64), np.array(dists, np.float32)


def ivf_flat(queries, centers, list_offsets, list_sizes, list_data, list_indices, n_probes, k, veclen, group=32):
    """IVF-Flat over cuVS's interleaved lists exactly as the BaM kernels do it.

    Coarse: warp_l2 to every center, n_probes smallest by (distance, list id). Scan: seq_l2 of
    every padded row of a probed list; candidates keyed by padded global row; ids through
    list_indices.
    """
    dim = centers.shape[1]
    ids, dists, probes = [], [], []
    for q in queries:
        _, lists = select(warp_l2(q, centers), np.arange(len(centers)), n_probes)
        cand_d, cand_pos = [], []
        for lst in lists:
            first, last = int(list_offsets[lst]), int(list_offsets[lst + 1])
            block = list_data[first * dim:last * dim].reshape(-1, dim // veclen, group, veclen)
            rows = block.transpose(0, 2, 1, 3).reshape(-1, dim)
            valid = np.arange(last - first) < list_sizes[lst]
            cand_d.append(seq_l2(q, rows[valid]))
            cand_pos.append(np.arange(first, last)[valid])
        d, pos = select(np.concatenate(cand_d), np.concatenate(cand_pos), k)
        ids.append(list_indices[pos])
        dists.append(d)
        probes.append(lists)
    return np.array(ids, np.int64), np.array(dists, np.float32), np.array(probes, np.uint32)


def knn(vectors, queries, k):
    """Exhaustive scan: warp_l2 of every row ((q - x)^2 == (x - q)^2 bit for bit), k by (distance, row)."""
    ids, dists = [], []
    rows = np.arange(len(vectors))
    for q in queries:
        d, i = select(warp_l2(q, vectors), rows, k)
        ids.append(i)
        dists.append(d)
    return np.array(ids, np.int64), np.array(dists, np.float32)


def kmeans_assign(features, centroids):
    """Nearest centroid per row with warp_l2; ties keep the lowest centroid index."""
    labels = np.empty(len(features), np.int32)
    best = np.empty(len(features), np.float32)
    for r, x in enumerate(features):
        d = warp_l2(x, centroids)
        labels[r] = int(np.argmin(d))
        best[r] = d[labels[r]]
    return labels, best


def mix64(x):
    """splitmix64 finalizer; benchmarks/bam/bam_workloads.cuh has the same function."""
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9 & MASK64
    x = (x ^ (x >> 27)) * 0x94D049BB133111EB & MASK64
    return x ^ (x >> 31)


def seed_node(query, j, n_rows, salt):
    return mix64((salt + query * 0x9E3779B97F4A7C15 + j) & MASK64) % n_rows


def sample_key(salt, hop, slot, vertex):
    return mix64((salt + hop * 0xD1B54A32D192ED03 + slot * 0x9E3779B97F4A7C15 + vertex) & MASK64)


def floyd_positions(degree, fanout, key):
    """Distinct neighbor positions, Floyd's algorithm; all neighbors in order when degree <= fanout."""
    if degree <= fanout:
        return list(range(degree))
    chosen = []
    for j in range(degree - fanout, degree):
        t = mix64((key + j) & MASK64) % (j + 1)
        chosen.append(j if t in chosen else t)
    return chosen


def neighbor_sample(offsets, indices, seeds, fanouts, salt):
    """Uniform sampling without replacement per frontier slot, as the BaM sample kernel does it.

    frontier[0] = seeds; frontier[h + 1] = sampled minors of hop h in (slot, sample) order, so a
    vertex reached twice is expanded twice (cuGraph's default without source deduplication).
    """
    frontier, edges = [int(s) for s in seeds], []
    for hop, fanout in enumerate(fanouts):
        nxt = []
        for slot, v in enumerate(frontier):
            start, degree = int(offsets[v]), int(offsets[v + 1] - offsets[v])
            for pos in floyd_positions(degree, fanout, sample_key(salt, hop, slot, v)):
                minor = int(indices[start + pos])
                edges.append((hop, v, minor))
                nxt.append(minor)
        frontier = nxt
    edges = np.array(edges, dtype=np.int64).reshape(-1, 3)
    nodes = np.unique(np.concatenate([np.asarray(seeds, np.int64), edges[:, 2]]))
    return edges, nodes


def lz4_block_decode(src, limit):
    """Decode one raw LZ4 block (the public block format; no frame or nvCOMP header)."""
    src, out, i = bytes(src), bytearray(), 0

    def length(base):
        nonlocal i
        if base != 15:
            return base
        while True:
            byte = src[i]
            i += 1
            base += byte
            if byte != 255:
                return base

    while i < len(src):
        token = src[i]
        i += 1
        literals = length(token >> 4)
        out += src[i:i + literals]
        i += literals
        if i >= len(src):
            break
        offset = src[i] | src[i + 1] << 8
        i += 2
        if offset == 0 or offset > len(out):
            raise ValueError(f"bad LZ4 match offset {offset} at {i}")
        start = len(out) - offset
        for j in range(length(token & 15) + 4):
            out.append(out[start + j])
        if len(out) > limit:
            raise ValueError("LZ4 block exceeds its uncompressed size")
    return bytes(out)


def snappy_raw_decode(src, limit):
    """Decode one raw Snappy block: varint length, then literal / copy-1 / copy-2 / copy-4 elements."""
    src, i, length, shift = bytes(src), 0, 0, 0
    while True:
        byte = src[i]
        i += 1
        length |= (byte & 0x7F) << shift
        shift += 7
        if byte < 0x80:
            break
    if length > limit:
        raise ValueError("Snappy length exceeds the chunk size")
    out = bytearray()
    while i < len(src):
        tag = src[i]
        i += 1
        kind = tag & 3
        if kind == 0:
            n = tag >> 2
            if n >= 60:
                extra = n - 59
                n = int.from_bytes(src[i:i + extra], "little")
                i += extra
            n += 1
            out += src[i:i + n]
            i += n
            continue
        if kind == 1:
            n, offset = 4 + ((tag >> 2) & 7), (tag >> 5) << 8 | src[i]
            i += 1
        elif kind == 2:
            n, offset = 1 + (tag >> 2), int.from_bytes(src[i:i + 2], "little")
            i += 2
        else:
            n, offset = 1 + (tag >> 2), int.from_bytes(src[i:i + 4], "little")
            i += 4
        if offset == 0 or offset > len(out):
            raise ValueError(f"bad Snappy copy offset {offset}")
        start = len(out) - offset
        for j in range(n):
            out.append(out[start + j])
    if len(out) != length:
        raise ValueError(f"Snappy block decoded {len(out)} bytes, header says {length}")
    return bytes(out)


def graph_search(vectors, graph, queries, k, itopk, n_seeds, max_iterations, salt):
    """Best-first search over a fixed graph: the CAGRA-graph proxy executed by the BaM kernel.

    Candidates are ordered by (distance, id).  Each iteration expands the best unexplored
    candidate (search width 1) and scores every neighbor not visited before.
    """
    n_rows = vectors.shape[0]
    out_ids = np.zeros((len(queries), k), np.int64)
    out_dist = np.zeros((len(queries), k), np.float32)
    stats = {"iterations": [], "distance_evaluations": [], "graph_rows_read": []}
    for qi, query in enumerate(queries):
        visited, cand = set(), []          # cand: sorted [dist, id, explored]

        def score(candidates):
            nodes = []
            for n in candidates:
                if n not in visited:
                    visited.add(n)
                    nodes.append(n)
            if not nodes:
                return 0
            dists = warp_l2(query, vectors[nodes])
            for d, n in zip(dists.tolist(), nodes):
                cand.append([np.float32(d), n, False])
            cand.sort(key=lambda c: (c[0], c[1]))
            del cand[itopk:]
            return len(nodes)

        evals = score([seed_node(qi, j, n_rows, salt) for j in range(n_seeds)])
        iterations = 0
        while iterations < max_iterations:
            nxt = next((c for c in cand if not c[2]), None)
            if nxt is None:
                break
            nxt[2] = True
            evals += score([int(n) for n in graph[nxt[1]]])
            iterations += 1
        out_ids[qi] = [c[1] for c in cand[:k]]
        out_dist[qi] = [c[0] for c in cand[:k]]
        stats["iterations"].append(iterations)
        stats["distance_evaluations"].append(evals)
        stats["graph_rows_read"].append(iterations)
    return out_ids, out_dist, stats
