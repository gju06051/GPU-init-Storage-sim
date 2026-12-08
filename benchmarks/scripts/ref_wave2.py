"""CPU references of the added BaM ports (11-24), in the kernels' exact arithmetic order.

Each function mirrors a kernel of benchmarks/bam/k_*.cuh: float32/float64 operations
are separately rounded in the same order, integer results are order independent.
"""
import numpy as np

from bam_reference import LANES, select, warp_l2

F32 = np.float32


def warp_sum_f64(rows):
    """Lane-strided sequential sums then the xor butterfly, per row of `rows` (n x len)."""
    n, width = rows.shape
    pad = -width % LANES
    lanes = np.concatenate([rows, np.zeros((n, pad))], axis=1).reshape(n, -1, LANES)
    acc = np.zeros((n, LANES))
    for r in range(lanes.shape[1]):
        acc = acc + lanes[:, r, :]
    lane = np.arange(LANES)
    for mask in (16, 8, 4, 2, 1):
        acc = acc + acc[:, lane ^ mask]
    return acc[:, 0]


def pagerank(offsets, indices, alpha, iterations):
    """k_graph pagerank_contrib + pagerank_pull, float64, the warp's summation order."""
    n = len(offsets) - 1
    deg = np.diff(offsets).astype(np.float64)
    width = int(deg.max()) if n else 0
    gather = np.full((n, width), n, dtype=np.int64)  # index n = a zero contribution
    for v in range(n):
        gather[v, :offsets[v + 1] - offsets[v]] = indices[offsets[v]:offsets[v + 1]]
    rank = np.full(n, 1.0 / n)
    teleport = (1.0 - alpha) / n
    for _ in range(iterations):
        contrib = np.append(rank / deg, 0.0)
        rank = teleport + alpha * warp_sum_f64(contrib[gather])
    return rank


def modularity(offsets, indices, parts, n_parts):
    """k_graph modularity_count + modularity_finish."""
    src = np.repeat(np.arange(len(offsets) - 1), np.diff(offsets))
    same = parts[src] == parts[indices]
    intra2 = np.bincount(parts[src][same], minlength=n_parts).astype(np.int64)
    degree = np.bincount(parts, weights=np.diff(offsets), minlength=n_parts).astype(np.int64)
    two_m, q = float(len(indices)), 0.0
    for c in range(n_parts):
        share = degree[c] / two_m
        q = q + (intra2[c] / two_m - share * share)
    return intra2, degree, q


def louvain_level0(offsets, indices, threshold, min_gain, max_sweeps):
    """k_graph louvain_move sweeps from singletons with cuGraph's alternating direction, while Q
    (k_graph modularity) improves by more than threshold. Gains are exact integers in units of 2 / W^2."""
    n, w = len(offsets) - 1, len(indices)
    deg = np.diff(offsets)
    src = np.repeat(np.arange(n), deg)
    cluster = np.arange(n)
    trace = [modularity(offsets, indices, cluster, n)[2]]
    cur, up_down, sweeps = trace[0] - 1, True, 0
    while trace[-1] > cur + threshold and sweeps < max_sweeps:
        cur = trace[-1]
        sigma = np.bincount(cluster, weights=deg, minlength=n).astype(np.int64)
        nbr = cluster[indices]
        nxt = cluster.copy()
        for v in range(n):
            if deg[v] == 0:
                continue
            cs = nbr[offsets[v]:offsets[v + 1]]
            a, k = cluster[v], int(deg[v])
            k_a = int((cs == a).sum())
            cand, k_c = np.unique(cs, return_counts=True)
            gain = w * (k_c.astype(np.int64) - k_a) - k * (sigma[cand] - sigma[a] + k)
            best = int(cand[np.flatnonzero(gain == gain.max())[0]])  # cand ascends: ties to the smaller id
            if float(gain.max()) > min_gain and (best > a) == up_down:
                nxt[v] = best
        cluster, up_down, sweeps = nxt, not up_down, sweeps + 1
        trace.append(modularity(offsets, indices, cluster, n)[2])
    return cluster.astype(np.int32), np.array(trace)


def dbscan(points, eps2, min_samples):
    """k_ml dbscan_*: float32 neighbor test; core components labelled by their smallest core index."""
    x, y = points[:, 0], points[:, 1]
    dx = x[:, None] - x[None, :]
    dy = y[:, None] - y[None, :]
    near = (dx * dx + dy * dy) <= F32(eps2)
    core = near.sum(axis=1) >= min_samples
    n = len(points)
    parent = np.arange(n)

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    for i, j in zip(*np.nonzero(near & core[:, None] & core[None, :])):
        ri, rj = find(i), find(j)
        if ri != rj:
            parent[max(ri, rj)] = min(ri, rj)
    label = np.full(n, -1, np.int64)
    roots = {}
    for i in range(n):
        if core[i]:
            r = find(i)
            roots.setdefault(r, i)  # i ascends, so the first core point seen is the component minimum
            label[i] = roots[r]
    for i in range(n):
        if not core[i]:
            cand = label[np.nonzero(near[i] & core)[0]]
            label[i] = cand.min() if cand.size else -1
    return label, core.astype(np.uint8)


def column_stats(x, chunk):
    """k_ml column_chunk_sums + reduce_partials + std_from_var + standardize (float64, row order)."""
    rows, dim = x.shape
    xd = x.astype(np.float64)

    def chunked(values):
        total = np.zeros(dim)
        for k in range(0, rows, chunk):
            acc = np.zeros(dim)
            for r in range(k, min(k + chunk, rows)):
                acc = acc + values(r)
            total = total + acc
        return total

    mean = chunked(lambda r: xd[r]) / rows
    var = chunked(lambda r: (xd[r] - mean) * (xd[r] - mean)) / rows
    scale = np.where(var > 0, np.sqrt(var), 1.0)
    scaled = ((xd - mean) / scale).astype(np.float32)
    return mean, scale, scaled


def covariance(x, chunk, mean):
    """k_ml covariance_chunks + reduce_partials: row products summed in row order per chunk."""
    rows, dim = x.shape
    total = np.zeros((dim, dim))
    for k in range(0, rows, chunk):
        centered = x[k:k + chunk].astype(np.float64) - mean
        acc = np.zeros((dim, dim))
        for row in centered:
            acc = acc + np.outer(row, row)
        total = total + acc
    return total / (rows - 1)


def ivf_pq(queries, centroids, pq, list_offsets, codes, ids, n_probes, k):
    """k_ml pq_tables + pq_scan + pq_select after the coarse warp_l2 selection (M = 8, 8-bit codes)."""
    m_count, ksub, dsub = pq.shape
    out_ids, out_d, probes = [], [], []
    for q in queries:
        _, lists = select(warp_l2(q, centroids), np.arange(len(centroids)), n_probes)
        cand_d, cand_pos = [], []
        for lst in lists:
            resid = (q - centroids[lst]).astype(F32).reshape(m_count, 1, dsub)
            diff = resid - pq  # (q - c) - sub, as the kernel subtracts
            lut = np.zeros((m_count, ksub), F32)
            for d in range(dsub):
                lut = lut + diff[:, :, d] * diff[:, :, d]
            first, last = int(list_offsets[lst]), int(list_offsets[lst + 1])
            words = codes[first:last]
            dist = np.zeros(last - first, F32)
            for m in range(m_count):
                dist = dist + lut[m][(words >> np.uint64(8 * m)).astype(np.int64) & 0xff]
            cand_d.append(dist)
            cand_pos.append(np.arange(first, last))
        d, pos = select(np.concatenate(cand_d), np.concatenate(cand_pos), k)
        out_ids.append(ids[pos])
        out_d.append(d)
        probes.append(lists)
    return np.array(out_ids, np.int64), np.array(out_d, np.float32), np.array(probes, np.uint32)


def pip_pairs(ring_x, ring_y, poly_offsets, bboxes, px, py):
    """k_media pip_join: bounding box filter, then the crossing test in float64."""
    pairs = []
    for i, (x, y) in enumerate(zip(px.tolist(), py.tolist())):
        for p in range(len(bboxes)):
            b = bboxes[p]
            if x < b[0] or y < b[1] or x > b[2] or y > b[3]:
                continue
            inside = False
            for kk in range(int(poly_offsets[p]), int(poly_offsets[p + 1]) - 1):
                x1, y1, x2, y2 = ring_x[kk], ring_y[kk], ring_x[kk + 1], ring_y[kk + 1]
                if (y1 > y) != (y2 > y) and x < (x2 - x1) * (y - y1) / (y2 - y1) + x1:
                    inside = not inside
            if inside:
                pairs.append((i, p))
    return np.array(pairs, np.int64).reshape(-1, 2)


def lz4_compress(src):
    """k_media lz4_encode: greedy LZ4 block, 12-bit hash of 4-byte sequences (last position wins)."""
    n, out, anchor, i = len(src), bytearray(), 0, 0
    table = [-1] * 4096

    def length(extra):
        while extra >= 255:
            out.append(255)
            extra -= 255
        out.append(extra)

    def read32(p):
        return src[p] | src[p + 1] << 8 | src[p + 2] << 16 | src[p + 3] << 24

    while n >= 12 and i + 12 < n:
        seq = read32(i)
        h = ((seq * 2654435761) & 0xFFFFFFFF) >> 20
        cand, table[h] = table[h], i
        if cand < 0 or i - cand > 65535 or read32(cand) != seq:
            i += 1
            continue
        mlen = 4
        while i + mlen < n - 5 and src[cand + mlen] == src[i + mlen]:
            mlen += 1
        lit, ml = i - anchor, mlen - 4
        out.append(min(lit, 15) << 4 | min(ml, 15))
        if lit >= 15:
            length(lit - 15)
        out += src[anchor:i]
        off = i - cand
        out += bytes((off & 0xff, off >> 8))
        if ml >= 15:
            length(ml - 15)
        i += mlen
        anchor = i
    lit = n - anchor
    out.append(min(lit, 15) << 4)
    if lit >= 15:
        length(lit - 15)
    out += src[anchor:]
    return bytes(out)


def fma32(a, b, c):
    """fmaf with one rounding (k_media fma_exact): the float64 product of float32 values is exact,
    the float64 sum is rounded to odd with its TwoSum error, then rounded to float32."""
    a, b, c = (np.asarray(v, F32).astype(np.float64) for v in (a, b, c))
    p = a * b
    s = np.asarray(p + c)
    bv = s - p
    err = (p - (s - bv)) + (c - bv)
    bits = s.view(np.int64)
    bits = np.where((err != 0) & (bits % 2 == 0), bits + np.where((err > 0) == (s > 0), 1, -1), bits)
    return bits.view(np.float64).astype(F32)


def dali_norm_params(mean, std):
    """crop_mirror_normalize's constants: inv = float(1 / double(float std)), shift = float(-float(mean) * inv)."""
    inv = (1.0 / np.asarray(std, F32).astype(np.float64)).astype(F32)
    return inv, (-np.asarray(mean, F32) * inv).astype(F32)


def _linear_coords(out, inp):
    scale = F32(F32(inp) / F32(out))
    s = fma32(np.arange(out, dtype=F32), scale, fma32(scale, F32(0.5), F32(-0.5)))
    f = np.floor(s)
    i = f.astype(np.int64)
    return np.clip(i, 0, inp - 1), np.clip(i + 1, 0, inp - 1), (s - f).astype(F32)


def resize_normalize(images, oh, ow, crop_h, crop_w, y0, x0, inv_std, shift):
    """k_media resize_bilinear + crop_normalize: DALI's linear resize (x pass, then a y pass over the
    float32 result, fmaf per sample, half to even) and fmaf(v, inv_std, shift) per channel."""
    xi0, xi1, qx = _linear_coords(ow, images.shape[2])
    yi0, yi1, qy = _linear_coords(oh, images.shape[1])
    img = images.astype(F32)
    a, b = img[:, :, xi0], img[:, :, xi1]
    rows = fma32(b - a, qx[None, None, :, None], a)
    a, b = rows[:, yi0], rows[:, yi1]
    v = fma32(b - a, qy[None, :, None, None], a)
    resized = np.clip(np.rint(v), 0, 255).astype(np.uint8)
    crop = resized[:, y0:y0 + crop_h, x0:x0 + crop_w, :].astype(F32).transpose(0, 3, 1, 2)
    return resized, fma32(crop, inv_std[None, :, None, None], shift[None, :, None, None])
