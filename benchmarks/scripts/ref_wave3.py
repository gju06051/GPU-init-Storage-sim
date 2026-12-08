"""CPU references of the ports added for the rest of the catalog (25-31), in the kernels' exact arithmetic.

Each function mirrors kernels of benchmarks/bam/k_*.cuh. Integer results are order independent;
float results follow the kernels' operation order, separately rounded (numpy has no fma).
"""
import zlib
from fractions import Fraction

import numpy as np

from bam_reference import kmeans_assign

F32 = np.float32


def ivf_build(vectors, centers, veclen, group=32):
    """k_ml ivf_layout + ivf_fill after kmeans_assign: lists in ascending vector id, padded to whole
    groups of rows, rows in cuVS's interleaved layout [group][dim / veclen][group rows][veclen]."""
    labels, _ = kmeans_assign(vectors, centers)
    n_lists, dim = centers.shape
    sizes = np.bincount(labels, minlength=n_lists).astype(np.int64)
    padded = np.concatenate([[0], np.cumsum(-(-sizes // group) * group)]).astype(np.int64)
    indices = np.full(int(padded[-1]), -1, np.int64)
    data = np.zeros(int(padded[-1]) * dim, F32)
    for lst in range(n_lists):
        ids = np.flatnonzero(labels == lst)
        indices[padded[lst]:padded[lst] + len(ids)] = ids
        rows = np.zeros((padded[lst + 1] - padded[lst], dim), F32)
        rows[:len(ids)] = vectors[ids]
        block = rows.reshape(-1, group, dim // veclen, veclen).transpose(0, 2, 1, 3)
        data[padded[lst] * dim:padded[lst + 1] * dim] = block.reshape(-1)
    return labels, sizes, padded, indices, data


def quantize_params(qmin, qmax):
    """cuVS quantize_op's scale and offset in double, as the host computes them."""
    scale = (127.0 - (-128.0)) / (float(qmax) - float(qmin)) if float(qmax) > float(qmin) else 1.0
    return scale, -128.0 - float(qmin) * scale


def scalar_quantize(x, qmin, qmax, scale, offset, fused):
    """k_ml scalar_quantize: clamp tests in float32, then lroundf(float(scale * x + offset)) with the double
    expression fused (exact rational value rounded once) or separately rounded."""
    x = np.asarray(x, F32).reshape(-1)
    low, high = ~(F32(qmin) < x), ~(x < F32(qmax))
    if fused:
        s, o = Fraction(scale), Fraction(offset)
        t = np.array([float(s * Fraction(float(v)) + o) for v in x.tolist()])
    else:
        t = np.float64(scale) * x.astype(np.float64) + np.float64(offset)
    f = t.astype(F32).astype(np.float64)
    q = np.sign(f) * np.floor(np.abs(f) + 0.5)  # lroundf: half away from zero (exact in double)
    return np.where(low, -128, np.where(high, 127, q)).astype(np.int8)


def binary_quantize(x, threshold):
    """k_ml binary_quantize: bit b of byte k is element 8k + b, set when x - threshold > 0 in float32."""
    bits = (np.asarray(x, F32) - np.asarray(threshold, F32)[None, :]) > F32(0)
    return np.packbits(bits, axis=1, bitorder="little")


def column_transform(price, discount, quantity, valid, ship_ts):
    """k_table column_transform."""
    revenue = price * (1.0 - discount)
    days = (ship_ts // 86400).astype("datetime64[D]")
    year = days.astype("datetime64[Y]").astype(np.int64) + 1970
    month = days.astype("datetime64[M]").astype(np.int64) % 12 + 1
    day = (days - days.astype("datetime64[M]").astype("datetime64[D]")).astype(np.int64) + 1
    return {"revenue": revenue, "qty_filled": np.where(valid != 0, quantity, 0).astype(np.int64),
            "price_f32": price.astype(F32), "year": year.astype(np.int16), "month": month.astype(np.int16),
            "day": day.astype(np.int16)}


def rolling(values, window):
    """k_table rolling_window: trailing window clipped at row 0; mean = float64(sum) / count."""
    n = len(values)
    padded_min = np.concatenate([np.full(window - 1, np.iinfo(np.int64).max), values])
    padded_max = np.concatenate([np.full(window - 1, np.iinfo(np.int64).min), values])
    windows = np.lib.stride_tricks.sliding_window_view
    csum = np.concatenate([[0], np.cumsum(values)])
    first = np.maximum(np.arange(n) + 1 - window, 0)
    total = csum[1:] - csum[first]
    count = np.arange(n) + 1 - first
    return {"sum": total.astype(np.int64), "min": windows(padded_min, window).min(axis=1),
            "max": windows(padded_max, window).max(axis=1), "mean": total.astype(np.float64) / count}


def triangles(offsets, indices):
    """k_graph triangle_count: triangles v < u < w credited to their three vertices."""
    n = len(offsets) - 1
    nbr = [indices[offsets[v]:offsets[v + 1]] for v in range(n)]
    tri = np.zeros(n, np.int64)
    for v in range(n):
        for u in nbr[v][nbr[v] > v]:
            common = np.intersect1d(nbr[v][nbr[v] > u], nbr[u][nbr[u] > u], assume_unique=True)
            if common.size:
                tri[common] += 1
                tri[v] += common.size
                tri[u] += common.size
    return tri


def jaccard(offsets, indices, pairs):
    """k_graph jaccard_pairs: c / (deg u + deg v - c) in float32."""
    inter = np.array([np.intersect1d(indices[offsets[u]:offsets[u + 1]], indices[offsets[v]:offsets[v + 1]],
                                     assume_unique=True).size for u, v in pairs.tolist()], np.int64)
    deg = np.diff(offsets)
    union = deg[pairs[:, 0]] + deg[pairs[:, 1]] - inter
    return inter, (inter.astype(F32) / union.astype(F32)).astype(F32)


def onehot(values, categories, cat_offsets):
    """k_ml onehot_encode: global output column of each (row, column) value, -1 when unknown."""
    out = np.empty(values.shape, np.int64)
    for c in range(values.shape[1]):
        cats = categories[cat_offsets[c]:cat_offsets[c + 1]]
        pos = np.searchsorted(cats, values[:, c])
        hit = (pos < len(cats)) & (cats[np.minimum(pos, len(cats) - 1)] == values[:, c])
        out[:, c] = np.where(hit, cat_offsets[c] + pos, -1)
    return out


def token_tables():
    """cuML TfidfVectorizer's default tokenization as k_ml tfidf_terms byte classes: A-Z folded to a-z;
    tokens are maximal runs of [a-z0-9_]; every other byte delimits (runs shorter than 2 bytes are not in the
    vocabulary, so the lookup drops them)."""
    byte_class = np.zeros(256, np.uint8)
    fold = np.arange(256, dtype=np.uint8)
    for b in b"abcdefghijklmnopqrstuvwxyz0123456789_ABCDEFGHIJKLMNOPQRSTUVWXYZ":
        byte_class[b] = 1
    fold[ord("A"):ord("Z") + 1] += 32
    return byte_class, fold


def tfidf(chars, doc_offsets, vocab_chars, vocab_offsets, idf):
    """k_ml tfidf_terms + tfidf_fill: per document sorted unique term ids, counts, count * idf, then l2
    normalization with a float32 sum of squares in column order."""
    byte_class, fold = token_tables()
    terms = {bytes(vocab_chars[vocab_offsets[t]:vocab_offsets[t + 1]]): t for t in range(len(vocab_offsets) - 1)}
    indptr, indices, counts, data = [0], [], [], []
    for d in range(len(doc_offsets) - 1):
        doc, ids, tok = bytes(chars[doc_offsets[d]:doc_offsets[d + 1]]), [], bytearray()
        for b in doc + b" ":
            if byte_class[b] == 1:
                tok.append(fold[b])
            elif tok:
                if bytes(tok) in terms:
                    ids.append(terms[bytes(tok)])
                tok = bytearray()
        uniq, cnt = np.unique(np.array(ids, np.int64), return_counts=True)
        w = cnt.astype(F32) * idf[uniq]
        sumsq = F32(0)
        for v in w:
            sumsq = F32(sumsq + F32(v * v))
        data.append((w / np.sqrt(sumsq)).astype(F32) if len(w) else w.astype(F32))
        indices.append(uniq), counts.append(cnt.astype(np.int64)), indptr.append(indptr[-1] + len(uniq))
    return (np.array(indptr, np.int64), np.concatenate(indices).astype(np.int64), np.concatenate(counts),
            np.concatenate(data).astype(F32))


def segment_dist2(cx, cy, ax, ay, bx, by):
    """k_media segment_dist2 (cuSpatial point_to_segment_distance_squared), elementwise, no fma."""
    abx, aby, acx, acy = bx - ax, by - ay, cx - ax, cy - ay
    l2 = abx * abx + aby * aby
    r = acx * abx + acy * aby
    dac = acx * acx + acy * acy
    bcx, bcy = cx - bx, cy - by
    dbc = bcx * bcx + bcy * bcy
    with np.errstate(divide="ignore", invalid="ignore"):
        t = r / l2
    pcx, pcy = cx - (ax + t * abx), cy - (ay + t * aby)
    inner = pcx * pcx + pcy * pcy
    ends = np.where(dac < dbc, dac, dbc)
    return np.where(l2 == 0.0, dac, np.where((r <= 0.0) | (r >= l2), ends, inner))


def nearest_linestring(px, py, lx, ly, ls_offsets):
    """k_media nearest_linestring: smallest squared segment distance per linestring, ties to the lower
    linestring, then the square root."""
    best = np.full(len(px), np.inf)
    nearest = np.full(len(px), -1, np.int64)
    for lst in range(len(ls_offsets) - 1):
        d = np.full(len(px), np.inf)
        for k in range(int(ls_offsets[lst]), int(ls_offsets[lst + 1]) - 1):
            s = segment_dist2(px, py, lx[k], ly[k], lx[k + 1], ly[k + 1])
            d = np.where(s < d, s, d)
        better = d < best
        best, nearest = np.where(better, d, best), np.where(better, lst, nearest)
    return nearest, np.sqrt(best)


def trajectory(object_ids, timestamps, xs, ys, n_objects):
    """k_media trajectory_*: stable order by (id, timestamp), offsets, per-object distance (m) and speed (m/s)."""
    order = np.lexsort((timestamps, object_ids))
    offsets = np.searchsorted(object_ids[order], np.arange(n_objects + 1), side="left").astype(np.int64)
    dist, speed = np.zeros(n_objects), np.zeros(n_objects)
    for o in range(n_objects):
        rows = order[offsets[o]:offsets[o + 1]]
        km = 0.0
        for a, b in zip(rows[:-1].tolist(), rows[1:].tolist()):
            dx, dy = xs[b] - xs[a], ys[b] - ys[a]
            km = km + float(np.sqrt(dx * dx + dy * dy))
        ms = int(timestamps[rows[-1]] - timestamps[rows[0]]) if len(rows) else 0
        meters, seconds = km * 1000.0, (float(ms) * 1.0) / 1000.0
        dist[o] = meters
        with np.errstate(divide="ignore", invalid="ignore"):
            speed[o] = np.float64(meters) / np.float64(seconds)
    return order.astype(np.int64), offsets, dist, speed


CRC32_POLY, CRC32C_POLY = 0xEDB88320, 0x82F63B78  # reflected


def crc_tables(poly):
    """Byte table and x2n[k] = x^(2^k) mod P (zlib's x2n_table) for a reflected polynomial."""
    table = np.zeros(256, np.uint32)
    for i in range(256):
        c = i
        for _ in range(8):
            c = (c >> 1) ^ poly if c & 1 else c >> 1
        table[i] = c

    def multmodp(a, b):
        m, p = 1 << 31, 0
        while True:
            if a & m:
                p ^= b
                if a & (m - 1) == 0:
                    return p
            m >>= 1
            b = (b >> 1) ^ poly if b & 1 else b >> 1

    x2n, p = [], 1 << 30  # x^1
    for _ in range(32):
        x2n.append(p)
        p = multmodp(p, p)
    return table, np.array(x2n, np.uint32)


def crc32(data, poly):
    """Reflected CRC with init and final xor 0xFFFFFFFF; zlib.crc32 for the standard polynomial."""
    if poly == CRC32_POLY:
        return zlib.crc32(data)
    table, _ = crc_tables(poly)
    t, crc = table.tolist(), 0xFFFFFFFF
    for b in data:
        crc = t[(crc ^ b) & 0xFF] ^ (crc >> 8)
    return crc ^ 0xFFFFFFFF
