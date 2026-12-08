"""ML cases at the scaled tiers: 19's seeded low-rank matrix (the native runner's construction, more rows) with
column statistics and covariance in the kernels' float64 chunk order; 29's one-hot values over the fixture's
categories and its TF-IDF documents repeated. 18 and 20 have none (their builders say why)."""
import numpy as np
from numba import njit, prange

from . import Out, case, chunk_rng, chunks, fit, skip, test
from .common import DERIVED
from .media import pool_map, repeat_rows, repeat_words, writer

skip("18_cuml_dbscan", "the neighbor search tests every pair of points (n^2); the points stay far below the cache")
skip("20_cuml_umap_knn_graph", "a kNN graph queries every row (n^2 distances); 08's exhaustive scan covers the "
     "scaled tiers")

# ------------------------------------------------------------------ 19 StandardScaler, PCA covariance
DIM, CHUNK_ROWS = 64, 64  # the fixture's dim; the builder's chunk (rows per float64 partial)
GEN_ROWS = 1 << 14        # rows per generation chunk


@njit(nogil=True)
def _orthonormal(g):
    """Modified Gram-Schmidt on the columns of g, op by op (no BLAS: the same bits on any machine)."""
    q = g.copy()
    n = q.shape[0]
    for j in range(n):
        for i in range(j):
            d = 0.0
            for k in range(n):
                d += q[k, i] * q[k, j]
            for k in range(n):
                q[k, j] -= d * q[k, i]
        s = 0.0
        for k in range(n):
            s += q[k, j] * q[k, j]
        s = np.sqrt(s)
        for k in range(n):
            q[k, j] /= s
    return q


@njit(nogil=True)
def _matrix_rows(z, spectrum, r, offset, x):
    """x = float32((z * spectrum) @ r + offset), each sum in index order."""
    acc = np.empty(DIM)
    for row in range(z.shape[0]):
        acc[:] = 0.0
        for i in range(DIM):
            zi = z[row, i] * spectrum[i]
            for j in range(DIM):
                acc[j] += zi * r[i, j]
        for j in range(DIM):
            x[row, j] = np.float32(acc[j] + offset[j])


@njit(nogil=True, parallel=True)
def _chunk_sums(x, mean, centered, partial):
    """k_ml column_chunk_sums over a block of rows from a chunk boundary: partial[k, c] = sum over the chunk's
    rows, in row order, of x (or (x - mean)^2), in float64."""
    n = x.shape[0]
    for k in prange(partial.shape[0]):
        for c in range(DIM):
            partial[k, c] = 0.0
        for r in range(k * CHUNK_ROWS, min((k + 1) * CHUNK_ROWS, n)):
            for c in range(DIM):
                v = np.float64(x[r, c])
                if centered:
                    d = v - mean[c]
                    partial[k, c] += d * d
                else:
                    partial[k, c] += v


@njit(nogil=True, parallel=True)
def _cov_chunks(x, mean, partial):
    """k_ml covariance_chunks: per chunk, centered rows in float64, then sum over rows (in order) of their
    products, partial[k, i, j]."""
    n = x.shape[0]
    for k in prange(partial.shape[0]):
        acc = partial[k]
        acc[:] = 0.0
        c = np.empty(DIM)
        for r in range(k * CHUNK_ROWS, min((k + 1) * CHUNK_ROWS, n)):
            for i in range(DIM):
                c[i] = np.float64(x[r, i]) - mean[i]
            for i in range(DIM):
                for j in range(DIM):
                    acc[i, j] += c[i] * c[j]


@njit(nogil=True)
def _accumulate(total, partial):
    """k_ml reduce_partials' sum: total += partial[k] for k in order (total starts at 0.0)."""
    flat = total.reshape(-1)
    for k in range(partial.shape[0]):
        p = partial[k].reshape(-1)
        for i in range(flat.size):
            flat[i] += p[i]


@njit(nogil=True, parallel=True)
def _standardize(x, mean, scale, out):
    for r in prange(x.shape[0]):
        for c in range(DIM):
            out[r, c] = np.float32((np.float64(x[r, c]) - mean[c]) / scale[c])


def size_19(tier):
    # storage: a row of float32; GPU, scaler: the scaled row (float32) and its share of the chunk partials (8 B)
    rows, note = fit(tier, DIM * 4, gpu_per_unit=DIM * 4 + DIM * 8 // CHUNK_ROWS, multiple=CHUNK_ROWS)
    # pca: a prefix of X; GPU: the covariance partials, dim^2 float64 per chunk (the scaled buffer is left out)
    pca_rows, pca_note = fit(tier, DIM * 4, gpu_per_unit=DIM * DIM * 8 // CHUNK_ROWS, multiple=1)
    if tier == "tiny":  # both end mid-chunk: the partial last chunks of the kernels and the prefix slice
        rows, pca_rows = rows - 21, rows - 58
    return rows, min(rows, pca_rows), note, pca_note if pca_rows < rows else None


def plan_19(tier):
    rows, pca_rows, note, pca_note = size_19(tier)
    return {"rows": rows, "pca_rows": pca_rows, "storage_bytes": {"scaler": rows * DIM * 4, "pca": pca_rows * DIM * 4},
            "note": "; ".join(f"{v}: {n}" for v, n in (("scaler", note), ("pca", pca_note)) if n) or None}


def _read_rows(path, a, b, dtype=np.float32, width=DIM):
    """Rows a..b of a 2-D .npy, read (not mapped: the passes over GiBs keep a block's memory only)."""
    offset = np.load(path, mmap_mode="r").offset
    return np.fromfile(path, dtype, (b - a) * width, offset=offset + a * width * np.dtype(dtype).itemsize).reshape(
        b - a, width)


def _block(rows):
    """Rows per pass block: whole chunks, 2^18 rows at most, at least 4 blocks (tiny crosses block edges); the
    results do not depend on it."""
    return max(CHUNK_ROWS, min(1 << 18, rows // 4 // CHUNK_ROWS * CHUNK_ROWS))


def _reduce(read, rows, mean=None):
    """Column sums (or squared deviations) of rows 0..rows-1: chunk partials, summed in chunk order."""
    total = np.zeros(DIM)
    for a, b in chunks(rows, _block(rows)):
        partial = np.empty(((b - a + CHUNK_ROWS - 1) // CHUNK_ROWS, DIM))
        _chunk_sums(read(a, b), total if mean is None else mean, mean is not None, partial)
        _accumulate(total, partial)
    return total


@case("19_cuml_pca_scaler", plan=plan_19)
def cuml_pca_scaler(out: Out, tier):
    """X = (Z * spectrum) @ R + offset as the native runner builds it (Gaussian Z, spectrum 10 .. 0.1, random
    orthogonal R, offsets in [-5, 5]); scaler over every row, pca over the prefix pca_rows (config override)."""
    name = "19_cuml_pca_scaler"
    rows, pca_rows, note, pca_note = size_19(tier)
    rng = chunk_rng(name, tier, 0, 0)
    r = _orthonormal(rng.standard_normal((DIM, DIM)))
    offset = rng.uniform(-5.0, 5.0, DIM)
    spectrum = 10.0 * np.cumprod(np.r_[1.0, np.full(DIM - 1, 0.92957)])  # 10 .. 0.1, sequential products (no pow)
    with writer(out.der_memmap("X", (rows, DIM), np.float32)) as w:
        def work(item):
            i, (a, b) = item
            x = np.empty((b - a, DIM), np.float32)
            _matrix_rows(chunk_rng(name, tier, 1, i).standard_normal((b - a, DIM)), spectrum, r, offset, x)
            w.rows(a, x)
        pool_map(work, list(enumerate(chunks(rows, GEN_ROWS))))
    path = out.der_path("X.npy")
    read = lambda a, b: _read_rows(path, a, b)  # noqa: E731
    mean = _reduce(read, rows) / rows
    var = _reduce(read, rows, mean) / rows
    scale = np.where(var > 0.0, np.sqrt(var), 1.0)
    with writer(out.der_memmap("expected_scaled_scaler", (rows, DIM), np.float32)) as w:
        for a, b in chunks(rows, _block(rows)):
            scaled = np.empty((b - a, DIM), np.float32)
            _standardize(read(a, b), mean, scale, scaled)
            w.rows(a, scaled)
    out.der("expected_mean_scaler", mean)
    out.der("expected_scale_scaler", scale)
    pca_mean = _reduce(read, pca_rows) / pca_rows
    total = np.zeros((DIM, DIM))
    for a, b in chunks(pca_rows, _block(pca_rows)):
        partial = np.empty(((b - a + CHUNK_ROWS - 1) // CHUNK_ROWS, DIM, DIM))
        _cov_chunks(read(a, b), pca_mean, partial)
        _accumulate(total, partial)
    out.der("expected_mean_pca", pca_mean)
    out.der("expected_covariance_pca", total / (pca_rows - 1))
    out.config({"pca_rows": pca_rows})
    out.lock({"rows": rows, "pca_rows": pca_rows, "dim": DIM, "chunk": CHUNK_ROWS,
              "generator": "X = float32((Z * spectrum) @ R + offset): Z standard normal per block, spectrum "
                           "10 * 0.92957^i, R modified Gram-Schmidt of a standard normal matrix, offset uniform "
                           "[-5, 5]; sums in index order (numba)",
              "oracle": "k_ml column_chunk_sums / reduce_partials / std_from_var / standardize over all rows, "
                        "covariance_chunks over the first pca_rows, float64 in chunk order (numba)"})
    return {"rows": rows, "pca_rows": pca_rows,
            "storage_bytes": {"scaler": rows * DIM * 4, "pca": pca_rows * DIM * 4},
            "note": "; ".join(f"{v}: {n}" for v, n in (("scaler", note), ("pca", pca_note)) if n) or None}


@test("19_cuml_pca_scaler")
def check_19(root, tier):
    import json
    import ref_wave2 as rw
    d = lambda n: np.asarray(np.load(root / tier / "derived/19_cuml_pca_scaler" / f"{n}.npy",  # noqa: E731
                                     mmap_mode="r"))
    bits = lambda a, b: np.array_equal(np.asarray(a).view(np.uint8), np.asarray(b).view(np.uint8))  # noqa: E731
    x = d("X")
    pca_rows = json.loads((root / tier / "config/19_cuml_pca_scaler.json").read_text())["pca_rows"]
    mean, scale, scaled = rw.column_stats(x, CHUNK_ROWS)
    prefix = x[:pca_rows]
    pmean = rw.column_stats(prefix, CHUNK_ROWS)[0]
    return {"mean": bits(d("expected_mean_scaler"), mean), "scale": bits(d("expected_scale_scaler"), scale),
            "scaled": bits(d("expected_scaled_scaler"), scaled), "pca mean": bits(d("expected_mean_pca"), pmean),
            "covariance": bits(d("expected_covariance_pca"), rw.covariance(prefix, CHUNK_ROWS, pmean)),
            "pca prefix": pca_rows < len(x)}


# ------------------------------------------------------------------ 29 one-hot, TF-IDF
CHUNK = 1 << 17  # one-hot rows per generation chunk


def onehot_fixture():
    d = DERIVED / "29_cuml_onehot_tfidf"
    return np.load(d / "onehot_categories.npy"), np.load(d / "onehot_cat_offsets.npy").astype(np.int64)


def tfidf_fixture():
    d = DERIVED / "29_cuml_onehot_tfidf"
    return {n: np.load(d / f"{n}.npy") for n in ("tfidf_chars", "tfidf_doc_offsets", "vocab_chars", "vocab_offsets",
                                                 "idf", "tfidf_indptr", "tfidf_indices", "tfidf_counts")}


def size_29(tier, variant):
    if variant == "onehot":  # storage: a row of int64 values; GPU: its int64 output columns
        n_cols = len(onehot_fixture()[1]) - 1
        return fit(tier, 8 * n_cols, gpu_per_unit=8 * n_cols, multiple=1024)
    f = tfidf_fixture()
    n_bytes, n_docs, nnz = len(f["tfidf_chars"]), len(f["tfidf_doc_offsets"]) - 1, int(f["tfidf_indptr"][-1])
    # tfidf: storage: the fixture's documents; GPU: token and term-id scratch (1 + 4 B per byte), per document
    # its offset, id and unique counts and CSR row start (24 B), per (document, term) index, count, data (20 B)
    fixed = len(f["vocab_chars"]) + 8 * len(f["vocab_offsets"]) + 4 * len(f["idf"]) + 512 + 40
    return fit(tier, n_bytes, gpu_per_unit=5 * n_bytes + 24 * n_docs + 20 * nnz, fixed=fixed)


def plan_29(tier):
    oh, tf = size_29(tier, "onehot"), size_29(tier, "tfidf")
    return {"onehot_rows": oh[0], "tfidf_copies": tf[0],
            "storage_bytes": {"onehot": oh[0] * 8 * (len(onehot_fixture()[1]) - 1),
                              "tfidf": tf[0] * len(tfidf_fixture()["tfidf_chars"])},
            "note": "; ".join(f"{v}: {n}" for v, n in (("onehot", oh[1]), ("tfidf", tf[1])) if n) or None}


@case("29_cuml_onehot_tfidf", plan=plan_29)
def cuml_onehot_tfidf(out: Out, tier):
    """onehot: uniform codes over the fixture's sorted categories per column (output column = offset + code).
    tfidf: the fixture's 4096 documents repeated with its vocabulary and idf; ref_wave3.tfidf once, repeated."""
    import ref_wave3 as r3
    name = "29_cuml_onehot_tfidf"
    rows, note_o = size_29(tier, "onehot")
    cats, cat_offsets = onehot_fixture()
    n_cols = len(cat_offsets) - 1
    with writer(out.der_memmap("onehot_values", (rows, n_cols), np.int64)) as wv, \
            writer(out.der_memmap("expected_columns", (rows, n_cols), np.int64)) as wc:
        def work(item):
            i, (a, b) = item
            rng = chunk_rng(name, tier, 0, i)
            codes = np.stack([rng.integers(0, cat_offsets[c + 1] - cat_offsets[c], b - a) for c in range(n_cols)],
                             axis=1) + cat_offsets[:-1]
            wv.rows(a, cats[codes]), wc.rows(a, codes)
        pool_map(work, list(enumerate(chunks(rows, CHUNK))))
    out.der("onehot_categories", cats)
    out.der("onehot_cat_offsets", cat_offsets)
    copies, note_t = size_29(tier, "tfidf")
    f = tfidf_fixture()
    chars, doc_offsets = f["tfidf_chars"], f["tfidf_doc_offsets"].astype(np.int64)
    n_bytes, n_docs = len(chars), len(doc_offsets) - 1
    indptr, indices, counts, data = r3.tfidf(chars, doc_offsets, f["vocab_chars"], f["vocab_offsets"], f["idf"])
    for nm, got in (("indptr", indptr), ("indices", indices), ("counts", counts)):
        if not np.array_equal(got, f[f"tfidf_{nm}"]):  # the CSR structure equals cuML's, as the small tier checks
            raise RuntimeError(f"29 tfidf reference {nm} differs from cuML's")
    nnz = int(indptr[-1])
    total = repeat_words(out, "tfidf_chars_words", chars, copies)
    for nm, first, step in (("tfidf_doc_offsets", doc_offsets, n_bytes), ("expected_indptr", indptr, nnz)):
        with writer(out.der_memmap(nm, (copies * n_docs + 1,), np.int64)) as w:  # copy c's rows start at c * step
            for a, b in chunks(copies, 1024):
                w.rows(a * n_docs, (first[:-1] + step * np.arange(a, b, dtype=np.int64)[:, None]).ravel())
            w.rows(copies * n_docs, np.array([copies * step], np.int64))
    for nm, arr in (("indices", indices), ("counts", counts), ("data", data)):
        repeat_rows(out, f"expected_{nm}", arr, copies)
    for nm in ("vocab_chars", "vocab_offsets", "idf"):
        out.der(nm, f[nm])
    out.lock({"n_bytes": total,
              "onehot": {"rows": rows, "categories": "the fixture's (sorted per column, offsets onehot_cat_offsets)",
                         "values": "categories[offset + uniform code] per column", "oracle": "offset + code"},
              "tfidf": {"copies_of_fixture": copies, "n_docs": copies * n_docs, "nnz": copies * nnz,
                        "tfidf_chars_words": "the fixture's documents repeated back to back, as uint64 words",
                        "oracle": "ref_wave3.tfidf of the fixture's documents (k_ml tfidf_terms + tfidf_fill), "
                                  "repeated"}})
    note = "; ".join(f"{v}: {n}" for v, n in (("onehot", note_o), ("tfidf", note_t)) if n) or None
    return {"onehot_rows": rows, "tfidf_copies": copies, "tfidf_docs": copies * n_docs,
            "storage_bytes": {"onehot": rows * 8 * n_cols, "tfidf": total}, "note": note}


@test("29_cuml_onehot_tfidf")
def check_29(root, tier):
    import json
    import ref_wave3 as r3
    d = lambda n: np.asarray(np.load(root / tier / "derived/29_cuml_onehot_tfidf" / f"{n}.npy",  # noqa: E731
                                     mmap_mode="r"))
    n_bytes = json.loads((root / tier / "derived/29_cuml_onehot_tfidf/export.lock.json").read_text())["n_bytes"]
    res = {"onehot": np.array_equal(d("expected_columns"),
                                    r3.onehot(d("onehot_values"), d("onehot_categories"), d("onehot_cat_offsets")))}
    words = d("tfidf_chars_words")
    chars = words.view(np.uint8)[:n_bytes]
    got = r3.tfidf(chars, d("tfidf_doc_offsets"), d("vocab_chars"), d("vocab_offsets"), d("idf"))
    for nm, want in zip(("indptr", "indices", "counts", "data"), got):
        res[nm] = np.array_equal(d(f"expected_{nm}").view(np.uint8), np.asarray(want).view(np.uint8))
    res["words padded"] = len(words) == (n_bytes + 7) // 8 and not words.view(np.uint8)[n_bytes:].any()
    return res
