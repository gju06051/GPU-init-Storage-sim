#!/usr/bin/env python3
"""29 native: cuML OneHotEncoder on seeded int64 columns and TfidfVectorizer on 13's documents vs NumPy/Python oracles.

Run with the rapids profile (benchmarks/.venvs/rapids), which carries cuML, cuDF and CuPy.
"""
import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path

import numpy as np

CASE_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CASE_DIR.parent / "scripts"))
import native_common as nc  # noqa: E402

CASE = CASE_DIR.name
DOCS_CASE = "13_cudf_strings"
CATEGORY_HIGH = 10**9
# cuML 26.08 defaults, spelled out because the port reproduces exactly this analyzer
COUNT_OPTIONS = {"lowercase": True, "analyzer": "word", "ngram_range": (1, 1), "stop_words": None, "min_df": 1,
                 "max_df": 1.0, "max_features": None, "binary": False, "delimiter": " "}
# cuML's word analyzer on ASCII text (feature_extraction/_vectorizers.py): str.lower; '_' survives via a
# placeholder; filter_alphanum(" ") turns every other non-[a-z0-9] character into a space; filter_tokens(2)
# drops tokens shorter than 2 characters; ngrams_tokenize(n=1) splits on " " and skips empty tokens.
TOKEN_RULE = ("ASCII bytes; lowercase A-Z (0x41-0x5A) to a-z; tokens are maximal runs of bytes in [a-z0-9_] "
              "(0x61-0x7A, 0x30-0x39, 0x5F) after lowercasing, every other byte is a delimiter; runs shorter than "
              "2 bytes are dropped; unigrams, no stop words; vocabulary = distinct tokens sorted ascending by bytes, "
              "output column j = vocabulary term j")
TOKEN_RE = re.compile(rb"[a-z0-9_]+")
MIN_TOKEN_BYTES = 2
PROBE = [b"aa" + bytes([b]) + b"bb" for b in range(1, 128)]  # every ASCII byte except NUL between two tokens


def make_onehot(cfg):
    """One rng, column by column: sorted unique categories in [0, 1e9), then uniform draws from them.

    A category no row drew would replace the last row whose category repeats (never triggered at these sizes).
    """
    rng = np.random.default_rng(cfg["seed"])
    rows, cats, cols, replaced = cfg["onehot_rows"], [], [], 0
    for k in cfg["onehot_cardinalities"]:
        c = np.unique(rng.integers(0, CATEGORY_HIGH, size=k, dtype=np.int64))
        while c.size < k:  # duplicate draw: top up with fresh draws
            c = np.unique(np.concatenate([c, rng.integers(0, CATEGORY_HIGH, size=k - c.size, dtype=np.int64)]))
        codes = rng.integers(0, k, size=rows)
        counts = np.bincount(codes, minlength=k)
        for m in np.flatnonzero(counts == 0):
            r = np.flatnonzero(counts[codes] > 1)[-1]
            counts[codes[r]] -= 1
            codes[r], counts[m] = m, 1
            replaced += 1
        cats.append(c)
        cols.append(c[codes])
    return np.stack(cols, axis=1), cats, replaced


def load_docs(n):
    """13's exported documents, checked against 13's export.lock.json; the byte rule needs ASCII."""
    src = nc.DERIVED / DOCS_CASE
    locked = {f["file"]: f["sha256"] for f in json.loads((src / "export.lock.json").read_text())["files"]}
    arrays = {}
    for name in ("chars.npy", "offsets.npy"):
        if nc.sha256_bytes((src / name).read_bytes()) != locked[name]:
            raise RuntimeError(f"{DOCS_CASE}/{name} does not match its export.lock.json")
        arrays[name] = np.load(src / name, allow_pickle=False)
    chars, offsets = arrays["chars.npy"], arrays["offsets.npy"]
    if (chars.dtype != np.uint8 or offsets.dtype != np.int64 or offsets.shape != (n + 1,) or offsets[0] != 0
            or offsets[-1] != chars.size or (np.diff(offsets) < 0).any()):
        raise AssertionError(f"unexpected {DOCS_CASE} chars/offsets layout")
    docs = [chars[offsets[i]:offsets[i + 1]].tobytes() for i in range(n)]
    if not all(d.isascii() for d in docs):
        raise AssertionError("non-ASCII document: the byte-level token rule assumes ASCII")
    return chars, offsets, docs, {f"{DOCS_CASE}/{name}": locked[name] for name in arrays}


def tokenize(doc):
    """TOKEN_RULE on raw bytes (bytes.lower() touches only A-Z)."""
    return [t for t in TOKEN_RE.findall(doc.lower()) if len(t) >= MIN_TOKEN_BYTES]


def count_matrix(docs):
    """Sorted vocabulary and CSR raw term counts (column ids ascending within each row), plus the token total."""
    tokens = [tokenize(d) for d in docs]
    vocab = sorted({t for ts in tokens for t in ts})
    col = {t: j for j, t in enumerate(vocab)}
    rows = [sorted(Counter(col[t] for t in ts).items()) for ts in tokens]
    indptr = np.concatenate([[0], np.cumsum([len(r) for r in rows])]).astype(np.int64)
    indices = np.array([j for r in rows for j, _ in r], np.int64)
    counts = np.array([c for r in rows for _, c in r], np.int64)
    return vocab, indptr, indices, counts, sum(len(ts) for ts in tokens)


def host_csr(m):
    """int64 indptr/indices and data of a CuPy CSR with columns ascending within rows; was it sorted already."""
    indptr, indices, data = m.indptr.get().astype(np.int64), m.indices.get().astype(np.int64), m.data.get()
    order = np.lexsort((indices, np.repeat(np.arange(len(indptr) - 1), np.diff(indptr))))
    return indptr, indices[order], data[order], bool(np.array_equal(order, np.arange(order.size)))


def vocab_bytes(vectorizer):
    return [t.encode("ascii") for t in vectorizer.vocabulary_.to_arrow().to_pylist()]


def same_counts(m, vocab, ref):
    """cuML count CSR and vocabulary equal the Python tokenizer's exactly."""
    indptr, indices, data, _ = host_csr(m)
    return bool(vocab == ref[0] and np.array_equal(indptr, ref[1]) and np.array_equal(indices, ref[2])
                and np.array_equal(data, ref[3]))


def tfidf_reference(indptr, indices, counts, idf, sublinear):
    """tf * idf, then l2 normalization of each row, all float64 (rows without tokens stay empty)."""
    tf = 1 + np.log(counts) if sublinear else counts.astype(np.float64)
    w = tf * idf[indices]
    row = np.repeat(np.arange(len(indptr) - 1), np.diff(indptr))
    return w / np.sqrt(np.bincount(row, weights=w * w, minlength=len(indptr) - 1))[row]


def max_rel(a, ref):
    return float(np.abs(np.asarray(a, np.float64) / np.asarray(ref, np.float64) - 1).max()) if ref.size else 0.0


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--gpu", default="0", help="nvidia-smi index or UUID")
    p.add_argument("--warmup", type=int, default=3)
    p.add_argument("--repeats", type=int, default=20)
    args = p.parse_args()
    gpu = nc.select_gpu(args.gpu)
    import cudf
    from cuml.feature_extraction.text import CountVectorizer, TfidfVectorizer
    from cuml.preprocessing import OneHotEncoder

    cfg = nc.load_config(CASE_DIR)
    if cfg["tfidf_norm"] != "l2":
        raise ValueError("the reference implements norm='l2' only")
    tfidf_options = {"norm": cfg["tfidf_norm"], "use_idf": True, "smooth_idf": cfg["tfidf_smooth_idf"],
                     "sublinear_tf": cfg["tfidf_sublinear_tf"]}
    n_docs, rows = cfg["tfidf_documents"], cfg["onehot_rows"]
    ph = nc.Phases()
    with ph.phase("generate_inputs_host"):
        values, cats, replaced = make_onehot(cfg)
    with ph.phase("load_docs_host"):
        chars, doc_offsets, docs, docs_hashes = load_docs(n_docs)
    with ph.phase("h2d"):
        frame = cudf.DataFrame({f"c{j}": values[:, j] for j in range(values.shape[1])})
        series = cudf.Series([d.decode("ascii") for d in docs])
    encoder = OneHotEncoder()
    vectorizer = TfidfVectorizer(**COUNT_OPTIONS, dtype=np.float32, **tfidf_options)
    with ph.phase("first_onehot_fit_transform"):
        encoder.fit_transform(frame)
    with ph.phase("first_tfidf_fit_transform"):
        vectorizer.fit_transform(series)
    timing = {name: ph.repeat(name, fn, args.warmup, args.repeats)
              for name, fn in (("onehot_fit_transform", lambda: encoder.fit_transform(frame)),
                               ("tfidf_fit_transform", lambda: vectorizer.fit_transform(series)))}
    onehot = encoder.fit_transform(frame)
    tfidf = vectorizer.fit_transform(series)
    counter = CountVectorizer(**COUNT_OPTIONS, dtype=np.float32)
    counts_gpu = counter.fit_transform(series)
    prober = CountVectorizer(**COUNT_OPTIONS, dtype=np.float32)
    probe_gpu = prober.fit_transform(cudf.Series([d.decode("ascii") for d in PROBE]))
    with ph.phase("d2h"):
        o_row, o_col, o_val = onehot.row.get().astype(np.int64), onehot.col.get().astype(np.int64), onehot.data.get()
        cuml_cats = [np.asarray(c) for c in encoder.categories_]
        t_indptr, t_indices, t_data, t_sorted = host_csr(tfidf)
        vocab = vocab_bytes(vectorizer)
        idf_native = vectorizer.idf_
        idf = idf_native.get().ravel()
        docs_back = "".join(series.to_arrow().to_pylist()).encode("ascii")
    native_output = {
        "onehot": {"type": f"{type(onehot).__module__}.{type(onehot).__name__}", "sparse_output": encoder.sparse_output,
                   "dtype": str(onehot.dtype), "row_dtype": str(onehot.row.dtype), "col_dtype": str(onehot.col.dtype),
                   "shape": list(onehot.shape), "nnz": int(onehot.nnz),
                   "categories_type": type(encoder.categories_[0]).__name__,
                   "categories_dtype": str(cuml_cats[0].dtype)},
        "tfidf": {"type": f"{type(tfidf).__module__}.{type(tfidf).__name__}", "dtype": str(tfidf.dtype),
                  "indptr_dtype": str(tfidf.indptr.dtype), "indices_dtype": str(tfidf.indices.dtype),
                  "shape": list(tfidf.shape), "indices_sorted_within_rows": t_sorted,
                  "idf_shape": list(idf_native.shape), "idf_dtype": str(idf_native.dtype),
                  "vocabulary_type": type(vectorizer.vocabulary_).__name__}}

    # One-hot: the output column of (row r, column c) is offset[c] + index of the value in c's sorted categories.
    k = [len(c) for c in cats]
    cat_offsets = np.concatenate([[0], np.cumsum(k)]).astype(np.int64)
    idx = [np.searchsorted(c, values[:, j]) for j, c in enumerate(cats)]
    expected = np.stack([cat_offsets[j] + i for j, i in enumerate(idx)], axis=1).astype(np.int64)
    cuml_offsets = np.concatenate([[0], np.cumsum([len(c) for c in cuml_cats])]).astype(np.int64)
    feat = np.searchsorted(cuml_offsets, o_col, side="right") - 1  # input column whose block holds the entry
    hits = np.bincount(o_row * len(cats) + feat, minlength=rows * len(cats))
    onehot_columns = np.full((rows, len(cats)), -1, np.int64)
    onehot_columns[o_row, feat] = o_col
    native_output["onehot"]["entry_order"] = (
        "column-major (all rows of c0, then c1, then c2)"
        if np.array_equal(o_row, np.tile(np.arange(rows), len(cats)))
        and np.array_equal(feat, np.repeat(np.arange(len(cats)), rows)) else "other")
    onehot_checks = {
        "all_categories_present": all(np.unique(values[:, j]).size == kj for j, kj in enumerate(k)),
        "values_found_in_categories": all(np.array_equal(c[i], values[:, j])
                                          for j, (c, i) in enumerate(zip(cats, idx))),
        "categories_equal": len(cuml_cats) == len(cats) and all(
            a.dtype == np.int64 and np.array_equal(a, b) for a, b in zip(cuml_cats, cats)),
        "output_shape": tuple(onehot.shape) == (rows, int(cat_offsets[-1])),
        "values_all_one": bool((o_val == 1).all()),
        "one_entry_per_row_and_column": bool((hits == 1).all()),
        "three_ones_per_row": bool((np.bincount(o_row, minlength=rows) == len(cats)).all()),
        "columns_equal_searchsorted": bool(np.array_equal(onehot_columns, expected))}

    # TF-IDF: Python byte tokenizer -> counts; idf and l2-normalized tf*idf in float64.
    ref = count_matrix(docs)
    py_vocab, indptr, indices, counts, n_tokens = ref
    probe_ref = count_matrix(PROBE)
    smooth = int(cfg["tfidf_smooth_idf"])
    df = np.bincount(indices, minlength=len(py_vocab))
    idf64 = np.log((n_docs + smooth) / (df + smooth)) + 1
    structure = bool(np.array_equal(t_indptr, indptr) and np.array_equal(t_indices, indices))
    tfidf_metrics = {"idf_max_abs_diff": None, "idf_max_rel_diff": None, "max_rel_err": None,
                     "max_rel_err_with_cuml_idf": None, "idf_numpy_float32_recompute_mismatches": None}
    if structure and idf.shape == idf64.shape:
        ref_data = tfidf_reference(indptr, indices, counts, idf64, cfg["tfidf_sublinear_tf"]).astype(t_data.dtype)
        ref_cuml_idf = tfidf_reference(indptr, indices, counts, idf.astype(np.float64),
                                       cfg["tfidf_sublinear_tf"]).astype(t_data.dtype)
        # cuML evaluates log(float32(n + 1) / float32(df + 1)) + 1 in float32 on the GPU
        idf32 = np.log(np.float32(n_docs + smooth) / (df + smooth).astype(np.float32)) + np.float32(1)
        tfidf_metrics = {"idf_max_abs_diff": float(np.abs(idf - idf64).max()),
                         "idf_max_rel_diff": max_rel(idf, idf64), "max_rel_err": max_rel(t_data, ref_data),
                         "max_rel_err_with_cuml_idf": max_rel(t_data, ref_cuml_idf),
                         "idf_numpy_float32_recompute_mismatches": int((idf32.astype(idf.dtype) != idf).sum())}
    tfidf_checks = {
        "docs_roundtrip_equal": docs_back == chars.tobytes(),
        "ascii_probe_rule_equal": same_counts(probe_gpu, vocab_bytes(prober), probe_ref),
        "vocabulary_equal": vocab == py_vocab,
        "vocabulary_sorted_ascending_bytes": all(a < b for a, b in zip(vocab, vocab[1:])),
        "count_vectorizer_equal": same_counts(counts_gpu, vocab_bytes(counter), ref),
        "output_shape": tuple(tfidf.shape) == (n_docs, len(py_vocab)),
        "structure_equal": structure,
        "idf_rel_le_1e-6": tfidf_metrics["idf_max_rel_diff"] is not None and tfidf_metrics["idf_max_rel_diff"] <= 1e-6,
        "values_rel_le_1e-6": tfidf_metrics["max_rel_err"] is not None and tfidf_metrics["max_rel_err"] <= 1e-6}
    parts = {"onehot": onehot_checks, "tfidf": tfidf_checks}
    checks = {f"{part}_{name}": bool(ok) for part, c in parts.items() for name, ok in c.items()}
    passed = all(checks.values())

    vocab_lengths = np.array([len(t) for t in vocab], np.int64)
    row_nnz = np.diff(indptr)
    medians = {name: t["median"] for name, t in timing.items()}
    generated = {"generator": "make_onehot in native/run.py (numpy default_rng(seed); per column: categories, "
                              "then uniform codes)", "onehot_replaced_rows": replaced,
                 "onehot_values_sha256": nc.sha256_array(values)}
    tfidf_meta = {
        "token_rule": TOKEN_RULE, "lowercase": COUNT_OPTIONS["lowercase"],
        "vectorizer_options": {**COUNT_OPTIONS, "ngram_range": list(COUNT_OPTIONS["ngram_range"]),
                               "dtype": "float32", **tfidf_options},
        "idf_formula": f"ln((1 + n) / (1 + df)) + 1, n = {n_docs} documents (including those without tokens), "
                       "df = documents containing the term; cuML evaluates it in float32",
        "idf_dtype": str(idf.dtype), "idf_native_shape": list(idf_native.shape), "output_dtype": str(t_data.dtype),
        "values": "tf * idf, then each row divided by its l2 norm (raw counts as tf)",
        "vocabulary_size": len(vocab),
        "vocabulary_sorted_ascending_bytes": tfidf_checks["vocabulary_sorted_ascending_bytes"],
        "nnz": int(t_indices.size), "documents_without_tokens": int((row_nnz == 0).sum()),
        "max_rel_err": tfidf_metrics["max_rel_err"],
        "max_rel_err_reference": "float64 tf * numpy idf, l2-normalized, cast to the output dtype",
        "idf_max_abs_diff": tfidf_metrics["idf_max_abs_diff"], "idf_max_rel_diff": tfidf_metrics["idf_max_rel_diff"],
        "fit_transform_ms_median": medians["tfidf_fit_transform"]}
    nc.export_derived(
        CASE,
        {"onehot_values": values, "onehot_categories": np.concatenate(cats).astype(np.int64),
         "onehot_cat_offsets": cat_offsets, "onehot_columns": onehot_columns,
         "tfidf_chars": chars, "tfidf_doc_offsets": doc_offsets,
         "vocab_chars": np.frombuffer(b"".join(vocab), np.uint8),
         "vocab_offsets": np.concatenate([[0], np.cumsum(vocab_lengths)]).astype(np.int64),
         "idf": idf, "tfidf_indptr": t_indptr, "tfidf_indices": t_indices, "tfidf_data": t_data,
         "tfidf_counts": counts},
        meta={"source": f"{CASE} native run.py", "inputs": {"onehot": generated, "tfidf": docs_hashes},
              "onehot": {"rows": rows, "cardinalities": k, "category_range": [0, CATEGORY_HIGH],
                         "native_output": native_output["onehot"],
                         "fit_transform_ms_median": medians["onehot_fit_transform"]},
              "tfidf": tfidf_meta,
              "layout": {"onehot_values": "[rows, 3] int64; column c is cudf DataFrame column c{c}",
                         "onehot_categories": "column c's sorted categories at [offsets[c], offsets[c+1])",
                         "onehot_cat_offsets": "exclusive prefix sum of the cardinalities",
                         "onehot_columns": "cuML output column of (row r, column c) read from its COO entries; "
                                           "= offsets[c] + searchsorted(categories of c, value)",
                         "tfidf_chars / tfidf_doc_offsets": f"document i = chars[o[i]:o[i+1]] (from {DOCS_CASE})",
                         "vocab_chars / vocab_offsets": "term j = output column j, ascending by bytes",
                         "idf": "cuML idf_ (a (1, T) dia_matrix diagonal), flattened",
                         "tfidf_indptr / tfidf_indices / tfidf_data": "cuML CSR, column ids ascending within each row",
                         "tfidf_counts": "raw term counts from the Python tokenizer, aligned to tfidf_indices"}})
    record = {
        "status": "PASS" if passed else "FAIL", "evidence_class": "native_framework_correctness_fixture",
        "api": "cuml.preprocessing.OneHotEncoder() fit_transform; cuml.feature_extraction.text.TfidfVectorizer("
               "norm='l2', smooth_idf=True, sublinear_tf=False) fit_transform",
        "config": cfg, "environment": nc.environment(gpu), "inputs": {"onehot": generated, "tfidf": docs_hashes},
        "parts": {part: "PASS" if all(c.values()) else "FAIL" for part, c in parts.items()},
        "oracle": {"onehot_reference": "numpy searchsorted over each column's sorted categories plus column offsets",
                   "tfidf_reference": "Python byte tokenizer (token_rule) counts; numpy float64 idf and l2-normalized "
                                      "tf*idf cast to the output dtype",
                   "token_rule": TOKEN_RULE, **tfidf_metrics, "native_output": native_output,
                   "checks": checks, "failed_checks": [n for n, ok in checks.items() if not ok]},
        "access": {"onehot_rows": rows, "onehot_values_bytes": int(values.nbytes),
                   "onehot_output_columns": int(cat_offsets[-1]), "tfidf_documents": n_docs,
                   "tfidf_chars_bytes": int(chars.size), "tfidf_tokens": n_tokens, "vocabulary_size": len(vocab),
                   "vocab_bytes": int(vocab_lengths.sum()), "nnz": int(indices.size),
                   "documents_without_tokens": int((row_nnz == 0).sum()), "max_row_nnz": int(row_nnz.max())},
        "phases_ms": ph.phases, "timing": timing,
        "outputs": {"onehot_columns_sha256": nc.sha256_array(onehot_columns), "idf_sha256": nc.sha256_array(idf),
                    "tfidf_data_sha256": nc.sha256_array(t_data)},
    }
    run_dir = nc.write_record(CASE, "native", record)
    print(f"{record['status']} {CASE} median ms " + " ".join(f"{n} {t}" for n, t in medians.items())
          + f" max_rel {tfidf_metrics['max_rel_err']} failed {record['oracle']['failed_checks']}; {run_dir}")
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
