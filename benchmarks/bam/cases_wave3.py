"""Bundle builders of the rest of the catalog (25-31); see bundle.py for the format.

Each builder reads its native runner's exports (data/derived/<case>/) and computes the
bit-exact CPU reference of the BaM kernels (scripts/ref_wave3.py).
"""
import numpy as np

import ref_wave3 as r3
from bundle import Bundle, as_expected, config, der, der_meta, gen, gen_path, outputs, register, small
from cases_wave2 import graph_bundle, text_blob

# --------------------------------------------------------------------- vectors
@register("25_cuvs_ivf_build", ["ivf_build"])
def build_cuvs_ivf_build(case, variant, nq):
    vectors = gen("vectors.npy").astype(np.float32, copy=False)
    centers = der(case, "ivf_centers").astype(np.float32)
    meta = der_meta(case)
    veclen, group = int(meta["veclen"]), int(meta["group_rows"])
    b = Bundle("ivf_build")
    b.store("vectors", vectors.reshape(-1))
    b.inputs = {"centers": centers}
    b.params.update(n_rows=len(vectors), dim=vectors.shape[1], n_lists=len(centers), veclen=veclen, group=group)
    if not small():
        b.expect_files(case, "labels", "list_sizes", "list_offsets", "list_indices", "list_data")
        return b
    labels, sizes, padded, indices, data = r3.ivf_build(vectors, centers, veclen, group)
    b.expected = {"labels": labels, "list_sizes": sizes, "list_offsets": padded, "list_indices": indices,
                  "list_data": data, "cuvs_labels": der(case, "cuvs_labels").astype(np.int64)}
    return b


def ivf_build_extras(got, exp):
    same = got["labels"].astype(np.int64) == exp["cuvs_labels"]
    return {"rows_with_same_list_as_cuvs": int(same.sum()), "rows": int(same.size)}


outputs("ivf_build", {"labels": (np.int32, as_expected), "list_sizes": (np.int64, as_expected),
                      "list_offsets": (np.int64, as_expected), "list_indices": (np.int64, as_expected),
                      "list_data": (np.float32, as_expected)}, ivf_build_extras)


@register("26_cuvs_quantize", ["scalar", "binary"])
def build_cuvs_quantize(case, variant, nq):
    vectors = gen("vectors.npy").astype(np.float32, copy=False)
    b = Bundle("quantize")
    b.store("vectors", vectors.reshape(-1))
    b.params.update(n_rows=len(vectors), dim=vectors.shape[1], mode=variant)
    if variant == "binary":
        threshold = der(case, "binary_threshold").astype(np.float32)
        b.inputs = {"threshold": threshold}
    else:
        qmin, qmax = (float(v) for v in der(case, "scalar_minmax").astype(np.float32))
        fused = bool(der_meta(case)["scalar_fma"])
        scale, offset = r3.quantize_params(qmin, qmax)
        b.params.update(qmin=repr(qmin), qmax=repr(qmax), scale=repr(scale), offset=repr(offset), fused=int(fused))
    if not small():
        b.expect_files(case, "codes", suffix=f"_{variant}")
        return b
    if variant == "binary":
        codes = r3.binary_quantize(vectors, threshold)
        native = der(case, "binary_codes")
    else:
        codes = r3.scalar_quantize(vectors, qmin, qmax, scale, offset, fused).reshape(vectors.shape)
        native = der(case, "scalar_codes")
    if not np.array_equal(codes, native):  # the reference reproduces cuVS's codes bit for bit
        raise ValueError(f"26 {variant} reference differs from cuVS in {int((codes != native).sum())} codes")
    b.expected = {"codes": codes}
    return b


outputs("quantize", lambda params: {"codes": (np.uint8 if params.get("mode") == "binary" else np.int8, as_expected)})


# ----------------------------------------------------------------------- tables
@register("27_cudf_transform_rolling", ["transform", "rolling"])
def build_cudf_transform_rolling(case, variant, nq):
    if variant == "rolling":
        amount = der(case, "amount").astype(np.int64, copy=False)
        window = int(config(case)["window"])
        b = Bundle("rolling")
        b.store("amount", amount)
        b.params.update(n_rows=len(amount), window=window)
        if not small():
            b.expect_files(case, "sum", "min", "max", "mean")
            return b
        ref = r3.rolling(amount, window)
        native = {"sum": "rolling_sum", "min": "rolling_min", "max": "rolling_max", "mean": "rolling_mean"}
    else:
        cols = {n: der(case, n) for n in ("price", "discount", "quantity", "quantity_valid", "ship_ts")}
        if not (0 <= cols["ship_ts"].min() and cols["ship_ts"].max() < 1 << 32):
            raise ValueError("ship_ts outside the kernel's 32-bit day arithmetic")
        b = Bundle("column_transform")
        for name, dtype in (("price", np.float64), ("discount", np.float64), ("quantity", np.int64),
                            ("quantity_valid", np.uint8), ("ship_ts", np.int64)):
            b.store(name, cols[name].astype(dtype, copy=False))
        b.params.update(n_rows=len(cols["price"]))
        if not small():
            b.expect_files(case, "revenue", "qty_filled", "price_f32", "year", "month", "day")
            return b
        ref = r3.column_transform(cols["price"], cols["discount"], cols["quantity"], cols["quantity_valid"],
                                  cols["ship_ts"])
        native = {n: n for n in ref}
    for name, export in native.items():  # the reference equals cuDF's output exactly
        got = der(case, export)
        if not np.array_equal(ref[name], got.astype(ref[name].dtype)):
            raise ValueError(f"27 {variant} reference {name} differs from cuDF")
    b.expected = ref
    return b


outputs("column_transform", {"revenue": (np.float64, as_expected), "qty_filled": (np.int64, as_expected),
                             "price_f32": (np.float32, as_expected), "year": (np.int16, as_expected),
                             "month": (np.int16, as_expected), "day": (np.int16, as_expected)})
outputs("rolling", {"sum": (np.int64, as_expected), "min": (np.int64, as_expected), "max": (np.int64, as_expected),
                    "mean": (np.float64, as_expected)})


# ------------------------------------------------------------------------ graph
@register("28_cugraph_triangle_jaccard", ["triangles", "jaccard"])
def build_cugraph_triangle_jaccard(case, variant, nq):
    if variant == "jaccard":
        b, offsets, indices = graph_bundle(case, "jaccard")
        pairs = der(case, "pairs").astype(np.int64, copy=False)
        b.inputs["pairs"] = pairs.reshape(-1)
        b.params.update(n_pairs=len(pairs))
        if not small():
            b.expect_files(case, "intersections", "jaccard")
            return b
        inter, coef = r3.jaccard(offsets, indices, pairs)
        b.expected = {"intersections": inter, "jaccard": coef, "native_jaccard": der(case, "jaccard")}
        return b
    b, offsets, indices = graph_bundle(case, "triangles")
    if not small():
        b.expect_files(case, "triangles")
        return b
    tri = r3.triangles(offsets, indices)
    if not np.array_equal(tri, der(case, "triangles").astype(np.int64)):
        raise ValueError("28 CPU triangle counts differ from cuGraph")
    b.expected = {"triangles": tri}
    return b


outputs("triangles", {"triangles": (np.int64, as_expected)})
outputs("jaccard", {"intersections": (np.int64, as_expected), "jaccard": (np.float32, as_expected)},
        lambda got, exp: {"pairs_equal_cugraph": int((got["jaccard"] == exp["native_jaccard"]).sum()),
                          "pairs": int(exp["native_jaccard"].size)})


# --------------------------------------------------------------------------- ML
@register("29_cuml_onehot_tfidf", ["onehot", "tfidf"])
def build_cuml_onehot_tfidf(case, variant, nq):
    if variant == "tfidf":
        doc_offsets = der(case, "tfidf_doc_offsets").astype(np.int64, copy=False)
        vchars, voffsets = der(case, "vocab_chars"), der(case, "vocab_offsets").astype(np.int64)
        idf = der(case, "idf").astype(np.float32)
        byte_class, fold = r3.token_tables()
        b = Bundle("tfidf")
        if small():
            chars = der(case, "tfidf_chars")
            b.store("chars", text_blob(chars.tobytes()))
            n_bytes = len(chars)
        else:  # the generator wrote text_blob's words
            b.store("chars", der(case, "tfidf_chars_words"))
            n_bytes = int(der_meta(case)["n_bytes"])
        b.inputs = {"doc_offsets": doc_offsets, "byte_class": byte_class, "fold": fold, "vocab_chars": vchars,
                    "vocab_offsets": voffsets, "idf": idf}
        b.params.update(n_docs=len(doc_offsets) - 1, n_terms=len(voffsets) - 1, n_bytes=n_bytes,
                        n_vchars=len(vchars))
        if not small():  # the CSR buffers hold the (document, term) pairs only
            exp = b.expect_files(case, "indptr", "indices", "counts", "data")
            b.params["max_nnz"] = max(1, len(exp["indices"]))
            return b
        indptr, indices, counts, data = r3.tfidf(chars, doc_offsets, vchars, voffsets, idf)
        for name, got in (("indptr", indptr), ("indices", indices), ("counts", counts)):
            if not np.array_equal(got, der(case, f"tfidf_{name}")):  # the CSR structure equals cuML's
                raise ValueError(f"29 tfidf reference {name} differs from cuML")
        b.expected = {"indptr": indptr, "indices": indices, "counts": counts, "data": data,
                      "native_data": der(case, "tfidf_data").astype(np.float32)}
        return b
    values = der(case, "onehot_values").astype(np.int64, copy=False)
    categories, cat_offsets = der(case, "onehot_categories").astype(np.int64), der(case, "onehot_cat_offsets")
    b = Bundle("onehot")
    b.store("values", values.reshape(-1))
    b.inputs = {"categories": categories, "cat_offsets": cat_offsets.astype(np.int64)}
    b.params.update(n_rows=len(values), n_cols=values.shape[1], n_categories=len(categories))
    if not small():
        b.expect_files(case, "columns")
        return b
    columns = r3.onehot(values, categories, cat_offsets)
    if not np.array_equal(columns, der(case, "onehot_columns")):
        raise ValueError("29 one-hot reference differs from cuML")
    b.expected = {"columns": columns}
    return b


outputs("onehot", {"columns": (np.int64, as_expected)})
outputs("tfidf", {"indptr": (np.int64, as_expected), "indices": (np.int64, as_expected),
                  "counts": (np.int64, as_expected), "data": (np.float32, as_expected)},
        lambda got, exp: {"max_rel_diff_vs_cuml": float(np.max(np.abs(got["data"] - exp["native_data"]) /
                                                               np.abs(exp["native_data"])))})


# ---------------------------------------------------------------------- spatial
@register("30_cuspatial_linestring_trajectory", ["nearest_linestring", "trajectory"])
def build_cuspatial_linestring_trajectory(case, variant, nq):
    if variant == "trajectory":
        ids = der(case, "object_ids").astype(np.int64, copy=False)
        ts = der(case, "timestamps_ms").astype(np.int64, copy=False)
        xs, ys = der(case, "traj_x").astype(np.float64, copy=False), der(case, "traj_y").astype(np.float64, copy=False)
        n_objects = int(ids.max()) + 1
        t_min = int(ts.min())
        if int(ts.max()) - t_min >= 1 << 32:
            raise ValueError("timestamps span more than the 32 key bits")
        b = Bundle("trajectory")
        for name, array in (("object_ids", ids), ("timestamps", ts), ("xs", xs), ("ys", ys)):
            b.store(name, array)
        b.params.update(n_points=len(ids), n_objects=n_objects, t_min=t_min,
                        key_bits=32 + max(1, (n_objects - 1).bit_length()))
        if not small():
            b.expect_files(case, "sorted_order", "offsets", "distance", "speed", suffix="_trajectory")
            return b
        order, offsets, dist, speed = r3.trajectory(ids, ts, xs, ys, n_objects)
        b.expected = {"sorted_order": order, "offsets": offsets, "distance": dist, "speed": speed,
                      "native_order": der(case, "sorted_order"), "native_distance": der(case, "traj_distance"),
                      "native_speed": der(case, "traj_speed")}
        return b
    px, py = der(case, "points_x").astype(np.float64, copy=False), der(case, "points_y").astype(np.float64, copy=False)
    lx, ly, lo = der(case, "ls_x"), der(case, "ls_y"), der(case, "ls_offsets").astype(np.int64)
    b = Bundle("nearest_linestring")
    b.store("points_x", px)
    b.store("points_y", py)
    b.inputs = {"ls_x": lx.astype(np.float64), "ls_y": ly.astype(np.float64), "ls_offsets": lo}
    b.params.update(n_points=len(px), n_linestrings=len(lo) - 1, n_ls_vertices=len(lx))
    if not small():
        b.expect_files(case, "nearest", "distance", suffix="_nearest")
        return b
    nearest, distance = r3.nearest_linestring(px, py, lx, ly, lo)
    b.expected = {"nearest": nearest, "distance": distance, "native_nearest": der(case, "nearest_index"),
                  "native_distance": der(case, "nearest_distance")}
    return b


def rel_err(a, b):
    return float(np.max(np.abs(a - b) / np.maximum(np.abs(b), 1e-300)))


outputs("nearest_linestring", {"nearest": (np.int64, as_expected), "distance": (np.float64, as_expected)},
        lambda got, exp: {"points_same_nearest_as_cuspatial": int((got["nearest"] == exp["native_nearest"]).sum()),
                          "points": int(exp["native_nearest"].size),
                          "max_rel_diff_distance_vs_cuspatial": rel_err(got["distance"], exp["native_distance"])})
outputs("trajectory", {"sorted_order": (np.int64, as_expected), "offsets": (np.int64, as_expected),
                       "distance": (np.float64, as_expected), "speed": (np.float64, as_expected)},
        lambda got, exp: {"order_equal_cuspatial": bool(np.array_equal(got["sorted_order"], exp["native_order"])),
                          "max_rel_diff_distance_vs_cuspatial": rel_err(got["distance"], exp["native_distance"]),
                          "max_rel_diff_speed_vs_cuspatial": rel_err(got["speed"], exp["native_speed"])})


# ------------------------------------------------------------------------ media
@register("31_nvcomp_crc32", ["crc32", "crc32c"])
def build_nvcomp_crc32(case, variant, nq):
    sizes = der(case, "raw_sizes").astype(np.int64, copy=False)
    offsets = np.concatenate([[0], np.cumsum(sizes)[:-1]]).astype(np.int64)
    poly = r3.CRC32_POLY if variant == "crc32" else r3.CRC32C_POLY
    table, x2n = r3.crc_tables(poly)
    b = Bundle("crc32")
    if not small():  # the fixture's chunks repeated, as words
        b.store("blob", der(case, "raw_words"))
        b.inputs = {"offsets": offsets, "sizes": sizes, "table": table, "x2n": x2n}
        b.params.update(n_chunks=len(sizes), poly=poly)
        b.expect_files(case, "crc", suffix=f"_{variant}")
        return b
    raw = gen_path("compression_text.bin").read_bytes()
    b.store("blob", text_blob(raw))
    b.inputs = {"offsets": offsets, "sizes": sizes, "table": table, "x2n": x2n}
    b.params.update(n_chunks=len(sizes), poly=poly)
    crc = np.array([r3.crc32(raw[o:o + n], poly) for o, n in zip(offsets.tolist(), sizes.tolist())], np.uint32)
    if not np.array_equal(crc, der(case, variant).astype(np.uint32)):
        raise ValueError(f"31 {variant} reference differs from nvCOMP")
    b.expected = {"crc": crc}
    return b


outputs("crc32", {"crc": (np.uint32, as_expected)})
