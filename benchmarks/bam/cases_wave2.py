"""Bundle builders of the workloads added for the full catalog (11-24); see bundle.py for the format.

Each builder reads its native runner's exports (data/derived/<case>/) and computes the
bit-exact CPU reference of the BaM kernels (scripts/ref_wave2.py, scripts/bam_reference.py).
"""
import numpy as np

import ref_wave2 as rw
from bundle import (Bundle, as_expected, column_major, config, der, der_dir, der_meta, gen, gen_path, not_scaled,
                    outputs, ref, register, rows_of, search_extras, small)


def text_blob(data):
    """Bytes as little-endian 8-byte words (zero padded): GIDS storage elements are scalars."""
    data = bytes(data) + bytes(-len(data) % 8)
    return np.frombuffer(data, np.uint64)


# --------------------------------------------------------------------- vectors
@register("11_faiss_ivfpq", ["ivf_pq"])
def build_faiss_ivfpq(case, variant, nq):
    cfg = config(case)
    queries = gen("queries.npy")[:nq].astype(np.float32)
    centroids, pq = der(case, "coarse_centroids"), der(case, "pq_centroids")
    offsets, codes, ids = der(case, "list_offsets"), der(case, "list_codes"), der(case, "list_ids")
    words = np.ascontiguousarray(codes).view(np.uint64).reshape(-1)  # M = 8 one-byte codes per vector
    b = Bundle("ivf_pq")
    b.store("codes", words)
    b.store("ids", ids.astype(np.int64, copy=False))
    b.inputs = {"queries": queries, "centroids": centroids.astype(np.float32),
                "pq_centroids": pq.astype(np.float32), "list_offsets": offsets.astype(np.int64)}
    sizes = np.diff(offsets)
    b.params.update(n_lists=len(centroids), n_probes=cfg["nprobe"], dim=centroids.shape[1], n_queries=len(queries),
                    k=cfg["k"], m=pq.shape[0], buffer_stride=int(np.sort(sizes)[::-1][:cfg["nprobe"]].sum()))
    if not small():
        b.expect_files(case, "ids", "distances", "probes")
        return b
    out_ids, out_d, probes = rw.ivf_pq(queries, centroids, pq, offsets, words, ids, cfg["nprobe"], cfg["k"])
    b.expected = {"ids": out_ids, "distances": out_d, "probes": probes, "native_ids": der(case, "native_ids")[:nq],
                  "truth_ids": gen("ground_truth_ids.npy")[:nq]}
    return b


@register("20_cuml_umap_knn_graph", ["knn_graph"])
def build_umap_knn_graph(case, variant, nq):
    if not small():
        not_scaled("a kNN graph queries every row (n^2 distances); 08's exhaustive scan covers the scaled tiers")
    cfg = config(case)
    x = der(case, "X").astype(np.float32)
    queries = x[:nq]
    b = Bundle("knn")
    b.store("vectors", x)
    b.inputs = {"queries": queries}
    b.params.update(n_rows=len(x), dim=x.shape[1], n_queries=len(queries), k=cfg["n_neighbors"])
    ids, dist = ref.knn(x, queries, cfg["n_neighbors"])
    b.expected = {"ids": ids, "distances": dist, "native_ids": der(case, "knn_ids")[:nq]}
    return b


outputs("ivf_pq", {"ids": (np.int64, as_expected), "distances": (np.float32, as_expected),
                   "probes": (np.uint32, as_expected)}, search_extras)


# ----------------------------------------------------------------------- tables
@register("12_cudf_sort", ["sort_gather"])
def build_cudf_sort(case, variant, nq):
    keys = gen("fact_keys.npy").astype(np.int64, copy=False)
    payload = gen("fact_payload.npy").astype(np.int64, copy=False)
    b = Bundle("sort_gather")
    b.store("keys", keys)
    b.store("payload", payload.T)
    b.params.update(n_rows=len(keys), n_cols=payload.shape[1], key_bits=max(1, int(keys.max()).bit_length()))
    if not small():
        b.expect_files(case, "columns")
        return b
    order = np.lexsort((np.arange(len(keys)), keys))
    expected = np.column_stack([order, keys[order], payload[order]]).astype(np.int64)
    native = der(case, "expected_output")
    if not np.array_equal(expected, native):
        raise RuntimeError("numpy stable sort differs from the cuDF export")
    b.expected = {"columns": expected}
    return b


@register("13_cudf_strings", ["strings_match"])
def build_cudf_strings(case, variant, nq):
    cfg = config(case)
    offsets = der(case, "offsets").astype(np.int64, copy=False)
    cpat, fpat = cfg["contains_pattern"].encode(), cfg["find_pattern"].encode()
    b = Bundle("strings_match")
    if small():
        chars = der(case, "chars").astype(np.uint8)
        b.store("chars", text_blob(chars.tobytes()))
    else:
        b.store("chars", der(case, "chars_words"))  # the generator wrote text_blob's words
    b.inputs = {"offsets": offsets, "contains_pattern": np.frombuffer(cpat, np.uint8),
                "find_pattern": np.frombuffer(fpat, np.uint8)}
    b.params.update(n_rows=len(offsets) - 1, contains_len=len(cpat), find_len=len(fpat))
    if not small():
        b.expect_files(case, "contains", "find", "lengths")
        return b
    rows = [chars[offsets[i]:offsets[i + 1]].tobytes() for i in range(len(offsets) - 1)]
    b.expected = {"contains": np.array([cpat in r for r in rows], np.uint8),
                  "find": np.array([r.find(fpat) for r in rows], np.int32),
                  "lengths": np.array([len(r) for r in rows], np.int32)}
    for name, exported in (("contains", "expected_contains"), ("find", "expected_find"), ("lengths", "expected_len")):
        if not np.array_equal(b.expected[name], der(case, exported).astype(b.expected[name].dtype)):
            raise RuntimeError(f"Python {name} differs from the cuDF export")
    return b


@register("14_cudf_csv_decode", ["csv_decode"])
def build_cudf_csv(case, variant, nq):
    meta = der_meta(case)
    b = Bundle("csv_decode")
    if not small():  # the generator wrote text_blob's words; header + one line per row
        b.store("csv", der(case, "csv_words"))
        b.params.update(n_bytes=meta["n_bytes"], header_bytes=meta["header_bytes"], n_cols=meta["n_cols"],
                        max_rows=meta["n_rows"] + 1)
        b.expected = {"parse_errors": np.zeros(1, np.int32)}
        b.expect_files(case, "columns")
        return b
    text = (der_dir(case) / "table.csv").read_bytes()
    expected = der(case, "expected_columns").astype(np.int64)
    b.store("csv", text_blob(text))
    b.params.update(n_bytes=len(text), header_bytes=meta["header_bytes"], n_cols=expected.shape[1],
                    max_rows=text.count(b"\n"))
    b.expected = {"columns": expected, "parse_errors": np.zeros(1, np.int32)}
    return b


def build_q1(case, partitions):
    cfg = config(case)
    lineitem = der(case, "lineitem").astype(np.int64, copy=False)
    if not small():  # lineitem is column-major there: .T is contiguous
        b = Bundle("q1_query")
        b.store("lineitem", lineitem.T)
        b.params.update(n_rows=len(lineitem), partitions=partitions, shipdate_cutoff=cfg["shipdate_cutoff"])
        b.expect_files(case, "groups")
        return b
    expected = der(case, "expected").astype(np.int64)
    qty, price, disc, tax, rf, ls, ship = lineitem.T
    keep = ship <= cfg["shipdate_cutoff"]
    rows = []
    for g in range(6):
        sel = keep & (rf * 2 + ls == g)
        if sel.any():
            dp = price[sel] * (100 - disc[sel])
            rows.append([g // 2, g % 2, qty[sel].sum(), price[sel].sum(), dp.sum(), (dp * (100 + tax[sel])).sum(),
                         sel.sum()])
    if not np.array_equal(np.array(rows, np.int64), expected):
        raise RuntimeError("numpy Q1 differs from the engines' export")
    b = Bundle("q1_query")
    b.store("lineitem", lineitem.T)
    b.params.update(n_rows=len(lineitem), partitions=partitions, shipdate_cutoff=cfg["shipdate_cutoff"])
    b.expected = {"groups": expected}
    return b


@register("22_dataframe_query", ["single", "partitioned"])
def build_dataframe_query(case, variant, nq):
    return build_q1(case, 1 if variant == "single" else config(case)["dask_partitions"])


outputs("sort_gather", {"columns": (np.int64, column_major)})
outputs("strings_match", {"contains": (np.uint8, as_expected), "find": (np.int32, as_expected),
                          "lengths": (np.int32, as_expected)})
outputs("csv_decode", {"columns": (np.int64, column_major), "parse_errors": (np.int32, as_expected)})
outputs("q1_query", {"groups": (np.int64, rows_of(7))})


# ------------------------------------------------------------------------ graph
def graph_bundle(case, workload):
    offsets = der(case, "csr_offsets").astype(np.int64, copy=False)
    indices = der(case, "csr_indices").astype(np.int64, copy=False)
    b = Bundle(workload)
    b.store("indices", indices)
    b.inputs = {"offsets": offsets}
    b.params.update(n_vertices=len(offsets) - 1, n_edges=len(indices))
    return b, offsets, indices


@register("15_cugraph_bfs", ["bfs"])
def build_cugraph_bfs(case, variant, nq):
    b, _, _ = graph_bundle(case, "bfs")
    b.params.update(source=config(case)["source"])
    if small():
        b.expected = {"distances": der(case, "bfs_distances").astype(np.int32)}
    else:
        b.expect_files(case, "distances")
    return b


@register("16_cugraph_pagerank_cc", ["pagerank", "components"])
def build_cugraph_pagerank_cc(case, variant, nq):
    cfg = config(case)
    b, offsets, indices = graph_bundle(case, variant)
    if variant == "pagerank":
        iterations = cfg.get("bam_iterations", 100)
        b.params.update(iterations=iterations, alpha=repr(float(cfg["alpha"])))
        if not small():
            b.expect_files(case, "rank")
            return b
        b.expected = {"rank": rw.pagerank(offsets, indices, float(cfg["alpha"]), iterations),
                      "native_rank": der(case, "pagerank").astype(np.float64)}
    elif small():
        b.expected = {"labels": der(case, "cpu_cc_min_labels").astype(np.int64)}
    else:
        b.expect_files(case, "labels")
    return b


LOUVAIN_THRESHOLD = 1e-7  # cuGraph louvain's default threshold


@register("17_cugraph_louvain_modularity", ["louvain", "leiden", "louvain_level0"])
def build_cugraph_modularity(case, variant, nq):
    if variant == "louvain_level0":
        b, offsets, indices = graph_bundle(case, "louvain_level0")
        # cuGraph's min vertex-move gain, max(threshold / V, 1e-15), in the kernel's units of 2 / W^2
        min_gain = max(LOUVAIN_THRESHOLD / (len(offsets) - 1), 1e-15) * len(indices) ** 2 / 2
        max_sweeps = int(config(case).get("max_sweeps", 1000))  # the scaled tiers stop after a few sweeps
        b.params.update(threshold=repr(LOUVAIN_THRESHOLD), min_gain=repr(min_gain), max_sweeps=max_sweeps)
        if not small():
            b.expect_files(case, "clusters", "modularity_trace")
            return b
        clusters, trace = rw.louvain_level0(offsets, indices, LOUVAIN_THRESHOLD, min_gain, max_sweeps)
        b.expected = {"clusters": clusters, "modularity_trace": trace,
                      "native_modularity": np.array([der_meta(case)["louvain_modularity"]])}
        return b
    b, offsets, indices = graph_bundle(case, "modularity")
    parts = der(case, f"{variant}_parts").astype(np.int32, copy=False)
    n_parts = int(parts.max()) + 1
    b.inputs["parts"] = parts
    b.params.update(n_parts=n_parts)
    if not small():
        b.expect_files(case, "intra2", "degree", "modularity", suffix=f"_{variant}")
        return b
    intra2, degree, q = rw.modularity(offsets, indices, parts, n_parts)
    b.expected = {"intra2": intra2, "degree": degree, "modularity": np.array([q]),
                  "native_modularity": np.array([der_meta(case)[f"{variant}_modularity"]])}
    return b


outputs("bfs", {"distances": (np.int32, as_expected)})
outputs("pagerank", {"rank": (np.float64, as_expected)},
        lambda got, exp: {"max_abs_diff_vs_cugraph": float(np.abs(got["rank"] - exp["native_rank"]).max())})
outputs("components", {"labels": (np.int64, as_expected)})
outputs("louvain_level0", {"clusters": (np.int32, as_expected), "modularity_trace": (np.float64, as_expected)},
        lambda got, exp: {"level0_modularity": float(got["modularity_trace"][-1]),
                          "level0_sweeps": int(len(got["modularity_trace"]) - 1),
                          "level0_communities": int(len(np.unique(got["clusters"]))),
                          "cugraph_louvain_modularity": float(exp["native_modularity"][0])})
outputs("modularity", {"intra2": (np.int64, as_expected), "degree": (np.int64, as_expected),
                       "modularity": (np.float64, as_expected)},
        lambda got, exp: {"abs_diff_vs_cugraph": float(abs(got["modularity"][0] - exp["native_modularity"][0]))})


# --------------------------------------------------------------------------- ML
def same_partition(a, b):
    """Equal up to relabeling, with noise (-1) kept as noise."""
    a, b = np.asarray(a), np.asarray(b)
    if ((a < 0) != (b < 0)).any():
        return False
    pairs = set(zip(a[a >= 0].tolist(), b[b >= 0].tolist()))
    return len(pairs) == len({p[0] for p in pairs}) == len({p[1] for p in pairs})


@register("18_cuml_dbscan", ["dbscan"])
def build_cuml_dbscan(case, variant, nq):
    if not small():
        not_scaled("the neighbor search tests every pair of points (n^2); the points stay far below the cache")
    cfg = config(case)
    points = der(case, "points").astype(np.float32)
    eps2 = np.float32(cfg["eps"]) * np.float32(cfg["eps"])
    labels, core = rw.dbscan(points, eps2, cfg["min_samples"])
    near = ((points[:, None, 0] - points[None, :, 0]) ** 2 + (points[:, None, 1] - points[None, :, 1]) ** 2) <= eps2
    b = Bundle("dbscan")
    b.store("points", points.reshape(-1))
    b.params.update(n_points=len(points), min_samples=cfg["min_samples"], eps2=repr(float(eps2)),
                    max_adjacency=int(near.sum()))
    b.expected = {"labels": labels, "core": core, "native_labels": der(case, "cuml_labels").astype(np.int64)}
    return b


@register("19_cuml_pca_scaler", ["scaler", "pca"])
def build_cuml_pca_scaler(case, variant, nq):
    x = der(case, "X").astype(np.float32, copy=False)
    if not small() and variant == "pca":  # pca's per-chunk covariance partials cap it at a prefix of X
        x = x[:int(config(case).get("pca_rows", len(x)))]
    chunk = 64
    b = Bundle("scaler_pca")
    b.store("x", x.reshape(-1))
    b.params.update(rows=x.shape[0], dim=x.shape[1], chunk=chunk, stat=variant)
    if not small():
        b.expect_files(case, *(("mean", "scale", "scaled") if variant == "scaler" else ("mean", "covariance")),
                       suffix=f"_{variant}")
        return b
    mean, scale, scaled = rw.column_stats(x, chunk)
    if variant == "scaler":
        b.expected = {"mean": mean, "scale": scale, "scaled": scaled, "native_scaled": der(case, "scaler_out"),
                      "native_scale": der(case, "scaler_scale")}
    else:
        b.expected = {"mean": mean, "covariance": rw.covariance(x, chunk, mean),
                      "native_variance": der(case, "pca_explained_variance"),
                      "native_components": der(case, "pca_components")}
    return b


def scaler_pca_extras(got, exp):
    if "covariance" in got:
        values, vectors = np.linalg.eigh(got["covariance"])
        top = values[::-1][:len(exp["native_variance"])]
        comps = vectors[:, ::-1][:, :len(top)].T
        cos = np.abs(np.sum(comps * exp["native_components"], axis=1)) / np.linalg.norm(exp["native_components"], axis=1)
        return {"max_rel_err_explained_variance_vs_cuml": float(np.abs(top / exp["native_variance"] - 1).max()),
                "min_abs_cos_components_vs_cuml": float(cos.min())}
    return {"max_abs_diff_scaled_vs_cuml": float(np.abs(got["scaled"] - exp["native_scaled"]).max()),
            "max_rel_diff_scale_vs_cuml": float(np.abs(got["scale"] / exp["native_scale"] - 1).max())}


outputs("dbscan", {"labels": (np.int64, as_expected), "core": (np.uint8, as_expected)},
        lambda got, exp: {"same_partition_as_cuml": same_partition(got["labels"], exp["native_labels"])})
outputs("scaler_pca", lambda params: {"mean": (np.float64, as_expected),
                                      **({"covariance": (np.float64, lambda v, w: v.reshape(w.shape))}
                                         if params.get("stat") == "pca" else
                                         {"scale": (np.float64, as_expected),
                                          "scaled": (np.float32, lambda v, w: v.reshape(w.shape))})},
        scaler_pca_extras)


# --------------------------------------------------------------- spatial, media
GRID = 32  # grid_join / grid_build: cells per axis over the points' bounding box


def grid_axis(v, lo, hi, grid):
    """k_media grid_axis: ((v - lo) / (hi - lo) * grid) truncated, clamped to [0, grid - 1]."""
    return np.clip(((np.asarray(v, np.float64) - lo) / (hi - lo) * grid).astype(np.int64), 0, grid - 1)


def morton2(cx, cy):
    """Interleaved bits (x in even, y in odd positions): the quadtree's leaf (z) order."""
    cx, cy, key = np.asarray(cx, np.int64), np.asarray(cy, np.int64), 0
    for b in range(31):
        key = key | ((cx >> b) & 1) << (2 * b) | ((cy >> b) & 1) << (2 * b + 1)
    return key


def grid_index(px, py, grid):
    """Points sorted stably by Morton cell key, CSR offsets per key, and the grid bounds."""
    bounds = (px.min(), py.min(), px.max(), py.max())
    keys = morton2(grid_axis(px, bounds[0], bounds[2], grid), grid_axis(py, bounds[1], bounds[3], grid))
    order = np.argsort(keys, kind="stable")
    offsets = np.searchsorted(keys[order], np.arange(grid * grid + 1), side="left").astype(np.int64)
    return order, offsets, bounds


def grid_items(bboxes, bounds, grid):
    """(polygon, cell key) pairs for every cell a polygon's bounding box overlaps."""
    x0, y0, x1, y1 = bounds
    items = []
    for p, (bx0, by0, bx1, by1) in enumerate(bboxes):
        cx0, cx1 = grid_axis([bx0, bx1], x0, x1, grid).tolist()
        cy0, cy1 = grid_axis([by0, by1], y0, y1, grid).tolist()
        items += [(p, int(morton2(cx, cy))) for cy in range(cy0, cy1 + 1) for cx in range(cx0, cx1 + 1)]
    return np.array(items, np.int64)


@register("21_cuspatial_pip_join", ["pip_join", "grid_join", "grid_build"])
def build_cuspatial_pip(case, variant, nq):
    if not small():
        return build_cuspatial_grid_scaled(case, variant)
    rx, ry = der(case, "ring_x"), der(case, "ring_y")
    offsets, bboxes = der(case, "poly_offsets").astype(np.int64), der(case, "bboxes").astype(np.float64)
    px, py = der(case, "points_x").astype(np.float64), der(case, "points_y").astype(np.float64)
    pairs = rw.pip_pairs(rx, ry, offsets, bboxes, px, py)
    if not np.array_equal(pairs, der(case, "expected_pairs")):
        raise RuntimeError("CPU crossing test differs from the cuSpatial export")
    rings = {"ring_x": rx.astype(np.float64), "ring_y": ry.astype(np.float64), "poly_offsets": offsets,
             "bboxes": bboxes}
    if variant in ("grid_join", "grid_build"):
        order, cell_offsets, bounds = grid_index(px, py, GRID)
        items = grid_items(bboxes, bounds, GRID)
        b = Bundle(variant)
        b.params.update(n_points=len(px), n_polygons=len(bboxes), n_items=len(items), n_cells=GRID * GRID,
                        ring_len=len(rx), max_pairs=max(1, len(pairs)))
        b.expected = {"pairs": pairs}
        if variant == "grid_join":  # index built on the host, sorted points in storage
            b.store("sorted_x", px[order])
            b.store("sorted_y", py[order])
            b.inputs = {"sorted_index": order.astype(np.int64), "cell_offsets": cell_offsets,
                        "items": items.reshape(-1), **rings}
            return b
        b.store("points_x", px)  # index built on the GPU from the points in storage
        b.store("points_y", py)
        b.inputs = {"items": items.reshape(-1), **rings}
        b.params.update(grid=GRID, x0=repr(float(bounds[0])), y0=repr(float(bounds[1])), x1=repr(float(bounds[2])),
                        y1=repr(float(bounds[3])))
        b.expected.update(index=order.astype(np.int64), cell_offsets=cell_offsets)
        return b
    b = Bundle("pip_join")
    b.store("ring_x", rx.astype(np.float64))
    b.store("ring_y", ry.astype(np.float64))
    b.inputs = {"poly_offsets": offsets, "bboxes": bboxes, "points_x": px, "points_y": py}
    b.params.update(n_points=len(px), n_polygons=len(bboxes), max_pairs=max(1, len(pairs)))
    b.expected = {"pairs": pairs}
    return b


def build_cuspatial_grid_scaled(case, variant):
    """The scaled tiers: the generator built the grid index (Morton cell order, cell offsets, (polygon, cell)
    items) and the reference pairs; the points are uniform over a square, so the grid is finer (config grid)."""
    if variant == "pip_join":
        not_scaled("every point tests every polygon's bounding box (points x polygons); grid_join and grid_build "
                   "cover the scaled tiers")
    meta = der_meta(case)
    grid = int(config(case)["grid"])
    rx, ry = der(case, "ring_x").astype(np.float64, copy=False), der(case, "ring_y").astype(np.float64, copy=False)
    bboxes = der(case, "bboxes").astype(np.float64, copy=False)
    rings = {"ring_x": rx, "ring_y": ry, "poly_offsets": der(case, "poly_offsets").astype(np.int64, copy=False),
             "bboxes": bboxes}
    items = der(case, "grid_items").astype(np.int64, copy=False)
    b = Bundle(variant)
    pairs = b.expect_files(case, "pairs")["pairs"]
    b.params.update(n_points=meta["n_points"], n_polygons=len(bboxes), n_items=len(items), n_cells=grid * grid,
                    ring_len=len(rx), max_pairs=max(1, len(pairs)))
    if variant == "grid_join":  # index built on the host, sorted points in storage
        b.store("sorted_x", der(case, "sorted_x"))
        b.store("sorted_y", der(case, "sorted_y"))
        b.inputs = {"sorted_index": der(case, "expected_index"), "cell_offsets": der(case, "expected_cell_offsets"),
                    "items": items.reshape(-1), **rings}
        return b
    b.store("points_x", der(case, "points_x"))
    b.store("points_y", der(case, "points_y"))
    b.inputs = {"items": items.reshape(-1), **rings}
    x0, y0, x1, y1 = meta["bounds"]
    b.params.update(grid=grid, x0=repr(float(x0)), y0=repr(float(y0)), x1=repr(float(x1)), y1=repr(float(y1)))
    b.expect_files(case, "index", "cell_offsets")
    return b


@register("23_nvcomp_codecs", ["snappy_decode", "lz4_encode"])
def build_nvcomp_codecs(case, variant, nq):
    if not small():  # the fixture's chunks repeated (each variant to its own size): blobs and references
        if variant == "snappy_decode":
            raw_sizes = der(case, "snappy_raw_sizes").astype(np.int64, copy=False)
            b = Bundle("snappy")
            b.store("blob", der(case, "snappy_words"))
            b.inputs = {"comp_offsets": der(case, "snappy_comp_offsets").astype(np.int64, copy=False),
                        "comp_sizes": der(case, "snappy_comp_sizes").astype(np.int64, copy=False),
                        "raw_sizes": raw_sizes}
            b.params.update(n_chunks=len(raw_sizes))
            b.expected = {"status": np.zeros(len(raw_sizes), np.int32)}
            b.expect_files(case, "decoded")
            return b
        raw_sizes = der(case, "raw_sizes").astype(np.int64, copy=False)
        b = Bundle("lz4_encode")
        b.store("raw", der(case, "raw_words"))
        b.inputs = {"raw_sizes": raw_sizes}
        b.params.update(n_chunks=len(raw_sizes))
        b.expect_files(case, "compressed", "compressed_sizes")
        return b
    raw = gen_path("compression_text.bin").read_bytes()
    raw_sizes = der(case, "raw_sizes").astype(np.int64)
    if variant == "snappy_decode":
        blob = (der_dir(case) / "compression_text.snappychunks").read_bytes()
        b = Bundle("snappy")
        b.store("blob", text_blob(blob))
        b.inputs = {"comp_offsets": der(case, "snappy_comp_offsets").astype(np.int64),
                    "comp_sizes": der(case, "snappy_comp_sizes").astype(np.int64), "raw_sizes": raw_sizes}
        b.params.update(n_chunks=len(raw_sizes))
        b.expected = {"decoded": np.frombuffer(raw, np.uint8), "status": np.zeros(len(raw_sizes), np.int32)}
        return b
    starts = np.concatenate([[0], np.cumsum(raw_sizes)[:-1]])
    chunks = [raw[s:s + n] for s, n in zip(starts.tolist(), raw_sizes.tolist())]
    compressed = [rw.lz4_compress(c) for c in chunks]
    if any(ref.lz4_block_decode(z, len(c)) != c for z, c in zip(compressed, chunks)):
        raise RuntimeError("reference LZ4 encoder does not round-trip")
    b = Bundle("lz4_encode")
    b.store("raw", text_blob(raw))
    b.inputs = {"raw_sizes": raw_sizes}
    b.params.update(n_chunks=len(raw_sizes))
    b.expected = {"compressed": np.frombuffer(b"".join(compressed), np.uint8),
                  "compressed_sizes": np.array([len(z) for z in compressed], np.int64),
                  "nvcomp_lz4_sizes": der(case, "lz4_comp_sizes").astype(np.int64)}
    return b


@register("24_dali_resize_normalize", ["resize_normalize"])
def build_dali_resize(case, variant, nq):
    cfg = config(case)
    meta = der_meta(case)
    images = der(case, "images")
    oh, ow = cfg["resize"]
    ch, cw = cfg["crop"]
    y0, x0 = int(meta["crop_y0"]), int(meta["crop_x0"])
    inv_std, shift = rw.dali_norm_params(cfg["mean"], cfg["std"])
    if not small():
        b = Bundle("resize_normalize")
        b.store("images", images.reshape(-1))
        b.inputs = {"inv_std": inv_std, "shift": shift}
        b.params.update(n_images=images.shape[0], height=images.shape[1], width=images.shape[2], resize_h=oh,
                        resize_w=ow, crop_h=ch, crop_w=cw, crop_y0=y0, crop_x0=x0)
        b.expect_files(case, "resized", "normalized")
        return b
    resized, normalized = rw.resize_normalize(images, oh, ow, ch, cw, y0, x0, inv_std, shift)
    for name, ours, dali in (("resized", resized, der(case, "dali_resized")),
                             ("normalized", normalized, der(case, "dali_out"))):
        if not np.array_equal(ours, dali):  # the reference reproduces DALI's arithmetic bit for bit
            raise ValueError(f"24 reference {name} differs from DALI's output in {int((ours != dali).sum())} values")
    b = Bundle("resize_normalize")
    b.store("images", images.reshape(-1))
    b.inputs = {"inv_std": inv_std, "shift": shift}
    b.params.update(n_images=images.shape[0], height=images.shape[1], width=images.shape[2], resize_h=oh,
                    resize_w=ow, crop_h=ch, crop_w=cw, crop_y0=y0, crop_x0=x0)
    b.expected = {"resized": resized, "normalized": normalized, "dali_resized": der(case, "dali_resized"),
                  "dali_out": der(case, "dali_out")}
    return b


outputs("pip_join", {"pairs": (np.int64, rows_of(2))})
def pair_rows(v, want):
    """(point, polygon) rows in the CPU reference's order: the grid join emits them per (polygon, cell) item."""
    rows = v.reshape(-1, 2)
    return rows[np.lexsort((rows[:, 1], rows[:, 0]))]


outputs("grid_join", {"pairs": (np.int64, pair_rows)})
outputs("grid_build", {"pairs": (np.int64, pair_rows), "index": (np.int64, as_expected),
                       "cell_offsets": (np.int64, as_expected)})
outputs("snappy", {"decoded": (np.uint8, as_expected), "status": (np.int32, as_expected)})
outputs("lz4_encode", {"compressed": (np.uint8, as_expected), "compressed_sizes": (np.int64, as_expected)},
        lambda got, exp: {"bam_compressed_bytes": int(got["compressed_sizes"].sum()),
                          "nvcomp_lz4_compressed_bytes": int(exp["nvcomp_lz4_sizes"].sum())})
outputs("resize_normalize", {"resized": (np.uint8, lambda v, w: v.reshape(w.shape)),
                             "normalized": (np.float32, lambda v, w: v.reshape(w.shape))},
        lambda got, exp: {"max_abs_diff_resized_vs_dali": int(np.abs(got["resized"].astype(int) -
                                                                      exp["dali_resized"].astype(int)).max()),
                          "max_abs_diff_normalized_vs_dali": float(np.abs(got["normalized"] - exp["dali_out"]).max())})
