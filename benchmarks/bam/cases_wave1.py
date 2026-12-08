"""Bundle builders of the first ten workloads (01-10); see bundle.py for the format."""
import json

import numpy as np

from bundle import Bundle, config, der, der_dir, gen, gen_path, not_scaled, ref, register, small  # noqa: F401


@register("01_cuvs_refine", ['refine'])
def build_cuvs_refine(case, variant, nq):
    cfg = config(case)
    vectors, queries, cands = gen("vectors.npy"), gen("queries.npy")[:nq], gen("candidate_ids.npy")[:nq]
    b = Bundle("refine")
    b.store("vectors", vectors.astype(np.float32, copy=False))
    b.inputs = {"queries": queries.astype(np.float32), "candidates": cands.astype(np.int64)}
    b.params.update(n_rows=len(vectors), dim=vectors.shape[1], n_queries=len(queries), n_cand=cands.shape[1],
                    k=cfg["k"])
    if not small():
        b.expect_files(case, "ids", "distances")
        return b
    ids, dist = ref.refine(vectors, queries, cands, cfg["k"])
    b.expected = {"ids": ids, "distances": dist, "native_ids": der(case, "native_ids")[:nq],
                  "native_distances": der(case, "native_distances")[:nq]}
    return b


@register("02_cuvs_ivf_flat", ['ivf_flat'])
def build_cuvs_ivf_flat(case, variant, nq):
    cfg = config(case)
    lock = json.loads((der_dir(case) / "export.lock.json").read_text())
    veclen = lock["layout"]["veclen"]
    queries = gen("queries.npy")[:nq]
    centers, offsets, sizes = der(case, "ivf_centers"), der(case, "ivf_list_offsets"), der(case, "ivf_list_sizes")
    data, indices = der(case, "ivf_list_data"), der(case, "ivf_list_indices")
    padded = np.diff(offsets)
    b = Bundle("ivf_flat")
    b.store("list_data", data.astype(np.float32, copy=False))
    b.store("list_indices", indices.astype(np.int64, copy=False))
    b.inputs = {"queries": queries.astype(np.float32), "centers": centers.astype(np.float32),
                "list_offsets": offsets.astype(np.int64), "list_sizes": sizes.astype(np.uint32)}
    b.params.update(n_lists=len(centers), n_probes=cfg["n_probes"], dim=centers.shape[1], n_queries=len(queries),
                    k=cfg["k"], veclen=veclen, padded_rows=int(offsets[-1]),
                    buffer_stride=int(np.sort(padded)[::-1][:cfg["n_probes"]].sum()))
    if not small():
        b.expect_files(case, "ids", "distances", "probes")
        return b
    ids, dist, probes = ref.ivf_flat(queries, centers, offsets, sizes, data, indices, cfg["n_probes"], cfg["k"],
                                     veclen)
    b.expected = {"ids": ids, "distances": dist, "probes": probes, "native_ids": der(case, "native_ids")[:nq],
                  "native_distances": der(case, "native_distances")[:nq], "cpu_probes": der(case, "cpu_probes")[:nq]}
    return b


@register("03_cuvs_cagra", ['graph_search'])
def build_cuvs_cagra(case, variant, nq):
    cfg = config(case)
    vectors, queries, graph = gen("vectors.npy"), gen("queries.npy")[:nq], der(case, "cagra_graph")
    proxy = cfg["proxy"]
    b = Bundle("graph_search")
    b.store("vectors", vectors.astype(np.float32, copy=False))
    b.store("graph", graph.astype(np.uint32, copy=False))
    b.inputs = {"queries": queries.astype(np.float32)}
    b.params.update(n_rows=len(vectors), dim=vectors.shape[1], degree=graph.shape[1], n_queries=len(queries),
                    k=cfg["k"], itopk=proxy["itopk"], n_seeds=proxy["seeds"],
                    max_iterations=proxy["max_iterations"], salt=proxy["salt"])
    if not small():  # the generator ran the proxy search (bam_reference.graph_search)
        b.expect_files(case, "ids", "distances")
        return b
    b.expected = {"ids": der(case, "proxy_ids")[:nq], "distances": der(case, "proxy_distances")[:nq],
                  "native_ids": der(case, "native_ids")[:nq], "truth_ids": gen("ground_truth_ids.npy")[:nq]}
    return b


@register("04_cudf_filter_gather", ['filter_gather'])
def build_cudf_filter_gather(case, variant, nq):
    cfg = config(case)
    payload, pred = gen("fact_payload.npy"), gen("fact_predicate.npy")
    b = Bundle("filter_gather")
    b.store("payload", payload.T.astype(np.int64, copy=False))  # column-major, as libcudf columns
    b.inputs = {"predicate": pred.astype(np.int32, copy=False)}
    b.params.update(n_rows=len(pred), n_cols=payload.shape[1], threshold=cfg["threshold"])
    if small():
        b.expected = {"selected": der(case, "selected_ids"), "columns": der(case, "expected_output")}
    else:  # the output buffers hold the selected rows only
        b.params.update(max_selected=len(b.expect_files(case, "selected", "columns")["selected"]))
    return b


@register("05_cudf_join_gather", ['join_gather'])
def build_cudf_join_gather(case, variant, nq):
    payload, keys = gen("fact_payload.npy"), gen("fact_keys.npy")
    b = Bundle("join_gather")
    b.store("fact_keys", keys.astype(np.int64, copy=False))
    b.store("payload", payload.T.astype(np.int64, copy=False))
    b.inputs = {"dim_keys": gen("dimension_keys.npy").astype(np.int64),
                "dim_values": gen("dimension_values.npy").astype(np.int64)}
    b.params.update(n_fact=len(keys), n_dim=len(b.inputs["dim_keys"]), n_cols=payload.shape[1])
    if small():
        b.expected = {"columns": der(case, "expected_output")}
    else:  # the output buffers hold the joined rows only
        b.params.update(max_out=len(b.expect_files(case, "columns")["columns"]))
    return b


@register("06_cugraph_sample_gather", ['online', 'replay'])
def build_cugraph_sample_gather(case, variant, nq):
    cfg = config(case)
    offsets, indices, feats = der(case, "csr_offsets"), der(case, "csr_indices"), gen("node_features.npy")
    b = Bundle("sample_gather")
    b.store("indices", indices.astype(np.int64, copy=False))
    b.store("features", feats.astype(np.float32, copy=False))
    seeds = np.array(cfg["seed_nodes"], np.int64) if small() else der(case, "seed_nodes").astype(np.int64)
    b.inputs = {"offsets": offsets.astype(np.int64, copy=False), "seeds": seeds}
    b.params.update(n_vertices=len(offsets) - 1, n_edges=len(indices), feat_dim=feats.shape[1],
                    n_seeds=len(seeds), fanouts=",".join(map(str, cfg["fanout"])), salt=cfg["bam_sampler"]["salt"],
                    sample_mode=variant)
    if not small():  # the generator ran the proxy sampler; replay gathers the same nodes
        exp = b.expect_files(case, "nodes", "features", *(["edges"] if variant == "online" else []))
        b.params["max_nodes"] = len(exp["nodes"])
        if variant == "replay":
            b.inputs["replay_nodes"] = np.asarray(exp["nodes"])
            b.params["n_replay"] = len(exp["nodes"])
        return b
    if variant == "replay":
        nodes = der(case, "cugraph_nodes").astype(np.int64)
        b.inputs["replay_nodes"] = nodes
        b.params["n_replay"] = len(nodes)
        b.expected = {"nodes": nodes, "features": der(case, "cugraph_features")}
    else:
        b.expected = {"edges": der(case, "proxy_sample"), "nodes": der(case, "proxy_nodes"),
                      "features": der(case, "proxy_features")}
    return b


@register("07_nvcomp_decompress", ['fixture', 'text'])
def build_nvcomp_decompress(case, variant, nq):
    stem = {"fixture": "compression_input", "text": "compression_text"}[variant]
    b = Bundle("lz4")
    if small():
        blob = (der_dir(case) / f"{stem}.lz4chunks").read_bytes()
        blob += bytes(-len(blob) % 8)
        b.store("blob", np.frombuffer(blob, np.uint64))
    elif variant == "fixture":
        not_scaled("the fixture input is 1 MiB of a repeated 0..255 run (16:1); its decoded output would be 16x the "
                   "storage")
    else:
        b.store("blob", der(case, f"{stem}_lz4_words"))  # the chunks' blob as words, zero padded
    b.inputs = {n: der(case, f"{stem}_{n}").astype(np.int64, copy=False)
                for n in ("comp_offsets", "comp_sizes", "raw_sizes")}
    b.params.update(n_chunks=len(b.inputs["comp_sizes"]))
    if not small():
        b.expected = {"status": np.zeros(len(b.inputs["comp_sizes"]), np.int32)}
        b.expect_files(case, "decoded")
        return b
    b.expected = {"decoded": np.frombuffer(gen_path(f"{stem}.bin").read_bytes(), np.uint8),
                  "status": np.zeros(len(b.inputs["comp_sizes"]), np.int32)}
    return b


@register("08_cuvs_bruteforce_knn", ['knn'])
def build_cuvs_bruteforce_knn(case, variant, nq):
    cfg = config(case)
    vectors, queries = gen("vectors.npy"), gen("queries.npy")[:nq]
    b = Bundle("knn")
    b.store("vectors", vectors.astype(np.float32, copy=False))
    b.inputs = {"queries": queries.astype(np.float32)}
    b.params.update(n_rows=len(vectors), dim=vectors.shape[1], n_queries=len(queries), k=cfg["k"])
    if not small():
        b.expect_files(case, "ids", "distances")
        return b
    ids, dist = ref.knn(vectors, queries, cfg["k"])
    b.expected = {"ids": ids, "distances": dist, "native_ids": der(case, "native_ids")[:nq],
                  "native_distances": der(case, "native_distances")[:nq]}
    return b


@register("09_cudf_groupby_agg", ['groupby'])
def build_cudf_groupby_agg(case, variant, nq):
    keys, payload = gen("fact_keys.npy"), gen("fact_payload.npy")
    b = Bundle("groupby")
    b.store("keys", keys.astype(np.int64, copy=False))
    b.store("values", np.ascontiguousarray(payload[:, 0]).astype(np.int64, copy=False))
    b.params.update(n_rows=len(keys))
    if small():
        b.expected = {"groups": der(case, "expected_output")}
    else:  # the hash table and output hold the distinct keys only
        b.params.update(max_groups=len(b.expect_files(case, "groups")["groups"]))
    return b


@register("10_cuml_kmeans_assign", ['kmeans_assign'])
def build_cuml_kmeans_assign(case, variant, nq):
    features, centroids = gen("vectors.npy"), der(case, "centroids")
    b = Bundle("kmeans_assign")
    b.store("features", features.astype(np.float32, copy=False))
    b.inputs = {"centroids": centroids.astype(np.float32)}
    b.params.update(n_rows=len(features), dim=features.shape[1], n_clusters=len(centroids))
    if not small():
        b.expect_files(case, "labels", "min_distances")
        return b
    labels, best = ref.kmeans_assign(features, centroids)
    b.expected = {"labels": labels, "min_distances": best, "native_labels": der(case, "native_labels")}
    return b

