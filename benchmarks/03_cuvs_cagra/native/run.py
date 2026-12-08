#!/usr/bin/env python3
"""03 native: cuVS CAGRA build + search; exports the graph and the CPU result of the BaM proxy."""
import argparse
import sys
from pathlib import Path

import numpy as np

CASE_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CASE_DIR.parent / "scripts"))
import bam_reference as ref  # noqa: E402
import native_common as nc  # noqa: E402

CASE = CASE_DIR.name
INPUTS = ["vectors.npy", "queries.npy", "ground_truth_ids.npy", "ground_truth_distances.npy"]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--gpu", default="0", help="nvidia-smi index or UUID")
    p.add_argument("--warmup", type=int, default=3)
    p.add_argument("--repeats", type=int, default=20)
    args = p.parse_args()
    gpu = nc.select_gpu(args.gpu)
    import cupy as cp
    from cuvs.neighbors import cagra

    cfg = nc.load_config(CASE_DIR)
    k, proxy = cfg["k"], cfg["proxy"]
    ph = nc.Phases()
    with ph.phase("load_inputs_host"):
        vectors, queries, truth_ids, truth_dist = (nc.load_input(n) for n in INPUTS)
    with ph.phase("h2d"):
        d_vectors, d_queries = cp.asarray(vectors), cp.asarray(queries)
    build_params = cagra.IndexParams(metric="sqeuclidean", graph_degree=cfg["graph_degree"],
                                     intermediate_graph_degree=cfg["intermediate_graph_degree"])
    with ph.phase("index_build"):
        index = cagra.build(build_params, d_vectors)
    search_params = cagra.SearchParams(itopk_size=cfg["itopk_size"])

    def run():
        return cagra.search(search_params, index, d_queries, k)

    with ph.phase("first_search"):
        run()
    timing = ph.repeat("search", run, args.warmup, args.repeats)
    distances, ids = run()
    with ph.phase("d2h"):
        ids, distances = cp.asarray(ids).get().astype(np.int64), cp.asarray(distances).get()
        graph = cp.asarray(index.graph).get()
        dataset = cp.asarray(index.dataset).get()[:, :vectors.shape[1]]

    valid_ids = bool(((ids >= 0) & (ids < len(vectors))).all())
    unique_rows = all(len(set(r)) == len(r) for r in ids.tolist())
    recomputed = ((queries[:, None, :].astype(np.float64) - vectors[ids]) ** 2).sum(axis=2)
    dist_ok = bool(np.allclose(recomputed, distances, rtol=1e-4, atol=1e-4))
    recall = nc.recall(ids, truth_ids)
    graph_ok = bool(graph.shape == (len(vectors), cfg["graph_degree"]) and (graph < len(vectors)).all())
    with ph.phase("cpu_proxy_reference"):
        proxy_ids, proxy_dist, proxy_stats = ref.graph_search(
            vectors, graph, queries, k, proxy["itopk"], proxy["seeds"], proxy["max_iterations"], proxy["salt"])
    proxy_recall = nc.recall(proxy_ids, truth_ids)
    passed = (valid_ids and unique_rows and dist_ok and graph_ok and np.array_equal(dataset, vectors)
              and recall >= cfg["min_recall"] and proxy_recall >= cfg["min_recall"])

    nc.export_derived(
        CASE, {"cagra_graph": graph, "native_ids": ids, "native_distances": distances,
               "proxy_ids": proxy_ids, "proxy_distances": proxy_dist},
        meta={"source": f"{CASE} native run.py", "inputs": nc.input_hashes(INPUTS), "proxy": proxy,
              "proxy_note": "proxy_ids/proxy_distances come from scripts/bam_reference.graph_search on this graph"})
    evals = np.array(proxy_stats["distance_evaluations"])
    record = {
        "status": "PASS" if passed else "FAIL",
        "evidence_class": "native_framework_correctness_fixture",
        "api": "cuvs.neighbors.cagra.build / search", "config": cfg, "environment": nc.environment(gpu),
        "inputs": nc.input_hashes(INPUTS),
        "index": {"graph_shape": list(graph.shape), "graph_dtype": str(graph.dtype),
                  "graph_sha256": nc.sha256_array(graph), "dataset_matches_input": bool(np.array_equal(dataset, vectors))},
        "oracle": {"recall_at_k": recall, "ids_valid": valid_ids, "ids_unique_per_row": unique_rows,
                   "returned_distances_match_recomputed": dist_ok},
        "bam_proxy_reference": {"recall_at_k": proxy_recall,
                                "iterations_mean": float(np.mean(proxy_stats["iterations"])),
                                "distance_evaluations_mean": float(evals.mean()),
                                "vector_rows_read": int(evals.sum()),
                                "graph_rows_read": int(sum(proxy_stats["graph_rows_read"])),
                                "same_top_k_as_cagra_rows": int(sum(set(a) == set(b) for a, b in
                                                                    zip(proxy_ids.tolist(), ids.tolist())))},
        "phases_ms": ph.phases, "timing": timing,
        "outputs": {"ids_sha256": nc.sha256_array(ids), "proxy_ids_sha256": nc.sha256_array(proxy_ids)},
    }
    run_dir = nc.write_record(CASE, "native", record)
    print(f"{record['status']} {CASE} search median {timing['median']} ms recall {recall:.4f} "
          f"proxy recall {proxy_recall:.4f}; {run_dir}")
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
