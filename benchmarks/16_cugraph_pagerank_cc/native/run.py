#!/usr/bin/env python3
"""16 native: cuGraph PageRank and connected components on email-Eu-core (undirected) vs CPU float64 references.

PageRank runs on a store_transposed graph with float64 unit weights (the file's weights are all 1.0), so cuGraph
iterates in float64: an unweighted graph iterates in float32, where tol 1e-10 is below the rounding of the L1
change. Both float32 variants are re-run once and recorded as a diagnostic.
"""
import argparse
import sys
import warnings
from pathlib import Path

import numpy as np

CASE_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CASE_DIR.parent / "scripts"))
import graph_inputs as gi  # noqa: E402
import native_common as nc  # noqa: E402

CASE = CASE_DIR.name
CPU_TOL = 1e-14      # CPU power iteration stops at this L1 change
PR_ATOL = 1e-6       # max |cuGraph - CPU| per vertex


def cpu_pagerank(offsets, indices, alpha, tol=CPU_TOL, max_iter=100000):
    """Power iteration in float64 with uniform teleport; the symmetric graph has no dangling vertex."""
    n = offsets.size - 1
    deg = np.diff(offsets)
    if deg.min() == 0:
        raise ValueError("dangling vertex: this oracle has no dangling term")
    src = np.repeat(np.arange(n), deg)
    rank = np.full(n, 1.0 / n)
    for it in range(1, max_iter + 1):
        new = (1.0 - alpha) / n + alpha * np.bincount(indices, weights=(rank / deg)[src], minlength=n)
        diff = float(np.abs(new - rank).sum())
        rank = new
        if diff < tol:
            return rank, it, diff
    raise RuntimeError(f"CPU PageRank did not reach L1 {tol} in {max_iter} iterations")


def cpu_components(n, pairs):
    """Union-find; attaching the larger root keeps every root the smallest vertex ID of its component."""
    parent = list(range(n))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for u, v in pairs.tolist():
        ru, rv = find(u), find(v)
        if ru != rv:
            parent[max(ru, rv)] = min(ru, rv)
    return np.array([find(v) for v in range(n)], dtype=np.int64)


def min_vertex_labels(labels):
    """Relabel a partition (indexed by vertex ID) by the smallest vertex ID of each part."""
    _, part = np.unique(labels, return_inverse=True)
    smallest = np.full(part.max() + 1, labels.size, np.int64)
    np.minimum.at(smallest, part, np.arange(labels.size))
    return smallest[part]


def by_vertex(frame, column, n):
    out = frame.to_pandas().sort_values("vertex")
    return out[column].to_numpy(), bool(np.array_equal(out["vertex"].to_numpy(), np.arange(n)))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--gpu", default="0", help="nvidia-smi index or UUID")
    p.add_argument("--warmup", type=int, default=3)
    p.add_argument("--repeats", type=int, default=20)
    args = p.parse_args()
    gpu = nc.select_gpu(args.gpu)
    import cugraph

    cfg = nc.load_config(CASE_DIR)
    ph = nc.Phases()
    with ph.phase("load_inputs_host"):
        g = gi.email_eu_core()
    offsets, indices, n = g["csr_offsets"], g["csr_indices"], g["csr_offsets"].size - 1
    inputs = {g["source"]["file"]: g["source"]["sha256"]}
    pr_args = {"alpha": cfg["alpha"], "max_iter": cfg["max_iter"], "tol": cfg["tol"]}
    with ph.phase("graph_build_pagerank"):
        g_pr = gi.cugraph_graph(g["pairs"], weight_dtype=np.float64, store_transposed=True)
    with ph.phase("graph_build_cc"):
        g_cc = gi.cugraph_graph(g["pairs"])
    views = {"pagerank": gi.check_cugraph_graph(g_pr, g), "connected_components": gi.check_cugraph_graph(g_cc, g)}

    def pagerank():
        return cugraph.pagerank(g_pr, **pr_args)

    def components():
        return cugraph.connected_components(g_cc)

    with ph.phase("first_pagerank"):
        pagerank()
    with ph.phase("first_connected_components"):
        components()
    timing = {"pagerank": ph.repeat("pagerank", pagerank, args.warmup, args.repeats),
              "connected_components": ph.repeat("connected_components", components, args.warmup, args.repeats)}
    pr_frame, cc_frame = pagerank(), components()
    with ph.phase("d2h"):
        rank, pr_vertices_ok = by_vertex(pr_frame, "pagerank", n)
        labels, cc_vertices_ok = by_vertex(cc_frame, "labels", n)
    rank, labels = rank.astype(np.float64), labels.astype(np.int64)
    cpu_rank, cpu_iters, cpu_l1 = cpu_pagerank(offsets, indices, cfg["alpha"])
    cpu_labels = cpu_components(n, g["pairs"])
    pr_err = float(np.abs(rank - cpu_rank).max())
    same_partition = bool(np.array_equal(min_vertex_labels(labels), cpu_labels))
    components_n = int(np.unique(cpu_labels).size)

    float32_probe = {}  # unweighted graphs make cuGraph iterate in float32
    for transposed in (True, False):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")  # store_transposed=False performance warning
            frame, converged = cugraph.pagerank(gi.cugraph_graph(g["pairs"], store_transposed=transposed),
                                                **pr_args, fail_on_nonconvergence=False)
        r32, _ = by_vertex(frame, "pagerank", n)
        float32_probe[f"store_transposed_{transposed}"] = {
            "dtype": str(r32.dtype), "converged": bool(converged),
            "max_abs_diff_vs_cpu": float(np.abs(r32.astype(np.float64) - cpu_rank).max())}

    checks = {"cugraph_graphs_equal_csr": all(v["ok"] for v in views.values()),
              "all_vertices_returned": pr_vertices_ok and cc_vertices_ok,
              "pagerank_dtype_float64": pr_frame["pagerank"].dtype == np.float64,
              f"pagerank_max_abs_diff_le_{PR_ATOL}": pr_err <= PR_ATOL,
              "components_same_partition_as_union_find": same_partition}
    passed = all(checks.values())
    meta = {"V": int(n), "E_directed": int(indices.size), "cpu_pagerank_iterations": cpu_iters,
            "cpu_pagerank_final_l1": cpu_l1, "component_count": components_n}
    nc.export_derived(
        CASE, {"csr_offsets": offsets, "csr_indices": indices, "pagerank": rank, "cpu_pagerank": cpu_rank,
               "cc_labels": labels, "cpu_cc_min_labels": cpu_labels},
        meta={"source": f"{CASE} native run.py", "inputs": inputs, "graph": g["source"], **meta,
              "alpha": cfg["alpha"], "teleport": "uniform (1 - alpha) / V", "cpu_l1_tol": CPU_TOL,
              "cugraph_pagerank": "float64 unit weights, store_transposed=True, "
                                  f"max_iter {cfg['max_iter']}, tol {cfg['tol']} (L1 change)",
              "pagerank_max_abs_diff": pr_err,
              "layout": "CSR rows strictly ascending (symmetric, no self loops, no dangling vertex); arrays are "
                        "indexed by vertex ID; cc_labels are cuGraph's raw labels, cpu_cc_min_labels the smallest "
                        "vertex ID of each component"})
    record = {
        "status": "PASS" if passed else "FAIL",
        "evidence_class": "native_framework_correctness_fixture",
        "api": "cugraph.pagerank + cugraph.connected_components", "config": cfg,
        "environment": nc.environment(gpu), "inputs": inputs,
        "graph": {**gi.summary(g), "provenance": g["source"], "cugraph_views": views,
                  "pagerank_graph": "float64 unit weights, store_transposed=True",
                  "cc_graph": "unweighted, store_transposed=False"},
        "oracle": {"checks": checks, "pagerank_max_abs_diff": pr_err,
                   "pagerank_sum": float(rank.sum()), "cpu_pagerank_iterations": cpu_iters,
                   "cpu_pagerank_final_l1": cpu_l1, "component_count": components_n,
                   "cugraph_component_count": int(np.unique(labels).size),
                   "float32_unweighted_diagnostic": float32_probe},
        "access": {**meta, "pagerank_edge_reads_per_cpu_iteration": int(indices.size),
                   "csr_bytes": int(offsets.nbytes + indices.nbytes)},
        "phases_ms": ph.phases, "timing": timing,
        "outputs": {"pagerank_sha256": nc.sha256_array(rank), "cc_labels_sha256": nc.sha256_array(labels)},
    }
    run_dir = nc.write_record(CASE, "native", record)
    print(f"{record['status']} {CASE} pagerank {timing['pagerank']['median']} ms (max diff {pr_err:.2e}, CPU "
          f"{cpu_iters} it) cc {timing['connected_components']['median']} ms ({components_n} comp); {run_dir}")
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
