#!/usr/bin/env python3
"""15 native: cuGraph BFS from one source on email-Eu-core (undirected), checked against a CPU BFS on the CSR."""
import argparse
import sys
from pathlib import Path

import numpy as np

CASE_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CASE_DIR.parent / "scripts"))
import graph_inputs as gi  # noqa: E402
import native_common as nc  # noqa: E402

CASE = CASE_DIR.name
UNREACHED = np.iinfo(np.int32).max  # cuGraph distance of an unreachable vertex (int32 vertex_t max)


def cpu_bfs(offsets, indices, source):
    """Level-synchronous BFS on the CSR; -1 marks unreachable vertices."""
    dist = np.full(offsets.size - 1, -1, np.int32)
    dist[source], frontier, level = 0, np.array([source]), 0
    while frontier.size:
        level += 1
        nbrs = np.concatenate([indices[offsets[u]:offsets[u + 1]] for u in frontier])
        frontier = np.unique(nbrs[dist[nbrs] < 0])
        dist[frontier] = level
    return dist


def bfs_tree_ok(offsets, indices, dist, pred, source):
    """cuGraph predecessors must form a BFS tree: an existing edge to a vertex exactly one level closer."""
    n = dist.size
    edges = np.repeat(np.arange(n), np.diff(offsets)) * n + indices
    v = np.flatnonzero(dist > 0)
    p = pred[v]
    return bool(pred[source] == -1 and (pred[dist < 0] == -1).all() and (p >= 0).all()
                and np.isin(v * n + p, edges).all() and (dist[p] == dist[v] - 1).all())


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
    offsets, indices, source = g["csr_offsets"], g["csr_indices"], cfg["source"]
    inputs = {g["source"]["file"]: g["source"]["sha256"]}
    with ph.phase("graph_build"):
        graph = gi.cugraph_graph(g["pairs"])
    same_graph = gi.check_cugraph_graph(graph, g)

    def run():
        return cugraph.bfs(graph, start=source)

    with ph.phase("first_bfs"):
        run()
    timing = ph.repeat("bfs", run, args.warmup, args.repeats)
    result = run()
    with ph.phase("d2h"):
        out = result.to_pandas().sort_values("vertex")
    vertices_ok = bool(np.array_equal(out["vertex"].to_numpy(), np.arange(offsets.size - 1)))
    raw = out["distance"].to_numpy()
    dist = np.where(raw == UNREACHED, -1, raw).astype(np.int32)
    pred = out["predecessor"].to_numpy().astype(np.int64)
    cpu = cpu_bfs(offsets, indices, source)
    dist_ok = bool(np.array_equal(dist, cpu))
    tree_ok = bfs_tree_ok(offsets, indices, dist, pred, source)
    passed = same_graph["ok"] and vertices_ok and dist_ok and tree_ok
    reached = dist >= 0
    meta = {"V": int(dist.size), "E_directed": int(indices.size), "max_level": int(dist.max()),
            "unreachable_count": int((~reached).sum())}
    nc.export_derived(
        CASE, {"csr_offsets": offsets, "csr_indices": indices, "bfs_distances": dist, "vertex_map": g["vertex_map"]},
        meta={"source": f"{CASE} native run.py", "inputs": inputs, "graph": g["source"], **meta,
              "bfs_source": source, "unreachable_value": -1,
              "layout": "CSR rows strictly ascending (symmetric, no self loops); bfs_distances[v] = hops from "
                        "bfs_source, -1 unreachable; vertex_map[v] = original email-Eu-core ID"})
    record = {
        "status": "PASS" if passed else "FAIL",
        "evidence_class": "native_framework_correctness_fixture",
        "api": "cugraph.bfs", "config": cfg, "environment": nc.environment(gpu), "inputs": inputs,
        "graph": {**gi.summary(g), "provenance": g["source"], "cugraph_view": same_graph},
        "oracle": {"distances_equal_cpu_bfs": dist_ok, "predecessors_form_bfs_tree": tree_ok,
                   "all_vertices_returned": vertices_ok, "cugraph_graph_equals_csr": same_graph["ok"],
                   "mismatches": int((dist != cpu).sum())},
        "access": {**meta, "level_sizes": np.bincount(dist[reached]).tolist(),
                   "adjacency_entries_scanned": int(np.diff(offsets)[reached].sum()),
                   "csr_bytes": int(offsets.nbytes + indices.nbytes)},
        "phases_ms": ph.phases, "timing": timing,
        "outputs": {"distances_sha256": nc.sha256_array(dist)},
    }
    run_dir = nc.write_record(CASE, "native", record)
    print(f"{record['status']} {CASE} bfs median {timing['median']} ms max level {meta['max_level']} "
          f"unreachable {meta['unreachable_count']}; {run_dir}")
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
