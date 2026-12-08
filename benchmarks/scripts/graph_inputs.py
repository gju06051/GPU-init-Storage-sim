"""Shared graph input for the cuGraph cases 15-17: upstream email-Eu-core as an undirected, renumbered CSR."""
import hashlib
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
EMAIL_EU_CORE = ROOT / "upstream/cugraph/datasets/email-Eu-core.csv"


def email_eu_core(path=EMAIL_EU_CORE):
    """Lines "src dst weight": drop self loops, add both directions, deduplicate; the IDs left in edges are
    renumbered 0..V-1 in ascending original ID; CSR rows hold neighbors in ascending order."""
    path = Path(path)
    raw = np.loadtxt(path, dtype=np.float64, ndmin=2)
    edges = raw[:, :2].astype(np.int64)
    if not np.array_equal(edges, raw[:, :2]):
        raise ValueError(f"non-integer vertex IDs in {path}")
    loops = edges[:, 0] == edges[:, 1]
    vertex_map = np.unique(edges[~loops])                       # original ID of each renumbered vertex
    pairs = np.unique(np.sort(np.searchsorted(vertex_map, edges[~loops]), axis=1), axis=0)  # u < v, sorted
    directed = np.unique(np.concatenate([pairs, pairs[:, ::-1]]), axis=0)   # (src, dst) lexicographic
    n = vertex_map.size
    offsets = np.zeros(n + 1, np.int64)
    offsets[1:] = np.cumsum(np.bincount(directed[:, 0], minlength=n))
    source = {"file": str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else str(path),
              "sha256": hashlib.sha256(path.read_bytes()).hexdigest(), "cugraph_commit": _cugraph_commit(),
              "edge_lines": int(len(raw)), "weights_all_one": bool((raw[:, 2] == 1.0).all()),
              "self_loops_dropped": int(loops.sum()),
              "ids_only_in_self_loops": np.setdiff1d(np.unique(edges), vertex_map).tolist()}
    return {"csr_offsets": offsets, "csr_indices": directed[:, 1].astype(np.int64), "pairs": pairs,
            "vertex_map": vertex_map.astype(np.int64), "source": source}


def _cugraph_commit():
    for entry in json.loads((ROOT / "sources.lock.json").read_text()):
        if entry["name"] == "cugraph":
            return entry["commit"]
    return None


def summary(g):
    """Sizes plus the CSR layout promised to the BaM ports (rows strictly ascending, no self loop, symmetric)."""
    offsets, indices = g["csr_offsets"], g["csr_indices"]
    deg = np.diff(offsets)
    row = np.repeat(np.arange(deg.size), deg)
    keys = row * deg.size + indices
    return {"vertices": int(deg.size), "undirected_edges": int(len(g["pairs"])),
            "directed_adjacency_entries": int(indices.size), "min_degree": int(deg.min()),
            "max_degree": int(deg.max()), "rows_strictly_ascending": bool((np.diff(keys) > 0).all()),
            "self_loops": int((row == indices).sum()),
            "symmetric": bool(np.array_equal(np.sort(keys), np.sort(indices * deg.size + row)))}


def cugraph_graph(pairs, weight_dtype=None, store_transposed=False):
    """cugraph.Graph(directed=False) from the unique undirected pairs (u < v) with renumber=False, so cuGraph
    vertex IDs are the CSR IDs. weight_dtype: None (unweighted) or a float dtype for unit weights.
    Imports inside: callers pin the GPU first."""
    import cudf
    import cugraph

    frame = cudf.DataFrame({"src": pairs[:, 0].astype(np.int32), "dst": pairs[:, 1].astype(np.int32)})
    if weight_dtype is not None:
        frame["wgt"] = np.ones(len(pairs), dtype=weight_dtype)
    graph = cugraph.Graph(directed=False)
    graph.from_cudf_edgelist(frame, source="src", destination="dst",
                             weight="wgt" if weight_dtype is not None else None, renumber=False,
                             store_transposed=store_transposed)
    return graph


def check_cugraph_graph(graph, g):
    """cuGraph must see exactly the CSR graph: no renumbering, same vertex and undirected edge counts and the
    same degree for every vertex (out_degree of the symmetrized graph)."""
    deg = graph.out_degree().to_pandas().sort_values("vertex")
    ref = np.diff(g["csr_offsets"])
    out = {"renumbered": bool(graph.renumbered), "vertices": int(graph.number_of_vertices()),
           "undirected_edges": int(graph.number_of_edges()),
           "degree_vertices_equal": bool(np.array_equal(deg["vertex"].to_numpy(), np.arange(ref.size))),
           "degrees_equal": bool(np.array_equal(deg["degree"].to_numpy(), ref))}
    out["ok"] = (not out["renumbered"] and out["vertices"] == ref.size
                 and out["undirected_edges"] == len(g["pairs"]) and out["degree_vertices_equal"]
                 and out["degrees_equal"])
    return out
