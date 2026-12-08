#!/usr/bin/env python3
"""17 native: cuGraph Louvain and Leiden on email-Eu-core (undirected, unit weights); each returned partition's
modularity is recomputed on the CPU in float64 from the CSR."""
import argparse
import sys
from pathlib import Path

import numpy as np

CASE_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CASE_DIR.parent / "scripts"))
import graph_inputs as gi  # noqa: E402
import native_common as nc  # noqa: E402

CASE = CASE_DIR.name
WEIGHT_DTYPE = np.float32  # unit weights in cuGraph's usual weight type
Q_ATOL = 1e-4              # |Q_cpu - Q_cugraph|; cuGraph accumulates in the weight type


def modularity(offsets, indices, parts, resolution):
    """Q = sum_c (L_c / m - resolution * (D_c / 2m)^2): m undirected edges, L_c undirected intra-community edges,
    D_c the degree sum of community c."""
    deg = np.diff(offsets)
    comm = np.unique(parts, return_inverse=True)[1]
    src = comm[np.repeat(np.arange(deg.size), deg)]
    m = indices.size / 2
    intra = np.bincount(src[src == comm[indices]], minlength=comm.max() + 1) / 2  # CSR holds both directions
    total = np.bincount(comm, weights=deg, minlength=comm.max() + 1)
    return float((intra / m - resolution * (total / (2 * m)) ** 2).sum())


def partition(frame, n):
    out = frame.to_pandas().sort_values("vertex")
    return out["partition"].to_numpy().astype(np.int32), bool(np.array_equal(out["vertex"].to_numpy(), np.arange(n)))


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
    with ph.phase("graph_build"):
        graph = gi.cugraph_graph(g["pairs"], weight_dtype=WEIGHT_DTYPE)
    same_graph = gi.check_cugraph_graph(graph, g)
    calls = {"louvain": [], "leiden": []}  # every result, to report run-to-run repeatability

    def louvain():
        calls["louvain"].append(cugraph.louvain(graph, resolution=cfg["resolution"]))

    def leiden():
        calls["leiden"].append(cugraph.leiden(graph, resolution=cfg["resolution"], random_state=cfg["seed"]))

    with ph.phase("first_louvain"):
        louvain()
    with ph.phase("first_leiden"):
        leiden()
    timing = {"louvain": ph.repeat("louvain", louvain, args.warmup, args.repeats),
              "leiden": ph.repeat("leiden", leiden, args.warmup, args.repeats)}
    algos, checks = {}, {"cugraph_graph_equals_csr": same_graph["ok"]}
    with ph.phase("d2h"):  # the first call of each algorithm is exported
        first = {name: (partition(results[0][0], n), results[0][1]) for name, results in calls.items()}
    for name, results in calls.items():
        (parts, vertices_ok), q_gpu = first[name]
        q_cpu = modularity(offsets, indices, parts, cfg["resolution"])
        labels = np.unique(parts)
        algos[name] = {"parts": parts, "modularity": float(q_gpu), "modularity_cpu": q_cpu,
                       "abs_diff": abs(q_cpu - q_gpu), "communities": int(labels.size),
                       "community_sizes": np.bincount(np.searchsorted(labels, parts)).tolist(),
                       "labels_contiguous": bool(np.array_equal(labels, np.arange(labels.size))),
                       "calls": len(results),
                       "calls_identical_partition": sum(np.array_equal(partition(f, n)[0], parts) for f, _ in results),
                       "modularity_values_seen": sorted({float(q) for _, q in results})}
        checks[f"{name}_all_vertices_returned"] = vertices_ok
        checks[f"{name}_modularity_abs_diff_le_{Q_ATOL}"] = algos[name]["abs_diff"] <= Q_ATOL
    passed = all(checks.values())
    lv, ld = algos["louvain"], algos["leiden"]
    meta = {"louvain_modularity": lv["modularity"], "louvain_modularity_cpu": lv["modularity_cpu"],
            "leiden_modularity": ld["modularity"], "leiden_modularity_cpu": ld["modularity_cpu"],
            "louvain_communities": lv["communities"], "leiden_communities": ld["communities"]}
    nc.export_derived(
        CASE, {"csr_offsets": offsets, "csr_indices": indices, "louvain_parts": lv["parts"],
               "leiden_parts": ld["parts"]},
        meta={"source": f"{CASE} native run.py", "inputs": inputs, "graph": g["source"], "V": int(n),
              "E_directed": int(indices.size), "undirected_edges_m": int(indices.size // 2), **meta,
              "resolution": cfg["resolution"], "leiden_random_state": cfg["seed"],
              "cugraph_weights": f"unit {np.dtype(WEIGHT_DTYPE).name}",
              "modularity_formula": "sum_c (L_c/m - resolution*(D_c/(2m))^2), unit weights",
              "layout": "CSR rows strictly ascending (symmetric, no self loops); *_parts[v] = cuGraph community "
                        "label of vertex v (labels 0..k-1), from the first call"})
    record = {
        "status": "PASS" if passed else "FAIL",
        "evidence_class": "native_framework_correctness_fixture",
        "api": "cugraph.louvain + cugraph.leiden", "config": cfg, "environment": nc.environment(gpu),
        "inputs": inputs,
        "graph": {**gi.summary(g), "provenance": g["source"], "cugraph_view": same_graph,
                  "cugraph_weights": f"unit {np.dtype(WEIGHT_DTYPE).name}"},
        "oracle": {"checks": checks, **{name: {k: v for k, v in a.items() if k != "parts"}
                                        for name, a in algos.items()}},
        "access": {"V": int(n), "E_directed": int(indices.size), "csr_bytes": int(offsets.nbytes + indices.nbytes)},
        "phases_ms": ph.phases, "timing": timing,
        "outputs": {"louvain_parts_sha256": nc.sha256_array(lv["parts"]),
                    "leiden_parts_sha256": nc.sha256_array(ld["parts"])},
    }
    run_dir = nc.write_record(CASE, "native", record)
    print(f"{record['status']} {CASE} louvain {timing['louvain']['median']} ms Q {lv['modularity']:.6f}/"
          f"{lv['modularity_cpu']:.6f} ({lv['communities']} comm) leiden {timing['leiden']['median']} ms "
          f"Q {ld['modularity']:.6f}/{ld['modularity_cpu']:.6f} ({ld['communities']} comm); {run_dir}")
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
