#!/usr/bin/env python3
"""06 native: cuGraph homogeneous neighbor sampling -> node feature gather (CuPy take)."""
import argparse
import sys
from collections import Counter
from pathlib import Path

import numpy as np

CASE_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CASE_DIR.parent / "scripts"))
import bam_reference as ref  # noqa: E402
import native_common as nc  # noqa: E402

CASE = CASE_DIR.name
INPUTS = ["karate.csv", "node_features.npy"]


def csr(edges, n_vertices):
    """Symmetric adjacency sorted by (source, destination); karate.csv lists both directions."""
    pairs = np.unique(np.concatenate([edges, edges[:, ::-1]]), axis=0)
    offsets = np.zeros(n_vertices + 1, np.int64)
    np.add.at(offsets, pairs[:, 0] + 1, 1)
    return np.cumsum(offsets), pairs[:, 1].astype(np.int64), pairs


def check_contract(sample, seeds, fanouts, offsets, edge_set):
    """Every edge exists; per hop a source reached r times yields r * min(fanout, degree) samples."""
    frontier = Counter(int(s) for s in seeds)
    ok, problems = True, []
    for hop, fanout in enumerate(fanouts):
        rows = sample[sample[:, 0] == hop]
        groups = Counter(int(m) for m in rows[:, 1])
        for major, reps in frontier.items():
            degree = int(offsets[major + 1] - offsets[major])
            if groups.get(major, 0) != reps * min(fanout, degree):
                ok = False
                problems.append((hop, major, groups.get(major, 0), reps, degree))
        if set(groups) - set(frontier):
            ok = False
            problems.append((hop, "unexpected majors", sorted(set(groups) - set(frontier))))
        for major in groups:
            minors = Counter(int(x) for x in rows[rows[:, 1] == major][:, 2])
            if max(minors.values()) > frontier[major]:
                ok = False
                problems.append((hop, major, "repeated neighbor beyond source repetitions"))
        frontier = Counter(int(m) for m in rows[:, 2])
    edges_ok = all((int(a), int(b)) in edge_set for a, b in sample[:, 1:3])
    return ok and edges_ok, {"edges_exist": edges_ok, "fanout_contract": ok, "problems": problems[:10]}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--gpu", default="0", help="nvidia-smi index or UUID")
    p.add_argument("--warmup", type=int, default=3)
    p.add_argument("--repeats", type=int, default=20)
    args = p.parse_args()
    gpu = nc.select_gpu(args.gpu)
    import cudf
    import cugraph
    import cupy as cp

    cfg = nc.load_config(CASE_DIR)
    ph = nc.Phases()
    with ph.phase("load_inputs_host"):
        nc.load_input("karate.csv")
        raw = np.loadtxt(nc.GENERATED / "karate.csv")
        features = nc.load_input("node_features.npy")
    edges = raw[:, :2].astype(np.int64)
    offsets, indices, pairs = csr(edges, features.shape[0])
    edge_set = {(int(a), int(b)) for a, b in pairs}
    with ph.phase("graph_build"):
        frame = cudf.DataFrame({"src": edges[:, 0].astype(np.int32), "dst": edges[:, 1].astype(np.int32)})
        graph = cugraph.Graph(directed=False)
        graph.from_cudf_edgelist(frame, source="src", destination="dst")
    with ph.phase("h2d"):
        d_features = cp.asarray(features)
        seeds = cudf.Series(cfg["seed_nodes"], dtype="int32")
        label_offsets = cudf.Series([0, len(cfg["seed_nodes"])], dtype="int64")

    def sample():
        return cugraph.homogeneous_neighbor_sample(
            graph, start_list=seeds, starting_vertex_label_offsets=label_offsets, fanout_vals=cfg["fanout"],
            with_replacement=cfg["with_replacement"], random_state=cfg["seed"])

    def gather(nodes):
        return cp.take(d_features, nodes, axis=0)

    with ph.phase("first_sample"):
        result = sample()
    timings = {"sample": ph.repeat("sample", sample, args.warmup, args.repeats)}
    d_nodes = cp.unique(cp.concatenate([cp.asarray(seeds.values, dtype=cp.int64),
                                        cp.asarray(result["minors"].values, dtype=cp.int64)]))
    timings["feature_gather"] = ph.repeat("feature_gather", lambda: gather(d_nodes), args.warmup, args.repeats)
    with ph.phase("d2h"):
        out = result.to_pandas()
        sampled = np.stack([out["hop_id"].to_numpy(), out["majors"].to_numpy(), out["minors"].to_numpy()],
                           axis=1).astype(np.int64)
        nodes = d_nodes.get()
        gathered = gather(d_nodes).get()

    contract_ok, contract = check_contract(sampled, cfg["seed_nodes"], cfg["fanout"], offsets, edge_set)
    gather_ok = bool(np.array_equal(gathered, features[nodes]))
    proxy = cfg["bam_sampler"]
    ref_edges, ref_nodes = ref.neighbor_sample(offsets, indices, cfg["seed_nodes"], cfg["fanout"], proxy["salt"])
    ref_ok, ref_contract = check_contract(ref_edges, cfg["seed_nodes"], cfg["fanout"], offsets, edge_set)
    passed = contract_ok and gather_ok and ref_ok
    nc.export_derived(
        CASE, {"csr_offsets": offsets, "csr_indices": indices, "cugraph_sample": sampled,
               "cugraph_nodes": nodes, "cugraph_features": gathered, "proxy_sample": ref_edges,
               "proxy_nodes": ref_nodes, "proxy_features": features[ref_nodes]},
        meta={"source": f"{CASE} native run.py", "inputs": nc.input_hashes(INPUTS), "bam_sampler": proxy,
              "sample_columns": ["hop", "major", "minor"],
              "layout": "storage holds csr_indices (int64) then node features (float32 rows)"})
    record = {
        "status": "PASS" if passed else "FAIL",
        "evidence_class": "native_framework_correctness_fixture",
        "api": "cugraph.homogeneous_neighbor_sample + cupy.take", "config": cfg, "environment": nc.environment(gpu),
        "inputs": nc.input_hashes(INPUTS),
        "graph": {"vertices": int(features.shape[0]), "directed_adjacency_entries": int(indices.size),
                  "max_degree": int(np.diff(offsets).max())},
        "oracle": {"cugraph_contract": contract, "feature_gather_equal": gather_ok,
                   "bam_sampler_reference_contract": ref_contract},
        "access": {"sampled_edges": int(len(sampled)), "unique_nodes": int(nodes.size),
                   "feature_bytes": int(gathered.nbytes),
                   "bam_sampler_edges": int(len(ref_edges)), "bam_sampler_unique_nodes": int(ref_nodes.size)},
        "phases_ms": ph.phases, "timing": timings,
        "outputs": {"sample_sha256": nc.sha256_array(sampled), "features_sha256": nc.sha256_array(gathered)},
    }
    run_dir = nc.write_record(CASE, "native", record)
    print(f"{record['status']} {CASE} sample {timings['sample']['median']} ms gather "
          f"{timings['feature_gather']['median']} ms nodes {nodes.size}; {run_dir}")
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
