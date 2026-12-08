#!/usr/bin/env python3
"""02 native: cuVS IVF-Flat build + search; exports the built index's interleaved lists for BaM."""
import argparse
import io
import sys
import tempfile
from pathlib import Path

import numpy as np

CASE_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CASE_DIR.parent / "scripts"))
import native_common as nc  # noqa: E402

CASE = CASE_DIR.name
INPUTS = ["vectors.npy", "queries.npy", "ground_truth_ids.npy", "ground_truth_distances.npy"]
GROUP = 32  # cuvs::neighbors::ivf_flat::kIndexGroupSize


def parse_index(raw):
    """Read cuVS IVF-Flat serialization v5 (ivf_flat_serialize.cuh): dtype tag, npy scalars/arrays."""
    if raw[:4] != b"<f4\x00":
        raise ValueError(f"unexpected dtype tag {raw[:4]!r}")
    f = io.BytesIO(raw[4:])
    take = lambda: np.load(f, allow_pickle=False)  # noqa: E731
    version, size, dim, n_lists, metric, adaptive, conservative = (take().item() for _ in range(7))
    if version != 5:
        raise ValueError(f"unsupported IVF-Flat serialization version {version}")
    centers = take()
    norms = take() if take().item() else None
    sizes = take()
    data, indices = [], []
    for label in range(n_lists):
        n = take().item()
        if n != sizes[label]:
            raise ValueError(f"list {label} size {n} != {sizes[label]}")
        data.append(take() if n else np.zeros((0, dim), np.float32))
        indices.append(take() if n else np.zeros(0, np.int64))
    return {"size": size, "dim": dim, "n_lists": n_lists, "metric": metric, "adaptive_centers": bool(adaptive),
            "conservative_memory_allocation": bool(conservative), "centers": centers, "center_norms": norms,
            "sizes": sizes, "data": data, "indices": indices}


def veclen(dim, itemsize=4):
    v = max(1, 16 // itemsize)
    return v if dim % v == 0 else 1


def deinterleave(block, n, dim):
    """Interleaved list data (padded rows x dim) -> row-major n x dim (ivf_flat.hpp data layout note)."""
    vl = veclen(dim)
    groups = block.reshape(-1, dim // vl, GROUP, vl)          # [group][chunk][row-in-group][veclen]
    return groups.transpose(0, 2, 1, 3).reshape(-1, dim)[:n]


def cpu_ivf_search(vectors, queries, index, n_probes, k):
    coarse = ((queries[:, None, :].astype(np.float64) - index["centers"][None]) ** 2).sum(axis=2)
    probes = np.argsort(coarse, axis=1, kind="stable")[:, :n_probes]
    ids, dists, scanned = [], [], 0
    for q, lists in zip(queries, probes):
        cand = np.concatenate([index["indices"][label] for label in lists])
        scanned += cand.size
        d = ((vectors[cand].astype(np.float64) - q) ** 2).sum(axis=1)
        order = np.argsort(d, kind="stable")[:k]
        ids.append(cand[order])
        dists.append(d[order])
    return np.array(ids), np.array(dists), probes, scanned


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--gpu", default="0", help="nvidia-smi index or UUID")
    p.add_argument("--warmup", type=int, default=3)
    p.add_argument("--repeats", type=int, default=20)
    args = p.parse_args()
    gpu = nc.select_gpu(args.gpu)
    import cupy as cp
    from cuvs.neighbors import ivf_flat

    cfg = nc.load_config(CASE_DIR)
    k, n_lists, n_probes = cfg["k"], cfg["n_lists"], cfg["n_probes"]
    ph = nc.Phases()
    with ph.phase("load_inputs_host"):
        vectors, queries, truth_ids, truth_dist = (nc.load_input(n) for n in INPUTS)
    with ph.phase("h2d"):
        d_vectors, d_queries = cp.asarray(vectors), cp.asarray(queries)
    build_params = ivf_flat.IndexParams(n_lists=n_lists, metric="sqeuclidean", add_data_on_build=True)
    with ph.phase("index_build"):
        index = ivf_flat.build(build_params, d_vectors)
    search_params = ivf_flat.SearchParams(n_probes=n_probes)

    def run():
        return ivf_flat.search(search_params, index, d_queries, k)

    with ph.phase("first_search"):
        run()
    timing = ph.repeat("search", run, args.warmup, args.repeats)
    distances, ids = run()
    with ph.phase("d2h"):
        ids, distances = cp.asarray(ids).get(), cp.asarray(distances).get()
    exhaustive_dist, exhaustive_ids = ivf_flat.search(ivf_flat.SearchParams(n_probes=n_lists), index, d_queries, k)
    exhaustive_ids = cp.asarray(exhaustive_ids).get()

    with tempfile.NamedTemporaryFile(suffix=".ivf") as tmp:
        ivf_flat.save(tmp.name, index, include_dataset=True)
        raw = Path(tmp.name).read_bytes()
    parsed = parse_index(raw)
    rows_ok = all(np.array_equal(deinterleave(block, n, parsed["dim"]), vectors[ind])
                  for block, n, ind in zip(parsed["data"], parsed["sizes"], parsed["indices"]))
    members = np.sort(np.concatenate(parsed["indices"]))
    partition_ok = bool(np.array_equal(members, np.arange(len(vectors))))
    ref_ids, ref_dist, probes, scanned = cpu_ivf_search(vectors, queries, parsed, n_probes, k)
    vs_cpu = nc.topk_match(ids, ref_ids, distances, ref_dist)
    recall = nc.recall(ids, truth_ids)
    exhaustive_recall = nc.recall(exhaustive_ids, truth_ids)
    passed = (rows_ok and partition_ok and vs_cpu["distances_close"]
              and vs_cpu["same_id_set_rows"] == len(ids) and exhaustive_recall == 1.0)

    padded = np.array([b.shape[0] for b in parsed["data"]], dtype=np.int64)
    offsets = np.concatenate([[0], np.cumsum(padded)]).astype(np.int64)
    list_indices = np.full(int(offsets[-1]), -1, dtype=np.int64)
    for label, ind in enumerate(parsed["indices"]):
        list_indices[offsets[label]:offsets[label] + ind.size] = ind
    list_data = np.concatenate([b.reshape(-1) for b in parsed["data"]]).astype(np.float32)
    nc.export_derived(
        CASE,
        {"ivf_centers": parsed["centers"], "ivf_list_sizes": parsed["sizes"], "ivf_list_offsets": offsets,
         "ivf_list_indices": list_indices, "ivf_list_data": list_data, "native_ids": ids,
         "native_distances": distances, "cpu_probes": probes},
        blobs={"cuvs_ivf_flat_index.bin": raw},
        meta={"source": f"{CASE} native run.py", "inputs": nc.input_hashes(INPUTS),
              "layout": {"group_rows": GROUP, "veclen": veclen(parsed["dim"]), "dim": parsed["dim"],
                         "list_data": "cuVS interleaved groups, lists concatenated, each padded to 32 rows",
                         "ivf_list_offsets": "padded-row offset of each list"}})
    record = {
        "status": "PASS" if passed else "FAIL",
        "evidence_class": "native_framework_correctness_fixture",
        "api": "cuvs.neighbors.ivf_flat.build / search", "config": cfg, "environment": nc.environment(gpu),
        "inputs": nc.input_hashes(INPUTS),
        "index": {"n_lists": parsed["n_lists"], "list_sizes": parsed["sizes"], "padded_rows": int(offsets[-1]),
                  "veclen": veclen(parsed["dim"]), "serialized_bytes": len(raw), "serialized_sha256": nc.sha256_bytes(raw),
                  "deinterleaved_rows_match_dataset": rows_ok, "lists_partition_dataset": partition_ok},
        "oracle": {"vs_cpu_ivf_same_index": vs_cpu, "recall_at_k": recall,
                   "exhaustive_probe_recall_at_k": exhaustive_recall},
        "access": {"probed_lists": int(probes.size), "scanned_rows": int(scanned),
                   "scanned_bytes": int(scanned * vectors.shape[1] * 4),
                   "fraction_of_dataset_per_query": round(scanned / len(queries) / len(vectors), 4)},
        "phases_ms": ph.phases, "timing": timing,
        "outputs": {"ids_sha256": nc.sha256_array(ids), "distances_sha256": nc.sha256_array(distances)},
    }
    run_dir = nc.write_record(CASE, "native", record)
    print(f"{record['status']} {CASE} search median {timing['median']} ms recall {recall:.4f}; {run_dir}")
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
