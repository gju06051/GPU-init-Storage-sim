#!/usr/bin/env python3
"""01 native: cuVS refine over fixed candidate sets, checked against a CPU squared-L2 oracle."""
import argparse
import sys
from pathlib import Path

import numpy as np

CASE_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CASE_DIR.parent / "scripts"))
import native_common as nc  # noqa: E402

CASE = CASE_DIR.name
INPUTS = ["vectors.npy", "queries.npy", "candidate_ids.npy", "ground_truth_ids.npy", "ground_truth_distances.npy"]


def oracle(vectors, queries, candidates, k):
    distances = ((queries[:, None, :].astype(np.float64) - vectors[candidates]) ** 2).sum(axis=2)
    order = np.argsort(distances, axis=1, kind="stable")[:, :k]
    return np.take_along_axis(candidates, order, axis=1), np.take_along_axis(distances, order, axis=1)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--gpu", default="0", help="nvidia-smi index or UUID")
    p.add_argument("--warmup", type=int, default=3)
    p.add_argument("--repeats", type=int, default=20)
    args = p.parse_args()
    gpu = nc.select_gpu(args.gpu)
    import cupy as cp
    from cuvs.neighbors import refine

    cfg = nc.load_config(CASE_DIR)
    k = cfg["k"]
    ph = nc.Phases()
    with ph.phase("load_inputs_host"):
        vectors, queries, candidates, truth_ids, truth_dist = (nc.load_input(n) for n in INPUTS)
    with ph.phase("h2d"):
        d_vectors, d_queries, d_candidates = cp.asarray(vectors), cp.asarray(queries), cp.asarray(candidates)

    def run():
        return refine(d_vectors, d_queries, d_candidates, k=k, metric=cfg["metric"])

    with ph.phase("first_call"):
        run()
    timing = ph.repeat("refine", run, args.warmup, args.repeats)
    distances, ids = run()
    with ph.phase("d2h"):
        ids, distances = cp.asarray(ids).get(), cp.asarray(distances).get()

    oracle_ids, oracle_dist = oracle(vectors, queries, candidates, k)
    vs_oracle = nc.topk_match(ids, oracle_ids, distances, oracle_dist)
    vs_truth = nc.topk_match(ids, truth_ids, distances, truth_dist)
    passed = (vs_oracle["distances_close"] and vs_oracle["same_id_set_rows"] == len(ids)
              and nc.recall(ids, truth_ids) == 1.0)
    rows_read = int(candidates.size)
    nc.export_derived(CASE, {"native_ids": ids, "native_distances": distances},
                      meta={"source": f"{CASE} native run.py", "inputs": nc.input_hashes(INPUTS)})
    record = {
        "status": "PASS" if passed else "FAIL",
        "evidence_class": "native_framework_correctness_fixture",
        "api": "cuvs.neighbors.refine", "config": cfg, "environment": nc.environment(gpu),
        "inputs": nc.input_hashes(INPUTS),
        "oracle": {"vs_cpu_refine": vs_oracle, "vs_exact_ground_truth": vs_truth,
                   "recall_at_k": nc.recall(ids, truth_ids)},
        "access": {"candidate_rows_read": rows_read, "row_bytes": int(vectors.shape[1] * vectors.itemsize),
                   "useful_bytes": rows_read * int(vectors.shape[1] * vectors.itemsize),
                   "distinct_rows": int(np.unique(candidates).size)},
        "phases_ms": ph.phases, "timing": timing,
        "outputs": {"ids_sha256": nc.sha256_array(ids), "distances_sha256": nc.sha256_array(distances)},
    }
    run_dir = nc.write_record(CASE, "native", record)
    print(f"{record['status']} {CASE} refine median {timing['median']} ms; {run_dir}")
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
