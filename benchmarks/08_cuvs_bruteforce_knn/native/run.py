#!/usr/bin/env python3
"""08 native: cuVS brute-force kNN over the whole vector table, checked against exact CPU top-k."""
import argparse
import sys
from pathlib import Path

CASE_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CASE_DIR.parent / "scripts"))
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
    from cuvs.neighbors import brute_force

    cfg = nc.load_config(CASE_DIR)
    ph = nc.Phases()
    with ph.phase("load_inputs_host"):
        vectors, queries, truth_ids, truth_dist = (nc.load_input(n) for n in INPUTS)
    with ph.phase("h2d"):
        d_vectors, d_queries = cp.asarray(vectors), cp.asarray(queries)
    with ph.phase("index_build"):
        index = brute_force.build(d_vectors, metric=cfg["metric"])

    def run():
        return brute_force.search(index, d_queries, cfg["k"])

    with ph.phase("first_search"):
        run()
    timing = ph.repeat("search", run, args.warmup, args.repeats)
    distances, ids = run()
    with ph.phase("d2h"):
        ids, distances = cp.asarray(ids).get(), cp.asarray(distances).get()
    vs_truth = nc.topk_match(ids, truth_ids, distances, truth_dist)
    passed = vs_truth["distances_close"] and vs_truth["same_id_set_rows"] == len(ids)
    nc.export_derived(CASE, {"native_ids": ids, "native_distances": distances},
                      meta={"source": f"{CASE} native run.py", "inputs": nc.input_hashes(INPUTS)})
    record = {
        "status": "PASS" if passed else "FAIL", "evidence_class": "native_framework_correctness_fixture",
        "api": "cuvs.neighbors.brute_force.build / search", "config": cfg, "environment": nc.environment(gpu),
        "inputs": nc.input_hashes(INPUTS), "oracle": {"vs_exact_cpu_top_k": vs_truth,
                                                      "recall_at_k": nc.recall(ids, truth_ids)},
        "access": {"rows_scanned_per_query": int(len(vectors)), "table_bytes": int(vectors.nbytes)},
        "phases_ms": ph.phases, "timing": timing,
        "outputs": {"ids_sha256": nc.sha256_array(ids), "distances_sha256": nc.sha256_array(distances)},
    }
    run_dir = nc.write_record(CASE, "native", record)
    print(f"{record['status']} {CASE} search median {timing['median']} ms; {run_dir}")
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
