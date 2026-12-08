#!/usr/bin/env python3
"""11 native (companion): cuVS IVF-PQ on the same vectors and parameters as the Faiss index.

The BaM port reads the Faiss index (run.py); this run records how cuVS's own IVF-PQ
behaves on the same data so the catalog's cuVS IVF-PQ entry has a native result.
"""
import argparse
import json
import sys
from pathlib import Path

CASE_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CASE_DIR.parent / "scripts"))
import native_common as nc  # noqa: E402

INPUTS = ["vectors.npy", "queries.npy", "ground_truth_ids.npy"]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--gpu", default="0", help="nvidia-smi index or UUID")
    p.add_argument("--warmup", type=int, default=3)
    p.add_argument("--repeats", type=int, default=20)
    args = p.parse_args()
    gpu = nc.select_gpu(args.gpu)
    import cupy as cp
    from cuvs.neighbors import ivf_pq

    cfg = nc.load_config(CASE_DIR)
    vectors, queries, truth = (nc.load_input(n) for n in INPUTS)
    ph = nc.Phases()
    with ph.phase("h2d"):
        d_vectors, d_queries = cp.asarray(vectors), cp.asarray(queries)
    params = ivf_pq.IndexParams(n_lists=cfg["nlist"], metric="sqeuclidean", pq_dim=cfg["M"], pq_bits=cfg["nbits"])
    with ph.phase("index_build"):
        index = ivf_pq.build(params, d_vectors)
    search_params = ivf_pq.SearchParams(n_probes=cfg["nprobe"])

    def run():
        return ivf_pq.search(search_params, index, d_queries, cfg["k"])

    with ph.phase("first_search"):
        run()
    timing = ph.repeat("search", run, args.warmup, args.repeats)
    _, ids = run()
    ids = cp.asarray(ids).get()
    _, exhaustive = ivf_pq.search(ivf_pq.SearchParams(n_probes=cfg["nlist"]), index, d_queries, cfg["k"])
    recall, recall_all = nc.recall(ids, truth), nc.recall(cp.asarray(exhaustive).get(), truth)
    valid = bool(((ids >= 0) & (ids < len(vectors))).all())
    record = {"status": "PASS" if valid and recall > 0.2 else "FAIL",
              "evidence_class": "native_framework_correctness_fixture",
              "api": "cuvs.neighbors.ivf_pq.build / search (pq_dim 8, 8 bits)", "config": cfg,
              "environment": nc.environment(gpu), "inputs": nc.input_hashes(INPUTS),
              "oracle": {"ids_valid": valid, "recall_at_k": recall, "exhaustive_probe_recall_at_k": recall_all},
              "phases_ms": ph.phases, "timing": timing,
              "note": "cuVS's own IVF-PQ index; the BaM port in this case reads the Faiss index instead"}
    out = CASE_DIR / "native" / "cuvs_result.json"
    out.write_text(json.dumps(record, indent=2, default=str) + "\n")
    print(f"{record['status']} cuVS IVF-PQ recall {recall:.4f} (all lists {recall_all:.4f}) search "
          f"{timing['median']} ms; {out}")
    return 0 if record["status"] == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())
