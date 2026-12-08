#!/usr/bin/env python3
"""10 native: cuML K-Means fit + predict; exports the centroids whose assignment step the BaM port runs.

Run with the rapids profile (benchmarks/.venvs/rapids), which carries cuML.
"""
import argparse
import sys
from pathlib import Path

import numpy as np

CASE_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CASE_DIR.parent / "scripts"))
import native_common as nc  # noqa: E402

CASE = CASE_DIR.name
INPUTS = ["vectors.npy"]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--gpu", default="0", help="nvidia-smi index or UUID")
    p.add_argument("--warmup", type=int, default=3)
    p.add_argument("--repeats", type=int, default=20)
    args = p.parse_args()
    gpu = nc.select_gpu(args.gpu)
    import cupy as cp
    from cuml.cluster import KMeans

    cfg = nc.load_config(CASE_DIR)
    ph = nc.Phases()
    with ph.phase("load_inputs_host"):
        (vectors,) = (nc.load_input(n) for n in INPUTS)
    with ph.phase("h2d"):
        d_vectors = cp.asarray(vectors)
    model = KMeans(n_clusters=cfg["n_clusters"], max_iter=cfg["max_iter"], random_state=cfg["seed"], n_init=1)
    with ph.phase("fit"):
        model.fit(d_vectors)

    def run():
        return model.predict(d_vectors)

    with ph.phase("first_predict"):
        run()
    timing = ph.repeat("predict", run, args.warmup, args.repeats)
    with ph.phase("d2h"):
        labels = cp.asarray(run()).get().astype(np.int32)
        centroids = cp.asarray(model.cluster_centers_).get().astype(np.float32)
    # CPU nearest centroid in float64; cuML's GEMM-form distances may flip only near-ties
    d = ((vectors[:, None, :].astype(np.float64) - centroids[None]) ** 2).sum(axis=2)
    cpu = d.argmin(axis=1)
    mismatch = np.nonzero(cpu != labels)[0]
    gaps = (d[mismatch, labels[mismatch]] - d[mismatch, cpu[mismatch]]) / d[mismatch, cpu[mismatch]]
    near_tie = bool((gaps <= 1e-5).all()) if mismatch.size else True
    inertia = float(d[np.arange(len(d)), cpu].sum())
    passed = near_tie and np.unique(labels).size == cfg["n_clusters"]
    nc.export_derived(CASE, {"centroids": centroids, "native_labels": labels},
                      meta={"source": f"{CASE} native run.py", "inputs": nc.input_hashes(INPUTS)})
    record = {
        "status": "PASS" if passed else "FAIL", "evidence_class": "native_framework_correctness_fixture",
        "api": "cuml.cluster.KMeans fit / predict", "config": cfg, "environment": nc.environment(gpu),
        "inputs": nc.input_hashes(INPUTS),
        "oracle": {"labels_equal_cpu_nearest_centroid": int(len(labels) - mismatch.size), "rows": int(len(labels)),
                   "mismatches_are_near_ties_rel_1e-5": near_tie,
                   "max_relative_gap_of_mismatch": float(gaps.max()) if mismatch.size else 0.0,
                   "inertia_fp64": inertia, "clusters_used": int(np.unique(labels).size)},
        "access": {"rows_scanned": int(len(vectors)), "matrix_bytes": int(vectors.nbytes)},
        "phases_ms": ph.phases, "timing": timing, "outputs": {"labels_sha256": nc.sha256_array(labels)},
    }
    run_dir = nc.write_record(CASE, "native", record)
    print(f"{record['status']} {CASE} predict median {timing['median']} ms mismatches {mismatch.size}; {run_dir}")
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
