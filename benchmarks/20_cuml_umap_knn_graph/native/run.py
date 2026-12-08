#!/usr/bin/env python3
"""20 native: cuML kNN graph (NearestNeighbors) and UMAP embedding, checked against CPU exact kNN.

X is a seeded 2-D latent embedded in 64-D with small noise: UMAP needs low-dimensional structure
to preserve (isotropic Gaussian rows give trustworthiness 0.64, a PCA 2-D projection 0.60).

Run with the rapids profile (benchmarks/.venvs/rapids), which carries cuML and scikit-learn.
"""
import argparse
import importlib.metadata
import sys
from pathlib import Path

import numpy as np

CASE_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CASE_DIR.parent / "scripts"))
import native_common as nc  # noqa: E402

CASE = CASE_DIR.name
GENERATOR = ("seeded uniform latent [-1, 1]^latent_dim @ N(0, 1) [latent_dim, dim] projection "
             "+ N(0, noise_std^2) noise, float32 (config seed, rows, dim, latent_dim, noise_std)")
TOL = 1e-3  # squared-distance tolerance; also the 15th/16th gap that counts as a tie


def make_input(cfg):
    """Uniform latent in [-1, 1]^latent_dim, a Gaussian projection to dim, then N(0, noise_std^2) noise."""
    rng = np.random.default_rng(cfg["seed"])
    latent = rng.uniform(-1.0, 1.0, (cfg["rows"], cfg["latent_dim"]))
    proj = rng.normal(size=(cfg["latent_dim"], cfg["dim"]))
    return (latent @ proj + cfg["noise_std"] * rng.normal(size=(cfg["rows"], cfg["dim"]))).astype(np.float32)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--gpu", default="0", help="nvidia-smi index or UUID")
    p.add_argument("--warmup", type=int, default=3)
    p.add_argument("--repeats", type=int, default=20)
    args = p.parse_args()
    gpu = nc.select_gpu(args.gpu)
    import cupy as cp
    import cuml
    from cuml.neighbors import NearestNeighbors
    from sklearn.decomposition import PCA as SkPCA
    from sklearn.manifold import trustworthiness

    cfg = nc.load_config(CASE_DIR)
    k = cfg["n_neighbors"]
    ph = nc.Phases()
    with ph.phase("generate_input_host"):
        x = make_input(cfg)
    with ph.phase("h2d"):
        d_x = cp.asarray(x)

    def knn():
        return NearestNeighbors(n_neighbors=k).fit(d_x).kneighbors(d_x)

    umap = cuml.UMAP(n_neighbors=k, n_components=cfg["n_components"], random_state=cfg["seed"])

    def embed():
        return umap.fit_transform(d_x)

    with ph.phase("first_knn"):
        knn()
    with ph.phase("first_umap"):
        first_emb = cp.asnumpy(embed())
    timing = {"knn_fit_kneighbors": ph.repeat("knn_fit_kneighbors", knn, args.warmup, args.repeats),
              "umap_fit_transform": ph.repeat("umap_fit_transform", embed, args.warmup, args.repeats)}
    d_dist, d_ids = knn()
    d_emb = embed()
    with ph.phase("d2h"):
        dist, ids, emb = cp.asnumpy(d_dist), cp.asnumpy(d_ids), cp.asnumpy(d_emb)

    # CPU exact kNN: float64 squared distances, stable argsort; keep the 16th distance to detect boundary ties
    x64 = x.astype(np.float64)
    d2 = ((x64[:, None, :] - x64[None]) ** 2).sum(axis=2)
    order = np.argsort(d2, axis=1, kind="stable")
    cpu_ids, cpu_d2 = order[:, :k], np.take_along_axis(d2, order[:, :k + 1], axis=1)
    tie = (cpu_d2[:, k] - cpu_d2[:, k - 1]) <= TOL
    same_set = np.array([set(a) == set(b) for a, b in zip(ids.tolist(), cpu_ids.tolist())])
    d2_err = float(np.abs(dist.astype(np.float64) ** 2 - cpu_d2[:, :k]).max())
    trust = float(trustworthiness(x, emb, n_neighbors=k))
    # Context only (not a check): a linear 2-D projection of the same isotropic Gaussian rows
    trust_pca = float(trustworthiness(x, SkPCA(n_components=cfg["n_components"]).fit_transform(x64), n_neighbors=k))
    checks = {"id_sets_equal_except_ties": bool((same_set | tie).all()),
              "squared_distances_abs_le_1e-3": d2_err <= TOL,
              "embedding_finite": bool(np.isfinite(emb).all()),
              "trustworthiness_ge_0.80": trust >= 0.80}
    passed = all(checks.values())
    nc.export_derived(
        CASE, {"X": x, "knn_ids": ids.astype(np.int64), "knn_dist": dist.astype(np.float32),
               "umap_embedding": emb.astype(np.float32)},
        meta={"source": f"{CASE} native run.py", "generator": GENERATOR, "rows": int(len(x)),
              "n_neighbors": k, "trustworthiness": trust, "tie_rows": int(tie.sum()),
              "native_dtypes": {n: str(a.dtype)
                                for n, a in (("knn_ids", ids), ("knn_dist", dist), ("umap_embedding", emb))},
              "layout": {"X": GENERATOR,
                         "knn_ids / knn_dist": "[rows, k] cuML NearestNeighbors.kneighbors(X) on X itself, ascending "
                                               "euclidean distance (sqrt of squared L2); the query row itself is "
                                               "included as a neighbour",
                         "umap_embedding": "[rows, n_components] cuML UMAP fit_transform (random_state = seed)",
                         "tie_rows": f"rows whose CPU fp64 16th - 15th squared distance <= {TOL}"}})
    record = {
        "status": "PASS" if passed else "FAIL", "evidence_class": "native_framework_correctness_fixture",
        "api": "cuml.neighbors.NearestNeighbors fit / kneighbors; cuml.UMAP fit_transform", "config": cfg,
        "environment": nc.environment(gpu, {n: importlib.metadata.version(n) for n in ("scikit-learn", "scipy")}),
        "inputs": {"X": {"generator": GENERATOR, "sha256": nc.sha256_array(x)}},
        "oracle": {"reference": "CPU exact kNN, float64 squared L2, stable argsort; sklearn trustworthiness",
                   "rows": int(len(x)), "same_id_set_rows": int(same_set.sum()), "tie_rows": int(tie.sum()),
                   "mismatch_rows_not_ties": int((~same_set & ~tie).sum()),
                   "exact_id_order_rows": int((ids == cpu_ids).all(axis=1).sum()),
                   "max_abs_squared_distance_error": d2_err,
                   "self_first_rows": int((ids[:, 0] == np.arange(len(x))).sum()),
                   "max_self_distance": float(dist[:, 0].max()),
                   "min_15th_16th_gap": float((cpu_d2[:, k] - cpu_d2[:, k - 1]).min()),
                   "trustworthiness": trust, "trustworthiness_pca_2d_baseline": trust_pca,
                   "umap_reproducible_across_runs": bool(np.array_equal(first_emb, emb)),
                   "checks": checks, "failed_checks": [n for n, ok in checks.items() if not ok]},
        "access": {"rows": int(len(x)), "matrix_bytes": int(x.nbytes), "pair_distances": int(len(x) ** 2)},
        "phases_ms": ph.phases, "timing": timing,
        "outputs": {"knn_ids_sha256": nc.sha256_array(ids), "knn_dist_sha256": nc.sha256_array(dist),
                    "umap_embedding_sha256": nc.sha256_array(emb)},
    }
    run_dir = nc.write_record(CASE, "native", record)
    print(f"{record['status']} {CASE} median ms " + " ".join(f"{n} {t['median']}" for n, t in timing.items())
          + f" trustworthiness {trust:.4f} failed {record['oracle']['failed_checks']}; {run_dir}")
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
