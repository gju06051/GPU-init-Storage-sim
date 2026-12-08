#!/usr/bin/env python3
"""cuML native smoke: KMeans, DBSCAN, PCA and StandardScaler on seeded inputs vs scikit-learn/NumPy oracles."""
import argparse
import importlib.metadata
import sys
import traceback
from pathlib import Path

import numpy as np

FW_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(FW_DIR.parents[1] / "scripts"))
import native_common as nc  # noqa: E402

CASE = f"frameworks/{FW_DIR.name}"
SEED = 20261001
PACKAGES = ("cuml-cu12", "libcuml-cu12", "scikit-learn", "scipy")


def versions(names):
    out = {}
    for n in names:
        try:
            out[n] = importlib.metadata.version(n)
        except importlib.metadata.PackageNotFoundError:
            pass
    return out


def same_partition(a, b):
    """True when two labelings induce the same partition (bijective label map, noise -1 must match)."""
    if not np.array_equal(a == -1, b == -1):
        return False
    pairs = set(zip(a[a >= 0].tolist(), b[b >= 0].tolist()))
    return len(pairs) == len({p[0] for p in pairs}) == len({p[1] for p in pairs})


def kmeans_case(ph, cp, args):
    from cuml.cluster import KMeans
    from sklearn.cluster import KMeans as SkKMeans
    from sklearn.datasets import make_blobs
    x, truth = make_blobs(n_samples=8192, n_features=16, centers=8, cluster_std=1.0, center_box=(-20, 20),
                          random_state=SEED)
    x = x.astype(np.float32)
    means = np.stack([x[truth == j].astype(np.float64).mean(axis=0) for j in range(8)])
    d_true = ((x[:, None, :].astype(np.float64) - means[None]) ** 2).sum(axis=2)
    fixpoint = bool(np.array_equal(d_true.argmin(axis=1), truth))  # truth is a Lloyd fixpoint
    init = x[[int(np.flatnonzero(truth == j)[0]) for j in range(8)]]  # one point per true cluster, label order
    d_x, d_init = cp.asarray(x), cp.asarray(init)

    def fit():
        return KMeans(n_clusters=8, init=d_init, n_init=1, max_iter=100, tol=1e-6, random_state=SEED).fit(d_x)

    timing = ph.repeat("kmeans_fit", fit, args.warmup, args.repeats)
    km = fit()
    labels, centers = cp.asnumpy(km.labels_), cp.asnumpy(km.cluster_centers_)
    inertia_ref = float(d_true[np.arange(len(x)), truth].sum())
    sk = SkKMeans(n_clusters=8, init=init.astype(np.float64), n_init=1, max_iter=100, tol=1e-6).fit(x.astype(np.float64))
    own = float(((x.astype(np.float64) - centers.astype(np.float64)[labels]) ** 2).sum())
    metrics = {"center_max_abs_err": float(np.abs(centers - means).max()),
               "inertia_rel_err": abs(float(km.inertia_) - inertia_ref) / inertia_ref,
               # same gap with cuML's own centers/labels -> float32 inertia reduction, not clustering
               "inertia_rel_err_vs_own_centers_fp64": abs(float(km.inertia_) - own) / own,
               "center_max_abs_err_vs_sklearn": float(np.abs(centers - sk.cluster_centers_).max()),
               "iterations": int(km.n_iter_)}
    checks = {"truth_is_lloyd_fixpoint": fixpoint, "labels_equal_truth": bool(np.array_equal(labels, truth)),
              "labels_equal_sklearn": bool(np.array_equal(labels, sk.labels_)),
              "centers_match_cluster_means": metrics["center_max_abs_err"] <= 1e-3,
              "inertia_matches": metrics["inertia_rel_err"] <= 1e-4}
    return {"catalog_id": "cuml_01", "api": "cuml.cluster.KMeans(init=ndarray, n_init=1)",
            "input": "make_blobs 8192x16 float32, 8 centers, std 1.0, box +-20, seed 20261001",
            "oracle": "float64 per-cluster means/inertia of the true partition; sklearn KMeans with the same init",
            "tolerance": "labels exact; centers abs <= 1e-3; inertia rel <= 1e-4",
            "checks": checks, "metrics": metrics, "timing": timing}


def dbscan_case(ph, cp, args):
    from cuml.cluster import DBSCAN
    from sklearn.cluster import DBSCAN as SkDBSCAN
    from sklearn.datasets import make_blobs
    rng = np.random.default_rng(SEED)
    blobs, _ = make_blobs(n_samples=2048, n_features=2, centers=4, cluster_std=0.4, center_box=(-10, 10),
                          random_state=SEED)
    x = np.vstack([blobs, rng.uniform(-12, 12, size=(64, 2))])  # float64 avoids eps-boundary flips
    d_x = cp.asarray(x)

    def fit():
        return DBSCAN(eps=0.5, min_samples=5, calc_core_sample_indices=True).fit(d_x)

    timing = ph.repeat("dbscan_fit", fit, args.warmup, args.repeats)
    db = fit()
    labels, core = cp.asnumpy(db.labels_), np.sort(cp.asnumpy(db.core_sample_indices_))
    sk = SkDBSCAN(eps=0.5, min_samples=5).fit(x)
    pair_d = np.sqrt(((x[:, None] - x[None]) ** 2).sum(axis=2))
    metrics = {"clusters": int(labels.max() + 1), "noise_points": int((labels == -1).sum()),
               "core_points": int(core.size), "sklearn_clusters": int(sk.labels_.max() + 1),
               "pairs_within_1e-9_of_eps": int((np.abs(pair_d - 0.5) < 1e-9).sum() // 2)}
    checks = {"same_partition_as_sklearn": same_partition(labels, sk.labels_),
              "same_noise_points": bool(np.array_equal(labels == -1, sk.labels_ == -1)),
              "same_core_points": bool(np.array_equal(core, np.sort(sk.core_sample_indices_)))}
    return {"catalog_id": "cuml_02", "api": "cuml.cluster.DBSCAN(eps=0.5, min_samples=5)",
            "input": "make_blobs 2048x2 (4 centers, std 0.4) + 64 uniform noise points, float64, seed 20261001",
            "oracle": "sklearn.cluster.DBSCAN same eps/min_samples (min_samples includes the point itself)",
            "tolerance": "exact: partition up to relabeling, noise set, core-point set",
            "checks": checks, "metrics": metrics, "timing": timing}


def pca_case(ph, cp, args):
    from cuml.decomposition import PCA
    from sklearn.decomposition import PCA as SkPCA
    rng = np.random.default_rng(SEED)
    q, _ = np.linalg.qr(rng.standard_normal((64, 64)))
    spectrum = np.geomspace(10.0, 0.1, 64)  # distinct eigenvalues -> components defined up to sign
    x = ((rng.standard_normal((4096, 64)) * spectrum) @ q.T + rng.uniform(-5, 5, 64)).astype(np.float32)
    d_x = cp.asarray(x)

    def fit():
        return PCA(n_components=8, svd_solver="full").fit(d_x)

    timing = ph.repeat("pca_fit", fit, args.warmup, args.repeats)
    pca = fit()
    comps, var = cp.asnumpy(pca.components_), cp.asnumpy(pca.explained_variance_)
    proj = cp.asnumpy(pca.transform(d_x))
    sk = SkPCA(n_components=8, svd_solver="full").fit(x.astype(np.float64))
    ref_proj = sk.transform(x.astype(np.float64))
    cos = np.abs((comps * sk.components_).sum(axis=1)) / np.linalg.norm(comps, axis=1)
    sign = np.sign((comps * sk.components_).sum(axis=1))
    metrics = {"explained_variance_max_rel_err": float(np.abs(var / sk.explained_variance_ - 1).max()),
               "component_min_abs_cos": float(cos.min()),
               "mean_max_abs_err": float(np.abs(cp.asnumpy(pca.mean_) - sk.mean_).max()),
               "transform_max_rel_err": float(np.abs(proj * sign - ref_proj).max() / np.abs(ref_proj).max())}
    checks = {"explained_variance": metrics["explained_variance_max_rel_err"] <= 1e-4,
              "components_up_to_sign": metrics["component_min_abs_cos"] >= 1 - 1e-4,
              "mean": metrics["mean_max_abs_err"] <= 1e-4,
              "transform": metrics["transform_max_rel_err"] <= 1e-4}
    return {"catalog_id": "cuml_03", "api": "cuml.decomposition.PCA(n_components=8, svd_solver='full')",
            "input": "4096x64 float32 Gaussian, geometric spectrum 10..0.1, random rotation + offset, seed 20261001",
            "oracle": "sklearn PCA(svd_solver='full') in float64",
            "tolerance": "explained_variance rel <= 1e-4; |cos| >= 1-1e-4; mean abs <= 1e-4; transform rel <= 1e-4",
            "checks": checks, "metrics": metrics, "timing": timing}


def scaler_case(ph, cp, args):
    from cuml.preprocessing import StandardScaler
    rng = np.random.default_rng(SEED)
    vectors = nc.load_input("vectors.npy")
    scale, shift = rng.uniform(0.5, 20, 64), rng.uniform(-5, 5, 64)
    x = (vectors * scale + shift).astype(np.float32)
    d_x = cp.asarray(x)

    def fit():
        return StandardScaler().fit(d_x)

    timing = ph.repeat("standard_scaler_fit", fit, args.warmup, args.repeats)
    sc = fit()
    out = cp.asnumpy(sc.transform(d_x))
    x64 = x.astype(np.float64)
    mean, std = x64.mean(axis=0), x64.std(axis=0)  # population std (ddof=0), as sklearn
    metrics = {"mean_max_err_in_std_units": float((np.abs(cp.asnumpy(sc.mean_) - mean) / std).max()),
               "scale_max_rel_err": float(np.abs(cp.asnumpy(sc.scale_) / std - 1).max()),
               "transform_max_abs_err": float(np.abs(out - (x64 - mean) / std).max()),
               "ddof1_scale_rel_gap": float(np.sqrt(len(x) / (len(x) - 1)) - 1)}
    checks = {"mean": metrics["mean_max_err_in_std_units"] <= 2e-5, "scale_ddof0": metrics["scale_max_rel_err"] <= 2e-5,
              "transform": metrics["transform_max_abs_err"] <= 2e-4}
    return {"catalog_id": "cuml_05", "api": "cuml.preprocessing.StandardScaler",
            "input": "vectors.npy (4096x64) with seeded per-column scale 0.5..20 and shift -5..5, float32",
            "oracle": "NumPy float64 column mean / population std (sklearn convention)",
            "tolerance": "mean <= 2e-5 std units; scale rel <= 2e-5 (ddof=1 would differ by 1.2e-4); output abs <= 2e-4",
            "checks": checks, "metrics": metrics, "timing": timing}


CASES = {"K-Means": kmeans_case, "DBSCAN": dbscan_case, "PCA": pca_case, "StandardScaler": scaler_case}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--gpu", default="0", help="nvidia-smi index or UUID")
    p.add_argument("--warmup", type=int, default=2)
    p.add_argument("--repeats", type=int, default=10)
    args = p.parse_args()
    gpu = nc.select_gpu(args.gpu)
    import cupy as cp

    ph = nc.Phases()
    operators = {}
    for name, case in CASES.items():
        try:
            op = case(ph, cp, args)
            op["status"] = "PASS" if all(op["checks"].values()) else "FAIL"
        except Exception as exc:  # record and continue with the other operators
            op = {"status": "ERROR", "error": f"{type(exc).__name__}: {exc}", "traceback": traceback.format_exc()}
        operators[name] = op
    passed = all(op["status"] == "PASS" for op in operators.values())
    env = nc.environment(gpu)
    env["packages"].update(versions(PACKAGES))
    record = {"status": "PASS" if passed else "FAIL", "evidence_class": "native_framework_correctness_smoke",
              "framework": FW_DIR.name, "seed": SEED, "environment": env,
              "inputs": nc.input_hashes(["vectors.npy"]), "operators": operators,
              "timing_note": "host wall per call between device-wide syncs; inputs already device-resident (CuPy)"}
    run_dir = nc.write_record(CASE, "native", record)
    for name, op in operators.items():
        med = op.get("timing", {}).get("median")
        print(f"{op['status']:5} {name:15} median {med} ms {op.get('error', '')}")
    print(f"{record['status']} {CASE}; {run_dir}")
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
