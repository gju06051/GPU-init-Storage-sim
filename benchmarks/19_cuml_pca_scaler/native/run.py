#!/usr/bin/env python3
"""19 native: cuML StandardScaler fit/transform and PCA fit on a seeded low-rank matrix vs scikit-learn float64.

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


def make_matrix(cfg):
    """X = (Z * spectrum) @ R + offset: Gaussian Z, geometric spectrum 10..0.1, random orthogonal R; float32."""
    rng = np.random.default_rng(cfg["seed"])
    z = rng.normal(size=(cfg["rows"], cfg["dim"]))
    spectrum = np.geomspace(10, 0.1, cfg["dim"])
    r, _ = np.linalg.qr(rng.normal(size=(cfg["dim"], cfg["dim"])))
    offset = rng.uniform(-5, 5, cfg["dim"])
    return ((z * spectrum) @ r + offset).astype(np.float32)


def rel(a, b):
    """Largest element-wise relative error of a against reference b."""
    return float(np.abs(np.asarray(a, dtype=np.float64) / b - 1).max())


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--gpu", default="0", help="nvidia-smi index or UUID")
    p.add_argument("--warmup", type=int, default=3)
    p.add_argument("--repeats", type=int, default=20)
    args = p.parse_args()
    gpu = nc.select_gpu(args.gpu)
    import cupy as cp
    from cuml.decomposition import PCA
    from cuml.preprocessing import StandardScaler
    from sklearn.decomposition import PCA as SkPCA
    from sklearn.preprocessing import StandardScaler as SkStandardScaler

    cfg = nc.load_config(CASE_DIR)
    ph = nc.Phases()
    with ph.phase("generate_inputs_host"):
        x = make_matrix(cfg)
    with ph.phase("h2d"):
        d_x = cp.asarray(x)
    scaler = StandardScaler()
    pca = PCA(n_components=cfg["n_components"], svd_solver="full")
    with ph.phase("first_scaler_fit"):
        scaler.fit(d_x)
    with ph.phase("first_pca_fit"):
        pca.fit(d_x)
    timing = {name: ph.repeat(name, fn, args.warmup, args.repeats)
              for name, fn in (("scaler_fit", lambda: scaler.fit(d_x)),
                               ("scaler_transform", lambda: scaler.transform(d_x)),
                               ("pca_fit", lambda: pca.fit(d_x)))}
    d_y = scaler.transform(d_x)
    with ph.phase("d2h"):
        mean, scale, y = (cp.asnumpy(a) for a in (scaler.mean_, scaler.scale_, d_y))
        ev, comps, pmean = (cp.asnumpy(a) for a in (pca.explained_variance_, pca.components_, pca.mean_))
    native_dtypes = {n: str(a.dtype) for n, a in (("scaler_mean", mean), ("scaler_scale", scale), ("scaler_out", y),
                                                  ("pca_explained_variance", ev), ("pca_components", comps),
                                                  ("pca_mean", pmean))}

    x64 = x.astype(np.float64)
    sk_scaler = SkStandardScaler().fit(x64)  # population std (ddof 0)
    sk_pca = SkPCA(n_components=cfg["n_components"], svd_solver="full").fit(x64)  # variance with n-1
    cos = np.abs((comps * sk_pca.components_).sum(axis=1)) / (
        np.linalg.norm(comps.astype(np.float64), axis=1) * np.linalg.norm(sk_pca.components_, axis=1))
    metrics = {"scaler_mean_max_rel_err": rel(mean, sk_scaler.mean_),
               "scaler_scale_max_rel_err": rel(scale, sk_scaler.scale_),
               "scaler_out_max_abs_err": float(np.abs(y - sk_scaler.transform(x64)).max()),
               "pca_explained_variance_max_rel_err": rel(ev, sk_pca.explained_variance_),
               "pca_component_min_abs_cos": float(cos.min()),
               "pca_mean_max_abs_err": float(np.abs(pmean - sk_pca.mean_).max()),
               "min_abs_column_mean": float(np.abs(sk_scaler.mean_).min()),
               "ddof_gap_scale_rel": float(np.sqrt(len(x) / (len(x) - 1)) - 1),  # what a ddof mix-up would show
               "ddof_gap_variance_rel": float(len(x) / (len(x) - 1) - 1)}
    checks = {"scaler_mean_rel_le_1e-5": metrics["scaler_mean_max_rel_err"] <= 1e-5,
              "scaler_scale_rel_le_1e-5": metrics["scaler_scale_max_rel_err"] <= 1e-5,
              "scaler_out_abs_le_1e-4": metrics["scaler_out_max_abs_err"] <= 1e-4,
              "pca_explained_variance_rel_le_1e-4": metrics["pca_explained_variance_max_rel_err"] <= 1e-4,
              "pca_components_abs_cos_ge_1-1e-4": metrics["pca_component_min_abs_cos"] >= 1 - 1e-4,
              "pca_mean_abs_le_1e-4": metrics["pca_mean_max_abs_err"] <= 1e-4,
              "output_shapes": y.shape == x.shape and comps.shape == (cfg["n_components"], cfg["dim"])}
    passed = all(checks.values())
    generated = {"generator": "make_matrix in native/run.py (numpy default_rng(seed); Z, then R, then offset)",
                 "X_sha256": nc.sha256_array(x)}
    nc.export_derived(
        CASE,
        {"X": x, "scaler_mean": mean.astype(np.float64), "scaler_scale": scale.astype(np.float64),
         "scaler_out": y.astype(np.float32), "pca_explained_variance": ev.astype(np.float64),
         "pca_components": comps.astype(np.float32), "pca_mean": pmean.astype(np.float64)},
        meta={"source": f"{CASE} native run.py", "inputs": generated, "n_components": cfg["n_components"],
              "native_dtypes": native_dtypes,
              "layout": {"X": "[rows, dim] float32 input",
                         "scaler_mean / scaler_scale": "cuML StandardScaler mean_ / scale_ (population std, ddof 0)",
                         "scaler_out": "cuML transform(X) = (X - mean) / scale",
                         "pca_explained_variance": "cuML PCA explained_variance_ (n-1 denominator), descending",
                         "pca_components": "[n_components, dim] cuML components_ (rows = axes, sign as cuML returns)",
                         "pca_mean": "cuML PCA mean_",
                         "widening": "arrays exported wider than native_dtypes are exact float32 -> float64 casts"}})
    record = {
        "status": "PASS" if passed else "FAIL", "evidence_class": "native_framework_correctness_fixture",
        "api": "cuml.preprocessing.StandardScaler fit / transform; cuml.decomposition.PCA(svd_solver='full') fit",
        "config": cfg,
        "environment": nc.environment(gpu, {n: importlib.metadata.version(n) for n in ("scikit-learn", "scipy")}),
        "inputs": generated,
        "oracle": {"reference": "sklearn StandardScaler / PCA(svd_solver='full') on float64 X", **metrics,
                   "native_dtypes": native_dtypes, "checks": checks,
                   "failed_checks": [n for n, ok in checks.items() if not ok]},
        "access": {"rows": int(len(x)), "matrix_bytes": int(x.nbytes)},
        "phases_ms": ph.phases, "timing": timing,
        "outputs": {"scaler_out_sha256": nc.sha256_array(y), "pca_components_sha256": nc.sha256_array(comps)},
    }
    run_dir = nc.write_record(CASE, "native", record)
    print(f"{record['status']} {CASE} median ms " + " ".join(f"{n} {t['median']}" for n, t in timing.items())
          + f" failed {record['oracle']['failed_checks']}; {run_dir}")
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
