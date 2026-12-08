#!/usr/bin/env python3
"""18 native: cuML DBSCAN on seeded 2-D blobs + noise, checked against scikit-learn DBSCAN in float64.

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


def make_points(cfg):
    """Blobs in center order (centers redrawn until every pair is > 6 apart), then uniform noise."""
    rng = np.random.default_rng(cfg["seed"])
    k, draws = cfg["centers"], 0
    while True:
        draws += 1
        centers = rng.uniform(-10, 10, size=(k, 2))
        if np.linalg.norm(centers[:, None] - centers[None], axis=2)[np.triu_indices(k, 1)].min() > 6:
            break
    per = cfg["n_points"] // k
    blobs = [c + rng.normal(0, cfg["std"], size=(per, 2)) for c in centers]
    noise = rng.uniform(-12, 12, size=(cfg["n_noise"], 2))
    return np.concatenate(blobs + [noise]).astype(cfg["dtype"]), centers, draws


def same_partition(a, b):
    """True when two labelings induce the same partition (bijective label map, noise -1 must match)."""
    if not np.array_equal(a == -1, b == -1):
        return False
    pairs = set(zip(a[a >= 0].tolist(), b[b >= 0].tolist()))
    return len(pairs) == len({p[0] for p in pairs}) == len({p[1] for p in pairs})


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--gpu", default="0", help="nvidia-smi index or UUID")
    p.add_argument("--warmup", type=int, default=3)
    p.add_argument("--repeats", type=int, default=20)
    args = p.parse_args()
    gpu = nc.select_gpu(args.gpu)
    import cupy as cp
    from cuml.cluster import DBSCAN
    from sklearn.cluster import DBSCAN as SkDBSCAN

    cfg = nc.load_config(CASE_DIR)
    eps, min_samples = cfg["eps"], cfg["min_samples"]
    ph = nc.Phases()
    with ph.phase("generate_inputs_host"):
        x, centers, draws = make_points(cfg)
    with ph.phase("h2d"):
        d_x = cp.asarray(x)
    model = DBSCAN(eps=eps, min_samples=min_samples)

    def run():
        return model.fit_predict(d_x)

    with ph.phase("first_fit_predict"):
        run()
    timing = ph.repeat("fit_predict", run, args.warmup, args.repeats)
    d_labels = run()
    with ph.phase("d2h"):
        labels = cp.asnumpy(d_labels).astype(np.int32)
        core_cuml = np.zeros(len(x), dtype=bool)
        core_cuml[cp.asnumpy(model.core_sample_indices_)] = True
    sk = SkDBSCAN(eps=eps, min_samples=min_samples).fit(x.astype(np.float64))
    sk_labels = sk.labels_.astype(np.int32)
    core_sk = np.zeros(len(x), dtype=bool)
    core_sk[sk.core_sample_indices_] = True

    # Pair classification: float64 distance vs float32 (dx*dx + dy*dy) <= eps*eps, each op rounded to float32
    x64 = x.astype(np.float64)
    d64 = np.sqrt(((x64[:, None, :] - x64[None]) ** 2).sum(axis=2))
    dx, dy = x[:, None, 0] - x[None, :, 0], x[:, None, 1] - x[None, :, 1]
    adj32 = (dx * dx + dy * dy) <= np.float32(eps) * np.float32(eps)
    adj64 = d64 <= eps
    upper = np.triu_indices(len(x), 1)
    near_eps_pairs = int((np.abs(d64[upper] - eps) <= 1e-6).sum())
    fp32_mismatch_pairs = int((adj32 != adj64)[upper].sum())
    core_fp64 = adj64.sum(axis=1) >= min_samples  # neighbourhood includes the point itself (sklearn definition)
    # Border points next to core points of >= 2 clusters: their label depends on traversal order
    border = ~core_fp64 & (adj64 & core_fp64[None, :]).any(axis=1)
    ambiguous = int(sum(np.unique(sk_labels[adj64[i] & core_fp64]).size >= 2 for i in np.flatnonzero(border)))
    n_clusters, n_noise = int(np.unique(labels[labels >= 0]).size), int((labels == -1).sum())
    checks = {"same_partition_as_sklearn": same_partition(labels, sk_labels),
              "same_noise_set": bool(np.array_equal(labels == -1, sk_labels == -1)),
              "same_core_set_cuml_sklearn": bool(np.array_equal(core_cuml, core_sk)),
              "core_set_matches_fp64_count": bool(np.array_equal(core_sk, core_fp64)),
              "no_pair_within_1e-6_of_eps": near_eps_pairs == 0,
              "fp32_pair_classification_equals_fp64": fp32_mismatch_pairs == 0,
              "no_ambiguous_border_points": ambiguous == 0}
    passed = all(checks.values())
    core_mask = core_cuml.astype(np.uint8)
    generated = {"generator": "make_points in native/run.py (numpy default_rng(seed))", "center_draws": draws,
                 "centers": centers.tolist(), "points_sha256": nc.sha256_array(x)}
    nc.export_derived(
        CASE, {"points": x, "cuml_labels": labels, "sklearn_labels": sk_labels, "core_mask": core_mask},
        meta={"source": f"{CASE} native run.py", "inputs": generated, "eps": eps, "min_samples": min_samples,
              "n_clusters": n_clusters, "n_noise": n_noise, "ambiguous_border_points": ambiguous,
              "layout": {"points": "[N, 2] float32: blobs in center order (n_points / centers each), then noise",
                         "labels": "cluster id per point, -1 = noise; cuML and sklearn numberings may differ",
                         "core_mask": "1 = core point (>= min_samples points within eps, including itself)",
                         "neighbourhood": "squared L2 <= eps*eps (inclusive)"}})
    record = {
        "status": "PASS" if passed else "FAIL", "evidence_class": "native_framework_correctness_fixture",
        "api": "cuml.cluster.DBSCAN(eps, min_samples).fit_predict", "config": cfg,
        "environment": nc.environment(gpu, {n: importlib.metadata.version(n) for n in ("scikit-learn", "scipy")}),
        "inputs": generated,
        "oracle": {"sklearn": "sklearn.cluster.DBSCAN same eps/min_samples on float64 points",
                   "clusters": n_clusters, "noise_points": n_noise, "core_points": int(core_cuml.sum()),
                   "sklearn_clusters": int(np.unique(sk_labels[sk_labels >= 0]).size),
                   "border_points": int(border.sum()), "ambiguous_border_points": ambiguous,
                   "pairs_within_1e-6_of_eps": near_eps_pairs, "fp32_vs_fp64_pair_mismatches": fp32_mismatch_pairs,
                   "min_abs_pair_distance_minus_eps": float(np.abs(d64[upper] - eps).min()),
                   "checks": checks, "failed_checks": [n for n, ok in checks.items() if not ok]},
        "access": {"points": int(len(x)), "point_bytes": int(x.nbytes), "pair_distances": int(len(x) ** 2)},
        "phases_ms": ph.phases, "timing": timing,
        "outputs": {"labels_sha256": nc.sha256_array(labels), "core_mask_sha256": nc.sha256_array(core_mask)},
    }
    run_dir = nc.write_record(CASE, "native", record)
    print(f"{record['status']} {CASE} fit_predict median {timing['median']} ms clusters {n_clusters} noise {n_noise} "
          f"failed {record['oracle']['failed_checks']}; {run_dir}")
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
