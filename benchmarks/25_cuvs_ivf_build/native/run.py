#!/usr/bin/env python3
"""25 native: cuVS IVF-Flat index construction (balanced k-means + list fill); exports centers and lists for BaM.

The serialized index is read with 02's parser (02_cuvs_ivf_flat/native/run.py: parse_index, deinterleave, veclen).
"""
import argparse
import importlib.util
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True  # importing 02's runner must not write into 02_cuvs_ivf_flat/
CASE_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CASE_DIR.parent / "scripts"))
import native_common as nc  # noqa: E402

CASE = CASE_DIR.name
INPUTS = ["vectors.npy"]
TIE = 1e-4  # float64 squared-L2 gap at or below which the best and second-best centers count as tied
_spec = importlib.util.spec_from_file_location("ivf_flat_02_native", CASE_DIR.parent / "02_cuvs_ivf_flat/native/run.py")
ivf02 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ivf02)


def parse(ivf_flat, index):
    """Serialize (v5, with dataset) and parse with 02's reader."""
    with tempfile.NamedTemporaryFile(suffix=".ivf") as tmp:
        ivf_flat.save(tmp.name, index, include_dataset=True)
        raw = Path(tmp.name).read_bytes()
    return ivf02.parse_index(raw), raw


def labels_of(parsed, n):
    labels = np.full(n, -1, dtype=np.int64)
    for lst, ind in enumerate(parsed["indices"]):
        labels[ind] = lst
    return labels


def nearest_check(vectors, centers, labels):
    """Each vector's list vs its float64 nearest center; rows whose two best centers are within TIE are ties."""
    v64 = vectors.astype(np.float64)
    dist = np.stack([((v64 - c) ** 2).sum(axis=1) for c in centers.astype(np.float64)], axis=1)
    rows = np.arange(len(vectors))
    two = np.argsort(dist, axis=1, kind="stable")[:, :2]
    best, second = dist[rows, two[:, 0]], dist[rows, two[:, 1]]
    tie, off = second - best <= TIE, labels != two[:, 0]
    return {"tie_tolerance": TIE, "tie_rows": int(tie.sum()), "tie_row_ids": np.flatnonzero(tie).tolist(),
            "labels_not_fp64_nearest": int(off.sum()), "mismatches_outside_ties": int((off & ~tie).sum()),
            "max_label_minus_best_distance": float((dist[rows, labels] - best).max()),
            "min_best_second_gap": float((second - best).min())}


def compare(a, b, n):
    """Index state of b vs a: centers bitwise, list sizes, list membership, within-list order."""
    return {"centers_bitwise_equal": bool(np.array_equal(a["centers"], b["centers"])),
            "centers_max_abs_diff": float(np.abs(a["centers"].astype(np.float64) - b["centers"]).max()),
            "list_sizes_equal": bool(np.array_equal(a["sizes"], b["sizes"])),
            "vectors_in_different_list": int((labels_of(a, n) != labels_of(b, n)).sum()),
            "within_list_order_equal": all(np.array_equal(x, y) for x, y in zip(a["indices"], b["indices"]))}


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
    ph = nc.Phases()
    with ph.phase("load_inputs_host"):
        vectors = nc.load_input("vectors.npy")
    n, dim = vectors.shape
    with ph.phase("h2d"):
        d_vectors, d_ids = cp.asarray(vectors), cp.arange(n, dtype=cp.int64)
    common = {k: cfg[k] for k in ("n_lists", "metric", "kmeans_n_iters", "kmeans_trainset_fraction")}
    full = ivf_flat.IndexParams(add_data_on_build=True, **common)
    train_only = ivf_flat.IndexParams(add_data_on_build=False, **common)
    with ph.phase("first_build"):
        index = ivf_flat.build(full, d_vectors)
    build_t = ph.repeat("build", lambda: ivf_flat.build(full, d_vectors), args.warmup, args.repeats)
    # Split construction: every timed training leaves one empty trained index for one timed extend
    trained, extended = [], []
    train_t = ph.repeat("train", lambda: trained.append(ivf_flat.build(train_only, d_vectors)),
                        args.warmup, args.repeats)
    extend_t = ph.repeat("extend", lambda: extended.append(ivf_flat.extend(trained.pop(), d_vectors, d_ids)),
                         args.warmup, args.repeats)

    with ph.phase("serialize_parse"):
        parsed, raw = parse(ivf_flat, index)
    ext, _ = parse(ivf_flat, extended[-1])
    rebuilt, _ = parse(ivf_flat, ivf_flat.build(full, d_vectors))

    sizes = parsed["sizes"].astype(np.int64)
    offsets = np.concatenate([[0], np.cumsum(sizes)]).astype(np.int64)
    list_indices = np.concatenate(parsed["indices"]).astype(np.int64)
    labels = labels_of(parsed, n)
    nearest = nearest_check(vectors, parsed["centers"], labels)
    ext_nearest = nearest_check(vectors, ext["centers"], labels_of(ext, n))
    checks = {"index_shape_matches_config": parsed["n_lists"] == cfg["n_lists"] and parsed["dim"] == dim
              and parsed["size"] == n and int(sizes.sum()) == n,
              "lists_partition_dataset": bool(np.array_equal(np.sort(list_indices), np.arange(n))),
              "deinterleaved_rows_equal_dataset": all(
                  np.array_equal(ivf02.deinterleave(block, size, dim), vectors[ind])
                  for block, size, ind in zip(parsed["data"], sizes, parsed["indices"])),
              "labels_fp64_nearest_outside_ties": nearest["mismatches_outside_ties"] == 0}
    passed = all(checks.values())

    group_rows, veclen = ivf02.GROUP, ivf02.veclen(dim)
    timings = {"unit": "ms", "statistic": f"median of {args.repeats} after {args.warmup} warmup",
               "build": build_t["median"], "train": train_t["median"], "extend": extend_t["median"]}
    layout = {"ivf_centers": "[n_lists, dim] float32; row l is the center of list l",
              "cuvs_labels": "[n] int64; list of each dataset row",
              "cuvs_list_sizes": "[n_lists] int64; unpadded list sizes",
              "cuvs_list_offsets": "[n_lists+1] int64; unpadded prefix sums of cuvs_list_sizes",
              "cuvs_list_indices": "[n] int64; dataset rows grouped by list (list order), cuVS within-list order "
                                   "(atomicAdd in build_index_kernel, not deterministic run to run)",
              "interleaved": "cuVS list data: groups of group_rows rows, each group stored as [dim/veclen][group_rows]"
                             "[veclen]; lists padded to a multiple of group_rows"}
    nc.export_derived(
        CASE,
        {"ivf_centers": parsed["centers"], "cuvs_labels": labels, "cuvs_list_sizes": sizes,
         "cuvs_list_offsets": offsets, "cuvs_list_indices": list_indices},
        meta={"source": f"{CASE} native run.py", "inputs": nc.input_hashes(INPUTS), "n_lists": parsed["n_lists"],
              "dim": dim, "group_rows": group_rows, "veclen": veclen, "metric": cfg["metric"],
              "tie_tolerance": TIE, "tie_rows": nearest["tie_rows"], "tie_row_ids": nearest["tie_row_ids"],
              "list_size_min": int(sizes.min()), "list_size_max": int(sizes.max()),
              "timings": timings, "layout": layout})
    padded = int(sum(block.shape[0] for block in parsed["data"]))
    record = {
        "status": "PASS" if passed else "FAIL", "evidence_class": "native_framework_correctness_fixture",
        "api": "cuvs.neighbors.ivf_flat.build (add_data_on_build=True); build(add_data_on_build=False) + extend",
        "config": cfg, "environment": nc.environment(gpu), "inputs": nc.input_hashes(INPUTS),
        "index": {"n_lists": parsed["n_lists"], "dim": parsed["dim"], "size": parsed["size"],
                  "metric_code": parsed["metric"], "adaptive_centers": parsed["adaptive_centers"],
                  "conservative_memory_allocation": parsed["conservative_memory_allocation"],
                  "list_sizes": sizes, "list_sizes_min_max": [int(sizes.min()), int(sizes.max())],
                  "padded_rows": padded, "group_rows": group_rows, "veclen": veclen,
                  "serialized_bytes": len(raw), "serialized_sha256": nc.sha256_bytes(raw)},
        "oracle": {"nearest_center": nearest, "checks": checks,
                   "failed_checks": [k for k, ok in checks.items() if not ok]},
        "split_build": {"note": "train (add_data_on_build=False) + extend(ids 0..n-1) vs the exported one-shot build; "
                                "a second one-shot build shows the run-to-run variation of the same path",
                        "extend_vs_one_shot": compare(parsed, ext, n),
                        "rebuild_vs_one_shot": compare(parsed, rebuilt, n),
                        "extended_nearest_center": {k: v for k, v in ext_nearest.items() if k != "tie_row_ids"}},
        "phases_ms": ph.phases, "timing": {"build": build_t, "train": train_t, "extend": extend_t},
        "outputs": {"centers_sha256": nc.sha256_array(parsed["centers"]), "labels_sha256": nc.sha256_array(labels),
                    "list_indices_sha256": nc.sha256_array(list_indices)},
    }
    run_dir = nc.write_record(CASE, "native", record)
    print(f"{record['status']} {CASE} build median {timings['build']} ms (train {timings['train']} + extend "
          f"{timings['extend']}); tie rows {nearest['tie_rows']}, mismatches outside ties "
          f"{nearest['mismatches_outside_ties']}; failed {record['oracle']['failed_checks']}; {run_dir}")
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
