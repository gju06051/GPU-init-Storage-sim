#!/usr/bin/env python3
"""11 native: Faiss GPU IVF-PQ train/add/search; exports the trained centroids and PQ-coded lists for BaM.

Run with the faiss profile (benchmarks/.venvs/faiss: faiss-gpu 1.14.1, Python 3.12, no CuPy).
"""
import argparse
import sys
from pathlib import Path

import numpy as np

CASE_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CASE_DIR.parent / "scripts"))
import native_common as nc  # noqa: E402  (NumPy-only helpers; this profile has no CuPy)

CASE = CASE_DIR.name
INPUTS = ["vectors.npy", "queries.npy", "ground_truth_ids.npy"]
FLAGS = ("useFloat16LookupTables", "usePrecomputedTables", "interleavedLayout", "useMMCodeDistance", "use_cuvs",
         "indicesOptions")


def replay(queries, coarse, pq, offsets, codes, ids, nprobe, k):
    """Float64 IVF-PQ search from the exported arrays only: nearest lists, residual LUT, sum of M LUT entries."""
    q64, coarse, pq = queries.astype(np.float64), coarse.astype(np.float64), pq.astype(np.float64)
    m_idx = np.arange(pq.shape[0])
    probes = np.argsort(((q64[:, None, :] - coarse[None]) ** 2).sum(axis=2), axis=1, kind="stable")[:, :nprobe]
    out_ids, out_dist = [], []
    for q, lists in zip(q64, probes):
        cand, dist = [], []
        for lst in lists:
            lut = (((q - coarse[lst]).reshape(pq.shape[0], 1, -1) - pq) ** 2).sum(axis=2)  # [M, 2^nbits]
            span = slice(offsets[lst], offsets[lst + 1])
            cand.append(ids[span])
            dist.append(lut[m_idx, codes[span]].sum(axis=1))
        cand, dist = np.concatenate(cand), np.concatenate(dist)
        order = np.argsort(dist, kind="stable")[:k]
        out_ids.append(cand[order])
        out_dist.append(dist[order])
    return np.array(out_ids), np.array(out_dist), probes


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--gpu", default="0", help="nvidia-smi index or UUID")
    p.add_argument("--warmup", type=int, default=3)
    p.add_argument("--repeats", type=int, default=20)
    args = p.parse_args()
    gpu = nc.select_gpu(args.gpu)
    import faiss

    cfg = nc.load_config(CASE_DIR)
    dim, k, nlist, nprobe, M, nbits = (cfg[n] for n in ("dim", "k", "nlist", "nprobe", "M", "nbits"))
    ph = nc.Phases(sync=lambda: None)  # Faiss calls with NumPy in/out return only after results reach the host
    with ph.phase("load_inputs_host"):
        vectors, queries, truth_ids = (nc.load_input(n) for n in INPUTS)
    res = faiss.StandardGpuResources()
    res.setTempMemory(256 << 20)
    gcfg = faiss.GpuIndexIVFPQConfig()
    gcfg.useFloat16LookupTables = False  # fp32 residual distance tables
    gcfg.usePrecomputedTables = False  # LUT from the residual q - c for every probed list
    if hasattr(gcfg, "interleavedLayout"):
        gcfg.interleavedLayout = False
    flags = {n: getattr(gcfg, n) for n in FLAGS if hasattr(gcfg, n)}
    index = faiss.GpuIndexIVFPQ(res, dim, nlist, M, nbits, faiss.METRIC_L2, gcfg)
    seeds = {"coarse_kmeans_seed": index.cp.seed, "pq_kmeans_seed": index.pq.cp.seed}
    with ph.phase("train"):
        index.train(vectors)
    with ph.phase("add"):
        index.add(vectors)
    index.nprobe = nprobe

    def run():
        return index.search(queries, k)

    with ph.phase("first_search"):
        run()
    timing = ph.repeat("search", run, args.warmup, args.repeats)
    distances, ids = run()
    _, gpu_probes = index.quantizer.search(queries, nprobe)  # coarse step of the search above
    index.nprobe = nlist
    _, exhaustive_ids = index.search(queries, k)
    index.nprobe = nprobe
    with ph.phase("gpu_to_cpu"):
        cpu = faiss.index_gpu_to_cpu(index)
    cpu.nprobe = nprobe
    with ph.phase("cpu_search"):
        cpu_distances, cpu_ids = cpu.search(queries, k)

    # Index state for the port: coarse centroids, PQ codebooks, CPU-format lists concatenated in list order
    code_size = int(cpu.code_size)
    coarse = index.quantizer.reconstruct_n(0, nlist)
    pq = faiss.vector_to_array(index.pq.centroids).reshape(M, 1 << nbits, dim // M)
    inv = cpu.invlists
    sizes = np.array([inv.list_size(lst) for lst in range(nlist)], dtype=np.int64)
    offsets = np.concatenate([[0], np.cumsum(sizes)]).astype(np.int64)
    codes = np.zeros((int(offsets[-1]), code_size), dtype=np.uint8)
    list_ids = np.zeros(int(offsets[-1]), dtype=np.int64)
    gpu_lists_equal = True
    for lst, n in enumerate(sizes.tolist()):
        if n == 0:
            continue
        span = slice(offsets[lst], offsets[lst + 1])
        codes[span] = faiss.rev_swig_ptr(inv.get_codes(lst), n * code_size).reshape(n, code_size)
        list_ids[span] = faiss.rev_swig_ptr(inv.get_ids(lst), n)
        gpu_lists_equal &= (index.getListLength(lst) == n
                            and np.array_equal(faiss.vector_to_array(index.getListVectorData(lst, False)),
                                               codes[span].ravel())
                            and np.array_equal(faiss.vector_to_array(index.getListIndices(lst)), list_ids[span]))

    vs_cpu = nc.topk_match(ids, cpu_ids, distances, cpu_distances, rtol=1e-3, atol=1e-3)
    rep_ids, rep_dist, rep_probes = replay(queries, coarse, pq, offsets, codes, list_ids, nprobe, k)
    vs_replay = nc.topk_match(ids, rep_ids, distances, rep_dist)
    recall_probe, recall_all = nc.recall(ids, truth_ids), nc.recall(exhaustive_ids, truth_ids)
    checks = {"by_residual": bool(cpu.by_residual),
              "code_size_equals_M": int(cpu.pq.code_size) == code_size == M,
              "gpu_cpu_same_id_set_every_row": vs_cpu["same_id_set_rows"] == len(ids),
              "gpu_cpu_distances_close_1e-3": vs_cpu["distances_close"],
              f"recall_at_{k}_nprobe{nprobe}_above_0.2": recall_probe > 0.2,
              "lists_partition_dataset": bool(np.array_equal(np.sort(list_ids), np.arange(len(vectors)))),
              "exported_lists_equal_gpu_lists": bool(gpu_lists_equal),
              "fp64_replay_of_export_matches_gpu": vs_replay["same_id_set_rows"] == len(ids)
              and vs_replay["distances_close"]}
    passed = all(checks.values())
    layout = {"coarse_centroids": "[nlist, dim] float32; row l is the centroid of list l",
              "pq_centroids": "[M, 2^nbits, dim/M] float32; codebook m covers dims [m*dsub, (m+1)*dsub)",
              "list_offsets": "[nlist+1] int64; list l occupies vectors [offsets[l], offsets[l+1])",
              "list_codes": "[ntotal, M] uint8, CPU (non-interleaved) format; byte m = PQ code of residual slice m",
              "list_ids": "[ntotal] int64 dataset row of each coded vector, same order as list_codes",
              "distance": "sum_m ||(q - coarse[l])[m*dsub:(m+1)*dsub] - pq_centroids[m, code[m]]||^2 (squared L2)",
              "results": "native_*/cpu_*: GPU/CPU-copy top-k at nprobe, ascending; exhaustive_ids: GPU nprobe=nlist"}
    nc.export_derived(
        CASE,
        {"coarse_centroids": coarse, "pq_centroids": pq, "list_offsets": offsets, "list_codes": codes,
         "list_ids": list_ids, "native_ids": ids, "native_distances": distances, "cpu_ids": cpu_ids,
         "cpu_distances": cpu_distances, "exhaustive_ids": exhaustive_ids},
        meta={"source": f"{CASE} native run.py", "inputs": nc.input_hashes(INPUTS), "faiss_version": faiss.__version__,
              "gpu_index_config": flags, "by_residual": bool(cpu.by_residual), "code_size": code_size,
              "metric": "L2 (squared distances)", "nlist": nlist, "nprobe": nprobe, "M": M, "nbits": nbits,
              "dsub": dim // M, "k": k, "cpu_use_precomputed_table": int(cpu.use_precomputed_table),
              "layout": layout})
    env = nc.environment(gpu, {"faiss": faiss.__version__})
    env["faiss_compile_options"] = faiss.get_compile_options()
    scanned = int(sizes[gpu_probes].sum())
    record = {
        "status": "PASS" if passed else "FAIL", "evidence_class": "native_framework_correctness_fixture",
        "api": "faiss.GpuIndexIVFPQ train / add / search (fp32 LUT, no precomputed tables, non-interleaved)",
        "config": cfg, "environment": env, "inputs": nc.input_hashes(INPUTS),
        "index": {"ntotal": int(index.ntotal), "code_size": code_size, "by_residual": bool(cpu.by_residual),
                  "list_sizes_min_max": [int(sizes.min()), int(sizes.max())], "gpu_index_config": flags,
                  "cpu_copy_use_precomputed_table": int(cpu.use_precomputed_table), **seeds},
        "oracle": {"gpu_vs_cpu_copy_same_nprobe": vs_cpu, f"recall_at_{k}_nprobe{nprobe}": recall_probe,
                   f"recall_at_{k}_nprobe{nlist}": recall_all, "fp64_replay_of_export_vs_gpu": vs_replay,
                   "coarse_probe_rows_equal_fp64": int((np.sort(gpu_probes, 1) == np.sort(rep_probes, 1))
                                                       .all(axis=1).sum()),
                   "checks": checks, "failed_checks": [n for n, ok in checks.items() if not ok]},
        "access": {"probed_lists": int(gpu_probes.size), "scanned_codes": scanned,
                   "scanned_code_bytes": scanned * code_size, "code_table_bytes": int(codes.nbytes),
                   "fraction_of_codes_per_query": round(scanned / len(queries) / len(vectors), 4)},
        "phases_ms": ph.phases, "timing": timing,
        "timing_note": "host wall of the blocking NumPy-in/out search (includes query H2D and result D2H); "
                       "no CuPy in this profile, so phase sync is a no-op",
        "outputs": {"ids_sha256": nc.sha256_array(ids), "distances_sha256": nc.sha256_array(distances)},
    }
    run_dir = nc.write_record(CASE, "native", record)
    print(f"{record['status']} {CASE} search median {timing['median']} ms recall@{k} nprobe{nprobe} "
          f"{recall_probe:.4f} nprobe{nlist} {recall_all:.4f} failed {record['oracle']['failed_checks']}; {run_dir}")
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
