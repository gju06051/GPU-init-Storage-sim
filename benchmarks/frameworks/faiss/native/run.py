#!/usr/bin/env python3
"""Faiss GPU native smoke: Flat, IVF-Flat, IVF-PQ search and add/CPU<->GPU conversion vs exact ground truth / CPU."""
import argparse
import statistics
import sys
import time
import traceback
from pathlib import Path

import numpy as np

FW_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(FW_DIR.parents[1] / "scripts"))
import native_common as nc  # noqa: E402  (NumPy-only helpers; this profile has no CuPy)

CASE = f"frameworks/{FW_DIR.name}"
INPUTS = ["vectors.npy", "queries.npy", "ground_truth_ids.npy", "ground_truth_distances.npy"]
K, NLIST, NPROBE, PQ_M, PQ_BITS = 10, 64, 8, 8, 8


def repeat(fn, warmup, repeats):
    """Host wall of a blocking call: Faiss GPU search with NumPy in/out returns after results reach the host."""
    for _ in range(warmup):
        fn()
    samples = []
    for _ in range(repeats):
        start = time.perf_counter()
        fn()
        samples.append((time.perf_counter() - start) * 1e3)
    return {"warmup": warmup, "repeats": repeats, "unit": "ms", "clock": "host_wall_blocking_call",
            "median": round(statistics.median(samples), 5), "min": round(min(samples), 5),
            "max": round(max(samples), 5), "samples": [round(s, 5) for s in samples]}


def timed(fn):
    start = time.perf_counter()
    out = fn()
    return out, round((time.perf_counter() - start) * 1e3, 4)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--gpu", default="0", help="nvidia-smi index or UUID")
    p.add_argument("--warmup", type=int, default=3)
    p.add_argument("--repeats", type=int, default=20)
    args = p.parse_args()
    gpu = nc.select_gpu(args.gpu)
    import faiss

    vectors, queries, truth_ids, truth_dist = (nc.load_input(n) for n in INPUTS)
    dim = vectors.shape[1]
    res = faiss.StandardGpuResources()
    res.setTempMemory(256 << 20)
    phases, operators = {}, {}

    def run_case(name, fn):
        try:
            op = fn()
            op["status"] = "PASS" if all(op["checks"].values()) else "FAIL"
        except Exception as exc:
            op = {"status": "ERROR", "error": f"{type(exc).__name__}: {exc}", "traceback": traceback.format_exc()}
        operators[name] = op

    def flat_case():
        index = faiss.GpuIndexFlatL2(res, dim)
        _, phases["flat_add"] = timed(lambda: index.add(vectors))
        timing = repeat(lambda: index.search(queries, K), args.warmup, args.repeats)
        dist, ids = index.search(queries, K)
        match = nc.topk_match(ids, truth_ids, dist, truth_dist)
        return {"catalog_id": "faiss_01", "api": "faiss.GpuIndexFlatL2.search", "oracle": "fixture CPU exact top-10",
                "tolerance": "same ID set per row (ties excepted) and sorted distances rtol/atol 1e-4",
                "checks": {"recall_at_10_is_1": nc.recall(ids, truth_ids) == 1.0,
                           "distances_close": match["distances_close"]},
                "metrics": {"recall_at_10": nc.recall(ids, truth_ids), **match}, "timing": timing}

    def ivf_case(kind):
        if kind == "flat":
            index = faiss.GpuIndexIVFFlat(res, dim, NLIST, faiss.METRIC_L2)
        else:
            index = faiss.GpuIndexIVFPQ(res, dim, NLIST, PQ_M, PQ_BITS, faiss.METRIC_L2)
        _, phases[f"ivf_{kind}_train"] = timed(lambda: index.train(vectors))
        _, phases[f"ivf_{kind}_add"] = timed(lambda: index.add(vectors))
        index.nprobe = NPROBE
        timing = repeat(lambda: index.search(queries, K), args.warmup, args.repeats)
        dist, ids = index.search(queries, K)
        cpu, phases[f"ivf_{kind}_gpu_to_cpu"] = timed(lambda: faiss.index_gpu_to_cpu(index))
        cpu.nprobe = NPROBE
        cpu_dist, cpu_ids = cpu.search(queries, K)
        vs_cpu = nc.topk_match(ids, cpu_ids, dist, cpu_dist)  # same trained index on the CPU
        index.nprobe = NLIST
        all_dist, all_ids = index.search(queries, K)
        index.nprobe = NPROBE
        checks = {"matches_cpu_same_index": vs_cpu["distances_close"]}
        metrics = {f"recall_at_10_nprobe{NPROBE}": nc.recall(ids, truth_ids),
                   f"recall_at_10_nprobe{NLIST}": nc.recall(all_ids, truth_ids), "vs_cpu_same_index": vs_cpu}
        if kind == "flat":  # scanning every list must be exact
            checks["exhaustive_probe_exact"] = (nc.recall(all_ids, truth_ids) == 1.0
                                                and nc.topk_match(all_ids, truth_ids, all_dist, truth_dist)["distances_close"])
            cid, api, tol = "faiss_02", "faiss.GpuIndexIVFFlat", "exact for nprobe=nlist"
        else:
            cid, api, tol = "faiss_03", "faiss.GpuIndexIVFPQ", f"approximate (M={PQ_M}, {PQ_BITS} bits); recall reported"
        return {"catalog_id": cid, "api": f"{api}(nlist={NLIST}) train/add/search nprobe={NPROBE}",
                "oracle": "same trained index copied to CPU (index_gpu_to_cpu) and searched with the same nprobe; "
                          "fixture exact top-10 for recall",
                "tolerance": f"GPU vs CPU sorted distances rtol/atol 1e-4 (IDs may differ only at ties); {tol}",
                "checks": checks, "metrics": metrics, "timing": timing,
                "note": "PQ/IVF trained on the 4096 database vectors (Faiss warns <39 points per PQ centroid)"
                if kind == "pq" else None}

    def conversion_case():
        cpu_flat = faiss.IndexFlatL2(dim)
        cpu_flat.add(vectors)
        gpu_flat, phases["flat_cpu_to_gpu"] = timed(lambda: faiss.index_cpu_to_gpu(res, 0, cpu_flat))
        direct = faiss.GpuIndexFlatL2(res, dim)
        half = len(vectors) // 2
        direct.add(vectors[:half])
        direct.add(vectors[half:])  # incremental add keeps sequential ids
        d_conv, i_conv = gpu_flat.search(queries, K)
        d_dir, i_dir = direct.search(queries, K)
        d_cpu, i_cpu = cpu_flat.search(queries, K)
        ivf = faiss.GpuIndexIVFFlat(res, dim, NLIST, faiss.METRIC_L2)
        ivf.train(vectors)
        ivf.add(vectors)
        ivf.nprobe = NPROBE
        back = faiss.index_cpu_to_gpu(res, 0, faiss.index_gpu_to_cpu(ivf))  # GPU -> CPU -> GPU round trip
        back.nprobe = NPROBE
        d0, i0 = ivf.search(queries, K)
        d1, i1 = back.search(queries, K)
        checks = {"ntotal": direct.ntotal == gpu_flat.ntotal == len(vectors),
                  "converted_equals_incremental_gpu": bool(np.array_equal(i_conv, i_dir) and np.array_equal(d_conv, d_dir)),
                  "gpu_matches_cpu_flat": nc.topk_match(i_conv, i_cpu, d_conv, d_cpu)["distances_close"],
                  "ivf_round_trip_identical": bool(np.array_equal(i0, i1) and np.array_equal(d0, d1))}
        return {"catalog_id": "faiss_04", "api": "GpuIndex.add (2 chunks), index_cpu_to_gpu, index_gpu_to_cpu",
                "oracle": "CPU IndexFlatL2 and the pre-conversion GPU index",
                "tolerance": "bitwise-identical results after conversion/round trip; GPU vs CPU flat distances 1e-4",
                "scope": "single GPU only; multi-GPU shard/replica not run (one-GPU policy)", "checks": checks,
                "metrics": {"ntotal": int(direct.ntotal)}, "timing": None}

    run_case("GPU Flat search", flat_case)
    run_case("GPU IVF-Flat", lambda: ivf_case("flat"))
    run_case("GPU IVF-PQ", lambda: ivf_case("pq"))
    run_case("Index add / conversion", conversion_case)
    passed = all(op["status"] == "PASS" for op in operators.values())
    cc = nc._run(["nvidia-smi", "-i", gpu["uuid"], "--query-gpu=compute_cap", "--format=csv,noheader"])
    env = {"python": sys.version.split()[0], "executable": sys.executable, "gpu": {**gpu, "compute_capability": cc},
           "packages": {"faiss": faiss.__version__, "numpy": np.__version__},
           "faiss_compile_options": faiss.get_compile_options(), "faiss_visible_gpus": faiss.get_num_gpus(),
           "conda_lock": "env/profiles/faiss.lock.txt (faiss-gpu 1.14.1 py3.12 cuda12.6, pytorch channel)"}
    record = {"status": "PASS" if passed else "FAIL", "evidence_class": "native_framework_correctness_smoke",
              "framework": FW_DIR.name, "config": {"k": K, "nlist": NLIST, "nprobe": NPROBE, "pq_m": PQ_M,
                                                   "pq_bits": PQ_BITS, "metric": "L2 (squared)"},
              "environment": env, "inputs": nc.input_hashes(INPUTS), "operators": operators, "phases_ms": phases,
              "timing_note": "search timings include query H2D and result D2H (blocking NumPy API); "
                             "train/add/transfer are separate phases"}
    run_dir = nc.write_record(CASE, "native", record)
    for name, op in operators.items():
        med = (op.get("timing") or {}).get("median")
        print(f"{op['status']:5} {name:24} median {med} ms {op.get('metrics', '')} {op.get('error', '')}"[:400])
    print(f"{record['status']} {CASE}; {run_dir}")
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
