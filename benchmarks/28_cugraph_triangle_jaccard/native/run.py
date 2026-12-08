#!/usr/bin/env python3
"""28 native: cuGraph triangle_count and jaccard (every undirected edge u < v as a vertex pair) on email-Eu-core.

Oracle: CPU common-neighbor counts |N(u) & N(v)| from the ascending CSR rows give the per-vertex triangle counts
(exact) and the Jaccard coefficients, which must equal cuGraph bit for bit in float32.
"""
import argparse
import sys
from pathlib import Path

import numpy as np

CASE_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CASE_DIR.parent / "scripts"))
import graph_inputs as gi  # noqa: E402
import native_common as nc  # noqa: E402

CASE = CASE_DIR.name
WEIGHT_DTYPE = np.float32  # unit weights as in 17; jaccard runs unweighted (use_weight=False)
PRIMARY = "float32_div"
FORMULA = ("float32(|N(u) & N(v)|) / float32(deg(u) + deg(v) - |N(u) & N(v)|), one IEEE float32 division "
           "(similarity_impl.cuh unweighted path -> jaccard_functor_t; union <= FLT_MIN would give 0)")


def common_neighbors(offsets, indices, pairs):
    """|N(u) & N(v)| per pair: every neighbor of u is binary-searched in v's ascending CSR row."""
    out = np.empty(len(pairs), np.int64)
    for k, (u, v) in enumerate(pairs.tolist()):
        nu, row_v = indices[offsets[u]:offsets[u + 1]], indices[offsets[v]:offsets[v + 1]]
        pos = np.minimum(np.searchsorted(row_v, nu), row_v.size - 1)   # row_v holds u, so it is not empty
        out[k] = int((row_v[pos] == nu).sum())
    return out


def vertex_triangles(n, pairs, common):
    """A triangle {x, y, z} appears at x through edges (x, y) and (x, z): half the common-neighbor sum at x."""
    twice = np.bincount(pairs[:, 0], weights=common, minlength=n) + np.bincount(pairs[:, 1], weights=common,
                                                                                  minlength=n)
    twice = twice.astype(np.int64)
    return twice // 2, bool((twice % 2 == 0).all())


def jaccard_candidates(deg_u, deg_v, common):
    """CPU formulas to compare bit for bit; the first is the cuGraph one, the rest are diagnostics."""
    inter, union = common, deg_u + deg_v - common
    f32 = np.float32
    return {"float32_div": inter.astype(f32) / union.astype(f32),
            "float64_div_to_float32": (inter / union).astype(f32),
            "float32_reciprocal_mul": inter.astype(f32) * (f32(1) / union.astype(f32))}


def frame_triangles(frame, n):
    out = frame.to_pandas().sort_values("vertex")
    return out["counts"].to_numpy().astype(np.int64), bool(np.array_equal(out["vertex"].to_numpy(), np.arange(n)))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--gpu", default="0", help="nvidia-smi index or UUID")
    p.add_argument("--warmup", type=int, default=3)
    p.add_argument("--repeats", type=int, default=20)
    args = p.parse_args()
    gpu = nc.select_gpu(args.gpu)
    import cudf
    import cugraph

    cfg = nc.load_config(CASE_DIR)
    ph = nc.Phases()
    with ph.phase("load_inputs_host"):
        g = gi.email_eu_core()
    offsets, indices, pairs, n = g["csr_offsets"], g["csr_indices"], g["pairs"], g["csr_offsets"].size - 1
    inputs = {g["source"]["file"]: g["source"]["sha256"]}
    with ph.phase("graph_build"):
        graph = gi.cugraph_graph(pairs, weight_dtype=WEIGHT_DTYPE)
    same_graph = gi.check_cugraph_graph(graph, g)
    with ph.phase("h2d_vertex_pairs"):   # all undirected edges u < v, sorted by u then v (graph_inputs order)
        vertex_pair = cudf.DataFrame({"first": pairs[:, 0].astype(np.int32), "second": pairs[:, 1].astype(np.int32)})
    calls = {"triangle_count": [], "jaccard": []}   # every result, to report run-to-run repeatability

    def triangles():
        calls["triangle_count"].append(cugraph.triangle_count(graph))

    def jaccard():
        calls["jaccard"].append(cugraph.jaccard(graph, vertex_pair=vertex_pair))

    with ph.phase("first_triangle_count"):
        triangles()
    with ph.phase("first_jaccard"):
        jaccard()
    timing = {"triangle_count": ph.repeat("triangle_count", triangles, args.warmup, args.repeats),
              "jaccard": ph.repeat("jaccard", jaccard, args.warmup, args.repeats)}
    with ph.phase("d2h"):   # the first call of each algorithm is exported
        tri_gpu, tri_vertices_ok = frame_triangles(calls["triangle_count"][0], n)
        jac = calls["jaccard"][0].to_pandas()
    returned = np.stack([jac["first"].to_numpy(), jac["second"].to_numpy()], axis=1).astype(np.int64)
    in_order = bool(np.array_equal(returned, pairs))
    if in_order:
        jac_gpu = jac["jaccard_coeff"].to_numpy()
    else:   # realign by (u, v); every pair must come back exactly once
        order = np.lexsort((returned[:, 1], returned[:, 0]))
        jac_gpu = jac["jaccard_coeff"].to_numpy()[order] if np.array_equal(returned[order], pairs) else None
    jac_dtype = str(jac["jaccard_coeff"].dtype)

    with ph.phase("cpu_oracle"):
        common = common_neighbors(offsets, indices, pairs)
        tri_cpu, tri_even = vertex_triangles(n, pairs, common)
        deg = np.diff(offsets)
        candidates = jaccard_candidates(deg[pairs[:, 0]], deg[pairs[:, 1]], common)
    total = int(common.sum())   # each triangle is counted once per edge
    jac_ok = jac_gpu is not None and jac_gpu.dtype == np.float32
    bitwise = {name: int((jac_gpu.view(np.uint32) == ref.view(np.uint32)).sum()) if jac_ok else None
               for name, ref in candidates.items()}
    matched = [name for name, hits in bitwise.items() if hits == len(pairs)]
    first_bits = jac["jaccard_coeff"].to_numpy().view(np.uint32)
    jac_repeat = sum(np.array_equal(f["jaccard_coeff"].to_numpy().view(np.uint32), first_bits)
                     for f in calls["jaccard"])
    tri_repeat = sum(np.array_equal(frame_triangles(f, n)[0], tri_gpu) for f in calls["triangle_count"])
    checks = {"cugraph_graph_equals_csr": same_graph["ok"],
              "triangle_all_vertices_returned": tri_vertices_ok,
              "triangle_counts_equal_cpu": bool(np.array_equal(tri_gpu, tri_cpu)),
              "cpu_triangle_sums_even": tri_even, "cpu_total_divisible_by_3": total % 3 == 0,
              "jaccard_returns_every_pair": jac_gpu is not None,
              "jaccard_dtype_float32": jac_ok,
              f"jaccard_bitwise_equal_cpu_{PRIMARY}": PRIMARY in matched}
    passed = all(checks.values())
    if not jac_ok:
        jac_gpu = np.zeros(len(pairs), np.float32)   # nothing trustworthy to export; the record is FAIL
    union = deg[pairs[:, 0]] + deg[pairs[:, 1]] - common
    gap = float(np.abs(jac_gpu.astype(np.float64) - common / union).max())
    meta = {"V": int(n), "E": int(len(pairs)), "E_directed": int(indices.size), "total_triangles": total // 3,
            "jaccard_dtype": jac_dtype, "jaccard_formula": FORMULA if PRIMARY in matched else None,
            "jaccard_formulas_matching_bitwise": matched,
            "timings_ms_median": {k: v["median"] for k, v in timing.items()}}
    nc.export_derived(
        CASE, {"csr_offsets": offsets, "csr_indices": indices, "triangles": tri_gpu, "pairs": pairs,
               "jaccard": jac_gpu, "intersections": common},
        meta={"source": f"{CASE} native run.py", "inputs": inputs, "graph": g["source"], **meta,
              "cugraph_weights": f"unit {np.dtype(WEIGHT_DTYPE).name} (not used: jaccard use_weight=False)",
              "layout": "CSR rows strictly ascending (symmetric, no self loops); triangles[v] = cuGraph triangles "
                        "containing v; pairs = every undirected edge (u < v) sorted by u then v; jaccard[i] = "
                        "cuGraph coefficient of pairs[i]; intersections[i] = CPU |N(u) & N(v)|; union = deg(u) + "
                        "deg(v) - intersections; first call of each algorithm"})
    record = {
        "status": "PASS" if passed else "FAIL",
        "evidence_class": "native_framework_correctness_fixture",
        "api": "cugraph.triangle_count + cugraph.jaccard(vertex_pair=all edges u < v)", "config": cfg,
        "environment": nc.environment(gpu), "inputs": inputs,
        "graph": {**gi.summary(g), "provenance": g["source"], "cugraph_view": same_graph,
                  "cugraph_weights": f"unit {np.dtype(WEIGHT_DTYPE).name}"},
        "oracle": {"checks": checks,
                   "reference": "CPU |N(u) & N(v)| by binary search of N(u) in v's ascending CSR row; triangles(v) "
                                "= half the sum over v's edges; Jaccard candidates compared as float32 bit patterns",
                   "triangles": {"total": total // 3, "max_per_vertex": int(tri_cpu.max()),
                                 "vertices_without_triangle": int((tri_cpu == 0).sum()),
                                 "mismatched_vertices": int((tri_gpu != tri_cpu).sum()),
                                 "calls": len(calls["triangle_count"]), "calls_identical": tri_repeat},
                   "jaccard": {"dtype": jac_dtype, "pairs": int(len(pairs)), "pairs_returned_in_input_order": in_order,
                               "bitwise_equal_pairs": bitwise, "formulas_matching": matched, "primary": PRIMARY,
                               "formula": FORMULA, "max_abs_diff_vs_float64_ratio": gap,
                               "zero_coefficients": int((common == 0).sum()), "max_coefficient": float(jac_gpu.max()),
                               "calls": len(calls["jaccard"]), "calls_identical": jac_repeat}},
        "access": {"V": int(n), "E_directed": int(indices.size), "pairs": int(len(pairs)),
                   "csr_bytes": int(offsets.nbytes + indices.nbytes),
                   "neighbor_reads_for_pairs": int((deg[pairs[:, 0]] + deg[pairs[:, 1]]).sum())},
        "phases_ms": ph.phases, "timing": timing,
        "outputs": {"triangles_sha256": nc.sha256_array(tri_gpu), "jaccard_sha256": nc.sha256_array(jac_gpu),
                    "intersections_sha256": nc.sha256_array(common)},
    }
    run_dir = nc.write_record(CASE, "native", record)
    print(f"{record['status']} {CASE} triangle_count {timing['triangle_count']['median']} ms ({total // 3} "
          f"triangles) jaccard {timing['jaccard']['median']} ms ({len(pairs)} pairs, {jac_dtype}, bitwise "
          f"{bitwise}); {run_dir}")
    for name, ok in checks.items():
        if not ok:
            print(f"  check failed: {name}")
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
