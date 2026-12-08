#!/usr/bin/env python3
"""cuSpatial native smoke: point-in-polygon, quadtree build + point-in-polygon join, window filter vs shapely/NumPy."""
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
PACKAGES = ("cuspatial-cu12", "libcuspatial-cu12", "cudf-cu12", "shapely", "geopandas", "numba", "numba-cuda",
            "cuda-bindings")
EXTENT = (0.0, 100.0)
BOUNDARY_TOL = 1e-9  # points this close to any polygon edge would make inside/outside convention-dependent
# numba-cuda 0.4.0 (pinned by cuDF 25.04) binds cuX to cuX_v2 when the driver exports it. CUDA 13 drivers (580)
# export new cuCtxGetDevice_v2(CUdevice*, CUcontext) and cuCtxSynchronize_v2(CUcontext); the v1-signature call
# then segfaults as soon as cuDF hands a column to numba (cuspatial.point_in_polygon -> part_offset -> .values).
SHIM_SYMBOLS = ("cuCtxGetDevice", "cuCtxSynchronize")
PROBE = "import cudf; cudf.Series([1, 2, 3]).values"


def apply_numba_shim():
    """Bind the two affected driver entry points to their v1 symbols; must run before cuDF/cuspatial import."""
    from numba.cuda.cudadrv import driver
    find_api = driver.Driver._find_api
    driver.Driver._find_api = lambda self, f: getattr(self.lib, f) if f in SHIM_SYMBOLS else find_api(self, f)


def probe_unshimmed():
    """Run the minimal cuDF -> numba interop without the shim in a child process (same GPU pinning)."""
    import subprocess
    proc = subprocess.run([sys.executable, "-c", PROBE], capture_output=True, text=True, timeout=300)
    return {"command": PROBE, "returncode": proc.returncode, "segfault": proc.returncode == -11,
            "stderr_tail": proc.stderr.strip().splitlines()[-3:]}


def versions(names):
    out = {}
    for n in names:
        try:
            out[n] = importlib.metadata.version(n)
        except importlib.metadata.PackageNotFoundError:
            pass
    return out


def star_polygons(rng, count, r_lo, r_hi):
    """Simple non-convex polygons: jittered angles around a center, random radii (star-shaped)."""
    import shapely
    polys = []
    while len(polys) < count:
        center = rng.uniform(EXTENT[0] + r_hi, EXTENT[1] - r_hi, 2)
        k = int(rng.integers(5, 12))
        ang = (np.arange(k) + rng.uniform(0.1, 0.9, k)) * 2 * np.pi / k
        rad = rng.uniform(r_lo, r_hi) * rng.uniform(0.4, 1.0, k)
        poly = shapely.Polygon(np.c_[center[0] + rad * np.cos(ang), center[1] + rad * np.sin(ang)])
        if poly.is_valid:
            polys.append(poly)
    return polys


def boundary_points(tree, polys):
    import shapely
    return int(tree.query(shapely.boundary(np.array(polys)), predicate="dwithin", distance=BOUNDARY_TOL).shape[1])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--gpu", default="0", help="nvidia-smi index or UUID")
    p.add_argument("--warmup", type=int, default=3)
    p.add_argument("--repeats", type=int, default=20)
    p.add_argument("--points", type=int, default=65536)
    p.add_argument("--no-shim", action="store_true", help="do not patch numba-cuda (segfaults on CUDA 13 drivers)")
    args = p.parse_args()
    gpu = nc.select_gpu(args.gpu)
    probe = probe_unshimmed()
    if not args.no_shim:
        apply_numba_shim()
    import cupy as cp
    import cuspatial
    import geopandas as gpd
    import shapely

    rng = np.random.default_rng(SEED)
    x, y = rng.uniform(*EXTENT, args.points), rng.uniform(*EXTENT, args.points)
    pip_polys = star_polygons(rng, 24, 4.0, 12.0)    # point_in_polygon handles <= 31 polygons per call
    join_polys = star_polygons(rng, 256, 1.5, 5.0)
    tree = shapely.STRtree(shapely.points(x, y))
    ph = nc.Phases()
    with ph.phase("h2d_geoseries"):
        points = cuspatial.GeoSeries.from_points_xy(cp.asarray(np.c_[x, y].ravel()))
        g_pip = cuspatial.GeoSeries(gpd.GeoSeries(pip_polys))
        g_join = cuspatial.GeoSeries(gpd.GeoSeries(join_polys))
    operators = {}

    def run_case(name, fn):
        try:
            op = fn()
            op["status"] = "PASS" if all(op["checks"].values()) else "FAIL"
        except Exception as exc:
            op = {"status": "ERROR", "error": f"{type(exc).__name__}: {exc}", "traceback": traceback.format_exc()}
        operators[name] = op

    def pip_case():
        fn = lambda: cuspatial.point_in_polygon(points, g_pip)  # noqa: E731
        timing = ph.repeat("point_in_polygon", fn, args.warmup, args.repeats)
        got = fn().to_pandas().to_numpy()
        ref = np.stack([shapely.contains_xy(poly, x, y) for poly in pip_polys], axis=1)
        on_edge = boundary_points(tree, pip_polys)
        return {"catalog_id": "cuspatial_01", "api": "cuspatial.point_in_polygon",
                "input": f"{args.points} uniform points in [0,100]^2, 24 star polygons (5-11 vertices), float64",
                "oracle": "shapely.contains_xy per polygon",
                "tolerance": f"exact boolean matrix; no point within {BOUNDARY_TOL} of an edge (edge convention unused)",
                "checks": {"matrix_equal": bool(np.array_equal(got, ref)), "no_boundary_points": on_edge == 0},
                "metrics": {"shape": list(got.shape), "true_pairs": int(ref.sum()),
                            "mismatches": int((got != ref).sum()), "points_within_tol_of_edges": on_edge},
                "timing": timing}

    def quadtree_case():
        max_depth, max_size = 7, 128
        scale = (EXTENT[1] - EXTENT[0]) / (1 << max_depth)
        bbox = (EXTENT[0], EXTENT[1], EXTENT[0], EXTENT[1])
        build = lambda: cuspatial.quadtree_on_points(points, *bbox, scale, max_depth, max_size)  # noqa: E731
        boxes = cuspatial.polygon_bounding_boxes(g_join)

        def query(tree_out):
            point_indices, quadtree = tree_out
            pairs = cuspatial.join_quadtree_and_bounding_boxes(quadtree, boxes, *bbox, scale, max_depth)
            return cuspatial.quadtree_point_in_polygon(pairs, quadtree, point_indices, points, g_join), pairs

        build_timing = ph.repeat("quadtree_build", build, args.warmup, args.repeats)
        built = build()
        query_timing = ph.repeat("quadtree_join_query", lambda: query(built), args.warmup, args.repeats)
        result, pairs = query(built)
        point_indices = built[0].to_numpy()
        quadtree = built[1].to_pandas()
        leaves = quadtree[~quadtree["is_internal_node"]]
        poly_idx = result["polygon_index"].to_numpy().astype(np.int64)
        pt_idx = point_indices[result["point_index"].to_numpy()].astype(np.int64)  # index into point_indices
        got = np.unique(poly_idx * args.points + pt_idx)
        ref_pairs = tree.query(np.array(join_polys), predicate="contains")
        ref = np.unique(ref_pairs[0].astype(np.int64) * args.points + ref_pairs[1])
        on_edge = boundary_points(tree, join_polys)
        checks = {"point_indices_permutation": bool(np.array_equal(np.sort(point_indices), np.arange(args.points))),
                  "leaves_cover_all_points": int(leaves["length"].sum()) == args.points,
                  "pairs_equal_strtree": bool(np.array_equal(got, ref)), "no_duplicate_pairs": got.size == len(result),
                  "no_boundary_points": on_edge == 0}
        return {"catalog_id": ["cuspatial_02", "cuspatial_03"],
                "api": "quadtree_on_points -> polygon_bounding_boxes -> join_quadtree_and_bounding_boxes "
                       "-> quadtree_point_in_polygon",
                "input": f"same {args.points} points, 256 star polygons (r 1.5-5), max_depth {max_depth}, "
                         f"max_size {max_size}, scale {scale}",
                "oracle": "shapely.STRtree(points).query(polygons, predicate='contains')",
                "tolerance": "exact (polygon, point) pair set; quadtree: point permutation and leaf coverage",
                "checks": checks,
                "metrics": {"pairs": int(ref.size), "result_rows": int(len(result)), "quadtree_nodes": int(len(quadtree)),
                            "leaves": int(len(leaves)), "polygon_quadrant_pairs": int(len(pairs)),
                            "points_within_tol_of_edges": on_edge},
                "timing": {"build": build_timing, "join_query": query_timing}}

    def window_case():
        win = (20.0, 60.0, 30.0, 70.0)  # min_x, max_x, min_y, max_y; documented as strict inequalities
        fn = lambda: cuspatial.points_in_spatial_window(points, *win)  # noqa: E731
        timing = ph.repeat("points_in_spatial_window", fn, args.warmup, args.repeats)
        out = fn()
        gx, gy = out.points.x.to_numpy(), out.points.y.to_numpy()
        mask = (x > win[0]) & (x < win[1]) & (y > win[2]) & (y < win[3])
        return {"catalog_id": "cuspatial_05", "api": "cuspatial.points_in_spatial_window",
                "input": f"same {args.points} points, window x(20,60) y(30,70)",
                "oracle": "NumPy strict-inequality mask, original order", "tolerance": "bitwise equal coordinates",
                "checks": {"same_points_same_order": bool(np.array_equal(gx, x[mask]) and np.array_equal(gy, y[mask]))},
                "metrics": {"selected": int(mask.sum()), "returned": int(len(gx))}, "timing": timing}

    run_case("Point-in-polygon", pip_case)
    run_case("Quadtree build + spatial join", quadtree_case)
    run_case("Spatial window filter", window_case)
    passed = all(op["status"] == "PASS" for op in operators.values())
    env = nc.environment(gpu)
    env["packages"] = {**{k: v for k, v in env["packages"].items() if k in ("cupy-cuda12x", "numpy", "pandas", "rmm-cu12")},
                       **versions(PACKAGES)}
    env["numba_cuda_shim"] = {"applied": not args.no_shim, "symbols_bound_to_v1": list(SHIM_SYMBOLS),
                              "reason": "numba-cuda 0.4.0 calls CUDA-13 cuCtxGetDevice_v2/cuCtxSynchronize_v2 "
                                        "with v1 signatures -> SIGSEGV", "unshimmed_probe": probe}
    record = {"status": "PASS" if passed else "FAIL", "evidence_class": "native_framework_correctness_smoke",
              "framework": FW_DIR.name, "seed": SEED, "environment": env, "inputs": "generated in-script (seed above)",
              "operators": operators, "phases_ms": ph.phases,
              "timing_note": "host wall per call between device-wide syncs; points/polygons already on device"}
    run_dir = nc.write_record(CASE, "native", record)
    for name, op in operators.items():
        print(f"{op['status']:5} {name:30} {op.get('metrics', '')} {op.get('error', '')}")
    print(f"{record['status']} {CASE}; {run_dir}")
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
