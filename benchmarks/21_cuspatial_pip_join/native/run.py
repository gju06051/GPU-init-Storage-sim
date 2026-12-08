#!/usr/bin/env python3
"""21 native: cuSpatial point_in_polygon and quadtree point-in-polygon join vs shapely (contains_xy, STRtree).

Run with the cuspatial profile (benchmarks/.venvs/cuspatial). Points and star polygons come from the cuSpatial
smoke's generators (frameworks/cuspatial/native/run.py), whose numba-cuda shim is applied before any cuDF -> numba
interop (driver 580 segfaults without it).
"""
import argparse
import importlib.util
import sys
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True  # importing the smoke runner must not write into frameworks/
CASE_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CASE_DIR.parent / "scripts"))
import native_common as nc  # noqa: E402

CASE = CASE_DIR.name
_spec = importlib.util.spec_from_file_location("cuspatial_smoke", CASE_DIR.parent / "frameworks/cuspatial/native/run.py")
smoke = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(smoke)
MAX_DEPTH, MAX_SIZE = 7, 128   # the smoke's quadtree parameters
R_LO, R_HI = 4.0, 12.0         # the smoke's point_in_polygon polygon radii


def generate(cfg):
    """The smoke's draw order: x, then y uniform over EXTENT, then star polygons from the same generator."""
    rng = np.random.default_rng(cfg["seed"])
    x, y = rng.uniform(*smoke.EXTENT, cfg["points"]), rng.uniform(*smoke.EXTENT, cfg["points"])
    return x, y, smoke.star_polygons(rng, cfg["polygons"], R_LO, R_HI)


def rings(polys):
    """One exterior ring per polygon, explicitly closed, concatenated; offsets index into ring_x/ring_y."""
    coords = [np.asarray(p.exterior.coords, dtype=np.float64) for p in polys]
    if any(len(p.interiors) for p in polys) or not all(np.array_equal(c[0], c[-1]) for c in coords):
        raise ValueError("expected closed exterior rings without holes")
    offsets = np.concatenate([[0], np.cumsum([len(c) for c in coords])]).astype(np.int64)
    xy = np.concatenate(coords)
    bboxes = np.array([[c[:, 0].min(), c[:, 1].min(), c[:, 0].max(), c[:, 1].max()] for c in coords])
    return np.ascontiguousarray(xy[:, 0]), np.ascontiguousarray(xy[:, 1]), offsets, bboxes


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--gpu", default="0", help="nvidia-smi index or UUID")
    p.add_argument("--warmup", type=int, default=3)
    p.add_argument("--repeats", type=int, default=20)
    p.add_argument("--no-shim", action="store_true", help="do not patch numba-cuda (segfaults on CUDA 13 drivers)")
    args = p.parse_args()
    gpu = nc.select_gpu(args.gpu)
    if not args.no_shim:
        smoke.apply_numba_shim()
    import cupy as cp
    import cuspatial
    import geopandas as gpd
    import shapely

    cfg = nc.load_config(CASE_DIR)
    ph = nc.Phases()
    with ph.phase("generate_host"):
        x, y, polys = generate(cfg)
        ring_x, ring_y, poly_offsets, bboxes = rings(polys)
        pts = shapely.points(x, y)
        edge_dist = shapely.distance(pts[:, None], shapely.boundary(np.array(polys))[None, :])
    min_dist = float(edge_dist.min())
    assert min_dist > smoke.BOUNDARY_TOL, f"point within {smoke.BOUNDARY_TOL} of a polygon edge ({min_dist})"
    with ph.phase("shapely_oracle"):
        inside = np.stack([shapely.contains_xy(poly, x, y) for poly in polys], axis=1)   # [P, polygons]
        poly_idx, pt_idx = shapely.STRtree(pts).query(np.array(polys), predicate="contains")
    expected = np.argwhere(inside).astype(np.int64)   # (point, polygon), sorted by point then polygon
    strtree = np.unique(np.stack([pt_idx, poly_idx], axis=1).astype(np.int64), axis=0)
    n_pts, n_poly = cfg["points"], len(polys)

    with ph.phase("h2d_geoseries"):
        points = cuspatial.GeoSeries.from_points_xy(cp.asarray(np.c_[x, y].ravel()))
        polygons = cuspatial.GeoSeries(gpd.GeoSeries(polys))

    def pip():
        return cuspatial.point_in_polygon(points, polygons)

    scale = (smoke.EXTENT[1] - smoke.EXTENT[0]) / (1 << MAX_DEPTH)
    area = (smoke.EXTENT[0], smoke.EXTENT[1], smoke.EXTENT[0], smoke.EXTENT[1])   # x_min, x_max, y_min, y_max
    boxes = cuspatial.polygon_bounding_boxes(polygons)

    def build():
        return cuspatial.quadtree_on_points(points, *area, scale, MAX_DEPTH, MAX_SIZE)

    def query(built):
        point_indices, quadtree = built
        pairs = cuspatial.join_quadtree_and_bounding_boxes(quadtree, boxes, *area, scale, MAX_DEPTH)
        return cuspatial.quadtree_point_in_polygon(pairs, quadtree, point_indices, points, polygons), pairs

    with ph.phase("first_point_in_polygon"):
        pip()
    with ph.phase("first_quadtree_build_query"):
        built = build()
        query(built)
    timing = {"point_in_polygon": ph.repeat("point_in_polygon", pip, args.warmup, args.repeats),
              "quadtree_build": ph.repeat("quadtree_build", build, args.warmup, args.repeats),
              "quadtree_join_query": ph.repeat("quadtree_join_query", lambda: query(built), args.warmup, args.repeats)}
    with ph.phase("d2h"):
        frame = pip().to_pandas()
        result, quad_pairs = query(built)
        result = result.to_pandas()
        point_indices, quadtree = built[0].to_numpy(), built[1].to_pandas()
        gpu_boxes = boxes.to_pandas()
    pip_matrix = frame.to_numpy()
    pip_pairs = np.argwhere(pip_matrix).astype(np.int64)
    join = np.stack([point_indices[result["point_index"].to_numpy()],      # point_index indexes point_indices
                     result["polygon_index"].to_numpy()], axis=1).astype(np.int64)
    join_sorted = np.unique(join, axis=0)
    leaves = quadtree[~quadtree["is_internal_node"]]
    checks = {"min_edge_distance_gt_tol": min_dist > smoke.BOUNDARY_TOL,
              "shapely_contains_xy_equals_strtree": bool(np.array_equal(expected, strtree)),
              "pip_columns_in_polygon_order": list(frame.columns) == list(range(n_poly)),
              "pip_matrix_equals_shapely": bool(pip_matrix.shape == inside.shape and np.array_equal(pip_matrix, inside)),
              "quadtree_pairs_equal_shapely": bool(np.array_equal(join_sorted, expected)),
              "quadtree_no_duplicate_pairs": len(join_sorted) == len(join),
              "quadtree_point_indices_permutation": bool(np.array_equal(np.sort(point_indices), np.arange(n_pts))),
              "quadtree_leaves_cover_all_points": int(leaves["length"].sum()) == n_pts,
              "bboxes_equal_cuspatial": bool(np.array_equal(gpu_boxes.to_numpy(), bboxes))}
    passed = all(checks.values())
    shim = {"applied": not args.no_shim, "symbols_bound_to_v1": list(smoke.SHIM_SYMBOLS),
            "source": "frameworks/cuspatial/native/run.py apply_numba_shim"}
    ccw = [bool(shapely.is_ccw(p.exterior)) for p in polys]
    nc.export_derived(
        CASE, {"points_x": x, "points_y": y, "ring_x": ring_x, "ring_y": ring_y, "poly_offsets": poly_offsets,
               "bboxes": bboxes, "expected_pairs": expected},
        meta={"source": f"{CASE} native run.py", "inputs": "generated in-script (seed in config)",
              "generator": {"seed": cfg["seed"], "extent": list(smoke.EXTENT), "points": n_pts, "polygons": n_poly,
                            "polygon_radius": [R_LO, R_HI], "draw_order": "x, y, star_polygons",
                            "code": "frameworks/cuspatial/native/run.py star_polygons"},
              "min_edge_distance": min_dist, "boundary_tol": smoke.BOUNDARY_TOL, "shim_applied": shim["applied"],
              "pair_count": int(len(expected)), "ring_vertices": int(ring_x.size),
              "rings_counter_clockwise": all(ccw),
              "layout": "ring i = ring_x/ring_y[poly_offsets[i]:poly_offsets[i+1]], closed (last == first), one "
                        "exterior ring per polygon, no holes; bboxes[i] = (xmin, ymin, xmax, ymax); expected_pairs "
                        "rows (point_idx, polygon_idx) sorted by point then polygon; inside = strict interior, no "
                        "point lies within boundary_tol of an edge"})
    env = nc.environment(gpu, extra_packages=smoke.versions(smoke.PACKAGES))
    env["numba_cuda_shim"] = shim
    record = {
        "status": "PASS" if passed else "FAIL",
        "evidence_class": "native_framework_correctness_fixture",
        "api": "cuspatial.point_in_polygon; quadtree_on_points -> polygon_bounding_boxes -> "
               "join_quadtree_and_bounding_boxes -> quadtree_point_in_polygon",
        "config": cfg, "environment": env, "inputs": "generated in-script (seed in config)",
        "quadtree": {"max_depth": MAX_DEPTH, "max_size": MAX_SIZE, "scale": scale, "area": list(area)},
        "oracle": {"checks": checks, "reference": "shapely.contains_xy per polygon; shapely.STRtree(points)"
                                                  ".query(polygons, predicate='contains')",
                   "min_edge_distance": min_dist, "pairs": int(len(expected)),
                   "cuspatial_bbox_columns": [str(c) for c in gpu_boxes.columns],
                   "pip_mismatches": int((pip_matrix != inside).sum()) if pip_matrix.shape == inside.shape else None,
                   "quadtree_pairs": int(len(join))},
        "access": {"points": n_pts, "polygons": n_poly, "ring_vertices": int(ring_x.size),
                   "points_per_polygon": np.bincount(expected[:, 1], minlength=n_poly).tolist(),
                   "points_in_no_polygon": int((~inside.any(axis=1)).sum()),
                   "points_in_several_polygons": int((inside.sum(axis=1) > 1).sum()),
                   "quadtree_nodes": int(len(quadtree)), "quadtree_leaves": int(len(leaves)),
                   "polygon_quadrant_pairs": int(len(quad_pairs))},
        "phases_ms": ph.phases, "timing": timing,
        "outputs": {"expected_pairs_sha256": nc.sha256_array(expected),
                    "points_sha256": nc.sha256_array(np.stack([x, y])),
                    "rings_sha256": nc.sha256_array(np.stack([ring_x, ring_y]))},
    }
    run_dir = nc.write_record(CASE, "native", record)
    print(f"{record['status']} {CASE} pip {timing['point_in_polygon']['median']} ms quadtree build "
          f"{timing['quadtree_build']['median']} + query {timing['quadtree_join_query']['median']} ms pairs "
          f"{len(expected)} min edge dist {min_dist:.3e}; {run_dir}")
    for name, ok in checks.items():
        if not ok:
            print(f"  check failed: {name}")
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
