#!/usr/bin/env python3
"""30 native: cuSpatial nearest linestring (quadtree join; brute-force pairwise_point_linestring_distance) and
trajectories (derive_trajectories, trajectory_distances_and_speeds) vs NumPy float64 references.

Run with the cuspatial profile (benchmarks/.venvs/cuspatial). The cuSpatial smoke's numba-cuda shim
(frameworks/cuspatial/native/run.py) is applied before any cuDF -> numba interop (driver 580 segfaults without it).
"""
import argparse
import importlib.util
import sys
from fractions import Fraction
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
LS_STEP = 6.0                   # linestring steps uniform in [-6, 6]^2; every vertex is clipped to the extent
WALK_STEP = 0.5                 # trajectory steps uniform in [-0.5, 0.5]^2, not clipped
DAY0_MS, DAY_MS = 1_790_812_800_000, 86_400_000   # trajectory start times uniform in 2026-10-01 UTC (ms since epoch)
DT_MS = (1000, 60001)           # rng.integers bounds of each trajectory time step
MAX_DEPTH, MAX_SIZE = 7, 128    # 21's quadtree parameters
EXPANSION = 20.0                # linestring bbox expansion radius; must exceed every nearest distance (checked)
TIE_GAP = 1e-12                 # nearest vs second-nearest linestring distance gap counted as a tie
RTOL = 1e-12                    # CPU float64 vs brute-force distance, relative
WARP_ITEMS, TRAJ_ITEMS = 64, 256  # thrust reduce_by_key tile = 256 threads x 2 items = two 256-point trajectories
DISTANCE_FORMULA = ("step = sqrt(fma(dx, dx, dy * dy)) between consecutive sorted points of one object (0 at its "
                    "first point), x and y taken as km; distance [m] = (sum of steps) * 1000.0 with the sum in "
                    "thrust::reduce_by_key order (each warp adds 64 consecutive steps as a balanced binary tree, "
                    "then the 4 warp sums of a trajectory left to right); time_s = double(t_last - t_first [ms]) "
                    "* 1.0 / 1000.0; speed [m/s] = distance / time_s")


def generate(cfg):
    """Draw order: point x, point y; linestring starts, steps; trajectory start times, time steps, start positions,
    position steps; row permutation."""
    rng = np.random.default_rng(cfg["seed"])
    n, n_ls, n_seg = cfg["points"], cfg["linestrings"], cfg["segments_per_linestring"]
    x, y = rng.uniform(*smoke.EXTENT, n), rng.uniform(*smoke.EXTENT, n)
    verts = np.empty((n_ls, n_seg + 1, 2))
    verts[:, 0] = rng.uniform(*smoke.EXTENT, (n_ls, 2))
    steps = rng.uniform(-LS_STEP, LS_STEP, (n_ls, n_seg, 2))
    for k in range(n_seg):   # each step starts from the clipped previous vertex
        verts[:, k + 1] = np.clip(verts[:, k] + steps[:, k], *smoke.EXTENT)
    n_obj, per = cfg["objects"], cfg["points_per_object"]
    t_start = rng.integers(DAY0_MS, DAY0_MS + DAY_MS, (n_obj, 1))
    t_step = rng.integers(*DT_MS, (n_obj, per - 1))
    p_start = rng.uniform(*smoke.EXTENT, (n_obj, 1, 2))
    p_step = rng.uniform(-WALK_STEP, WALK_STEP, (n_obj, per - 1, 2))
    t = np.cumsum(np.concatenate([t_start, t_step], axis=1), axis=1)
    pos = np.cumsum(np.concatenate([p_start, p_step], axis=1), axis=1)   # position_k = position_(k-1) + step_k
    perm = rng.permutation(n_obj * per)
    traj = {"object_ids": np.repeat(np.arange(n_obj, dtype=np.int32), per)[perm], "x": pos[..., 0].ravel()[perm],
            "y": pos[..., 1].ravel()[perm], "t_ms": t.ravel()[perm].astype(np.int64)}
    return x, y, verts, traj


def fma(a, b, c):
    """Correctly rounded a * b + c (CUDA fma.rn.f64), evaluated exactly in rationals."""
    f = Fraction
    return np.array([float(f(p) * f(q) + f(r)) for p, q, r in zip(a.tolist(), b.tolist(), c.tolist())])


def dot(ux, uy, wx, wy, fused):
    """cuspatial dot(u, w) = u.x * w.x + u.y * w.y; nvcc contracts it to fma(u.x, w.x, u.y * w.y)."""
    return fma(ux, wx, uy * wy) if fused else ux * wx + uy * wy


def pairwise_d2(cx, cy, ax, ay, bx, by, fused):
    """pairwise_point_linestring_distance (detail/utility/linestring.cuh): endpoint distance when the projection
    falls outside the segment, else |c - (a + (r / |ab|^2) ab)|^2."""
    abx, aby, acx, acy, bcx, bcy = bx - ax, by - ay, cx - ax, cy - ay, cx - bx, cy - by
    l2, r = dot(abx, aby, abx, aby, fused), dot(acx, acy, abx, aby, fused)
    t = r / l2
    px, py = (fma(abx, t, ax), fma(aby, t, ay)) if fused else (ax + abx * t, ay + aby * t)
    ends = np.minimum(dot(acx, acy, acx, acy, fused), dot(bcx, bcy, bcx, bcy, fused))
    return np.where((r <= 0) | (r >= l2), ends, dot(cx - px, cy - py, cx - px, cy - py, fused))


def quadtree_d2(cx, cy, ax, ay, bx, by, fused):
    """quadtree_point_to_nearest_linestring (detail/algorithm/point_linestring_distance.cuh): d0 - d3^2 / d2, which
    cancels when the point is close to the segment."""
    v1x, v1y, v2x, v2y, abx, aby = cx - ax, cy - ay, cx - bx, cy - by, bx - ax, by - ay
    d0, d1 = dot(v1x, v1y, v1x, v1y, fused), dot(v2x, v2y, v2x, v2y, fused)
    d2, d3 = dot(abx, aby, abx, aby, fused), dot(v1x, v1y, abx, aby, fused)
    r = d3 * d3 / d2
    return np.where((d3 <= 0) | (r >= d2), np.minimum(d0, d1), d0 - r)


def segment_ends(verts):
    return verts[:, :-1, 0], verts[:, :-1, 1], verts[:, 1:, 0], verts[:, 1:, 1]   # each [linestrings, segments]


def distance_matrix(x, y, verts):
    """[points, linestrings] CPU float64 distances (plain products), min over each linestring's segments."""
    ax, ay, bx, by = segment_ends(verts)
    return np.stack([np.sqrt(pairwise_d2(x[:, None], y[:, None], ax[i], ay[i], bx[i], by[i], False).min(axis=1))
                     for i in range(len(verts))], axis=1)


def replay(d2_fn, x, y, verts, line):
    """d2_fn's distance from every point to linestring line[i] with nvcc's FMA contraction emulated exactly."""
    n_seg = verts.shape[1] - 1
    ax, ay, bx, by = (e[line].ravel() for e in segment_ends(verts))
    d2 = d2_fn(np.repeat(x, n_seg), np.repeat(y, n_seg), ax, ay, bx, by, True)
    return np.sqrt(d2.reshape(-1, n_seg).min(axis=1))


def thrust_order_sum(steps, n_obj):
    """thrust::reduce_by_key (CCCL 2.7, sm_52+ tuning: 256 threads x 2 items) over 256-point trajectories: each is
    half a tile; a warp adds its 64 steps as a balanced binary tree (thread pairs, then the shuffle scan), and the
    4 warp sums are added left to right."""
    w = steps.reshape(n_obj, TRAJ_ITEMS // WARP_ITEMS, WARP_ITEMS)
    while w.shape[-1] > 1:
        w = w[..., 0::2] + w[..., 1::2]
    total = w[:, 0, 0]
    for k in range(1, w.shape[1]):
        total = total + w[:, k, 0]
    return total


def sequential_sum(steps, n_obj):
    total = np.zeros(n_obj)
    for col in steps.reshape(n_obj, -1).T:
        total = total + col
    return total


def trajectory_reference(traj, n_obj):
    """derive_trajectories: sort by (object id, timestamp), offsets = first row of each object.
    trajectory_distances_and_speeds: per-step length and duration, reduced per object (DISTANCE_FORMULA)."""
    ids, x, y, t = traj["object_ids"], traj["x"], traj["y"], traj["t_ms"]
    order = np.lexsort((t, ids))
    sid, sx, sy, st = ids[order], x[order], y[order], t[order]
    offsets = np.concatenate([[0], np.cumsum(np.bincount(sid, minlength=n_obj))]).astype(np.int64)
    same = sid[1:] == sid[:-1]
    dx, dy = np.diff(sx)[same], np.diff(sy)[same]
    time_s = (st[offsets[1:] - 1] - st[offsets[:-1]]).astype(np.float64) * 1.0 / 1000.0
    variants = {}
    for name, fused, total in (("thrust_order_fma", True, thrust_order_sum), ("thrust_order_no_fma", False,
                               thrust_order_sum), ("sequential_fma", True, sequential_sum)):
        steps = np.zeros(sid.size)
        steps[1:][same] = np.sqrt(dot(dx, dy, dx, dy, fused))
        distance = total(steps, n_obj) * 1000.0
        variants[name] = (distance, distance / time_s)
    return order, offsets, variants


def bits_equal(a, b):
    return int((np.asarray(a).view(np.uint64) == np.asarray(b).view(np.uint64)).sum())


def max_rel(a, b):
    return float((np.abs(a - b) / np.abs(b)).max())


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
    import cudf
    import cupy as cp
    import cuspatial

    cfg = nc.load_config(CASE_DIR)
    if cfg["points_per_object"] != TRAJ_ITEMS:
        raise SystemExit(f"the thrust-order replay assumes {TRAJ_ITEMS}-point trajectories")
    ph = nc.Phases()
    with ph.phase("generate_host"):
        x, y, verts, traj = generate(cfg)
    n, n_ls, n_seg, n_obj, n_rows = x.size, len(verts), verts.shape[1] - 1, cfg["objects"], traj["x"].size
    ls_xy = verts.reshape(-1, 2)
    ls_offsets = np.arange(0, ls_xy.shape[0] + 1, n_seg + 1, dtype=np.int64)

    # Part 1: nearest linestring. Pair k of the brute force is (point k // n_ls, linestring k % n_ls).
    with ph.phase("h2d_geoseries"):
        points = cuspatial.GeoSeries.from_points_xy(cp.asarray(np.c_[x, y].ravel()))
        lines = cuspatial.GeoSeries.from_linestrings_xy(cp.asarray(ls_xy.ravel()), cp.asarray(ls_offsets),
                                                        cp.arange(n_ls + 1))
        pair_points = cuspatial.GeoSeries.from_points_xy(cp.asarray(np.repeat(np.c_[x, y], n_ls, axis=0).ravel()))
        pair_lines = cuspatial.GeoSeries.from_linestrings_xy(cp.asarray(np.tile(ls_xy, (n, 1)).ravel()),
                                                             cp.arange(0, n * ls_xy.shape[0] + 1, n_seg + 1),
                                                             cp.arange(n * n_ls + 1))
    scale = (smoke.EXTENT[1] - smoke.EXTENT[0]) / (1 << MAX_DEPTH)
    area = (smoke.EXTENT[0], smoke.EXTENT[1], smoke.EXTENT[0], smoke.EXTENT[1])   # x_min, x_max, y_min, y_max

    def quadtree(radius=EXPANSION):
        point_indices, tree = cuspatial.quadtree_on_points(points, *area, scale, MAX_DEPTH, MAX_SIZE)
        boxes = cuspatial.linestring_bounding_boxes(lines, radius)
        pairs = cuspatial.join_quadtree_and_bounding_boxes(tree, boxes, *area, scale, MAX_DEPTH)
        nearest = cuspatial.quadtree_point_to_nearest_linestring(pairs, tree, point_indices, points, lines)
        return nearest, point_indices, tree, pairs

    def brute():
        dist = cuspatial.pairwise_point_linestring_distance(pair_points, pair_lines).values.reshape(n, n_ls)
        return cp.argmin(dist, axis=1), dist.min(axis=1)   # argmin keeps the smallest linestring index on ties

    # Part 2: trajectories, timestamps as datetime64[ms]
    with ph.phase("h2d_trajectories"):
        object_ids = cudf.Series(traj["object_ids"])
        traj_points = cuspatial.GeoSeries.from_points_xy(cp.asarray(np.c_[traj["x"], traj["y"]].ravel()))
        timestamps = cudf.Series(traj["t_ms"].astype("datetime64[ms]"))

    def derive():
        return cuspatial.derive_trajectories(object_ids, traj_points, timestamps)

    with ph.phase("first_quadtree_pipeline"):
        quadtree()
    with ph.phase("first_pairwise_brute_force"):
        brute()
    with ph.phase("first_derive_trajectories"):
        objects, offsets = derive()
    with ph.phase("h2d_sorted_points"):
        sorted_points = cuspatial.GeoSeries.from_points_xy(
            cp.stack([objects["x"].values, objects["y"].values], axis=1).ravel())

    def speeds():
        return cuspatial.trajectory_distances_and_speeds(n_obj, objects["object_id"], sorted_points,
                                                         objects["timestamp"])

    with ph.phase("first_trajectory_distances_and_speeds"):
        speeds()
    timing = {name: ph.repeat(name, fn, args.warmup, args.repeats)
              for name, fn in (("quadtree_pipeline", quadtree), ("pairwise_brute_force", brute),
                               ("derive_trajectories", derive), ("trajectory_distances_and_speeds", speeds))}
    with ph.phase("d2h"):
        nearest, point_indices, tree, pairs = quadtree()
        nearest, point_indices = nearest.to_pandas(), point_indices.to_numpy().astype(np.int64)
        tree, pairs = tree.to_pandas(), pairs.to_pandas()
        b_idx, b_dist = (a.get() for a in brute())
        b_idx = b_idx.astype(np.int64)
        obj, traj_off, ds = objects.to_pandas(), offsets.to_numpy(), speeds().to_pandas()
    with ph.phase("quadtree_radius0_diagnostic"):   # unexpanded boxes: some leaves get no candidate linestring
        nearest0, _, _, pairs0 = quadtree(0.0)
        nearest0, pairs0 = nearest0.to_pandas(), pairs0.to_pandas()

    with ph.phase("cpu_oracle_nearest"):
        dist = distance_matrix(x, y, verts)
        cpu_idx = dist.argmin(axis=1)
        two = np.sort(dist, axis=1)[:, :2]
        cpu_dist, ties = two[:, 0], two[:, 1] - two[:, 0] <= TIE_GAP
        b_replay = replay(pairwise_d2, x, y, verts, b_idx)
    leaves = tree[~tree["is_internal_node"]]
    leaf_of = np.empty(n, np.int64)   # quadtree row of each point's leaf
    for row, off, length in zip(leaves.index, leaves["offset"], leaves["length"]):
        leaf_of[point_indices[off:off + length]] = row
    quad, box = pairs["quad_offset"].to_numpy().astype(np.int64), pairs["bbox_offset"].to_numpy().astype(np.int64)
    nearest_is_candidate = np.isin(leaf_of * n_ls + cpu_idx, quad * n_ls + box)
    q_pos = nearest["point_index"].to_numpy().astype(np.int64)   # position in point_indices (an index to an index)
    rows_ok = bool(np.array_equal(np.sort(q_pos), np.arange(n)))
    a_idx, a_dist = np.full(n, -1, np.int64), np.full(n, np.nan)
    if rows_ok:
        a_idx[point_indices[q_pos]] = nearest["linestring_index"].to_numpy()
        a_dist[point_indices[q_pos]] = nearest["distance"].to_numpy()
    with ph.phase("cpu_replay_quadtree"):
        a_replay = replay(quadtree_d2, x, y, verts, np.maximum(a_idx, 0))
    seg_len = np.hypot(np.diff(verts[..., 0], axis=1), np.diff(verts[..., 1], axis=1))
    b_rel, a_rel = max_rel(b_dist, cpu_dist), max_rel(a_dist, b_dist) if rows_ok else None

    with ph.phase("cpu_oracle_trajectories"):
        ref_order, ref_offsets, variants = trajectory_reference(traj, n_obj)
    g_ids, g_x, g_y = obj["object_id"].to_numpy(), obj["x"].to_numpy(), obj["y"].to_numpy()
    g_t = obj["timestamp"].to_numpy().astype("datetime64[ms]").astype(np.int64)
    row_of = {key: i for i, key in enumerate(zip(traj["object_ids"].tolist(), traj["t_ms"].tolist()))}
    sorted_order = np.array([row_of.get(key, -1) for key in zip(g_ids.tolist(), g_t.tolist())], dtype=np.int64)
    order_ok = len(row_of) == n_rows and bool(np.array_equal(np.sort(sorted_order), np.arange(n_rows)))
    rows_match = order_ok and all(np.array_equal(g, traj[k][sorted_order]) for g, k in
                                  ((g_ids, "object_ids"), (g_x, "x"), (g_y, "y"), (g_t, "t_ms")))
    traj_offsets = np.append(traj_off.astype(np.int64), n_rows)
    g_distance, g_speed = ds["distance"].to_numpy(), ds["speed"].to_numpy()
    ref_distance, ref_speed = variants["thrust_order_fma"]
    replay_bits = {name: {"distance": bits_equal(d, g_distance), "speed": bits_equal(s, g_speed),
                          "max_rel_distance": max_rel(d, g_distance), "max_rel_speed": max_rel(s, g_speed)}
                   for name, (d, s) in variants.items()}

    checks = {"segments_nonzero": bool(seg_len.min() > 0),
              "bruteforce_index_equals_cpu_except_ties": bool((b_idx == cpu_idx)[~ties].all()),
              f"bruteforce_distance_rel_le_{RTOL}": b_rel <= RTOL,
              "expansion_exceeds_max_nearest_distance": bool(cpu_dist.max() < EXPANSION),
              "quadtree_nearest_is_candidate_for_every_point": bool(nearest_is_candidate.all()),
              "quadtree_rows_cover_every_point_once": rows_ok,
              "quadtree_index_equals_bruteforce_except_ties": bool((a_idx == b_idx)[~ties].all()),
              "trajectory_keys_unique_and_rows_recovered": rows_match,
              "trajectory_order_equals_lexsort": bool(np.array_equal(sorted_order, ref_order)),
              "trajectory_offsets_equal": bool(traj_off.size == n_obj and np.array_equal(traj_offsets, ref_offsets)),
              "trajectory_distance_bitwise_equal_replay": bits_equal(ref_distance, g_distance) == n_obj,
              "trajectory_speed_bitwise_equal_replay": bits_equal(ref_speed, g_speed) == n_obj}
    passed = all(checks.values())
    shim = {"applied": not args.no_shim, "symbols_bound_to_v1": list(smoke.SHIM_SYMBOLS),
            "source": "frameworks/cuspatial/native/run.py apply_numba_shim"}
    quad_params = {"max_depth": MAX_DEPTH, "max_size": MAX_SIZE, "scale": scale, "area": list(area),
                   "expansion_radius": EXPANSION, "nodes": int(len(tree)), "leaves": int(len(leaves)),
                   "levels": sorted(int(v) for v in tree["level"].unique()),
                   "linestring_quadrant_pairs": int(len(pairs)), "rows_returned": int(len(nearest)),
                   "points_returned": int(np.unique(q_pos).size) if rows_ok else None}
    radius0 = {"expansion_radius": 0.0, "linestring_quadrant_pairs": int(len(pairs0)),
               "points_with_candidate": int(np.isin(leaf_of, pairs0["quad_offset"].to_numpy()).sum()),
               "rows_returned": int(len(nearest0)),
               "rows_point_index_out_of_range": int((nearest0["point_index"].to_numpy() >= n).sum()),
               "note": "the API returns num_points rows; rows of points without a candidate are never written "
                       "(uninitialized, memory-dependent) and the result is scattered in place"}
    tie_info = {"gap": TIE_GAP, "near_ties": int(ties.sum()), "min_gap": float((two[:, 1] - two[:, 0]).min()),
                "rule": "brute force: smallest linestring index among equal distances (cupy argmin); quadtree: "
                        "smaller index on equal distance; tie points excluded from index checks only"}
    nc.export_derived(
        CASE, {"points_x": x, "points_y": y, "ls_x": np.ascontiguousarray(ls_xy[:, 0]),
               "ls_y": np.ascontiguousarray(ls_xy[:, 1]), "ls_offsets": ls_offsets, "nearest_index": b_idx,
               "nearest_distance": b_dist, "object_ids": traj["object_ids"], "traj_x": traj["x"], "traj_y": traj["y"],
               "timestamps_ms": traj["t_ms"], "sorted_order": sorted_order, "traj_offsets": traj_offsets,
               "traj_distance": g_distance, "traj_speed": g_speed},
        meta={"source": f"{CASE} native run.py", "inputs": "generated in-script (seed in config)",
              "generator": {"seed": cfg["seed"], "extent": list(smoke.EXTENT), "linestring_step": LS_STEP,
                            "walk_step": WALK_STEP, "day0_ms": DAY0_MS, "day_ms": DAY_MS, "dt_ms_integers": list(DT_MS),
                            "draw_order": "x, y, linestring starts [L,2], steps [L,S,2] (vertex k+1 = clip(vertex k + "
                                          "step k)), start times [O,1], time steps [O,K-1], start positions "
                                          "[O,1,2], position steps [O,K-1,2] (cumsum), permutation [O*K]"},
              "shim_applied": shim["applied"], "quadtree": quad_params, "quadtree_radius0": radius0, "ties": tie_info,
              "nearest_distance_formula": "pairwise_point_linestring_distance: min over segments of sqrt(d2), d2 from "
                                          "pairwise_d2 in run.py; nvcc contracts every dot(u, w) to fma(u.x, w.x, "
                                          "u.y * w.y) and a + t * ab to fma(ab, t, a)",
              "trajectory_sort": "by object id, then timestamp (cub::DeviceMergeSort::SortPairsCopy, not documented "
                                 "stable; (id, timestamp) keys are unique here, so no tie rule applies)",
              "trajectory_distance_formula": DISTANCE_FORMULA, "units": "distance m (x, y as km), speed m/s",
              "timings_ms_median": {k: v["median"] for k, v in timing.items()},
              "layout": "linestring i = ls_x/ls_y[ls_offsets[i]:ls_offsets[i+1]] (9 vertices, 8 segments); "
                        "nearest_* from the brute force; object_ids/traj_*/timestamps_ms in the shuffled input order; "
                        "sorted_order[j] = input row at sorted position j; trajectory i = sorted rows "
                        "traj_offsets[i]:traj_offsets[i+1]; traj_distance/traj_speed = cuSpatial outputs"})
    env = nc.environment(gpu, extra_packages=smoke.versions(smoke.PACKAGES))
    env["numba_cuda_shim"] = shim
    record = {
        "status": "PASS" if passed else "FAIL",
        "evidence_class": "native_framework_correctness_fixture",
        "api": "quadtree_on_points -> linestring_bounding_boxes -> join_quadtree_and_bounding_boxes -> "
               "quadtree_point_to_nearest_linestring; pairwise_point_linestring_distance; derive_trajectories; "
               "trajectory_distances_and_speeds",
        "config": cfg, "environment": env, "inputs": "generated in-script (seed in config)",
        "quadtree": quad_params,
        "oracle": {"checks": checks,
                   "nearest": {"reference": "CPU float64 brute force over all segments (plain products)",
                               "max_rel_bruteforce_vs_cpu": b_rel,
                               "bruteforce_bitwise_cpu_plain": bits_equal(b_dist, cpu_dist),
                               "bruteforce_bitwise_fma_replay": bits_equal(b_dist, b_replay),
                               "max_rel_quadtree_vs_bruteforce": a_rel,
                               "quadtree_bitwise_bruteforce": bits_equal(a_dist, b_dist),
                               "quadtree_bitwise_fma_replay": bits_equal(a_dist, a_replay),
                               "max_nearest_distance": float(cpu_dist.max()),
                               "min_nearest_distance": float(cpu_dist.min()), "ties": tie_info,
                               "radius0_diagnostic": radius0},
                   "trajectories": {"reference": "NumPy replay of derive_trajectories + "
                                                 "trajectory_distances_and_speeds", "formula": DISTANCE_FORMULA,
                                    "replay_variants": replay_bits,
                                    "offsets_dtype": str(traj_off.dtype), "offsets_returned": int(traj_off.size)}},
        "access": {"points": n, "linestrings": n_ls, "segments": int(n_ls * n_seg), "pairs_brute_force": n * n_ls,
                   "points_per_linestring_nearest": np.bincount(b_idx, minlength=n_ls).tolist(),
                   "trajectory_rows": n_rows, "trajectories": n_obj,
                   "min_segment_length": float(seg_len.min())},
        "phases_ms": ph.phases, "timing": timing,
        "outputs": {"nearest_index_sha256": nc.sha256_array(b_idx), "nearest_distance_sha256": nc.sha256_array(b_dist),
                    "sorted_order_sha256": nc.sha256_array(sorted_order),
                    "traj_distance_sha256": nc.sha256_array(g_distance), "traj_speed_sha256": nc.sha256_array(g_speed)},
    }
    run_dir = nc.write_record(CASE, "native", record)
    print(f"{record['status']} {CASE} quadtree {timing['quadtree_pipeline']['median']} ms "
          f"({quad_params['rows_returned']} rows) brute {timing['pairwise_brute_force']['median']} ms (max rel "
          f"{b_rel:.2e}) derive "
          f"{timing['derive_trajectories']['median']} ms speeds {timing['trajectory_distances_and_speeds']['median']} "
          f"ms (bitwise {replay_bits['thrust_order_fma']['distance']}/{n_obj}); {run_dir}")
    for name, ok in checks.items():
        if not ok:
            print(f"  check failed: {name}")
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
