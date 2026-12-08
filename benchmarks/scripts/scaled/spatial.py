"""Spatial cases at the scaled tiers: 21's grid joins over uniform points generated cell by cell in Morton order
(the fixture's 24 polygons, a finer grid), 30's nearest linestring over uniform points (the fixture's 64
linestrings) and its trajectories, windows of 64 objects x 256 points shuffled as the fixture's. References in
the kernels' double-precision operation order (numba, no fastmath: no fma contraction)."""
import numpy as np
from numba import njit

from . import Out, case, chunk_rng, chunks, fit, skip, test
from .common import DERIVED
from .media import pool_map, writer

# ------------------------------------------------------------------ 21 grid join, grid build
skip("21_cuspatial_pip_join/pip_join", "every point tests every polygon's bounding box (points x polygons); "
     "grid_join and grid_build cover the scaled tiers")

GRID = 256                 # cells per axis: 16-bit Morton keys, two radix passes in grid_build
LO, HI = 0.0, 100.0        # the fixture's extent, both axes: the points and the grid bounds
CHUNK_POINTS = 1 << 21     # points per generation chunk (whole cells, at most 1024: tiny has several chunks)


@njit(nogil=True)
def _axis(v, lo, hi, grid):
    """k_media grid_axis."""
    c = np.int64(((v - lo) / (hi - lo)) * grid)
    return 0 if c < 0 else grid - 1 if c >= grid else c


@njit(nogil=True)
def _morton(cx, cy):
    key = 0
    for b in range(31):
        key |= ((cx >> b) & 1) << (2 * b) | ((cy >> b) & 1) << (2 * b + 1)
    return key


@njit(nogil=True)
def _demorton(key):
    cx = cy = 0
    for b in range(31):
        cx |= ((key >> (2 * b)) & 1) << b
        cy |= ((key >> (2 * b + 1)) & 1) << b
    return cx, cy


@njit(nogil=True)
def _cell_points(k0, counts, u, v, grid, xs, ys):
    """The points of cells k0.. (Morton keys) in key order, uniform in their cell; a draw that grid_axis puts in
    a neighbouring cell (on an edge, by rounding) moves to its cell's centre, so the points stay sorted by key."""
    w = (HI - LO) / grid
    j = 0
    for k in range(k0, k0 + counts.size):
        cx, cy = _demorton(k)
        for _ in range(counts[k - k0]):
            x, y = LO + (cx + u[j]) * w, LO + (cy + v[j]) * w
            if _axis(x, LO, HI, grid) != cx:
                x = LO + (cx + 0.5) * w
            if _axis(y, LO, HI, grid) != cy:
                y = LO + (cy + 0.5) * w
            xs[j], ys[j] = x, y
            j += 1


@njit(nogil=True)
def _in_ring(rx, ry, first, last, px, py):
    """k_media point_in_ring: the crossing test, ((x2 - x1) * (py - y1)) / (y2 - y1) + x1 rounded op by op."""
    inside = False
    for k in range(first, last - 1):
        x1, y1, x2, y2 = rx[k], ry[k], rx[k + 1], ry[k + 1]
        if (y1 > py) != (y2 > py):
            if px < (x2 - x1) * (py - y1) / (y2 - y1) + x1:
                inside = not inside
    return inside


@njit(nogil=True)
def _cell_pairs(first, k0, counts, xs, ys, cell_offsets, cell_polys, rx, ry, poly_offsets, bboxes, out, write):
    """k_media grid_join's tests: each point of cell k against each polygon with an item at k (bounding box,
    then the ring); (point, polygon) rows by point, then polygon. Returns the count (write=False: count only)."""
    n = j = 0
    for k in range(k0, k0 + counts.size):
        for _ in range(counts[k - k0]):
            x, y = xs[j], ys[j]
            for q in range(cell_offsets[k], cell_offsets[k + 1]):
                p = cell_polys[q]
                if x < bboxes[p, 0] or y < bboxes[p, 1] or x > bboxes[p, 2] or y > bboxes[p, 3]:
                    continue
                if not _in_ring(rx, ry, poly_offsets[p], poly_offsets[p + 1], x, y):
                    continue
                if write:
                    out[n, 0], out[n, 1] = first + j, p
                n += 1
            j += 1
    return n


def rings_21():
    d = DERIVED / "21_cuspatial_pip_join"
    return {n: np.load(d / f"{n}.npy") for n in ("ring_x", "ring_y", "poly_offsets", "bboxes")}


def grid_items(bboxes, grid):
    """cases_wave2.grid_items over the bounds (LO, LO, HI, HI): (polygon, cell key) for every cell a polygon's
    bounding box overlaps."""
    items = []
    for p, (bx0, by0, bx1, by1) in enumerate(bboxes.tolist()):
        cx0, cx1 = _axis(bx0, LO, HI, grid), _axis(bx1, LO, HI, grid)
        cy0, cy1 = _axis(by0, LO, HI, grid), _axis(by1, LO, HI, grid)
        items += [(p, _morton(cx, cy)) for cy in range(cy0, cy1 + 1) for cx in range(cx0, cx1 + 1)]
    return np.array(items, np.int64).reshape(-1, 2)


def size_21(tier):
    rings = rings_21()
    rx, ry, po = rings["ring_x"], rings["ring_y"], rings["poly_offsets"]
    area = sum(0.5 * float(np.sum(rx[a:b - 1] * ry[a + 1:b] - rx[a + 1:b] * ry[a:b - 1]))
               for a, b in zip(po[:-1].tolist(), po[1:].tolist()))
    pairs = 16 * 1.1 * area / (HI - LO) ** 2  # pair bytes per point: the polygons' area share, 10 % margin
    n_items = len(grid_items(rings["bboxes"], GRID))
    # storage: x, y per point (both variants share the points). GPU, grid_build (grid_join holds less: the index,
    # 8 B, and the pairs): radix keys and permutations 32 B, sorted x, y 16 B, histogram 1 B, pairs; fixed:
    # cell offsets, per item 16 B + count 4 B + pair offset 8 B
    return fit(tier, 16, gpu_per_unit=int(np.ceil(49 + pairs)), fixed=8 * (GRID * GRID + 1) + 28 * n_items)


@case("21_cuspatial_pip_join", plan=lambda tier: {"points": size_21(tier)[0], "grid": GRID,
                                                     "storage_bytes": size_21(tier)[0] * 16, "note": size_21(tier)[1]})
def cuspatial_grid(out: Out, tier):
    """Uniform points over the fixture's square, Poisson counts per cell of a GRID x GRID lattice, written cell
    by cell in Morton order: the stable sort by cell key is the identity (expected_index = 0..n-1, sorted_x is
    points_x) and the grid index reads runs of storage. The fixture's polygons and grid_items."""
    name = "21_cuspatial_pip_join"
    n_target, note = size_21(tier)
    rings = rings_21()
    rx, ry, po, bb = (rings[k] for k in ("ring_x", "ring_y", "poly_offsets", "bboxes"))
    items = grid_items(bb, GRID)
    order = np.lexsort((items[:, 0], items[:, 1]))  # per cell, its polygons ascending
    cell_polys = items[order, 0]
    cell_poly_offsets = np.searchsorted(items[order, 1], np.arange(GRID * GRID + 1)).astype(np.int64)
    lam = n_target / (GRID * GRID)
    counts = chunk_rng(name, tier, 0, 0).poisson(lam, GRID * GRID).astype(np.int64)
    offsets = np.concatenate([[0], np.cumsum(counts)]).astype(np.int64)
    n = int(offsets[-1])
    step = 1 << max(0, min(10, int(np.log2(max(1.0, CHUNK_POINTS / max(lam, 1e-9))))))  # cells per chunk
    with writer(out.der_memmap("points_x", (n,), np.float64)) as wx, \
            writer(out.der_memmap("points_y", (n,), np.float64)) as wy:
        def work(item):
            i, (k0, k1) = item
            a, m = int(offsets[k0]), int(offsets[k1] - offsets[k0])
            rng = chunk_rng(name, tier, 1, i)
            u, v = rng.random(m), rng.random(m)
            xs, ys = np.empty(m), np.empty(m)
            _cell_points(k0, counts[k0:k1], u, v, GRID, xs, ys)
            args = (a, k0, counts[k0:k1], xs, ys, cell_poly_offsets, cell_polys, rx, ry, po, bb)
            pairs = np.empty((_cell_pairs(*args, np.empty((0, 2), np.int64), False), 2), np.int64)
            _cell_pairs(*args, pairs, True)
            wx.rows(a, xs), wy.rows(a, ys)
            return pairs
        parts = pool_map(work, list(enumerate(chunks(GRID * GRID, step))))
    for nm in ("x", "y"):  # the points are already in index order
        out.link(out.der_path(f"points_{nm}.npy"), f"derived/{name}/sorted_{nm}.npy",
                 out.files[f"derived/{name}/points_{nm}.npy"]["sha256"])
    with writer(out.der_memmap("expected_pairs", (sum(len(p) for p in parts), 2), np.int64)) as w:
        pos = 0
        for p in parts:
            w.rows(pos, p)
            pos += len(p)
    with writer(out.der_memmap("expected_index", (n,), np.int64)) as w:
        for a, b in chunks(n, 1 << 24):
            w.rows(a, np.arange(a, b, dtype=np.int64))
    out.der("expected_cell_offsets", offsets)
    out.der("grid_items", items)
    for k, arr in rings.items():
        out.der(k, arr)
    out.config({"grid": GRID})
    out.lock({"n_points": n, "bounds": [LO, LO, HI, HI], "grid": GRID, "n_items": len(items), "n_pairs": pos,
              "points": f"uniform over [{LO}, {HI})^2: Poisson({lam:.3f}) per cell, cells in Morton (z) order, "
                        "uniform within the cell (a draw grid_axis puts in the next cell moves to the centre)",
              "polygons": "the fixture's 24 rings, bounding boxes and offsets",
              "oracle": "k_media grid_join's bounding box and crossing tests over the grid_items, numba in double "
                        "precision op by op; index = identity (points in key order)"})
    return {"points": n, "grid": GRID, "items": len(items), "pairs": pos, "storage_bytes": n * 16, "note": note}


@test("21_cuspatial_pip_join")
def check_21(root, tier):
    import bundle  # noqa: F401  (cases_wave2 imports it)
    import cases_wave2 as w2
    import ref_wave2 as rw
    d = lambda n: np.load(root / tier / "derived/21_cuspatial_pip_join" / f"{n}.npy", mmap_mode="r")  # noqa: E731
    px, py = np.asarray(d("points_x")), np.asarray(d("points_y"))
    bb = np.asarray(d("bboxes"))
    keys = w2.morton2(w2.grid_axis(px, LO, HI, GRID), w2.grid_axis(py, LO, HI, GRID))
    order = np.argsort(keys, kind="stable")
    cells = np.searchsorted(keys[order], np.arange(GRID * GRID + 1), side="left")
    pairs = rw.pip_pairs(d("ring_x"), d("ring_y"), d("poly_offsets"), bb, px, py)
    return {"index": np.array_equal(d("expected_index"), order),
            "cell_offsets": np.array_equal(d("expected_cell_offsets"), cells),
            "sorted": np.array_equal(d("sorted_x"), px[order]) and np.array_equal(d("sorted_y"), py[order]),
            "items": np.array_equal(d("grid_items"), w2.grid_items(bb, (LO, LO, HI, HI), GRID)),
            "pairs": np.array_equal(d("expected_pairs"), pairs)}


# ------------------------------------------------------------------ 30 nearest linestring, trajectories
CHUNK = 1 << 18                     # points per generation chunk (nearest; trajectories: half)
OBJECTS, PER = 64, 256              # trajectories: windows of 64 objects x 256 points (the fixture's set)
WINDOW = OBJECTS * PER
DAY0_MS, DAY_MS, DT_MS = 1_790_812_800_000, 86_400_000, (1000, 60001)  # the native runner's times
WALK_STEP = 0.5
TRAJ_CAP = 1 << 28  # trajectory points: 7 radix passes (54-bit keys), each with a serial scan of n / 4 entries


@njit(nogil=True)
def _segment_dist2(cx, cy, ax, ay, bx, by):
    """k_media segment_dist2 (cuSpatial point_to_segment_distance_squared without fma)."""
    abx, aby, acx, acy = bx - ax, by - ay, cx - ax, cy - ay
    l2 = abx * abx + aby * aby
    if l2 == 0.0:
        return acx * acx + acy * acy
    r = acx * abx + acy * aby
    if r <= 0.0 or r >= l2:
        bcx, bcy = cx - bx, cy - by
        dac, dbc = acx * acx + acy * acy, bcx * bcx + bcy * bcy
        return dac if dac < dbc else dbc
    t = r / l2
    pcx, pcy = cx - (ax + t * abx), cy - (ay + t * aby)
    return pcx * pcx + pcy * pcy


@njit(nogil=True)
def _nearest(px, py, lx, ly, lo, nearest, dist):
    """k_media nearest_linestring: per linestring the smallest segment distance, the strictly smallest linestring
    (ties to the lower index), then the square root."""
    for i in range(px.size):
        best, best_l = np.inf, -1
        for ls in range(lo.size - 1):
            d = np.inf
            for k in range(lo[ls], lo[ls + 1] - 1):
                s = _segment_dist2(px[i], py[i], lx[k], ly[k], lx[k + 1], ly[k + 1])
                d = s if s < d else d
            if d < best:
                best, best_l = d, ls
        nearest[i], dist[i] = best_l, np.sqrt(best)


@njit(nogil=True)
def _trajectory_stats(xs, ys, ts, dist, speed):
    """k_media trajectory_stats over objects whose points are in sorted (time) order, PER each: segment lengths
    summed in order (km), meters = km * 1000, seconds = ms * 1.0 / 1000, speed = meters / seconds."""
    for o in range(dist.size):
        a = o * PER
        km = 0.0
        for j in range(a + 1, a + PER):
            dx, dy = xs[j] - xs[j - 1], ys[j] - ys[j - 1]
            km = km + np.sqrt(dx * dx + dy * dy)
        meters = km * 1000.0
        dist[o], speed[o] = meters, meters / ((np.float64(ts[a + PER - 1] - ts[a]) * 1.0) / 1000.0)


def linestrings_30():
    d = DERIVED / "30_cuspatial_linestring_trajectory"
    return {n: np.load(d / f"{n}.npy") for n in ("ls_x", "ls_y", "ls_offsets")}


def size_30(tier, variant):
    if variant == "nearest_linestring":  # storage: x, y per point; GPU: nearest (8 B) and distance (8 B)
        return fit(tier, 16, gpu_per_unit=16, multiple=1024)
    # trajectory: storage: object id, timestamp, x, y; GPU: radix keys and permutations 32 B, histogram 1 B, and
    # offset, distance, speed per object (1/256 of 24 B)
    units, note = fit(tier, 32, gpu_per_unit=34, multiple=WINDOW, cap_units=TRAJ_CAP)
    if note and units == TRAJ_CAP:
        note += ": the GPU sort's 7 radix passes each scan n / 4 histogram entries in one thread"
    return units, note


def plan_30(tier):
    nl, tr = size_30(tier, "nearest_linestring"), size_30(tier, "trajectory")
    return {"points_nearest": nl[0], "points_trajectory": tr[0],
            "storage_bytes": {"nearest_linestring": nl[0] * 16, "trajectory": tr[0] * 32},
            "note": "; ".join(f"{v}: {n}" for v, n in (("nearest_linestring", nl[1]), ("trajectory", tr[1])) if n)
            or None}


@case("30_cuspatial_linestring_trajectory", plan=plan_30)
def cuspatial_linestring_trajectory(out: Out, tier):
    """nearest_linestring: uniform points over the fixture's square and its 64 linestrings. trajectory: windows of
    64 objects x 256 points drawn as the native runner draws them (start times in one day, steps of 1-60 s, random
    walks), each window's rows shuffled: the GPU sort is a full sort, its gathers stay within a window."""
    name = "30_cuspatial_linestring_trajectory"
    n_near, note_n = size_30(tier, "nearest_linestring")
    n_traj, note_t = size_30(tier, "trajectory")
    ls = linestrings_30()
    lx, ly, lo = ls["ls_x"], ls["ls_y"], ls["ls_offsets"].astype(np.int64)
    with writer(out.der_memmap("points_x", (n_near,), np.float64)) as wx, \
            writer(out.der_memmap("points_y", (n_near,), np.float64)) as wy, \
            writer(out.der_memmap("expected_nearest_nearest", (n_near,), np.int64)) as wn, \
            writer(out.der_memmap("expected_distance_nearest", (n_near,), np.float64)) as wd:
        def near(item):
            i, (a, b) = item
            rng = chunk_rng(name, tier, 0, i)
            px, py = rng.uniform(LO, HI, b - a), rng.uniform(LO, HI, b - a)
            nearest, dist = np.empty(b - a, np.int64), np.empty(b - a)
            _nearest(px, py, lx, ly, lo, nearest, dist)
            wx.rows(a, px), wy.rows(a, py), wn.rows(a, nearest), wd.rows(a, dist)
        pool_map(near, list(enumerate(chunks(n_near, CHUNK))))
    for k, arr in ls.items():
        out.der(k, arr)
    n_obj = n_traj // PER
    files = [("object_ids", np.int64), ("timestamps_ms", np.int64), ("traj_x", np.float64), ("traj_y", np.float64),
             ("expected_sorted_order_trajectory", np.int64)]
    ctx = [writer(out.der_memmap(f, (n_traj,), t)) for f, t in files] + \
        [writer(out.der_memmap(f"expected_{f}_trajectory", (n_obj,), np.float64)) for f in ("distance", "speed")]
    ws = [c.__enter__() for c in ctx]
    try:
        def traj(item):
            i, (a, b) = item
            rng = chunk_rng(name, tier, 1, i)
            nw = (b - a) // WINDOW
            t0 = rng.integers(DAY0_MS, DAY0_MS + DAY_MS, (nw, OBJECTS, 1))
            dt = rng.integers(*DT_MS, (nw, OBJECTS, PER - 1))
            p0 = rng.uniform(LO, HI, (nw, OBJECTS, 1, 2))
            dp = rng.uniform(-WALK_STEP, WALK_STEP, (nw, OBJECTS, PER - 1, 2))
            perm = np.stack([rng.permutation(WINDOW) for _ in range(nw)])  # row r of a window holds point perm[r]
            ts = np.cumsum(np.concatenate([t0, dt], axis=2), axis=2).reshape(nw, WINDOW)
            pos = np.cumsum(np.concatenate([p0, dp], axis=2), axis=2).reshape(nw, WINDOW, 2)
            ids = (np.arange(nw * OBJECTS, dtype=np.int64) + a // PER).reshape(nw, OBJECTS)
            ids = np.repeat(ids, PER, axis=1)
            take = np.take_along_axis
            inv = np.argsort(perm, axis=1)  # sorted position g (object, time) -> its input row
            base = a + WINDOW * np.arange(nw, dtype=np.int64)[:, None]
            cols = (take(ids, perm, 1), take(ts, perm, 1), take(pos[..., 0], perm, 1), take(pos[..., 1], perm, 1),
                    inv + base)
            for w, col in zip(ws, cols):
                w.rows(a, col.ravel())
            dist, speed = np.empty((b - a) // PER), np.empty((b - a) // PER)
            _trajectory_stats(pos[..., 0].ravel(), pos[..., 1].ravel(), ts.ravel(), dist, speed)
            ws[5].rows(a // PER, dist), ws[6].rows(a // PER, speed)
        pool_map(traj, list(enumerate(chunks(n_traj, CHUNK // 2))))
    finally:
        for c in ctx:
            c.__exit__(None, None, None)
    out.der("expected_offsets_trajectory", np.arange(n_obj + 1, dtype=np.int64) * PER)
    out.lock({"nearest_linestring": {"points": n_near, "points_generator": f"uniform over [{LO}, {HI})^2",
                                     "linestrings": "the fixture's 64 linestrings",
                                     "oracle": "k_media nearest_linestring, numba in double precision op by op"},
              "trajectory": {"points": n_traj, "objects": n_obj, "points_per_object": PER,
                             "generator": "windows of 64 objects: start times uniform in one day from "
                                          f"{DAY0_MS} ms, steps integers{list(DT_MS)} ms, start positions uniform "
                                          f"over the square, steps uniform in [-{WALK_STEP}, {WALK_STEP}]^2 "
                                          "(cumsum); the window's rows shuffled",
                             "oracle": "stable order by (object, time) = the draw order per window; per object "
                                       "k_media trajectory_stats in sorted order"}})
    note = "; ".join(f"{v}: {n}" for v, n in (("nearest_linestring", note_n), ("trajectory", note_t)) if n) or None
    return {"points_nearest": n_near, "points_trajectory": n_traj, "objects": n_obj,
            "storage_bytes": {"nearest_linestring": n_near * 16, "trajectory": n_traj * 32}, "note": note}


@test("30_cuspatial_linestring_trajectory")
def check_30(root, tier):
    import ref_wave3 as r3
    d = lambda n: np.asarray(np.load(root / tier / "derived/30_cuspatial_linestring_trajectory" / f"{n}.npy",  # noqa
                                     mmap_mode="r"))
    nearest, distance = r3.nearest_linestring(d("points_x"), d("points_y"), d("ls_x"), d("ls_y"), d("ls_offsets"))
    ids = d("object_ids")
    order, offsets, dist, speed = r3.trajectory(ids, d("timestamps_ms"), d("traj_x"), d("traj_y"), int(ids.max()) + 1)
    return {"nearest": np.array_equal(d("expected_nearest_nearest"), nearest),
            "distance": np.array_equal(d("expected_distance_nearest").view(np.int64), distance.view(np.int64)),
            "sorted_order": np.array_equal(d("expected_sorted_order_trajectory"), order),
            "offsets": np.array_equal(d("expected_offsets_trajectory"), offsets),
            "trajectory distance": np.array_equal(d("expected_distance_trajectory").view(np.int64),
                                                  dist.view(np.int64)),
            "speed": np.array_equal(d("expected_speed_trajectory").view(np.int64), speed.view(np.int64))}
