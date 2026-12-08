# Native GPU baseline

**2026-10-09, A100 80GB PCIe: all 3 runs PASS** — A100 records [r1](../../../gpu_emulator/docs/data/a100_20261009/native/r1/21_cuspatial_pip_join.json) · [r2](../../../gpu_emulator/docs/data/a100_20261009/native/r2/21_cuspatial_pip_join.json) · [r3](../../../gpu_emulator/docs/data/a100_20261009/native/r3/21_cuspatial_pip_join.json), runner [run.py](run.py)

API: `cuspatial.point_in_polygon`, `quadtree_on_points → join_quadtree_and_bounding_boxes → quadtree_point_in_polygon` (cuspatial 25.04, `benchmarks/.venvs/cuspatial`).

- Input: seed 20261001, 8,192 uniform points in [0,100]² + 24 star polygons (r 4–12, 219 ring vertices). Uses the smoke generator unchanged.
- Applied the numba shim (workaround for the numba-cuda 0.4.0 × driver 580 segfault; `apply_numba_shim` from the smoke runner)
- Minimum point–edge distance 5.7e-5 (> 1e-9)
- Oracle: 0 PIP matrix mismatches; all 1,974 quadtree join pairs match shapely `contains_xy`/STRtree. Overlapping polygons place 355 points in at least 2 polygons; 6,680 points belong to none.
- point_in_polygon 31.4 ms, quadtree build 7.5 ms + join query 10.0 ms (depth 7, max_size 128)
- BaM-stage inputs (`data/derived/21_cuspatial_pip_join/`): `points_x`/`points_y` float64 [8192], `ring_x`/`ring_y` float64 [219] (closed rings), `poly_offsets` int64 [25], `bboxes` float64 [24, 4], `expected_pairs` int64 [1974, 2] (point, polygon)

Times are medians across 3 A100 runs. Each run reports the median of 20 measurements after 3 warmups (host wall time, including device synchronization). Launch overhead is substantial at fixture scale.

On the A100, [native.sh](../../../gpu_emulator/a100/native.sh) executed this command for each runner inside the container.

```bash
benchmarks/.venvs/cuspatial/bin/python benchmarks/21_cuspatial_pip_join/native/run.py --gpu 0
```
