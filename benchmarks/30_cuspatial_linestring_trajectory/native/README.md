# Native GPU baseline

**2026-10-09, A100 80GB PCIe: all 3 runs PASS** — A100 records [r1](../../../gpu_emulator/docs/data/a100_20261009/native/r1/30_cuspatial_linestring_trajectory.json) · [r2](../../../gpu_emulator/docs/data/a100_20261009/native/r2/30_cuspatial_linestring_trajectory.json) · [r3](../../../gpu_emulator/docs/data/a100_20261009/native/r3/30_cuspatial_linestring_trajectory.json), runner [run.py](run.py)

API: `quadtree_on_points → linestring_bounding_boxes → join_quadtree_and_bounding_boxes → quadtree_point_to_nearest_linestring`, `pairwise_point_linestring_distance`, `derive_trajectories`, `trajectory_distances_and_speeds` (cuspatial 25.04, `benchmarks/.venvs/cuspatial`).

- Input: seed 20261001. 8,192 uniform points in [0,100]² and 64 linestrings (9 vertices, steps in [−6,6]², clipped at each vertex). Trajectories: 64 × 256 points (start times in ms within 2026-10-01, time steps 1,000–60,000 ms, position steps [−0.5,0.5]²), with rows shuffled by permutation.
- Applied the numba shim (workaround for the numba-cuda 0.4.0 × driver 580 segfault)
- Brute force (524,288 pairs): all 8,192 nearest indices match CPU float64, 0 ties (minimum gap 1.0e-4), maximum relative distance error 3.5e-13. Exactly reproducing nvcc FMA contraction (the first product in `dot`, `a + t·ab`) matches all 8,192 values bitwise (ordinary multiplication matches 7,105).
- Quadtree (depth 7, max_size 128, bbox expansion 20): maximum nearest distance 18.4 < 20, so every point's nearest linestring is a candidate for its leaf. Returns all 8,192 points; every index matches brute force. The different distance formula (d0 − d3²/d2) gives a maximum relative difference of 1.0e-9; reproducing that formula including FMA matches all 8,192 values bitwise.
- Expansion 0 diagnostic: 7,482 points have candidates, but the API still returns 8,192 rows. The 710 rows without candidates contain unwritten memory (point_index ≥ 8192 in all 3 A100 runs), so row count cannot identify missing points.
- Trajectory: sort order = NumPy lexsort(object id, timestamp; unique keys, no ties), with matching offsets (64 int32 values). All 64 distances/speeds match replay bitwise. step = sqrt(fma(dx, dx, dy·dy)); summation follows thrust reduce_by_key order (a balanced binary tree over 64 values per warp, followed by sequential addition of 4 warp sums); distance = sum × 1000 (m, interpreting x/y as km); speed = distance / (Δt ms × 1 / 1000) (m/s). Sequential summation matches only 11 values (maximum relative error 1.0e-15); tree summation without FMA matches 60.
- quadtree pipeline 35.6 ms, brute force 19.5 ms, derive_trajectories 6.45 ms, trajectory_distances_and_speeds 6.30 ms
- BaM-stage inputs (`data/derived/30_cuspatial_linestring_trajectory/`): `points_x`/`points_y` float64 [8192], `ls_x`/`ls_y` float64 [576], `ls_offsets` int64 [65], `nearest_index` int64 [8192], `nearest_distance` float64 [8192], `object_ids` int32 [16384], `traj_x`/`traj_y` float64 [16384], `timestamps_ms` int64 [16384] (shuffled input order), `sorted_order` int64 [16384], `traj_offsets` int64 [65], `traj_distance`/`traj_speed` float64 [64]

Times are medians across 3 A100 runs. Each run reports the median of 20 measurements after 3 warmups (host wall time, including device synchronization). Launch overhead is substantial at fixture scale.

On the A100, [native.sh](../../../gpu_emulator/a100/native.sh) executed this command for each runner inside the container.

```bash
benchmarks/.venvs/cuspatial/bin/python benchmarks/30_cuspatial_linestring_trajectory/native/run.py --gpu 0
```
