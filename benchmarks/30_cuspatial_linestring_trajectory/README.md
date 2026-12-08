# cuSpatial nearest linestring · trajectory

Status: native and emulator fixture checks PASS. Simulator timing evidence is reported separately in the [device-code calibration](../../docs/readme_calibration.md).

- Upstream source: `../upstream/cuspatial/` (commit recorded in ../sources.lock.json; 25.04 is the final release)
- API: `quadtree_on_points → linestring_bounding_boxes → join_quadtree_and_bounding_boxes → quadtree_point_to_nearest_linestring`, `cuspatial.pairwise_point_linestring_distance`, `cuspatial.derive_trajectories`, `cuspatial.trajectory_distances_and_speeds`
- Official documentation: https://docs.rapids.ai/api/cuspatial/stable/api_docs/spatial/, https://docs.rapids.ai/api/cuspatial/stable/api_docs/trajectory/
- Input configuration: [config.json](config.json); run.py generates seeded inputs (numba shim: [../frameworks/cuspatial/native/run.py](../frameworks/cuspatial/native/run.py))

## Upstream source files

- [python/cuspatial/cuspatial/core/spatial/join.py](../upstream/cuspatial/python/cuspatial/cuspatial/core/spatial/join.py) (`quadtree_point_to_nearest_linestring`)
- [cpp/include/cuspatial/detail/join/quadtree_point_to_nearest_linestring.cuh](../upstream/cuspatial/cpp/include/cuspatial/detail/join/quadtree_point_to_nearest_linestring.cuh) (per-point minimum reduce_by_key, in-place scatter)
- [cpp/src/join/quadtree_point_to_nearest_linestring.cu](../upstream/cuspatial/cpp/src/join/quadtree_point_to_nearest_linestring.cu) (output rows = point count)
- [cpp/include/cuspatial/detail/algorithm/point_linestring_distance.cuh](../upstream/cuspatial/cpp/include/cuspatial/detail/algorithm/point_linestring_distance.cuh) (quadtree distance: d0 − d3²/d2)
- [cpp/include/cuspatial/detail/kernel/pairwise_distance.cuh](../upstream/cuspatial/cpp/include/cuspatial/detail/kernel/pairwise_distance.cuh), [cpp/include/cuspatial/detail/utility/linestring.cuh](../upstream/cuspatial/cpp/include/cuspatial/detail/utility/linestring.cuh) (brute-force distance: distance to the projected point)
- [python/cuspatial/cuspatial/core/trajectory.py](../upstream/cuspatial/python/cuspatial/cuspatial/core/trajectory.py)
- [cpp/include/cuspatial/detail/trajectory/derive_trajectories.cuh](../upstream/cuspatial/cpp/include/cuspatial/detail/trajectory/derive_trajectories.cuh) (merge sort, offsets)
- [cpp/include/cuspatial/detail/trajectory/trajectory_distances_and_speeds.cuh](../upstream/cuspatial/cpp/include/cuspatial/detail/trajectory/trajectory_distances_and_speeds.cuh) (unit conversion, reduce_by_key)
- [python/cuspatial/cuspatial/tests/test_trajectory.py](../upstream/cuspatial/python/cuspatial/cuspatial/tests/test_trajectory.py)

## Stages

1. [Native GPU](native/README.md)
2. [BaM API / ubench](ubench/README.md)
3. [Device-code simulator](../bam/README.md)

## Correctness and measurement

- nearest: CPU float64 brute force (all segments) and cuSpatial brute force must return the same nearest indices (excluding only ties with gap ≤ 1e-12), with relative distance error ≤ 1e-12. Quadtree join indices must also match brute force for every returned point.
- trajectory: sort order and offsets must match NumPy replay exactly; distance and speed must match bitwise.

Metrics: returned points, quadrant–linestring pairs, nearest-point counts per linestring, latency.

## Porting scope

2 ports read from storage:

- `nearest_linestring`: one thread per storage-backed point measures distances to every segment of 64 linestrings (in GPU memory) and selects the minimum. It follows cuSpatial's formula and operation order without FMA; comparison therefore requires matching nearest indices and relative distance differences within 1e-12.
- `trajectory`: reads shuffled rows from storage, radix-sorts (object id, timestamp) keys, and produces per-object offsets, distances, and speeds. Distances are summed in point order (cuSpatial uses `reduce_by_key` order).
- Expected values are CPU results following the port's operation order. cuSpatial outputs (`nearest_index`, `nearest_distance`, `sorted_order`, `traj_distance`, `traj_speed`) are compared separately.

The cuSpatial quadtree hierarchy and expanded-bbox join are not ported. Native execution requires the cuspatial profile (`.venvs/cuspatial`) and the numba shim.
