# cuSpatial point-in-polygon · quadtree join

Status: native and emulator fixture checks PASS. Simulator timing evidence is reported separately in the [device-code calibration](../../docs/readme_calibration.md).

- Upstream source: `../upstream/cuspatial/` (commit recorded in ../sources.lock.json; 25.04 is the final release)
- API: `cuspatial.point_in_polygon`, `quadtree_on_points → join_quadtree_and_bounding_boxes → quadtree_point_in_polygon`
- Official documentation: https://docs.rapids.ai/api/cuspatial/stable/api_docs/spatial/
- Input configuration: [config.json](config.json); run.py generates seeded inputs (reusing the cuSpatial smoke generator: [../frameworks/cuspatial/native/run.py](../frameworks/cuspatial/native/run.py))

## Upstream source files

- [python/cuspatial/cuspatial/core/spatial/join.py](../upstream/cuspatial/python/cuspatial/cuspatial/core/spatial/join.py)
- [cpp/include/cuspatial/detail/algorithm/is_point_in_polygon.cuh](../upstream/cuspatial/cpp/include/cuspatial/detail/algorithm/is_point_in_polygon.cuh)
- [cpp/include/cuspatial/detail/point_in_polygon.cuh](../upstream/cuspatial/cpp/include/cuspatial/detail/point_in_polygon.cuh)
- [cpp/include/cuspatial/detail/join/quadtree_point_in_polygon.cuh](../upstream/cuspatial/cpp/include/cuspatial/detail/join/quadtree_point_in_polygon.cuh)
- [cpp/include/cuspatial/detail/point_quadtree.cuh](../upstream/cuspatial/cpp/include/cuspatial/detail/point_quadtree.cuh)
- [python/cuspatial/cuspatial/tests/spatial/join/test_point_in_polygon.py](../upstream/cuspatial/python/cuspatial/cuspatial/tests/spatial/join/test_point_in_polygon.py)

## Stages

1. [Native GPU](native/README.md)
2. [BaM API / ubench](ubench/README.md)
3. [Device-code simulator](../bam/README.md)

## Correctness and measurement

The cuSpatial PIP matrix, quadtree join pair set, and shapely `contains_xy`/STRtree `contains` results must match exactly. Every point is more than 1e-9 from polygon edges, so boundary conventions do not affect the result.

Metrics: pair count, points per polygon, ring vertex count, quadtree nodes/leaves, latency.

## Porting scope

3 ports read from storage. Each produces (point, polygon) pairs through a bbox filter followed by a crossing test.

- `pip_join`: checks every polygon bbox per point and reads ring coordinates from storage.
- `grid_join`: reads points from storage cell by cell, sorted using a host-built 32×32 grid index (Morton order, the quadtree's leaf level).
- `grid_build`: builds the same index on the GPU. Storage-backed points → Morton keys → radix sort → cell offsets → coordinate gather → join.

The cuSpatial quadtree hierarchy (max_size subdivision) is not ported. Native execution requires the cuspatial profile (`.venvs/cuspatial`) and the numba shim.
