## 5. cuSpatial — Spatial data

Status: 5 of 6 operations in cases 21·30 PASS in native/ubench/GIDS. Window filter has PASS status in native smoke only. Stages: [native](native/README.md) · [ubench](ubench/README.md) · [gids](gids/README.md)

| Workload | Steps | Use case | Potential GIDS access pattern |
| --- | --- | --- | --- |
| Point-in-polygon | Determine whether points lie inside polygon boundaries | Classify GPS points by administrative region | Polygon-offset and coordinate reads |
| Spatial join | Join points/polygons by spatial relationships | Link location-based records | Candidate-pair searches followed by geometry gathers |
| Quadtree build / query | Build a spatial-partition index and select candidates | Accelerate spatial searches | Tree/index traversal |
| Nearest linestring | Find nearby segments/paths for points | Road matching | Variable-length coordinates of candidate linestrings |
| Spatial window filter | Select points inside a rectangle | Map-region filtering | Coordinate scans and selected-row gathers |
| Distance / trajectory | Compute location distances and path statistics | Movement analysis | Trajectory-offset and coordinate-range reads |

Final release: 25.04; upstream is archived. Do not share its environment with RAPIDS 26.08. Prioritize quadtree candidate search → polygon-coordinate gather. Specify boundary-point inclusion in the oracle.

[Official documentation](https://docs.rapids.ai/api/cuspatial/stable/). Pinned source: `upstream/cuspatial/`; Source locations: `cpp`, `python/cuspatial`. Environment profile: `cuspatial`.

