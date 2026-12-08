# cuGraph triangle count · Jaccard

Status: native and emulator fixture checks PASS. Simulator timing evidence is reported separately in the [device-code calibration](../../docs/readme_calibration.md).

- Upstream source: `../upstream/cugraph/` (commit recorded in ../sources.lock.json)
- API: `cugraph.triangle_count`, `cugraph.jaccard` (`vertex_pair` = all undirected edges u < v)
- Official documentation: https://docs.nvidia.com/cugraph/latest/api_docs/api/cugraph/cugraph.triangle_count/, https://docs.nvidia.com/cugraph/latest/api_docs/api/cugraph/cugraph.jaccard/
- Input configuration: [config.json](config.json), shared graph: upstream `datasets/email-Eu-core.csv` → [../scripts/graph_inputs.py](../scripts/graph_inputs.py) (same CSR as 15–17)

## Upstream source files

- [python/cugraph/cugraph/community/triangle_count.py](../upstream/cugraph/python/cugraph/cugraph/community/triangle_count.py)
- [python/cugraph/cugraph/link_prediction/jaccard.py](../upstream/cugraph/python/cugraph/cugraph/link_prediction/jaccard.py)
- [cpp/src/community/triangle_count_impl.cuh](../upstream/cugraph/cpp/src/community/triangle_count_impl.cuh) (remove self-loops → 2-core → low→high degree edges → intersection)
- [cpp/include/cugraph/prims/transform_reduce_src_dst_nbr_intersection_of_e_endpoints_by_v.cuh](../upstream/cugraph/cpp/include/cugraph/prims/transform_reduce_src_dst_nbr_intersection_of_e_endpoints_by_v.cuh)
- [cpp/src/link_prediction/detail/similarity_impl.cuh](../upstream/cugraph/cpp/src/link_prediction/detail/similarity_impl.cuh) (unweighted path: degrees and intersection size)
- [cpp/src/link_prediction/detail/similarity_functor.cuh](../upstream/cugraph/cpp/src/link_prediction/detail/similarity_functor.cuh) (`jaccard_functor_t`)
- [cpp/include/cugraph/prims/detail/nbr_intersection.cuh](../upstream/cugraph/cpp/include/cugraph/prims/detail/nbr_intersection.cuh)
- [python/cugraph/cugraph/tests/link_prediction/test_jaccard.py](../upstream/cugraph/python/cugraph/cugraph/tests/link_prediction/test_jaccard.py)

## Stages

1. [Native GPU](native/README.md)
2. [BaM API / ubench](ubench/README.md)
3. [Device-code simulator](../bam/README.md)

## Correctness and measurement

The CPU counts |N(u) ∩ N(v)| per edge using ascending CSR rows.

- triangle: per-vertex counts (sum of intersections over that vertex's edges / 2) must exactly match cuGraph.
- Jaccard: `float32(intersection) / float32(deg(u) + deg(v) − intersection)` must match cuGraph float32 bitwise.

Metrics: total triangles, per-vertex distribution, pair count, intersection sizes, latency.

## Porting scope

2 ports read CSR neighbors from storage:

- `triangles`: one warp per vertex v; one lane per neighbor u > v merges elements greater than u from sorted N(v) and N(u). Finds each triangle v < u < w once and increments all three vertices.
- `jaccard`: one thread per edge (u < v) counts the intersection by merging and divides c / (deg u + deg v − c) in float32.

Expected values are exported `triangles`/`jaccard` (cuGraph) and CPU `intersections`. cuGraph's 2-core reduction and degree-based edge orientation are not ported.
