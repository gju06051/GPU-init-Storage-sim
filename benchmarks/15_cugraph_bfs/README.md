# cuGraph BFS

Status: native and emulator fixture checks PASS. Simulator timing evidence is reported separately in the [device-code calibration](../../docs/readme_calibration.md).

- Upstream source: `../upstream/cugraph/` (commit recorded in ../sources.lock.json)
- API: `cugraph.bfs`
- Official documentation: https://docs.nvidia.com/cugraph/latest/api_docs/api/cugraph/cugraph.bfs/
- Input configuration: [config.json](config.json), shared graph: upstream `datasets/email-Eu-core.csv` → [../scripts/graph_inputs.py](../scripts/graph_inputs.py)

## Upstream source files

- [python/cugraph/cugraph/traversal/bfs.py](../upstream/cugraph/python/cugraph/cugraph/traversal/bfs.py)
- [cpp/src/traversal/bfs_impl.cuh](../upstream/cugraph/cpp/src/traversal/bfs_impl.cuh)
- [python/cugraph/cugraph/tests/traversal/test_bfs.py](../upstream/cugraph/python/cugraph/cugraph/tests/traversal/test_bfs.py)
- [datasets/email-Eu-core.csv](../upstream/cugraph/datasets/email-Eu-core.csv)

## Stages

1. [Native GPU](native/README.md)
2. [BaM API / ubench](ubench/README.md)
3. [Device-code simulator](../bam/README.md)

## Correctness and measurement

Per-vertex distances must exactly match CPU BFS on the same CSR (-1 for unreachable vertices). Also verify that cuGraph predecessors form a BFS tree (neighbors one level earlier).

Metrics: number of levels, frontier size per level, adjacency entries/bytes read, BFS latency.

## Porting scope

A top-down BFS port that stores CSR (offsets/indices) on storage and reads frontier vertices' neighbor rows at each level. The cuGraph Python API is also called with direction optimization disabled. Since predecessors are not unique, the expected output is the distance array.
