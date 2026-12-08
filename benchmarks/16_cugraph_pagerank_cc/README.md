# cuGraph PageRank · connected components

Status: native and emulator fixture checks PASS. Simulator timing evidence is reported separately in the [device-code calibration](../../docs/readme_calibration.md).

- Upstream source: `../upstream/cugraph/` (commit recorded in ../sources.lock.json)
- API: `cugraph.pagerank`, `cugraph.connected_components`
- Official documentation: https://docs.nvidia.com/cugraph/latest/api_docs/api/cugraph/cugraph.pagerank/, https://docs.nvidia.com/cugraph/latest/api_docs/api/cugraph/cugraph.connected_components/
- Input configuration: [config.json](config.json), shared graph: upstream `datasets/email-Eu-core.csv` → [../scripts/graph_inputs.py](../scripts/graph_inputs.py)

## Upstream source files

- [python/cugraph/cugraph/link_analysis/pagerank.py](../upstream/cugraph/python/cugraph/cugraph/link_analysis/pagerank.py)
- [cpp/src/link_analysis/pagerank_impl.cuh](../upstream/cugraph/cpp/src/link_analysis/pagerank_impl.cuh) (convergence: L1 change between consecutive iterations < tol)
- [python/cugraph/cugraph/components/connectivity.py](../upstream/cugraph/python/cugraph/cugraph/components/connectivity.py)
- [cpp/src/components/weakly_connected_components_impl.cuh](../upstream/cugraph/cpp/src/components/weakly_connected_components_impl.cuh)
- [python/cugraph/cugraph/tests/link_analysis/test_pagerank.py](../upstream/cugraph/python/cugraph/cugraph/tests/link_analysis/test_pagerank.py)

## Stages

1. [Native GPU](native/README.md)
2. [BaM API / ubench](ubench/README.md)
3. [Device-code simulator](../bam/README.md)

## Correctness and measurement

PageRank: maximum per-vertex error ≤ 1e-6 against CPU float64 power iteration (uniform teleportation, no dangling vertices, iterated until L1 change < 1e-14). CC: same partition as CPU union-find (compare the minimum vertex ID per component).

Metrics: iteration count, adjacency reads per iteration, PageRank/CC latency.

## Porting scope

A pull PageRank port and a label-propagation CC port store the CSR on storage and read all adjacency entries each iteration. The CC expected output is trivial because this graph has 1 connected component. The cuGraph PageRank graph configuration (float64 unit weights) is documented in the [native README](native/README.md).
