# cuML UMAP kNN graph

Status: native and emulator fixture checks PASS. Simulator timing evidence is reported separately in the [device-code calibration](../../docs/readme_calibration.md).

- Upstream source: `../upstream/cuml/` (commit recorded in ../sources.lock.json)
- API: `cuml.neighbors.NearestNeighbors fit / kneighbors`, `cuml.UMAP fit_transform`
- Official documentation: https://docs.nvidia.com/cuml/latest/api/generated/cuml.neighbors.NearestNeighbors/, https://docs.nvidia.com/cuml/latest/api/generated/cuml.manifold.UMAP/
- Input configuration: [config.json](config.json). Input: 512 seeded rows embedding a 2-dimensional latent space in 64 dimensions (an isotropic Gaussian provides no structure for UMAP to preserve)

## Upstream source files

- [python/cuml/cuml/neighbors/nearest_neighbors.pyx](../upstream/cuml/python/cuml/cuml/neighbors/nearest_neighbors.pyx)
- [python/cuml/cuml/manifold/umap/umap.pyx](../upstream/cuml/python/cuml/cuml/manifold/umap/umap.pyx)
- [cpp/src/umap/knn_graph/algo.cuh](../upstream/cuml/cpp/src/umap/knn_graph/algo.cuh)
- [cpp/src/umap/fuzzy_simpl_set/naive.cuh](../upstream/cuml/cpp/src/umap/fuzzy_simpl_set/naive.cuh)

## Stages

1. [Native GPU](native/README.md)
2. [BaM API / ubench](ubench/README.md)
3. [Device-code simulator](../bam/README.md)

## Correctness and measurement

Compare per-row ID sets against CPU exact kNN (float64 squared L2, stable argsort), except rows tied at the 15th/16th distance; squared-distance error ≤ 1e-3. Require finite UMAP embeddings and trustworthiness ≥ 0.80 (n_neighbors 15).

Metrics: rows with matching ID sets, tied rows, distance error, trustworthiness, latency.

## Porting scope

The port constructs UMAP's input kNN graph (all-pairs distances → per-row top-15, including self). With `random_state` specified, UMAP's internal kNN uses the same brute-force method. The fuzzy simplicial set and embedding optimization (SGD) are excluded. The environment is the rapids profile (`.venvs/rapids`).
