# Native GPU baseline

**2026-10-09, A100 80GB PCIe: all 3 runs PASS** — the kNN graph matches CPU exact kNN, UMAP trustworthiness 0.996. A100 records [r1](../../../gpu_emulator/docs/data/a100_20261009/native/r1/20_cuml_umap_knn_graph.json) · [r2](../../../gpu_emulator/docs/data/a100_20261009/native/r2/20_cuml_umap_knn_graph.json) · [r3](../../../gpu_emulator/docs/data/a100_20261009/native/r3/20_cuml_umap_knn_graph.json), runner [run.py](run.py)

API: `cuml.neighbors.NearestNeighbors(n_neighbors=15) fit / kneighbors`, `cuml.UMAP(n_neighbors=15, n_components=2, random_state=seed) fit_transform` (RAPIDS 26.08 wheel, `benchmarks/.venvs/rapids`).

- Input: 512 seeded rows embedding a 2-dimensional latent space (uniform [-1, 1]²) in 64 dimensions by Gaussian projection, with N(0, 0.01²) noise (`latent_dim` and `noise_std` in `config.json`)
- kNN oracle: ID sets and order match CPU exact kNN (float64) in 512/512 rows, squared-distance error 8.9e-05, self is the first neighbor at distance 0; 2 rows classified as tied at the 15th/16th distance (minimum gap 5.3e-04)
- Input rationale: the first 512 rows of `vectors.npy` are isotropic N(0, I₆₄), with no structure to preserve in 2 dimensions, so they are not used for the trustworthiness check
- UMAP embeddings are finite and bitwise identical across repeated runs
- kNN 0.51 ms, UMAP fit_transform 93 ms
- BaM-stage inputs: X, kNN IDs/distances, and UMAP embeddings (`data/derived/20_cuml_umap_knn_graph/`)

Times are medians across 3 A100 runs. Each run reports the median of 20 measurements after 3 warmups (host wall time, including device synchronization). Launch overhead is substantial at fixture scale.

On the A100, [native.sh](../../../gpu_emulator/a100/native.sh) executed this command for each runner inside the container.

```bash
benchmarks/.venvs/rapids/bin/python benchmarks/20_cuml_umap_knn_graph/native/run.py --gpu 0
```
