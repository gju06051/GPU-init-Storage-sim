# Native GPU baseline

**2026-10-09, A100 80GB PCIe: all 3 runs PASS** — A100 records [r1](../../../gpu_emulator/docs/data/a100_20261009/native/r1/10_cuml_kmeans_assign.json) · [r2](../../../gpu_emulator/docs/data/a100_20261009/native/r2/10_cuml_kmeans_assign.json) · [r3](../../../gpu_emulator/docs/data/a100_20261009/native/r3/10_cuml_kmeans_assign.json), runner [run.py](run.py)

API: `cuml.cluster.KMeans fit / predict` (RAPIDS 26.08 wheel, `benchmarks/.venvs/rapids`).

- K=32, max_iter 50, fixed seed; predict 0.40 ms, fit 2.9 s (first call)
- Oracle: matches CPU nearest-centroid assignment with the same centroids in 4,096/4,096 rows; all 32 clusters are used
- BaM-stage inputs: centroids and cuML labels (`data/derived/10_cuml_kmeans_assign/`)

Times are medians across 3 A100 runs. Each run reports the median of 20 measurements after 3 warmups (host wall time, including device synchronization). Fit time is the median of 1 measurement per run. Launch overhead is substantial at fixture scale.

On the A100, [native.sh](../../../gpu_emulator/a100/native.sh) executed this command for each runner inside the container.

```bash
benchmarks/.venvs/rapids/bin/python benchmarks/10_cuml_kmeans_assign/native/run.py --gpu 0
```
