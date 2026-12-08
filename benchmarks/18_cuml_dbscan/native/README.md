# Native GPU baseline

**2026-10-09, A100 80GB PCIe: all 3 runs PASS** — A100 records [r1](../../../gpu_emulator/docs/data/a100_20261009/native/r1/18_cuml_dbscan.json) · [r2](../../../gpu_emulator/docs/data/a100_20261009/native/r2/18_cuml_dbscan.json) · [r3](../../../gpu_emulator/docs/data/a100_20261009/native/r3/18_cuml_dbscan.json), runner [run.py](run.py)

API: `cuml.cluster.DBSCAN(eps=0.5, min_samples=5).fit_predict` (RAPIDS 26.08 wheel, `benchmarks/.venvs/rapids`).

- Input: fixed-seed 4 blobs in 2-D (256 points each, std 0.4, center separation > 6) + 32 uniform-noise points, float32 (N = 1,056)
- Oracle: partition, noise, and core sets match scikit-learn 1.9.1 DBSCAN (float64); 4 clusters, 30 noise, 1,015 core, 11 border points
- eps boundary: minimum |d − eps| 2.5e-06 (> 1e-6), float32 decisions = float64 decisions (557,040 pairs), 0 ambiguous border points
- fit_predict 0.92 ms
- BaM-stage inputs: points, cuML/sklearn labels, and core mask (`data/derived/18_cuml_dbscan/`)

Times are medians across 3 A100 runs. Each run reports the median of 20 measurements after 3 warmups (host wall time, including device synchronization). Launch overhead is substantial at fixture scale.

On the A100, [native.sh](../../../gpu_emulator/a100/native.sh) executed this command for each runner inside the container.

```bash
benchmarks/.venvs/rapids/bin/python benchmarks/18_cuml_dbscan/native/run.py --gpu 0
```
