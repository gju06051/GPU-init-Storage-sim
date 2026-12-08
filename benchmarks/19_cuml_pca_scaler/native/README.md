# Native GPU baseline

**2026-10-09, A100 80GB PCIe: all 3 runs PASS** — A100 records [r1](../../../gpu_emulator/docs/data/a100_20261009/native/r1/19_cuml_pca_scaler.json) · [r2](../../../gpu_emulator/docs/data/a100_20261009/native/r2/19_cuml_pca_scaler.json) · [r3](../../../gpu_emulator/docs/data/a100_20261009/native/r3/19_cuml_pca_scaler.json), runner [run.py](run.py)

API: `cuml.preprocessing.StandardScaler fit / transform`, `cuml.decomposition.PCA(n_components=8, svd_solver='full') fit` (RAPIDS 26.08 wheel, `benchmarks/.venvs/rapids`).

- Input: fixed-seed X = (Z·spectrum)·R + offset, 4096×64 float32 (spectrum 10→0.1, orthogonal R, offset ±5)
- Scaler oracle (scikit-learn 1.9.1, float64): mean rel 0 (cuML also accumulates in float64), scale rel 8.9e-08 (ddof 0), output abs 4.7e-07
- PCA oracle: variance rel 3.5e-07, min |cos| = 1 − 2.8e-13, mean abs 4.6e-07; a ddof mismatch would yield variance rel 2.4e-04, exceeding the threshold
- scaler fit 2.2 ms, transform 0.46 ms, PCA fit 1.7 ms
- BaM-stage inputs: X, scaler mean/scale/output, and PCA variance/components/mean (`data/derived/19_cuml_pca_scaler/`); PCA variance/mean are stored by widening cuML float32 values to float64

Times are medians across 3 A100 runs. Each run reports the median of 20 measurements after 3 warmups (host wall time, including device synchronization). Launch overhead is substantial at fixture scale.

On the A100, [native.sh](../../../gpu_emulator/a100/native.sh) executed this command for each runner inside the container.

```bash
benchmarks/.venvs/rapids/bin/python benchmarks/19_cuml_pca_scaler/native/run.py --gpu 0
```
