# cuML PCA + StandardScaler

Status: native and emulator fixture checks PASS. Simulator timing evidence is reported separately in the [device-code calibration](../../docs/readme_calibration.md).

- Upstream source: `../upstream/cuml/` (commit recorded in ../sources.lock.json)
- API: `cuml.preprocessing.StandardScaler fit / transform`, `cuml.decomposition.PCA(svd_solver='full') fit`
- Official documentation: https://docs.nvidia.com/cuml/latest/api/generated/cuml.decomposition.PCA/, https://docs.nvidia.com/cuml/latest/api/generated/cuml.preprocessing.StandardScaler/
- Input configuration: [config.json](config.json), input: generated from a seed by `native/run.py` (low-rank Gaussian 4096×64; no shared fixture)

## Upstream source files

- [python/cuml/cuml/_thirdparty/sklearn/preprocessing/_data.py](../upstream/cuml/python/cuml/cuml/_thirdparty/sklearn/preprocessing/_data.py)
- [python/cuml/cuml/_thirdparty/sklearn/utils/extmath.py](../upstream/cuml/python/cuml/cuml/_thirdparty/sklearn/utils/extmath.py)
- [python/cuml/cuml/decomposition/pca.pyx](../upstream/cuml/python/cuml/cuml/decomposition/pca.pyx)
- [cpp/src/pca/pca.cu](../upstream/cuml/cpp/src/pca/pca.cu)

## Stages

1. [Native GPU](native/README.md)
2. [BaM API / ubench](ubench/README.md)
3. [Device-code simulator](../bam/README.md)

## Correctness and measurement

Compare against scikit-learn StandardScaler/PCA (float64): scaler mean/scale rel ≤ 1e-5, transformed output abs ≤ 1e-4, PCA variance rel ≤ 1e-4, |cos(component)| ≥ 1 − 1e-4, mean abs ≤ 1e-4.

Metrics: errors, rows/bytes scanned, fit/transform latency.

## Porting scope

The port covers scans of X: column mean/variance (cuML accumulates in float64), `(X − mean) / scale` transformation, and PCA covariance accumulation. PCA's 64×64 eigendecomposition (`COV_EIG_DQ`) is a dense operation without storage access. The environment is the rapids profile (`.venvs/rapids`).
