# cuML DBSCAN

Status: native and emulator fixture checks PASS. Simulator timing evidence is reported separately in the [device-code calibration](../../docs/readme_calibration.md).

- Upstream source: `../upstream/cuml/` (commit recorded in ../sources.lock.json)
- API: `cuml.cluster.DBSCAN fit_predict`
- Official documentation: https://docs.nvidia.com/cuml/latest/api/generated/cuml.cluster.DBSCAN/
- Input configuration: [config.json](config.json), input: generated from a seed by `native/run.py` (4 blobs in 2-D + uniform noise; no shared fixture)

## Upstream source files

- [python/cuml/cuml/cluster/dbscan.pyx](../upstream/cuml/python/cuml/cuml/cluster/dbscan.pyx)
- [cpp/src/dbscan/vertexdeg/algo.cuh](../upstream/cuml/cpp/src/dbscan/vertexdeg/algo.cuh)
- [cpp/src/dbscan/runner.cuh](../upstream/cuml/cpp/src/dbscan/runner.cuh)
- [python/cuml/tests/test_dbscan.py](../upstream/cuml/python/cuml/tests/test_dbscan.py)

## Stages

1. [Native GPU](native/README.md)
2. [BaM API / ubench](ubench/README.md)
3. [Device-code simulator](../bam/README.md)

## Correctness and measurement

Compare partitions (allowing relabeling), noise, and core sets against scikit-learn DBSCAN (float64, same eps/min_samples). Also verify that no pair lies within eps ±1e-6, that float32/float64 eps decisions agree, and that 0 border points touch cores from two clusters.

Metrics: clusters, noise/core/border point counts, pairwise distance evaluations, latency.

## Porting scope

Determine core points from all-pairs eps-neighbor counts (including self) → connected components of the core graph → border assignment. cuML computes eps neighbors using L2 unexpanded (sum of `(a-b)²` ≤ eps²), then labels via batch adjacency and weak CC, so its operation order may differ from the port. The environment is the rapids profile (`.venvs/rapids`).
