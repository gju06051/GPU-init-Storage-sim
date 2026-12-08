# cuVS IVF-Flat index build

Status: native and emulator fixture checks PASS. Simulator timing evidence is reported separately in the [device-code calibration](../../docs/readme_calibration.md).

- Upstream source: `../upstream/cuvs/` (v26.08.01, commit recorded in ../sources.lock.json)
- API: `cuvs.neighbors.ivf_flat.build` (balanced k-means training + list population). Separately timed path: `build(add_data_on_build=False)` + `extend`
- Official documentation: https://docs.nvidia.com/cuvs/user-guide/api-guides/indexing-guide/ivf-flat, https://docs.nvidia.com/cuvs/api-reference/python-api-neighbors-ivf-flat
- Input configuration: [config.json](config.json), shared fixture: `../data/generated/vectors.npy` (4096 × 64 float32)

## Upstream source files

- [cpp/src/neighbors/ivf_flat/ivf_flat_build.cuh](../upstream/cuvs/cpp/src/neighbors/ivf_flat/ivf_flat_build.cuh) (`build`, `extend`, `build_index_kernel`)
- [cpp/src/cluster/detail/kmeans_balanced.cuh](../upstream/cuvs/cpp/src/cluster/detail/kmeans_balanced.cuh) (balanced k-means `fit`, `predict_core`)
- [cpp/include/cuvs/neighbors/ivf_flat.hpp](../upstream/cuvs/cpp/include/cuvs/neighbors/ivf_flat.hpp) (interleaved list layout)
- [cpp/src/neighbors/ivf_flat/ivf_flat_serialize.cuh](../upstream/cuvs/cpp/src/neighbors/ivf_flat/ivf_flat_serialize.cuh) (format read by the 02 parser)
- [python/cuvs/cuvs/neighbors/ivf_flat/ivf_flat.pyx](../upstream/cuvs/python/cuvs/cuvs/neighbors/ivf_flat/ivf_flat.pyx)
- [python/cuvs/cuvs/tests/test_ivf_flat.py](../upstream/cuvs/python/cuvs/cuvs/tests/test_ivf_flat.py)

## Stages

1. [Native GPU](native/README.md)
2. [BaM API / ubench](ubench/README.md)
3. [Device-code simulator](../bam/README.md)

## Correctness and measurement

Read and verify the serialized index using the parser from 02 ([../02_cuvs_ivf_flat/native/run.py](../02_cuvs_ivf_flat/native/run.py)). Lists must partition the dataset, and deinterleaved rows must match dataset rows. Each vector's list must correspond to its nearest center under float64 squared L2. Count and exclude rows with a rank-1/rank-2 distance gap ≤ 1e-4 as ties; PASS requires 0 mismatches outside ties. Comparisons against the split train + extend index and a rebuilt index are recorded only.

Metrics: list sizes, tied-row count, build / train / extend times.

## Porting scope

Using trained centers (`ivf_centers`), assign each storage-backed vector to its nearest center (`kmeans_assign` from case 10), group labels with stable radix sort, pad lists into groups of 32 rows, and write IDs and vectors in cuVS interleaved layout (veclen 4). Balanced k-means training is excluded. cuVS uses `atomicAdd` to determine within-list order, which varies between runs, so compare per-list ID sets.
