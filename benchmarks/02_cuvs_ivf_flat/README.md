# cuVS IVF-Flat search

Status: native and emulator fixture checks PASS. Simulator timing evidence is reported separately in the [device-code calibration](../../docs/readme_calibration.md).

- Upstream source: `../upstream/cuvs/` (commit recorded in ../sources.lock.json)
- API: `cuvs.neighbors.ivf_flat.build / search`
- Official documentation: https://docs.nvidia.com/cuvs/user-guide/api-guides/indexing-guide/ivf-flat
- Input configuration: [config.json](config.json), shared fixture: `../data/generated/`

## Upstream source files

- [python/cuvs/cuvs/tests/test_ivf_flat.py](../upstream/cuvs/python/cuvs/cuvs/tests/test_ivf_flat.py)
- [examples/cpp/src/ivf_flat_example.cu](../upstream/cuvs/examples/cpp/src/ivf_flat_example.cu)

## Stages

1. [Native GPU](native/README.md)
2. [BaM API / ubench](ubench/README.md)
3. [Device-code simulator](../bam/README.md)

## Correctness and measurement

Compare recall@k against CPU brute-force ground truth; cross-check exhaustive search with n_probes=n_lists.

Metrics: recall@k, n_probes, lists/bytes accessed, build time, search latency.

## Porting scope

Separate the index-build and search ROIs. Preserve inverted-list padding/layout. Count duplicate resident copies of the original vectors and index payload in the memory budget.

