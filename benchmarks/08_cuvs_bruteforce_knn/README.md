# cuVS brute-force kNN

Status: native and emulator fixture checks PASS. Simulator timing evidence is reported separately in the [device-code calibration](../../docs/readme_calibration.md).

- Upstream source: `../upstream/cuvs/` (commit recorded in ../sources.lock.json)
- API: `cuvs.neighbors.brute_force.build / search`
- Official documentation: https://docs.nvidia.com/cuvs/api-reference/python-api-neighbors-brute-force
- Input configuration: [config.json](config.json), shared fixture: `../data/generated/`

## Upstream source files

- [python/cuvs/cuvs/tests/test_brute_force.py](../upstream/cuvs/python/cuvs/cuvs/tests/test_brute_force.py)
- [cpp/include/cuvs/neighbors/brute_force.hpp](../upstream/cuvs/cpp/include/cuvs/neighbors/brute_force.hpp)

## Stages

1. [Native GPU](native/README.md)
2. [BaM API / ubench](ubench/README.md)
3. [Device-code simulator](../bam/README.md)

## Correctness and measurement

Compare IDs and distances against CPU exact squared-L2 top-10 (fixture ground truth).

Metrics: recall@k, scanned rows, table bytes, latency.

## Porting scope

The port scans the entire vector table sequentially once and evaluates every query for each row. Its computation differs from cuVS's GEMM-based tiled kernel.
