# cuDF groupby aggregation

Status: native and emulator fixture checks PASS. Simulator timing evidence is reported separately in the [device-code calibration](../../docs/readme_calibration.md).

- Upstream source: `../upstream/cudf/` (commit recorded in ../sources.lock.json)
- API: `cudf.DataFrame.groupby(sort=True).agg(sum, count, min, max)`
- Official documentation: https://docs.nvidia.com/cudf/latest/cudf/api_docs/groupby/
- Input configuration: [config.json](config.json), shared fixture: `../data/generated/`

## Upstream source files

- [cpp/include/cudf/groupby.hpp](../upstream/cudf/cpp/include/cudf/groupby.hpp)
- [cpp/benchmarks/groupby/group_sum.cpp](../upstream/cudf/cpp/benchmarks/groupby/group_sum.cpp)

## Stages

1. [Native GPU](native/README.md)
2. [BaM API / ubench](ubench/README.md)
3. [Device-code simulator](../bam/README.md)

## Correctness and measurement

Require an exact match with pandas groupby output (ascending key order).

Metrics: groups, scanned bytes, aggregation latency.

## Porting scope

The port scans key/value columns from storage and aggregates into a GPU hash table using integer atomics. It does not transplant libcudf's hash/sort groupby implementation.
