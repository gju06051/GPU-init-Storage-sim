# cuDF filter → gather

Status: native and emulator fixture checks PASS. Simulator timing evidence is reported separately in the [device-code calibration](../../docs/readme_calibration.md).

- Upstream source: `../upstream/cudf/` (commit recorded in ../sources.lock.json)
- API: `cudf boolean mask / take; libcudf apply_boolean_mask / gather`
- Official documentation: https://docs.nvidia.com/cudf/latest/libcudf/api_docs/copy_gather/
- Input configuration: [config.json](config.json), shared fixture: `../data/generated/`

## Upstream source files

- [python/pylibcudf/tests/test_stream_compaction.py](../upstream/cudf/python/pylibcudf/tests/test_stream_compaction.py)
- [python/pylibcudf/tests/test_copying.py](../upstream/cudf/python/pylibcudf/tests/test_copying.py)
- [cpp/benchmarks/copying/gather.cpp](../upstream/cudf/cpp/benchmarks/copying/gather.cpp)

## Stages

1. [Native GPU](native/README.md)
2. [BaM API / ubench](ubench/README.md)
3. [Device-code simulator](../bam/README.md)

## Correctness and measurement

Compare the full output, row order, and null semantics against pandas/NumPy boolean masking and row gathering.

Metrics: selectivity, selected rows, useful bytes / fetched bytes, latency.

## Porting scope

The first fixture is a numeric, non-null slice. Strings, Parquet decoding, and null masks are separate extensions. Distinguish the filter and materialization ROIs.

