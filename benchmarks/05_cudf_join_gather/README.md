# cuDF join → gather

Status: native and emulator fixture checks PASS. Simulator timing evidence is reported separately in the [device-code calibration](../../docs/readme_calibration.md).

- Upstream source: `../upstream/cudf/` (commit recorded in ../sources.lock.json)
- API: `cudf.DataFrame.merge / take; libcudf join index maps / gather`
- Official documentation: https://docs.nvidia.com/cudf/latest/cudf/api_docs/api/cudf.DataFrame.merge/
- Input configuration: [config.json](config.json), shared fixture: `../data/generated/`

## Upstream source files

- [python/pylibcudf/tests/test_join.py](../upstream/cudf/python/pylibcudf/tests/test_join.py)
- [cpp/benchmarks/join/join_on_int32.cu](../upstream/cudf/cpp/benchmarks/join/join_on_int32.cu)
- [cpp/benchmarks/copying/gather.cpp](../upstream/cudf/cpp/benchmarks/copying/gather.cpp)

## Stages

1. [Native GPU](native/README.md)
2. [BaM API / ubench](ubench/README.md)
3. [Device-code simulator](../bam/README.md)

## Correctness and measurement

Compare the full output with a pandas many-to-one inner join after canonical sorting by row IDs.

Metrics: match rate, key skew, output rows, gather bytes, join/gather latency.

## Porting scope

Separate the hash join itself from gathering the joined payload. If only the join index map is replayed, label it as a trace-driven gather.

