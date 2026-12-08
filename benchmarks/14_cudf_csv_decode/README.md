# cuDF CSV decode

Status: native and emulator fixture checks PASS. Simulator timing evidence is reported separately in the [device-code calibration](../../docs/readme_calibration.md).

- Upstream source: `../upstream/cudf/` (commit recorded in ../sources.lock.json)
- API: `cudf.read_csv(dtype=int64); libcudf io::read_csv`
- Official documentation: https://docs.nvidia.com/cudf/latest/cudf/api_docs/api/cudf.read_csv/
- Input configuration: [config.json](config.json), shared fixture: `../data/generated/` (CSV generated from the first 4,096 fact-table rows)

## Upstream source files

- [cpp/include/cudf/io/csv.hpp](../upstream/cudf/cpp/include/cudf/io/csv.hpp)
- [cpp/src/io/csv/reader_impl.cu](../upstream/cudf/cpp/src/io/csv/reader_impl.cu)
- [cpp/src/io/csv/csv_gpu.cu](../upstream/cudf/cpp/src/io/csv/csv_gpu.cu) (row-boundary detection and field-conversion kernels)
- [cpp/benchmarks/io/csv/csv_reader_input.cpp](../upstream/cudf/cpp/benchmarks/io/csv/csv_reader_input.cpp)
- [python/pylibcudf/tests/io/test_csv.py](../upstream/cudf/python/pylibcudf/tests/io/test_csv.py)

## Stages

1. [Native GPU](native/README.md)
2. [BaM API / ubench](ubench/README.md)
3. [Device-code simulator](../bam/README.md)

## Correctness and measurement

Require all 4 int64 columns to match the integers (NumPy) used to generate the CSV. Check both file-path and host-buffer inputs.

Metrics: CSV bytes, row/column counts, negative-value count, decoded output bytes, read_csv latency.

## Porting scope

The port reads CSV bytes from storage, finds row boundaries, and decodes integer fields. It does not transplant the complete libcudf CSV reader (type inference, quoting, nulls, dates). File reads are served from the page cache.
