# cuDF strings contains / find / len

Status: native and emulator fixture checks PASS. Simulator timing evidence is reported separately in the [device-code calibration](../../docs/readme_calibration.md).

- Upstream source: `../upstream/cudf/` (commit recorded in ../sources.lock.json)
- API: `cudf.Series.str.contains(regex=False) / str.find / str.len; libcudf strings::contains / find / count_characters`
- Official documentation: https://docs.nvidia.com/cudf/latest/libcudf/api_docs/strings_find/
- Input configuration: [config.json](config.json), shared fixture: `../data/generated/compression_text.bin` (cuDF header text)

## Upstream source files

- [cpp/include/cudf/strings/find.hpp](../upstream/cudf/cpp/include/cudf/strings/find.hpp) (`find`, non-regex `contains`)
- [cpp/src/strings/search/find.cu](../upstream/cudf/cpp/src/strings/search/find.cu)
- [cpp/include/cudf/strings/attributes.hpp](../upstream/cudf/cpp/include/cudf/strings/attributes.hpp) (`count_characters`)
- [cpp/benchmarks/string/find.cpp](../upstream/cudf/cpp/benchmarks/string/find.cpp)
- [python/pylibcudf/tests/test_string_find.py](../upstream/cudf/python/pylibcudf/tests/test_string_find.py)

## Stages

1. [Native GPU](native/README.md)
2. [BaM API / ubench](ubench/README.md)
3. [Device-code simulator](../bam/README.md)

## Correctness and measurement

Require all 4,096 rows to match Python `in` / `str.find` / `len`. ASCII-only input makes byte indices equal to character indices.

Metrics: rows, chars bytes, offsets bytes, matching rows, contains/find/len latency.

## Porting scope

The port reads chars and offsets (the libcudf strings-column layout) from storage and computes searches and lengths per row. Regular expressions, multibyte UTF-8 characters, and nulls are excluded.
