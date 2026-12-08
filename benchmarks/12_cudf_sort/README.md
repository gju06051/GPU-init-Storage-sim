# cuDF sort → gather

Status: native and emulator fixture checks PASS. Simulator timing evidence is reported separately in the [device-code calibration](../../docs/readme_calibration.md).

- Upstream source: `../upstream/cudf/` (commit recorded in ../sources.lock.json)
- API: `pylibcudf.sorting.stable_sorted_order → copying.gather; cudf.DataFrame.sort_values`
- Official documentation: https://docs.nvidia.com/cudf/latest/libcudf/api_docs/column_sort/
- Input configuration: [config.json](config.json), shared fixture: `../data/generated/`

## Upstream source files

- [cpp/include/cudf/sorting.hpp](../upstream/cudf/cpp/include/cudf/sorting.hpp)
- [cpp/src/sort/stable_sort_column.cu](../upstream/cudf/cpp/src/sort/stable_sort_column.cu) (single-column → radix path)
- [cpp/src/sort/sorted_order_radix.cu](../upstream/cudf/cpp/src/sort/sorted_order_radix.cu)
- [cpp/benchmarks/sort/sort.cpp](../upstream/cudf/cpp/benchmarks/sort/sort.cpp)
- [python/cudf/cudf/tests/dataframe/methods/test_sort_values.py](../upstream/cudf/python/cudf/cudf/tests/dataframe/methods/test_sort_values.py)

## Stages

1. [Native GPU](native/README.md)
2. [BaM API / ubench](ubench/README.md)
3. [Device-code simulator](../bam/README.md)

## Correctness and measurement

Require all 6 columns to match NumPy `lexsort((row_id, key))` order, including row order. Since row_id represents the original order, stable sorting by key alone must produce the same permutation as sorting by (key, row_id).

Metrics: rows, rows with duplicate keys, key scan bytes, permutation gather bytes, sort/gather latency.

## Porting scope

The port covers key-column scan → sort permutation → gathering 6 columns. It does not transplant libcudf's radix sort implementation. Nulls, string keys, and descending order are excluded.
