# cuDF column transform · rolling window

Status: native and emulator fixture checks PASS. Simulator timing evidence is reported separately in the [device-code calibration](../../docs/readme_calibration.md).

- Upstream source: `../upstream/cudf/` (commit recorded in ../sources.lock.json)
- API: `cudf.Series` operations `price * (1 - discount)`, `fillna(0)`, `astype("float32")`, `astype("datetime64[s]")` + `.dt.year/.month/.day`; `Series.rolling(window=16, min_periods=1).sum/min/max/mean`
- Official documentation: https://docs.nvidia.com/cudf/latest/cudf/api_docs/window/, https://docs.nvidia.com/cudf/latest/libcudf/api_docs/aggregation_rolling/, https://docs.nvidia.com/cudf/latest/libcudf/api_docs/datetime_extract/
- Input configuration: [config.json](config.json). The runner generates 5 seeded columns (+ quantity null mask) and exports them to `../data/derived/27_cudf_transform_rolling/` (no shared fixture)

## Upstream source files

- [python/cudf/cudf/core/window/rolling.py](../upstream/cudf/python/cudf/cudf/core/window/rolling.py): `_apply_agg_column` (casts named aggregations to float64), `_nan_on_empty` (adds count rolling + mask for min/max/mean)
- [cpp/include/cudf/rolling.hpp](../upstream/cudf/cpp/include/cudf/rolling.hpp), [cpp/src/rolling/detail/rolling_fixed_window.cu](../upstream/cudf/cpp/src/rolling/detail/rolling_fixed_window.cu): clamp fixed windows at column boundaries
- [cpp/src/rolling/detail/rolling_operators.cuh](../upstream/cudf/cpp/src/rolling/detail/rolling_operators.cuh) (`DeviceRolling`: per-row window loop, count ≥ min_periods), [cpp/src/rolling/detail/rolling.hpp](../upstream/cudf/cpp/src/rolling/detail/rolling.hpp) (MEAN = double sum / count)
- [cpp/src/datetime/datetime_ops.cu](../upstream/cudf/cpp/src/datetime/datetime_ops.cu) (`year_month_day`, int16 output), [python/cudf/cudf/core/column/datetime.py](../upstream/cudf/python/cudf/cudf/core/column/datetime.py) (`_get_dt_field`: int16 → int32)
- [python/cudf/cudf/core/column/numerical.py](../upstream/cudf/python/cudf/cudf/core/column/numerical.py) (`_as_temporal_column`: int64 → datetime64[s] reinterprets the buffer), [cpp/src/replace/nulls.cu](../upstream/cudf/cpp/src/replace/nulls.cu) (fillna), [cpp/src/unary/cast_ops.cu](../upstream/cudf/cpp/src/unary/cast_ops.cu) (float32 cast), [cpp/src/binaryop/compiled/Sub.cu](../upstream/cudf/cpp/src/binaryop/compiled/Sub.cu) · [Mul.cu](../upstream/cudf/cpp/src/binaryop/compiled/Mul.cu)
- [cpp/benchmarks/rolling/rolling_sum.cpp](../upstream/cudf/cpp/benchmarks/rolling/rolling_sum.cpp), [python/cudf/cudf/tests/window/test_rolling.py](../upstream/cudf/python/cudf/cudf/tests/window/test_rolling.py)

## Stages

1. [Native GPU](native/README.md)
2. [BaM API / ubench](ubench/README.md)
3. [Device-code simulator](../bam/README.md)

## Correctness and measurement

PASS requires NumPy to reproduce every output exactly. revenue (`price * (1.0 - discount)`), price_f32, and rolling mean (float64(sum) / count) must match bitwise; all qty_filled, year, month, day, rolling sum, min, and max values must match. Compute rolling results with NumPy sliding windows (partial windows for the first 15 rows) and cross-check libcudf outputs (rolling INT64, dates INT16).

Metrics: rows, null count, output dtypes, transform/rolling latency.

## Porting scope

The port covers column scans → per-row arithmetic, null replacement, casts, and date decomposition, plus trailing-window sum/min/max/mean over amount with window length 16. Export int64/int16 without cuDF Python's pandas-compatible casts (rolling → float64, `.dt` → int32), after verifying no loss. Export null masks as a `quantity_valid` byte array rather than a libcudf bitmask.
