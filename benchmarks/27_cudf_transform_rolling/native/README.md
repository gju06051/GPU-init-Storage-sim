# Native GPU baseline

**2026-10-09, A100 80GB PCIe: all 3 runs PASS** — A100 records [r1](../../../gpu_emulator/docs/data/a100_20261009/native/r1/27_cudf_transform_rolling.json) · [r2](../../../gpu_emulator/docs/data/a100_20261009/native/r2/27_cudf_transform_rolling.json) · [r3](../../../gpu_emulator/docs/data/a100_20261009/native/r3/27_cudf_transform_rolling.json), runner [run.py](run.py)

API: `cudf.Series` arithmetic, `fillna`, `astype`, `.dt`, and `Series.rolling(window=16, min_periods=1, center=False)` (RAPIDS 26.08 wheel, `benchmarks/.venv`).

- Input: 65,536 rows generated with seed 20261001, in this order: price → discount → quantity → quantity null (uniform < 0.05) → ship_ts (epoch seconds from 2020-01-01 – 2025-12-31) → amount. Generator expressions are in export.lock.json `generator`. 3,399 quantity rows are null
- transform output dtypes: revenue float64, qty_filled int64, price_f32 float32, year/month/day int32 (libcudf uses int16; cuDF widens to int32 for pandas compatibility → exported as int16)
- rolling output dtypes: the Series API returns float64 for sum/min/max/mean (pandas-compatible cast). libcudf `rolling_window` returns INT64 for sum/min/max and FLOAT64 for mean → sum/min/max exported as int64 (verified lossless: all integers are below 2^53)
- Oracle: revenue, price_f32, and rolling mean match NumPy bitwise; all other values match exactly. Also matches libcudf outputs. Null quantity positions retain discarded draws (1–50), so fillna must actually replace them to pass
- Times: transform 1.74 ms (all 6 outputs together), rolling sum 0.60 ms, min 1.41 ms, max 1.40 ms, mean 1.32 ms. For min/max/mean, cuDF additionally runs a count rolling operation and mask to handle empty windows
- BaM-stage inputs (`data/derived/27_cudf_transform_rolling/`, all [65536]): price/discount float64, quantity int64 (null rows are 0), quantity_valid uint8, ship_ts int64, revenue float64, qty_filled int64, price_f32 float32, year/month/day int16, amount int64, rolling_sum/rolling_min/rolling_max int64, rolling_mean float64

Times are medians across 3 A100 runs. Each run reports the median of 20 measurements after 3 warmups (host wall time, including device synchronization). Launch overhead is substantial at fixture scale.

On the A100, [native.sh](../../../gpu_emulator/a100/native.sh) executed this command for each runner inside the container.

```bash
benchmarks/.venv/bin/python benchmarks/27_cudf_transform_rolling/native/run.py --gpu 0
```
