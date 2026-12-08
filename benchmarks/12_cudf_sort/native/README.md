# Native GPU baseline

**2026-10-09, A100 80GB PCIe: all 3 runs PASS** — A100 records [r1](../../../gpu_emulator/docs/data/a100_20261009/native/r1/12_cudf_sort.json) · [r2](../../../gpu_emulator/docs/data/a100_20261009/native/r2/12_cudf_sort.json) · [r3](../../../gpu_emulator/docs/data/a100_20261009/native/r3/12_cudf_sort.json), runner [run.py](run.py)

API: `pylibcudf stable_sorted_order + gather; cudf.DataFrame.sort_values` (RAPIDS 26.08 wheel, `benchmarks/.venv`).

- Oracle: permutation, all 6 output columns, and `sort_values` output match NumPy `lexsort((row_id, key))` exactly (including row order)
- 8,191 distinct keys; 65,510 rows have duplicate keys (up to 21 rows/key) → stable order determines the result
- stable_sorted_order 0.33 ms, gather(6 column, 3 MiB) 0.44 ms, `sort_values` 2.07 ms
- BaM-stage inputs: expected int64 output [65536, 6] (`data/derived/12_cudf_sort/`)

Times are medians across 3 A100 runs. Each run reports the median of 20 measurements after 3 warmups (host wall time, including device synchronization). Launch overhead is substantial at fixture scale.

On the A100, [native.sh](../../../gpu_emulator/a100/native.sh) executed this command for each runner inside the container.

```bash
benchmarks/.venv/bin/python benchmarks/12_cudf_sort/native/run.py --gpu 0
```
