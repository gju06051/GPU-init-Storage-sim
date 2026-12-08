# Native GPU baseline

**2026-10-09, A100 80GB PCIe: all 3 runs PASS** — A100 records [r1](../../../gpu_emulator/docs/data/a100_20261009/native/r1/14_cudf_csv_decode.json) · [r2](../../../gpu_emulator/docs/data/a100_20261009/native/r2/14_cudf_csv_decode.json) · [r3](../../../gpu_emulator/docs/data/a100_20261009/native/r3/14_cudf_csv_decode.json), runner [run.py](run.py)

API: `cudf.read_csv(path | io.BytesIO, dtype=int64)` (RAPIDS 26.08 wheel, `benchmarks/.venv`).

- Input: header `id,key,c0,c1` + 4,096 rows, 89,213 B (c1 = payload − 50,000; 2,062 negative values)
- Oracle: column names, int64 dtypes, and all values match the integers used to generate the CSV (both file and buffer); NumPy `loadtxt` also matches
- read_csv: file 1.24 ms (including page-cache reads), host buffer 0.85 ms
- BaM-stage inputs: original `table.csv` bytes, expected int64 output [4096, 4], 13 B header (`data/derived/14_cudf_csv_decode/`)

Times are medians across 3 A100 runs. Each run reports the median of 20 measurements after 3 warmups (host wall time, including device synchronization). Launch overhead is substantial at fixture scale.

On the A100, [native.sh](../../../gpu_emulator/a100/native.sh) executed this command for each runner inside the container.

```bash
benchmarks/.venv/bin/python benchmarks/14_cudf_csv_decode/native/run.py --gpu 0
```
