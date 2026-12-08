# Native GPU baseline

**2026-10-09, A100 80GB PCIe: all 3 runs PASS** — A100 records [r1](../../../gpu_emulator/docs/data/a100_20261009/native/r1/13_cudf_strings.json) · [r2](../../../gpu_emulator/docs/data/a100_20261009/native/r2/13_cudf_strings.json) · [r3](../../../gpu_emulator/docs/data/a100_20261009/native/r3/13_cudf_strings.json), runner [run.py](run.py)

API: `cudf.Series.str.contains(regex=False) / str.find / str.len` (RAPIDS 26.08 wheel, `benchmarks/.venv`).

- Input: the first 4,096 nonempty lines of `compression_text.bin` (ASCII, 163,307 B, mean 39.9 B, maximum 105 B)
- Oracle: full output matches Python `"cudf" in s` / `s.find("::")` / `len(s)`; exported chars/offsets match the cuDF column's chars/offsets (int32)
- 311 lines contain `cudf`; 535 lines contain `::`
- contains 0.20 ms, find 0.21 ms, len 0.13 ms
- BaM-stage inputs: chars uint8, offsets int64, and 3 expected outputs (`data/derived/13_cudf_strings/`). cuDF Python converts find results to int64, but the export retains libcudf's original int32 format.

Times are medians across 3 A100 runs. Each run reports the median of 20 measurements after 3 warmups (host wall time, including device synchronization). Launch overhead is substantial at fixture scale.

On the A100, [native.sh](../../../gpu_emulator/a100/native.sh) executed this command for each runner inside the container.

```bash
benchmarks/.venv/bin/python benchmarks/13_cudf_strings/native/run.py --gpu 0
```
