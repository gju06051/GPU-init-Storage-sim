# Native GPU baseline

**2026-10-09, A100 80GB PCIe: all 3 runs PASS** — A100 records [r1](../../../gpu_emulator/docs/data/a100_20261009/native/r1/04_cudf_filter_gather.json) · [r2](../../../gpu_emulator/docs/data/a100_20261009/native/r2/04_cudf_filter_gather.json) · [r3](../../../gpu_emulator/docs/data/a100_20261009/native/r3/04_cudf_filter_gather.json), runner [run.py](run.py)

API: `pylibcudf apply_boolean_mask + gather; cudf.DataFrame mask` (RAPIDS 26.08 wheel, `benchmarks/.venv`).

- Oracle: selected IDs and full output match NumPy masking and row gathering (including row order)
- Selectivity 9.9% (6,514 / 65,536 rows), useful payload 208 KB / total 2 MB
- predicate+filter 0.24 ms, gather 0.10 ms, DataFrame path 1.5 ms

Times are medians across 3 A100 runs. Each run reports the median of 20 measurements after 3 warmups (host wall time, including device synchronization). Launch overhead is substantial at fixture scale.

On the A100, [native.sh](../../../gpu_emulator/a100/native.sh) executed this command for each runner inside the container.

```bash
benchmarks/.venv/bin/python benchmarks/04_cudf_filter_gather/native/run.py --gpu 0
```
