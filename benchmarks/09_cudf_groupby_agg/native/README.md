# Native GPU baseline

**2026-10-09, A100 80GB PCIe: all 3 runs PASS** — A100 records [r1](../../../gpu_emulator/docs/data/a100_20261009/native/r1/09_cudf_groupby_agg.json) · [r2](../../../gpu_emulator/docs/data/a100_20261009/native/r2/09_cudf_groupby_agg.json) · [r3](../../../gpu_emulator/docs/data/a100_20261009/native/r3/09_cudf_groupby_agg.json), runner [run.py](run.py)

API: `cudf.DataFrame.groupby(sort=True).agg(sum, count, min, max)` (RAPIDS 26.08 wheel, `benchmarks/.venv`).

- Oracle: full output matches pandas groupby (8,191 groups, ascending key order)
- groupby 2.58 ms; scans 65,536 rows of key/value columns (1 MiB)
- BaM-stage inputs: expected outputs (`data/derived/09_cudf_groupby_agg/`)

Times are medians across 3 A100 runs. Each run reports the median of 20 measurements after 3 warmups (host wall time, including device synchronization). Launch overhead is substantial at fixture scale.

On the A100, [native.sh](../../../gpu_emulator/a100/native.sh) executed this command for each runner inside the container.

```bash
benchmarks/.venv/bin/python benchmarks/09_cudf_groupby_agg/native/run.py --gpu 0
```
