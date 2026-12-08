# Native GPU baseline

**2026-10-09, A100 80GB PCIe: all 3 runs PASS** — A100 records [r1](../../../gpu_emulator/docs/data/a100_20261009/native/r1/05_cudf_join_gather.json) · [r2](../../../gpu_emulator/docs/data/a100_20261009/native/r2/05_cudf_join_gather.json) · [r3](../../../gpu_emulator/docs/data/a100_20261009/native/r3/05_cudf_join_gather.json), runner [run.py](run.py)

API: `pylibcudf inner_join + gather; cudf.DataFrame.merge` (RAPIDS 26.08 wheel, `benchmarks/.venv`).

- Oracle: full output matches pandas merge (sorted by row_id); verified many-to-one semantics
- match rate 50.1% (32,842 rows), gather payload 1.05 MB
- join index map 0.25 ms, gather 0.45 ms, merge 2.52 ms

Times are medians across 3 A100 runs. Each run reports the median of 20 measurements after 3 warmups (host wall time, including device synchronization). Launch overhead is substantial at fixture scale.

On the A100, [native.sh](../../../gpu_emulator/a100/native.sh) executed this command for each runner inside the container.

```bash
benchmarks/.venv/bin/python benchmarks/05_cudf_join_gather/native/run.py --gpu 0
```
