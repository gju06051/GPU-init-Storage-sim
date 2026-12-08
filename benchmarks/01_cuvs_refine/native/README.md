# Native GPU baseline

**2026-10-09, A100 80GB PCIe: all 3 runs PASS** — A100 records [r1](../../../gpu_emulator/docs/data/a100_20261009/native/r1/01_cuvs_refine.json) · [r2](../../../gpu_emulator/docs/data/a100_20261009/native/r2/01_cuvs_refine.json) · [r3](../../../gpu_emulator/docs/data/a100_20261009/native/r3/01_cuvs_refine.json), runner [run.py](run.py)

API: `cuvs.neighbors.refine` (RAPIDS 26.08 wheel, `benchmarks/.venv`).

- Oracle: CPU squared-L2 + top-10 over the same candidates → matching IDs in 32/32 rows, distance error 3.0e-5
- recall@10 = 1.0 against exact ground truth (the candidates include the exact top-64)
- refine 0.64 ms; 2,048 candidate-row reads (1,206 unique rows), 256 B/row
- BaM-stage inputs: `data/derived/01_cuvs_refine/` (native IDs and distances)

Times are medians across 3 A100 runs. Each run reports the median of 20 measurements after 3 warmups (host wall time, including device synchronization). Launch overhead is substantial at fixture scale.

On the A100, [native.sh](../../../gpu_emulator/a100/native.sh) executed this command for each runner inside the container.

```bash
benchmarks/.venv/bin/python benchmarks/01_cuvs_refine/native/run.py --gpu 0
```
