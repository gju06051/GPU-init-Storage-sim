# Native GPU baseline

**2026-10-09, A100 80GB PCIe: all 3 runs PASS** — A100 records [r1](../../../gpu_emulator/docs/data/a100_20261009/native/r1/03_cuvs_cagra.json) · [r2](../../../gpu_emulator/docs/data/a100_20261009/native/r2/03_cuvs_cagra.json) · [r3](../../../gpu_emulator/docs/data/a100_20261009/native/r3/03_cuvs_cagra.json), runner [run.py](run.py)

API: `cuvs.neighbors.cagra.build / search` (RAPIDS 26.08 wheel, `benchmarks/.venv`).

- graph degree 32, itopk 64 → recall@10 = 0.947 (0.938–0.947 across 3 runs; the graph differs between runs); passed ID-range, duplicate, and recomputed-distance checks
- search 1.93 ms, build 1.31 s
- CPU result of the BaM proxy (best-first search on the same graph): recall 0.941, 1,497 distance evaluations per query
- BaM-stage inputs: CAGRA graph and proxy reference outputs (`data/derived/03_cuvs_cagra/`)

Times are medians across 3 A100 runs. Each run reports the median of 20 measurements after 3 warmups (host wall time, including device synchronization). Build time is the median of 1 measurement per run. Launch overhead is substantial at fixture scale.

On the A100, [native.sh](../../../gpu_emulator/a100/native.sh) executed this command for each runner inside the container.

```bash
benchmarks/.venv/bin/python benchmarks/03_cuvs_cagra/native/run.py --gpu 0
```
