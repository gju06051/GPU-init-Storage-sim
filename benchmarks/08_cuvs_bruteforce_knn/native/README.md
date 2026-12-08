# Native GPU baseline

**2026-10-09, A100 80GB PCIe: all 3 runs PASS** — A100 records [r1](../../../gpu_emulator/docs/data/a100_20261009/native/r1/08_cuvs_bruteforce_knn.json) · [r2](../../../gpu_emulator/docs/data/a100_20261009/native/r2/08_cuvs_bruteforce_knn.json) · [r3](../../../gpu_emulator/docs/data/a100_20261009/native/r3/08_cuvs_bruteforce_knn.json), runner [run.py](run.py)

API: `cuvs.neighbors.brute_force.build / search` (RAPIDS 26.08 wheel, `benchmarks/.venv`).

- Oracle: IDs match CPU exact top-10 in 32/32 rows, distance error 3.1e-05, recall@10 = 1.0
- search 0.25 ms; scans all 4,096 rows (1 MiB) per query

Times are medians across 3 A100 runs. Each run reports the median of 20 measurements after 3 warmups (host wall time, including device synchronization). Launch overhead is substantial at fixture scale.

On the A100, [native.sh](../../../gpu_emulator/a100/native.sh) executed this command for each runner inside the container.

```bash
benchmarks/.venv/bin/python benchmarks/08_cuvs_bruteforce_knn/native/run.py --gpu 0
```
