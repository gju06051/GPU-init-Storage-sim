# Native GPU baseline

**2026-10-09, A100 80GB PCIe: all 3 runs PASS** — A100 records [r1](../../../gpu_emulator/docs/data/a100_20261009/native/r1/25_cuvs_ivf_build.json) · [r2](../../../gpu_emulator/docs/data/a100_20261009/native/r2/25_cuvs_ivf_build.json) · [r3](../../../gpu_emulator/docs/data/a100_20261009/native/r3/25_cuvs_ivf_build.json), runner [run.py](run.py)

API: `cuvs.neighbors.ivf_flat.build / extend` (RAPIDS 26.08 wheel, `benchmarks/.venv`).

- Index: n_lists 64, 20 k-means iterations, full training set (4096 rows). List sizes 43–76; interleaved layout (32-row groups, veclen 4) verified with the 02 parser
- Oracle: lists partition the dataset and deinterleaved rows match dataset rows. All 4096 vectors belong to their float64 nearest-center list (0 tied rows, minimum rank-1/rank-2 gap 0.0027)
- train + extend: list sizes and membership match the index built in one call. Maximum center difference 3.0e-07; rebuilding also produces 3.6e-07 (medians across 3 runs; k-means nondeterminism). Within-list order differs (`atomicAdd`)
- build 25.9 ms, train 24.5 ms + extend 2.5 ms
- BaM-stage inputs: centers, labels, and list sizes/offsets/indices (`data/derived/25_cuvs_ivf_build/`)

Times are medians across 3 A100 runs. Each run reports the median of 20 measurements after 3 warmups (host wall time, including device synchronization). Launch overhead is substantial at fixture scale.

On the A100, [native.sh](../../../gpu_emulator/a100/native.sh) executed this command for each runner inside the container.

```bash
benchmarks/.venv/bin/python benchmarks/25_cuvs_ivf_build/native/run.py --gpu 0
```
