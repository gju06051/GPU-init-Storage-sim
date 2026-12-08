# Native GPU baseline

**2026-10-09, A100 80GB PCIe: all 3 runs PASS** — A100 records [r1](../../../gpu_emulator/docs/data/a100_20261009/native/r1/02_cuvs_ivf_flat.json) · [r2](../../../gpu_emulator/docs/data/a100_20261009/native/r2/02_cuvs_ivf_flat.json) · [r3](../../../gpu_emulator/docs/data/a100_20261009/native/r3/02_cuvs_ivf_flat.json), runner [run.py](run.py)

API: `cuvs.neighbors.ivf_flat.build / search` (RAPIDS 26.08 wheel, `benchmarks/.venv`).

- Index: n_lists 32; parsed the serialized file to verify list contents and interleaved layout (veclen 4)
- Oracle: IDs match CPU IVF search on the same index in 32/32 rows; exhaustive search with n_probes=32 gives recall 1.0
- recall@10 = 0.53 (n_probes 8; the 64-dimensional Gaussian fixture has no cluster structure)
- search 0.28 ms, build 40 ms; scans 25% of the dataset per query
- BaM-stage inputs: interleaved list data, indices, and centers (`data/derived/02_cuvs_ivf_flat/`)

Times are medians across 3 A100 runs. Each run reports the median of 20 measurements after 3 warmups (host wall time, including device synchronization). Build time is the median of 1 measurement per run. Launch overhead is substantial at fixture scale.

On the A100, [native.sh](../../../gpu_emulator/a100/native.sh) executed this command for each runner inside the container.

```bash
benchmarks/.venv/bin/python benchmarks/02_cuvs_ivf_flat/native/run.py --gpu 0
```
