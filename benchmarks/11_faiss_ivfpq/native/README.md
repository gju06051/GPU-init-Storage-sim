# Native GPU baseline

**2026-10-09, A100 80GB PCIe: all 3 runs PASS** — A100 records [r1](../../../gpu_emulator/docs/data/a100_20261009/native/r1/11_faiss_ivfpq.json) · [r2](../../../gpu_emulator/docs/data/a100_20261009/native/r2/11_faiss_ivfpq.json) · [r3](../../../gpu_emulator/docs/data/a100_20261009/native/r3/11_faiss_ivfpq.json), runner [run.py](run.py)

API: `faiss.GpuIndexIVFPQ train / add / search` (faiss-gpu 1.14.1, `benchmarks/.venvs/faiss`).

- Index: nlist 64, PQ M 8 × 8 bit (8 B code), by_residual; fp32 LUT, no precomputed table, non-interleaved
- Oracle: IDs match the CPU copy (nprobe 8) in 32/32 rows, distance error 1.5e-05. An fp64 search recomputed from the exported arrays alone also matches in 32/32 rows
- recall@10 = 0.228 (nprobe 8), 0.341 (nprobe 64); PQ loss plus a Gaussian fixture without cluster structure
- search 0.15 ms, train 508 ms; scans 14.7% of codes per query (list sizes 1–107)
- BaM-stage inputs: coarse centroids, PQ codebook, list offsets/codes/IDs, and outputs (`data/derived/11_faiss_ivfpq/`)

Times are medians across 3 A100 runs. Each run reports the median of 20 measurements after 3 warmups (host wall time of blocking NumPy calls, including query H2D and result D2H). Training time is the median of 1 measurement per run. Launch overhead is substantial at fixture scale.

On the A100, [native.sh](../../../gpu_emulator/a100/native.sh) executed this command for each runner inside the container.

```bash
benchmarks/.venvs/faiss/bin/python benchmarks/11_faiss_ivfpq/native/run.py --gpu 0
```
