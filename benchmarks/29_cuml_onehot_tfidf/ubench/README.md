# BaM API → GPU ubench

**20261009, A100 80GB PCIe + emulated SSD (optane profile, emulator 2 SM): 2/2 runs PASS** — A100 records [r1](../../../gpu_emulator/docs/data/a100_20261009/frameworks_ubench/r1/29_cuml_onehot_tfidf.json) · [rep](../../../gpu_emulator/docs/data/a100_20261009/frameworks_ubench/rep/29_cuml_onehot_tfidf.json) · [counters off](../../../gpu_emulator/docs/data/a100_20261009/frameworks_ubench/no_stats/29_cuml_onehot_tfidf.json)

- Port: one-hot via binary search of sorted categories / tokenize → vocabulary lookup → TF-IDF port
- Storage (BaM): category columns / document bytes / GPU memory: categories, vocabulary, idf, outputs
- Verification: outputs from all passes match the CPU reference bitwise (`scripts/bam_reference.py`, `ref_wave2.py`, `ref_wave3.py`); tfidf: relative difference from cuML values 2.1e-07
- `bam`: BaM page cache (4 KiB pages, 64 MiB) + emulated NVMe. Pass 0 is cold; pass 1 is warm.
- `direct`: native control running the same kernels on ordinary device arrays.
- Times are medians across 2 runs. `counters off` is the `bam` warm pass from a build without BaM statistics counters ([no_stats.patch](../../../gpu_emulator/bam_emu/patches/experiments/no_stats.patch), 1 run; [A100 results](../../../gpu_emulator/docs/a100_results_20261009.md#framework-workloads)).

| Variant | Mode | pass 0 (ms) | pass 1 (ms) | pass 1, counters off (ms) | SSD read (pass 0) |
| --- | --- | --- | --- | --- | --- |
| onehot | bam | 0.610 | 0.110 | 0.032 | 384 |
| onehot | direct | 0.052 | 0.014 | - | - |
| tfidf | bam | 1.834 | 1.554 | 1.550 | 40 |
| tfidf | direct | 1.098 | 1.040 | - | - |


At fixture scale, launch overhead and dependency latency dominate. Performance comparisons require larger inputs.
Shared sources and constraints: [../../bam/README.md](../../bam/README.md).

```bash
UBENCH_ARCH=80 bash benchmarks/bam/build.sh ubench
benchmarks/.venv/bin/python benchmarks/bam/run_ubench.py 29_cuml_onehot_tfidf --gpu 0 --no-current
```
