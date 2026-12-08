# BaM API → GPU ubench

**20261009, A100 80GB PCIe + emulated SSD (optane profile, emulator 2 SM): 2/2 runs PASS** — A100 records [r1](../../../gpu_emulator/docs/data/a100_20261009/frameworks_ubench/r1/27_cudf_transform_rolling.json) · [rep](../../../gpu_emulator/docs/data/a100_20261009/frameworks_ubench/rep/27_cudf_transform_rolling.json) · [counters off](../../../gpu_emulator/docs/data/a100_20261009/frameworks_ubench/no_stats/27_cudf_transform_rolling.json)

- Port: per-row arithmetic/fillna/cast/date extraction / trailing-window sum/min/max/mean port
- Storage (BaM): price/discount/quantity/null-mask/timestamp columns / amount column / GPU memory: output columns
- Verification: outputs from all passes match the CPU reference bitwise (`scripts/bam_reference.py`, `ref_wave2.py`, `ref_wave3.py`)
- `bam`: BaM page cache (4 KiB pages, 64 MiB) + emulated NVMe. Pass 0 is cold; pass 1 is warm.
- `direct`: native control running the same kernels on ordinary device arrays.
- Times are medians across 2 runs. `counters off` is the `bam` warm pass from a build without BaM statistics counters ([no_stats.patch](../../../gpu_emulator/bam_emu/patches/experiments/no_stats.patch), 1 run; [A100 results](../../../gpu_emulator/docs/a100_results_20261009.md#framework-workloads)).

| Variant | Mode | pass 0 (ms) | pass 1 (ms) | pass 1, counters off (ms) | SSD read (pass 0) |
| --- | --- | --- | --- | --- | --- |
| transform | bam | 0.932 | 0.187 | 0.071 | 528 |
| transform | direct | 0.072 | 0.009 | - | - |
| rolling | bam | 0.772 | 0.586 | 0.117 | 128 |
| rolling | direct | 0.070 | 0.012 | - | - |


At fixture scale, launch overhead and dependency latency dominate. Performance comparisons require larger inputs.
Shared sources and constraints: [../../bam/README.md](../../bam/README.md).

```bash
UBENCH_ARCH=80 bash benchmarks/bam/build.sh ubench
benchmarks/.venv/bin/python benchmarks/bam/run_ubench.py 27_cudf_transform_rolling --gpu 0 --no-current
```
