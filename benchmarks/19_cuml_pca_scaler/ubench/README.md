# BaM API → GPU ubench

**20261009, A100 80GB PCIe + emulated SSD (optane profile, emulator 2 SM): 2/2 runs PASS** — A100 records [r1](../../../gpu_emulator/docs/data/a100_20261009/frameworks_ubench/r1/19_cuml_pca_scaler.json) · [rep](../../../gpu_emulator/docs/data/a100_20261009/frameworks_ubench/rep/19_cuml_pca_scaler.json) · [counters off](../../../gpu_emulator/docs/data/a100_20261009/frameworks_ubench/no_stats/19_cuml_pca_scaler.json)

- Port: StandardScaler (mean/std/transform) / PCA covariance port; eigendecomposition on the host
- Storage (BaM): feature matrix / GPU memory: column statistics, covariance, outputs
- Verification: outputs from all passes match the CPU reference bitwise (`scripts/bam_reference.py`, `ref_wave2.py`, `ref_wave3.py`); scaler: maximum difference from cuML transformed output 4.8e-07, relative difference from cuML scale 8.9e-08; pca: relative difference from cuML explained variance 3.5e-07, minimum |cos| against cuML components 0.999999963
- `bam`: BaM page cache (4 KiB pages, 64 MiB) + emulated NVMe. Pass 0 is cold; pass 1 is warm.
- `direct`: native control running the same kernels on ordinary device arrays.
- Times are medians across 2 runs. `counters off` is the `bam` warm pass from a build without BaM statistics counters ([no_stats.patch](../../../gpu_emulator/bam_emu/patches/experiments/no_stats.patch), 1 run; [A100 results](../../../gpu_emulator/docs/a100_results_20261009.md#framework-workloads)).

| Variant | Mode | pass 0 (ms) | pass 1 (ms) | pass 1, counters off (ms) | SSD read (pass 0) |
| --- | --- | --- | --- | --- | --- |
| scaler | bam | 1.091 | 0.807 | 0.447 | 256 |
| scaler | direct | 0.088 | 0.035 | - | - |
| pca | bam | 0.865 | 0.586 | 0.361 | 256 |
| pca | direct | 0.131 | 0.078 | - | - |


At fixture scale, launch overhead and dependency latency dominate. Performance comparisons require larger inputs.
Shared sources and constraints: [../../bam/README.md](../../bam/README.md).

```bash
UBENCH_ARCH=80 bash benchmarks/bam/build.sh ubench
benchmarks/.venv/bin/python benchmarks/bam/run_ubench.py 19_cuml_pca_scaler --gpu 0 --no-current
```
