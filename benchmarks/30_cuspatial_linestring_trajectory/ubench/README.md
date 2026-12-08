# BaM API → GPU ubench

**20261009, A100 80GB PCIe + emulated SSD (optane profile, emulator 2 SM): 2/2 runs PASS** — A100 records [r1](../../../gpu_emulator/docs/data/a100_20261009/frameworks_ubench/r1/30_cuspatial_linestring_trajectory.json) · [rep](../../../gpu_emulator/docs/data/a100_20261009/frameworks_ubench/rep/30_cuspatial_linestring_trajectory.json) · [counters off](../../../gpu_emulator/docs/data/a100_20261009/frameworks_ubench/no_stats/30_cuspatial_linestring_trajectory.json)

- Port: nearest linestring across all segments / (id, time) radix sort → distance/speed port
- Storage (BaM): point coordinates / trajectory points and timestamps / GPU memory: linestrings, sort keys, outputs
- Verification: outputs from all passes match the CPU reference bitwise (`scripts/bam_reference.py`, `ref_wave2.py`, `ref_wave3.py`); nearest_linestring: nearest linestrings matching cuSpatial: 8192/8192 points, relative difference from cuSpatial distances 3.5e-13; trajectory: relative difference from cuSpatial distances 1.0e-15, relative difference from cuSpatial speeds 1.1e-15, same sort order as cuSpatial: True
- `bam`: BaM page cache (4 KiB pages, 64 MiB) + emulated NVMe. Pass 0 is cold; pass 1 is warm.
- `direct`: native control running the same kernels on ordinary device arrays.
- Times are medians across 2 runs. `counters off` is the `bam` warm pass from a build without BaM statistics counters ([no_stats.patch](../../../gpu_emulator/bam_emu/patches/experiments/no_stats.patch), 1 run; [A100 results](../../../gpu_emulator/docs/a100_results_20261009.md#framework-workloads)).

| Variant | Mode | pass 0 (ms) | pass 1 (ms) | pass 1, counters off (ms) | SSD read (pass 0) |
| --- | --- | --- | --- | --- | --- |
| nearest_linestring | bam | 0.283 | 0.164 | 0.162 | 32 |
| nearest_linestring | direct | 0.196 | 0.146 | - | - |
| trajectory | bam | 8.452 | 7.698 | 7.301 | 128 |
| trajectory | direct | 2.922 | 2.797 | - | - |


At fixture scale, launch overhead and dependency latency dominate. Performance comparisons require larger inputs.
Shared sources and constraints: [../../bam/README.md](../../bam/README.md).

```bash
UBENCH_ARCH=80 bash benchmarks/bam/build.sh ubench
benchmarks/.venv/bin/python benchmarks/bam/run_ubench.py 30_cuspatial_linestring_trajectory --gpu 0 --no-current
```
