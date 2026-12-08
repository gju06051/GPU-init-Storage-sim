# BaM API → GPU ubench

**20261009, A100 80GB PCIe + emulated SSD (optane profile, emulator 2 SM): 2/2 runs PASS** — A100 records [r1](../../../gpu_emulator/docs/data/a100_20261009/frameworks_ubench/r1/21_cuspatial_pip_join.json) · [rep](../../../gpu_emulator/docs/data/a100_20261009/frameworks_ubench/rep/21_cuspatial_pip_join.json) · [counters off](../../../gpu_emulator/docs/data/a100_20261009/frameworks_ubench/no_stats/21_cuspatial_pip_join.json)

- Port: bbox filter → crossing-number PIP join; grid-index queries (Morton order) and GPU index construction
- Storage (BaM): pip_join: ring coordinates / grid_join: sorted points / grid_build: points / GPU memory: points, bboxes, index, pairs
- Verification: outputs from all passes match the CPU reference bitwise (`scripts/bam_reference.py`, `ref_wave2.py`, `ref_wave3.py`)
- `bam`: BaM page cache (4 KiB pages, 64 MiB) + emulated NVMe. Pass 0 is cold; pass 1 is warm.
- `direct`: native control running the same kernels on ordinary device arrays.
- Times are medians across 2 runs. `counters off` is the `bam` warm pass from a build without BaM statistics counters ([no_stats.patch](../../../gpu_emulator/bam_emu/patches/experiments/no_stats.patch), 1 run; [A100 results](../../../gpu_emulator/docs/a100_results_20261009.md#framework-workloads)).

| Variant | Mode | pass 0 (ms) | pass 1 (ms) | pass 1, counters off (ms) | SSD read (pass 0) |
| --- | --- | --- | --- | --- | --- |
| pip_join | bam | 4.202 | 4.413 | 2.839 | 2 |
| pip_join | direct | 0.892 | 0.818 | - | - |
| grid_join | bam | 0.739 | 0.466 | 0.434 | 28 |
| grid_join | direct | 0.356 | 0.321 | - | - |
| grid_build | bam | 1.389 | 1.107 | 1.108 | 32 |
| grid_build | direct | 1.191 | 1.104 | - | - |


At fixture scale, launch overhead and dependency latency dominate. Performance comparisons require larger inputs.
Shared sources and constraints: [../../bam/README.md](../../bam/README.md).

```bash
UBENCH_ARCH=80 bash benchmarks/bam/build.sh ubench
benchmarks/.venv/bin/python benchmarks/bam/run_ubench.py 21_cuspatial_pip_join --gpu 0 --no-current
```
