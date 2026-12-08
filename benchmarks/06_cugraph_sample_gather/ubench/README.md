# BaM API → GPU ubench

**20261009, A100 80GB PCIe + emulated SSD (optane profile, emulator 2 SM): 2/2 runs PASS** — A100 records [r1](../../../gpu_emulator/docs/data/a100_20261009/frameworks_ubench/r1/06_cugraph_sample_gather.json) · [rep](../../../gpu_emulator/docs/data/a100_20261009/frameworks_ubench/rep/06_cugraph_sample_gather.json) · [counters off](../../../gpu_emulator/docs/data/a100_20261009/frameworks_ubench/no_stats/06_cugraph_sample_gather.json)

- Port: online: Floyd sampling proxy + gather / replay: cuGraph node-ID gather
- Storage (BaM): CSR neighbors and node features / GPU memory: CSR offsets, seeds, frontier
- Verification: outputs from all passes match the CPU reference bitwise (`scripts/bam_reference.py`, `ref_wave2.py`, `ref_wave3.py`)
- `bam`: BaM page cache (4 KiB pages, 64 MiB) + emulated NVMe. Pass 0 is cold; pass 1 is warm.
- `direct`: native control running the same kernels on ordinary device arrays.
- Times are medians across 2 runs. `counters off` is the `bam` warm pass from a build without BaM statistics counters ([no_stats.patch](../../../gpu_emulator/bam_emu/patches/experiments/no_stats.patch), 1 run; [A100 results](../../../gpu_emulator/docs/a100_results_20261009.md#framework-workloads)).

| Variant | Mode | pass 0 (ms) | pass 1 (ms) | pass 1, counters off (ms) | SSD read (pass 0) |
| --- | --- | --- | --- | --- | --- |
| online | bam | 0.239 | 0.103 | 0.093 | 4 |
| online | direct | 0.139 | 0.072 | - | - |
| replay | bam | 0.097 | 0.024 | 0.019 | 3 |
| replay | direct | 0.080 | 0.014 | - | - |


At fixture scale, launch overhead and dependency latency dominate. Performance comparisons require larger inputs.
Shared sources and constraints: [../../bam/README.md](../../bam/README.md).

```bash
UBENCH_ARCH=80 bash benchmarks/bam/build.sh ubench
benchmarks/.venv/bin/python benchmarks/bam/run_ubench.py 06_cugraph_sample_gather --gpu 0 --no-current
```
