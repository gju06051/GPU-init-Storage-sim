# BaM API → GPU ubench

**20261009, A100 80GB PCIe + emulated SSD (optane profile, emulator 2 SM): 2/2 runs PASS** — A100 records [r1](../../../gpu_emulator/docs/data/a100_20261009/frameworks_ubench/r1/23_nvcomp_codecs.json) · [rep](../../../gpu_emulator/docs/data/a100_20261009/frameworks_ubench/rep/23_nvcomp_codecs.json) · [counters off](../../../gpu_emulator/docs/data/a100_20261009/frameworks_ubench/no_stats/23_nvcomp_codecs.json)

- Port: Snappy block decoder and greedy LZ4 block encoder (not nvCOMP kernels)
- Storage (BaM): Snappy chunk blob / original bytes / GPU memory: chunk offsets, staging, outputs
- Verification: outputs from all passes match the CPU reference bitwise (`scripts/bam_reference.py`, `ref_wave2.py`, `ref_wave3.py`); lz4_encode: port compressed size 327,435 B, nvCOMP LZ4 compressed size 366,984 B
- `bam`: BaM page cache (4 KiB pages, 64 MiB) + emulated NVMe. Pass 0 is cold; pass 1 is warm.
- `direct`: native control running the same kernels on ordinary device arrays.
- Times are medians across 2 runs. `counters off` is the `bam` warm pass from a build without BaM statistics counters ([no_stats.patch](../../../gpu_emulator/bam_emu/patches/experiments/no_stats.patch), 1 run; [A100 results](../../../gpu_emulator/docs/a100_results_20261009.md#framework-workloads)).

| Variant | Mode | pass 0 (ms) | pass 1 (ms) | pass 1, counters off (ms) | SSD read (pass 0) |
| --- | --- | --- | --- | --- | --- |
| snappy_decode | bam | 4.658 | 4.226 | 4.135 | 81 |
| snappy_decode | direct | 3.983 | 3.838 | - | - |
| lz4_encode | bam | 9.027 | 7.889 | 7.844 | 256 |
| lz4_encode | direct | 7.321 | 7.196 | - | - |

- Snappy varints are checked using byte masks (bench-sim lacked sign extension for `ld.s8`; fixed on `main`: [sim_int_note.md](../../bam/sim_int_note.md)).

At fixture scale, launch overhead and dependency latency dominate. Performance comparisons require larger inputs.
Shared sources and constraints: [../../bam/README.md](../../bam/README.md).

```bash
UBENCH_ARCH=80 bash benchmarks/bam/build.sh ubench
benchmarks/.venv/bin/python benchmarks/bam/run_ubench.py 23_nvcomp_codecs --gpu 0 --no-current
```
