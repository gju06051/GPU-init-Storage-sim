# BaM API → GPU ubench

**20261009, A100 80GB PCIe + emulated SSD (optane profile, emulator 2 SM): 2/2 runs PASS** — A100 records [r1](../../../gpu_emulator/docs/data/a100_20261009/frameworks_ubench/r1/24_dali_resize_normalize.json) · [rep](../../../gpu_emulator/docs/data/a100_20261009/frameworks_ubench/rep/24_dali_resize_normalize.json) · [counters off](../../../gpu_emulator/docs/data/a100_20261009/frameworks_ubench/no_stats/24_dali_resize_normalize.json)

- Port: DALI linear resize (x→y pass) → crop → normalize (CHW) port, bitwise identical to DALI outputs
- Storage (BaM): uint8 images (HWC) / GPU memory: resize results, normalization constants, outputs
- Verification: outputs from all passes match the CPU reference bitwise (`scripts/bam_reference.py`, `ref_wave2.py`, `ref_wave3.py`); maximum difference from DALI resize output 0, maximum difference from DALI normalize output 0.0
- `bam`: BaM page cache (4 KiB pages, 64 MiB) + emulated NVMe. Pass 0 is cold; pass 1 is warm.
- `direct`: native control running the same kernels on ordinary device arrays.
- Times are medians across 2 runs. `counters off` is the `bam` warm pass from a build without BaM statistics counters ([no_stats.patch](../../../gpu_emulator/bam_emu/patches/experiments/no_stats.patch), 1 run; [A100 results](../../../gpu_emulator/docs/a100_results_20261009.md#framework-workloads)).

| Variant | Mode | pass 0 (ms) | pass 1 (ms) | pass 1, counters off (ms) | SSD read (pass 0) |
| --- | --- | --- | --- | --- | --- |
| resize_normalize | bam | 0.392 | 0.284 | 0.056 | 60 |
| resize_normalize | direct | 0.049 | 0.012 | - | - |

- DALI `fmaf` uses `__fmaf_rn` in the default build; only `BW_SIM_WORKAROUNDS=1` computes it with double operations (TwoSum, round-to-odd), because bench-sim did not fuse `fma.rn`: [fma_note.md](../../bam/fma_note.md). The port avoids 64-bit constant division (`mul.hi.u64`, unimplemented on bench-sim).

At fixture scale, launch overhead and dependency latency dominate. Performance comparisons require larger inputs.
Shared sources and constraints: [../../bam/README.md](../../bam/README.md).

```bash
UBENCH_ARCH=80 bash benchmarks/bam/build.sh ubench
benchmarks/.venv/bin/python benchmarks/bam/run_ubench.py 24_dali_resize_normalize --gpu 0 --no-current
```
