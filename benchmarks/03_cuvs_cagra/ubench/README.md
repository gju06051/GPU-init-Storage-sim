# BaM API → GPU ubench

**20261009, A100 80GB PCIe + emulated SSD (optane profile, emulator 2 SM): 2/2 runs PASS** — A100 records [r1](../../../gpu_emulator/docs/data/a100_20261009/frameworks_ubench/r1/03_cuvs_cagra.json) · [rep](../../../gpu_emulator/docs/data/a100_20261009/frameworks_ubench/rep/03_cuvs_cagra.json) · [counters off](../../../gpu_emulator/docs/data/a100_20261009/frameworks_ubench/no_stats/03_cuvs_cagra.json)

- Port: best-first search proxy on the CAGRA graph (not the original CAGRA kernel)
- Storage (BaM): vector table and CAGRA graph / GPU memory: queries, visited bitmap, candidate list (global scratch)
- Verification: outputs from all passes match the CPU reference bitwise (`scripts/bam_reference.py`, `ref_wave2.py`, `ref_wave3.py`); ID sets matching the framework: 26/32 rows, recall@10 0.9375
- `bam`: BaM page cache (4 KiB pages, 64 MiB) + emulated NVMe. Pass 0 is cold; pass 1 is warm.
- `direct`: native control running the same kernels on ordinary device arrays.
- Times are medians across 2 runs. `counters off` is the `bam` warm pass from a build without BaM statistics counters ([no_stats.patch](../../../gpu_emulator/bam_emu/patches/experiments/no_stats.patch), 1 run; [A100 results](../../../gpu_emulator/docs/a100_results_20261009.md#framework-workloads)).

| Variant | Mode | pass 0 (ms) | pass 1 (ms) | pass 1, counters off (ms) | SSD read (pass 0) |
| --- | --- | --- | --- | --- | --- |
| graph_search | bam | 15.272 | 14.477 | 11.390 | 384 |
| graph_search | direct | 2.547 | 2.410 | - | - |

- The candidate list remains in global scratch instead of shared memory because bench-sim mishandled decreasing 32-bit shared addresses (fixed on `main`); the port structure is retained: [sim_addr_note.md](../../bam/sim_addr_note.md).

At fixture scale, launch overhead and dependency latency dominate. Performance comparisons require larger inputs.
Shared sources and constraints: [../../bam/README.md](../../bam/README.md).

```bash
UBENCH_ARCH=80 bash benchmarks/bam/build.sh ubench
benchmarks/.venv/bin/python benchmarks/bam/run_ubench.py 03_cuvs_cagra --gpu 0 --no-current
```
