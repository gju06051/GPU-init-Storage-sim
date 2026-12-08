# BaM API → GPU ubench

**20261009, A100 80GB PCIe + emulated SSD (optane profile, emulator 2 SM): 2/2 runs PASS** — A100 records [r1](../../../gpu_emulator/docs/data/a100_20261009/frameworks_ubench/r1/16_cugraph_pagerank_cc.json) · [rep](../../../gpu_emulator/docs/data/a100_20261009/frameworks_ubench/rep/16_cugraph_pagerank_cc.json) · [counters off](../../../gpu_emulator/docs/data/a100_20261009/frameworks_ubench/no_stats/16_cugraph_pagerank_cc.json)

- Port: pull PageRank (float64, 100 iterations) / min-label connected-components port
- Storage (BaM): CSR neighbors / GPU memory: CSR offsets, ranks, labels
- Verification: outputs from all passes match the CPU reference bitwise (`scripts/bam_reference.py`, `ref_wave2.py`, `ref_wave3.py`); pagerank: maximum difference from cuGraph PageRank 2.1e-12
- `bam`: BaM page cache (4 KiB pages, 64 MiB) + emulated NVMe. Pass 0 is cold; pass 1 is warm.
- `direct`: native control running the same kernels on ordinary device arrays.
- Times are medians across 2 runs. `counters off` is the `bam` warm pass from a build without BaM statistics counters ([no_stats.patch](../../../gpu_emulator/bam_emu/patches/experiments/no_stats.patch), 1 run; [A100 results](../../../gpu_emulator/docs/a100_results_20261009.md#framework-workloads)).

| Variant | Mode | pass 0 (ms) | pass 1 (ms) | pass 1, counters off (ms) | SSD read (pass 0) |
| --- | --- | --- | --- | --- | --- |
| pagerank | bam | 7.333 | 7.413 | 4.384 | 63 |
| pagerank | direct | 1.015 | 1.068 | - | - |
| components | bam | 1.113 | 1.085 | 1.352 | 63 |
| components | direct | 1.174 | 1.350 | - | - |

- The input graph (986 vertices excluding self-loops) is connected, so the components result has 1 component. The default build converts 64-bit integer degrees to double with `__ll2double_rn`; only `BW_SIM_WORKAROUNDS=1` splits the computation into 32-bit halves (bench-sim returned 0 for this conversion: [sim_int_note.md](../../bam/sim_int_note.md)).

At fixture scale, launch overhead and dependency latency dominate. Performance comparisons require larger inputs.
Shared sources and constraints: [../../bam/README.md](../../bam/README.md).

```bash
UBENCH_ARCH=80 bash benchmarks/bam/build.sh ubench
benchmarks/.venv/bin/python benchmarks/bam/run_ubench.py 16_cugraph_pagerank_cc --gpu 0 --no-current
```
