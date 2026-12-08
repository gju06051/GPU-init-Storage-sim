# BaM API → GPU ubench

**20261009, A100 80GB PCIe + emulated SSD (optane profile, emulator 2 SM): 2/2 runs PASS** — A100 records [r1](../../../gpu_emulator/docs/data/a100_20261009/frameworks_ubench/r1/17_cugraph_louvain_modularity.json) · [rep](../../../gpu_emulator/docs/data/a100_20261009/frameworks_ubench/rep/17_cugraph_louvain_modularity.json) · [counters off](../../../gpu_emulator/docs/data/a100_20261009/frameworks_ubench/no_stats/17_cugraph_louvain_modularity.json)

- Port: modularity computation for cuGraph partitions / Louvain stage 1 (vertex-move sweeps) port
- Storage (BaM): CSR neighbors / GPU memory: CSR offsets, communities, Σ
- Verification: outputs from all passes match the CPU reference bitwise (`scripts/bam_reference.py`, `ref_wave2.py`, `ref_wave3.py`); louvain: difference from cuGraph-reported modularity 2.8e-08; leiden: difference from cuGraph-reported modularity 8.0e-05; louvain_level0: level 0 Q 0.3913, 15 sweeps, 23 communities, cuGraph full Louvain Q 0.4135
- `bam`: BaM page cache (4 KiB pages, 64 MiB) + emulated NVMe. Pass 0 is cold; pass 1 is warm.
- `direct`: native control running the same kernels on ordinary device arrays.
- Times are medians across 2 runs. `counters off` is the `bam` warm pass from a build without BaM statistics counters ([no_stats.patch](../../../gpu_emulator/bam_emu/patches/experiments/no_stats.patch), 1 run; [A100 results](../../../gpu_emulator/docs/a100_results_20261009.md#framework-workloads)).

| Variant | Mode | pass 0 (ms) | pass 1 (ms) | pass 1, counters off (ms) | SSD read (pass 0) |
| --- | --- | --- | --- | --- | --- |
| louvain | bam | 0.163 | 0.082 | 0.050 | 63 |
| louvain | direct | 0.082 | 0.018 | - | - |
| leiden | bam | 0.161 | 0.079 | 0.050 | 63 |
| leiden | direct | 0.106 | 0.022 | - | - |
| louvain_level0 | bam | 16.243 | 16.181 | 15.098 | 63 |
| louvain_level0 | direct | 13.825 | 13.519 | - | - |

- Leiden: cuGraph reports a modularity value 8.0e-5 different from that of its returned partition. The port computes directly from the partition and therefore matches the CPU value. Integer counts are converted to double with `__ull2double_rn` in the default build; the workaround is used only with `BW_SIM_WORKAROUNDS=1` ([sim_int_note.md](../../bam/sim_int_note.md)).

At fixture scale, launch overhead and dependency latency dominate. Performance comparisons require larger inputs.
Shared sources and constraints: [../../bam/README.md](../../bam/README.md).

```bash
UBENCH_ARCH=80 bash benchmarks/bam/build.sh ubench
benchmarks/.venv/bin/python benchmarks/bam/run_ubench.py 17_cugraph_louvain_modularity --gpu 0 --no-current
```
