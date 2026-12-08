# Stage 1 Research Calibration Addendum

This addendum extends the frozen BaM/SwarmIO Stage 1 baseline with independent
results from GIDS Dataloader (PVLDB 2024), AGILE (SC 2025), and Helios. It does not
replace or refit the original 13 anchors. The baseline and addendum have
separate manifests and locks so a research-source update cannot silently move
the accepted BaM/SwarmIO point.

## Source and adoption policy

| Source | Adopted as storage envelope | Adopted as relationship guard | Reason |
| --- | --- | --- | --- |
| GIDS Dataloader | 4 KiB random-read IOPS and latency for Optane and Samsung 980 PRO | saturation concurrency, accumulator, and window-buffer trends | Direct GPU-initiated storage path and independent latency/throughput data. |
| AGILE | 4 KiB random read/write bandwidth for one to three SSDs | SSD scaling, CTC overlap, QP plateau, and register-pressure trends | Direct GPU-SSD path with an official artifact and useful concurrency sweeps. |
| Helios | No | I/O thread-block/core efficiency, PCIe saturation, and heterogeneous-cache trends | Direct GPU-initiated I/O, but no official code artifact or independent latency point; relationship oracle only. |
| BaM | Existing baseline only | Existing baseline/trend validation | Already represented by the frozen 13-row manifest. |
| SwarmIO | Existing baseline only | Existing QP256 and scalability validation | Already represented by the frozen baseline and exact-drain evidence. |
| GMT | No | Future memory-tier/page-migration diagnostic | Its page-migration path is not a raw GPU-SSD timing observation. |
| Phoenix | No | Future CPU-mediated GDS diagnostic | Its host-mediated stack is not equivalent to GPU-issued SQ/CQ service. |
| GPUfs | No | Historical programming-model comparison only | Its CPU/file-system path predates the calibrated GIDS data path. |
| GIDS-based ANNS (HCC 2025) | No | Future SIFT1B recall/QPS workload validation | Reports application-level gains, but does not isolate a reusable raw-storage timing point or public artifact. |
| GCLComp (ICPADS 2025) | No | Future read/write pipeline and tail-latency validation | Compaction/KV-stack improvements include MiniFS and CUDA-stream effects that cannot be assigned to SSD timing alone. |
| Hyperion (ICDE 2025) | No | Stage 2 cost/performance and batched-pipeline validation | Co-optimizes the whole GNN system; retain its TPC and pipeline results outside Stage 1 device fitting. |

Application speedups are not converted into storage latency or an elapsed-time
offset. They remain dimensionless guards until the corresponding GPU
instruction, synchronization, and control paths execute in Accel-Sim.

## Enforced storage rows

The addendum adds eight direct 4 KiB rows:

| Row family | Devices | Operation | Target | Independent latency |
| --- | ---: | --- | ---: | ---: |
| GIDS Optane | 1 | random read | 1.500 MIOPS | 11 us |
| GIDS Samsung 980 PRO | 1 | random read | 0.700 MIOPS | 324 us |
| AGILE | 1 / 2 / 3 | random read | 3.7 / 7.4 / 11.1 GB/s | not reported by this row |
| AGILE | 1 / 2 / 3 | random write | 2.2 / 4.4 / 6.7 GB/s | not reported by this row |

AGILE bandwidth is converted using decimal GB/s and 4096-byte requests. The
resulting read targets are 0.9033203125, 1.806640625, and 2.7099609375 MIOPS;
write targets are 0.537109375, 1.07421875, and 1.6357421875 MIOPS. Its
`latency_ns=0` manifest value is a throughput-only sentinel, not a claim of
zero physical latency. Only the GIDS rows constrain latency independently.

For reproducibility, the result CSV also freezes controllers, queues per
controller, and queue depth. The envelope runner uses GIDS QP128/QD1024 and
AGILE QP16/QD1024. The latter is a conservative uniform simulator
normalization: AGILE Figure 5/6 specifies requests per SSD and aggregate
bandwidth but does not publish one uniform per-device QP setting, and the
inspected artifact snapshot contains device-dependent queue counts. Therefore
the AGILE queue shape is not treated as a paper-calibrated parameter.

## Relationship guards

The checker preserves the following observations without fitting them:

- GIDS 95%-bandwidth concurrency: 812 modeled and 1024 measured outstanding
  accesses. The measured/model ratio must remain at most 1.3.
- GIDS accumulator on IGB-Full: BaM 7.6/9.4/10.1 GB/s versus accumulator
  9.8/10.4/10.6 GB/s for batch sizes 32/64/128, bounded by the reported
  two-SSD peak of 11.6 GB/s.
- GIDS window depth 4/8: cache-hit ratio gains 1.20/2.19 and aggregation-time
  ratios 1.04/1.13. At depth 16, 4/8/16 GiB cache speedups 1.20/1.18/1.12
  must all remain above one.
- AGILE 1/2/3-SSD read and write scaling must preserve per-device bandwidth
  within 2%; saturation is reported near 32K concurrent requests per device.
- AGILE CTC: 1024 threads issue 64 commands per block; a 1.88x asynchronous
  peak near CTC 0.9 must not exceed the idealized 1.9x overlap bound.
- AGILE QD64, QP 1/2/4/8/16: asynchronous speedups
  1.32/1.41/1.44/1.46/1.46 must be nondecreasing and plateau by QP8.
- AGILE register use must remain below BaM for Vector Mean, BFS, and SpMV
  (54<56, 46<56, 56<74); the service kernel records 37 registers/thread.
- Helios I/O resource efficiency: 32/64/128 I/O thread blocks correspond to
  about 30/60/100% GPU-core use; 32 blocks deliver throughput comparable with
  the 128-block GIDS comparison. Six SSDs reach the PCIe 4.0x16 ceiling, while
  the CPU-cache variants report maximum 1.73x (SSD-count sweep) and 2.91x
  (feature-dimension sweep) speedups.

The current GIDS code snapshot's default saturation formula evaluates to about
854 outstanding accesses, whereas the paper reports 812 for its analytical
estimate and 1024 for measurement. The manifest therefore freezes the paper's
812/1024 relationship and records 854.05 only as provenance; it does not tune
the simulator to make the later repository snapshot appear identical.

## Reproduction

```bash
./gids/scripts/run_stage1_research_calibration.sh
./gids/scripts/run_stage1_acceptance.sh
```

The runner verifies source hashes, the addendum lock, all eight storage rows,
29 relationship-reference checks, and CSV schema integrity. Evidence is written to
`gids/results/stage1_research_calibration`.
