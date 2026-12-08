# GPU data-processing benchmarks

Run GPU data-processing framework operations through three stages.

```text
Native GPU (original framework) → BaM API port on gpu_ubench (A100 + emulated SSD) → same port on GIDS simulator
```

What a port is, how it is built and checked, with case 01 as an example: [PORTING.md](PORTING.md).

## Status

2026-10-14 memory-resident measurements: [comparison report](../gpu_emulator/docs/a100_memory_resident_20261014.md) covering **47 variants of the same port in direct/BaM modes** and **31 original native-framework cases**, each run 3 times on the A100. Direct GPU-memory access and original library API timings are reported separately; this campaign does not include full simulator validation. [Full tables](../gpu_emulator/docs/data/memory_resident_20261014/TABLES.ko.md).

An [SSD scaling report](../gpu_emulator/docs/a100_ssd_scaling_20261014.md) and [full tables](../gpu_emulator/docs/data/ssd_scaling_20261014/TABLES.ko.md) also cover scaling only the existing emulator's bandwidth and IOPS together by 2·4·8× on the same A100. The campaign includes 47 framework variants and 40 BaM suite/artifact rows, with 3 runs per configuration; latency and PCIe behavior remain unchanged.

The requested seven areas are represented by 31 cases and 47 variants.
Native and emulator fixture correctness are reported below. Simulator accuracy
uses a separate 47-variant direct/device-code comparison, with its timing
boundaries recorded in [calibration](../docs/readme_calibration.md).

<!-- status:begin -->
| Area | Native · emulator PASS |
| --- | --- |
| cuVS / Faiss (01, 02, 03, 08, 11, 25, 26) | 8 operations: 8 · 8 |
| cuDF / libcudf (04, 05, 09, 12, 13, 14, 27) | 8 operations: 8 · 8 |
| cuGraph (06, 15, 16, 17, 28) | 9 operations: 9 · 9 |
| cuML (10, 18, 19, 20, 29) | 7 operations: 7 · 7 |
| cuSpatial (21, 30) | 5 operations: 5 · 5 |
| Polars GPU / Spark GPU / Dask cuDF (22) | 2 operations: 2 · 2 |
| nvCOMP / DALI (07, 23, 24, 31) | 6 operations: 6 · 6 |
| Total | 45 operations: 45 · 45 |
<!-- status:end -->

- All results are **correctness checks on small fixtures**. They are not representative performance measurements.
- Larger input tiers (2026-10-26–28): 43 variants at 2·8·32 GiB of storage against a 4 GiB BaM cache, measured on the A100 at SSD ×1–×8 with bit-exact outputs: [report](../gpu_emulator/docs/a100_scaled_tiers_20261026.md), [sizes](bam/scaled_tiers_20261014.md).
- Working sets (2026-10-28–29): BaM's cache requests traced on the A100, WSS90 per variant × tier at 4 KiB, 64 KiB and 2 MiB pages: [report](../gpu_emulator/docs/a100_working_sets_20261028.md), [criteria](bam/working_set_20261026.md).
- PASS requires ubench/GIDS outputs to match the CPU reference bitwise. The reference is compared separately against native-framework results.
- Proxy/partial ports (03 CAGRA, 06 sampling, 07/23 codecs, 17 Louvain level 0, 19 PCA, 20 UMAP, 21 index, 22 query; training/fit values for 25/26/29 remain native) are identified in the notes in [PROGRESS.md](PROGRESS.md).
- Per-stage cold/warm/direct comparisons: [bam/summary.md](bam/summary.md). Progress records: [status.json](status.json).
- A100 (2026-10-09): 38 native runners (including 7 catalog smokes), each run 3 times: 38/38 PASS in runs 2/3, 36/38 in the first run (22 and the Spark smoke failed only GPU-context verification because of the container PID namespace). All 47 BaM-port variants on the emulated SSD PASS in all 2 runs: [A100 results](../gpu_emulator/docs/a100_results_20261009.md#framework-workloads).
- Simulator validation: compare the simulator with a 108-SM A100 config against the A100 emulator (BaM statistics counters disabled). In the latest snapshot (2026-11-03, `validation_atomfit_20261103`), median kernel-time ratios (simulator / A100) are 0.92 without storage, 0.88 with BaM's own device code: [validation](../gpu_emulator/docs/a100_results_20261009.md#on-the-2026-10-12-model), [rerun with the refitted atomic units](../docs/validation/atomic_units_20261103.md), [Calibration results](../README.md#calibration-results).
- BaM's own device code: run BaM page-cache/queue code directly on simulated SMs (`bam/build.sh simdev`, [run_simdev_frameworks.py](../gpu_emulator/a100/run_simdev_frameworks.py)): [details](../docs/bam_device_code_20261011.md).

## Issues found

The investigation found 7 differences in GIDS simulator execution versus real GPUs, a BaM hit-cost gap, and a reconvergence issue exposed by A100 comparisons. All 7 execution issues are fixed on `main`; the supported device-code path uses the current `main` implementation. See [model changes](../docs/simulator_model_changes.md) and the individual notes for details.

- Configuration: missing SHFL latency in the canonical config made 1 shuffle take tens of thousands of cycles: [note](bam/shfl_latency_note.md).
- Functionality: decreasing shared addresses ([note](bam/sim_addr_note.md)), non-fused `fma.rn` ([note](bam/fma_note.md)), 64-bit integer → floating-point conversions and `ld.s8` ([note](bam/sim_int_note.md)), and unimplemented `mul.hi.u64`.
- Device-code cache hits: the one-warp cached-hit check is 0.769 of A100; contended graph workloads remain a source of residual error ([calibration](../docs/readme_calibration.md)).
- Reconvergence: in the A100 comparison (2026-10-09), GPGPU-Sim's post-dominator stack serialized merge loops in 28 triangle/Jaccard, making simulator direct-mode times 4–6× the A100. Independent thread scheduling from 2026-10-11 (`-gpgpu_simt_its`, enabled in the canonical A100 config) reduces these ratios to 0.74/0.88×: [ITS](../docs/independent_thread_scheduling_20261011.md).
- Environment: cuSpatial 25.04's numba-cuda 0.4.0 segfaults on driver 580 and requires a shim: [frameworks/cuspatial/native/](frameworks/cuspatial/native/README.md).

## Running

Run from the repository root.
The default simulator build/run executes BaM device code on the full A100
model. New records go under `results/<case>/simdev/<run>/`.

```bash
python3 benchmarks/scripts/fetch_sources.py
bash benchmarks/scripts/setup_native.sh
benchmarks/.venv/bin/python benchmarks/scripts/prepare_inputs.py
benchmarks/.venv/bin/python benchmarks/01_cuvs_refine/native/run.py --gpu 0
UBENCH_ARCH=80 bash benchmarks/bam/build.sh
benchmarks/.venv/bin/python benchmarks/bam/run_ubench.py --gpu 0
benchmarks/.venv/bin/python benchmarks/bam/run_gids.py
benchmarks/.venv/bin/python benchmarks/bam/report.py  # Native/emulator reports
```

- Each case has a native runner. Its profile (`.venv`, `.venvs/{rapids,faiss,cuspatial,spark,dali}`) is documented in its `native/README.md`.
- `report.py` updates native/emulator correctness status, catalog coverage and the emulator timing table. It reads recorded results and does not launch experiments.
- Simulator records are in `results/<case>/simdev/<run>/result.json`; recorded calibration is separate from native/emulator PASS marks.
- Running on the A100: [a100/README.md](../gpu_emulator/a100/README.md). [Build and execution paths](bam/README.md).

## Structure

```text
benchmarks/
  NN_*/              Per-case config and native/ubench results and READMEs (01–31)
  PROGRESS.md        Progress tables by requested area (generated by report.py)
  bam/               BaM port sources, builds, bundles, execution and verification scripts
  scripts/           Source/input preparation, shared native code, bitwise CPU references
  frameworks/        Extended framework catalog and native smokes
  data/              Input locks (generated/ and derived/ can be regenerated; excluded from git)
  env/               Environment profiles, locks, local paths
  upstream/ .venv/ .venvs/ wheelhouse/ runtimes/ results/ logs/ build*/   (excluded from git)
```

## Environment

- RAPIDS 26.08 wheels (CUDA 12.9 user space), Python 3.11. Isolated profiles: [env/](env/).
- Execution GPU: native/ubench use the A100 80GB PCIe (2026-10-09): [A100 results](../gpu_emulator/docs/a100_results_20261009.md#framework-workloads). There are no H100 results.
- Build and runner paths resolve from the current checkout. `GIDS_TREE` and `UBENCH_ROOT` select another checkout explicitly.

## References

- Candidate surveys: [benchmark candidate survey](../docs/benchmark_candidate_survey.md), [analytics/cuDF survey](../docs/data_analytics_cudf_survey.md)
- Input documentation: [data/README.md](data/README.md), upstream commits: [sources.lock.json](sources.lock.json)
