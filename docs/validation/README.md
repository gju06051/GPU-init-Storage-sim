# Validation and evidence

The hardware baseline is the **NVIDIA A100 80GB PCIe**.
The software baseline is BaM device code. The
[I/O architecture inputs](../architecture/io_model.md) are design definitions,
not calibrated PCIe/DMA results.

| Evidence | Scope |
| --- | --- |
| [AGILE vs BaM on scaled SC ’25 workloads (한국어)](agile_sc25_20261201/README.ko.md) | Published figure readings, simulated graph and DLRM comparisons, and cache-capacity controls |
| [Full simulator/emulator comparison](../readme_calibration.md) | Latest completed direct/device-code measurements; 98 comparison points and 19 core-operation checks |
| [Memory-resident comparison](../../gpu_emulator/docs/a100_memory_resident_20261014.md) | 47 direct/BaM port variants and 31 original native-framework cases |
| [SSD bandwidth/IOPS scaling](../../gpu_emulator/docs/a100_ssd_scaling_20261014.md) | 1/2/4/8x service rates; fixed latency and existing PCIe behavior |
| [Instruction/atomic probes](../a100_gaps_20261013.md) | Focused A100 calibration, including optional experimental models; not a new full validation |
| [Far-L2 atomic probes](../a100_far_l2_20261026.md) | Why BaM's contended hit path splits the A100's warps by L2 half (GPU 1, 2026-10-26); an experimental simulator model, off by default, that leaves the framework validation where it was |
| [Device-code baseline checks](device_code_baseline_20261022.md) | Builds, offline tests and bounded correctness runs; I/O architecture inputs are design-only |
| [Launch-latency check](launch_latency_20261026.md) | The A100 configs' launch latency is set to 0; device-code points rerun 2026-10-27 (framework kernel time 0.93 → 0.88), now the README's snapshot |
| [Core-operation probes](core_probes_20261027.md) | The README's older probes and its atomics checks again on the current model (2026-10-27) |
| [Group-fence fix](group_fence_20261102.md) | A fence that holds only its thread group now takes its time (2026-11-02); the workloads repeat cycle for cycle, the lone fences match the A100, the ITS scan falls to 0.86 |
| [Atomic units per operation](atomic_units_20261103.md) | The atomic units refitted without each launch's fixed time (hit 1.30, a reduction 2.1; 2026-11-03); kernel-time medians unchanged, the atomics checks 0.996 and 0.953 |
| [Store path and stack lines](storepath_20261130.md) | Every README point and check again on the A100 configs with the L1's store interval and the stack's lines (2026-11-30), now the README's snapshot; the groups within 0.01 of 11-03's, 15 of 19 checks within ±10 % |

The packaging cleanup changes paths, installation and data distribution.
It does not change timing parameters or replace the measured result baseline.
Small correctness fixtures are not representative large-workload performance
measurements. See each report for timing boundaries and coverage limits.

The release includes figures, test fixtures and selected measurement records.
The optional archive contains the remaining A100 records and can be restored
offline. The [artifact guide](../../artifacts/README.md) lists verification commands.

Run `python3 scripts/check_release.py` for offline packaging checks.
Hardware measurements and full simulator validation are separate, explicit runs.

[Distribution verification, 2026-10-22](distribution_20261022.md) records the
source packaging and build checks separately from research measurements.
