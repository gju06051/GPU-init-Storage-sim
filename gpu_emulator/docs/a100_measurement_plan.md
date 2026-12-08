# A100 measurement guide

The measurement target is the A100 80GB PCIe. Use the existing A100 runners
and select an idle allocated GPU; recorded runs capture its UUID, clock,
MIG mode, command, binary hash and output checks.

## Completed evidence

| Measurement | Report |
| --- | --- |
| Queue/cache protocol, atomics, TLB/L2 and profiling | [A100 campaign](a100_results_20261009.md) |
| Framework time decomposition | [Breakdown](a100_breakdown_20261010.md) |
| Direct device-memory and original native libraries | [Resident-memory results](a100_memory_resident_20261014.md) |
| SSD bandwidth and IOPS factors, fixed latency | [SSD scaling](a100_ssd_scaling_20261014.md) |
| Simulator comparison and core-operation calibration | [Final calibration](../../docs/readme_calibration.md) |
| Warp tails, atomic-line loads and PTX costs | [Focused probes](../../docs/a100_gaps_20261013.md) |

## Measurement boundaries

Build for `sm_80`. Compare equal input work, launch geometry, cache state and
BaM statistics-counter settings. Preserve unloaded SSD latency while varying
bandwidth/IOPS. Record actual integer-rounded service rates. The emulator
has no physical SSD payload transfer; its GPU-side result is not a measured
PCIe throughput curve.

Collect unprofiled timing separately from Nsight Compute/Systems counters.
Report native library API time separately from port kernel or event time.
For contended kernels, retain warp distributions and whole-kernel duration;
an average warp can hide a slow tail. Subtract the emulator's idle contribution
only when the profiling method supports it.

## Tools

[Execution guide](../a100/README.md), [profiling guide](../profiling/README.md),
`a100/campaign.sh`, `a100/run_memory_resident.py`, `a100/run_ssd_scaling.py`,
`a100/gap_probes_a100.sh` and `a100/gap_calibrate_sim.sh`.

No new full validation or scaled-input campaign has been run for the README
refresh. Existing data are sufficient to regenerate its figures offline.
