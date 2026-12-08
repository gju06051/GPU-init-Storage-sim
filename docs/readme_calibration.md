# A100 calibration results and figure provenance

The [README calibration figure](figures/readme_comparison.svg) compares
simulator timings with A100 measurements across 98 workload pairs (panel a)
and 19 core-operation checks (panel b). Panel (c) evaluates the A100 SSD
emulator against BaM measurements with physical SSDs.
[The generated snapshot](data/readme_comparison.json) records the plotted
values, source rows, group statistics and SHA-256 hashes of its inputs.

## Full benchmark simulator/emulator comparison

Panel (a) plots 98 benchmark pairs with A100 emulator time on the
x axis and simulator time on the y axis, both in µs on logarithmic scales.
The dark diagonal is equal time; the light lines show 4× and ¼×.
Points below the diagonal indicate underestimated execution time.

| Figure group | Points |
| --- | ---: |
| Frameworks, direct | 47 |
| Frameworks, BaM device code | 47 |
| Raw queues, low load, BaM device code | 4 |

Across 47 framework variants, direct execution has a median
simulator/reference time ratio of **0.92** and relative MSE of **0.029**.
BaM device-code execution has a median ratio of **0.87** and relative MSE
of **0.045**. Low-load device-code queues have a median ratio of **1.01**
and relative MSE of **0.004**.

Each point retains its comparison group and source row in the generated
JSON. Selection uses an explicit allowlist of direct/device-code source
groups, not benchmark names. BaM suite simulator timings are not included
in this device-code evaluation. The suite remains available for execution
and its A100 emulator measurements remain in the hardware reports.
For the 46 direct-mode warm passes with recorded host launch and synchronization
gaps, the median simulator/A100 time ratio is **1.00** and relative MSE is
**0.057**. Panel (a) shows kernel timing; the warm-pass results are in the
`frameworks, direct, warm pass (host replay)` group. [Paired measurements](../gpu_emulator/docs/data/a100_20261009/validation_storepath_20261130/points.json)

## BaM raw artifact reference

Panel (c) compares the emulator with ten timed cases from BaM's published
A100 physical-SSD logs. Each ratio divides emulator time by the physical-SSD
reference time. The artifact's upstream BaM (commit `72e11cb7`) gives a relative
MSE of **0.012**. The BaM copy used in GPU-init-Storage-sim gives **0.028**. Both builds
enable the artifact's statistics counters. All accesses in the two warm
passes hit BaM's cache, so their timings measure GPU-side work.

| Artifact case | Physical-SSD reference (ms) | Emulator ratio, upstream BaM | Emulator ratio, GPU-init-Storage-sim's BaM copy |
| --- | ---: | ---: | ---: |
| Raw queue, 512 B, 1 Optane | 53.5 | 1.00 | 1.00 |
| Raw queue, 4 KiB, 1 Samsung | 328 | 1.00 | 1.00 |
| Raw queue, 4 KiB, 2 Samsung | 172 | 0.96 | 0.96 |
| Array, 1 M threads, 1 Optane | 3.57 | 1.19 | 1.19 |
| Cache, first iteration | 21.4 | 1.05 | 1.05 |
| Pattern, first pass | 84.1 | 1.05 | 1.05 |
| Array, 128 M threads, 1 Samsung | 525 | 1.00 | 1.03 |
| Array, 128 M threads, 2 Samsung | 385 | 0.98 | 1.03 |
| Cache, warm iteration | 0.738 | 1.11 | 1.05 |
| Pattern, warm pass | 1.348 | 1.26 | 1.48 |

The emulator runs both BaM versions with the `sum` latency model and unloaded
latency of 11 µs for Optane and 70 µs for Samsung. Each case is the median of
nine runs over three sessions. The Samsung latency is fitted to the two
128 M-thread array cases, so those rows are calibration checks. The aggregate
scores cover the ten artifact cases and exclude public-graph workloads.

## Timing boundaries and error metrics

Simulator and A100 emulator comparisons use the same workload geometry,
with BaM statistics counters disabled. The simulator has 108 SMs at
1,410 MHz. The reference is an A100 80GB PCIe; BaM runs reserve two SMs for
the emulator. The framework grid cap is 424 blocks (`--grid-sms 106`) on
both paths.

Framework kernel times sum matching kernels using A100 Nsight Systems
boundaries. Raw-queue references use the timed run. Kernel-only simulation
omits host launch and synchronization gaps. Host replay adds a measured
host timeline; its results describe GPU execution with recorded host gaps.

The **median simulator/reference ratio** describes the direction and size
of typical timing bias. A ratio below one indicates underestimated time.
**Relative MSE** is dimensionless, with equal weight per case/pass:

```text
relative MSE = mean((simulator_time / reference_time - 1)^2)
```

For example, a 20% relative timing error contributes 0.04 to this mean.
Relative MSE is neither RMSE nor percentage error. Repeated measurements
do not count as additional cases. The artifact/emulator score uses the
same formula with artifact time as reference and emulator time as the
observation.

Results are grouped by workload and execution mode to expose differences
between direct execution and BaM device code. The JSON's
`r_log` is Pearson correlation of log-transformed times, rather than raw-time
Pearson correlation or an absolute-error score. Further timing-boundary and
host-replay details are in the [timing model](timing_model.md).

## Core-operation calibration

Panel (b) compares 19 simulator/A100 ratios for L2 near/far hits and
capacity, TLB levels and page walks, fences/acquire, contended atomics, FP64
reductions, BaM queue/cache probes and ITS divergence. **15 of 19 ratios
fall within ±10%**. The ratios outside that band are the cached-hit probe
(**0.769×**), the ITS scan with a fence before each atomic (**0.861×**),
divergent merge loop (**0.877×**) and FP64 reductions (**0.898×**). BaM
queue/cache probes execute the device code.

The config probes (L2, TLB, fences, acquire) and the atomics checks ran again
on 2026-10-27 on the current model, without the stock launch latency
([core-operation probes](validation/core_probes_20261027.md)). The probes
that run fences ran again on 2026-11-02 with the group-fence fix: a fence that
holds only its thread group now puts the group to sleep
([group-fence fix](validation/group_fence_20261102.md)). The lone `.sys` fence
moves from 0.007× to 1.000×, the ITS scan from 1.014× to 0.860×. On
2026-11-03 the atomic units were refitted per operation, without each
launch's fixed time ([atomic units](validation/atomic_units_20261103.md)):
the atomics checks move from 0.959× and 0.926× to 0.996× and 0.953×, the
ITS scan to 0.861×, and the config probes repeat 2026-11-02's values. On
2026-11-30 every check ran again on the A100 configs with the store path and
stack lines ([rerun](validation/storepath_20261130.md)): the config probes,
the ITS lines and the atomics checks repeat their values, the FP64
reductions and the divergent merge loop move with their kernels' direct runs
(0.894× → 0.898×, 0.875× → 0.877×). The other checks come from the snapshot's
runs.

Probe units and measured A100 values remain in the generated snapshot when
available; aggregate probes retain their source median ratio. The ±10% band
is a visual guide, not a claim that every core operation falls within it.

The [instruction and atomic probes](a100_gaps_20261013.md) evaluate optional
timing extensions that are disabled by default. Their error statistics apply
to those probes and settings; workload validation uses the configuration
described above.

## Sources and reproduction

The workload dataset is `validation_storepath_20261130`: the direct and BaM
device-code points rerun on 2026-11-30 on the A100 configs with the store
path and stack lines ([rerun](validation/storepath_20261130.md); before that
the [atomic units](validation/atomic_units_20261103.md) of 2026-11-03), the
backend points of `validation_m13d_20261012`. The artifact-command emulator
measurements are from 2026-10-11. Source paths and hashes in the generated
JSON identify the exact data used.

| Evidence | Source |
| --- | --- |
| BaM physical-SSD measurements | [Original logs](../AccelSim2-GIDS/gids/calibration/artifact_logs/bam_asplosaoe/), [parsed reference](data/bam_artifact_references_20260916.json) |
| Emulator with repository BaM | [Artifact-command timings](../gpu_emulator/docs/data/a100_20261009/bam_sum_emu20261011/rows.jsonl) |
| Emulator with artifact BaM | [Upstream BaM timings](../gpu_emulator/docs/data/a100_20261009/artifact_upstream_sum_emu20261011/rows.jsonl) |
| Simulator/emulator workloads | [Paired measurements](../gpu_emulator/docs/data/a100_20261009/validation_storepath_20261130/points.json) |
| Core-operation probes | [Component ratios](../gpu_emulator/docs/data/a100_20261009/component_ratios_20261130.json) |

From the repository root, with Python 3 and Matplotlib. Reproduction uses
tracked measurements and requires no GPU or simulator run:

```bash
python3 docs/scripts/render_readme_comparison.py
python3 docs/scripts/render_readme_comparison.py --check
python3 -m pytest docs/scripts -q
```
