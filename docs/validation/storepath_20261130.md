# Validation on the A100 store path and stack lines — 2026-11-30

5954866f added three lines to the canonical A100 configs: store sectors leave
the L1 for the L2 one every 2.05 cycles (`-gpgpu_l1_store_interval`), an L1
invalidation keeps the stack lines the SM's own stores wrote
(`-gpgpu_cctl_ivall_keep_local 1`), and an SM's stack lines use all four L1
sets (`-gpgpu_local_mem_map 0`)
([model change](../simulator_model_changes.md#stores-to-the-l2-and-the-stack),
[measurement and calibration](../data/gpu2_stack_probe_20261127/REPORT.ko.md)).
The store interval applies to every kernel that stores, so every point and
check of the README's validation ran again on that model. No GPU ran.

## Setup

- Main at 5954866f, rebuilt; CPU only, on two CPUs of one host, at most two
  simulations at a time.
- As the [2026-11-03 snapshot](atomic_units_20261103.md): the same binaries
  (their PTX equals the PTX that run executed), the m12ns input bundles (byte
  for byte, checked before the device-code runs), the same options and
  arguments ([run scripts](../data/validation_storepath_20261130/execution_sources/)).
- Direct: the 47 framework variants (`run_gids.py`, legacy direct mode, the
  grid over 106 SMs). BaM device code: the 47 variants
  (`run_simdev_frameworks.py`, nvme fetch/post 900/1,700 ns), BaM's block at
  low load, the hit probe's one-warp cell, `queue_bench` with one lane and one
  warp. Probes: `its_probe`, the config probes, `atomic_probe`'s contended
  cells.
- Since 0a8e159 (the 11-03 model) the simulator also took ccb0eb33, 5310a548
  and 9f02b24f (recorded as leaving results unchanged), cc12edca (options off
  by default) and 880604ad (host copies of 4 GiB or more). The differences
  below are therefore mostly, not provably only, the three new lines.

## The README's groups

| Group | Points | Median, 11-03 → 11-30 | Relative MSE, 11-03 → 11-30 |
| --- | ---: | --- | --- |
| Frameworks direct, kernel time | 47 | 0.917 → 0.918 | 0.031 → 0.029 |
| Frameworks, BaM device code, kernel time | 47 | 0.878 → 0.875 | 0.043 → 0.045 |
| Raw queues, low load, BaM device code | 4 | 1.017 → 1.014 | 0.0039 → 0.0035 |
| Frameworks direct, warm pass with host replay | 46 | 0.999 → 0.999 | 0.058 → 0.057 |
| Frameworks, BaM device code, warm pass with host replay | 45 | 0.832 → 0.837 | 0.052 → 0.051 |
| Cached hit, one warp | 1 | 0.769 → 0.769 | 0.054 → 0.054 |

- **Direct:** 42 of 47 variants' kernel time moves by less than 1 %. The
  largest moves: the kNN graph 1.258 → 1.117, sort/gather 0.701 → 0.743,
  rolling 0.926 → 0.962, groupby 0.860 → 0.874.
- **Device code:** 29 of 47 move by less than 1 %; IVF-PQ 0.986 → 1.083,
  nearest linestring 1.244 → 1.347, rolling 0.950 → 0.873, sort/gather
  0.424 → 0.449.
- **Device rows:** the hit cell +0.00 %, BaM's block −0.70 to +1.15 % (1,024
  threads; 1 and 32 threads ≤ 0.05 %), `queue_bench` +0.01 and +0.11 %.
- None of these workloads has the store-bound all-hit loop of BaM's `cache`,
  whose pass at 1 M threads went from 0.34 to 0.96 of the A100's time with
  the same change.

## The core-operation checks

- The config probes (L2, TLB, fences, acquire) repeat 2026-11-02's values
  line for line; `its_probe`'s lines equal 2026-11-03's.
- Atomics per operation: one word or line 0.996 → 0.996, 8–32 adjacent lines
  0.953 → 0.953.
- With their kernels' direct runs, the FP64 reductions move 0.894 → 0.898 and
  the divergent merge loop 0.875 → 0.877.
- 15 of 19 checks stay within ±10 %; outside are the cached hit (0.769), the
  ITS scan (0.861), the divergent merge (0.877) and the FP64 reductions
  (0.898).

## Six runs printed two launches as one block

- One direct run (PCA) and five device-code runs (kNN brute force, DBSCAN,
  DALI resize, PIP join, partitioned query) printed two kernel launches in one
  statistics block (`kernel_launch_uid = 1 2`). GPGPU-Sim prints a kernel's
  statistics at the host thread's next request; with two simulations (a host
  and a simulation thread each) on two CPUs the host thread sometimes asked
  before the simulation thread had flagged the finished kernel.
- The block holds both launches' cycles. The direct analysis splits passes by
  launch number, but the device-code analysis lost cycles (DALI resize
  0.809 → 0.191) and host replay needs each launch's block.
- The six ran again one at a time (`fix.sh`); every kernel printed its own
  block, the kernel counts equal 11-03's, and PCA's cycles equal its first
  run's. The first runs are kept apart from the snapshot's inputs.

## Data

- `gpu_emulator/docs/data/a100_20261009`: `validation_storepath_20261130/`
  (the points), `bam_device/bam_device_20261130.json` and
  `bam_device_tables_20261130.md`, `atomic_sim/storepath_20261130_per_op.json`,
  `its/its_sim_20261130.txt`, `sim_config/storepath_full_40ch/` and
  `sim_config_ubench_20261130.md`, `component_ratios_20261130.json` and
  `design_gaps_tables_20261130.md`.
- [Execution sources](../data/validation_storepath_20261130/execution_sources/):
  the run chain, the reruns, the timeline (`chain.log`), the build record and
  the bundle check.
- Runs (not tracked): `gpu_emulator/results/valid_storepath_20261130` and
  `simdev_valid_storepath_20261130`,
  `benchmarks/results/*/gids/*_valid_storepath_20261130`.

## Reproduce

From `gpu_emulator`, after `chain.sh` and `fix.sh`:

```bash
python3 a100/analyze_validation.py --sim-label valid_storepath_20261130 --sim-label-bam m13ns_20261012 \
  --counters off --device-label simdev_valid_storepath_20261130 --device-dir valid_storepath_20261130/dev \
  --block-label m13_20261012 --snapshot --snapshot-name validation_storepath_20261130
python3 a100/analyze_bam_device.py --fw-label simdev_valid_storepath_20261130 \
  --final results/valid_storepath_20261130/dev --write --name bam_device_20261130.json \
  --tables bam_device_tables_20261130.md
python3 a100/analyze_atomic.py results/valid_storepath_20261130/cells=storepath_20261130_per_op --per-op \
  --export docs/data/a100_20261009/atomic_sim
python3 a100/analyze_design_gaps.py --json docs/data/a100_20261009/component_ratios_20261130.json \
  --md docs/data/a100_20261009/design_gaps_tables_20261130.md
python3 ../docs/scripts/render_readme_comparison.py
```

The ITS lines are `grep '^ITS'` of the run's `stdout.log`; the config probes'
archive is `sim_config_ubench.py --report --archive`.
