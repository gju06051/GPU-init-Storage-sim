# Launch-latency check — 2026-10-26

The A100 configs kept SM80_A100's `-gpgpu_kernel_launch_latency 5000`.
The A100 start cost, `-gpgpu_kernel_start_latency 1690`, was fitted with
that option zeroed, as the legacy GIDS runner sets it. Device-code runners
copy the config unchanged, so each of their kernels took 5,000 cycles
(3.5 µs) too long. This includes the published device-code points
(`validation_m13d_20261012`). The A100 configs now set the option to 0.
This page checks the change on nine short framework variants, then reruns
every BaM device-code point of that snapshot. No GPU ran.

## Runs

- Tree 596cc29 with the corrected configs; the simulator and
  `simdev/bam_workloads` were rebuilt. The binary's PTX and the nine input
  bundles are identical to those of the m13 runs.
- `benchmarks/bam/run_gids.py` (device code) with the m13 settings: 4 KiB
  pages, a 64 MiB cache, 16 queues of 1,024, blocks of 128, the grid over 106
  SMs, the Optane profile, and 900 ns fetch and 1,700 ns completion turnaround.
- Each variant ran three times: BaM with the previous config (control), BaM
  with the corrected config, and direct with the corrected config.

## Results

| Variant | Kernels | Mean change per kernel (cycles) | Device-code ratio | Control / direct vs m13 |
| --- | ---: | ---: | --- | --- |
| 06 online | 38 | −4,997 | 1.36 → 0.86 | same / same |
| 06 replay | 4 | −6,040 | 1.06 → 0.86 | same / same |
| 07 fixture | 4 | −4,999 | 0.95 → 0.92 | same / same |
| 09 groupby | 16 | −6,662 | 1.02 → 0.86 | same / same |
| 14 csv_decode | 10 | −4,857 | 0.85 → 0.75 | same / same |
| 15 bfs | 12 | −4,675 | 0.95 → 0.85 | same / same |
| 16 components | 11 | −2,828 | 0.80 → 0.75 | same / same |
| 17 louvain | 4 | −8,602 | 1.06 → 0.90 | same / same |
| 21 grid_join | 8 | −4,811 | 0.85 → 0.83 | same / same |

The ratio is the published kernels-only point (A100 Nsight Systems, both
passes) with the run's cycle change applied. All 27 runs pass their bundles'
output checks.

- **Control:** all nine BaM runs with the previous config repeat m13's
  kernel cycles exactly. The tree's default timing and the public runner
  reproduce the snapshot.
- **Direct:** all nine direct runs repeat the legacy runner's m13 cycles
  exactly. The direct points need no rerun.
- **Device code:** 58 of 107 kernels change by exactly −5,000 cycles and 89
  by −5,000 ± 130. Kernels that wait on the SSD in the cold pass move
  further, in both directions. The earlier start changes how concurrent
  warps' SSD requests overlap or race on one page:
  - In 09 groupby, the first aggregation issues the same 266 reads in 80
    doorbell batches instead of 84: −38,363 cycles.
  - In 17 louvain, the first kernel issues 65 reads instead of 66: −19,545
    cycles.
  - In 16 components, the second kernel issues 66 reads instead of 65:
    +18,147 cycles.

## Rerun of the device-code points — 2026-10-27

The snapshot's BaM device-code points ran again with the corrected config.
These are the 47 framework variants, BaM's block at low load (four rows) and
the cached-hit probe's one-warp cell. The tree was a785d0c; its far-L2 options
default to off. The rebuilt binaries' PTX and all inputs equal m13's. The
config differs from m13's only in the launch line.

| BaM device-code group | Points | Median, m13 → rerun | Relative MSE, m13 → rerun |
| --- | ---: | --- | --- |
| Frameworks, kernel time | 47 | 0.928 → 0.878 | 0.039 → 0.042 |
| Frameworks, warm pass | 47 | 0.808 → 0.705 | 0.091 → 0.126 |
| Frameworks, cold pass with host replay | 45 | 0.956 → 0.931 | 0.038 → 0.039 |
| Frameworks, warm pass with host replay | 45 | 0.894 → 0.847 | 0.051 → 0.051 |
| Block, low load | 4 | 1.019 → 1.030 | 0.003 → 0.004 |
| Cached hit, one warp | 1 | 0.774 → 0.769 | 0.051 → 0.054 |

The groups are `analyze_validation.py`'s groups for BaM's own code. Medians
are simulator / A100. The m13 values are recomputed from m13's runs and equal
the snapshot's.

- All 47 variants pass their output checks and launch the same kernels as m13.
  The nine variants of the check above repeat it cycle for cycle.
- Of 907 kernels, 218 change by exactly −5,000 cycles and 635 by −5,000 ± 130.
  Twenty variants issue between 3 fewer and 11 more reads.
- Short variants with many kernels move most. Kernel time falls 37 % in
  06 online and 18 % in pagerank (400 kernels). The median variant falls 3.2 %,
  and long ones barely move (28 jaccard: +0.06 %). Five variants get slower,
  by at most 4.5 % (24 resize_normalize).
- 46 of the 47 framework kernel-time points now fall below the A100, against
  35 before. 19 lie within ±10 % of it, against 25 before.
- Block rows:
  - The two 32-thread rows change by −5,000 ± 11 cycles.
  - The two 1,024-thread rows move +2.8 % (ideal SSD) and −4.5 % (Optane).
    The same reads go out in more, smaller doorbell batches. For the Optane
    row, doorbells go from 1,034 to 1,191, and the mean service time falls
    from 55.8 to 44.5 µs.
  - The same build with m13's config repeats m13's cycles exactly for both
    1,024-thread rows. The start shift alone moves them.
- The cached-hit probe's three kernels change by −5,019, −5,000 and −5,000
  cycles.
- The other rows of `analyze_bam_device.py` ran on the same build:
  queue_bench with one lane and with one warp, and BaM's block with one thread.
  Their kernels change by −5,000, −5,004 and −5,001 cycles. queue_bench's
  phases are timed inside the kernel and do not change.

## Consequence

- Since 2026-10-27 the README, the
  [calibration snapshot](../readme_calibration.md) and
  `validation_launch0_20261027` use the rerun. `validation_m13d_20261012`
  keeps m13's points, and
  [`rerun.json`](../data/launch_latency_20261026/rerun.json) holds both.
- Without the extra launch, BaM's own device code runs faster on the simulator
  than on the A100 in 46 of 47 framework variants.
- `atomic_probe` times each measured launch by its `gpu_sim_cycle`, so the
  README's two atomics checks carried the extra launch too. The
  [core-operation probes](core_probes_20261027.md) page reruns them.
  queue_bench, its_probe and the config probes time inside the kernel. The
  FP64 and Jaccard checks run direct code.
- The experimental atomic conditions of the
  [instruction and atomic probes](../a100_gaps_20261013.md) were timed the
  same way. They have not been rerun.
- Direct points, raw-queue points and A100 measurements are unaffected. The
  raw-queue points' runner already zeroed the option.

## Reproduce

Per case, from the repository root, with the m13 runs under `M13_TREE`:

```bash
python3 benchmarks/bam/run_gids.py 06_cugraph_sample_gather --variants replay,online \
  --modes bam,direct --label launch0_20261026
python3 benchmarks/bam/run_gids.py 06_cugraph_sample_gather --variants replay,online \
  --modes bam --gpgpusim-config PREVIOUS_CONFIG --label launch5000_20261026
python3 gpu_emulator/a100/analyze_launch_check.py --m13-root M13_TREE \
  --json docs/data/launch_latency_20261026/check.json
```

`PREVIOUS_CONFIG` is `a100_hbm2e_full_40ch.gpgpusim.config` as of 596cc29.
[`check.json`](../data/launch_latency_20261026/check.json) holds each
kernel's change.

For the rerun, `SIM_BUILD` is the rebuilt simulator's `gpgpu-sim` build
directory and `CFG` the corrected A100 config. The framework variants run
from `gpu_emulator`:

```bash
python3 a100/run_simdev_frameworks.py --label simdev_launch0_20261027 --build SIM_BUILD \
  --config CFG --opts "-gpgpu_nvme_fetch_ns 900;-gpgpu_nvme_post_ns 1700" --jobs 12
```

The block and hit rows run from the repository root, with `OUT` set to
`gpu_emulator/results/launch0_20261027/dev`. Shown here are the 1,024-thread
Optane row and the hit row:

```bash
GPU_UBENCH_SSD_PROFILE=optane GPU_UBENCH_SSD_DATA=pattern GPU_UBENCH_SSD_QUEUES=1024 \
  bash AccelSim2-GIDS/gids/ubench/run_sim_probe.sh SIM_BUILD CFG OUT/blk512_optane_t1024_r16 \
  -o "-gpgpu_nvme_fetch_ns 900;-gpgpu_nvme_post_ns 1700" -- gpu_emulator/build/sim/simbam/block \
  --threads=1024 --page_size=512 --num_blks=2097152 --num_queues=128 --queue_depth=1024 \
  --random=true --n_ctrls=1 --blk_size=64 --reqs=16 --pages=1024 --gpu=0
mkdir -p OUT/hit/out
GPU_UBENCH_SSD_PROFILE=optane GPU_UBENCH_SSD_QUEUES=1024 \
  bash AccelSim2-GIDS/gids/ubench/run_sim_probe.sh SIM_BUILD CFG OUT/hit \
  -o "-gpgpu_nvme_fetch_ns 900;-gpgpu_nvme_post_ns 1700" -- benchmarks/build_simdev/simdev/bam_workloads \
  --bundle=HIT_BUNDLE --out=OUT/hit/out --mode=bam --passes=2 --page=4096 --cache=67108864 \
  --queues=16 --qdepth=1024 --block=128
```

- The ideal rows set `GPU_UBENCH_SSD_PROFILE=ideal GPU_UBENCH_SSD_DATA=none`.
- The 32-thread rows pass `--threads=32 --blk_size=32 --pages=32`.
- `HIT_BUNDLE` is the hit probe's `bundle_chase_p1_w1`, from its
  `v108calibns_20261011` run.
- The control runs the two 1,024-thread rows with `PREVIOUS_CONFIG` into
  `gpu_emulator/results/launch0_20261027/control5000`.
- The one-thread row passes `--threads=1 --blk_size=1 --pages=32`.
- queue_bench's rows `qb_lane1` and `qb_warp1q32` run
  `gpu_emulator/build/sim/simqb/queue_bench --ssd=custom --lat-ns=0 --miops=0
  --ps-per-byte=0 --io=4096 --path=raw --data=none --verify=0 --emu-sms=6
  --reqs=8` with `--threads=1` and `--threads=32`.

Then:

```bash
python3 gpu_emulator/a100/analyze_launch_rerun.py --m13-root M13_TREE \
  --json docs/data/launch_latency_20261026/rerun.json
```

[`rerun.json`](../data/launch_latency_20261026/rerun.json) holds each
variant's kernel changes, the block and hit rows, and the points before and
after. The snapshot and BaM's device-code tables come from `gpu_emulator`:

```bash
python3 a100/analyze_validation.py --sim-label m13d_20261012 --sim-label-bam m13ns_20261012 \
  --counters off --device-label simdev_launch0_20261027 --device-dir launch0_20261027/dev \
  --block-label m13_20261012 --snapshot --snapshot-name validation_launch0_20261027
python3 a100/analyze_bam_device.py --fw-label simdev_launch0_20261027 \
  --final results/launch0_20261027/dev --write --name bam_device_20261027.json \
  --tables bam_device_tables_20261027.md
```

The direct, backend and A100 points of `validation_launch0_20261027` are
those of `validation_m13d_20261012`. Regenerated, m13's snapshot repeats its
published points up to list order and the last digits of float sums.
