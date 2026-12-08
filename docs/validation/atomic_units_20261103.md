# Atomic units refitted per operation — 2026-11-03

The atomic units of 66d8a40 (`-gpgpu_atomic_cost_hit 1.25`, `_red 1.6`,
`_ret 2.9`, `_cas 5.8`) were fitted to `atomic_probe`'s whole launches.
The [core-operation probes](core_probes_20261027.md) found that those
launches carried the stock launch latency. This page compares the time of
one operation instead, refits the costs, and runs the validation again on
the refitted model. No GPU ran.

## Whole launches against the A100's events

- The A100's time of a cell is CUDA-event time around its launch. Its
  shortest launch (one warp, one lane, 128 reductions) takes 5.12 µs,
  about 7,200 cycles.
- The simulator's time is the kernel's `gpu_sim_cycle`. A kernel starts
  after 1,690 cycles (1.2 µs), fitted to the A100's kernel durations under
  Nsight Systems. Until 2026-10-26 the stock 5,000-cycle launch latency came
  on top, close to the A100's event floor by chance.
- The simulator runs 64 atomics a thread with one lane a warp and 16 with
  32 lanes; the A100 ran 128. The fixed time is a larger share of the
  simulator's launch, so a fit to whole launches lowers the costs.
- 66d8a40's sweep (`results/atomic_20261011/unit1`–`unit4`) started from a
  hit cost of 1.35 and a reduction cost of 2.1 and ended at 1.25 and 1.6.

Per operation, each side leaves out its fixed time:

- Simulator: the measured launch less the one-atomic warm-up launch that
  precedes it. Both have the start, the blocks' issue and the last atomics'
  drain.
- A100: the event time less the 5.12 µs floor.
- The m13 runs (launch latency 5,000) and the 2026-10-27 runs (0) give the
  same per-operation rates, within 2.1 % in each of 16 cells.

## The costs

**Hit (1.25 → 1.30).** On one word, one sector, one line and 8 or 32
adjacent lines, every atomic finds a line its unit keeps, so the units set
the rate: the simulator's rate is the busy units over the hit cost. Fitted
on 26 cells of at least 100 µs on the A100 (reductions and returning adds;
one lane at 1,024 and 6,912 warps, 32 lanes at 1,024):

| Hit cost | Mean error of the rate | Median absolute error |
| --- | ---: | ---: |
| 1.25 (66d8a40) | +4.2 % | 4.6 % |
| 1.30 | +0.3 % | 4.0 % |
| 1.35 | −3.5 % | 3.3 % |

- The refitted runs give +0.4 % and 3.9 % on the same cells.
- The A100 serves one word at 0.766 atomics a cycle (1.31 cycles each) and
  each slice of adjacent lines at 0.73 (1.36). One sector's eight words run
  8.7 times one word's rate, one line's four sectors with one lane a warp
  1.1 times. One cost cannot give all of them: those two cells run 7–9 %
  under the A100's rate, most adjacent-line cells 4–5 % over (32 lines with
  one lane at 6,912 warps 7–22 %).

**Another line (reduction 1.6 → 2.1; returning 2.9 and compare-and-swap 5.8
kept).** The 4,096-line target with 32 lanes, simulator / A100 rate an
operation with the refitted costs (two launch lengths each):

| Warps | Reductions | Returning adds | Compare-and-swap |
| ---: | ---: | ---: | ---: |
| 1,024 | 1.062 | 1.336 | 1.224 |
| 4,096 | 0.994 | 1.056 | 1.041 |
| 6,912 | 0.994 | 1.017 | 1.025 |

- At 6,912 warps the A100 is at its limit (at 4,096 within 5 %): 38.5
  reductions, 27.8 returning adds and 13.9 compare-and-swaps a cycle, or
  2.08, 2.88 and 5.75 cycles a slice over 80 slices. These are the costs.
- At 1,024 warps the A100 runs below its limit (31, 21 and 12 a cycle) and
  the simulator does not: it reaches the slice limit with fewer warps in
  flight. Costs that match 1,024 warps (a reduction 2.3, a returning atomic
  3.9, from the same runs scaled) cap the units at 35 and 21 a cycle, 9 and
  26 % under the A100's limit.

## The README's atomics checks

Simulator / A100 time an operation, 1,024 warps, reductions and returning
adds with one lane and 32 lanes, median of eight cells:

| Check | 2026-10-11 model | 66d8a40 | Refitted |
| --- | ---: | ---: | ---: |
| One word or line | 0.766 | 0.957 | 0.996 |
| 8–32 adjacent lines | 0.376 | 0.918 | 0.953 |

- Whole launches gave 0.959 and 0.926 for 66d8a40 without the launch
  latency (2026-10-27), 0.981 and 0.994 with it.
- One lane's returning adds on 32 lines run at 0.51 of the A100's rate in
  every model: the simulator's warp waits for its returning atomic before
  it issues the next.

## The 40 atomic conditions

The [instruction and atomic probes](../a100_gaps_20261013.md) rated the
experimental options `-gpgpu_atom_nonblocking 1` with
`-gpgpu_atomic_cost_load 1` or `1.5` on 40 conditions (BaM's page states and
32 adjacent lines; one lane and 32 lanes; ten operations; 1,024 warps), from
whole launches with the stock launch latency. Again per operation, on the
refitted model:

| Model | Median absolute error of the rate | Whole launches, 2026-10-14 |
| --- | ---: | ---: |
| Refitted, options off | 40.7 % | 38.0 % |
| Load cost 1 | 20.8 % | 16.5 % |
| Load cost 1.5 | 13.7 % | 12.1 % |

- The A100's per-operation rates take campaign step 3's 5.12 µs floor; the
  conditions' own campaign has no one-warp launch.
- Without the options a load beside an atomic on its line costs nothing:
  `red_ld`, `red_ldsec` and `red_ldline` run 1.4–2.5 times the A100's rate,
  the compare-and-swap loop on 32 lanes 2.4–2.5 times.
- The options stay off. With cost 1.5 the page states' loads with 32 lanes
  run at 0.80–0.86 of the A100's rate, the far-line load with one lane on
  32 lines at 0.55, and one lane's compare-and-swap on 32 lines at 0.62.

## Validation on the refitted model

- Main at af4e57b with the refitted canonical configs, rebuilt; CPU only.
- Direct: the 47 framework variants as `m13d_20261012` ran them (the
  retired runner's direct mode, its binary, the 108-SM config, the grid over
  106 SMs); the input bundles are byte-identical to m13's.
- BaM device code: the 47 variants as `simdev_launch0_20261027` (m12ns
  bundles, nvme fetch/post 900/1,700 ns); BaM's block at low load (five
  rows), the hit probe's one-warp cell, `queue_bench` with one lane and one
  warp; `its_probe`; the config probes (`sim_config_ubench.py`).

| Group | Points | Median, before → after | Relative MSE, before → after |
| --- | ---: | --- | --- |
| Frameworks direct, kernel time | 47 | 0.917 → 0.917 | 0.031 → 0.031 |
| Frameworks, BaM device code, kernel time | 47 | 0.878 → 0.878 | 0.042 → 0.043 |
| Frameworks direct, warm pass with host replay | 45 → 46 | 0.996 → 0.999 | 0.059 → 0.057 |
| Raw queues, low load, BaM device code | 4 | 1.030 → 1.018 | 0.004 → 0.004 |
| Cached hit, one warp | 1 | 0.769 → 0.769 | 0.054 → 0.054 |

"Before" is `validation_launch0_20261027`.

- **Direct:** all 47 pass. 32 repeat m13d kernel for kernel; they issue no
  atomic. PageRank repeats every kernel too; m13d's log lacked two kernels'
  statistics (the host-copy race fixed in fd27a01), so it now enters the
  host-replay group. The 14 variants with atomics change by −0.01 to +3.9 %
  (the dataframe query +3.6 and +3.9 %, groupby +2.3 %, join_gather +1.9 %,
  Louvain +1.1 %, the rest under 0.5 %).
- **Device code:** all 47 pass. In the warm pass (cache hits) 42 change by
  at most 1 %; kNN graph +4.5 %, the dataframe query +2.4 and +3.7 %,
  groupby −6.8 % (its cold pass reads once more). Cold passes that wait on
  the SSD move both ways (−16 to +6 %): 20 variants issue a different number
  of reads, as with the [launch-latency rerun](launch_latency_20261026.md).
- **Device rows:** the hit cell, `queue_bench` with one lane and the
  one-thread block repeat cycle for cycle; the 32-thread rows move by
  0.003 % or less. The 1,024-thread rows move by −2.3 % (ideal) and −1.6 %
  (Optane): the ideal row rings 1,417 submission doorbells instead of 1,192.
- **Probes:** `its_probe` changes only its scan lines with atomics: a fence
  before each atomic 984.6 → 985.1 cycles a lane (0.860 → 0.861). The config
  probes repeat 2026-11-02's values line for line.
- The README's panel (b) keeps 15 of 19 checks within ±10 %; outside are
  the cached hit (0.769), the ITS scan (0.861), the divergent merge (0.875)
  and the FP64 reductions (0.894).
- The backend points (`m13ns_20261012`, BaM's path as backend steps) were not
  rerun; the README does not use them.

## Data

- [`refit.json`](../data/atomic_units_20261103/refit.json) and
  [`refit.md`](../data/atomic_units_20261103/refit.md): every cell's rates
  (A100, 66d8a40, refitted), the cost scans, the saturation runs and the 40
  conditions; [`execution_sources`](../data/atomic_units_20261103/execution_sources/)
  has the run scripts and every probe's command line.
- `gpu_emulator/docs/data/a100_20261009`: `atomic_sim/*_per_op.json`
  (per-operation rates of the 2026-10-11 model, 66d8a40 and the refit),
  `validation_atomfit_20261103/`, `bam_device/bam_device_20261103.json` and
  `bam_device_tables_20261103.md`, `component_ratios_20261103.json` and
  `design_gaps_tables_20261103.md`, `its/its_sim_20261103.txt`.
- Runs: `gpu_emulator/results/atomfit_20261103` and
  `simdev_atomfit_20261103`, `benchmarks/results/*/gids/*_atomfit_20261103`
  in the `atomfit` worktree (not tracked). Probe binaries: `atomic_probe`
  from 66d8a40's source (sha256 ba611db8…) and gap3's (15c850c3…).

## Reproduce

From `gpu_emulator`, with `SIM` the rebuilt `gpgpu-sim` directory, `CFG`
the canonical `a100_hbm2e_full_40ch` config and `RUN` a run directory; every
run sets `CUDA_VISIBLE_DEVICES=`:

```bash
bash ../AccelSim2-GIDS/gids/ubench/run_sim_probe.sh SIM CFG RUN/cells/lines8_l32 -- \
  ATOMIC_PROBE --targets=lines8 --ops=red,add,cas --lanes=32 --warps=1024 --iters=16 \
  --out=RUN/cells/lines8_l32/atomic.jsonl
python3 a100/analyze_atomic.py RUN/cells=refit --per-op
python3 a100/analyze_atomic_refit.py --m13 M13_RUN --base BASE_RUN --run RUN \
  --json ../docs/data/atomic_units_20261103/refit.json --md ../docs/data/atomic_units_20261103/refit.md \
  --export docs/data/a100_20261009/atomic_sim
python3 a100/run_simdev_frameworks.py --label simdev_atomfit_20261103 --build SIM --config CFG \
  --opts "-gpgpu_nvme_fetch_ns 900;-gpgpu_nvme_post_ns 1700" --jobs 12
python3 a100/analyze_validation.py --sim-label atomfit_20261103 --sim-label-bam m13ns_20261012 \
  --counters off --device-label simdev_atomfit_20261103 --device-dir atomfit_20261103/dev \
  --block-label m13_20261012 --snapshot --snapshot-name validation_atomfit_20261103
python3 a100/analyze_bam_device.py --fw-label simdev_atomfit_20261103 \
  --final results/atomfit_20261103/dev --write --name bam_device_20261103.json \
  --tables bam_device_tables_20261103.md
python3 a100/analyze_design_gaps.py --json docs/data/a100_20261009/component_ratios_20261103.json \
  --md docs/data/a100_20261009/design_gaps_tables_20261103.md
python3 ../docs/scripts/render_readme_comparison.py
```

- `ATOMIC_PROBE` is `make BUILD=build/sim build/sim/simprobe/atomic_probe` at
  66d8a40; the other cells, the miss-cost sweep (`miss/`, costs scaled by
  1.0–1.45), the saturation runs (`sat/`) and the 40 conditions (`gap/`,
  gap3's binary) are in `execution_sources`.
- `M13_RUN` and `BASE_RUN` are the 2026-10-11 runs
  (`results/atomic_20261011/{m13,base}` in the main checkout).
- The direct runs are `benchmarks/bam/run_gids.py --execution legacy --modes
  direct --binary benchmarks/build_validation/gids/bam_workloads
  --gpgpusim-config CFG --grid-sms 106 --gpgpu-build SIM --label
  atomfit_20261103` from the repository root (`launch_direct.sh`).
- The device rows, `its_probe` and the config probes are `run_dev.sh`; the
  ITS file is the run's `ITS` lines.
- `analyze_validation.py` reads the A100 references and m13's backend runs
  under `benchmarks/results` and `gpu_emulator/results/a100_20261009`.
