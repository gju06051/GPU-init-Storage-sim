# Calibration residuals: atomics, host time, load scheduling, ITS (2026-10-12)

The [October 13–14 follow-up](a100_gaps_20261013.md) investigates contended
hit tails, loads beside atomics, and PTX instruction costs with experimental
options. Its whole validation is deferred; the published results here and
the canonical configs are unchanged. The atomic units' costs below were
refitted per operation on 2026-11-03
([atomic units](validation/atomic_units_20261103.md)); this page keeps the
2026-10-12 values.

The four gaps the 2026-10-11 round left between the simulator and the A100
(calibration gaps), what each came from and
what the simulator does now. A100: GPU 2 of the shared A100 80GB PCIe; the
simulator on the 108-SM A100 config; BaM's statistics counters off on both
sides.

| Gap | Cause | Change (option) | Effect (A100 = 1) |
| --- | --- | --- | --- |
| Atomics on few lines | GPGPU-Sim performs a line's atomics at its L2 sub-partition, one a cycle, and spreads adjacent lines over sub-partitions; an A100 slice takes 1.25–2.9 cycles an atomic and holds 512 bytes of adjacent lines | 80 atomic units over 512-byte chunks (`-gpgpu_atomic_units`) | `atomic_probe`: 8–32 adjacent lines 2.8–3.6 → 0.99–1.07; the dataframe query's `q1_aggregate` 0.43/0.61 → 0.98/1.16, `groupby_agg` 0.63 → 1.08 (kernel time) |
| Host time | the simulator times kernels, the A100's pass also waits for the host: launches, copies, its `cudaEventQuery` polls | the A100's host timeline of each pass replayed with the simulator's kernels (`a100/host_replay.py`) | pass time without storage 0.70 → 1.00 (warm pass), BaM's multi-kernel programs 0.19 → 0.63 |
| FP64 reductions 2× | PTX interleaves an unrolled loop's loads with the adds that use them; ptxas issues the loads first; GPGPU-Sim issues in order | list scheduling of each straight run at load time, within ptxas's register window (`-gpgpu_ptx_hoist_mem`, `-gpgpu_ptx_hoist_regs 8`) | the FP64 reductions 1.9–2.9 → 0.98–1.17 (kernel time) |
| ITS residuals | a fence held every thread group of its warp; `YIELD` sits after a spinning loop's first load | a fence holds its group (`-gpgpu_its_group_fence`); the yield placement stays an experiment (`-gpgpu_its_yield_load`) | `scan` with fences 1.27 → 1.01 |

## 1. Atomics on few lines

`atomic_probe` (gpu_emulator/src/atomic_probe.cu) on the A100 (campaign step
3, 128 atomics a thread) and in the simulator (`build/sim/simprobe/atomic_probe`,
64 a thread for one lane a warp, 16 for 32 lanes), ops per SM cycle over the
GPU at 1,024 warps
([`analyze_atomic.py`](../gpu_emulator/a100/analyze_atomic.py);
[data](../gpu_emulator/docs/data/a100_20261009/atomic_sim/)):

| Target, op, lanes | A100 | Simulator before | Now |
| --- | ---: | ---: | ---: |
| One word, reductions, 32 lanes | 0.76 | 0.99 (1.29) | 0.79 (1.03) |
| One sector, reductions, 32 lanes | 6.56 | 7.20 (1.10) | 5.88 (0.90) |
| A word in each sector of a line, reductions, 32 lanes | 0.77 | 0.99 (1.29) | 0.79 (1.03) |
| 8 adjacent lines, reductions, 1 lane | 1.38 | 3.88 (2.82) | 1.36 (0.99) |
| 8 adjacent lines, returning adds, 32 lanes | 1.48 | 2.68 (1.81) | 1.56 (1.06) |
| 32 adjacent lines, reductions, 32 lanes | 5.82 | 20.8 (3.58) | 5.88 (1.01) |
| 32 adjacent lines, returning adds, 32 lanes | 5.79 | 19.1 (3.30) | 5.87 (1.01) |
| 4,096 lines, reductions, 32 lanes | 29.3 | 29.9 (1.02) | 25.3 (0.86) |
| 4,096 lines, returning adds, 1 lane | 6.05 | 2.13 (0.35) | 2.09 (0.35) |
| One line, compare-and-swap, 1 lane | 0.18 | 0.40 (2.17) | 0.41 (2.23) |
| 32 adjacent lines, compare-and-swap, 32 lanes | 2.53 | 11.0 (4.34) | 5.85 (2.31) |

- **What the A100 shows:** one word takes ~0.75 atomics a cycle from any
  number of warps, and so do one sector and one line (the lanes of a warp on
  one word follow one another); two adjacent lines are slower than one
  (0.66), 8 and 32 adjacent lines reach 1.5 and 5.8 (about 2 and 8 slices'
  worth), 4,096 spread lines 29 (reductions) and 20 (returning atomics).
- **What GPGPU-Sim did:** a request a cycle at the line's sub-partition, and
  adjacent lines on different sub-partitions (128-byte interleaving over
  160): one word 1.23×, 8 and 32 lines 2.8–4.6× the A100.
- **The model** (`gpgpu_sim::atomic_unit_done`): a unit per 512-byte chunk
  of 80; one request at a time; 1.25 cycles on one of the four lines it
  served last, else 1.6 (a reduction), 2.9 (a returning atomic), 5.8 (a
  compare-and-swap); the L2 holds the reply until then. Reductions still
  draining count as progress for the deadlock check.
- **Workloads** (direct mode, kernel time): the dataframe query's
  `q1_aggregate` (five atomic sums a row into six groups) 0.43 and 0.61 →
  0.98 and 1.16, `groupby_agg` 0.63 → 1.08; with the units off the same
  build gives 0.43, 0.60 and 0.63.
- **Not modelled:** a warp waits for its returning atomic before it issues
  anything else (GPGPU-Sim's rule, which keeps the atomic's register write
  safe); ptxas issues an unrolled loop's four `ATOMG` back to back, so one
  lane's atomics at low warp counts run at 0.35 of the A100. The A100's
  compare-and-swap loop interleaves a volatile load on the same line, which
  its slice serializes with the atomics (the simulator 2.2× faster there).

## 2. Host time

The harness times a pass with two CUDA events (`cudaEventElapsedTime`): the
GPU's time from the first to the last, including the GPU waiting for the
host between kernels. On the A100 a framework pass spends a median 29 %
outside kernels ([breakdown](../gpu_emulator/docs/a100_breakdown_20261010.md)),
BaM's multi-kernel programs most of their time; the simulator counts kernels
only.

- **The A100's host side** (Nsight Systems, the counters-off runs of
  2026-10-11, `a100/nsys_host_timeline.py`): every CUDA call of a pass in
  order, the CPU time before it, its own time and the GPU work it started.
  The harness waits for a kernel with `cudaEventQuery` and a 200 µs sleep
  (~255 µs on the A100), so one wait costs a poll when the kernel is not
  done at the first query: `bfs`'s levels take ~300 µs each for 3–8 µs of
  kernel.
- **The replay** (`a100/host_replay.py`): the calls drive an in-order GPU
  queue; a launch starts at the later of the queue and the call plus its
  latency, a synchronous copy and a synchronization wait for the queue, a
  `wait_event` polls until the event is done (an event completes 6 µs after
  the queue drains and 9.5 µs after its record call, fitted on 343 first
  queries); the pass is the time between its two event marks. The profiler
  stretches the host's own time: CPU and call times count at 0.8 of the
  trace.
- **Check:** the A100's own kernel times replayed give its unprofiled pass
  times at a median 1.00 (relative MSE 0.004, bam mode) and 1.01 (0.039,
  direct mode).
- **BaM's programs** time a run with an event pair (`cudaEventRecord`, the
  run, `cudaEventRecord`, `cudaEventSynchronize`) and print it; between
  kernels they copy a flag back (`bfs`, `sssp`, `cc`) or synchronize
  (`pagerank`'s `cudaDeviceSynchronize`, which the emulator turns into a wait
  on an event of its own). `nsys_host_timeline.py` cuts each run at its event
  pair, telling the emulator's event apart by its ID; the replay takes the
  first run, the one the program prints. The A100's own kernels replayed:
  a median 1.01 of its unprofiled times (relative MSE 0.005, 12 programs,
  0.85–1.11). A program's first run is also what the kernel-time comparison
  now takes (`cc` and `scan` run twice; the simulator's sum had both).
- **Result:** the simulator's kernels in the A100's host timeline, against the
  A100's unprofiled pass (median, relative MSE in brackets):

  | Pass time, A100 = 1 | Points | Kernels only | Host replayed |
  | --- | ---: | ---: | ---: |
  | Frameworks without storage, warm pass | 45 | 0.70 (0.17) | 1.00 (0.059) |
  | Frameworks without storage, cold pass | 46 | 0.63 (0.31) | 1.10 (0.10) |
  | Frameworks, BaM's own code, warm pass | 45 | 0.81 (0.091) | 0.89 (0.051) |

  What remains is the kernels': the frameworks' kernels at 0.92 replay to
  1.00. Replay uses a recorded host timeline rather than a CPU timing model.

## 3. Loads issued as ptxas issues them

The FP64 reductions of the scaler and PCA variants (`column_chunk_sums`,
`reduce_partials`, `covariance_chunks`) ran 1.9–2.5× the A100's cycles at
3–6 % occupancy with 0.7–0.9× its instructions: latency-bound.

- **The SASS** (sm_80, CUDA 12.3) of `reduce_partials`' unrolled loop issues
  `LDG.E.64` ×4, then `DADD` ×4; the PTX reads `ld, add, ld, add, ...`, and
  an in-order SM waits for each load before the next.
- **The pass** (`function_info::hoist_memory_ops`, at load): each straight
  run is list-scheduled over its register and memory dependences, the loads
  and atomics and the arithmetic that feeds them first, memory operations in
  their order; nothing crosses a label, a branch, a barrier, a fence, a
  warp-synchronous instruction, a clock read or a strong load.
- **The window:** ptxas keeps only as many loads ahead as registers allow.
  In the framework kernels' SASS (`a100/sass_load_window.py`) `q1_finish`
  has 6 loads pending at most where its PTX offers 20 a straight run,
  `trajectory_stats` 4 of 12, `graph_search` 8 of 18; with no limit the
  first two ran at 0.32 and 0.47 of the A100. The budget
  (`-gpgpu_ptx_hoist_regs`) counts the result registers pending, as ptxas
  runs short of them: 8, the median where ptxas holds loads back (four 64-bit
  or eight 32-bit loads; [data](../gpu_emulator/docs/data/a100_20261009/hoist/)).
  On the 17 variants it can change (direct mode, A100 = 1):

  | | No budget | 8 | 4 |
  | --- | ---: | ---: | ---: |
  | Variants, relative MSE | 0.035 | 0.035 | 0.049 |
  | Kernels over 5 µs (55), RMS of log | 0.271 | 0.226 | 0.227 |
  | `reduce_partials` | 1.13–1.18 | 1.13–1.17 | 1.58–1.67 |
  | `q1_finish` | 0.32–0.73 | 0.61–0.81 | 0.84–0.85 |

- **Result:** kernel time on the A100 = 1 (direct mode, both
  passes):

  | Kernel (variants) | 2026-10-11 | Now |
  | --- | ---: | ---: |
  | `reduce_partials` (scaler, PCA) | 2.75, 2.86 | 1.13, 1.17 |
  | `column_chunk_sums` (scaler, PCA) | 2.35, 2.64 | 0.98, 1.04 |
  | `covariance_chunks` (PCA) | 1.88 | 1.08 |
  | `q1_finish` (one, eight partitions) | 0.91, 1.08 | 0.81, 0.61 |
  | `trajectory_stats` | 1.26 | 0.51 |
  | `exclusive_scan_serial` (10 variants) | 0.81–1.05 | 0.69–1.02 |
  | `sort_scan` (4 variants) | 0.92–0.98 | 0.62–0.69 |

  The last three are single-thread loops and short straight runs, where the
  A100 executes far more instructions than the PTX (Limits).

## 4. Independent thread scheduling

- **A fence per group:** a fence held every thread group of its warp; on the
  A100 it holds the group that issued it. With `-gpgpu_its_group_fence` the
  group sleeps until the fence is done, when the warp has nothing in flight
  to drain: `scan` with a fence before each atomic 1,450 → 1,160 cycles a
  lane (A100 1,144); the other probes move by under 1 % on this round's
  model.
- **Member masks:** BaM's page coalescing gives each thread group its own
  member mask in `__shfl_sync` and `__any_sync`; if the A100 ran such groups
  one after another, BaM's contended hit path would be slower there than
  simulated. `its_probe masks` says it does not: a round of `__shfl_sync` and
  `__any_sync` costs the same with 1 to 32 groups, 131 cycles on the A100
  and 91 simulated, and 569 and 511 with an atomic and a fence per group
  leader ([data](../gpu_emulator/docs/data/a100_20261009/its/)).
- **Yield placement:** ptxas puts `YIELD` right after a spinning loop's first
  load (the `release` and `scan` detection loops) and at the top of a loop
  that begins with an atomic. Yielding there (`-gpgpu_its_yield_load`) brings
  `release` with spinning waiters from 1,001 to 799 cycles a flag (A100
  651) but `scan` from 737 to 535 (A100 677–726): off.

## Results

The completed [calibration](readme_calibration.md) uses the current
108-SM A100 configuration and statistics-disabled BaM code:

| Group | Points | Median simulator / A100 | Relative MSE |
| --- | ---: | ---: | ---: |
| Framework direct kernels | 47 | 0.92 | 0.031 |
| Framework BaM device-code kernels | 47 | 0.93 | 0.039 |
| Low-load device-code raw queues | 4 | 1.02 | 0.003 |

The largest framework residuals include contended graph workloads. The
one-warp cached-hit check is 0.774 of A100. These results use executed BaM
instructions and share the current GPU memory/atomic/fence timing model.

## Limits

- **BaM's contended hit path** (352 warps on 32 pages) runs at 0.27–0.32 of
  the A100 with BaM's own code (0.17–0.20 before the atomic units). Not the
  member masks (above), not the atomics' throughput on few lines
  (`atomic_probe`, within 10 %); what costs the A100 22,000–27,000 cycles a
  step there is open. (2026-10-26: the far L2 half's weak loads of the page
  states, [far-L2 probes](a100_far_l2_20261026.md).)
- **Compare-and-swap on few lines:** the A100's `atomic_probe` CAS loop
  (a volatile load, then `atomicCAS`) takes ~5.5 cycles of its slice an
  iteration on one line (2.4 simulated) and 3.1–3.7 on 8–32 lines: CAS loops
  on few lines run up to 2.3× fast. The probe cannot tell the load's share
  from the CAS's.
- **A warp waits for its returning atomic** before it issues anything else
  (GPGPU-Sim's rule, which keeps the atomic's register write safe): one
  lane's atomics at 64 warps run at 0.35 of the A100, where ptxas issues an
  unrolled loop's four `ATOMG` back to back.
- **PTX against SASS instructions:** where one warp's chain of instructions
  sets the time, the A100 executes more than the simulator's PTX: 1.3–2.4×
  in single-thread loops (`exclusive_scan_serial`, `sort_scan`; a 64-bit
  `add`, `setp` or address is two SASS instructions, `IADD3` and
  `IADD3.X`), 1.7–2.3× in the hit probe's software page-cache path (Nsight
  Compute warp instructions). With the loads issued ahead those loops run at
  0.62–0.77 of the A100 (0.8–0.98 while each load's latency showed alone),
  BaM's own cache and queue code a few percent faster than before (one cached
  hit 0.77 of the A100, 0.86 before), as the loads' latency no longer hides
  the missing instructions. A per-opcode expansion (64-bit integer
  arithmetic as two dependent instructions) is the next step.
- **Warp-aggregated atomics:** ptxas turns an atomic add on an address it
  can prove the same for the whole warp into one `RED` from a leader lane
  with the warp's sum (`VOTEU.ANY`, `UFLO`, `UPOPC`); GPGPU-Sim performs each
  lane's. Among the framework kernels only `louvain_move` has one; the hit
  probe's software path has two counters a step, and its contended cells
  (352 warps on 32 pages) went from 2.9× to 4.5× the A100's with the atomic
  units, which now charge each lane's.
- **The host replay** takes the A100's calls and CPU time as they were: a
  program whose host work depends on the GPU's results (more iterations)
  would replay the A100's; the profiler's stretch (0.8) is fitted on the
  frameworks' passes.
- **Yield placement** stays as before (off): the SASS position does not fit
  both `release` and `scan`.

## Reproduce

```bash
# the A100 (GPU 2): the member-mask probe; BaM's multi-kernel programs under Nsight Systems, counters off
cd AccelSim2-GIDS/gids/ubench/its && A100_GPU=2 ../../../../gpu_emulator/a100/host.sh bash -c \
    'ARCH=80 ./build.sh && ./its_gpu masks'
cd gpu_emulator && A100_GPU=2 a100/host.sh bash -c 'python3 profiling/profile.py suite nsys --gpu $A100_GPU_UUID \
    --clock none --bam-only --bam-rows bfs_ring512_impl4,bfs_ring512_impl8,bfs_ring512_impl9,cc_ring512_impl4,\
sssp_ring512_impl4,sssp_ring512_impl5,sssp_float_ring512_impl4,pagerank_ring512_impl4,pagerank_ring512_impl10,\
scan_impl3,vectoradd_impl3,reduction_impl3 --build BUILD_NO_STATS --out OUT'
python3 a100/nsys_host_timeline.py OUT --out docs/data/a100_20261009/host_gaps/tl_suite_multi.jsonl
python3 a100/host_replay.py --check docs/data/a100_20261009/host_gaps/tl_*.jsonl
# ptxas's load window (sm_80 SASS of the framework kernels): docs/data/a100_20261009/hoist/README.md
# the simulator (a build of this commit, the canonical A100 configs): the probes
make BUILD=build/sim build/sim/simprobe/atomic_probe
a100/atomic_sim.sh results/atomic_20261011/m13 && a100/hitcells_sim.sh \
    ../benchmarks/results/90_bam_hit_probe/RUN_v108calibns_20261011/gids results/atomic_20261011/hit_m13
python3 a100/analyze_atomic.py results/atomic_20261011/base results/atomic_20261011/m13
(cd ../AccelSim2-GIDS/gids/ubench/its && ./build.sh --sim && python3 analyze_its.py \
    A100=../../../../gpu_emulator/docs/data/a100_20261009/its/its_a100*.txt sim=RUN/probe_*/stdout.log)
# the whole validation: direct and bam mode, BaM's programs, the raw-queue sweeps, the hit probe, BaM's own code
cfg=AccelSim2-GIDS/gids/configs/accelsim/canonical/a100_hbm2e_full_40ch.gpgpusim.config
(cd ../benchmarks && python3 bam/run_gids.py --tree .. --gpgpusim-config ../$cfg --grid-sms 106 \
    --binary build_validation/gids/bam_workloads --label m13d_20261012 --no-current --modes direct &&
  python3 bam/run_gids.py --tree .. --gpgpusim-config ../$cfg --grid-sms 106 \
    --binary build_validation/gids/bam_workloads --label m13ns_20261012 --no-current --modes bam \
    --gids-env GIDS_BAM_STAT_ATOMICS=0)
(cd ../benchmarks/bam && python3 hit_probe.py --skip-ubench --tree ../.. --gpgpusim-config ../../$cfg \
    --modes bam,direct --gids-env GIDS_BAM_STAT_ATOMICS=0 --label m13ns_20261012)
(cd ../AccelSim2-GIDS/gids && python3 scripts/rerun_validation_suite.py --label m13ns_20261012 \
    --gids-env GIDS_BAM_STAT_ATOMICS=0 &&
  python3 scripts/run_bam_block_future_sweep.py --threads 16384 --results results/block_future_t16k_m13_20261012 &&
  python3 scripts/run_bam_block_future_sweep.py --low-load --results results/block_lowload_m13_20261012 &&
  python3 scripts/run_bam_block_future_sweep.py --low-load --low-threads 1 \
    --results results/block_lowload_t1_m13_20261012)
python3 a100/run_simdev_frameworks.py --label simdev_m13_20261012 --build SIM_BUILD --config ../$cfg \
    --opts "-gpgpu_nvme_fetch_ns 900;-gpgpu_nvme_post_ns 1700"
# BaM's own device code's rows and the ITS probes: as in BaM's device code (block, queue_bench, hit) into
# results/m13_20261012/dev; then the snapshot, the tables and the figure
python3 a100/analyze_bam_device.py --fw-label simdev_m13_20261012 --final results/m13_20261012/dev --write
python3 a100/analyze_validation.py --sim-label m13d_20261012 --sim-label-bam m13ns_20261012 \
    --device-label simdev_m13_20261012 --block-label m13_20261012 --device-dir m13_20261012/dev \
    --counters off --snapshot
python3 a100/analyze_design_gaps.py --json docs/data/a100_20261009/component_ratios.json \
    --md docs/data/a100_20261009/design_gaps_tables.md
cd .. && python3 docs/scripts/render_readme_comparison.py
```
