# Simulator correctness fixes from the benchmark-suite ports

Fixed on October 2, 2026, on two branches, both merged into `main` on
October 4, 2026:
- `fix/gids-sim-correctness`, stacked on `fix/gids-sqhd-monotonic`;
- `fix/at-gids-sim-correctness`, stacked on `fix/at-gids-sqhd-monotonic`.

The benchmark suite (`benchmarks/`, ported workloads on GIDS) reported problems 1–7 below. Its ports work around them, and
its notes in `benchmarks/bam/*_note.md` left the simulator unchanged. The
remaining three rows were found while fixing those. These are simulator
mechanism fixes, **not hardware calibration**; the expected outputs are the
reference for functional results only.

## Summary

| # | Problem | Fix | Commit (baseline / AT) |
| --- | --- | --- | --- |
| 1 | No SHFL field in the configs; SHFL latency read from uninitialized memory, about 23K cycles per shuffle and different every run | Missing fields take the defaults; the canonical configs carry SHFL 24 / 4 | `cc45365`, `2bbe2ce` / `b9ccd7f`, `746be72` |
| 2 | 32-bit add/sub kept the carry; a decreasing shared address pointed at another word | 32-bit address registers form 32-bit addresses; results keep their width | `fca3908` / `f8f4f1d` |
| 3 | `fma.rn` (and `mad`) rounded twice | `fmaf` / `fma` under the instruction's rounding mode | `c1ac8fc` / `500f739` |
| 4 | 64-bit integer → f32/f64 gave 0 | Convert the source; directed rounding honoured | `01dc45e`, `aa76124` / `9daf8bd`, `1fb7b4b` |
| 5 | `ld.s8` did not sign-extend | `.s8` sign-extends like `.s16` and `.s32` | `76ff717` / `baada28` |
| 6 | `mul.hi.u64` asserted; `mad.hi.u64/s64` asserted; `mul.hi.s64` returned the low half | 128-bit product | `9cb8541` / `b88fe1c` |
| 7 | 11 IVF-PQ `bam` stalled with partition 5's native table at 767/768 | A starving native child gets the next free entry | `4fa8e70` / `b54f4f5` |
| + | A non-inlined device call with a `.param` argument aborted (double free) | `arg_buffer_t` copies its buffer | `226d737` / `161db35` |
| + | Raw-queue rows issued 262,143 of 262,144 reads (`wrong_work`) | One raw command per active lane | `759eb60` / `08d1165` |
| + | Stats windows merged at random, so graph rows' cycles varied | A window closes on the kernel that finished | `bb7db25` / `3d83e4c` |

Stacked on these branches, [ptx_memory_order_fix_20261003.md](ptx_memory_order_fix_20261003.md)
(October 3) parses memory-order qualifiers written after the operation and
adds 64-bit `atom.and/or/xor` and `atom.add.f64`.

## Functional checks

The probes are the suite's `sim_probe`, `sim_check`, `sim_check2` and
`fma_probe`, plus three new ones (`int64_probe`, `cvt_probe`,
`call_probe`). All run on the A100 1-stack config.

| Check | Expected | Before | After |
| --- | --- | --- | --- |
| `k_shfl_xor`, 64 dependent shuffles | finite, deterministic latency | 1,456,113–1,629,105 cycles, every run different | 3,377 cycles every run (3,889 with the default SHFL 32) |
| `k_shared_shift`, d[0..6] | 200 201 -1 202 203 204 206 | 200 201 -1 **203 204** 204 206 | as expected |
| (1 + 2⁻¹²)² − (1 + 2⁻¹¹): `__fmaf_rn`, contracted `a*b+c`, `__fma_rn` | 2⁻²⁴, 2⁻²⁴, 2⁻⁵⁴ | 0, 0, 0 | as expected |
| `(double)` of u64/s64 1, 986, 32128, 2⁴⁰ | the same values | 0 | as expected |
| Directed rounding, e.g. `__uint2float_ru(0x01000001)` | 0x4b800001 | 0x4b800000 | as expected |
| varint `80 80 04` (`ld.s8`) | ip 3, length 65536 | ip 1, length 0 | as expected |
| `int64_probe`: mul.hi/mad.hi u64/s64, 64-bit division by constants, every int → float rounding | 186 values | abort at the first `mul.hi.u64` | 186 of 186 equal, also with non-inlined callees |
| `__noinline__ add3(39)` | 42 | abort, double free | 42 |

The other `sim_probe` kernels (FADD, ballot, u64 division, load chain) keep
their cycles. Fix 1's two commits differ in what fills the missing field:
`cc45365` gives every five-field config the option's own default (32 / 4),
and `2bbe2ce` writes the SHFL timing (24 / 4; also checked on A100) into the canonical configs.
The A100 `shfl_probe` measurement also gives 23.9 / 3.5 cycles.
H100 and RTX 5090 remain unmeasured for this parameter.

## Problem 7: the IVF-PQ stall

- **Symptom.** In 11 IVF-PQ `bam`, thousands of warps polled the page-state
  words of eight code pages, which share one L2 line in partition 5. The
  stall dump: no storage completion since cycle 233,472, partition 5's
  native table at 767/768. The run was deterministic.
- **Cause.** The table (L2 MSHRs × sub-partitions, 768 on the A100
  configs) refuses a child when full, and the child retries every cycle.
  Refuse-and-retry has no order, so under a storm of short retried reads
  the page-state write that would mark the last two pages valid lost every
  retry for 230,000+ cycles.
- **Fix.** The table stands for the slice's request queues, which serve in
  arrival order. A child refused for `GIDS_NATIVE_STARVATION_CYCLES`
  (default 4,096; 0 turns it off) is starving; while it keeps retrying,
  younger children are refused even when an entry is free.
- **Result.** The run finishes in 578,078 cycles, with outputs bit-identical
  to the references in both passes. Partition 5 counts 17,503 starving
  admits and 11,347,503 holds.
- **No effect elsewhere.** The counters
  `gids_native_replay[N]_starvation_holds` and `_starvation_admits` (also in
  the stall dump) are 0 in every BaM preflight below.

## Effect on BaM results

### Preflights

Rerun on the fix builds. "Before" is the campaign value, with the range of
earlier reruns where the row varied.
- **Baseline.** Each preflight ran twice before the window fix and once
  after it; the graph rows ran three times after it.
- **AT.** Each preflight ran once; graph cc ran three times and bfs twice.

| Preflight | Baseline: before → after | AT: before → after |
| --- | --- | --- |
| analysis24 cache__anchor | 91,534 → 91,534 | 152,644 → 152,644 |
| analysis24 cache__line512 | 376,938 → 376,938 | 439,539 → 439,539 |
| analysis24 array__anchor | 22,470 → 22,470 | 27,982 → 27,982 |
| matched nvm_cache_bench | 47,438 → 47,438 | 80,174 → 80,174 |
| AE nvm_array_bench_1_sam | 512,222 → 512,222 | 481,198 → 481,198 |
| analysis24 raw_optane__anchor | 86,875–91,209 → **41,548** | 89,441–96,767 → **45,005** |
| matched nvm_block_bench_1_intel | 87,359–90,407 → **41,548** | 89,696–91,402 → **45,005** |
| graph nvm_cc_bench_1_intel | 130,109 → 130,109 | 178,071 → 178,071 |
| graph nvm_bfs_bench_1_intel | 156,786 → **156,969** | 202,129 → **203,409** |

- **Rows that do not shuffle keep their cycles.** The cache, array and AE
  preflights above show it. The same holds for the pattern rows and the
  coarse graph kernels of bfs, cc, sssp and pagerank, which do not shuffle
  either.
- **Block and raw rows shuffle: two `__shfl_sync` per access.** They lose
  about 50K cycles and repeat exactly. The address-translation campaign note
  (`docs/address_translation/bam_campaign.md` on the AT branches) gives these
  rows a 1–5 % run-to-run spread; that spread had the same cause.
- **Other kernels that shuffle.** These are BaM's iodepth-block, bfs's
  frontier kernels and scan's CUB scan. None of them runs in the analysis24,
  matched, graph or AE campaigns.
- **Graph rows now repeat.** bfs moves on both branches because its
  campaign runs had merged windows (next section).

### Full-scale block rows: a start-up delay

In every finished full-scale block row of those campaigns, the first
storage request came 0.74–0.95M cycles into the kernel. The delay comes from two `__shfl_sync`
per thread at the uninitialized SHFL latency and issue interval.
- **Bursts.** Requests then came in bursts about 20K cycles apart.
- **The original rows were SSD-bound after the start-up.** Their completion
  window ran at 99.8 % of the envelope.
- **The fix build starts differently.** Its raw_optane__ssd4 rerun issued its
  first request at cycle 6,519. All 158,976 resident threads had requested
  by cycle 17,946, so the submissions queue on the control path:
  - 45 million native-table rejections by cycle 34,561;
  - the first SSD commands around cycle 57,000 and the first completion at
    cycle 87,171, against 21K cycles after the first request in the
    original runs;
  - then the rate climbs back to the SSD's: 92, 94 and 97 % of the 4-SSD
    envelope over the 100K, 50K and 20K cycles before cycle 243,144.

  The uninitialized latency had spread the original submissions over
  200K+ cycles, which kept that path clear.
- **The full rerun ends SSD-bound.** It passes with 262,144 reads, and the
  starvation guard never engaged:

  | raw_optane__ssd4 | Original | Fix build |
  | --- | ---: | ---: |
  | Cycles | 18,911,614 | 18,236,028 (−3.57 %) |
  | Reads | 262,143 (`wrong_work`) | 262,144 |
  | First completion | 759,571 | 87,171 |
  | Completion window, cycles | 18,151,704 | 18,148,575 |
  | Completion-window MIOPS | 20.363 | 20.366 |

  The flood costs 56,625 cycles more than the last column's 18,179,403,
  and the completion-window rate moves by 0.02 %.

| Row | Cycles | First request | Cycles − (first request − 6,519) |
| --- | ---: | ---: | ---: |
| Baseline raw_optane anchor | 73,495,993 | 860,715 | 72,641,797 |
| Baseline raw_optane qd128 | 73,576,153 | 941,387 | 72,641,285 |
| Baseline raw_optane qp256 | 73,505,274 | 824,766 | 72,687,027 |
| Baseline raw_optane qp64 | 73,682,381 | 951,710 | 72,737,190 |
| Baseline matched block_1_intel | 73,516,377 | 816,908 | 72,705,988 |
| Baseline raw_optane ssd2 | 37,240,305 | 912,339 | 36,334,485 |
| Baseline raw_optane ssd4 | 18,911,614 | 738,730 | 18,179,403 |
| Baseline raw_samsung ssd4 | 116,743,350 | 742,727 | 116,007,142 |
| AT raw_optane anchor | 73,454,403 | 818,456 | 72,642,466 |
| AT raw_optane qd128 | 73,429,990 | 794,808 | 72,641,701 |
| AT raw_optane qp256 | 73,440,785 | 805,161 | 72,642,143 |
| AT raw_optane qp64 | 73,511,357 | 876,006 | 72,641,870 |
| AT matched block_1_intel | 73,466,573 | 827,201 | 72,645,891 |
| AT raw_optane ssd2 | 37,189,326 | 861,426 | 36,334,419 |
| AT raw_optane ssd4 | 18,935,370 | 761,501 | 18,180,388 |

- **Size.** The delay is 1.1–1.3 % of the one-SSD Optane rows, 2.3–2.4 %
  of ssd2, 3.9–4.0 % of ssd4 and 0.6 % of raw_samsung ssd4.
  - The original rows' completion-window rates start at the first
    completion, so they exclude the delay. The README's block-scaling MIOPS
    are such rates.
  - Whole-run cycles and rates, and ratios of them, include it, e.g. SSD
    scaling or translation against no translation.
- **Differences between rows were mostly this delay.** With each row's own
  delay removed:
  - the AT one-SSD rows agree within 0.006 % (0.11 % before);
  - the baseline one-SSD rows agree within 0.13 % (0.25 % before);
  - AT and baseline anchors agree within 0.006 % at one, two and four SSDs.

  The remaining 0.06–0.13 % of baseline qp256, qp64 and matched block does
  not appear in their AT counterparts. So neither the QP/QD variations nor
  translation change these rows measurably.
- **The last column compares the original runs, not a fixed build.** It
  removes each run's own delay. A fix-build run adds the flood's start, 0.3 %
  of ssd4 (above); the one-SSD rows were not rerun.

### Stats windows

- **The race.** GPGPU-Sim's simulation thread ends a stats window when a
  kernel finishes and the GPU is idle. When the kernel's memory traffic was
  still in flight, the loop kept cycling. Whatever the host thread pushed
  meanwhile started in the same window, usually the next kernel after a
  `cudaMemcpy` of the result.
- **The effect.** Whether the host got there in time depends on thread
  scheduling. Windows merged at random, and so did the cycle count.
  - Repeated runs of the cc preflight gave 130,081–131,535 cycles, on the
    parent build and on the fix build before this fix. bfs gave 156,729 and
    156,777 on the parent build.
  - Logs of earlier campaigns have merged windows in bfs, cc and scan
    rows.
- **The fix.** Once the last outstanding kernel has finished, the loop only
  drains. It starts no queued operation, and the window closes when the GPU
  is idle. A synchronous host loop cannot start the next kernel earlier on
  a GPU either.
- **Result.** On the baseline build, cc gave 130,109 cycles with 7 windows
  in 3 of 3 runs, and bfs 156,969 cycles with 12 windows in 3 of 3 runs. On
  the AT build, cc gave 178,071 cycles (3 of 3) and bfs 203,409 (2 of 2).
- **Full-scale graph rows.** In the preflights, merged windows moved the
  total by −1,280 to +1,426 cycles. That is small against full-scale graph
  rows, but without the fix those rows are not repeatable either.

### Raw-queue reads

The full-scale random block rows draw 262,144 blocks from glibc's unseeded
`rand()`. One pair lands in the same warp (warp 3,717, lanes 25 and 27, block
1,772,538). The shim coalesced the two lanes into one raw command, so the
rows issued 262,143 reads and failed acceptance on `wrong_work`, in both
campaigns. The launcher now sets `GIDS_DIRECT_IO_PRODUCER_RESIDENCY=0` for
raw-queue benchmarks, one producer per active lane. With 64 threads over 64
blocks, where 12 pairs share a block within a warp, the run issues 64 reads
instead of 52.

## Where the runs are

- **Baseline branch.**
  - Worktree `worktrees/gids-simfix`, own `build/release`.
  - Results in `AccelSim2-GIDS/gids/results/simfix_verify_20261002/`:
    - `rep1`, `rep2`: preflights before the window fix;
    - `window/`: the window-fix runs, including the parent build's bfs runs;
    - `fullscale/`: the raw_optane__ssd4 rerun;
    - `evidence/`: the probes before and after each fix, the probe
      sources, the IVF-PQ reproduction and fix, the raw-queue runs and the
      parent build's graph runs.
- **AT branch.**
  - Worktree `worktrees/at-gids-simfix`, own `build/release`.
  - Results in `AccelSim2-GIDS/gids/results/simfix_verify_at_20261002/`:
    - `probes/`: every probe, matching the baseline fix and the expected output;
    - `rep1`–`rep3`: the AT preflights.
