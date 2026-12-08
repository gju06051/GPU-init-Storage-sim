# Simulator speed: where the time goes

2026-11-21, during the microarchitectural campaign (`uarch_20261121`, 56 runs at once). Seven running
simulations were sampled with `perf` for 30 s each; one fixture was timed with local and remote memory.

## Summary

- **The runs simulate 65 to 194 cycles per second**, 3 to 4 times slower than the 2026-11-19 fixtures on this
  host. BaM's pagerank at 4 KiB ran about 490 cycles/s then, 129 now.
- **Input size changes the cost of a cycle little.** 05 join gather runs 194 cycles/s at 128 MiB and 129 at
  512 MiB; 04 filter gather runs 65 at both. Large inputs take long because they need more cycles.
- **The cost of a cycle is the SM pipeline's work on every warp**, not the memory system or the new
  measurement code (table below).
- **The host halves each run's speed twice over:**
  - **SMT:** two EPYC 7313 have 32 physical cores, so with 56 runs most cores carry two simulations.
  - **Remote memory:** of the 56 runs, 24 read their memory from the other socket and 12 from both. The same
    fixture took 814 s with node-local memory and 1,797 s with remote memory (2.2x).
- The runs are memory-latency bound: 0.49 to 0.65 instructions per cycle, with 38 to 54 % of cache references
  missing.

## Where a cycle goes

| Function (share of samples) | 05 join, 512 MiB | pagerank, fixture | What it is |
| --- | ---: | ---: | --- |
| `shd_warp_t::waiting()` | 8.7 % | 19.4 % | every warp's wait conditions, twice a cycle |
| `arbiter_t::allocate_reads()` | 9.7 % | 10.4 % | operand-collector arbitration, also with nothing queued |
| `shader_core_ctx::execute()` | 8.6 % | 9.1 % | functional units' pipelines |
| `scheduler_unit::cycle()` | 7.7 % | 7.5 % | the warp scan of each scheduler |
| `Scoreboard::checkCollision()` | 5.0 % | 3.6 % | again twice a cycle per warp |
| `malloc` / `free` | 5.3 % | 0.6 % | per-request objects |
| L2, DRAM, interconnect | < 1.2 % each | < 1.2 % each | not a bottleneck |

- **Two warp scans a cycle.** `scheduler_unit::cycle()` visits every warp each cycle for the active /
  eligible warp statistics. That loop came with the 2026-08-31 migration (1bea8a67). The issue loop then
  evaluates `waiting()` and the scoreboard again for the warps it considers.
- **The cost of the new measurement is small.** These are single runs on a loaded host.
  - On the validation runs, `-gpgpu_uarch_trace` with PC sampling changed wall time by -11 % to +7 %, or +24 %
    on the 20-second `array` run.
  - Address translation changed it by -4 % to +6 %.

## Ways to speed up

| Option | Expected | Effort | Results |
| --- | --- | --- | --- |
| Bind each run's CPU and memory to one socket (`numactl --cpunodebind=N --membind=N`) | up to 2.2x for the 36 runs on remote memory | launcher only | unchanged |
| One run per physical core for the long runs | ~1.6-2x for those runs, less total throughput | launcher only | unchanged |
| Port the arbiter early-out from the UVM branch (e091f53, 10 lines) | ~10 % | small | unchanged (checked there on 16 BaM rows) |
| `waiting()`: skip the 32-lane mbarrier check when no lane waits | a few % | small | unchanged |
| `-march=native -ffp-contract=off`, LTO | ~5-15 % | build | unchanged without FP contraction |
| Count the scheduler's warp statistics on sampled cycles | ~10-15 % | small | those statistics become samples; timing unchanged |
| Skip an SM whose warps all sleep or wait until its next event | 2x or more in I/O-bound phases | large | must be made exact |
| Simulate SM clusters in parallel threads | up to ~N x per run | very large | must stay deterministic |
| Simulate less: fewer pagerank iterations, sampled kernels, checkpoints | 2-10x | medium | changes what is simulated |

The first five keep every cycle and statistic, so they could be applied to the running campaign by restarting
it; together they are expected to give about 1.5-2x. The last three need design work and their own validation.

## Applied (2026-11-21)

- **Code:** the arbiter early-out and the `waiting()` mbarrier fast path. No code sets a lane's mbarrier wait
  in these workloads, so the 32-entry check never found anything.
- **Validation:** five workloads on the campaign's config and options, with each workload's builds on one NUMA
  node. Every statistic and both measurement files (PC samples, request stages) are byte-identical to the
  campaign's first build.

| Workload | Before | Code changes | + `-march=native -ffp-contract=off` | + LTO |
| --- | ---: | ---: | ---: | ---: |
| BaM `array` | 14.6 s | 1.14x | 1.07x | 1.06x |
| `block`, one thread | 83.5 s | 1.05x | 0.99x | 0.99x |
| `block`, two warps | 390.4 s | 1.05x | 0.98x | 0.98x |
| 06 replay | 47.4 s | 1.08x | 1.09x | 1.07x |
| 04 filter gather | 350.2 s | 1.45x | 1.44x | 1.49x |

- **Compiler flags:** they add nothing measurable, so the default `-O3` build stays. `GIDS_CXX_FLAGS` and
  `GIDS_LTO=1` remain available in `build_runtime_artifacts.sh`.
- **Concurrency:**
  - 04 filter gather took 350 s in the validation (at most 12 runs on each 16-core socket) and 814 s among
    the campaign's 56 runs with local memory, 2.3x as long.
  - The campaign's length is set by its longest runs and the 21-day deadline, so it restarts with 32 runs,
    16 per socket, each bound to its node.
- **Order:** 34 of the 344 runs are estimated to run past the deadline (98,000 of 104,000 estimated
  core-hours). They take the cores left over, now shortest first. The ones just past 21 days may still
  finish; the longest (15 BFS at sim512m, 9,000 to 18,000 h) would reach a few percent at most.
- **After the restart** (17:43, speeds from 17:56 to 18:01, early in each run; ranges over the four page
  sizes):

| Run | First launch, 56 runs | Restart, 32 runs |
| --- | ---: | ---: |
| BaM pagerank, fixture, 4 KiB | 129 cycles/s | 340 cycles/s |
| 05 join gather, sim512m | 129 | 438-668 |
| 04 filter gather, sim512m | 65 | 125-133 |

- **Against the estimates:** the runner orders runs by the 2026-11-19 fixture speeds.
  - 01 refine and 05 join gather run at those speeds.
  - 12 sort and 28 jaccard at sim128m run 1.7-2.9x slower.
  - 04 filter gather at sim512m runs 3.9-5.3x slower, and 11 IVF-PQ in its current phase about 9x.
  - At these speeds, the four 04 and four 11 runs at sim512m would end PARTIAL at the deadline.
