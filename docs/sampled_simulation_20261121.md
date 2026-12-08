# Sampled simulation: can a short run predict the full one?

2026-11-21. Simulation studies often simulate a few representative parts of a repetitive program in detail
and predict the rest from them (SimPoint and SMARTS on CPUs; TBPoint, PKA, Sieve and Photon on GPUs). This
report checks:
- whether our GPU-initiated storage runs repeat enough for that;
- how accurate the predictions would be;
- what the simulator lacks.

Nothing was simulated for it. Inputs:
- **The 2026-11-19 bottleneck runs** (`gids/results/bottleneck_20261119`): 20 workloads, each as a fixture at
  4 KiB and 512 B pages. They give per-kernel statistics, the simulator's 500-cycle time series
  (`perf_counter.csv.gz`), and instruction counts per PTX line. Pagerank (both page sizes) and CC at 512 B
  were stopped early, so only their finished kernels count.
- **The A100's scaled tiers** (`gpu_emulator/docs/data/scaled_tiers_20261026`): both passes of 43 variants at
  storage 0.5x, 2x and 8x the 4 GiB cache. The simulated tiers sim32m / sim128m / sim512m keep these ratios
  against their 64 MiB cache.
- **Script:** `AccelSim2-GIDS/gids/scripts/analyze_sampling_feasibility.py`, writing
  `gids/results/bottleneck_20261119/sampling/` (TABLES.md and JSON).

## Summary

- **Repetition comes at three levels, and only some of it carries over.**
  - **Iterations:**
    - Pagerank's 12 iterations vary by 0.9 % (4 KiB) and 0.3 % (512 B). One detailed iteration predicts the
      rest within 0.4 %, with 8 % of the cycles simulated. CC at 4 KiB: 2 %, with 21 % simulated.
    - BFS and SSSP levels differ too much: one representative per kernel misses by -92 % to +204 %.
      Instructions plus storage reads as features cut that to -31 % to +25 %.
  - **Passes:** on the A100, the second pass takes 0.97-1.02x the first at 8x storage for all 43 variants.
    At 2x it does so for 8 of the campaign's 13 variants.
  - **Inside a kernel:**
    - In 16 % of the long kernels' cycles, the first 20-30 % of a kernel predicts it within 5 %: sort
      passes, warm k-means, pagerank iterations.
    - 44 % are front-loaded: half the instructions finish in the first 30 % of the time, and stragglers set
      the length. This covers triangle counting, Jaccard, BFS levels and the gathers.
    - 20 % start slowly: their rate rises after the prefix.
    - On these two classes a 30 % prefix misses by -67 % to +261 %.
- **Instruction counts are no clean measure of work.** BaM's waiting loops, whose iteration counts follow
  timing, hold 0.4 % (IVF-PQ, IVF build) to 70 % (sort, spinning to acquire pages) of the instructions, and
  93-97 % in the block microbenchmarks.
- **The simulator cannot fast-forward BaM code.**
  - Its functional mode runs a kernel one CTA at a time, and the NVMe model advances only in the timing
    loop.
  - So a BaM kernel run functionally would spin forever on other CTAs or on its completions.
  - Checkpoints save no device state.
- **For the campaign:**
  - At sim512m, on the A100's evidence, completing pass 0 is enough: pass 1 repeats it. The runner's
    PARTIAL records already keep pass 0 when it finishes before the deadline.
  - Beyond that, sampling would shorten the sort and IVF-build runs.
  - It would not rescue the longest runs (15 BFS and 28 triangles at sim512m): their time is in the
    straggler tails that prefixes cannot predict.

## Prior work

A literature survey (2026-11-21) read the papers below; numbers are the authors' own, and "abstract" marks
numbers taken from an abstract only.

| Method | Unit | Samples chosen by | Warming | Reported | Fit for our runs |
| --- | --- | --- | --- | --- | --- |
| SimPoint (Sherwood et al., ASPLOS 2002, [doi](https://doi.org/10.1145/605397.605403)) | 100 M-instruction intervals | basic-block vectors, k-means | none | 3 % IPC error with several points (SPEC2000) | per-iteration vectors without the polling blocks: pagerank and k-means iterations, radix passes |
| SMARTS (Wunderlich et al., ISCA 2003, [doi](https://doi.org/10.1109/ISCA.2003.1206991)) | ~1 k-instruction units | sample size from the coefficient of variation | functional warming of caches, TLB, predictor | ±3 % at 99.7 % confidence, 35-60x | needs a fast-forward that keeps the page cache and SSD timing live |
| Live-points (Wenisch et al., ISPASS 2006, [doi](https://doi.org/10.1109/ISPASS.2006.1620785)) | as SMARTS | stored checkpoints, random order | stored cache tags, TLB, predictor | >250x over SMARTS, same bounds | checkpoints at quiescent kernel boundaries, once the SSD state is saved |
| Time-based sampling (Carlson et al., ISPASS 2013, [doi](https://doi.org/10.1109/ISPASS.2013.6557141)) | cycle intervals | interval lengths from BBV periods | caches always on; fast-forward runs each thread at its last IPC | 3.5 % with < 10 % in detail (8 cores) | closest template for polling and a live device: advance warps at a measured non-waiting rate |
| BarrierPoint (Carlson et al., ISPASS 2014, [doi](https://doi.org/10.1109/ISPASS.2014.6844456)) | inter-barrier regions | BBVs + LRU stack distances | replay of LLC-sized recent lines | 0.9 % (max 2.9 %), 24.7x | kernel boundaries are barriers: iterative graph kernels, k-means, radix passes |
| LoopPoint (Sabu et al., HPCA 2022, [doi](https://doi.org/10.1109/HPCA53966.2022.00051)) | loop-bounded regions | BBVs with spin and sync code removed | from start or a preceding region | 2.33 %, up to 801x (8 threads) | worth borrowing: progress markers on worker loops, waiting excluded |
| TBPoint (Huang et al., IPDPS 2014, [doi](https://doi.org/10.1109/IPDPS.2014.53)) | launches, thread blocks | clusters of functional profiles | – | 0.47 % with 2.6 % sampled (abstract) | needs homogeneous blocks; a warming page cache breaks that |
| PKA (Avalos Baddouh et al., MICRO 2021, [doi](https://doi.org/10.1145/3466752.3480100)) | kernel; early stop inside one | Nsight Compute metrics, PCA + k-means; stop once IPC is stable after a wave, project the rest | none | 147 workloads on Accel-Sim; MLPerf 27 % vs hardware | its early stop is our prefix predictor (section 3): uniform kernels only |
| Sieve (Naderan-Tahan et al., ISPASS 2023, [doi](https://doi.org/10.1109/ISPASS57527.2023.00030)) | kernel | name + instruction-count tiers | assumes perfect warm-up | 1.2 %, 922x (RTX 3080) | instruction tiers break where polling dominates |
| Photon (Liu et al., MICRO 2023, [doi](https://doi.org/10.1145/3613424.3623773)) | kernel, warp, basic block | online functional simulation of sampled warps | detailed until stable | 6.83 %, up to 24.65x (MGPUSim); no atomics | compute-only kernels, not BaM's atomics and polling |
| STEM+ROOT (Chung et al., MICRO 2025, [doi](https://doi.org/10.1145/3725843.3757107)) | kernel | run-time distributions, CLT sample sizes | assumes perfect warm-up; calls GPU warm-up open | 0.36 % at 109.6x (CASIO) | run-time strata separate cold / warm passes and BFS levels; each sample needs its starting page-cache state |
| NVAS (Villa et al., HPCA 2021, [doi](https://doi.org/10.1109/HPCA51647.2021.00077)) | – | – | – | spin loops in 330 of 548 DeepBench traces | spin loops inflate instruction counts; it fast-forwards or functionally executes them |

- **Measure work, not IPC.** Spin loops turn timing differences into different instruction streams. Hence
  Alameldeen and Wood's work-related metrics (IEEE Micro 2006,
  [doi](https://doi.org/10.1109/MM.2006.73)), SimFlex's user IPC, and LoopPoint's removal of spin code
  (naive SimPoint: 25 % average error with active waiting). Section 4 finds the same issue here.
- **GPU kernel samplers profile on hardware and assume perfect warm-up** (PKA, Sieve, STEM). An SSD cannot be
  replayed under Nsight's kernel replay. BaM's page cache, locks and queues live in GPU memory, so they cross
  kernel boundaries, but their contents depend on timing.
- **No published work samples GPU-initiated I/O.** 2026 work speeds up the device side instead: the SwarmIO
  emulator and HBFSim (abstracts).
- **The closest templates:**
  - over kernels, STEM-style run-time strata;
  - checkpoints at quiescent kernel boundaries that include the SSD state;
  - inside long kernels, PKA's early stop judged on progress (CTAs, pages) rather than IPC, or time-based
    fast-forward.

## 1. Iterations

One detailed instance per kernel name, or per (name, pass): its IPC applied to the other instances'
instruction counts, as PKA and Sieve do. The two-term model fits cycles = insn / IPC + reads x t per
(name, pass) on the instances with the fewest and the most storage reads. Columns give predicted / simulated
cycles - 1, and in brackets the share of cycles simulated in detail.

| Run | Kernels | One per name | One per name and pass | Two-term |
| --- | ---: | ---: | ---: | ---: |
| pagerank, 4 KiB | 25 | +0.3 % (8 %) | +0.3 % (8 %) | -0.7 % (17 %) |
| pagerank, 512 B | 25 | +0.4 % (8 %) | +0.4 % (8 %) | +0.1 % (17 %) |
| CC, 4 KiB | 6 | +2.0 % (21 %) | +2.0 % (21 %) | +2.7 % (27 %) |
| BaM BFS, 4 KiB | 6 | -83 % (2 %) | -83 % (2 %) | -5.2 % (32 %) |
| BaM BFS, 512 B | 6 | -92 % (1 %) | -92 % (1 %) | +25 % (65 %) |
| SSSP, 4 KiB | 42 | -41 % (2 %) | -41 % (2 %) | -8.7 % (7 %) |
| SSSP, 512 B | 42 | -39 % (2 %) | -39 % (2 %) | -20 % (11 %) |
| 15 BFS, 4 KiB | 12 | +204 % (20 %) | +70 % (22 %) | -31 % (37 %) |
| 15 BFS, 512 B | 12 | +54 % (10 %) | -12 % (11 %) | -31 % (54 %) |
| 28 triangles / Jaccard | 2 | -0.2 to +0.4 % (50 %) | – | – |

- **Pagerank's iterations** read the same pages each time (2,110 reads at 4 KiB, 16,444 at 512 B). They take
  1.96-2.02 M cycles at 4 KiB and 2.08-2.09 M at 512 B. BaM's pagerank iterates until no residual exceeds the
  tolerance, at most 100 times.
- **A BFS or SSSP level's instruction count barely tracks its time.** BaM BFS levels run 78-118 M
  instructions in 88 k to 1.37 M cycles: the levels with frontier vertices wait for storage. The storage
  reads, which a functional pass could count, carry most of the difference.
- **The framework fixtures do not repeat across passes.** Their data fits the cache, so pass 1 has no I/O,
  and predicting it from pass 0 misses by +4 % (CAGRA) to +116 %. Only the triangle and Jaccard passes match,
  within 0.4 %.

## 2. Passes

The A100's pass 1 / pass 0 (bam mode, cache 1x):

| Variant | 0.5x (middle) | 2x (large) | 8x (xlarge) |
| --- | ---: | ---: | ---: |
| 01 refine | 0.01 | 0.96 | 0.99 |
| 02 IVF-flat | 0.22 | 0.78 | 1.00 |
| 03 CAGRA | 0.16 | 0.06 | 0.98 |
| 04 filter gather | 0.04 | 1.00 | 1.00 |
| 05 join gather | 0.05 | 1.01 | 1.01 |
| 06 online / replay | 0.04 / 0.01 | 0.04 / 0.01 | 1.00 / 1.00 |
| 11 IVF-PQ | 0.52 | 0.39 | 0.97 |
| 12 sort gather | 0.79 | 1.00 | 1.00 |
| 15 BFS | 0.50 | 1.03 | 1.00 |
| 25 IVF build | 0.77 | 0.97 | 1.00 |
| 28 triangles / Jaccard | 1.01 / 0.76 | 1.00 / 0.95 | 1.01 / 1.00 |

- **Once storage exceeds the cache several times, the warm pass is another cold pass.** At 8x, all 43
  variants measured fall within 0.97-1.02.
- **At 2x**, eight of the campaign's variants are within 5 %. 02, 03, 06 and 11 are not, probably because
  the data they touch fits the cache.
- **In the simulator** this is untested so far. The campaign's sim128m and sim512m runs that finish both
  passes will test it.

## 3. Inside kernels

129 kernels of at least 200 k cycles, sampled every 500 cycles. The prefix predictor takes the instruction
rate over the second half of the first x % of the kernel's time and applies it to the remaining
instructions. The kernel's instruction count is taken as known, which favours the predictor.

| Class | Kernels | Cycles | Median error, 20 % / 30 % prefix | Range, 30 % | Examples |
| --- | ---: | ---: | --- | --- | --- |
| Within 5 % at 20 % and 30 % | 46 | 16 % | 2.9 % / 1.9 % (absolute) | up to 4.3 % | sort passes, warm k-means, pagerank iterations |
| Front-loaded (half the instructions by 30 % of the time) | 35 | 44 % | -4 % / -28 % | -67 % to +104 % | 28 triangles / Jaccard, BFS levels, 04 / 05 gathers, late SSSP levels |
| Slow start | 21 | 20 % | +87 % / +25 % | -42 % to +261 % | 03 CAGRA, cold k-means and IVF scans, early SSSP levels |
| Other | 29 | 20 % | -11 % / -8 % | -43 % to +12 % | block, IVF-flat, some pagerank / CC iterations |

- **Front-loaded kernels end in stragglers.** In 28 triangles at 4 KiB, 200 of 247 CTAs finish by 9 % of
  the kernel's 27 M cycles, and the last CTA runs alone for the final 16 %.
- **The tails are cheaper to simulate.** With few warps, the simulator runs about 10x more cycles per
  second (682 cycles/s in the bulk, 6,500-8,400 in the tail).
  - After 90 % of the CTAs finish, 28 triangles still has 80 % of its cycles but 47 % of its wall time.
    Jaccard has 23 % of its cycles but 4 % of its wall time, and BFS 26-35 % but 5-13 %.
- **Slow starts:** in a cold pass the rate rises as the BaM cache fills, so a prefix that ends sooner
  over-predicts. CAGRA starts slowly in its warm pass too, so not every slow start is the cache.

## 4. Instruction counts

Dynamic instructions in BaM's waiting steps: completion polling, the second-read barrier, page acquisition,
and doorbell / ticket waits. Their loop counts follow timing, so a functional pass would count them
differently.

| Runs | 4 KiB | 512 B |
| --- | ---: | ---: |
| 11 IVF-PQ, 25 IVF build | 0.4 % | 0.5-0.6 % |
| 03 CAGRA, 15 BFS | 2.5 % | 2.8-4.7 % |
| 01 refine, 02 IVF-flat, 06 sample gather | 4.7-10 % | 4.8-11 % |
| 04 filter / 05 join gather | 10 / 13 % | 27 / 18 % |
| 28 triangles / Jaccard | 15-16 % | 16-18 % |
| pagerank, CC, SSSP, BaM BFS | 4-18 % | 6-20 % |
| 12 sort gather | 68 % (page acquisition) | 70 % |
| block microbenchmarks | 93-97 % | 93-95 % |

## 5. What the simulator would need

- **Today:**
  - Functional simulation runs one CTA at a time (`cuda_sim::gpgpu_cuda_ptx_sim_main_func` in
    `cuda-sim.cc`). A warp spinning on another CTA's lock, ticket or barrier would never return.
  - The NVMe model advances only in the timing loop (`gpu-sim.cc`, `m_nvme_device->advance`), so in
    functional mode a command never completes.
  - Checkpoints (`-checkpoint_option`) write global memory as text after a functionally run kernel, plus
    partially run CTAs' registers.
  - Resume (`-resume_option`, `libcuda/cuda_runtime_api.cc`) skips every earlier kernel and loads its saved
    memory image.
  - The GIDS storage service's checkpoint hooks return false (`snapshot` / `restore` in
    `gids_storage_service.h`). A checkpoint is therefore valid only at a quiescent point with no command in
    flight.
  - Stop options exist (`-gpgpu_max_cycle`, `-gpgpu_max_insn`, `-gpgpu_max_cta`,
    `-gpgpu_max_completed_cta`). They end the whole run, so they only serve a prefix of the last kernel
    that matters.
- **Needed for kernel-level and prefix sampling of BaM code:**
  1. Functional execution that interleaves all resident CTAs, so spin-waits make progress.
  2. A functional NVMe path: a command completes when its doorbell is written, with its data copied and its
     completion entry posted.
  3. A per-kernel choice between detailed and functional simulation, and checkpoints at kernel starts that
     include the NVMe devices.
  4. A progress measure besides raw instructions: instructions outside the waiting steps, or the
     application's own counters (items, pages).
  5. A detailed warm-up window before each measured sample. L1, L2 and TLB start cold, while the BaM cache
     and queues live in GPU memory and carry over.

## 6. What it would save in the campaign

The 34 runs estimated past the 21-day deadline hold 98,000 of the campaign's 104,000 estimated core-hours.

| Runs | Estimate | What applies | Expected |
| --- | ---: | --- | --- |
| 12 sort, sim512m (4) | 1,650-1,690 h | pass 0 only; 20-30 % prefixes of the sort passes | ~260-340 h |
| 25 IVF build, sim512m (4) / sim128m (4) | 2,940 h / 540 h | pass 0 only; prefixes of warm k-means, the rest detailed | ~900-1,000 h / ~170-180 h |
| 02 IVF-flat, sim512m 1k / 512 (2) | 520-630 h | pass 0 only | 260-315 h |
| 28 triangles, sim128m (4) | 510-580 h | pass 0 only | 255-290 h |
| 15 BFS, sim128m (4) | 510-1,030 h | pass 0 only; level sampling (5-31 % error at the fixture) would cut more | 255-520 h |
| 28 Jaccard, sim512m (4) | 1,020-1,030 h | pass 0 only | ~510 h |
| 28 triangles, sim512m (4) | 2,860-3,220 h | pass 0 only; tail stays | 1,430-1,610 h |
| 15 BFS, sim512m (4) | 9,000-18,400 h | pass 0 only; tail stays | 4,500-9,200 h |

- **Pass 0 only** needs no code: a run's PARTIAL record keeps every finished kernel. It does need the
  pass 1 = pass 0 check in the simulator.
- **Prefixes** need the fast-forward above.
- **The figures are rough.** The hours are the runner's estimates at the 11/19 speeds, and the restart
  measured some runs 2-9x slower. The prefixes assume each workload's fixture kernel classes and cycle
  shares hold at the scaled tiers.

## Recommendations

1. **Now, no code:** report sim512m runs by pass 0, with pass 1 taken from it. At sim128m do the same for
   01, 04, 05, 12, 15, 25 and 28. Check the rule on every campaign run that finishes both passes.
2. **Cheap, for later campaigns:** a BaM patch capping pagerank's iterations. Two detailed iterations
   predict the rest within 1 %, given the full iteration count, for example from a CPU reference run.
   This campaign's pagerank rows fit the deadline anyway.
3. **The enabler, a research task:** a BaM-capable fast-forward (items 1-3 of section 5). Decided
   against on 2026-11-21; not planned.
   - It allows kernel sampling: iterations, and BFS / SSSP levels by instructions and storage reads
     (STEM-style strata).
   - It also allows early-stopped samples of uniform kernels from kernel-start checkpoints, which can run in
     parallel. These follow PKA's rule, with stability judged on progress.
   - Front-loaded graph kernels need a straggler-tail model instead. Their tails are already ~10x cheaper
     per cycle.
   - No published method covers GPU-initiated I/O, so this would itself be a contribution.
