# GA100's L2 halves in the simulator: copies across the NUMA halves (2026-10-10)

An A100's L2 is two NUMA halves. A line belongs to the half next to its DRAM
(its home), and the other half keeps copies of it for its own SMs. The
2026-10-10 A100 configs first charged a fixed far-half latency on every
access to the other half's slices
(design gaps §8); this
page replaces that with copies, from the literature and from new A100
measurements, and validates them on the probes and the framework workloads.

## Sources

| Source | What it gives the model |
| --- | --- |
| [A100 whitepaper](https://images.nvidia.com/aem-dam/en-zz/Solutions/data-center/nvidia-ampere-architecture-whitepaper.pdf) | "Each L2 partition localizes and caches data for memory accesses from SMs in the GPCs directly connected to the partition"; hardware coherence |
| NVIDIA patent [US 10,915,445 B2](https://patents.google.com/patent/US10915445B2/en) | Point of coherence (home slice) and locally cached node (copy): a miss in the near half reads the home slice and keeps a copy, whether the home hit or missed; a write at a copy writes through to home; a write at home invalidates the copies (with acknowledgements); evicting the home line keeps the copies |
| NVIDIA forum, staff ([2025](https://forums.developer.nvidia.com/t/use-of-l2-cache/328183), [2026](https://forums.developer.nvidia.com/t/ncu-l2-metric-understanding/361731)) | A line read from both sides is cached in both halves, "1/2 the L2 cache capacity"; `ltcfabric` counts the requests a home slice receives from the other half |
| DGNA, [arXiv 2607.19922](https://arxiv.org/html/2607.19922v1) | A100: L2 218 / 379 cycles near / far, DRAM 385 / 546; the halves alternate every 8 KB; 62 / 46 SMs; a remote SM's first read leaves the line in both halves; `__ldcg` (`STRONG.GPU`) behaves differently from ordinary loads |
| Jin et al., [MICRO 2024](https://people.ece.ubc.ca/aamodt/publications/papers/realgpu-noc.micro2024.pdf) | `ldcg` from far-side GPCs ~400 cycles on A100; one SM to one slice 39.5 vs 26 GB/s, equal from ~8 SMs (latency, not bandwidth) |
| Luo et al., [arXiv 2501.12084](https://arxiv.org/abs/2501.12084) | A100 PCIe near / far hit 208 / 357, miss 475 / 623 cycles: one additive far term (~148) for hits and misses |
| [RRZE gpu-benches](https://github.com/RRZE-HPC/gpu-benches), [Chips and Cheese](https://chipsandcheese.com/p/nvidias-h100-funny-l2-and-tons-of-bandwidth) | One SM's weak-load chase: ~205 cycles up to ~20 MB, ~400 beyond (the copies take half the room) |
| Fan et al., [arXiv 2609.24270](https://arxiv.org/abs/2609.24270) | H200 / B200: the fabric keeps the halves coherent by replicating remote data in the local L2 |
| Accel-Sim 2.0, [arXiv 2608.22602](https://arxiv.org/abs/2608.22602) | Partitioned L2 for H100 / B200 (`-gpgpu_n_chiplet_partition`): copies in both halves, local write-through; in its code atomics run at whichever half holds the line, nothing is invalidated, 100-cycle queues; not enabled for A100 |
| NUBA (ASPLOS'23), MCM-GPU (ISCA'17), NUMA-aware GPUs (MICRO'17), [HMG](https://d1qx31qr3h6wln.cloudfront.net/publications/HierarchicalMultiGPUCoherence.pdf) (HPCA'20), SAC (ISCA'23), CARVE (MICRO'18) | Remote-data caching and coherence in multi-module GPUs; HMG: `.gpu`/`.sys` loads miss in non-home caches, atomics at home, home stores invalidate |

## The A100, measured

[`numa_probe.cu`](../AccelSim2-GIDS/gids/ubench/memory_order/numa_probe.cu)
times single accesses of one thread on an SM of each half to fresh lines
(DGNA's method: who touches a line first, then home or remote accesses by
kind); eight runs, four SM pairs both ways, on GPU 2 of the A100 80GB PCIe.
Cycles over a home SM's near L2 hit (the probe's clock overhead cancels):

| Access (side of the SM to the line's home) | A100 | What it means |
| --- | ---: | --- |
| first read from DRAM, home / remote | +246 / +416 | the far term holds for DRAM fills too |
| weak load, remote, line only at home | +162 | crosses |
| ... the next weak loads, remote (5 launches) | +7 to +9 | a copy, kept across kernels |
| `.nc` load, remote, second time | +12 | `.nc` copies like a weak load |
| `.cg` / `acquire` / `volatile` load, remote | +152 / +172 / +159 | strong loads go home |
| weak load after a remote strong load | +164 | ... and drop the copy |
| weak load, remote, after a home `.cg` load | +2 | a home strong load keeps the copy |
| atomic, remote / home with a copy / home only | +206 / +204 / +60 | atomics run at home and drop the copy |
| weak load, remote, after a home store | +165 | home stores drop the copy |
| weak load, remote, after a remote store (home-only line) | +164 | a remote store makes no copy |
| ... (line copied before the store) | +9 | an existing copy stays |
| sector 1 after a copy of sector 0 / sector 2 | +6 / +416 | copies are 64-byte half lines (as DRAM fills) |
| sectors 1, 2 after a home store to sector 0 | +166 / +165 | a store drops the whole 128-byte line's copy |

- **Against DGNA:** a remote store to a line only at home leaves no copy on
  this A100 (DGNA: a near read after it, 205 cycles).
- **Strong loads vary between runs:** a `.cg` load right after a copy is
  near in 1 of 8 runs (`relaxed.gpu` likewise), after the copy that a weak
  load left following two remote `.cg` loads in 4 of 8; a weak load after a
  remote `.cg` first touch from DRAM is near in 5 of 8. The model sends
  every strong load home.
- **Capacity**
  ([`l2_sweep.cu`](../AccelSim2-GIDS/gids/ubench/memory_order/l2_sweep.cu),
  one SM, a random chase after one pass over the buffer): weak loads stay at
  214 cycles up to 16 MB, then 257 at 24 MB, 305 at 32 MB, 345 at 40 MB;
  `.cg` loads (no copies) 284–287 up to 32 MB. Copies take room in the near
  half, as the forum's "1/2 the L2 cache capacity" says.
- **Frameworks** (campaign step 25, warm direct kernels): a median 26 % of the
  L2 sectors cross (15 % where reads are ≥ 80 % of them, up to 51 % for
  write- and atomic-heavy kernels).

## The model

| Option | A100 config | Meaning |
| --- | --- | --- |
| `-gpgpu_l2_far_sms` | the 46 SMs l2map and numa_probe put on the smaller half (interleaved in SM ids, `2-5,12-13,16-19,...`) | the SMs of the second half |
| `-gpgpu_l2_far_latency` | 163 (A100: the median of 13 first remote reads over near) | the extra ROP latency of a request that crosses |
| `-gpgpu_l2_numa_home_stride` | 8192 | a line's home half alternates every 8 KB of address |
| `-gpgpu_l2_numa_copies` | 2 | 0: every access to the other half's slices crosses (the 2026-10-10 average model); 1: copies, latency only (a directory per slice); 2: lines live in their home half's slices and channels, copies are lines of the requesting half's L2 and take its room |
| `-gpgpu_l2_numa_copy_lines` | 0 | mode 1's directory size (default: as many lines as a slice) |

Per request at the home slice's ROP queue (`memory_sub_partition::far_latency`,
[`l2cache.cc`](../AccelSim2-GIDS/gpu-simulator/gpgpu-sim/src/gpgpu-sim/l2cache.cc)):

| Request from an SM | From the line's half | From the other half |
| --- | --- | --- |
| weak or `.nc` load | near | near if the other half holds a copy of the sector; else crosses and copies the 64-byte half line |
| strong load (`.cg`, `.cv`, volatile, relaxed, acquire; the storage backend's control-word reads) | near | crosses, drops the copy |
| atomic | near, or crosses if the other half holds a copy; drops it | crosses, drops the copy |
| store | near, or crosses if the other half holds a copy; drops it | crosses; a copy there stays |

- Copies are dropped a 128-byte line at a time. Writes from no SM (SSD DMA,
  CQEs) and host writes (`cudaMemcpy` to the device, `cudaMemset`,
  [`cuda-sim.cc`](../AccelSim2-GIDS/gpu-simulator/gpgpu-sim/src/cuda-sim/cuda-sim.cc) →
  `gpgpu_sim::l2_numa_host_write`) drop them too. Page-table reads pay nothing.
- **Mode 2:** the address decoder folds each line's sub-partition and channel
  into its home half (`fold_to_numa_home`,
  [`addrdec.cc`](../AccelSim2-GIDS/gpu-simulator/gpgpu-sim/src/gpgpu-sim/addrdec.cc)),
  as an A100 keeps a line in the half next to its DRAM. A copy is a clean line
  of the sub-partition with the same index in the other half
  (`l2_cache::numa_copy_fill`, `numa_copy_present`, `numa_copy_drop`); a copy
  fill can evict that half's own lines, and a dirty victim is written back.
  A request still goes to the home slice, which serves the data; the copy only
  sets the latency.
- **Counters** (cumulative, printed after every kernel when
  `-gpgpu_l2_far_latency` is set): `L2_numa_sectors` (SM sectors),
  `L2_numa_crossed_sectors` (over the fabric; a copy fill counts its two
  sectors), `L2_numa_copy_hit_sectors`, `L2_numa_copies_made`,
  `L2_numa_copies_dropped`, `L2_numa_copy_evictions`. Their ratio per kernel
  is what the A100's `lts__t_sectors_srcunit_ltcfabric` over
  `lts__t_sectors_srcunit_tex` measures.
- With `-gpgpu_l2_far_latency 0` nothing changes; with the copies off
  (`-gpgpu_l2_numa_copies 0`) the simulator gives the average model's output
  and cycles bit for bit (a build of the previous commit against this one on
  l2map and numa_probe: 690,066 and 3,225,892 cycles).
- **Not taken from Accel-Sim 2.0's partition model:** it executes atomics at
  whichever half holds the line, never invalidates, routes every request to
  the requester's half, and cannot place 62 / 46 SMs.

## Validation

### The probe

[`numa_probe.cu`](../AccelSim2-GIDS/gids/ubench/memory_order/numa_probe.cu)
on the 108-SM config, SM pairs on both halves (A100: eight runs). A step is
near (under 75 cycles over the source's near hit), across (under 210) or a
DRAM fill:

| Simulator | Steps classed as on the A100 |
| --- | ---: |
| 2026-10-09 config (one L2: every line alike) | 42 of 107 |
| 2026-10-10 average far latency | 52 of 107 |
| copies, mode 1 | 101 of 107 |
| copies, mode 2 (the A100 configs) | 101 of 107 |

- **The six that differ:** five are DRAM fill granularity. The A100 fills a
  64-byte half line from DRAM, the simulator one 32-byte sector, so the
  sector next to one an SM just read is a DRAM fill in the simulator (+215
  over near) and an L2 hit or copy on the A100 (+4 to +7). The sixth is a
  strong-load corner: a weak load after a remote `.cg` first touch from DRAM
  is near on the A100 in 5 of 8 runs; the model crosses (+163).
- Both modes give the same classes from either SM order (`--a 0 --b 2`,
  `--a 2 --b 0`), and so does the 22-SM config; mode 1 on the final build
  repeats the workloads' build bit for bit (3,109,138 cycles).

### Capacity

[`l2_sweep.cu`](../AccelSim2-GIDS/gids/ubench/memory_order/l2_sweep.cu):
one SM chases a random cycle over the buffer after one pass with 32 lanes
(cycles per load):

| MB | A100, weak | copies 2 | copies 2 − 39 | copies 1 | A100, `.cg` | copies 2, `.cg` |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 4 | 214 | 253 | 214 | 253 | 284 | – |
| 16 | 214 | 253 | 214 | 253 | – | – |
| 20 | 227 | 255 | 215 | 253 | – | – |
| 24 | 257 | 298 | 259 | 253 | 284 | 299 |
| 28 | 286 | 326 | 287 | 253 | – | – |
| 32 | 305 | 345 | 306 | 253 | 287 | 298 |
| 40 | 345 | 384 | 345 | 269 | 320 | 316 |
| 48 | 386 | 420 | 380 | 307 | 369 | – |

- **Mode 2 reproduces the copies taking room.** Without the 39 cycles its
  weak loads carry at every size (253 against 214 at 4 MB), it gives 259,
  287, 306 and 345 at 24, 28, 32 and 40 MB, where the A100 gives 257, 286,
  305 and 345; the A100 starts to rise a little earlier (227 against 215 at
  20 MB). Mode 1 stays at 253 to 32 MB (its copies take no room); the
  2026-10-09 config has no halves (261 cycles at 4 and at 32 MB), and the
  average model charges the far latency on the other half's lines at any
  size (308 at 32 MB).
- **The 39-cycle offset is the L1 path, not the halves:** the simulator's
  weak loads pass the L1 and take 29–37 cycles more than a `.cg` load to the
  same L2 hit; on the A100 the two take the same time. The L2 latency was
  calibrated with `.cg` loads (l2map).
- `.cg` loads leave no copies: 298–299 cycles to 32 MB (A100 284–287).

### Workloads

The 47 framework variants in direct mode on the 108-SM config: kernel time
(Nsight Systems on the A100, both passes) and, for the warm pass, the share of
the SMs' L2 sectors that crossed (campaign step 25 on the A100, `L2_numa_*` in
the simulator). The 46 variants common to every run (the far-latency-0
ablation has no `louvain_level0`; mode 2 is at 1.05 over all 47 too):

| Simulator config | Kernel time, median sim / A100 | Mean abs. log error | Rel. MSE w/o case 28 | L2 sectors crossing, median (A100 0.26) |
| --- | ---: | ---: | ---: | ---: |
| 2026-10-09 (one L2) | 0.97 | 0.363 | 0.135 | – |
| 2026-10-10, far latency 0 | 0.96 | 0.368 | 0.133 | – |
| 2026-10-10, average far latency | 1.08 | 0.352 | 0.163 | ~0.5 (charged) |
| copies, mode 1 | 1.05 | 0.335 | 0.164 | 0.32 |
| copies, mode 2 (the A100 configs) | 1.05 | 0.332 | 0.162 | 0.32 |

- **Closer per variant, not at the median.** Mode 2 brings 32 of the 46
  variants closer to the A100 than the average model and has the smallest
  mean log error of the five; the median stays near 1.05 because the halves
  still add a median 9 % (the average model 10 %): fewer accesses cross (32 %
  instead of about half), but each pays the measured 163 cycles instead of
  the average's 111, which had the A100's near-latency returns folded in.
- **Crossing per variant:** r 0.56 and a mean absolute difference of 0.09
  of the sectors; reads ≥ 80 % of the sectors 0.17 (A100 0.15), more writes
  or atomics 0.36 (A100 0.35).
- **Too many crossings where a warm pass re-reads:** the simulator's block
  scheduler continues its round robin from the previous kernel, so a warm pass
  runs its blocks on other SMs, often in the other half, than the cold pass
  that left the copies (crc32's second launch starts at SM 4 instead of 0).
  The A100 places a grid alike in every launch: crc32's warm pass sends 1 %
  of its sectors across, the simulator's 50 %. Since 2026-10-11 the
  simulator does too ([follow-ups](a100_followups_20261011.md)): crc32 0.02 %,
  r 0.91 over the variants.
- **Hit probe, direct cells:** 1.13 at the median (average model 1.11,
  2026-10-09 0.88). The plain chases go back toward their 2026-10-09 values
  (1.13; average model 1.31: the copies serve them); the cells with BaM's
  software path, whose strong loads and atomics on a few metadata lines
  cross from the probe's one warp, get slower (`_sw2`: 0.90, 1.16, 1.33).

### Config probes

The calibrated probes of the A100 configs
([`sim_config_ubench.py`](../gpu_emulator/a100/sim_config_ubench.py),
[tables](../gpu_emulator/docs/data/a100_20261009/sim_config/sim_config_ubench.md))
with mode 2:

| Probe (cycles) | Simulator | A100 |
| --- | ---: | ---: |
| L2 hit from the line's half (l2map, `.cg`) | 216 | 216 |
| L2 hit from the other half (`.cg`, which the A100 returns at near latency one time in four) | 389 | 370 |
| shared TLB hit over L1, side A / side B | +123 / +172 | +121 / +174 |
| `.gpu` fence after an access / none | 401 / 161 | 339–421 / 161 |
| acquire load over relaxed | +17 | +17 |

- `mo_ubench` now runs its single-thread tests on one SM (`MO_SM`, the
  side-B SM in the simulator): one block per kernel otherwise lands on the
  next SM each time, and with the interleaved halves its relaxed and acquire
  loads ran in different halves (acquire − relaxed −146). The A100 ran them
  all remote from the probe's line (its atomics take the far latency, 379).

## What remains

| Gap | Seen in | Status |
| --- | --- | --- |
| Block placement across kernels | warm passes crossed where the A100's hit the cold pass's copies (crc32 50 % against 1 %) | modelled 2026-10-11 ([follow-ups §1](a100_followups_20261011.md#1-block-placement)): crossing share r 0.56 → 0.91 per variant |
| DRAM fill granularity | 5 probe steps: the A100 fills 64 bytes, the simulator 32 | modelled 2026-10-11 ([§2](a100_followups_20261011.md#2-dram-fills)) |
| The weak-load L1 path | weak loads took 29–37 cycles more than `.cg` to the same L2 hit (the A100: the same) | modelled 2026-10-11 ([§3](a100_followups_20261011.md#3-the-l1-path)) |
| Strong loads at near latency | the A100 returns a quarter of far `.cg` loads at near latency (l2map), and leaves a copy after some strong first touches | open: a rule for when the A100 serves a strong load near |
| Fence cost by access kind | store + fence steps (A100 339 cycles after a store, 421 after an atomic; one value in the simulator) | open (design gaps §9) |

## Reproduce

```bash
cd gpu_emulator
# the probe and the sweep on the simulator (gids/ubench/run_sim_probe.sh; %clock64 counts 4 per cycle)
bash ../AccelSim2-GIDS/gids/ubench/run_sim_probe.sh ../AccelSim2-GIDS/gpu-simulator/build/release/gpgpu-sim \
    ../AccelSim2-GIDS/gids/configs/accelsim/canonical/a100_hbm2e_full_40ch.gpgpusim.config \
    results/sim_numa_20261010/mode2_a0_b2 -- ../AccelSim2-GIDS/gids/ubench/memory_order/numa_sim --a 0 --b 2 --chunks 8 --lines 8
python3 a100/analyze_numa_probe.py --sim results/sim_numa_20261010/mode2_a0_b2 --sweep-sim results/sim_numa_20261010
# the frameworks and the hit probe in direct mode on the A100 config, then the crossing shares and the snapshot
cfg=$PWD/../AccelSim2-GIDS/gids/configs/accelsim/canonical/a100_hbm2e_full_40ch.gpgpusim.config
(cd ../benchmarks && python3 bam/run_gids.py --tree .. --gpgpusim-config $cfg --grid-sms 106 \
    --binary build_validation/gids/bam_workloads --label v108room_20261010 --no-current --modes direct)
(cd ../benchmarks/bam && python3 hit_probe.py --skip-ubench --tree ../.. --gpgpusim-config $cfg --modes direct \
    --label v108room_20261010)
python3 a100/analyze_design_gaps.py --archive-l2-fabric
python3 a100/analyze_validation.py --sim-label v108room_20261010 --snapshot
```

Data: [probe and sweep](../gpu_emulator/docs/data/a100_20261009/numa_probe/)
(`comparison.md`, the A100 runs, the simulator runs' result lines with their
effective L2 options, `bit_identity.txt`),
[crossing shares](../gpu_emulator/docs/data/a100_20261009/l2_fabric/),
[config probes](../gpu_emulator/docs/data/a100_20261009/sim_config/copies_full_40ch/).
