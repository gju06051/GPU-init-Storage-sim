# Simulator model changes and their sources

What this repository changed in the structure of Accel-Sim 2.0 / GPGPU-Sim,
which configuration knobs carry each change, and where the change's form and
its values come from: a paper, a patent, the hardware's SASS, or a
measurement on an A100 80GB PCIe (GPU 2 of a shared server).
Every option with its default and A100 value:
[configuration matrix](../AccelSim2-GIDS/gids/configs/CONFIG_MATRIX.md#options-added-for-measured-gpus).
What the changes do to the calibration:
[calibration residuals](calibration_residuals_20261012.md).

| Change | Knobs | Form from | Values from | Details |
| --- | --- | --- | --- | --- |
| [Device-code storage path](#device-code-storage-path) | `-gpgpu_nvme_*`, `GPU_UBENCH_SSD_*` | BaM, NVMe device | A100 emulator measurements | [implementation](implementation.md), [timing model](timing_model.md) |
| [Address translation](#address-translation) | `-vm_*`, [`configs/vm/`](../AccelSim2-GIDS/gids/configs/vm/) | gpgpu-sim-mcm-vm, TunneLs | Avatar and SoftWalker tables (paper profile); TunneLs RE; A100 TLB probes | [design](address_translation/design.md), [profile](address_translation/hw_profile.md) |
| [PTX memory ordering](#ptx-memory-ordering) | `-gpgpu_memory_order_model`, `-gpgpu_fence_*`, `-gpgpu_cctl_ivall_latency` | sm_80/86 SASS of CUDA 12.3 | A100 probes | [memory ordering](memory_order_timing_20261003.md) |
| [Non-blocking reductions](#non-blocking-reductions) | `-gpgpu_red_nonblocking` | sm_86 SASS | legacy implementation; A100 probes | [reductions](red_nonblocking_20261003.md) |
| [The L2's two halves](#the-l2s-two-halves) | `-gpgpu_l2_far_*`, `-gpgpu_l2_numa_*` | NVIDIA patent, DGNA, A100 whitepaper | A100 probes | [L2 halves](l2_numa_localization_20261010.md) |
| [Block placement, DRAM fills, the L1 path](#block-placement-dram-fills-the-l1-path) | `-gpgpu_cta_issue_restart`, `_stride`, `-gpgpu_l2_dram_fill_bytes`, `-gpgpu_l1_bypass_latency` | A100 probes | A100 probes | [follow-ups](a100_followups_20261011.md) |
| [Kernel launch, fences by access kind](#kernel-launch-fences-by-access-kind) | `-gpgpu_kernel_start_latency`, `-gpgpu_cta_issue_rate`, `-gpgpu_fence_latency_gpu_store`, `_atomic` | A100 probes | A100 probes | [calibration residuals](calibration_residuals_20261012.md) |
| [Fix: sectors of a partial-line request](#fix-sectors-of-a-partial-line-request) | none | GPGPU-Sim's L2 | — | calibration gaps §3 |
| [Independent thread scheduling](#independent-thread-scheduling) | `-gpgpu_simt_its`, `-gpgpu_its_loop_joins` | NVIDIA patent US 10,067,768 B2; sm_80 SASS of CUDA 12.3 | A100 `its_probe`, `queue_bench` traces | [ITS](independent_thread_scheduling_20261011.md) |
| [Fix and model: nanosleep](#fix-and-model-nanosleep) | `-gpgpu_nanosleep_min_ns`, `_scale` | — | A100 `its_probe` | [ITS §2](independent_thread_scheduling_20261011.md#2-the-model--gpgpu_simt_its) |
| [BaM's device code on the SMs](#bams-device-code-on-the-sms) | `-gpgpu_nvme_fetch_ns`, `_post_ns`; `gidsSimNvmeRegister` | BaM; the GPU emulator's service model | A100 `queue_bench` | [BaM's device code](bam_device_code_20261011.md) |
| [Atomic units](#atomic-units) | `-gpgpu_atomic_units`, `_unit_shift`, `_unit_lines`, `-gpgpu_atomic_cost_*` | the A100's L2 slices serializing a line's atomics | A100 `atomic_probe` | [residuals](calibration_residuals_20261012.md#1-atomics-on-few-lines), [refit](validation/atomic_units_20261103.md) |
| [Load scheduling in PTX](#load-scheduling-in-ptx) | `-gpgpu_ptx_hoist_mem`, `-gpgpu_ptx_hoist_regs` | ptxas's list scheduling (sm_80 SASS) | A100 Nsight Compute cycles | [residuals](calibration_residuals_20261012.md#3-loads-issued-as-ptxas-issues-them) |
| [A fence per thread group](#a-fence-per-thread-group) | `-gpgpu_its_group_fence` | independent thread scheduling | A100 `its_probe scan` | [residuals](calibration_residuals_20261012.md#4-independent-thread-scheduling), [fix](validation/group_fence_20261102.md) |
| [Stores to the L2 and the stack](#stores-to-the-l2-and-the-stack) | `-gpgpu_l1_store_interval`, `-gpgpu_cctl_ivall_keep_local`, `-gpgpu_local_mem_map` | the A100's L1TEX counters (requests to the crossbar, stack and global sectors) | A100 `local_probe` | [stack probe](data/gpu2_stack_probe_20261127/README.ko.md), [calibration](data/gpu2_stack_probe_20261127/REPORT.ko.md) |
| [Fix: generic pointers to stack and shared memory beyond 80 SMs](#fix-generic-pointers-to-stack-and-shared-memory-beyond-80-sms) | none | GPGPU-Sim's generic address windows (sized for 80 SMs) | — | [`cuda-sim.cc`](../AccelSim2-GIDS/gpu-simulator/gpgpu-sim/src/cuda-sim/cuda-sim.cc) |
| [Fix: host-thread copies and the statistics print](#fix-host-thread-copies-and-the-statistics-print) | none | GPGPU-Sim's simulation thread | — | [`gpgpusim_entrypoint.cc`](../AccelSim2-GIDS/gpu-simulator/gpgpu-sim/src/gpgpusim_entrypoint.cc) |
| [Fix: the stock launch latency in device-code runs](#fix-the-stock-launch-latency-in-device-code-runs) | `-gpgpu_kernel_launch_latency` | — | the kernel-launch calibration | [launch check](validation/launch_latency_20261026.md) |
| [Fix: extern shared arrays after the static ones](#fix-extern-shared-arrays-after-the-static-ones) | none | ptxas's sm_90 layout (CUDA 12.3) | — | [probe](../AccelSim2-GIDS/gids/ubench/ptx_loader/) |
| [Fix: dynamic shared memory in CTA limits](#fix-dynamic-shared-memory-in-cta-limits) | `-gpgpu_shmem_reserved_per_cta`, `-gpgpu_shmem_alloc_granularity` | CUDA 12.3's `cuda_occupancy.h` (sm_80) | documented; A100 `dynamic_shared` | [probe](../AccelSim2-GIDS/gids/ubench/occupancy/) |
| [Measurement: warp states and request stages](#measurement-warp-states-and-request-stages) | `-gpgpu_pc_sample_period`, `-gpgpu_uarch_trace` | profilers' PC sampling; GPGPU-Sim's `mem_fetch_status` | none: reads state only | [`uarch_trace.h`](../AccelSim2-GIDS/gpu-simulator/gpgpu-sim/src/gpgpu-sim/uarch_trace.h) |

Each GPGPU-Sim option defaults to the stock behaviour; with the new options
off a build repeats the previous commit bit for bit (checked at every step on
`l2map` and `numa_probe`,
[`bit_identity.txt`](../gpu_emulator/docs/data/a100_20261009/numa_probe/bit_identity.txt)).
Two fixes change runs anyway: a program that sleeps (the
[nanosleep fix](#fix-and-model-nanosleep) makes `nanosleep` wait its operand)
and one that launches kernels with dynamic shared memory (the
[dynamic shared memory fix](#fix-dynamic-shared-memory-in-cta-limits) counts
those bytes).
The probes are in
[`gids/ubench/memory_order/`](../AccelSim2-GIDS/gids/ubench/memory_order/).

## Device-code storage path

BaM instructions implement page-cache and queue operations on simulated SMs.
The `gids_nvme_device` endpoint observes doorbells, services commands with the
SSD envelope and posts CQ entries. See [integration](bam_device_code_20261011.md)
and [timing boundaries](timing_model.md). Timed transport and native DMA are
specified in the [I/O design](architecture/io_model.md).

## Address translation

- **Structure:** L1, GPC and shared TLBs with miss tracking, a walker pool
  and page-walk caches, PTE reads through L2 and HBM, translation before L1D.
- **Form:** re-implemented from the public gpgpu-sim-mcm-vm baseline
  (Zoon17) ([source manifest](address_translation/source_manifest.md)).
- **Values:** the paper profile's defaults from the Avatar (MICRO 2024) and
  SoftWalker (MICRO 2025) configuration tables; TunneLs (CCS 2023) reverse
  engineering;
  for `ampere_a100`, the A100's TLB probes: an L1 TLB per SM, GPC TLBs of 8
  SMs, a shared-TLB hit 53 cycles dearer from the L2's far side
  ([profile](address_translation/hw_profile.md)).
- **Since:** 80568d8 (2026-09-23); A100 topology 6110a64 (2026-10-10).

## PTX memory ordering

- **Structure:** fences, release and acquire accesses, and the L1 bypass of
  `.gpu`/`.sys` relaxed, acquire and volatile loads are timed as the SASS
  does them: `MEMBAR` + `ERRBAR` (+ `CCTL.IVALL`), `LD.STRONG`.
- **Values:** Legacy defaults remain for uncalibrated devices; the A100 configs
  take measured A100 `mo_ubench`, `mo_fence` and `mo_extra` costs. A `.gpu` fence
  counts the SM's accesses since the warp's previous fence started
  (6110a64); since 2026-10-11 its cost depends on their kind
  ([below](#kernel-launch-fences-by-access-kind)).
- **Since:** 2b0e4ea (2026-10-03).

## Non-blocking reductions

- **Structure:** a `red` (an atomic without a destination register) performs
  its read-modify-writes at issue and does not hold its warp.
- **Values:** A100 `red_probe`/`red_tp` check the non-blocking issue behavior.
  Enabled by default; current component timing is in [calibration](readme_calibration.md).
- **Since:** e431126 (2026-10-03).

## The L2's two halves

- **Structure:** the A100's L2 is two NUMA halves; a line belongs to the half
  its 8 KB chunk names, a weak load from the other half crosses once and
  leaves a copy, strong loads, atomics and stores go home, and the copies take
  room in the near half.
- **Form:** NVIDIA patent US 10,915,445 B2 (point of coherence and locally
  cached copies), the A100 whitepaper, DGNA (arXiv 2607.19922), Luo et al.
  (arXiv 2501.12084), Jin et al. (MICRO 2024), Fan et al. (arXiv
  2609.24270), NVIDIA's forum answers and Accel-Sim 2.0's partitioned L2
  ([sources](l2_numa_localization_20261010.md#sources)).
- **Values:** A100 `l2_map` (216 / 370 cycles near / far), `numa_probe`
  (107 steps), `l2_sweep` (one SM's chase by working set).
- **Since:** far latency and SM sides 6110a64 (2026-10-10); copies e21370e
  (2026-10-11).
- **Experiment, off by default:** `-gpgpu_l2_numa_copy_serialize` makes a
  line's copy fills and drops take turns at its home, as the A100's far half
  shows when it reads atomic lines with weak loads. With
  `-gpgpu_l2_numa_copy_turn_mode 3` (a turn per warp access to a line) and
  `-gpgpu_cctl_ivall_mshr 1` (no L1 merging across an acquire), 80 cycles fits
  BaM's contended hit cell and 160 the tight probe loops, also with up to
  8,000 cycles between their slot read and release, as on the A100
  ([far-L2 probes](a100_far_l2_20261026.md#the-simulators-model)). At 80 it
  leaves the 47 framework variants' validation where it was in both modes
  (BaM device code 0.93 → 0.94 of the A100's kernel time,
  [framework workloads](a100_far_l2_20261026.md#the-framework-workloads)).

## Block placement, DRAM fills, the L1 path

- **Block placement:** every launch of a grid places its blocks alike, one
  SM per TPC first (A100 `cta_place`).
- **DRAM fills:** an L2 read miss fetches the 64-byte half line, a strong
  load from the other half its sector (A100 `dram_fill` under Nsight
  Compute: 2.00 and 1.55 DRAM sectors per sector asked).
- **L1 path:** `.cg`, strong and atomic accesses spend the L1 pipeline's
  cycles too (A100: a `.cg` and a weak load take the same time to an L2 hit;
  an L1 hit 46.3 cycles).
- **Since:** 1892f0c (2026-10-11).

## Kernel launch, fences by access kind

- **Kernel launch:** a kernel waits `-gpgpu_kernel_start_latency` cycles
  after its launch before its first block (counted in its time), and the GPU
  issues at most `-gpgpu_cta_issue_rate` blocks per cycle. A100
  `kernel_launch` under Nsight Systems: an empty one-block kernel takes
  0.9–1.0 µs, and every block of up to 256 threads adds 1.03 cycles; 1,690
  cycles and 0.97 blocks per cycle reproduce grids of 108–10,800 blocks.
- **Fences by access kind:** an explicit `.gpu` fence costs 338 cycles after
  stores alone, 401 after a load and 421 after an atomic or reduction (A100
  `mo_fence`). A release access's
  `MEMBAR` keeps the one value (A100 `mo_ubench`: `st.release` 423,
  `atom.release` 772).
- **Since:** this page's commit (2026-10-11).

## Fix: sectors of a partial-line request

- **Bug:** the L2 split a request for part of a line into sector requests at
  the request's address + 32 × the sector's index, so the sectors of an upper
  64-byte half (address line + 64) went to the next line. They now go to the
  line's base + 32 × the index (`breakdown_request_to_sector_requests`).
- **Effect here:** none. With the canonical configs every request that
  reaches the split is one 32-byte sector; the fixed build repeats the old
  one on `half_line`, `l2map` and `numa_probe`.
- **Since:** this page's commit (2026-10-11).

## Independent thread scheduling

- **Structure:** `its_simt_stack` in place of the post-dominator stack: a
  warp is a list of thread groups and convergence barriers; a divergent
  branch opens a barrier at its post-dominator, the warp issues from one
  group until it yields, waits, sleeps or exits and then from the next; a
  yield (a spinning loop's back edge, `nanosleep`) takes its threads out of
  their barriers; `shfl/vote/match.sync` and `bar.warp.sync` wait for each
  lane's member mask. With `-gpgpu_its_loop_joins` a branch that breaks out
  of a loop reconverges inside the loop body.
- **Form:** NVIDIA patent US 10,067,768 B2 (convergence barriers; a thread
  that yields no longer holds one; structured paths depth first, yielded ones
  round robin); the Volta whitepaper; the A100's SASS of BaM's queue code and
  of the probes (`BSSY`/`BSYNC` at joins, `BREAK`, `YIELD` in loops with an
  atomic or a strong load).
- **Values:** none to fit: the A100's lane-by-lane `queue_bench` trace and
  `its_probe` (`release`, `scan`, `chains`, `merge`) check the behaviour.
- **Default:** off (`-gpgpu_simt_its 0`); the canonical A100 configs set it
  with `-gpgpu_its_loop_joins 1`. On the framework kernels it changes case
  28 alone (Jaccard 4.85 → 0.88 of the A100, triangle count 4.18 → 0.74);
  the other 45 variants stay within 2 %.
- **Since:** this page's commit (2026-10-11).

## Fix and model: nanosleep

- **Bug:** `issue_warp` read `nanosleep`'s operand from the static
  instruction, which the functional model never writes (it fills the issued
  copy), so every PTX `nanosleep` took no time: BaM's back-off never waited.
- **Model:** a sleep lasts `max(-gpgpu_nanosleep_min_ns, _scale × operand)`
  (A100: 997 ns and 1.99; `its_probe sleep`: 1,406 cycles for any operand up
  to 512 ns, 11,497 for 4,096). Defaults 0 and 1: the operand; the
  canonical A100 configs set the A100's values.
- **Since:** this page's commit (2026-10-11).

## BaM's device code on the SMs

- **Structure:** a simulator-side NVMe device (`gids_nvme_device`) for
  programs that run BaM's own page cache and queue code on the simulated SMs:
  it snoops the doorbell stores of BaM's `st.mmio`, fetches commands from the
  SQs in simulated memory, serves them with the GPU emulator's service model
  and writes the payload and completion entries (into the L2, as a copy
  engine's writes); registered through a host ABI
  ([`nvme_sim_abi.h`](../AccelSim2-GIDS/gids/include/gids/nvme_sim_abi.h)).
  The PTX front end gained `match.any/all.sync`, `ld/st.mmio`,
  `%globaltimer` and a 64-bit `%clock64`.
- **Form:** BaM's protocol; the GPU emulator's device model
  ([`emu_service.h`](../gpu_emulator/include/emu_service.h)).
- **Values:** the emulator's turnaround on the A100 (`queue_bench`, one
  lane: a doorbell seen 0.9 µs after the store, a completion posted 1.7 µs
  after it is due).
- **Since:** this page's commit (2026-10-11).

## Atomic units

- **Structure:** an SM's global atomic is performed by one of N units, the
  unit chosen by the address's 512-byte chunk (consecutive chunks to
  consecutive units). A unit serves one request at a time: an atomic on one
  of the last four lines it served costs `-gpgpu_atomic_cost_hit` L2
  cycles, else `_red` (a reduction), `_ret` (an atomic returning its old
  value) or `_cas`; the L2 holds the reply until the unit has done it. A
  warp's lanes on one word are already separate requests (GPGPU-Sim's
  atomic coalescing). Reductions draining through a busy unit count as
  progress for the deadlock check.
- **Form:** the A100's L2 slices: one line's atomics run one after another,
  adjacent lines share a slice, two lines on one slice are not faster than
  one (`atomic_probe`, 2026-10-09).
- **Values:** 80 units (the A100's slices), 512 B, 1.30 / 2.1 / 2.9 / 5.8
  cycles: `atomic_probe` per operation, each side without its launches'
  fixed time (one word, one sector, 2–32 adjacent lines; the 4,096-line
  target at saturation).
- **Refit (2026-11-03):** 66d8a40 fitted 1.25 / 1.6 / 2.9 / 5.8 to whole
  launches. The A100's CUDA-event time carries ~5 µs around each launch,
  and the simulator ran 2–8× fewer atomics a thread
  ([atomic units](validation/atomic_units_20261103.md)).
- **Default:** off (`-gpgpu_atomic_units 0`); the canonical A100 configs set
  it.
- **Since:** this page's commit (2026-10-12).

## Load scheduling in PTX

- **Structure:** each straight run of a function's PTX (between labels,
  branches, barriers, fences, warp-synchronous instructions, clock reads and
  strong loads) is rescheduled once at load time: an instruction goes when
  everything it depends on has (registers read, registers read or written
  by it, and memory operations in their order), the loads and atomics and
  the arithmetic that feeds them first, as long as the results issued ahead
  and not yet read fit a register budget (`-gpgpu_ptx_hoist_regs`, 32-bit
  registers); a further load waits behind the arithmetic.
- **Form:** ptxas's list scheduling: an unrolled FP64 reduction's four
  `LDG.E.64` issue back to back, then its four `DADD`s, where PTX
  interleaves them; GPGPU-Sim's in-order issue exposed each load's latency.
  ptxas holds loads back where registers run short: `q1_finish`'s 20 loads
  a straight run go 6 at a time.
- **Values:** the budget, 8 registers: the median, over the framework
  kernels where ptxas holds loads back, of the most result registers it
  keeps pending (sm_80 SASS, [`sass_load_window.py`](../gpu_emulator/a100/sass_load_window.py),
  [data](../gpu_emulator/docs/data/a100_20261009/hoist/)); checked against
  the A100's kernel times (4 undoes the FP64 reductions, none overshoots
  `q1_finish` 3×).
- **Default:** off (`-gpgpu_ptx_hoist_mem 0`, `-gpgpu_ptx_hoist_regs 0`: no
  budget); the canonical A100 configs set 1 and 8.
- **Since:** this page's commit (2026-10-12).

## A fence per thread group

- **Structure:** under independent thread scheduling a fence holds the
  thread group that issued it (the group sleeps until the fence is done)
  when the warp has no store, reduction or load in flight to drain; else
  the whole warp waits, as before.
- **Form and values:** the A100's `its_probe scan` with a fence before each
  atomic: 1,144 cycles a lane (1,450 when the fence held the warp; 1,157 on
  2026-10-12, with the bug fixed below; 985 since the fix).
- **Default:** off (`-gpgpu_its_group_fence 0`); the canonical A100 configs
  set it. `-gpgpu_its_yield_load` (a spinning loop whose first access is a
  load yields after it, as ptxas places YIELD) stays an experiment: the
  `release` probe comes closer (1.54 → 1.23), `scan` falls to 0.76.
- **Since:** this page's commit (2026-10-12).
- **Fix (2026-11-02):** until then the group never slept.
  `its_simt_stack::update` applied a pending wake only to `nanosleep`, so a
  fence with nothing in flight took no time: `mo_ubench`'s lone `.gpu` and
  `.sys` fences took 8 and 18 cycles a step, against the A100's 168 and
  2,502 ([core-operation probes](validation/core_probes_20261027.md)). Now
  the group sleeps until the fence is done: 167 and 2,502. The 47 framework
  variants in BaM device code repeat cycle for cycle (the direct runs issue
  no fence); `scan` falls to 0.86 of the A100
  ([group-fence fix](validation/group_fence_20261102.md)).

## Stores to the L2 and the stack

- **Structure:** three parts. (1) The L1's write-through store sectors
  leave its request queue one every `-gpgpu_l1_store_interval` cycles; the
  queue stays a FIFO, so a store waiting for its turn holds the read
  requests behind it, and a full queue holds the L1's next store (not its
  loads' hits). The interval is the net rate: a store that the simulated
  interconnect refuses keeps building its turn, so the interconnect's own
  contention does not add to it; an idle queue keeps one turn. (2) With
  `-gpgpu_cctl_ivall_keep_local` an L1 invalidation (CCTL.IVALL after an
  acquire or a fence) leaves the sectors of thread-local memory that the
  SM's own stores wrote; a stack line that was evicted and fetched back is
  dropped like any fetched line. (3) `-gpgpu_local_mem_map 0` (GPGPU-Sim's
  older layout) puts an SM's stack words side by side, so its stack lines
  spread over all four L1 sets; in the default layout the lines of 64-thread
  CTAs fall in two sets (one for 32-thread CTAs), half the L1.
- **Form:** Nsight Compute on an A100 running `local_probe` (loops of
  `LDL` / `STL` and of global loads and stores, 2 to 64 warps an SM). Every
  store sector goes to the L2
  (`l1tex__m_l1tex2xbar_write_sectors_mem_lg_op_st`); with every SM storing
  an SM's request interface to the crossbar is active one cycle a sector and
  stalled about as long again (`l1tex__m_l1tex2xbar_req_cycles_active` /
  `_stalled`), for stack and global stores alike, while loads take one
  request a cycle and run beside the stores (19 loads + 7 stores cost what
  the 7 stores do). Under an acquire per iteration the global loads all miss
  and the stack reloads hit (72.6 of 76.0 sectors). 155 KB of stack lines on
  an SM hit 99.9 %.
- **Values:** 2.05 cycles a store sector, from 32 and 64 warps an SM
  (1.99-2.08 a sector, 2.07 under Nsight Compute); with more waves the A100
  passes one in 1.87-1.92. Whether one SM storing alone would pass a sector a
  cycle was not measured: all 108 SMs stored in every cell.
- **Default:** off (`-gpgpu_l1_store_interval 0`,
  `-gpgpu_cctl_ivall_keep_local 0`, `-gpgpu_local_mem_map 1`); the canonical
  A100 configs set 2.05, 1 and 0. Kernels without stores are unchanged by the
  first, kernels without stack accesses by the other two.
- **Workloads:** a kernel's stack traffic comes from ptxas (register spills
  under `__launch_bounds__`), not from its PTX. BaM's `cache` program built
  with `SIM_SM80_READ_APPS=cache` now carries the stack accesses of its
  `bam_ptr` loop (341 loads and 162 stores a warp per page on sm_80;
  [`cache.patch`](../AccelSim2-GIDS/gids/bam_compat/patches/cache.patch)).
- **Effect:** BaM's all-hit `cache` pass at 1 M threads went from 0.34 to
  0.96 of the A100's time (448.4 against 466.9 us); one wave of 8-64 warps an
  SM is still 4-39 % fast, 2 warps an SM 10-43 % slow
  ([calibration](data/gpu2_stack_probe_20261127/REPORT.ko.md)). The README's
  validation groups moved by less than 0.01
  ([rerun](validation/storepath_20261130.md)).
- **Since:** this page's commit (2026-11-28).

## Fix: generic pointers to stack and shared memory beyond 80 SMs

- **Structure:** GPGPU-Sim's generic address windows for thread-local and
  shared memory are sized for 80 SMs. On SM 80 and above a generic pointer to
  a stack variable (an array passed by address, a volatile local) fell into
  the shared window or the heap and the access aborted
  (`generic_to_shared: Assertion isspace_shared`). SMs 0-79 keep their
  windows and addresses; higher SMs get tagged ranges above them.
- **Form:** none (a fix). Programs that address their stack only through
  the stack pointer on SMs below 80 run as before; the 108-SM A100 and
  132-SM H100 configs need it for kernels that take a local's address.
- **Since:** this page's commit (2026-11-28).

## Fix: host-thread copies and the statistics print

- **Bug:** `cudaMemset`, `cudaMemcpy2D`, `cudaMemcpyToArray` and
  `cudaHostGetDevicePointer`'s snapshot run on the host thread, not as stream
  operations, and update the L2 model there (copy-engine tag warming, dropped
  NUMA copies). A default-stream launch returns when its kernel finishes,
  while the simulation thread still drains and prints the window, so such an
  update fell before or after the kernel's statistics by thread scheduling.
  BaM cc's `cudaMemset` after each kernel drops 16 copies: in runs of one
  build, the graph cc preflight's (`nvm_cc_bench_1_intel`)
  `L2_numa_copies_dropped` after its third kernel read 2,772 or 2,756, after
  its fifth 5,252 or 5,236.
- **Fix:** an update that arrives while a window is open is queued and made
  when the window closes. A window's statistics are printed when the host
  thread next hands the simulator work, synchronizes the device, calls the
  GIDS storage or NVMe API, or exits (`GPGPUsim_ctx::host_perf_update`,
  `print_pending_stats`), so a kernel's block counts the host's writes up to
  its next request, as most runs did before. The host thread never waits, so
  no stream operation starts at another cycle.
- **Effect here:** the cc row prints 2,655, 2,756, 2,772, 5,004, 5,252 and
  5,268 in every run, also with each `cudaMemset` delayed by 200 ms; cycles
  and every other line are unchanged, and so are the 16 BaM preflight rows
  (`summary.csv` and stdout).
- **Since:** fd27a01 (2026-10-26).

## Fix: the stock launch latency in device-code runs

- **Bug:** the start latency was fitted with SM80_A100's 5,000 launch cycles
  zeroed, which only the legacy GIDS runner did. Device-code runners copy the
  canonical config unchanged, so each kernel took 3.5 µs too long.
- **Fix:** the A100 configs set `-gpgpu_kernel_launch_latency 0`.
- **Effect here:** device-code kernels lose 5,000 cycles each. Cold kernels
  that wait on the SSD also move further, in both directions. Direct runs and
  the previous config repeat m13 exactly. Over the 47 framework variants, BaM
  device code's median kernel time falls from 0.93 to 0.88 of the A100
  ([launch check](validation/launch_latency_20261026.md)).
- **Since:** this page's commit (2026-10-26).

## Fix: extern shared arrays after the static ones

- **Bug:** the PTX loader put a module-scope `.extern .shared` array at the
  shared offset reached where it was declared, with no size, and a kernel's
  own `.shared` arrays start from that same offset. CUDA 12 moves a
  `__shared__` variable that one kernel uses into that kernel, so a kernel
  with both static and `extern __shared__` arrays had them overlap. Parboil
  SAD (static `frame_loc`, extern `sad_loc`) got 2,445,438 of 2,946,834 SADs
  wrong.
- **Fix:** an extern shared array has no storage of its own. Each use
  resolves to the running kernel's dynamic shared memory: the end of the
  kernel's static shared memory, rounded up to the largest `.align` of the
  module's extern arrays. ptxas places it there (sm_90, CUDA 12.3), and it
  compiles a `.func` once per calling kernel, so a callee uses its caller's
  base (`function_info::extern_shared_base`, `get_operand_value`).
- **Effect here:** the
  [`extern_shared`](../AccelSim2-GIDS/gids/ubench/ptx_loader/extern_shared.cu)
  probe failed and now passes, also through a callee that is not inlined.
  SAD with the upstream layout now matches Parboil's `out.bin` byte for
  byte. In both, cycles and every other statistic line are unchanged. CTA
  limits do not change: they count ptxas's static `smem`, and the launch's
  dynamic bytes were not counted then
  ([next fix](#fix-dynamic-shared-memory-in-cta-limits)). The 16 BaM preflight rows declare no
  shared memory and are unchanged (`summary.csv`, stdout in order).
- **Since:** this page's commit (2026-10-27).

## Fix: dynamic shared memory in CTA limits

- **Bug:** a launch's dynamic shared bytes (`<<<grid, block, bytes>>>`,
  `cuLaunchKernel`'s `sharedMemBytes`, a device launch's `sharedMemSize`)
  stopped at `kernel_config`. CTA limits, concurrent-kernel occupancy, the
  L1 carve-out and `cudaOccupancyMaxActiveBlocksPerMultiprocessor` counted
  ptxas's static bytes only. CTAs with 20 KB of dynamic shared memory ran 16
  to an SM, where an A100 holds 7, and left all 192 KB to the L1.
- **Fix:** `kernel_info_t` carries the launch's bytes, and each CTA holds
  them on top of its static bytes. A CTA that uses shared memory also holds
  the driver's reserve, rounded up to the allocation unit
  (`-gpgpu_shmem_reserved_per_cta`, `-gpgpu_shmem_alloc_granularity`;
  default 0: static + dynamic). A CTA without shared memory holds none, as
  before. The A100 configs set 1 KB and 128 B and add the 100 and 132 KB
  carve-outs, as CUDA 12.3's `cuda_occupancy.h` gives them for sm_80. The
  `GIDS kernel resources` line shows `dynamic_smem=` and `reserved_smem=`
  for a launch that has them.
- **Effect here:** the
  [`dynamic_shared`](../AccelSim2-GIDS/gids/ubench/occupancy/dynamic_shared.cu)
  probe's CTAs (0 to 48 KB dynamic, 8 KB static) now reside as many to an SM
  as the occupancy calculator and an A100 say, in all 9 cases, also with
  `-gpgpu_concurrent_kernel_sm 1`. Before, 6 of 9 ran 16 to an SM. The 16
  BaM preflight rows declare no shared memory and are unchanged. The
  framework's `ivf_scan` (case 02, 1 KB a CTA) and `covariance_chunks`
  (case 19 `pca`, 32 KB a CTA) now leave the L1 184 and 128 KB, but their
  fixture rows keep every cycle and statistic (`bam` and `direct`): at most
  3 CTAs share an SM, and the data fits the smaller L1. Larger inputs, the
  `gpu_benchmark` proxies with dynamic arrays and GZswap's SAD (once the UVM
  branch has this fix) can change.
- **Since:** this page's commit (2026-10-27).

## Measurement: warp states and request stages

- **What:** options that observe the simulation and change nothing in it.
- **Warp states** (`-gpgpu_pc_sample_period N`, `-gpgpu_pc_sample_file`):
  every N core cycles each scheduler counts each of its warps' state at its
  next PC, as a profiler's PC sampling names stall reasons. The states are
  eligible, long or short scoreboard, branch, barrier, membar, memory order,
  atomic, nanosleep, asynchronous wait, storage-blocked, drain, issue gate
  and no instruction. `<file>.map` maps each PC to its PTX line.
- **Request stages** (`-gpgpu_uarch_trace 1`, `-gpgpu_uarch_trace_file`):
  - Each memory request's life, creation to deletion, is split into:
    - the time before its translation;
    - the translation (the `gpu_vm` request latency);
    - the wait to enter the L1 or the interconnect;
    - the SM-local time;
    - a secondary L1 miss's wait for another request's fill;
    - each `mem_fetch_status` after that.
  - Per request class (load, store, atomic, page-walk read, storage path, …)
    the stages sum to the lifetimes. Translation's share of each request's
    life is also histogrammed.
  - With PC sampling, a warp that waits on a long-scoreboard register also
    records the stage of the request it waits for: the oldest of its warp's
    live requests that writes that register. A warp waiting on atomics, a
    membar or memory order records its oldest live request instead.
  - A translation in progress names its structure: the L1 TLB's MSHR, the
    GPC TLB, the L2 TLB, the walk queue or a walker.
- **SSD lifecycle:** the `gids_nvme_lifecycle` line, next to each SSD's
  statistics, gives its busy time, its rate wait, the commands in the device
  over time, and how late completions are consumed.
- **Validation (2026-11-21):** five runs with address translation off and
  on: BaM's `array` and `block` with one thread and with two warps, and the
  framework fixtures 06 replay and 04 filter gather.
  - With both options off, the 2,097 to 22,129 statistics of each run are
    identical to c6837ccb's.
  - With both on, they are identical to off.
  - Every request class's stage cycles sum to its lifetime exactly.
- **Since:** this page's commit.

## Sources

The model draws on the following papers and patents. [Project attribution](../README.md#attribution-and-licenses)

- BaM: Qureshi et al., *GPU-Initiated On-Demand High-Throughput Storage
  Access in the BaM System Architecture*, ASPLOS 2023.
- GIDS: Park et al., *Accelerating Sampling and Aggregation Operations in GNN
  Frameworks with GPU Initiated Direct Storage Accesses*, PVLDB 2024.
- NVIDIA, *A100 Tensor Core GPU Architecture* (whitepaper), 2020.
- NVIDIA patent US 10,915,445 B2 (L2 point of coherence and copies).
- NVIDIA patent US 10,067,768 B2, *Execution of divergent threads using a
  convergence barrier*, and NVIDIA, *Tesla V100 GPU Architecture*
  (whitepaper), 2017 (independent thread scheduling).
- DGNA, arXiv 2607.19922; Luo et al., arXiv 2501.12084; Fan et al., arXiv
  2609.24270; Jin et al., MICRO 2024 (A100 L2 halves and the NoC); NVIDIA's
  forum answers, RRZE gpu-benches and Chips and Cheese (the halves' copies);
  HMG, HPCA 2020, and the multi-module GPU work behind it
  ([L2 halves sources](l2_numa_localization_20261010.md#sources)).
- TunneLs (CCS 2023), Avatar (MICRO 2024), SoftWalker (MICRO 2025),
  gpgpu-sim-mcm-vm (translation).

Measurements: [A100 results](../gpu_emulator/docs/a100_results_20261009.md),
[Memory ordering](memory_order_timing_20261003.md),
[config probes](../gpu_emulator/docs/data/a100_20261009/sim_config/sim_config_ubench.md)
([on the current model](../gpu_emulator/docs/data/a100_20261009/sim_config/sim_config_ubench_20261027.md)).
