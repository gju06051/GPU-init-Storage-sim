# GPU configuration matrix

For BaM experiments on the full A100, the [campaign guide](campaigns/bam_a100/README.md)
links the editable settings, workload rows and launcher.

The default device-code runner uses the full 108-SM A100 configuration.
SSD service and turnaround options are documented in the
[timing model](../../../docs/timing_model.md).

## Non-power-of-two full-HBM indexing

The A100 full40 config has `40 * 4 = 160` L2 subpartitions and the H100 full80
config has `80 * 2 = 160`. Both must use
`-gpgpu_memory_partition_indexing 6` (IPoly-Modulo). AccelSim derives a
32-entry power-of-two factor and a modulo factor of 5, so the implementation
uses **5-way modulo offsets across 32 hashed groups**. Plain IPoly rounds the
domain to 256 and asserts on the first allocation copy. The one-stack configs
have 32 subpartitions and continue to use indexing 2.

## Canonical AccelSim Configs

| Config | Geometry | Use |
| --- | --- | --- |
| `accelsim/canonical/a100_hbm2e_1stack_8ch.gpgpusim.config` | 22 SMs, 8 memory partitions, 8 MiB L2 | A100 1-stack native GIDS smoke |
| `accelsim/canonical/a100_hbm2e_full_40ch.gpgpusim.config` | 108 SMs, 40 memory partitions, 40 MiB L2 | A100 full native GIDS sweep; IPoly-Modulo (6) |
| `accelsim/canonical/h100_sxm_hbm3sid_1stack_16ch.gpgpusim.config` | 26 SMs, 16 memory partitions, 10 MiB L2 | H100 1-stack native GIDS comparison |
| `accelsim/canonical/h100_sxm_hbm3sid_full_80ch.gpgpusim.config` | 132 SMs, 80 memory partitions, 50 MiB L2 | H100 full native GIDS comparison; IPoly-Modulo (6) |
| `accelsim/canonical/rtx5090_gddr7_1of8_8ch.gpgpusim.config` | 21 SMs, 8 memory partitions, 12 MiB L2 | future GPU comparison |
| `accelsim/canonical/rtx5090_gddr7_full_64ch.gpgpusim.config` | 170 SMs, 64 memory partitions, 96 MiB L2 | future GPU comparison |

- **SHFL latency (2026-10-02).** The SM80/SM90 tested configs give five of the
  six integer opcode fields, `<ADD,MAX,MUL,MAD,DIV,SHFL>`, so SHFL used to be
  read from uninitialized stack memory: tens of thousands of cycles per
  shuffle, different in every run.
  - The canonical configs now set SHFL to 24 cycles latency and 4 cycles
    initiation. A100 `shfl_probe` measures 23.9 / 3.5 cycles
    ([records](../../../gpu_emulator/docs/data/a100_20261009/config_ubench/cfg_shfl/)).
  - These values have not been measured on H100 or RTX 5090.
  - A config that still omits a field gets the option default (SHFL 32 / 4)
    and a warning.

## Options added for measured GPUs

GPGPU-Sim options this repository added, or whose canonical values it
measured, so that the simulator reproduces the A100. Each
default keeps the stock behaviour; the canonical configs set them
([`generate_canonical_accelsim_configs.py`](../scripts/generate_canonical_accelsim_configs.py)).
Why each exists and where its value comes from:
[model changes](../../../docs/simulator_model_changes.md).

| Option | Default | A100 configs | What it models | Measured with |
| --- | ---: | ---: | --- | --- |
| `-gpgpu_memory_order_model` | 1 | 1 | PTX memory ordering: fences, release and acquire accesses; strong loads bypass the L1 | A100 `mo_ubench` |
| `-gpgpu_fence_latency_cta` / `_gpu` / `_gpu_idle` / `_sys` | 7 / 320 / 198 / 2210 | 7 / 400 / 160 / 2495 | `.cta` fence; `.gpu` fence after a load or none since the warp's last fence; `.sys` fence | Legacy defaults; A100 `mo_fence` |
| `-gpgpu_fence_latency_gpu_store` / `_atomic` | 0 (= `_gpu`) | 338 / 420 | an explicit `.gpu` fence after stores alone / after an atomic or reduction (a release access keeps `_gpu`) | A100 `mo_fence`, `mo_ubench` |
| `-gpgpu_fence_interval_cta` / `_gpu`, `-gpgpu_cctl_ivall_latency` | 7 / 9, 6 | 7 / 9, 13 | fences per SM; the L1 invalidation after an acquire | A100 `mo_ubench` |
| `-gpgpu_red_nonblocking` | 1 | 1 | a reduction does not hold its warp | A100 `red_probe`, `red_tp` |
| `-gpgpu_l1_latency`, `-gpgpu_l1_bypass_latency` | 1, 0 | 22, 22 | an L1 hit; `.cg`, strong and atomic accesses pass the L1 pipeline too | A100 `mo_ubench`, `numa_probe` |
| `-gpgpu_l2_rop_latency` | 85 | 170 | an L2 hit from the SM's half (with the bypass latency) | A100 `l2_map` |
| `-gpgpu_l2_far_sms`, `-gpgpu_l2_far_latency` | none, 0 | 46 SMs, 163 | the L2's two halves and the cost of crossing them | A100 `l2_map`, `numa_probe` |
| `-gpgpu_l2_numa_copies`, `_home_stride`, `_copy_lines` | 0, 0, 0 | 2, 8192, 0 | each half keeps copies of the other's lines; homes alternate every 8 KB | A100 `numa_probe`, `l2_sweep` |
| `-gpgpu_l2_numa_copy_serialize`, `_turn_mode` | 0, 0 | 0, 0 | experiment: a line's copy fills and drops take turns of this many L2 cycles at its home; a weak load from the other half that makes or reads a copy waits for them. Turn mode 3: a warp instruction's sectors share a turn, which starts when the request reaches the L2 (80 with mode 3 and `-gpgpu_cctl_ivall_mshr 1` fits BaM's contended hit cell) | A100 [far-L2 probes](../../../docs/a100_far_l2_20261026.md#the-simulators-model) |
| `-gpgpu_cctl_ivall_mshr` | 0 | 0 | experiment: the L1 invalidation after an acquire or a fence also covers misses in flight (a later load does not merge into them; their fills leave no line) | A100 far-L2 probes (per-warp cost flat in warps and lanes) |
| `-gpgpu_l1_store_interval` | 0 | 2.05 | cycles between the store sectors an SM's write-through L1 sends to the L2 (0: one request a cycle, stores included); a waiting store holds the read requests behind it | A100 [`local_probe`](../../../docs/data/gpu2_stack_probe_20261127/README.ko.md) under Nsight Compute |
| `-gpgpu_cctl_ivall_keep_local` | 0 | 1 | the L1 invalidation after an acquire leaves the stack sectors the SM's own stores wrote | A100 `local_probe` (stack reloads hit 95.5 % under an acquire per iteration, global loads 0 %) |
| `-gpgpu_local_mem_map` | 1 | 0 | 0: an SM's stack words lie side by side, so its stack lines use all four L1 sets (the default layout puts a 64-thread CTA's lines in two of them) | A100 `local_probe` (99.9 % of stack reloads hit with 155 KB of stack lines on an SM) |
| `-gpgpu_l2_dram_fill_bytes` | 0 | 64 | an L2 read miss fetches the 64-byte half line | A100 `dram_fill` (Nsight Compute) |
| `-gpgpu_cta_issue_restart`, `_stride` | 0, 1 | 1, 2 | every launch places its blocks alike, one SM per TPC first | A100 `cta_place` |
| `-gpgpu_cta_issue_rate` | 0 (one per SM) | 0.97 | blocks the GPU issues per cycle | A100 `kernel_launch` (Nsight Systems) |
| `-gpgpu_kernel_start_latency` | 0 | 1690 | a kernel's cost on the GPU before its first block | A100 `kernel_launch` (Nsight Systems) |
| `-gpgpu_simt_its`, `-gpgpu_its_loop_joins` | 0, 0 | 1, 1 | independent thread scheduling: convergence barriers that yielding threads leave, one group of a warp at a time, warp-synchronous instructions waiting for their member masks; a branch that breaks out of a loop reconverges inside it and its breaking threads after it | A100 `its_probe`, `queue_bench` traces, SASS, case 28's Nsight Compute counts |
| `-gpgpu_its_taken_first`, `-gpgpu_its_yield_after_load` | 0, 0 | 0, 0 | experiments: the taken path first; yield after the loop's first load | A100 `its_probe` |
| `-gpgpu_nanosleep_min_ns`, `_scale` | 0, 1 | 997, 1.99 | a `nanosleep` lasts max(min, scale × operand) ns | A100 `its_probe sleep` |
| `-gpgpu_nvme_fetch_ns`, `_post_ns` | 0, 0 | 0, 0 (runs against the A100's emulator: 900, 1700) | the SSD of BaM's own device code: doorbell store to command fetch, due time to completion entry | A100 `queue_bench` |
| `-gpgpu_pc_sample_period`, `_file` | 0, `gids_pc_samples.tsv` | 0 (campaigns: 64) | measurement only: every N cycles each warp's state at its next PC, and with `-gpgpu_uarch_trace` the stage of the request it waits for | — |
| `-gpgpu_uarch_trace`, `_file` | 0, `gids_uarch_requests.tsv` | 0 (campaigns: 1) | measurement only: each memory request's life split into translation, SM and memory stages per request class ([`uarch_trace.h`](../../gpu-simulator/gpgpu-sim/src/gpgpu-sim/uarch_trace.h)) | — |
| `-gpgpu_its_group_fence` | 0 | 1 | with ITS, a fence holds only the thread group that issued it when the warp has nothing in flight to drain; the group sleeps until the fence is done (fixed 2026-11-02) | A100 `its_probe scan` with fences, `mo_ubench` lone fences |
| `-gpgpu_its_yield_load` | 0 | 0 | experiment: a spinning loop whose first memory access is a load yields after it (ptxas's YIELD) | A100 `its_probe` (release closer, scan further) |
| `-gpgpu_ptx_hoist_mem` | 0 | 1 | a straight run's loads and atomics issue ahead of the arithmetic that does not feed them, as ptxas schedules them (a list scheduler over each basic block's dependences; memory operations keep their order) | A100 SASS of the FP64 reductions, Nsight Compute cycles |
| `-gpgpu_ptx_hoist_regs` | 0 | 8 | with `-gpgpu_ptx_hoist_mem`: at most this many 32-bit registers of load and atomic results issued ahead and not yet read; a further load waits behind the arithmetic, as ptxas's register-limited schedule (0: no limit) | sm_80 SASS of the framework kernels (`a100/sass_load_window.py`: 8 registers, the median where ptxas holds loads back) |
| `-gpgpu_atomic_units`, `_unit_shift`, `_unit_lines` | 0, 9, 4 | 80, 9, 4 | the SMs' global atomics go through one of N units chosen by 512-byte address chunk, one request at a time (an A100's L2 slices) | A100 `atomic_probe` |
| `-gpgpu_atomic_cost_hit`, `_red`, `_ret`, `_cas` | 1, 1, 1, 1 | 1.3, 2.1, 2.9, 5.8 | L2 cycles of an atomic on a line its unit keeps; a reduction, a returning atomic and a compare-and-swap on another | A100 `atomic_probe` per operation (one word to 32 lines; 4,096 lines at saturation; [refit](../../../docs/validation/atomic_units_20261103.md)) |
| `-gpgpu_atomic_unit_queue` | 0 | 0 | back-pressure experiment: the work a unit takes before the L2 holds its next atomic (0: no limit) | — |
| `-gpgpu_shmem_reserved_per_cta`, `-gpgpu_shmem_alloc_granularity` | 0, 0 | 1024, 128 | a CTA that uses shared memory holds its static and dynamic bytes plus the driver's reserve, rounded up to the unit, in its CTA limit and the L1 carve-out | documented (CUDA 12.3 `cuda_occupancy.h`, sm_80); A100 `occupancy/dynamic_shared` |
| `-gpgpu_shmem_option` | SM80_A100: 0,8,16,32,64,164 | 0,8,16,32,64,100,132,164 | the SM's shared-memory sizes (KB) the L1 carve-out picks from | documented (`cuda_occupancy.h`, sm_80) |
| `-vm_*` with `-vm_mode` | off | [`ampere_a100.vm.config`](vm/ampere_a100.vm.config) | TLB topology and latencies, page walks | A100 config probes ([profile](../../../docs/address_translation/hw_profile.md)) |

- The probes are in [`ubench/memory_order/`](../ubench/memory_order/),
  [`ubench/its/`](../ubench/its/), [`ubench/occupancy/`](../ubench/occupancy/) and
  [`gpu_emulator/src/atomic_probe.cu`](../../../gpu_emulator/src/atomic_probe.cu)
  (`make BUILD=build/sim build/sim/simprobe/atomic_probe` for the simulator); the
  simulator side runs them with `ubench/run_sim_probe.sh` and
  `gpu_emulator/a100/sim_config_ubench.py`.
- The 22-SM A100 config takes the same values with its own side-B SMs.
- The A100 configs set SM80_A100's `-gpgpu_kernel_launch_latency 5000` to 0,
  as the legacy GIDS runner does; `-gpgpu_kernel_start_latency`, measured
  without it, carries the GPU start cost. Device-code runs before 2026-10-26
  kept the 5,000 cycles ([launch check](../../../docs/validation/launch_latency_20261026.md)).
- H100 and RTX 5090 keep the uncalibrated legacy memory-order defaults and the stock
  defaults of the rest: none of it was measured on them.
