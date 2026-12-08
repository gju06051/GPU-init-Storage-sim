# Memory-system probes

The probes behind the canonical configs' measured lines: memory ordering and reductions (2026-10-03,
[docs/memory_order_timing_20261003.md](../../../../docs/memory_order_timing_20261003.md),
[docs/red_nonblocking_20261003.md](../../../../docs/red_nonblocking_20261003.md); results in
`gids/results/{memory_order_timing,red_nonblocking}_20261003/`, not in git; the same probes on an A100 set
the A100 configs' fence costs), and the A100 configs' L2 halves, fills, placement, kernel launch and fences
(2026-10-09/11,
[model changes](../../../../docs/simulator_model_changes.md)). Each runs on a GPU (`*_gpu`) and in the
simulator (`*_sim`).

| Probe | Output | Config lines |
| --- | --- | --- |
| `mo_ubench.cu` | `MO_UBENCH <test> warps= iters= cyc= ns=` (fences, acquire/release/relaxed loads, `ld.ca`/`ld.cg`, issue intervals) | `-gpgpu_fence_latency_{cta,sys}`, `-gpgpu_fence_interval_{cta,gpu}`, `-gpgpu_cctl_ivall_latency` |
| `mo_fence.cu` | `MO_FENCE <fence> <prior> gap= fence_cyc=` | `-gpgpu_fence_latency_gpu`, `_gpu_idle` |
| `mo_extra.cu` | `MO_EXTRA neighbor_loads= fence_cyc=` | the per-SM fence state |
| `hit_sw_probe.cu` | `HIT_SW` | BaM's software hit path (validation) |
| `red_probe.cu`, `red_tp.cu` | `RED_PROBE`, `RED_TP shape warps_per_sm issue_cyc drained_cyc` | `-gpgpu_red_nonblocking` |
| `l2_map.cu` | `L2MAP sm= mean= p10= p50= p90=` (`--dump`: every line's cycles) | L2 hit latency by line and SM (`-gpgpu_l2_rop_latency`; partitioned L2s) |
| `numa_probe.cu` | `NUMA_STEP case= step= role= op= n= med= p10= p90=` (who touched a line first, then home or remote accesses by kind) | the A100's L2 halves (`-gpgpu_l2_far_*`, `-gpgpu_l2_numa_*`) |
| `l2_sweep.cu` | `L2SWEEP sm= ld= mb= lines= steps= cycles_per_load= warm=` (one SM's chase by working set) | the halves' copies taking room (`-gpgpu_l2_numa_copies 2`) |
| `cta_place.cu` | `CTA_PLACE grid= block= launch= sms=`, `CTA_SAME grid= launches= same_as_first=` | block placement across launches (`-gpgpu_cta_issue_restart`, `_stride`) |
| `dram_fill.cu` | `DRAM_FILL mb= stride= ld= words= ms=`; under Nsight Compute, DRAM sectors per L2 read sector | DRAM fill granularity (`-gpgpu_l2_dram_fill_bytes`) |
| `kernel_launch.cu` | `KLAUNCH_EVENT kernel= grid= block= event_us_med=`, `KLAUNCH kernel=span ...`; under Nsight Systems, each trivial kernel's duration | the launch's own cost and the block issue rate (`-gpgpu_kernel_start_latency`, `-gpgpu_cta_issue_rate`) |
| `half_line.cu` | `HALF_LINE half= lines= fill= sum=`; the L2's read hits per launch | that a request for half a line reaches its own line (a simulator check of the L2's sector split; `--fill read` for coalescing that sends 64-byte requests) |

```bash
ARCH=80 ubench/memory_order/build.sh [--sim]  # NVCC, HOST_CXX from the environment; --sim adds the *_sim binaries
ubench/memory_order/run_gpu.sh OUT_DIR         # the memory-order set (mo, fence, extra, hit_sw, red, red_tp) on the GPU CUDA_VISIBLE_DEVICES names
ubench/run_sim_probe.sh BUILD_DIR CONFIG RUN_DIR -- ubench/memory_order/mo_sim  # one probe in the simulator
```

In the simulator, `gpu_emulator/a100/sim_config_ubench.py` runs `l2map_sim` and
the `mo*_sim` probes next to the A100's values; the other `*_sim` probes run
through `run_sim_probe.sh` as above (commands in the dated reports).
