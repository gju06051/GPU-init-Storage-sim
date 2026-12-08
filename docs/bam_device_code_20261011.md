# BaM device-code execution

BaM's page-cache, coalescing, reference-count, NVMe queue and polling
instructions execute as PTX on the simulated SMs. Only SSD command service
is supplied by the device model. See the [installation guide](getting-started/README.md)
for the supported build/run entry points.

`gids_nvme_device` observes BaM's MMIO doorbells, fetches SQ entries from
simulated memory and posts CQ entries with SQ head, command ID and phase.
The default A100 emulator comparison uses 900 ns fetch and 1,700 ns completion
turnaround. ITS, sleeping `nanosleep`, warp-match operations, MMIO and the
simulated global timer support the device-code protocol.

## How it fits together

| Piece | Where |
| --- | --- |
| Host ABI: register a controller's queues, register region and service model | [`gids/nvme_sim_abi.h`](../AccelSim2-GIDS/gids/include/gids/nvme_sim_abi.h), `gidsSimNvmeRegister` in [`cuda_runtime_api.cc`](../AccelSim2-GIDS/gpu-simulator/gpgpu-sim/libcuda/cuda_runtime_api.cc) |
| The SSD | [`gids_nvme_device.{h,cc}`](../AccelSim2-GIDS/gpu-simulator/gpgpu-sim/src/gpgpu-sim/gids_nvme_device.h), advanced every core cycle by `gpgpu_sim::cycle()` |
| BaM's host side | the GPU emulator's replacement ([`bam_emu/ctrl.h`](../gpu_emulator/bam_emu/ctrl.h)): queues and doorbells in GPU memory; each `Controller` registers with the simulator ([`src/sim_device.cu`](../gpu_emulator/src/sim_device.cu)) |
| Programs | BaM's own: `make BUILD=build/sim simbam` (`block`, …); `queue_bench`: `build/sim/simqb/queue_bench`; the framework workloads: `bam/build.sh simdev` |
| Running | [`gids/ubench/run_sim_probe.sh`](../AccelSim2-GIDS/gids/ubench/run_sim_probe.sh) with `GPU_UBENCH_SSD_*` as on the A100 |

## Measured results

The current [calibration snapshot](readme_calibration.md) includes:

| Comparison | Points | Median simulator / A100 | Relative MSE |
| --- | ---: | ---: | ---: |
| Framework direct, kernel time | 47 | 0.92 | 0.031 |
| Framework BaM device code, kernel time | 47 | 0.88 | 0.043 |
| Low-load raw queues, BaM device code | 4 | 1.02 | 0.004 |

BaM statistics are disabled for these simulator/emulator comparisons.
The one-warp cached-hit probe is 0.769 of its A100 reference. Kernel-time
and host-replay results have different boundaries and are reported separately.
The device-code runs use the A100 configs' launch latency of 0
([launch-latency check](validation/launch_latency_20261026.md)) and the
atomic units refitted per operation
([atomic units](validation/atomic_units_20261103.md)).

## Limits

Every page access and queue command executes BaM instructions, so simulation
cost grows with the executed instruction count and polling duration.
Payload transfers and completion entries currently use functional memory
callbacks; PCIe and DMA contention with native L2/HBM are not timed.
The [I/O architecture design](architecture/io_model.md) specifies that integration.
Host CPU execution is not simulated. Contended cache hits and PTX/SASS
instruction differences remain sources of timing error.
