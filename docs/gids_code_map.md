# Device-code simulator source map

| Component | Source |
| --- | --- |
| Public build and launch | `scripts/bootstrap.py`, `scripts/run_simulator.py` |
| Framework execution and output checks | `benchmarks/bam/run_gids.py`, `benchmarks/bam/bundle.py` |
| BaM device implementation | `third_party/bam/include/`, staged with `gpu_emulator/bam_emu/patches/` |
| Controller host integration | `gpu_emulator/bam_emu/ctrl.h`, `gpu_emulator/src/sim_device.cu` |
| Simulator controller ABI | `AccelSim2-GIDS/gids/include/gids/nvme_sim_abi.h` |
| NVMe endpoint and SSD service | `gids_nvme_device.{h,cc}`, `gids_io_service.h` |
| GPU-to-device hooks | `gpu-sim.cc`, `gpu-sim.h` |
| PTX parsing and execution | `cuda-sim/`, `cuda-sim/instructions.cc` |
| SM issue, memory instructions and ITS | `shader.{h,cc}`, `../its_simt_stack.cc` |
| L2 locality and native memory | `gpu-cache.{h,cc}`, `l2cache.{h,cc}`, `dram.{h,cc}` |
| Address translation | `gpu_vm.{h,cc}` |
| I/O transfer reservations | `gids_io_calendar.h` |
| Topology definitions | `AccelSim2-GIDS/gids/configs/io/`, `scripts/plan_io_model.py` |

Simulator core names above are relative to
`AccelSim2-GIDS/gpu-simulator/gpgpu-sim/src/`; most memory/core files live
under `gpgpu-sim/`. See [timing boundaries](timing_model.md),
[address translation](address_translation/README.md) and
[I/O integration](architecture/io_model.md) for implementation contracts.
