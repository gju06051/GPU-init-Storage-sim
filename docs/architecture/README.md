# Architecture and implementation

The simulator core remains under `AccelSim2-GIDS/gpu-simulator`, and the GIDS
API, profiles, component models and runners under `AccelSim2-GIDS/gids`.
Keeping this upstream layout avoids changing simulator build assumptions.

- [System diagram and execution paths](../../README.md#simulator)
- [Timing model](../timing_model.md)
- [Code map](../gids_code_map.md)
- [Programming API](../programming_api.md)
- [BaM device-code execution](../bam_device_code_20261011.md)
- [GPU I/O software from ARC Lab and applicability to GPU-init-Storage-sim (한국어)](gpu_io_software.md)
- [BaM request latency and cache hits (한국어)](bam_request_latency.md)
- [Controller, PCIe, SSD service and DMA model](io_model.md)
- [Address translation](../address_translation/README.md)
- [L2 halves and locality](../l2_numa_localization_20261010.md)
- [Independent thread scheduling](../independent_thread_scheduling_20261011.md)
- [Memory ordering](../memory_order_timing_20261003.md)
- [GPU-resident SSD emulator](../../gpu_emulator/README.md)

BaM is vendored in `third_party/bam`. Source ownership and upstream notices
are in [third-party provenance](../../third_party/README.md).
