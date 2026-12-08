# Research plan

The simulator executes BaM device code as the common software baseline.

## Hardware-centric API handling in GIDS

Analyze the GPU-side costs of software DRAM-cache APIs, page lookup,
reference counts, address translation, atomics and synchronization. Evaluate
architectural assistance with explicit instructions, traffic and resource
costs against the same device-code workload.

## I/O-centric GPU architecture

Vary GPU PCIe ports, controller-to-port topology, SSD service and DMA capacity.
Model sharing with native L2/HBM queues and preserve data-before-completion
ordering. The [concrete design](../docs/architecture/io_model.md) defines
resource counts, event ordering, synthetic inputs and implementation gates.

[Calibration](../docs/readme_calibration.md) records the supported A100 scope.
Full validation and new hardware measurements are separate experiment tasks.
