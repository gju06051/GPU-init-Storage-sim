# Simulator timing model

BaM page-cache and NVMe queue operations execute as PTX on simulated SMs.
Their arithmetic, address translation, memory accesses, atomics, fences and
polling use the GPU execution and memory model. No separate software-cost
schedule replaces those instructions.

## GPU time and host time

The default configuration is the A100 model with 108 SMs at 1,410 MHz.
Kernel time in microseconds is `kernel_cycles / clock_MHz`. CUDA event times
printed by a program running inside the simulator are host wall times;
use the simulator's kernel-cycle records for GPU comparisons.

CORE, interconnect, L2 and DRAM retain their configured clock domains.
Native GPU memory traffic competes for their queues and service resources.
The device-code NVMe model advances on core ticks using integer picoseconds
for its SSD service timestamps.

Framework comparisons sum matching kernel regions from Nsight Systems.
Host-replay measurements additionally supply a recorded A100 launch and
synchronization timeline. Replay does not predict CPU execution time and
must be reported separately from kernel-only timing.

## SSD command service

`gids_nvme_device` observes the simulated doorbells, fetches submission
entries, tracks command IDs and posts completion entries with their phase.
Each controller's SSD service uses the emulator-compatible envelope in
`gids_io_service.h`:

```text
cost = max(command_period, bytes × byte_period)
rate_done = max(command_ready, previous_rate_done) + cost
done = max(command_ready + latency, rate_done)   # max latency model
done = rate_done + latency                      # sum latency model
```

A zero-cost ideal command reserves no rate slot. Idle time earns no service
credit. Read and write commands share the service clock and can have
different rate and latency parameters.

The default runner supplies 900 ns fetch and 1,700 ns completion turnaround,
matching the A100 GPU-resident emulator reference. These values do not
represent a calibrated physical PCIe controller. The runner records the
selected values and the effective GPU-config hash with every execution.

## Current DMA boundary

Payload movement, command fetches and completion publication use functional
simulator memory callbacks. Payload writes also update L2. They do not yet
consume timed PCIe link capacity or native DMA bandwidth in L2/HBM.
The GPU instructions accessing those queues and cache pages are timed.

The [I/O architecture design](architecture/io_model.md) specifies the new
transport and native-memory request path, with explicit credits, visibility
ordering and resource sharing. Those design inputs are not current timing
results. See [calibration](readme_calibration.md) for measured accuracy.
