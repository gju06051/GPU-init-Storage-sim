# Device-code baseline and I/O architecture model

Status: 2026-10-22. **BaM device code is the software baseline.** The GPU
executes page lookup, coalescing, reference counts, atomics, fences, SQ/CQ
updates and polling as PTX. Architectural changes must change those
instructions or implement an explicit hardware operation with its own
latency, capacity and traffic.

The second research track varies GPU I/O resources while keeping this
software baseline. This document specifies its model boundary and acceptance
tests. The topology JSON and planning tool validate experiments; they do
**not** enable a new PCIe/DMA timing path in the simulator.

## Implementation status and retained code

| Component | Current implementation | Role in the I/O architecture model |
| --- | --- | --- |
| BaM software | Device code on simulated SMs; default build/run | Baseline and source of actual cache/queue traffic |
| SSD endpoint | `gids_nvme_device.{h,cc}`; queues, CID/phase, per-controller service clock | Retain command parsing and completion protocol |
| SSD rate/latency | [`gids_io_service.h`](../../AccelSim2-GIDS/gpu-simulator/gpgpu-sim/src/gpgpu-sim/gids_io_service.h), extracted from the device model | Preserve emulator-compatible service independently of transport |
| Transfer reservations | [`gids_io_calendar.h`](../../AccelSim2-GIDS/gpu-simulator/gpgpu-sim/src/gpgpu-sim/gids_io_calendar.h) | Common first-fit interval reservation with explicit resource ownership |
| Per-device SSD profiles and service interface | `gids_ssd_model.{h,cc}`, `gids_storage_service.{h,cc}` | Retain envelope, trace and asynchronous service contracts |
| DMA/native-memory handling | `l2cache.cc` native-memory sidecar and completion callbacks | Reuse admission, native memory scheduling, dirty-writeback and visibility mechanisms after decoupling callback ownership |
| GPU PCIe ports, shared links and switches | Validated design inputs only | Timed transport integration remains to be implemented |
| Device-code DMA → native L2/HBM | Functional memory write and L2 update today | Finite, timed native-memory request path remains to be implemented |

Source root for C++ names above:
[`src/gpgpu-sim/`](../../AccelSim2-GIDS/gpu-simulator/gpgpu-sim/src/gpgpu-sim/).
The existing sidecar is not a complete device DMA implementation:
its documented flow-control gaps still need closing.

The measured A100 configuration keeps its current behavior: GPU-side
instructions are timed, while device payload movement and SQ/PRP fetches
do not consume PCIe/native-memory bandwidth. This is appropriate for
comparison with the existing GPU-resident emulator, whose payload does not
cross physical PCIe. It is not yet sufficient to evaluate extra GPU ports.
The published calibration contains 98 direct/device-code workload pairs
and 19 core-operation checks.

## Distinguish the resource counts

| Resource | Definition | Increasing it does not automatically increase |
| --- | --- | --- |
| GPU PCIe port/controller | An independently arbitrated GPU attachment to a link | HBM bandwidth, L2 capacity or SSD media throughput |
| PCIe link | One connection with independent GPU→device and device→GPU capacities | Other links on the same route |
| Switch | Routes transfers among links; may have a shared uplink and internal limits | Uplink capacity when adding downstream endpoints |
| NVMe controller | SSD-facing endpoint with SQ/CQ pairs, command admission and completion state | GPU port count or shared PCIe bandwidth |
| SSD service resource | The device-level IOPS/BW/latency calendar or future media model | GPU protocol throughput |

Use explicit `controller → SSD` and `controller → ordered link path → GPU
port` mappings. V1 design inputs require one NVMe controller per SSD, matching
the existing model; several queues share that SSD's service resource.
Multiple controllers on one media device require a separate shared-media
arbiter before they are supported. Adding controllers must never duplicate
the capacity of a shared GPU port.

## Model boundary and event order

All device/transport timestamps use integer picoseconds. Conversion to GPU
cycles happens at the GPU boundary with ceiling rounding; causal events
cannot arrive before their requested time. Equal-time events use a stable
sequence ID. No stage charges BaM instruction costs a second time.

**Read path:**

1. BaM writes an SQE through ordinary GPU memory and rings its doorbell.
2. Transport delivers the doorbell. The controller fetches the SQE and any
   PRP-list entries through explicit device-initiated reads of GPU memory.
3. The controller admits the command only when its finite outstanding limit
   permits. SSD service begins after required command/address fetches.
4. Ready read data requests DMA credits and travels in bounded chunks over
   the endpoint-to-GPU route. Each link and switch arbitrates the traffic.
5. Chunks enter native GPU memory at the modeled I/O ingress. L2, interconnect
   and HBM contention determine their acceptance and visibility times.
6. Only after all payload bytes are visible may the controller transfer and
   publish the CQE/phase. BaM's ordinary loads poll and consume that CQE.

**Write path:** steps 1–3 establish the command and addresses. Native GPU
memory must make the source data visible to DMA; any required dirty L2
writeback is timed. Payload travels GPU→device before write service and
completion. Define completion as controller acceptance or persistence
explicitly in the SSD profile; the existing envelope makes no durability
claim. Do not implement visibility by reading a stale functional backing
store or by adding a constant after an early completion.

Queue-full conditions propagate backpressure. A full CQ blocks publication
without losing a command or reusing its CID. A blocked read transfer must not
prevent CQ traffic or writes from draining indefinitely. Transport progress
is not conditional on an SM issuing another instruction.

## PCIe transport

Each physical link owns two directional calendars shared by every route
using it. Doorbells, memory-read requests, SQE/PRP responses, payload and CQEs
consume the appropriate direction. MMIO is a traffic class, not an extra
independent bandwidth lane.

For a serialization unit with `wire_bytes`:

```text
serialization_ps = ceil(wire_bytes × 10^12 / link_bytes_per_second)
arrival_ps = reserved_end_ps + propagation_ps
```

Propagation does not occupy the link serializer. First-fit reservations can
fill gaps before a previously booked future transfer; resource state belongs
to the fabric instance. Specify
packet/segment size, transaction headers and switch forwarding policy before
claiming protocol accuracy. Full-transfer store-and-forward is only a
diagnostic bound; the final model schedules bounded packets/chunks so
different links can pipeline them.

Design JSON currently specifies **effective payload B/s**, without separately
charging protocol headers. These are synthetic assumptions, not PCIe Gen4/5
line-rate specifications. A later packet model must distinguish encoded wire
rate from measured effective payload rate to avoid double-counting overhead.
Each physical profile must record its source, link width/rate, payload-size
assumption, read/write direction and measured transaction mix.

Use finite per-port and per-class queues, a shared byte-credit budget and
explicit arbitration (initial implementation: deterministic round-robin
across ready controllers, with bounded completion progress). Credits return
on the downstream acceptance/completion event specified for that buffer,
not when a transfer is merely scheduled. Keep arbitration separate from
first-fit serialization; the calendar alone does not implement fairness or
flow control.

## SSD performance

The retained emulator-compatible envelope uses one service clock per SSD:

```text
cost_ps = max(command_ps, bytes × byte_ps)
rate_done = max(ready_ps, previous_rate_done) + cost_ps
done_ps = max(ready_ps + latency_ps, rate_done)       # max model
done_ps = rate_done + latency_ps                    # sum model
```

An ideal zero-rate-cost command reserves no service slot. Idle time earns no
credit. Read and write profiles may differ but share the device resource;
separate unlimited R/W calendars would invent capacity. The model does not
simulate NAND channels, FTL, garbage collection or persistence.

Preserve exact integer service parameters when replaying the published
emulator calibration. For new physical-device studies, select either the
measured effective envelope or an asynchronous media model through the
retained storage-service contract. Record whether latency is unloaded or
loaded. Loaded end-to-end latency cannot be added to newly modeled queueing,
PCIe and GPU processing without accounting for the overlap.

The current 0.9 µs fetch and 1.7 µs completion turnaround settings describe
the A100 emulator reference. They must not silently become intrinsic
physical-controller delays after explicit PCIe/SQ/CQ traffic is added.
Keep `emulator_compatible` and future `physical_io` profiles distinct.

SSD bandwidth and IOPS scale together by 1/2/4/8 while latency stays fixed.
PCIe capacity, GPU port count and GPU resources stay fixed unless a separate
experiment axis changes them. The GPU emulator implementation is unchanged.

## DMA and L2/HBM integration contract

The current hook is `gpgpu_sim::nvme_register()` in `gpu-sim.cc`: its
`written` callback calls `perf_memcpy_to_gpu()` and `l2_numa_host_write()`.
Replace this shortcut only in an explicit new mode, retaining the calibrated
functional mode for regression and emulator comparison.

The new interface should accept `{request_id, controller_id, direction,
GPU_address, byte_count, earliest_ps}` and return accepted/refused. Accepted
chunks receive exactly one completion carrying visibility time and status.
Keep a finite global/per-port byte budget and per-request remaining-byte
counter. The SSD endpoint owns the CQE dependency; the memory system owns
cache, interconnect and HBM admission/completion.

The existing `memory_partition_unit::issue_gids_native_dram_access()` and
return callbacks in `l2cache.cc` are reference implementations for admission
and native completion. Their current ownership is `gids_backend_t*`; replace
that ownership with an I/O completion token/sink before reusing them. Do not
add a separate software-cache model to obtain DMA callbacks.

Required distinctions:

- **SM accesses:** use the existing L1/TLB/L2 path, including real BaM metadata.
- **Device DMA:** enters at an explicitly modeled I/O/L2 ingress, without
  charging an SM's L1/TLB lookup by default. IOMMU/ATS is a separate future
  feature with an explicit address contract, not implicit reuse of the SM TLB.
- **L2 placement:** document allocating/bypass policy and home-half selection;
  update or invalidate remote copies according to the existing coherence model.
- **HBM contention:** use native partition/channel queues and return credits;
  do not create a second independent HBM bandwidth calendar.
- **Visibility:** bytes become functionally visible at their modeled arrival,
  and CQ publication follows the last required payload completion. Cancellation
  and teardown drain admitted events before reclaiming their memory or IDs.

## Executable experiment definitions

Two examples have the same four synthetic SSDs:

- [`synthetic_shared_port.json`](../../AccelSim2-GIDS/gids/configs/io/synthetic_shared_port.json):
  one 8 GB/s GPU uplink, four 4 GB/s downstream links.
- [`synthetic_independent_ports.json`](../../AccelSim2-GIDS/gids/configs/io/synthetic_independent_ports.json):
  four independent 4 GB/s GPU attachments.

At 4 KiB requests, the first example offers 16 GB/s of read payload to an
8 GB/s uplink. The second removes that shared link. These are structural
checks, not achieved throughput or a fair equal-bandwidth architecture
comparison: total GPU link bandwidth differs. An equal-budget experiment
must also compare one 16 GB/s port against four 4 GB/s ports.

```bash
python3 scripts/plan_io_model.py \
  AccelSim2-GIDS/gids/configs/io/synthetic_shared_port.json
python3 scripts/plan_io_model.py \
  AccelSim2-GIDS/gids/configs/io/synthetic_shared_port.json --ssd-scale 8
python3 scripts/plan_io_model.py \
  AccelSim2-GIDS/gids/configs/io/synthetic_independent_ports.json --pcie-scale 2
```

The tool rejects disconnected paths, duplicate IDs, invalid queues, unknown
fields and implicit extra bandwidth on one GPU port. It outputs effective
parameters, resource mappings, a configuration hash, isolated payload ceilings
and shared-link offered load. Every output is `DESIGN_ONLY` and explicitly
excludes GPU execution, protocol traffic, DMA credits and native-memory
contention. The input is not accepted by `run_simulator.py` as a timing model.

## Experiment matrix and acceptance gates

| Axis | Sweep | Hold fixed |
| --- | --- | --- |
| GPU attachments | 1/2/4/8 ports; both equal aggregate BW and equal per-port BW | SSD count/rates, GPU SM/clock/L2/HBM, workload |
| Topology | Shared uplink vs independent paths; fixed controller-to-port mapping | Endpoint links and SSD profiles |
| SSD service | BW+IOPS ×1/2/4/8; then latency independently | PCIe fabric and GPU resources |
| Offered concurrency | SQ/CQ depth, queue pairs, controller max-inflight | Device count and service envelope |
| Working set | Below cache, 2× cache, 8× cache | Cache capacity, algorithm and input seed |
| GPU memory pressure | DMA only, compute only, combined; then HBM/L2 resource sweep | I/O topology and workload bytes |

Report kernel time separately from host time; cold/warm separately; read/write
bytes separately. Required counters include commands accepted/completed,
SQ/CQ stalls, per-link bytes/busy/queue time by direction/class, per-controller
service time, DMA admission stalls/inflight bytes, native L2 hit/miss and
writeback traffic, HBM utilization, and the last-payload-to-CQE ordering gap.
Stage residence times overlap and must not simply be summed as total stall.

Implementation sequence:

1. **Done:** select device-code baseline, extract
   reusable reservation/service primitives, and validate topology inputs.
2. **Transport:** connect the topology to `gids_nvme_device` with explicit
   doorbell/SQE/PRP/payload/CQE events and finite controller/port credits.
   Gates: one shared link does not multiply with controllers; independent
   ports scale under ideal media; opposite directions use separate capacity;
   a full CQ drains without CID reuse; SSD-only scaling leaves link capacity fixed.
3. **Native DMA:** replace functional landing in the new mode with native
   memory requests and completion tokens. Gates: no CQE before final payload;
   GPU loads observe the arrived data; dirty writes see the latest bytes;
   concurrent compute/DMA contend for the same queues; every accepted byte
   completes exactly once; reset/unregister cannot discard outstanding work.
4. **Calibration:** first queue/transport/memory probes, then selected cold
   and cache-resident workloads, then large-input studies. Compare native DMA
   against hardware data with matching topology; the GPU-resident emulator
   alone cannot validate physical PCIe contention.

The default switch and primitive extraction do not establish a newly calibrated
I/O architecture. Full benchmark validation and A100 measurements are deferred.
