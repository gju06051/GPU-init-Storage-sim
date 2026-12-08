# GPU-resident SSD emulator: capabilities and limits

The emulator executes BaM's GPU page-cache and NVMe queue code on a real GPU.
A persistent CUDA kernel replaces the SSD and schedules completions under
latency, bandwidth and IOPS limits. It supports GPU- and host-backed payloads,
separate read/write envelopes, configurable queues, and result/protocol checks.

The current hardware evidence is from the **A100 80GB PCIe**:
[A100 campaign](a100_results_20261009.md),
[resident-memory comparison](a100_memory_resident_20261014.md), and
[SSD service-rate scaling](a100_ssd_scaling_20261014.md).

## Interpretation

- The GPU executes its real instruction, cache, TLB and atomic behavior.
- The service kernel reserves GPU resources and can interfere with workloads;
  late completions and emulator SM overlap are recorded.
- GPU-resident payloads do not measure physical NVMe or PCIe transfers.
- A configured device envelope is a service model, not proof that a real SSD
  sustains it. Small inputs that fit in BaM's cache mostly measure the GPU API.
- Direct mode uses the same port's device arrays. Native mode uses the original
  library API. Algorithms and timing boundaries must be reported separately.
- `VERIFIED` means a result oracle passed; `RAN` means only execution/protocol
  checks were available. They are not interchangeable correctness claims.

See the [implementation guide](../README.md),
[build organization](build_refactor_20260927.md),
[correctness checks](emulator_hardening_20260927.md), and
[profiling methods](../profiling/README.md).
