# Storage service interface

`gids_storage_service.{h,cc}` defines a reusable SSD-service boundary. It is
retained for future media/trace integration with the device-code NVMe endpoint.
The current endpoint uses the emulator-compatible `gids_io_service.h` envelope;
the [I/O design](../../../docs/architecture/io_model.md) describes the integration work.

## Contract

```
struct gids_storage_request_t   { id, lba, n_blocks, is_write, queue_id, controller,
                                  origin, issue_ps, size_bytes };
struct gids_storage_completion_t{ id, done_ps, service_ps, media_ps };

class gids_storage_service_t {
  bool submit(const request&, int64_t *retry_ps);   // false = refused; retry_ps hint or -1
  void advance_to(int64_t now_ps);                  // monotonic; O(pending), never O(cycles)
  bool pop_completion(completion*);                 // only done_ps <= last advance_to time
  bool predict_completion(id, completion*) const;   // optional analytical prediction
  void dma_credit(id, bytes_accepted);              // optional DMA flow control hook
  bool snapshot(std::string*) const; bool restore(const std::string&);  // optional
  pending() / submitted() / refused() / completed() / append_stats()
};
```

- **Time is integer picoseconds.** The GPU side converts once, at the boundary:
  `cycles_to_ps(cycle, hz) = floor(cycle * 1e12 / hz)` and
  `ps_to_cycle(ps, hz) = ceil(ps * hz / 1e12)` — a completion is visible at the
  first core cycle whose start is at or after `done_ps` (deterministic
  tie-break). For any core clock ≤ 1 THz the pair round-trips every cycle count
  exactly, which is why the envelope's cycle arithmetic survives the conversion
  bit for bit.
- **Submission and completion are separate.** The caller advances service time
  monotonically and pops only due completions. Optional analytical predictions
  must agree with the later completion; event-driven models need not predict.
- **Refusal** provides backpressure through a finite admission queue and an
  optional retry hint. The caller retains the request until accepted.
- **DMA credits** are an optional interface hook, not an implementation of
  link arbitration or native L2/HBM admission.

## Retained implementations

The source includes an analytical per-device envelope, per-command latency
trace replay, and sampled comparison against a reference service. They are
component mechanisms, not alternate BaM software execution paths or evidence
that physical PCIe/DMA is already modeled.

A timed device-code integration must connect command admission, route-specific
transport, native-memory DMA completion and CQ visibility explicitly. A storage
completion alone does not prove that payload bytes are visible to the GPU.
The compiled interface contract is tested by `tests/storage_service_unit.cc`
through `scripts/test_storage_service.py`.
