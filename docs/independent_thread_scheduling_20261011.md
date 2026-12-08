# Independent thread scheduling and nanosleep (2026-10-11)

How Volta-and-later GPUs run the diverged threads of one warp, measured on
an A100 (GPU 2 of the shared server), and the simulator's model of it
(`-gpgpu_simt_its`). It decides how BaM's queue code runs when the lanes of a
warp share a queue, which GPGPU-Sim's post-dominator (IPDOM) stack got wrong
by 3×, and how loops that break out of divergent branches reconverge
(case 28's Jaccard and triangle count). Running BaM's own device code on the
simulated SMs: [BaM's device code](bam_device_code_20261011.md).

- **IPDOM stack:** a warp runs one path of a divergent branch until the
  branch's immediate post-dominator, then the next path; diverged threads
  never overtake each other.
- **A100:** ptxas puts a convergence barrier (`BSSY`/`BSYNC`) at the join of
  every divergent region and a `YIELD` in every loop that can spin. A thread
  waiting at a barrier goes on once the threads it waits for have yielded, so
  a spinning lane cannot hold its warp-mates back: BaM's lanes leave the
  queue lock one by one and then take turns on the completion queue.
- **nanosleep:** the A100 sleeps ~1 µs for any operand up to 512 ns and about
  twice the operand above; the simulator slept no time at all (it read the
  operand from the wrong copy of the instruction), so BaM's back-off never
  waited.

## 1. What the A100 does

### BaM's queue protocol, one warp on one queue

`queue_bench --path=raw --threads=32` (BaM's `access_data` sequence with a
timestamp between the calls, the emulator of 2026-10-11, ideal device), the
first of eight commands per lane, µs from the warp's start:

| Lane | Submitted | Completion seen | Dequeued |
| --- | --- | --- | --- |
| 1, 2 | 8.2 | 44.0, 46.1 | 163.8 |
| 3–5 | 11.3 | 49.2–56.3 | 163.8 |
| … | +1.0 a lane | +3.1 a lane | 163.8 |
| 30 | 36.9 | 141.3 | 163.8 |
| 0 (lock holder) | 41.0 | 53.2 | 158.7 |

- **Submit:** lane 0 takes the SQ tail lock and moves the tail over the 32
  marked entries, one dependent load and exchange each (~1 µs); every other
  lane leaves `sq_enqueue` as soon as its own mark is cleared, while lane 0
  is still in the loop. One doorbell covers all 32 commands.
- **Completion:** the device posts all 32 entries at 43 µs; the lanes see
  theirs one after another, 3.1 µs apart: each runs its `cq_dequeue` (an
  acquire-release add, a position lock, a release store, the head lock) up
  to its first back-off before the next one scans.
- **The IPDOM stack** keeps the 32 lanes together: all see their entries at
  30.5 µs and dequeue together (53.3 µs a command against the A100's 173.7).

### The SASS

`cuobjdump -sass` of the A100 build (`qb_all.sass`, `its_gpu.sass` in
`gpu_emulator/results/its_20261011/`): every divergent region is wrapped in
`BSSY Bx` / `BSYNC Bx` at its join; loops that break out of a region leave
its barrier with `BREAK`; `YIELD` sits near the top of every loop that holds
an atomic or a strong/volatile load (the queue code's eight spin loops, the
probe's `release` and `scan` loops), not in loops of weak loads (`chains`)
nor in ones whose atomics have no result (`RED`, `merge`).

### Probes

[`gids/ubench/its/its_probe.cu`](../AccelSim2-GIDS/gids/ubench/its/its_probe.cu), one
block, SM cycles:

| Test | What it shows (A100) |
| --- | --- |
| `sleep` | `__nanosleep(0..512)` 1,406 cycles; 1,024 → 2,847; 4,096 → 11,497 |
| `release` | lane 0 clears 31 flags (a load and an exchange each); the waiting lanes leave in batches while lane 0 runs (first after 2,747 cycles, lane 0 done at 15,113) |
| `scan` | 32 completion words posted at once; lanes see theirs ~550–730 cycles apart; a fence before each of a lane's atomics slows every lane to ~1,140 |
| `chains` | two diverged halves, each a chain of 256 weak loads: one half after the other (143,525 = 2 × 72,353); when one half sleeps the other finishes first |
| `merge` | a merge loop breaking out of its branches keeps 31.8 of 32 lanes together at the loop head (407 heads) |

## 2. The model (`-gpgpu_simt_its`)

`its_simt_stack` replaces the IPDOM stack
([`abstract_hardware_model.h`](../AccelSim2-GIDS/gpu-simulator/gpgpu-sim/src/abstract_hardware_model.h),
[`its_simt_stack.cc`](../AccelSim2-GIDS/gpu-simulator/gpgpu-sim/src/its_simt_stack.cc)):

- **Groups and barriers:** a warp is a list of groups (threads at one PC). A
  divergent branch opens a barrier at the branch's immediate post-dominator
  with the group's threads as members and splits the group by target, the
  fall-through path first (the A100 runs the if-side first). A group at its
  innermost barrier's PC waits; the barrier releases once every member has
  arrived, exited or left, and the groups waiting there merge.
- **Yields:** the back edge of a loop that can spin (an `atom`, or a
  volatile, relaxed or acquire load, or `ld.cv`; marked when the PTX is
  loaded, `mark_its_instructions`) and `nanosleep`. A yielding group leaves
  every barrier it belongs to, so the threads waiting there go on.
- **Scheduling:** the warp issues from one group until it yields, waits,
  sleeps or exits, then from the next runnable group in turn. A fence still
  holds the whole warp (`scan`'s fence variant).
- **Warp-synchronous instructions:** `shfl.sync`, `vote.sync`, `match.sync`,
  `bar.warp.sync` wait until every thread of their member mask is at them
  (BaM's leader hands its page to its group with `__shfl_sync`); CTA
  barriers wait for every thread of the warp.
- **Loop joins** (`-gpgpu_its_loop_joins`): a divergent branch in a loop
  whose post-dominator lies after the loop (a path breaks out) gets two
  barriers, as ptxas wraps such a loop: one at its join inside the loop body
  (the post-dominator with the loop's exits removed; the loop head where the
  paths meet only at their own back edges, as in a merge loop), which a
  thread leaving the loop leaves (`BREAK`), and one at the post-dominator
  after the loop, once per loop, where the threads that broke out wait for
  the rest (`BSSY`/`BSYNC` around the loop; `find_its_loop_joins`).
- **nanosleep** (`-gpgpu_nanosleep_min_ns 997`, `-gpgpu_nanosleep_scale
  1.99`): `max(997 ns, 1.99 × operand)`; only the issuing group sleeps.
- **Options kept for experiments:** `-gpgpu_its_taken_first` (the taken
  path first), `-gpgpu_its_yield_after_load` (yield after the loop's first
  load, as ptxas hoists loads above `YIELD`: closer on `release`, further on
  `scan` and BaM's queues), `-gpgpu_its_yield_load` (2026-10-12: the same
  only in loops whose first access is a load ahead of atomics, as the SASS
  places it: `release` 1,001 → 799 cycles a flag, A100 651; `scan` 737 →
  535, A100 726).
- **A fence per thread group** (`-gpgpu_its_group_fence`, 2026-10-12, on in
  the A100 configs): a fence holds the group that issued it, not the whole
  warp ([residuals](calibration_residuals_20261012.md#4-independent-thread-scheduling)).

## 3. Results

### Probes

SM cycles; the post-dominator column is the simulator with ITS off and
`nanosleep` fixed, sleeping its operand
([`analyze_its.py`](../AccelSim2-GIDS/gids/ubench/its/analyze_its.py)):

| Probe | A100 | Post-dominator stack | ITS |
| --- | ---: | ---: | ---: |
| `sleep`, 8 ns / 4,096 ns | 1,406 / 11,497 | 12 / 5,776 | 1,406 / 11,493 |
| `release` (sleeping waiters): first waiter out | 2,747 | 15,625 | 2,497 |
| `release` (sleeping waiters): lane 0 done | 15,113 | 15,369 | 18,432 |
| `release` (spinning waiters): lane 0 a flag | 651 | 495 | 1,001 |
| `scan`, 4 atomics after detection: a lane | 726 | 0 (all at once) | 737 |
| `scan`, 4 fenced atomics: a lane | 1,144 | 0 (all at once) | 1,450 |
| `chains`, both halves loading | 143,525 (2 × 72,353) | 112,894 (2 × 56,551) | 112,892 (2 × 56,363) |
| `merge`, active lanes at the loop head | 31.8 | 16.0 | 31.8 (22.6 without loop joins) |
| case 28's kernels: `jaccard_pairs` / `triangle_count`, active lanes a warp instruction | 8.7 / 6.2 | 1.0 / – | 7.7 / 5.6 |
| case 28's kernels, µs (both passes; A100 Nsight Systems) | 193 / 551 | 936 / 2,303 | 170 / 409 |

(`chains`' per-load time is the L2's: 282 cycles a dependent `.cg` load on
the A100, 220 simulated.)

On the model of 2026-10-12 (a fence per thread group, atomic units, loads
issued ahead; [residuals](calibration_residuals_20261012.md#4-independent-thread-scheduling)):
`scan` with fenced atomics 1,160 cycles a lane (1,450 above; A100 1,144), the
other probes within 1 % of the ITS column. `its_probe masks`: thread groups
with their own member masks in `__shfl_sync` and `__any_sync` (as BaM's page
coalescing) cost a round what one group does, on the A100 (131 cycles) and
simulated (91); with an atomic and a fence per group 569 and 511.

### BaM's queue protocol

`queue_bench --path=raw`, ideal device, µs a command (the simulator with the
emulator's turnaround, `-gpgpu_nvme_fetch_ns 900 -gpgpu_nvme_post_ns 1700`,
in the ITS column):

| | A100 | Post-dominator stack | ITS |
| --- | ---: | ---: | ---: |
| one lane: submit / dequeue / total | 6.0 / 6.2 / 16.4 | 6.5 / 6.0 / 14.1 | 6.5 / 6.0 / 15.7 |
| one warp, one queue: submit | 24.5 | 23.3 | 36.4 |
| one warp, one queue: completion seen | 55.4 | 8.9 | 54.0 |
| one warp, one queue: dequeue | 71.7 | 21.3 | 77.5 |
| one warp, one queue: total | 174.2 | 53.3 | 195.4 |

Lane by lane the ITS model repeats the A100's pattern: the waiting lanes
leave `sq_enqueue` one after another while the lock holder moves the tail,
see their completions ~3.2 µs apart (A100 3.1) and finish the dequeue
together ([`compare_its_trace.py`](../gpu_emulator/a100/compare_its_trace.py)).

### BaM's programs and the framework workloads

With BaM's own device code ([BaM's device code](bam_device_code_20261011.md)):
BaM's `block` at low load moves from 0.23–0.55 of the A100 to 0.96–1.11, the
framework workloads' BaM path (kernel time, the 45 variants that finished)
from 0.54 (the backend model) to 0.97, relative MSE 0.237 → 0.024.

With the backend model ITS moves case 28 alone: its bam-mode kernels go
from 0.55 (Jaccard) and 0.73 (triangle count) of the A100 to 0.08 and 0.07.
Their A100 time is BaM's contended reference counts, which the backend books
as cheap lookups; the post-dominator stack's slow loops had hidden that.

### Other kernels

The direct-mode framework workloads (47 variants, no storage, PTX of
ordinary kernels) under ITS against the same build without it
([`compare_direct_runs.py`](../gpu_emulator/a100/compare_direct_runs.py)
`v108calib_20261011 its9d_20261011`):

- **Unchanged but case 28:** all 47 pass; 45 run within 2 % of the
  post-dominator stack (median 1.00), case 28's two in 0.18 of the cycles.
- **Against the A100** (Nsight Systems kernel time, both passes, per
  variant): relative MSE 0.628 → 0.098 (0.101 → 0.100 without case 28),
  r on log times 0.982 → 0.992. Per kernel (478, warm pass) warp
  instructions r 0.845 → 0.974, as diverged paths no longer issue one after
  the other; cycles r 0.977 → 0.982.

## 4. Limits

- **Yield placement:** the model yields at the back edge; ptxas puts `YIELD`
  near the top of the loop, after the loads it hoists, so a yielding group's
  load overlaps the next group's turn on the A100 (`release` with spinning
  waiters: 651 cycles a flag against 1,000).
- **Ticket order within a warp.** In the original model, higher lanes
  obtained smaller tickets at the same address in `sq_enqueue`. A later A100
  measurement found that active lanes requesting the same word with relaxed
  device-scope unsigned 32- or 64-bit `atom.add` received increasing tickets
  in lane order. Other warps could receive intervening tickets. The optional
  `-gpgpu_a100_atomic_add_lane_order 1` reproduces this lane order with
  A100 coalescing (80) and a whole-warp coalescer. The values from the
  2026-10-11 experiments above used the original ordering. The
  [A100 ticket measurements](data/bam_array_issue_20261123/native/atomic/pairs.csv)
  include full and sparse masks across one or multiple SMs. The
  [ticket-order probe](../AccelSim2-GIDS/gids/ubench/memory_order/atomic_lane_order.cu)
  exercises masks and words that share a sector or lie in separate sectors.
- **Lock acquisition within a warp.** On A100 GPU 2 the lowest active lane
  acquired a shared 32-bit lock first with returning GPU-scope acquire or
  relaxed atomic OR. The measured order within each warp persisted when
  four warps competed for the same word. The optional
  `-gpgpu_a100_atomic_or_lane_order 1` uses each lane's own operands and
  return register at its atomic service opportunity. It applies when all
  active lanes target one aligned global word with coalescing architecture
  80 and one partition per warp. Its default is 0. [GPU 2 lock measurements and controls](data/bam_array4x_slotlife_20261124/model/README.ko.md)
- **One fence holds every group** of the warp; the A100's `scan` with fences
  runs at 1,144 cycles a lane against the model's 1,450.

## Reproduce

```bash
# the probes, on the A100 (GPU 2) and in the simulator
ARCH=80 AccelSim2-GIDS/gids/ubench/its/build.sh --sim
AccelSim2-GIDS/gids/ubench/run_sim_probe.sh BUILD CONFIG RUN_DIR \
  -o "-gpgpu_simt_its 1;-gpgpu_its_loop_joins 1;-gpgpu_nanosleep_min_ns 997;-gpgpu_nanosleep_scale 1.99" \
  -- AccelSim2-GIDS/gids/ubench/its/its_sim release
python3 AccelSim2-GIDS/gids/ubench/its/analyze_its.py A100=its_a100.txt sim=RUN_DIR/stdout.log
# queue_bench lane by lane
python3 gpu_emulator/a100/compare_its_trace.py A100.csv:A100 SIM.csv:sim --iters 0
```
