# Simulator bottleneck breakdown: BaM with link-rate SSDs

Simulator runs from 2026-11-19, on CPU cores only (no GPU). The question: if an A100 has enough SSDs to fill its
PCIe 4.0 ×16 link, what limits GPU-initiated storage in the main workloads? Two configurations can each serve
about 25 GB/s: 4 KiB pages on four Optane-profile SSDs, and 512 B pages on ten. New instrumentation samples
every warp's state and maps it to BaM's source lines. The SSD model now also reports its busy time, its
queueing and how late completions are consumed.

**The SSDs and the link are not what limits these runs. BaM's software path on the GPU is.**

- **One read alone takes 57 µs.** That is two SSD round trips of 13.6 µs plus BaM's queue protocol on the GPU.
  One round trip is the read itself; the other is BaM's second-read barrier. Without the barrier a read
  takes 29 µs.
- **The framework fixtures' first passes are short chains of such reads.** They use 0.1–53 % of the SSDs'
  service rate. Removing the barrier makes the miss-bound ones 1.2–1.6× faster. The scan-, compute- and
  hit-bound ones gain 0–14 %.
- **Where commands crowd a queue, completion handling dominates.** Filter gather at 512 B is the clearest
  case: removing the barrier gains only 3 %, four times the queues 12 %, both 24 %. The 32 lanes of a warp
  that share a queue retire their reads one after another, about 9 µs each.
- **When reads do arrive in bulk, the SSDs run at the link rate.** In BaM's `block`, 16,384 random reads
  keep the SSDs 93–99 % busy while they drain. Over the whole run that is 85 % of the link at 4 KiB, but
  47 % at 512 B: the same two fixed costs frame a drain eight times shorter.
  - **Before:** no command reaches an SSD for the first 199 µs (4 KiB) or 98 µs (512 B). BaM rings a
    queue's doorbell only after walking every command written behind its tail, so each queue rings once for
    its whole wave.
  - **After:** each warp's 32 lanes handle their completions one after another. Without the second read,
    the run ends 215 µs (4 KiB) and 237 µs (512 B) after the last SSD finishes, and still 189 µs later with
    four times the queues.
- **The longest passes are not I/O.** CAGRA, triangles and Jaccard take 5.8–19.5 ms a pass while reading
  0.25–1.7 MiB. At 4 KiB their second pass, all hits, takes 93–100 % as long, and BaM's cache API holds
  73–98 % of its warp samples. On the A100 too, their cold and warm passes are within 7 % of each other.
- **BaM's bfs and cc write back pages they never changed.** They mark every page they read dirty. Each
  eviction then writes the page to every SSD, one copy after another. At 512 B, with ten SSDs, that is
  6.8 (bfs) and 7.5 (cc) writes per read, and those writes hold 54 % and 82 % of the warp samples (cc: its
  first kernel). Removing the second read saves them 1 %. sssp and pagerank only read: they wait for
  pages, like the fixtures, and sssp takes 0.68–0.69× as long without the second read.
- **The second pass (all hits) spends 47–98 % of its warp time in BaM's cache API.** The exceptions are
  compute-bound: IVF build (18 %) and IVF-PQ (6 %).

> **Status 2026-11-20 08:00.** This report covers the runs that had finished. Still running, with and
> without the second read: BaM's pagerank, and its cc at 512 B.
> [BaM's graph programs](#bams-graph-programs) shows their finished kernels and when the rest should end.

Evidence: results under `AccelSim2-GIDS/gids/results/bottleneck_20261119/` (baseline),
`bottleneck_nosecond_20261119/` (no second read), `bottleneck_q64_20261119/` (64 queues) and
`bottleneck_q64_nosecond_20261119/` (both). The instrumentation and scripts are listed in
[Reproduce](#reproduce).

## Setup

| | 4 KiB | 512 B |
| --- | --- | --- |
| SSDs (Optane P5800X profile) | 4 | 10 |
| One SSD's service rate | 1.50 M commands/s, 6.13 GB/s | 5.10 M commands/s, 2.61 GB/s |
| All SSDs (the link cap here) | 6.0 M/s, **24.5 GB/s** | 51 M/s, **26.1 GB/s** |
| Commands in the SSDs for that rate (× 12.7 µs) | 76 | 648 |

- **Simulator:** the canonical A100 config (`a100_hbm2e_full_40ch`). BaM's device code runs on the simulated SMs.
  `-gpgpu_nvme_fetch_ns 900` and `-gpgpu_nvme_post_ns 1700` are set, as in the validation.
- **SSD model:** a command takes `max(196 ns, bytes × 163 ps)` of its SSD's service clock and at least 11 µs
  (`gids_io_service.h`, max model). From fetch to completion post, a command spends 12.7 µs when nothing waits.
  The doorbell reaches the SSD 0.9 µs later.
- **No PCIe timing:** the simulator moves payload functionally
  ([I/O model](architecture/io_model.md)), so the SSDs' combined service rate stands in for the link.
- **Queues:** 16 queue pairs per SSD, 1,024 entries each.
- **Frameworks:** the 13 framework variants that read through BaM: refine, IVF-Flat, CAGRA, IVF-PQ, IVF build,
  sample gather (online, replay), BFS, triangles, Jaccard, filter, join and sort gathers.
  - They use the validation fixtures, 0.1–2.5 MiB on the SSD each.
  - Each run has two passes: the first is cold, the second hits the 64 MiB BaM cache.
- **BaM programs:** bfs, cc, sssp and pagerank on a uniform random graph (65,536 vertices, degree 8, an
  8 MiB edge list), with a 2 MiB cache (`-M 2097152`).
- **`block` probes:**
  - 16,384 threads, one random read each, as a throughput probe;
  - one thread with eight reads, for the anatomy of one read;
  - two warps of 32 lanes with eight reads per lane.

## Instrumentation

All of it is off by default. With it off, the runs are cycle for cycle the same. On the array smoke,
92,746 cycles with the baseline build, the instrumented build off, and the instrumented build on. The
statistics are identical apart from the new `gids_nvme_lifecycle` line.

- **`-gpgpu_pc_sample_period N`:** every N cycles (64 here), each resident warp's state at its next PC.
  - The states are Nsight-like: eligible, long or short scoreboard, branch, barrier, membar, memory order,
    atomic, nanosleep, async wait and drain.
  - A waiting warp gets the first condition that holds it.
  - Output: `gids_pc_samples.tsv`, plus a `.map` from each PC to its PTX line.
- **Source lines:** GPGPU-Sim's parser rejects `-lineinfo` PTX, so
  [`build_lineinfo_twins.sh`](../AccelSim2-GIDS/gids/scripts/build_lineinfo_twins.sh) compiles twins with
  `-ptx -lineinfo`. Each twin matches the simulated PTX instruction for instruction (checked for all modules).
- **Inlined functions:** [`ptx_lineinfo_map.py`](../AccelSim2-GIDS/gids/scripts/ptx_lineinfo_map.py) resolves
  each PC to its innermost project function and that function's callers. So `cq_poll` called from
  `enqueue_second` is told apart from `cq_poll` called from `read_data`.
- **SSD counters (`gids_nvme_lifecycle[i]`):**
  - `busy_ps`: service time;
  - `rate_wait_ps`: time waiting for the service clock;
  - `rate_bound`: completions whose time the service clock set rather than the latency;
  - `area_ps`: the time integral of commands in the SSD;
  - `consume_lag_ps`: completion post to the CQ head doorbell that frees the entry;
  - the first fetch and the last post.

The analysis puts each frame into one step of BaM's path:

- **Page acquire:** `acquire_page`, mostly warps waiting for a page that a read is filling.
- **Other cache API:** coalesce, lookup (with `find_slot`, which picks the slot to evict), release and data
  access.
- **Write-back:** `write_data` and the queue calls it makes, when an evicted page is dirty.
- **Queue submit:** `read_data`, `sq_enqueue` and `move_tail`.
- **Queue completion:** `cq_poll`, `cq_dequeue` and `move_head_cq`.
- **Second-read barrier:** `enqueue_second` and the queue calls it makes.
- **Application.**

Samples count warps, not the critical path: in a cold pass, many warps sleep in `acquire_page` behind the
one warp whose read is in flight.

## Cold passes keep few commands in the SSDs

First (cold) pass of each run. "MiB moved" counts reads and writes; only BaM bfs and cc write. "Reading
kernels" are the kernels that issued commands. "Link %" is the SSDs' busy share, the same as bytes over
the link cap here.

**4 KiB pages, four SSDs (24.5 GB/s):**

| Workload | MiB moved | µs | GB/s | Link % | Link % in reading kernels | Rate-bound % | Commands in SSDs | Consume lag µs |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| refine | 1.00 | 145 | 7.24 | 29.5 | 31.4 | 69 | 38.8 | 10.4 |
| IVF-Flat | 1.16 | 487 | 2.51 | 10.2 | 11.8 | 29 | 8.6 | 8.5 |
| filter gather | 2.00 | 178 | 11.80 | 48.1 | 53.4 | 84 | 118.5 | 14.1 |
| join gather | 2.51 | 393 | 6.68 | 27.2 | 29.3 | 43 | 26.1 | 9.3 |
| sample gather, online | 0.02 | 180 | 0.10 | 0.4 | 0.5 | 0 | 0.4 | 6.9 |
| sample gather, replay | 0.01 | 66 | 0.19 | 0.8 | 0.9 | 0 | 0.8 | 6.5 |
| IVF-PQ | 0.06 | 286 | 0.23 | 1.0 | 1.5 | 0 | 0.8 | 7.5 |
| BFS | 0.25 | 284 | 0.92 | 3.7 | 4.0 | 0 | 3.0 | 7.6 |
| sort gather | 2.51 | 2,539 | 1.04 | 4.2 | 15.6 | 6 | 3.3 | 40.3 |
| IVF build | 1.00 | 978 | 1.08 | 4.4 | 12.5 | 10 | 3.4 | 9.2 |
| CAGRA | 1.55 | 10,004 | 0.16 | 0.7 | 0.7 | 0 | 0.6 | 6.7 |
| triangles | 0.25 | 19,452 | 0.01 | 0.1 | 0.1 | 0 | 0.0 | 8.4 |
| Jaccard | 0.25 | 5,847 | 0.04 | 0.2 | 0.2 | 0 | 0.1 | 8.1 |
| BaM bfs (75 % writes) | 36.94 | 2,861 | 13.54 | 55.2 | 55.2 | 63 | 117.6 | 12.6 |
| BaM cc (79 % writes) | 187.41 | 10,288 | 19.10 | 77.8 | 77.9 | 80 | 126.0 | 10.8 |
| BaM sssp | 78.94 | 7,614 | 10.87 | 44.3 | 44.7 | 49 | 56.8 | 9.6 |
| `block`, 16,384 threads | 64.00 | 3,234 | 20.75 | 84.6 | 84.6 | 100 | 6,761 | 270.5 |

**512 B pages, ten SSDs (26.1 GB/s):**

| Workload | MiB moved | µs | GB/s | Link % | Link % in reading kernels | Rate-bound % | Commands in SSDs | Consume lag µs |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| refine | 0.51 | 132 | 4.04 | 15.5 | 16.5 | 12 | 101.4 | 12.3 |
| IVF-Flat | 1.18 | 1,233 | 1.00 | 3.8 | 4.0 | 0 | 24.8 | 8.0 |
| filter gather | 2.00 | 227 | 9.25 | 35.4 | 38.4 | 77 | 542.5 | 70.2 |
| join gather | 2.51 | 435 | 6.04 | 23.1 | 24.7 | 20 | 162.9 | 19.2 |
| sample gather, online | 0.01 | 236 | 0.04 | 0.1 | 0.2 | 0 | 0.9 | 7.1 |
| sample gather, replay | 0.01 | 66 | 0.12 | 0.5 | 0.5 | 0 | 3.1 | 7.0 |
| IVF-PQ | 0.06 | 304 | 0.22 | 0.8 | 1.3 | 0 | 5.5 | 8.5 |
| BFS | 0.25 | 658 | 0.40 | 1.5 | 1.6 | 0 | 10.0 | 10.0 |
| sort gather | 2.51 | 2,658 | 0.99 | 3.8 | 12.6 | 1 | 24.6 | 47.6 |
| IVF build | 1.00 | 970 | 1.08 | 4.2 | 12.2 | 2 | 26.9 | 11.5 |
| CAGRA | 1.65 | 14,425 | 0.12 | 0.5 | 0.5 | 0 | 3.0 | 6.7 |
| triangles | 0.25 | 17,422 | 0.02 | 0.1 | 0.1 | 0 | 0.4 | 11.5 |
| Jaccard | 0.26 | 5,799 | 0.05 | 0.2 | 0.2 | 0 | 1.2 | 17.3 |
| BaM bfs (87 % writes) | 51.77 | 9,352 | 5.81 | 22.2 | 22.2 | 22 | 236.0 | 48.4 |
| BaM sssp | 48.71 | 7,724 | 6.61 | 25.3 | 25.5 | 26 | 181.4 | 16.6 |
| `block`, 16,384 threads | 8.00 | 684 | 12.26 | 47.0 | 47.0 | 97 | 3,325 | 222.5 |

- **Most passes read too little to matter for bandwidth.** Sample gather, IVF-PQ, BFS, sort gather, IVF
  build, IVF-Flat, CAGRA, triangles and Jaccard keep fewer than 27 commands in the SSDs. The link rate needs
  76 (4 KiB) or 648 (512 B).
- **The longest passes are hit-bound.**
  - At 4 KiB, triangles and Jaccard finish their 65 reads (0.25 MiB) in the first 73 µs. The remaining
    19.4 ms and 5.8 ms are cache hits, and the warm passes take as long.
  - CAGRA's 10 ms cold pass reads 1.6 MiB, and its warm pass takes 9.3 ms. Its search runs 8 thread blocks,
    so it uses 8 of the 108 SMs.
- **BaM bfs and cc move the most data, mostly write-backs of pages they never changed.** cc at 4 KiB keeps
  the SSDs 78 % busy, but 79 % of its commands are those writes. See
  [BaM's graph programs](#bams-graph-programs).
- **Bulk gathers saturate the SSDs only in bursts.** At 4 KiB, filter gather has 84 % of its completions
  set by the service clock and 118 commands in flight. Its SSDs are still busy only 53 % of its reading
  kernel; between bursts the GPU is busy with completions and the next misses.
- **512 B needs more commands for the same bytes.** BFS reads the same 0.25 MiB in 517 commands instead of
  67, and its cold pass takes 2.3× longer.
- **Completion lag grows with load at 512 B.** It is 7 µs with a few commands in flight, 70 µs in filter
  gather and 222 µs in `block`.

### BaM's graph programs

bfs, cc, sssp and pagerank share one graph: 65,536 vertices in two components and an 8 MiB edge list, read
through a 2 MiB cache. So each iteration reads again the edges it touches. All but pagerank and cc at
512 B have finished. Those rows count the kernels finished by 2026-11-20 07:55; the samples are written at
the end of each kernel.

| Program | Kernels | µs | MiB moved | Writes % | Link % | Commands in SSDs | Page acquire | Write-back | Other cache API | Queue |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 4 KiB bfs | 6 of 6 | 2,861 | 36.9 | 75 | 55.2 | 117.6 | 63 % | 17 % | 8 % | 7 % |
| 4 KiB cc | 6 of 6 | 10,288 | 187.4 | 79 | 77.8 | 126.0 | 71 % | 11 % | 11 % | 5 % |
| 4 KiB sssp | 42 of 42 | 7,614 | 78.9 | 0 | 44.3 | 56.8 | 85 % | – | 4 % | 8 % |
| 4 KiB pagerank | 13 of 201 | 8,550 | 48.2 | 0 | 24.1 | 18.8 | 92 % | – | 3 % | 3 % |
| 512 B bfs | 6 of 6 | 9,352 | 51.8 | 87 | 22.2 | 236.0 | 17 % | 54 % | 22 % | 5 % |
| 512 B cc | 1 of 6 | 9,597 | 74.9 | 88 | 31.4 | 242.2 | 8 % | 82 % | 2 % | 8 % |
| 512 B sssp | 42 of 42 | 7,724 | 48.7 | 0 | 25.3 | 181.4 | 62 % | – | 6 % | 28 % |
| 512 B pagerank | 13 of 201 | 8,900 | 48.2 | 0 | 21.7 | 140.8 | 77 % | – | 5 % | 17 % |

- "Write-back" is `write_data` and the queue calls it makes. "Queue" is submit, completion and the
  second-read barrier of the reads.
- The totals: cc runs its algorithm twice, three kernels each (BaM's `titr` loop resets the labels in
  between). pagerank stops at its 100-iteration cap, as a CPU replay of its loop on this graph shows.

- **bfs and cc write back pages they never changed, and to every SSD.**
  - They read the edge list through a non-const `bam_ptr`, whose `operator[]` (`page_cache.h:478`) marks
    every page it moves to `DIRTY`. pagerank and sssp read through `seq_read` and write nothing.
  - BaM's ranges default to `REPLICATE`, a copy on every SSD. Evicting a dirty page writes it to all of
    them (`find_slot`, `page_cache.h:1860`). Every SSD logs the same number of writes, while the reads are
    spread over them: for bfs, 1,787 on each of four SSDs at 4 KiB and 9,239 on each of ten at 512 B.
  - So bfs issues 3.0 writes per read at 4 KiB and 6.8 at 512 B; cc issues 3.7 and 7.5.
- **At 512 B the write-backs are the bottleneck.**
  - `find_slot` writes the copies one after another, and `write_data` waits for each completion. So one
    eviction is ten trips through BaM's queue protocol.
  - Those writes hold 54 % of bfs's warp samples and 82 % of cc's (its first kernel), mostly in `cq_poll`
    and `cq_dequeue`. Most of bfs's other 22 % is `find_slot` looking for a slot to evict.
  - bfs takes 9.4 ms at 512 B against 2.9 ms at 4 KiB. Its fifth kernel, the largest frontier, takes
    6.0 ms against 0.97 ms.
  - Every eviction writes to the first SSD first, so a burst of evictions queues there. Commands spend
    74 µs in that SSD against 14–19 µs in the others (bfs at 512 B), and 76 µs against 20–23 µs at 4 KiB.
  - Removing the second read saves 1 % (bfs at 512 B and cc at 4 KiB): `write_data` has no barrier.
- **sssp and pagerank wait for pages.**
  - sssp at 4 KiB has 85 % of its warp samples in `acquire_page`. It keeps 57 commands in the SSDs against
    the 76 the link needs, 44 % of the link.
  - pagerank's first 13 kernels at 4 KiB look the same: 92 % and 19 commands.
  - At 512 B, 62–77 % of their warp samples wait for pages and 17–28 % are in the queue. sssp keeps 181
    commands in the SSDs against the 648 the link needs, 25 % of the link.
  - Without the second read, sssp takes 0.69× as long at 4 KiB and 0.68× at 512 B, 5.2 ms at both.
- **When the rest should end** (estimated at 08:00):
  - cc at 512 B: 1–1.5 days. Its first kernel took 8.8 hours, and three more are as long.
  - pagerank: about 3 days. Its first 28 iterations each touch every edge, at about 1.5 hours each.

### `block`: one wave of 16,384 reads

Once the reads arrive, the SSDs run at the link rate, and 97–100 % of the completions are set by the
service clock:

| Phase | 4 KiB: until | 512 B: until | What happens |
| --- | ---: | ---: | --- |
| Lead-in | 199 µs | 98 µs | No command has reached an SSD yet. |
| Drain | ~2,940–2,980 µs | ~420–450 µs | The SSDs serve the reads, 93–99 % busy. |
| Tail | 3,234 µs | 684 µs | The barrier's reads and the lanes' last completions. |
| Link share over the run | 85 % | 47 % | |

**The lead-in is BaM's doorbell walk.**

- In `sq_enqueue`, the lane that takes a queue's tail lock runs `move_tail`. It walks every entry marked
  written behind the tail, with a load and an exchange per entry, and rings the doorbell only at the end.
- In a burst, every lane of the queue writes its command before the walk reaches it. So each queue rings
  once for its whole wave; without the second read, each SSD counts exactly one doorbell per used queue.
- The lead-in grows by about 0.6 µs per entry:

| Warps per queue | Commands per doorbell | Lead-in |
| --- | ---: | ---: |
| 8 (4 KiB, 64 queues) | 256 | 199 µs |
| 3.2 (512 B, 160 queues) | 102 | 98 µs |
| 1 (512 B, 640 queues) | 32 | 60 µs |

**At 4 KiB the drain is long enough to hide the rest.**

- Each SSD serves 4,096 reads in 2,735 µs of service. Commands spend 1,334 µs in the SSDs on average.
- The barrier's four reads queue behind that backlog, and the last one posts at 3,147 µs. Meanwhile the
  lanes whose reads are done wait in `enqueue_second`: 38 % of the warp samples.
- Without the second read, every SSD is 99.9 % busy until it finishes, at 2,943–2,952 µs. The run ends
  215 µs later, at 3,167 µs (0.98×).

**At 512 B the fixed costs are half the run.**

- **The barrier's reads run inside the completion tail.** There are seven one-LBA reads from
  `enqueue_second`, one at a time across the GPU, and they land one or two per SSD. The six SSDs that get
  one post their last completion at 426–644 µs; the four that get none finish at 420–433 µs.
- **They do not set the end.** Without the second read, every SSD finishes by 434 µs, 99 % busy and at
  25.0 GB/s, the link rate. The run still takes 671 µs (0.98×): the last completion is consumed 237 µs
  after the last post.
- **Neither does the number of queues.** With 64 queues per SSD each warp has a queue of its own. With no
  second read as well, the SSDs finish by 391 µs and the run still ends 189 µs later, at 580 µs.
  - That is 32 lanes × ~5.9 µs.
  - The two-warp probe below measures 5.5 µs of completion per lane.
- **Together, the lead-in (98 µs) and the time after the drain (~250 µs) are half of the 684 µs.**

## Where the warps are

![Share of warp samples by BaM step](figures/bottleneck_breakdown_20261119.svg)

- **4 KiB, cold:** where the pass misses, 47–89 % of the warps wait in `acquire_page` for a page whose read
  is in flight.
  - In the hit-bound CAGRA, triangles and Jaccard, `acquire_page` is 21–34 %, the hit path's own share.
  - In `block`, completion is 56 % and the barrier 38 %.
- **512 B, cold:**
  - Refine, join gather, the sample gathers and BFS: completion takes 23–30 % and the second-read barrier
    11–21 %.
  - Filter gather: completion 56 %, barrier 3 %.
  - IVF-Flat and sort gather: 77–79 % wait in `acquire_page`, and completion is 4 %.
  - BaM sssp: 62 % wait in `acquire_page`, completion is 17 % and the barrier 7 %.
  - BaM bfs: 54 % in write-back and 21 % in `find_slot`.
  - Compute-bound IVF-PQ and IVF build, and hit-bound CAGRA, triangles and Jaccard: completion is 1–13 %.
  - In `block`, completion is 72 % and submit 23 %. Its warps first wait behind the SSDs' backlog, then
    for the in-order CQ head.
  - The top lines in completion are:
    - `cq_poll`'s back-off sleep and its scan of the completion queue, `nvm_parallel_queue.h:391–393`, a
      dependent load per entry from the head;
    - `cq_dequeue`'s head-mark and head-lock loops, lines 466–492.
- **Warm (all hits):**

| Workload (4 KiB; 512 B within 3 points except sort gather) | µs | Page acquire | Coalesce | Lookup | Release | Data access | Application |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| refine | 22 | 20 % | 17 % | 13 % | 10 % | 8 % | 26 % |
| IVF-Flat | 285 | 24 % | 22 % | 14 % | 15 % | 11 % | 6 % |
| filter gather | 22 | 15 % | 10 % | 6 % | 7 % | 5 % | 53 % |
| join gather | 52 | 19 % | 13 % | 8 % | 8 % | 7 % | 41 % |
| sample gather, online | 57 | 22 % | 16 % | 11 % | 9 % | 8 % | 30 % |
| sample gather, replay | 9 | 27 % | 19 % | 12 % | 11 % | 9 % | 17 % |
| IVF-PQ | 131 | 2 % | 1 % | 1 % | 1 % | 1 % | 94 % |
| BFS | 76 | 20 % | 14 % | 12 % | 8 % | 7 % | 35 % |
| sort gather | 1,892 | 34 % | 8 % | 6 % | 7 % | 24 % | 18 % |
| IVF build | 745 | 5 % | 4 % | 3 % | 2 % | 2 % | 82 % |
| CAGRA | 9,268 | 21 % | 17 % | 12 % | 11 % | 8 % | 27 % |
| triangles | 19,399 | 29 % | 22 % | 18 % | 15 % | 9 % | 1 % |
| Jaccard | 5,791 | 30 % | 21 % | 17 % | 16 % | 8 % | 2 % |

Within the cache API, over the 4 KiB rows without the compute-bound IVF-PQ and IVF build:

| Where | Mean share of warp samples | Range |
| --- | ---: | ---: |
| Page-state loads in coalesce, lookup and acquire (long scoreboard) | 36 % | 22–49 % |
| `release_page`'s fence (membar) | 9 % | 5–12 % |
| `acquire_page`'s memory order | 9 % | 5–22 % |
| Data access atomics | 9 % | 4–24 % |

Triangles and Jaccard have the most page-state loads and fences; sort gather has the most memory-order
waits and data-access atomics. At 512 B the triangles warm pass takes 17.1 ms instead of 19.4 ms, with the
same mix of states.

## One read, step by step

`block` with one thread and eight reads, one after another. With a single warp, its samples are its
timeline.

| µs per read | With the second read | Without |
| --- | ---: | ---: |
| Total | **56.8** | **29.2** |
| Submit (`read_data`, `sq_enqueue`, `move_tail`) | 9.1 | 9.2 |
| Completion (`cq_poll`, `cq_dequeue`, `move_head_cq`) | 19.7 | 19.2 |
| …of which `cq_poll` asleep or scanning while the SSD works | 11.7 | 11.5 |
| Second-read barrier (`enqueue_second`'s read) | 27.3 | – |
| SSD: doorbell to fetch + fetch to post | 0.9 + 12.7 | 0.9 + 12.7 |
| Post to CQ head doorbell (consume lag) | 6.6 | 6.7 |

- **One read costs 2.1× its SSD time** (29.2 µs against 13.6 µs). Its 15.6 µs on the GPU is a chain of
  dependent global-memory steps: tickets, marks and locks, `membar`/memory-order waits around them, and the
  A100's nanosleep floor of about 1 µs (`-gpgpu_nanosleep_min_ns 997`) in every back-off loop.
- **`read_data` adds a second read.** After its own read completes, it takes a ticket on the page cache's
  `q_tail`. It returns only when a later read has completed and moved `q_head` past that ticket. That later
  read is a 1-LBA read issued by whichever thread holds the cache's single `q_lock`. So a lone read waits for
  two SSD round trips; under load one barrier read releases every ticket taken before it.
- **The A100 agrees.** With an ideal device, the A100 measured 32.8 µs for one lane through `read_data` and
  17.2 µs without the second read ([A100 results, "One command"](../gpu_emulator/docs/a100_results_20261009.md)).
  The simulator's 15.6 µs of GPU time is close to that 17.2 µs.

**Lanes of one warp take turns on their queue.** A warp's lanes always share a queue:

- BaM's `block` gives each warp one queue.
- BaM's cache gives all warps of an SM one queue per SSD: `get_smid() % n_qps` in `page_cache.h`.

With two warps, each alone on its queue, a round of 32 reads takes 300 µs (271 µs without the second read):

| µs per lane | |
| --- | ---: |
| Completion | 5.5 |
| Submit | 2.6 |
| Barrier | 1.2 |

The SSD's part stays at 12.7–15.3 µs, but each completion waits 168–177 µs before the CQ head moves past it.
The A100 takes 237 µs per command for 32 lanes of one warp on one queue through `read_data` (same table).

So a queue fed by one warp's lanes, each issuing its next read after the last, retires about one read per
9.4 µs:

| | 160 such queues | Link needs |
| --- | ---: | ---: |
| 512 B | 17 M reads/s | 51 M/s |
| 4 KiB (64 queues) | 6.8 M reads/s | 6.0 M/s |

`block` shows the same cost in one wave. Its reads are all issued before the SSDs finish, but a warp's lanes
still take their completions one after another. So the last warp ends ~32 × 6 µs after its last completion
is posted, whatever the number of queues.

## What changes the time

### Without the second read

[`no_second_read.patch`](../gpu_emulator/bam_emu/patches/experiments/no_second_read.patch) removes the
`enqueue_second()` call from `read_data`; `write_data` never makes it. It is safe here
because the emulated device writes the payload before it posts the completion. The results still verify.

| Config | Workload | Cold pass µs | × | Link % in reading kernels |
| --- | --- | ---: | ---: | ---: |
| 4k | refine | 144.5 → 109.9 | 0.76 | 31.4 → 41.9 |
| 4k | filter gather | 177.8 → 141.2 | 0.79 | 53.4 → 69.0 |
| 4k | join gather | 393.4 → 253.1 | 0.64 | 29.3 → 47.2 |
| 4k | sample gather, online | 179.8 → 130.3 | 0.72 | 0.5 → 0.7 |
| 4k | sample gather, replay | 65.9 → 44.7 | 0.68 | 0.9 → 1.2 |
| 4k | IVF-PQ | 285.7 → 213.4 | 0.75 | 1.5 → 2.4 |
| 4k | BFS | 284.0 → 198.1 | 0.70 | 4.0 → 5.8 |
| 4k | IVF-Flat | 486.7 → 409.9 | 0.84 | 11.8 → 14.3 |
| 4k | sort gather | 2,539 → 2,536 | 1.00 | 15.6 → 15.5 |
| 4k | IVF build | 977.9 → 887.0 | 0.91 | 12.5 → 17.0 |
| 4k | CAGRA | 10,004 → 9,692 | 0.97 | 0.7 → 0.7 |
| 4k | triangles | 19,452 → 19,433 | 1.00 | 0.1 → 0.1 |
| 4k | Jaccard | 5,847 → 5,824 | 1.00 | 0.2 → 0.2 |
| 4k | BaM bfs | 2,861 → 2,606 | 0.91 | 55.2 → 60.1 |
| 4k | BaM cc | 10,288 → 10,223 | 0.99 | 77.9 → 81.3 |
| 4k | BaM sssp | 7,614 → 5,219 | 0.69 | 44.7 → 65.7 |
| 4k | `block`, 1 thread × 8 | 454.0 → 233.3 | 0.51 | 0.4 → 0.6 |
| 4k | `block`, 2 warps × 8 | 2,398 → 2,165 | 0.90 | 3.6 → 3.9 |
| 4k | `block`, 16,384 threads | 3,234 → 3,167 | 0.98 | 84.6 → 86.4 |
| 512 | refine | 131.9 → 108.8 | 0.82 | 16.5 → 20.3 |
| 512 | filter gather | 227.0 → 220.7 | 0.97 | 38.4 → 39.5 |
| 512 | join gather | 434.9 → 331.6 | 0.76 | 24.7 → 33.1 |
| 512 | sample gather, online | 235.7 → 160.9 | 0.68 | 0.2 → 0.2 |
| 512 | sample gather, replay | 65.5 → 44.5 | 0.68 | 0.5 → 0.7 |
| 512 | IVF-PQ | 303.5 → 231.6 | 0.76 | 1.3 → 1.9 |
| 512 | BFS | 658.2 → 427.6 | 0.65 | 1.6 → 2.3 |
| 512 | IVF-Flat | 1,233 → 882.3 | 0.72 | 4.0 → 5.7 |
| 512 | sort gather | 2,658 → 2,553 | 0.96 | 12.6 → 14.4 |
| 512 | IVF build | 970.2 → 899.2 | 0.93 | 12.2 → 15.5 |
| 512 | CAGRA | 14,425 → 12,393 | 0.86 | 0.5 → 0.4 |
| 512 | triangles | 17,422 → 17,370 | 1.00 | 0.1 → 0.1 |
| 512 | Jaccard | 5,799 → 5,881 | 1.01 | 0.2 → 0.2 |
| 512 | BaM bfs | 9,352 → 9,219 | 0.99 | 22.2 → 22.6 |
| 512 | BaM sssp | 7,724 → 5,242 | 0.68 | 25.5 → 37.8 |
| 512 | `block`, 1 thread × 8 | 454.9 → 233.3 | 0.51 | 0.1 → 0.1 |
| 512 | `block`, 2 warps × 8 | 2,373 → 2,165 | 0.91 | 0.4 → 0.5 |
| 512 | `block`, 16,384 threads | 684.3 → 670.9 | 0.98 | 47.0 → 47.9 |

- **The second passes are unchanged** (0.99–1.00): they do not read.
- **Where the per-queue protocol dominates, the barrier matters little.** Filter gather at 512 B gains 3 %,
  and 32 lanes on one queue gain a tenth.
- **CAGRA gains with the number of barrier reads.** At 512 B it drops 554 of them and 2.0 ms (0.86×); at
  4 KiB, 96 and 0.3 ms (0.97×).
- **Triangles and Jaccard do not change** (1.00–1.01): their reads come first, and the rest is hits.
- **BaM sssp gains as much as the miss-bound fixtures** (0.69× and 0.68×). It waits for pages round after
  round. Its SSDs go from 45 % to 66 % busy at 4 KiB, and from 26 % to 38 % at 512 B.
- **BaM bfs and cc gain little.** bfs gains 9 % at 4 KiB. bfs at 512 B and cc at 4 KiB gain 1 %: their
  time goes to write-backs, and `write_data` has no barrier.
- **`block` at 4 KiB gains 2 %:** its drain sets the time.

### 64 queues per SSD at 512 B

| Workload | Cold pass µs | × | Commands in SSDs | Consume lag µs |
| --- | ---: | ---: | ---: | ---: |
| refine | 131.9 → 152.7 | 1.16 | 101 → 90 | 12.3 → 9.1 |
| filter gather | 227.0 → 200.1 | 0.88 | 543 → 684 | 70.2 → 32.2 |
| join gather | 434.9 → 412.6 | 0.95 | 163 → 178 | 19.2 → 11.4 |
| sample gather, online | 235.7 → 235.1 | 1.00 | 0.9 → 0.9 | 7.1 → 6.8 |
| BFS | 658.2 → 665.8 | 1.01 | 10.0 → 9.9 | 10.0 → 8.7 |
| `block`, 16,384 threads | 684.3 → 605.2 | 0.88 | 3,325 → 4,168 | 222.5 → 174.9 |

- **Filter gather** has 26 commands per queue over its pass. Spread over four times as many queues, it holds
  more commands in the SSDs and halves the completion lag.
- **Refine** gets slower. Its misses now spread thinly: 1.8 commands per doorbell instead of 4.3, and the
  barrier share rises from 11 % to 16 %.
- **`block`** gets one warp per queue. The lead-in shrinks from 98 to 60 µs, and the run ends at 605 µs.
  - The drain ends at ~380–410 µs.
  - The lanes' completions run to about 580 µs, as they do without the barrier (next table).
  - The last barrier read posts at 595 µs.
- **Latency-bound runs** do not change.

### Both: 64 queues and no second read at 512 B

| Workload | Cold pass µs | × | Link % in reading kernels | Consume lag µs |
| --- | ---: | ---: | ---: | ---: |
| filter gather | 227.0 → 173.6 | 0.76 | 38.4 → 51.0 | 70.2 → 29.5 |
| join gather | 434.9 → 288.3 | 0.66 | 24.7 → 38.4 | 19.2 → 11.7 |
| `block`, 16,384 threads | 684.3 → 579.6 | 0.85 | 47.0 → 55.4 | 222.5 → 173.9 |

- **The two limits hide each other.** Filter gather gains 3 % without the barrier and 12 % from more queues,
  but 24 % from both together. Join gather gains 24 % and 5 % separately, and 34 % together.
- **In `block` the lanes' completions are what is left.** All ten SSDs finish by 391 µs, 99 % busy, and the
  last 189 µs are completion handling.

## The bottlenecks

1. **The per-read software path.** A cold pass of these fixtures is a few rounds of misses. Each round costs:
   - about 2× the SSD time in BaM's queue protocol;
   - another 2× for the second-read barrier.

   The SSDs sit idle. Removing the barrier alone gives 1.2–1.6× where misses dominate, BaM's sssp included.
   The rest is the protocol's chain of dependent atomics, fences and ≥1 µs sleeps.
2. **One queue per warp or SM, served one lane at a time.** The lanes of a warp share one queue, and BaM's
   cache maps a whole SM to one queue per SSD.
   - **Completion:** the lanes take their completions one after another, about 5.5–6 µs each. In a closed
     loop one warp's lanes retire about one read per 9 µs; 160 such queues would carry a third of what
     512 B needs.
   - **After a one-wave burst:** without the second read, `block` ends 215 µs (4 KiB) and 237 µs (512 B)
     after its SSDs finish, and 189 µs with 64 queues.
   - **Before it:** a queue's doorbell comes only after `move_tail` has walked the whole wave, ~0.6 µs per
     entry. `block` sends nothing to the SSDs for 199 µs at 4 KiB, with 256 commands per queue.
   - **Filter gather at 512 B** spends 56 % of its warp samples in completion, and its completions are
     consumed 70 µs late.
   - **More queues** shorten the per-queue part (0.88× for filter gather and `block`), not the per-lane part.
3. **The second-read barrier is one GPU-wide chain.** One thread at a time holds `q_lock` and issues the
   1-LBA read that releases everyone's tickets.
   - **After a burst** those reads queue behind it one after another. They overlap the completion tail:
     without them `block` takes 0.98× with 16 queues and 0.96× with 64.
   - **It costs most where misses come in dependent rounds** (item 1).
   - **It also costs where it meets the per-queue limit.** Filter gather at 512 B gains 3 % without it,
     12 % from more queues, and 24 % from both.
4. **The SSDs, only while a burst drains.** Filter gather at 4 KiB is 84 % rate-bound with 118 commands in
   flight. `block`'s drain keeps the SSDs 93–99 % busy at both page sizes, and at 4 KiB the run reaches
   85 % of the link. The link cap matters only there.
5. **The hit path.** In the second pass, BaM's cache API takes 47–98 % of the warp samples (IVF build 18 %,
   IVF-PQ 6 %): page-state loads, `release_page`'s fence and the reference-count atomics. Where it is long,
   it sets the first pass too:
   - **Triangles and Jaccard:** 98 % in the cache API, 19.4 ms and 5.8 ms per pass. With few warps
     resident (the simulator's occupancy is 3–6 %), each warp's dependent loads, fences and atomics are
     not hidden.
   - **CAGRA:** its warm pass takes 9.3 ms of its cold pass's 10.0 ms, 73 % of it in the cache API.
   - **Sort gather:** its warm pass takes 1.9 ms, 82 % of it in the cache API, 24 % in data access alone.
6. **False write-backs in BaM's graph programs.** A non-const `bam_ptr` marks every page it touches
   `DIRTY`, so a small cache writes back pages it never changed. The default `REPLICATE` distribution then
   writes each one to every SSD, one copy after another.
   - At 4 KiB, BaM bfs issues 3.0 writes per read (75 % of its commands) and cc 3.7 (79 %). cc keeps the
     SSDs 78 % busy, mostly with those writes.
   - At 512 B, with ten SSDs, 6.8 and 7.5. The writes hold 54 % (bfs) and 82 % (cc, its first kernel) of
     the warp samples. Removing the second read does not help (0.99×).

## Limits

- **The fixtures are small.** 0.1–2.5 MiB per framework; `block` reads 8 MiB (512 B) or 64 MiB (4 KiB). That
  is why most cold passes are latency-bound; larger inputs would test the throughput limits more.
- **No PCIe timing.** No doorbell, command fetch or payload crosses a timed link.
- **Warp samples are warp time, not the critical path.** The single-warp probes give exact per-read times.
- **The calibration covers the parts that matter here.** The A100 atomic, fence and nanosleep figures come
  from earlier calibration rounds. The simulator's 32-lane round is 1.27× the A100's (300 against 237 µs, the
  A100 with an ideal device).
- **The simulator is faster than the A100 on the longest passes.**
  - The comparison is with the A100 running the SSD emulator, with host work replayed
    ([validation snapshot](../gpu_emulator/docs/data/a100_20261009/validation_atomfit_20261103/points.json)).
  - Ten of the 13 frameworks' BaM passes take 0.79–1.17 of the A100's time.
  - Triangles (0.56) and Jaccard (0.40) are faster here in both passes, so on the A100 their hit path costs
    even more.
  - Sort gather's cold pass takes 0.32 of the A100's time; that gap was not traced.

## Reproduce

```bash
cd AccelSim2-GIDS/gids
python3 scripts/run_bottleneck_breakdown.py --label bottleneck_20261119 --jobs 36
python3 scripts/analyze_bottleneck_breakdown.py --label bottleneck_20261119
python3 scripts/plot_bottleneck_breakdown.py results/bottleneck_20261119/analysis/summary.json \
    ../../docs/figures/bottleneck_breakdown_20261119.svg
python3 scripts/compare_bottleneck_variants.py results/bottleneck_20261119/analysis/summary.json \
    results/bottleneck_nosecond_20261119/analysis/summary.json
```

- **Builds:**
  - simulator `gpu-simulator/build/bottleneck_20261119`;
  - device code `benchmarks/build_bottleneck_20261119/simdev` and `gpu_emulator/build/bottleneck_20261119`.
- **Line maps:** `build_lineinfo_twins.sh` writes the twins and `pairs.json` into `results/<label>/lineinfo`.
- **What-ifs:**
  - `--simdev`/`--simbam` select the `no_second_read` builds (`*_nosecond_20261119`);
  - `--queues 64 --configs 512` selects more queues;
  - both together run as `bottleneck_q64_nosecond_20261119`.
- **Runs in progress:** without `--only-complete`, and with `--out results/<label>/analysis_partial`, the
  analyzer reads the kernels finished so far.
