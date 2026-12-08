# GIDS backend traffic through the SMs

GIDS models BaM's software page cache in its storage backend. BaM's device
code accesses GPU memory to do that work:
- page-state, refcount, metadata and TLB words;
- slot and queue locks;
- SQ entries;
- CQ polls;
- the cache page itself.

In the backend, those accesses are **native children**. Before this change a
child never passed the SM that runs the warp:
- **cluster route.** The owning memory partition injected it straight into
  the requesting cluster's interconnect port (`native_l2_icnt`).
- **sidecar route.** Or it went directly into DRAM.

Either way the child skipped the SM's LDST unit, L1D and TLBs. So the
translation model never saw BaM's cache traffic ([validation.md
§8.3](validation.md)).

`GIDS_NATIVE_CHILD_PATH` routes these children through the requesting SM.

## 1. Paths

| `GIDS_NATIVE_CHILD_PATH` | Where a child enters | Translation | L1D | Reply |
| --- | --- | --- | --- | --- |
| `cluster_icnt` (default, unchanged) | the owning partition injects it at the requesting cluster's ICNT port | none | none | consumed at cluster ejection |
| `sm_tlb` | the requesting SM's LDST unit | that SM's L1 TLB, then the GPC TLB, the shared TLB and a walk | bypassed | consumed at cluster ejection |
| `sm_ldst` | the requesting SM's LDST unit | as `sm_tlb` | cache-slot replays: L1D (hit, MSHR merge, miss, write-through); control words: L1 bypass | returns through the SM's response FIFO |

- Translation needs a timed `-vm_mode`; without translation the SM paths
  still apply their routing.
- Both SM paths need `GIDS_CACHE_REPLAY_HIERARCHY=native_l2_icnt` and
  `GIDS_CONTROL_HIERARCHY=native_l2_icnt`. The profile
  `bam_artifact_calibrated` sets both; a run without them aborts.

## 2. Which traffic goes through the SM

- **Through the SM:** every GPU-side child, meaning every chunk that carries
  a warp key:
  - the probe's METADATA, TLB, PAGE_STATE, REFCOUNT and WARP_GROUP accesses;
  - replacement words;
  - command setup, CID and PRP;
  - the SQ path: ticket, SQE write, tail mark and lock;
  - CQ polls and the consume words;
  - refcount releases, busy polls, publish events and statistics RMWs;
  - every cache-slot replay, read or write.

  A child without a requesting instruction but with a warp key goes through
  that warp's SM. Examples are a page pin released at warp exit and a
  direct-IO producer.
- **Stays on the sidecar:**
  - Device traffic: SSD fills of cache slots, CQE writes, dirty write-back
    reads, SwarmIO SQ fetches and commit descriptors, and async raw-API DMA.
    The SSD reaches GPU memory over PCIe, not through an SM's TLB.
  - Control chunks that straddle a 32-byte sector. These are multi-entry CQ
    poll scans.

## 3. Translating the backend's region

The backend's modeled HBM region has no virtual address of its own. It holds
the cache slots from `GIDS_DRAM_CACHE_BASE` and the control words from
`GIDS_CONTROL_BASE`, both starting at 0 by default.

- **Mapping.** With an SM path and a timed `-vm_mode`, gpgpu_sim maps the
  region at `-vm_gids_va_base` as a gpu_vm identity region
  (`page_table::map_identity`). The default VA is 2^45, which is 32 TiB,
  far above the heap.
- **Translation.** A child is translated under VA = base + (PA − region
  start). The translation returns the backend's own physical address, so the
  SSD's fills and the replays still meet in the same L2 lines.
- **Run output.** The run prints `GPU VM GIDS region: pa=[start, end)
  va=...`. The bfs smoke configuration below maps [0, 0x12a00000), which is
  298 MiB; vectoradd's maps [0, 0xb200000), 178 MiB.
- **Shared TLBs.** The region's pages go through the profile's TLBs, page
  size and range fill. They compete with the program's pages.

### 3.1 Heap placement (`GIDS_REGION_PLACEMENT=heap`)

By default (`fixed`) the region sits at `GIDS_DRAM_CACHE_BASE` and
`GIDS_CONTROL_BASE`: address 0 and just past the cache. Those addresses are
not allocated. The program's own `cudaMalloc` heap starts at `0xc0000000`,
so a large storage window covers part of the cache and all of the control
words. With an 8 GiB cache and the BaM shim's 64 GiB window:

| | cache slots | control words | storage window |
| --- | --- | --- | --- |
| `fixed` | `[0, 8 GiB)` | from `0x200100000` | from `0xc0019900` |
| `heap` | from `0xc0000000` | from `0x2c0100000` | from `0x2e3f19b00` |

Before `14281c8` the overlap made the L2-to-DRAM path take dirty control lines
for storage write-backs (the pre-L2 livelock). That fix keeps L2 write-backs
out of the storage backend, so on `main` `fixed` no longer misroutes. `heap`
removes the overlap itself, the way BaM does, whose page cache, queues and
metadata are `cudaMalloc` allocations:
- **Allocation.** Partition 0's backend allocates the region with
  `gpu_malloc` while the memory partitions are built, before the program's
  first `cudaMalloc`, so every program buffer comes after it. It keeps the
  fixed layout (cache slots, a 1 MiB gap, control words) and is aligned to
  2 MiB.
- **Translation.** With a `-vm_mode`, the region is mapped like a
  `cudaMalloc` range (`gmmu::adopt_gids_heap_region`) instead of the identity
  region at `-vm_gids_va_base`.
  - Every region address the backend sends to memory goes through the
    functional translation a DMA engine uses (`gids_region_pa`). This covers
    children, sidecar DRAM accesses and the slots' L2 invalidations and
    write-backs, so they carry tagged PAs that no VA window can match.
  - A child keeps the VA it came from, and an SM path looks that VA up in its
    TLBs like a warp's access.
- **Cost.** Addresses move, so results differ from `fixed`, which stays the
  default and is unchanged bit for bit.

Reduced `nvm-cache-bench` under `bam_artifact_calibrated`
(`a100_hbm2e_1stack_8ch`, 256 KB L2, 4,096 threads, `pre_l2_pseudo_op`). The
table counts storage-window accesses that were not pre-L2, i.e. L2-to-DRAM
requests the backend took for storage:

| Translation, child path | `fixed`: misrouted / SSD reads / cycles | `heap`: misrouted / SSD reads / cycles |
| --- | --- | --- |
| off | 0 / 256 / 306,871 | 0 / 256 / 307,145 |
| `full`, `cluster_icnt` | 0 / 256 / 309,058 | 0 / 256 / 308,772 |
| `full`, `sm_ldst` | 0 / 256 / 351,706 | 0 / 256 / 350,218 |

- **Launcher verdict.** Every run passes on `main` (2026-10-08,
  `gids/results/at_revalidate_main_20261008/part3`). On 2026-09-27, on a
  build without `14281c8`, the `fixed` runs misrouted 5,144 to 5,735
  accesses, read 731 SSD pages in 740k–747k cycles and failed on
  `gids_total_transactions_legacy_l2_bridge`.
- **Translation.** Map collisions stay 0.

## 4. In the SM

- **Queue.** Each SM queues up to 64 children. When the queue is full, the
  partition retries the next cycle and counts `child_sm_rejections`.
- **TLB entry.** Up to `l1_banks` children per core cycle enter the L1 TLB.
  They share its ports with the warps' own accesses, and a stall keeps them
  queued.
- **`sm_tlb`.** A translated child leaves through the SM's ICNT port, like a
  translated L1-bypass access.
- **`sm_ldst`, replays.** A replay enters the L1D latency queue.
  - A read hit, or a read merged into another request's MSHR entry,
    completes in the SM (`l1d_served`).
  - A miss fills the L1D.
  - A write is written through.
- **`sm_ldst`, the acquire before each replay.** BaM acquires the page before
  it reads it: `state.fetch_add(count, memory_order_acquire)` in
  `page_cache.h`. On NVIDIA GPUs a GPU-scope acquire invalidates the SM's
  L1 (`CCTL.IVALL`). So each replay first invalidates its SM's L1D, and the
  warps' other L1 lines go with it. Without this, a replay would hit a stale
  line of a slot the SSD has since refilled.
- **`sm_ldst`, control words.** They take the L1-bypass path, like BaM's
  atomics and volatile polls. Their replies come back through the response
  FIFO.
- **After the last warp.** An SM whose warps have all exited keeps its LDST
  unit cycling while it still holds children, for example page pins released
  at warp exit.

## 5. Counters

- **gpu_vm:** `gpu_vm_gids_region_{va,pa,bytes}`, `gpu_vm_gids_xlat` and
  `gpu_vm_gids_inject_{l1,icnt}`, printed only with an SM path.
  - The invariant gate checks `gids_inject_l1 + gids_inject_icnt ==
    gids_xlat`.
  - Both terms are also contained in the overall re-injection totals.
- **Per partition:** `gids_native_replay[N]_child_path`,
  `_child_sm_submitted`, `_child_sm_rejections` and `_l1d_served`. The
  fixture gate's replay conservation reads `l2_hits + l2_misses + l1d_served
  == issued`.

## 6. Validation

[validation.md §9](validation.md) records the runs; §10 repeats them on
`main` (2026-10-08). Summary:
- **Default unchanged.** With the default path, every GIDS gate and every
  translation-model matrix reproduces its earlier cycles bit for bit.
- **SM paths.** Under the SM paths, the four GIDS fixtures and the BaM
  smoke programs (bfs with its reference check, vectoradd with its
  write-backs) pass all of these:
  - the fixture or launcher gates;
  - the replay conservation, including `l1d_served`;
  - the translation invariants.

## 7. Not modelled

- **Instruction issue.** The model does not charge the issue cost of BaM's
  device code for these children. `GIDS_CONTROL_ISSUE_ACCOUNTING` is a
  separate knob.
- **Atomicity.** The children stay plain reads and writes. The backend's
  RMW gate provides the exclusion, as before.
- **SSD DMA translation.** The DMA goes through the GPU's host-interface MMU
  and BAR1; neither is modelled.
- **Acquire placement.** The acquire's L1 invalidation is placed at the
  replay, not at the acquire RMW itself.
- **Shared-TLB merging.** Its MSHR still merges per page, as in the baseline.
