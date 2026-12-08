# GPU address translation: baseline design (single GPU)

Branch: `feat/address-translation`. Scope: a common, scheme-independent
virtual-memory timing model for the Accel-Sim 2.0 / GPGPU-Sim backend of GIDS.
Written 2026-09-23; results are in [validation.md](validation.md),
sources and licenses in [source_manifest.md](source_manifest.md).

Nothing here is a hardware measurement. Every default below is either taken
from a named research configuration (RTX 3070-class simulations) or is an
explicit design assumption; none of them is a verified H100 parameter.

Added on 2026-09-24; the defaults below are still the paper profile:
- the published-hardware profile, with GPC TLBs, sectored XOR-indexed TLBs
  and NVIDIA page tables ([hw_profile.md](hw_profile.md));
- range-filling walks (statistics in §8);
- the launch-flush option (§4);
- the identity mapping that translates the GIDS backend's traffic (§7,
  [gids_children.md](gids_children.md)).

## 1. What is reused from Zoon17/gpgpu-sim-mcm-vm

Base code: [Zoon17/gpgpu-sim-mcm-vm](https://github.com/Zoon17/gpgpu-sim-mcm-vm)
at `cad2185b5fb14549b5a4ead89e37d684fd05ca74` (still the only commit on `main`
on 2026-09-23; three commits in total; BSD 3-Clause). Its VM code is written
for GPGPU-Sim 4.2 with multi-chip-module (MCM) support woven through the TLB,
allocator, address decoder and caches, so it was **re-implemented** for the
Accel-Sim 2.0 / GIDS pipeline rather than copied. The new code lives in
`gpu-simulator/gpgpu-sim/src/gpgpu-sim/gpu_vm.{h,cc}` and keeps the Zoon17
copyright and license notice.

| Zoon17 component | Decision | Where in GIDS | Notes |
| --- | --- | --- | --- |
| `tlb_tag_array` L1 TLB (unified list, LRU, return queue per L1 bank, `l1_tlb_latency`) | Reuse (re-implemented) | `gpu_vm::l1_tlb`, `gpu_vm::tlb_array` | Set-associative/fully-associative LRU array; one latency-ordered ready queue per SM |
| L1 TLB MSHR (`mshr_table`, entries + merge limit, `mark_ready` pushes waiters to the return queue) | Reuse | `l1_tlb::m_mshr` | Merge limit counts all requests of an entry (Zoon17 `full()`) |
| Shared L2 TLB (per-chiplet `tlb_tag_array`, request queue with `l2_tlb_latency`, `l2_tlb_ports`, head-of-line blocking) | Modify | `gpu_vm::gmmu` | One GPU-wide L2 TLB instead of one per chiplet |
| L2 TLB set index (`get_tlb_index`: XOR of key bits 20/27/34+) | Modify | `tlb_array::set_of` | Zoon17 applies the hash to the 4 KiB key, so it selects VA bits >= 32 and puts a whole 4 GiB window into one set; replaced by VPN modulo #sets |
| L2 TLB MSHR + `stall` backpressure when the walk queue is full | Reuse | `gmmu::m_l2_mshr`, `m_backpressure` | Merge default generalised (section 4) |
| `PageWalkSubsystem`, `PageWalker`, `PageWalkQueue` (finite walkers, FIFO queue, enqueue succeeds if a walker is idle or the queue has room) | Reuse | `gmmu::m_walkers`, `m_walk_queue` | DWS per-app walker partitioning and stealing excluded (single application) |
| `PageWalkCache` (set-associative LRU, latency queue, ports, probe at walk start, fill on lookup miss) | Modify | `gmmu::m_pwc` | Probed once at walk start (longest prefix); filled when the PTE read returns, not at lookup time |
| Page-walk request chain (`mem_fetch(parent)` children, PTE request per level through the requesting SM's L1D TLB-miss queue, completion via `done_tlb_req`) | Modify | `gmmu::make_pte_read`, `gpgpu_sim::vm_cycle`, `simt_core_cluster::icnt_cycle` | Same route (the requesting SM's interconnect port), but a flat walker state machine and 32 B physical sector reads; PTE reads bypass the L1D, never enter the LDST unit |
| `page_table` (radix levels from `va_mask`, 64 KiB leaf tables of 32 entries = 256 B, 2 MiB pages skip the last level) | Reuse (geometry) | `gpu_vm::page_table::pte_addr` | Same 4-level 48-bit geometry and 64 KiB / 2 MiB handling |
| PT page allocation from a dedicated PT_SPACE 2 MiB block in allocation order | Modify | `page_table::pte_addr` | Pure function of the VA (linear per-level layout); see section 2.3 |
| `mmu`, `DRAM_layout`, `Hub`/`VMM`/`PMM` allocator (simulator-owned VAs, per-chiplet frame pools, first-touch/round-robin/kernel-wide placement) | Exclude / replace | `page_table::compute_pfn` | GIDS keeps the program's own VAs; placement is a seeded pure function (section 2.3). MCM placement policies excluded |
| `addrdec_tlx` / `partition_address` translating VA->PA internally with `appID`/level/chiplet arguments | Replace | `mem_fetch::vm_retarget` + `addrdec` route mask | The `mem_fetch` itself carries the PA after translation |
| MCM: `inter_chip_interconnect`, remote caching, chiplet-local L2 TLBs, `enable_mem_side`, `mcm_*` scheduling | Exclude | — | Not needed for a single GPU (section 5) |
| `vm_config` modes 0-3 (baseline, ideal TLB, ideal L2 TLB, ideal page walk) | Modify | `-vm_mode off/ideal/ideal_l2tlb/full` | Zoon17 mode 3 (all walks hit the L2) is not provided |
| `enable_walk_fault`, page-fault trigger, UVM hooks | Exclude | — | Resident memory only (section 7) |
| Statistics (`l1/l2_tlb_tot_*`, `pw_tot_lat`, `pwq_tot_lat`, `pwc_*`) | Reuse (extended) | `gpu_vm::stats` | See section 8 |

## 2. Architecture

### 2.1 Structures and default parameters

| Structure | Default | Option | Source of the default |
| --- | --- | --- | --- |
| Page size (one per run) | 64 KiB | `-vm_page_size 4096/65536/2097152` | SoftWalker Table 3 base page. Avatar uses 4 KiB, the Zoon17 manual 2 MiB |
| L1 TLB per SM | 32 entries, fully assoc., LRU, 10 cycles | `-vm_l1_tlb_entries/assoc/latency` | SoftWalker Table 3 |
| L1 TLB lookup ports | 4 per SM per core cycle | `-vm_l1_tlb_ports` | Zoon17 tested config, Avatar Table II (4 ports) |
| L1 TLB MSHR | 32 entries x 192 requests | `-vm_l1_tlb_mshr_entries/merge` | SoftWalker Table 3 |
| Shared L2 TLB | 1024 entries, 16-way, LRU, 80 cycles | `-vm_l2_tlb_entries/assoc/latency` | SoftWalker Table 3 |
| L2 TLB lookup ports | 8 per core cycle | `-vm_l2_tlb_ports` | Zoon17 tested config, Avatar Table II |
| L2 TLB MSHR | 128 entries x (number of SMs) L1 misses | `-vm_l2_tlb_mshr_entries/merge` (0 = #SMs) | 128: SoftWalker Table 3. SoftWalker's 46 merges on its 46-SM GPU is one per SM; generalised as one waiter per L1 TLB (a per-SM waiter bit). Set 46 to reproduce the paper value |
| L2 TLB input queue | unbounded beyond the L1 MSHRs | `-vm_l2_tlb_queue_entries` | Zoon17 sizes it as L1 MSHR entries x SMs, i.e. never full |
| Page-table walkers | 32 | `-vm_page_walkers` | SoftWalker Table 3, Zoon17 config |
| Page-walk queue (PWB) | 128 waiting walks | `-vm_page_walk_queue_entries` | Avatar Table II |
| Page-walk cache | 32 entries, fully assoc., 10 cycles, 4 lookups/cycle | `-vm_pwc_*` | Entries: SoftWalker Table 3. Latency/ports: Zoon17 config |
| PTE reads per cluster | 1 per core cycle | `-vm_pte_inject_per_cluster` | Zoon17 injects one TLB-miss-queue request per L1D cycle |
| Physical data memory | 80 GiB | `-vm_phys_mem_size` | Capacity of the 80 GB H100 SXM product; only used for placement arithmetic |

The L1 TLB is looked up **before** the L1D (translate, then access the cache).
Its hit latency is therefore added to every translated access, as in Zoon17
(TLB return queue, then a second L1D access) and SoftWalker's baseline ("first
looks up the TLB ... before accessing the cache hierarchy"). A VIPT L1 whose
TLB lookup fully overlaps the tag access can be approximated with
`-vm_l1_tlb_latency 0`.

### 2.2 Modes: mapping and timing are separate questions

| Mode | Placement (VA -> PA) | Translation timing | Purpose |
| --- | --- | --- | --- |
| `off` (default) | none: timing addresses stay VAs | none | Bit-identical legacy simulator |
| `ideal` | same placement as `full` | zero: the PA is applied when the `mem_fetch` is built | Upper bound for the same physical layout |
| `ideal_l2tlb` | same | L1 TLB timed; every L2 TLB lookup hits | Separates L1 reach from walk cost |
| `full` | same | L1/L2 TLB, both MSHRs, walkers, queue, PWC and PTE memory traffic | The baseline |

`ideal` and `full` share placement, so their difference is translation cost
alone. `off` differs from both in placement unless `-vm_mapping_policy
identity` is used; `ideal` + `identity` is bit-identical to `off` (validated).

### 2.3 Physical placement and page-table memory

Placement is a **pure, seeded function of the virtual page number**. No
allocation-order state exists, so every configuration (baseline, ideal and
every option set) sees exactly the same mapping and the
same page-table layout, independent of the timing-dependent order in which
pages are first touched.

| Policy | Frame of a page | Contiguity |
| --- | --- | --- |
| `contiguous` (default) | `(VPN - VPN(0xC0000000)) mod frames` | PA = VA - heap base: every allocation contiguous, constant V2P offset |
| `chunk_shuffle` | seeded permutation of 2 MiB chunks, offset kept | contiguous within 2 MiB (UVM-style 2 MiB chunk reservation) |
| `page_shuffle` | seeded permutation of page frames | none beyond one page |
| `identity` | frame number = VA frame number | as the VA |

Permutations are 4-round Feistel networks with cycle walking (bijective).
Distinct VAs that are congruent modulo the physical size would collide; a
collision is resolved by probing and counted in `gpu_vm_map_collisions`
(the validation gates require 0).

Translated PAs carry a namespace bit (`-vm_pa_namespace_bit`, default 48):
`PA = 2^48 | frame << page_shift | offset`. Untranslated address classes
(instruction fetch, constant/texture, GIDS synthetic HBM addresses, which all
lie below 2^47) can therefore never alias a translated line in an L2 tag or be
matched against a GIDS storage window. Address decoding (DRAM chip/bank/row,
sub-partition, partition address) ignores bits at and above the namespace bit
(`linear_to_raw_address_translation::set_route_mask`), so routing depends only
on the frame address. This matters for non-power-of-two channel counts, where
the decoder takes `(addr >> 8) % channels` over all bits; with it, `identity`
placement routes exactly like `off`.

Page tables are a 4-level radix tree over a 48-bit VA with 9 index bits and
8-byte entries per level (Zoon17 `va_mask`, SoftWalker/Avatar 4-level tables):

| Page | Walk steps (root first) | Leaf table |
| --- | --- | --- |
| 4 KiB | VA[47:39], [38:30], [29:21], [20:12] | 512 entries, 4 KiB |
| 64 KiB | VA[47:39], [38:30], [29:21], [20:16] | 32 entries, 256 B (Zoon17 layout) |
| 2 MiB | VA[47:39], [38:30], [29:21] (leaf) | 512 entries |

Tables live in `[2^47, 2^48)` of the translated namespace, above every data
frame, in a linear per-level layout: the table of step `s` for VA prefix `p`
is at `s * 2^40 + p * table_bytes`. Leaf tables of consecutive 2 MiB regions
are therefore physically adjacent, which is what Zoon17 produces for
sequential allocations (it packs PT pages into a dedicated 2 MiB block in
allocation order). PTE *values* are held by the simulator's page-table model;
PTE *reads* are real 32-byte memory requests that model timing and traffic.
Functional device memory is not modified.

Address bounds are checked before translation. Virtual pages must fit the
configured radix geometry. Ordinary `identity` placement and raw identity
physical regions stay below `2^47`, where the model reserves page-table memory
and namespace tags. Raw identity regions cannot overlap one another physically
or retarget a VA whose translation has already been materialised.

The linear page-table layout also checks its physical offset before adding the
namespace bits. NVIDIA v3 with 64 KiB or 2 MiB pages supports the full 57-bit VA
geometry. Extremely high v3 VAs with 4 KiB pages can exceed the fixed 128 TiB
page-table region and are rejected explicitly; sparse page-table allocation or
a larger physical namespace is not implemented. This prevents a high PTE from
silently aliasing a lower PTE.

Mapping lifetime: `cudaMalloc` ranges are recorded as mapped at allocation
(`gpgpu_t::vm_notify_device_malloc`); other addresses (static globals, local
memory) are mapped on first touch. Placement does not depend on either. GPGPU-Sim's
`cudaFree` is a no-op, so mappings never change during a run.

## 3. Request semantics and state transitions

### 3.1 Which requests are translated

| Request | Address before | Translated | Where / how |
| --- | --- | --- | --- |
| Global and local loads/stores through the L1D | VA (local: GPGPU-Sim's per-thread timing address in the local window) | Yes | `ldst_unit::vm_translate_accessq` -> L1 TLB -> `vm_inject_translated` -> L1D latency queue |
| L1-bypass accesses (`.cg`, global atomics, TMA, `gmem_skip_L1D`) | VA | Yes | Same, re-injected into the interconnect |
| LDGSTS (cp.async) global side | VA | Yes | Same paths |
| GIDS pre-L2 storage-window accesses | storage-window VA | **No** | Claimed by the pre-L2 intercept before translation; a warp mixing storage and native lanes splits them as before |
| GIDS native cache replay, control, sidecar DRAM, slot writeback/invalidate | synthetic GIDS HBM address | No (treated as physical) | Generated by the memory-partition backend; untagged namespace |
| GIDS request-level async DMA buffer lines | buffer VA | Functional translation | `gids_async` uses `vm_device_physical`: a DMA engine targets pinned physical lines |
| Copy-engine L2 warm-up (`perf_memcpy_to_gpu`) | VA | Functional translation | Warmed lines are the ones translated accesses probe |
| L1/L2 writebacks, L2 sector children, write-allocate reads | derived from a PA | Already physical | — |
| Page-walk PTE reads | PA | Never | Flagged (`is_vm_pte`); excluded from the L2 request coalescer, from GIDS window matching and from architectural read counters |
| Constant / texture / parameter caches | VA | No (limitation) | Perfect constant cache in every GIDS config |
| Instruction fetch | `0xF0000000 + PC` | No (limitation) | Perfect instruction cache in every GIDS config |

Legacy post-L2 storage interception (matching L2 misses against VA windows)
cannot see translated requests; `gids_backend_t::handles_request` rejects
physical requests explicitly. VM modes are supported with the default
pre-L2 intercept path.

### 3.2 Request life cycle (`full`)

```
LDST access (VA) --lookup port--> L1 TLB
  hit ----------------------------------------------> ready @ now + L1 lat
  miss, entry exists, merge slot ------------------> waits in L1 MSHR
  miss, new entry, L2 accepting --> L1 MSHR + request to L2 TLB (arrives now + L2 lat)
  no port / MSHR entry / merge slot / L2 backpressure --> TLB_STALL, access stays
                                                          at the queue head, retried

L2 TLB, in order, <= l2_ports per cycle, head-of-line blocking on failure
  hit / ideal_l2tlb --> fill requesting L1 TLB (its MSHR waiters become ready
                        after one more L1 TLB latency)
  miss, MSHR entry exists, merge slot --> add waiter
  miss, new entry, walk accepted --> L2 MSHR entry + walk queued
  MSHR full / merge full / walk queue full --> head blocked (retry next cycle);
                        walk-queue-full also blocks new L1 misses (backpressure)

Walker: idle -> takes oldest walk -> PWC lookup (port, latency; longest prefix
  gives the first step to read) -> for each remaining step: PTE read (32 B
  physical sector) injected from the requesting SM's cluster port -> ICNT ->
  L2 -> (HBM) -> ICNT -> intercepted at the cluster -> next step (PWC filled
  for the level just read) -> leaf returned: L2 TLB fill, every L2 MSHR waiter
  fills its L1 TLB, walker idle

Translated request: mem_fetch retargeted to its PA (routing re-decoded) ->
  ready queue -> oldest-first re-injection, <= l1_banks per cycle, into the
  L1D latency-queue slot of its physical bank or the interconnect; a busy
  slot is skipped (bounded look-ahead) -> unmodified L1D / L2 / DRAM path ->
  unmodified response, writeback and scoreboard release
```

Ownership: the `mem_fetch` is owned by the L1 TLB MSHR while it waits, by the
L1 ready queue once translated, and by the original L1D / interconnect path
after re-injection. A PTE read is owned by its walker until the reply is
consumed and deleted at `gmmu::pte_reply`. Exactly one reply completes each
request, as before translation.

Accounting: an accepted access leaves the instruction's access queue
immediately and is booked exactly as the untranslated path books it when it
consumes the access (`inc_store_req` for stores, sector-count for sectored
MSHRs, `inc_tma_load_req` for bypassing TMA loads). Loads keep their
`m_pending_writes` counts from issue. Warp exit, fences and kernel completion
therefore keep waiting for requests that are still being translated.

## 4. Capacities, waiting and retry

| Resource | Capacity | Full behaviour |
| --- | --- | --- |
| L1 TLB lookup ports | `l1_ports` per SM per cycle | Access waits at the head of the LDST access queue (`TLB_STALL`) |
| L1 MSHR entries / merge | `l1_mshr_entries` pages / `l1_mshr_merge` requests | Same |
| L2 TLB acceptance | walk queue has room (and `l2_queue_entries` if set) | New L1 misses stall at the L1 (merges still proceed) |
| L2 TLB service | `l2_ports` in-order lookups per cycle | Failed head blocks the queue (Zoon17 semantics) |
| L2 MSHR entries / merge | `l2_mshr_entries` pages / #SMs waiters (default) | Head blocked |
| Walk queue | `walk_queue_entries` + idle walkers | Head blocked; `m_backpressure` set until space frees |
| Walkers | `num_walkers` | Walks wait in the queue |
| PWC ports | `pwc_ports` lookups per cycle | Walker waits (`pwc_port_wait_cycles`) |
| PTE injection | `pte_inject_per_cluster` per cycle and the cluster's ICNT buffer | Read waits in the per-cluster outbound queue |
| Re-injection | `l1_banks` per SM per cycle, free latency-queue slot / ICNT buffer | Request waits in the ready queue (`translated_wait_cycles`) |

The `ideal_l2tlb` mode still respects a configured finite L2 input queue;
only the lookup result is idealised. TLBs and the page-walk cache use the
order of successful accesses/fills to break LRU ties within a core cycle.
Read-only probes do not update replacement order.

No structure has a timeout. Progress holds because every waiting request is
attached to a resource that is released by a completion that does not depend
on the waiter (MSHR entries are freed by fills, walkers by PTE replies, which
use the ordinary response network). The stress configuration (every capacity
1, no PWC, one walker, zero queue) is part of the validation.

GPGPU-Sim's deadlock detector declares a deadlock when no instruction commits
for 50,000 cycles. Under minimum capacities a single gather instruction can
legitimately wait for 32 fully serialised walks, so the detector now also
accepts completed translation events (`gmmu::progress()`: L1 fills, finished
walks, returned PTE reads, re-injections, L2 hits) as forward progress. It
still fires when translation work is pending and none of it completes. The
check is unchanged with `-vm_mode off`. `-vm_progress_interval N` prints a
`gpu_vm_progress:` line every N cycles for long runs.

Kernel boundaries: TLBs and the PWC persist across kernels (no
context switch); `-vm_flush_at_kernel_launch 1` invalidates all TLB and PWC
entries at every launch. In-flight translations are unaffected by a flush
because mappings never change. The published-hardware profiles do not
flush: the [A100 probes](hw_ubench.md) found no flush at ordinary kernel launch. `gpgpu_sim::active()` and the GIDS
completion-driven drain also wait for `gmmu::busy()` (L1 MSHRs and ready
queues, L2 queue and MSHR, walk queue, walkers, outbound PTE reads). Every
stats block ends with `gpu_vm_drain: clean=...`.

## 5. MCM removal and routing

All chiplet structures of Zoon17 are dropped: one L2 TLB, one walker pool, one
PWC, no remote-access classification, no chiplet-aware placement. The
Accel-Sim 2.0 H100 model's own chiplet partitioning of the L2
(`-gpgpu_n_chiplet_partition`, `fold_to_chiplet`) is left untouched: a
translated request re-runs the same `addrdec_tlx(pa, ..., tpc)`, so it is routed
exactly as an untranslated request with that address from the same TPC. PTE
reads use the tpc of the SM whose miss started the walk.

## 6. Comparison schemes

Avatar (MICRO 2024) and SoftWalker (MICRO 2025) were re-implemented on
branches of this baseline in September 2026 and removed on 2026-10-26. Their
papers remain the sources of the paper profile's defaults (§2.1,
[source_manifest.md](source_manifest.md)).

## 7. Not modelled (and what it rules out)

- **UVM**: no page faults, migration, oversubscription, demand-paging latency
  or TBN prefetching. Avatar's oversubscription results (Fig. 19, 20b),
  false speculation on non-resident pages and migration-time shootdowns, and
  SoftWalker's fault-buffer (FFB) path cannot be reproduced.
- One page size per run; no mixed sizes, promotion or demotion.
- No translation of instruction, constant or texture accesses, and no
  translation cost for the GIDS backend's own software-cache traffic.
- No translation of storage-window accesses (§3). By default the GIDS
  backend's own traffic is not translated either: it is injected at the
  requesting cluster's port or into DRAM. A BaM program then translates only
  its ordinary GPU-memory accesses (validation.md §8).
- `GIDS_NATIVE_CHILD_PATH=sm_tlb|sm_ldst` changes that for the traffic BaM's
  device code makes on behalf of a warp. Page state, refcounts, locks, SQ/CQ
  words and cache-slot replays then go through the requesting SM's TLBs, and
  under `sm_ldst` its L1D ([gids_children.md](gids_children.md)).
- No selective TLB shootdown (mappings never change); full flush only.
- Trace-driven mode (`accel-sim.out`) shares the LDST path and maps traced
  VAs with the same placement function (no allocation information exists in
  traces, so nothing is recorded as eagerly mapped). The frontend builds with
  the changes, but no trace was executed: no Accel-Sim traces exist locally
  and NVBit is not installed. GIDS itself runs execution-driven only.
- Functional atomics of the *unmodified* simulator are not exact on the
  tested SM90 config: the L2 request coalescer (LRC) and the 2-partition L2
  lose same-word/same-sector atomic updates from different SMs (reproduced
  without translation; exact with `-gpgpu_lrc_enabled 0
  -gpgpu_n_chiplet_partition 1` and on the canonical GIDS configs). Atomic
  probes run with those two options; the issue is reported separately.

## 8. Statistics

Printed with every kernel's statistics (cumulative, `gpu_vm_*`). A "request"
is one coalesced access (one `mem_fetch`). `-vm_selftest 1` additionally runs
the built-in unit checks of the functional parts (keyed permutation,
placement and its inverse for every policy and page size, radix-table layout,
LRU arrays) at start-up and aborts on failure.

| Counter | Definition |
| --- | --- |
| `l1_lookups` / `l1_access` | Every L1 TLB probe including rejected retries / accepted requests (`hit + miss + mshr_merge`) |
| `l1_hit`, `l1_miss`, `l1_mshr_merge` | Accepted hits, new MSHR entries, merges |
| `l1_fail_{port,mshr_entry,mshr_merge,l2_backpressure}` | Rejected lookups (each retried) |
| `xlat_requests`, `xlat_latency_avg/max/hist_log2` | Requests translated; cycles from acceptance to translated PA ready (hits: L1 latency) |
| `l1_miss_latency_avg/max` | Cycles from L1 MSHR allocation to L1 fill |
| `translated_inject_{l1,icnt}`, `translated_bank_conflicts`, `translated_wait_cycles` | Re-injections; ready-but-waiting request-cycles |
| `l2_lookups` / `l2_access`, `l2_hit`, `l2_miss`, `l2_mshr_merge` | As for L1 (one access per L1 miss) |
| `l2_{mshr_entry,mshr_merge,walk_queue}_full_stall` | Cycles the L2 queue head was blocked, by cause |
| `l2_backpressure_cycles` | Cycles new L1 misses were refused |
| `l2_queue_*`, `l2_mshr_*`, `walk_queue_*`, `active_walkers_*` | `_max` and `_integral` (sum over core cycles; divide by cycles for the mean) |
| `walks_{enqueued,started,completed}` | Unique walks (= L2 misses) |
| `walk_queue_latency_avg/max` | Enqueue to walker start (queueing delay) |
| `walk_service_latency_avg/max` | Walker start to completion (PWC lookup + PTE reads) |
| `walk_pwc_cycles`, `walk_mem_cycles` | Service-time split: PWC lookup vs PTE memory round trips |
| `walk_latency_hist_log2`, `walk_mem_reads_hist` | Queue + service latency histogram; levels a walk read from memory (one read each, except a range-filling walk's leaf level, see `pte_range_reads`) |
| `pwc_lookup/hit/miss`, `pwc_hit_by_step`, `pwc_fill` | One lookup per walk; step whose entry hit |
| `pte_reads_issued/returned`, `pte_reads_by_step`, `pte_bytes` | PTE memory traffic (32 B per read) |
| `pte_l2_hit/miss` | L2 outcome of each PTE read |
| `pte_mem_latency_avg/max`, `pte_inject_wait_cycles` | Issue-to-reply cycles; cycles waiting for the cluster port |
| `map_collisions`, `pages_touched`, `pt_tables_touched` | Placement health and footprint (pages installed by range fills count as touched) |
| `ldst_tlb_stall_cycles` | SM-cycles in which the LDST unit could not hand an access to its L1 TLB (ports, MSHR, L2 backpressure); the same cycles are recorded as `TLB_STALL` in the shader's (unprinted) stall breakdown |
| `gpcs`, `l1_arrays` | Number of GPC TLBs and of L1 TLB arrays (one per TPC). This and the rows below are printed only when an option of [hw_profile.md](hw_profile.md) is set |
| `gpc_lookups` / `gpc_access`, `gpc_hit`, `gpc_miss`, `gpc_mshr_merge`, `gpc_fill`, `gpc_fill_waiters` | As for L1, summed over GPCs: one access per L1 miss. A GPC hit fills the requesting L1 TLB. With this level, `l2_access` counts GPC misses and the shared TLB's MSHR merges per GPC |
| `gpc_{mshr_entry,mshr_merge}_full_stall`, `gpc_l2_backpressure_stall` | Cycles a GPC queue head was blocked, by cause |
| `gpc_mshr_*`, `gpc_queue_*`, `gpc_miss_latency_avg/max` | As for the shared TLB |
| `{l2,gpc}_entry_alloc`, `_sub_fill`, `_sector_miss` | Entries allocated; fills that added a page to a range already present; lookups that found the range but not the page's sub-entry |
| `{l2,gpc}_victim_{hit,insert,flush}` | Victim-buffer hits (the entry moves back into its set), evicted entries kept, buffers emptied because another set evicted |
| `walk_range_fill`, `gpc_range_fill`, `pte_range_reads` | With `-vm_walk_fill_range`: pages a walk installed in the shared TLB besides its own; pages GPC fills copied from the shared TLB besides the requested one; leaf sector reads beyond one per walk (`walk_leaf_reads` − 1 each, printed on the config line) |
| `gids_region_{va,pa,bytes}`, `gids_xlat`, `gids_inject_{l1,icnt}` | With `GIDS_NATIVE_CHILD_PATH=sm_tlb\|sm_ldst`: where the GIDS backend's modeled HBM region is mapped (`-vm_gids_va_base`), and the backend children the L1 TLBs accepted and where they were re-injected (part of the overall totals) |

With the GPC level a second drain line, `gpu_vm_drain_gpc`, reports what is
left in the GPC queues and MSHRs; the `clean` flag of `gpu_vm_drain` covers
both.
