// Single-GPU virtual-memory (address-translation) timing model for GIDS.
//
// Copyright (c) 2026 GIDS-sim contributors.
//
// Design lineage and attribution
// ------------------------------
// The structure of this model (per-SM L1 TLB with a translation MSHR and a
// latency-ordered return path, a shared L2 TLB with its own MSHR and a
// port-limited request queue, a page-walk subsystem made of a finite walker
// pool, a FIFO page-walk queue and a page-walk cache, a multi-level radix page
// table whose entries live in simulated physical memory and are read through
// the ordinary memory hierarchy from the requesting SM's interconnect port,
// 4 KiB / 64 KiB / 2 MiB page sizes with 256-byte 64 KiB leaf tables, and the
// baseline / ideal-TLB / ideal-L2-TLB mode split) follows
// Zoon17/gpgpu-sim-mcm-vm (https://github.com/Zoon17/gpgpu-sim-mcm-vm, commit
// cad2185b5fb14549b5a4ead89e37d684fd05ca74, src/gpgpu-sim/tlb.{h,cc},
// pagewalk.{h,cc}, memory_owner.{h,cc}, mshr.{h,cc}), which carries:
//
//   Copyright (c) 2023-2026 Junhyeok Park. All rights reserved.
//   Licensed under the BSD 3-Clause License.  Redistribution and use in source
//   and binary forms, with or without modification, are permitted provided
//   that the following conditions are met: (1) redistributions of source code
//   must retain the above copyright notice, this list of conditions and the
//   following disclaimer; (2) redistributions in binary form must reproduce
//   the above copyright notice, this list of conditions and the following
//   disclaimer in the documentation and/or other materials provided with the
//   distribution; (3) neither the name of the copyright holder nor the names
//   of its contributors may be used to endorse or promote products derived
//   from this software without specific prior written permission.
//   THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS
//   IS" AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO,
//   THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR
//   PURPOSE ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR
//   CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL,
//   EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO,
//   PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR
//   PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF
//   LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING
//   NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE OF THIS
//   SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
//
// That code credits Mosaic (MICRO'17) / MASK (ASPLOS'18, CMU SAFARI) and DWS
// (HPCA'21, IISc) for portions of its initial VM logic.  Nothing here is a
// verbatim copy: the classes were re-implemented for the Accel-Sim 2.0 / GIDS
// pipeline without the multi-chip-module (MCM) code.  Every deviation
// (single shared L2 TLB, physically addressed mem_fetch, deterministic
// timing-independent physical placement, fill-on-return page-walk cache,
// modulo L2-TLB set index, ...) is listed with its reason in
// docs/address_translation/design.md and source_manifest.md.
//
// Optional structures from published reverse engineering of NVIDIA GPUs (a
// per-GPC TLB level, TLB entries with sub-entries, XOR set indexing, a sliced
// shared TLB with victim buffers, TPC-shared L1 TLBs and NVIDIA's documented
// page-table formats) are described in docs/address_translation/hw_profile.md.
// All of them are off by default.

#ifndef GPU_VM_H
#define GPU_VM_H

#include <cstdint>
#include <cstdio>
#include <deque>
#include <map>
#include <unordered_map>
#include <vector>

#include "../abstract_hardware_model.h"
#include "../option_parser.h"

class mem_fetch;
class memory_config;
class gpgpu_context;

namespace gpu_vm {

enum vm_mode {
  VM_MODE_OFF = 0,          // no translation; timing addresses are VAs
  VM_MODE_IDEAL = 1,        // functional VA->PA, zero translation timing
  VM_MODE_IDEAL_L2TLB = 2,  // L1 TLB timed, every L2 TLB lookup hits
  VM_MODE_FULL = 3          // L1/L2 TLB, MSHRs, walkers, PWC, PTE traffic
};

enum pt_format {
  PT_X86_4LEVEL = 0,  // 48-bit VA, four 9-bit levels (Zoon17 geometry)
  PT_NVIDIA_V2 = 1,   // Pascal..Ampere: 49-bit VA, PD3..PD0 + PT
  PT_NVIDIA_V3 = 2    // Hopper+: 57-bit VA, PD4..PD0 + PT
};

enum tlb_index {
  TLB_INDEX_MODULO = 0,  // tag modulo the number of sets
  TLB_INDEX_XOR = 1      // XOR-folded virtual-address bits (hw_profile.md)
};

enum map_policy {
  MAP_CONTIGUOUS = 0,     // PA = VA - heap base (mod memory): offsets kept
  MAP_CHUNK_SHUFFLE = 1,  // seeded permutation of 2 MiB chunks
  MAP_PAGE_SHUFFLE = 2,   // seeded permutation of page frames
  MAP_IDENTITY = 3        // frame number = VA frame number
};

const char *mode_name(unsigned mode);
const char *policy_name(unsigned policy);

// Walk geometry (config::derive_walk_geometry).  The default format is a
// 48-bit virtual address with 9 index bits per radix level (512 x 8-byte
// entries per table): 4 KiB and 64 KiB pages walk four levels, a 64 KiB leaf
// table has 32 entries (VA[20:16]) and occupies 256 bytes, and 2 MiB pages end
// at the third level (VA[29:21]).  The NVIDIA formats add levels above and use
// 16-byte entries at PD0 (VA[28:21]), where 2 MiB pages end.
const unsigned VA_BITS = 48;
const unsigned PTE_BYTES = 8;
const unsigned CHUNK_SHIFT = 21;  // 2 MiB placement granularity
// Frames of identity regions (page_table::map_identity) carry this tag so that
// make_pa() returns their raw physical address; no placed frame has it.
const new_addr_type IDENTITY_FRAME = 1ULL << 44;
const unsigned MAX_WALK_STEPS = 6;
const unsigned PTE_READ_BYTES = 32;  // one L2 sector per PTE read
const unsigned MAX_TLB_SUB_ENTRIES = 16;

struct config {
  config();
  void reg_options(option_parser_t opp);
  // Parses the string options and validates every combination; aborts with a
  // message on an unsupported configuration instead of silently degrading.
  void finalize();
  void print(FILE *fp) const;

  bool enabled() const { return mode != VM_MODE_OFF; }
  bool timed() const {
    return mode == VM_MODE_FULL || mode == VM_MODE_IDEAL_L2TLB;
  }

  // raw option storage
  char *mode_opt;
  char *policy_opt;
  char *pt_format_opt;
  char *gpc_tpcs_opt;
  char *gpc_index_opt;
  char *l2_index_opt;

  unsigned mode;
  unsigned policy;
  unsigned page_size;  // bytes
  unsigned page_shift;
  unsigned long long map_seed;
  unsigned long long phys_mem_size;  // bytes of data frames
  unsigned pa_namespace_bit;         // tags translated PAs (see design)

  unsigned l1_entries, l1_assoc, l1_latency, l1_ports;
  unsigned l1_mshr_entries, l1_mshr_merge;
  unsigned sms_per_tpc;              // SMs sharing one L1 TLB array
  std::vector<unsigned> gpc_tpcs;    // TPCs of each GPC, in SM order
  unsigned gpc_entries, gpc_assoc, gpc_latency, gpc_ports;  // 0 = no level
  unsigned gpc_mshr_entries, gpc_mshr_merge, gpc_sub_entries, gpc_index;
  unsigned l2_entries, l2_assoc, l2_latency, l2_ports;
  unsigned l2_far_latency;  // added for SMs on the L2's side B (-gpgpu_l2_far_sms)
  unsigned l2_mshr_entries, l2_mshr_merge, l2_queue_entries;
  unsigned l2_sub_entries, l2_index, l2_slices, l2_victim_entries;
  bool walk_fill_range;  // a walk installs every mapped page of its range
  unsigned num_walkers, walk_queue_entries;
  unsigned pwc_entries, pwc_assoc, pwc_latency, pwc_ports;
  unsigned pte_inject_per_cluster;  // PTE reads a cluster injects per cycle
  unsigned translated_scan;         // ready-queue entries examined per cycle
  // VA at which the GIDS backend's modeled HBM region is mapped when its
  // native children are routed through the SMs (GIDS_NATIVE_CHILD_PATH)
  unsigned long long gids_va_base;
  bool flush_at_kernel_launch;
  bool self_test;                   // run self_test() at construction
  unsigned long long progress_interval;  // print progress every N cycles

  // page-table format and the walk geometry derived from it
  unsigned pt_format;
  unsigned walk_steps;                        // memory levels per full walk
  unsigned step_low_bit[MAX_WALK_STEPS];      // lowest VA bit indexed
  unsigned step_index_bits[MAX_WALK_STEPS];   // index width at this step
  unsigned step_entry_bytes[MAX_WALK_STEPS];  // entry size at this step
  void derive_walk_geometry();
  // Per-step statistics print max(walk_steps, 4) values so that the default
  // format keeps its original output.
  unsigned print_steps() const { return walk_steps > 4 ? walk_steps : 4; }
  // Sector reads of a walk's leaf step. With -vm_walk_fill_range the walk
  // reads the leaf entries of its whole shared-TLB sub-entry range (NVIDIA
  // formats, 16 sub-entries: 16 x 8 B = 128 B for 64 KiB pages, 16 x 16 B =
  // 256 B at PD0 for 2 MiB pages).
  unsigned leaf_block_bytes() const {
    return l2_sub_entries * step_entry_bytes[walk_steps - 1];
  }
  unsigned leaf_reads() const {
    if (!walk_fill_range || l2_sub_entries < 2) return 1;
    const unsigned sectors = leaf_block_bytes() / PTE_READ_BYTES;
    return sectors ? sectors : 1;
  }
  bool gpc_enabled() const { return gpc_entries != 0; }
  // true when any option of hw_profile.md differs from the paper defaults
  bool hw_features() const;
};

// Counter definitions are documented in docs/address_translation/design.md
// ("Statistics").  A "request" is one coalesced memory access (one mem_fetch)
// that needs a translation.
struct stats {
  stats() { reset(); }
  void reset();

  // functional mapping
  unsigned long long pages_touched, eager_ranges, eager_bytes;
  unsigned long long map_collisions, pt_tables_touched;

  // LDST / L1 TLB (summed over SMs)
  unsigned long long l1_lookups;  // every probe, including rejected retries
  unsigned long long l1_access;   // accepted requests (hit + miss + merge)
  unsigned long long l1_hit, l1_miss_new, l1_miss_merge;
  unsigned long long l1_fail_port, l1_fail_mshr_entry, l1_fail_mshr_merge;
  unsigned long long l1_fail_l2_backpressure;
  unsigned long long l1_fill, l1_fill_waiters, l1_mshr_max;
  unsigned long long ideal_translations;
  unsigned long long translated_inject_l1, translated_inject_icnt;
  unsigned long long translated_bank_conflicts, translated_icnt_full;
  unsigned long long translated_wait_cycles;  // ready, not yet injected
  unsigned long long ldst_tlb_stall_cycles;   // LDST blocked by translation

  // per-request translation latency (accept -> translated PA ready)
  unsigned long long xlat_count, xlat_cycles, xlat_max;
  unsigned long long xlat_hist[32];
  // L1-miss translation latency (miss accepted -> L1 fill)
  unsigned long long l1_miss_count, l1_miss_cycles, l1_miss_max;

  // L2 TLB / GMMU
  unsigned long long l2_lookups, l2_access, l2_hit, l2_miss_new, l2_miss_merge;
  unsigned long long l2_mshr_entry_full_stall, l2_mshr_merge_full_stall;
  unsigned long long l2_walk_queue_full_stall;  // head blocked, cycles
  unsigned long long l2_queue_max, l2_queue_integral;
  unsigned long long l2_mshr_max, l2_mshr_integral;
  unsigned long long backpressure_cycles;

  // page walks
  unsigned long long walks_enqueued, walks_started, walks_completed;
  unsigned long long walk_queue_max, walk_queue_integral;
  unsigned long long active_walker_max, active_walker_integral;
  unsigned long long walk_queue_cycles, walk_queue_cycles_max;
  unsigned long long walk_service_cycles, walk_service_cycles_max;
  unsigned long long walk_pwc_cycles, walk_mem_cycles;
  unsigned long long walk_hist[32];  // queue + service latency
  unsigned long long pwc_lookup, pwc_hit, pwc_miss, pwc_port_wait_cycles;
  unsigned long long pwc_hit_step[MAX_WALK_STEPS];
  unsigned long long pwc_fill;
  unsigned long long pte_reads_issued, pte_reads_returned, pte_bytes;
  unsigned long long pte_reads_by_step[MAX_WALK_STEPS];
  unsigned long long pte_l2_hit, pte_l2_miss;
  unsigned long long pte_inject_wait_cycles;  // queued, cluster port busy
  unsigned long long pte_mem_cycles, pte_mem_max;
  unsigned long long walk_mem_reads_hist[MAX_WALK_STEPS + 1];

  // flushes
  unsigned long long flushes, flushed_entries;

  // GIDS native children routed through the SMs (GIDS_NATIVE_CHILD_PATH):
  // translations accepted by the L1 TLBs and where they were re-injected
  unsigned long long gids_xlat, gids_inject_l1, gids_inject_icnt;

  // range fills (-vm_walk_fill_range): translations installed in the shared
  // and GPC TLBs besides the page that was asked for, and the leaf sector
  // reads beyond one per walk step that fetched them
  unsigned long long walk_range_fill, gpc_range_fill, pte_range_reads;

  // GPC TLB level (-vm_gpc_tlb_entries > 0), summed over GPCs
  unsigned long long gpc_lookups, gpc_access, gpc_hit, gpc_miss_new;
  unsigned long long gpc_miss_merge, gpc_fill, gpc_fill_waiters;
  unsigned long long gpc_mshr_entry_full_stall, gpc_mshr_merge_full_stall;
  unsigned long long gpc_l2_backpressure_stall;
  unsigned long long gpc_mshr_max, gpc_mshr_integral;
  unsigned long long gpc_queue_max, gpc_queue_integral;
  unsigned long long gpc_miss_count, gpc_miss_cycles, gpc_miss_max;
};

// Optional organisation of a tlb_array beyond sets and ways (hw_profile.md).
// Keys are virtual page numbers when sub_entries > 1, the index is XOR or
// slices > 1; page_shift rebuilds the virtual address for those functions.
struct tlb_geometry {
  unsigned sub_entries = 1;     // translations per entry (power of 2, <= 16)
  unsigned index = TLB_INDEX_MODULO;
  unsigned slices = 1;          // 1 or 2; slice = XOR of VA[46:25]
  unsigned victim_entries = 0;  // per slice; holds evictions of one set
  unsigned page_shift = 0;
};

// Set-associative LRU translation array (TLB or page-walk cache).  assoc == 0
// or assoc >= entries means fully associative.  With the default geometry the
// set index is the key modulo the number of sets. Access order breaks ties
// within a cycle; probe() never changes replacement order.
class tlb_array {
 public:
  struct counters {
    unsigned long long entry_alloc;    // entries (re)allocated on a fill
    unsigned long long sub_fill;       // fills that joined an existing entry
    unsigned long long sector_miss;    // tag present, sub-entry not valid
    unsigned long long victim_hit;     // lookups served by a victim buffer
    unsigned long long victim_insert;  // evicted entries kept in a buffer
    unsigned long long victim_flush;   // buffers emptied for another set
  };
  tlb_array() : m_sets(0), m_ways(0), m_sub_shift(0) {}
  void init(unsigned entries, unsigned assoc,
            const tlb_geometry &geom = tlb_geometry());
  bool lookup(new_addr_type key, new_addr_type *value, unsigned long long now);
  bool probe(new_addr_type key, new_addr_type *value = nullptr) const;
  void fill(new_addr_type key, new_addr_type value, unsigned long long now);
  unsigned invalidate_all();
  unsigned valid_entries() const;       // entries in sets and victim buffers
  unsigned valid_translations() const;  // valid sub-entries
  unsigned capacity() const { return m_sets * m_ways; }
  unsigned sets_per_slice() const { return m_sets / m_geom.slices; }
  // Placement of a key: slice and set inside the slice (self-test, probes).
  unsigned slice_of(new_addr_type key) const;
  unsigned set_in_slice(new_addr_type key) const;
  const counters &ctr() const { return m_ctr; }

 private:
  struct entry {
    bool valid = false;
    new_addr_type key = 0;  // tag: the key without its sub-entry bits
    unsigned long long lru = 0;
    uint32_t sub_valid = 0;
    new_addr_type value[MAX_TLB_SUB_ENTRIES] = {};
  };
  struct victim_buffer {
    std::vector<entry> entries;
    int set = -1;  // set whose evictions the buffer holds, -1 when empty
  };
  new_addr_type tag_of(new_addr_type key) const { return key >> m_sub_shift; }
  unsigned sub_of(new_addr_type key) const {
    return static_cast<unsigned>(key & (m_geom.sub_entries - 1));
  }
  unsigned slice_of_tag(new_addr_type tag) const;
  unsigned set_of(new_addr_type tag) const;  // global set index
  entry *find_in_set(unsigned set, new_addr_type tag);
  void place(unsigned set, const entry &e, unsigned long long now);
  unsigned m_sets, m_ways, m_sub_shift;
  tlb_geometry m_geom;
  std::vector<entry> m_entries;
  std::vector<victim_buffer> m_victims;  // one per slice when enabled
  counters m_ctr = {};
  unsigned long long m_recency = 0;  // orders accesses even within one cycle
};

// Keyed bijection on [0, n) (4-round Feistel network with cycle walking).
class permutation {
 public:
  permutation() : m_n(0), m_half(0), m_mask(0) {}
  void init(unsigned long long n, unsigned long long seed);
  unsigned long long forward(unsigned long long x) const;
  unsigned long long inverse(unsigned long long x) const;

 private:
  unsigned long long round_once(unsigned long long x) const;
  unsigned long long unround_once(unsigned long long x) const;
  unsigned long long m_n;
  unsigned m_half;
  unsigned long long m_mask;
  unsigned long long m_keys[4];
};

// Functional page table.  Physical placement of both data frames and radix
// tables is a pure, seeded function of the virtual address, so every
// configuration (baseline, schemes, ideal) sees the same mapping regardless
// of the order in which pages are first touched.
class page_table {
 public:
  page_table(const config &cfg, stats *st);

  // Translate a virtual page number (memoized; first use counts as touched).
  new_addr_type pfn(new_addr_type vpn);
  // Reverse lookup restricted to pages that are mapped (allocated by a
  // cudaMalloc-style call or already touched).
  bool frame_owner(new_addr_type pfn, new_addr_type *vpn) const;
  bool is_mapped(new_addr_type vpn) const;
  // Record an allocation (eager mapping of [va, va + bytes)).
  void map_range(new_addr_type va, unsigned long long bytes);
  // Map [va, va + bytes) onto the raw physical range [pa, pa + bytes)
  // instead of placed frames: the GIDS backend's modeled HBM regions (cache
  // slots, metadata, SQ/CQ), which the modeled SSD addresses physically, so a
  // translated access must land on the same address. va and pa must be
  // congruent modulo the page size. The range counts as mapped. Raw physical
  // ranges cannot alias, and an already translated VA cannot be retargeted.
  void map_identity(new_addr_type va, new_addr_type pa,
                    unsigned long long bytes);
  bool in_identity(new_addr_type va) const;

  new_addr_type make_pa(new_addr_type pfn, new_addr_type va) const;
  new_addr_type translate(new_addr_type va) {
    return make_pa(pfn(va >> m_cfg.page_shift), va);
  }
  bool is_translated_pa(new_addr_type addr) const {
    return (addr >> m_cfg.pa_namespace_bit) & 1ULL;
  }
  bool is_page_table_pa(new_addr_type addr) const;

  // Physical address of the entry read at walk step s (0 = root) for vpn.
  new_addr_type pte_addr(new_addr_type vpn, unsigned step);
  // Page-walk-cache key of the (non-leaf) entry read at step s.
  new_addr_type pwc_key(new_addr_type vpn, unsigned step) const;

 private:
  void check_vpn(new_addr_type vpn) const;
  new_addr_type compute_pfn(new_addr_type vpn) const;
  struct identity_region {
    new_addr_type vpn, end_vpn, frame;  // frame of vpn (untagged)
  };
  const identity_region *identity_of(new_addr_type vpn) const;
  std::vector<identity_region> m_identity;
  const config &m_cfg;
  stats *m_stats;
  std::unordered_map<new_addr_type, new_addr_type> m_page_map;   // vpn->pfn
  std::unordered_map<new_addr_type, new_addr_type> m_frame_owner; // pfn->vpn
  std::map<new_addr_type, new_addr_type> m_ranges;  // allocated [start,end)
  std::unordered_map<new_addr_type, bool> m_tables_touched;
  new_addr_type m_total_chunks;
  new_addr_type m_total_frames;
  new_addr_type m_base_frame;  // frame of GLOBAL_HEAP_START
  permutation m_chunk_perm;
  permutation m_frame_perm;
  new_addr_type m_pt_base;  // physical base of the page-table region
};

class gmmu;

// Per-SM L1 TLB with its translation MSHR and the queue of translated
// requests that the LDST unit re-injects into the L1D / interconnect path.
class l1_tlb {
 public:
  enum result {
    ACCEPT_HIT = 0,
    ACCEPT_MISS,       // new MSHR entry, request sent to the L2 TLB
    ACCEPT_MERGE,      // merged into an existing MSHR entry
    STALL_PORT,        // lookup ports exhausted this cycle
    STALL_MSHR_ENTRY,  // no free MSHR entry
    STALL_MSHR_MERGE,  // entry for this page has no merge slot left
    STALL_L2           // shared L2 TLB not accepting new misses
  };
  struct ready_entry {
    unsigned long long ready;
    mem_fetch *mf;
  };

  // tlb is the L1 TLB array; the SMs of a TPC share one (-vm_sms_per_tpc).
  l1_tlb(unsigned sid, const config &cfg, gmmu *owner, stats *st,
         tlb_array *tlb);
  void new_cycle() { m_ports_used = 0; }
  bool port_available() const { return m_ports_used < m_cfg.l1_ports; }
  // Looks up the translation for mf (mf already carries its VA key).
  result access(mem_fetch *mf, unsigned long long now);
  // Called by the GMMU when the translation for vpn is available.
  void fill(new_addr_type vpn, new_addr_type pfn, unsigned long long now);

  std::deque<ready_entry> &ready_queue() { return m_ready; }
  bool busy() const { return !m_mshr.empty() || !m_ready.empty(); }
  size_t mshr_entries() const { return m_mshr.size(); }
  size_t mshr_waiters() const;
  unsigned sid() const { return m_sid; }

 private:
  struct mshr_entry {
    std::vector<mem_fetch *> waiters;
    unsigned long long alloc_cycle = 0;
  };
  void make_ready(mem_fetch *mf, new_addr_type pfn, unsigned long long now);
  unsigned m_sid;
  const config &m_cfg;
  gmmu *m_gmmu;
  stats *m_stats;
  tlb_array *m_tlb;
  std::unordered_map<new_addr_type, mshr_entry> m_mshr;
  std::deque<ready_entry> m_ready;
  unsigned m_ports_used;
};

// Shared L2 TLB, L2 translation MSHR and hardware page-walk subsystem, plus
// the optional per-GPC TLB level between the L1 TLBs and the shared TLB.
class gmmu {
 public:
  struct pte_pending {
    unsigned long long ready;
    mem_fetch *mf;
  };

  gmmu(const config &cfg, const memory_config *mem_cfg, gpgpu_context *ctx,
       const std::vector<unsigned> &sm_tpc, unsigned n_clusters);
  ~gmmu();

  // ---- functional ----
  page_table &pt() { return m_pt; }
  new_addr_type functional_pa(new_addr_type va) { return m_pt.translate(va); }
  // GIDS_NATIVE_CHILD_PATH=sm_tlb|sm_ldst: the GIDS backend's modeled HBM
  // region [pa_base, pa_end) (cache slots, metadata, SQ/CQ) is mapped at
  // -vm_gids_va_base as an identity region, so a child the backend makes on
  // behalf of a warp is translated like the warp's own accesses and still
  // lands on the physical address the modeled SSD uses.
  void map_gids_region(new_addr_type pa_base, new_addr_type pa_end);
  // GIDS_REGION_PLACEMENT=heap: the region is device memory the backend
  // allocated from the heap ([va_base, va_end)); it is mapped like a
  // cudaMalloc range and its children carry their own VAs.
  void adopt_gids_heap_region(new_addr_type va_base, new_addr_type va_end);
  bool gids_region_mapped() const { return m_gids_region_bytes != 0; }
  new_addr_type gids_va(new_addr_type pa) const;
  void notify_malloc(new_addr_type va, unsigned long long bytes);

  // ---- L1 side ----
  l1_tlb *l1(unsigned sid) { return m_l1[sid]; }
  bool accepting_l1_miss() const;
  void l1_miss(unsigned sid, new_addr_type vpn, unsigned long long now);

  // ---- topology (hw_profile.md) ----
  unsigned num_gpcs() const { return static_cast<unsigned>(m_gpcs.size()); }
  unsigned gpc_of(unsigned sid) const { return m_sm_gpc[sid]; }

  // ---- clocking (core clock) ----
  void cycle(unsigned long long now);

  // ---- PTE memory interface ----
  // PTE reads leave through the interconnect port of the cluster that owns
  // the SM whose miss started the walk.
  std::deque<pte_pending> &pte_out(unsigned cluster) {
    return m_pte_out[cluster];
  }
  void pte_reply(mem_fetch *mf, unsigned long long now);

  // ---- kernel boundaries / drain ----
  void flush_all(unsigned long long now);
  bool busy() const;
  // Monotonic count of completed translation events (L1 fills, finished
  // walks, returned PTE reads, re-injected requests); used by the deadlock
  // detector as evidence of forward progress.
  unsigned long long progress() const {
    return m_stats.l1_fill + m_stats.walks_completed +
           m_stats.pte_reads_returned + m_stats.translated_inject_l1 +
           m_stats.translated_inject_icnt + m_stats.l2_hit;
  }
  bool report_leftovers(FILE *fp) const;  // true if anything is in flight
  // -gpgpu_uarch_trace: where the pending translation of SM sid's request mf
  // is (a uarch_trace::stage_code, ST_XLAT_*). Reads state only.
  unsigned sample_phase(unsigned sid, const mem_fetch *mf) const;
  void print_stats(FILE *fp) const;
  stats &get_stats() { return m_stats; }
  const config &cfg() const { return m_cfg; }
  void sample_translated_wait(unsigned long long n) {
    m_stats.translated_wait_cycles += n;
  }
  void count_ldst_tlb_stall() { ++m_stats.ldst_tlb_stall_cycles; }

 private:
  struct l2_request {
    unsigned long long arrive;
    unsigned sid;        // SM whose miss started the request (PTE routing)
    unsigned requester;  // SM id, or GPC id when the GPC level is enabled
    new_addr_type vpn;
  };
  struct l2_mshr_entry {
    std::vector<unsigned> waiters;  // requesters, one per request
    unsigned long long alloc_cycle = 0;
  };
  struct gpc_request {
    unsigned long long arrive;
    unsigned sid;
    new_addr_type vpn;
  };
  struct gpc_mshr_entry {
    std::vector<unsigned> waiters;  // requesting SM ids, one per L1 miss
    unsigned long long alloc_cycle = 0;
  };
  struct gpc_unit {
    tlb_array tlb;
    std::deque<gpc_request> queue;
    std::unordered_map<new_addr_type, gpc_mshr_entry> mshr;
    unsigned sms = 0;
    unsigned merge_limit = 0;
  };
  enum walker_state {
    W_IDLE = 0,
    W_PWC_WAIT,    // waiting for a page-walk-cache port
    W_PWC_LOOKUP,  // lookup in flight until wake
    W_ISSUE,       // PTE read for `step` to be issued
    W_MEM,         // PTE read in the memory hierarchy
    W_RETURN,      // PTE data consumed at wake
  };
  struct walker {
    walker_state state = W_IDLE;
    new_addr_type vpn = 0;
    unsigned sid = 0;  // SM whose miss started the walk (PTE read source)
    unsigned step = 0;
    unsigned mem_reads = 0;
    unsigned long long enqueue_cycle = 0, start_cycle = 0, wake = 0;
    unsigned long long pwc_cycles = 0, mem_cycles = 0, mem_issue = 0;
    unsigned pending = 0;  // PTE reads of the current step still in flight
  };
  struct walk_request {
    new_addr_type vpn;
    unsigned sid;
    unsigned long long enqueue_cycle;
  };

  bool process_l2_request(const l2_request &req, unsigned long long now);
  unsigned l2_latency(unsigned sid) const;
  bool process_gpc_request(unsigned gpc, const gpc_request &req,
                           unsigned long long now);
  bool l2_accepting() const;
  // Hands a shared-TLB answer to its requester (a GPC TLB or an L1 TLB).
  void deliver(unsigned requester, new_addr_type vpn, new_addr_type pfn,
               unsigned long long now);
  void gpc_fill(unsigned gpc, new_addr_type vpn, new_addr_type pfn,
                unsigned long long now);
  void respond(new_addr_type vpn, new_addr_type pfn, unsigned long long now);
  void advance_walker(unsigned idx, unsigned long long now);
  void complete_walk(unsigned idx, unsigned long long now);
  bool walk_can_accept() const;
  unsigned idle_walkers() const;
  mem_fetch *make_pte_read(unsigned walker_idx, new_addr_type pte_pa,
                           unsigned long long now);
  // -vm_walk_fill_range: install the other pages of vpn's sub-entry range,
  // from the page table after a walk, or copied from the shared TLB into a
  // GPC TLB. Returns the translations installed.
  unsigned fill_range_from_walk(new_addr_type vpn, unsigned long long now);
  unsigned fill_range_from_shared(tlb_array &tlb, unsigned sub_entries,
                                  new_addr_type vpn, unsigned long long now);

  const config &m_cfg;
  const memory_config *m_mem_cfg;
  gpgpu_context *m_ctx;
  stats m_stats;
  page_table m_pt;
  new_addr_type m_gids_pa_base = 0;
  unsigned long long m_gids_region_bytes = 0;
  new_addr_type m_gids_heap_va = 0;  // adopt_gids_heap_region
  std::vector<l1_tlb *> m_l1;
  std::vector<tlb_array> m_l1_arrays;  // one per TPC (-vm_sms_per_tpc)
  std::vector<unsigned> m_sm_tpc;      // SM -> interconnect cluster
  std::vector<unsigned> m_sm_gpc;      // SM -> GPC (GPC level only)
  std::vector<gpc_unit> m_gpcs;
  unsigned m_l2_merge_limit;
  tlb_array m_l2;
  tlb_array m_pwc;
  std::deque<l2_request> m_l2_queue;
  std::unordered_map<new_addr_type, l2_mshr_entry> m_l2_mshr;
  std::deque<walk_request> m_walk_queue;
  std::vector<walker> m_walkers;
  std::vector<std::deque<pte_pending>> m_pte_out;  // per cluster
  bool m_backpressure;
  unsigned m_pwc_ports_used;
};

// Unit checks of the functional parts (keyed permutation, placement and its
// inverse, radix-table layout, LRU array).  Returns the number of failed
// checks and prints one line per check group.  Enabled by -vm_selftest 1.
unsigned self_test(const config &cfg, FILE *fp);

// Log2 bucket used by every latency histogram in this model.
inline unsigned hist_bin(unsigned long long v) {
  unsigned b = 0;
  while (v > 1 && b < 31) {
    v >>= 1;
    ++b;
  }
  return b;
}

}  // namespace gpu_vm

#endif  // GPU_VM_H
