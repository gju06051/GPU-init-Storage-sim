#ifndef GIDS_BACKEND_H
#define GIDS_BACKEND_H

// Historical abstract software-cache/queue backend. New performance studies
// run BaM device code with gids_nvme_device; this class requires explicit
// GIDS_ALLOW_LEGACY_BACKEND=1. Shared transport reservations live in
// gids_io_calendar.h; SSD service models remain independently reusable.

#include <assert.h>
#include <cstdint>
#include <deque>
#include <list>
#include <map>
#include <set>
#include <stdio.h>
#include <string>
#include <utility>
#include <unordered_map>
#include <vector>
#include <zlib.h>

#include "delayqueue.h"
#include "gids_cycle_queue.h"
#include "gids_v2_model.h"
#include "gids_control_layout_geometry.h"
#include "gids_storage_service.h"

namespace gids {
struct ssd_device_config;  // gids_ssd_model.h (per-device overrides)
}

class gpgpu_sim;
class mem_fetch;
class memory_config;
class memory_partition_unit;
class memory_stats_t;

class gids_backend_t {
 public:
  void account_async_dma(unsigned bytes, bool write, bool completed);
  bool async_raw_supported(unsigned qp, unsigned depth, unsigned bytes) const {
    return native_replay_config_validated() && m_gids_direct_io_mode && m_gids_direct_io_producer_commands <= 1 &&
           m_gids_direct_io_producer_residency == 1 && !m_gids_direct_io_early_shader_release &&
           qp < m_gids_num_queues && depth <= m_gids_cid_count &&
           bytes == m_gids_direct_io_request_bytes;
  }
  static gids_backend_t *create_if_enabled(unsigned partition_id,
                                            const memory_config *config,
                                            memory_stats_t *stats,
                                            memory_partition_unit *mp,
                                            gpgpu_sim *gpu);

  gids_backend_t(unsigned partition_id, const memory_config *config,
                  memory_stats_t *stats, memory_partition_unit *mp,
                  gpgpu_sim *gpu);
  ~gids_backend_t();

  bool full(bool is_write) const;
  bool full(const mem_fetch *data) const;
  void push(mem_fetch *data);
  void cycle();
  bool native_sidecar() const;
  bool native_replay_config_validated() const {
    return m_gids_native_replay_config_validated;
  }
  // GIDS_NATIVE_STARVATION_CYCLES (u64, default 4096, 0 = off): a native
  // control or replay child that a partition's native table has refused for
  // this many core cycles gets the next free entry before younger children
  // (memory_partition_unit::gids_native_table_refuses).
  static unsigned long long native_starvation_cycles();
  bool handles_request(const mem_fetch *data) const;
  bool handles_addr(unsigned long long addr) const;
  bool handles_access(unsigned long long addr,
                      unsigned long long bytes) const;
  bool storage_page_for_access(unsigned long long addr,
                               unsigned long long bytes,
                               unsigned long long *storage_page) const;
  bool storage_mapping_for_access(unsigned long long addr,
                                  unsigned long long bytes,
                                  unsigned long long *storage_page,
                                  unsigned long long *page_offset) const;
  bool pre_l2_intercept_enabled() const;
  // GIDS_SM_MAX_OUTSTANDING (u32, default 0 = unbounded): the per-SM pre-L2
  // storage request table depth enforced by ldst_unit::memory_cycle.  Parsed
  // once per process by the strict helper (a non-integer aborts) and shared
  // by every shader core and every partition's evidence line, so the value
  // the cores enforce is the value the print echoes.  Applies to the pre-L2
  // intercept path only (GIDS_INTERCEPT_PATH=pre_l2_pseudo_op under the
  // native sidecar); the legacy L2-miss path has no per-SM table.
  static unsigned sm_max_outstanding();
  // GIDS_STORAGE_CALL_MODEL=future|blocking (default future = the historical
  // behaviour): whether a warp whose storage access was dispatched pre-L2
  // stays eligible (future: only the scoreboard holds the consumer, the
  // typed-API load) or is held ineligible until its outstanding pre-L2
  // storage accesses return to zero (blocking: BaM seq_read, one page
  // acquisition per warp; shd_warp_t::waiting()).  Parsed once per process by
  // the strict rule (any other value aborts) and shared by every shader core
  // and every partition's evidence line.  Applies to the pre-L2 intercept
  // path only; GIDS_SM_MAX_OUTSTANDING still applies under blocking.
  static bool storage_call_blocking();
  static const char *storage_call_model_name();
  // GIDS_NATIVE_CHILD_PATH=cluster_icnt|sm_tlb|sm_ldst (default cluster_icnt,
  // the historical behaviour): where a native_l2_icnt replay or control
  // child -- an access BaM's device code makes for a warp -- enters the GPU.
  //   cluster_icnt  the owning partition injects it at the requesting
  //                 warp's cluster ICNT port;
  //   sm_tlb        it enters the requesting SM, is translated by that SM's
  //                 TLB hierarchy (timed -vm_mode; the modeled HBM region is
  //                 mapped at -vm_gids_va_base) and leaves through the SM's
  //                 ICNT port;
  //   sm_ldst       as sm_tlb, and it goes through the SM's L1D (cache-slot
  //                 replays) or L1-bypass path (control words) with the L1D
  //                 MSHR, like a global access; its reply returns through
  //                 the LDST unit.
  // Parsed once per process (strict). The SM paths need both
  // GIDS_CACHE_REPLAY_HIERARCHY and GIDS_CONTROL_HIERARCHY = native_l2_icnt.
  enum native_child_path_t {
    NATIVE_CHILD_CLUSTER_ICNT = 0,
    NATIVE_CHILD_SM_TLB,
    NATIVE_CHILD_SM_LDST
  };
  static native_child_path_t native_child_path();
  static const char *native_child_path_name();
  // [base, end) of the modeled HBM region: cache slots and control words.
  void gids_modeled_hbm_region(unsigned long long *base,
                               unsigned long long *end) const;
  // GIDS_REGION_PLACEMENT (strict, parsed once per process): `fixed`
  // (default) puts the region at GIDS_DRAM_CACHE_BASE / GIDS_CONTROL_BASE
  // (0 and just past the cache).  Those addresses are not allocated, so a
  // storage window or other device buffer can cover them.  `heap` allocates
  // the region from the device heap before the program's first cudaMalloc,
  // as BaM allocates its page cache, queues and metadata with cudaMalloc.
  static bool region_placement_heap();
  // The address the memory system sees for backend address addr: under heap
  // placement a region address is device virtual memory and, with address
  // translation on, maps to the frame the page table gives it (the
  // functional translation a DMA engine uses); otherwise addr itself.
  unsigned long long gids_region_pa(unsigned long long addr) const;
  // GIDS_BAM_EXTRA_REGS_PER_THREAD (u32, default 0) and
  // GIDS_BAM_EXTRA_SHMEM_PER_CTA (u32 bytes, default 0): the register and
  // shared-memory footprint of BaM's device software (page_cache_d_t /
  // array_d_t / queue code inlined into every kernel) that the shim-built
  // proxy kernels do not carry.  Process-wide: shader_core_config::
  // gids_cta_resource_limits sizes every kernel launched in the process as
  // regs + extra per thread (rounded up to a multiple of 4 like ptxas) and
  // smem + extra bytes per CTA, so max_cta() -- the co-resident CTA limit
  // of the non-concurrent launch path -- and the concurrent-kernel occupancy
  // accounting (occupy/release_shader_resource_1block) shrink accordingly;
  // 0 / 0 is the historical behaviour (the ptxas counts alone).  Parsed once
  // per process by the strict env_u32 helper (trailing text aborts) and
  // shared by the shader config, gpgpu_sim's per-kernel record and every
  // partition's evidence line.  The measurement recipe (real BaM binary vs
  // shim binary under cuobjdump) is scripts/bam_kernel_resources.py.
  static unsigned bam_extra_regs_per_thread();
  static unsigned bam_extra_shmem_per_cta();
  // GIDS_CONTROL_ISSUE_ACCOUNTING=none|steal_slots (default none = the
  // historical behaviour): whether the control micro-ops the backend issues
  // on its analytical per-SM / per-warp calendars (issue_gids_micro_op: the
  // cache probe, refcount atomics, NVMe command build, SQ/CQ ticket and
  // consume steps, polls, doorbells, cache-slot replay) consume real
  // scheduler issue slots on the shader core they belong to.  none: the
  // calendars are backend bookkeeping only, co-resident warps see no
  // interference (the core still counts the slots that would have been
  // booked, control_issue_debt_added).  steal_slots: every micro-op issued
  // for SM s at calendar cycle c is booked as one issue slot of debt on
  // core s at cycle c (count micro-ops spread over ceil(count/schedulers)
  // consecutive cycles, schedulers per cycle, exactly the calendar's
  // occupancy) through gpgpu_sim::gids_add_control_issue_debt, and
  // scheduler_unit::cycle consumes one due slot per scheduler per cycle
  // instead of issuing a warp instruction.  Debt booked for a cycle already
  // past (the analytical calendar can place a step before the backend's
  // current cycle) is consumed at the earliest opportunity and counted
  // (control_issue_debt_late); debt a core cannot lose to any warp (booked
  // while it has no active warp, or still owed when its last warp exits --
  // BaM's exit-time release_page under GIDS_BAM_PAGE_PIN) expires and is
  // counted (control_issue_debt_expired) instead of charging the next
  // kernel on that SM; micro-ops with no SM attribution (the
  // partition-side fallback, no requesting mem_fetch and no virtual-warp
  // key) are excluded and counted (control_issue_debt_unattributed).
  // Parsed once per process by the strict rule (any other value aborts)
  // and shared by every shader core and every partition's evidence line.
  static bool control_issue_steal_slots();
  static const char *control_issue_accounting_name();
  // GIDS_STORAGE_SERVICE=legacy|envelope|trace|hybrid (default legacy = the
  // historical inline per-device path, untouched): which implementation of
  // the gids::gids_storage_service_t interface (gids_storage_service.h,
  // docs/bam_compat_plan.md M4-1) answers the per-device SSD path's NVMe
  // commands.  legacy: try_schedule_gids_per_device_ssd calls
  // ssd_array_model::schedule inline and creates the fill / write event at
  // dispatch with the analytical ready cycle.  envelope: the same
  // ssd_array_model behind the interface -- submit at dispatch, advance_to
  // once per backend cycle, completions pulled by time (done_ps <= now) and
  // the fill / write event created when the completion pops; the host-side
  // placement (PCIe read DMA, CQ poll target, statistics) consumes the
  // service's completion prediction so modeled timing is bit-identical to
  // legacy.  trace: completion latencies replayed from GIDS_STORAGE_TRACE_FILE
  // (`lba n_blocks latency_ns` per line, matched by key in file order).
  // hybrid: the envelope answers every request and every
  // GIDS_STORAGE_HYBRID_SAMPLE_EVERY-th distinct warp instruction's requests
  // are also submitted to the trace as a reference to measure drift (the
  // reference never changes timing).  GIDS_STORAGE_TRACE_RECORD=<path>
  // writes the trace the run produced (one line per accepted request, in
  // submission order) for a later replay.  Parsed once per process by the
  // strict rule (any other spelling aborts); requires
  // GIDS_STORAGE_BACKEND_MODEL=target_ssd_envelope with
  // GIDS_STORAGE_DEVICE_MODEL=per_device when not legacy.
  enum gids_storage_service_kind_t {
    GIDS_STORAGE_SERVICE_LEGACY = 0,
    GIDS_STORAGE_SERVICE_ENVELOPE = 1,
    GIDS_STORAGE_SERVICE_TRACE = 2,
    GIDS_STORAGE_SERVICE_HYBRID = 3,
  };
  static gids_storage_service_kind_t storage_service_kind();
  static const char *storage_service_name();
  static const char *storage_service_kind_name(
      gids_storage_service_kind_t kind);
  // Called by the pre-L2 intercept for every atomic access it is about to
  // divert into storage.  Storage atomics are not modeled
  // (docs/bam_compat_plan.md): GIDS_STORAGE_ATOMIC_POLICY=abort prints one
  // line and aborts, count_only increments gids_storage_atomic_diverts and
  // lets the access proceed unchanged (under native_l2_icnt replay its RMW
  // result is dropped).  The default depends on GIDS_STORAGE_API_MODE:
  // explicit (typed API; no evidence depends on storage atomics) defaults to
  // abort, legacy defaults to count_only because legacy range_all diverted
  // every global atomic before the guard existed and that behaviour must stay
  // reproducible.  An explicit env value always wins; the resolved default
  // is exported as gids_storage_atomic_policy_source = env|default and a
  // resolved count_only policy prints one process-wide stderr warning at
  // backend construction.
  void storage_atomic_divert(const char *opcode, unsigned long long addr,
                             unsigned sm_id, unsigned warp_id);
  // Called by the shader when a hardware warp slot is reclaimed (every lane
  // exited, no pending register writes).  GIDS_BAM_PAGE_PIN=1 releases the
  // warp's pinned page here (BaM bam_ptr::fini at the end of the kernel
  // body) and GIDS_BAM_PROBE_GROUPING=warp_page closes the warp's probe
  // groups; a no-op under the defaults.
  void notify_warp_exit(unsigned sm_id, unsigned warp_id);
  // GIDS_METADATA_ATOMIC_UNIT_HANDOFF=fifo: timed RMW-gate releases, run by
  // memory_partition_unit::begin_gids_native_dram_cycle before any backend cycle.
  void begin_gids_atomic_unit_cycle();
  void complete_native_dram_event(void *event, bool control_event,
                                  unsigned long long ready_cycle,
                                 unsigned completed_bytes = 0);
  void account_native_l2_writeback(unsigned bytes, bool completed);

  mem_fetch *return_queue_top();
  mem_fetch *return_queue_pop();
  bool returnq_full() const;
  unsigned que_length() const;
  bool has_pending_work() const;
  // gidsSimStorageFlush: schedule a write-back for every dirty cache slot
  // (BaM page_cache_t::flush_cache). Returns the number of slots scheduled;
  // each completes through the ordinary dirty write-back chain and leaves its
  // slot VALID (clean) instead of freeing it for a fill. Idle host call.
  unsigned long long schedule_gids_dirty_flush();

  void print(FILE *fp) const;
  // Append diagnostic JSON fields without advancing queues, reloading windows,
  // clearing counters, or invoking the normal end-of-kernel statistics path.
  void print_progress_fields(FILE *fp, bool detailed = true) const;
  // GIDS_STALL_DUMP_CYCLES: completed and in-flight storage requests.
  void stall_totals(unsigned long long *done, unsigned long long *inflight) const {
    *done += m_gids_storage_read_completions + m_gids_storage_writeback_completions;
    *inflight += m_gids_inflight_storage_total;
  }
  // GIDS_STALL_DUMP_CYCLES: return-queue head and the oldest live control
  // events (read-only).
  void dump_gids_stall(FILE *fp, unsigned long long now, unsigned max_events);
  void print_stat(FILE *fp);
  void print_v2_stat(FILE *fp) const;
  void visualize() const;
  void visualizer_print(gzFile visualizer_file) const;
  void set_dram_power_stats(unsigned &cmd, unsigned &activity, unsigned &nop,
                            unsigned &act, unsigned &pre, unsigned &rd,
                            unsigned &wr, unsigned &wr_WB,
                            unsigned &req) const;

 private:
  struct pending_req_t {
    unsigned long long ready_cycle;
    mem_fetch *req;
  };

  struct completed_req_t {
    unsigned long long ready_cycle;
    mem_fetch *req;
  };

  struct gids_waiter_t {
    gids_waiter_t()
        : arrival_cycle(0),
          visible_cycle(0),
          req(NULL),
          make_dirty(false),
          page_offset(0),
          bytes(0),
          owner(NULL),
          stat_hit(false) {}
    gids_waiter_t(unsigned long long arrival, unsigned long long visible,
                  mem_fetch *request, bool dirty,
                  unsigned long long offset, unsigned long long request_bytes,
                  gids_backend_t *backend)
        : arrival_cycle(arrival),
          visible_cycle(visible),
          req(request),
          make_dirty(dirty),
          page_offset(offset),
          bytes(request_bytes),
          owner(backend),
          stat_hit(false) {}
    unsigned long long arrival_cycle;
    unsigned long long visible_cycle;
    mem_fetch *req;
    bool make_dirty;
    unsigned long long page_offset;
    unsigned long long bytes;
    gids_backend_t *owner;
    // GIDS_BAM_STAT_ATOMICS=1: this BUSY waiter books the `hit_cnt` RMW when
    // it sees VALID (claim_gids_bam_stat_outcome granted it the group's one
    // acquire_page outcome).  False for the requester that missed (its
    // outcome is the fill's miss_cnt) and for a follower of a group another
    // member already booked.
    bool stat_hit;
  };

  enum gids_page_state_t {
    GIDS_PAGE_INVALID,
    GIDS_PAGE_BUSY,
    GIDS_PAGE_VALID,
    GIDS_PAGE_DIRTY,
  };

  enum gids_page_state_flag_t {
    GIDS_PAGE_FLAG_VALID = 1 << 0,
    GIDS_PAGE_FLAG_BUSY = 1 << 1,
    GIDS_PAGE_FLAG_DIRTY = 1 << 2,
  };

  struct gids_bam_busy_poll_event_t;
  struct gids_control_event_t;

  struct gids_cache_entry_t {
    gids_cache_entry_t()
        : state(GIDS_PAGE_INVALID),
          state_flags(0),
          storage_page(0),
          refcount(0),
          page_ticket(0),
          last_touch_cycle(0),
          state_enter_cycle(0),
          referenced(false),
          pending_dirty(false),
          waiters(),
          busy_pollers(),
          pin_refs(0) {}
    gids_page_state_t state;
    unsigned state_flags;
    unsigned long long storage_page;
    unsigned refcount;
    unsigned long long page_ticket;
    unsigned long long last_touch_cycle;
    unsigned long long state_enter_cycle;
    bool referenced;
    bool pending_dirty;
    std::vector<gids_waiter_t> waiters;
    // GIDS_BUSY_POLL_MODEL=repeat waiters on this BUSY page.  finish_gids_fill
    // stamps their visible_cycle instead of replaying them; the owner's poll
    // chain replays each one at its first poll at or after that cycle.
    std::vector<gids_bam_busy_poll_event_t *> busy_pollers;
    // GIDS_BAM_PAGE_PIN=1: how many of `refcount` are held by warp pins
    // (gids_bam_page_pin_t).  The victim scan skips any refcounted slot; this
    // tells it whether a pin was among the holders (BaM: a pinned bam_ptr page
    // keeps its CNT bits and cannot be evicted).
    unsigned pin_refs;
  };

  // GIDS_BAM_PROBE_GROUPING=warp_page: the sectors of one warp instruction
  // that hit the same storage page share one probe sequence, as BaM's
  // coalesce_page (page_cache.h:1332-1367) elects one master per distinct
  // page (`eq_mask = __match_any_sync(mask, gaddr)`) and lets it call
  // acquire_page(count = popc(eq_mask)) once.  The first sector to arrive at
  // the backend is the leader and emits MATCH_PAGE, CACHE_PROBE, the METADATA
  // / TLB / PAGE_STATE / REFCOUNT events and the WARP_GROUP read; later
  // sectors (followers) skip them and wait for the group's probe-ready cycle
  // before their own functional lookup, replay and completion.  eq_mask and
  // the expected sector count come from the instruction's per-lane addresses,
  // so the coalescing statistics are BaM's `count` and the group closes when
  // every expected sector has joined (or at the warp's exit).  The table is
  // device-wide because a 256-byte partition interleave spreads one page over
  // every memory partition and a wide access over more than one.
  struct gids_bam_probe_group_t {
    gids_bam_probe_group_t()
        : sm_id(0),
          warp_id(0),
          inst_uid(0),
          storage_page(0),
          leader_partition(0),
          created_cycle(0),
          lane_mask(0),
          lanes(0),
          expected_sectors(0),
          sectors(0),
          outstanding(0),
          probe_ready(false),
          probe_ready_cycle(0),
          pin_hit(false),
          pin_covered(false),
          pin_release_pending(false),
          pin_generation(0),
          stats_booked(false),
          closed(false) {}
    unsigned sm_id;
    unsigned warp_id;
    unsigned long long inst_uid;
    unsigned long long storage_page;
    unsigned leader_partition;
    unsigned long long created_cycle;
    // BaM eq_mask: the instruction's active lanes whose address falls on
    // this page, and their count (acquire_page's `count`).
    unsigned long long lane_mask;
    unsigned lanes;
    // The members to expect: the distinct L2 units (the L2's sector when it
    // is sectored, its line otherwise -- gids_bam_probe_group_member_bytes)
    // those lanes' elements touch on this page, split at page boundaries the
    // way gids_request_chunks() splits a request.
    unsigned expected_sectors;
    unsigned sectors;
    // Members whose completion has not run yet; the last one emits the
    // group's REF_RELEASE (unless a pin holds the page).
    unsigned outstanding;
    // The leader's probe sequence has completed (sidecar: at creation, with
    // the analytical ready cycle; native: when the leader's control
    // dependencies complete).
    bool probe_ready;
    unsigned long long probe_ready_cycle;
    // GIDS_BAM_PAGE_PIN=1: the leader found the warp's pin on this page, so
    // no probe events were emitted (bam_ptr::operator[] range check only).
    bool pin_hit;
    // GIDS_BAM_PAGE_PIN=1: the leader ran under the warp's pin on this page
    // (it established the pin -- the one REF_ACQUIRE -- or hit it), so the
    // group's REF_RELEASE belongs to the pin (bam_ptr::fini / update_page),
    // never to a member's completion.
    bool pin_covered;
    // The pin moved to another page or the warp exited while this group
    // still had outstanding members: its last member reports to the pending
    // release record of `pin_generation`
    // (gids_global_cache_state_t::pending_pin_releases), and the last such
    // group emits the pin's single REF_RELEASE.
    bool pin_release_pending;
    // The pin instance (gids_bam_page_pin_t::generation) that covered the
    // leader; 0 when none did.
    unsigned long long pin_generation;
    // GIDS_BAM_STAT_ATOMICS=1: a member has claimed the group's one
    // acquire_page outcome (claim_gids_bam_stat_outcome) -- the hit_cnt
    // RMW at its hit or BUSY-wait visibility, or the fill's miss_cnt /
    // read_io_cnt / ctrl_counter.  BaM increments the statistics once per
    // (warp instruction, page) group, so the remaining members book nothing
    // (m_gids_bam_stat_atomic_skipped_follower).
    bool stats_booked;
    // No more members can arrive (every expected sector joined, or the warp
    // exited); the record is erased once `outstanding` drains.
    bool closed;
  };

  // GIDS_BAM_PAGE_PIN=1: BaM's bam_ptr keeps the page its last access hit
  // (`start <= i < end`) and only calls release_page/acquire_page again when
  // the index leaves that page (page_cache.h:437-467).  One record per
  // (SM, hardware warp): a group of that warp on the pinned page skips the
  // TLB / PAGE_STATE / REF_ACQUIRE events; a group on another page first
  // emits the pin's REF_RELEASE, then the new probe sequence.  The pin holds
  // one slot reference (taken at the pinned page's first replay, when the
  // slot is known) so the victim scan cannot evict it; the warp's exit
  // releases it (bam_ptr::fini).  Only requests that carry a warp
  // instruction (gids_bam_request_has_warp) consult or establish a pin: an
  // L2-generated write-back (sid/wid -1, no instruction) has no bam_ptr.
  // Capacity: a pin holds its slot against eviction, so the cache needs at
  // least as many slots as distinct pages the co-resident warps pin at once,
  // or a fill that finds only pinned slots retries until a pinning warp
  // moves or exits (page_pinned_evictions_blocked grows; a one-slot cache
  // with two warps on different pages never drains).
  struct gids_bam_page_pin_t {
    gids_bam_page_pin_t()
        : sm_id(0),
          warp_id(0),
          storage_page(0),
          slot(~0U),
          ref_held(false),
          queue_id(0),
          partition_id(0),
          pinned_cycle(0),
          hits(0),
          generation(0),
          covered_outstanding(0) {}
    unsigned sm_id;
    unsigned warp_id;
    unsigned long long storage_page;
    unsigned slot;
    bool ref_held;
    unsigned queue_id;
    // The partition whose leader established the pin; it emits the release.
    unsigned partition_id;
    unsigned long long pinned_cycle;
    unsigned long long hits;
    // Device-wide sequence number of this pin instance (one per REF_ACQUIRE
    // a pin-establishing leader emitted); the groups it covers record it,
    // and a release deferred past the pin's life is keyed by it.
    unsigned long long generation;
    // GIDS_BAM_PROBE_GROUPING=sector: sector transactions this pin instance
    // covered (established it or hit it; each is its own group of one,
    // gids_transaction_t::pin_coverage) whose completion has not run yet.
    // A switch or exit with a nonzero count defers the pin's REF_RELEASE to
    // the last of them (gids_bam_pending_pin_release_t), exactly as the
    // group count does under warp_page.
    unsigned covered_outstanding;
  };

  // A pin whose REF_RELEASE could not be emitted when it moved or its warp
  // exited because `groups_outstanding` of the probe groups it covered still
  // had members completing (under `sector` grouping: covered sector
  // transactions, each a group of one): BaM's release_page runs once, after
  // every lane has read, so the last completing member of the last such
  // group emits the single REF_RELEASE (the pin's slot reference travels
  // with the record and is freed when that RMW completes).  Keyed by the
  // pin's generation in gids_global_cache_state_t::pending_pin_releases;
  // empty at a clean drain.
  struct gids_bam_pending_pin_release_t {
    gids_bam_pending_pin_release_t()
        : storage_page(0),
          slot(~0U),
          ref_held(false),
          queue_id(0),
          sm_id(0),
          warp_id(0),
          partition_id(0),
          groups_outstanding(0) {}
    unsigned long long storage_page;
    unsigned slot;
    bool ref_held;
    unsigned queue_id;
    unsigned sm_id;
    unsigned warp_id;
    unsigned partition_id;
    unsigned groups_outstanding;
  };

  // One BUSY-page waiter under GIDS_BUSY_POLL_MODEL=repeat: BaM acquire_page
  // (page_cache.h:1128-1219) sleeps `ns` (8 doubling to 256), loads the page
  // state, and repeats while the state is BUSY.  Each round is one WAIT
  // micro-op plus one PAGE_STATE control read; a round observes the state at
  // its poll (issue) cycle, so the waiter completes when the read of the first
  // poll issued at or after the fill's visibility returns.  Rounds are
  // rescheduled events (timed multimap / read-completion callback), never a
  // per-cycle scan, so host cost is O(polls).
  struct gids_bam_busy_poll_event_t {
    gids_bam_busy_poll_event_t()
        : arrival_cycle(0),
          storage_page(0),
          slot(~0U),
          queue_id(0),
          req(NULL),
          make_dirty(false),
          page_offset(0),
          bytes(0),
          busy_wait_cycles(0),
          virtual_warp_key(0),
          sleep_ns(8),
          next_poll_cycle(0),
          visible_cycle(0),
          observed_visible(false),
          pending_read(NULL),
          rounds(0),
          stat_hit(false) {}
    unsigned long long arrival_cycle;
    unsigned long long storage_page;
    unsigned slot;
    unsigned queue_id;
    mem_fetch *req;
    bool make_dirty;
    unsigned long long page_offset;
    unsigned long long bytes;
    unsigned long long busy_wait_cycles;
    unsigned long long virtual_warp_key;
    // BaM's ladder value (ns) for the *next* sleep; converted per round by
    // gids_bam_nanosleep_cycles().
    unsigned long long sleep_ns;
    unsigned long long next_poll_cycle;
    // 0 while the page is BUSY; the fill's visibility cycle afterwards.
    unsigned long long visible_cycle;
    // The in-flight poll was issued at or after visible_cycle: its read
    // completes the waiter.
    bool observed_visible;
    // Native control memory: the PAGE_STATE read whose completion resumes
    // the chain.
    gids_control_event_t *pending_read;
    unsigned long long rounds;
    // GIDS_BAM_STAT_ATOMICS=1: the poll that sees VALID books the `hit_cnt`
    // RMW (this poller claimed its group's acquire_page outcome); false for
    // a follower whose group another member already booked.
    bool stat_hit;
    std::list<gids_bam_busy_poll_event_t>::iterator self;
  };

  struct gids_global_cache_state_t {
    gids_global_cache_state_t()
        : initialized(false),
          owner_partition(0),
          page_size(0),
          cache_pages(0),
          dram_cache_base(0),
          clock_hand(0),
          page_ticket_next(0),
          prepopulate_done(false),
          metadata_resident_current(0),
          metadata_resident_max(0),
          metadata_resident_entry_cycles(0),
          metadata_busy_current(0),
          metadata_busy_max(0),
          metadata_busy_entry_cycles(0),
          ctrl_counter_next(0),
          cache(),
          tag_to_slot(),
          probe_groups(),
          page_pins(),
          pin_generation_next(0),
          pending_pin_releases() {}
    bool initialized;
    unsigned owner_partition;
    unsigned long long page_size;
    unsigned long long cache_pages;
    unsigned long long dram_cache_base;
    unsigned clock_hand;
    unsigned long long page_ticket_next;
    // BaM page_cache_d_t::ctrl_counter: one device-wide word whose
    // `fetch_add(1) % n_ctrls` picks the controller of a REPLICATE miss
    // (page_cache.h:1152).  Advanced once per committed page fill by
    // GIDS_BAM_STAT_ATOMICS / GIDS_BAM_CTRL_ROUND_ROBIN; never reset between
    // launches, like the page cache it belongs to.
    unsigned long long ctrl_counter_next;
    bool prepopulate_done;
    unsigned long long metadata_resident_current;
    unsigned long long metadata_resident_max;
    unsigned long long metadata_resident_entry_cycles;
    unsigned long long metadata_busy_current;
    unsigned long long metadata_busy_max;
    unsigned long long metadata_busy_entry_cycles;
    std::vector<gids_cache_entry_t> cache;
    std::map<unsigned long long, unsigned> tag_to_slot;
    // GIDS_BAM_PROBE_GROUPING=warp_page groups keyed by (warp instruction
    // uid, storage page) and GIDS_BAM_PAGE_PIN=1 pins keyed by the warp key
    // ((SM id + 1) << 32 | hardware warp id, gids_warp_key_for_request);
    // both empty at a clean drain.
    std::map<std::pair<unsigned long long, unsigned long long>,
             gids_bam_probe_group_t>
        probe_groups;
    std::map<unsigned long long, gids_bam_page_pin_t> page_pins;
    // Last pin generation handed out and the pin releases deferred to a
    // covered group's last member (gids_bam_pending_pin_release_t); empty
    // at a clean drain.
    unsigned long long pin_generation_next;
    std::map<unsigned long long, gids_bam_pending_pin_release_t>
        pending_pin_releases;
  };

  struct gids_global_queue_state_t {
    gids_global_queue_state_t()
        : initialized(false),
          owner_partition(0),
          num_queues(0),
          sq_depth(0),
          cq_depth(0),
          cid_count(0),
          storage_queue_depth(0),
          swarmio_num_service_units(0),
          swarmio_workers_per_service_unit(0),
          swarmio_worker_queue_size(0),
          swarmio_commit_queue_size(0),
          sq_occupancy(),
          cq_occupancy(),
          cid_occupancy(),
          cid_ticket_next(),
          cid_locked(),
          storage_inflight_by_queue(),
          swarmio_worker_occupancy(),
          swarmio_commit_queue_releases(),
          swarmio_worker_next_ready(),
          swarmio_committer_next_ready(),
          storage_total_occupancy(0),
          storage_total_occupancy_max(0),
          storage_queue_occupancy_max(0),
          occupancy_last_account_cycle(0),
          storage_occupancy_entry_cycles(0),
          sq_occupancy_entry_cycles(0),
          cq_occupancy_entry_cycles(0),
          cid_occupancy_entry_cycles(0),
          swarmio_worker_total_occupancy(0),
          swarmio_worker_total_occupancy_max(0),
          swarmio_worker_queue_occupancy_max(0),
          swarmio_commit_total_occupancy(0),
          swarmio_commit_total_occupancy_max(0),
          swarmio_commit_queue_occupancy_max(0),
          swarmio_commit_next_release_cycle(~0ULL),
          storage_request_table_current(0),
          storage_request_table_max(0),
          storage_request_table_entry_cycles(0),
          storage_dependency_request_cycles(0),
          storage_ldst_outstanding_current(0),
          storage_ldst_outstanding_max(0),
          storage_ldst_outstanding_entry_cycles(0),
          storage_retained_warp_max(0),
          storage_retained_warp_cycles(0),
          storage_retained_cta_max(0),
          storage_retained_cta_cycles(0),
          storage_retained_register_cycles(0),
          storage_retained_shared_byte_cycles(0),
          storage_scoreboard_entry_max(0),
          storage_scoreboard_entry_cycles(0),
          transaction_latency_sum(0),
          transaction_latency_max(0),
          transaction_latencies(),
          direct_io_pending_by_queue(),
          direct_io_pending_by_worker(),
          sq_head(),
          sq_release_head(),
          sq_tail(),
          sq_last_doorbell(),
          sq_tail_release_next_ready(),
          sq_ticket_next(),
          sq_turn_counter(),
          sq_ready_mark(),
          sq_completion_mark(),
          sq_completion_seq(),
          sq_completion_head(),
          swarmio_sq_fetched_pos(),
          cq_head(),
          cq_consume_head(),
          cq_tail(),
          cq_last_doorbell(),
          cq_consume_mark(),
          cq_consume_seq(),
          cq_consume_sqhd(),
          cq_consume_sqhd_max(),
          cq_visible_mark(),
          cq_visible_seq(),
          cq_release_cid_mark(),
          cq_pos_lock_next_ready(),
          cq_head_release_next_ready(),
          sq_phase(),
          cq_phase() {}
    bool initialized;
    unsigned owner_partition;
    unsigned num_queues;
    unsigned sq_depth;
    unsigned cq_depth;
    unsigned cid_count;
    unsigned storage_queue_depth;
    unsigned swarmio_num_service_units;
    unsigned swarmio_workers_per_service_unit;
    unsigned swarmio_worker_queue_size;
    unsigned swarmio_commit_queue_size;
    std::vector<unsigned long long> sq_occupancy;
    std::vector<unsigned long long> cq_occupancy;
    std::vector<unsigned long long> cid_occupancy;
    std::vector<unsigned long long> cid_ticket_next;
    std::vector<unsigned char> cid_locked;
    // The NVMe/SwarmIO service resources are GPU-wide.  Keeping these in the
    // per-memory-partition backend would incorrectly instantiate one SSD queue,
    // worker pool, and committer pool per HBM partition.
    std::vector<unsigned long long> storage_inflight_by_queue;
    std::vector<unsigned long long> swarmio_worker_occupancy;
    std::vector<std::deque<unsigned long long> >
        swarmio_commit_queue_releases;
    std::vector<unsigned long long> swarmio_worker_next_ready;
    std::vector<unsigned long long> swarmio_committer_next_ready;
    unsigned long long storage_total_occupancy;
    unsigned long long storage_total_occupancy_max;
    unsigned long long storage_queue_occupancy_max;
    unsigned long long occupancy_last_account_cycle;
    unsigned long long storage_occupancy_entry_cycles;
    unsigned long long sq_occupancy_entry_cycles;
    unsigned long long cq_occupancy_entry_cycles;
    unsigned long long cid_occupancy_entry_cycles;
    unsigned long long swarmio_worker_total_occupancy;
    unsigned long long swarmio_worker_total_occupancy_max;
    unsigned long long swarmio_worker_queue_occupancy_max;
    unsigned long long swarmio_commit_total_occupancy;
    unsigned long long swarmio_commit_total_occupancy_max;
    unsigned long long swarmio_commit_queue_occupancy_max;
    unsigned long long swarmio_commit_next_release_cycle;
    // GPU-side resource exposure is tracked globally because one warp/CTA may
    // have requests routed to more than one memory partition.  Refcounts avoid
    // double-counting a physical resource while multiple GIDS mem_fetches from
    // the same producer are outstanding.
    unsigned long long storage_request_table_current;
    unsigned long long storage_request_table_max;
    unsigned long long storage_request_table_entry_cycles;
    unsigned long long storage_dependency_request_cycles;
    unsigned long long storage_ldst_outstanding_current;
    unsigned long long storage_ldst_outstanding_max;
    unsigned long long storage_ldst_outstanding_entry_cycles;
    std::map<unsigned long long, unsigned long long> storage_warp_refcount;
    std::map<unsigned long long, unsigned long long> storage_warp_start_cycle;
    unsigned long long storage_retained_warp_max;
    unsigned long long storage_retained_warp_cycles;
    std::map<unsigned long long, unsigned long long> storage_cta_refcount;
    std::map<unsigned long long, unsigned long long> storage_cta_start_cycle;
    std::map<unsigned long long, unsigned> storage_cta_registers;
    std::map<unsigned long long, unsigned> storage_cta_shared_bytes;
    unsigned long long storage_retained_cta_max;
    unsigned long long storage_retained_cta_cycles;
    unsigned long long storage_retained_register_cycles;
    unsigned long long storage_retained_shared_byte_cycles;
    std::map<unsigned long long, unsigned long long>
        storage_scoreboard_refcount;
    std::map<unsigned long long, unsigned long long>
        storage_scoreboard_start_cycle;
    unsigned long long storage_scoreboard_entry_max;
    unsigned long long storage_scoreboard_entry_cycles;
    // End-to-end GPU-visible GIDS transaction latency, measured from backend
    // arrival until the original mem_fetch is actually returned.
    unsigned long long transaction_latency_sum;
    unsigned long long transaction_latency_max;
    std::vector<unsigned long long> transaction_latencies;
    std::vector<unsigned long long> direct_io_pending_by_queue;
    std::vector<unsigned long long> direct_io_pending_by_worker;
    std::vector<unsigned long long> sq_head;
    std::vector<unsigned long long> sq_release_head;
    std::vector<unsigned long long> sq_tail;
    std::vector<unsigned long long> sq_last_doorbell;
    std::vector<unsigned long long> sq_tail_release_next_ready;
    std::vector<unsigned long long> sq_ticket_next;
    std::vector<unsigned long long> sq_turn_counter;
    std::vector<unsigned char> sq_ready_mark;
    std::vector<unsigned char> sq_completion_mark;
    std::vector<unsigned long long> sq_completion_seq;
    std::vector<unsigned long long> sq_completion_head;
    std::vector<unsigned long long> swarmio_sq_fetched_pos;
    std::vector<unsigned long long> cq_head;
    std::vector<unsigned long long> cq_consume_head;
    std::vector<unsigned long long> cq_tail;
    std::vector<unsigned long long> cq_last_doorbell;
    std::vector<unsigned char> cq_consume_mark;
    std::vector<unsigned long long> cq_consume_seq;
    std::vector<unsigned long long> cq_consume_sqhd;
    // Largest SQHD consumed so far per queue, in CQ order.
    std::vector<unsigned long long> cq_consume_sqhd_max;
    std::vector<unsigned char> cq_visible_mark;
    std::vector<unsigned long long> cq_visible_seq;
    std::vector<unsigned char> cq_release_cid_mark;
    std::vector<unsigned long long> cq_pos_lock_next_ready;
    std::vector<unsigned long long> cq_head_release_next_ready;
    std::vector<bool> sq_phase;
    std::vector<bool> cq_phase;
  };

  struct gids_control_event_t;
  struct gids_direct_io_producer_event_t;

  struct gids_fill_event_t {
    unsigned long long trace_io_id = 0;
    bool trace_storage_ready = false;
    unsigned long long dma_visibility_token = 0;
    // GIDS_BAM_PUBLISH_EVENTS=1: set once the VALID publish for this fill
    // has completed, so finish_gids_fill() commits instead of publishing.
    bool publish_committed = false;
    gids_fill_event_t()
        : ready_cycle(0),
          queue_id(0),
          worker_id(0),
          slot(0),
          storage_page(0),
          poll_owner(NULL),
          sq_sequence(~0ULL),
          cid_id(~0U),
          dispatch_cycle(0),
          cq_poll_start_cycle(0),
          cq_poll_group_id(~0ULL),
          swarmio_commit_done(false),
          swarmio_commit_ready_cycle(0),
          first_completion_done(false),
          second_read_pc_queue_issued(false),
          second_read_issued(false),
          second_read_retry_sleep_cycles(8) {}
    gids_fill_event_t(unsigned long long ready, unsigned queue,
                      unsigned worker, unsigned target,
                      unsigned long long page,
                      unsigned long long dispatch,
                      unsigned long long sq_seq = ~0ULL,
                      mem_fetch *owner = NULL, unsigned cid = ~0U)
        : ready_cycle(ready),
          queue_id(queue),
          worker_id(worker),
          slot(target),
          storage_page(page),
          poll_owner(owner),
          sq_sequence(sq_seq),
          cid_id(cid),
          dispatch_cycle(dispatch),
          cq_poll_start_cycle(0),
          cq_poll_group_id(~0ULL),
          swarmio_commit_done(false),
          swarmio_commit_ready_cycle(0),
          first_completion_done(false),
          second_read_pc_queue_issued(false),
          second_read_issued(false),
          second_read_retry_sleep_cycles(8) {}
    unsigned long long ready_cycle;
    unsigned queue_id;
    unsigned worker_id;
    unsigned slot;
    unsigned long long storage_page;
    mem_fetch *poll_owner;
    unsigned long long sq_sequence;
    unsigned cid_id;
    unsigned long long dispatch_cycle;
    unsigned long long cq_poll_start_cycle;
    unsigned long long cq_poll_group_id;
    bool swarmio_commit_done;
    unsigned long long swarmio_commit_ready_cycle;
    std::vector<gids_control_event_t *> swarmio_commit_dependencies;
    bool first_completion_done;
    bool second_read_pc_queue_issued;
    bool second_read_issued;
    unsigned long long second_read_retry_sleep_cycles;
    std::vector<gids_control_event_t *> second_read_dependencies;
  };

  // GIDS_BAM_PUBLISH_EVENTS=1: a filled page whose metadata publish is in
  // flight.  BaM commits a miss with `pages[index].offset = page_trans`, an
  // optional DIRTY `fetch_or`, and `state.fetch_xor(DISABLE_BUSY_ENABLE_VALID,
  // release)` (page_cache.h:1162-1175); the requester's TLB entry write
  // follows on its own path.  The slot stays BUSY and keeps collecting
  // waiters until the VALID publish completes: sidecar control memory
  // completes it at the analytical ready cycle (timed multimap), native
  // control memory through the VALID event's completion callback.  Never a
  // per-cycle scan, so host cost is O(fills).
  struct gids_bam_publish_event_t {
    gids_bam_publish_event_t()
        : fill(), fill_cycle(0), visible_cycle(0), valid_event(NULL) {}
    gids_fill_event_t fill;
    // When the DMA landed (the finish_gids_fill() call that published).
    unsigned long long fill_cycle;
    // Sidecar: the VALID publish's analytical ready cycle.
    unsigned long long visible_cycle;
    // Native control memory: the VALID PAGE_STATE RMW whose completion
    // commits the fill.
    gids_control_event_t *valid_event;
    std::list<gids_bam_publish_event_t>::iterator self;
  };

  // GIDS_BAM_STAT_ATOMICS=1: BaM's hot statistics words.  Every access
  // increments the range's `access_cnt` and then `hit_cnt` or `miss_cnt`; a
  // miss also increments `read_io_cnt` and, for REPLICATE ranges, the
  // cache-wide `ctrl_counter` whose return picks the controller
  // (page_cache.h:904-907, 1126-1194; all simt::atomic<uint64_t>
  // `fetch_add`s).  They are modeled as 8-byte RMW control events inside the
  // BAM_EXTRA_READS region (BaM's other page-cache statistics word): the
  // ctrl_counter at word 0, and one 64-byte block per storage window/range
  // holding access/miss/hit/read_io in range_d_t order, so every SM of the
  // device aliases the same few words.  All but the ctrl_counter are
  // fire-and-forget for the requester.
  enum gids_bam_stat_word_t {
    GIDS_BAM_STAT_CTRL_COUNTER,
    GIDS_BAM_STAT_ACCESS_CNT,
    GIDS_BAM_STAT_MISS_CNT,
    GIDS_BAM_STAT_HIT_CNT,
    GIDS_BAM_STAT_READ_IO_CNT,
    GIDS_BAM_STAT_WORD_COUNT,
  };

  struct gids_storage_write_event_t {
    unsigned long long trace_io_id = 0;
    bool trace_storage_ready = false;
    gids_storage_write_event_t()
        : ready_cycle(0),
          arrival_cycle(0),
          storage_page(0),
          queue_id(0),
          worker_id(0),
          dispatch_cycle(0),
          sq_sequence(~0ULL),
          cid_id(~0U),
          cq_poll_start_cycle(0),
          cq_poll_group_id(~0ULL),
          swarmio_commit_done(false),
          swarmio_commit_ready_cycle(0),
          req(NULL),
          poll_owner(NULL),
          direct_producer(NULL),
          direct_virtual_index(~0U),
          virtual_warp_key(0),
          is_write(true),
          enqueue_dirty_read_after_writeback(false),
          dirty_read_arrival_cycle(0),
          dirty_read_storage_page(0),
          dirty_read_queue_id(0),
          dirty_read_slot(0) {}
    gids_storage_write_event_t(unsigned long long ready, unsigned queue,
                               unsigned worker,
                               unsigned long long page,
                               mem_fetch *request,
                               unsigned long long sq_seq = ~0ULL,
                               bool storage_write = true,
                               mem_fetch *owner = NULL, unsigned cid = ~0U)
        : ready_cycle(ready),
          arrival_cycle(0),
          storage_page(page),
          queue_id(queue),
          worker_id(worker),
          dispatch_cycle(0),
          sq_sequence(sq_seq),
          cid_id(cid),
          cq_poll_start_cycle(0),
          cq_poll_group_id(~0ULL),
          swarmio_commit_done(false),
          swarmio_commit_ready_cycle(0),
          req(request),
          poll_owner(owner),
          direct_producer(NULL),
          direct_virtual_index(~0U),
          virtual_warp_key(0),
          is_write(storage_write),
          enqueue_dirty_read_after_writeback(false),
          dirty_read_arrival_cycle(0),
          dirty_read_storage_page(0),
          dirty_read_queue_id(0),
          dirty_read_slot(0) {}
    gids_storage_write_event_t(unsigned long long ready,
                               unsigned long long arrival, unsigned queue,
                               unsigned worker,
                               unsigned long long page,
                               mem_fetch *request,
                               unsigned long long sq_seq = ~0ULL,
                               bool storage_write = true,
                               mem_fetch *owner = NULL, unsigned cid = ~0U)
        : ready_cycle(ready),
          arrival_cycle(arrival),
          storage_page(page),
          queue_id(queue),
          worker_id(worker),
          dispatch_cycle(0),
          sq_sequence(sq_seq),
          cid_id(cid),
          cq_poll_start_cycle(0),
          cq_poll_group_id(~0ULL),
          swarmio_commit_done(false),
          swarmio_commit_ready_cycle(0),
          req(request),
          poll_owner(owner),
          direct_producer(NULL),
          direct_virtual_index(~0U),
          virtual_warp_key(0),
          is_write(storage_write),
          enqueue_dirty_read_after_writeback(false),
          dirty_read_arrival_cycle(0),
          dirty_read_storage_page(0),
          dirty_read_queue_id(0),
          dirty_read_slot(0) {}
    unsigned long long ready_cycle;
    unsigned long long arrival_cycle;
    unsigned long long storage_page;
    unsigned queue_id;
    unsigned worker_id;
    unsigned long long dispatch_cycle;
    unsigned long long sq_sequence;
    unsigned cid_id;
    unsigned long long cq_poll_start_cycle;
    unsigned long long cq_poll_group_id;
    bool swarmio_commit_done;
    unsigned long long swarmio_commit_ready_cycle;
    std::vector<gids_control_event_t *> swarmio_commit_dependencies;
    mem_fetch *req;
    mem_fetch *poll_owner;
    gids_direct_io_producer_event_t *direct_producer;
    unsigned direct_virtual_index;
    unsigned long long virtual_warp_key;
    bool is_write;
    bool enqueue_dirty_read_after_writeback;
    unsigned long long dirty_read_arrival_cycle;
    unsigned long long dirty_read_storage_page;
    unsigned dirty_read_queue_id;
    unsigned dirty_read_slot;
    // GIDS flush (gidsSimStorageFlush): the cache slot this write-back
    // cleans at completion; ~0U for every other write.
    unsigned flush_slot = ~0U;
  };

  struct gids_cq_release_event_t {
    unsigned long long trace_io_id = 0;
    gids_cq_release_event_t()
        : creation_sequence(0), ready_cycle(0), queue_id(0), release_cid(true),
          sq_entries_to_release(1), cq_entries_to_release(1),
          cid_entries_to_release(1), sq_head_target_valid(false),
          sq_head_target(~0ULL), cid_id(~0U), dependency_wait_start_cycle(0),
          dependency_wait_active(false), pending_dependencies(0),
          waiter_registered(false), cq_poll_group_id(~0ULL),
          queued_for_dependency_wake(false), direct_poll_token(false),
          direct_poll_token_release_wait_start(0),
          registered_dependencies() {}
    gids_cq_release_event_t(unsigned long long ready, unsigned queue)
        : creation_sequence(0), ready_cycle(ready), queue_id(queue),
          release_cid(true),
          sq_entries_to_release(1), cq_entries_to_release(1),
          cid_entries_to_release(1), sq_head_target_valid(false),
          sq_head_target(~0ULL), cid_id(~0U), dependency_wait_start_cycle(0),
          dependency_wait_active(false), pending_dependencies(0),
          waiter_registered(false), cq_poll_group_id(~0ULL),
          queued_for_dependency_wake(false), direct_poll_token(false),
          direct_poll_token_release_wait_start(0),
          registered_dependencies() {}
    gids_cq_release_event_t(unsigned long long ready, unsigned queue,
                            bool should_release_cid,
                            unsigned long long sq_releases = 1,
                            unsigned long long cq_releases = 1,
                            unsigned long long cid_releases = 1,
                            unsigned cid = ~0U)
        : creation_sequence(0),
          ready_cycle(ready),
          queue_id(queue),
          release_cid(should_release_cid),
          sq_entries_to_release(sq_releases),
          cq_entries_to_release(cq_releases),
          cid_entries_to_release(cid_releases),
          sq_head_target_valid(false),
          sq_head_target(~0ULL),
          cid_id(cid),
          dependency_wait_start_cycle(0),
          dependency_wait_active(false), pending_dependencies(0),
          waiter_registered(false), cq_poll_group_id(~0ULL),
          queued_for_dependency_wake(false), direct_poll_token(false),
          direct_poll_token_release_wait_start(0),
          registered_dependencies() {}
    gids_cq_release_event_t(
        unsigned long long ready, unsigned queue, bool should_release_cid,
        unsigned long long sq_releases, unsigned long long cq_releases,
        unsigned long long cid_releases,
        const std::vector<gids_control_event_t *> &dependencies,
        unsigned cid = ~0U)
        : creation_sequence(0),
          ready_cycle(ready),
          queue_id(queue),
          release_cid(should_release_cid),
          sq_entries_to_release(sq_releases),
          cq_entries_to_release(cq_releases),
          cid_entries_to_release(cid_releases),
          sq_head_target_valid(false),
          sq_head_target(~0ULL),
          cid_id(cid),
          control_dependencies(dependencies),
          dependency_wait_start_cycle(0),
          dependency_wait_active(false), pending_dependencies(0),
          waiter_registered(false), cq_poll_group_id(~0ULL),
          queued_for_dependency_wake(false), direct_poll_token(false),
          direct_poll_token_release_wait_start(0),
          registered_dependencies() {}
    unsigned long long creation_sequence;
    unsigned long long ready_cycle;
    unsigned queue_id;
    bool release_cid;
    unsigned long long sq_entries_to_release;
    unsigned long long cq_entries_to_release;
    unsigned long long cid_entries_to_release;
    bool sq_head_target_valid;
    unsigned long long sq_head_target;
    unsigned cid_id;
    std::vector<gids_control_event_t *> control_dependencies;
    unsigned long long dependency_wait_start_cycle;
    bool dependency_wait_active;
    unsigned pending_dependencies;
    bool waiter_registered;
    unsigned long long cq_poll_group_id;
    bool queued_for_dependency_wake;
    bool direct_poll_token;
    unsigned long long direct_poll_token_release_wait_start;
    std::vector<gids_control_event_t *> registered_dependencies;
  };

  enum gids_dram_cache_path_t {
    GIDS_DRAM_CACHE_LOCAL,
    GIDS_DRAM_CACHE_NATIVE,
  };

  enum gids_control_path_t {
    GIDS_CONTROL_LOCAL,
    GIDS_CONTROL_NATIVE,
  };

  enum gids_control_addr_layout_t {
    GIDS_CONTROL_ADDR_BAM_BUFFERED,
    GIDS_CONTROL_ADDR_BAM_CONTIGUOUS,
    GIDS_CONTROL_ADDR_LEGACY_PARTITION_STRIDE,
  };

  enum gids_cache_replacement_policy_t {
    GIDS_CACHE_REPLACE_LRU,
    GIDS_CACHE_REPLACE_CLOCK,
  };

  enum gids_storage_backend_model_t {
    GIDS_STORAGE_TARGET_SSD_ENVELOPE,
    GIDS_STORAGE_SWARMIO_ARTIFACT,
  };

  enum gids_storage_atomic_policy_t {
    GIDS_STORAGE_ATOMIC_ABORT,
    GIDS_STORAGE_ATOMIC_COUNT_ONLY,
  };

  enum gids_transaction_state_t {
    GIDS_TX_CREATED,
    GIDS_TX_CACHE_PROBE,
    GIDS_TX_STORAGE_ISSUED,
    GIDS_TX_FILL_PENDING,
    GIDS_TX_CACHE_SLOT_REPLAY_PENDING,
    GIDS_TX_COMPLETED,
  };

  enum gids_micro_op_kind_t {
    GIDS_UOP_MATCH_PAGE,
    GIDS_UOP_CACHE_PROBE,
    GIDS_UOP_REF_ACQUIRE,
    GIDS_UOP_VICTIM_SELECT,
    GIDS_UOP_BUILD_NVME_CMD,
    GIDS_UOP_SQ_RESERVE,
    GIDS_UOP_SQ_COMMIT,
    GIDS_UOP_MMIO_DOORBELL,
    GIDS_UOP_CQ_POLL,
    GIDS_UOP_CQ_CONSUME,
    GIDS_UOP_CACHE_SLOT_REPLAY,
    GIDS_UOP_REF_RELEASE,
    GIDS_UOP_WAIT,
    GIDS_UOP_COUNT,
  };

  enum gids_pcie_event_kind_t {
    GIDS_PCIE_MMIO_DOORBELL,
    GIDS_PCIE_SQE_FETCH,
    GIDS_PCIE_PRP_FETCH,
    GIDS_PCIE_READ_DATA_DMA,
    GIDS_PCIE_WRITE_DATA_DMA,
    GIDS_PCIE_CQE_WRITE,
    GIDS_PCIE_COUNT,
  };

  enum gids_pcie_fabric_lane_t {
    GIDS_PCIE_FABRIC_GPU_TO_DEVICE,
    GIDS_PCIE_FABRIC_DEVICE_TO_GPU,
    GIDS_PCIE_FABRIC_MMIO,
    GIDS_PCIE_FABRIC_COUNT,
  };

  enum gids_dram_cache_event_kind_t {
    GIDS_DRAM_CACHE_HIT_RETURN,
    GIDS_DRAM_CACHE_FILL,
    GIDS_DRAM_CACHE_DIRTY_WRITEBACK_READ,
  };

  enum gids_control_event_kind_t {
    GIDS_CONTROL_METADATA,
    GIDS_CONTROL_BAM_PAGE_STATE,
    GIDS_CONTROL_BAM_TLB_ENTRY,
    GIDS_CONTROL_BAM_REFCOUNT,
    GIDS_CONTROL_BAM_SLOT_STATE,
    GIDS_CONTROL_BAM_SLOT_LOCK,
    GIDS_CONTROL_BAM_CLOCK_HAND,
    GIDS_CONTROL_BAM_WARP_GROUP,
    GIDS_CONTROL_BAM_QUEUE_TICKET,
    GIDS_CONTROL_BAM_QUEUE_LOCK,
    GIDS_CONTROL_BAM_CID_TICKET,
    GIDS_CONTROL_BAM_CID_STATE,
    GIDS_CONTROL_BAM_CQ_POS_LOCK,
    GIDS_CONTROL_BAM_CQ_TAIL,
    GIDS_CONTROL_BAM_CQ_HEAD_MARK,
    GIDS_CONTROL_SQ_ENTRY,
    GIDS_CONTROL_SQ_DOORBELL,
    GIDS_CONTROL_BAM_PRP_TABLE,
    GIDS_CONTROL_BAM_NVM_CMD_HEADER,
    GIDS_CONTROL_BAM_NVM_CMD_DATA_PTR,
    GIDS_CONTROL_BAM_NVM_CMD_RW_BLKS,
    GIDS_CONTROL_BAM_PC_Q_HEAD,
    GIDS_CONTROL_BAM_PC_Q_TAIL,
    GIDS_CONTROL_BAM_PC_Q_LOCK,
    GIDS_CONTROL_BAM_EXTRA_READS,
    GIDS_CONTROL_SWARMIO_SQ_FETCH,
    GIDS_CONTROL_SWARMIO_COMMIT_DESC,
    GIDS_CONTROL_CQ_ENTRY,
    GIDS_CONTROL_CQ_POLL,
    GIDS_CONTROL_CQ_DOORBELL,
    GIDS_CONTROL_BAM_SQ_HEAD,
    GIDS_CONTROL_EVENT_KIND_COUNT,
  };

  // BaM poll_async is an ordered GPU-side protocol.  Keep the stage on each
  // native-HBM control event so the dependency graph is both executable and
  // inspectable instead of being inferred only from event kinds.
  enum gids_poll_async_stage_t {
    GIDS_POLL_ASYNC_NONE,
    GIDS_POLL_ASYNC_CQ_VISIBILITY,
    GIDS_POLL_ASYNC_CQ_POLL,
    GIDS_POLL_ASYNC_POSITION_LOCK,
    GIDS_POLL_ASYNC_CONTIGUOUS_HEAD,
    GIDS_POLL_ASYNC_SQHD_RELEASE,
    GIDS_POLL_ASYNC_CID_RELEASE,
    GIDS_POLL_ASYNC_STAGE_COUNT,
  };

  struct gids_dram_cache_event_t {
    // First cycle a native table refused the current chunk; ~0 when none.
    unsigned long long native_refused_since = ~0ULL;
    bool dirty_l2_writeback_ready = false;
    bool dirty_l2_writeback_started = false;
    unsigned long long dirty_l2_writeback_start_cycle = 0;
    unsigned long long trace_io_id = 0;
    unsigned long long dma_visibility_token = 0;
    unsigned native_chunk_bytes = 0;
    gids_dram_cache_event_t()
        : dispatch_cycle(0),
          ready_cycle(0),
          kind(GIDS_DRAM_CACHE_HIT_RETURN),
          req(NULL),
          slot(0),
          storage_page(0),
          victim_page(0),
          queue_id(0),
          victim_queue_id(0),
          worker_id(0),
          victim_worker_id(0),
          arrival_cycle(0),
          addr(0),
          bytes(0),
          tpc(0),
          is_write(false),
          issue_started(false),
          total_chunks(0),
          issued_chunks(0),
          completed_chunks(0),
          max_completion_cycle(0),
          completion_accounted(false),
          dirty_writeback_retry_sleep_cycles(8) {}
    gids_dram_cache_event_t(unsigned long long dispatch,
                            gids_dram_cache_event_kind_t event_kind,
                            mem_fetch *request, unsigned target_slot,
                            unsigned long long page,
                            unsigned long long event_addr,
                            unsigned long long event_bytes,
                            bool write)
        : dispatch_cycle(dispatch),
          ready_cycle(0),
          kind(event_kind),
          req(request),
          slot(target_slot),
          storage_page(page),
          victim_page(0),
          queue_id(0),
          victim_queue_id(0),
          worker_id(0),
          victim_worker_id(0),
          arrival_cycle(0),
          addr(event_addr),
          bytes(event_bytes),
          tpc(0),
          is_write(write),
          issue_started(false),
          total_chunks(0),
          issued_chunks(0),
          completed_chunks(0),
          max_completion_cycle(0),
          completion_accounted(false),
          dirty_writeback_retry_sleep_cycles(8) {}
    unsigned long long dispatch_cycle;
    unsigned long long ready_cycle;
    gids_dram_cache_event_kind_t kind;
    mem_fetch *req;
    unsigned slot;
    unsigned long long storage_page;
    unsigned long long victim_page;
    unsigned queue_id;
    unsigned victim_queue_id;
    unsigned worker_id;
    unsigned victim_worker_id;
    unsigned long long arrival_cycle;
    unsigned long long addr;
    unsigned long long bytes;
    unsigned tpc;
    bool is_write;
    bool issue_started;
    unsigned total_chunks;
    unsigned issued_chunks;
    unsigned completed_chunks;
    unsigned long long max_completion_cycle;
    bool completion_accounted;
    unsigned long long dirty_writeback_retry_sleep_cycles;
    // A GIDS_DRAM_CACHE_DIRTY_WRITEBACK_READ scheduled by gidsSimStorageFlush:
    // the write-back cleans the slot instead of freeing it for a fill.
    bool flush_writeback = false;
    // GIDS_BAM_PUBLISH_EVENTS=1, native DRAM cache: the miss's BUSY
    // PAGE_STATE RMW, retained until the dirty-victim write-back's storage
    // issue takes it as a control dependency.
    std::vector<gids_control_event_t *> publish_dependencies;
  };

  struct gids_control_event_t {
    // A host scheduling hint, never an architectural eligibility condition.
    enum response_wait_t { RESPONSE_NONE, RESPONSE_ADDRESS, RESPONSE_READ,
                           RESPONSE_DMA, RESPONSE_WARP };
    response_wait_t response_wait = RESPONSE_NONE;
    unsigned long long atomic_contention_start = ~0ULL;
    // First cycle a native table refused the current chunk; ~0 when none.
    unsigned long long native_refused_since = ~0ULL;
    unsigned long long trace_parent_id = 0;
    unsigned long long trace_io_id = 0;
    bool atomic_gate_owned = false;
    // GIDS_METADATA_ATOMIC_UNIT_CYCLES: the gate was released by the timed
    // atomic-unit pass before this RMW's own round trip completed.
    bool atomic_gate_released_early = false;
    unsigned long long atomic_gate_unit_release_cycle = 0;
    // GIDS_METADATA_ATOMIC_UNIT_HANDOFF=fifo: this RMW waits in its gate
    // key's arrival-order queue (release hands the key to the queue head).
    bool atomic_gate_queued = false;
    unsigned atomic_phase_chunks = 0;
    unsigned long long dma_visibility_token = 0;
    unsigned long long dma_gate_wait_start = ~0ULL;
    unsigned long long atomic_read_ready_cycle = 0;
    bool dma_gate_issue_checked = false;
    bool atomic_write_phase_started = false;
    gids_control_event_t()
        : creation_sequence(0),
          dispatch_cycle(0),
          ready_cycle(0),
          addr(0),
          bytes(0),
          tpc(0),
          kind(GIDS_CONTROL_METADATA),
          is_write(false),
          issue_started(false),
          total_chunks(0),
          issued_chunks(0),
          completed_chunks(0),
          max_completion_cycle(0),
          next_issue_cycle(0),
          retain_count(0),
          dormant_retained(false),
          dormant_blocked_warp(false),
          dormant_native_wait(false),
          dormant_wake_cycle(0),
          has_warp_key(false),
          warp_key(0),
          warp_dispatch_paced(false),
          release_cache_slot_ref(false),
          cache_slot_to_release(~0U),
          issue_dependency_wait_start(~0ULL),
          issue_waiter_registered(false),
          issue_pending_dependencies(0),
          dormant_issue_dependency_wait(false),
          control_admitted(false),
          control_pre_admission_waiting(false),
          control_admission_waiting(false),
          control_admission_wait_start(0),
          poll_async_token_id(0),
          poll_async_stage(GIDS_POLL_ASYNC_NONE) {}
    gids_control_event_t(unsigned long long dispatch,
                         unsigned long long event_addr,
                         unsigned long long event_bytes,
                         gids_control_event_kind_t event_kind, bool write)
        : creation_sequence(0),
          dispatch_cycle(dispatch),
          ready_cycle(0),
          addr(event_addr),
          bytes(event_bytes),
          tpc(0),
          kind(event_kind),
          is_write(write),
          issue_started(false),
          total_chunks(0),
          issued_chunks(0),
          completed_chunks(0),
          max_completion_cycle(0),
          next_issue_cycle(0),
          retain_count(0),
          dormant_retained(false),
          dormant_blocked_warp(false),
          dormant_native_wait(false),
          dormant_wake_cycle(0),
          has_warp_key(false),
          warp_key(0),
          warp_dispatch_paced(false),
          release_cache_slot_ref(false),
          cache_slot_to_release(~0U),
          issue_dependency_wait_start(~0ULL),
          issue_waiter_registered(false),
          issue_pending_dependencies(0),
          dormant_issue_dependency_wait(false),
          control_admitted(false),
          control_pre_admission_waiting(false),
          control_admission_waiting(false),
          control_admission_wait_start(0),
          poll_async_token_id(0),
          poll_async_stage(GIDS_POLL_ASYNC_NONE) {}
    unsigned long long creation_sequence;
    unsigned long long dispatch_cycle;
    unsigned long long ready_cycle;
    unsigned long long addr;
    unsigned long long bytes;
    unsigned tpc;
    gids_control_event_kind_t kind;
    bool is_write;
    bool issue_started;
    unsigned total_chunks;
    unsigned issued_chunks;
    unsigned completed_chunks;
    unsigned long long max_completion_cycle;
    unsigned long long next_issue_cycle;
    unsigned retain_count;
    bool dormant_retained;
    bool dormant_blocked_warp;
    bool dormant_native_wait;
    unsigned long long dormant_wake_cycle;
    bool has_warp_key;
    unsigned long long warp_key;
    bool warp_dispatch_paced;
    bool release_cache_slot_ref;
    unsigned cache_slot_to_release;
    std::vector<gids_control_event_t *> issue_after_events;
    unsigned long long issue_dependency_wait_start;
    bool issue_waiter_registered;
    unsigned issue_pending_dependencies;
    bool dormant_issue_dependency_wait;
    // Admission capacity covers every eligible unfinished native-control
    // request, including native issue-waiting and native-inflight events.
    // A completed event can remain retained as a dependency without holding a
    // queue slot, otherwise a chain longer than the configured depth deadlocks.
    bool control_admitted;
    // Future or dependency-blocked operations are scheduled, but are not yet
    // eligible to consume finite native-control admission capacity.
    bool control_pre_admission_waiting;
    bool control_admission_waiting;
    unsigned long long control_admission_wait_start;
    unsigned long long poll_async_token_id;
    gids_poll_async_stage_t poll_async_stage;
  };

  struct gids_control_capture_cursor_t {
    explicit gids_control_capture_cursor_t(unsigned long long sequence)
        : creation_sequence(sequence) {}
    unsigned long long creation_sequence;
  };

  struct gids_cq_poll_wait_event_t {
    gids_cq_poll_wait_event_t()
        : creation_sequence(0),
          poll_start_cycle(0),
          target_cycle(0),
          next_poll_cycle(0),
          sleep_cycles(8),
          queue_id(0),
          poll_index(0),
          cq_sequence(~0ULL),
          poll_owner(NULL),
          cqe_write_event(NULL),
          virtual_warp_key(0),
          pending_poll_events(),
          registered_poll_dependencies(),
          queued_for_dependency_wake(false),
          poll_async_token_id(0) {}
    gids_cq_poll_wait_event_t(unsigned long long start,
                              gids_control_event_t *event,
                              unsigned target_queue_id,
                              const mem_fetch *owner,
                              unsigned long long index,
                              unsigned long long sequence,
                              unsigned long long target = 0)
        : creation_sequence(0),
          poll_start_cycle(start),
          target_cycle(target),
          next_poll_cycle(start),
          sleep_cycles(8),
          queue_id(target_queue_id),
          poll_index(index),
          cq_sequence(sequence),
          poll_owner(owner),
          cqe_write_event(event),
          virtual_warp_key(0),
          pending_poll_events(),
          registered_poll_dependencies(),
          queued_for_dependency_wake(false),
          poll_async_token_id(0) {}
    unsigned long long creation_sequence;
    unsigned long long poll_start_cycle;
    unsigned long long target_cycle;
    unsigned long long next_poll_cycle;
    unsigned long long sleep_cycles;
    unsigned queue_id;
    unsigned long long poll_index;
    unsigned long long cq_sequence;
    const mem_fetch *poll_owner;
    gids_control_event_t *cqe_write_event;
    unsigned long long virtual_warp_key;
    std::vector<gids_control_event_t *> pending_poll_events;
    std::vector<gids_control_event_t *> registered_poll_dependencies;
    bool queued_for_dependency_wake;
    unsigned long long poll_async_token_id;
  };

  struct gids_refcount_release_event_t {
    gids_refcount_release_event_t() : ready_cycle(0), slot(~0U) {}
    gids_refcount_release_event_t(unsigned long long ready, unsigned target_slot)
        : ready_cycle(ready), slot(target_slot) {}
    unsigned long long ready_cycle;
    unsigned slot;
  };

  struct gids_probe_event_t {
    gids_probe_event_t()
        : arrival_cycle(0),
          req(NULL),
          storage_page(0),
          queue_id(0),
          is_write(false),
          writeback(false),
          metadata_event(NULL),
          state_event(NULL),
          pre_acquired_slot(~0U),
          page_offset(0),
          bytes(0),
          control_dependencies(),
          next_probe_cycle(0),
          cache_retry_sleep_cycles(8),
          group_inst_uid(0),
          group_leader(false),
          group_wait(false),
          pin_hit(false) {}
    gids_probe_event_t(unsigned long long arrival, mem_fetch *request,
                       unsigned long long page, unsigned queue, bool write,
                       bool wb, unsigned long long offset,
                       unsigned long long request_bytes,
                       gids_control_event_t *metadata,
                       gids_control_event_t *state)
        : arrival_cycle(arrival),
          req(request),
          storage_page(page),
          queue_id(queue),
          is_write(write),
          writeback(wb),
          metadata_event(metadata),
          state_event(state),
          pre_acquired_slot(~0U),
          page_offset(offset),
          bytes(request_bytes),
          control_dependencies(),
          next_probe_cycle(0),
          cache_retry_sleep_cycles(8),
          group_inst_uid(0),
          group_leader(false),
          group_wait(false),
          pin_hit(false) {}
    unsigned long long arrival_cycle;
    mem_fetch *req;
    unsigned long long storage_page;
    unsigned queue_id;
    bool is_write;
    bool writeback;
    gids_control_event_t *metadata_event;
    gids_control_event_t *state_event;
    unsigned pre_acquired_slot;
    unsigned long long page_offset;
    unsigned long long bytes;
    std::vector<gids_control_event_t *> control_dependencies;
    unsigned long long next_probe_cycle;
    unsigned long long cache_retry_sleep_cycles;
    // GIDS_BAM_PROBE_GROUPING=warp_page: the group this sector belongs to
    // ((group_inst_uid, storage_page) in probe_groups; 0 = ungrouped).  The
    // leader publishes its dependency-ready cycle to the group; a follower
    // has no control dependencies and waits for the group's probe_ready.
    unsigned long long group_inst_uid;
    bool group_leader;
    bool group_wait;
    // GIDS_BAM_PAGE_PIN=1: the leader found the warp's pin on this page, so
    // no probe events (and, under GIDS_BAM_STAT_ATOMICS=1, no statistics
    // RMWs: BaM's bam_ptr never enters acquire_page for a pinned index).
    bool pin_hit;
  };

  struct gids_storage_issue_event_t {
    gids_storage_issue_event_t()
        : creation_sequence(0),
          dispatch_cycle(0),
          enqueue_cycle(0),
          arrival_cycle(0),
          req(NULL),
          storage_page(0),
          bytes(0),
          queue_id(0),
          worker_id(0),
          slot(0),
          sq_sequence(~0ULL),
          cid_id(~0U),
          defer_sq_issue(false),
          sq_ticket_issued(false),
          sq_commit_done(false),
          sq_allocate_cid(true),
          sq_cid_reserved(false),
          sq_retry_sleep_cycles(8),
          sq_defer_start_cycle(0),
          cq_poll_start_cycle(0),
          cq_poll_group_id(~0ULL),
          poll_owner(NULL),
          virtual_warp_key(0),
          is_write(false),
          direct_completion(false),
          swarmio_dispatch_fetch_done(false),
          second_read_completion(false),
          direct_producer(NULL),
          direct_virtual_index(~0U),
          direct_pending_accounted(false),
          ssd_submit_prepared(false),
          ssd_controller_waiting(false),
          ssd_request_start_cycle(0),
          ssd_arrival_cycle(0),
          next_scan_cycle(0),
          dependency_waiter_registered(false),
          dependency_pending_count(0),
          queued_for_dependency_wake(false),
          worker_waiter_registered(false),
          worker_waiter_id(~0U),
          enqueue_dirty_read_after_writeback(false),
          dirty_read_arrival_cycle(0),
          dirty_read_storage_page(0),
          dirty_read_queue_id(0),
          dirty_read_slot(0),
          ssd_service_request_id(0),
          ssd_service_ready_cycle(0) {}
    unsigned long long creation_sequence;
    unsigned long long dispatch_cycle;
    unsigned long long enqueue_cycle;
    unsigned long long arrival_cycle;
    mem_fetch *req;
    unsigned long long storage_page;
    unsigned long long bytes;
    unsigned queue_id;
    unsigned worker_id;
    unsigned slot;
    unsigned long long sq_sequence;
    unsigned cid_id;
    bool defer_sq_issue;
    bool sq_ticket_issued;
    bool sq_commit_done;
    bool sq_allocate_cid;
    bool sq_cid_reserved;
    unsigned long long sq_retry_sleep_cycles;
    unsigned long long sq_defer_start_cycle;
    unsigned long long cq_poll_start_cycle;
    unsigned long long cq_poll_group_id;
    mem_fetch *poll_owner;
    unsigned long long virtual_warp_key;
    bool is_write;
    bool direct_completion;
    bool swarmio_dispatch_fetch_done;
    bool second_read_completion;
    gids_direct_io_producer_event_t *direct_producer;
    unsigned direct_virtual_index;
    bool direct_pending_accounted;
    bool ssd_submit_prepared;
    bool ssd_controller_waiting;
    unsigned long long ssd_request_start_cycle;
    unsigned long long ssd_arrival_cycle;
    unsigned long long next_scan_cycle;
    bool dependency_waiter_registered;
    unsigned dependency_pending_count;
    bool queued_for_dependency_wake;
    bool worker_waiter_registered;
    unsigned worker_waiter_id;
    bool enqueue_dirty_read_after_writeback;
    unsigned long long dirty_read_arrival_cycle;
    unsigned long long dirty_read_storage_page;
    unsigned dirty_read_queue_id;
    unsigned dirty_read_slot;
    unsigned flush_slot = ~0U;  // see gids_storage_write_event_t::flush_slot
    // GIDS_STORAGE_SERVICE: the accepted request's id (0 = legacy path or
    // not yet accepted) and the service's predicted device-done cycle.
    unsigned long long ssd_service_request_id;
    unsigned long long ssd_service_ready_cycle;
    std::vector<gids_control_event_t *> control_dependencies;
  };

  struct gids_dirty_read_issue_event_t {
    gids_dirty_read_issue_event_t()
        : ready_cycle(0),
          arrival_cycle(0),
          storage_page(0),
          queue_id(0),
          slot(0),
          poll_owner(NULL),
          retry_sleep_cycles(8) {}
    unsigned long long ready_cycle;
    unsigned long long arrival_cycle;
    unsigned long long storage_page;
    unsigned queue_id;
    unsigned slot;
    mem_fetch *poll_owner;
    unsigned long long retry_sleep_cycles;
  };

  struct gids_fill_commit_event_t {
    gids_fill_commit_event_t() : release_cid(true) {}
    gids_fill_event_t fill;
    bool release_cid;
    std::vector<gids_control_event_t *> control_dependencies;
  };

  struct gids_storage_write_completion_event_t {
    gids_storage_write_completion_event_t()
        : creation_sequence(0),
          arrival_cycle(0),
          ready_cycle(0),
          req(NULL),
          poll_owner(NULL),
          storage_page(0),
          queue_id(0),
          worker_id(0),
          release_cid(true),
          cid_id(~0U),
          is_write(true),
          direct_producer(NULL),
          direct_virtual_index(~0U),
          virtual_warp_key(0),
          enqueue_dirty_read_after_writeback(false),
          dirty_read_arrival_cycle(0),
          dirty_read_storage_page(0),
          dirty_read_queue_id(0),
          dirty_read_slot(0),
          pending_dependencies(0),
          waiter_registered(false),
          queued_for_dependency_wake(false),
          registered_dependencies() {}
    unsigned long long creation_sequence;
    unsigned long long arrival_cycle;
    unsigned long long ready_cycle;
    mem_fetch *req;
    mem_fetch *poll_owner;
    unsigned long long storage_page;
    unsigned queue_id;
    unsigned worker_id;
    bool release_cid;
    unsigned cid_id;
    bool is_write;
    gids_direct_io_producer_event_t *direct_producer;
    unsigned direct_virtual_index;
    unsigned long long virtual_warp_key;
    bool enqueue_dirty_read_after_writeback;
    unsigned long long dirty_read_arrival_cycle;
    unsigned long long dirty_read_storage_page;
    unsigned dirty_read_queue_id;
    unsigned dirty_read_slot;
    unsigned flush_slot = ~0U;  // see gids_storage_write_event_t::flush_slot
    std::vector<gids_control_event_t *> control_dependencies;
    unsigned pending_dependencies;
    bool waiter_registered;
    bool queued_for_dependency_wake;
    std::vector<gids_control_event_t *> registered_dependencies;
  };

  template <typename Event>
  struct gids_creation_sequence_less_t {
    bool operator()(const Event *lhs, const Event *rhs) const {
      assert(lhs != NULL && rhs != NULL);
      assert(lhs->creation_sequence != 0 && rhs->creation_sequence != 0);
      return lhs->creation_sequence < rhs->creation_sequence;
    }
  };

  struct gids_replay_completion_event_t {
    gids_replay_completion_event_t()
        : arrival_cycle(0),
          ready_cycle(0),
          req(NULL),
          cache_slot_replay_completion(true) {}
    gids_replay_completion_event_t(unsigned long long arrival,
                                   unsigned long long ready,
                                   mem_fetch *request)
        : arrival_cycle(arrival),
          ready_cycle(ready),
          req(request),
          cache_slot_replay_completion(true) {}
    unsigned long long arrival_cycle;
    unsigned long long ready_cycle;
    mem_fetch *req;
    bool cache_slot_replay_completion;
    std::vector<gids_control_event_t *> control_dependencies;
  };

  struct gids_bam_queue_status_t {
    gids_bam_queue_status_t()
        : invalid(false), sq_full(false), cq_full(false), cid_full(false) {}
    bool any_full() const {
      return invalid || sq_full || cq_full || cid_full;
    }
    bool invalid;
    bool sq_full;
    bool cq_full;
    bool cid_full;
  };

  struct gids_direct_io_resource_status_t {
    gids_direct_io_resource_status_t()
        : storage_queue_full(false),
          bam_queue_full(false),
          worker_queue_full(false) {}
    bool any_full() const {
      return storage_queue_full || bam_queue_full || worker_queue_full;
    }
    bool storage_queue_full;
    bool bam_queue_full;
    bool worker_queue_full;
    gids_bam_queue_status_t bam_status;
  };

  struct gids_direct_io_pending_command_t {
    gids_direct_io_pending_command_t()
        : dispatch_cycle(0),
          storage_page(0),
          queue_id(0),
          worker_id(0),
          virtual_index(0),
          cq_poll_group_id(~0ULL),
          completion_request(NULL),
          virtual_warp_key(0),
          cid_id(~0U),
          control_deps() {}
    unsigned long long dispatch_cycle;
    unsigned long long storage_page;
    unsigned queue_id;
    unsigned worker_id;
    unsigned virtual_index;
    unsigned long long cq_poll_group_id;
    mem_fetch *completion_request;
    unsigned long long virtual_warp_key;
    unsigned cid_id;
    std::vector<gids_control_event_t *> control_deps;
  };

  struct gids_direct_io_producer_event_t {
    gids_direct_io_producer_event_t()
        : arrival_cycle(0),
          dispatch_cycle(0),
          req(NULL),
          storage_page(0),
          bytes(0),
          queue_id(0),
          worker_id(0),
          resident_producers(1),
          next_command(0),
          total_commands(0),
          inflight_commands(0),
          completed_commands(0),
          retry_sleep_cycles(8),
          cq_poll_group_id(~0ULL),
          is_write(false),
          drain_quiesced(false),
          completion_released(false),
          ready_queue_resident(false),
          dormant_refill_wait(false),
          dormant_resource_wait(false),
          dormant_worker_wait(false),
          dormant_refill_wait_start(0),
          resource_wait_queue_id(~0U),
          resource_wait_worker_id(~0U),
          refill_ready_cycle(0),
          refill_ready_slots(0) {}
    unsigned long long arrival_cycle;
    unsigned long long dispatch_cycle;
    mem_fetch *req;
    unsigned long long storage_page;
    unsigned long long bytes;
    unsigned queue_id;
    unsigned worker_id;
    unsigned resident_producers;
    unsigned next_command;
    unsigned total_commands;
    unsigned inflight_commands;
    unsigned completed_commands;
    unsigned long long retry_sleep_cycles;
    unsigned long long cq_poll_group_id;
    bool is_write;
    bool drain_quiesced;
    bool completion_released;
    bool ready_queue_resident;
    bool dormant_refill_wait;
    bool dormant_resource_wait;
    bool dormant_worker_wait;
    unsigned long long dormant_refill_wait_start;
    unsigned resource_wait_queue_id;
    unsigned resource_wait_worker_id;
    unsigned long long refill_ready_cycle;
    unsigned refill_ready_slots;
    std::vector<unsigned long long> virtual_dispatch_cycles;
    std::vector<unsigned long long> virtual_start_cycles;
    std::vector<unsigned long long> virtual_cq_poll_group_ids;
    std::vector<unsigned> virtual_commands_issued;
    std::vector<unsigned> virtual_total_commands_issued;
    std::vector<unsigned> virtual_inflight_commands;
    std::vector<unsigned char> virtual_poll_group_closed;
    std::vector<unsigned char> virtual_resident_completed;
    std::vector<unsigned> virtual_queue_ids;
    std::vector<unsigned> virtual_worker_ids;
    std::vector<unsigned long long> virtual_warp_cq_poll_group_ids;
    std::vector<unsigned> virtual_warp_commands_issued;
    std::vector<unsigned> virtual_warp_inflight_commands;
    std::vector<unsigned char> virtual_warp_poll_group_closed;
    std::vector<gids_direct_io_pending_command_t> pending_commands;
  };

  enum backend_kind_t {
    BACKEND_FIXED,
    BACKEND_ACCELSIM_NATIVE,
  };

  struct gids_storage_window_t {
    gids_storage_window_t()
        : base(0), size(0), storage_page_base(0) {}
    gids_storage_window_t(unsigned long long window_base,
                          unsigned long long window_size,
                          unsigned long long page_base)
        : base(window_base), size(window_size), storage_page_base(page_base) {}
    unsigned long long base;
    unsigned long long size;
    unsigned long long storage_page_base;
  };

  struct gids_transaction_t {
    gids_transaction_t()
        : id(0),
          arrival_cycle(0),
          storage_va(0),
          storage_page(0),
          byte_offset(0),
          cache_slot_addr(0),
          cache_slot(~0U),
          queue_id(0),
          sm_id(0),
          warp_id(0),
          lane_mask(0),
          resource_tracking_active(false),
          shader_resource_context_valid(false),
          warp_resource_key(0),
          cta_resource_key(0),
          cta_registers(0),
          cta_shared_bytes(0),
          scoreboard_resource_keys(),
          is_write(false),
          direct_io(false),
          legacy_l2_miss_bridge(false),
          original_mf(NULL),
          replay_token_created_cycle(0),
          replay_token_issue_cycle(0),
          replay_token_completed_cycle(0),
          replay_token_addr(0),
          replay_token_bytes(0),
          replay_chunks_expected(0),
          replay_chunks_completed(0),
          replay_token_pending(false),
          state(GIDS_TX_CREATED) {}
    unsigned long long id;
    unsigned long long arrival_cycle;
    unsigned long long storage_va;
    unsigned long long storage_page;
    unsigned long long byte_offset;
    unsigned long long cache_slot_addr;
    unsigned cache_slot;
    unsigned queue_id;
    unsigned sm_id;
    unsigned warp_id;
    unsigned lane_mask;
    bool resource_tracking_active;
    bool shader_resource_context_valid;
    unsigned long long warp_resource_key;
    unsigned long long cta_resource_key;
    unsigned cta_registers;
    unsigned cta_shared_bytes;
    std::vector<unsigned long long> scoreboard_resource_keys;
    bool is_write;
    bool direct_io;
    bool legacy_l2_miss_bridge;
    mem_fetch *original_mf;
    unsigned long long replay_token_created_cycle;
    unsigned long long replay_token_issue_cycle;
    unsigned long long replay_token_completed_cycle;
    unsigned long long replay_token_addr;
    unsigned long long replay_token_bytes;
    unsigned long long replay_chunks_expected;
    unsigned long long replay_chunks_completed;
    bool replay_token_pending;
    gids_transaction_state_t state;
    // GIDS_BAM_PAGE_PIN=1 under GIDS_BAM_PROBE_GROUPING=sector: the pin
    // instance (gids_bam_page_pin_t::generation) that covered each of this
    // request's chunks, as (storage page, generation) pairs recorded by
    // apply_gids_bam_page_pin and consumed by the chunk's completion
    // (take_gids_bam_pin_coverage).  The sector's transaction is its own
    // group of one: its release belongs to that pin instance, whether the
    // pin is still live or its release is pending on the sector.  Empty
    // under warp_page (the group carries pin_generation) and for requests
    // without a warp instruction.
    std::vector<std::pair<unsigned long long, unsigned long long> >
        pin_coverage;
  };

  struct gids_request_chunk_t {
    gids_request_chunk_t()
        : storage_page(0), page_offset(0), bytes(0), queue_id(0) {}
    gids_request_chunk_t(unsigned long long page, unsigned long long offset,
                         unsigned long long request_bytes, unsigned queue)
        : storage_page(page),
          page_offset(offset),
          bytes(request_bytes),
          queue_id(queue) {}
    unsigned long long storage_page;
    unsigned long long page_offset;
    unsigned long long bytes;
    unsigned queue_id;
  };

  unsigned long long now() const;
  void init_gids_global_cache_state();
  // GIDS_REGION_PLACEMENT=heap: partition 0 allocates the region once all
  // layout parameters are known; the other partitions reuse its address.
  void place_gids_region_in_heap();
  void init_gids_global_queue_state();
  bool owns_gids_global_cache() const;
  gids_global_queue_state_t &gids_queue_state();
  const gids_global_queue_state_t &gids_queue_state() const;
  std::vector<gids_cache_entry_t> &gids_cache_state();
  const std::vector<gids_cache_entry_t> &gids_cache_state() const;
  std::map<unsigned long long, unsigned> &gids_tag_to_slot_state();
  const std::map<unsigned long long, unsigned> &gids_tag_to_slot_state() const;
  unsigned &gids_clock_hand_state();
  unsigned long long next_gids_page_ticket();
  void set_gids_page_state(gids_cache_entry_t *entry,
                           gids_page_state_t state);
  bool gids_storage_page_source_addr(unsigned long long storage_page,
                                     unsigned long long *addr,
                                     unsigned long long *bytes) const;
  void copy_gids_storage_page_to_cache_slot(
      unsigned slot, unsigned long long storage_page) const;
  void acquire_gids_page_ref(unsigned slot);
  void release_gids_page_ref(unsigned slot);
  unsigned try_acquire_gids_probe_ref(unsigned long long storage_page);
  static unsigned env_u32(const char *name, unsigned default_value);
  static unsigned long long env_u64(const char *name,
                                    unsigned long long default_value);
  static bool env_bool(const char *name, bool default_value);
  static double env_double(const char *name, double default_value);
  static const char *env_str(const char *name, const char *default_value);
  void complete(mem_fetch *data);
  void drain_completed();
  void schedule_completed(mem_fetch *data, unsigned long long ready_cycle);
  unsigned long long begin_gids_transaction(mem_fetch *data,
                                            unsigned long long arrival_cycle,
                                            unsigned long long storage_page,
                                            unsigned queue_id,
                                            bool is_write, bool direct_io,
                                            unsigned long long replay_chunks_expected = 1,
                                            bool skip_match_page = false);
  void record_gids_cache_slot_replay(mem_fetch *data, unsigned slot,
                                     unsigned long long storage_page,
                                     unsigned long long page_offset,
                                     unsigned long long bytes,
                                     unsigned long long replay_cycle);
  void complete_gids_transaction(mem_fetch *data,
                                 unsigned long long ready_cycle);
  void begin_gids_resource_tracking(gids_transaction_t *tx);
  void complete_gids_resource_tracking(gids_transaction_t *tx,
                                       unsigned long long ready_cycle);
  bool complete_gids_replay_chunk(mem_fetch *data,
                                  unsigned long long ready_cycle,
                                  bool cache_slot_replay_completion = true);
  void record_gids_micro_op(gids_micro_op_kind_t kind, const mem_fetch *data,
                            unsigned long long count,
                            unsigned long long cycles,
                            unsigned long long memory_bytes,
                            bool atomic_op);
  unsigned long long issue_gids_micro_op(
      gids_micro_op_kind_t kind, const mem_fetch *data,
      unsigned long long cycle, unsigned long long count,
      unsigned long long memory_bytes, bool atomic_op);
  // GIDS_CONTROL_ISSUE_ACCOUNTING: book the issue slots issue_gids_micro_op
  // charged on its calendar (count micro-ops from issue_start, `schedulers`
  // per cycle, so ceil(count / schedulers) consecutive cycles) on shader
  // core sm_id through gpgpu_sim::gids_add_control_issue_debt; a micro-op
  // without an SM attribution is counted as unattributed instead.  Called
  // under both accounting modes (the core queues debt only under
  // steal_slots and counts it otherwise).
  void book_gids_control_issue_debt(bool sm_attributed, unsigned sm_id,
                                    unsigned long long issue_start,
                                    unsigned long long count,
                                    unsigned schedulers);
  unsigned long long gids_micro_op_phase_warp_key(
      unsigned long long virtual_warp_key, unsigned phase,
      unsigned virtual_index = ~0U) const;
  unsigned gids_replay_ldst_issue_slots() const;
  unsigned long long issue_gids_cache_slot_replay_ldst(
      const mem_fetch *data, unsigned long long cycle,
      unsigned long long bytes);
  // GIDS_BAM_NANOSLEEP_UNIT: BaM's `__nanosleep(ns)` ladder constants (8, 16,
  // ..., 256) as core cycles.  `cycles` (default) keeps the historical 1:1
  // reading; `ns` converts with the configured core clock,
  // ceil(ns * core_clock_hz / 1e9), so 8 ns is 16 cycles at 1980 MHz.
  unsigned long long gids_bam_nanosleep_cycles(unsigned long long ns) const;
  // One BaM lock spin (`while (word.load() != expected) { __nanosleep(ns);
  // ns *= 2 }`, nvm_parallel_queue.h): advances `cycle` through the ladder
  // until `lock_ready_cycle`.  With GIDS_BAM_LOCK_RETRY_READS=1 every failed
  // round also loads the lock word (`kind` at `lock_index` on `queue_id`) as
  // a control read; under local control memory the load's return joins the
  // round, under native it is traffic whose completion the caller may chain
  // through `retry_reads`.  Callers without a queue (queue_id ~0U) never emit
  // reads.
  unsigned long long apply_gids_bam_lock_spin(
      unsigned long long cycle, unsigned long long lock_ready_cycle,
      gids_control_event_kind_t kind, unsigned long long lock_bytes,
      unsigned queue_id, unsigned long long lock_index, const mem_fetch *data,
      std::vector<gids_control_event_t *> *retry_reads,
      unsigned long long *retries, unsigned long long *backoff_cycles,
      unsigned long long *max_backoff_cycles);
  unsigned long long apply_gids_bam_queue_lock_backoff(
      unsigned long long cycle, unsigned long long lock_ready_cycle,
      unsigned queue_id = ~0U, unsigned long long lock_index = 0,
      const mem_fetch *data = NULL,
      std::vector<gids_control_event_t *> *retry_reads = NULL);
  unsigned long long apply_gids_bam_cq_pos_lock_backoff(
      unsigned long long cycle, unsigned long long lock_ready_cycle,
      unsigned queue_id = ~0U, unsigned long long lock_index = 0,
      const mem_fetch *data = NULL,
      std::vector<gids_control_event_t *> *retry_reads = NULL);
  void record_gids_pcie_request(gids_pcie_event_kind_t kind,
                                unsigned long long bytes);
  gids_pcie_fabric_lane_t gids_pcie_fabric_lane(
      gids_pcie_event_kind_t kind) const;
  unsigned gids_pcie_fabric_lane_count(gids_pcie_fabric_lane_t lane) const;
  unsigned long long schedule_gids_pcie_fabric_ready(
      unsigned long long dispatch_cycle, gids_pcie_event_kind_t kind,
      unsigned long long bytes);

  bool is_gids_request(const mem_fetch *data) const;
  bool gids_request_storage_page(const mem_fetch *data,
                                 unsigned long long *storage_page) const;
  bool gids_request_storage_mapping(const mem_fetch *data,
                                    unsigned long long *storage_page,
                                    unsigned long long *page_offset) const;
  bool gids_addr_to_page(unsigned long long addr,
                         unsigned long long *storage_page) const;
  bool gids_addr_range_to_page(unsigned long long addr,
                               unsigned long long bytes,
                               unsigned long long *storage_page) const;
  bool gids_addr_range_to_mapping(unsigned long long addr,
                                  unsigned long long bytes,
                                  unsigned long long *storage_page,
                                  unsigned long long *page_offset) const;
  void reload_gids_storage_windows_if_needed() const;
  void prepopulate_gids_cache_from_windows() const;
  void record_gids_storage_window_access(const mem_fetch *data,
                                         bool matched);
  // Storage-queue choice for one page under GIDS_STORAGE_QUEUE_MAPPING.
  // page_hash (default) and storage_page: storage_page % total QPs;
  // ssd_data_mapping: the SSD holding the page under the data mapping, then
  // its local page index modulo that SSD's QPs; bam_smid: the same SSD, then
  // the originating SM id modulo that SSD's QPs (BaM page_cache.h:1341
  // `get_smid() % n_qps`).  `data` supplies the SM id (`sm_override` wins
  // when given, direct-io virtual warps); without either, or when the
  // mem_fetch has no SM (L2-generated write-backs carry sid -1), bam_smid
  // keeps the ssd_data_mapping page rule and counts
  // gids_queue_mapping_smid_fallbacks.  Default behaviour ignores `data`.
  unsigned gids_queue_for_page(unsigned long long storage_page,
                               const mem_fetch *data = NULL,
                               unsigned sm_override = ~0U) const;
  // SSD that holds `storage_page` under GIDS_STORAGE_DATA_MAPPING (striped:
  // page % SSDs; replicated: page / GIDS_STORAGE_PAGES_PER_SSD, or the striped
  // rule when that is 0) and the page index local to that SSD.
  unsigned gids_ssd_for_storage_page(unsigned long long storage_page,
                                     unsigned long long *local_page) const;
  unsigned gids_queue_count_for_ssd(unsigned ssd_id) const;
  unsigned gids_queue_base_for_ssd(unsigned ssd_id) const;
  unsigned gids_ssd_for_queue(unsigned queue_id) const;
  unsigned gids_direct_io_queue_for_request_peek(
      const mem_fetch *data, unsigned long long storage_page,
      unsigned sm_override = ~0U) const;
  unsigned gids_direct_io_sm_from_virtual_warp_key(
      const mem_fetch *data, unsigned long long virtual_warp_key) const;
  bool gids_direct_io_queue_binding_enabled() const;
  void advance_gids_direct_io_queue_ticket(const mem_fetch *data,
                                           unsigned sm_override = ~0U);
  void record_gids_direct_io_queue_selection(unsigned queue_id);
  unsigned gids_direct_io_queue_for_request(
      const mem_fetch *data, unsigned long long storage_page,
      unsigned sm_override = ~0U);
  unsigned gids_direct_io_commands_per_producer() const;
  unsigned gids_direct_io_producer_residency(unsigned active_lanes) const;
  unsigned gids_direct_io_virtual_warp_group_size() const;
  unsigned gids_direct_io_virtual_warp_group_index(
      unsigned virtual_index) const;
  unsigned long long gids_direct_io_virtual_warp_key(
      const mem_fetch *data, unsigned virtual_index) const;
  bool gids_direct_io_drain_quiesce_active() const;
  void add_gids_direct_io_pending_command(unsigned queue_id,
                                          unsigned worker_id);
  void remove_gids_direct_io_pending_command(unsigned queue_id,
                                             unsigned worker_id);
  unsigned long long gids_direct_io_pending_for_queue(
      unsigned queue_id) const;
  unsigned long long gids_direct_io_pending_for_worker(
      unsigned worker_id) const;
  unsigned gids_swarmio_service_unit_for_queue(unsigned queue_id) const;
  unsigned gids_swarmio_worker_for_queue(unsigned queue_id) const;
  unsigned gids_swarmio_service_unit_for_worker(unsigned worker_id) const;
  bool gids_storage_uses_swarmio_artifact() const;
  bool gids_storage_uses_per_device_model() const;
  void init_gids_ssd_array_model();
  // GIDS_STORAGE_DEVICE_OVERRIDES: per-device envelope fields (heterogeneous arrays).
  void apply_gids_storage_device_overrides(unsigned device_id,
                                           gids::ssd_device_config *device) const;
  // GIDS_STORAGE_SERVICE: a request the service has accepted whose
  // completion has not been popped yet.  The fill / write event legacy
  // creates at dispatch is created from this record when the completion
  // pops (complete_gids_storage_service_request); until then the record
  // stands in for it in que_length() and the cache-slot retry picker.  The
  // registry (request id -> record) is process-global like the SSD array,
  // owner = the partition that submitted.
  struct gids_storage_service_parked_t {
    gids_storage_service_parked_t()
        : owner(NULL),
          request_id(0),
          submit_cycle(0),
          ssd_ready_cycle(0),
          dispatch_cycle(0),
          ready_cycle(0),
          poll_start_cycle(0) {}
    gids_backend_t *owner;
    unsigned long long request_id;
    unsigned long long submit_cycle;
    // The service's predicted device-done cycle (the completion it pops
    // must convert back to exactly this cycle).
    unsigned long long ssd_ready_cycle;
    // finalize_gids_storage_request's arguments for the completion event.
    unsigned long long dispatch_cycle;
    unsigned long long ready_cycle;
    unsigned long long poll_start_cycle;
    gids_storage_issue_event_t event;
  };
  static std::map<unsigned long long, gids_storage_service_parked_t>
      s_gids_storage_service_parked;
  void init_gids_storage_service();
  bool submit_gids_storage_service_request(gids_storage_issue_event_t *event,
                                           unsigned long long *ready_cycle);
  void cycle_gids_storage_service();
  void complete_gids_storage_service_request(
      const gids_storage_service_parked_t &parked,
      const gids::gids_storage_completion_t &completion);
  void park_gids_storage_service_request(
      const gids_storage_issue_event_t &event,
      unsigned long long dispatch_cycle, unsigned long long ready_cycle,
      unsigned long long poll_start_cycle);
  unsigned long long gids_storage_service_core_clock_hz() const;
  bool gids_storage_queue_full(unsigned queue_id) const;
  bool gids_bam_queue_full(unsigned queue_id, bool require_free_cid = true,
                           gids_bam_queue_status_t *status_out = NULL) const;
  unsigned long long schedule_gids_bam_queue_resource_wait_ready(
      unsigned long long dispatch_cycle, unsigned queue_id,
      unsigned long long wait_cycles, const mem_fetch *data,
      const gids_bam_queue_status_t &status);
  bool gids_completion_cq_full(unsigned queue_id) const;
  bool gids_swarmio_worker_queue_full(unsigned queue_id) const;
  bool gids_swarmio_commit_queue_full(unsigned worker_id) const;
  unsigned long long gids_swarmio_commit_queue_next_release(
      unsigned worker_id) const;
  void account_gids_swarmio_commit_queue_wait(
      unsigned worker_id, unsigned long long cycle,
      unsigned long long *ready_cycle);
  bool gids_dram_cache_queue_full() const;
  bool gids_dram_cache_uses_native() const;
  bool gids_control_uses_native() const;
  unsigned long long gids_cache_addr(unsigned slot,
                                     unsigned long long page_offset) const;
  unsigned long long gids_control_addr(gids_control_event_kind_t kind,
                                       unsigned queue_id,
                                       unsigned long long index) const;
  unsigned long long gids_control_region_span(
      gids_control_event_kind_t kind) const;
  unsigned long long gids_control_region_per_queue_span(
      gids_control_event_kind_t kind) const;
  unsigned long long gids_control_region_base(
      gids_control_event_kind_t kind) const;
  const char *gids_control_addr_layout_name() const;
  unsigned long long gids_sq_in_ticket_offset() const;
  unsigned long long gids_sq_ticket_slot_offset(
      unsigned long long sq_sequence) const;
  unsigned long long gids_sq_tail_mark_offset(
      unsigned long long sq_sequence) const;
  unsigned long long gids_queue_tail_lock_offset() const;
  unsigned long long gids_queue_head_lock_offset() const;
  unsigned long long gids_cid_ticket_offset() const;
  unsigned long long gids_cid_state_offset(unsigned cid_id) const;
  unsigned long long gids_page_offset(unsigned long long addr) const;
  bool gids_request_spans_cache_page(const mem_fetch *data,
                                     unsigned long long *offset,
                                     unsigned long long *bytes,
                                     unsigned long long *page_remaining) const;
  std::vector<gids_request_chunk_t> gids_request_chunks(
      const mem_fetch *data) const;
  bool gids_has_evictable_slot() const;
  unsigned long long next_gids_cache_slot_retry_cycle() const;
  bool select_gids_slot(unsigned long long storage_page, unsigned *slot,
                        bool *dirty_victim,
                        unsigned long long *victim_page);
  void reserve_gids_bam_sq(unsigned queue_id);
  void reserve_gids_bam_cid(unsigned queue_id);
  void account_gids_global_queue_occupancy(unsigned long long cycle);
  unsigned allocate_gids_bam_cid_slot(unsigned queue_id,
                                      unsigned long long *attempts);
  void release_gids_bam_cid_slot(unsigned queue_id, unsigned cid_id);
  void reserve_gids_bam_queue(unsigned queue_id, bool allocate_cid = true);
  void reserve_gids_storage(unsigned queue_id, unsigned worker_id,
                            bool allocate_cid = true);
  void release_gids_swarmio_worker(unsigned worker_id);
  void release_gids_storage(unsigned queue_id, unsigned worker_id);
  // GIDS_BAM_PUBLISH_EVENTS=1 miss-path metadata publishes (see
  // gids_bam_publish_event_t): one control memory event on the path the probe
  // uses (sidecar analytical / native HBM).  Returns the sidecar ready cycle,
  // or dispatch_cycle with the created native event in *created_event.
  unsigned long long schedule_gids_bam_publish_ready(
      unsigned long long dispatch_cycle, gids_control_event_kind_t event_kind,
      unsigned long long bytes, unsigned long long index, unsigned queue_id,
      const mem_fetch *data, gids_control_event_t *issue_after_event = NULL,
      gids_control_event_t **created_event = NULL);
  unsigned long long schedule_gids_bam_busy_publish_ready(
      unsigned long long dispatch_cycle, unsigned long long storage_page,
      unsigned queue_id, const mem_fetch *data);
  void schedule_gids_bam_fill_publish(const gids_fill_event_t &event);
  void finish_gids_bam_publish(gids_bam_publish_event_t *publish,
                               unsigned long long visible_cycle);
  void notify_gids_bam_publish_ready(gids_control_event_t *event);
  void cycle_gids_bam_publishes();
  // GIDS_BAM_STAT_ATOMICS=1 statistics RMWs (see gids_bam_stat_word_t): one
  // 8-byte BAM_EXTRA_READS write on the probe's control path.  Returns the
  // sidecar ready cycle, or dispatch_cycle with the created native event in
  // *created_event; callers ignore both for fire-and-forget words.
  unsigned long long schedule_gids_bam_stat_atomic_ready(
      unsigned long long dispatch_cycle, gids_bam_stat_word_t word,
      unsigned long long storage_page, unsigned queue_id,
      const mem_fetch *data, gids_control_event_t **created_event = NULL);
  // Byte index of `word` inside the BAM_EXTRA_READS region: 0 for the
  // ctrl_counter, 64 * (1 + window) + 8 * (word - ACCESS_CNT) for a range
  // counter of the storage window holding `storage_page`.
  unsigned long long gids_bam_stat_word_index(
      gids_bam_stat_word_t word, unsigned long long storage_page) const;
  // Position of the storage window covering `storage_page` in the loaded
  // window table (BaM's range id); 0 without windows or when none covers it.
  unsigned long long gids_storage_window_index_for_page(
      unsigned long long storage_page) const;
  // BaM `ctrl_counter->fetch_add(1)`: returns the old value and advances the
  // device-wide counter (gids_global_cache_state_t::ctrl_counter_next).
  unsigned long long gids_bam_ctrl_counter_fetch_add();
  // GIDS_BAM_CTRL_ROUND_ROBIN=1: the queue a page fill takes when
  // `ticket % n_ctrls` names its controller.  Under
  // GIDS_STORAGE_QUEUE_MAPPING=bam_smid the queue is recomputed from the
  // requester's SM inside the chosen SSD's group (`sm id % that SSD's
  // n_qps`, BaM page_cache.h:1341 after :1152), so an unbalanced queue split
  // never wraps the home SSD's local index; without a resolvable SM (no
  // request, sid -1) and under the page rules the local index `queue_id`
  // had in its own SSD's group is kept.
  unsigned gids_bam_ctrl_round_robin_queue(unsigned queue_id,
                                           unsigned long long ticket,
                                           const mem_fetch *data = NULL) const;
  // Number of controllers BaM's `% n_ctrls` sees: the active SSDs, never more
  // than the queue pairs.
  unsigned gids_bam_ctrl_count() const;
  // Whether a native control event is one of the knob's statistics RMWs
  // (a BAM_EXTRA_READS write while GIDS_BAM_STAT_ATOMICS=1).
  bool gids_control_is_bam_stat_atomic(const gids_control_event_t *event) const;
  // The miss path's ctrl_counter `fetch_add` (replicated data only): advances
  // the counter, records the round-robin choice, and under
  // GIDS_BAM_STAT_ATOMICS emits the RMW whose return the command build waits
  // for (call inside the storage issue's dependency capture).  Returns the
  // cycle the build may start.
  unsigned long long apply_gids_bam_ctrl_counter(unsigned long long cycle,
                                                 unsigned long long storage_page,
                                                 unsigned queue_id,
                                                 const mem_fetch *data);
  // The miss path's `read_io_cnt.fetch_add(1)`, fire-and-forget (call after
  // the capture is closed).
  void apply_gids_bam_read_io_count(unsigned long long cycle,
                                    unsigned long long storage_page,
                                    unsigned queue_id, const mem_fetch *data);
  // Whether the member resolving its probe (hit, BUSY wait or miss commit)
  // books the group's acquire_page outcome: BaM increments access_cnt and
  // then hit_cnt or miss_cnt (+ read_io_cnt, ctrl_counter) once per
  // (warp instruction, page) group -- the master's one acquire_page -- so
  // under GIDS_BAM_PROBE_GROUPING=warp_page only the first member of the
  // group to resolve (normally the leader) books them and every later
  // member is counted in m_gids_bam_stat_atomic_skipped_follower.  Under
  // `sector` grouping every sector is its own group and always books.
  // False whenever GIDS_BAM_STAT_ATOMICS is off.
  bool claim_gids_bam_stat_outcome(const mem_fetch *data,
                                   unsigned long long storage_page);
  unsigned long long schedule_gids_control_dependency_ready(
      unsigned long long dispatch_cycle, unsigned long long bytes,
      gids_control_event_kind_t event_kind, bool is_write, unsigned queue_id,
      unsigned long long index,
      std::vector<gids_control_event_t *> *dependencies,
      const mem_fetch *data = NULL);
  unsigned long long schedule_gids_bam_cache_probe_ready(
      unsigned long long dispatch_cycle, mem_fetch *data,
      unsigned long long storage_page, unsigned queue_id,
      bool is_write,
      std::vector<gids_control_event_t *> *dependencies,
      const gids_bam_probe_group_t *group = NULL);
  unsigned long long schedule_gids_bam_refcount_release_ready(
      unsigned long long dispatch_cycle, unsigned long long storage_page,
      unsigned queue_id, const mem_fetch *data = NULL,
      std::vector<gids_control_event_t *> *dependencies = NULL,
      unsigned release_slot_override = ~0U);
  // GIDS_BAM_PROBE_GROUPING / GIDS_BAM_PAGE_PIN (gids_bam_probe_group_t,
  // gids_bam_page_pin_t).  The lookups return NULL when the knob is off or
  // the request carries no warp instruction (L2 write-backs).
  static unsigned long long gids_bam_probe_group_inst_uid(
      const mem_fetch *data);
  // Whether the request was issued by a warp instruction (dynamic
  // instruction uid, SM and hardware warp all known): the guard both the
  // grouping and the pin use.  False for L1_WRBK_ACC / L2_WRBK_ACC
  // write-backs (sid/wid -1, no instruction) and for NULL.
  static bool gids_bam_request_has_warp(const mem_fetch *data);
  // Size of one probe-group member: the unit the L2 hands to the backend
  // (its sector when the L2 is sectored, its line otherwise; the request's
  // own size when no L2 configuration is attached).
  unsigned long long gids_bam_probe_group_member_bytes(
      const mem_fetch *data) const;
  gids_bam_probe_group_t *find_gids_bam_probe_group(
      unsigned long long inst_uid, unsigned long long storage_page);
  gids_bam_probe_group_t *create_gids_bam_probe_group(
      mem_fetch *data, unsigned long long inst_uid,
      unsigned long long storage_page, unsigned long long arrival_cycle);
  void join_gids_bam_probe_group(gids_bam_probe_group_t *group,
                                 unsigned long long arrival_cycle);
  void account_gids_bam_probe_group_lanes(
      gids_bam_probe_group_t *group, unsigned long long lane_mask,
      unsigned long long request_bytes);
  void gids_bam_probe_group_eq_mask(mem_fetch *data,
                                    unsigned long long storage_page,
                                    unsigned long long *lane_mask,
                                    unsigned *expected_sectors) const;
  void retire_gids_bam_probe_group_if_done(unsigned long long inst_uid,
                                           unsigned long long storage_page);
  unsigned long long schedule_gids_bam_group_refcount_release_ready(
      unsigned long long dispatch_cycle, unsigned long long storage_page,
      unsigned queue_id, mem_fetch *data,
      std::vector<gids_control_event_t *> *dependencies,
      unsigned release_slot);
  gids_bam_page_pin_t *find_gids_bam_page_pin(const mem_fetch *data);
  bool gids_bam_page_pin_covers(const mem_fetch *data,
                                unsigned long long storage_page);
  bool apply_gids_bam_page_pin(unsigned long long dispatch_cycle,
                               mem_fetch *data, unsigned long long storage_page,
                               unsigned queue_id,
                               gids_bam_probe_group_t *group);
  void take_gids_bam_page_pin_ref(const mem_fetch *data,
                                  unsigned long long storage_page,
                                  unsigned slot);
  unsigned long long schedule_gids_bam_page_pin_release_ready(
      unsigned long long dispatch_cycle, gids_bam_page_pin_t *pin,
      const mem_fetch *data);
  // The pin's REF_RELEASE at a page switch or the warp's exit: emitted now
  // when no group the pin covered has outstanding members (under `sector`
  // grouping: no covered sector transaction is still completing), otherwise
  // deferred to the last completing member (gids_bam_pending_pin_release_t)
  // so one REF_ACQUIRE never gets two REF_RELEASEs.  Returns true when the
  // release was deferred.
  bool release_or_defer_gids_bam_page_pin(unsigned long long dispatch_cycle,
                                          gids_bam_page_pin_t *pin,
                                          const mem_fetch *data);
  // GIDS_BAM_PROBE_GROUPING=sector: record on the request's transaction
  // that `pin` covered its chunk on `storage_page` (the sector is a group
  // of one) and count it outstanding on the pin; the chunk's completion
  // takes the record back (returning the pin generation, 0 when none) and
  // settles it against the live pin or the pending release of that
  // generation.
  void record_gids_bam_pin_coverage(const mem_fetch *data,
                                    unsigned long long storage_page,
                                    gids_bam_page_pin_t *pin);
  unsigned long long take_gids_bam_pin_coverage(const mem_fetch *data,
                                                unsigned long long storage_page);
  unsigned long long schedule_gids_bam_pending_pin_release_ready(
      unsigned long long dispatch_cycle, gids_bam_pending_pin_release_t *pending,
      mem_fetch *data,
      std::vector<gids_control_event_t *> *dependencies);
  unsigned long long schedule_gids_bam_busy_poll_ready(
      unsigned long long dispatch_cycle, unsigned long long storage_page,
      unsigned queue_id, const mem_fetch *data = NULL);
  // GIDS_BUSY_POLL_MODEL=repeat chain (see gids_bam_busy_poll_event_t).
  void register_gids_bam_busy_poller(
      gids_cache_entry_t *entry, unsigned slot, unsigned long long arrival_cycle,
      unsigned long long metadata_ready, unsigned long long storage_page,
      unsigned queue_id, mem_fetch *data, bool is_write,
      unsigned long long page_offset, unsigned long long request_bytes,
      unsigned long long busy_wait_cycles, bool stat_hit = false);
  void issue_gids_bam_busy_poll_round(gids_bam_busy_poll_event_t *poller,
                                      unsigned long long poll_cycle);
  void finish_gids_bam_busy_poll_read(gids_bam_busy_poll_event_t *poller,
                                      unsigned long long read_ready_cycle);
  void schedule_gids_bam_busy_poll_wake(gids_bam_busy_poll_event_t *poller,
                                        unsigned long long wake_cycle);
  void notify_gids_bam_busy_poll_read_ready(gids_control_event_t *event);
  void cycle_gids_bam_busy_polls();
  unsigned long long schedule_gids_bam_queue_admission_wait_ready(
      unsigned long long dispatch_cycle, unsigned queue_id,
      unsigned long long wait_cycles, const mem_fetch *data = NULL);
  unsigned long long schedule_gids_bam_sq_ticket_turn_wait_ready(
      unsigned long long dispatch_cycle, unsigned queue_id,
      unsigned long long wait_cycles, const mem_fetch *data = NULL,
      unsigned long long sq_sequence = ~0ULL);
  unsigned long long schedule_gids_bam_replacement_ready(
      unsigned long long dispatch_cycle, unsigned queue_id,
      unsigned long long slot_attempts, unsigned long long slot_failures,
      unsigned long long replacement_scans, bool dirty_victim,
      const mem_fetch *data = NULL, unsigned selected_slot = 0);
  unsigned long long apply_gids_bam_nvm_command_build(
      unsigned queue_id, unsigned slot, unsigned long long cycle,
      bool is_write, bool include_prp = true, const mem_fetch *data = NULL);
  unsigned long long apply_gids_bam_cid_allocate(unsigned queue_id,
                                                 unsigned long long cycle,
                                                 const mem_fetch *data = NULL,
                                                 unsigned *cid_id = NULL);
  unsigned long long apply_gids_bam_cid_release(unsigned queue_id,
                                                unsigned long long cycle,
                                                unsigned long long releases,
                                                const mem_fetch *data = NULL,
                                                unsigned cid_id = ~0U,
                                                const std::vector<
                                                    gids_control_event_t *> *
                                                    issue_after_events = NULL,
                                                unsigned long long
                                                    poll_async_token_id = 0,
                                                gids_control_event_t **
                                                    created_event_out = NULL);
  unsigned long long apply_gids_bam_second_read_pc_queue(
      unsigned queue_id, unsigned long long cycle,
      const mem_fetch *data = NULL);
  unsigned long long apply_gids_bam_second_read_command_update(
      unsigned queue_id, unsigned long long cycle,
      const mem_fetch *data = NULL);
  unsigned long long apply_gids_sq_ticket_fetch(
      unsigned queue_id, unsigned long long cycle,
      const mem_fetch *data = NULL,
      unsigned long long *sq_sequence = NULL);
  bool gids_sq_ticket_turn_ready(unsigned queue_id,
                                 unsigned long long sq_sequence) const;
  unsigned long long apply_gids_sq_commit(unsigned queue_id,
                                          unsigned long long cycle,
                                          unsigned long long sq_sequence,
                                          const mem_fetch *data = NULL,
                                          bool allocate_cid = true);
  unsigned long long apply_gids_sq_issue(unsigned queue_id,
                                         unsigned long long cycle,
                                         const mem_fetch *data = NULL,
                                         unsigned long long *sq_sequence = NULL,
                                         bool allocate_cid = true);
  bool issue_gids_deferred_sq(gids_storage_issue_event_t *event);
  unsigned long long apply_gids_swarmio_dispatch_fetch(
      unsigned queue_id, unsigned long long cycle,
      std::vector<gids_control_event_t *> *dependencies = NULL);
  unsigned long long apply_gids_swarmio_worker_dma(
      unsigned worker_id, unsigned long long cycle,
      unsigned long long bytes);
  bool apply_gids_swarmio_commit(unsigned queue_id, unsigned worker_id,
                                 unsigned long long cycle,
                                 unsigned long long *ready_cycle);
  void account_gids_cq_precompletion_polling(
      unsigned long long poll_start_cycle, unsigned long long cqe_visible_cycle);
  unsigned long long apply_gids_completion_protocol(
      unsigned queue_id, unsigned long long cycle, bool release_cid = true,
      const mem_fetch *data = NULL,
      unsigned long long sq_sequence = ~0ULL,
      unsigned long long poll_start_cycle = 0,
      unsigned long long cq_poll_group_id = ~0ULL,
      unsigned cid_id = ~0U);
  void release_gids_completion_queue_resources(
      unsigned queue_id, unsigned long long sq_entries_to_release,
      unsigned long long cq_entries_to_release,
      unsigned long long cid_entries_to_release, bool release_cid,
      bool sq_head_target_valid = false,
      unsigned long long sq_head_target = ~0ULL, unsigned cid_id = ~0U);
  double gids_storage_effective_target_miops() const;
  void push_gids(mem_fetch *data);
  void push_gids_direct_io(mem_fetch *data, unsigned long long arrival_cycle,
                           unsigned long long dispatch_cycle,
                           unsigned long long storage_page, unsigned queue_id,
                           bool is_write);
  unsigned long long allocate_gids_direct_poll_group(
      unsigned long long open_cycle);
  void record_gids_direct_poll_group_command(unsigned long long group_id);
  void record_gids_direct_poll_group_barrier(unsigned long long group_id,
                                             unsigned long long barrier_cycle);
  void start_gids_direct_poll_group_release_wait(
      unsigned long long group_id, unsigned long long start_cycle);
  void finish_gids_direct_poll_group_release_wait(
      unsigned long long group_id, unsigned long long ready_cycle);
  void wake_gids_direct_poll_group_waiters(unsigned long long group_id,
                                           unsigned long long ready_cycle);
  void close_gids_direct_poll_group(unsigned long long group_id,
                                    unsigned long long close_cycle);
  void record_gids_direct_poll_token_stage(
      unsigned long long begin_cycle, unsigned long long end_cycle,
      unsigned long long &cycles, unsigned long long &max_cycles);
  void complete_gids_direct_poll_token_release(
      unsigned long long release_wait_start_cycle,
      unsigned long long ready_cycle);
  bool process_gids_cache_probe(mem_fetch *data,
                                unsigned long long arrival_cycle,
                                unsigned long long metadata_ready,
                                unsigned long long storage_page,
                                unsigned queue_id, bool is_write,
                                bool writeback,
                                unsigned long long page_offset,
                                unsigned long long request_bytes,
                                unsigned *pre_acquired_slot,
                                unsigned long long *retry_cycle,
                                unsigned long long queue_retry_sleep_cycles,
                                bool pin_hit = false);
  void cycle_gids_cache_probes();
  void enqueue_gids_direct_io_producer(
      gids_direct_io_producer_event_t *event, bool push_front);
  std::deque<gids_direct_io_producer_event_t *>::iterator
  erase_gids_direct_io_producer(
      std::deque<gids_direct_io_producer_event_t *>::iterator it);
  void cycle_gids_direct_io_producers();
  void cycle_gids_storage_issues();
  void cycle_gids_dirty_read_issues();
  void cycle_gids_fill_commits();
  void cycle_gids_storage_write_completions();
  void cycle_gids_replay_completions();
  void cycle_gids_cq_poll_waits();
  void register_gids_cq_poll_waiter(gids_cq_poll_wait_event_t *waiter,
                                    gids_control_event_t *dependency);
  void unregister_gids_cq_poll_waiter(gids_cq_poll_wait_event_t *waiter);
  void schedule_gids_cq_poll_wait_event(gids_cq_poll_wait_event_t *waiter);
  void unregister_gids_cq_poll_wait_timed(gids_cq_poll_wait_event_t *waiter);
  void promote_gids_cq_poll_wait_timed_events(
      unsigned long long current_cycle);
  bool notify_gids_cq_poll_dependency_ready(gids_control_event_t *event);
  void cycle_gids_cq_releases();
  void schedule_gids_cq_release_event(gids_cq_release_event_t *event);
  void unregister_gids_cq_release_timed(gids_cq_release_event_t *event);
  void promote_gids_cq_release_timed_events(unsigned long long current_cycle);
  void register_gids_cq_release_waiters(gids_cq_release_event_t *event);
  void unregister_gids_cq_release_waiters(gids_cq_release_event_t *event);
  bool notify_gids_cq_release_dependency_ready(gids_control_event_t *event);
  void register_gids_storage_write_completion_waiters(
      gids_storage_write_completion_event_t *event);
  void unregister_gids_storage_write_completion_waiters(
      gids_storage_write_completion_event_t *event);
  bool notify_gids_storage_write_completion_dependency_ready(
      gids_control_event_t *event);
  void cycle_gids_swarmio_commit_queues();
  void cycle_gids_storage_writes();
  void cycle_gids_fills();
  void cycle_gids_control_memory();
  void register_gids_storage_issue_waiters(gids_storage_issue_event_t *event);
  void unregister_gids_storage_issue_waiters(gids_storage_issue_event_t *event);
  bool notify_gids_storage_issue_dependency_ready(
      gids_control_event_t *event);
  void cycle_gids_refcount_releases();
  void cycle_gids_dram_cache();
  void sample_gids_direct_io_queue_pressure();
  bool issue_gids_control_native(gids_control_event_t *event);
  bool issue_gids_dram_cache_native(gids_dram_cache_event_t *event);
  bool finish_gids_dram_cache_event(gids_dram_cache_event_t *event);
  bool finish_gids_dirty_writeback_read(gids_dram_cache_event_t *event);
  void finish_gids_fill(gids_fill_event_t &event);
  gids_dram_cache_event_t *enqueue_gids_dram_cache_event(
      unsigned long long dispatch_cycle,
      gids_dram_cache_event_kind_t event_kind, mem_fetch *request,
      unsigned target_slot, unsigned long long storage_page,
      unsigned long long addr, unsigned long long bytes, bool is_write);
  gids_control_event_t *enqueue_gids_control_event(
      unsigned long long dispatch_cycle, unsigned long long addr,
      unsigned long long bytes, gids_control_event_kind_t event_kind,
      bool is_write, const mem_fetch *data = NULL,
      gids_control_event_t *issue_after_event = NULL);
  bool gids_control_admission_available() const;
  bool gids_control_pre_admission_ready(
      const gids_control_event_t *event,
      unsigned long long current_cycle) const;
  void arm_gids_control_pre_admission(gids_control_event_t *event,
                                      unsigned long long current_cycle);
  void queue_gids_control_for_admission(gids_control_event_t *event,
                                        unsigned long long ready_cycle);
  void wake_gids_control_pre_admission_timed(
      unsigned long long current_cycle);
  void remove_gids_control_pre_admission(gids_control_event_t *event);
  void admit_gids_control_event(gids_control_event_t *event,
                                unsigned long long admission_cycle,
                                bool from_wait_queue);
  void promote_gids_control_admission_waiters(
      unsigned long long admission_cycle);
  void release_gids_control_admission(gids_control_event_t *event,
                                      unsigned long long release_cycle);
  gids_control_event_t *schedule_gids_control_memory_event(
      unsigned long long dispatch_cycle, unsigned long long bytes,
      gids_control_event_kind_t event_kind, bool is_write, unsigned queue_id,
      unsigned long long index, const mem_fetch *data = NULL,
      gids_control_event_t *issue_after_event = NULL);
  void attach_gids_control_issue_dependency(
      gids_control_event_t *event, gids_control_event_t *dependency);
  void mark_gids_poll_async_stage(gids_control_event_t *event,
                                  unsigned long long token_id,
                                  gids_poll_async_stage_t stage);
  void attach_gids_poll_async_stage_dependency(
      gids_control_event_t *event, gids_control_event_t *dependency,
      unsigned long long token_id, gids_poll_async_stage_t stage);
  bool register_gids_control_issue_waiter(gids_control_event_t *event);
  void unregister_gids_control_issue_waiter(gids_control_event_t *event);
  bool notify_gids_control_issue_dependency_ready(
      gids_control_event_t *dependency);
  void release_gids_control_issue_dependencies(gids_control_event_t *event);
  void retain_gids_control_event(gids_control_event_t *event);
  void release_gids_control_event_ref(gids_control_event_t *event,
                                      bool *released_any = NULL);
  void retire_gids_control_event(gids_control_event_t *event);
  void block_gids_control_event_until(gids_control_event_t *event,
                                      unsigned long long wake_cycle,
                                      bool warp_blocked = true);
  void wake_gids_control_blocked_events(unsigned long long current_cycle);
  void enqueue_gids_cq_poll_wait(unsigned long long poll_start_cycle,
                                 gids_control_event_t *cqe_write_event,
                                 unsigned queue_id,
                                 const mem_fetch *poll_owner,
                                 unsigned long long poll_index,
                                 unsigned long long cq_sequence,
                                 unsigned long long target_cycle = 0,
                                 unsigned long long poll_async_token_id = 0);
  void mark_gids_cq_entry_visible(unsigned queue_id,
                                  unsigned long long cq_sequence);
  unsigned long long gids_cq_failed_scan_entries(unsigned queue_id) const;
  unsigned long long gids_cq_poll_status_bytes() const;
  unsigned long long gids_cq_poll_status_offset() const;
  gids_control_capture_cursor_t begin_gids_control_dependency_capture() const;
  std::vector<gids_control_event_t *> finish_gids_control_dependency_capture(
      const gids_control_capture_cursor_t &begin);
  bool gids_control_dependencies_ready(
      const std::vector<gids_control_event_t *> &dependencies,
      unsigned long long *ready_cycle) const;
  void release_gids_control_dependencies(
      std::vector<gids_control_event_t *> *dependencies);
  void release_gids_control_dependencies_by_kind(
      std::vector<gids_control_event_t *> *dependencies,
      gids_control_event_kind_t kind);
  void enqueue_gids_storage_issue(
      unsigned long long dispatch_cycle, unsigned long long arrival_cycle,
      mem_fetch *request, unsigned long long storage_page,
      unsigned long long bytes, unsigned queue_id, unsigned worker_id,
      unsigned slot, bool is_write, bool direct_completion,
      unsigned long long sq_sequence,
      const std::vector<gids_control_event_t *> &dependencies,
      bool enqueue_dirty_read_after_writeback = false,
      unsigned long long dirty_read_arrival_cycle = 0,
      unsigned long long dirty_read_storage_page = 0,
      unsigned dirty_read_queue_id = 0, unsigned dirty_read_slot = 0,
      bool force_deferred = false, bool second_read_completion = false,
      mem_fetch *poll_owner = NULL, bool defer_sq_issue = false,
      bool sq_allocate_cid = true,
      unsigned long long cq_poll_start_cycle = 0,
      unsigned long long cq_poll_group_id = ~0ULL,
      gids_direct_io_producer_event_t *direct_producer = NULL,
      unsigned long long virtual_warp_key = 0,
      bool direct_pending_accounted = false,
      unsigned direct_virtual_index = ~0U, unsigned cid_id = ~0U,
      unsigned flush_slot = ~0U);
  bool issue_gids_storage_request(gids_storage_issue_event_t *event);
  void park_gids_storage_issue_worker_waiter(
      gids_storage_issue_event_t *event, unsigned worker_id);
  void unregister_gids_storage_issue_worker_waiter(
      gids_storage_issue_event_t *event);
  unsigned long long wake_gids_storage_issue_worker_waiters(
      unsigned worker_id, unsigned long long wake_count,
      unsigned long long ready_cycle);
  gids_direct_io_resource_status_t direct_io_command_resource_status(
      unsigned queue_id, unsigned worker_id, bool account_full = true) const;
  bool issue_gids_direct_io_producer(
      gids_direct_io_producer_event_t *event);
  void park_gids_direct_io_resource_waiter(
      gids_direct_io_producer_event_t *event, unsigned queue_id);
  void wake_gids_direct_io_resource_waiters(
      unsigned queue_id, unsigned long long wake_count,
      unsigned long long ready_cycle);
  void park_gids_direct_io_worker_waiter(
      gids_direct_io_producer_event_t *event, unsigned worker_id);
  void wake_gids_direct_io_worker_waiters(
      unsigned worker_id, unsigned long long wake_count,
      unsigned long long ready_cycle);
  void complete_gids_direct_io_producer_command(
      gids_direct_io_producer_event_t *event,
      unsigned long long ready_cycle, unsigned direct_virtual_index = ~0U);
  bool issue_gids_dirty_read_after_writeback(
      gids_dirty_read_issue_event_t *event);
  void enqueue_gids_fill_commit(
      const gids_fill_event_t &fill, bool release_cid,
      const std::vector<gids_control_event_t *> &dependencies);
  bool finish_gids_fill_commit(gids_fill_commit_event_t *event);
  void record_gids_storage_completion_cycle(unsigned long long cycle,
                                            bool direct_io_completion);
  void enqueue_gids_storage_write_completion(
      unsigned long long arrival_cycle, unsigned long long ready_cycle,
      mem_fetch *request, unsigned long long storage_page, unsigned queue_id,
      unsigned worker_id, bool release_cid,
      bool is_write,
      const std::vector<gids_control_event_t *> &dependencies,
      bool enqueue_dirty_read_after_writeback = false,
      unsigned long long dirty_read_arrival_cycle = 0,
      unsigned long long dirty_read_storage_page = 0,
      unsigned dirty_read_queue_id = 0, unsigned dirty_read_slot = 0,
      mem_fetch *poll_owner = NULL,
      gids_direct_io_producer_event_t *direct_producer = NULL,
      unsigned long long virtual_warp_key = 0,
      unsigned direct_virtual_index = ~0U, unsigned cid_id = ~0U,
      unsigned flush_slot = ~0U);
  bool finish_gids_storage_write_completion(
      gids_storage_write_completion_event_t *event);
  void enqueue_gids_replay_completion(
      unsigned long long arrival_cycle, unsigned long long ready_cycle,
      mem_fetch *request,
      const std::vector<gids_control_event_t *> &dependencies,
      bool cache_slot_replay_completion = true);
  bool finish_gids_replay_completion(gids_replay_completion_event_t *event);
  unsigned long long schedule_gids_dram_cache_ready(
      unsigned long long dispatch_cycle, unsigned long long bytes,
      bool is_write);
  void schedule_gids_dram_cache_hit(mem_fetch *data,
                                    unsigned long long arrival_cycle,
                                    unsigned long long dispatch_cycle,
                                    unsigned long long storage_page,
                                    unsigned long long page_offset,
                                    unsigned long long bytes, bool is_write,
                                    bool ref_already_acquired = false);
  void schedule_gids_cache_slot_replay(mem_fetch *data, unsigned slot,
                                       unsigned long long storage_page,
                                       unsigned long long arrival_cycle,
                                       unsigned long long dispatch_cycle,
                                       unsigned long long page_offset,
                                       unsigned long long bytes,
                                       bool is_write, bool cache_hit,
                                       bool ref_already_acquired = false);
  void schedule_gids_dram_cache_fill(const gids_fill_event_t &event,
                                     unsigned long long dispatch_cycle);
  unsigned long long invalidate_gids_cache_slot_l2_range(
      unsigned long long addr, unsigned long long bytes, unsigned tpc = 0);
  unsigned long long gids_request_bytes(const mem_fetch *data) const;
  unsigned long long gids_storage_bytes_for_request(
      const mem_fetch *data) const;
  unsigned long long schedule_gids_storage_ready(
      unsigned long long dispatch_cycle, unsigned queue_id,
      unsigned long long storage_page, unsigned long long bytes,
      bool is_write, unsigned *worker_id);
  unsigned long long prepare_gids_per_device_ssd_dispatch(
      unsigned long long dispatch_cycle, unsigned long long bytes,
      bool is_write);
  bool try_schedule_gids_per_device_ssd(
      gids_storage_issue_event_t *event,
      unsigned long long *ready_cycle);
  bool finalize_gids_storage_request(gids_storage_issue_event_t *event,
                                     unsigned long long dispatch_cycle,
                                     unsigned long long ready_cycle,
                                     unsigned worker_id);
  // The two halves of finalize_gids_storage_request: everything legacy does
  // at dispatch (I/O trace, debug reorder, CQ poll wait, write-back latency)
  // and the fill / write / direct completion event insertion, which the
  // GIDS_STORAGE_SERVICE path defers to the completion pop.
  void prepare_gids_storage_completion(gids_storage_issue_event_t *event,
                                       unsigned long long dispatch_cycle,
                                       unsigned long long *ready_cycle,
                                       unsigned worker_id,
                                       unsigned long long *poll_start_cycle);
  void insert_gids_storage_completion_event(
      const gids_storage_issue_event_t &event,
      unsigned long long dispatch_cycle, unsigned long long ready_cycle,
      unsigned long long poll_start_cycle);
  // The per-device SSD path's accounting of one accepted command (controller
  // wait, unit / service / latency / queue statistics, rate-limit delay, the
  // PCIe read-data DMA, the storage latency record) shared by the legacy
  // inline path and the GIDS_STORAGE_SERVICE path; returns the completion
  // cycle finalize_gids_storage_request receives.
  unsigned long long account_gids_per_device_ssd_result(
      gids_storage_issue_event_t *event, unsigned long long bytes,
      unsigned long long iops_units, unsigned long long service_cycles,
      unsigned long long sampled_latency_cycles,
      unsigned long long queue_delay_cycles,
      unsigned long long ssd_ready_cycle);
  unsigned long long gids_storage_sched_delay(bool is_write) const;
  unsigned long long gids_storage_min_delay(bool is_write,
                                            unsigned long long sched_delay)
      const;
  void record_gids_storage_latency(unsigned long long latency);
  void record_gids_stall(unsigned long long arrival_cycle,
                         unsigned long long ready_cycle);
  unsigned long long schedule_gids_cache_metadata_ready(
      unsigned long long dispatch_cycle, unsigned long long bytes);
  unsigned long long schedule_gids_control_memory_ready(
      unsigned long long dispatch_cycle, unsigned long long bytes,
      gids_control_event_kind_t event_kind, bool is_write, unsigned queue_id,
      unsigned long long index, const mem_fetch *data = NULL,
      gids_control_event_t *issue_after_event = NULL,
      gids_control_event_t **created_event = NULL);
  unsigned long long gids_warp_key_for_request(const mem_fetch *data) const;
  unsigned long long schedule_gids_logical_access_ready(
      unsigned long long dispatch_cycle, const mem_fetch *data);

  unsigned m_partition_id;
  const memory_config *m_config;
  memory_stats_t *m_stats;
  memory_partition_unit *m_memory_partition_unit;
  gpgpu_sim *m_gpu;

  backend_kind_t m_backend_kind;
  unsigned m_fixed_latency;
  unsigned m_queue_limit;
  fifo_pipeline<mem_fetch> *m_returnq;
  std::deque<pending_req_t> m_pending;
  std::deque<completed_req_t> m_completed;

  unsigned long long m_num_pushes;
  unsigned long long m_num_reads;
  unsigned long long m_num_writes;
  unsigned long long m_num_writebacks;
  unsigned long long m_num_returns;
  unsigned long long m_num_read_returns;
  unsigned long long m_num_write_returns;
  unsigned long long m_num_rejected;
  unsigned long long m_num_rejected_inflight;
  unsigned long long m_num_rejected_native;
  mutable unsigned long long m_num_backend_full;
  unsigned long long m_num_native_accepted_reads;
  unsigned long long m_num_native_accepted_writes;
  unsigned long long m_num_native_completed_reads;
  unsigned long long m_num_native_completed_writes;

  bool m_gids_enabled;
  bool m_gids_storage_api_explicit;
  mutable std::uint64_t m_gids_storage_api_generation;
  bool m_gids_control_host_optimization;
  bool m_gids_range_all;
  unsigned long long m_gids_storage_base;
  unsigned long long m_gids_storage_size;
  std::string m_gids_storage_window_file;
  bool m_gids_storage_window_strict;
  unsigned long long m_gids_storage_window_reload_cycles;
  bool m_gids_storage_window_fallback_legacy;
  bool m_gids_cache_prepopulate_windows;
  mutable unsigned long long m_gids_storage_window_next_reload_cycle;
  mutable long long m_gids_storage_window_mtime;
  mutable long long m_gids_storage_window_size_on_disk;
  mutable bool m_gids_storage_window_loaded_once;
  mutable bool m_gids_cache_prepopulate_done;
  mutable std::vector<gids_storage_window_t> m_gids_storage_windows;
  mutable unsigned long long m_gids_storage_window_bytes;
  mutable unsigned long long m_gids_storage_window_matched_accesses;
  mutable unsigned long long m_gids_storage_window_unmatched_accesses;
  mutable unsigned long long m_gids_storage_window_reloads;
  mutable unsigned long long m_gids_storage_window_malformed_lines;
  unsigned long long m_gids_cache_page_size;
  unsigned long long m_gids_storage_block_size;
  unsigned long long m_gids_cache_pages;
  unsigned m_gids_num_queues;
  unsigned m_gids_active_ssds;
  unsigned m_gids_queue_pairs_per_ssd;
  unsigned long long m_gids_storage_pages_per_ssd;
  std::string m_gids_storage_queue_mapping;
  std::string m_gids_storage_data_mapping;
  // bam_smid accounting: gids_queue_for_page() calls resolved from an SM id
  // (admission checks, chunking and replay each call it, so this exceeds the
  // request count), calls that fell back to the page rule for lack of one,
  // and the per-queue histogram of request chunks admitted by push_gids()
  // (first 64 queues) printed as gids_backend[N]_queue_requests_by_queue.
  // The counters are mutable because gids_queue_for_page() is const.
  mutable unsigned long long m_gids_queue_mapping_smid_choices;
  mutable unsigned long long m_gids_queue_mapping_smid_fallbacks;
  std::vector<unsigned long long> m_gids_queue_requests_by_queue;
  // GIDS_BAM_PROBE_GROUPING (sector | warp_page) and GIDS_BAM_PAGE_PIN
  // (0 | 1); see gids_bam_probe_group_t / gids_bam_page_pin_t.
  std::string m_gids_bam_probe_grouping;
  bool m_gids_bam_probe_group_warp_page;
  bool m_gids_bam_page_pin;
  // GIDS_SM_MAX_OUTSTANDING as resolved by sm_max_outstanding(); kept as a
  // member so the constructor's knob echo and print() read one value.  The
  // counters themselves live per shader core in shader_core_stats
  // (gids_sm_*), reduced device-wide for the evidence line.
  unsigned m_gids_sm_max_outstanding;
  // GIDS_STORAGE_CALL_MODEL as resolved by storage_call_blocking(); the
  // counters live per shader core in shader_core_stats (gids_storage_*),
  // reduced device-wide for the evidence line.
  bool m_gids_storage_call_blocking;
  // GIDS_BAM_EXTRA_REGS_PER_THREAD / GIDS_BAM_EXTRA_SHMEM_PER_CTA as
  // resolved by bam_extra_regs_per_thread() / bam_extra_shmem_per_cta();
  // the per-kernel records live in gpgpu_sim (gids_kernel_resource_totals),
  // echoed device-wide on every partition's evidence line.
  unsigned m_gids_bam_extra_regs_per_thread;
  unsigned m_gids_bam_extra_shmem_per_cta;
  // GIDS_CONTROL_ISSUE_ACCOUNTING as resolved by control_issue_steal_slots();
  // the per-core debt queues and counters live in the shader cores /
  // shader_core_stats (gids_control_issue_*), reduced device-wide for the
  // evidence line.  This partition's own share: micro-op issue slots it
  // booked on shader cores and those it could not attribute to an SM.
  bool m_gids_control_issue_steal_slots;
  unsigned long long m_gids_control_issue_debt_booked;
  unsigned long long m_gids_control_issue_debt_unattributed;
  // GIDS_STORAGE_SERVICE as resolved by storage_service_kind(); this
  // partition's share of the service traffic: accepted submissions,
  // admission refusals (controller queue full, retried like legacy),
  // completions popped, records parked now / at most, completions that
  // became visible between two backend cycles (popped late by that many
  // cycles; the fill keeps its predicted cycle) and predictions the popped
  // completion contradicted (always 0: a mismatch aborts).
  gids_storage_service_kind_t m_gids_storage_service_kind;
  unsigned long long m_gids_storage_service_submitted;
  unsigned long long m_gids_storage_service_refused;
  unsigned long long m_gids_storage_service_completed;
  unsigned long long m_gids_storage_service_parked;
  unsigned long long m_gids_storage_service_parked_max;
  unsigned long long m_gids_storage_service_late_visibility;
  unsigned long long m_gids_storage_service_late_visibility_cycles;
  unsigned long long m_gids_storage_service_prediction_mismatches;
  unsigned m_gids_storage_queue_depth;
  unsigned long long m_gids_storage_latency;
  double m_gids_storage_target_miops;
  unsigned m_gids_storage_target_partitions;
  unsigned m_gids_storage_sched_instances;
  unsigned long long m_gids_storage_target_unit_bytes;
  gids_storage_backend_model_t m_gids_storage_backend_model;
  gids_storage_atomic_policy_t m_gids_storage_atomic_policy;
  // true when GIDS_STORAGE_ATOMIC_POLICY was set in the environment, false
  // when the policy is the GIDS_STORAGE_API_MODE-dependent default.
  bool m_gids_storage_atomic_policy_from_env;
  unsigned long long m_gids_storage_atomic_diverts;
  std::string m_gids_storage_device_model;
  unsigned m_gids_storage_controllers_per_ssd;
  unsigned m_gids_storage_controller_queue_depth;
  double m_gids_storage_read_target_miops;
  double m_gids_storage_write_target_miops;
  double m_gids_storage_read_miops_per_ssd;
  double m_gids_storage_write_miops_per_ssd;
  double m_gids_storage_shared_bandwidth_gbps;
  double m_gids_storage_read_bandwidth_gbps;
  double m_gids_storage_write_bandwidth_gbps;
  double m_gids_storage_shared_bandwidth_gbps_per_ssd;
  double m_gids_storage_read_bandwidth_gbps_per_ssd;
  double m_gids_storage_write_bandwidth_gbps_per_ssd;
  unsigned long long m_gids_storage_read_latency;
  unsigned long long m_gids_storage_write_latency;
  unsigned long long m_gids_storage_read_jitter_cycles;
  unsigned long long m_gids_storage_write_jitter_cycles;
  unsigned long long m_gids_storage_read_tail_extra_cycles;
  unsigned long long m_gids_storage_write_tail_extra_cycles;
  unsigned m_gids_storage_read_tail_probability_ppm;
  unsigned m_gids_storage_write_tail_probability_ppm;
  unsigned long long m_gids_storage_tail_seed;
  unsigned long long m_gids_swarmio_io_unit_bytes;
  unsigned long long m_gids_swarmio_read_min_latency;
  unsigned long long m_gids_swarmio_write_min_latency;
  unsigned long long m_gids_swarmio_read_sched_cycles;
  unsigned long long m_gids_swarmio_write_sched_cycles;
  unsigned m_gids_swarmio_num_service_units;
  unsigned m_gids_swarmio_workers_per_service_unit;
  unsigned m_gids_swarmio_max_fetch_sqes;
  unsigned m_gids_swarmio_worker_queue_size;
  unsigned m_gids_swarmio_commit_queue_size;
  unsigned m_gids_swarmio_dma_batch_size;
  unsigned m_gids_swarmio_dma_descs_per_worker;
  unsigned long long m_gids_swarmio_worker_dma_issue_cycles;
  unsigned long long m_gids_swarmio_commit_cycles;
  bool m_gids_swarmio_aggregated_timing;
  double m_gids_swarmio_dsa_peak_miops;
  unsigned m_gids_swarmio_service_units_per_dsa;
  double m_gids_swarmio_sustained_efficiency;
  double m_gids_swarmio_nonagg_timing_cap_miops;
  unsigned long long m_gids_hit_latency;
  unsigned long long m_gids_miss_issue_latency;
  unsigned long long m_gids_busy_wait_latency;
  unsigned long long m_gids_fill_latency;
  unsigned long long m_gids_metadata_latency;
  unsigned long long m_gids_metadata_bytes;
  unsigned long long m_gids_metadata_bw_bytes_per_cycle;
  unsigned long long m_gids_metadata_next_ready;
  gids_control_path_t m_gids_control_path;
  // Additive v2 controls: legacy defaults preserve the frozen calibration path.
  bool m_gids_native_l2_replay = false;
  bool m_gids_control_shared_addresses = false;
  // GIDS_CONTROL_HIERARCHY=native_l2_icnt (M4 anchor follow-up): GPU-side
  // control word accesses of events that belong to a warp travel through the
  // requesting cluster's ICNT and the owning L2 slice (hot metadata resident in
  // L2) instead of the direct-to-DRAM sidecar; partition-side control events
  // (no requesting warp) keep the sidecar and are counted as fallbacks.
  bool m_gids_native_l2_control = false;
  unsigned long long m_gids_control_l2_children = 0;
  unsigned long long m_gids_control_l2_rejections = 0;
  unsigned long long m_gids_control_l2_sidecar_fallbacks = 0;
  bool m_gids_metadata_atomic_serialization = false;
  // Keep historical defaults, but allow traffic-preserving gate ablations.
  std::string m_gids_metadata_atomic_traffic = "legacy";
  bool m_gids_metadata_atomic_two_phase = false;
  unsigned long long m_gids_metadata_atomic_two_phase_events = 0;
  // GIDS_METADATA_ATOMIC_UNIT_CYCLES (M4 anchor knob): 0 keeps the historical
  // exclusive hold of a same-word RMW for its whole read+write round trip;
  // N > 0 models an L2-slice atomic unit that serves one same-word RMW every
  // N cycles -- the gate is released N cycles after acquisition while the
  // requester still waits for its own response.  Calibrated against the BaM
  // artifact cache-hot row (gids/docs/bam_artifact_calibration.md).
  unsigned m_gids_metadata_atomic_unit_cycles = 0;
  // GIDS_METADATA_ATOMIC_GATE_BYTES: 0 = exact word (historical), else the
  // aligned block that one RMW gate entry covers.
  unsigned m_gids_metadata_atomic_gate_bytes = 0;
  unsigned long long gids_atomic_gate_key(unsigned long long addr) const {
    return m_gids_metadata_atomic_gate_bytes
               ? addr & ~static_cast<unsigned long long>(m_gids_metadata_atomic_gate_bytes - 1)
               : addr;
  }
  std::multimap<unsigned long long, gids_control_event_t *> m_gids_atomic_unit_release_calendar;
  unsigned long long m_gids_atomic_unit_releases = 0;
  // GIDS_METADATA_ATOMIC_UNIT_HANDOFF: `partition` (historical) frees the RMW
  // gate inside the owner partition's own control cycle, so the next acquirer
  // is whichever partition scans after it in the same simulated cycle -- at
  // unit 1 a same-word stream then drains at ~2 cycles per RMW and the
  // partition index decides who waits.  `fifo` runs the timed releases in a
  // pre-pass before any partition's control cycle and hands the gate to the
  // oldest waiter in arrival order, so unit N is exactly N cycles per
  // same-word RMW independent of the SM / partition count.
  bool m_gids_metadata_atomic_unit_fifo = false;
  // GIDS_METADATA_ATOMIC_SINGLE_PHASE: under the serialization gate an atomic
  // control word is historically two native chunks (read phase, then write
  // phase after the read response), i.e. two L2-slice accesses and two round
  // trips per RMW.  1 issues it as one write-type child: the L2 slice performs
  // the RMW in place, as the hardware's L2 atomic units do (one slice access
  // per same-line atomic, ~1 per cycle -- the artifact's cache Itr1 bound).
  bool m_gids_metadata_atomic_single_phase = false;
  unsigned long long m_gids_atomic_fifo_handoffs = 0;
  unsigned long long m_gids_atomic_fifo_enqueues = 0;
  void release_gids_atomic_unit_holds(unsigned long long current_cycle);
  const void *release_gids_atomic_gate(gids_control_event_t *event);
  void cancel_gids_atomic_unit_release(gids_control_event_t *event);
  bool m_gids_control_response_wakeup = false;
  bool m_gids_control_response_dormant = false;
  unsigned long long m_gids_control_response_virtual_next_cycle = 0;
  unsigned long long m_gids_control_response_last_quiet_cycle = ~0ULL;
  unsigned long long m_gids_control_response_cohort_sleeps = 0;
  unsigned long long m_gids_control_response_cohort_wakeups = 0;
  unsigned long long m_gids_control_response_quiet_cycles = 0;
  unsigned long long m_gids_control_response_event_checks_avoided = 0;
  unsigned long long m_gids_atomic_contended_events = 0;
  unsigned long long m_gids_atomic_wait_cycles = 0;
  void notify_gids_control_response_ready();
  void trace_gids_control(const gids_control_event_t *event, const char *stage,
                          unsigned long long cycle, bool terminal = false);
  unsigned long long m_gids_trace_active_io_id = 0;
  void trace_gids_io(unsigned long long id, const char *stage,
                     unsigned long long cycle, unsigned long long related = 0,
                     unsigned long long detail = 0, bool terminal = false);
  bool m_gids_dma_before_cq = false;
  bool m_gids_native_replay_config_validated = false;
  unsigned m_gids_control_layout_reserve_depth = 0;
  unsigned long long m_gids_dma_cq_gate_checks = 0;
  unsigned long long m_gids_dma_cq_gate_wait_cycles = 0;
  unsigned long long m_gids_dma_cq_gate_events = 0;
  unsigned long long m_gids_dma_cq_ordering_violations = 0;
  unsigned long long m_gids_atomic_read_phases = 0;
  unsigned long long m_gids_atomic_completed_write_phases = 0;
  unsigned long long m_gids_atomic_ordering_violations = 0;
  unsigned long long gids_control_layout_fingerprint() const;
  gids::v2::traffic_ledger m_gids_traffic[5];
  unsigned long long m_gids_atomic_acquires = 0;
  unsigned long long m_gids_atomic_releases = 0;
  unsigned long long m_gids_atomic_contentions = 0;
  unsigned long long m_gids_dma_visibility_started = 0;
  unsigned long long m_gids_dma_visibility_completed = 0;
  unsigned long long m_gids_dma_visibility_published = 0;
  std::map<unsigned long long, unsigned long long> m_gids_dma_visibility_ready;
  unsigned long long m_gids_active_dma_visibility_token = 0;
  std::vector<unsigned> m_gids_v2_slot_probes;
  unsigned gids_control_traffic_origin(gids_control_event_kind_t kind) const;
  bool gids_control_is_atomic(const gids_control_event_t *event) const;
  gids_control_addr_layout_t m_gids_control_addr_layout;
  unsigned long long m_gids_control_base;
  unsigned long long m_gids_control_latency;
  unsigned long long m_gids_control_bw_bytes_per_cycle;
  unsigned m_gids_control_queue_depth;
  unsigned m_gids_control_native_req_bytes;
  unsigned m_gids_control_buffer_alignment;
  unsigned long long m_gids_control_next_ready;
  unsigned long long m_gids_sq_entry_bytes;
  unsigned long long m_gids_cq_entry_bytes;
  unsigned long long m_gids_doorbell_bytes;
  unsigned long long m_gids_bam_prp_entry_bytes;
  unsigned long long m_gids_bam_cmd_header_bytes;
  unsigned long long m_gids_bam_cmd_data_ptr_bytes;
  unsigned long long m_gids_bam_cmd_rw_blks_bytes;
  bool m_gids_bam_prp2_enabled;
  bool m_gids_bam_io_consistency_second_read;
  unsigned m_gids_bam_warp_size;
  unsigned long long m_gids_bam_tlb_entry_bytes;
  unsigned long long m_gids_bam_refcount_bytes;
  unsigned long long m_gids_bam_page_state_bytes;
  unsigned long long m_gids_bam_slot_state_bytes;
  unsigned long long m_gids_bam_slot_lock_bytes;
  unsigned long long m_gids_bam_warp_group_bytes;
  unsigned long long m_gids_bam_queue_ticket_bytes;
  unsigned long long m_gids_bam_queue_lock_bytes;
  gids_cache_replacement_policy_t m_gids_cache_replacement_policy;
  unsigned m_gids_clock_hand;
  unsigned long long m_gids_page_ticket_next;
  unsigned long long m_gids_logical_access_latency;
  unsigned long long m_gids_logical_access_unit_bytes;
  unsigned long long m_gids_logical_access_bw_bytes_per_cycle;
  unsigned long long m_gids_logical_access_next_ready;
  unsigned long long m_gids_dram_cache_latency;
  unsigned long long m_gids_dram_cache_bw_bytes_per_cycle;
  unsigned m_gids_dram_cache_queue_depth;
  unsigned long long m_gids_dram_cache_next_ready;
  gids_dram_cache_path_t m_gids_dram_cache_path;
  unsigned long long m_gids_dram_cache_base;
  unsigned m_gids_dram_cache_native_req_bytes;
  bool m_gids_write_allocate;
  bool m_gids_direct_io_mode;
  unsigned long long m_gids_direct_io_request_bytes;
  bool m_gids_direct_io_early_shader_release;
  unsigned m_gids_direct_io_async_depth;
  unsigned m_gids_direct_io_producer_commands;
  unsigned m_gids_direct_io_producer_residency;
  bool m_gids_direct_io_batch_poll;
  bool m_gids_direct_io_eager_sq;
  std::string m_gids_direct_io_poll_group_policy;
  std::string m_gids_direct_io_queue_policy;
  std::string m_gids_direct_io_drain_mode;
  bool m_gids_poll_async_explicit_stages;
  bool m_gids_debug_reorder_completions;
  std::string m_gids_intercept_path;
  std::string m_gids_completion_path;
  std::string m_gids_micro_op_stream_policy;
  unsigned long long m_gids_virtual_warp_key_override;
  unsigned long long m_gids_micro_op_warp_key_override;
  unsigned m_gids_sq_depth;
  unsigned m_gids_cq_depth;
  unsigned m_gids_cid_count;
  unsigned long long m_gids_sq_doorbell_cycles;
  unsigned long long m_gids_cq_doorbell_cycles;
  unsigned long long m_gids_cq_poll_cycles;
  unsigned m_gids_cq_scan_depth;
  unsigned long long m_gids_pcie_fabric_bytes_per_cycle;
  unsigned long long m_gids_pcie_fabric_base_cycles;
  unsigned m_gids_pcie_fabric_g2d_lanes;
  unsigned m_gids_pcie_fabric_d2g_lanes;
  unsigned m_gids_pcie_fabric_mmio_lanes;

  static gids_global_cache_state_t *s_gids_global_cache;
  static gids_global_queue_state_t *s_gids_global_queue;
  static std::vector<unsigned long long> s_gids_micro_op_sm_next_ready;
  static std::unordered_map<unsigned long long, unsigned long long>
      s_gids_micro_op_warp_next_ready;
  static std::unordered_map<unsigned long long, gids_micro_op_kind_t>
      s_gids_micro_op_warp_last_kind;
  static std::vector<unsigned long long> s_gids_replay_ldst_sm_cycle;
  static std::vector<unsigned> s_gids_replay_ldst_sm_slots_used;
  static std::unordered_map<unsigned long long, unsigned long long>
      s_gids_replay_ldst_warp_next_ready;
  static std::unordered_map<unsigned long long, unsigned long long>
      s_gids_control_warp_next_dispatch;
  static std::vector<std::vector<unsigned long long> >
      s_gids_pcie_fabric_next_ready;
  static std::vector<std::vector<std::map<
      unsigned long long, unsigned long long> > >
      s_gids_pcie_fabric_busy_intervals;
  static std::vector<unsigned long long> s_gids_storage_sched_next_ready;
  static unsigned s_gids_storage_next_sched_instance;
  static unsigned long long s_gids_direct_io_queue_ticket;
  static unsigned long long s_gids_direct_io_controller_ticket;
  static std::vector<unsigned long long>
      s_gids_direct_io_controller_queue_tickets;
  static unsigned long long s_gids_global_sq_total_occupancy;
  static unsigned long long s_gids_global_cq_total_occupancy;
  static unsigned long long s_gids_global_cid_total_occupancy;
  static unsigned long long s_gids_global_sq_occupancy_max;
  static unsigned long long s_gids_global_cq_occupancy_max;
  static unsigned long long s_gids_global_cid_occupancy_max;
  static unsigned long long s_gids_global_sq_total_occupancy_max;
  static unsigned long long s_gids_global_cq_total_occupancy_max;
  static unsigned long long s_gids_global_cid_total_occupancy_max;
  static std::map<
      unsigned,
      std::deque<std::pair<gids_backend_t *,
                           gids_direct_io_producer_event_t *> > >
      s_gids_direct_io_resource_waiters;
  static std::map<
      unsigned,
      std::deque<std::pair<gids_backend_t *,
                           gids_direct_io_producer_event_t *> > >
      s_gids_direct_io_worker_waiters;
  static std::map<
      unsigned,
      std::deque<std::pair<gids_backend_t *,
                           gids_storage_issue_event_t *> > >
      s_gids_storage_issue_worker_waiters;
  gids_global_cache_state_t *m_gids_global_cache;
  unsigned long long m_gids_next_dependency_event_sequence;
  std::vector<gids_cache_entry_t> m_gids_cache;
  std::map<unsigned long long, unsigned> m_gids_tag_to_slot;
  std::multimap<unsigned long long, gids_fill_event_t> m_gids_fills;
  std::multimap<unsigned long long, gids_storage_write_event_t>
      m_gids_storage_writes;
  std::list<gids_cq_release_event_t *> m_gids_cq_releases;
  std::map<gids_cq_release_event_t *,
           std::list<gids_cq_release_event_t *>::iterator>
      m_gids_cq_release_iters;
  std::set<gids_cq_release_event_t *,
           gids_creation_sequence_less_t<gids_cq_release_event_t> >
      m_gids_cq_release_ready_events;
  std::multimap<unsigned long long, gids_cq_release_event_t *>
      m_gids_cq_release_timed_events;
  std::map<gids_cq_release_event_t *,
           std::multimap<unsigned long long,
                         gids_cq_release_event_t *>::iterator>
      m_gids_cq_release_timed_iters;
  std::deque<gids_probe_event_t *> m_gids_probe_events;
  std::list<gids_storage_issue_event_t *> m_gids_storage_issue_events;
  std::map<gids_storage_issue_event_t *,
           std::list<gids_storage_issue_event_t *>::iterator>
      m_gids_storage_issue_iters;
  std::deque<gids_direct_io_producer_event_t *>
      m_gids_direct_io_producer_events;
  unsigned long long m_gids_next_direct_batch_poll_group;
  std::map<unsigned long long, unsigned long long>
      m_gids_direct_batch_poll_next_cycle;
  std::map<unsigned long long, unsigned long long>
      m_gids_direct_batch_poll_barrier_cycle;
  std::map<unsigned long long, unsigned long long>
      m_gids_direct_batch_poll_cq_scan_charged_entries;
  std::map<unsigned long long, unsigned long long>
      m_gids_direct_poll_group_open_cycle;
  std::map<unsigned long long, unsigned long long>
      m_gids_direct_poll_group_recorded_barrier_cycle;
  std::map<unsigned long long, unsigned long long>
      m_gids_direct_poll_group_release_wait_start;
  std::map<unsigned long long, unsigned long long>
      m_gids_direct_poll_group_command_count;
  std::map<unsigned long long, std::deque<gids_fill_event_t> >
      m_gids_direct_poll_group_waiting_fills;
  std::map<unsigned long long, std::deque<gids_storage_write_event_t> >
      m_gids_direct_poll_group_waiting_storage_writes;
  unsigned long long m_gids_direct_poll_group_waiters;
  std::deque<gids_dirty_read_issue_event_t *> m_gids_dirty_read_issue_events;
  std::deque<gids_fill_commit_event_t *> m_gids_fill_commit_events;
  std::list<gids_storage_write_completion_event_t *>
      m_gids_storage_write_completion_events;
  std::map<gids_storage_write_completion_event_t *,
           std::list<gids_storage_write_completion_event_t *>::iterator>
      m_gids_storage_write_completion_iters;
  std::set<gids_storage_write_completion_event_t *,
           gids_creation_sequence_less_t<
               gids_storage_write_completion_event_t> >
      m_gids_storage_write_completion_ready_events;
  std::deque<gids_replay_completion_event_t *>
      m_gids_replay_completion_events;
  std::deque<gids_dram_cache_event_t *> m_gids_dram_cache_events;
  std::deque<gids_dram_cache_event_t *> m_gids_dram_cache_deferred_events;
  bool m_gids_dram_cache_iterating;
  std::deque<gids_control_event_t *> m_gids_control_events;
  std::list<gids_control_event_t *> m_gids_control_pre_admission_events;
  std::map<gids_control_event_t *,
           std::list<gids_control_event_t *>::iterator>
      m_gids_control_pre_admission_iters;
  std::multimap<unsigned long long, gids_control_event_t *>
      m_gids_control_pre_admission_timed_events;
  std::map<gids_control_event_t *,
           std::multimap<unsigned long long,
                         gids_control_event_t *>::iterator>
      m_gids_control_pre_admission_timed_iters;
  std::set<gids_control_event_t *,
           gids_creation_sequence_less_t<gids_control_event_t> >
      m_gids_control_admission_wait_events;
  std::map<unsigned long long, gids_control_event_t *>
      m_gids_control_events_by_creation;
  gids_cycle_queue<gids_control_event_t *> m_gids_control_blocked_events;
  std::list<gids_control_event_t *> m_gids_control_native_wait_events;
  std::map<gids_control_event_t *,
           std::list<gids_control_event_t *>::iterator>
      m_gids_control_native_wait_iters;
  std::list<gids_control_event_t *> m_gids_control_issue_wait_events;
  std::map<gids_control_event_t *,
           std::list<gids_control_event_t *>::iterator>
      m_gids_control_issue_wait_iters;
  std::map<gids_control_event_t *, std::vector<gids_control_event_t *> >
      m_gids_control_issue_waiters_by_control;
  std::map<gids_control_event_t *, std::vector<gids_cq_release_event_t *> >
      m_gids_cq_release_waiters_by_control;
  std::map<gids_control_event_t *,
           std::vector<gids_storage_write_completion_event_t *> >
      m_gids_storage_write_completion_waiters_by_control;
  std::list<gids_cq_poll_wait_event_t> m_gids_cq_poll_wait_events;
  std::map<gids_cq_poll_wait_event_t *,
           std::list<gids_cq_poll_wait_event_t>::iterator>
      m_gids_cq_poll_wait_iters;
  std::map<gids_control_event_t *,
           std::vector<gids_cq_poll_wait_event_t *> >
      m_gids_cq_poll_waiters_by_control;
  std::set<gids_cq_poll_wait_event_t *,
           gids_creation_sequence_less_t<gids_cq_poll_wait_event_t> >
      m_gids_cq_poll_ready_waiters;
  std::multimap<unsigned long long, gids_cq_poll_wait_event_t *>
      m_gids_cq_poll_wait_timed_events;
  std::map<gids_cq_poll_wait_event_t *,
           std::multimap<unsigned long long,
                         gids_cq_poll_wait_event_t *>::iterator>
      m_gids_cq_poll_wait_timed_iters;
  std::map<gids_control_event_t *,
           std::vector<gids_storage_issue_event_t *> >
      m_gids_storage_issue_waiters_by_control;
  std::set<gids_storage_issue_event_t *,
           gids_creation_sequence_less_t<gids_storage_issue_event_t> >
      m_gids_storage_issue_ready_events;
  unsigned long long m_gids_cq_poll_wait_next_scan_cycle;
  bool m_gids_cq_poll_wait_force_scan;
  unsigned long long m_gids_storage_issue_next_scan_cycle;
  unsigned long long m_gids_storage_write_completion_next_scan_cycle;
  unsigned long long m_gids_cq_release_next_scan_cycle;
  unsigned long long m_gids_control_next_scan_cycle;
  bool m_gids_control_force_scan;
  bool m_gids_storage_issue_force_scan;
  bool m_gids_storage_write_completion_force_scan;
  bool m_gids_cq_release_force_scan;
  std::deque<gids_refcount_release_event_t> m_gids_refcount_release_events;
  std::vector<unsigned long long> m_gids_inflight_by_queue;
  std::vector<unsigned long long> m_gids_sq_occupancy;
  std::vector<unsigned long long> m_gids_cq_occupancy;
  std::vector<unsigned long long> m_gids_cid_occupancy;
  std::vector<unsigned long long> m_gids_swarmio_worker_occupancy;
  std::vector<unsigned long long> m_gids_sq_head;
  std::vector<unsigned long long> m_gids_sq_tail;
  std::vector<unsigned long long> m_gids_sq_last_doorbell;
  std::vector<unsigned long long> m_gids_sq_ticket_next;
  std::vector<unsigned long long> m_gids_sq_turn_counter;
  std::vector<unsigned char> m_gids_sq_ready_mark;
  std::vector<unsigned char> m_gids_sq_completion_mark;
  std::vector<unsigned long long> m_gids_sq_completion_seq;
  std::vector<unsigned long long> m_gids_sq_completion_head;
  std::vector<unsigned long long> m_gids_swarmio_sq_fetched_pos;
  std::vector<unsigned long long> m_gids_cq_head;
  std::vector<unsigned long long> m_gids_cq_consume_head;
  std::vector<unsigned long long> m_gids_cq_tail;
  std::vector<unsigned long long> m_gids_cq_last_doorbell;
  std::vector<unsigned char> m_gids_cq_consume_mark;
  std::vector<unsigned long long> m_gids_cq_consume_seq;
  std::vector<unsigned char> m_gids_cq_visible_mark;
  std::vector<unsigned long long> m_gids_cq_visible_seq;
  std::vector<unsigned char> m_gids_cq_release_cid_mark;
  std::vector<bool> m_gids_sq_phase;
  std::vector<bool> m_gids_cq_phase;
  unsigned long long m_gids_next_transaction_id;
  std::map<unsigned long long, gids_transaction_t> m_gids_transactions;
  std::map<const mem_fetch *, unsigned long long> m_gids_transaction_by_req;

  unsigned long long m_gids_accesses;
  unsigned long long m_gids_reads;
  unsigned long long m_gids_writes;
  unsigned long long m_gids_writebacks;
  unsigned long long m_gids_completed_reads;
  unsigned long long m_gids_completed_writes;
  unsigned long long m_gids_cache_probes;
  unsigned long long m_gids_hits;
  unsigned long long m_gids_misses;
  unsigned long long m_gids_busy_waits;
  mutable unsigned long long m_gids_queue_full;
  mutable unsigned long long m_gids_sq_full;
  mutable unsigned long long m_gids_cq_full;
  mutable unsigned long long m_gids_cid_full;
  mutable unsigned long long m_gids_bam_queue_admission_checks;
  mutable unsigned long long m_gids_bam_sq_admission_blocks;
  mutable unsigned long long m_gids_bam_cq_admission_blocks;
  mutable unsigned long long m_gids_bam_cid_admission_blocks;
  unsigned long long m_gids_bam_queue_admission_wait_events;
  unsigned long long m_gids_bam_queue_admission_wait_cycles;
  unsigned long long m_gids_bam_queue_admission_wait_max_cycles;
  unsigned long long m_gids_sq_occupancy_max;
  unsigned long long m_gids_cq_occupancy_max;
  unsigned long long m_gids_cid_occupancy_max;
  unsigned long long m_gids_sq_total_occupancy;
  unsigned long long m_gids_cq_total_occupancy;
  unsigned long long m_gids_cid_total_occupancy;
  unsigned long long m_gids_sq_total_occupancy_max;
  unsigned long long m_gids_cq_total_occupancy_max;
  unsigned long long m_gids_cid_total_occupancy_max;
  mutable unsigned long long m_gids_backend_full;
  mutable unsigned long long m_gids_cache_full;
  unsigned long long m_gids_evictions;
  unsigned long long m_gids_dirty_evictions;
  // gidsSimStorageFlush evidence: host flush calls, slots scheduled, write-backs completed.
  // Historical drop counter retained at zero; native writebacks now retire
  // before a dirty slot's SSD DMA read may start.
  unsigned long long m_gids_dirty_writeback_l2_drops = 0;
  unsigned long long m_gids_dirty_l2_writeback_requests = 0;
  unsigned long long m_gids_dirty_l2_writeback_completions = 0;
  unsigned long long m_gids_dirty_l2_writeback_bytes = 0;
  unsigned long long m_gids_dirty_l2_writeback_completed_bytes = 0;
  unsigned long long m_gids_dirty_l2_writeback_wait_cycles = 0;
  unsigned long long m_gids_flush_calls = 0;
  unsigned long long m_gids_flush_slots_scheduled = 0;
  unsigned long long m_gids_flush_writebacks_completed = 0;
  unsigned long long m_gids_storage_read_requests;
  unsigned long long m_gids_storage_writeback_requests;
  unsigned long long m_gids_storage_read_completions;
  unsigned long long m_gids_storage_writeback_completions;
  unsigned long long m_gids_storage_first_completion_cycle;
  unsigned long long m_gids_storage_last_completion_cycle;
  unsigned long long m_gids_direct_io_read_requests;
  unsigned long long m_gids_direct_io_write_requests;
  unsigned long long m_gids_direct_io_completions;
  unsigned long long m_gids_direct_io_first_completion_cycle;
  unsigned long long m_gids_direct_io_last_completion_cycle;
  unsigned long long m_gids_direct_io_active_lanes;
  unsigned long long m_gids_direct_io_max_active_lanes;
  unsigned long long m_gids_direct_io_logical_producers_started;
  unsigned long long m_gids_direct_io_max_producer_residency;
  unsigned long long m_gids_direct_io_resident_producers_completed;
  unsigned long long m_gids_direct_io_resident_completion_cycles;
  unsigned long long m_gids_direct_io_resident_completion_max_cycles;
  unsigned long long m_gids_direct_io_producers_started;
  unsigned long long m_gids_direct_io_producer_commands_configured;
  unsigned long long m_gids_direct_io_producer_commands_issued;
  unsigned long long m_gids_direct_io_producer_quiesce_events;
  unsigned long long m_gids_direct_io_producer_quiesced_commands;
  unsigned long long m_gids_direct_io_max_pending_producers;
  unsigned long long m_gids_direct_io_ready_producer_inflight_commands;
  unsigned long long m_gids_direct_io_producer_refill_attempts;
  unsigned long long m_gids_direct_io_producer_refill_successes;
  unsigned long long m_gids_direct_io_queue_binding_events;
  unsigned long long m_gids_direct_io_queue_binding_reuses;
  unsigned long long m_gids_direct_io_inflight_commands_max;
  unsigned long long m_gids_direct_io_refill_after_completion_events;
  unsigned long long m_gids_direct_io_refill_after_completion_cycles;
  unsigned long long m_gids_direct_io_refill_after_completion_max_cycles;
  unsigned long long m_gids_direct_io_producer_async_depth_waits;
  unsigned long long m_gids_direct_io_producer_dispatch_waits;
  unsigned long long m_gids_direct_io_producer_dormant_wait_events;
  unsigned long long m_gids_direct_io_producer_dormant_wakeups;
  unsigned long long m_gids_direct_io_producer_dormant_wait_cycles;
  unsigned long long m_gids_direct_io_producer_resident_hol_skips;
  unsigned long long m_gids_direct_io_dormant_producers;
  unsigned long long m_gids_direct_io_max_dormant_producers;
  unsigned long long m_gids_direct_io_producer_control_dep_waits;
  unsigned long long m_gids_direct_io_producer_control_dep_wait_cycles;
  unsigned long long m_gids_direct_io_producer_blocked_storage_queue;
  unsigned long long m_gids_direct_io_producer_blocked_worker_queue;
  unsigned long long m_gids_direct_io_producer_blocked_sq;
  unsigned long long m_gids_direct_io_producer_blocked_cq;
  unsigned long long m_gids_direct_io_producer_blocked_cid;
  unsigned long long m_gids_direct_io_producer_blocked_invalid;
  mutable unsigned long long m_gids_direct_io_burst_precheck_commands;
  mutable unsigned long long m_gids_direct_io_burst_precheck_blocks;
  mutable unsigned long long m_gids_direct_io_burst_precheck_blocked_commands;
  unsigned long long m_gids_direct_io_pending_commands;
  unsigned long long m_gids_direct_io_pending_commands_max;
  unsigned long long m_gids_direct_io_queue_sample_cycles;
  unsigned long long m_gids_direct_io_sq_occupancy_sample_sum;
  unsigned long long m_gids_direct_io_cq_occupancy_sample_sum;
  unsigned long long m_gids_direct_io_cid_occupancy_sample_sum;
  unsigned long long m_gids_direct_io_pending_commands_sample_sum;
  unsigned long long m_gids_direct_io_producer_inflight_sample_sum;
  unsigned long long m_gids_direct_io_sq_visibility_events;
  unsigned long long m_gids_direct_io_sq_visibility_cycles;
  unsigned long long m_gids_direct_io_sq_visibility_max_cycles;
  unsigned long long m_gids_direct_io_batch_flushes;
  unsigned long long m_gids_direct_io_batch_flush_commands;
  unsigned long long m_gids_direct_io_batch_flush_max_commands;
  unsigned long long m_gids_direct_io_poll_groups_created;
  unsigned long long m_gids_direct_io_poll_groups_completed;
  unsigned long long m_gids_direct_io_poll_group_commands;
  unsigned long long m_gids_direct_io_poll_group_barrier_cycles;
  unsigned long long m_gids_direct_io_poll_group_release_wait_events;
  unsigned long long m_gids_direct_io_poll_group_release_wait_cycles;
  unsigned long long m_gids_direct_io_poll_group_release_wait_max_cycles;
  unsigned long long m_gids_direct_io_poll_tokens_created;
  unsigned long long m_gids_direct_io_poll_tokens_completed;
  unsigned long long m_gids_direct_io_poll_token_group_barrier_wait_cycles;
  unsigned long long m_gids_direct_io_poll_token_group_barrier_wait_max_cycles;
  unsigned long long m_gids_direct_io_poll_token_group_cursor_wait_cycles;
  unsigned long long m_gids_direct_io_poll_token_group_cursor_wait_max_cycles;
  unsigned long long m_gids_direct_io_poll_token_cq_poll_cycles;
  unsigned long long m_gids_direct_io_poll_token_cq_poll_max_cycles;
  unsigned long long m_gids_direct_io_poll_token_cq_dequeue_cycles;
  unsigned long long m_gids_direct_io_poll_token_cq_dequeue_max_cycles;
  unsigned long long m_gids_direct_io_poll_token_cid_release_cycles;
  unsigned long long m_gids_direct_io_poll_token_cid_release_max_cycles;
  unsigned long long m_gids_direct_io_poll_token_release_wait_events;
  unsigned long long m_gids_direct_io_poll_token_release_wait_cycles;
  unsigned long long m_gids_direct_io_poll_token_release_wait_max_cycles;
  std::vector<unsigned long long> m_gids_direct_io_pending_by_queue;
  std::vector<unsigned long long> m_gids_direct_io_pending_by_worker;
  std::vector<unsigned long long> m_gids_storage_issue_queue_selections;
  std::vector<unsigned long long> m_gids_direct_io_queue_selections;
  unsigned long long m_gids_transactions_created;
  unsigned long long m_gids_transactions_completed;
  unsigned long long m_gids_transactions_inflight;
  unsigned long long m_gids_transactions_legacy_l2_bridge;
  unsigned long long m_gids_pre_l2_pseudo_ops;
  unsigned long long m_gids_cache_slot_replay_requests;
  unsigned long long m_gids_cache_slot_replay_bytes;
  unsigned long long m_gids_cache_slot_replay_return_annotations;
  unsigned long long m_gids_cache_slot_replay_return_chunks;
  unsigned long long m_gids_cache_slot_replay_return_bytes;
  unsigned long long m_gids_cross_page_requests;
  unsigned long long m_gids_cross_page_bytes;
  unsigned long long m_gids_cache_slot_replay_completions;
  unsigned long long m_gids_cache_slot_replay_orphan_requests;
  unsigned long long m_gids_cache_slot_replay_orphan_completions;
  unsigned long long m_gids_cache_slot_ref_acquires;
  unsigned long long m_gids_cache_slot_ref_releases;
  unsigned long long m_gids_cache_slot_l2_invalidation_requests;
  unsigned long long m_gids_cache_slot_l2_invalidation_lines;
  unsigned long long m_gids_cache_slot_l2_invalidation_hits;
  unsigned long long m_gids_shader_replay_tokens_created;
  unsigned long long m_gids_shader_replay_tokens_issued;
  unsigned long long m_gids_shader_replay_tokens_completed;
  unsigned long long m_gids_shader_replay_token_wait_cycles;
  unsigned long long m_gids_shader_replay_ldst_instructions;
  unsigned long long m_gids_shader_replay_ldst_issue_cycles;
  unsigned long long m_gids_shader_replay_ldst_wait_cycles;
  unsigned long long m_gids_shader_replay_ldst_max_wait_cycles;
  unsigned long long m_gids_shader_completion_tokens;
  unsigned long long m_gids_async_completion_tokens = 0;
  unsigned long long m_gids_original_mem_fetch_completions;
  unsigned long long m_gids_normal_l2_mshr_held_cycles_by_gids;
  std::vector<unsigned long long> m_gids_micro_op_counts;
  std::vector<unsigned long long> m_gids_micro_op_cycles;
  std::vector<unsigned long long> m_gids_micro_op_memory_bytes;
  std::vector<unsigned long long> m_gids_micro_op_atomic_ops;
  std::vector<unsigned long long> m_gids_micro_op_issue_cycles;
  std::vector<unsigned long long> m_gids_micro_op_scoreboard_wait_by_kind;
  std::vector<unsigned long long> m_gids_micro_op_sm_wait_by_kind;
  std::vector<unsigned long long> m_gids_micro_op_max_issue_wait_by_kind;
  std::vector<unsigned long long>
      m_gids_micro_op_scoreboard_wait_edge_by_kind;
  unsigned long long m_gids_micro_op_scoreboard_wait_cycles;
  unsigned long long m_gids_micro_op_sm_issue_wait_cycles;
  unsigned long long m_gids_micro_op_max_issue_wait_cycles;
  std::vector<unsigned long long> m_gids_pcie_requests;
  std::vector<unsigned long long> m_gids_pcie_bytes;
  std::vector<unsigned long long> m_gids_pcie_fabric_events;
  std::vector<unsigned long long> m_gids_pcie_fabric_bytes;
  std::vector<unsigned long long> m_gids_pcie_fabric_service_cycles;
  std::vector<unsigned long long> m_gids_pcie_fabric_queue_delay_cycles;
  std::vector<unsigned long long> m_gids_pcie_fabric_max_queue_delay;
  unsigned long long m_gids_hbm_fill_requests;
  unsigned long long m_gids_hbm_fill_bytes;
  unsigned long long m_gids_hbm_hit_read_requests;
  unsigned long long m_gids_hbm_hit_write_requests;
  unsigned long long m_gids_hbm_hit_read_bytes;
  unsigned long long m_gids_hbm_hit_write_bytes;
  unsigned long long m_gids_dram_cache_requests;
  unsigned long long m_gids_dram_cache_hit_requests;
  unsigned long long m_gids_dram_cache_fill_requests;
  unsigned long long m_gids_dram_cache_writeback_requests;
  unsigned long long m_gids_dram_cache_read_bytes;
  unsigned long long m_gids_dram_cache_write_bytes;
  unsigned long long m_gids_dram_cache_service_cycles;
  unsigned long long m_gids_dram_cache_queue_delay_cycles;
  unsigned long long m_gids_dram_cache_max_queue_delay;
  mutable unsigned long long m_gids_dram_cache_full;
  unsigned long long m_gids_dram_cache_max_pending;
  unsigned long long m_gids_dram_cache_native_read_requests;
  unsigned long long m_gids_dram_cache_native_write_requests;
  unsigned long long m_gids_dram_cache_fill_native_write_requests;
  unsigned long long m_gids_dram_cache_hit_native_read_requests;
  unsigned long long m_gids_dram_cache_hit_native_write_requests;
  unsigned long long m_gids_dram_cache_writeback_native_read_requests;
  unsigned long long m_gids_dram_cache_native_completions;
  unsigned long long m_gids_dram_cache_native_rejections;
  unsigned long long m_gids_metadata_requests;
  unsigned long long m_gids_metadata_bytes_total;
  unsigned long long m_gids_metadata_service_cycles;
  unsigned long long m_gids_metadata_queue_delay_cycles;
  unsigned long long m_gids_metadata_max_queue_delay;
  unsigned long long m_gids_control_memory_requests;
  unsigned long long m_gids_control_memory_read_requests;
  unsigned long long m_gids_control_memory_write_requests;
  unsigned long long m_gids_control_memory_bytes;
  unsigned long long m_gids_control_memory_service_cycles;
  unsigned long long m_gids_control_memory_queue_delay_cycles;
  unsigned long long m_gids_control_memory_max_queue_delay;
  mutable unsigned long long m_gids_control_memory_full;
  unsigned long long m_gids_control_memory_pending;
  unsigned long long m_gids_control_memory_max_pending;
  unsigned long long m_gids_control_admission_waits;
  unsigned long long m_gids_control_admission_promotions;
  unsigned long long m_gids_control_admission_wait_cycles;
  unsigned long long m_gids_control_admission_max_wait_cycles;
  unsigned long long m_gids_control_admission_max_waiting;
  unsigned long long m_gids_control_native_read_requests;
  unsigned long long m_gids_control_native_write_requests;
  unsigned long long m_gids_control_native_completions;
  unsigned long long m_gids_control_native_rejections;
  std::vector<unsigned long long> m_gids_control_native_target_read_chunks;
  std::vector<unsigned long long> m_gids_control_native_target_write_chunks;
  std::vector<unsigned long long> m_gids_control_native_target_rejections;
  std::vector<unsigned long long>
      m_gids_control_kind_target_native_chunks;
  std::vector<unsigned long long>
      m_gids_control_kind_target_native_rejections;
  unsigned long long m_gids_control_event_scan_cycles;
  unsigned long long m_gids_control_event_scan_visits;
  unsigned long long m_gids_control_event_future_skips;
  unsigned long long m_gids_control_event_blocked_warp_skips;
  unsigned long long m_gids_control_event_blocked_warp_dormant;
  unsigned long long m_gids_control_event_blocked_warp_wakeups;
  unsigned long long m_gids_control_event_issue_wait_skips;
  unsigned long long m_gids_control_event_retained_ready;
  unsigned long long m_gids_control_event_erases;
  unsigned long long m_gids_control_issue_dependency_links;
  unsigned long long m_gids_control_issue_dependency_wait_events;
  unsigned long long m_gids_control_issue_dependency_wait_cycles;
  unsigned long long m_gids_control_issue_dependency_max_wait_cycles;
  unsigned long long m_gids_control_capture_events_elided;
  unsigned long long m_gids_next_poll_async_token_id;
  std::vector<unsigned long long> m_gids_poll_async_stage_scheduled;
  std::vector<unsigned long long> m_gids_poll_async_stage_completed;
  std::vector<unsigned long long> m_gids_poll_async_stage_ready_wakeups;
  std::vector<unsigned long long> m_gids_control_kind_requests;
  std::vector<unsigned long long> m_gids_control_kind_bytes;
  std::vector<unsigned long long> m_gids_control_kind_chunks;
  std::vector<unsigned long long> m_gids_control_kind_native_chunks;
  std::vector<unsigned long long> m_gids_control_kind_native_rejections;
  std::vector<unsigned long long> m_gids_control_kind_scan_visits;
  std::vector<unsigned long long> m_gids_control_kind_issue_wait_skips;
  std::vector<unsigned long long> m_gids_control_kind_retained_ready;
  unsigned long long m_gids_replacement_scans;
  unsigned long long m_gids_replacement_second_chances;
  unsigned long long m_gids_bam_refcount_acquires;
  unsigned long long m_gids_bam_refcount_releases;
  unsigned long long m_gids_bam_state_fetch_adds;
  unsigned long long m_gids_bam_busy_state_polls;
  unsigned long long m_gids_bam_busy_poll_cycles;
  // GIDS_BAM_NANOSLEEP_UNIT (cycles | ns), the core clock it converts with,
  // GIDS_BUSY_POLL_MODEL (single | repeat) and GIDS_BAM_LOCK_RETRY_READS.
  std::string m_gids_bam_nanosleep_unit;
  bool m_gids_bam_nanosleep_ns;
  unsigned long long m_gids_bam_core_clock_hz;
  std::string m_gids_busy_poll_model;
  bool m_gids_busy_poll_repeat;
  bool m_gids_bam_lock_retry_reads;
  // repeat-model pollers owned by this partition: the list holds them, the
  // multimap orders sleepers by wake cycle, the map resolves a native
  // PAGE_STATE read completion to its poller, and the vector carries reads
  // that completed since the last cycle_gids_bam_busy_polls().
  std::list<gids_bam_busy_poll_event_t> m_gids_bam_busy_poll_events;
  std::multimap<unsigned long long, gids_bam_busy_poll_event_t *>
      m_gids_bam_busy_poll_timed;
  std::map<gids_control_event_t *, gids_bam_busy_poll_event_t *>
      m_gids_bam_busy_poll_by_read;
  std::vector<gids_bam_busy_poll_event_t *> m_gids_bam_busy_poll_ready;
  // Repeat rounds (sleep + WAIT micro-op + PAGE_STATE read) beyond the probe,
  // PAGE_STATE reads issued by both busy-poll models, cycles between a fill's
  // visibility and the completing poll read, pollers still live, and
  // lock-word reads emitted by failed lock rounds.
  unsigned long long m_gids_bam_busy_poll_rounds;
  unsigned long long m_gids_bam_busy_poll_reads;
  unsigned long long m_gids_bam_busy_poll_wait_after_visible_cycles;
  unsigned long long m_gids_bam_busy_poll_completions;
  unsigned long long m_gids_bam_lock_retry_reads_issued;
  // GIDS_BAM_PUBLISH_EVENTS (0 | 1): emit the miss path's BUSY `fetch_or`,
  // page-offset store, VALID `fetch_xor` and TLB entry write as control
  // memory events and gate fill visibility on the VALID publish.
  bool m_gids_bam_publish_events;
  // Publishes in flight owned by this partition: the list holds them, the
  // multimap orders sidecar completions by visible cycle, the map resolves a
  // native VALID RMW completion to its publish, and the vector carries
  // completions since the last cycle_gids_bam_publishes().
  std::list<gids_bam_publish_event_t> m_gids_bam_publish_pending;
  std::multimap<unsigned long long, gids_bam_publish_event_t *>
      m_gids_bam_publish_timed;
  std::map<gids_control_event_t *, gids_bam_publish_event_t *>
      m_gids_bam_publish_by_event;
  std::vector<gids_bam_publish_event_t *> m_gids_bam_publish_ready;
  // Publish control events emitted, their bytes, and the cycles between a
  // fill's DMA landing and its VALID publish completing (summed over fills).
  unsigned long long m_gids_bam_publish_event_count;
  unsigned long long m_gids_bam_publish_bytes;
  unsigned long long m_gids_bam_publish_visibility_delay_cycles;
  // GIDS_BAM_STAT_ATOMICS (0 | 1): emit BaM's per-range access/hit/miss/
  // read_io_cnt and cache-wide ctrl_counter `fetch_add`s as fixed-address
  // RMW control events (gids_bam_stat_word_t); the ctrl_counter's return
  // gates the miss's NVMe command build.  The RMWs are booked once per
  // acquire_page, i.e. once per probe group: under
  // GIDS_BAM_PROBE_GROUPING=warp_page the leader books access_cnt and the
  // first member to resolve the probe books hit_cnt (hit, or BUSY wait at
  // its visibility) or the miss path's words (claim_gids_bam_stat_outcome);
  // the other members book nothing (m_gids_bam_stat_atomic_skipped_follower).
  // Knob interplay: with GIDS_BAM_PAGE_PIN=1 an access served by the warp's
  // pin emits no statistics RMW at all -- BaM increments access_cnt /
  // hit_cnt inside range_d_t::acquire_page, which bam_ptr::operator[] only
  // calls on a page switch (page_cache.h:459-467) -- counted in
  // m_gids_bam_stat_atomic_skipped_pinned (once per pin-hit group for each
  // of the two words).
  bool m_gids_bam_stat_atomics;
  // GIDS_BAM_CTRL_ROUND_ROBIN (0 | 1): the ctrl_counter value picks the SSD
  // of every page fill round-robin (`% n_ctrls`, replicated data only)
  // instead of the page-derived SSD of gids_queue_for_page().
  bool m_gids_bam_ctrl_round_robin;
  // Statistics RMWs emitted (all words), their bytes, per-word counts in
  // gids_bam_stat_word_t order, how many of them found the RMW gate held by
  // another event under GIDS_METADATA_ATOMIC_SERIALIZATION=1 and the cycles
  // they waited for it, ctrl_counter RMWs alone, and the fills each
  // controller received from the round-robin choice (indexed by SSD).
  unsigned long long m_gids_bam_stat_atomic_events;
  unsigned long long m_gids_bam_stat_atomic_bytes;
  std::vector<unsigned long long> m_gids_bam_stat_atomic_events_by_word;
  unsigned long long m_gids_bam_stat_atomic_serialized_waits;
  unsigned long long m_gids_bam_stat_atomic_serialized_wait_cycles;
  unsigned long long m_gids_bam_ctrl_counter_events;
  std::vector<unsigned long long> m_gids_bam_ctrl_round_robin_selections;
  // Statistics RMWs (access_cnt at the leader, hit_cnt at the hit) not
  // emitted because GIDS_BAM_PAGE_PIN=1 served the access from the pin.
  unsigned long long m_gids_bam_stat_atomic_skipped_pinned;
  // Probe resolutions (hit, BUSY wait or miss commit) of a warp_page group
  // member that booked no hit_cnt / miss-path RMW because an earlier member
  // (normally the leader) had already booked the group's one acquire_page
  // outcome (claim_gids_bam_stat_outcome).
  unsigned long long m_gids_bam_stat_atomic_skipped_follower;
  unsigned long long m_gids_bam_slot_lock_attempts;
  unsigned long long m_gids_bam_slot_lock_successes;
  unsigned long long m_gids_bam_slot_lock_failures;
  unsigned long long m_gids_bam_victim_refcount_blocked;
  unsigned long long m_gids_bam_dirty_victim_writebacks;
  unsigned long long m_gids_bam_tlb_lookups;
  unsigned long long m_gids_bam_metadata_atomic_ops;
  unsigned long long m_gids_bam_metadata_atomic_bytes;
  unsigned long long m_gids_bam_warp_groups;
  unsigned long long m_gids_bam_warp_leaders;
  unsigned long long m_gids_bam_warp_coalesced_lanes;
  unsigned long long m_gids_bam_warp_divergent_groups;
  // GIDS_BAM_PROBE_GROUPING=warp_page: probe sequences this partition led,
  // sectors that joined an existing group (here / from another partition),
  // the widest group, the cycles followers spent waiting for their group's
  // probe (sum of probe-ready minus arrival), REF_RELEASE events emitted by
  // a group's last member, member completions that released their slot
  // reference without an RMW (an earlier member, or a page held by a pin).
  unsigned long long m_gids_bam_probe_groups_led;
  unsigned long long m_gids_bam_probe_group_followers;
  unsigned long long m_gids_bam_probe_group_cross_partition_followers;
  unsigned long long m_gids_bam_probe_group_max_sectors;
  unsigned long long m_gids_bam_probe_group_follower_wait_cycles;
  unsigned long long m_gids_bam_probe_group_release_events;
  unsigned long long m_gids_bam_probe_group_release_skips;
  // Groups closed because every member the leader's per-lane addresses
  // predicted (gids_bam_probe_group_eq_mask, counted in L2 member units
  // through the request chunking) had joined, and groups the warp's exit
  // closed with members still expected: a nonzero exit count means the
  // prediction and the L2's request split disagreed.
  unsigned long long m_gids_bam_probe_groups_closed_by_count;
  unsigned long long m_gids_bam_probe_groups_closed_by_warp_exit;
  // GIDS_BAM_PAGE_PIN=1: groups whose page was the warp's pinned page (no
  // TLB / PAGE_STATE / REF_ACQUIRE events), pin moves to another page (one
  // REF_RELEASE each, emitted at the switch or deferred), pins released at
  // the warp's exit, member completions whose release the pin absorbed, pin
  // hits whose page was not resident (the sector then probes and fills as
  // usual), victim-scan candidates skipped while a pin held them, leader
  // requests without a warp instruction (L2 write-backs) that consulted no
  // pin, and pin releases (switch or exit) deferred to a covered group's
  // last member because members were still completing.
  unsigned long long m_gids_bam_page_pin_hits;
  unsigned long long m_gids_bam_page_pin_switches;
  unsigned long long m_gids_bam_page_pin_exit_releases;
  unsigned long long m_gids_bam_page_pin_release_deferrals;
  unsigned long long m_gids_bam_page_pin_stale_hits;
  unsigned long long m_gids_bam_page_pinned_evictions_blocked;
  unsigned long long m_gids_bam_page_pin_skipped_no_inst;
  unsigned long long m_gids_bam_page_pin_deferred_releases;
  unsigned long long m_gids_bam_cache_lock_retries;
  unsigned long long m_gids_bam_slot_state_reads;
  unsigned long long m_gids_bam_slot_state_writes;
  unsigned long long m_gids_bam_clock_hand_updates;
  unsigned long long m_gids_bam_queue_ticket_fetch_adds;
  unsigned long long m_gids_bam_queue_lock_acquires;
  unsigned long long m_gids_bam_queue_lock_retries;
  unsigned long long m_gids_bam_queue_lock_backoff_cycles;
  unsigned long long m_gids_bam_queue_lock_max_backoff_cycles;
  unsigned long long m_gids_bam_cid_ticket_fetch_adds;
  unsigned long long m_gids_bam_cid_state_fetch_ors;
  unsigned long long m_gids_bam_cid_state_stores;
  unsigned long long m_gids_bam_cq_pos_lock_acquires;
  unsigned long long m_gids_bam_cq_pos_lock_retries;
  unsigned long long m_gids_bam_cq_pos_lock_backoff_cycles;
  unsigned long long m_gids_bam_cq_pos_lock_max_backoff_cycles;
  unsigned long long m_gids_bam_cq_pos_lock_hold_cycles;
  unsigned long long m_gids_bam_cq_pos_lock_max_hold_cycles;
  unsigned long long m_gids_bam_prp1_reads;
  unsigned long long m_gids_bam_prp2_reads;
  unsigned long long m_gids_bam_prp_table_read_bytes;
  unsigned long long m_gids_bam_nvm_cmd_headers;
  unsigned long long m_gids_bam_nvm_cmd_data_ptrs;
  unsigned long long m_gids_bam_nvm_cmd_rw_blks;
  unsigned long long m_gids_bam_io_consistency_second_reads;
  unsigned long long m_gids_control_warp_ordered_events;
  unsigned long long m_gids_control_warp_issue_wait_cycles;
  unsigned long long m_gids_control_warp_max_issue_wait_cycles;
  unsigned long long m_gids_bam_pc_q_head_reads;
  unsigned long long m_gids_bam_pc_q_head_writes;
  unsigned long long m_gids_bam_pc_q_tail_fetch_adds;
  unsigned long long m_gids_bam_pc_q_lock_acquires;
  unsigned long long m_gids_bam_extra_reads_updates;
  unsigned long long m_gids_logical_access_requests;
  unsigned long long m_gids_logical_access_ops;
  unsigned long long m_gids_logical_access_bytes;
  unsigned long long m_gids_logical_access_service_cycles;
  unsigned long long m_gids_logical_access_queue_delay_cycles;
  unsigned long long m_gids_logical_access_max_queue_delay;
  unsigned long long m_gids_hit_latency_cycles;
  unsigned long long m_gids_miss_issue_cycles;
  unsigned long long m_gids_sq_doorbells;
  unsigned long long m_gids_cq_doorbells;
  unsigned long long m_gids_sq_doorbell_total_cycles;
  unsigned long long m_gids_cq_doorbell_total_cycles;
  unsigned long long m_gids_cq_poll_attempts;
  unsigned long long m_gids_cq_poll_hits;
  unsigned long long m_gids_cq_poll_misses;
  unsigned long long m_gids_cq_poll_total_cycles;
  unsigned long long m_gids_cq_poll_wait_rounds;
  unsigned long long m_gids_cq_poll_wait_cycles;
  unsigned long long m_gids_cq_poll_wait_max_cycles;
  unsigned long long m_gids_cq_poll_wait_scan_cycles;
  unsigned long long m_gids_cq_poll_wait_scan_visits;
  unsigned long long m_gids_cq_poll_wait_native_sleep_events;
  unsigned long long m_gids_cq_release_events;
  unsigned long long m_gids_cq_release_completions;
  unsigned long long m_gids_cq_release_max_pending;
  unsigned long long m_gids_cq_release_scan_cycles;
  unsigned long long m_gids_cq_release_scan_visits;
  unsigned long long m_gids_cq_release_future_skips;
  unsigned long long m_gids_cq_release_dependency_wait_events;
  unsigned long long m_gids_cq_release_dependency_wait_cycles;
  unsigned long long m_gids_cq_release_dependency_max_wait_cycles;
  std::vector<unsigned long long> m_gids_cq_release_dependency_blocked_kind;
  std::vector<unsigned long long>
      m_gids_cq_release_dependency_blocked_not_ready_kind;
  std::vector<unsigned long long>
      m_gids_cq_release_dependency_blocked_future_kind;
  unsigned long long m_gids_cq_scan_entries;
  unsigned long long m_gids_cq_scan_rounds;
  unsigned long long m_gids_cq_phase_mismatches;
  unsigned long long m_gids_sq_tail_wraps;
  unsigned long long m_gids_sq_head_wraps;
  unsigned long long m_gids_cq_tail_wraps;
  unsigned long long m_gids_cq_head_wraps;
  unsigned long long m_gids_sq_ticket_wait_cycles;
  unsigned long long m_gids_sq_ticket_turn_wait_events;
  unsigned long long m_gids_sq_ticket_turn_wait_max_cycles;
  unsigned long long m_gids_sq_resident_ticket_events;
  unsigned long long m_gids_sq_resident_ticket_wait_events;
  unsigned long long m_gids_sq_resident_ticket_commits;
  unsigned long long m_gids_sq_hole_cycles;
  unsigned long long m_gids_sq_doorbell_batches;
  unsigned long long m_gids_sq_doorbell_sqe_total;
  unsigned long long m_gids_sq_completion_holes;
  unsigned long long m_gids_sq_out_of_order_completions;
  unsigned long long m_gids_sq_head_advance_total;
  unsigned long long m_gids_sq_head_target_raises;
  unsigned long long m_gids_polling_warp_reentries;
  unsigned long long m_gids_polling_warp_cycles;
  unsigned long long m_gids_waiting_warp_events;
  unsigned long long m_gids_cid_allocations;
  unsigned long long m_gids_cid_releases;
  unsigned long long m_gids_busy_wait_cycles;
  unsigned long long m_gids_fill_latency_cycles;
  unsigned long long m_gids_writeback_latency_cycles;
  unsigned long long m_gids_stall_cycles;
  unsigned long long m_gids_max_stall_cycles;
  unsigned long long m_gids_storage_latency_samples;
  unsigned long long m_gids_storage_latency_sum;
  unsigned long long m_gids_storage_latency_max;
  unsigned long long m_gids_rate_limited_requests;
  unsigned long long m_gids_rate_limit_delay_sum;
  unsigned long long m_gids_rate_limit_delay_max;
  unsigned long long m_gids_storage_unit_ops;
  unsigned long long m_gids_storage_sched_delay_cycles;
  unsigned long long m_gids_storage_min_delay_cycles;
  unsigned long long m_gids_storage_queue_delay_cycles;
  unsigned long long m_gids_storage_max_queue_delay;
  unsigned long long m_gids_ssd_controller_full_waits;
  unsigned long long m_gids_ssd_controller_full_wait_cycles;
  unsigned long long m_gids_ssd_controller_full_wait_max_cycles;
  unsigned long long m_gids_swarmio_unit_ops;
  unsigned long long m_gids_swarmio_sched_delay_cycles;
  unsigned long long m_gids_swarmio_min_delay_cycles;
  unsigned long long m_gids_swarmio_queue_delay_cycles;
  unsigned long long m_gids_swarmio_max_queue_delay;
  unsigned long long m_gids_swarmio_service_unit_dispatches;
  mutable unsigned long long m_gids_swarmio_worker_queue_full;
  unsigned long long m_gids_swarmio_worker_queue_max;
  mutable unsigned long long m_gids_swarmio_commit_queue_full;
  unsigned long long m_gids_swarmio_commit_queue_max;
  unsigned long long m_gids_swarmio_commit_queue_wait_events;
  unsigned long long m_gids_swarmio_commit_queue_wait_cycles;
  unsigned long long m_gids_swarmio_commit_queue_wait_max_cycles;
  unsigned long long m_gids_swarmio_dispatch_fetches;
  unsigned long long m_gids_swarmio_dispatch_sqe_fetched;
  unsigned long long m_gids_swarmio_dispatch_fetch_bytes;
  unsigned long long m_gids_swarmio_dispatch_max_batch;
  unsigned long long m_gids_swarmio_worker_dma_requests;
  unsigned long long m_gids_swarmio_worker_dma_descs;
  unsigned long long m_gids_swarmio_worker_dma_batches;
  unsigned long long m_gids_swarmio_worker_dma_queue_delay_cycles;
  unsigned long long m_gids_swarmio_worker_dma_max_queue_delay;
  unsigned long long m_gids_swarmio_commit_enqueues;
  unsigned long long m_gids_swarmio_commit_completions;
  unsigned long long m_gids_swarmio_commit_queue_delay_cycles;
  unsigned long long m_gids_swarmio_commit_max_queue_delay;
  unsigned long long m_gids_inflight_storage_total;
  unsigned long long m_gids_max_inflight_storage;
  unsigned long long m_gids_max_waiters_per_page;
};

#endif
