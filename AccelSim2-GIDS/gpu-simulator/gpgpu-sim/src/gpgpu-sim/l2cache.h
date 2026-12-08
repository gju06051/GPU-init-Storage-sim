// Copyright (c) 2009-2021, Tor M. Aamodt, Vijay Kandiah, Nikos Hardavellas,
// Mahmoud Khairy, Junrui Pan, Timothy G. Rogers
// The University of British Columbia, Northwestern University, Purdue
// University All rights reserved.
//
// Redistribution and use in source and binary forms, with or without
// modification, are permitted provided that the following conditions are met:
//
// 1. Redistributions of source code must retain the above copyright notice,
// this
//    list of conditions and the following disclaimer;
// 2. Redistributions in binary form must reproduce the above copyright notice,
//    this list of conditions and the following disclaimer in the documentation
//    and/or other materials provided with the distribution;
// 3. Neither the names of The University of British Columbia, Northwestern
//    University nor the names of their contributors may be used to
//    endorse or promote products derived from this software without specific
//    prior written permission.
//
// THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
// AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
// IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE
// ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE
// LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR
// CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF
// SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS
// INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN
// CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE)
// ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE
// POSSIBILITY OF SUCH DAMAGE.

#ifndef MC_PARTITION_INCLUDED
#define MC_PARTITION_INCLUDED

#include <algorithm>
#include <cstdint>
#include <deque>
#include <list>
#include <map>
#include <queue>
#include <tuple>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include "../abstract_hardware_model.h"
#include "dram.h"
#include "gpu-cache.h"
#include "mem_latency_stat.h"

// std::pair<mem_fetch *, bool>: mf, reply_sent
typedef std::vector<std::pair<mem_fetch *, bool>> LRCEntry;
class mem_fetch;
class L2RequestCoalescer;
class gids_backend_t;

// FIFO queue with latency modeling - elements have a ready cycle.
// sim_cycle and tot_sim_cycle are non-owning references to gpgpu_sim's
// cycle counters, which outlive this queue.
template <typename T>
class LatencyQueue {
 public:
  struct entry_t {
    uint64_t ready_cycle;
    T data;
  };

  LatencyQueue(const std::string &name, unsigned max_size, unsigned latency,
               const unsigned long long &sim_cycle,
               const unsigned long long &tot_sim_cycle)
      : m_name(name),
        m_max_size(max_size),
        m_latency(latency),
        m_sim_cycle(sim_cycle),
        m_tot_sim_cycle(tot_sim_cycle) {}
  ~LatencyQueue() = default;

  // Check if queue is full
  bool full() const { return m_queue.size() >= m_max_size; }

  // Check if queue is empty
  bool empty() const { return m_queue.empty(); }

  // Get current queue size
  unsigned size() const { return m_queue.size(); }

  // Get max queue size
  unsigned max_size() const { return m_max_size; }

  // Get latency
  unsigned latency() const { return m_latency; }

  // Get name
  const std::string &name() const { return m_name; }

  // Push data - ready_cycle is automatically calculated from cycle reference
  void push(T data) {
    entry_t entry;
    entry.ready_cycle = m_sim_cycle + m_tot_sim_cycle + m_latency;
    entry.data = data;
    m_queue.push_back(entry);
  }

  // Get the front element (for inspection)
  const entry_t &front() const { return m_queue.front(); }

  // Get the front element (mutable)
  entry_t &front() { return m_queue.front(); }

  // Pop the front element
  void pop() { m_queue.pop_front(); }

  // Check if the front element is ready to be popped
  bool front_ready() const {
    if (m_queue.empty()) return false;
    return m_queue.front().ready_cycle <= m_sim_cycle + m_tot_sim_cycle;
  }

  // Pop and return the front element if ready, otherwise return default T
  // T pop_ready() {
  //   if (!front_ready()) return T();
  //   T data = m_queue.front().data;
  //   m_queue.pop_front();
  //   return data;
  // }

 private:
  std::string m_name;
  unsigned m_max_size;
  unsigned m_latency;
  const unsigned long long &m_sim_cycle;
  const unsigned long long &m_tot_sim_cycle;
  std::deque<entry_t> m_queue;
};

// Encapsulates the four queues for chiplet-to-chiplet communication
class chiplet_icnt {
 public:
  chiplet_icnt() = default;

  // Initialize the queues based on chiplet ID
  // Chiplet 0 sends to 1 via request_0_to_1/reply_0_to_1
  // Chiplet 1 sends to 0 via request_1_to_0/reply_1_to_0
  void init(uint32_t chiplet_id, uint32_t local_sub_partition_id,
            std::vector<LatencyQueue<mem_fetch *>> &request_0_to_1,
            std::vector<LatencyQueue<mem_fetch *>> &request_1_to_0,
            std::vector<LatencyQueue<mem_fetch *>> &reply_0_to_1,
            std::vector<LatencyQueue<mem_fetch *>> &reply_1_to_0) {
    if (chiplet_id == 0) {
      m_to_peer_request = &request_0_to_1[local_sub_partition_id];
      m_to_peer_reply = &reply_0_to_1[local_sub_partition_id];
      m_from_peer_request = &request_1_to_0[local_sub_partition_id];
      m_from_peer_reply = &reply_1_to_0[local_sub_partition_id];
    } else {
      m_to_peer_request = &request_1_to_0[local_sub_partition_id];
      m_to_peer_reply = &reply_1_to_0[local_sub_partition_id];
      m_from_peer_request = &request_0_to_1[local_sub_partition_id];
      m_from_peer_reply = &reply_0_to_1[local_sub_partition_id];
    }
  }

  // Accessors for the queues
  LatencyQueue<mem_fetch *> *to_peer_request() const {
    return m_to_peer_request;
  }
  LatencyQueue<mem_fetch *> *to_peer_reply() const { return m_to_peer_reply; }
  LatencyQueue<mem_fetch *> *from_peer_request() const {
    return m_from_peer_request;
  }
  LatencyQueue<mem_fetch *> *from_peer_reply() const {
    return m_from_peer_reply;
  }

 private:
  LatencyQueue<mem_fetch *> *m_to_peer_request = nullptr;
  LatencyQueue<mem_fetch *> *m_to_peer_reply = nullptr;
  LatencyQueue<mem_fetch *> *m_from_peer_request = nullptr;
  LatencyQueue<mem_fetch *> *m_from_peer_reply = nullptr;
};

/// Models second level shared cache with global write-back
/// and write-allocate policies
class l2_cache : public data_cache {
 public:
  l2_cache(const char *name, cache_config &config, int core_id, int type_id,
           mem_fetch_interface *memport, mem_fetch_interface *chiplet_port,
           mem_fetch_allocator *mfcreator, enum mem_fetch_status status,
           class gpgpu_sim *gpu, enum cache_gpu_level level,
           uint32_t sub_partition_id, uint32_t chiplet_id,
           class memory_stats_t *stats)
      : data_cache(name, config, core_id, type_id, memport, mfcreator, status,
                   L2_WR_ALLOC_R, L2_WRBK_ACC, gpu, level) {
    m_chiplet_port = chiplet_port;
    m_sub_partition_id = sub_partition_id;
    m_chiplet_id = chiplet_id;
    m_mem_stats = stats;
  }

  virtual ~l2_cache() {}

  virtual enum cache_request_status access(new_addr_type addr, mem_fetch *mf,
                                           unsigned time,
                                           std::list<cache_event> &events);
  void cycle();

  // Return a newly queued native writeback, or NULL. ready=false also covers
  // transient admission/MSHR pressure; callers must retry without invalidating.
  mem_fetch *gids_writeback_line(new_addr_type addr, unsigned tpc, bool &ready);

  // Copies of the other L2 half's lines (-gpgpu_l2_numa_copies 2): clean lines
  // of this cache, so they take its room, handled by address without an
  // access. present: the sectors of mask are valid (and the line becomes most
  // recently used). fill: makes them valid; a dirty line it evicts is written
  // back, and when that write-back cannot go out this cycle nothing is filled
  // (false). evicted: a valid line made room.
  bool numa_copy_present(new_addr_type addr, mem_access_sector_mask_t mask,
                         unsigned long long time);
  bool numa_copy_fill(new_addr_type addr, mem_access_sector_mask_t mask,
                      unsigned long long time, bool &evicted);
  bool numa_copy_drop(new_addr_type addr) {
    return m_tag_array->invalidate_line_in_set(addr);
  }

 private:
  mem_fetch_interface *m_chiplet_port;
  uint32_t m_sub_partition_id;
  class memory_stats_t *m_mem_stats;
};

class partition_mf_allocator : public mem_fetch_allocator {
 public:
  partition_mf_allocator(const memory_config *config) {
    m_memory_config = config;
  }
  virtual mem_fetch *alloc(const class warp_inst_t &inst,
                           const mem_access_t &access,
                           unsigned long long cycle) const {
    abort();
    return NULL;
  }
  virtual mem_fetch *alloc(new_addr_type addr, mem_access_type type,
                           unsigned size, bool wr, unsigned long long cycle,
                           unsigned long long streamID) const;
  virtual mem_fetch *alloc(new_addr_type addr, mem_access_type type,
                           const active_mask_t &active_mask,
                           const mem_access_byte_mask_t &byte_mask,
                           const mem_access_sector_mask_t &sector_mask,
                           unsigned size, bool wr, unsigned long long cycle,
                           unsigned wid, unsigned sid, unsigned tpc,
                           mem_fetch *original_mf,
                           unsigned long long streamID) const;

 private:
  const memory_config *m_memory_config;
};

// Memory partition unit contains all the units assolcated with a single DRAM
// channel.
// - It arbitrates the DRAM channel among multiple sub partitions.
// - It does not connect directly with the interconnection network.
class memory_partition_unit {
 public:
  memory_partition_unit(unsigned partition_id, const memory_config *config,
                        class memory_stats_t *stats, class gpgpu_sim *gpu,
                        std::vector<LatencyQueue<mem_fetch *>> &request_0_to_1,
                        std::vector<LatencyQueue<mem_fetch *>> &request_1_to_0,
                        std::vector<LatencyQueue<mem_fetch *>> &reply_0_to_1,
                        std::vector<LatencyQueue<mem_fetch *>> &reply_1_to_0);
  ~memory_partition_unit();

  bool busy() const;
  bool gids_pending() const;
  bool gids_enabled() const { return m_gids_backend != NULL; }
  void print_gids_progress(FILE *fp, bool detailed = true) const;
  void print_gids_native_replay_stat(FILE *fp) const;
  // GIDS_STALL_DUMP_CYCLES (gpgpu_sim::gids_stall_watch)
  void gids_stall_totals(unsigned long long *done, unsigned long long *inflight) const;
  void dump_gids_stall(FILE *fp, unsigned long long now);
  // A warp's storage-window access that the sidecar backend serves skips the
  // L2 (l2_miss interception only; see the definition).
  bool gids_l2_bypass(const mem_fetch *mf) const;

  void cache_cycle(unsigned cycle);
  void dram_cycle();
  void simple_dram_model_cycle();
  void begin_gids_native_dram_cycle();

  void set_done(mem_fetch *mf);

  void visualizer_print(gzFile visualizer_file) const;
  void print_stat(FILE *fp);
  void visualize() const;
  void print(FILE *fp) const;
  void handle_memcpy_to_gpu(size_t dst_start_addr, unsigned subpart_id,
                            mem_access_sector_mask_t mask);

  class memory_sub_partition *get_sub_partition(int sub_partition_id) {
    return m_sub_partition[sub_partition_id];
  }

  // Power model
  void set_dram_power_stats(unsigned &n_cmd, unsigned &n_activity,
                            unsigned &n_nop, unsigned &n_act, unsigned &n_pre,
                            unsigned &n_rd, unsigned &n_wr, unsigned &n_wr_WB,
                            unsigned &n_req) const;

  int global_sub_partition_id_to_local_id(int global_sub_partition_id) const;

  unsigned get_mpid() const { return m_id; }
  unsigned get_chiplet_id() const { return m_chiplet_id; }

  class gpgpu_sim *get_mgpu() const { return m_gpu; }

  bool issue_gids_native_dram_access(gids_backend_t *backend, void *event,
                                     bool control_event,
                                     new_addr_type addr, unsigned bytes,
                                     bool is_write, unsigned tpc = 0,
                                     gids_memory_origin origin = GIDS_ORIGIN_NONE,
                                     bool async_api = false);
  bool gids_async_supported(unsigned qp, unsigned depth, unsigned bytes) const;
  bool gids_async_prepare_line(new_addr_type addr, unsigned tpc);
  bool invalidate_gids_l2_line(new_addr_type addr, unsigned tpc = 0);
  bool gids_writeback_l2_line(new_addr_type addr, unsigned tpc,
                              gids_backend_t *owner);
  bool gids_l2_line_safe_to_invalidate(new_addr_type addr, unsigned tpc = 0);
  // Read-only, sector-sized native L2/ICNT replay. This is deliberately not an
  // L1/LDST re-execution API. The original request remains owned by GIDS.
  void validate_gids_native_replay_configuration() const;
  // child_va (GIDS_REGION_PLACEMENT=heap): the device virtual address addr
  // translates from, which an SM path looks up in its TLBs; 0 otherwise.
  bool issue_gids_native_cache_replay(gids_backend_t *backend, void *event,
                                     new_addr_type addr, unsigned bytes,
                                     bool is_write, const mem_fetch *parent,
                                     unsigned tpc = 0,
                                     unsigned long long refused_since = ~0ULL,
                                     new_addr_type child_va = 0);
  // l1d_served: an sm_ldst replay read the requesting SM's L1D answered
  // (hit, or merged into another request's MSHR entry) without an L2 access.
  void complete_gids_native_cache_replay(mem_fetch *mf, bool l1d_served = false);
  // [base, end) of the GIDS backend's modeled HBM region; false without GIDS.
  bool gids_backend_region(unsigned long long *base,
                           unsigned long long *end) const;
  // GIDS_CONTROL_HIERARCHY=native_l2_icnt: a GPU-side control word access
  // (page state, refcount, TLB, statistics RMW phase, poll read) travels as an
  // inst-less child from the requesting warp's cluster through ICNT to the
  // L2 slice that owns the word, where hot metadata stays resident, instead of
  // the direct-to-DRAM sidecar. Reads and writes; one sector per child.
  // Returns false with *unsupported = true when the chunk cannot travel as an
  // L2 child (it straddles a 32-byte sector, or the event's warp key does not
  // name a warp on the event's cluster): the caller keeps the sidecar path for
  // that chunk. *unsupported = false and false means admission-full (retry).
  // A native table at capacity refuses a child; while a child refused for
  // gids_backend_t::native_starvation_cycles() keeps retrying, younger
  // children are refused too, so the next free entry goes to it.
  bool gids_native_table_refuses(unsigned long long refused_since, bool full);
  bool issue_gids_native_control_l2(gids_backend_t *backend, void *event,
                                    new_addr_type addr, unsigned bytes,
                                    bool is_write, unsigned sid, unsigned wid,
                                    unsigned tpc, unsigned long long refused_since,
                                    bool *unsupported,
                                    new_addr_type child_va = 0);
  unsigned long long m_gids_native_control_l2_unsupported_sector;
  unsigned long long m_gids_native_control_l2_unsupported_cluster;
  bool gids_pre_l2_handles_addr(new_addr_type addr) const;
  bool gids_pre_l2_handles_access(new_addr_type addr, unsigned bytes) const;
  bool gids_pre_l2_storage_mapping(new_addr_type addr, unsigned bytes,
                                   unsigned long long *storage_page,
                                   unsigned long long *page_offset) const;
  bool gids_pre_l2_full(const mem_fetch *mf) const;
  void push_gids_pre_l2(mem_fetch *mf);
  // Atomic access about to be diverted; the backend applies
  // GIDS_STORAGE_ATOMIC_POLICY (abort or count).
  void gids_pre_l2_storage_atomic_divert(const char *opcode,
                                         new_addr_type addr, unsigned sm_id,
                                         unsigned warp_id);
  // A hardware warp slot was reclaimed; the backend releases the warp's
  // GIDS_BAM_PAGE_PIN page and closes its probe groups (no-op by default).
  void gids_notify_warp_exit(unsigned sm_id, unsigned warp_id);
  // gidsSimStorageFlush: schedule write-backs of every dirty software-cache
  // slot (partition 0 owns the shared cache state; others return 0).
  unsigned long long gids_schedule_dirty_flush();

 private:
  struct gids_native_dram_req_t {
    gids_native_dram_req_t()
        : backend(NULL), event(NULL), control_event(false), requested_bytes(0), async_api(false) {}
    gids_native_dram_req_t(gids_backend_t *owner, void *payload,
                           bool is_control, unsigned bytes, bool async_request = false)
        : backend(owner), event(payload), control_event(is_control),
          requested_bytes(bytes), async_api(async_request) {}
    gids_backend_t *backend;
    void *event;
    bool control_event;
    unsigned requested_bytes;
    bool async_api;
  };

  unsigned m_id;
  unsigned m_chiplet_id;
  const memory_config *m_config;
  class memory_stats_t *m_stats;
  class memory_sub_partition **m_sub_partition;
  class dram_t *m_dram;
  class gids_backend_t *m_gids_backend;

  class arbitration_metadata {
   public:
    arbitration_metadata(const memory_config *config);

    // check if a subpartition still has credit
    bool has_credits(int inner_sub_partition_id) const;
    // borrow a credit for a subpartition
    void borrow_credit(int inner_sub_partition_id);
    // return a credit from a subpartition
    void return_credit(int inner_sub_partition_id);

    // an issue that borrows no credit (a request the GIDS sidecar backend
    // serves) still moves the round-robin start past its subpartition
    void issue_without_credit(int inner_sub_partition_id) {
      m_last_borrower = inner_sub_partition_id;
    }

    // return the last subpartition that borrowed credit
    int last_borrower() const { return m_last_borrower; }
    // GIDS_STALL_DUMP_CYCLES: read-only credit state.
    int private_credit(int spid) const { return m_private_credit[spid]; }
    int shared_credit() const { return m_shared_credit; }
    int shared_credit_limit() const { return m_shared_credit_limit; }

    void print(FILE *fp) const;

   private:
    // id of the last subpartition that borrowed credit
    int m_last_borrower;

    int m_shared_credit_limit;
    int m_private_credit_limit;

    // credits borrowed by the subpartitions
    std::vector<int> m_private_credit;
    int m_shared_credit;
  };
  arbitration_metadata m_arbitration_metadata;

  // GIDS_STALL_DUMP_CYCLES / GIDS_STALL_DUMP_AT: who holds DRAM-issue credits.
  // Sites: borrow 0 = GIDS backend push, 1 = DRAM issue; return 0 = backend
  // reply, 1 = DRAM reply, 2 = set_done (write-back).  Site 0 stays empty:
  // requests handed to the sidecar backend borrow no credit.  Records are
  // copied at borrow time; a holder is never dereferenced later (it may be
  // freed).
  struct gids_credit_rec_t {
    unsigned site;
    int access;
    int type;
    bool is_write;
    bool native;
    bool pre_l2;
    unsigned long long addr;
    unsigned long long cycle;
    unsigned spid;
    unsigned tpc;
  };
  void gids_credit_borrowed(const mem_fetch *mf, int spid, unsigned site);
  void gids_credit_returned(const mem_fetch *mf, int spid, unsigned site);
  void gids_credit_dropped(const mem_fetch *mf, unsigned site);
  void gids_credit_dump(FILE *fp, unsigned long long now) const;
  std::unordered_map<const mem_fetch *, gids_credit_rec_t> m_gids_credit_holders;
  unsigned long long m_gids_credit_borrows[2] = {0, 0};
  unsigned long long m_gids_credit_returns[3] = {0, 0, 0};
  unsigned long long m_gids_credit_unknown_returns[3] = {0, 0, 0};
  unsigned long long m_gids_credit_overwrites = 0;
  unsigned long long m_gids_credit_drops = 0;
  std::deque<gids_credit_rec_t> m_gids_credit_lost;  // overwritten or dropped holders (last 16)

  // determine wheither a given subpartition can issue to DRAM
  bool can_issue_to_dram(int inner_sub_partition_id);
  void external_memory_backend_cycle();
  void gids_native_sidecar_cycle();
  bool complete_gids_native_dram_access(mem_fetch *mf);
  void return_gids_native_replay_parent(mem_fetch *mf);

  // model DRAM access scheduler latency (fixed latency between L2 and DRAM)
  struct dram_delay_t {
    unsigned long long ready_cycle;
    class mem_fetch *req;
  };
  std::list<dram_delay_t> m_dram_latency_queue;
  std::unordered_map<mem_fetch *, gids_native_dram_req_t>
      m_gids_native_dram_reqs;
  unsigned m_gids_native_dram_issue_budget;
  unsigned long long m_gids_native_dram_queue_max;
  unsigned long long m_gids_native_dram_issue_rejections;
  unsigned long long m_gids_native_dram_capacity_rejections;
  std::unordered_map<mem_fetch *, gids_native_dram_req_t>
      m_gids_native_replay_reqs;
  unsigned long long m_gids_native_replay_issued;
  unsigned long long m_gids_native_replay_completed;
  // Write replay children (M5 dirty coherence): storage stores landing in
  // the DRAM-cache slot through the L2 slice.
  unsigned long long m_gids_native_replay_writes;
  unsigned long long m_gids_native_replay_writes_completed;
  unsigned long long m_gids_native_replay_l2_hits;
  unsigned long long m_gids_native_replay_l2_misses;
  unsigned long long m_gids_native_replay_admission_rejections;
  unsigned long long m_gids_native_replay_parent_local_returns;
  // GIDS_NATIVE_CHILD_PATH=sm_tlb|sm_ldst: children handed to their SM,
  // refused because its queue was full, and replay reads its L1D answered.
  unsigned long long m_gids_native_child_sm_submitted;
  unsigned long long m_gids_native_child_sm_rejections;
  unsigned long long m_gids_native_replay_l1d_served;
  unsigned long long m_gids_native_control_l2_issued;
  unsigned long long m_gids_native_control_l2_completed;
  unsigned long long m_gids_native_control_l2_hits;
  unsigned long long m_gids_native_control_l2_misses;
  unsigned long long m_gids_native_control_l2_writes;
  unsigned long long m_gids_native_control_l2_admission_rejections;
  // Last cycle a starving child was refused; younger children are held back
  // for a few cycles after it (gids_native_table_refuses).
  unsigned long long m_gids_native_starving_refused_cycle;
  unsigned long long m_gids_native_starvation_holds;
  unsigned long long m_gids_native_starvation_admits;
  // Line-aligned span [lo, hi) of the lines native control children have
  // written through this partition's L2 slices (empty while lo >= hi). All of
  // them lie in the simulator-owned control region (GIDS_CONTROL_BASE), which
  // a storage window can cover: the window is a cudaMalloc'd alias and the
  // control region is not allocated from that heap.  An L2 write-back inside
  // the span carries control data and goes to HBM
  // (gids_control_l2_writeback).
  new_addr_type m_gids_native_control_l2_lo;
  new_addr_type m_gids_native_control_l2_hi;
  // Such write-backs that a storage window also matched (kept out of the
  // backend).
  unsigned long long m_gids_native_control_l2_window_writebacks;
  bool gids_control_l2_writeback(const mem_fetch *mf) const;
  // Requests handed to the sidecar backend at the L2-to-DRAM boundary; they
  // borrow no DRAM-issue credit.
  unsigned long long m_gids_backend_pushes;

  class gpgpu_sim *m_gpu;
};

class memory_sub_partition {
 public:
  void dump_gids_stall(FILE *fp, unsigned partition, unsigned sub,
                       unsigned long long now) const;  // GIDS_STALL_DUMP_CYCLES
  memory_sub_partition(unsigned sub_partition_id, const memory_config *config,
                       class memory_stats_t *stats, class gpgpu_sim *gpu,
                       std::vector<LatencyQueue<mem_fetch *>> &request_0_to_1,
                       std::vector<LatencyQueue<mem_fetch *>> &request_1_to_0,
                       std::vector<LatencyQueue<mem_fetch *>> &reply_0_to_1,
                       std::vector<LatencyQueue<mem_fetch *>> &reply_1_to_0);
  ~memory_sub_partition();

  unsigned get_id() const { return m_id; }
  unsigned get_chiplet_id() const { return m_chiplet_id; }

  bool busy() const;

  void cache_cycle(unsigned cycle);
  // The owning partition, asked whether an access skips the L2
  // (memory_partition_unit::gids_l2_bypass).
  void set_gids_partition(class memory_partition_unit *partition) {
    m_gids_partition = partition;
  }
  unsigned long long gids_l2_bypass_requests() const {
    return m_gids_l2_bypass_requests;
  }

  bool full() const;
  bool full(unsigned size) const;
  bool lrc_full() const;
  bool lrc_full(unsigned size) const;
  L2RequestCoalescer *get_lrc() { return m_lrc; }
  bool lrc_enabled() const { return m_lrc != nullptr; }
  void push(class mem_fetch *mf, unsigned long long clock_cycle);
  void push_direct(class mem_fetch *mf, unsigned long long clock_cycle);
  // The extra ROP latency of an access across the L2 halves
  // (-gpgpu_l2_far_latency), with the copies of -gpgpu_l2_numa_copies.
  unsigned far_latency(class mem_fetch *mf);
  struct numa_stats_t {
    unsigned long long sectors = 0;         // sectors SMs sent here
    unsigned long long crossed = 0;         // sectors over the fabric
    unsigned long long copy_hits = 0;       // served by a copy instead
    unsigned long long copies_made = 0;     // weak loads that left a copy
                                            // (of a 64-byte half line)
    unsigned long long copies_dropped = 0;  // by stores, atomics, strong loads
    unsigned long long copy_evictions = 0;  // for want of room
    // -gpgpu_l2_numa_copy_serialize: requests that took a line's copy turn,
    // and the sector requests held for the turns before them (with the cycles)
    unsigned long long copy_turns = 0;
    unsigned long long copy_holds = 0;
    unsigned long long copy_hold_cycles = 0;
    // -gpgpu_l2_numa_copy_turn_mode 1: sector requests that joined the turn
    // their warp instruction took on the line
    unsigned long long copy_shared = 0;
    numa_stats_t &operator+=(const numa_stats_t &o) {
      sectors += o.sectors, crossed += o.crossed, copy_hits += o.copy_hits;
      copies_made += o.copies_made, copies_dropped += o.copies_dropped;
      copy_evictions += o.copy_evictions;
      copy_turns += o.copy_turns, copy_holds += o.copy_holds;
      copy_hold_cycles += o.copy_hold_cycles, copy_shared += o.copy_shared;
      return *this;
    }
  };
  const numa_stats_t &numa_stats() const { return m_numa_stats; }
  // Drops the other half's copy of the line holding addr (a store, an atomic,
  // a strong load, a write without an SM such as a host copy or memset);
  // true if there was one.
  bool numa_drop_copy(new_addr_type addr);
  // -gpgpu_l2_numa_copies 2: this sub-partition's L2 as the holder of copies of
  // the other half's lines (numa_partner() asks them).
  bool numa_copy_present(new_addr_type addr, mem_access_sector_mask_t mask);
  bool numa_copy_fill(new_addr_type addr, mem_access_sector_mask_t mask,
                      bool &evicted);
  bool numa_copy_drop(new_addr_type addr);
  // -gpgpu_l2_numa_copy_serialize: the copy turn of the sector request mf,
  // reaching the L2 at `arrive` with its reply ready at `at`, after
  // far_latency() named its event; took_turn carries over the sectors of one
  // request (one turn each request)
  void numa_copy_hold(class mem_fetch *mf, unsigned long long arrive,
                      unsigned long long at, bool &took_turn);
  class mem_fetch *pop();
  class mem_fetch *top();
  void set_done(mem_fetch *mf);

  unsigned flushL2();
  unsigned invalidateL2();
  bool invalidate_l2_line(new_addr_type addr);
  bool gids_l2_line_safe_to_invalidate(new_addr_type addr);
  bool gids_writeback_l2_line(new_addr_type addr, unsigned tpc,
                              gids_backend_t *owner);

  // interface to L2_dram_queue
  bool L2_dram_queue_empty() const;
  class mem_fetch *L2_dram_queue_top() const;
  void L2_dram_queue_pop();

  // interface to dram_L2_queue
  bool dram_L2_queue_full() const;
  void dram_L2_queue_push(class mem_fetch *mf);

  void visualizer_print(gzFile visualizer_file);
  void print_cache_stat(unsigned &accesses, unsigned &misses) const;
  void print(FILE *fp) const;

  void accumulate_L2cache_stats(class cache_stats &l2_stats) const;
  void get_L2cache_sub_stats(struct cache_sub_stats &css) const;

  // Support for getting per-window L2 stats for AerialVision
  void get_L2cache_sub_stats_pw(struct cache_sub_stats_pw &css) const;
  void clear_L2cache_stats_pw();

  void force_l2_tag_update(new_addr_type addr, unsigned time,
                           mem_access_sector_mask_t mask);

  mem_fetch *get_chiplet_req() const;

  bool push_chiplet_reply(mem_fetch *mf);

  bool handle_chiplet_reply();

  void forward_write_to_peer_chiplet(mem_fetch *mf);

 private:
  // data
  unsigned m_id;  //< the global sub partition ID
  unsigned m_chiplet_id;
  const memory_config *m_config;
  class l2_cache *m_L2cache;
  class L2interface *m_L2interface;
  class Chipletinterface *m_chiplet_interface;
  class gpgpu_sim *m_gpu;
  partition_mf_allocator *m_mf_allocator;

  // model delay of ROP units with a fixed latency
  struct rop_delay_t {
    unsigned long long ready_cycle;
    class mem_fetch *req;
  };
  std::queue<rop_delay_t> m_rop;

  // -gpgpu_atomic_units: atomic replies held until their unit has performed
  // them (ready cycle, arrival order)
  typedef std::tuple<unsigned long long, unsigned long long, class mem_fetch *>
      held_atomic_t;
  std::priority_queue<held_atomic_t, std::vector<held_atomic_t>,
                      std::greater<held_atomic_t> >
      m_atomic_held;
  unsigned long long m_atomic_held_seq = 0;
  // the L2's reply for `mf`: to the interconnect queue, or held while its
  // atomic unit has not performed it
  void reply(class mem_fetch *mf, unsigned long long cycle);

  // these are various FIFOs between units within a memory partition
  fifo_pipeline<mem_fetch> *m_icnt_L2_queue;
  fifo_pipeline<mem_fetch> *m_L2_dram_queue;
  fifo_pipeline<mem_fetch> *m_dram_L2_queue;
  fifo_pipeline<mem_fetch> *m_L2_icnt_queue;  // L2 cache hit response queue
  chiplet_icnt m_chiplet_icnt;

  class mem_fetch *L2dramout;
  unsigned long long int wb_addr;

  class memory_stats_t *m_stats;

  std::unordered_set<mem_fetch *> m_request_tracker;
  class memory_partition_unit *m_gids_partition = nullptr;
  unsigned long long m_gids_l2_bypass_requests = 0;
  // Includes ordinary L2 evictions, whose parent replay may already be done.
  std::unordered_map<new_addr_type, unsigned> m_gids_pending_l2_writeback_lines;
  std::unordered_map<mem_fetch *, gids_backend_t *> m_gids_explicit_writebacks;

  friend class L2interface;
  friend class Chipletinterface;

  std::vector<mem_fetch *> breakdown_request_to_sector_requests(mem_fetch *mf);

  // This is a cycle offset that has to be applied to the l2 accesses to account
  // for the cudamemcpy read/writes. We want GPGPU-Sim to only count cycles for
  // kernel execution but we want cudamemcpy to go through the L2. Everytime an
  // access is made from cudamemcpy this counter is incremented, and when the l2
  // is accessed (in both cudamemcpyies and otherwise) this value is added to
  // the gpgpu-sim cycle counters.
  unsigned m_memcpy_cycle_offset;

  // Load request coalescer
  L2RequestCoalescer *m_lrc;

  bool m_chiplet_disabled;

  // 64-byte half lines of this sub-partition that the other L2 half holds a
  // copy of (-gpgpu_l2_numa_copies): set-associative, LRU. Only the latency is
  // modeled; the copies take no room in the other half's L2.
  class numa_copy_set {
   public:
    void init(unsigned lines, unsigned assoc);
    bool find(new_addr_type half);    // and makes it most recent
    bool insert(new_addr_type half);  // true if it evicted another copy
    bool erase(new_addr_type half);
    void clear();

   private:
    unsigned set_of(new_addr_type sector) const;
    unsigned m_sets = 0, m_assoc = 0;
    unsigned long long m_clock = 0;
    std::vector<new_addr_type> m_sector;
    std::vector<unsigned long long> m_used;  // 0: empty way
  };
  numa_copy_set m_numa_copies;
  numa_stats_t m_numa_stats;
  // What far_latency() did with the last request's copy: made one (a weak
  // load from the other half), dropped one, or read one (-gpgpu_l2_numa_copies)
  enum numa_event_t { NUMA_NONE, NUMA_FILL, NUMA_DROP, NUMA_COPY_HIT };
  numa_event_t m_numa_event = NUMA_NONE;
  // -gpgpu_l2_numa_copy_serialize: the cycle each of this half's lines is busy
  // with copy fills and drops until, and the warp instruction whose turn was
  // the last (pruned once its turns are over)
  struct numa_line_t {
    unsigned long long busy = 0;
    unsigned long long owner = 0;  // SM and instruction uid; 0: none
  };
  std::unordered_map<new_addr_type, numa_line_t> m_numa_line_busy;
  size_t m_numa_prune_at = 4096;  // m_numa_line_busy's size that prunes it
  // -gpgpu_l2_numa_copies 2: the sub-partition of the other half that holds
  // this one's lines' copies (the same index in the other half)
  memory_sub_partition *numa_partner() const;
};

class L2interface : public mem_fetch_interface {
 public:
  L2interface(memory_sub_partition *unit) { m_unit = unit; }
  virtual ~L2interface() {}
  virtual bool full(unsigned size, bool write) const {
    // assume read and write packets all same size
    return m_unit->m_L2_dram_queue->full();
  }
  virtual void push(mem_fetch *mf);

 private:
  memory_sub_partition *m_unit;
};

class Chipletinterface : public mem_fetch_interface {
 public:
  Chipletinterface(memory_sub_partition *unit) { m_unit = unit; }
  virtual ~Chipletinterface() {}
  virtual bool full(unsigned size, bool write) const {
    // assume read and write packets all same size
    return m_unit->m_chiplet_icnt.to_peer_request()->full();
  }
  virtual void push(mem_fetch *mf);

 private:
  memory_sub_partition *m_unit;
};

class L2RequestCoalescer {
 public:
  L2RequestCoalescer(unsigned max_entries, unsigned max_merged)
      : m_max_entries(max_entries),
        m_max_merged(max_merged),
        m_total_coalesced_count(0) {}
  ~L2RequestCoalescer() = default;

  // Insert a mem_fetch assuming there is space left in the queue
  // Either in a new entry or merge with existing entry
  // Return true if a new entry is allocated, false if merged with existing
  // entry
  bool insert(new_addr_type sector_addr, mem_fetch *mf);

  // Check if there is still space left in the queue
  bool full() { return m_lrc_queue.size() >= m_max_entries; }
  // Check if there is still space left in the queue to allocate several entries
  bool full(unsigned size) {
    return m_lrc_queue.size() + size >= m_max_entries;
  }

  // Get the size of the LRC queue
  unsigned size() const { return m_lrc_queue.size(); }

  // Get the maximum coalescing size across all entries in the LRC queue
  // unsigned max_coalescing_count() const {
  //   unsigned max_count = 0;
  //   for (const auto &entry : m_lrc_queue) {
  //     max_count = std::max<unsigned>(max_count, entry.second.size());
  //   }
  //   return max_count;
  // }

  // Get the average coalescing size across all entries in the LRC queue
  float avg_coalescing_count() const {
    if (m_lrc_queue.empty()) {
      return 0.0;
    }
    return static_cast<float>(m_total_coalesced_count) /
           static_cast<float>(m_lrc_queue.size());
  }

  /**
   * @brief Get the matched entry object
   *
   * @param sector_addr
   * @param uid
   * @return LRCEntry&
   */
  LRCEntry &get_entry(new_addr_type sector_addr, unsigned uid);

  /**
   * @brief Remove the matched entry object
   *
   * @param sector_addr
   * @param uid
   */
  void remove_entry(new_addr_type sector_addr, unsigned uid);

 protected:
  // Size of the LRC queue
  const unsigned m_max_entries;
  // Max number of requests that can be merged in a single entry
  const unsigned m_max_merged;

  // Queue for coalescing requests
  // Each entry is indexed by sector address
  // Each entry is a vector of mem_fetch pointers
  // Use multimap as LRC can support multiple entries with
  // same sector address as long as each entry belong to
  // different GPC, but we are not modeling GPC here,
  // so we assume LRC can coalesce with all requests from
  // all GPCs
  std::multimap<new_addr_type, LRCEntry> m_lrc_queue;

  // Running total of all entry sizes for O(1) average calculation
  unsigned m_total_coalesced_count;
};

#endif
