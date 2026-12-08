// An NVMe SSD for BaM's own device code (gids/include/gids/nvme_sim_abi.h).
//
// The program's queues live in simulated GPU memory and its warps run BaM's
// SQ/CQ protocol as PTX on the simulated SMs; this model plays the
// controller, as the GPU emulator's persistent kernel does on a real GPU
// (gpu_emulator/include/emu_ssd.cuh), and with the same service model
// (gpu_emulator/include/emu_service.h):
//   1. a store of the program's st.mmio to an SQ tail doorbell schedules a
//      fetch fetch_ps later (-gpgpu_nvme_fetch_ns);
//   2. the fetch reads the new 64 B commands from simulated memory, reserves
//      each command's cost max(ps_per_cmd, bytes * ps_per_byte) on the
//      device's virtual clock (which banks no idle credit), sets its due time
//      to max(fetch + latency, rate completion) (lat_sum: rate completion +
//      latency) and moves its payload through the PRPs (functional memory);
//   3. completions are posted in fetch order once due + post_ps
//      (-gpgpu_nvme_post_ns), never into a full CQ (the CQ head doorbell),
//      as 16 B entries with the phase tag, the SQ head and the CID.
// Time is in picoseconds of simulated time; gpgpu_sim::cycle() calls
// advance() every core cycle. The device's writes (payload, completion
// entries) change functional memory and call `written`, which puts their
// lines in the L2 as the copy engine's do (-gpgpu_perf_sim_memcpy): a
// device DMA lands in the GPU's L2, and so does the A100 emulator's copy.
// With emu_warps enabled, the queue visits share persistent GPU service
// warps. A delayed visit can post later than due + post_ps. Optional payload
// time occupies that warp; the functional copies still issue no timed DRAM
// transactions. Each SSD keeps its own rate clock.
#ifndef GIDS_NVME_DEVICE_H
#define GIDS_NVME_DEVICE_H

#include <cstdint>
#include <cstdio>
#include <deque>
#include <functional>
#include <memory>
#include <queue>
#include <string>
#include <vector>

#include "../../../../gids/include/gids/nvme_sim_abi.h"

class memory_space;

class gids_nvme_device {
 public:
  struct timing {
    uint64_t fetch_ps = 0;  // doorbell store to command fetch
    uint64_t post_ps = 0;   // due time to completion entry
    unsigned emu_warps = 0;  // 0 selects independent event-driven queues
    uint64_t fetch_work_ps = 0, post_work_ps = 0;  // service warp time per command
    uint64_t visit_ps = 0, payload_ps_per_byte = 0;
    bool a100_copy_service = false;
    // -gpgpu_nvme_link_gbps: the GPU's PCIe link, ps per payload byte a
    // direction, shared by every controller (0: no link)
    uint64_t link_ps_per_byte = 0;
  };

  gids_nvme_device(memory_space *mem, const timing &t,
                   std::function<void(uint64_t, uint64_t)> written = nullptr);
  ~gids_nvme_device();
  gids_nvme_device(const gids_nvme_device &) = delete;
  gids_nvme_device &operator=(const gids_nvme_device &) = delete;

  // GIDS_NVME_SIM_* status; *error explains an invalid controller.
  int add(const gids_nvme_sim_controller &c, uint64_t *id, std::string *error);
  int remove(uint64_t id);
  // A store of an st.mmio instruction: true when it hit a registered doorbell.
  bool mmio_store(uint64_t addr, uint64_t value, unsigned bytes, uint64_t now_ps,
                  uint64_t core_cycle);
  // Runs every fetch and completion due by now_ps.
  void advance(uint64_t now_ps, uint64_t core_cycle);
  // Fetches scheduled or commands not yet completed.
  bool busy() const;
  bool empty() const { return m_ctrls.empty(); }
  void print(FILE *f) const;

 private:
  struct region {
    uint64_t dev_start = 0, bytes = 0;
    uint8_t *data = nullptr;   // dev_start's byte
    void *map = nullptr;       // mmap of the whole file (copy-on-write) or calloc
    size_t map_bytes = 0;
    bool mapped = false;
  };
  struct inflight {
    uint64_t fetch_ps, due_ps, post_ps;
    uint32_t cid, nlb;
    bool write;
  };
  struct queue_state {
    gids_nvme_sim_queue q;
    uint32_t sq_mask = 0, cq_mask = 0, cq_log2 = 0;
    uint32_t sq_head = 0;     // commands fetched (unwrapped count)
    uint32_t sq_db = 0;       // last SQ tail doorbell (an SQ index)
    uint32_t cq_tail = 0;     // completions posted (unwrapped count)
    uint32_t cq_db = 0;       // last CQ head doorbell (a CQ index)
    bool fetch_scheduled = false, post_scheduled = false, cq_blocked = false;
    unsigned worker = 0;  // GPU emulator global queue index modulo its warp count
    bool posting = false, paired_fetch = false;
    uint64_t post_visit_start_ps = 0;
    uint32_t paired_fetch_count = 0;
    uint32_t post_visit_space = 0;
    // A single queue visit can handle both a pending post and a pending fetch.
    // seq values distinguish the stale events left behind when work is combined.
    uint64_t fetch_ready_ps = 0, post_ready_ps = 0;
    uint64_t fetch_seq = 0, post_seq = 0;
    std::deque<inflight> fifo;
    uint64_t max_inflight = 0;
    std::deque<uint64_t> posted_ps;  // posted, not yet freed by the CQ head doorbell
  };
  struct controller {
    uint64_t id = 0;
    std::string name;
    gids_nvme_sim_controller p;  // pointers cleared after add()
    std::vector<queue_state> queues;
    std::vector<int> by_qid;     // NVMe queue id -> index into queues, -1
    std::vector<region> regions;
    uint64_t vclock_ps = 0;
    // statistics
    uint64_t sq_doorbells = 0, cq_doorbells = 0, reads = 0, writes = 0, bytes = 0;
    uint64_t latency_ps = 0, lag_ps = 0, max_lag_ps = 0, cq_blocked = 0;
    // command lifecycle (the gids_nvme_lifecycle line; cumulative):
    //   fetches       fetch events (doorbell batches)
    //   busy_ps       sum of the commands' rate costs on the service clock
    //   rate_wait_ps  fetched commands' wait for the service clock to free
    //   rate_bound    completions the service clock set (max model: later
    //                 than fetch + latency)
    //   area_ps       integral of commands in the device (fetch to post),
    //                 up to area_at_ps, in ps x commands
    //   consume_lag   CQE posted to the CQ head doorbell that frees it
    uint64_t fetches = 0, busy_ps = 0, rate_wait_ps = 0, rate_bound = 0;
    uint64_t area_ps = 0, area_at_ps = 0, in_device = 0;
    uint64_t first_fetch_ps = 0, last_post_ps = 0, consumed = 0, consume_lag_ps = 0;
    uint64_t worker_wait_ps = 0, fetch_work_ps = 0, post_work_ps = 0;
    uint64_t busy_visits = 0, visit_work_ps = 0, payload_work_ps = 0;
  };
  enum kind { FETCH = 0, POST = 1, WRITE_CQE, FETCH_IN_VISIT };
  struct event {
    uint64_t at_ps;
    uint64_t seq;
    uint64_t ctrl;
    uint32_t queue;
    kind what;
    bool operator>(const event &o) const {
      return at_ps != o.at_ps ? at_ps > o.at_ps : seq > o.seq;
    }
  };

  controller *find(uint64_t id);
  bool uses_a100_copy_service(const controller &c) const {
    return m_timing.a100_copy_service && c.p.data_mode == GIDS_NVME_SIM_DATA_COPY;
  }
  void service_copy_event(controller &c, event e, uint64_t core_cycle);
  void schedule(controller &c, uint32_t q, kind what, uint64_t at_ps);
  uint32_t fetch(controller &c, uint32_t q, uint64_t now_ps,
                 uint32_t limit = UINT32_MAX);
  uint32_t post(controller &c, uint32_t q, uint64_t now_ps, uint64_t core_cycle,
                uint64_t ready_by_ps = UINT64_MAX, uint32_t limit = UINT32_MAX);
  void move_payload(controller &c, bool write, uint64_t slba, uint64_t prp1,
                    uint64_t prp2, uint32_t nlb);
  void move_segment(controller &c, bool write, uint64_t mem, uint64_t len,
                    uint64_t dev_off);
  static void free_regions(controller &c);

  void write(uint64_t addr, uint64_t len, const void *data);

  memory_space *m_mem;
  timing m_timing;
  struct command_trace;
  std::unique_ptr<command_trace> m_trace;
  std::function<void(uint64_t, uint64_t)> m_written;
  std::vector<controller> m_ctrls;
  std::vector<uint64_t> m_worker_free_ps;
  // -gpgpu_nvme_link_gbps: the link's calendar a direction, [0] device to GPU
  // (read payloads), [1] GPU to device (write payloads), and its statistics
  uint64_t m_link_vclock_ps[2] = {0, 0};
  uint64_t m_link_bytes[2] = {0, 0}, m_link_wait_ps[2] = {0, 0};
  uint64_t m_link_bound[2] = {0, 0};
  uint64_t m_next_queue_index = 0;
  uint64_t m_next_id = 1, m_seq = 0;
  std::priority_queue<event, std::vector<event>, std::greater<event> > m_events;
};

#endif
