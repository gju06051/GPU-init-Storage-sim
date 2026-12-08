#ifndef GIDS_ASYNC_H
#define GIDS_ASYNC_H

#include <cstdint>
#include <algorithm>
#include <deque>
#include <map>
#include <vector>
#include <array>
#include <set>
#include <cstdio>

class gpgpu_sim;
class mem_fetch;

// Controller CIDs are reusable after protocol completion; completed API tokens
// remain generation/owner-bound until consumed. Never silently wrap a generation.
class gids_async_tokens {
 public:
  struct slot { uint64_t generation = 0, owner = 0; bool live = false, ready = false; };
  struct queue { unsigned depth = 0; std::vector<slot> slots; };
  static constexpr uint64_t error = ~uint64_t(0);
  uint64_t submit(unsigned qp, unsigned depth, uint64_t owner, bool short_generation) {
    if (!depth || depth > 65535) return error;
    auto &q = queues[qp];
    if (q.depth && q.depth != depth) return error;
    q.depth = depth;
    if (q.slots.empty()) q.slots.resize(depth);
    const uint64_t maximum = short_generation ? 65535 : ((uint64_t(1) << 48) - 1);
    auto &generation = owner_generations[owner];
    if (generation >= maximum) return error;
    bool exhausted = false;
    for (unsigned cid = 0; cid < depth; ++cid) {
      auto &s = q.slots[cid];
      if (s.live) continue;
      const uint64_t next = std::max(generation, s.generation) + 1;
      if (next > maximum) { exhausted = true; continue; }
      generation = s.generation = next; s.owner = owner; s.live = true; s.ready = false;
      return (s.generation << 16) | cid;
    }
    return exhausted ? error : 0;  // finite admission; poll live requests before retry
  }
  slot *find(unsigned qp, uint64_t token) {
    auto q = queues.find(qp);
    const unsigned cid = token & 65535;
    if (!token || token == error || q == queues.end() || cid >= q->second.depth) return nullptr;
    auto &s = q->second.slots[cid];
    return s.live && s.generation == (token >> 16) ? &s : nullptr;
  }
  bool complete(unsigned qp, uint64_t token) {
    slot *s = find(qp, token);
    if (!s || s->ready) return false;
    finished[{qp, token}] = s->owner;
    s->live = false; return true;
  }
  int poll(unsigned qp, uint64_t token, uint64_t owner, bool consume) {
    auto done = finished.find({qp, token});
    if (done != finished.end()) {
      if (done->second != owner) return -1;
      if (consume) finished.erase(done);
      return 1;
    }
    slot *s = find(qp, token);
    if (!s || s->owner != owner) return -1;
    return 0;
  }
 private:
  std::map<unsigned, queue> queues;
  std::map<uint64_t, uint64_t> owner_generations;
  std::map<std::pair<unsigned, uint64_t>, uint64_t> finished;
};

class gids_async_engine {
 public:
  uint64_t call(gpgpu_sim *gpu, uint64_t owner, unsigned sid, unsigned wid,
                const uint64_t args[8]);
  void cycle(gpgpu_sim *gpu);
  void storage_complete(gpgpu_sim *gpu, mem_fetch *mf);
  bool data_visible(gpgpu_sim *gpu, mem_fetch *mf);
  void dma_complete(void *event, unsigned bytes);
  bool pending() const { return submitted != completed; }
  void print() const;
  void progress(FILE *fp, uint64_t cycle) const;
  void owner_exit(gpgpu_sim *gpu, uint64_t owner);
 private:
  enum phase { prepare, dma, storage, in_storage, await_cq, ready };
  struct request {
    unsigned qp, sid, wid, tpc, bytes, issued = 0, completed = 0;
    uint64_t token, owner, storage_addr, buffer_addr, submit_cycle;
    bool write, cancelled = false, abandoned = false;
    phase state;
    uint64_t phase_cycle = 0;
    std::array<uint64_t, 6> phase_cycles{};
    std::vector<unsigned char> payload;
  };
  gids_async_tokens tokens;
  std::map<std::pair<unsigned, uint64_t>, request> requests;
  std::deque<request *> work;
  using key = std::pair<unsigned, uint64_t>;
  std::map<uint64_t, std::set<key>> owners;
  std::map<uint64_t, std::set<key>> buffer_lines;
  std::array<uint64_t, 6> phase_live{};
  std::array<std::array<uint64_t, 64>, 7> histograms{};
  uint64_t leaks = 0, reaped = 0, cancelled = 0, conflicts = 0, admission_wait = 0;
  uint64_t traced = 0, trace_limit = 0;
  bool trace_configured = false;
  void transition(gpgpu_sim *gpu, request &r, phase next);
  void retire(gpgpu_sim *gpu, key id, bool abandoned);
  void trace(gpgpu_sim *gpu, const request &r, const char *event);
  uint64_t submitted = 0, completed = 0, consumed = 0, busy = 0, invalid = 0;
  uint64_t polls = 0, pending_polls = 0, dma_issued_bytes = 0, dma_completed_bytes = 0;
  uint64_t max_live = 0, latency_sum = 0;
};
#endif
