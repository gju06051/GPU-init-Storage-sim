// Exercise the actual controller on small SQ/CQ rings in host memory.
#include "gids_nvme_device.h"
#include "../cuda-sim/memory.h"

#include <array>
#include <cassert>
#include <cstring>
#include <vector>

class test_memory : public memory_space {
 public:
  void write(mem_addr_t addr, size_t size, const void *src, ptx_thread_info *,
             const ptx_instruction *) override {
    assert(addr + size <= bytes.size());
    std::memcpy(bytes.data() + addr, src, size);
  }
  void read(mem_addr_t addr, size_t size, void *out) const override {
    assert(addr + size <= bytes.size());
    std::memcpy(out, bytes.data() + addr, size);
  }
  void write_only(mem_addr_t, mem_addr_t, size_t, const void *) override { assert(false); }
  void print(const char *, FILE *) const override {}
  void set_watch(addr_t, unsigned) override {}
  std::array<uint8_t, 0x10000> bytes{};
};

struct rings {
  uint64_t sq, cq, bar;

  uint64_t add(gids_nvme_device &dev, gids_nvme_sim_data_mode mode = GIDS_NVME_SIM_DATA_NONE,
               uint64_t latency_ns = 0, uint32_t cq_depth = 64) const {
    gids_nvme_sim_queue q{sq, cq, 64, cq_depth, 1, 0};
    gids_nvme_sim_controller ctrl{};
    ctrl.abi_version = GIDS_NVME_SIM_ABI_VERSION;
    ctrl.n_queues = 1;
    ctrl.queues = &q;
    ctrl.bar_addr = bar;
    ctrl.bar_bytes = 0x2000;
    ctrl.lba_bytes = 512;
    ctrl.mps = 4096;
    ctrl.nsid = 1;
    ctrl.capacity_lbas = 1024;
    ctrl.data_mode = mode;
    ctrl.lat_ns = latency_ns;
    if (mode == GIDS_NVME_SIM_DATA_COPY) ctrl.image = "0=zero:8192";
    uint64_t id;
    std::string error;
    assert(dev.add(ctrl, &id, &error) == GIDS_NVME_SIM_SUCCESS);
    return id;
  }

  void submit(gids_nvme_device &dev, test_memory &memory, unsigned count,
              uint64_t now_ps = 0, unsigned blocks = 1) const {
    for (unsigned cid = 0; cid < count; ++cid) {
      uint32_t command[16] = {(cid << 16) | 2u, 1};
      command[6] = 0x6000;  // payload destination (also valid for one full 4 KiB page)
      command[12] = blocks - 1;
      memory.write(sq + 64 * cid, sizeof(command), command, nullptr, nullptr);
    }
    assert(dev.mmio_store(bar + 0x1008, count, 4, now_ps, 0));
  }

  std::array<uint32_t, 4> completion(test_memory &memory, unsigned cid) const {
    std::array<uint32_t, 4> entry{};
    memory.read(cq + 16 * cid, sizeof(entry), entry.data());
    assert(entry[3] == ((1u << 16) | cid));
    return entry;
  }
};

static std::array<uint32_t, 2> two_queues(unsigned warps) {
  test_memory memory;
  gids_nvme_device::timing timing{};
  timing.emu_warps = warps;
  timing.fetch_work_ps = 900000;
  timing.post_work_ps = 800000;
  gids_nvme_device dev(&memory, timing);
  const rings a{0x4000, 0x5000, 0x10000}, b{0x2000, 0x3000, 0x20000};
  const auto aid = a.add(dev), bid = b.add(dev);
  a.submit(dev, memory, 1);
  b.submit(dev, memory, 1);
  dev.advance(10000000, 100);
  assert(!dev.busy());
  const std::array<uint32_t, 2> posts{a.completion(memory, 0)[1], b.completion(memory, 0)[1]};
  // A fresh set of controllers starts with idle workers even after earlier visits.
  dev.remove(aid);
  dev.remove(bid);
  a.add(dev);
  a.submit(dev, memory, 1);
  dev.advance(10000000, 100);
  assert(a.completion(memory, 0)[1] == (warps ? 900u : 0u));
  return posts;
}

static void mixed_modes(bool enable_copy_service) {
  test_memory memory;
  gids_nvme_device::timing timing{};
  timing.fetch_ps = 400000;
  timing.post_ps = 1700000;
  timing.a100_copy_service = enable_copy_service;
  gids_nvme_device dev(&memory, timing);
  const rings copy{0x1000,0x2000,0x10000}, pattern{0x3000,0x4000,0x20000},
              none{0x7000,0x8000,0x30000};
  copy.add(dev, GIDS_NVME_SIM_DATA_COPY, 11000);
  pattern.add(dev, GIDS_NVME_SIM_DATA_PATTERN, 11000);
  none.add(dev, GIDS_NVME_SIM_DATA_NONE, 11000);
  for (auto q : {copy, pattern, none}) q.submit(dev, memory, 1);
  dev.advance(13200000, 100);
  for (auto q : {pattern, none}) {
    const auto entry = q.completion(memory, 0);
    assert(entry[0] == 400 && entry[1] == 13100);
  }
  const auto entry = copy.completion(memory, 0);
  assert(entry[0] == (enable_copy_service ? 900u : 400u));
  assert(entry[1] == (enable_copy_service ? 13200u : 13100u));
  assert(!dev.busy());
}

static void combined_copy_visit() {
  test_memory memory;
  gids_nvme_device::timing timing{};
  timing.a100_copy_service = true;
  gids_nvme_device dev(&memory, timing);
  const rings q{0x4000, 0x5000, 0x10000};
  q.add(dev, GIDS_NVME_SIM_DATA_COPY, 11000);
  q.submit(dev, memory, 1);
  dev.advance(900000, 1);
  q.submit(dev, memory, 2, 11100000);
  dev.advance(12000000, 2);  // choose both the due CQ and the newly exposed SQ
  q.submit(dev, memory, 3, 12500000);  // arrived after that snapshot
  dev.advance(13199999, 3);
  uint32_t phase_and_cid;
  memory.read(q.cq + 12, sizeof(phase_and_cid), &phase_and_cid);
  assert(phase_and_cid == 0);
  dev.advance(40000000, 4);
  const auto first = q.completion(memory, 0);
  const auto second = q.completion(memory, 1);
  const auto third = q.completion(memory, 2);
  assert(first[0] == 900 && first[1] == 13200);
  assert(second[0] == 14100 && second[1] == 26400);
  assert(third[0] == 16958 && third[1] > second[1]);
  assert(!dev.busy());
}

// The GPU reads CQ head once at visit entry. Slots freed before CQE stores
// become visible are available to the next visit.
static void copy_cq_space_snapshot() {
  test_memory memory;
  gids_nvme_device::timing timing{};
  timing.a100_copy_service = true;
  gids_nvme_device dev(&memory, timing);
  const rings q{0x4000, 0x5000, 0x10000};
  q.add(dev, GIDS_NVME_SIM_DATA_COPY, 11000, 4);
  q.submit(dev, memory, 2);
  dev.advance(20000000, 1);
  assert(q.completion(memory, 1)[1] == 13200);
  q.submit(dev, memory, 4, 20000000);
  dev.advance(32000000, 2);  // one free CQ slot at visit entry
  assert(dev.mmio_store(q.bar + 0x100c, 2, 4, 32600000, 3));
  dev.advance(33200000, 4);
  assert(q.completion(memory, 2)[1] == 33200);
  uint32_t phase_and_cid = 0;
  memory.read(q.cq + 3 * 16 + 12, sizeof(phase_and_cid), &phase_and_cid);
  assert(phase_and_cid == 0);
  dev.advance(40000000, 5);
  assert(q.completion(memory, 3)[1] > 33200);
  assert(!dev.busy());
}

int main() {
  copy_cq_space_snapshot();
  mixed_modes(false);
  mixed_modes(true);
  combined_copy_visit();
  assert((two_queues(0) == std::array<uint32_t, 2>{0, 0}));
  assert((two_queues(1) == std::array<uint32_t, 2>{1800, 2600}));
  assert((two_queues(2) == std::array<uint32_t, 2>{900, 900}));

  test_memory memory;
  gids_nvme_device::timing t{};
  t.emu_warps = 1;
  t.fetch_work_ps = 1000;
  t.post_work_ps = 1000;
  gids_nvme_device dev(&memory, t);
  const rings q{0x4000, 0x5000, 0x10000};
  q.add(dev);
  q.submit(dev, memory, 33);
  dev.advance(200000, 200);
  for (unsigned i = 0; i < 32; ++i) assert(q.completion(memory, i)[0] == 0);
  assert(q.completion(memory, 32)[0] >= 32);
  assert(!dev.busy());

  // At 1000 ns the queue has both a due completion and a newly exposed
  // command. The two share one queue visit; its obsolete FETCH event is ignored.
  t = {};
  t.emu_warps = 1;
  t.visit_ps = 1000000;
  gids_nvme_device visits(&memory, t);
  q.add(visits);
  q.submit(visits, memory, 1);
  visits.advance(0, 0);
  q.submit(visits, memory, 2, 500000);
  visits.advance(10000000, 100);
  assert(q.completion(memory, 0)[1] == 1000);
  assert(q.completion(memory, 1)[0] == 1000);
  assert(q.completion(memory, 1)[1] == 2000);
  assert(!visits.busy());

  // Payload movement occupies the service warp in proportion to actual bytes.
  t.payload_ps_per_byte = 150;
  for (unsigned blocks : {1u, 8u}) {
    gids_nvme_device copy(&memory, t);
    q.add(copy, GIDS_NVME_SIM_DATA_PATTERN);
    q.submit(copy, memory, 1, 0, blocks);
    copy.advance(10000000, 100);
    assert(q.completion(memory, 0)[1] == (t.visit_ps + 512 * blocks * t.payload_ps_per_byte) / 1000);
    assert(!copy.busy());
  }
}
