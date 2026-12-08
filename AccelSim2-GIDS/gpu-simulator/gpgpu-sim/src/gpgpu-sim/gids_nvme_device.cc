// An NVMe SSD for BaM's own device code; see gids_nvme_device.h.
#include "gids_nvme_device.h"
#include "gids_io_service.h"

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <stdexcept>

#include "../cuda-sim/memory.h"

namespace {

// A100 resident copy emulator, two CTAs x eight warps. Durations are in ps.
// See docs/data/bam_slotcal_20261124/sequential for the measured event pairs.
namespace a100_copy {
constexpr unsigned warps = 16;
constexpr uint64_t doorbell_ps = 900000;
constexpr uint64_t idle_post_ps = 1300000;
constexpr uint64_t fetch_visit_ps = 2700000;
constexpr uint64_t post_visit_ps = 3500000;
constexpr uint64_t post_marker_ps = 1200000;
constexpr uint64_t post_to_fetch_ps = 900000;
constexpr uint64_t payload_ps_per_byte = 310;
}  // namespace a100_copy

bool power_of_two(uint64_t v) { return v && !(v & (v - 1)); }

uint32_t log2u(uint64_t v) {
  uint32_t l = 0;
  while ((1ull << l) < v) l++;
  return l;
}

uint64_t parse_u64(const std::string &s) {
  char *end = nullptr;
  errno = 0;
  const unsigned long long v = strtoull(s.c_str(), &end, 0);
  if (s.empty() || s[0] == '-' || errno || !end || *end)
    throw std::runtime_error("bad number '" + s + "'");
  return v;
}

}  // namespace

// Keep trace-only metadata out of the controller's queues when disabled.
struct gids_nvme_device::command_trace {
  struct publication {
    uint64_t cycle, ps;
  };
  struct command {
    publication exposed;
    uint64_t sequence, sqe_addr, slba, prp1;
    uint32_t slot;
  };
  struct queue {
    uint64_t next_sequence = 0;
    std::deque<publication> unfetched;
    std::deque<command> unposted;
  };

  std::ofstream out;
  std::map<std::pair<uint64_t, uint32_t>, queue> queues;

  explicit command_trace(const char *dir) {
    const std::string path = std::string(dir) + "/nvme.tsv";
    out.open(path);
    if (!out) throw std::runtime_error("cannot open BaM NVMe request trace: " + path);
    out.exceptions(std::ios::failbit | std::ios::badbit);
    out << "controller\tqid\tsq_seq\tsq_slot\tsqe_addr\tcid\topcode\tslba\tnlb\tprp1"
           "\tcqe_addr\tdoorbell_cycle\tdoorbell_ps\tfetch_ps\tpost_ps\tpost_cycle\n";
  }

  void publish(uint64_t ctrl, uint32_t qid, uint32_t count, publication when) {
    auto &pending = queues[{ctrl, qid}].unfetched;
    pending.insert(pending.end(), count, when);
  }

  void fetch(uint64_t ctrl, uint32_t qid, uint32_t slot, uint64_t sqe_addr,
             uint64_t slba, uint64_t prp1) {
    auto &q = queues.at({ctrl, qid});
    if (q.unfetched.empty()) throw std::logic_error("BaM trace: unpublished NVMe SQ entry");
    q.unposted.push_back({q.unfetched.front(), q.next_sequence++, sqe_addr, slba, prp1, slot});
    q.unfetched.pop_front();
  }

  void post(uint64_t ctrl, uint32_t qid, const inflight &entry, uint64_t cqe_addr,
            uint64_t post_ps, uint64_t cycle) {
    auto &pending = queues.at({ctrl, qid}).unposted;
    if (pending.empty()) throw std::logic_error("BaM trace: unfetched NVMe completion");
    const command &cmd = pending.front();
    out << ctrl << '\t' << qid << '\t' << cmd.sequence << '\t' << cmd.slot << '\t'
        << cmd.sqe_addr << '\t' << entry.cid << '\t' << (entry.write ? 1 : 2) << '\t'
        << cmd.slba << '\t' << entry.nlb << '\t' << cmd.prp1 << '\t' << cqe_addr << '\t'
        << cmd.exposed.cycle << '\t' << cmd.exposed.ps << '\t' << entry.fetch_ps << '\t'
        << post_ps << '\t' << cycle << '\n';
    pending.pop_front();
  }
};

gids_nvme_device::gids_nvme_device(memory_space *mem, const timing &t,
                                   std::function<void(uint64_t, uint64_t)> written)
    : m_mem(mem), m_timing(t), m_written(written),
      m_worker_free_ps(std::max(t.emu_warps, t.a100_copy_service ? a100_copy::warps : 0u)) {
  const char *dir = std::getenv("GIDS_BAM_REQUEST_TRACE_DIR");
  if (dir && *dir) m_trace = std::make_unique<command_trace>(dir);
}

void gids_nvme_device::write(uint64_t addr, uint64_t len, const void *data) {
  m_mem->write(addr, len, data, NULL, NULL);
  if (m_written) m_written(addr, len);
}

gids_nvme_device::~gids_nvme_device() {
  for (controller &c : m_ctrls) free_regions(c);
}

void gids_nvme_device::free_regions(controller &c) {
  for (region &r : c.regions) {
    if (r.mapped)
      munmap(r.map, r.map_bytes);
    else
      free(r.map);
  }
  c.regions.clear();
}

gids_nvme_device::controller *gids_nvme_device::find(uint64_t id) {
  for (controller &c : m_ctrls)
    if (c.id == id) return &c;
  return nullptr;
}

int gids_nvme_device::add(const gids_nvme_sim_controller &p, uint64_t *id,
                          std::string *error) {
  auto invalid = [&](const std::string &why) {
    if (error) *error = why;
    return (int)GIDS_NVME_SIM_INVALID_VALUE;
  };
  if (p.abi_version != GIDS_NVME_SIM_ABI_VERSION)
    return invalid("ABI version " + std::to_string(p.abi_version));
  if (!p.n_queues || !p.queues) return invalid("no queues");
  if (!p.bar_addr || p.bar_bytes < 0x1000 + 8 || p.dstrd > 15)
    return invalid("bad register region");
  if (!p.lba_bytes || !power_of_two(p.lba_bytes) || !p.mps ||
      !power_of_two(p.mps) || !p.capacity_lbas)
    return invalid("bad LBA size, page size or capacity");
  if (p.data_mode > GIDS_NVME_SIM_DATA_COPY) return invalid("bad data mode");
  for (const controller &o : m_ctrls)
    if (p.bar_addr < o.p.bar_addr + o.p.bar_bytes &&
        o.p.bar_addr < p.bar_addr + p.bar_bytes)
      return invalid("register region overlaps another controller's");

  controller c;
  c.id = m_next_id;
  c.name = p.name ? p.name : "";
  c.p = p;
  c.p.queues = nullptr;
  c.p.image = nullptr;
  c.p.name = nullptr;
  const uint64_t stride = 4ull << p.dstrd;
  for (uint32_t i = 0; i < p.n_queues; i++) {
    const gids_nvme_sim_queue &q = p.queues[i];
    if (!q.sq_addr || !q.cq_addr || !power_of_two(q.sq_entries) ||
        !power_of_two(q.cq_entries) || q.sq_entries < 2 || q.cq_entries < 2 ||
        q.sq_entries > 65536 || q.cq_entries > 65536 || !q.qid)
      return invalid("bad queue " + std::to_string(i));
    if (0x1000 + (2ull * q.qid + 2) * stride > p.bar_bytes)
      return invalid("queue id " + std::to_string(q.qid) +
                     "'s doorbells lie outside the register region");
    if (q.qid >= c.by_qid.size()) c.by_qid.resize(q.qid + 1, -1);
    if (c.by_qid[q.qid] >= 0)
      return invalid("queue id " + std::to_string(q.qid) + " twice");
    c.by_qid[q.qid] = (int)c.queues.size();
    queue_state s;
    s.q = q;
    const unsigned workers = uses_a100_copy_service(c) ? a100_copy::warps : m_timing.emu_warps;
    if (workers) s.worker = (m_next_queue_index + i) % workers;
    s.sq_mask = q.sq_entries - 1;
    s.cq_mask = q.cq_entries - 1;
    s.cq_log2 = log2u(q.cq_entries);
    c.queues.push_back(s);
  }
  if (p.data_mode == GIDS_NVME_SIM_DATA_COPY) {
    const std::string spec = p.image ? p.image : "";
    try {
      size_t a = 0;
      while (a < spec.size()) {
        size_t b = spec.find(';', a);
        if (b == std::string::npos) b = spec.size();
        const std::string item = spec.substr(a, b - a);
        a = b + 1;
        if (item.empty()) continue;
        const size_t eq = item.find('='), colon = item.rfind(':');
        if (eq == std::string::npos || colon == std::string::npos || colon < eq)
          throw std::runtime_error("bad image segment '" + item + "'");
        region r;
        r.dev_start = parse_u64(item.substr(0, eq));
        const std::string what = item.substr(eq + 1, colon - eq - 1);
        const uint64_t n = parse_u64(item.substr(colon + 1));
        if (what.empty()) throw std::runtime_error("empty image file name");
        if (what == "zero") {
          r.bytes = n;
          r.map = calloc(1, n ? n : 1);
          if (!r.map) throw std::runtime_error("cannot allocate a zero region");
          r.map_bytes = n;
          r.data = static_cast<uint8_t *>(r.map);
        } else {
          const int fd = open(what.c_str(), O_RDONLY);
          if (fd < 0) throw std::runtime_error("cannot open image " + what);
          struct stat st;
          if (fstat(fd, &st) || (uint64_t)st.st_size < n) {
            close(fd);
            throw std::runtime_error("cannot size image " + what);
          }
          r.map_bytes = (size_t)st.st_size;
          r.bytes = (uint64_t)st.st_size - n;
          // Copy-on-write: writes reach the simulated device, not the file.
          r.map = mmap(nullptr, r.map_bytes ? r.map_bytes : 1,
                       PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_NORESERVE, fd,
                       0);
          close(fd);
          if (r.map == MAP_FAILED) throw std::runtime_error("cannot map " + what);
          r.mapped = true;
          r.data = static_cast<uint8_t *>(r.map) + n;
        }
        if (r.dev_start % 16 || r.dev_start > p.capacity_lbas * p.lba_bytes)
          throw std::runtime_error("image region outside the device");
        for (const region &o : c.regions)
          if (r.dev_start < o.dev_start + o.bytes && o.dev_start < r.dev_start + r.bytes)
            throw std::runtime_error("overlapping image regions");
        c.regions.push_back(r);
      }
      if (c.regions.empty()) throw std::runtime_error("data mode copy needs an image");
    } catch (const std::exception &e) {
      free_regions(c);
      return invalid(e.what());
    }
  }
  m_next_id++;
  m_next_queue_index += c.queues.size();
  m_ctrls.push_back(c);
  if (id) *id = c.id;
  return GIDS_NVME_SIM_SUCCESS;
}

int gids_nvme_device::remove(uint64_t id) {
  for (size_t i = 0; i < m_ctrls.size(); i++) {
    if (m_ctrls[i].id != id) continue;
    if (m_trace) {
      m_trace->out.flush();
      for (const auto &s : m_ctrls[i].queues)
        m_trace->queues.erase({id, s.q.qid});
    }
    free_regions(m_ctrls[i]);
    m_ctrls.erase(m_ctrls.begin() + i);  // its pending events are skipped
    if (m_ctrls.empty()) {
      std::fill(m_worker_free_ps.begin(), m_worker_free_ps.end(), 0);
      m_next_queue_index = 0;
    }
    return GIDS_NVME_SIM_SUCCESS;
  }
  return GIDS_NVME_SIM_INVALID_VALUE;
}

void gids_nvme_device::schedule(controller &c, uint32_t q, kind what,
                                uint64_t at_ps) {
  if (uses_a100_copy_service(c) || (m_timing.emu_warps && m_timing.visit_ps)) {
    queue_state &s = c.queues[q];
    (what == FETCH ? s.fetch_ready_ps : s.post_ready_ps) = at_ps;
    (what == FETCH ? s.fetch_seq : s.post_seq) = m_seq;
  }
  m_events.push(event{at_ps, m_seq++, c.id, q, what});
}

bool gids_nvme_device::mmio_store(uint64_t addr, uint64_t value,
                                  unsigned bytes, uint64_t now_ps,
                                  uint64_t core_cycle) {
  for (controller &c : m_ctrls) {
    if (addr < c.p.bar_addr || addr >= c.p.bar_addr + c.p.bar_bytes) continue;
    const uint64_t off = addr - c.p.bar_addr;
    const uint64_t stride = 4ull << c.p.dstrd;
    if (off < 0x1000 || (off - 0x1000) % stride || bytes != 4) return true;
    const uint64_t idx = (off - 0x1000) / stride;
    const uint64_t qid = idx / 2;
    if (qid >= c.by_qid.size() || c.by_qid[qid] < 0) return true;
    const uint32_t qi = (uint32_t)c.by_qid[qid];
    queue_state &s = c.queues[qi];
    if (!(idx & 1)) {  // SQ tail doorbell
      c.sq_doorbells++;
      const uint32_t tail = (uint32_t)value & s.sq_mask;
      if (m_trace)
        m_trace->publish(c.id, s.q.qid, (tail - s.sq_db) & s.sq_mask,
                         {core_cycle, now_ps});
      s.sq_db = tail;
      if (!s.fetch_scheduled) {
        s.fetch_scheduled = true;
        schedule(c, qi, FETCH, now_ps + (uses_a100_copy_service(c) ?
                                         a100_copy::doorbell_ps : m_timing.fetch_ps));
      }
    } else {  // CQ head doorbell
      c.cq_doorbells++;
      const uint32_t head = (uint32_t)value & s.cq_mask;
      for (uint32_t freed = (head - s.cq_db) & s.cq_mask;
           freed && !s.posted_ps.empty(); freed--) {
        c.consume_lag_ps += now_ps - s.posted_ps.front();
        s.posted_ps.pop_front();
        c.consumed++;
      }
      s.cq_db = head;
      if (s.cq_blocked && !s.post_scheduled) {
        s.post_scheduled = true;
        schedule(c, qi, POST, now_ps);
      }
    }
    return true;
  }
  return false;
}

void gids_nvme_device::advance(uint64_t now_ps, uint64_t core_cycle) {
  while (!m_events.empty() && m_events.top().at_ps <= now_ps) {
    event e = m_events.top();
    m_events.pop();
    controller *c = find(e.ctrl);
    if (!c || e.queue >= c->queues.size()) continue;
    if (uses_a100_copy_service(*c)) {
      service_copy_event(*c, e, core_cycle);
      continue;
    }
    queue_state &q = c->queues[e.queue];
    const bool combine = m_timing.emu_warps && m_timing.visit_ps;
    if (combine && (e.what == FETCH ? !q.fetch_scheduled || e.seq != q.fetch_seq
                                    : !q.post_scheduled || e.seq != q.post_seq))
      continue;  // another visit already processed this event
    if (m_timing.emu_warps && m_worker_free_ps[q.worker] > e.at_ps) {
      const uint64_t available = m_worker_free_ps[q.worker];
      c->worker_wait_ps += available - e.at_ps;
      e.at_ps = available;
      m_events.push(e);  // retain arrival order among pending visits
      continue;
    }
    // emu_ssd.cuh checks due completions before fetching from the selected
    // queue. Account the shared visit prologue once when both are ready.
    const bool do_post = e.what == POST || (combine && q.post_scheduled && q.post_ready_ps <= e.at_ps);
    const bool do_fetch = e.what == FETCH || (combine && q.fetch_scheduled && q.fetch_ready_ps <= e.at_ps);
    const uint64_t bytes_before = c->bytes;
    uint32_t completed = 0, fetched = 0;
    if (do_post) {
      q.post_scheduled = false;
      completed = post(*c, e.queue, e.at_ps, core_cycle);
    }
    if (do_fetch) {
      q.fetch_scheduled = false;
      fetched = fetch(*c, e.queue, e.at_ps);
    }
    if (m_timing.emu_warps && (fetched || completed)) {
      const uint64_t fetch_work = gids::io::checked_multiply(fetched, m_timing.fetch_work_ps);
      const uint64_t post_work = gids::io::checked_multiply(completed, m_timing.post_work_ps);
      const uint64_t bytes = c->p.data_mode == GIDS_NVME_SIM_DATA_NONE ? 0 : c->bytes - bytes_before;
      const uint64_t payload = gids::io::checked_multiply(bytes, m_timing.payload_ps_per_byte);
      const uint64_t work = gids::io::checked_add(gids::io::checked_add(fetch_work, post_work),
                                                   gids::io::checked_add(m_timing.visit_ps, payload));
      m_worker_free_ps[q.worker] = gids::io::checked_add(e.at_ps, work);
      c->fetch_work_ps += fetch_work;
      c->post_work_ps += post_work;
      c->payload_work_ps += payload;
      c->visit_work_ps += m_timing.visit_ps;
      ++c->busy_visits;
    }
  }
}

void gids_nvme_device::service_copy_event(controller &c, event e, uint64_t core_cycle) {
  queue_state &q = c.queues[e.queue];
  uint64_t &available = m_worker_free_ps[q.worker];
  if (e.what == WRITE_CQE) {
    assert(q.posting);
    q.posting = q.post_scheduled = false;
    post(c, e.queue, e.at_ps, core_cycle, q.post_visit_start_ps, q.post_visit_space);
    return;
  }

  const bool paired = e.what == FETCH_IN_VISIT;
  if (paired) {
    assert(q.paired_fetch);
  } else {
    const bool stale = e.what == FETCH
        ? !q.fetch_scheduled || q.paired_fetch || e.seq != q.fetch_seq
        : !q.post_scheduled || q.posting || e.seq != q.post_seq;
    if (stale) return;
    if (available > e.at_ps) {
      c.worker_wait_ps += available - e.at_ps;
      e.at_ps = available;
      m_events.push(e);
      return;
    }
  }

  const bool fetch_ready = paired || (q.fetch_scheduled && !q.paired_fetch &&
                                      q.fetch_ready_ps <= e.at_ps);
  if (!paired && q.post_scheduled && !q.posting && q.post_ready_ps <= e.at_ps) {
    // emu_ssd.cuh snapshots the due FIFO and CQ space before it posts.
    const uint32_t space = q.cq_mask - ((q.cq_tail - q.cq_db) & q.cq_mask);
    if (q.fifo.empty() || !space) {
      q.post_scheduled = false;
      post(c, e.queue, e.at_ps, core_cycle);
      if (fetch_ready && e.what == FETCH) m_events.push(e);
      return;
    }
    q.posting = true;
    q.post_visit_start_ps = e.at_ps;
    q.post_visit_space = space;
    const uint64_t marker = gids::io::checked_add(e.at_ps, a100_copy::post_marker_ps);
    m_events.push(event{marker, m_seq++, c.id, e.queue, WRITE_CQE});
    if (fetch_ready) {
      // The SQ snapshot belongs to this visit. Later doorbells wait for the next one.
      q.paired_fetch_count = std::min((q.sq_db - q.sq_head) & q.sq_mask, 32u);
      q.paired_fetch = true;
      const uint64_t fetch_at = gids::io::checked_add(marker, a100_copy::post_to_fetch_ps);
      available = gids::io::checked_add(fetch_at, uint64_t{1});  // reserve through the fetch marker
      m_events.push(event{fetch_at, m_seq++, c.id, e.queue, FETCH_IN_VISIT});
      c.post_work_ps += fetch_at - e.at_ps;
    } else {
      available = gids::io::checked_add(e.at_ps, a100_copy::post_visit_ps);
      c.post_work_ps += a100_copy::post_visit_ps;
    }
    ++c.busy_visits;
    return;
  }

  if (!fetch_ready) return;
  q.fetch_scheduled = q.paired_fetch = false;
  const uint64_t before = c.bytes;
  if (fetch(c, e.queue, e.at_ps, paired ? q.paired_fetch_count : 32u)) {
    const uint64_t payload = gids::io::checked_multiply(c.bytes - before, a100_copy::payload_ps_per_byte);
    available = gids::io::checked_add(gids::io::checked_add(e.at_ps, a100_copy::fetch_visit_ps), payload);
    c.fetch_work_ps += a100_copy::fetch_visit_ps;
    c.payload_work_ps += payload;
    if (!paired) ++c.busy_visits;
  }
}

bool gids_nvme_device::busy() const {
  for (const controller &c : m_ctrls)
    for (const queue_state &s : c.queues)
      if (s.fetch_scheduled || !s.fifo.empty()) return true;
  return false;
}

uint32_t gids_nvme_device::fetch(controller &c, uint32_t qi, uint64_t now_ps,
                                 uint32_t limit) {
  queue_state &s = c.queues[qi];
  const uint32_t pending = (s.sq_db - s.sq_head) & s.sq_mask;
  // emu_ssd.cuh fetches at most one warp of commands per default queue visit.
  const uint32_t n = std::min(pending, m_timing.emu_warps ? std::min(limit, 32u) : limit);
  if (n) {
    c.fetches++;
    if (!c.first_fetch_ps) c.first_fetch_ps = now_ps;
  }
  for (uint32_t i = 0; i < n; i++) {
    uint32_t cmd[16];
    const uint64_t sqe = s.q.sq_addr + 64ull * ((s.sq_head + i) & s.sq_mask);
    m_mem->read(sqe, sizeof(cmd), cmd);
    const uint32_t opc = cmd[0] & 0xffu, cid = cmd[0] >> 16;
    const uint64_t prp1 = cmd[6] | ((uint64_t)cmd[7] << 32);
    const uint64_t prp2 = cmd[8] | ((uint64_t)cmd[9] << 32);
    const uint64_t slba = cmd[10] | ((uint64_t)cmd[11] << 32);
    const uint32_t nlb = (cmd[12] & 0xffffu) + 1;
    const bool write = opc == 0x01;
    if ((opc != 0x01 && opc != 0x02) || cmd[1] != c.p.nsid ||
        slba + nlb > c.p.capacity_lbas ||
        (c.p.data_mode != GIDS_NVME_SIM_DATA_NONE && (!prp1 || prp1 % 4))) {
      fprintf(stderr,
              "GIDS NVMe device %s: unsupported command opcode=%u nsid=%u "
              "cid=%u lba=%llu blocks=%u prp1=0x%llx in queue %u\n",
              c.name.c_str(), opc, cmd[1], cid, (unsigned long long)slba, nlb,
              (unsigned long long)prp1, s.q.qid);
      fflush(stderr);
      abort();  // BaM's polling path cannot see an NVMe error
    }
    if (m_trace)
      m_trace->fetch(c.id, s.q.qid, (s.sq_head + i) & s.sq_mask, sqe, slba, prp1);
    const uint64_t bytes = (uint64_t)nlb * c.p.lba_bytes;
    const gids::io::service_envelope service{
        write ? c.p.write_ps_per_cmd : c.p.ps_per_cmd,
        write ? c.p.write_ps_per_byte : c.p.ps_per_byte,
        gids::io::checked_multiply(write ? c.p.write_lat_ns : c.p.lat_ns, 1000),
        c.p.lat_sum != 0};
    // lifecycle: the envelope's own rule (gids_io_service.h command_due)
    const uint64_t cost = std::max(service.command_ps,
                                   gids::io::checked_multiply(bytes, service.byte_ps));
    if (cost) c.rate_wait_ps += std::max(c.vclock_ps, now_ps) - now_ps;
    c.busy_ps += cost;
    const uint64_t due = gids::io::command_due(now_ps, bytes, service, c.vclock_ps);
    if (!service.sum_latency &&
        due > gids::io::checked_add(now_ps, service.latency_ps))
      c.rate_bound++;
    // -gpgpu_nvme_link_gbps: the payload also takes its turn on the GPU's PCIe
    // link, which every controller shares: one calendar a direction, a rate
    // envelope as the SSD's own (no latency of its own, no idle credit), so a
    // command completes no earlier than the link has moved its bytes.
    uint64_t done = due;
    if (m_timing.link_ps_per_byte && bytes) {
      const int d = write ? 1 : 0;
      const uint64_t start = std::max(m_link_vclock_ps[d], now_ps);
      m_link_wait_ps[d] += start - now_ps;
      m_link_vclock_ps[d] = gids::io::checked_add(
          start, gids::io::checked_multiply(bytes, m_timing.link_ps_per_byte));
      m_link_bytes[d] += bytes;
      if (m_link_vclock_ps[d] > done) {
        done = m_link_vclock_ps[d];
        m_link_bound[d]++;
      }
    }
    c.area_ps += c.in_device * (now_ps - c.area_at_ps);
    c.area_at_ps = now_ps;
    c.in_device++;
    if (c.p.data_mode != GIDS_NVME_SIM_DATA_NONE)
      move_payload(c, write, slba, prp1, prp2, nlb);
    // The copy worker writes the CQE partway through its visit. Charge only
    // the rest of the measured idle delay before it can select the queue.
    const uint64_t eligibility_ps = uses_a100_copy_service(c)
        ? a100_copy::idle_post_ps - a100_copy::post_marker_ps : m_timing.post_ps;
    s.fifo.push_back(inflight{now_ps, done, done + eligibility_ps, cid, nlb, write});
    (write ? c.writes : c.reads)++;
    c.bytes += bytes;
  }
  s.sq_head += n;
  s.max_inflight = std::max<uint64_t>(s.max_inflight, s.fifo.size());
  if (!s.fifo.empty() && !s.post_scheduled) {
    s.post_scheduled = true;
    schedule(c, qi, POST, std::max(now_ps, s.fifo.front().post_ps));
  }
  if (n < pending) {
    s.fetch_scheduled = true;
    schedule(c, qi, FETCH, now_ps);
  }
  return n;
}

uint32_t gids_nvme_device::post(controller &c, uint32_t qi, uint64_t now_ps,
                                uint64_t core_cycle, uint64_t ready_by_ps, uint32_t limit) {
  queue_state &s = c.queues[qi];
  s.cq_blocked = false;
  uint32_t posted = 0;
  const uint64_t cutoff = std::min(now_ps, ready_by_ps);
  while (!s.fifo.empty() && s.fifo.front().post_ps <= cutoff && posted < limit &&
         (!m_timing.emu_warps || m_timing.visit_ps || uses_a100_copy_service(c) || posted < 32)) {
    const uint32_t space = s.cq_mask - ((s.cq_tail - s.cq_db) & s.cq_mask);
    if (!space) {  // wait for the CQ head doorbell
      s.cq_blocked = true;
      c.cq_blocked++;
      return posted;
    }
    const inflight &e = s.fifo.front();
    uint32_t ce[4];
    ce[0] = (uint32_t)(e.fetch_ps / 1000);  // as the emulator: ns at fetch / post
    ce[1] = (uint32_t)(now_ps / 1000);
    ce[2] = ((s.sq_head) & s.sq_mask) | (s.q.qid << 16);
    const uint32_t phase = (~(s.cq_tail >> s.cq_log2)) & 1u;
    ce[3] = (e.cid & 0xffffu) | (phase << 16);
    const uint64_t cqe_addr = s.q.cq_addr + 16ull * (s.cq_tail & s.cq_mask);
    write(cqe_addr, sizeof(ce), ce);
    if (m_trace) m_trace->post(c.id, s.q.qid, e, cqe_addr, now_ps, core_cycle);
    s.cq_tail++;
    c.area_ps += c.in_device * (now_ps - c.area_at_ps);
    c.area_at_ps = now_ps;
    c.in_device--;
    c.last_post_ps = now_ps;
    s.posted_ps.push_back(now_ps);
    c.latency_ps += now_ps - e.fetch_ps;
    const uint64_t lag = now_ps > e.due_ps ? now_ps - e.due_ps : 0;
    c.lag_ps += lag;
    c.max_lag_ps = std::max(c.max_lag_ps, lag);
    s.fifo.pop_front();
    ++posted;
  }
  if (!s.fifo.empty() && !s.post_scheduled) {
    s.post_scheduled = true;
    schedule(c, qi, POST, std::max(now_ps, s.fifo.front().post_ps));
  }
  return posted;
}

void gids_nvme_device::move_segment(controller &c, bool write, uint64_t mem,
                                    uint64_t len, uint64_t dev_off) {
  std::vector<uint8_t> buf(len);
  if (c.p.data_mode == GIDS_NVME_SIM_DATA_PATTERN) {
    if (write) return;  // the emulator only reads the payload
    // device word w (64 bit) holds w
    for (uint64_t o = 0; o < len; o += 8) {
      const uint64_t w = (dev_off + o) >> 3;
      memcpy(&buf[o], &w, std::min<uint64_t>(8, len - o));
    }
    this->write(mem, len, buf.data());
    return;
  }
  // copy: zeros outside every region on reads, writes there dropped
  if (write) m_mem->read(mem, len, buf.data());
  for (const region &r : c.regions) {
    const uint64_t a = std::max(dev_off, r.dev_start);
    const uint64_t b = std::min(dev_off + len, r.dev_start + r.bytes);
    if (a >= b) continue;
    if (write)
      memcpy(r.data + (a - r.dev_start), &buf[a - dev_off], b - a);
    else
      memcpy(&buf[a - dev_off], r.data + (a - r.dev_start), b - a);
  }
  if (!write) this->write(mem, len, buf.data());
}

// NVMe PRPs: PRP1 may carry an offset; PRP2 is the second page when the
// transfer spans at most two pages, else a PRP list (one list page).
void gids_nvme_device::move_payload(controller &c, bool write, uint64_t slba,
                                    uint64_t prp1, uint64_t prp2, uint32_t nlb) {
  const uint64_t bytes = (uint64_t)nlb * c.p.lba_bytes;
  const uint64_t dev_off = slba * c.p.lba_bytes;
  const uint64_t mps = c.p.mps;
  const uint64_t first = mps - (prp1 & (mps - 1));
  if (bytes <= first) {
    move_segment(c, write, prp1, bytes, dev_off);
    return;
  }
  move_segment(c, write, prp1, first, dev_off);
  uint64_t o = first;
  if (bytes <= first + mps) {
    move_segment(c, write, prp2, bytes - o, dev_off + o);
    return;
  }
  for (uint32_t k = 0; o < bytes; k++) {
    uint64_t entry = 0;
    m_mem->read(prp2 + 8ull * k, sizeof(entry), &entry);
    if (!entry || entry % mps) {
      fprintf(stderr, "GIDS NVMe device %s: invalid PRP list entry %u\n",
              c.name.c_str(), k);
      fflush(stderr);
      abort();
    }
    const uint64_t len = std::min(bytes - o, mps);
    move_segment(c, write, entry, len, dev_off + o);
    o += len;
  }
}

void gids_nvme_device::print(FILE *f) const {
  if (m_trace) m_trace->out.flush();
  for (const controller &c : m_ctrls) {
    uint64_t max_inflight = 0, inflight = 0;
    for (const queue_state &s : c.queues) {
      max_inflight = std::max(max_inflight, s.max_inflight);
      inflight += s.fifo.size();
    }
    const uint64_t done = c.reads + c.writes - inflight;
    const unsigned workers = uses_a100_copy_service(c) ? a100_copy::warps : m_timing.emu_warps;
    if (workers) {
      fprintf(f, "gids_nvme_emu[%llu] shared_warps=%u fetch_work_ps=%llu "
                 "post_work_ps=%llu worker_wait_ps=%llu busy_visits=%llu "
                 "visit_work_ps=%llu payload_work_ps=%llu\n",
              (unsigned long long)c.id, workers,
              (unsigned long long)c.fetch_work_ps, (unsigned long long)c.post_work_ps,
              (unsigned long long)c.worker_wait_ps, (unsigned long long)c.busy_visits,
              (unsigned long long)c.visit_work_ps, (unsigned long long)c.payload_work_ps);
    }
    fprintf(f,
            "gids_nvme_device[%llu] name=%s queues=%zu sq_doorbells=%llu "
            "cq_doorbells=%llu reads=%llu writes=%llu bytes=%llu completed=%llu "
            "mean_service_ns=%.1f mean_post_lag_ns=%.1f max_post_lag_ns=%.1f "
            "max_inflight_per_queue=%llu cq_full_waits=%llu\n",
            (unsigned long long)c.id, c.name.c_str(), c.queues.size(),
            (unsigned long long)c.sq_doorbells, (unsigned long long)c.cq_doorbells,
            (unsigned long long)c.reads, (unsigned long long)c.writes,
            (unsigned long long)c.bytes, (unsigned long long)done,
            done ? c.latency_ps / 1000.0 / done : 0.0,
            done ? c.lag_ps / 1000.0 / done : 0.0, c.max_lag_ps / 1000.0,
            (unsigned long long)max_inflight, (unsigned long long)c.cq_blocked);
    fprintf(f,
            "gids_nvme_lifecycle[%llu] fetches=%llu busy_ps=%llu "
            "rate_wait_ps=%llu rate_bound=%llu area_ps=%llu area_at_ps=%llu "
            "in_device=%llu first_fetch_ps=%llu last_post_ps=%llu "
            "consumed=%llu consume_lag_ps=%llu\n",
            (unsigned long long)c.id, (unsigned long long)c.fetches,
            (unsigned long long)c.busy_ps, (unsigned long long)c.rate_wait_ps,
            (unsigned long long)c.rate_bound, (unsigned long long)c.area_ps,
            (unsigned long long)c.area_at_ps, (unsigned long long)c.in_device,
            (unsigned long long)c.first_fetch_ps,
            (unsigned long long)c.last_post_ps, (unsigned long long)c.consumed,
            (unsigned long long)c.consume_lag_ps);
  }
  if (m_timing.link_ps_per_byte)
    fprintf(f,
            "gids_nvme_link ps_per_byte=%llu d2g_bytes=%llu d2g_wait_ps=%llu "
            "d2g_bound=%llu d2g_end_ps=%llu g2d_bytes=%llu g2d_wait_ps=%llu "
            "g2d_bound=%llu g2d_end_ps=%llu\n",
            (unsigned long long)m_timing.link_ps_per_byte,
            (unsigned long long)m_link_bytes[0], (unsigned long long)m_link_wait_ps[0],
            (unsigned long long)m_link_bound[0], (unsigned long long)m_link_vclock_ps[0],
            (unsigned long long)m_link_bytes[1], (unsigned long long)m_link_wait_ps[1],
            (unsigned long long)m_link_bound[1], (unsigned long long)m_link_vclock_ps[1]);
}
