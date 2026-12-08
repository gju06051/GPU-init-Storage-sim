#include "gids_async.h"
#include "gpu-sim.h"
#include "mem_fetch.h"
#include "gids_storage_registry.h"
#include "../cuda-sim/memory.h"
#include <algorithm>
#include <cassert>
#include <cstdio>
#include <cstdlib>

namespace {
const char *phase_names[] = {"prepare", "dma", "admission", "device", "cq", "ready"};
unsigned latency_bin(uint64_t cycles) {
  unsigned bin = 0;
  while (cycles > 1 && bin < 63) { cycles >>= 1; ++bin; }
  return bin;
}
}

void gids_async_engine::trace(gpgpu_sim *gpu, const request &r, const char *event) {
  if (!trace_configured) {
    trace_configured = true;
    const char *value = getenv("GIDS_ASYNC_TRACE_LIMIT");
    if (value) {
      char *end = nullptr;
      const auto parsed = strtoull(value, &end, 10);
      if (!*value || *end || parsed > 4096) {
        fprintf(stderr, "GIDS_ASYNC_TRACE_LIMIT must be 0..4096\n"); abort();
      }
      trace_limit = parsed;
    }
  }
  if (traced >= trace_limit) return;
  ++traced;
  printf("GIDS async event: cycle=%llu owner=%llu qp=%u cid=%u generation=%llu event=%s\n",
         (unsigned long long)gpu->global_cycle(), (unsigned long long)r.owner, r.qp,
         unsigned(r.token & 65535), (unsigned long long)(r.token >> 16), event);
}

void gids_async_engine::transition(gpgpu_sim *gpu, request &r, phase next) {
  const auto now = gpu->global_cycle();
  assert(now >= r.phase_cycle && phase_live[r.state]);
  r.phase_cycles[r.state] += now - r.phase_cycle;
  --phase_live[r.state]; ++phase_live[next];
  r.state = next; r.phase_cycle = now;
  trace(gpu, r, phase_names[next]);
}

void gids_async_engine::retire(gpgpu_sim *gpu, key id, bool abandoned) {
  auto found = requests.find(id); assert(found != requests.end());
  auto &r = found->second;
  assert(r.state == ready && phase_live[ready]);
  r.phase_cycles[ready] += gpu->global_cycle() - r.phase_cycle;
  for (unsigned i = 0; i < 6; ++i) ++histograms[i][latency_bin(r.phase_cycles[i])];
  ++histograms[6][latency_bin(gpu->global_cycle() - r.submit_cycle)];
  --phase_live[ready];
  if (abandoned) ++reaped;
  else if (r.cancelled) ++cancelled;
  else ++consumed;
  trace(gpu, r, abandoned ? "reaped" : r.cancelled ? "cancelled" : "consumed");
  for (uint64_t line = r.buffer_addr; line < r.buffer_addr + r.bytes; line += 128) {
    auto it = buffer_lines.find(line); assert(it != buffer_lines.end());
    it->second.erase(id); if (it->second.empty()) buffer_lines.erase(it);
  }
  auto owner = owners.find(r.owner); assert(owner != owners.end());
  owner->second.erase(id); if (owner->second.empty()) owners.erase(owner);
  requests.erase(found);
}

void gids_async_engine::owner_exit(gpgpu_sim *gpu, uint64_t owner) {
  auto it = owners.find(owner);
  if (it == owners.end()) return;
  const auto ids = it->second;
  for (const auto &id : ids) {
    auto &r = requests.at(id);
    if (r.abandoned) continue;
    r.abandoned = true; ++leaks;
    trace(gpu, r, "owner_exit_leak");
    if (r.state == ready) {
      assert(tokens.poll(r.qp, r.token, r.owner, true) == 1);
      retire(gpu, id, true);
    }
  }
}

uint64_t gids_async_engine::call(gpgpu_sim *gpu, uint64_t owner, unsigned sid,
                                unsigned wid, const uint64_t a[8]) {
  const uint64_t bad = gids_async_tokens::error;
  const auto reject = [&](const char *reason) {
    ++invalid;
    fprintf(stderr, "GIDS async submit rejected: %s qp=%llu bytes=%llu depth=%llu\n", reason,
            (unsigned long long)a[1], (unsigned long long)a[4], (unsigned long long)a[5]);
    return bad;
  };
  if (a[1] > 65535) { ++invalid; return bad; }
  const unsigned qp = a[1];
  if (a[0] == 3) {
    auto it = requests.find({qp, a[6]});
    if (it == requests.end() || it->second.owner != owner) { ++invalid; return bad; }
    it->second.cancelled = true;
    trace(gpu, it->second, "cancel_requested");
    // Soft cancellation: no physical event is freed while it owns a callback.
    // Poll to terminal status 2 before reusing the buffer. Writes are not rolled back.
    return 0;
  }
  if (a[0] == 1 || a[0] == 2) {
    ++polls;
    const int result = tokens.poll(qp, a[6], owner, a[0] == 1);
    if (result < 0) { ++invalid; return bad; }
    if (!result) ++pending_polls;
    if (result == 1 && a[0] == 1) {
      const bool was_cancelled = requests.at({qp, a[6]}).cancelled;
      retire(gpu, {qp, a[6]}, false);
      return was_cancelled ? 2 : 1;
    }
    if (result == 1 && requests.at({qp, a[6]}).cancelled) return 2;
    return result;
  }
  if (a[0] != 0 || a[4] < 32 || a[4] > 65536 || a[4] % 32 || !a[5] || a[5] > 65535 ||
      (a[7] & ~uint64_t(3)) || a[3] % 128 ||
      a[2] > bad - a[4] || a[3] > bad - a[4]) return reject("invalid_arguments");
  const unsigned tpc = gpu->getShaderCoreConfig()->sid_to_cluster(sid);
  auto *partition = gpu->gids_memory_partition_for_addr_ptr(a[2], tpc);
  if (!partition || !partition->gids_async_supported(qp, a[5], a[4]) ||
      gpu->getMemoryConfig()->m_L2_config.disabled()) return reject("unsupported_geometry");
  // Source must be in a live typed storage registration, destination/source
  // DMA buffer must be ordinary global memory, and ranges must not overflow.
  std::vector<gids::api::storage_registration> windows;
  uint64_t generation = 0;
  gids::api::simulator_storage_registry().snapshot_if_changed(&generation, &windows);
  bool registered = false;
  for (const auto &window : windows) {
    if (a[2] >= window.address && a[2] - window.address <= window.bytes &&
        a[4] <= window.bytes - (a[2] - window.address) &&
        (window.storage_offset + (a[2] - window.address)) % a[4] == 0) registered = true;
    if (a[3] < window.address + window.bytes && window.address < a[3] + a[4]) {
      return reject("DMA_buffer_overlaps_storage");
    }
  }
  if (!registered || a[3] < GLOBAL_HEAP_START) return reject("unregistered_or_unaligned_storage_or_invalid_buffer");
  // Reject conflicting concurrent DMA destinations/sources at cache-line
  // granularity. Identical read replicas (BaM iodepth) are explicitly safe.
  for (uint64_t line = a[3]; line < a[3] + a[4]; line += 128) {
    const auto it = buffer_lines.find(line);
    if (it == buffer_lines.end()) continue;
    for (const auto &id : it->second) {
      const auto &other = requests.at(id);
      if (other.write || (a[7] & 1) || other.storage_addr != a[2] ||
          other.buffer_addr != a[3] || other.bytes != a[4]) {
        ++conflicts; return reject("overlapping_DMA_buffer");
      }
    }
  }
  const uint64_t token = tokens.submit(qp, a[5], owner, (a[7] & 2) != 0);
  if (!token) { ++busy; return 0; }
  if (token == bad) { ++invalid; return bad; }
  request req;
  req.qp = qp; req.sid = sid; req.wid = wid; req.tpc = tpc; req.bytes = a[4];
  req.token = token; req.owner = owner; req.storage_addr = a[2]; req.buffer_addr = a[3];
  req.write = a[7] & 1; req.state = req.write ? prepare : storage;
  req.submit_cycle = gpu->global_cycle();
  req.phase_cycle = req.submit_cycle;
  req.payload.resize(req.bytes);
  auto inserted = requests.emplace(std::make_pair(qp, token), std::move(req));
  assert(inserted.second);
  work.push_back(&inserted.first->second);
  const key id{qp, token};
  owners[owner].insert(id);
  for (uint64_t line = a[3]; line < a[3] + a[4]; line += 128) buffer_lines[line].insert(id);
  ++phase_live[inserted.first->second.state];
  trace(gpu, inserted.first->second, "submit");
  ++submitted;
  max_live = std::max(max_live, uint64_t(requests.size()));
  return token;
}

void gids_async_engine::cycle(gpgpu_sim *gpu) {
  // Bounded round-robin: a busy QP or native port cannot head-of-line block
  // independent requests. Each request issues at most one 32B DMA per tick.
  const size_t count = work.size();
  for (size_t i = 0; i < count; ++i) {
    request *r = work.front(); work.pop_front();
    if (r->state == prepare) {
      bool clean = true;
      for (unsigned offset = 0; offset < r->bytes; offset += 128) {
        // The DMA engine targets the buffer's physical lines (identity when
        // address translation is off).
        auto addr = gpu->vm_device_physical(r->buffer_addr + offset);
        auto *p = gpu->gids_memory_partition_for_addr_ptr(addr, r->tpc);
        if (!p->gids_async_prepare_line(addr, r->tpc)) clean = false;
      }
      if (clean) transition(gpu, *r, dma);
    }
    if (r->state == dma) {
      if (r->issued < r->bytes) {
        const auto addr = gpu->vm_device_physical(r->buffer_addr + r->issued);
        auto *p = gpu->gids_memory_partition_for_addr_ptr(addr, r->tpc);
        if (p->issue_gids_native_dram_access(nullptr, r, false, addr, 32, !r->write,
                                             r->tpc, GIDS_ORIGIN_SSD_DMA, true)) {
          r->issued += 32; dma_issued_bytes += 32;
        }
      }
      if (r->completed == r->bytes) {
        if (r->write) {
          gpu->get_global_memory()->read(r->buffer_addr, r->bytes, r->payload.data());
          transition(gpu, *r, storage);
        } else {
          gpu->get_global_memory()->write(r->buffer_addr, r->bytes, r->payload.data(), nullptr, nullptr);
          transition(gpu, *r, await_cq);
        }
      }
    }
    if (r->state == storage) {
      auto *p = gpu->gids_memory_partition_for_addr_ptr(r->storage_addr, r->tpc);
      unsigned long long page = 0, offset = 0;
      assert(p->gids_pre_l2_storage_mapping(r->storage_addr, 32, &page, &offset));
      mem_access_t access(r->write ? GLOBAL_ACC_W : GLOBAL_ACC_R, r->storage_addr, 32,
                          r->write, gpu->gpgpu_ctx);
      auto *mf = new mem_fetch(access, nullptr, 0, r->write ? WRITE_PACKET_SIZE : READ_PACKET_SIZE,
                               r->wid, r->sid, r->tpc, gpu->getMemoryConfig(), gpu->global_cycle());
      mf->gids_async_token = r->token; mf->gids_async_qp = r->qp;
      mf->set_gids_pre_l2_direct(true); mf->set_gids_storage_mapping(page, offset);
      if (p->gids_pre_l2_full(mf)) { ++admission_wait; delete mf; }
      else { p->push_gids_pre_l2(mf); transition(gpu, *r, in_storage); }
    }
    if (r->state == prepare || r->state == dma || r->state == storage) work.push_back(r);
  }
}

bool gids_async_engine::data_visible(gpgpu_sim *gpu, mem_fetch *mf) {
  auto &r = requests.at({mf->gids_async_qp, mf->gids_async_token});
  if (r.state == in_storage) {
    if (r.write) {
      assert(r.completed == r.bytes);
      gpu->get_global_memory()->write(r.storage_addr, r.bytes, r.payload.data(), nullptr, nullptr);
      transition(gpu, r, await_cq);
    } else {
      gpu->get_global_memory()->read(r.storage_addr, r.bytes, r.payload.data());
      transition(gpu, r, prepare);
      work.push_back(&r);
    }
  }
  return r.state == await_cq;
}

void gids_async_engine::storage_complete(gpgpu_sim *gpu, mem_fetch *mf) {
  auto &r = requests.at({mf->gids_async_qp, mf->gids_async_token});
  assert(r.state == await_cq && r.completed == r.bytes);
  transition(gpu, r, ready);
  assert(tokens.complete(r.qp, r.token));
  ++completed;
  latency_sum += gpu->global_cycle() - r.submit_cycle;
  // DMA payload is no longer needed while a completed token awaits its owner.
  std::vector<unsigned char>().swap(r.payload);
  if (r.abandoned) {
    const key id{r.qp, r.token};
    assert(tokens.poll(r.qp, r.token, r.owner, true) == 1);
    retire(gpu, id, true);
  }
}

void gids_async_engine::dma_complete(void *event, unsigned bytes) {
  auto *r = static_cast<request *>(event);
  assert(r->state == dma && r->completed + bytes <= r->issued);
  r->completed += bytes;
  dma_completed_bytes += bytes;
}

void gids_async_engine::print() const {
  if (!submitted && !invalid) return;
  printf("GIDS async API: submitted=%llu completed=%llu consumed=%llu live=%llu max_live=%llu "
         "busy=%llu invalid=%llu polls=%llu pending_polls=%llu dma_issued_bytes=%llu "
         "dma_completed_bytes=%llu latency_sum=%llu pending=%zu leaks=%llu reaped=%llu cancelled=%llu conflicts=%llu admission_wait=%llu\n",
         (unsigned long long)submitted, (unsigned long long)completed, (unsigned long long)consumed,
         (unsigned long long)requests.size(), (unsigned long long)max_live, (unsigned long long)busy,
         (unsigned long long)invalid, (unsigned long long)polls, (unsigned long long)pending_polls,
         (unsigned long long)dma_issued_bytes, (unsigned long long)dma_completed_bytes,
         (unsigned long long)latency_sum, static_cast<size_t>(submitted - completed),
         (unsigned long long)leaks, (unsigned long long)reaped, (unsigned long long)cancelled,
         (unsigned long long)conflicts, (unsigned long long)admission_wait);
  for (unsigned phase = 0; phase < 7; ++phase) {
    printf("GIDS async histogram: phase=%s bins_log2=", phase < 6 ? phase_names[phase] : "total");
    for (unsigned bin = 0; bin < 64; ++bin)
      printf("%s%llu", bin ? "," : "", (unsigned long long)histograms[phase][bin]);
    printf("\n");
  }
}

void gids_async_engine::progress(FILE *fp, uint64_t cycle) const {
  fprintf(fp, "\"async\":{\"submitted\":%llu,\"completed\":%llu,\"consumed\":%llu,\"live\":%zu,\"pending\":%llu,\"leaks\":%llu,\"reaped\":%llu,\"cancelled\":%llu,\"busy\":%llu,\"conflicts\":%llu,\"censored\":%zu",
          (unsigned long long)submitted, (unsigned long long)completed, (unsigned long long)consumed,
          requests.size(), (unsigned long long)(submitted-completed), (unsigned long long)leaks,
          (unsigned long long)reaped, (unsigned long long)cancelled, (unsigned long long)busy,
          (unsigned long long)conflicts, requests.size());
  for (unsigned i=0; i<6; ++i) fprintf(fp, ",\"wait_%s\":%llu", phase_names[i], (unsigned long long)phase_live[i]);
  fprintf(fp, ",\"observed_cycle\":%llu}", (unsigned long long)cycle);
}
