#include "gids_page_cache.h"

#include "gids_queue_model.h"

#include <algorithm>
#include <stdexcept>

namespace gids {

namespace {

void add_cache_cycles(page_cache_stats &stats, uint64_t cycles) {
  stats.total_cache_cycles += cycles;
}

}  // namespace

page_cache::page_cache(page_cache_config config,
                       fixed_latency_storage_backend &backend)
    : page_cache(config, backend, nullptr) {}

page_cache::page_cache(page_cache_config config,
                       fixed_latency_storage_backend &backend,
                       bam_queue_model *queue_model)
    : m_config(config), m_backend(backend), m_queue_model(queue_model) {
  if (m_config.page_size == 0) {
    throw std::invalid_argument("GIDS page cache requires page_size > 0");
  }
  if (m_config.storage_block_size == 0) {
    throw std::invalid_argument(
        "GIDS page cache requires storage_block_size > 0");
  }
  if (m_config.page_size % m_config.storage_block_size != 0) {
    throw std::invalid_argument(
        "GIDS page cache requires page_size to be divisible by block size");
  }
  if (m_config.cache_pages == 0) {
    throw std::invalid_argument("GIDS page cache requires cache_pages > 0");
  }
  if (m_config.num_queues == 0) {
    throw std::invalid_argument("GIDS page cache requires num_queues > 0");
  }
  if (m_config.metadata_bytes == 0) m_config.metadata_bytes = 64;
  m_entries.resize(m_config.cache_pages);
}

page_cache_access page_cache::access_read(uint64_t storage_page,
                                          uint64_t current_cycle) {
  return access_read_group(storage_page, 1, current_cycle);
}

page_cache_access page_cache::access_read_group(uint64_t storage_page,
                                                uint32_t merged_count,
                                                uint64_t current_cycle) {
  return access_page(storage_page, merged_count, current_cycle, false);
}

page_cache_access page_cache::access_write(uint64_t storage_page,
                                           uint64_t current_cycle) {
  return access_write_group(storage_page, 1, current_cycle);
}

page_cache_access page_cache::access_write_group(uint64_t storage_page,
                                                 uint32_t merged_count,
                                                 uint64_t current_cycle) {
  return access_page(storage_page, merged_count, current_cycle, true);
}

page_cache_access page_cache::access_page(uint64_t storage_page,
                                          uint32_t merged_count,
                                          uint64_t current_cycle,
                                          bool is_write) {
  if (merged_count == 0) merged_count = 1;
  m_stats.accesses += merged_count;
  m_stats.cache_probes++;
  uint64_t metadata_ready =
      schedule_metadata_ready(current_cycle, m_config.metadata_bytes);
  auto found = m_tag_to_slot.find(storage_page);
  if (found != m_tag_to_slot.end()) {
    cache_entry &entry = m_entries[found->second];
    if (entry.state == page_state::valid || entry.state == page_state::dirty) {
      m_stats.hits += merged_count;
      if (is_write) entry.state = page_state::dirty;
      entry.last_touch_cycle = metadata_ready;
      entry.referenced = true;
      m_stats.hit_latency_cycles += m_config.hit_latency_cycles;
      add_cache_cycles(m_stats, m_config.hit_latency_cycles);
      return {cache_access_status::hit, storage_page, found->second, merged_count,
              std::nullopt, metadata_ready + m_config.hit_latency_cycles};
    }
    if (entry.state == page_state::busy) {
      m_stats.busy_waits += merged_count;
      entry.waiter_count += merged_count;
      entry.pending_dirty = entry.pending_dirty || is_write;
      m_stats.max_waiters_per_page =
          std::max(m_stats.max_waiters_per_page, entry.waiter_count);
      m_stats.busy_wait_cycles += m_config.busy_wait_cycles;
      add_cache_cycles(m_stats, m_config.busy_wait_cycles);
      return {cache_access_status::busy_wait, storage_page, found->second,
              merged_count, entry.owner_request_id,
              metadata_ready + m_config.busy_wait_cycles};
    }
  }

  uint64_t replacement_scans_before = m_stats.replacement_scans;
  std::optional<uint32_t> maybe_slot = select_slot();
  if (!maybe_slot) {
    m_stats.queue_full_stalls++;
    return {cache_access_status::queue_full, storage_page, 0, merged_count,
            std::nullopt, current_cycle};
  }
  uint64_t replacement_scans =
      m_stats.replacement_scans - replacement_scans_before;
  if (replacement_scans > 0) {
    metadata_ready = schedule_metadata_ready(
        metadata_ready, replacement_scans * m_config.metadata_bytes);
  }

  uint32_t slot = *maybe_slot;
  uint32_t queue_id = queue_for_page(storage_page);
  uint64_t submit_cycle = metadata_ready + m_config.miss_issue_cycles;
  std::optional<queue_submission> queue_submission;
  if (m_queue_model) {
    if (!m_backend.can_accept(queue_id)) {
      m_stats.queue_full_stalls++;
      return {cache_access_status::queue_full, storage_page, slot, merged_count,
              std::nullopt, current_cycle};
    }

    queue_submission = m_queue_model->submit(queue_id, submit_cycle);
    if (!queue_submission) {
      m_stats.queue_full_stalls++;
      return {cache_access_status::queue_full, storage_page, slot, merged_count,
              std::nullopt, current_cycle};
    }
    submit_cycle = queue_submission->visible_cycle;
  }

  storage_request request;
  request.queue_id = queue_id;
  if (queue_submission) request.cid = queue_submission->cid;
  request.op = storage_op::read;
  request.storage_lba = storage_lba(storage_page);
  request.n_blocks =
      static_cast<uint32_t>(m_config.page_size / m_config.storage_block_size);
  request.bytes = m_config.page_size;
  request.target_cache_slot = slot;

  cache_entry &entry = m_entries[slot];
  if (entry.state == page_state::valid || entry.state == page_state::dirty) {
    if (entry.state == page_state::dirty) {
      uint32_t queue_depth = m_backend.config().queue_depth;
      if (queue_depth != 0 &&
          m_backend.sq_occupancy(queue_id) + 2 > queue_depth) {
        if (m_queue_model && queue_submission) {
          m_queue_model->cancel_submission(queue_id, queue_submission->cid);
        }
        m_stats.queue_full_stalls++;
        return {cache_access_status::queue_full, storage_page, slot,
                merged_count, std::nullopt, current_cycle};
      }
      storage_request writeback;
      writeback.queue_id = queue_id;
      writeback.op = storage_op::write;
      writeback.storage_lba = storage_lba(entry.storage_page);
      writeback.n_blocks =
          static_cast<uint32_t>(m_config.page_size /
                                m_config.storage_block_size);
      writeback.bytes = m_config.page_size;
      writeback.target_cache_slot = slot;
      std::optional<uint64_t> writeback_id =
          m_backend.submit(writeback, submit_cycle);
      if (!writeback_id) {
        if (m_queue_model && queue_submission) {
          m_queue_model->cancel_submission(queue_id, queue_submission->cid);
        }
        m_stats.queue_full_stalls++;
        return {cache_access_status::queue_full, storage_page, slot,
                merged_count, std::nullopt, current_cycle};
      }
      m_stats.dirty_evictions++;
      m_stats.storage_writeback_requests++;
      m_stats.storage_writeback_bytes += m_config.page_size;
      m_stats.writeback_latency_cycles += m_backend.config().latency_cycles;
      add_cache_cycles(m_stats, m_backend.config().latency_cycles);
      submit_cycle += m_backend.config().latency_cycles;
    }
    m_stats.evictions++;
  }

  std::optional<uint64_t> request_id =
      m_backend.submit(request, submit_cycle);
  if (!request_id) {
    if (m_queue_model && queue_submission) {
      m_queue_model->cancel_submission(queue_id, queue_submission->cid);
    }
    m_stats.queue_full_stalls++;
    return {cache_access_status::queue_full, storage_page, slot, merged_count,
            std::nullopt, current_cycle};
  }
  if (entry.state == page_state::valid || entry.state == page_state::dirty) {
    m_tag_to_slot.erase(entry.storage_page);
  }

  entry.state = page_state::busy;
  entry.storage_page = storage_page;
  entry.owner_request_id = *request_id;
  entry.waiter_count = merged_count;
  entry.last_touch_cycle = metadata_ready;
  entry.referenced = true;
  entry.pending_dirty = is_write;
  m_tag_to_slot[storage_page] = slot;

  m_stats.misses += merged_count;
  m_stats.storage_read_requests++;
  m_stats.miss_issue_cycles += m_config.miss_issue_cycles;
  add_cache_cycles(m_stats, m_config.miss_issue_cycles);
  m_stats.max_waiters_per_page =
      std::max(m_stats.max_waiters_per_page, entry.waiter_count);
  return {cache_access_status::miss_issued, storage_page, slot, merged_count,
          request_id, submit_cycle};
}

bool page_cache::complete_fill(const storage_completion &completion) {
  if (completion.request.op == storage_op::write) {
    m_stats.storage_writeback_completions++;
    return true;
  }

  uint64_t slot64 = completion.request.target_cache_slot;
  if (slot64 >= m_entries.size()) return false;
  uint32_t slot = static_cast<uint32_t>(slot64);
  cache_entry &entry = m_entries[slot];
  if (entry.state != page_state::busy) return false;
  if (entry.owner_request_id != completion.request.request_id) return false;

  uint64_t fill_cycle = completion.completion_cycle;
  if (m_queue_model) {
    std::optional<queue_completion> cq_entry =
        m_queue_model->complete_to_cq(completion.request.queue_id,
                                      completion.request.cid,
                                      completion.completion_cycle);
    if (!cq_entry) return false;

    std::optional<queue_completion> observed =
        m_queue_model->poll_completion(cq_entry->queue_id, cq_entry->cid,
                                       cq_entry->visible_cycle);
    if (!observed) return false;
    if (!m_queue_model->dequeue_completion(observed->queue_id, observed->cid,
                                           observed->visible_cycle)) {
      return false;
    }
    fill_cycle = observed->visible_cycle;
  }
  fill_cycle += m_config.fill_latency_cycles;

  entry.state = entry.pending_dirty ? page_state::dirty : page_state::valid;
  entry.pending_dirty = false;
  entry.owner_request_id = 0;
  entry.waiter_count = 0;
  entry.last_touch_cycle = fill_cycle;
  entry.referenced = true;
  m_stats.hbm_fill_requests++;
  m_stats.hbm_fill_bytes += m_config.page_size;
  m_stats.fill_latency_cycles += m_config.fill_latency_cycles;
  add_cache_cycles(m_stats, m_config.fill_latency_cycles);
  return true;
}

bool page_cache::contains_valid(uint64_t storage_page) const {
  auto found = m_tag_to_slot.find(storage_page);
  if (found == m_tag_to_slot.end()) return false;
  const cache_entry &entry = m_entries[found->second];
  return entry.state == page_state::valid || entry.state == page_state::dirty;
}

bool page_cache::contains_busy(uint64_t storage_page) const {
  auto found = m_tag_to_slot.find(storage_page);
  if (found == m_tag_to_slot.end()) return false;
  return m_entries[found->second].state == page_state::busy;
}

uint64_t page_cache::last_touch_cycle(uint64_t storage_page) const {
  auto found = m_tag_to_slot.find(storage_page);
  if (found == m_tag_to_slot.end()) return 0;
  return m_entries[found->second].last_touch_cycle;
}

double page_cache::hit_rate() const {
  if (m_stats.accesses == 0) return 0.0;
  return static_cast<double>(m_stats.hits) /
         static_cast<double>(m_stats.accesses);
}

std::optional<uint32_t> page_cache::select_slot() {
  for (uint32_t i = 0; i < m_entries.size(); ++i) {
    if (m_entries[i].state == page_state::invalid) {
      m_next_victim = (i + 1) % static_cast<uint32_t>(m_entries.size());
      return i;
    }
  }

  if (m_config.replacement_policy == cache_replacement_policy::lru) {
    bool found = false;
    uint32_t victim = 0;
    uint64_t oldest = 0;
    for (uint32_t slot = 0; slot < m_entries.size(); ++slot) {
      cache_entry &entry = m_entries[slot];
      m_stats.replacement_scans++;
      if (entry.state == page_state::busy) continue;
      if (!found || entry.last_touch_cycle < oldest) {
        found = true;
        victim = slot;
        oldest = entry.last_touch_cycle;
      }
    }
    if (!found) return std::nullopt;
    m_next_victim = (victim + 1) % static_cast<uint32_t>(m_entries.size());
    return victim;
  }

  const uint32_t scan_limit =
      static_cast<uint32_t>(m_entries.size() * 2);
  for (uint32_t probe = 0; probe < scan_limit; ++probe) {
    uint32_t slot = m_next_victim % static_cast<uint32_t>(m_entries.size());
    m_next_victim = (m_next_victim + 1) %
                    static_cast<uint32_t>(m_entries.size());
    cache_entry &entry = m_entries[slot];
    m_stats.replacement_scans++;
    if (entry.state == page_state::busy) continue;
    if (entry.referenced) {
      entry.referenced = false;
      m_stats.replacement_second_chances++;
      continue;
    }
    return slot;
  }
  return std::nullopt;
}

uint64_t page_cache::schedule_metadata_ready(uint64_t dispatch_cycle,
                                             uint64_t bytes) {
  if (bytes == 0) bytes = m_config.metadata_bytes;
  uint64_t bandwidth_cycles = 0;
  if (m_config.metadata_bw_bytes_per_cycle > 0) {
    bandwidth_cycles =
        (bytes + m_config.metadata_bw_bytes_per_cycle - 1) /
        m_config.metadata_bw_bytes_per_cycle;
    if (bandwidth_cycles == 0) bandwidth_cycles = 1;
  }
  uint64_t service_cycles =
      m_config.metadata_latency_cycles + bandwidth_cycles;
  uint64_t start_cycle = std::max(dispatch_cycle, m_metadata_next_ready);
  uint64_t queue_delay =
      start_cycle >= dispatch_cycle ? start_cycle - dispatch_cycle : 0;
  uint64_t ready_cycle = start_cycle + service_cycles;
  m_metadata_next_ready = ready_cycle;

  m_stats.metadata_requests++;
  m_stats.metadata_bytes += bytes;
  m_stats.metadata_service_cycles += service_cycles;
  m_stats.metadata_queue_delay_cycles += queue_delay;
  m_stats.metadata_max_queue_delay =
      std::max(m_stats.metadata_max_queue_delay, queue_delay);
  add_cache_cycles(m_stats, service_cycles + queue_delay);
  return ready_cycle;
}

uint32_t page_cache::queue_for_page(uint64_t storage_page) const {
  return static_cast<uint32_t>(storage_page % m_config.num_queues);
}

uint64_t page_cache::storage_lba(uint64_t storage_page) const {
  return (storage_page * m_config.page_size) / m_config.storage_block_size;
}

}  // namespace gids
