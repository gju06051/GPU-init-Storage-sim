#ifndef GIDS_PAGE_CACHE_H
#define GIDS_PAGE_CACHE_H

#include <cstdint>
#include <optional>
#include <unordered_map>
#include <vector>

#include "gids_storage_backend.h"

namespace gids {

class bam_queue_model;

enum class page_state {
  invalid,
  busy,
  valid,
  dirty,
};

enum class cache_access_status {
  hit,
  miss_issued,
  busy_wait,
  queue_full,
};

enum class cache_replacement_policy {
  clock,
  lru,
};

struct page_cache_config {
  uint64_t page_size = 4096;
  uint64_t storage_block_size = 512;
  uint32_t cache_pages = 1;
  uint32_t num_queues = 1;
  uint64_t hit_latency_cycles = 0;
  uint64_t miss_issue_cycles = 0;
  uint64_t busy_wait_cycles = 0;
  uint64_t fill_latency_cycles = 0;
  uint64_t metadata_latency_cycles = 0;
  uint64_t metadata_bytes = 64;
  uint64_t metadata_bw_bytes_per_cycle = 0;
  cache_replacement_policy replacement_policy =
      cache_replacement_policy::clock;
};

struct page_cache_stats {
  uint64_t accesses = 0;
  uint64_t cache_probes = 0;
  uint64_t hits = 0;
  uint64_t misses = 0;
  uint64_t busy_waits = 0;
  uint64_t queue_full_stalls = 0;
  uint64_t evictions = 0;
  uint64_t dirty_evictions = 0;
  uint64_t storage_read_requests = 0;
  uint64_t storage_writeback_requests = 0;
  uint64_t storage_writeback_completions = 0;
  uint64_t storage_writeback_bytes = 0;
  uint64_t hbm_fill_requests = 0;
  uint64_t hbm_fill_bytes = 0;
  uint64_t max_waiters_per_page = 0;

  uint64_t hit_latency_cycles = 0;
  uint64_t miss_issue_cycles = 0;
  uint64_t busy_wait_cycles = 0;
  uint64_t fill_latency_cycles = 0;
  uint64_t writeback_latency_cycles = 0;
  uint64_t total_cache_cycles = 0;
  uint64_t metadata_requests = 0;
  uint64_t metadata_bytes = 0;
  uint64_t metadata_service_cycles = 0;
  uint64_t metadata_queue_delay_cycles = 0;
  uint64_t metadata_max_queue_delay = 0;
  uint64_t replacement_scans = 0;
  uint64_t replacement_second_chances = 0;
};

struct page_cache_access {
  cache_access_status status = cache_access_status::hit;
  uint64_t storage_page = 0;
  uint32_t cache_slot = 0;
  uint32_t merged_count = 1;
  std::optional<uint64_t> request_id;
  uint64_t visible_cycle = 0;
};

class page_cache {
 public:
  page_cache(page_cache_config config, fixed_latency_storage_backend &backend);
  page_cache(page_cache_config config, fixed_latency_storage_backend &backend,
             bam_queue_model *queue_model);

  const page_cache_config &config() const { return m_config; }
  const page_cache_stats &stats() const { return m_stats; }

  page_cache_access access_read(uint64_t storage_page, uint64_t current_cycle);
  page_cache_access access_read_group(uint64_t storage_page,
                                      uint32_t merged_count,
                                      uint64_t current_cycle);
  page_cache_access access_write(uint64_t storage_page, uint64_t current_cycle);
  page_cache_access access_write_group(uint64_t storage_page,
                                       uint32_t merged_count,
                                       uint64_t current_cycle);
  bool complete_fill(const storage_completion &completion);

  bool contains_valid(uint64_t storage_page) const;
  bool contains_busy(uint64_t storage_page) const;
  uint64_t last_touch_cycle(uint64_t storage_page) const;
  double hit_rate() const;

 private:
  struct cache_entry {
    page_state state = page_state::invalid;
    uint64_t storage_page = 0;
    uint64_t owner_request_id = 0;
    uint64_t waiter_count = 0;
    uint64_t last_touch_cycle = 0;
    bool referenced = false;
    bool pending_dirty = false;
  };

  page_cache_access access_page(uint64_t storage_page, uint32_t merged_count,
                                uint64_t current_cycle, bool is_write);
  std::optional<uint32_t> select_slot();
  uint64_t schedule_metadata_ready(uint64_t dispatch_cycle, uint64_t bytes);
  uint32_t queue_for_page(uint64_t storage_page) const;
  uint64_t storage_lba(uint64_t storage_page) const;

  page_cache_config m_config;
  fixed_latency_storage_backend &m_backend;
  bam_queue_model *m_queue_model = nullptr;
  page_cache_stats m_stats;
  std::vector<cache_entry> m_entries;
  std::unordered_map<uint64_t, uint32_t> m_tag_to_slot;
  uint32_t m_next_victim = 0;
  uint64_t m_metadata_next_ready = 0;
};

}  // namespace gids

#endif  // GIDS_PAGE_CACHE_H
