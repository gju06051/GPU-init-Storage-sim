#ifndef GIDS_STORAGE_BACKEND_H
#define GIDS_STORAGE_BACKEND_H

#include <cstdint>
#include <deque>
#include <optional>
#include <vector>

namespace gids {

enum class storage_op {
  read,
  write,
};

const char *to_string(storage_op op);

struct storage_request {
  uint64_t request_id = 0;
  uint32_t queue_id = 0;
  uint16_t cid = 0;
  storage_op op = storage_op::read;
  uint64_t storage_lba = 0;
  uint32_t n_blocks = 0;
  uint64_t bytes = 0;
  uint64_t target_cache_slot = 0;
  void *payload = nullptr;
};

struct storage_completion {
  storage_request request;
  uint64_t enqueue_cycle = 0;
  uint64_t dispatch_cycle = 0;
  uint64_t completion_cycle = 0;
};

struct storage_backend_config {
  uint64_t latency_cycles = 0;
  uint32_t queue_depth = 128;
  uint64_t page_size = 4096;
  uint64_t storage_block_size = 512;
  uint32_t num_queues = 1;
  double target_miops = 0.0;
  uint64_t target_miops_unit_bytes = 512;
  uint32_t num_sched_instances = 1;
  uint64_t swarmio_io_unit_bytes = 0;
  uint64_t swarmio_read_min_latency_cycles = 0;
  uint64_t swarmio_write_min_latency_cycles = 0;
  uint64_t swarmio_read_sched_cycles = 0;
  uint64_t swarmio_write_sched_cycles = 0;
  uint32_t swarmio_num_service_units = 16;
  uint32_t swarmio_workers_per_service_unit = 1;
  uint32_t swarmio_max_fetch_sqes = 1024;
  uint32_t swarmio_worker_queue_size = 32768;
  uint32_t swarmio_dma_batch_size = 16;
  uint32_t swarmio_dma_descs_per_worker = 32;
  bool swarmio_aggregated_timing = true;
  double swarmio_dsa_peak_miops = 10.0;
  uint32_t swarmio_service_units_per_dsa = 4;
  double swarmio_sustained_efficiency = 0.966;
  double swarmio_nonaggregated_timing_cap_miops = 11.1;

  static storage_backend_config from_env();
};

struct storage_backend_stats {
  uint64_t submit_attempts = 0;
  uint64_t accepted = 0;
  uint64_t completed = 0;
  uint64_t rejected_bad_queue = 0;
  uint64_t rejected_queue_full = 0;
  uint64_t rejected_worker_queue_full = 0;

  uint64_t read_requests = 0;
  uint64_t write_requests = 0;
  uint64_t bytes_read = 0;
  uint64_t bytes_written = 0;

  uint64_t sq_occupancy_samples = 0;
  uint64_t sq_occupancy_sum = 0;
  uint64_t sq_occupancy_max = 0;
  uint64_t cq_occupancy_samples = 0;
  uint64_t cq_occupancy_sum = 0;
  uint64_t cq_occupancy_max = 0;

  uint64_t latency_samples = 0;
  uint64_t latency_sum = 0;
  uint64_t latency_max = 0;

  uint64_t rate_limited_requests = 0;
  uint64_t rate_limit_delay_sum = 0;
  uint64_t rate_limit_delay_max = 0;

  uint64_t swarmio_unit_ops = 0;
  uint64_t swarmio_sched_delay_sum = 0;
  uint64_t swarmio_min_delay_sum = 0;
  uint64_t swarmio_queue_delay_sum = 0;
  uint64_t swarmio_queue_delay_max = 0;
  uint64_t swarmio_service_unit_dispatches = 0;
  uint64_t swarmio_worker_queue_occupancy_max = 0;
};

class fixed_latency_storage_backend {
 public:
  explicit fixed_latency_storage_backend(storage_backend_config config);

  const storage_backend_config &config() const { return m_config; }
  const storage_backend_stats &stats() const { return m_stats; }

  bool can_accept(uint32_t queue_id) const;
  bool full(uint32_t queue_id) const;

  std::optional<uint64_t> submit(storage_request request,
                                 uint64_t current_cycle);
  void cycle(uint64_t current_cycle);

  bool has_completion() const { return !m_completions.empty(); }
  bool has_completion(uint32_t queue_id) const;
  std::optional<uint64_t> next_completion_cycle() const;
  std::optional<storage_completion> pop_completion();
  std::optional<storage_completion> pop_completion(uint32_t queue_id);

  uint64_t pending_count() const;
  uint64_t completion_count() const {
    return static_cast<uint64_t>(m_completions.size());
  }
  uint64_t sq_occupancy(uint32_t queue_id) const;
  uint64_t cq_occupancy(uint32_t queue_id) const;

  double sq_occupancy_avg() const;
  double cq_occupancy_avg() const;
  double storage_latency_avg() const;
  uint64_t storage_latency_p50() const;
  uint64_t storage_latency_p90() const;
  uint64_t storage_latency_p99() const;

 private:
  struct inflight_request {
    storage_request request;
    uint64_t enqueue_cycle = 0;
    uint64_t dispatch_cycle = 0;
    uint64_t ready_cycle = 0;
    uint32_t worker_id = 0;
  };

  bool valid_queue(uint32_t queue_id) const;
  uint32_t service_unit_for_queue(uint32_t queue_id) const;
  uint32_t worker_for_queue(uint32_t queue_id) const;
  bool worker_queue_full(uint32_t queue_id) const;
  void record_occupancy_sample();
  void record_latency(uint64_t latency);
  uint64_t schedule_ready_cycle(uint64_t dispatch_cycle,
                                const storage_request &request);
  double effective_target_miops() const;
  uint64_t sched_delay_for(storage_op op) const;
  uint64_t min_delay_for(storage_op op, uint64_t sched_delay) const;
  uint64_t latency_percentile(double percentile) const;

  storage_backend_config m_config;
  storage_backend_stats m_stats;
  uint64_t m_next_request_id = 1;
  uint32_t m_next_sched_instance = 0;
  std::vector<std::deque<inflight_request>> m_inflight;
  std::vector<uint64_t> m_sq_occupancy;
  std::vector<uint64_t> m_cq_occupancy;
  std::vector<uint64_t> m_sched_next_ready;
  std::vector<uint64_t> m_worker_occupancy;
  std::deque<storage_completion> m_completions;
  std::vector<uint64_t> m_latency_samples;
};

}  // namespace gids

#endif  // GIDS_STORAGE_BACKEND_H
