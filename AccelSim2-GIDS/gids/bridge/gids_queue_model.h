#ifndef GIDS_QUEUE_MODEL_H
#define GIDS_QUEUE_MODEL_H

#include <cstdint>
#include <optional>
#include <string>
#include <vector>

namespace gids {

enum class coalescing_scope {
  none,
  warp,
  block,
};

const char *to_string(coalescing_scope scope);
coalescing_scope coalescing_scope_from_string(const std::string &value);

struct queue_model_config {
  uint32_t num_queues = 1;
  uint32_t sq_depth = 128;
  uint32_t cq_depth = 128;
  uint32_t cid_count = 128;
  uint64_t sq_doorbell_cycles = 0;
  uint64_t cq_doorbell_cycles = 0;
  uint64_t completion_poll_cycles = 0;
  coalescing_scope coalescing = coalescing_scope::warp;

  static queue_model_config from_env();
};

struct queue_model_stats {
  uint64_t submit_attempts = 0;
  uint64_t submitted = 0;
  uint64_t cancelled_submissions = 0;
  uint64_t completed_to_cq = 0;
  uint64_t dequeued = 0;

  uint64_t sq_full_stalls = 0;
  uint64_t cq_full_stalls = 0;
  uint64_t cid_stalls = 0;
  uint64_t bad_queue_rejects = 0;
  uint64_t bad_cid_rejects = 0;

  uint64_t cid_allocations = 0;
  uint64_t cid_releases = 0;
  uint64_t sq_doorbells = 0;
  uint64_t cq_doorbells = 0;
  uint64_t sq_doorbell_cycles = 0;
  uint64_t cq_doorbell_cycles = 0;
  uint64_t cq_poll_attempts = 0;
  uint64_t cq_poll_hits = 0;
  uint64_t cq_poll_misses = 0;
  uint64_t completion_poll_cycles = 0;

  uint64_t sq_occupancy_samples = 0;
  uint64_t sq_occupancy_sum = 0;
  uint64_t sq_occupancy_max = 0;
  uint64_t cq_occupancy_samples = 0;
  uint64_t cq_occupancy_sum = 0;
  uint64_t cq_occupancy_max = 0;

  uint64_t coalescing_input_requests = 0;
  uint64_t coalescing_output_requests = 0;
  uint64_t coalescing_saved_requests = 0;
};

struct queue_submission {
  uint32_t queue_id = 0;
  uint16_t cid = 0;
  uint64_t visible_cycle = 0;
};

struct queue_completion {
  uint32_t queue_id = 0;
  uint16_t cid = 0;
  uint64_t visible_cycle = 0;
};

struct gpu_memory_request {
  uint64_t storage_page = 0;
  uint32_t block_id = 0;
  uint32_t warp_id = 0;
  uint32_t lane_id = 0;
};

struct coalesced_memory_request {
  uint64_t storage_page = 0;
  uint32_t block_id = 0;
  uint32_t warp_id = 0;
  uint32_t first_lane_id = 0;
  uint32_t merged_count = 0;
};

class bam_queue_model {
 public:
  explicit bam_queue_model(queue_model_config config);

  const queue_model_config &config() const { return m_config; }
  const queue_model_stats &stats() const { return m_stats; }

  std::optional<queue_submission> submit(uint32_t queue_id,
                                         uint64_t current_cycle);
  bool cancel_submission(uint32_t queue_id, uint16_t cid);
  std::optional<queue_completion> complete_to_cq(uint32_t queue_id,
                                                 uint16_t cid,
                                                 uint64_t current_cycle);
  std::optional<queue_completion> poll_completion(uint32_t queue_id,
                                                  uint16_t cid,
                                                  uint64_t current_cycle);
  bool dequeue_completion(uint32_t queue_id, uint16_t cid,
                          uint64_t current_cycle);

  uint64_t sq_occupancy(uint32_t queue_id) const;
  uint64_t cq_occupancy(uint32_t queue_id) const;
  double sq_occupancy_avg() const;
  double cq_occupancy_avg() const;

  std::vector<coalesced_memory_request> coalesce(
      const std::vector<gpu_memory_request> &requests,
      coalescing_scope scope);
  std::vector<coalesced_memory_request> coalesce(
      const std::vector<gpu_memory_request> &requests);

 private:
  enum class cid_lifecycle {
    free,
    submitted,
    completed,
  };

  struct queue_state {
    uint32_t sq_occupancy = 0;
    std::vector<uint16_t> cq_cids;
    std::vector<cid_lifecycle> cid_states;
    uint32_t next_cid = 0;
  };

  bool valid_queue(uint32_t queue_id) const;
  std::optional<uint16_t> allocate_cid(queue_state &queue);
  void release_cid(queue_state &queue, uint16_t cid);
  void record_occupancy_sample();

  queue_model_config m_config;
  queue_model_stats m_stats;
  std::vector<queue_state> m_queues;
};

}  // namespace gids

#endif  // GIDS_QUEUE_MODEL_H
