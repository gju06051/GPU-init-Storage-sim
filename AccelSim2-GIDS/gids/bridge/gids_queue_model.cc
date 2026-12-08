#include "gids_queue_model.h"

#include <algorithm>
#include <cstdlib>
#include <functional>
#include <stdexcept>
#include <unordered_map>

namespace gids {
namespace {

uint64_t env_u64(const char *name, uint64_t default_value) {
  const char *value = std::getenv(name);
  if (!value || !value[0]) return default_value;
  char *end = nullptr;
  unsigned long long parsed = std::strtoull(value, &end, 0);
  if (end == value) return default_value;
  return static_cast<uint64_t>(parsed);
}

uint32_t env_u32(const char *name, uint32_t default_value) {
  return static_cast<uint32_t>(env_u64(name, default_value));
}

std::string env_string(const char *name, const std::string &default_value) {
  const char *value = std::getenv(name);
  if (!value || !value[0]) return default_value;
  return value;
}

struct coalescing_key {
  uint64_t storage_page = 0;
  uint32_t block_id = 0;
  uint32_t warp_id = 0;
  uint64_t unique_id = 0;

  bool operator==(const coalescing_key &other) const {
    return storage_page == other.storage_page && block_id == other.block_id &&
           warp_id == other.warp_id && unique_id == other.unique_id;
  }
};

struct coalescing_key_hash {
  size_t operator()(const coalescing_key &key) const {
    size_t h = std::hash<uint64_t>{}(key.storage_page);
    h ^= std::hash<uint32_t>{}(key.block_id) + 0x9e3779b9 + (h << 6) + (h >> 2);
    h ^= std::hash<uint32_t>{}(key.warp_id) + 0x9e3779b9 + (h << 6) + (h >> 2);
    h ^= std::hash<uint64_t>{}(key.unique_id) + 0x9e3779b9 + (h << 6) + (h >> 2);
    return h;
  }
};

coalescing_key make_key(const gpu_memory_request &request,
                        coalescing_scope scope, uint64_t index) {
  coalescing_key key;
  key.storage_page = request.storage_page;
  if (scope == coalescing_scope::none) {
    key.block_id = request.block_id;
    key.warp_id = request.warp_id;
    key.unique_id = index;
  } else if (scope == coalescing_scope::warp) {
    key.block_id = request.block_id;
    key.warp_id = request.warp_id;
  } else {
    key.block_id = request.block_id;
  }
  return key;
}

}  // namespace

const char *to_string(coalescing_scope scope) {
  switch (scope) {
    case coalescing_scope::none:
      return "none";
    case coalescing_scope::warp:
      return "warp";
    case coalescing_scope::block:
      return "block";
  }
  return "unknown";
}

coalescing_scope coalescing_scope_from_string(const std::string &value) {
  if (value == "none" || value == "NONE" || value == "off") {
    return coalescing_scope::none;
  }
  if (value == "block" || value == "BLOCK" || value == "cta" ||
      value == "CTA") {
    return coalescing_scope::block;
  }
  return coalescing_scope::warp;
}

queue_model_config queue_model_config::from_env() {
  queue_model_config config;
  config.num_queues = env_u32("GIDS_NUM_QUEUES", config.num_queues);
  uint32_t default_depth =
      env_u32("GIDS_STORAGE_QUEUE_DEPTH", config.sq_depth);
  config.sq_depth = env_u32("GIDS_SQ_DEPTH", default_depth);
  config.cq_depth = env_u32("GIDS_CQ_DEPTH", config.sq_depth);
  config.cid_count = env_u32("GIDS_CID_COUNT", config.sq_depth);
  config.sq_doorbell_cycles =
      env_u64("GIDS_SQ_DOORBELL_CYCLES", config.sq_doorbell_cycles);
  config.cq_doorbell_cycles =
      env_u64("GIDS_CQ_DOORBELL_CYCLES", config.cq_doorbell_cycles);
  config.completion_poll_cycles =
      env_u64("GIDS_CQ_POLL_CYCLES", config.completion_poll_cycles);
  config.coalescing = coalescing_scope_from_string(
      env_string("GIDS_REQUEST_COALESCING", to_string(config.coalescing)));
  return config;
}

bam_queue_model::bam_queue_model(queue_model_config config)
    : m_config(config) {
  if (m_config.num_queues == 0) {
    throw std::invalid_argument("GIDS queue model requires num_queues > 0");
  }
  if (m_config.sq_depth == 0) {
    throw std::invalid_argument("GIDS queue model requires sq_depth > 0");
  }
  if (m_config.cq_depth == 0) {
    throw std::invalid_argument("GIDS queue model requires cq_depth > 0");
  }
  if (m_config.cid_count == 0 || m_config.cid_count > 65536) {
    throw std::invalid_argument(
        "GIDS queue model requires 0 < cid_count <= 65536");
  }

  m_queues.resize(m_config.num_queues);
  for (auto &queue : m_queues) {
    queue.cid_states.assign(m_config.cid_count, cid_lifecycle::free);
  }
}

std::optional<queue_submission> bam_queue_model::submit(
    uint32_t queue_id, uint64_t current_cycle) {
  m_stats.submit_attempts++;
  if (!valid_queue(queue_id)) {
    m_stats.bad_queue_rejects++;
    return std::nullopt;
  }

  queue_state &queue = m_queues[queue_id];
  if (queue.sq_occupancy >= m_config.sq_depth) {
    m_stats.sq_full_stalls++;
    record_occupancy_sample();
    return std::nullopt;
  }

  std::optional<uint16_t> cid = allocate_cid(queue);
  if (!cid) {
    m_stats.cid_stalls++;
    record_occupancy_sample();
    return std::nullopt;
  }

  queue.sq_occupancy++;
  m_stats.submitted++;
  m_stats.sq_doorbells++;
  m_stats.sq_doorbell_cycles += m_config.sq_doorbell_cycles;
  record_occupancy_sample();
  return queue_submission{queue_id, *cid,
                          current_cycle + m_config.sq_doorbell_cycles};
}

bool bam_queue_model::cancel_submission(uint32_t queue_id, uint16_t cid) {
  if (!valid_queue(queue_id) || cid >= m_config.cid_count) {
    m_stats.bad_queue_rejects++;
    return false;
  }

  queue_state &queue = m_queues[queue_id];
  if (queue.cid_states[cid] != cid_lifecycle::submitted) {
    m_stats.bad_cid_rejects++;
    return false;
  }

  queue.cid_states[cid] = cid_lifecycle::free;
  if (queue.sq_occupancy > 0) queue.sq_occupancy--;
  m_stats.cancelled_submissions++;
  m_stats.cid_releases++;
  record_occupancy_sample();
  return true;
}

std::optional<queue_completion> bam_queue_model::complete_to_cq(
    uint32_t queue_id, uint16_t cid, uint64_t current_cycle) {
  if (!valid_queue(queue_id) || cid >= m_config.cid_count) {
    m_stats.bad_queue_rejects++;
    return std::nullopt;
  }

  queue_state &queue = m_queues[queue_id];
  if (queue.cq_cids.size() >= m_config.cq_depth) {
    m_stats.cq_full_stalls++;
    record_occupancy_sample();
    return std::nullopt;
  }

  if (queue.cid_states[cid] != cid_lifecycle::submitted) {
    m_stats.bad_cid_rejects++;
    return std::nullopt;
  }

  queue.cq_cids.push_back(cid);
  queue.cid_states[cid] = cid_lifecycle::completed;
  m_stats.completed_to_cq++;
  record_occupancy_sample();
  return queue_completion{queue_id, cid, current_cycle};
}

std::optional<queue_completion> bam_queue_model::poll_completion(
    uint32_t queue_id, uint16_t cid, uint64_t current_cycle) {
  m_stats.cq_poll_attempts++;
  m_stats.completion_poll_cycles += m_config.completion_poll_cycles;
  if (!valid_queue(queue_id) || cid >= m_config.cid_count) {
    m_stats.bad_queue_rejects++;
    m_stats.cq_poll_misses++;
    return std::nullopt;
  }

  const queue_state &queue = m_queues[queue_id];
  for (uint16_t visible_cid : queue.cq_cids) {
    if (visible_cid == cid) {
      m_stats.cq_poll_hits++;
      return queue_completion{
          queue_id, cid, current_cycle + m_config.completion_poll_cycles};
    }
  }
  m_stats.cq_poll_misses++;
  return std::nullopt;
}

bool bam_queue_model::dequeue_completion(uint32_t queue_id, uint16_t cid,
                                         uint64_t current_cycle) {
  (void)current_cycle;
  if (!valid_queue(queue_id) || cid >= m_config.cid_count) {
    m_stats.bad_queue_rejects++;
    return false;
  }

  queue_state &queue = m_queues[queue_id];
  auto found = std::find(queue.cq_cids.begin(), queue.cq_cids.end(), cid);
  if (found == queue.cq_cids.end()) return false;

  queue.cq_cids.erase(found);
  if (queue.sq_occupancy > 0) queue.sq_occupancy--;
  release_cid(queue, cid);
  m_stats.dequeued++;
  m_stats.cq_doorbells++;
  m_stats.cq_doorbell_cycles += m_config.cq_doorbell_cycles;
  record_occupancy_sample();
  return true;
}

uint64_t bam_queue_model::sq_occupancy(uint32_t queue_id) const {
  if (!valid_queue(queue_id)) return 0;
  return m_queues[queue_id].sq_occupancy;
}

uint64_t bam_queue_model::cq_occupancy(uint32_t queue_id) const {
  if (!valid_queue(queue_id)) return 0;
  return static_cast<uint64_t>(m_queues[queue_id].cq_cids.size());
}

double bam_queue_model::sq_occupancy_avg() const {
  if (m_stats.sq_occupancy_samples == 0) return 0.0;
  return static_cast<double>(m_stats.sq_occupancy_sum) /
         static_cast<double>(m_stats.sq_occupancy_samples);
}

double bam_queue_model::cq_occupancy_avg() const {
  if (m_stats.cq_occupancy_samples == 0) return 0.0;
  return static_cast<double>(m_stats.cq_occupancy_sum) /
         static_cast<double>(m_stats.cq_occupancy_samples);
}

std::vector<coalesced_memory_request> bam_queue_model::coalesce(
    const std::vector<gpu_memory_request> &requests,
    coalescing_scope scope) {
  m_stats.coalescing_input_requests += requests.size();
  std::vector<coalesced_memory_request> output;
  output.reserve(requests.size());
  std::unordered_map<coalescing_key, size_t, coalescing_key_hash> index_by_key;

  for (uint64_t i = 0; i < requests.size(); ++i) {
    const gpu_memory_request &request = requests[i];
    coalescing_key key = make_key(request, scope, i);
    auto found = index_by_key.find(key);
    if (found == index_by_key.end()) {
      coalesced_memory_request coalesced;
      coalesced.storage_page = request.storage_page;
      coalesced.block_id = request.block_id;
      coalesced.warp_id = request.warp_id;
      coalesced.first_lane_id = request.lane_id;
      coalesced.merged_count = 1;
      index_by_key.emplace(key, output.size());
      output.push_back(coalesced);
    } else {
      output[found->second].merged_count++;
    }
  }

  m_stats.coalescing_output_requests += output.size();
  m_stats.coalescing_saved_requests += requests.size() - output.size();
  return output;
}

std::vector<coalesced_memory_request> bam_queue_model::coalesce(
    const std::vector<gpu_memory_request> &requests) {
  return coalesce(requests, m_config.coalescing);
}

bool bam_queue_model::valid_queue(uint32_t queue_id) const {
  return queue_id < m_queues.size();
}

std::optional<uint16_t> bam_queue_model::allocate_cid(queue_state &queue) {
  for (uint32_t probe = 0; probe < m_config.cid_count; ++probe) {
    uint32_t cid = (queue.next_cid + probe) % m_config.cid_count;
    if (queue.cid_states[cid] != cid_lifecycle::free) continue;
    queue.cid_states[cid] = cid_lifecycle::submitted;
    queue.next_cid = (cid + 1) % m_config.cid_count;
    m_stats.cid_allocations++;
    return static_cast<uint16_t>(cid);
  }
  return std::nullopt;
}

void bam_queue_model::release_cid(queue_state &queue, uint16_t cid) {
  if (cid >= queue.cid_states.size()) return;
  if (queue.cid_states[cid] == cid_lifecycle::free) return;
  queue.cid_states[cid] = cid_lifecycle::free;
  m_stats.cid_releases++;
}

void bam_queue_model::record_occupancy_sample() {
  uint64_t sq_total = 0;
  uint64_t cq_total = 0;
  for (uint32_t queue_id = 0; queue_id < m_queues.size(); ++queue_id) {
    sq_total += m_queues[queue_id].sq_occupancy;
    cq_total += m_queues[queue_id].cq_cids.size();
  }
  m_stats.sq_occupancy_samples++;
  m_stats.sq_occupancy_sum += sq_total;
  m_stats.sq_occupancy_max = std::max(m_stats.sq_occupancy_max, sq_total);
  m_stats.cq_occupancy_samples++;
  m_stats.cq_occupancy_sum += cq_total;
  m_stats.cq_occupancy_max = std::max(m_stats.cq_occupancy_max, cq_total);
}

}  // namespace gids
