#include "gids_storage_backend.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <stdexcept>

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

double env_double(const char *name, double default_value) {
  const char *value = std::getenv(name);
  if (!value || !value[0]) return default_value;
  char *end = nullptr;
  double parsed = std::strtod(value, &end);
  if (end == value) return default_value;
  return parsed;
}

bool env_bool(const char *name, bool default_value) {
  const char *value = std::getenv(name);
  if (!value || !value[0]) return default_value;
  if (value[0] == '1' || value[0] == 't' || value[0] == 'T' ||
      value[0] == 'y' || value[0] == 'Y') {
    return true;
  }
  if (value[0] == '0' || value[0] == 'f' || value[0] == 'F' ||
      value[0] == 'n' || value[0] == 'N') {
    return false;
  }
  return default_value;
}

uint64_t env_page_size(uint64_t default_value) {
  uint64_t legacy = env_u64("GIDS_PAGE_SIZE", default_value);
  return env_u64("GIDS_CACHE_PAGE_SIZE", legacy);
}

}  // namespace

const char *to_string(storage_op op) {
  switch (op) {
    case storage_op::read:
      return "read";
    case storage_op::write:
      return "write";
  }
  return "unknown";
}

storage_backend_config storage_backend_config::from_env() {
  storage_backend_config config;
  config.latency_cycles = env_u64("GIDS_STORAGE_LATENCY", config.latency_cycles);
  config.queue_depth =
      env_u32("GIDS_STORAGE_QUEUE_DEPTH", config.queue_depth);
  config.page_size = env_page_size(config.page_size);
  config.storage_block_size =
      env_u64("GIDS_STORAGE_BLOCK_SIZE", config.storage_block_size);
  config.num_queues = env_u32("GIDS_NUM_QUEUES", config.num_queues);
  config.target_miops =
      env_double("GIDS_STORAGE_TARGET_MIOPS", config.target_miops);
  config.target_miops_unit_bytes =
      env_u64("GIDS_STORAGE_TARGET_UNIT_BYTES",
              config.target_miops_unit_bytes);
  config.num_sched_instances = env_u32("GIDS_STORAGE_SCHED_INSTANCES",
                                       config.num_sched_instances);
  config.swarmio_io_unit_bytes =
      env_u64("GIDS_SWARMIO_IO_UNIT_BYTES", config.swarmio_io_unit_bytes);
  config.swarmio_read_min_latency_cycles = env_u64(
      "GIDS_SWARMIO_READ_MIN_LATENCY", config.swarmio_read_min_latency_cycles);
  config.swarmio_write_min_latency_cycles =
      env_u64("GIDS_SWARMIO_WRITE_MIN_LATENCY",
              config.swarmio_write_min_latency_cycles);
  config.swarmio_read_sched_cycles =
      env_u64("GIDS_SWARMIO_READ_SCHED_CYCLES",
              config.swarmio_read_sched_cycles);
  config.swarmio_write_sched_cycles =
      env_u64("GIDS_SWARMIO_WRITE_SCHED_CYCLES",
              config.swarmio_write_sched_cycles);
  config.swarmio_num_service_units =
      env_u32("GIDS_SWARMIO_NUM_SERVICE_UNITS",
              config.swarmio_num_service_units);
  config.swarmio_workers_per_service_unit =
      env_u32("GIDS_SWARMIO_WORKERS_PER_SERVICE_UNIT",
              config.swarmio_workers_per_service_unit);
  config.swarmio_max_fetch_sqes =
      env_u32("GIDS_SWARMIO_MAX_FETCH_SQES",
              config.swarmio_max_fetch_sqes);
  config.swarmio_worker_queue_size =
      env_u32("GIDS_SWARMIO_WORKER_QUEUE_SIZE",
              config.swarmio_worker_queue_size);
  config.swarmio_dma_batch_size =
      env_u32("GIDS_SWARMIO_DMA_BATCH_SIZE",
              config.swarmio_dma_batch_size);
  config.swarmio_dma_descs_per_worker =
      env_u32("GIDS_SWARMIO_DMA_DESCS_PER_WORKER",
              config.swarmio_dma_descs_per_worker);
  config.swarmio_aggregated_timing =
      env_bool("GIDS_SWARMIO_AGGREGATED_TIMING",
               config.swarmio_aggregated_timing);
  config.swarmio_dsa_peak_miops =
      env_double("GIDS_SWARMIO_DSA_PEAK_MIOPS",
                 config.swarmio_dsa_peak_miops);
  config.swarmio_service_units_per_dsa =
      env_u32("GIDS_SWARMIO_SERVICE_UNITS_PER_DSA",
              config.swarmio_service_units_per_dsa);
  config.swarmio_sustained_efficiency =
      env_double("GIDS_SWARMIO_SUSTAINED_EFFICIENCY",
                 config.swarmio_sustained_efficiency);
  config.swarmio_nonaggregated_timing_cap_miops =
      env_double("GIDS_SWARMIO_NONAGG_TIMING_CAP_MIOPS",
                 config.swarmio_nonaggregated_timing_cap_miops);
  return config;
}

fixed_latency_storage_backend::fixed_latency_storage_backend(
    storage_backend_config config)
    : m_config(config) {
  if (m_config.num_queues == 0) {
    throw std::invalid_argument("GIDS fixed backend requires num_queues > 0");
  }
  if (m_config.page_size == 0) {
    throw std::invalid_argument("GIDS fixed backend requires page_size > 0");
  }
  if (m_config.storage_block_size == 0) {
    throw std::invalid_argument(
        "GIDS fixed backend requires storage_block_size > 0");
  }
  if (m_config.target_miops < 0.0) {
    throw std::invalid_argument(
        "GIDS fixed backend requires target_miops >= 0");
  }
  if (m_config.num_sched_instances == 0) {
    throw std::invalid_argument(
        "GIDS fixed backend requires num_sched_instances > 0");
  }
  if (m_config.swarmio_io_unit_bytes == 0) {
    m_config.swarmio_io_unit_bytes = m_config.storage_block_size;
  }
  if (m_config.target_miops_unit_bytes == 0) {
    m_config.target_miops_unit_bytes = m_config.storage_block_size;
  }
  if (m_config.swarmio_num_service_units == 0) {
    m_config.swarmio_num_service_units = 1;
  }
  if (m_config.swarmio_workers_per_service_unit == 0) {
    m_config.swarmio_workers_per_service_unit = 1;
  }
  if (m_config.swarmio_service_units_per_dsa == 0) {
    m_config.swarmio_service_units_per_dsa = 4;
  }
  m_inflight.resize(m_config.num_queues);
  m_sq_occupancy.assign(m_config.num_queues, 0);
  m_cq_occupancy.assign(m_config.num_queues, 0);
  m_sched_next_ready.assign(m_config.num_sched_instances, 0);
  m_worker_occupancy.assign(m_config.swarmio_num_service_units *
                                m_config.swarmio_workers_per_service_unit,
                            0);
}

bool fixed_latency_storage_backend::valid_queue(uint32_t queue_id) const {
  return queue_id < m_config.num_queues;
}

bool fixed_latency_storage_backend::can_accept(uint32_t queue_id) const {
  if (!valid_queue(queue_id)) return false;
  return !full(queue_id) && !worker_queue_full(queue_id);
}

bool fixed_latency_storage_backend::full(uint32_t queue_id) const {
  if (!valid_queue(queue_id)) return true;
  if (m_config.queue_depth == 0) return false;
  return m_sq_occupancy[queue_id] >= m_config.queue_depth;
}

uint32_t fixed_latency_storage_backend::service_unit_for_queue(
    uint32_t queue_id) const {
  return queue_id % m_config.swarmio_num_service_units;
}

uint32_t fixed_latency_storage_backend::worker_for_queue(
    uint32_t queue_id) const {
  uint32_t service_unit = service_unit_for_queue(queue_id);
  uint32_t local_worker =
      (queue_id / m_config.swarmio_num_service_units) %
      m_config.swarmio_workers_per_service_unit;
  return service_unit * m_config.swarmio_workers_per_service_unit +
         local_worker;
}

bool fixed_latency_storage_backend::worker_queue_full(
    uint32_t queue_id) const {
  if (!valid_queue(queue_id)) return true;
  if (m_config.swarmio_worker_queue_size == 0) return false;
  uint32_t worker_id = worker_for_queue(queue_id);
  if (worker_id >= m_worker_occupancy.size()) return true;
  return m_worker_occupancy[worker_id] >=
         m_config.swarmio_worker_queue_size;
}

std::optional<uint64_t> fixed_latency_storage_backend::submit(
    storage_request request, uint64_t current_cycle) {
  m_stats.submit_attempts++;
  if (!valid_queue(request.queue_id)) {
    m_stats.rejected_bad_queue++;
    return std::nullopt;
  }
  if (full(request.queue_id)) {
    m_stats.rejected_queue_full++;
    return std::nullopt;
  }
  if (worker_queue_full(request.queue_id)) {
    m_stats.rejected_worker_queue_full++;
    return std::nullopt;
  }

  if (request.request_id == 0) request.request_id = m_next_request_id++;
  if (request.bytes == 0) request.bytes = m_config.page_size;
  if (request.n_blocks == 0) {
    request.n_blocks = static_cast<uint32_t>(
        (request.bytes + m_config.storage_block_size - 1) /
        m_config.storage_block_size);
  }

  inflight_request inflight;
  inflight.request = request;
  inflight.enqueue_cycle = current_cycle;
  inflight.dispatch_cycle = current_cycle;
  inflight.ready_cycle = schedule_ready_cycle(current_cycle, request);
  inflight.worker_id = worker_for_queue(request.queue_id);

  m_inflight[request.queue_id].push_back(inflight);
  m_sq_occupancy[request.queue_id]++;
  if (inflight.worker_id < m_worker_occupancy.size()) {
    m_worker_occupancy[inflight.worker_id]++;
    m_stats.swarmio_worker_queue_occupancy_max =
        std::max(m_stats.swarmio_worker_queue_occupancy_max,
                 m_worker_occupancy[inflight.worker_id]);
  }
  m_stats.swarmio_service_unit_dispatches++;
  m_stats.accepted++;
  if (request.op == storage_op::read) {
    m_stats.read_requests++;
    m_stats.bytes_read += request.bytes;
  } else {
    m_stats.write_requests++;
    m_stats.bytes_written += request.bytes;
  }
  record_occupancy_sample();
  return request.request_id;
}

void fixed_latency_storage_backend::cycle(uint64_t current_cycle) {
  record_occupancy_sample();
  for (uint32_t queue_id = 0; queue_id < m_inflight.size(); ++queue_id) {
    auto &queue = m_inflight[queue_id];
    while (!queue.empty() && queue.front().ready_cycle <= current_cycle) {
      inflight_request inflight = queue.front();
      queue.pop_front();
      if (m_sq_occupancy[queue_id] > 0) m_sq_occupancy[queue_id]--;
      if (inflight.worker_id < m_worker_occupancy.size() &&
          m_worker_occupancy[inflight.worker_id] > 0) {
        m_worker_occupancy[inflight.worker_id]--;
      }
      m_cq_occupancy[queue_id]++;

      storage_completion completion;
      completion.request = inflight.request;
      completion.enqueue_cycle = inflight.enqueue_cycle;
      completion.dispatch_cycle = inflight.dispatch_cycle;
      completion.completion_cycle = inflight.ready_cycle;
      m_completions.push_back(completion);

      m_stats.completed++;
      record_latency(completion.completion_cycle - completion.dispatch_cycle);
    }
  }
  record_occupancy_sample();
}

bool fixed_latency_storage_backend::has_completion(uint32_t queue_id) const {
  if (!valid_queue(queue_id)) return false;
  for (const auto &completion : m_completions) {
    if (completion.request.queue_id == queue_id) return true;
  }
  return false;
}

std::optional<uint64_t> fixed_latency_storage_backend::next_completion_cycle()
    const {
  std::optional<uint64_t> next;
  for (const auto &queue : m_inflight) {
    if (queue.empty()) continue;
    uint64_t ready = queue.front().ready_cycle;
    if (!next || ready < *next) next = ready;
  }
  return next;
}

std::optional<storage_completion>
fixed_latency_storage_backend::pop_completion() {
  if (m_completions.empty()) return std::nullopt;
  storage_completion completion = m_completions.front();
  m_completions.pop_front();
  uint32_t queue_id = completion.request.queue_id;
  if (valid_queue(queue_id) && m_cq_occupancy[queue_id] > 0) {
    m_cq_occupancy[queue_id]--;
  }
  record_occupancy_sample();
  return completion;
}

std::optional<storage_completion>
fixed_latency_storage_backend::pop_completion(uint32_t queue_id) {
  if (!valid_queue(queue_id)) return std::nullopt;
  for (auto it = m_completions.begin(); it != m_completions.end(); ++it) {
    if (it->request.queue_id != queue_id) continue;
    storage_completion completion = *it;
    m_completions.erase(it);
    if (m_cq_occupancy[queue_id] > 0) m_cq_occupancy[queue_id]--;
    record_occupancy_sample();
    return completion;
  }
  return std::nullopt;
}

uint64_t fixed_latency_storage_backend::pending_count() const {
  uint64_t total = 0;
  for (const auto &queue : m_inflight) total += queue.size();
  return total;
}

uint64_t fixed_latency_storage_backend::sq_occupancy(uint32_t queue_id) const {
  if (!valid_queue(queue_id)) return 0;
  return m_sq_occupancy[queue_id];
}

uint64_t fixed_latency_storage_backend::cq_occupancy(uint32_t queue_id) const {
  if (!valid_queue(queue_id)) return 0;
  return m_cq_occupancy[queue_id];
}

double fixed_latency_storage_backend::sq_occupancy_avg() const {
  if (m_stats.sq_occupancy_samples == 0) return 0.0;
  return static_cast<double>(m_stats.sq_occupancy_sum) /
         static_cast<double>(m_stats.sq_occupancy_samples);
}

double fixed_latency_storage_backend::cq_occupancy_avg() const {
  if (m_stats.cq_occupancy_samples == 0) return 0.0;
  return static_cast<double>(m_stats.cq_occupancy_sum) /
         static_cast<double>(m_stats.cq_occupancy_samples);
}

double fixed_latency_storage_backend::storage_latency_avg() const {
  if (m_stats.latency_samples == 0) return 0.0;
  return static_cast<double>(m_stats.latency_sum) /
         static_cast<double>(m_stats.latency_samples);
}

uint64_t fixed_latency_storage_backend::storage_latency_p50() const {
  return latency_percentile(0.50);
}

uint64_t fixed_latency_storage_backend::storage_latency_p90() const {
  return latency_percentile(0.90);
}

uint64_t fixed_latency_storage_backend::storage_latency_p99() const {
  return latency_percentile(0.99);
}

void fixed_latency_storage_backend::record_occupancy_sample() {
  uint64_t sq_total = 0;
  uint64_t cq_total = 0;
  for (uint32_t queue_id = 0; queue_id < m_config.num_queues; ++queue_id) {
    sq_total += m_sq_occupancy[queue_id];
    cq_total += m_cq_occupancy[queue_id];
  }
  m_stats.sq_occupancy_samples++;
  m_stats.sq_occupancy_sum += sq_total;
  m_stats.sq_occupancy_max = std::max(m_stats.sq_occupancy_max, sq_total);
  m_stats.cq_occupancy_samples++;
  m_stats.cq_occupancy_sum += cq_total;
  m_stats.cq_occupancy_max = std::max(m_stats.cq_occupancy_max, cq_total);
}

void fixed_latency_storage_backend::record_latency(uint64_t latency) {
  m_stats.latency_samples++;
  m_stats.latency_sum += latency;
  m_stats.latency_max = std::max(m_stats.latency_max, latency);
  m_latency_samples.push_back(latency);
}

double fixed_latency_storage_backend::effective_target_miops() const {
  double target_miops = m_config.target_miops;
  if (target_miops <= 0.0) return 0.0;

  if (m_config.swarmio_dsa_peak_miops > 0.0 &&
      m_config.swarmio_sustained_efficiency > 0.0) {
    double service_units =
        static_cast<double>(std::max(1U, m_config.swarmio_num_service_units));
    double service_units_per_dsa = static_cast<double>(
        std::max(1U, m_config.swarmio_service_units_per_dsa));
    double dsa_equivalent = service_units / service_units_per_dsa;
    double resource_cap = dsa_equivalent * m_config.swarmio_dsa_peak_miops *
                          m_config.swarmio_sustained_efficiency;
    if (resource_cap > 0.0) {
      target_miops = std::min(target_miops, resource_cap);
    }
  }

  if (!m_config.swarmio_aggregated_timing &&
      m_config.swarmio_nonaggregated_timing_cap_miops > 0.0) {
    target_miops =
        std::min(target_miops,
                 m_config.swarmio_nonaggregated_timing_cap_miops);
  }

  return target_miops;
}

uint64_t fixed_latency_storage_backend::sched_delay_for(storage_op op) const {
  uint64_t explicit_delay =
      op == storage_op::read ? m_config.swarmio_read_sched_cycles
                             : m_config.swarmio_write_sched_cycles;
  if (explicit_delay > 0) return explicit_delay;
  double target_miops = effective_target_miops();
  if (target_miops <= 0.0) return 0;
  uint64_t io_unit_bytes =
      m_config.swarmio_io_unit_bytes == 0 ? m_config.storage_block_size
                                          : m_config.swarmio_io_unit_bytes;
  uint64_t target_unit_bytes =
      m_config.target_miops_unit_bytes == 0 ? io_unit_bytes
                                            : m_config.target_miops_unit_bytes;
  uint64_t units_per_target =
      (target_unit_bytes + io_unit_bytes - 1) / io_unit_bytes;
  if (units_per_target == 0) units_per_target = 1;
  double effective_unit_miops =
      target_miops * static_cast<double>(units_per_target);
  double raw_delay =
      (1000.0 * static_cast<double>(m_config.num_sched_instances)) /
      effective_unit_miops;
  uint64_t sched_delay = static_cast<uint64_t>(std::ceil(raw_delay));
  return sched_delay == 0 ? 1 : sched_delay;
}

uint64_t fixed_latency_storage_backend::min_delay_for(
    storage_op op, uint64_t sched_delay) const {
  uint64_t explicit_delay =
      op == storage_op::read ? m_config.swarmio_read_min_latency_cycles
                             : m_config.swarmio_write_min_latency_cycles;
  if (explicit_delay > 0) return explicit_delay;
  if (m_config.latency_cycles > sched_delay) {
    return m_config.latency_cycles - sched_delay;
  }
  return 0;
}

uint64_t fixed_latency_storage_backend::schedule_ready_cycle(
    uint64_t dispatch_cycle, const storage_request &request) {
  uint64_t fixed_ready = dispatch_cycle + m_config.latency_cycles;
  uint64_t sched_delay = sched_delay_for(request.op);
  if (sched_delay == 0) return fixed_ready;

  uint64_t min_delay = min_delay_for(request.op, sched_delay);
  uint64_t io_unit_bytes =
      m_config.swarmio_io_unit_bytes == 0 ? m_config.page_size
                                          : m_config.swarmio_io_unit_bytes;
  uint64_t bytes = request.bytes == 0 ? m_config.page_size : request.bytes;
  uint64_t start_byte = request.storage_lba * m_config.storage_block_size;
  uint64_t unit_offset = io_unit_bytes == 0 ? 0 : start_byte % io_unit_bytes;
  uint32_t instance =
      static_cast<uint32_t>((start_byte / io_unit_bytes) %
                            m_config.num_sched_instances);
  uint64_t remaining = bytes;
  uint64_t latest_sched_end = dispatch_cycle;
  uint64_t queue_delay_sum = 0;

  while (remaining > 0) {
    uint64_t available = io_unit_bytes - unit_offset;
    if (available == 0) available = io_unit_bytes;
    uint64_t unit_bytes = std::min(remaining, available);
    uint64_t start_cycle =
        std::max(dispatch_cycle, m_sched_next_ready[instance]);
    uint64_t queue_delay =
        start_cycle >= dispatch_cycle ? start_cycle - dispatch_cycle : 0;
    uint64_t end_cycle = start_cycle + sched_delay;
    m_sched_next_ready[instance] = end_cycle;
    latest_sched_end = std::max(latest_sched_end, end_cycle);
    queue_delay_sum += queue_delay;
    m_stats.swarmio_unit_ops++;
    m_stats.swarmio_sched_delay_sum += sched_delay;
    remaining -= unit_bytes;
    unit_offset = 0;
    instance = (instance + 1) % m_config.num_sched_instances;
  }

  uint64_t target_cycle = latest_sched_end + min_delay;
  m_stats.swarmio_min_delay_sum += min_delay;
  m_stats.swarmio_queue_delay_sum += queue_delay_sum;
  m_stats.swarmio_queue_delay_max =
      std::max(m_stats.swarmio_queue_delay_max, queue_delay_sum);

  uint64_t fixed_latency_ready = dispatch_cycle + m_config.latency_cycles;
  if (target_cycle > fixed_latency_ready) {
    uint64_t delay = target_cycle - fixed_latency_ready;
    m_stats.rate_limit_delay_sum += delay;
    m_stats.rate_limit_delay_max =
        std::max(m_stats.rate_limit_delay_max, delay);
  }
  m_stats.rate_limited_requests++;
  (void)m_next_sched_instance;
  return target_cycle;
}

uint64_t fixed_latency_storage_backend::latency_percentile(
    double percentile) const {
  if (m_latency_samples.empty()) return 0;
  std::vector<uint64_t> sorted = m_latency_samples;
  std::sort(sorted.begin(), sorted.end());
  double clamped = std::max(0.0, std::min(1.0, percentile));
  size_t index = static_cast<size_t>(
      clamped * static_cast<double>(sorted.size() - 1));
  return sorted[index];
}

}  // namespace gids
