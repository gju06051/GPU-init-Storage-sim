#ifndef GIDS_SSD_MODEL_H
#define GIDS_SSD_MODEL_H

#include <cstdint>
#include <functional>
#include <optional>
#include <queue>
#include <string>
#include <unordered_map>
#include <vector>

namespace gids {

enum class ssd_operation {
  read,
  write,
};

// Latency is sampled without mutable PRNG state.  A request's device,
// controller, sequence, tag, and this seed are hashed, so identical request
// streams produce identical tails across simulator runs.
struct ssd_latency_profile {
  uint64_t base_cycles = 0;
  uint64_t uniform_jitter_cycles = 0;
  uint64_t tail_extra_cycles = 0;
  uint32_t tail_probability_ppm = 0;
  uint64_t seed = 1;
};

struct ssd_device_config {
  uint32_t device_id = 0;
  std::string name;
  // Optional, source-bound calibration applicability. An empty profile ID
  // preserves the generic model. Named profiles currently cover exact-size
  // reads only: an unsupported command must fail, not silently use a read
  // anchor for writes or extrapolate its IOPS to another request size.
  std::string profile_id;
  std::string media_family;
  std::string latency_semantics;
  uint64_t profile_request_bytes = 0;
  bool profile_read_only = false;
  bool enabled = true;
  // Set when GIDS_STORAGE_DEVICE_OVERRIDES changed this device's envelope
  // (the per-device fields no longer equal the uniform *_PER_SSD values).
  bool overridden = false;
  uint32_t controller_count = 1;
  // Zero makes the controller queue unbounded.  It does not disable the
  // external NVMe SQ/CQ capacity model.
  uint32_t controller_queue_depth = 0;

  // Limits are totals for this SSD, not per-controller values.  A zero limit
  // inherits the matching aggregate limit when one is configured; otherwise
  // that dimension is unlimited.  Shared limits are consumed by reads and
  // writes together.  Directional limits are additional asymmetric ceilings.
  double shared_iops = 0.0;
  double read_iops = 0.0;
  double write_iops = 0.0;
  double shared_bandwidth_bytes_per_second = 0.0;
  double read_bandwidth_bytes_per_second = 0.0;
  double write_bandwidth_bytes_per_second = 0.0;

  ssd_latency_profile read_latency;
  ssd_latency_profile write_latency;
};

struct ssd_queue_mapping {
  uint32_t queue_id = 0;
  uint32_t device_id = 0;
  uint32_t controller_id = 0;
};

struct ssd_array_config {
  uint64_t core_clock_hz = 0;
  uint32_t num_queues = 0;
  std::vector<ssd_device_config> devices;
  std::vector<ssd_queue_mapping> queue_mapping;

  // Backward-compatible input for GIDS_STORAGE_TARGET_MIOPS.  This remains a
  // shared read+write array budget.  When explicit per-device limits are
  // absent, aggregate budgets are divided among all enabled SSDs.
  double aggregate_target_miops = 0.0;
  double aggregate_read_iops = 0.0;
  double aggregate_write_iops = 0.0;
  double aggregate_shared_bandwidth_bytes_per_second = 0.0;
  double aggregate_read_bandwidth_bytes_per_second = 0.0;
  double aggregate_write_bandwidth_bytes_per_second = 0.0;
};

struct ssd_request {
  uint64_t dispatch_cycle = 0;
  uint32_t queue_id = 0;
  uint64_t bytes = 0;
  // Time already spent in a caller-owned finite-admission queue before this
  // request reached the controller.  It affects queue-delay statistics only;
  // service state is advanced from dispatch_cycle.
  uint64_t prior_queue_delay_cycles = 0;
  // Number of calibrated I/O-operation units consumed by this command.
  // Callers preserve GIDS_STORAGE_TARGET_UNIT_BYTES semantics with
  // ceil(bytes / target_unit_bytes); zero is normalized to one.
  uint64_t iops_units = 1;
  ssd_operation operation = ssd_operation::read;
  // Stable caller-provided identity.  Zero is valid; the per-controller
  // sequence number is always included in the deterministic latency hash.
  uint64_t request_tag = 0;
};

enum class ssd_schedule_status {
  accepted,
  invalid_queue,
  nonmonotonic_dispatch,
  controller_queue_full,
  unsupported_profile_operation,
  unsupported_profile_request_size,
};

struct ssd_schedule_result {
  ssd_schedule_status status = ssd_schedule_status::invalid_queue;
  uint32_t device_id = 0;
  uint32_t controller_id = 0;
  uint64_t service_start_cycle = 0;
  uint64_t ready_cycle = 0;
  uint64_t queue_delay_cycles = 0;
  uint64_t shared_iops_service_cycles = 0;
  uint64_t direction_iops_service_cycles = 0;
  uint64_t iops_service_cycles = 0;
  uint64_t shared_bandwidth_service_cycles = 0;
  uint64_t direction_bandwidth_service_cycles = 0;
  uint64_t bandwidth_service_cycles = 0;
  uint64_t sampled_latency_cycles = 0;
  bool tail_sample = false;

  bool accepted() const { return status == ssd_schedule_status::accepted; }
};

struct ssd_device_stats {
  uint32_t device_id = 0;
  uint64_t accepted = 0;
  uint64_t completed = 0;
  uint64_t reads = 0;
  uint64_t writes = 0;
  uint64_t bytes_read = 0;
  uint64_t bytes_written = 0;
  uint64_t inflight_current = 0;
  uint64_t inflight_max = 0;
  uint64_t queue_delay_cycles = 0;
  uint64_t queue_delay_max = 0;
  uint64_t sampled_latency_cycles = 0;
  uint64_t sampled_latency_max = 0;
  uint64_t tail_samples = 0;
  uint64_t iops_limited_requests = 0;
  uint64_t bandwidth_limited_requests = 0;
  uint64_t shared_iops_limited_requests = 0;
  uint64_t direction_iops_limited_requests = 0;
  uint64_t shared_bandwidth_limited_requests = 0;
  uint64_t direction_bandwidth_limited_requests = 0;
};

struct ssd_array_stats {
  uint64_t submit_attempts = 0;
  uint64_t accepted = 0;
  uint64_t completed = 0;
  uint64_t rejected_invalid_queue = 0;
  uint64_t rejected_nonmonotonic_dispatch = 0;
  uint64_t rejected_controller_queue_full = 0;
  uint64_t rejected_profile_operation = 0;
  uint64_t rejected_profile_request_size = 0;
  uint64_t inflight_current = 0;
  uint64_t inflight_max = 0;
  std::vector<ssd_device_stats> devices;
};

// Cycle-level SSD array service model.  Each device/controller owns shared and
// read/write rate state; there is deliberately no array-global service clock.
// Requests mapped to different SSDs can therefore make progress in parallel
// and aggregate bandwidth scales with the number of devices.
class ssd_array_model {
 public:
  explicit ssd_array_model(ssd_array_config config);

  const ssd_array_config &config() const { return m_config; }
  const ssd_array_stats &stats() const { return m_stats; }

  std::optional<ssd_queue_mapping> mapping_for_queue(
      uint32_t queue_id) const;
  const ssd_device_config *device_config(uint32_t device_id) const;

  bool can_accept(uint32_t queue_id, uint64_t current_cycle);
  ssd_schedule_result schedule(const ssd_request &request);
  void advance(uint64_t current_cycle);

  bool empty() const { return m_stats.inflight_current == 0; }
  uint64_t controller_inflight(uint32_t device_id,
                               uint32_t controller_id) const;
  std::optional<uint64_t> next_ready_cycle_for_queue(
      uint32_t queue_id) const;
  std::optional<uint64_t> next_ready_cycle() const;

  static std::vector<ssd_queue_mapping> striped_queue_mapping(
      uint32_t num_queues, const std::vector<ssd_device_config> &devices);

 private:
  struct direction_state {
    uint64_t next_iops_cycle = 0;
    uint64_t next_bandwidth_cycle = 0;
  };

  struct controller_state {
    direction_state shared;
    direction_state read;
    direction_state write;
    uint64_t next_sequence = 0;
    // Admission must not travel backwards after advance()/can_accept() have
    // already retired work, even if no newer request has been accepted.
    uint64_t last_observed_cycle = 0;
    std::priority_queue<uint64_t, std::vector<uint64_t>,
                        std::greater<uint64_t>>
        ready_cycles;
  };

  struct device_state {
    ssd_device_config config;
    std::vector<controller_state> controllers;
  };

  struct route {
    uint32_t device_index = 0;
    uint32_t controller_id = 0;
  };

  static uint64_t splitmix64(uint64_t value);
  static uint64_t saturating_add(uint64_t lhs, uint64_t rhs);
  static uint64_t rate_interval_cycles(uint64_t clock_hz, double rate,
                                       uint32_t controller_count,
                                       uint64_t units);
  static void resolve_aggregate_limit(std::vector<ssd_device_config> *devices,
                                      double aggregate,
                                      double ssd_device_config::*member,
                                      const char *limit_name);

  uint64_t sample_latency(const ssd_latency_profile &profile,
                          uint32_t device_id, uint32_t controller_id,
                          uint64_t sequence, uint64_t request_tag,
                          bool *tail_sample) const;
  void retire_controller(uint32_t device_index, uint32_t controller_id,
                         uint64_t current_cycle);
  const route *route_for_queue(uint32_t queue_id) const;

  ssd_array_config m_config;
  ssd_array_stats m_stats;
  std::vector<device_state> m_devices;
  std::unordered_map<uint32_t, uint32_t> m_device_index;
  std::unordered_map<uint32_t, route> m_routes;
};

}  // namespace gids

#endif  // GIDS_SSD_MODEL_H
