#include "gids_ssd_model.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <utility>

namespace gids {
namespace {

void validate_nonnegative(double value, const char *name) {
  if (!std::isfinite(value) || value < 0.0) {
    throw std::invalid_argument(std::string("GIDS SSD model requires ") +
                                name + " >= 0");
  }
}

bool is_profile_token(const std::string &value) {
  if (value.empty() || value.size() > 128) return false;
  for (size_t index = 0; index < value.size(); ++index) {
    const char ch = value[index];
    const bool alphanumeric = (ch >= 'a' && ch <= 'z') ||
                              (ch >= 'A' && ch <= 'Z') ||
                              (ch >= '0' && ch <= '9');
    if (!alphanumeric && (index == 0 ||
                          (ch != '_' && ch != '-' && ch != '.'))) return false;
  }
  return true;
}

void validate_profile(const ssd_device_config &device) {
  if (device.profile_id.empty()) {
    if (!device.media_family.empty() || !device.latency_semantics.empty() ||
        device.profile_request_bytes != 0 || device.profile_read_only) {
      throw std::invalid_argument(
          "GIDS SSD profile metadata requires a nonempty profile_id");
    }
    return;
  }
  if (!is_profile_token(device.profile_id) ||
      !is_profile_token(device.media_family) ||
      !is_profile_token(device.latency_semantics)) {
    throw std::invalid_argument(
        "GIDS SSD profile ID, media and latency semantics require safe tokens");
  }
  if (device.profile_request_bytes == 0 || !device.profile_read_only) {
    throw std::invalid_argument(
        "GIDS SSD named profiles require positive request bytes and read_only=1");
  }
}

}  // namespace

ssd_array_model::ssd_array_model(ssd_array_config config)
    : m_config(std::move(config)) {
  if (m_config.core_clock_hz == 0) {
    throw std::invalid_argument(
        "GIDS SSD model requires core_clock_hz > 0");
  }
  if (m_config.devices.empty()) {
    throw std::invalid_argument("GIDS SSD model requires at least one SSD");
  }

  validate_nonnegative(m_config.aggregate_target_miops,
                       "aggregate_target_miops");
  validate_nonnegative(m_config.aggregate_read_iops,
                       "aggregate_read_iops");
  validate_nonnegative(m_config.aggregate_write_iops,
                       "aggregate_write_iops");
  validate_nonnegative(
      m_config.aggregate_shared_bandwidth_bytes_per_second,
      "aggregate_shared_bandwidth_bytes_per_second");
  validate_nonnegative(m_config.aggregate_read_bandwidth_bytes_per_second,
                       "aggregate_read_bandwidth_bytes_per_second");
  validate_nonnegative(m_config.aggregate_write_bandwidth_bytes_per_second,
                       "aggregate_write_bandwidth_bytes_per_second");

  const double shared_target_iops =
      m_config.aggregate_target_miops * 1000000.0;
  validate_nonnegative(shared_target_iops, "aggregate target IOPS conversion");
  resolve_aggregate_limit(&m_config.devices, shared_target_iops,
                          &ssd_device_config::shared_iops, "shared IOPS");
  resolve_aggregate_limit(&m_config.devices, m_config.aggregate_read_iops,
                          &ssd_device_config::read_iops, "read IOPS");
  resolve_aggregate_limit(&m_config.devices, m_config.aggregate_write_iops,
                          &ssd_device_config::write_iops, "write IOPS");
  resolve_aggregate_limit(
      &m_config.devices,
      m_config.aggregate_shared_bandwidth_bytes_per_second,
      &ssd_device_config::shared_bandwidth_bytes_per_second,
      "shared byte bandwidth");
  resolve_aggregate_limit(
      &m_config.devices,
      m_config.aggregate_read_bandwidth_bytes_per_second,
      &ssd_device_config::read_bandwidth_bytes_per_second,
      "read byte bandwidth");
  resolve_aggregate_limit(
      &m_config.devices,
      m_config.aggregate_write_bandwidth_bytes_per_second,
      &ssd_device_config::write_bandwidth_bytes_per_second,
      "write byte bandwidth");

  uint32_t enabled_devices = 0;
  for (uint32_t index = 0; index < m_config.devices.size(); ++index) {
    const ssd_device_config &device = m_config.devices[index];
    validate_profile(device);
    if (m_device_index.count(device.device_id) != 0) {
      throw std::invalid_argument("GIDS SSD device IDs must be unique");
    }
    if (device.controller_count == 0) {
      throw std::invalid_argument(
          "GIDS SSD model requires controller_count > 0");
    }
    validate_nonnegative(device.shared_iops, "device shared_iops");
    validate_nonnegative(device.read_iops, "device read_iops");
    validate_nonnegative(device.write_iops, "device write_iops");
    validate_nonnegative(device.shared_bandwidth_bytes_per_second,
                         "device shared bandwidth");
    validate_nonnegative(device.read_bandwidth_bytes_per_second,
                         "device read bandwidth");
    validate_nonnegative(device.write_bandwidth_bytes_per_second,
                         "device write bandwidth");
    if (device.read_latency.tail_probability_ppm > 1000000 ||
        device.write_latency.tail_probability_ppm > 1000000) {
      throw std::invalid_argument(
          "GIDS SSD tail_probability_ppm must be <= 1000000");
    }

    m_device_index[device.device_id] = index;
    device_state state;
    state.config = device;
    state.controllers.resize(device.controller_count);
    m_devices.push_back(std::move(state));

    ssd_device_stats stats;
    stats.device_id = device.device_id;
    m_stats.devices.push_back(stats);
    if (device.enabled) enabled_devices++;
  }
  if (enabled_devices == 0) {
    throw std::invalid_argument(
        "GIDS SSD model requires at least one enabled SSD");
  }

  if (m_config.queue_mapping.empty()) {
    m_config.queue_mapping =
        striped_queue_mapping(m_config.num_queues, m_config.devices);
  }
  if (m_config.queue_mapping.empty()) {
    throw std::invalid_argument(
        "GIDS SSD model requires num_queues or an explicit queue mapping");
  }

  for (const ssd_queue_mapping &mapping : m_config.queue_mapping) {
    if (m_routes.count(mapping.queue_id) != 0) {
      throw std::invalid_argument("GIDS SSD queue IDs must map exactly once");
    }
    auto device_it = m_device_index.find(mapping.device_id);
    if (device_it == m_device_index.end()) {
      throw std::invalid_argument(
          "GIDS SSD queue mapping references an unknown device");
    }
    const ssd_device_config &device =
        m_devices[device_it->second].config;
    if (!device.enabled) {
      throw std::invalid_argument(
          "GIDS SSD queue mapping references a disabled device");
    }
    if (mapping.controller_id >= device.controller_count) {
      throw std::invalid_argument(
          "GIDS SSD queue mapping references an unknown controller");
    }
    m_routes[mapping.queue_id] = {device_it->second,
                                  mapping.controller_id};
  }
}

std::vector<ssd_queue_mapping> ssd_array_model::striped_queue_mapping(
    uint32_t num_queues, const std::vector<ssd_device_config> &devices) {
  std::vector<uint32_t> enabled;
  for (uint32_t index = 0; index < devices.size(); ++index) {
    if (devices[index].enabled) enabled.push_back(index);
  }
  std::vector<ssd_queue_mapping> mapping;
  if (enabled.empty()) return mapping;
  mapping.reserve(num_queues);
  for (uint32_t queue_id = 0; queue_id < num_queues; ++queue_id) {
    uint32_t device_index = enabled[queue_id % enabled.size()];
    const ssd_device_config &device = devices[device_index];
    uint32_t controller =
        (queue_id / static_cast<uint32_t>(enabled.size())) %
        device.controller_count;
    mapping.push_back({queue_id, device.device_id, controller});
  }
  return mapping;
}

void ssd_array_model::resolve_aggregate_limit(
    std::vector<ssd_device_config> *devices, double aggregate,
    double ssd_device_config::*member, const char *limit_name) {
  if (aggregate <= 0.0) return;
  long double explicitly_configured = 0.0L;
  uint32_t inherited = 0;
  for (const ssd_device_config &device : *devices) {
    if (!device.enabled) continue;
    double value = device.*member;
    validate_nonnegative(value, limit_name);
    if (value > 0.0) {
      explicitly_configured += value;
      if (!std::isfinite(explicitly_configured) ||
          explicitly_configured > std::numeric_limits<double>::max()) {
        throw std::invalid_argument(
            std::string("GIDS SSD explicit device ") + limit_name +
            " sum exceeds the finite aggregate range");
      }
    } else {
      inherited++;
    }
  }
  if (inherited == 0) {
    // Aggregate inputs are fallback budgets, not another service clock. If
    // every device supplies its own limit, reject an inconsistent aggregate
    // instead of silently ignoring it. Allow representation-scale rounding
    // (e.g. 0.1 + 0.2), but not an absolute tolerance that erases tiny caps.
    const long double tolerance = 1e-12L * std::max(
        explicitly_configured, static_cast<long double>(aggregate));
    if (explicitly_configured - aggregate > tolerance) {
      throw std::invalid_argument(
          std::string("GIDS SSD explicit device ") + limit_name +
          " sum exceeds aggregate limit");
    }
    return;
  }
  if (explicitly_configured >= aggregate) {
    throw std::invalid_argument(
        std::string("GIDS SSD aggregate ") + limit_name +
        " must exceed explicitly configured device limits");
  }
  double inherited_limit = static_cast<double>(
      (aggregate - explicitly_configured) / static_cast<long double>(inherited));
  if (!std::isfinite(inherited_limit) || inherited_limit <= 0.0) {
    throw std::invalid_argument(
        std::string("GIDS SSD inherited ") + limit_name +
        " must remain positive and finite");
  }
  for (ssd_device_config &device : *devices) {
    if (device.enabled && device.*member == 0.0) {
      device.*member = inherited_limit;
    }
  }
}

std::optional<ssd_queue_mapping> ssd_array_model::mapping_for_queue(
    uint32_t queue_id) const {
  const route *mapped = route_for_queue(queue_id);
  if (!mapped) return std::nullopt;
  return ssd_queue_mapping{queue_id,
                           m_devices[mapped->device_index].config.device_id,
                           mapped->controller_id};
}

const ssd_device_config *ssd_array_model::device_config(
    uint32_t device_id) const {
  auto found = m_device_index.find(device_id);
  if (found == m_device_index.end()) return nullptr;
  return &m_devices[found->second].config;
}

const ssd_array_model::route *ssd_array_model::route_for_queue(
    uint32_t queue_id) const {
  auto found = m_routes.find(queue_id);
  return found == m_routes.end() ? nullptr : &found->second;
}

bool ssd_array_model::can_accept(uint32_t queue_id,
                                 uint64_t current_cycle) {
  const route *mapped = route_for_queue(queue_id);
  if (!mapped) return false;
  if (current_cycle < m_devices[mapped->device_index]
                          .controllers[mapped->controller_id]
                          .last_observed_cycle) {
    return false;
  }
  retire_controller(mapped->device_index, mapped->controller_id,
                    current_cycle);
  const device_state &device = m_devices[mapped->device_index];
  const controller_state &controller =
      device.controllers[mapped->controller_id];
  return device.config.controller_queue_depth == 0 ||
         controller.ready_cycles.size() <
             device.config.controller_queue_depth;
}

ssd_schedule_result ssd_array_model::schedule(const ssd_request &request) {
  ssd_schedule_result result;
  m_stats.submit_attempts++;
  const route *mapped = route_for_queue(request.queue_id);
  if (!mapped) {
    m_stats.rejected_invalid_queue++;
    return result;
  }

  result.device_id = m_devices[mapped->device_index].config.device_id;
  result.controller_id = mapped->controller_id;
  const ssd_device_config &device_config =
      m_devices[mapped->device_index].config;
  if (!device_config.profile_id.empty()) {
    // Applicability rejection precedes retirement, observed time, sequence
    // and rate state changes. Rejected commands cannot alter valid timing.
    if (request.operation != ssd_operation::read) {
      result.status = ssd_schedule_status::unsupported_profile_operation;
      m_stats.rejected_profile_operation++;
      return result;
    }
    if (request.bytes != device_config.profile_request_bytes) {
      result.status = ssd_schedule_status::unsupported_profile_request_size;
      m_stats.rejected_profile_request_size++;
      return result;
    }
  }
  controller_state &controller =
      m_devices[mapped->device_index].controllers[mapped->controller_id];
  if (request.dispatch_cycle < controller.last_observed_cycle) {
    result.status = ssd_schedule_status::nonmonotonic_dispatch;
    m_stats.rejected_nonmonotonic_dispatch++;
    return result;
  }
  retire_controller(mapped->device_index, mapped->controller_id,
                    request.dispatch_cycle);

  device_state &device = m_devices[mapped->device_index];
  if (device.config.controller_queue_depth != 0 &&
      controller.ready_cycles.size() >=
          device.config.controller_queue_depth) {
    result.status = ssd_schedule_status::controller_queue_full;
    m_stats.rejected_controller_queue_full++;
    return result;
  }

  const bool is_write = request.operation == ssd_operation::write;
  direction_state &direction = is_write ? controller.write : controller.read;
  const double direction_iops =
      is_write ? device.config.write_iops : device.config.read_iops;
  const double direction_bandwidth =
      is_write ? device.config.write_bandwidth_bytes_per_second
               : device.config.read_bandwidth_bytes_per_second;
  const ssd_latency_profile &latency =
      is_write ? device.config.write_latency : device.config.read_latency;

  const uint64_t iops_units = std::max<uint64_t>(1, request.iops_units);
  result.shared_iops_service_cycles = rate_interval_cycles(
      m_config.core_clock_hz, device.config.shared_iops,
      device.config.controller_count, iops_units);
  result.direction_iops_service_cycles = rate_interval_cycles(
      m_config.core_clock_hz, direction_iops,
      device.config.controller_count, iops_units);
  result.iops_service_cycles =
      std::max(result.shared_iops_service_cycles,
               result.direction_iops_service_cycles);
  result.shared_bandwidth_service_cycles = rate_interval_cycles(
      m_config.core_clock_hz,
      device.config.shared_bandwidth_bytes_per_second,
      device.config.controller_count, request.bytes);
  result.direction_bandwidth_service_cycles = rate_interval_cycles(
      m_config.core_clock_hz, direction_bandwidth,
      device.config.controller_count, request.bytes);
  result.bandwidth_service_cycles =
      std::max(result.shared_bandwidth_service_cycles,
               result.direction_bandwidth_service_cycles);
  result.service_start_cycle = std::max(
      {request.dispatch_cycle, controller.shared.next_iops_cycle,
       controller.shared.next_bandwidth_cycle, direction.next_iops_cycle,
       direction.next_bandwidth_cycle});
  result.queue_delay_cycles = saturating_add(
      request.prior_queue_delay_cycles,
      result.service_start_cycle - request.dispatch_cycle);
  if (result.shared_iops_service_cycles > 0) {
    controller.shared.next_iops_cycle =
        saturating_add(result.service_start_cycle,
                       result.shared_iops_service_cycles);
  }
  if (result.shared_bandwidth_service_cycles > 0) {
    controller.shared.next_bandwidth_cycle =
        saturating_add(result.service_start_cycle,
                       result.shared_bandwidth_service_cycles);
  }
  if (result.direction_iops_service_cycles > 0) {
    direction.next_iops_cycle =
        saturating_add(result.service_start_cycle,
                       result.direction_iops_service_cycles);
  }
  if (result.direction_bandwidth_service_cycles > 0) {
    direction.next_bandwidth_cycle =
        saturating_add(result.service_start_cycle,
                       result.direction_bandwidth_service_cycles);
  }

  uint64_t sequence = controller.next_sequence++;
  result.sampled_latency_cycles =
      sample_latency(latency, result.device_id, result.controller_id,
                     sequence, request.request_tag, &result.tail_sample);
  uint64_t service_end = std::max(
      {controller.shared.next_iops_cycle,
       controller.shared.next_bandwidth_cycle, direction.next_iops_cycle,
       direction.next_bandwidth_cycle});
  result.ready_cycle =
      std::max(service_end,
               saturating_add(result.service_start_cycle,
                              result.sampled_latency_cycles));
  result.status = ssd_schedule_status::accepted;
  controller.ready_cycles.push(result.ready_cycle);

  ssd_device_stats &stats = m_stats.devices[mapped->device_index];
  m_stats.accepted++;
  m_stats.inflight_current++;
  m_stats.inflight_max =
      std::max(m_stats.inflight_max, m_stats.inflight_current);
  stats.accepted++;
  stats.inflight_current++;
  stats.inflight_max = std::max(stats.inflight_max, stats.inflight_current);
  stats.queue_delay_cycles += result.queue_delay_cycles;
  stats.queue_delay_max =
      std::max(stats.queue_delay_max, result.queue_delay_cycles);
  stats.sampled_latency_cycles += result.sampled_latency_cycles;
  stats.sampled_latency_max =
      std::max(stats.sampled_latency_max, result.sampled_latency_cycles);
  if (result.tail_sample) stats.tail_samples++;
  const bool iops_limited = result.iops_service_cycles > 0 &&
                            result.iops_service_cycles >=
                                result.bandwidth_service_cycles;
  const bool bandwidth_limited = result.bandwidth_service_cycles > 0 &&
                                 result.bandwidth_service_cycles >=
                                     result.iops_service_cycles;
  if (iops_limited) {
    stats.iops_limited_requests++;
    if (result.shared_iops_service_cycles == result.iops_service_cycles) {
      stats.shared_iops_limited_requests++;
    }
    if (result.direction_iops_service_cycles == result.iops_service_cycles) {
      stats.direction_iops_limited_requests++;
    }
  }
  if (bandwidth_limited) {
    stats.bandwidth_limited_requests++;
    if (result.shared_bandwidth_service_cycles ==
        result.bandwidth_service_cycles) {
      stats.shared_bandwidth_limited_requests++;
    }
    if (result.direction_bandwidth_service_cycles ==
        result.bandwidth_service_cycles) {
      stats.direction_bandwidth_limited_requests++;
    }
  }
  if (is_write) {
    stats.writes++;
    stats.bytes_written += request.bytes;
  } else {
    stats.reads++;
    stats.bytes_read += request.bytes;
  }
  return result;
}

void ssd_array_model::advance(uint64_t current_cycle) {
  for (uint32_t device = 0; device < m_devices.size(); ++device) {
    for (uint32_t controller = 0;
         controller < m_devices[device].controllers.size(); ++controller) {
      retire_controller(device, controller, current_cycle);
    }
  }
}

void ssd_array_model::retire_controller(uint32_t device_index,
                                        uint32_t controller_id,
                                        uint64_t current_cycle) {
  controller_state &controller =
      m_devices[device_index].controllers[controller_id];
  controller.last_observed_cycle =
      std::max(controller.last_observed_cycle, current_cycle);
  ssd_device_stats &stats = m_stats.devices[device_index];
  while (!controller.ready_cycles.empty() &&
         controller.ready_cycles.top() <= current_cycle) {
    controller.ready_cycles.pop();
    m_stats.completed++;
    if (m_stats.inflight_current > 0) m_stats.inflight_current--;
    stats.completed++;
    if (stats.inflight_current > 0) stats.inflight_current--;
  }
}

uint64_t ssd_array_model::controller_inflight(uint32_t device_id,
                                              uint32_t controller_id) const {
  auto found = m_device_index.find(device_id);
  if (found == m_device_index.end()) return 0;
  const device_state &device = m_devices[found->second];
  if (controller_id >= device.controllers.size()) return 0;
  return static_cast<uint64_t>(
      device.controllers[controller_id].ready_cycles.size());
}

std::optional<uint64_t> ssd_array_model::next_ready_cycle_for_queue(
    uint32_t queue_id) const {
  const route *mapped = route_for_queue(queue_id);
  if (!mapped) return std::nullopt;
  const controller_state &controller =
      m_devices[mapped->device_index].controllers[mapped->controller_id];
  if (controller.ready_cycles.empty()) return std::nullopt;
  return controller.ready_cycles.top();
}

std::optional<uint64_t> ssd_array_model::next_ready_cycle() const {
  std::optional<uint64_t> next;
  for (const device_state &device : m_devices) {
    for (const controller_state &controller : device.controllers) {
      if (controller.ready_cycles.empty()) continue;
      uint64_t ready = controller.ready_cycles.top();
      if (!next || ready < *next) next = ready;
    }
  }
  return next;
}

uint64_t ssd_array_model::sample_latency(
    const ssd_latency_profile &profile, uint32_t device_id,
    uint32_t controller_id, uint64_t sequence, uint64_t request_tag,
    bool *tail_sample) const {
  // Mix the fields in order: XORing hash(sequence) and hash(tag) directly
  // cancels both fields when a caller uses the common tag == sequence stream.
  // This remains deterministic without mutable RNG state, but now distinct
  // sequential requests retain independent jitter/tail samples.
  uint64_t key = splitmix64(profile.seed);
  key = splitmix64(key ^ (static_cast<uint64_t>(device_id) << 32 |
                         controller_id));
  key = splitmix64(key ^ sequence);
  key = splitmix64(key ^ request_tag);
  uint64_t jitter_hash = splitmix64(key);
  uint64_t tail_hash = splitmix64(jitter_hash);

  uint64_t latency = profile.base_cycles;
  if (profile.uniform_jitter_cycles > 0) {
    uint64_t jitter = profile.uniform_jitter_cycles ==
                              std::numeric_limits<uint64_t>::max()
                          ? jitter_hash
                          : jitter_hash %
                                (profile.uniform_jitter_cycles + 1);
    latency = saturating_add(latency, jitter);
  }
  bool tail = profile.tail_probability_ppm > 0 &&
              tail_hash % 1000000ULL < profile.tail_probability_ppm;
  if (tail) latency = saturating_add(latency, profile.tail_extra_cycles);
  if (tail_sample) *tail_sample = tail;
  return latency;
}

uint64_t ssd_array_model::rate_interval_cycles(uint64_t clock_hz,
                                               double rate,
                                               uint32_t controller_count,
                                               uint64_t units) {
  if (rate <= 0.0 || units == 0) return 0;
  long double raw = static_cast<long double>(clock_hz) *
                    static_cast<long double>(controller_count) *
                    static_cast<long double>(units) /
                    static_cast<long double>(rate);
  if (raw >= static_cast<long double>(
                 std::numeric_limits<uint64_t>::max())) {
    return std::numeric_limits<uint64_t>::max();
  }
  uint64_t rounded = static_cast<uint64_t>(std::ceil(raw));
  return rounded == 0 ? 1 : rounded;
}

uint64_t ssd_array_model::saturating_add(uint64_t lhs, uint64_t rhs) {
  if (rhs > std::numeric_limits<uint64_t>::max() - lhs) {
    return std::numeric_limits<uint64_t>::max();
  }
  return lhs + rhs;
}

uint64_t ssd_array_model::splitmix64(uint64_t value) {
  value += 0x9e3779b97f4a7c15ULL;
  value = (value ^ (value >> 30)) * 0xbf58476d1ce4e5b9ULL;
  value = (value ^ (value >> 27)) * 0x94d049bb133111ebULL;
  return value ^ (value >> 31);
}

}  // namespace gids
