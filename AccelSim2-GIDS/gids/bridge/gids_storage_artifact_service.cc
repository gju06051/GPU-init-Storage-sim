// Production SSD-service-only comparison driver. This does not execute GPU,
// PCIe, BaM SQ/CQ/CID, or page-cache operations; queue IDs are routing labels.
#include "gids_ssd_model.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <string>
#include <vector>

static void require(bool condition, const char *message) {
  if (!condition) {
    std::cerr << message << '\n';
    std::exit(3);
  }
}

static uint64_t integer(const char *text) {
  const std::string value(text);
  require(!value.empty() && value.find_first_not_of("0123456789") == std::string::npos,
          "expected positive decimal integer");
  const uint64_t result = std::stoull(value);
  require(result > 0, "zero argument is unsupported");
  return result;
}

int main(int argc, char **argv) {
  try {
    require(argc == 13, "expected profile, media, latency semantics, Hz, SSD count, controller QD, bytes, read IOPS, latency cycles, total requests, queues per SSD, interval cycles");
    const uint64_t hz = integer(argv[4]);
    const uint64_t count_arg = integer(argv[5]);
    const uint64_t depth_arg = integer(argv[6]);
    const uint64_t bytes = integer(argv[7]);
    size_t rate_end = 0;
    const double rate = std::stod(argv[8], &rate_end);
    require(rate_end == std::string(argv[8]).size() && std::isfinite(rate) && rate > 0,
            "invalid read IOPS");
    const uint64_t latency = integer(argv[9]);
    const uint64_t target = integer(argv[10]);
    const uint64_t queues_per_ssd = integer(argv[11]);
    const uint64_t interval = integer(argv[12]);
    require(count_arg <= 128 && depth_arg <= 65536 && queues_per_ssd <= 65536 &&
                target <= (1ULL << 28) && target % count_arg == 0,
            "out-of-scope or uneven service comparison");
    const auto count = static_cast<uint32_t>(count_arg);
    const auto depth = static_cast<uint32_t>(depth_arg);
    const uint64_t per_device = target / count;
    require(per_device > depth && bytes <= (1ULL << 20),
            "comparison must exercise finite controller admission");

    gids::ssd_array_config config;
    config.core_clock_hz = hz;
    config.num_queues = static_cast<uint32_t>(count * queues_per_ssd);
    for (uint32_t index = 0; index < count; ++index) {
      gids::ssd_device_config device;
      device.device_id = index;
      device.name = argv[1];
      device.profile_id = argv[1];
      device.media_family = argv[2];
      device.latency_semantics = argv[3];
      device.profile_request_bytes = bytes;
      device.profile_read_only = true;
      device.controller_count = 1;
      device.controller_queue_depth = depth;
      device.read_iops = rate;
      device.read_latency.base_cycles = latency;
      config.devices.push_back(device);
    }
    gids::ssd_array_model model(config);
    std::vector<std::vector<uint32_t>> queues(count);
    for (uint32_t queue = 0; queue < config.num_queues; ++queue) {
      const auto route = model.mapping_for_queue(queue);
      require(route && route->device_id < count && route->controller_id == 0,
              "invalid striped routing");
      queues[route->device_id].push_back(queue);
    }
    for (const auto &list : queues)
      require(list.size() == queues_per_ssd, "wrong per-device queue label count");

    std::vector<uint64_t> submitted(count, 0), first(count, 0), last(count, 0);
    uint64_t cycle = 0, rounds = 0;
    while (model.stats().completed < target) {
      bool progress;
      do {
        progress = false;
        for (uint32_t device = 0; device < count; ++device) {
          if (submitted[device] == per_device) continue;
          gids::ssd_request request;
          request.dispatch_cycle = cycle;
          request.queue_id = queues[device][submitted[device] % queues[device].size()];
          request.bytes = bytes;
          request.iops_units = 1;
          request.request_tag = submitted[device] * count + device;
          const auto result = model.schedule(request);
          if (!result.accepted()) {
            require(result.status == gids::ssd_schedule_status::controller_queue_full &&
                        model.controller_inflight(device, 0) == depth,
                    "unexpected service rejection");
            continue;
          }
          require(result.device_id == device && result.controller_id == 0 &&
                      result.direction_iops_service_cycles == interval &&
                      result.iops_service_cycles == interval &&
                      result.shared_iops_service_cycles == 0 &&
                      result.bandwidth_service_cycles == 0 &&
                      result.sampled_latency_cycles == latency && !result.tail_sample,
                  "resolved profile was not faithfully executed");
          if (!submitted[device]) first[device] = result.ready_cycle;
          require(result.ready_cycle > last[device], "nonforward device completion");
          last[device] = result.ready_cycle;
          ++submitted[device];
          progress = true;
          require(model.controller_inflight(device, 0) <= depth,
                  "finite controller admission exceeded");
        }
        require(++rounds <= target * 3 + depth + 1, "service driver did not progress");
      } while (progress);
      const auto next = model.next_ready_cycle();
      require(next && *next > cycle, "missing or nonforward next completion");
      cycle = *next;
      model.advance(cycle);
    }

    const auto &stats = model.stats();
    require(stats.accepted == target && stats.completed == target && model.empty() &&
                !model.next_ready_cycle() && stats.inflight_current == 0 &&
                stats.rejected_controller_queue_full > 0 &&
                stats.submit_attempts == target + stats.rejected_controller_queue_full &&
                stats.rejected_invalid_queue == 0 && stats.rejected_nonmonotonic_dispatch == 0 &&
                stats.rejected_profile_operation == 0 && stats.rejected_profile_request_size == 0,
            "full-work service drain/accounting failed");
    for (uint32_t device = 0; device < count; ++device) {
      const auto &entry = stats.devices[device];
      require(entry.device_id == device && entry.accepted == per_device &&
                  entry.completed == per_device && entry.reads == per_device &&
                  entry.bytes_read == per_device * bytes && entry.writes == 0 &&
                  entry.bytes_written == 0 && entry.inflight_current == 0 &&
                  entry.inflight_max == depth && model.controller_inflight(device, 0) == 0 &&
                  entry.sampled_latency_cycles == per_device * latency &&
                  entry.sampled_latency_max == latency && entry.tail_samples == 0,
              "per-device service drain/accounting failed");
    }
    model.advance(cycle + 1);
    require(model.stats().completed == target && model.empty(), "non-idempotent drain");

    std::cout << "{\"evidence_class\":\"production_ssd_service_only\",\"status\":\"PASS\","
              << "\"cycle\":" << cycle << ",\"accepted\":" << stats.accepted
              << ",\"completed\":" << stats.completed << ",\"inflight\":" << stats.inflight_current
              << ",\"queue_labels_total\":" << config.num_queues
              << ",\"queue_labels_per_ssd\":" << queues_per_ssd
              << ",\"interval_cycles\":" << interval
              << ",\"controller_full_rejections\":" << stats.rejected_controller_queue_full
              << ",\"devices\":[";
    for (uint32_t device = 0; device < count; ++device) {
      const auto &entry = stats.devices[device];
      if (device) std::cout << ',';
      std::cout << "{\"id\":" << device << ",\"accepted\":" << entry.accepted
                << ",\"completed\":" << entry.completed << ",\"reads\":" << entry.reads
                << ",\"writes\":" << entry.writes << ",\"bytes_read\":" << entry.bytes_read
                << ",\"bytes_written\":" << entry.bytes_written
                << ",\"inflight\":" << entry.inflight_current
                << ",\"inflight_max\":" << entry.inflight_max
                << ",\"first_ready\":" << first[device] << ",\"last_ready\":" << last[device]
                << ",\"queue_delay_cycles\":" << entry.queue_delay_cycles << '}';
    }
    std::cout << "]}\n";
    return 0;
  } catch (const std::exception &error) {
    std::cerr << error.what() << '\n';
    return 3;
  }
}
