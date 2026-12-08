#include "gids_page_cache.h"
#include "gids_storage_backend.h"

#include <algorithm>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <random>
#include <string>
#include <vector>

namespace {

struct stream_result {
  std::string scenario;
  std::string kind;
  uint64_t requests = 0;
  uint64_t request_bytes = 512;
  uint64_t window = 0;
  uint64_t latency = 0;
  double target_miops = 0.0;
  uint64_t first_completion = 0;
  uint64_t last_completion = 0;
  uint64_t elapsed = 0;
  gids::storage_backend_stats storage;
  double avg_latency = 0.0;
  uint64_t p50 = 0;
  uint64_t p90 = 0;
  uint64_t p99 = 0;
};

struct cache_result {
  std::string scenario;
  gids::page_cache_stats cache;
  gids::storage_backend_stats storage;
  uint64_t elapsed = 0;
  double hit_rate = 0.0;
};

gids::storage_request make_request(uint64_t index, uint32_t queue_id,
                                   uint64_t bytes) {
  gids::storage_request request;
  request.queue_id = queue_id;
  request.cid = static_cast<uint16_t>(index & 0xffff);
  request.storage_lba = index * (bytes / 512);
  request.n_blocks = static_cast<uint32_t>(bytes / 512);
  request.bytes = bytes;
  request.target_cache_slot = index;
  return request;
}

stream_result run_stream(const std::string &scenario, uint64_t requests,
                         uint64_t window, uint64_t latency,
                         double target_miops, uint64_t request_bytes = 512) {
  gids::storage_backend_config config;
  config.latency_cycles = latency;
  config.queue_depth = 1024;
  config.page_size = request_bytes;
  config.storage_block_size = 512;
  config.num_queues = 128;
  config.target_miops = target_miops;
  config.target_miops_unit_bytes = request_bytes;
  config.num_sched_instances = 8;
  config.swarmio_io_unit_bytes = 512;
  gids::fixed_latency_storage_backend backend(config);

  uint64_t cycle = 0;
  uint64_t submitted = 0;
  uint64_t completed = 0;
  uint32_t next_queue = 0;
  uint64_t first_completion = 0;
  uint64_t last_completion = 0;

  while (completed < requests) {
    bool accepted = false;
    uint32_t blocked_queues = 0;
    while (submitted < requests && submitted - completed < window &&
           blocked_queues < config.num_queues) {
      uint32_t queue_id = next_queue++ % config.num_queues;
      if (!backend.can_accept(queue_id)) {
        blocked_queues++;
        continue;
      }
      if (backend.submit(make_request(submitted, queue_id, request_bytes),
                         cycle)) {
        submitted++;
        accepted = true;
        blocked_queues = 0;
      } else {
        blocked_queues++;
      }
    }

    std::optional<uint64_t> next = backend.next_completion_cycle();
    if (!next) {
      if (!accepted && submitted < requests) cycle++;
      continue;
    }
    cycle = std::max(cycle, *next);
    backend.cycle(cycle);
    while (backend.has_completion()) {
      std::optional<gids::storage_completion> completion =
          backend.pop_completion();
      if (!completion) break;
      completed++;
      if (first_completion == 0) {
        first_completion = completion->completion_cycle;
      }
      last_completion = completion->completion_cycle;
    }
  }

  stream_result result;
  result.scenario = scenario;
  result.kind = "stream";
  result.requests = requests;
  result.request_bytes = request_bytes;
  result.window = window;
  result.latency = latency;
  result.target_miops = target_miops;
  result.first_completion = first_completion;
  result.last_completion = last_completion;
  result.elapsed = cycle;
  result.storage = backend.stats();
  result.avg_latency = backend.storage_latency_avg();
  result.p50 = backend.storage_latency_p50();
  result.p90 = backend.storage_latency_p90();
  result.p99 = backend.storage_latency_p99();
  return result;
}

stream_result run_queue_overload() {
  gids::storage_backend_config config;
  config.latency_cycles = 1000;
  config.queue_depth = 4;
  config.page_size = 512;
  config.storage_block_size = 512;
  config.num_queues = 1;
  gids::fixed_latency_storage_backend backend(config);

  for (uint64_t index = 0; index < 8; ++index) {
    backend.submit(make_request(index, 0, 512), 0);
  }
  uint64_t cycle = *backend.next_completion_cycle();
  backend.cycle(cycle);
  while (backend.has_completion()) backend.pop_completion();

  stream_result result;
  result.scenario = "queue_overload_qd4_submit8";
  result.kind = "overload";
  result.requests = 8;
  result.request_bytes = 512;
  result.window = 8;
  result.latency = 1000;
  result.elapsed = cycle;
  result.first_completion = cycle;
  result.last_completion = cycle;
  result.storage = backend.stats();
  result.avg_latency = backend.storage_latency_avg();
  result.p50 = backend.storage_latency_p50();
  result.p90 = backend.storage_latency_p90();
  result.p99 = backend.storage_latency_p99();
  return result;
}

void drain_ready(gids::fixed_latency_storage_backend &backend,
                 gids::page_cache &cache) {
  while (backend.has_completion()) {
    std::optional<gids::storage_completion> completion =
        backend.pop_completion();
    if (completion) cache.complete_fill(*completion);
  }
}

void access_blocking(gids::fixed_latency_storage_backend &backend,
                     gids::page_cache &cache, uint64_t page,
                     uint64_t &cycle) {
  gids::page_cache_access access = cache.access_read(page, cycle);
  while (access.status == gids::cache_access_status::queue_full) {
    std::optional<uint64_t> next = backend.next_completion_cycle();
    cycle = next ? std::max(cycle + 1, *next) : cycle + 1;
    backend.cycle(cycle);
    drain_ready(backend, cache);
    access = cache.access_read(page, cycle);
  }
  if (access.status == gids::cache_access_status::hit) {
    cycle = std::max(cycle + 1, access.visible_cycle);
    return;
  }
  while (!cache.contains_valid(page)) {
    std::optional<uint64_t> next = backend.next_completion_cycle();
    cycle = next ? std::max(cycle + 1, *next) : cycle + 1;
    backend.cycle(cycle);
    drain_ready(backend, cache);
  }
  cycle = std::max(cycle, cache.last_touch_cycle(page)) + 1;
}

cache_result run_cache_pattern(const std::string &scenario,
                               const std::vector<uint64_t> &pattern,
                               uint32_t cache_pages) {
  gids::storage_backend_config storage_config;
  storage_config.latency_cycles = 1000;
  storage_config.queue_depth = 64;
  storage_config.page_size = 4096;
  storage_config.storage_block_size = 512;
  storage_config.num_queues = 8;
  gids::fixed_latency_storage_backend backend(storage_config);

  gids::page_cache_config cache_config;
  cache_config.page_size = 4096;
  cache_config.storage_block_size = 512;
  cache_config.cache_pages = cache_pages;
  cache_config.num_queues = 8;
  gids::page_cache cache(cache_config, backend);

  uint64_t cycle = 0;
  for (uint64_t page : pattern) {
    access_blocking(backend, cache, page, cycle);
  }
  drain_ready(backend, cache);

  cache_result result;
  result.scenario = scenario;
  result.cache = cache.stats();
  result.storage = backend.stats();
  result.elapsed = cycle;
  result.hit_rate = cache.hit_rate();
  return result;
}

std::vector<uint64_t> repeated_working_set(uint64_t pages, uint64_t passes) {
  std::vector<uint64_t> pattern;
  pattern.reserve(pages * passes);
  for (uint64_t pass = 0; pass < passes; ++pass) {
    for (uint64_t page = 0; page < pages; ++page) pattern.push_back(page);
  }
  return pattern;
}

std::vector<uint64_t> stride_pattern(uint64_t pages, uint64_t accesses,
                                     uint64_t stride) {
  std::vector<uint64_t> pattern;
  pattern.reserve(accesses);
  for (uint64_t index = 0; index < accesses; ++index) {
    pattern.push_back((index * stride) % pages);
  }
  return pattern;
}

std::vector<uint64_t> random_pattern(uint64_t pages, uint64_t accesses,
                                     uint32_t seed) {
  std::mt19937 rng(seed);
  std::uniform_int_distribution<uint64_t> page(0, pages - 1);
  std::vector<uint64_t> pattern;
  pattern.reserve(accesses);
  for (uint64_t index = 0; index < accesses; ++index) {
    pattern.push_back(page(rng));
  }
  return pattern;
}

std::vector<uint64_t> hot_cold_pattern(uint64_t accesses, uint32_t seed) {
  std::mt19937 rng(seed);
  std::uniform_int_distribution<uint64_t> hot(0, 7);
  std::uniform_int_distribution<uint64_t> cold(8, 127);
  std::uniform_int_distribution<unsigned> percentile(0, 99);
  std::vector<uint64_t> pattern;
  pattern.reserve(accesses);
  for (uint64_t index = 0; index < accesses; ++index) {
    pattern.push_back(percentile(rng) < 90 ? hot(rng) : cold(rng));
  }
  return pattern;
}

double completion_window_miops(const stream_result &result) {
  if (result.storage.completed <= 1 ||
      result.last_completion <= result.first_completion) {
    return 0.0;
  }
  return static_cast<double>(result.storage.completed - 1) * 1000.0 /
         static_cast<double>(result.last_completion - result.first_completion);
}

void print_header() {
  std::cout
      << "scenario,kind,requests,accepted,completed,request_bytes,window,"
         "latency_cycles,target_miops,elapsed_cycles,completion_window_cycles,"
         "completion_window_miops,avg_latency,p50_latency,p90_latency,"
         "p99_latency,sq_occupancy_max,queue_full_rejections,cache_accesses,"
         "cache_hits,cache_misses,cache_hit_rate,storage_requests\n";
}

void print_stream(const stream_result &result) {
  uint64_t completion_window =
      result.last_completion > result.first_completion
          ? result.last_completion - result.first_completion
          : 0;
  std::cout << result.scenario << ',' << result.kind << ',' << result.requests
            << ',' << result.storage.accepted << ',' << result.storage.completed
            << ',' << result.request_bytes << ',' << result.window << ','
            << result.latency << ',' << result.target_miops << ','
            << result.elapsed << ',' << completion_window << ','
            << completion_window_miops(result) << ',' << result.avg_latency
            << ',' << result.p50 << ',' << result.p90 << ',' << result.p99
            << ',' << result.storage.sq_occupancy_max << ','
            << result.storage.rejected_queue_full << ",0,0,0,0,0\n";
}

void print_cache(const cache_result &result) {
  std::cout << result.scenario << ",cache," << result.cache.accesses << ','
            << result.storage.accepted << ',' << result.storage.completed
            << ",4096,1,1000,0," << result.elapsed
            << ",0,0," << result.storage.latency_sum << ","
            << "0,0,0," << result.storage.sq_occupancy_max << ','
            << result.storage.rejected_queue_full << ','
            << result.cache.accesses << ',' << result.cache.hits << ','
            << result.cache.misses << ',' << result.hit_rate << ','
            << result.cache.storage_read_requests << '\n';
}

}  // namespace

int main() {
  std::cout << std::fixed << std::setprecision(6);
  print_header();

  print_stream(run_stream("serialized_random_mlp1", 512, 1, 20000, 5.0));
  print_stream(run_stream("high_mlp_random_64", 4096, 64, 20000, 5.0));
  print_stream(run_stream("latency_10us_target5m", 8192, 1024, 10000, 5.0));
  print_stream(run_stream("latency_40us_target5m", 8192, 1024, 40000, 5.0));
  print_stream(run_stream("target_2p5m", 8192, 1024, 20000, 2.5));
  print_stream(run_stream("target_10m", 8192, 1024, 20000, 10.0));
  print_stream(run_queue_overload());

  print_cache(run_cache_pattern(
      "repeated_working_set_fit", repeated_working_set(16, 4), 32));
  print_cache(run_cache_pattern(
      "sequential_working_set_thrash", repeated_working_set(64, 2), 32));
  print_cache(run_cache_pattern(
      "stride4_reuse", stride_pattern(64, 128, 4), 32));
  print_cache(run_cache_pattern(
      "uniform_random", random_pattern(128, 256, 7), 32));
  print_cache(run_cache_pattern(
      "hot_cold_90_10", hot_cold_pattern(256, 11), 32));
  return 0;
}
