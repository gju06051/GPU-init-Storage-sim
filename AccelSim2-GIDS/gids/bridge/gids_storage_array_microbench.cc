#include "gids_page_cache.h"
#include "gids_queue_model.h"
#include "gids_storage_backend.h"

#include <algorithm>
#include <cstdint>
#include <iostream>
#include <random>
#include <string>
#include <unordered_set>
#include <vector>

namespace {

struct scenario_result {
  std::string name;
  bool pass = false;
  gids::page_cache_stats cache_stats;
  gids::storage_backend_stats storage_stats;
  bool has_queue_stats = false;
  gids::queue_model_stats queue_stats;
  double hit_rate = 0.0;
  uint64_t final_cycle = 0;
};

bool check(bool condition, const std::string &message) {
  if (condition) return true;
  std::cerr << "CHECK failed: " << message << std::endl;
  return false;
}

void drain_ready(gids::fixed_latency_storage_backend &backend,
                 gids::page_cache &cache) {
  while (backend.has_completion()) {
    auto completion = backend.pop_completion();
    if (completion) cache.complete_fill(*completion);
  }
}

void drain_until_valid(gids::fixed_latency_storage_backend &backend,
                       gids::page_cache &cache, uint64_t storage_page,
                       uint64_t &cycle) {
  while (!cache.contains_valid(storage_page)) {
    cycle++;
    backend.cycle(cycle);
    drain_ready(backend, cache);
  }
  cycle = std::max(cycle, cache.last_touch_cycle(storage_page));
}

void access_blocking(gids::fixed_latency_storage_backend &backend,
                     gids::page_cache &cache, uint64_t storage_page,
                     uint64_t &cycle) {
  gids::page_cache_access access = cache.access_read(storage_page, cycle);
  if (access.status == gids::cache_access_status::hit) {
    cycle = std::max(cycle + 1, access.visible_cycle);
    return;
  }

  while (access.status == gids::cache_access_status::queue_full) {
    cycle++;
    backend.cycle(cycle);
    drain_ready(backend, cache);
    access = cache.access_read(storage_page, cycle);
  }

  cycle = std::max(cycle, access.visible_cycle);
  drain_until_valid(backend, cache, storage_page, cycle);
  cycle++;
}

void write_blocking(gids::fixed_latency_storage_backend &backend,
                    gids::page_cache &cache, uint64_t storage_page,
                    uint64_t &cycle) {
  gids::page_cache_access access = cache.access_write(storage_page, cycle);
  if (access.status == gids::cache_access_status::hit) {
    cycle = std::max(cycle + 1, access.visible_cycle);
    return;
  }

  while (access.status == gids::cache_access_status::queue_full) {
    cycle++;
    backend.cycle(cycle);
    drain_ready(backend, cache);
    access = cache.access_write(storage_page, cycle);
  }

  cycle = std::max(cycle, access.visible_cycle);
  drain_until_valid(backend, cache, storage_page, cycle);
  cycle++;
}

std::vector<uint64_t> sequential_pattern(uint64_t pages, uint64_t passes) {
  std::vector<uint64_t> pattern;
  pattern.reserve(pages * passes);
  for (uint64_t pass = 0; pass < passes; ++pass) {
    for (uint64_t page = 0; page < pages; ++page) pattern.push_back(page);
  }
  return pattern;
}

std::vector<uint64_t> random_pattern(uint64_t pages, uint64_t accesses,
                                     uint32_t seed) {
  std::mt19937 rng(seed);
  std::uniform_int_distribution<uint64_t> dist(0, pages - 1);
  std::vector<uint64_t> pattern;
  pattern.reserve(accesses);
  for (uint64_t i = 0; i < accesses; ++i) pattern.push_back(dist(rng));
  return pattern;
}

std::vector<gids::gpu_memory_request> two_warps_same_page(uint64_t page) {
  std::vector<gids::gpu_memory_request> requests;
  requests.reserve(64);
  for (uint32_t lane = 0; lane < 32; ++lane) {
    requests.push_back({page, 0, 0, lane});
  }
  for (uint32_t lane = 0; lane < 32; ++lane) {
    requests.push_back({page, 0, 1, lane});
  }
  return requests;
}

scenario_result run_pattern(const std::string &name,
                            const std::vector<uint64_t> &pattern,
                            uint32_t cache_pages, uint32_t num_queues,
                            uint64_t latency) {
  gids::storage_backend_config storage_config;
  storage_config.latency_cycles = latency;
  storage_config.queue_depth = 64;
  storage_config.page_size = 4096;
  storage_config.num_queues = num_queues;
  gids::fixed_latency_storage_backend backend(storage_config);

  gids::page_cache_config cache_config;
  cache_config.page_size = storage_config.page_size;
  cache_config.storage_block_size = 512;
  cache_config.cache_pages = cache_pages;
  cache_config.num_queues = num_queues;
  gids::page_cache cache(cache_config, backend);

  uint64_t cycle = 0;
  for (uint64_t page : pattern) access_blocking(backend, cache, page, cycle);
  drain_ready(backend, cache);

  scenario_result result;
  result.name = name;
  result.cache_stats = cache.stats();
  result.storage_stats = backend.stats();
  result.hit_rate = cache.hit_rate();
  result.final_cycle = cycle;
  return result;
}

scenario_result run_busy_duplicate() {
  gids::storage_backend_config storage_config;
  storage_config.latency_cycles = 5;
  storage_config.queue_depth = 8;
  storage_config.page_size = 4096;
  storage_config.num_queues = 1;
  gids::fixed_latency_storage_backend backend(storage_config);

  gids::page_cache_config cache_config;
  cache_config.page_size = storage_config.page_size;
  cache_config.storage_block_size = 512;
  cache_config.cache_pages = 2;
  cache_config.num_queues = 1;
  gids::page_cache cache(cache_config, backend);

  uint64_t cycle = 0;
  cache.access_read(0, cycle);
  cache.access_read(0, cycle);
  cache.access_read(0, cycle);
  drain_until_valid(backend, cache, 0, cycle);
  cache.access_read(0, cycle);

  scenario_result result;
  result.name = "busy-duplicate";
  result.cache_stats = cache.stats();
  result.storage_stats = backend.stats();
  result.hit_rate = cache.hit_rate();
  result.final_cycle = cycle;
  return result;
}

scenario_result run_queue_integrated() {
  gids::storage_backend_config storage_config;
  storage_config.latency_cycles = 5;
  storage_config.queue_depth = 8;
  storage_config.page_size = 4096;
  storage_config.num_queues = 2;
  gids::fixed_latency_storage_backend backend(storage_config);

  gids::queue_model_config queue_config;
  queue_config.num_queues = storage_config.num_queues;
  queue_config.sq_depth = 4;
  queue_config.cq_depth = 4;
  queue_config.cid_count = 4;
  queue_config.sq_doorbell_cycles = 2;
  queue_config.cq_doorbell_cycles = 1;
  queue_config.completion_poll_cycles = 3;
  gids::bam_queue_model queue_model(queue_config);

  gids::page_cache_config cache_config;
  cache_config.page_size = storage_config.page_size;
  cache_config.storage_block_size = 512;
  cache_config.cache_pages = 4;
  cache_config.num_queues = storage_config.num_queues;
  gids::page_cache cache(cache_config, backend, &queue_model);

  uint64_t cycle = 0;
  std::vector<uint64_t> pattern = sequential_pattern(4, 1);
  for (uint64_t page : pattern) access_blocking(backend, cache, page, cycle);
  drain_ready(backend, cache);

  scenario_result result;
  result.name = "queue-integrated";
  result.cache_stats = cache.stats();
  result.storage_stats = backend.stats();
  result.has_queue_stats = true;
  result.queue_stats = queue_model.stats();
  result.hit_rate = cache.hit_rate();
  result.final_cycle = cycle;
  return result;
}

scenario_result run_cache_timing() {
  gids::storage_backend_config storage_config;
  storage_config.latency_cycles = 5;
  storage_config.queue_depth = 8;
  storage_config.page_size = 4096;
  storage_config.num_queues = 1;
  gids::fixed_latency_storage_backend backend(storage_config);

  gids::page_cache_config cache_config;
  cache_config.page_size = storage_config.page_size;
  cache_config.storage_block_size = 512;
  cache_config.cache_pages = 2;
  cache_config.num_queues = 1;
  cache_config.hit_latency_cycles = 2;
  cache_config.miss_issue_cycles = 3;
  cache_config.busy_wait_cycles = 4;
  cache_config.fill_latency_cycles = 6;
  gids::page_cache cache(cache_config, backend);

  uint64_t cycle = 0;
  access_blocking(backend, cache, 0, cycle);
  access_blocking(backend, cache, 0, cycle);
  access_blocking(backend, cache, 1, cycle);
  drain_ready(backend, cache);

  scenario_result result;
  result.name = "cache-timing";
  result.cache_stats = cache.stats();
  result.storage_stats = backend.stats();
  result.hit_rate = cache.hit_rate();
  result.final_cycle = cycle;
  return result;
}

scenario_result run_dirty_writeback() {
  gids::storage_backend_config storage_config;
  storage_config.latency_cycles = 5;
  storage_config.queue_depth = 8;
  storage_config.page_size = 4096;
  storage_config.num_queues = 1;
  gids::fixed_latency_storage_backend backend(storage_config);

  gids::page_cache_config cache_config;
  cache_config.page_size = storage_config.page_size;
  cache_config.storage_block_size = 512;
  cache_config.cache_pages = 1;
  cache_config.num_queues = 1;
  gids::page_cache cache(cache_config, backend);

  uint64_t cycle = 0;
  write_blocking(backend, cache, 0, cycle);
  write_blocking(backend, cache, 1, cycle);
  drain_ready(backend, cache);

  scenario_result result;
  result.name = "dirty-writeback";
  result.cache_stats = cache.stats();
  result.storage_stats = backend.stats();
  result.hit_rate = cache.hit_rate();
  result.final_cycle = cycle;
  return result;
}

scenario_result run_coalesced_page_cache() {
  gids::storage_backend_config storage_config;
  storage_config.latency_cycles = 5;
  storage_config.queue_depth = 8;
  storage_config.page_size = 4096;
  storage_config.num_queues = 1;
  gids::fixed_latency_storage_backend backend(storage_config);

  gids::queue_model_config queue_config;
  queue_config.num_queues = 1;
  queue_config.sq_depth = 8;
  queue_config.cq_depth = 8;
  queue_config.cid_count = 8;
  queue_config.coalescing = gids::coalescing_scope::warp;
  gids::bam_queue_model queue_model(queue_config);

  gids::page_cache_config cache_config;
  cache_config.page_size = storage_config.page_size;
  cache_config.storage_block_size = 512;
  cache_config.cache_pages = 2;
  cache_config.num_queues = 1;
  gids::page_cache cache(cache_config, backend, &queue_model);

  uint64_t cycle = 0;
  std::vector<gids::coalesced_memory_request> groups =
      queue_model.coalesce(two_warps_same_page(7));
  for (const auto &group : groups) {
    cache.access_read_group(group.storage_page, group.merged_count, cycle);
  }
  drain_until_valid(backend, cache, 7, cycle);
  cache.access_read_group(7, 32, cycle);

  scenario_result result;
  result.name = "coalesced-page-cache";
  result.cache_stats = cache.stats();
  result.storage_stats = backend.stats();
  result.has_queue_stats = true;
  result.queue_stats = queue_model.stats();
  result.hit_rate = cache.hit_rate();
  result.final_cycle = cycle;
  return result;
}

bool check_bad_completion_guard() {
  gids::storage_backend_config storage_config;
  storage_config.latency_cycles = 3;
  storage_config.queue_depth = 4;
  storage_config.page_size = 4096;
  storage_config.num_queues = 1;
  gids::fixed_latency_storage_backend backend(storage_config);

  gids::queue_model_config queue_config;
  queue_config.num_queues = 1;
  queue_config.sq_depth = 4;
  queue_config.cq_depth = 4;
  queue_config.cid_count = 4;
  gids::bam_queue_model queue_model(queue_config);

  gids::page_cache_config cache_config;
  cache_config.page_size = storage_config.page_size;
  cache_config.storage_block_size = 512;
  cache_config.cache_pages = 1;
  cache_config.num_queues = 1;
  gids::page_cache cache(cache_config, backend, &queue_model);

  uint64_t cycle = 0;
  gids::page_cache_access access = cache.access_read(0, cycle);
  if (access.status != gids::cache_access_status::miss_issued ||
      !access.request_id) {
    return false;
  }

  gids::storage_completion bad_completion;
  bad_completion.request.queue_id = 0;
  bad_completion.request.cid = 0;
  bad_completion.request.request_id = *access.request_id + 1;
  bad_completion.request.target_cache_slot = access.cache_slot;
  bad_completion.completion_cycle = 1;
  if (cache.complete_fill(bad_completion)) return false;
  if (queue_model.stats().completed_to_cq != 0 ||
      queue_model.stats().dequeued != 0) {
    return false;
  }

  drain_until_valid(backend, cache, 0, cycle);
  return cache.contains_valid(0) && queue_model.stats().completed_to_cq == 1 &&
         queue_model.stats().dequeued == 1;
}

void print_result(const scenario_result &result) {
  std::cout << result.name
            << " accesses=" << result.cache_stats.accesses
            << " hits=" << result.cache_stats.hits
            << " misses=" << result.cache_stats.misses
            << " probes=" << result.cache_stats.cache_probes
            << " busy_waits=" << result.cache_stats.busy_waits
            << " evictions=" << result.cache_stats.evictions
            << " dirty_evictions=" << result.cache_stats.dirty_evictions
            << " storage_reads=" << result.cache_stats.storage_read_requests
            << " storage_writebacks="
            << result.cache_stats.storage_writeback_requests
            << " hbm_fills=" << result.cache_stats.hbm_fill_requests
            << " hbm_fill_bytes=" << result.cache_stats.hbm_fill_bytes
            << " cache_cycles=" << result.cache_stats.total_cache_cycles
            << " hit_rate=" << result.hit_rate
            << " accepted=" << result.storage_stats.accepted
            << " completed=" << result.storage_stats.completed
            << " latency_avg="
            << (result.storage_stats.latency_samples
                    ? static_cast<double>(result.storage_stats.latency_sum) /
                          static_cast<double>(
                              result.storage_stats.latency_samples)
                    : 0.0)
            << " final_cycle=" << result.final_cycle;
  if (result.has_queue_stats) {
    std::cout << " queue_submitted=" << result.queue_stats.submitted
              << " queue_completed=" << result.queue_stats.completed_to_cq
              << " queue_dequeued=" << result.queue_stats.dequeued
              << " queue_polls=" << result.queue_stats.cq_poll_attempts
              << " sq_db_cycles=" << result.queue_stats.sq_doorbell_cycles
              << " poll_cycles=" << result.queue_stats.completion_poll_cycles;
  }
  std::cout << std::endl;
}

}  // namespace

int main() {
  bool ok = true;

  scenario_result seq_fit = run_pattern(
      "sequential-fit", sequential_pattern(8, 2), 8, 4, 5);
  print_result(seq_fit);
  ok &= check(seq_fit.cache_stats.accesses == 16,
              "sequential-fit access count");
  ok &= check(seq_fit.cache_stats.misses == 8, "sequential-fit miss count");
  ok &= check(seq_fit.cache_stats.hits == 8, "sequential-fit hit count");
  ok &= check(seq_fit.cache_stats.storage_read_requests == 8,
              "sequential-fit storage reads");
  ok &= check(seq_fit.cache_stats.hbm_fill_requests == 8,
              "sequential-fit HBM fills");
  ok &= check(seq_fit.cache_stats.evictions == 0,
              "sequential-fit should not evict");

  scenario_result seq_thrash = run_pattern(
      "sequential-thrash", sequential_pattern(8, 2), 4, 4, 5);
  print_result(seq_thrash);
  ok &= check(seq_thrash.cache_stats.accesses == 16,
              "sequential-thrash access count");
  ok &= check(seq_thrash.cache_stats.misses == 16,
              "sequential-thrash miss count");
  ok &= check(seq_thrash.cache_stats.hits == 0,
              "sequential-thrash hit count");
  ok &= check(seq_thrash.cache_stats.evictions == 12,
              "sequential-thrash FIFO eviction count");

  std::vector<uint64_t> random = random_pattern(8, 64, 7);
  std::unordered_set<uint64_t> unique_pages(random.begin(), random.end());
  scenario_result random_fit =
      run_pattern("random-fit", random, 8, 4, 5);
  print_result(random_fit);
  ok &= check(random_fit.cache_stats.accesses == random.size(),
              "random-fit access count");
  ok &= check(random_fit.cache_stats.misses == unique_pages.size(),
              "random-fit misses should equal unique pages");
  ok &= check(random_fit.cache_stats.hits ==
                  random.size() - unique_pages.size(),
              "random-fit hits should be repeated accesses");
  ok &= check(random_fit.cache_stats.storage_read_requests ==
                  unique_pages.size(),
              "random-fit storage reads should equal unique pages");

  scenario_result busy = run_busy_duplicate();
  print_result(busy);
  ok &= check(busy.cache_stats.accesses == 4, "busy access count");
  ok &= check(busy.cache_stats.misses == 1, "busy should issue one miss");
  ok &= check(busy.cache_stats.busy_waits == 2,
              "busy should coalesce duplicate requests");
  ok &= check(busy.cache_stats.hits == 1,
              "busy should hit after completion");
  ok &= check(busy.cache_stats.storage_read_requests == 1,
              "busy should issue one storage request");

  scenario_result queue_integrated = run_queue_integrated();
  print_result(queue_integrated);
  ok &= check(queue_integrated.cache_stats.misses == 4,
              "queue-integrated should miss once per page");
  ok &= check(queue_integrated.storage_stats.accepted == 4,
              "queue-integrated backend accepts");
  ok &= check(queue_integrated.queue_stats.submitted == 4,
              "queue-integrated SQ submissions");
  ok &= check(queue_integrated.queue_stats.completed_to_cq == 4,
              "queue-integrated CQ completions");
  ok &= check(queue_integrated.queue_stats.dequeued == 4,
              "queue-integrated CQ dequeues");
  ok &= check(queue_integrated.queue_stats.cq_poll_attempts == 4,
              "queue-integrated completion polls");
  ok &= check(queue_integrated.queue_stats.sq_doorbell_cycles == 8,
              "queue-integrated SQ doorbell cycles");
  ok &= check(queue_integrated.queue_stats.cq_doorbell_cycles == 4,
              "queue-integrated CQ doorbell cycles");
  ok &= check(queue_integrated.queue_stats.completion_poll_cycles == 12,
              "queue-integrated poll cycles");

  scenario_result cache_timing = run_cache_timing();
  print_result(cache_timing);
  ok &= check(cache_timing.cache_stats.misses == 2,
              "cache-timing miss count");
  ok &= check(cache_timing.cache_stats.hits == 1,
              "cache-timing hit count");
  ok &= check(cache_timing.cache_stats.miss_issue_cycles == 6,
              "cache-timing miss issue cycles");
  ok &= check(cache_timing.cache_stats.hit_latency_cycles == 2,
              "cache-timing hit cycles");
  ok &= check(cache_timing.cache_stats.fill_latency_cycles == 12,
              "cache-timing fill cycles");
  ok &= check(cache_timing.cache_stats.total_cache_cycles == 20,
              "cache-timing total cache cycles");

  scenario_result dirty_writeback = run_dirty_writeback();
  print_result(dirty_writeback);
  ok &= check(dirty_writeback.cache_stats.misses == 2,
              "dirty-writeback miss count");
  ok &= check(dirty_writeback.cache_stats.dirty_evictions == 1,
              "dirty-writeback dirty eviction count");
  ok &= check(dirty_writeback.cache_stats.storage_read_requests == 2,
              "dirty-writeback storage reads");
  ok &= check(dirty_writeback.cache_stats.storage_writeback_requests == 1,
              "dirty-writeback storage writeback request");
  ok &= check(dirty_writeback.cache_stats.storage_writeback_completions == 1,
              "dirty-writeback storage writeback completion");
  ok &= check(dirty_writeback.storage_stats.write_requests == 1,
              "dirty-writeback backend write request");
  ok &= check(dirty_writeback.storage_stats.bytes_written == 4096,
              "dirty-writeback backend write bytes");

  scenario_result coalesced = run_coalesced_page_cache();
  print_result(coalesced);
  ok &= check(coalesced.cache_stats.accesses == 96,
              "coalesced logical access count");
  ok &= check(coalesced.cache_stats.cache_probes == 3,
              "coalesced page-cache probe count");
  ok &= check(coalesced.cache_stats.misses == 32,
              "coalesced logical miss count");
  ok &= check(coalesced.cache_stats.busy_waits == 32,
              "coalesced busy logical wait count");
  ok &= check(coalesced.cache_stats.hits == 32,
              "coalesced logical hit count");
  ok &= check(coalesced.cache_stats.storage_read_requests == 1,
              "coalesced storage read count");
  ok &= check(coalesced.cache_stats.max_waiters_per_page == 64,
              "coalesced waiter count");
  ok &= check(coalesced.queue_stats.coalescing_input_requests == 64 &&
                  coalesced.queue_stats.coalescing_output_requests == 2 &&
                  coalesced.queue_stats.coalescing_saved_requests == 62,
              "coalesced queue model counters");

  ok &= check(check_bad_completion_guard(),
              "bad completion should not release queue state before validation");

  std::cout << "gids_storage_array_microbench "
            << (ok ? "PASS" : "FAIL") << std::endl;
  return ok ? 0 : 1;
}
