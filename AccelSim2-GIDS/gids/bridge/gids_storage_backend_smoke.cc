#include "gids_storage_backend.h"

#include <cstdlib>
#include <iostream>
#include <string>

namespace {

bool check(bool condition, const std::string &message) {
  if (condition) return true;
  std::cerr << "CHECK failed: " << message << std::endl;
  return false;
}

gids::storage_request make_request(uint32_t queue_id, gids::storage_op op,
                                   uint64_t lba, uint64_t bytes,
                                   uint64_t slot, void *payload) {
  gids::storage_request request;
  request.queue_id = queue_id;
  request.op = op;
  request.storage_lba = lba;
  request.n_blocks = static_cast<uint32_t>(bytes / 512);
  request.bytes = bytes;
  request.target_cache_slot = slot;
  request.payload = payload;
  return request;
}

}  // namespace

int main() {
  gids::storage_backend_config config;
  config.latency_cycles = 7;
  config.queue_depth = 2;
  config.page_size = 4096;
  config.num_queues = 2;
  gids::fixed_latency_storage_backend backend(config);

  bool ok = true;
  ok &= check(backend.submit(make_request(0, gids::storage_op::read, 0, 4096, 0,
                                          reinterpret_cast<void *>(0x1000)),
                             10)
                  .has_value(),
              "first queue 0 read should be accepted");
  ok &= check(backend.submit(make_request(0, gids::storage_op::read, 8, 4096, 1,
                                          reinterpret_cast<void *>(0x1001)),
                             10)
                  .has_value(),
              "second queue 0 read should be accepted");
  ok &= check(!backend.submit(make_request(0, gids::storage_op::read, 16, 4096,
                                           2,
                                           reinterpret_cast<void *>(0x1002)),
                              10)
                   .has_value(),
              "third queue 0 read should be rejected by queue depth");
  ok &= check(backend.full(0), "queue 0 should report full");
  ok &= check(backend.submit(make_request(1, gids::storage_op::write, 24, 4096,
                                          3,
                                          reinterpret_cast<void *>(0x2000)),
                             10)
                  .has_value(),
              "queue 1 write should be accepted independently");

  backend.cycle(16);
  ok &= check(!backend.has_completion(), "no completion before latency expires");
  ok &= check(backend.pending_count() == 3, "three requests should be pending");

  backend.cycle(17);
  ok &= check(backend.pending_count() == 0, "all ready requests should drain");
  ok &= check(backend.completion_count() == 3,
              "three completions should be visible");
  ok &= check(backend.sq_occupancy(0) == 0 && backend.sq_occupancy(1) == 0,
              "SQ occupancy should drop after backend completion");
  ok &= check(backend.cq_occupancy(0) == 2 && backend.cq_occupancy(1) == 1,
              "CQ occupancy should reflect ready completions");

  auto first_q0 = backend.pop_completion(0);
  ok &= check(first_q0.has_value(), "queue-specific completion pop should work");
  ok &= check(first_q0->request.queue_id == 0, "popped completion queue id");
  ok &= check(first_q0->completion_cycle - first_q0->dispatch_cycle == 7,
              "completion latency should equal fixed latency");

  unsigned popped = first_q0 ? 1 : 0;
  while (backend.has_completion()) {
    auto completion = backend.pop_completion();
    ok &= check(completion.has_value(), "global completion pop should work");
    if (completion) popped++;
  }
  ok &= check(popped == 3, "all completions should be popped exactly once");
  ok &= check(backend.cq_occupancy(0) == 0 && backend.cq_occupancy(1) == 0,
              "CQ occupancy should drop after pop");

  const auto &stats = backend.stats();
  ok &= check(stats.submit_attempts == 4, "submit attempt count");
  ok &= check(stats.accepted == 3, "accepted count");
  ok &= check(stats.rejected_queue_full == 1, "queue full rejection count");
  ok &= check(stats.completed == 3, "completed count");
  ok &= check(stats.read_requests == 2 && stats.write_requests == 1,
              "read/write request counts");
  ok &= check(stats.bytes_read == 8192 && stats.bytes_written == 4096,
              "read/write byte counts");
  ok &= check(stats.latency_samples == 3 && stats.latency_sum == 21 &&
                  stats.latency_max == 7,
              "latency stats");
  ok &= check(backend.storage_latency_avg() == 7.0,
              "average latency should be fixed latency");
  ok &= check(backend.storage_latency_p50() == 7 &&
                  backend.storage_latency_p90() == 7 &&
                  backend.storage_latency_p99() == 7,
              "latency percentiles should equal fixed latency");
  ok &= check(stats.sq_occupancy_max == 3,
              "global SQ occupancy max should see three accepted requests");
  ok &= check(stats.cq_occupancy_max == 3,
              "global CQ occupancy max should see three ready completions");

  gids::storage_backend_config rate_config;
  rate_config.latency_cycles = 1000;
  rate_config.queue_depth = 8;
  rate_config.page_size = 512;
  rate_config.target_miops_unit_bytes = 512;
  rate_config.num_queues = 1;
  rate_config.target_miops = 1.0;
  rate_config.num_sched_instances = 1;
  gids::fixed_latency_storage_backend rate_backend(rate_config);
  ok &= check(rate_backend.submit(make_request(0, gids::storage_op::read, 0,
                                               512, 0, nullptr),
                                  0)
                  .has_value(),
              "rate-limited request 0");
  ok &= check(rate_backend.submit(make_request(0, gids::storage_op::read, 1,
                                               512, 1, nullptr),
                                  0)
                  .has_value(),
              "rate-limited request 1");
  ok &= check(rate_backend.submit(make_request(0, gids::storage_op::read, 2,
                                               512, 2, nullptr),
                                  0)
                  .has_value(),
              "rate-limited request 2");
  ok &= check(rate_backend.next_completion_cycle().has_value() &&
                  *rate_backend.next_completion_cycle() == 1000,
              "rate limiter next completion");
  rate_backend.cycle(999);
  ok &= check(!rate_backend.has_completion(),
              "rate-limited backend should not complete early");
  rate_backend.cycle(1000);
  ok &= check(rate_backend.completion_count() == 1,
              "rate-limited first completion");
  rate_backend.cycle(3000);
  ok &= check(rate_backend.completion_count() == 3,
              "rate-limited completions should be spaced by target MIOPS");
  ok &= check(rate_backend.stats().rate_limited_requests == 3,
              "rate-limited request counter");
  ok &= check(rate_backend.stats().rate_limit_delay_max == 2000,
              "rate-limited delay max");
  ok &= check(rate_backend.stats().latency_samples == 3 &&
                  rate_backend.stats().latency_sum == 6000 &&
                  rate_backend.stats().latency_max == 3000,
              "rate-limited completions should keep scheduled timestamps");
  while (rate_backend.has_completion()) rate_backend.pop_completion();

  gids::storage_backend_config swarmio_config;
  swarmio_config.latency_cycles = 1100;
  swarmio_config.queue_depth = 8;
  swarmio_config.page_size = 4096;
  swarmio_config.storage_block_size = 512;
  swarmio_config.num_queues = 1;
  swarmio_config.target_miops = 8.0;
  swarmio_config.target_miops_unit_bytes = 512;
  swarmio_config.num_sched_instances = 8;
  swarmio_config.swarmio_io_unit_bytes = 512;
  gids::fixed_latency_storage_backend swarmio_backend(swarmio_config);
  ok &= check(swarmio_backend.submit(make_request(0, gids::storage_op::read,
                                                  0, 4096, 0, nullptr),
                                     0)
                  .has_value(),
              "swarmio request 0");
  ok &= check(swarmio_backend.submit(make_request(0, gids::storage_op::read,
                                                  8, 4096, 1, nullptr),
                                     0)
                  .has_value(),
              "swarmio request 1");
  ok &= check(swarmio_backend.next_completion_cycle().has_value() &&
                  *swarmio_backend.next_completion_cycle() == 1100,
              "swarmio first completion includes min latency");
  swarmio_backend.cycle(1100);
  ok &= check(swarmio_backend.completion_count() == 1,
              "swarmio first 4KB page fill completes");
  swarmio_backend.cycle(2100);
  ok &= check(swarmio_backend.completion_count() == 2,
              "swarmio second page fill observes IO-unit queueing");
  ok &= check(swarmio_backend.stats().swarmio_unit_ops == 16,
              "swarmio should split two 4KB requests into sixteen 512B units");
  ok &= check(swarmio_backend.stats().swarmio_queue_delay_sum == 8000,
              "swarmio queued second request on eight scheduler instances");
  while (swarmio_backend.has_completion()) swarmio_backend.pop_completion();

  gids::storage_backend_config request_rate_config = swarmio_config;
  request_rate_config.target_miops = 1.0;
  request_rate_config.target_miops_unit_bytes = 4096;
  gids::fixed_latency_storage_backend request_rate_backend(
      request_rate_config);
  ok &= check(request_rate_backend.submit(
                  make_request(0, gids::storage_op::read, 0, 4096, 0,
                               nullptr),
                  0)
                  .has_value(),
              "request-rate 4KB request 0");
  ok &= check(request_rate_backend.submit(
                  make_request(0, gids::storage_op::read, 8, 4096, 1,
                               nullptr),
                  0)
                  .has_value(),
              "request-rate 4KB request 1");
  ok &= check(request_rate_backend.next_completion_cycle().has_value() &&
                  *request_rate_backend.next_completion_cycle() == 1100,
              "request-rate first 4KB request completion");
  request_rate_backend.cycle(2100);
  ok &= check(request_rate_backend.completion_count() == 2,
              "request-rate target unit should preserve 4KB request MIOPS");
  while (request_rate_backend.has_completion()) {
    request_rate_backend.pop_completion();
  }

  gids::storage_backend_config worker_config;
  worker_config.latency_cycles = 10;
  worker_config.queue_depth = 8;
  worker_config.num_queues = 2;
  worker_config.swarmio_num_service_units = 1;
  worker_config.swarmio_workers_per_service_unit = 1;
  worker_config.swarmio_worker_queue_size = 1;
  gids::fixed_latency_storage_backend worker_backend(worker_config);
  ok &= check(worker_backend.submit(make_request(0, gids::storage_op::read, 0,
                                                 4096, 0, nullptr),
                                    0)
                  .has_value(),
              "worker queue first request accepted");
  ok &= check(!worker_backend.submit(make_request(1, gids::storage_op::read,
                                                  8, 4096, 1, nullptr),
                                     0)
                   .has_value(),
              "worker queue should reject second request on shared worker");
  ok &= check(worker_backend.stats().rejected_worker_queue_full == 1,
              "worker queue full rejection count");

  setenv("GIDS_STORAGE_LATENCY", "11", 1);
  setenv("GIDS_STORAGE_QUEUE_DEPTH", "5", 1);
  setenv("GIDS_PAGE_SIZE", "8192", 1);
  setenv("GIDS_STORAGE_BLOCK_SIZE", "512", 1);
  setenv("GIDS_NUM_QUEUES", "4", 1);
  setenv("GIDS_STORAGE_TARGET_MIOPS", "2.5", 1);
  setenv("GIDS_STORAGE_TARGET_UNIT_BYTES", "4096", 1);
  setenv("GIDS_STORAGE_SCHED_INSTANCES", "8", 1);
  setenv("GIDS_SWARMIO_IO_UNIT_BYTES", "512", 1);
  setenv("GIDS_SWARMIO_NUM_SERVICE_UNITS", "16", 1);
  setenv("GIDS_SWARMIO_WORKERS_PER_SERVICE_UNIT", "1", 1);
  setenv("GIDS_SWARMIO_MAX_FETCH_SQES", "1024", 1);
  gids::storage_backend_config env_config =
      gids::storage_backend_config::from_env();
  ok &= check(env_config.latency_cycles == 11, "env latency");
  ok &= check(env_config.queue_depth == 5, "env queue depth");
  ok &= check(env_config.page_size == 8192, "legacy env page size alias");
  ok &= check(env_config.num_queues == 4, "env queue count");
  ok &= check(env_config.target_miops == 2.5, "env target MIOPS");
  ok &= check(env_config.target_miops_unit_bytes == 4096,
              "env target MIOPS unit bytes");
  ok &= check(env_config.num_sched_instances == 8,
              "env scheduler instances");
  ok &= check(env_config.swarmio_io_unit_bytes == 512,
              "env swarmio io-unit bytes");
  ok &= check(env_config.swarmio_num_service_units == 16,
              "env swarmio service units");
  ok &= check(env_config.swarmio_workers_per_service_unit == 1,
              "env swarmio workers per service unit");
  ok &= check(env_config.swarmio_max_fetch_sqes == 1024,
              "env swarmio max fetch sqes");

  setenv("GIDS_CACHE_PAGE_SIZE", "16384", 1);
  env_config = gids::storage_backend_config::from_env();
  ok &= check(env_config.page_size == 16384,
              "GIDS_CACHE_PAGE_SIZE should override GIDS_PAGE_SIZE alias");

  std::cout << "gids_storage_backend_smoke "
            << (ok ? "PASS" : "FAIL")
            << " accepted=" << stats.accepted
            << " completed=" << stats.completed
            << " rejected_queue_full=" << stats.rejected_queue_full
            << " latency_avg=" << backend.storage_latency_avg()
            << " sq_occ_max=" << stats.sq_occupancy_max
            << " cq_occ_max=" << stats.cq_occupancy_max << std::endl;
  return ok ? 0 : 1;
}
