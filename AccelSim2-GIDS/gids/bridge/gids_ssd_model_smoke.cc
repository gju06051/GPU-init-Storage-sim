#include "gids_ssd_model.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <functional>
#include <iostream>
#include <limits>
#include <set>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {

bool check(bool condition, const std::string &message) {
  if (!condition) std::cerr << "FAIL: " << message << '\n';
  return condition;
}

bool check_clean_drain(gids::ssd_array_model &model) {
  model.advance(std::numeric_limits<uint64_t>::max());
  const auto &stats = model.stats();
  bool ok = check(model.empty() && !model.next_ready_cycle() &&
                      stats.accepted == stats.completed &&
                      stats.inflight_current == 0,
                  "array drains every accepted request exactly once");
  uint64_t accepted = 0;
  uint64_t completed = 0;
  for (const auto &device : stats.devices) {
    accepted += device.accepted;
    completed += device.completed;
    ok &= check(device.accepted == device.completed &&
                    device.inflight_current == 0 &&
                    device.accepted == device.reads + device.writes,
                "per-device drain conserves reads and writes");
  }
  ok &= check(accepted == stats.accepted && completed == stats.completed,
              "device counters sum to the array counters");
  model.advance(std::numeric_limits<uint64_t>::max());
  ok &= check(model.stats().completed == completed,
              "repeated drain cannot double-complete a request");
  return ok;
}

gids::ssd_device_config make_device(uint32_t id, uint32_t controllers = 1) {
  gids::ssd_device_config device;
  device.device_id = id;
  device.name = "test-ssd-" + std::to_string(id);
  device.controller_count = controllers;
  device.read_latency.base_cycles = 10;
  device.write_latency.base_cycles = 20;
  return device;
}

bool test_device_parallelism_and_aggregate_fallback() {
  gids::ssd_array_config config;
  config.core_clock_hz = 1000000000ULL;
  config.num_queues = 2;
  config.aggregate_target_miops = 2.0;
  config.devices = {make_device(10), make_device(20)};
  gids::ssd_array_model model(config);

  const gids::ssd_device_config *device10 = model.device_config(10);
  const gids::ssd_device_config *device20 = model.device_config(20);
  bool ok = true;
  ok &= check(device10 && device10->shared_iops == 1000000.0,
              "legacy aggregate MIOPS is divided across SSDs");
  ok &= check(device20 && device20->shared_iops == 1000000.0 &&
                  device20->read_iops == 0.0 &&
                  device20->write_iops == 0.0,
              "legacy aggregate MIOPS is a shared read/write budget");

  gids::ssd_request q0;
  q0.queue_id = 0;
  q0.bytes = 4096;
  gids::ssd_request q1 = q0;
  q1.queue_id = 1;
  gids::ssd_schedule_result first0 = model.schedule(q0);
  gids::ssd_schedule_result first1 = model.schedule(q1);
  gids::ssd_schedule_result second0 = model.schedule(q0);
  gids::ssd_schedule_result second1 = model.schedule(q1);

  ok &= check(first0.accepted() && first1.accepted() &&
                  second0.accepted() && second1.accepted(),
              "parallel device requests accepted");
  ok &= check(first0.device_id != first1.device_id,
              "striped queues select distinct SSDs");
  ok &= check(first0.service_start_cycle == 0 &&
                  first1.service_start_cycle == 0,
              "different SSDs do not share a global service clock");
  ok &= check(second0.service_start_cycle == 1000 &&
                  second1.service_start_cycle == 1000,
              "each SSD independently enforces its one-MIOPS share");
  return check_clean_drain(model) && ok;
}

bool test_mixed_read_write_shared_iops_and_asymmetry() {
  gids::ssd_array_config config;
  config.core_clock_hz = 1000000000ULL;
  config.num_queues = 1;
  config.aggregate_target_miops = 1.0;
  gids::ssd_device_config device = make_device(0);
  device.read_iops = 2000000.0;
  device.write_iops = 500000.0;
  config.devices = {device};
  gids::ssd_array_model model(config);

  const gids::ssd_device_config *resolved = model.device_config(0);
  gids::ssd_request read;
  read.queue_id = 0;
  read.bytes = 4096;
  gids::ssd_request write = read;
  write.operation = gids::ssd_operation::write;

  gids::ssd_schedule_result r0 = model.schedule(read);
  gids::ssd_schedule_result w0 = model.schedule(write);
  gids::ssd_schedule_result r1 = model.schedule(read);
  gids::ssd_schedule_result w1 = model.schedule(write);

  bool ok = true;
  ok &= check(resolved && resolved->shared_iops == 1000000.0 &&
                  resolved->read_iops == 2000000.0 &&
                  resolved->write_iops == 500000.0,
              "shared aggregate and per-SSD direction IOPS coexist");
  ok &= check(r0.service_start_cycle == 0 &&
                  r0.shared_iops_service_cycles == 1000 &&
                  r0.direction_iops_service_cycles == 500,
              "read consumes the device-wide shared IOPS clock");
  ok &= check(w0.service_start_cycle == 1000 &&
                  w0.shared_iops_service_cycles == 1000 &&
                  w0.direction_iops_service_cycles == 2000,
              "mixed write cannot double the shared target and sees its cap");
  ok &= check(r1.service_start_cycle == 2000 &&
                  w1.service_start_cycle == 3000,
              "mixed stream preserves shared aggregate and write asymmetry");
  ok &= check(model.stats().devices[0].shared_iops_limited_requests == 2 &&
                  model.stats().devices[0].direction_iops_limited_requests ==
                      2,
              "shared and direction IOPS bottlenecks are distinguished");
  return check_clean_drain(model) && ok;
}

bool test_mixed_read_write_shared_bandwidth_and_asymmetry() {
  gids::ssd_array_config config;
  config.core_clock_hz = 1000000000ULL;
  config.num_queues = 1;
  config.aggregate_shared_bandwidth_bytes_per_second = 1000000000.0;
  gids::ssd_device_config device = make_device(0);
  device.read_bandwidth_bytes_per_second = 2000000000.0;
  device.write_bandwidth_bytes_per_second = 500000000.0;
  config.devices = {device};
  gids::ssd_array_model model(config);

  gids::ssd_request read;
  read.queue_id = 0;
  read.bytes = 4096;
  gids::ssd_request write = read;
  write.operation = gids::ssd_operation::write;

  gids::ssd_schedule_result r0 = model.schedule(read);
  gids::ssd_schedule_result w0 = model.schedule(write);
  gids::ssd_schedule_result r1 = model.schedule(read);
  gids::ssd_schedule_result w1 = model.schedule(write);

  bool ok = true;
  ok &= check(r0.service_start_cycle == 0 &&
                  r0.shared_bandwidth_service_cycles == 4096 &&
                  r0.direction_bandwidth_service_cycles == 2048,
              "read consumes the shared byte-rate clock");
  ok &= check(w0.service_start_cycle == 4096 &&
                  w0.shared_bandwidth_service_cycles == 4096 &&
                  w0.direction_bandwidth_service_cycles == 8192,
              "mixed write shares bytes and sees its asymmetric ceiling");
  ok &= check(r1.service_start_cycle == 8192 &&
                  w1.service_start_cycle == 12288,
              "shared byte cap and write byte cap remain jointly active");
  ok &= check(
      model.stats().devices[0].shared_bandwidth_limited_requests == 2 &&
          model.stats().devices[0].direction_bandwidth_limited_requests == 2,
      "shared and direction byte bottlenecks are distinguished");
  return check_clean_drain(model) && ok;
}

bool test_explicit_mapping_and_independent_limits() {
  gids::ssd_array_config config;
  config.core_clock_hz = 1000000000ULL;
  gids::ssd_device_config device = make_device(7, 2);
  device.read_iops = 4000000.0;
  device.read_bandwidth_bytes_per_second = 2000000000.0;
  device.write_iops = 500000.0;
  device.write_bandwidth_bytes_per_second = 8000000000.0;
  config.devices = {device};
  config.queue_mapping = {{3, 7, 0}, {9, 7, 1}};
  gids::ssd_array_model model(config);

  gids::ssd_request read;
  read.queue_id = 3;
  read.bytes = 4096;
  read.iops_units = 2;
  gids::ssd_schedule_result r0 = model.schedule(read);
  gids::ssd_schedule_result r1 = model.schedule(read);
  gids::ssd_request other_controller = read;
  other_controller.queue_id = 9;
  gids::ssd_schedule_result r_other = model.schedule(other_controller);

  gids::ssd_request write = read;
  write.iops_units = 1;
  write.operation = gids::ssd_operation::write;
  gids::ssd_schedule_result w0 = model.schedule(write);

  bool ok = true;
  ok &= check(r0.accepted() && r0.device_id == 7 && r0.controller_id == 0,
              "explicit queue-to-controller mapping is honored");
  ok &= check(r0.iops_service_cycles == 1000,
              "multiple calibrated I/O units consume multiple IOPS slots");
  ok &= check(r0.bandwidth_service_cycles == 4096,
              "byte bandwidth remains based on request bytes");
  ok &= check(r1.service_start_cycle == 4096,
              "read bandwidth, not read IOPS, determines the next slot");
  ok &= check(r_other.controller_id == 1 &&
                  r_other.service_start_cycle == 0,
              "controllers retain independent scheduling state");
  ok &= check(w0.service_start_cycle == 0 &&
                  w0.iops_service_cycles == 4000 &&
                  w0.bandwidth_service_cycles == 1024,
              "write limits are asymmetric and independent of read state");
  return check_clean_drain(model) && ok;
}

bool test_controller_queue_depth() {
  gids::ssd_array_config config;
  config.core_clock_hz = 1000000000ULL;
  config.num_queues = 1;
  gids::ssd_device_config device = make_device(0);
  device.controller_queue_depth = 1;
  config.devices = {device};
  gids::ssd_array_model model(config);

  gids::ssd_request request;
  request.queue_id = 0;
  request.bytes = 512;
  gids::ssd_schedule_result first = model.schedule(request);
  gids::ssd_schedule_result full = model.schedule(request);
  std::optional<uint64_t> retry_cycle =
      model.next_ready_cycle_for_queue(request.queue_id);
  request.dispatch_cycle = 10;
  gids::ssd_schedule_result after_completion = model.schedule(request);

  bool ok = true;
  ok &= check(first.accepted() && first.ready_cycle == 10,
              "fixed device latency sets the first completion");
  ok &= check(full.status == gids::ssd_schedule_status::controller_queue_full,
              "finite controller queue rejects excess admission");
  ok &= check(retry_cycle && *retry_cycle == 10,
              "queue-full recovery names its mapped controller completion");
  ok &= check(after_completion.accepted(),
              "ready requests retire before same-cycle admission");
  ok &= check(model.stats().rejected_controller_queue_full == 1,
              "queue-full rejection is counted");
  return check_clean_drain(model) && ok;
}

bool test_deterministic_tail_latency() {
  gids::ssd_array_config config;
  config.core_clock_hz = 1000000000ULL;
  config.num_queues = 1;
  gids::ssd_device_config device = make_device(0);
  device.read_latency.base_cycles = 100;
  device.read_latency.uniform_jitter_cycles = 31;
  device.read_latency.tail_extra_cycles = 1000;
  device.read_latency.tail_probability_ppm = 250000;
  device.read_latency.seed = 0x12345678ULL;
  config.devices = {device};

  gids::ssd_array_model a(config);
  gids::ssd_array_model b(config);
  bool ok = true;
  uint64_t tails = 0;
  for (uint64_t i = 0; i < 128; ++i) {
    gids::ssd_request request;
    request.queue_id = 0;
    request.bytes = 512;
    request.request_tag = i * 17 + 3;
    gids::ssd_schedule_result ar = a.schedule(request);
    gids::ssd_schedule_result br = b.schedule(request);
    ok &= check(ar.sampled_latency_cycles == br.sampled_latency_cycles &&
                    ar.tail_sample == br.tail_sample,
                "hash latency sampling is reproducible");
    tails += ar.tail_sample ? 1 : 0;
  }
  ok &= check(tails > 0 && tails < 128,
              "optional tail distribution produces both body and tail");
  ok &= check(a.stats().devices[0].tail_samples == tails,
              "per-device tail statistics are recorded");
  return check_clean_drain(a) && check_clean_drain(b) && ok;
}

bool test_nonmonotonic_dispatch_guard() {
  gids::ssd_array_config config;
  config.core_clock_hz = 1000000000ULL;
  config.num_queues = 1;
  config.devices = {make_device(0)};
  gids::ssd_array_model model(config);

  gids::ssd_request future;
  future.queue_id = 0;
  future.bytes = 4096;
  future.dispatch_cycle = 100;
  gids::ssd_schedule_result first = model.schedule(future);
  gids::ssd_request earlier = future;
  earlier.dispatch_cycle = 10;
  gids::ssd_schedule_result rejected = model.schedule(earlier);

  bool ok = true;
  ok &= check(first.accepted(), "future-dated guard setup is accepted");
  ok &= check(
      rejected.status == gids::ssd_schedule_status::nonmonotonic_dispatch,
      "later-created earlier arrival cannot follow a future reservation");
  ok &= check(model.stats().rejected_nonmonotonic_dispatch == 1,
              "nonmonotonic dispatch rejection is counted");
  return check_clean_drain(model) && ok;
}

bool test_latency_iops_independence() {
  gids::ssd_array_config config;
  config.core_clock_hz = 1000000000ULL;
  config.num_queues = 1;
  auto device = make_device(0);
  device.shared_iops = 1000000;
  device.read_latency.base_cycles = 10000;
  config.devices = {device};
  gids::ssd_array_model low_latency(config);
  config.devices[0].read_latency.base_cycles = 40000;
  gids::ssd_array_model high_latency(config);
  config.devices[0].shared_iops = 4000000;
  gids::ssd_array_model higher_iops(config);
  bool ok = true;
  for (uint64_t i = 0; i < 128; ++i) {
    gids::ssd_request request;
    request.bytes = 4096;
    request.request_tag = i;
    const auto low = low_latency.schedule(request);
    const auto high = high_latency.schedule(request);
    const auto fast = higher_iops.schedule(request);
    ok &= check(low.accepted() && high.accepted() && fast.accepted(),
                "independence streams accept all work");
    ok &= check(low.service_start_cycle == i * 1000 &&
                    high.service_start_cycle == low.service_start_cycle &&
                    high.ready_cycle - low.ready_cycle == 30000,
                "latency changes the completion offset, not the IOPS interval");
    ok &= check(fast.service_start_cycle == i * 250 &&
                    fast.sampled_latency_cycles == high.sampled_latency_cycles,
                "four times IOPS changes spacing without changing latency");
  }
  return check_clean_drain(low_latency) && check_clean_drain(high_latency) &&
         check_clean_drain(higher_iops) && ok;
}

bool test_finite_admission_has_no_rejection_side_effects() {
  gids::ssd_array_config config;
  config.core_clock_hz = 1000000000ULL;
  config.num_queues = 1;
  auto device = make_device(0);
  device.controller_queue_depth = 1;
  device.shared_iops = 1000000;
  device.read_latency = {2000, 100, 5000, 250000, 7};
  config.devices = {device};
  gids::ssd_array_model retried(config);
  gids::ssd_array_model reference(config);
  gids::ssd_request request;
  request.bytes = 512;
  const auto first = retried.schedule(request);
  reference.schedule(request);
  bool ok = check(first.accepted(), "finite-admission first request accepted");
  for (uint64_t i = 0; i < 128; ++i) {
    request.request_tag = i + 1;
    const auto denied = retried.schedule(request);
    ok &= check(denied.status ==
                    gids::ssd_schedule_status::controller_queue_full &&
                    retried.controller_inflight(0, 0) == 1 &&
                    retried.stats().accepted == 1,
                "full controller rejects without queue growth or acceptance");
  }
  ok &= check(!retried.can_accept(0, first.ready_cycle - 1) &&
                  retried.can_accept(0, first.ready_cycle),
              "finite admission becomes ready at exactly the completion cycle");
  request.dispatch_cycle = first.ready_cycle;
  request.request_tag = 1;
  request.prior_queue_delay_cycles = first.ready_cycle;
  const auto actual = retried.schedule(request);
  const auto expected = reference.schedule(request);
  ok &= check(actual.accepted() && actual.ready_cycle == expected.ready_cycle &&
                  actual.sampled_latency_cycles == expected.sampled_latency_cycles &&
                  actual.tail_sample == expected.tail_sample &&
                  actual.queue_delay_cycles == first.ready_cycle &&
                  retried.stats().rejected_controller_queue_full == 128 &&
                  retried.stats().inflight_max == 1,
              "retries consume no service slots or random samples; prior wait is counted");
  return check_clean_drain(retried) && check_clean_drain(reference) && ok;
}

bool test_controller_local_capacity_and_rate() {
  gids::ssd_array_config config;
  config.core_clock_hz = 1000000000ULL;
  config.num_queues = 4;
  auto device = make_device(7, 4);
  device.controller_queue_depth = 1;
  device.shared_iops = 4000000;
  config.devices = {device};
  gids::ssd_array_model model(config);
  bool ok = true;
  for (uint32_t q = 0; q < 4; ++q) {
    gids::ssd_request request;
    request.queue_id = q;
    request.bytes = 512;
    const auto result = model.schedule(request);
    ok &= check(result.accepted() && result.controller_id == q &&
                    result.service_start_cycle == 0 && result.ready_cycle == 1000,
                "four controllers own independent one-MIOPS shares and slots");
    ok &= check(!model.can_accept(q, 999),
                "each full controller remains blocked before its completion");
  }
  ok &= check(model.stats().inflight_max == 4,
              "device capacity is the sum of finite controller capacities");
  model.advance(999);
  ok &= check(model.stats().completed == 0, "no controller completes early");
  model.advance(1000);
  ok &= check(model.stats().completed == 4 && model.empty(),
              "all controllers complete in parallel at the exact cycle");
  return check_clean_drain(model) && ok;
}

bool test_multidevice_scaling_and_drain() {
  bool ok = true;
  constexpr uint64_t requests = 1280;
  for (uint32_t count : {1U, 2U, 4U, 8U, 10U}) {
    gids::ssd_array_config config;
    config.core_clock_hz = 1000000000ULL;
    config.num_queues = count;
    for (uint32_t id = 0; id < count; ++id) {
      auto device = make_device(id);
      device.shared_iops = 1000000;
      device.read_latency.base_cycles = 10000;
      config.devices.push_back(device);
    }
    gids::ssd_array_model model(config);
    uint64_t last_ready = 0;
    for (uint64_t i = 0; i < requests; ++i) {
      gids::ssd_request request;
      request.queue_id = i % count;
      request.bytes = 4096;
      request.request_tag = i;
      const auto result = model.schedule(request);
      ok &= check(result.accepted() && result.device_id == i % count &&
                      result.service_start_cycle == (i / count) * 1000,
                  "fixed per-device rates scale without a global service clock");
      last_ready = std::max(last_ready, result.ready_cycle);
    }
    ok &= check(last_ready == (requests / count - 1) * 1000 + 10000,
                "array makespan equals parallel device service plus latency");
    model.advance(last_ready - 1);
    ok &= check(model.stats().completed == requests - count,
                "one final request per SSD remains just before drain");
    model.advance(last_ready);
    ok &= check(model.stats().completed == requests && model.empty(),
                "exact final array cycle completes all requests");
    for (const auto &stats : model.stats().devices) {
      ok &= check(stats.completed == requests / count &&
                      stats.bytes_read == (requests / count) * 4096,
                  "scaling preserves exact per-device operation and byte counts");
    }
    ok &= check_clean_drain(model);
  }
  return ok;
}

bool test_sequential_tags_preserve_tail_entropy() {
  gids::ssd_array_config config;
  config.core_clock_hz = 1000000000ULL;
  config.num_queues = 1;
  auto device = make_device(0);
  device.read_latency = {100, 31, 1000, 250000, 0x12345678ULL};
  config.devices = {device};
  gids::ssd_array_model a(config), b(config);
  config.devices[0].read_latency.seed++;
  gids::ssd_array_model changed_seed(config);
  std::set<uint64_t> distinct_latencies;
  uint64_t tails = 0;
  uint64_t seed_differences = 0;
  bool ok = true;
  for (uint64_t i = 0; i < 4096; ++i) {
    gids::ssd_request request;
    request.bytes = 512;
    request.request_tag = i;  // Common caller pattern: tag == accepted sequence.
    const auto ar = a.schedule(request);
    const auto br = b.schedule(request);
    const auto cr = changed_seed.schedule(request);
    distinct_latencies.insert(ar.sampled_latency_cycles);
    tails += ar.tail_sample;
    seed_differences += ar.sampled_latency_cycles != cr.sampled_latency_cycles;
    const uint64_t body = ar.sampled_latency_cycles - (ar.tail_sample ? 1000 : 0);
    ok &= check(ar.accepted() && ar.sampled_latency_cycles == br.sampled_latency_cycles &&
                    ar.tail_sample == br.tail_sample && body >= 100 && body <= 131,
                "sequential tags remain reproducible and inside latency bounds");
  }
  ok &= check(distinct_latencies.size() > 32 && tails > 768 && tails < 1280 &&
                  seed_differences > 2048 && a.stats().devices[0].tail_samples == tails,
              "sequential identities do not cancel; seed changes the distribution");
  return check_clean_drain(a) && check_clean_drain(b) &&
         check_clean_drain(changed_seed) && ok;
}

bool test_tail_boundaries_and_out_of_order_retirement() {
  gids::ssd_array_config config;
  config.core_clock_hz = 1000000000ULL;
  config.num_queues = 1;
  auto device = make_device(0);
  device.read_latency = {100, 0, 1000, 0, 9};
  device.write_latency = {200, 0, 2000, 1000000, 9};
  config.devices = {device};
  gids::ssd_array_model model(config);
  gids::ssd_request write;
  write.operation = gids::ssd_operation::write;
  write.bytes = 4096;
  const auto w = model.schedule(write);
  gids::ssd_request read = write;
  read.operation = gids::ssd_operation::read;
  const auto r = model.schedule(read);
  bool ok = check(w.tail_sample && w.ready_cycle == 2200 && !r.tail_sample &&
                      r.ready_cycle == 100 && model.next_ready_cycle() == 100,
                  "tail probability endpoints and read/write latency are independent");
  model.advance(100);
  ok &= check(model.stats().completed == 1 && model.controller_inflight(0, 0) == 1 &&
                  model.next_ready_cycle_for_queue(0) == 2200,
              "later-issued read retires before earlier tail write without FIFO blocking");
  model.advance(2200);
  ok &= check(model.stats().completed == 2 && model.stats().devices[0].tail_samples == 1,
              "long-tail write retires once after the short read");
  return check_clean_drain(model) && ok;
}

bool test_device_interleaving_does_not_change_samples() {
  gids::ssd_array_config config;
  config.core_clock_hz = 1000000000ULL;
  config.num_queues = 2;
  for (uint32_t id = 0; id < 2; ++id) {
    auto device = make_device(id);
    device.read_latency = {100, 31, 1000, 500000, 7};
    config.devices.push_back(device);
  }
  gids::ssd_array_model interleaved(config), isolated(config);
  bool ok = true;
  for (uint64_t i = 0; i < 128; ++i) {
    gids::ssd_request request;
    request.request_tag = i;
    const auto a = interleaved.schedule(request);
    const auto b = isolated.schedule(request);
    ok &= check(a.sampled_latency_cycles == b.sampled_latency_cycles &&
                    a.tail_sample == b.tail_sample,
                "traffic to another device cannot consume this device's random stream");
    request.queue_id = 1;
    interleaved.schedule(request);
  }
  return check_clean_drain(interleaved) && check_clean_drain(isolated) && ok;
}

bool test_iops_and_byte_cap_orthogonality() {
  bool ok = true;
  for (uint64_t bytes : {512ULL, 4096ULL}) {
    gids::ssd_array_config config;
    config.core_clock_hz = 1000000000ULL;
    config.num_queues = 1;
    auto device = make_device(0);
    device.shared_iops = 1000000;
    device.shared_bandwidth_bytes_per_second = 1000000000;
    config.devices = {device};
    gids::ssd_array_model model(config);
    gids::ssd_request request;
    request.bytes = bytes;
    request.iops_units = 0;
    const auto first = model.schedule(request);
    request.iops_units = 2;
    const auto second = model.schedule(request);
    ok &= check(first.shared_iops_service_cycles == 1000 &&
                    second.shared_iops_service_cycles == 2000 &&
                    first.shared_bandwidth_service_cycles == bytes &&
                    second.shared_bandwidth_service_cycles == bytes &&
                    second.service_start_cycle == std::max<uint64_t>(1000, bytes),
                "IOPS units and bytes are independent; zero IOPS units normalize to one");
    const auto &stats = model.stats().devices[0];
    ok &= check((bytes == 512 && stats.iops_limited_requests == 2 &&
                 stats.bandwidth_limited_requests == 0) ||
                    (bytes == 4096 && stats.iops_limited_requests == 0 &&
                     stats.bandwidth_limited_requests == 2),
                "bottleneck counters identify the active independent byte or IOPS ceiling");
    ok &= check_clean_drain(model);
  }
  return ok;
}

bool test_aggregate_inheritance_and_disabled_devices() {
  gids::ssd_array_config config;
  config.core_clock_hz = 1000000000ULL;
  config.num_queues = 4;
  config.aggregate_target_miops = 3;
  config.aggregate_read_bandwidth_bytes_per_second = 3000000000;
  auto a = make_device(10), b = make_device(20), disabled = make_device(30);
  a.shared_iops = 1000000;
  a.read_bandwidth_bytes_per_second = 1000000000;
  disabled.enabled = false;
  disabled.shared_iops = 9000000;
  config.devices = {a, b, disabled};
  gids::ssd_array_model model(config);
  bool ok = check(model.device_config(20)->shared_iops == 2000000 &&
                      model.device_config(20)->read_bandwidth_bytes_per_second == 2000000000,
                  "only enabled inheriting devices share the unassigned aggregate budget");
  for (uint32_t q = 0; q < 4; ++q) {
    auto mapping = model.mapping_for_queue(q);
    ok &= check(mapping && mapping->device_id == (q % 2 ? 20U : 10U),
                "automatic striping skips disabled devices");
  }
  gids::ssd_request invalid;
  invalid.queue_id = 999;
  ok &= check(model.schedule(invalid).status == gids::ssd_schedule_status::invalid_queue &&
                  !model.can_accept(999, 0) && !model.next_ready_cycle_for_queue(999) &&
                  !model.device_config(999) && model.stats().accepted == 0 &&
                  model.stats().rejected_invalid_queue == 1,
              "unmapped queues reject without accepting work");
  return check_clean_drain(model) && ok;
}

bool test_observed_time_prevents_retroactive_admission() {
  bool ok = true;
  for (bool use_probe : {false, true}) {
    gids::ssd_array_config config;
    config.core_clock_hz = 1000000000ULL;
    config.num_queues = 1;
    auto device = make_device(0);
    device.controller_queue_depth = 1;
    config.devices = {device};
    gids::ssd_array_model model(config);
    gids::ssd_request request;
    model.schedule(request);
    if (use_probe) model.can_accept(0, 20);
    else model.advance(20);
    request.dispatch_cycle = 5;
    ok &= check(!model.can_accept(0, 5) &&
                    model.schedule(request).status ==
                        gids::ssd_schedule_status::nonmonotonic_dispatch &&
                    model.stats().accepted == 1 && model.stats().completed == 1,
                "observing a completion forbids admission back into the retired past");
    request.dispatch_cycle = 20;
    ok &= check(model.schedule(request).accepted(),
                "admission at the observed cycle remains legal");
    ok &= check_clean_drain(model);
  }
  return ok;
}

bool test_all_explicit_aggregate_validation() {
  const std::vector<double gids::ssd_device_config::*> device_members = {
      &gids::ssd_device_config::shared_iops,
      &gids::ssd_device_config::read_iops,
      &gids::ssd_device_config::write_iops,
      &gids::ssd_device_config::shared_bandwidth_bytes_per_second,
      &gids::ssd_device_config::read_bandwidth_bytes_per_second,
      &gids::ssd_device_config::write_bandwidth_bytes_per_second,
  };
  const std::vector<double gids::ssd_array_config::*> aggregate_members = {
      &gids::ssd_array_config::aggregate_target_miops,
      &gids::ssd_array_config::aggregate_read_iops,
      &gids::ssd_array_config::aggregate_write_iops,
      &gids::ssd_array_config::aggregate_shared_bandwidth_bytes_per_second,
      &gids::ssd_array_config::aggregate_read_bandwidth_bytes_per_second,
      &gids::ssd_array_config::aggregate_write_bandwidth_bytes_per_second,
  };
  bool ok = true;
  for (size_t member = 0; member < device_members.size(); ++member) {
    for (double fraction : {0.5, 1.0, 1.0 + 1e-13, 1.01}) {
      gids::ssd_array_config config;
      config.core_clock_hz = 1000000000ULL;
      config.num_queues = 2;
      config.*aggregate_members[member] = member == 0 ? 1 : 1000000;
      auto a = make_device(0), b = make_device(1), disabled = make_device(2);
      a.*device_members[member] = 500000 * fraction;
      b.*device_members[member] = 500000 * fraction;
      disabled.enabled = false;
      disabled.*device_members[member] = 9000000;
      config.devices = {a, b, disabled};
      bool threw = false;
      try {
        gids::ssd_array_model model(config);
        ok &= check(model.device_config(0)->*device_members[member] ==
                        a.*device_members[member],
                    "explicit limits remain unchanged after aggregate validation");
      } catch (const std::invalid_argument &) { threw = true; }
      ok &= check(threw == (fraction > 1.001),
                  "all-explicit aggregate permits lower/equal/roundoff, rejects excess");
    }
  }

  gids::ssd_array_config config;
  config.core_clock_hz = 1000000000ULL;
  config.num_queues = 2;
  auto a = make_device(0), b = make_device(1);
  // Relative tolerance must not erase a very small but nonzero constraint.
  config.aggregate_read_iops = 1e-200;
  a.read_iops = b.read_iops = 1e-200;
  config.devices = {a, b};
  bool threw = false;
  try { gids::ssd_array_model model(config); }
  catch (const std::invalid_argument &) { threw = true; }
  ok &= check(threw, "tiny aggregate caps still reject a doubled explicit sum");

  config.aggregate_read_iops = std::numeric_limits<double>::max();
  config.devices[0].read_iops = config.devices[1].read_iops =
      std::numeric_limits<double>::max();
  threw = false;
  try { gids::ssd_array_model model(config); }
  catch (const std::invalid_argument &) { threw = true; }
  ok &= check(threw, "overflowing explicit sum cannot bypass a finite aggregate");

  config.aggregate_read_iops = std::numeric_limits<double>::denorm_min();
  config.devices[0].read_iops = config.devices[1].read_iops = 0;
  threw = false;
  try { gids::ssd_array_model model(config); }
  catch (const std::invalid_argument &) { threw = true; }
  ok &= check(threw, "inherited budget underflow must not turn a finite cap unlimited");
  return ok;
}

bool test_named_profile_applicability_and_no_side_effects() {
  gids::ssd_array_config config;
  config.core_clock_hz = 1000000000ULL;
  config.num_queues = 1;
  auto device = make_device(0);
  device.controller_queue_depth = 2;
  device.shared_iops = 1000000;
  device.read_latency = {100, 31, 1000, 500000, 7};
  config.devices = {device};
  gids::ssd_array_model unguarded(config);
  device.profile_id = "test_named_read_512b";
  device.media_family = "nand_flash";
  device.latency_semantics = "effective_service_floor";
  device.profile_request_bytes = 512;
  device.profile_read_only = true;
  config.devices = {device};
  gids::ssd_array_model guarded(config);
  gids::ssd_request valid;
  valid.bytes = 512;
  const auto expected_first = unguarded.schedule(valid);
  const auto actual_first = guarded.schedule(valid);
  bool ok = check(actual_first.ready_cycle == expected_first.ready_cycle &&
                      actual_first.sampled_latency_cycles == expected_first.sampled_latency_cycles,
                  "named profile metadata does not change valid command timing");

  gids::ssd_request invalid = valid;
  invalid.dispatch_cycle = 1000000;
  invalid.operation = gids::ssd_operation::write;
  auto rejected_write = guarded.schedule(invalid);
  invalid.operation = gids::ssd_operation::read;
  invalid.bytes = 4096;
  auto rejected_size = guarded.schedule(invalid);
  invalid.bytes = 0;
  auto rejected_zero = guarded.schedule(invalid);
  ok &= check(rejected_write.status == gids::ssd_schedule_status::unsupported_profile_operation &&
                  rejected_size.status == gids::ssd_schedule_status::unsupported_profile_request_size &&
                  rejected_zero.status == gids::ssd_schedule_status::unsupported_profile_request_size,
              "read-only profile rejects writes and any non-exact request size");
  ok &= check(guarded.stats().accepted == 1 && guarded.stats().completed == 0 &&
                  guarded.stats().inflight_current == 1 &&
                  guarded.controller_inflight(0, 0) == 1 &&
                  guarded.stats().rejected_profile_operation == 1 &&
                  guarded.stats().rejected_profile_request_size == 2,
              "profile rejection does not retire prior requests or mutate admission state");

  // An invalid future command must not advance observed time, reserve a rate
  // slot, consume a latency sample, or prevent a valid same-cycle command.
  valid.request_tag = 1;
  const auto expected_second = unguarded.schedule(valid);
  const auto actual_second = guarded.schedule(valid);
  ok &= check(actual_second.accepted() &&
                  actual_second.service_start_cycle == expected_second.service_start_cycle &&
                  actual_second.ready_cycle == expected_second.ready_cycle &&
                  actual_second.sampled_latency_cycles == expected_second.sampled_latency_cycles &&
                  actual_second.tail_sample == expected_second.tail_sample,
              "rejected commands cannot alter later valid rate/sequence/latency timing");
  return check_clean_drain(guarded) && check_clean_drain(unguarded) && ok;
}

bool test_named_profile_config_validation() {
  gids::ssd_array_config valid;
  valid.core_clock_hz = 1000000000ULL;
  valid.num_queues = 1;
  auto device = make_device(0);
  device.profile_id = "test-profile_4kb.v1";
  device.media_family = "optane_3d_xpoint_nvme";
  device.latency_semantics = "effective_service_floor";
  device.profile_request_bytes = 4096;
  device.profile_read_only = true;
  valid.devices = {device};
  const std::vector<std::function<void(gids::ssd_device_config &)>> invalid = {
      [](auto &d) { d.profile_id.clear(); },
      [](auto &d) { d.profile_id = "unsafe\nprofile"; },
      [](auto &d) { d.profile_id = "-bad-prefix"; },
      [](auto &d) { d.profile_id = std::string(129, 'x'); },
      [](auto &d) { d.media_family.clear(); },
      [](auto &d) { d.media_family = "media with spaces"; },
      [](auto &d) { d.latency_semantics.clear(); },
      [](auto &d) { d.latency_semantics = "unsafe=assignment"; },
      [](auto &d) { d.profile_request_bytes = 0; },
      [](auto &d) { d.profile_read_only = false; },
  };
  bool ok = true;
  for (const auto &mutate : invalid) {
    auto config = valid;
    mutate(config.devices[0]);
    bool threw = false;
    try { gids::ssd_array_model model(config); }
    catch (const std::invalid_argument &) { threw = true; }
    ok &= check(threw, "malformed or incomplete named profiles fail configuration");
  }
  gids::ssd_array_model model(valid);
  gids::ssd_request request;
  request.bytes = 4096;
  ok &= check(model.schedule(request).accepted(), "well-formed exact-size profile accepts reads");
  return check_clean_drain(model) && ok;
}

bool test_invalid_configuration_is_rejected() {
  gids::ssd_array_config valid;
  valid.core_clock_hz = 1000000000ULL;
  valid.num_queues = 1;
  valid.devices = {make_device(0)};
  const std::vector<std::pair<std::string, std::function<void(gids::ssd_array_config &)>>> cases = {
      {"zero clock", [](auto &c) { c.core_clock_hz = 0; }},
      {"no devices", [](auto &c) { c.devices.clear(); }},
      {"no enabled devices", [](auto &c) { c.devices[0].enabled = false; }},
      {"zero controllers", [](auto &c) { c.devices[0].controller_count = 0; }},
      {"duplicate device", [](auto &c) { c.devices.push_back(c.devices[0]); }},
      {"no queues", [](auto &c) { c.num_queues = 0; }},
      {"duplicate queue", [](auto &c) { c.queue_mapping = {{0, 0, 0}, {0, 0, 0}}; }},
      {"unknown device", [](auto &c) { c.queue_mapping = {{0, 9, 0}}; }},
      {"unknown controller", [](auto &c) { c.queue_mapping = {{0, 0, 9}}; }},
      {"negative IOPS", [](auto &c) { c.devices[0].shared_iops = -1; }},
      {"NaN bandwidth", [](auto &c) { c.devices[0].read_bandwidth_bytes_per_second = std::numeric_limits<double>::quiet_NaN(); }},
      {"infinite aggregate", [](auto &c) { c.aggregate_target_miops = std::numeric_limits<double>::infinity(); }},
      {"overflowing MIOPS conversion", [](auto &c) { c.aggregate_target_miops = std::numeric_limits<double>::max(); }},
      {"invalid tail probability", [](auto &c) { c.devices[0].read_latency.tail_probability_ppm = 1000001; }},
      {"overassigned aggregate", [](auto &c) { c.aggregate_target_miops = 1; c.devices[0].shared_iops = 1000000; c.devices.push_back(make_device(1)); }},
  };
  bool ok = true;
  for (const auto &entry : cases) {
    auto config = valid;
    entry.second(config);
    bool threw = false;
    try { gids::ssd_array_model model(config); }
    catch (const std::invalid_argument &) { threw = true; }
    ok &= check(threw, "invalid config rejected: " + entry.first);
  }
  return ok;
}

bool test_cycle_saturation_and_fractional_rate() {
  gids::ssd_array_config config;
  config.core_clock_hz = 1000000000ULL;
  config.num_queues = 1;
  auto device = make_device(0);
  device.shared_iops = 3000000;
  config.devices = {device};
  gids::ssd_array_model fractional(config);
  gids::ssd_request request;
  request.bytes = 512;
  const auto regular = fractional.schedule(request);
  bool ok = check(regular.shared_iops_service_cycles == 334,
                  "fractional rate rounds upward without exceeding the cap");
  request.dispatch_cycle = std::numeric_limits<uint64_t>::max() - 5;
  const auto saturated = fractional.schedule(request);
  ok &= check(saturated.accepted() &&
                  saturated.ready_cycle == std::numeric_limits<uint64_t>::max(),
              "cycle addition saturates rather than wrapping into the past");
  return check_clean_drain(fractional) && ok;
}

}  // namespace

int main() {
  bool ok = true;
  const std::vector<std::pair<std::string, std::function<bool()>>> tests = {
      {"device_parallelism_and_aggregate_fallback", test_device_parallelism_and_aggregate_fallback},
      {"mixed_read_write_shared_iops_and_asymmetry", test_mixed_read_write_shared_iops_and_asymmetry},
      {"mixed_read_write_shared_bandwidth_and_asymmetry", test_mixed_read_write_shared_bandwidth_and_asymmetry},
      {"explicit_mapping_and_independent_limits", test_explicit_mapping_and_independent_limits},
      {"controller_queue_depth", test_controller_queue_depth},
      {"deterministic_tail_latency", test_deterministic_tail_latency},
      {"nonmonotonic_dispatch_guard", test_nonmonotonic_dispatch_guard},
      {"latency_iops_independence", test_latency_iops_independence},
      {"finite_admission_has_no_rejection_side_effects", test_finite_admission_has_no_rejection_side_effects},
      {"controller_local_capacity_and_rate", test_controller_local_capacity_and_rate},
      {"multidevice_scaling_and_drain", test_multidevice_scaling_and_drain},
      {"sequential_tags_preserve_tail_entropy", test_sequential_tags_preserve_tail_entropy},
      {"tail_boundaries_and_out_of_order_retirement", test_tail_boundaries_and_out_of_order_retirement},
      {"device_interleaving_does_not_change_samples", test_device_interleaving_does_not_change_samples},
      {"iops_and_byte_cap_orthogonality", test_iops_and_byte_cap_orthogonality},
      {"aggregate_inheritance_and_disabled_devices", test_aggregate_inheritance_and_disabled_devices},
      {"observed_time_prevents_retroactive_admission", test_observed_time_prevents_retroactive_admission},
      {"all_explicit_aggregate_validation", test_all_explicit_aggregate_validation},
      {"named_profile_applicability_and_no_side_effects", test_named_profile_applicability_and_no_side_effects},
      {"named_profile_config_validation", test_named_profile_config_validation},
      {"invalid_configuration_is_rejected", test_invalid_configuration_is_rejected},
      {"cycle_saturation_and_fractional_rate", test_cycle_saturation_and_fractional_rate},
  };
  for (const auto &test : tests) {
    bool passed = false;
    try { passed = test.second(); }
    catch (const std::exception &error) {
      std::cerr << "FAIL: " << test.first << " exception: " << error.what() << '\n';
    }
    std::cout << (passed ? "PASS: " : "FAIL: ") << test.first << '\n';
    ok &= passed;
  }
  if (!ok) return 1;
  std::cout << "gids_ssd_model_smoke: PASS\n";
  return 0;
}
