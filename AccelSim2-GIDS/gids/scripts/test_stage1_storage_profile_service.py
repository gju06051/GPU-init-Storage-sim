#!/usr/bin/env python3
"""Production C++ service checks for configured envelopes, not hardware accuracy.

These source-backed profile runs contain no GPU, PCIe, cache API, FTL, measured
CDF, or integrated BaM timing. They test finite controller admission and the
configured per-device service rules in the actual production SSD array model.
"""

from __future__ import annotations

import json
import shutil
import subprocess
import tempfile
import unittest
from decimal import Decimal, ROUND_CEILING
from pathlib import Path

import storage_device_profiles as profiles


DRIVER = r'''
#include "gids_ssd_model.h"
#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <string>
#include <vector>

static void require(bool condition, const char *message) {
  if (!condition) { std::cerr << message << "\n"; std::exit(3); }
}

int main(int argc, char **argv) {
  require(argc == 12, "driver requires resolved profile parameters");
  const uint64_t hz = std::stoull(argv[4]);
  const uint32_t count = static_cast<uint32_t>(std::stoul(argv[5]));
  const uint32_t depth = static_cast<uint32_t>(std::stoul(argv[6]));
  const uint64_t bytes = std::stoull(argv[7]);
  const double rate = std::stod(argv[8]);
  const uint64_t latency = std::stoull(argv[9]);
  const uint64_t requests_per_device = std::stoull(argv[10]);
  const uint64_t expected_interval = std::stoull(argv[11]);
  require(count > 0 && count <= 4 && depth > 0 && requests_per_device > depth,
          "bounded finite-admission test parameters required");

  gids::ssd_array_config config;
  config.core_clock_hz = hz;
  config.num_queues = 128;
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
            "invalid fair striped mapping");
    queues[route->device_id].push_back(queue);
  }
  for (const auto &list : queues) require(!list.empty(), "unmapped device");

  // Unsupported profile commands must not advance time or service state.
  gids::ssd_request invalid;
  invalid.queue_id = queues[0][0];
  invalid.dispatch_cycle = 999999999;
  invalid.bytes = bytes;
  invalid.operation = gids::ssd_operation::write;
  require(model.schedule(invalid).status ==
              gids::ssd_schedule_status::unsupported_profile_operation,
          "named read-only profile admitted a write");
  invalid.operation = gids::ssd_operation::read;
  invalid.bytes = bytes + 1;
  require(model.schedule(invalid).status ==
              gids::ssd_schedule_status::unsupported_profile_request_size,
          "named profile admitted an unsupported request size");
  require(model.empty() && !model.next_ready_cycle(),
          "unsupported commands changed service state");

  std::vector<uint64_t> submitted(count, 0), previous_ready(count, 0), first_ready(count, 0);
  std::vector<uint64_t> minimum_delta(count, std::numeric_limits<uint64_t>::max());
  std::vector<uint64_t> maximum_delta(count, 0);
  uint64_t cycle = 0, accepted = 0, scheduling_rounds = 0;
  const uint64_t target = requests_per_device * count;
  while (model.stats().completed != target) {
    // At a given cycle, interleave one request per device and rotate through
    // that device's mapped QPs. Refill only slots actually retired by the model.
    bool made_progress;
    do {
      made_progress = false;
      for (uint32_t device = 0; device < count; ++device) {
        if (submitted[device] == requests_per_device) continue;
        gids::ssd_request request;
        request.dispatch_cycle = cycle;
        request.queue_id = queues[device][submitted[device] % queues[device].size()];
        request.bytes = bytes;
        request.iops_units = 1;
        request.request_tag = submitted[device] * count + device;
        const auto result = model.schedule(request);
        if (!result.accepted()) {
          require(result.status == gids::ssd_schedule_status::controller_queue_full,
                  "unexpected rejection in valid closed-loop stream");
          require(model.controller_inflight(device, 0) == depth,
                  "admission rejected a nonfull controller");
          require(!model.can_accept(request.queue_id, cycle),
                  "full admission check disagrees with schedule");
          continue;
        }
        require(result.device_id == device && result.controller_id == 0,
                "device routing changed");
        require(result.direction_iops_service_cycles == expected_interval &&
                    result.iops_service_cycles == expected_interval &&
                    result.shared_iops_service_cycles == 0,
                "per-device interval is not ceil(clock Hz / resolved read IOPS)");
        require(result.bandwidth_service_cycles == 0 &&
                    result.shared_bandwidth_service_cycles == 0 &&
                    result.direction_bandwidth_service_cycles == 0,
                "an independent byte cap was invented");
        require(result.sampled_latency_cycles == latency && !result.tail_sample,
                "resolved effective latency was changed or a tail was invented");
        require(result.ready_cycle >= result.service_start_cycle + latency,
                "request completed before its configured effective latency");
        if (submitted[device] == 0) {
          first_ready[device] = result.ready_cycle;
        } else {
          require(result.ready_cycle > previous_ready[device],
                  "per-device read completions are not strictly ordered");
          const uint64_t delta = result.ready_cycle - previous_ready[device];
          minimum_delta[device] = std::min(minimum_delta[device], delta);
          maximum_delta[device] = std::max(maximum_delta[device], delta);
        }
        previous_ready[device] = result.ready_cycle;
        ++submitted[device];
        ++accepted;
        made_progress = true;
        require(model.controller_inflight(device, 0) <= depth,
                "finite controller admission was exceeded");
      }
      require(++scheduling_rounds <= target * 3 + depth + 1,
              "closed-loop driver stopped making bounded progress");
    } while (made_progress);

    require(model.stats().accepted == accepted, "accepted counter mismatch");
    if (model.empty()) break;
    const auto next = model.next_ready_cycle();
    require(next && *next > cycle, "missing or nonforward completion event");
    uint64_t minimum_queue_ready = std::numeric_limits<uint64_t>::max();
    for (uint32_t device = 0; device < count; ++device) {
      const auto queued = model.next_ready_cycle_for_queue(queues[device][0]);
      if (queued) minimum_queue_ready = std::min(minimum_queue_ready, *queued);
    }
    require(*next == minimum_queue_ready, "array next event disagrees with controllers");
    cycle = *next;
    model.advance(cycle);
  }
  const auto &stats = model.stats();
  require(accepted == target && stats.completed == target &&
              stats.inflight_current == 0 && model.empty() && !model.next_ready_cycle(),
          "closed-loop test did not cleanly retire all admitted requests");
  require(stats.rejected_controller_queue_full > 0, "finite admission was not exercised");
  require(stats.rejected_invalid_queue == 0 && stats.rejected_nonmonotonic_dispatch == 0 &&
              stats.rejected_profile_operation == 1 && stats.rejected_profile_request_size == 1,
          "unexpected rejection accounting");
  require(stats.submit_attempts == stats.accepted + stats.rejected_controller_queue_full + 2,
          "submit attempt accounting mismatch");

  std::cout << "{\"evidence_class\":\"configured_service_envelope_only\","
            << "\"cycle\":" << cycle << ",\"accepted\":" << stats.accepted
            << ",\"completed\":" << stats.completed << ",\"inflight\":" << stats.inflight_current
            << ",\"inflight_max\":" << stats.inflight_max
            << ",\"controller_full_rejections\":" << stats.rejected_controller_queue_full
            << ",\"interval_cycles\":" << expected_interval << ",\"devices\":[";
  for (uint32_t device = 0; device < count; ++device) {
    const auto &entry = stats.devices[device];
    require(entry.device_id == device && entry.accepted == requests_per_device &&
                entry.completed == requests_per_device && entry.reads == requests_per_device &&
                entry.bytes_read == requests_per_device * bytes && entry.writes == 0 &&
                entry.bytes_written == 0 && entry.inflight_current == 0 &&
                entry.inflight_max == depth && model.controller_inflight(device, 0) == 0,
            "per-device request/byte/admission conservation failed");
    require(entry.tail_samples == 0 && entry.sampled_latency_cycles == requests_per_device * latency &&
                entry.sampled_latency_max == latency && entry.bandwidth_limited_requests == 0 &&
                entry.direction_iops_limited_requests == requests_per_device,
            "per-device latency or rate statistics mismatch");
    if (device) std::cout << ",";
    std::cout << "{\"id\":" << device << ",\"accepted\":" << entry.accepted
              << ",\"completed\":" << entry.completed << ",\"reads\":" << entry.reads
              << ",\"bytes_read\":" << entry.bytes_read << ",\"inflight_max\":" << entry.inflight_max
              << ",\"first_ready\":" << first_ready[device] << ",\"last_ready\":" << previous_ready[device]
              << ",\"min_completion_delta\":" << minimum_delta[device]
              << ",\"max_completion_delta\":" << maximum_delta[device]
              << ",\"queue_delay_cycles\":" << entry.queue_delay_cycles
              << ",\"sampled_latency_cycles\":" << entry.sampled_latency_cycles << "}";
  }
  std::cout << "]}\n";
  model.advance(cycle + 1);
  require(model.stats().completed == target && model.empty(), "post-drain retirement was not idempotent");
  return 0;
}
'''


class ConfiguredStorageServiceTests(unittest.TestCase):
    REQUESTS_PER_DEVICE = 4096

    @classmethod
    def setUpClass(cls):
        compiler = shutil.which("g++")
        if compiler is None:
            raise RuntimeError("g++ is required to test the production SSD model")
        cls.temporary = tempfile.TemporaryDirectory(prefix="gids-profile-service-test-")
        cls.addClassCleanup(cls.temporary.cleanup)
        directory = Path(cls.temporary.name)
        source = directory / "profile_service.cc"
        source.write_text(DRIVER, encoding="utf-8")
        cls.binary = directory / "profile_service"
        core = profiles.REPO_ROOT / "AccelSim2-GIDS/gpu-simulator/gpgpu-sim/src/gpgpu-sim"
        result = subprocess.run([compiler, "-std=c++17", "-O2", "-Wall", "-Wextra", "-Werror",
                                 "-I", str(core), str(source), str(core / "gids_ssd_model.cc"),
                                 "-o", str(cls.binary)], capture_output=True, text=True, timeout=20)
        if result.returncode:
            raise AssertionError("production SSD service helper compilation failed:\n" + result.stderr)
        cls.loaded = {identity: profiles.load_profile(path) for identity, path in profiles.PROFILE_PATHS.items()}
        cls.results = {}

    def run_service(self, identity, size, clock, count, depth):
        key = identity, size, clock, count, depth
        if key in self.results:
            return self.results[key]
        resolved = profiles.resolve_profile(self.loaded[identity], request_bytes=size,
                    core_clock_mhz=clock, ssd_count=count, controller_queue_depth=depth)
        env = resolved["environment"]
        hz = int(Decimal(resolved["core_clock_mhz"]) * 1000000)
        rate = Decimal(env["GIDS_STORAGE_READ_MIOPS_PER_SSD"]) * 1000000
        interval = int((Decimal(hz) / rate).to_integral_value(rounding=ROUND_CEILING))
        command = [str(self.binary), env["GIDS_STORAGE_PROFILE_ID"], env["GIDS_STORAGE_PROFILE_MEDIA"],
                   env["GIDS_STORAGE_PROFILE_LATENCY_SEMANTICS"], str(hz), env["GIDS_ACTIVE_SSDS"],
                   env["GIDS_STORAGE_CONTROLLER_QUEUE_DEPTH"], env["GIDS_STORAGE_PROFILE_REQUEST_BYTES"],
                   str(rate), env["GIDS_STORAGE_READ_LATENCY"], str(self.REQUESTS_PER_DEVICE), str(interval)]
        process = subprocess.run(command, capture_output=True, text=True, timeout=5)
        self.assertEqual(process.returncode, 0, " ".join(command) + "\n" + process.stderr)
        output = json.loads(process.stdout)
        self.assertEqual(output["evidence_class"], "configured_service_envelope_only")
        self.assertEqual(output["interval_cycles"], interval)
        self.assertEqual(output["accepted"], self.REQUESTS_PER_DEVICE * count)
        self.assertEqual(output["completed"], output["accepted"])
        self.assertEqual(output["inflight"], 0)
        self.assertGreater(output["controller_full_rejections"], 0)
        self.assertEqual(len(output["devices"]), count)
        self.assertEqual(output["inflight_max"], count * depth)
        self.results[key] = output, resolved, hz, interval
        return self.results[key]

    def test_qd1024_exact_per_device_completion_intervals_and_clean_retirement(self):
        for identity in self.loaded:
            for size in (512, 4096):
                for clock in (1410, 1980):
                    for count in (1, 2, 4):
                        with self.subTest(identity=identity, size=size, clock=clock, count=count):
                            output, resolved, _, interval = self.run_service(identity, size, clock, count, 1024)
                            latency = resolved["latency_cycles"]
                            initial = max(latency, interval)
                            self.assertGreaterEqual(1024 * interval, initial)
                            expected_end = initial + (self.REQUESTS_PER_DEVICE - 1) * interval
                            self.assertEqual(output["cycle"], expected_end)
                            for device in output["devices"]:
                                self.assertEqual(device["first_ready"], initial)
                                self.assertEqual(device["last_ready"], expected_end)
                                self.assertEqual(device["min_completion_delta"], interval)
                                self.assertEqual(device["max_completion_delta"], interval)
                                self.assertGreater(device["queue_delay_cycles"], 0)
                                self.assertEqual(device["sampled_latency_cycles"],
                                                 self.REQUESTS_PER_DEVICE * latency)

    def test_qd1_latency_limited_stream_has_no_hidden_unbounded_admission(self):
        for identity in self.loaded:
            for size in (512, 4096):
                for clock in (1410, 1980):
                    for count in (1, 2, 4):
                        with self.subTest(identity=identity, size=size, clock=clock, count=count):
                            output, resolved, _, interval = self.run_service(identity, size, clock, count, 1)
                            spacing = max(resolved["latency_cycles"], interval)
                            self.assertEqual(output["cycle"], self.REQUESTS_PER_DEVICE * spacing)
                            for device in output["devices"]:
                                self.assertEqual(device["inflight_max"], 1)
                                self.assertEqual(device["min_completion_delta"], spacing)
                                self.assertEqual(device["max_completion_delta"], spacing)
                                self.assertEqual(device["queue_delay_cycles"], 0)

    def test_aggregate_scales_by_device_count_without_array_global_service_clock(self):
        for identity in self.loaded:
            for size in (512, 4096):
                for clock in (1410, 1980):
                    for depth in (1, 1024):
                        one, _, hz, _ = self.run_service(identity, size, clock, 1, depth)
                        baseline = one["completed"] * hz / one["cycle"]
                        for count in (2, 4):
                            with self.subTest(identity=identity, size=size, clock=clock,
                                              depth=depth, count=count):
                                many, _, _, _ = self.run_service(identity, size, clock, count, depth)
                                self.assertEqual(many["cycle"], one["cycle"])
                                self.assertEqual(many["completed"], count * one["completed"])
                                self.assertAlmostEqual(many["completed"] * hz / many["cycle"],
                                                       baseline * count, places=7)

    def test_low_queue_depth_suppresses_throughput_especially_loaded_nand_anchor(self):
        ratios = {}
        for identity in self.loaded:
            for size in (512, 4096):
                for clock in (1410, 1980):
                    slow, _, _, _ = self.run_service(identity, size, clock, 1, 1)
                    fast, _, _, _ = self.run_service(identity, size, clock, 1, 1024)
                    ratio = slow["cycle"] / fast["cycle"]
                    self.assertGreater(ratio, 10)
                    ratios[identity, size, clock] = ratio
        for size in (512, 4096):
            for clock in (1410, 1980):
                self.assertGreater(ratios["samsung_980pro", size, clock], 100)
                self.assertGreater(ratios["samsung_980pro", size, clock],
                                   ratios["intel_optane_p5800x", size, clock])

    def test_sustained_intervals_match_rate_ceil_and_not_raw_array_observations(self):
        for identity in self.loaded:
            for size in (512, 4096):
                for clock in (1410, 1980):
                    _, resolved, hz, interval = self.run_service(identity, size, clock, 1, 1024)
                    rate = Decimal(str(resolved["read_miops_per_ssd"])) * 1000000
                    self.assertLessEqual(Decimal(hz) / interval, rate)
                    self.assertGreater(Decimal(hz) / (interval - 1), rate)
                    self.assertLess((rate - Decimal(hz) / interval) / rate, Decimal("0.004"))
                    self.assertEqual(resolved["environment"]["GIDS_STORAGE_TARGET_MIOPS"], "0")
                    self.assertEqual(resolved["latency_semantics"], "loaded_mean_effective_anchor")

    def test_per_device_requests_and_bytes_conserve_for_both_profile_sizes(self):
        for identity in self.loaded:
            for size in (512, 4096):
                for clock in (1410, 1980):
                    for count in (1, 2, 4):
                        for depth in (1, 1024):
                            output, resolved, _, _ = self.run_service(identity, size, clock, count, depth)
                            with self.subTest(identity=identity, size=size, clock=clock,
                                              count=count, depth=depth):
                                self.assertEqual(resolved["request_bytes"], size)
                                for device in output["devices"]:
                                    self.assertEqual(device["reads"], self.REQUESTS_PER_DEVICE)
                                    self.assertEqual(device["accepted"], device["completed"])
                                    self.assertEqual(device["bytes_read"], self.REQUESTS_PER_DEVICE * size)
                                self.assertEqual(sum(row["bytes_read"] for row in output["devices"]),
                                                 output["completed"] * size)


if __name__ == "__main__":
    unittest.main()
