#include "gids_storage_backend.h"

#include <cmath>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <optional>
#include <string>
#include <vector>

namespace {

struct artifact_scenario {
  std::string name;
  std::string kind;
  std::string source;
  uint64_t storage_requests = 0;
  uint64_t logical_ops = 0;
  uint64_t data_bytes = 0;
  uint64_t request_bytes = 0;
  uint32_t controllers = 1;
  uint32_t queues_per_controller = 128;
  uint32_t queue_depth = 1024;
  double target_miops = 0.0;
  uint64_t latency_ns = 0;
  double reference_elapsed_us = 0.0;
  double pass_error_pct = 10.0;
  bool enforce_pass = true;
  uint64_t page_cache_accesses = 0;
  uint64_t page_cache_misses = 0;
  uint64_t page_cache_hits = 0;
  // Kept in the output schema to expose historical residuals. Stage 1 does
  // not permit a workload-specific elapsed-time correction, so checked-in
  // scenarios must leave this at zero.
  double stack_overhead_ns_per_cache_access = 0.0;
  uint32_t swarmio_service_units = 16;
  uint32_t swarmio_workers_per_service_unit = 1;
  uint32_t swarmio_sched_instances = 8;
  bool swarmio_aggregated_timing = true;
  double swarmio_dsa_peak_miops = 10.0;
  uint32_t swarmio_service_units_per_dsa = 4;
  double swarmio_sustained_efficiency = 0.966;
  double swarmio_nonaggregated_timing_cap_miops = 11.1;
  gids::storage_op op = gids::storage_op::read;
};

struct run_result {
  uint64_t final_cycle = 0;
  gids::storage_backend_stats stats;
};

const char *op_name(gids::storage_op op) {
  switch (op) {
    case gids::storage_op::read:
      return "read";
    case gids::storage_op::write:
      return "write";
  }
  return "unknown";
}

gids::storage_request make_request(uint64_t index, uint32_t queue_id,
                                   uint64_t request_bytes,
                                   gids::storage_op op) {
  gids::storage_request request;
  request.queue_id = queue_id;
  request.cid = static_cast<uint16_t>(index & 0xffff);
  request.op = op;
  request.storage_lba = index * (request_bytes / 512);
  request.n_blocks = static_cast<uint32_t>(request_bytes / 512);
  request.bytes = request_bytes;
  request.target_cache_slot = index;
  return request;
}

run_result run_storage_model(const artifact_scenario &scenario) {
  gids::storage_backend_config config;
  config.latency_cycles = scenario.latency_ns;
  config.queue_depth = scenario.queue_depth;
  config.page_size = scenario.request_bytes;
  config.num_queues = scenario.controllers * scenario.queues_per_controller;
  config.target_miops = scenario.target_miops;
  config.target_miops_unit_bytes = scenario.request_bytes;
  config.num_sched_instances = scenario.swarmio_sched_instances;
  config.swarmio_num_service_units = scenario.swarmio_service_units;
  config.swarmio_workers_per_service_unit =
      scenario.swarmio_workers_per_service_unit;
  config.swarmio_aggregated_timing = scenario.swarmio_aggregated_timing;
  config.swarmio_dsa_peak_miops = scenario.swarmio_dsa_peak_miops;
  config.swarmio_service_units_per_dsa =
      scenario.swarmio_service_units_per_dsa;
  config.swarmio_sustained_efficiency =
      scenario.swarmio_sustained_efficiency;
  config.swarmio_nonaggregated_timing_cap_miops =
      scenario.swarmio_nonaggregated_timing_cap_miops;
  gids::fixed_latency_storage_backend backend(config);

  uint64_t cycle = 0;
  uint64_t submitted = 0;
  uint64_t completed = 0;
  uint32_t next_queue = 0;

  while (completed < scenario.storage_requests) {
    bool accepted_any = false;
    uint32_t probes_without_accept = 0;
    while (submitted < scenario.storage_requests &&
           probes_without_accept < config.num_queues) {
      uint32_t queue_id = next_queue++ % config.num_queues;
      if (!backend.can_accept(queue_id)) {
        probes_without_accept++;
        continue;
      }
      std::optional<uint64_t> id =
          backend.submit(make_request(submitted, queue_id,
                                      scenario.request_bytes, scenario.op),
                         cycle);
      if (id) {
        submitted++;
        accepted_any = true;
        probes_without_accept = 0;
      } else {
        probes_without_accept++;
      }
    }

    std::optional<uint64_t> next_completion = backend.next_completion_cycle();
    if (next_completion) {
      if (!accepted_any || submitted == scenario.storage_requests) {
        cycle = std::max(cycle, *next_completion);
      }
      backend.cycle(cycle);
      while (backend.has_completion()) {
        backend.pop_completion();
        completed++;
      }
    } else if (submitted < scenario.storage_requests) {
      cycle++;
    }
  }

  run_result result;
  result.final_cycle = cycle;
  result.stats = backend.stats();
  return result;
}

run_result run_storage_envelope_model(const artifact_scenario &scenario) {
  run_result result;
  if (scenario.storage_requests == 0) return result;

  double service_ns = 0.0;
  if (scenario.target_miops > 0.0) {
    service_ns =
        (static_cast<double>(scenario.storage_requests) * 1000.0) /
        scenario.target_miops;
  } else {
    service_ns = static_cast<double>(scenario.latency_ns);
  }
  double total_ns = static_cast<double>(scenario.latency_ns) + service_ns;
  result.final_cycle = static_cast<uint64_t>(std::ceil(total_ns));
  result.stats.submit_attempts = scenario.storage_requests;
  result.stats.accepted = scenario.storage_requests;
  result.stats.completed = scenario.storage_requests;
  if (scenario.op == gids::storage_op::write) {
    result.stats.write_requests = scenario.storage_requests;
    result.stats.bytes_written =
        scenario.storage_requests * scenario.request_bytes;
  } else {
    result.stats.read_requests = scenario.storage_requests;
    result.stats.bytes_read = scenario.storage_requests * scenario.request_bytes;
  }
  result.stats.latency_samples = scenario.storage_requests;
  result.stats.latency_sum = result.final_cycle * scenario.storage_requests;
  result.stats.latency_max = result.final_cycle;
  result.stats.rate_limited_requests = scenario.storage_requests;
  return result;
}

double elapsed_us(const run_result &result) {
  return static_cast<double>(result.final_cycle) / 1000.0;
}

double ops_per_sec(uint64_t ops, double elapsed_us) {
  if (elapsed_us == 0.0) return 0.0;
  return static_cast<double>(ops) / (elapsed_us / 1000000.0);
}

double gib_per_sec(uint64_t bytes, double elapsed_us) {
  if (elapsed_us == 0.0) return 0.0;
  constexpr double gib = 1024.0 * 1024.0 * 1024.0;
  return (static_cast<double>(bytes) / gib) / (elapsed_us / 1000000.0);
}

double relative_error_pct(double simulated, double reference) {
  if (reference == 0.0) return 0.0;
  return ((simulated - reference) / reference) * 100.0;
}

double positive_gap_us(double simulated, double reference) {
  return simulated < reference ? reference - simulated : 0.0;
}

double stack_overhead_us(const artifact_scenario &scenario) {
  return (static_cast<double>(scenario.page_cache_accesses) *
          scenario.stack_overhead_ns_per_cache_access) /
         1000.0;
}

double ns_per_event(double gap_us, uint64_t events) {
  if (events == 0) return 0.0;
  return (gap_us * 1000.0) / static_cast<double>(events);
}

double elapsed_us_at_miops(uint64_t storage_requests, double miops,
                           uint64_t latency_ns) {
  if (miops <= 0.0) return static_cast<double>(latency_ns) / 1000.0;
  return (static_cast<double>(storage_requests) / miops) +
         (static_cast<double>(latency_ns) / 1000.0);
}

std::string status_for(const artifact_scenario &scenario, double error_pct) {
  if (!scenario.enforce_pass) return "DIAG";
  return std::abs(error_pct) <= scenario.pass_error_pct ? "PASS" : "CHECK";
}

std::vector<artifact_scenario> research_addendum_scenarios() {
  constexpr uint64_t kRequestsPerDevice = 262144;
  constexpr uint64_t kPageBytes = 4096;
  const auto elapsed = [](uint64_t requests, double miops,
                          uint64_t latency_ns) {
    return elapsed_us_at_miops(requests, miops, latency_ns);
  };

  // These are additive device-envelope anchors. They intentionally do not
  // replace the original BaM/SwarmIO Stage 1 calibration: the GIDS and AGILE
  // papers use different devices and software stacks. AGILE reports saturated
  // bandwidth but not media latency, so its rows calibrate throughput only.
  return {
      {"gids_vldb24_fig8_optane_4kb_read", "direct_block",
       "GIDS Dataloader Fig.8 Optane 4KB random read", kRequestsPerDevice,
       kRequestsPerDevice, kRequestsPerDevice * kPageBytes, kPageBytes, 1,
       128, 1024, 1.5, 11000,
       elapsed(kRequestsPerDevice, 1.5, 11000), 5.0, true},
      {"gids_vldb24_fig8_samsung980pro_4kb_read", "direct_block",
       "GIDS Dataloader Fig.8 Samsung 980 PRO 4KB random read",
       kRequestsPerDevice, kRequestsPerDevice,
       kRequestsPerDevice * kPageBytes, kPageBytes, 1, 128, 1024, 0.7,
       324000, elapsed(kRequestsPerDevice, 0.7, 324000), 5.0, true},
      {"agile_sc25_fig5_read_1ssd_4kb", "direct_block",
       "AGILE Fig.5 4KB random read saturated bandwidth", kRequestsPerDevice,
       kRequestsPerDevice, kRequestsPerDevice * kPageBytes, kPageBytes, 1,
       16, 1024, 0.9033203125, 0,
       elapsed(kRequestsPerDevice, 0.9033203125, 0), 2.0, true},
      {"agile_sc25_fig5_read_2ssd_4kb", "direct_block",
       "AGILE Fig.5 4KB random read saturated bandwidth",
       2 * kRequestsPerDevice, 2 * kRequestsPerDevice,
       2 * kRequestsPerDevice * kPageBytes, kPageBytes, 2, 16, 1024,
       1.806640625, 0, elapsed(2 * kRequestsPerDevice, 1.806640625, 0),
       2.0, true},
      {"agile_sc25_fig5_read_3ssd_4kb", "direct_block",
       "AGILE Fig.5 4KB random read saturated bandwidth",
       3 * kRequestsPerDevice, 3 * kRequestsPerDevice,
       3 * kRequestsPerDevice * kPageBytes, kPageBytes, 3, 16, 1024,
       2.7099609375, 0,
       elapsed(3 * kRequestsPerDevice, 2.7099609375, 0), 2.0, true},
      {"agile_sc25_fig6_write_1ssd_4kb", "direct_block",
       "AGILE Fig.6 4KB random write saturated bandwidth",
       kRequestsPerDevice, kRequestsPerDevice,
       kRequestsPerDevice * kPageBytes, kPageBytes, 1, 16, 1024,
       0.537109375, 0, elapsed(kRequestsPerDevice, 0.537109375, 0), 2.0,
       true, 0, 0, 0, 0.0, 16, 1, 8, true, 10.0, 4, 0.966, 11.1,
       gids::storage_op::write},
      {"agile_sc25_fig6_write_2ssd_4kb", "direct_block",
       "AGILE Fig.6 4KB random write saturated bandwidth",
       2 * kRequestsPerDevice, 2 * kRequestsPerDevice,
       2 * kRequestsPerDevice * kPageBytes, kPageBytes, 2, 16, 1024,
       1.07421875, 0, elapsed(2 * kRequestsPerDevice, 1.07421875, 0), 2.0,
       true, 0, 0, 0, 0.0, 16, 1, 8, true, 10.0, 4, 0.966, 11.1,
       gids::storage_op::write},
      {"agile_sc25_fig6_write_3ssd_4kb", "direct_block",
       "AGILE Fig.6 4KB random write saturated bandwidth",
       3 * kRequestsPerDevice, 3 * kRequestsPerDevice,
       3 * kRequestsPerDevice * kPageBytes, kPageBytes, 3, 16, 1024,
       1.6357421875, 0,
       elapsed(3 * kRequestsPerDevice, 1.6357421875, 0), 2.0, true, 0, 0,
       0, 0.0, 16, 1, 8, true, 10.0, 4, 0.966, 11.1,
       gids::storage_op::write},
  };
}

}  // namespace

int main(int argc, char **argv) {
  bool research_addendum = false;
  if (argc == 2 && std::string(argv[1]) == "--research-addendum") {
    research_addendum = true;
  } else if (argc != 1) {
    std::cerr << "usage: " << argv[0] << " [--research-addendum]\n";
    return 2;
  }

  constexpr uint64_t kSwarmioScaleRequests = 1048576;
  constexpr uint64_t kSwarmioLatencyNs = 50000;
  std::vector<artifact_scenario> scenarios = {
      {"bam_fig4_block_1_optane_512b", "direct_block",
       "BaM Fig.4 + nvm_block_bench_1_intel.log", 262144, 262144,
       134217728, 512, 1, 128, 1024, 5.1, 11000, 53459.9, 10.0, true,
       0, 0, 0, 0.0},
      {"bam_fig4_block_1_optane_512b_write", "direct_block",
       "BaM Fig.4 text: ten Optane SSDs reached 10.6M random write IOPS; "
       "single-device scaled anchor",
       262144, 262144, 134217728, 512, 1, 128, 1024, 1.06, 11000,
       elapsed_us_at_miops(262144, 1.06, 11000), 10.0, true,
       0, 0, 0, 0.0, 1, 1, 8, true, 1.06, 1, 1.0, 11.1,
       gids::storage_op::write},
      {"bam_fig4_block_10_optane_512b_read", "direct_block",
       "BaM Fig.4 text: ten Optane SSDs reached 45.8M random read IOPS",
       262144, 262144, 134217728, 512, 10, 128, 1024, 45.8, 11000,
       elapsed_us_at_miops(262144, 45.8, 11000), 10.0, true,
       0, 0, 0, 0.0, 10, 1, 10, true, 5.1, 1, 1.0, 11.1},
      {"bam_fig4_block_10_optane_512b_write", "direct_block",
       "BaM Fig.4 text: ten Optane SSDs reached 10.6M random write IOPS",
       262144, 262144, 134217728, 512, 10, 128, 1024, 10.6, 11000,
       elapsed_us_at_miops(262144, 10.6, 11000), 10.0, true,
       0, 0, 0, 0.0, 10, 1, 10, true, 1.06, 1, 1.0, 11.1,
       gids::storage_op::write},
      {"bam_aoe_block_1_samsung_4kb", "direct_block",
       "nvm_block_bench_1_sam.log", 262144, 262144,
       1073741824, 4096, 1, 128, 1024, 0.8, 324000, 328288.0, 10.0, true,
       0, 0, 0, 0.0},
      {"bam_aoe_block_2_samsung_4kb", "direct_block",
       "nvm_block_bench_2_sam.log", 262144, 262144,
       1073741824, 4096, 2, 128, 1024, 1.6, 324000, 172061.0, 10.0, true,
       0, 0, 0, 0.0},
      {"bam_aoe_array_1_intel_512b", "array_cache_cold",
       "nvm_array_bench_1_intel.log", 16384, 1048576,
       8388608, 512, 1, 128, 1024, 5.1, 11000, 3572.74, 15.0, false,
       1048576, 524288, 524288, 0.0},
      {"bam_aoe_array_1_samsung_4kb", "array_cache_cold",
       "nvm_array_bench_1_sam.log", 262144, 134217728,
       1073741824, 4096, 1, 128, 1024, 0.8, 324000, 525437.0, 10.0, false,
       134217728, 8388608, 125829120, 0.0},
      {"bam_aoe_array_2_samsung_4kb", "array_cache_cold",
       "nvm_array_bench_2_sam.log", 262144, 134217728,
       1073741824, 4096, 2, 128, 1024, 1.6, 324000, 385223.0, 10.0, false,
       134217728, 8388608, 125829120, 0.0},
      {"bam_aoe_cache_cold_4kb", "cache_cold",
       "nvm_cache_bench.log Itr0", 32768, 16777216, 134217728,
       4096, 2, 128, 1024, 1.6, 324000, 21351.4, 10.0, false,
       1048576, 1048576, 0, 0.0},
      {"swarmio_paper_target_2p5miops_512b", "swarmio_target",
       "SwarmIO paper validation target", 1048576, 1048576, 536870912,
       512, 1, 128, 1024, 2.5, 50000,
       elapsed_us_at_miops(kSwarmioScaleRequests, 2.5, kSwarmioLatencyNs),
       1.0, true,
       0, 0, 0, 0.0},
      {"swarmio_paper_target_40miops_512b", "swarmio_target",
       "SwarmIO paper Fig.12(a) four-DSA hardware-cap target",
       1048576, 1048576, 536870912, 512, 1, 128, 1024, 40.0,
       50000, elapsed_us_at_miops(kSwarmioScaleRequests, 38.6,
                                  kSwarmioLatencyNs),
       5.0, true,
       0, 0, 0, 0.0},
      {"swarmio_block_size_2kb_target_15p1miops", "swarmio_block_size",
       "SwarmIO paper Fig.16 block-size sensitivity: 2KB read target",
       1048576, 1048576, 2147483648, 2048, 1, 128, 1024, 15.1,
       50000, elapsed_us_at_miops(kSwarmioScaleRequests, 15.1,
                                  kSwarmioLatencyNs),
       5.0, true,
       0, 0, 0, 0.0},
      {"swarmio_scalability_su4_target_10miops_512b",
       "swarmio_scalability",
       "SwarmIO paper Fig.12(a): one DSA device with four service units",
       1048576, 1048576, 536870912, 512, 1, 128, 1024, 10.0,
       50000, elapsed_us_at_miops(kSwarmioScaleRequests, 9.8,
                                  kSwarmioLatencyNs),
       5.0, true,
       0, 0, 0, 0.0, 4, 1, 8, true},
      {"swarmio_scalability_su8_target_20miops_512b",
       "swarmio_scalability",
       "SwarmIO artifact scaling rule: 10 MIOPS per four service units",
       1048576, 1048576, 536870912, 512, 1, 128, 1024, 20.0,
       50000, elapsed_us_at_miops(kSwarmioScaleRequests, 19.32,
                                  kSwarmioLatencyNs),
       5.0, true,
       0, 0, 0, 0.0, 8, 1, 8, true},
      {"swarmio_scalability_su12_target_30miops_512b",
       "swarmio_scalability",
       "SwarmIO artifact scaling rule: 10 MIOPS per four service units",
       1048576, 1048576, 536870912, 512, 1, 128, 1024, 30.0,
       50000, elapsed_us_at_miops(kSwarmioScaleRequests, 28.98,
                                  kSwarmioLatencyNs),
       5.0, true,
       0, 0, 0, 0.0, 12, 1, 8, true},
      {"swarmio_noagg_timing_su16_target_40miops_512b",
       "swarmio_scalability_noagg",
       "SwarmIO paper Fig.14: baseline without aggregated timing updates",
       1048576, 1048576, 536870912, 512, 1, 128, 1024, 40.0,
       50000, elapsed_us_at_miops(kSwarmioScaleRequests, 40.0 / 3.6,
                                  kSwarmioLatencyNs),
       8.0, true,
       0, 0, 0, 0.0, 16, 1, 8, false},
      {"bam_aoe_cache_hot_4kb", "cache_hot",
       "nvm_cache_bench.log Itr1", 0, 16777216, 134217728,
       4096, 2, 128, 1024, 1.6, 324000, 738.304, 10.0, false,
       1048576, 0, 1048576, 0.0},
      {"bam_aoe_pattern_cold_4kb", "pattern_cold",
       "nvm_pattern_bench.log P0", 131072, 67108864, 536870912,
       4096, 2, 128, 1024, 1.6, 324000, 84142.082214, 10.0, false,
       4194304, 4194304, 0, 0.0},
      {"bam_aoe_bfs_1_intel_4kb", "bfs_app",
       "nvm_bfs_bench_1_intel.log avg", 16633542, 632341981, 0,
       4096, 1, 128, 1024, 5.1, 11000, 11729010.2535, 10.0, false,
       632341981, 295977628, 336364353, 0.0},
      {"bam_aoe_bfs_1_samsung_4kb", "bfs_app",
       "nvm_bfs_bench_1_sam.log avg", 16633538, 632341981, 0,
       4096, 1, 128, 1024, 0.8, 324000, 29815903.3205, 10.0, false,
       632341981, 296121170, 336220812, 0.0},
      {"bam_aoe_bfs_2_samsung_4kb", "bfs_app",
       "nvm_bfs_bench_2_sam.log avg", 16633561, 632341981, 0,
       4096, 2, 128, 1024, 1.6, 324000, 16658518.0665, 10.0, false,
       632341981, 295961350, 336380632, 0.0},
      {"bam_aoe_cc_1_intel_4kb", "cc_app",
       "nvm_cc_bench_1_intel.log avg", 16513747, 1270205161, 0,
       4096, 1, 128, 1024, 5.1, 11000, 10813952.1485, 10.0, false,
       1270205161, 354240041, 915965121, 0.0},
      {"bam_aoe_cc_1_samsung_4kb", "cc_app",
       "nvm_cc_bench_1_sam.log avg", 16513728, 1270205152, 0,
       4096, 1, 128, 1024, 0.8, 324000, 25124675.7810, 10.0, false,
       1270205152, 353955840, 916249312, 0.0},
      {"bam_aoe_cc_2_samsung_4kb", "cc_app",
       "nvm_cc_bench_2_sam.log avg", 16513798, 1270205198, 0,
       4096, 2, 128, 1024, 1.6, 324000, 17589261.7185, 10.0, false,
       1270205198, 354109107, 916096091, 0.0},
  };

  if (research_addendum) scenarios = research_addendum_scenarios();

  std::cout
      << "scenario,kind,source,status,validation_role,ref_elapsed_us,"
      << "storage_elapsed_us,"
      << "storage_only_error_pct,stack_overhead_us,sim_elapsed_us,"
      << "elapsed_error_pct,"
      << "ref_ops_per_sec,sim_ops_per_sec,ref_gib_per_sec,sim_gib_per_sec,"
      << "storage_op,storage_requests,logical_ops,request_bytes,target_miops,"
      << "latency_ns,controllers,queues_per_controller,queue_depth,"
      << "swarmio_service_units,swarmio_workers_per_service_unit,"
      << "swarmio_sched_instances,swarmio_aggregated_timing,"
      << "swarmio_dsa_peak_miops,swarmio_service_units_per_dsa,"
      << "swarmio_sustained_efficiency,"
      << "swarmio_nonagg_timing_cap_miops,"
      << "page_cache_accesses,page_cache_misses,page_cache_hits,"
      << "stack_overhead_ns_per_cache_access,"
      << "rate_limited_requests,rate_limit_delay_max,unmodeled_us,"
      << "unmodeled_ns_per_storage_request,unmodeled_ns_per_logical_op\n";
  // Preserve bandwidth-derived MIOPS anchors (for example 3.7 decimal GB/s
  // at 4 KiB) across the CSV/frozen-manifest round trip.
  std::cout << std::fixed << std::setprecision(9);

  bool ok = true;
  for (const artifact_scenario &scenario : scenarios) {
    run_result result = scenario.enforce_pass
                            ? run_storage_model(scenario)
                            : run_storage_envelope_model(scenario);
    double storage_us = elapsed_us(result);
    double overhead_us = stack_overhead_us(scenario);
    double sim_us = storage_us + overhead_us;
    double storage_err_pct =
        relative_error_pct(storage_us, scenario.reference_elapsed_us);
    double err_pct = relative_error_pct(sim_us, scenario.reference_elapsed_us);
    double gap_us = positive_gap_us(sim_us, scenario.reference_elapsed_us);
    std::string status = status_for(scenario, err_pct);
    if (status == "CHECK") ok = false;
    std::string validation_role =
        scenario.enforce_pass ? "enforced" : "diagnostic";

    std::cout << scenario.name << "," << scenario.kind << ","
              << scenario.source << "," << status << ","
              << validation_role
              << "," << scenario.reference_elapsed_us << "," << storage_us
              << "," << storage_err_pct << "," << overhead_us << ","
              << sim_us << "," << err_pct << ","
              << ops_per_sec(scenario.logical_ops,
                             scenario.reference_elapsed_us)
              << "," << ops_per_sec(scenario.logical_ops, sim_us) << ","
              << gib_per_sec(scenario.data_bytes,
                             scenario.reference_elapsed_us)
              << "," << gib_per_sec(scenario.data_bytes, sim_us) << ","
              << op_name(scenario.op) << ","
              << scenario.storage_requests << "," << scenario.logical_ops
              << "," << scenario.request_bytes << ","
              << scenario.target_miops << "," << scenario.latency_ns << ","
              << scenario.controllers << ","
              << scenario.queues_per_controller << ","
              << scenario.queue_depth << ","
              << scenario.swarmio_service_units << ","
              << scenario.swarmio_workers_per_service_unit << ","
              << scenario.swarmio_sched_instances << ","
              << (scenario.swarmio_aggregated_timing ? 1 : 0) << ","
              << scenario.swarmio_dsa_peak_miops << ","
              << scenario.swarmio_service_units_per_dsa << ","
              << scenario.swarmio_sustained_efficiency << ","
              << scenario.swarmio_nonaggregated_timing_cap_miops << ","
              << scenario.page_cache_accesses << ","
              << scenario.page_cache_misses << "," << scenario.page_cache_hits
              << "," << scenario.stack_overhead_ns_per_cache_access << ","
              << result.stats.rate_limited_requests << ","
              << result.stats.rate_limit_delay_max << "," << gap_us << ","
              << ns_per_event(gap_us, scenario.storage_requests) << ","
              << ns_per_event(gap_us, scenario.logical_ops) << "\n";
  }

  return ok ? 0 : 1;
}
