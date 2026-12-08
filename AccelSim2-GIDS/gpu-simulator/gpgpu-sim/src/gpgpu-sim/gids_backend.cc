#include "gids_backend.h"
#include "gids_io_calendar.h"

#include <algorithm>
#include <assert.h>
#include <exception>
#include <fstream>
#include <math.h>
#include <limits>
#include <memory>
#include <set>
#include <sstream>
#include <stdlib.h>
#include <errno.h>
#include <string.h>
#include <sys/stat.h>
#include <unordered_map>

#include "gpu-sim.h"
#include "gids_env_parse.h"
#include "gids_ssd_model.h"
#include "gids_storage_service.h"
#include "gids_storage_registry.h"
#include "gids_control_phase_trace.h"
#include "l2cache.h"
#include "mem_fetch.h"
#include "mem_latency_stat.h"
#include "../cuda-sim/memory.h"

void gids_backend_t::account_async_dma(unsigned bytes, bool write, bool completed) {
  if (completed) m_gids_traffic[GIDS_ORIGIN_SSD_DMA].complete(bytes);
  else m_gids_traffic[GIDS_ORIGIN_SSD_DMA].issue(bytes, write);
}

namespace {

// The SSD array is a GPU-wide resource.  One model per memory partition would
// multiply its service rate by the partition count, so all GIDS sidecars share
// this process-static instance.  Partition zero resets it at the start of each
// simulator instance, matching the other shared GIDS resources below.
std::unique_ptr<gids::ssd_array_model> g_gids_ssd_array;
// GIDS_STORAGE_SERVICE (M4-1): the storage service in front of the SSD array
// (NULL under legacy), the process-wide request id counter, the registry of
// accepted requests whose completion has not popped (id -> owner partition
// and the deferred completion event) and the optional trace recorder.  All
// shared like the SSD array and reset by partition zero.
std::unique_ptr<gids::gids_storage_service_t> g_gids_storage_service;
unsigned long long g_gids_storage_service_next_id = 0;
FILE *g_gids_storage_trace_record = NULL;
std::string g_gids_storage_trace_record_path;
gids::v2::atomic_gate g_gids_metadata_atomic_gate;
gids::v2::response_address_index<gids_backend_t *> g_gids_response_addresses;
// GIDS_REGION_PLACEMENT=heap: the device-heap block partition zero's backend
// allocated for the cache slots and control words of the current simulator
// instance (partition zero allocates anew for each instance).
struct gids_heap_region_t {
  unsigned long long base = 0;
  unsigned long long bytes = 0;
};
gids_heap_region_t g_gids_heap_region;

bool parse_u64_token(const std::string &token, unsigned long long *out) {
  if (token.empty()) return false;
  char *end = NULL;
  unsigned long long parsed = strtoull(token.c_str(), &end, 0);
  if (end == token.c_str() || (end && *end != '\0')) return false;
  if (out) *out = parsed;
  return true;
}

bool parse_profile_request_bytes(const char *value, uint64_t *out) {
  if (!value || !value[0]) return false;
  uint64_t parsed = 0;
  for (const char *ch = value; *ch; ++ch) {
    if (*ch < '0' || *ch > '9') return false;
    const unsigned digit = static_cast<unsigned>(*ch - '0');
    if (parsed > (std::numeric_limits<uint64_t>::max() - digit) / 10)
      return false;
    parsed = parsed * 10 + digit;
  }
  if (parsed == 0) return false;
  *out = parsed;
  return true;
}

bool storage_window_fallback_legacy(const char *value) {
  if (value == NULL || value[0] == '\0') return false;
  return strcmp(value, "legacy") == 0 || strcmp(value, "LEGACY") == 0 ||
         strcmp(value, "1") == 0 || strcmp(value, "true") == 0 ||
         strcmp(value, "TRUE") == 0 || strcmp(value, "yes") == 0 ||
         strcmp(value, "YES") == 0;
}

bool range_contains_span(unsigned long long base, unsigned long long size,
                         unsigned long long addr, unsigned long long bytes,
                         unsigned long long *offset) {
  if (size == 0) return false;
  if (bytes == 0) bytes = 1;
  if (bytes > size) return false;

  unsigned long long range_end = base + size;
  bool range_wrap = range_end < base;
  unsigned long long last = addr + bytes - 1;
  bool request_wrap = last < addr;

  bool first_in = range_wrap ? (addr >= base || addr < range_end)
                             : (addr >= base && addr < range_end);
  bool last_in = range_wrap ? (last >= base || last < range_end)
                            : (last >= base && last < range_end);
  if (!first_in || !last_in) return false;
  if (!range_wrap && request_wrap) return false;

  unsigned long long local_offset =
      addr >= base ? addr - base : (~0ULL - base + 1ULL) + addr;
  if (local_offset >= size) return false;
  if (bytes > size - local_offset) return false;
  if (offset) *offset = local_offset;
  return true;
}

std::string format_u64_csv(const std::vector<unsigned long long> &values) {
  std::ostringstream out;
  for (size_t i = 0; i < values.size(); ++i) {
    if (i != 0) out << ",";
    out << values[i];
  }
  return out.str();
}

unsigned long long align_up_u64(unsigned long long value,
                                unsigned long long alignment) {
  if (alignment == 0) return value;
  unsigned long long rem = value % alignment;
  if (rem == 0) return value;
  return value + (alignment - rem);
}

unsigned long long sorted_percentile_u64(
    const std::vector<unsigned long long> &sorted_values,
    unsigned percentile) {
  if (sorted_values.empty()) return 0;
  if (percentile > 100) percentile = 100;
  size_t rank =
      (static_cast<size_t>(percentile) * sorted_values.size() + 99) / 100;
  if (rank == 0) rank = 1;
  if (rank > sorted_values.size()) rank = sorted_values.size();
  return sorted_values[rank - 1];
}

}  // namespace

gids_backend_t::gids_global_cache_state_t
    *gids_backend_t::s_gids_global_cache = NULL;
gids_backend_t::gids_global_queue_state_t
    *gids_backend_t::s_gids_global_queue = NULL;
std::vector<unsigned long long>
    gids_backend_t::s_gids_micro_op_sm_next_ready;
std::unordered_map<unsigned long long, unsigned long long>
    gids_backend_t::s_gids_micro_op_warp_next_ready;
std::unordered_map<unsigned long long, gids_backend_t::gids_micro_op_kind_t>
    gids_backend_t::s_gids_micro_op_warp_last_kind;
std::vector<unsigned long long>
    gids_backend_t::s_gids_replay_ldst_sm_cycle;
std::vector<unsigned> gids_backend_t::s_gids_replay_ldst_sm_slots_used;
std::unordered_map<unsigned long long, unsigned long long>
    gids_backend_t::s_gids_replay_ldst_warp_next_ready;
std::unordered_map<unsigned long long, unsigned long long>
    gids_backend_t::s_gids_control_warp_next_dispatch;
std::vector<std::vector<unsigned long long> >
    gids_backend_t::s_gids_pcie_fabric_next_ready;
std::map<unsigned long long, gids_backend_t::gids_storage_service_parked_t>
    gids_backend_t::s_gids_storage_service_parked;
std::vector<std::vector<std::map<unsigned long long, unsigned long long> > >
    gids_backend_t::s_gids_pcie_fabric_busy_intervals;
std::vector<unsigned long long>
    gids_backend_t::s_gids_storage_sched_next_ready;
unsigned gids_backend_t::s_gids_storage_next_sched_instance = 0;
unsigned long long gids_backend_t::s_gids_direct_io_queue_ticket = 0;
unsigned long long gids_backend_t::s_gids_direct_io_controller_ticket = 0;
std::vector<unsigned long long>
    gids_backend_t::s_gids_direct_io_controller_queue_tickets;
unsigned long long gids_backend_t::s_gids_global_sq_total_occupancy = 0;
unsigned long long gids_backend_t::s_gids_global_cq_total_occupancy = 0;
unsigned long long gids_backend_t::s_gids_global_cid_total_occupancy = 0;
unsigned long long gids_backend_t::s_gids_global_sq_occupancy_max = 0;
unsigned long long gids_backend_t::s_gids_global_cq_occupancy_max = 0;
unsigned long long gids_backend_t::s_gids_global_cid_occupancy_max = 0;
unsigned long long gids_backend_t::s_gids_global_sq_total_occupancy_max = 0;
unsigned long long gids_backend_t::s_gids_global_cq_total_occupancy_max = 0;
unsigned long long gids_backend_t::s_gids_global_cid_total_occupancy_max = 0;
std::map<
    unsigned,
    std::deque<std::pair<gids_backend_t *,
                         gids_backend_t::gids_direct_io_producer_event_t *> > >
    gids_backend_t::s_gids_direct_io_resource_waiters;
std::map<
    unsigned,
    std::deque<std::pair<gids_backend_t *,
                         gids_backend_t::gids_direct_io_producer_event_t *> > >
    gids_backend_t::s_gids_direct_io_worker_waiters;
std::map<
    unsigned,
    std::deque<std::pair<gids_backend_t *,
                         gids_backend_t::gids_storage_issue_event_t *> > >
    gids_backend_t::s_gids_storage_issue_worker_waiters;

gids_backend_t *gids_backend_t::create_if_enabled(
    unsigned partition_id, const memory_config *config, memory_stats_t *stats,
    memory_partition_unit *mp, gpgpu_sim *gpu) {
  const char *backend = getenv("GIDS_BACKEND");
  bool gids_enabled = env_bool("GIDS_ENABLE", false);
  bool backend_native = backend && backend[0] &&
                        (strcmp(backend, "native") == 0 ||
                         strcmp(backend, "accelsim") == 0);
  if ((!backend || !backend[0] || backend_native) && !gids_enabled) {
    return NULL;
  }
  if (!env_bool("GIDS_ALLOW_LEGACY_BACKEND", false)) {
    fprintf(stderr, "The abstract GIDS backend is retired from the default "
                    "baseline. Use BaM device code (scripts/run_simulator.py). "
                    "For historical reproduction only, set "
                    "GIDS_ALLOW_LEGACY_BACKEND=1.\n");
    abort();
  }
  if (partition_id == 0)
    fprintf(stderr, "GIDS: legacy abstract backend enabled for reproduction; "
                    "not the calibrated device-code baseline.\n");
  if (backend && backend[0] && strcmp(backend, "fixed") != 0 &&
      strcmp(backend, "fixed_latency") != 0 &&
      strcmp(backend, "native") != 0 && strcmp(backend, "accelsim") != 0) {
    printf("GIDS_BACKEND=%s is not supported by the scaffolding backend\n",
           backend);
    abort();
  }
  return new gids_backend_t(partition_id, config, stats, mp, gpu);
}

gids_backend_t::gids_backend_t(unsigned partition_id,
                                 const memory_config *config,
                                 memory_stats_t *stats,
                                 memory_partition_unit *mp, gpgpu_sim *gpu)
    : m_partition_id(partition_id),
      m_config(config),
      m_stats(stats),
      m_memory_partition_unit(mp),
      m_gpu(gpu),
      m_backend_kind(BACKEND_FIXED),
      m_fixed_latency(env_u32("GIDS_FIXED_LATENCY", config->dram_latency)),
      m_queue_limit(env_u32("GIDS_QUEUE_LIMIT",
                            config->gpgpu_frfcfs_dram_sched_queue_size)),
      m_returnq(new fifo_pipeline<mem_fetch>(
          "gids_returnq", 0,
          config->gpgpu_dram_return_queue_size == 0
              ? 1024
              : config->gpgpu_dram_return_queue_size)),
      m_num_pushes(0),
      m_num_reads(0),
      m_num_writes(0),
      m_num_writebacks(0),
      m_num_returns(0),
      m_num_read_returns(0),
      m_num_write_returns(0),
      m_num_rejected(0),
      m_num_rejected_inflight(0),
      m_num_rejected_native(0),
      m_num_backend_full(0),
      m_num_native_accepted_reads(0),
      m_num_native_accepted_writes(0),
      m_num_native_completed_reads(0),
      m_num_native_completed_writes(0),
      m_gids_enabled(env_bool("GIDS_ENABLE", false)),
      m_gids_storage_api_explicit(
          strcmp(env_str("GIDS_STORAGE_API_MODE", "legacy"), "explicit") == 0),
      m_gids_storage_api_generation(0),
      m_gids_control_host_optimization(
          env_bool("GIDS_CONTROL_HOST_OPTIMIZATION", true)),
      m_gids_range_all(false),
      m_gids_storage_base(env_u64("GIDS_STORAGE_BASE", 0)),
      m_gids_storage_size(env_u64("GIDS_STORAGE_SIZE", 0)),
      m_gids_storage_window_file(
          env_str("GIDS_STORAGE_WINDOW_FILE", "")),
      m_gids_storage_window_strict(
          env_bool("GIDS_STORAGE_WINDOW_STRICT", false)),
      m_gids_storage_window_reload_cycles(
          env_u64("GIDS_STORAGE_WINDOW_RELOAD_CYCLES", 1024)),
      m_gids_storage_window_fallback_legacy(storage_window_fallback_legacy(
          env_str("GIDS_STORAGE_WINDOW_FALLBACK", "none"))),
      m_gids_cache_prepopulate_windows(
          env_bool("GIDS_CACHE_PREPOPULATE_WINDOWS", false)),
      m_gids_storage_window_next_reload_cycle(0),
      m_gids_storage_window_mtime(-1),
      m_gids_storage_window_size_on_disk(-1),
      m_gids_storage_window_loaded_once(false),
      m_gids_cache_prepopulate_done(false),
      m_gids_storage_windows(),
      m_gids_storage_window_bytes(0),
      m_gids_storage_window_matched_accesses(0),
      m_gids_storage_window_unmatched_accesses(0),
      m_gids_storage_window_reloads(0),
      m_gids_storage_window_malformed_lines(0),
      m_gids_cache_page_size(
          env_u64("GIDS_CACHE_PAGE_SIZE", env_u64("GIDS_PAGE_SIZE", 4096))),
      m_gids_storage_block_size(env_u64("GIDS_STORAGE_BLOCK_SIZE", 512)),
      m_gids_cache_pages(0),
      m_gids_num_queues(env_u32("GIDS_NUM_QUEUES", 1)),
      m_gids_active_ssds(
          env_u32("GIDS_ACTIVE_SSDS", env_u32("GIDS_NUM_CONTROLLERS", 1))),
      m_gids_queue_pairs_per_ssd(env_u32("GIDS_QUEUE_PAIRS_PER_SSD", 0)),
      m_gids_storage_pages_per_ssd(env_u64("GIDS_STORAGE_PAGES_PER_SSD", 0)),
      m_gids_storage_queue_mapping(
          env_str("GIDS_STORAGE_QUEUE_MAPPING", "page_hash")),
      m_gids_storage_data_mapping(
          env_str("GIDS_STORAGE_DATA_MAPPING", "replicated")),
      m_gids_queue_mapping_smid_choices(0),
      m_gids_queue_mapping_smid_fallbacks(0),
      m_gids_queue_requests_by_queue(),
      m_gids_bam_probe_grouping(env_str("GIDS_BAM_PROBE_GROUPING", "sector")),
      m_gids_bam_probe_group_warp_page(false),
      m_gids_bam_page_pin(env_bool("GIDS_BAM_PAGE_PIN", false)),
      m_gids_sm_max_outstanding(sm_max_outstanding()),
      m_gids_storage_call_blocking(storage_call_blocking()),
      m_gids_bam_extra_regs_per_thread(bam_extra_regs_per_thread()),
      m_gids_bam_extra_shmem_per_cta(bam_extra_shmem_per_cta()),
      m_gids_control_issue_steal_slots(control_issue_steal_slots()),
      m_gids_control_issue_debt_booked(0),
      m_gids_control_issue_debt_unattributed(0),
      m_gids_storage_service_kind(storage_service_kind()),
      m_gids_storage_service_submitted(0),
      m_gids_storage_service_refused(0),
      m_gids_storage_service_completed(0),
      m_gids_storage_service_parked(0),
      m_gids_storage_service_parked_max(0),
      m_gids_storage_service_late_visibility(0),
      m_gids_storage_service_late_visibility_cycles(0),
      m_gids_storage_service_prediction_mismatches(0),
      m_gids_storage_queue_depth(
          env_u32("GIDS_STORAGE_QUEUE_DEPTH", m_queue_limit)),
      m_gids_storage_latency(
          env_u64("GIDS_STORAGE_LATENCY", m_fixed_latency)),
      m_gids_storage_target_miops(
          env_double("GIDS_STORAGE_TARGET_MIOPS", 0.0)),
      m_gids_storage_target_partitions(
          env_u32("GIDS_STORAGE_TARGET_PARTITIONS", 1)),
      m_gids_storage_sched_instances(
          env_u32("GIDS_STORAGE_SCHED_INSTANCES", 1)),
      m_gids_storage_target_unit_bytes(
          env_u64("GIDS_STORAGE_TARGET_UNIT_BYTES", 0)),
      m_gids_storage_backend_model(GIDS_STORAGE_SWARMIO_ARTIFACT),
      m_gids_storage_atomic_policy(GIDS_STORAGE_ATOMIC_ABORT),
      m_gids_storage_atomic_policy_from_env(false),
      m_gids_storage_atomic_diverts(0),
      m_gids_storage_device_model(
          env_str("GIDS_STORAGE_DEVICE_MODEL", "per_device")),
      m_gids_storage_controllers_per_ssd(
          env_u32("GIDS_STORAGE_CONTROLLERS_PER_SSD", 1)),
      m_gids_storage_controller_queue_depth(env_u32(
          "GIDS_STORAGE_CONTROLLER_QUEUE_DEPTH", m_gids_storage_queue_depth)),
      m_gids_storage_read_target_miops(
          env_double("GIDS_STORAGE_READ_TARGET_MIOPS", 0.0)),
      m_gids_storage_write_target_miops(
          env_double("GIDS_STORAGE_WRITE_TARGET_MIOPS", 0.0)),
      m_gids_storage_read_miops_per_ssd(
          env_double("GIDS_STORAGE_READ_MIOPS_PER_SSD", 0.0)),
      m_gids_storage_write_miops_per_ssd(
          env_double("GIDS_STORAGE_WRITE_MIOPS_PER_SSD", 0.0)),
      m_gids_storage_shared_bandwidth_gbps(
          env_double("GIDS_STORAGE_BANDWIDTH_GBPS", 0.0)),
      m_gids_storage_read_bandwidth_gbps(
          env_double("GIDS_STORAGE_READ_BANDWIDTH_GBPS", 0.0)),
      m_gids_storage_write_bandwidth_gbps(
          env_double("GIDS_STORAGE_WRITE_BANDWIDTH_GBPS", 0.0)),
      m_gids_storage_shared_bandwidth_gbps_per_ssd(
          env_double("GIDS_STORAGE_BANDWIDTH_GBPS_PER_SSD", 0.0)),
      m_gids_storage_read_bandwidth_gbps_per_ssd(
          env_double("GIDS_STORAGE_READ_BANDWIDTH_GBPS_PER_SSD", 0.0)),
      m_gids_storage_write_bandwidth_gbps_per_ssd(
          env_double("GIDS_STORAGE_WRITE_BANDWIDTH_GBPS_PER_SSD", 0.0)),
      m_gids_storage_read_latency(
          env_u64("GIDS_STORAGE_READ_LATENCY", m_gids_storage_latency)),
      m_gids_storage_write_latency(
          env_u64("GIDS_STORAGE_WRITE_LATENCY", m_gids_storage_latency)),
      m_gids_storage_read_jitter_cycles(env_u64(
          "GIDS_STORAGE_READ_JITTER_CYCLES",
          env_u64("GIDS_STORAGE_JITTER_CYCLES", 0))),
      m_gids_storage_write_jitter_cycles(env_u64(
          "GIDS_STORAGE_WRITE_JITTER_CYCLES",
          env_u64("GIDS_STORAGE_JITTER_CYCLES", 0))),
      m_gids_storage_read_tail_extra_cycles(env_u64(
          "GIDS_STORAGE_READ_TAIL_EXTRA_CYCLES",
          env_u64("GIDS_STORAGE_TAIL_EXTRA_CYCLES", 0))),
      m_gids_storage_write_tail_extra_cycles(env_u64(
          "GIDS_STORAGE_WRITE_TAIL_EXTRA_CYCLES",
          env_u64("GIDS_STORAGE_TAIL_EXTRA_CYCLES", 0))),
      m_gids_storage_read_tail_probability_ppm(env_u32(
          "GIDS_STORAGE_READ_TAIL_PPM",
          env_u32("GIDS_STORAGE_TAIL_PPM", 0))),
      m_gids_storage_write_tail_probability_ppm(env_u32(
          "GIDS_STORAGE_WRITE_TAIL_PPM",
          env_u32("GIDS_STORAGE_TAIL_PPM", 0))),
      m_gids_storage_tail_seed(env_u64("GIDS_STORAGE_TAIL_SEED", 1)),
      m_gids_swarmio_io_unit_bytes(env_u64("GIDS_SWARMIO_IO_UNIT_BYTES", 0)),
      m_gids_swarmio_read_min_latency(
          env_u64("GIDS_SWARMIO_READ_MIN_LATENCY", 0)),
      m_gids_swarmio_write_min_latency(
          env_u64("GIDS_SWARMIO_WRITE_MIN_LATENCY", 0)),
      m_gids_swarmio_read_sched_cycles(
          env_u64("GIDS_SWARMIO_READ_SCHED_CYCLES", 0)),
      m_gids_swarmio_write_sched_cycles(
          env_u64("GIDS_SWARMIO_WRITE_SCHED_CYCLES", 0)),
      m_gids_swarmio_num_service_units(
          env_u32("GIDS_SWARMIO_NUM_SERVICE_UNITS", 16)),
      m_gids_swarmio_workers_per_service_unit(
          env_u32("GIDS_SWARMIO_WORKERS_PER_SERVICE_UNIT", 1)),
      m_gids_swarmio_max_fetch_sqes(
          env_u32("GIDS_SWARMIO_MAX_FETCH_SQES", 1024)),
      m_gids_swarmio_worker_queue_size(
          env_u32("GIDS_SWARMIO_WORKER_QUEUE_SIZE", 4096)),
      m_gids_swarmio_commit_queue_size(
          env_u32("GIDS_SWARMIO_COMMIT_QUEUE_SIZE", 0)),
      m_gids_swarmio_dma_batch_size(
          env_u32("GIDS_SWARMIO_DMA_BATCH_SIZE", 16)),
      m_gids_swarmio_dma_descs_per_worker(
          env_u32("GIDS_SWARMIO_DMA_DESCS_PER_WORKER", 32)),
      m_gids_swarmio_worker_dma_issue_cycles(
          env_u64("GIDS_SWARMIO_WORKER_DMA_ISSUE_CYCLES", 0)),
      m_gids_swarmio_commit_cycles(
          env_u64("GIDS_SWARMIO_COMMIT_CYCLES", 0)),
      m_gids_swarmio_aggregated_timing(
          env_bool("GIDS_SWARMIO_AGGREGATED_TIMING", true)),
      m_gids_swarmio_dsa_peak_miops(
          env_double("GIDS_SWARMIO_DSA_PEAK_MIOPS", 10.0)),
      m_gids_swarmio_service_units_per_dsa(
          env_u32("GIDS_SWARMIO_SERVICE_UNITS_PER_DSA", 4)),
      m_gids_swarmio_sustained_efficiency(
          env_double("GIDS_SWARMIO_SUSTAINED_EFFICIENCY", 0.966)),
      m_gids_swarmio_nonagg_timing_cap_miops(
          env_double("GIDS_SWARMIO_NONAGG_TIMING_CAP_MIOPS", 11.1)),
      m_gids_hit_latency(env_u64("GIDS_CACHE_HIT_CYCLES", 0)),
      m_gids_miss_issue_latency(
          env_u64("GIDS_CACHE_MISS_ISSUE_CYCLES", 0)),
      m_gids_busy_wait_latency(env_u64("GIDS_CACHE_BUSY_WAIT_CYCLES", 0)),
      m_gids_fill_latency(env_u64("GIDS_HBM_FILL_CYCLES", 0)),
      m_gids_metadata_latency(env_u64("GIDS_CACHE_METADATA_LATENCY", 0)),
      m_gids_metadata_bytes(env_u64("GIDS_CACHE_METADATA_BYTES", 64)),
      m_gids_metadata_bw_bytes_per_cycle(
          env_u64("GIDS_CACHE_METADATA_BW_BYTES_PER_CYCLE", 0)),
      m_gids_metadata_next_ready(0),
      m_gids_control_path(GIDS_CONTROL_LOCAL),
      m_gids_control_addr_layout(GIDS_CONTROL_ADDR_BAM_BUFFERED),
      m_gids_control_base(env_u64("GIDS_CONTROL_BASE", 0)),
      m_gids_control_latency(env_u64("GIDS_CONTROL_LATENCY", 0)),
      m_gids_control_bw_bytes_per_cycle(
          env_u64("GIDS_CONTROL_BW_BYTES_PER_CYCLE", 0)),
      m_gids_control_queue_depth(env_u32("GIDS_CONTROL_QUEUE_DEPTH", 0)),
      m_gids_control_native_req_bytes(
          env_u32("GIDS_CONTROL_NATIVE_REQ_BYTES", 32)),
      m_gids_control_buffer_alignment(
          env_u32("GIDS_CONTROL_BUFFER_ALIGNMENT", 256)),
      m_gids_control_next_ready(0),
      m_gids_sq_entry_bytes(env_u64("GIDS_SQ_ENTRY_BYTES", 64)),
      m_gids_cq_entry_bytes(env_u64("GIDS_CQ_ENTRY_BYTES", 16)),
      m_gids_doorbell_bytes(env_u64("GIDS_DOORBELL_BYTES", 4)),
      m_gids_bam_prp_entry_bytes(env_u64("GIDS_BAM_PRP_ENTRY_BYTES", 8)),
      m_gids_bam_cmd_header_bytes(env_u64("GIDS_BAM_NVM_CMD_HEADER_BYTES", 8)),
      m_gids_bam_cmd_data_ptr_bytes(
          env_u64("GIDS_BAM_NVM_CMD_DATA_PTR_BYTES", 16)),
      m_gids_bam_cmd_rw_blks_bytes(
          env_u64("GIDS_BAM_NVM_CMD_RW_BLKS_BYTES", 12)),
      m_gids_bam_prp2_enabled(
          env_bool("GIDS_BAM_PRP2_ENABLE", m_gids_cache_page_size > 4096)),
      m_gids_bam_io_consistency_second_read(
          env_bool("GIDS_BAM_IO_CONSISTENCY_SECOND_READ", false)),
      m_gids_bam_warp_size(env_u32("GIDS_BAM_WARP_SIZE", 32)),
      m_gids_bam_tlb_entry_bytes(env_u64("GIDS_BAM_TLB_ENTRY_BYTES", 32)),
      m_gids_bam_refcount_bytes(env_u64("GIDS_BAM_REFCOUNT_BYTES", 4)),
      m_gids_bam_page_state_bytes(env_u64("GIDS_BAM_PAGE_STATE_BYTES", 4)),
      m_gids_bam_slot_state_bytes(env_u64("GIDS_BAM_SLOT_STATE_BYTES", 32)),
      m_gids_bam_slot_lock_bytes(env_u64("GIDS_BAM_SLOT_LOCK_BYTES", 4)),
      m_gids_bam_warp_group_bytes(env_u64("GIDS_BAM_WARP_GROUP_BYTES", 4)),
      m_gids_bam_queue_ticket_bytes(
          env_u64("GIDS_BAM_QUEUE_TICKET_BYTES", 8)),
      m_gids_bam_queue_lock_bytes(env_u64("GIDS_BAM_QUEUE_LOCK_BYTES", 4)),
      m_gids_cache_replacement_policy(GIDS_CACHE_REPLACE_CLOCK),
      m_gids_clock_hand(0),
      m_gids_page_ticket_next(0),
      m_gids_logical_access_latency(
          env_u64("GIDS_LOGICAL_ACCESS_LATENCY", 0)),
      m_gids_logical_access_unit_bytes(
          env_u64("GIDS_LOGICAL_ACCESS_UNIT_BYTES", 0)),
      m_gids_logical_access_bw_bytes_per_cycle(
          env_u64("GIDS_LOGICAL_ACCESS_BW_BYTES_PER_CYCLE", 0)),
      m_gids_logical_access_next_ready(0),
      m_gids_dram_cache_latency(env_u64("GIDS_DRAM_CACHE_LATENCY", 0)),
      m_gids_dram_cache_bw_bytes_per_cycle(
          env_u64("GIDS_DRAM_CACHE_BW_BYTES_PER_CYCLE", 0)),
      m_gids_dram_cache_queue_depth(
          env_u32("GIDS_DRAM_CACHE_QUEUE_DEPTH", 0)),
      m_gids_dram_cache_next_ready(0),
      m_gids_dram_cache_path(GIDS_DRAM_CACHE_LOCAL),
      m_gids_dram_cache_base(env_u64("GIDS_DRAM_CACHE_BASE", 0)),
      m_gids_dram_cache_native_req_bytes(
          env_u32("GIDS_DRAM_CACHE_NATIVE_REQ_BYTES", 32)),
      m_gids_write_allocate(env_bool("GIDS_WRITE_ALLOCATE", true)),
      m_gids_direct_io_mode(env_bool("GIDS_DIRECT_IO_MODE", false)),
      m_gids_direct_io_request_bytes(
          env_u64("GIDS_DIRECT_IO_REQUEST_BYTES", 0)),
      m_gids_direct_io_early_shader_release(
          env_bool("GIDS_DIRECT_IO_EARLY_SHADER_RELEASE", false)),
      m_gids_direct_io_async_depth(
          env_u32("GIDS_DIRECT_IO_ASYNC_DEPTH", 1)),
      m_gids_direct_io_producer_commands(
          env_u32("GIDS_DIRECT_IO_PRODUCER_COMMANDS", 0)),
      m_gids_direct_io_producer_residency(
          env_u32("GIDS_DIRECT_IO_PRODUCER_RESIDENCY", 1)),
      m_gids_direct_io_batch_poll(
          env_bool("GIDS_DIRECT_IO_BATCH_POLL", false)),
      m_gids_direct_io_eager_sq(
          env_bool("GIDS_DIRECT_IO_EAGER_SQ", false)),
      m_gids_direct_io_poll_group_policy(
          env_str("GIDS_DIRECT_IO_POLL_GROUP_POLICY", "virtual_warp")),
      m_gids_direct_io_queue_policy(
          env_str("GIDS_DIRECT_IO_QUEUE_POLICY", "bam_round_robin")),
      m_gids_direct_io_drain_mode(
          env_str("GIDS_DIRECT_IO_DRAIN_MODE", "quiesce")),
      m_gids_poll_async_explicit_stages(
          env_bool("GIDS_POLL_ASYNC_EXPLICIT_STAGES", true)),
      m_gids_debug_reorder_completions(
          env_bool("GIDS_DEBUG_REORDER_COMPLETIONS", false)),
      m_gids_intercept_path(
          env_str("GIDS_INTERCEPT_PATH", "pre_l2_pseudo_op")),
      m_gids_completion_path(
          env_str("GIDS_COMPLETION_PATH", "cache_slot_replay")),
      m_gids_micro_op_stream_policy(
          env_str("GIDS_MICRO_OP_STREAM_POLICY", "unified")),
      m_gids_virtual_warp_key_override(0),
      m_gids_micro_op_warp_key_override(0),
      m_gids_sq_depth(env_u32("GIDS_SQ_DEPTH", m_gids_storage_queue_depth)),
      m_gids_cq_depth(env_u32("GIDS_CQ_DEPTH", m_gids_sq_depth)),
      m_gids_cid_count(env_u32("GIDS_CID_COUNT", m_gids_sq_depth)),
      m_gids_sq_doorbell_cycles(env_u64("GIDS_SQ_DOORBELL_CYCLES", 0)),
      m_gids_cq_doorbell_cycles(env_u64("GIDS_CQ_DOORBELL_CYCLES", 0)),
      m_gids_cq_poll_cycles(env_u64("GIDS_CQ_POLL_CYCLES", 0)),
      m_gids_cq_scan_depth(env_u32("GIDS_CQ_SCAN_DEPTH", 0)),
      m_gids_pcie_fabric_bytes_per_cycle(
          env_u64("GIDS_PCIE_FABRIC_BYTES_PER_CYCLE", 64)),
      m_gids_pcie_fabric_base_cycles(
          env_u64("GIDS_PCIE_FABRIC_BASE_CYCLES", 0)),
      m_gids_pcie_fabric_g2d_lanes(
          env_u32("GIDS_PCIE_FABRIC_G2D_LANES", 1)),
      m_gids_pcie_fabric_d2g_lanes(
          env_u32("GIDS_PCIE_FABRIC_D2G_LANES", 1)),
      m_gids_pcie_fabric_mmio_lanes(
          env_u32("GIDS_PCIE_FABRIC_MMIO_LANES", 1)),
      m_gids_global_cache(NULL),
      m_gids_next_dependency_event_sequence(0),
      m_gids_cache(),
      m_gids_tag_to_slot(),
      m_gids_fills(),
      m_gids_storage_writes(),
      m_gids_cq_releases(),
      m_gids_cq_release_iters(),
      m_gids_cq_release_ready_events(),
      m_gids_cq_release_timed_events(),
      m_gids_cq_release_timed_iters(),
      m_gids_probe_events(),
      m_gids_storage_issue_events(),
      m_gids_direct_io_producer_events(),
      m_gids_next_direct_batch_poll_group(1),
      m_gids_direct_batch_poll_next_cycle(),
      m_gids_direct_batch_poll_barrier_cycle(),
      m_gids_direct_poll_group_open_cycle(),
      m_gids_direct_poll_group_recorded_barrier_cycle(),
      m_gids_direct_poll_group_release_wait_start(),
      m_gids_direct_poll_group_command_count(),
      m_gids_direct_poll_group_waiting_fills(),
      m_gids_direct_poll_group_waiting_storage_writes(),
      m_gids_direct_poll_group_waiters(0),
      m_gids_dirty_read_issue_events(),
      m_gids_fill_commit_events(),
      m_gids_storage_write_completion_events(),
      m_gids_storage_write_completion_iters(),
      m_gids_storage_write_completion_ready_events(),
      m_gids_replay_completion_events(),
      m_gids_dram_cache_events(),
      m_gids_dram_cache_deferred_events(),
      m_gids_dram_cache_iterating(false),
      m_gids_control_events(),
      m_gids_control_pre_admission_events(),
      m_gids_control_pre_admission_iters(),
      m_gids_control_pre_admission_timed_events(),
      m_gids_control_pre_admission_timed_iters(),
      m_gids_control_admission_wait_events(),
      m_gids_control_events_by_creation(),
      m_gids_control_blocked_events(m_gids_control_host_optimization),
      m_gids_control_native_wait_events(),
      m_gids_control_native_wait_iters(),
      m_gids_control_issue_wait_events(),
      m_gids_control_issue_wait_iters(),
      m_gids_control_issue_waiters_by_control(),
      m_gids_cq_release_waiters_by_control(),
      m_gids_storage_write_completion_waiters_by_control(),
      m_gids_cq_poll_wait_events(),
      m_gids_cq_poll_wait_iters(),
      m_gids_cq_poll_waiters_by_control(),
      m_gids_cq_poll_ready_waiters(),
      m_gids_cq_poll_wait_timed_events(),
      m_gids_cq_poll_wait_timed_iters(),
      m_gids_cq_poll_wait_next_scan_cycle(0),
      m_gids_cq_poll_wait_force_scan(false),
      m_gids_storage_issue_next_scan_cycle(0),
      m_gids_storage_write_completion_next_scan_cycle(0),
      m_gids_cq_release_next_scan_cycle(0),
      m_gids_control_next_scan_cycle(0),
      m_gids_control_force_scan(false),
      m_gids_storage_issue_force_scan(false),
      m_gids_storage_write_completion_force_scan(false),
      m_gids_cq_release_force_scan(false),
      m_gids_refcount_release_events(),
      m_gids_inflight_by_queue(),
      m_gids_sq_occupancy(),
      m_gids_cq_occupancy(),
      m_gids_cid_occupancy(),
      m_gids_swarmio_worker_occupancy(),
      m_gids_sq_head(),
      m_gids_sq_tail(),
      m_gids_sq_last_doorbell(),
      m_gids_sq_ticket_next(),
      m_gids_sq_turn_counter(),
      m_gids_sq_ready_mark(),
      m_gids_sq_completion_mark(),
      m_gids_sq_completion_seq(),
      m_gids_swarmio_sq_fetched_pos(),
      m_gids_cq_head(),
      m_gids_cq_consume_head(),
      m_gids_cq_tail(),
      m_gids_cq_last_doorbell(),
      m_gids_cq_consume_mark(),
      m_gids_cq_consume_seq(),
      m_gids_cq_visible_mark(),
      m_gids_cq_visible_seq(),
      m_gids_cq_release_cid_mark(),
      m_gids_sq_phase(),
      m_gids_cq_phase(),
      m_gids_next_transaction_id(0),
      m_gids_transactions(),
      m_gids_transaction_by_req(),
      m_gids_accesses(0),
      m_gids_reads(0),
      m_gids_writes(0),
      m_gids_writebacks(0),
      m_gids_completed_reads(0),
      m_gids_completed_writes(0),
      m_gids_cache_probes(0),
      m_gids_hits(0),
      m_gids_misses(0),
      m_gids_busy_waits(0),
      m_gids_queue_full(0),
      m_gids_sq_full(0),
      m_gids_cq_full(0),
      m_gids_cid_full(0),
      m_gids_bam_queue_admission_checks(0),
      m_gids_bam_sq_admission_blocks(0),
      m_gids_bam_cq_admission_blocks(0),
      m_gids_bam_cid_admission_blocks(0),
      m_gids_bam_queue_admission_wait_events(0),
      m_gids_bam_queue_admission_wait_cycles(0),
      m_gids_bam_queue_admission_wait_max_cycles(0),
      m_gids_sq_occupancy_max(0),
      m_gids_cq_occupancy_max(0),
      m_gids_cid_occupancy_max(0),
      m_gids_sq_total_occupancy(0),
      m_gids_cq_total_occupancy(0),
      m_gids_cid_total_occupancy(0),
      m_gids_sq_total_occupancy_max(0),
      m_gids_cq_total_occupancy_max(0),
      m_gids_cid_total_occupancy_max(0),
      m_gids_backend_full(0),
      m_gids_cache_full(0),
      m_gids_evictions(0),
      m_gids_dirty_evictions(0),
      m_gids_storage_read_requests(0),
      m_gids_storage_writeback_requests(0),
      m_gids_storage_read_completions(0),
      m_gids_storage_writeback_completions(0),
      m_gids_storage_first_completion_cycle(0),
      m_gids_storage_last_completion_cycle(0),
      m_gids_direct_io_read_requests(0),
      m_gids_direct_io_write_requests(0),
      m_gids_direct_io_completions(0),
      m_gids_direct_io_first_completion_cycle(0),
      m_gids_direct_io_last_completion_cycle(0),
      m_gids_direct_io_active_lanes(0),
      m_gids_direct_io_max_active_lanes(0),
      m_gids_direct_io_logical_producers_started(0),
      m_gids_direct_io_max_producer_residency(0),
      m_gids_direct_io_resident_producers_completed(0),
      m_gids_direct_io_resident_completion_cycles(0),
      m_gids_direct_io_resident_completion_max_cycles(0),
      m_gids_direct_io_producers_started(0),
      m_gids_direct_io_producer_commands_configured(0),
      m_gids_direct_io_producer_commands_issued(0),
      m_gids_direct_io_producer_quiesce_events(0),
      m_gids_direct_io_producer_quiesced_commands(0),
      m_gids_direct_io_max_pending_producers(0),
      m_gids_direct_io_ready_producer_inflight_commands(0),
      m_gids_direct_io_producer_refill_attempts(0),
      m_gids_direct_io_producer_refill_successes(0),
      m_gids_direct_io_queue_binding_events(0),
      m_gids_direct_io_queue_binding_reuses(0),
      m_gids_direct_io_inflight_commands_max(0),
      m_gids_direct_io_refill_after_completion_events(0),
      m_gids_direct_io_refill_after_completion_cycles(0),
      m_gids_direct_io_refill_after_completion_max_cycles(0),
      m_gids_direct_io_producer_async_depth_waits(0),
      m_gids_direct_io_producer_dispatch_waits(0),
      m_gids_direct_io_producer_dormant_wait_events(0),
      m_gids_direct_io_producer_dormant_wakeups(0),
      m_gids_direct_io_producer_dormant_wait_cycles(0),
      m_gids_direct_io_producer_resident_hol_skips(0),
      m_gids_direct_io_dormant_producers(0),
      m_gids_direct_io_max_dormant_producers(0),
      m_gids_direct_io_producer_control_dep_waits(0),
      m_gids_direct_io_producer_control_dep_wait_cycles(0),
      m_gids_direct_io_producer_blocked_storage_queue(0),
      m_gids_direct_io_producer_blocked_worker_queue(0),
      m_gids_direct_io_producer_blocked_sq(0),
      m_gids_direct_io_producer_blocked_cq(0),
      m_gids_direct_io_producer_blocked_cid(0),
      m_gids_direct_io_producer_blocked_invalid(0),
      m_gids_direct_io_burst_precheck_commands(0),
      m_gids_direct_io_burst_precheck_blocks(0),
      m_gids_direct_io_burst_precheck_blocked_commands(0),
      m_gids_direct_io_pending_commands(0),
      m_gids_direct_io_pending_commands_max(0),
      m_gids_direct_io_queue_sample_cycles(0),
      m_gids_direct_io_sq_occupancy_sample_sum(0),
      m_gids_direct_io_cq_occupancy_sample_sum(0),
      m_gids_direct_io_cid_occupancy_sample_sum(0),
      m_gids_direct_io_pending_commands_sample_sum(0),
      m_gids_direct_io_producer_inflight_sample_sum(0),
      m_gids_direct_io_sq_visibility_events(0),
      m_gids_direct_io_sq_visibility_cycles(0),
      m_gids_direct_io_sq_visibility_max_cycles(0),
      m_gids_direct_io_batch_flushes(0),
      m_gids_direct_io_batch_flush_commands(0),
      m_gids_direct_io_batch_flush_max_commands(0),
      m_gids_direct_io_poll_groups_created(0),
      m_gids_direct_io_poll_groups_completed(0),
      m_gids_direct_io_poll_group_commands(0),
      m_gids_direct_io_poll_group_barrier_cycles(0),
      m_gids_direct_io_poll_group_release_wait_events(0),
      m_gids_direct_io_poll_group_release_wait_cycles(0),
      m_gids_direct_io_poll_group_release_wait_max_cycles(0),
      m_gids_direct_io_poll_tokens_created(0),
      m_gids_direct_io_poll_tokens_completed(0),
      m_gids_direct_io_poll_token_group_barrier_wait_cycles(0),
      m_gids_direct_io_poll_token_group_barrier_wait_max_cycles(0),
      m_gids_direct_io_poll_token_group_cursor_wait_cycles(0),
      m_gids_direct_io_poll_token_group_cursor_wait_max_cycles(0),
      m_gids_direct_io_poll_token_cq_poll_cycles(0),
      m_gids_direct_io_poll_token_cq_poll_max_cycles(0),
      m_gids_direct_io_poll_token_cq_dequeue_cycles(0),
      m_gids_direct_io_poll_token_cq_dequeue_max_cycles(0),
      m_gids_direct_io_poll_token_cid_release_cycles(0),
      m_gids_direct_io_poll_token_cid_release_max_cycles(0),
      m_gids_direct_io_poll_token_release_wait_events(0),
      m_gids_direct_io_poll_token_release_wait_cycles(0),
      m_gids_direct_io_poll_token_release_wait_max_cycles(0),
      m_gids_direct_io_pending_by_queue(),
      m_gids_direct_io_pending_by_worker(),
      m_gids_storage_issue_queue_selections(),
      m_gids_direct_io_queue_selections(),
      m_gids_transactions_created(0),
      m_gids_transactions_completed(0),
      m_gids_transactions_inflight(0),
      m_gids_transactions_legacy_l2_bridge(0),
      m_gids_pre_l2_pseudo_ops(0),
      m_gids_cache_slot_replay_requests(0),
      m_gids_cache_slot_replay_bytes(0),
      m_gids_cache_slot_replay_return_annotations(0),
      m_gids_cache_slot_replay_return_chunks(0),
      m_gids_cache_slot_replay_return_bytes(0),
      m_gids_cross_page_requests(0),
      m_gids_cross_page_bytes(0),
      m_gids_cache_slot_replay_completions(0),
      m_gids_cache_slot_replay_orphan_requests(0),
      m_gids_cache_slot_replay_orphan_completions(0),
      m_gids_cache_slot_ref_acquires(0),
      m_gids_cache_slot_ref_releases(0),
      m_gids_cache_slot_l2_invalidation_requests(0),
      m_gids_cache_slot_l2_invalidation_lines(0),
      m_gids_cache_slot_l2_invalidation_hits(0),
      m_gids_shader_replay_tokens_created(0),
      m_gids_shader_replay_tokens_issued(0),
      m_gids_shader_replay_tokens_completed(0),
      m_gids_shader_replay_token_wait_cycles(0),
      m_gids_shader_replay_ldst_instructions(0),
      m_gids_shader_replay_ldst_issue_cycles(0),
      m_gids_shader_replay_ldst_wait_cycles(0),
      m_gids_shader_replay_ldst_max_wait_cycles(0),
      m_gids_shader_completion_tokens(0),
      m_gids_original_mem_fetch_completions(0),
      m_gids_normal_l2_mshr_held_cycles_by_gids(0),
      m_gids_micro_op_counts(GIDS_UOP_COUNT, 0),
      m_gids_micro_op_cycles(GIDS_UOP_COUNT, 0),
      m_gids_micro_op_memory_bytes(GIDS_UOP_COUNT, 0),
      m_gids_micro_op_atomic_ops(GIDS_UOP_COUNT, 0),
      m_gids_micro_op_issue_cycles(GIDS_UOP_COUNT, 0),
      m_gids_micro_op_scoreboard_wait_by_kind(GIDS_UOP_COUNT, 0),
      m_gids_micro_op_sm_wait_by_kind(GIDS_UOP_COUNT, 0),
      m_gids_micro_op_max_issue_wait_by_kind(GIDS_UOP_COUNT, 0),
      m_gids_micro_op_scoreboard_wait_edge_by_kind(
          GIDS_UOP_COUNT * GIDS_UOP_COUNT, 0),
      m_gids_micro_op_scoreboard_wait_cycles(0),
      m_gids_micro_op_sm_issue_wait_cycles(0),
      m_gids_micro_op_max_issue_wait_cycles(0),
      m_gids_pcie_requests(GIDS_PCIE_COUNT, 0),
      m_gids_pcie_bytes(GIDS_PCIE_COUNT, 0),
      m_gids_pcie_fabric_events(GIDS_PCIE_FABRIC_COUNT, 0),
      m_gids_pcie_fabric_bytes(GIDS_PCIE_FABRIC_COUNT, 0),
      m_gids_pcie_fabric_service_cycles(GIDS_PCIE_FABRIC_COUNT, 0),
      m_gids_pcie_fabric_queue_delay_cycles(GIDS_PCIE_FABRIC_COUNT, 0),
      m_gids_pcie_fabric_max_queue_delay(GIDS_PCIE_FABRIC_COUNT, 0),
      m_gids_hbm_fill_requests(0),
      m_gids_hbm_fill_bytes(0),
      m_gids_hbm_hit_read_requests(0),
      m_gids_hbm_hit_write_requests(0),
      m_gids_hbm_hit_read_bytes(0),
      m_gids_hbm_hit_write_bytes(0),
      m_gids_dram_cache_requests(0),
      m_gids_dram_cache_hit_requests(0),
      m_gids_dram_cache_fill_requests(0),
      m_gids_dram_cache_writeback_requests(0),
      m_gids_dram_cache_read_bytes(0),
      m_gids_dram_cache_write_bytes(0),
      m_gids_dram_cache_service_cycles(0),
      m_gids_dram_cache_queue_delay_cycles(0),
      m_gids_dram_cache_max_queue_delay(0),
      m_gids_dram_cache_full(0),
      m_gids_dram_cache_max_pending(0),
      m_gids_dram_cache_native_read_requests(0),
      m_gids_dram_cache_native_write_requests(0),
      m_gids_dram_cache_fill_native_write_requests(0),
      m_gids_dram_cache_hit_native_read_requests(0),
      m_gids_dram_cache_hit_native_write_requests(0),
      m_gids_dram_cache_writeback_native_read_requests(0),
      m_gids_dram_cache_native_completions(0),
      m_gids_dram_cache_native_rejections(0),
      m_gids_metadata_requests(0),
      m_gids_metadata_bytes_total(0),
      m_gids_metadata_service_cycles(0),
      m_gids_metadata_queue_delay_cycles(0),
      m_gids_metadata_max_queue_delay(0),
      m_gids_control_memory_requests(0),
      m_gids_control_memory_read_requests(0),
      m_gids_control_memory_write_requests(0),
      m_gids_control_memory_bytes(0),
      m_gids_control_memory_service_cycles(0),
      m_gids_control_memory_queue_delay_cycles(0),
      m_gids_control_memory_max_queue_delay(0),
      m_gids_control_memory_full(0),
      m_gids_control_memory_pending(0),
      m_gids_control_memory_max_pending(0),
      m_gids_control_admission_waits(0),
      m_gids_control_admission_promotions(0),
      m_gids_control_admission_wait_cycles(0),
      m_gids_control_admission_max_wait_cycles(0),
      m_gids_control_admission_max_waiting(0),
      m_gids_control_native_read_requests(0),
      m_gids_control_native_write_requests(0),
      m_gids_control_native_completions(0),
      m_gids_control_native_rejections(0),
      m_gids_control_native_target_read_chunks(
          config ? config->m_n_mem : 0, 0),
      m_gids_control_native_target_write_chunks(
          config ? config->m_n_mem : 0, 0),
      m_gids_control_native_target_rejections(
          config ? config->m_n_mem : 0, 0),
      m_gids_control_kind_target_native_chunks(
          GIDS_CONTROL_EVENT_KIND_COUNT *
              static_cast<size_t>(config ? config->m_n_mem : 0),
          0),
      m_gids_control_kind_target_native_rejections(
          GIDS_CONTROL_EVENT_KIND_COUNT *
              static_cast<size_t>(config ? config->m_n_mem : 0),
          0),
      m_gids_control_event_scan_cycles(0),
      m_gids_control_event_scan_visits(0),
      m_gids_control_event_future_skips(0),
      m_gids_control_event_blocked_warp_skips(0),
      m_gids_control_event_blocked_warp_dormant(0),
      m_gids_control_event_blocked_warp_wakeups(0),
      m_gids_control_event_issue_wait_skips(0),
      m_gids_control_event_retained_ready(0),
      m_gids_control_event_erases(0),
      m_gids_control_issue_dependency_links(0),
      m_gids_control_issue_dependency_wait_events(0),
      m_gids_control_issue_dependency_wait_cycles(0),
      m_gids_control_issue_dependency_max_wait_cycles(0),
      m_gids_control_capture_events_elided(0),
      m_gids_next_poll_async_token_id(0),
      m_gids_poll_async_stage_scheduled(GIDS_POLL_ASYNC_STAGE_COUNT, 0),
      m_gids_poll_async_stage_completed(GIDS_POLL_ASYNC_STAGE_COUNT, 0),
      m_gids_poll_async_stage_ready_wakeups(GIDS_POLL_ASYNC_STAGE_COUNT, 0),
      m_gids_control_kind_requests(GIDS_CONTROL_EVENT_KIND_COUNT, 0),
      m_gids_control_kind_bytes(GIDS_CONTROL_EVENT_KIND_COUNT, 0),
      m_gids_control_kind_chunks(GIDS_CONTROL_EVENT_KIND_COUNT, 0),
      m_gids_control_kind_native_chunks(GIDS_CONTROL_EVENT_KIND_COUNT, 0),
      m_gids_control_kind_native_rejections(GIDS_CONTROL_EVENT_KIND_COUNT, 0),
      m_gids_control_kind_scan_visits(GIDS_CONTROL_EVENT_KIND_COUNT, 0),
      m_gids_control_kind_issue_wait_skips(GIDS_CONTROL_EVENT_KIND_COUNT, 0),
      m_gids_control_kind_retained_ready(GIDS_CONTROL_EVENT_KIND_COUNT, 0),
      m_gids_replacement_scans(0),
      m_gids_replacement_second_chances(0),
      m_gids_bam_refcount_acquires(0),
      m_gids_bam_refcount_releases(0),
      m_gids_bam_state_fetch_adds(0),
      m_gids_bam_busy_state_polls(0),
      m_gids_bam_busy_poll_cycles(0),
      m_gids_bam_nanosleep_unit(env_str("GIDS_BAM_NANOSLEEP_UNIT", "cycles")),
      m_gids_bam_nanosleep_ns(false),
      m_gids_bam_core_clock_hz(1000000000ULL),
      m_gids_busy_poll_model(env_str("GIDS_BUSY_POLL_MODEL", "single")),
      m_gids_busy_poll_repeat(false),
      m_gids_bam_lock_retry_reads(env_bool("GIDS_BAM_LOCK_RETRY_READS", false)),
      m_gids_bam_busy_poll_events(),
      m_gids_bam_busy_poll_timed(),
      m_gids_bam_busy_poll_by_read(),
      m_gids_bam_busy_poll_ready(),
      m_gids_bam_busy_poll_rounds(0),
      m_gids_bam_busy_poll_reads(0),
      m_gids_bam_busy_poll_wait_after_visible_cycles(0),
      m_gids_bam_busy_poll_completions(0),
      m_gids_bam_lock_retry_reads_issued(0),
      m_gids_bam_publish_events(env_bool("GIDS_BAM_PUBLISH_EVENTS", false)),
      m_gids_bam_publish_pending(),
      m_gids_bam_publish_timed(),
      m_gids_bam_publish_by_event(),
      m_gids_bam_publish_ready(),
      m_gids_bam_publish_event_count(0),
      m_gids_bam_publish_bytes(0),
      m_gids_bam_publish_visibility_delay_cycles(0),
      m_gids_bam_stat_atomics(env_bool("GIDS_BAM_STAT_ATOMICS", false)),
      m_gids_bam_ctrl_round_robin(
          env_bool("GIDS_BAM_CTRL_ROUND_ROBIN", false)),
      m_gids_bam_stat_atomic_events(0),
      m_gids_bam_stat_atomic_bytes(0),
      m_gids_bam_stat_atomic_events_by_word(GIDS_BAM_STAT_WORD_COUNT, 0),
      m_gids_bam_stat_atomic_serialized_waits(0),
      m_gids_bam_stat_atomic_serialized_wait_cycles(0),
      m_gids_bam_ctrl_counter_events(0),
      m_gids_bam_ctrl_round_robin_selections(),
      m_gids_bam_stat_atomic_skipped_pinned(0),
      m_gids_bam_stat_atomic_skipped_follower(0),
      m_gids_bam_slot_lock_attempts(0),
      m_gids_bam_slot_lock_successes(0),
      m_gids_bam_slot_lock_failures(0),
      m_gids_bam_victim_refcount_blocked(0),
      m_gids_bam_dirty_victim_writebacks(0),
      m_gids_bam_tlb_lookups(0),
      m_gids_bam_metadata_atomic_ops(0),
      m_gids_bam_metadata_atomic_bytes(0),
      m_gids_bam_warp_groups(0),
      m_gids_bam_warp_leaders(0),
      m_gids_bam_warp_coalesced_lanes(0),
      m_gids_bam_warp_divergent_groups(0),
      m_gids_bam_probe_groups_led(0),
      m_gids_bam_probe_group_followers(0),
      m_gids_bam_probe_group_cross_partition_followers(0),
      m_gids_bam_probe_group_max_sectors(0),
      m_gids_bam_probe_group_follower_wait_cycles(0),
      m_gids_bam_probe_group_release_events(0),
      m_gids_bam_probe_group_release_skips(0),
      m_gids_bam_probe_groups_closed_by_count(0),
      m_gids_bam_probe_groups_closed_by_warp_exit(0),
      m_gids_bam_page_pin_hits(0),
      m_gids_bam_page_pin_switches(0),
      m_gids_bam_page_pin_exit_releases(0),
      m_gids_bam_page_pin_release_deferrals(0),
      m_gids_bam_page_pin_stale_hits(0),
      m_gids_bam_page_pinned_evictions_blocked(0),
      m_gids_bam_page_pin_skipped_no_inst(0),
      m_gids_bam_page_pin_deferred_releases(0),
      m_gids_bam_cache_lock_retries(0),
      m_gids_bam_slot_state_reads(0),
      m_gids_bam_slot_state_writes(0),
      m_gids_bam_clock_hand_updates(0),
      m_gids_bam_queue_ticket_fetch_adds(0),
      m_gids_bam_queue_lock_acquires(0),
      m_gids_bam_queue_lock_retries(0),
      m_gids_bam_queue_lock_backoff_cycles(0),
      m_gids_bam_queue_lock_max_backoff_cycles(0),
      m_gids_bam_cid_ticket_fetch_adds(0),
      m_gids_bam_cid_state_fetch_ors(0),
      m_gids_bam_cid_state_stores(0),
      m_gids_bam_cq_pos_lock_acquires(0),
      m_gids_bam_cq_pos_lock_retries(0),
      m_gids_bam_cq_pos_lock_backoff_cycles(0),
      m_gids_bam_cq_pos_lock_max_backoff_cycles(0),
      m_gids_bam_cq_pos_lock_hold_cycles(0),
      m_gids_bam_cq_pos_lock_max_hold_cycles(0),
      m_gids_bam_prp1_reads(0),
      m_gids_bam_prp2_reads(0),
      m_gids_bam_prp_table_read_bytes(0),
      m_gids_bam_nvm_cmd_headers(0),
      m_gids_bam_nvm_cmd_data_ptrs(0),
      m_gids_bam_nvm_cmd_rw_blks(0),
      m_gids_bam_io_consistency_second_reads(0),
      m_gids_control_warp_ordered_events(0),
      m_gids_control_warp_issue_wait_cycles(0),
      m_gids_control_warp_max_issue_wait_cycles(0),
      m_gids_bam_pc_q_head_reads(0),
      m_gids_bam_pc_q_head_writes(0),
      m_gids_bam_pc_q_tail_fetch_adds(0),
      m_gids_bam_pc_q_lock_acquires(0),
      m_gids_bam_extra_reads_updates(0),
      m_gids_logical_access_requests(0),
      m_gids_logical_access_ops(0),
      m_gids_logical_access_bytes(0),
      m_gids_logical_access_service_cycles(0),
      m_gids_logical_access_queue_delay_cycles(0),
      m_gids_logical_access_max_queue_delay(0),
      m_gids_hit_latency_cycles(0),
      m_gids_miss_issue_cycles(0),
      m_gids_sq_doorbells(0),
      m_gids_cq_doorbells(0),
      m_gids_sq_doorbell_total_cycles(0),
      m_gids_cq_doorbell_total_cycles(0),
      m_gids_cq_poll_attempts(0),
      m_gids_cq_poll_hits(0),
      m_gids_cq_poll_misses(0),
      m_gids_cq_poll_total_cycles(0),
      m_gids_cq_poll_wait_rounds(0),
      m_gids_cq_poll_wait_cycles(0),
      m_gids_cq_poll_wait_max_cycles(0),
      m_gids_cq_poll_wait_scan_cycles(0),
      m_gids_cq_poll_wait_scan_visits(0),
      m_gids_cq_poll_wait_native_sleep_events(0),
      m_gids_cq_release_events(0),
      m_gids_cq_release_completions(0),
      m_gids_cq_release_max_pending(0),
      m_gids_cq_release_scan_cycles(0),
      m_gids_cq_release_scan_visits(0),
      m_gids_cq_release_future_skips(0),
      m_gids_cq_release_dependency_wait_events(0),
      m_gids_cq_release_dependency_wait_cycles(0),
      m_gids_cq_release_dependency_max_wait_cycles(0),
      m_gids_cq_release_dependency_blocked_kind(
          GIDS_CONTROL_EVENT_KIND_COUNT, 0),
      m_gids_cq_release_dependency_blocked_not_ready_kind(
          GIDS_CONTROL_EVENT_KIND_COUNT, 0),
      m_gids_cq_release_dependency_blocked_future_kind(
          GIDS_CONTROL_EVENT_KIND_COUNT, 0),
      m_gids_cq_scan_entries(0),
      m_gids_cq_scan_rounds(0),
      m_gids_cq_phase_mismatches(0),
      m_gids_sq_tail_wraps(0),
      m_gids_sq_head_wraps(0),
      m_gids_cq_tail_wraps(0),
      m_gids_cq_head_wraps(0),
      m_gids_sq_ticket_wait_cycles(0),
      m_gids_sq_ticket_turn_wait_events(0),
      m_gids_sq_ticket_turn_wait_max_cycles(0),
      m_gids_sq_resident_ticket_events(0),
      m_gids_sq_resident_ticket_wait_events(0),
      m_gids_sq_resident_ticket_commits(0),
      m_gids_sq_hole_cycles(0),
      m_gids_sq_doorbell_batches(0),
      m_gids_sq_doorbell_sqe_total(0),
      m_gids_sq_completion_holes(0),
      m_gids_sq_out_of_order_completions(0),
      m_gids_sq_head_advance_total(0),
      m_gids_sq_head_target_raises(0),
      m_gids_polling_warp_reentries(0),
      m_gids_polling_warp_cycles(0),
      m_gids_waiting_warp_events(0),
      m_gids_cid_allocations(0),
      m_gids_cid_releases(0),
      m_gids_busy_wait_cycles(0),
      m_gids_fill_latency_cycles(0),
      m_gids_writeback_latency_cycles(0),
      m_gids_stall_cycles(0),
      m_gids_max_stall_cycles(0),
      m_gids_storage_latency_samples(0),
      m_gids_storage_latency_sum(0),
      m_gids_storage_latency_max(0),
      m_gids_rate_limited_requests(0),
      m_gids_rate_limit_delay_sum(0),
      m_gids_rate_limit_delay_max(0),
      m_gids_storage_unit_ops(0),
      m_gids_storage_sched_delay_cycles(0),
      m_gids_storage_min_delay_cycles(0),
      m_gids_storage_queue_delay_cycles(0),
      m_gids_storage_max_queue_delay(0),
      m_gids_ssd_controller_full_waits(0),
      m_gids_ssd_controller_full_wait_cycles(0),
      m_gids_ssd_controller_full_wait_max_cycles(0),
      m_gids_swarmio_unit_ops(0),
      m_gids_swarmio_sched_delay_cycles(0),
      m_gids_swarmio_min_delay_cycles(0),
      m_gids_swarmio_queue_delay_cycles(0),
      m_gids_swarmio_max_queue_delay(0),
      m_gids_swarmio_service_unit_dispatches(0),
      m_gids_swarmio_worker_queue_full(0),
      m_gids_swarmio_worker_queue_max(0),
      m_gids_swarmio_commit_queue_full(0),
      m_gids_swarmio_commit_queue_max(0),
      m_gids_swarmio_commit_queue_wait_events(0),
      m_gids_swarmio_commit_queue_wait_cycles(0),
      m_gids_swarmio_commit_queue_wait_max_cycles(0),
      m_gids_swarmio_dispatch_fetches(0),
      m_gids_swarmio_dispatch_sqe_fetched(0),
      m_gids_swarmio_dispatch_fetch_bytes(0),
      m_gids_swarmio_dispatch_max_batch(0),
      m_gids_swarmio_worker_dma_requests(0),
      m_gids_swarmio_worker_dma_descs(0),
      m_gids_swarmio_worker_dma_batches(0),
      m_gids_swarmio_worker_dma_queue_delay_cycles(0),
      m_gids_swarmio_worker_dma_max_queue_delay(0),
      m_gids_swarmio_commit_enqueues(0),
      m_gids_swarmio_commit_completions(0),
      m_gids_swarmio_commit_queue_delay_cycles(0),
      m_gids_swarmio_commit_max_queue_delay(0),
      m_gids_inflight_storage_total(0),
      m_gids_max_inflight_storage(0),
      m_gids_max_waiters_per_page(0) {
  if (m_gids_num_queues == 0) m_gids_num_queues = 1;
  if (m_gids_active_ssds == 0) m_gids_active_ssds = 1;
  if (m_gids_active_ssds > m_gids_num_queues) {
    m_gids_active_ssds = m_gids_num_queues;
  }
  const unsigned balanced_max_qps_per_ssd =
      m_gids_num_queues / m_gids_active_ssds +
      (m_gids_num_queues % m_gids_active_ssds != 0 ? 1U : 0U);
  if (m_gids_queue_pairs_per_ssd != 0 &&
      m_gids_queue_pairs_per_ssd != balanced_max_qps_per_ssd) {
    printf("GIDS_QUEUE_PAIRS_PER_SSD=%u is inconsistent with %u total QPs "
           "and %u SSDs; using balanced maximum %u\n",
           m_gids_queue_pairs_per_ssd, m_gids_num_queues,
           m_gids_active_ssds, balanced_max_qps_per_ssd);
  }
  m_gids_queue_pairs_per_ssd = std::max(1U, balanced_max_qps_per_ssd);
  // bam_smid reproduces BaM's `get_smid() % n_qps` SQ choice per SSD; the SSD
  // itself still comes from the data mapping (BaM's per-miss
  // `ctrl_counter->fetch_add(1) % n_ctrls` for REPLICATE ranges is a separate
  // knob).  A misspelled value aborts instead of silently running page_hash.
  if (m_gids_storage_queue_mapping != "page_hash" &&
      m_gids_storage_queue_mapping != "storage_page" &&
      m_gids_storage_queue_mapping != "ssd_data_mapping" &&
      m_gids_storage_queue_mapping != "bam_smid") {
    fprintf(stderr,
            "Unsupported GIDS_STORAGE_QUEUE_MAPPING=%s; use page_hash, "
            "storage_page, ssd_data_mapping, or bam_smid\n",
            m_gids_storage_queue_mapping.c_str());
    abort();
  }
  // The data mapping joins the strict-parsing rule: a misspelled value
  // aborts instead of silently running replicated.
  if (m_gids_storage_data_mapping != "replicated" &&
      m_gids_storage_data_mapping != "striped") {
    fprintf(stderr,
            "Unsupported GIDS_STORAGE_DATA_MAPPING=%s; use replicated or "
            "striped\n",
            m_gids_storage_data_mapping.c_str());
    abort();
  }
  // sector: every 32-byte sector of a warp load runs its own probe sequence
  // (historical).  warp_page: BaM coalesce_page, one probe sequence per
  // (warp instruction, storage page) with popc(eq_mask) as the group's lane
  // count (gids_bam_probe_group_t).  A misspelled value aborts.
  if (m_gids_bam_probe_grouping == "warp_page") {
    m_gids_bam_probe_group_warp_page = true;
  } else if (m_gids_bam_probe_grouping != "sector") {
    fprintf(stderr,
            "Unsupported GIDS_BAM_PROBE_GROUPING=%s; use sector or warp_page\n",
            m_gids_bam_probe_grouping.c_str());
    abort();
  }
  // GIDS_BAM_PAGE_PIN (strict env_bool, default off) needs no further
  // resolution: it selects the per-warp pinned page (gids_bam_page_pin_t)
  // consulted by every probe leader (each sector under `sector` grouping).
  // BaM's `__nanosleep(ns)` ladders (8 -> 256) were read as core cycles;
  // `ns` converts them with the configured core clock (gpgpu_clock_domains,
  // Hz; 1 GHz when no GPU config is attached, which keeps the 1:1 reading).
  if (m_gids_bam_nanosleep_unit == "ns") {
    m_gids_bam_nanosleep_ns = true;
  } else if (m_gids_bam_nanosleep_unit != "cycles") {
    fprintf(stderr,
            "Unsupported GIDS_BAM_NANOSLEEP_UNIT=%s; use cycles or ns\n",
            m_gids_bam_nanosleep_unit.c_str());
    abort();
  }
  if (m_gpu && m_gpu->get_config().get_core_freq() > 0) {
    m_gids_bam_core_clock_hz = m_gpu->get_config().get_core_freq();
  }
  // single: one WAIT + PAGE_STATE read per BUSY-page waiter, then the fill
  // callback releases it.  repeat: BaM acquire_page's sleep/load loop until
  // the fill is visible (gids_bam_busy_poll_event_t).
  if (m_gids_busy_poll_model == "repeat") {
    m_gids_busy_poll_repeat = true;
  } else if (m_gids_busy_poll_model != "single") {
    fprintf(stderr,
            "Unsupported GIDS_BUSY_POLL_MODEL=%s; use single or repeat\n",
            m_gids_busy_poll_model.c_str());
    abort();
  }
  // GIDS_BAM_PUBLISH_EVENTS (strict env_bool, default off) needs no further
  // resolution: it selects the miss-path metadata publishes in
  // process_gids_cache_probe / finish_gids_fill (gids_bam_publish_event_t).
  // GIDS_BAM_STAT_ATOMICS (strict env_bool, default off) likewise selects the
  // statistics RMWs (gids_bam_stat_word_t).  GIDS_BAM_CTRL_ROUND_ROBIN
  // (strict env_bool, default off) reads every SSD as a replica of the
  // storage image, so it is only legal under the replicated data mapping;
  // the round-robin ticket is the same ctrl_counter the statistics RMW
  // publishes, with or without that RMW being emitted.
  if (m_gids_bam_ctrl_round_robin &&
      m_gids_storage_data_mapping != "replicated") {
    fprintf(stderr,
            "GIDS_BAM_CTRL_ROUND_ROBIN=1 requires "
            "GIDS_STORAGE_DATA_MAPPING=replicated (got %s)\n",
            m_gids_storage_data_mapping.c_str());
    abort();
  }
  if (m_gids_storage_sched_instances == 0) m_gids_storage_sched_instances = 1;
  if (m_gids_cache_page_size == 0) m_gids_cache_page_size = 4096;
  if (m_gids_storage_block_size == 0) m_gids_storage_block_size = 512;
  if (m_gids_swarmio_io_unit_bytes == 0) {
    m_gids_swarmio_io_unit_bytes = m_gids_storage_block_size;
  }
  if (m_gids_storage_target_unit_bytes == 0) {
    m_gids_storage_target_unit_bytes = m_gids_storage_block_size;
  }
  if (getenv("GIDS_STORAGE_BLOCK_SIZE") == NULL &&
      m_gids_cache_page_size < m_gids_storage_block_size &&
      m_gids_storage_target_unit_bytes != 0 &&
      m_gids_storage_target_unit_bytes <= m_gids_cache_page_size &&
      (m_gids_cache_page_size % m_gids_storage_target_unit_bytes) == 0) {
    m_gids_storage_block_size = m_gids_storage_target_unit_bytes;
  }
  if (m_gids_dram_cache_native_req_bytes == 0) {
    m_gids_dram_cache_native_req_bytes = 32;
  }
  if (m_gids_pcie_fabric_g2d_lanes == 0) m_gids_pcie_fabric_g2d_lanes = 1;
  if (m_gids_pcie_fabric_d2g_lanes == 0) m_gids_pcie_fabric_d2g_lanes = 1;
  if (m_gids_pcie_fabric_mmio_lanes == 0) m_gids_pcie_fabric_mmio_lanes = 1;
  if (m_gids_control_native_req_bytes == 0) {
    m_gids_control_native_req_bytes = 32;
  }
  if (m_gids_control_buffer_alignment == 0) {
    m_gids_control_buffer_alignment = 256;
  }
  if (m_gids_metadata_bytes == 0) m_gids_metadata_bytes = 64;
  if (m_gids_sq_entry_bytes == 0) m_gids_sq_entry_bytes = 64;
  if (m_gids_cq_entry_bytes == 0) m_gids_cq_entry_bytes = 16;
  if (m_gids_doorbell_bytes == 0) m_gids_doorbell_bytes = 4;
  if (m_gids_bam_prp_entry_bytes == 0) m_gids_bam_prp_entry_bytes = 8;
  if (m_gids_bam_warp_size == 0) m_gids_bam_warp_size = 32;
  if (m_gids_bam_tlb_entry_bytes == 0) m_gids_bam_tlb_entry_bytes = 32;
  if (m_gids_bam_refcount_bytes == 0) m_gids_bam_refcount_bytes = 4;
  if (m_gids_bam_page_state_bytes == 0) m_gids_bam_page_state_bytes = 4;
  if (m_gids_bam_slot_state_bytes == 0) m_gids_bam_slot_state_bytes = 32;
  if (m_gids_bam_slot_lock_bytes == 0) m_gids_bam_slot_lock_bytes = 4;
  if (m_gids_bam_warp_group_bytes == 0) m_gids_bam_warp_group_bytes = 4;
  if (m_gids_bam_queue_ticket_bytes == 0) {
    m_gids_bam_queue_ticket_bytes = 8;
  }
  if (m_gids_bam_queue_lock_bytes == 0) m_gids_bam_queue_lock_bytes = 4;
  if (m_gids_swarmio_num_service_units == 0) {
    m_gids_swarmio_num_service_units = 1;
  }
  if (m_gids_swarmio_workers_per_service_unit == 0) {
    m_gids_swarmio_workers_per_service_unit = 1;
  }
  if (m_gids_swarmio_commit_queue_size == 0) {
    m_gids_swarmio_commit_queue_size =
        4096U * m_gids_swarmio_workers_per_service_unit;
  }
  if (m_gids_swarmio_service_units_per_dsa == 0) {
    m_gids_swarmio_service_units_per_dsa = 4;
  }
  if (m_gids_cache_page_size < m_gids_storage_block_size ||
      (m_gids_cache_page_size % m_gids_storage_block_size) != 0) {
    printf("GIDS invalid block/page size: page=%llu block=%llu\n",
           m_gids_cache_page_size, m_gids_storage_block_size);
    abort();
  }
  if (m_gids_direct_io_request_bytes != 0 &&
      m_gids_direct_io_request_bytes % m_gids_storage_block_size != 0) {
    fprintf(stderr,
            "GIDS direct request size must be a storage-block multiple: "
            "request=%llu block=%llu\n",
            m_gids_direct_io_request_bytes, m_gids_storage_block_size);
    abort();
  }
  if (m_gids_enabled && m_gids_storage_api_explicit &&
      !gids::api::simulator_storage_registry().configure(m_gids_cache_page_size)) {
    fprintf(stderr, "GIDS explicit storage API page size changed within one process\n");
    abort();
  }
  m_gids_range_all = !m_gids_storage_api_explicit &&
      m_gids_storage_window_file.empty() && (m_gids_storage_size == 0);
  unsigned long long cache_capacity =
      env_u64("GIDS_CACHE_CAPACITY_BYTES", 64ULL * 1024ULL * 1024ULL);
  m_gids_cache_pages = env_u64("GIDS_CACHE_PAGES", 0);
  if (m_gids_cache_pages == 0) {
    m_gids_cache_pages =
        (cache_capacity + m_gids_cache_page_size - 1) /
        m_gids_cache_page_size;
  }
  if (m_gids_cache_pages == 0) m_gids_cache_pages = 1;
  if (region_placement_heap()) {
    if (m_gids_dram_cache_base || m_gids_control_base) {
      fprintf(stderr, "GIDS_REGION_PLACEMENT=heap allocates the region itself; "
                      "leave GIDS_DRAM_CACHE_BASE and GIDS_CONTROL_BASE at 0\n");
      abort();
    }
    // Partition 0 allocated the region (place_gids_region_in_heap) before
    // this backend was built; the layout below is the same in every
    // partition.  Partition 0 itself still sees 0 here.
    if (m_partition_id != 0) m_gids_dram_cache_base = g_gids_heap_region.base;
  }
  if (m_gids_control_base == 0) {
    m_gids_control_base =
        m_gids_dram_cache_base + m_gids_cache_pages * m_gids_cache_page_size +
        0x100000ULL;
  }
  init_gids_global_cache_state();
  m_gids_inflight_by_queue.assign(m_gids_num_queues, 0);
  m_gids_sq_occupancy.assign(m_gids_num_queues, 0);
  m_gids_cq_occupancy.assign(m_gids_num_queues, 0);
  m_gids_cid_occupancy.assign(m_gids_num_queues, 0);
  m_gids_swarmio_worker_occupancy.assign(
      m_gids_swarmio_num_service_units *
          m_gids_swarmio_workers_per_service_unit,
      0);
  m_gids_sq_head.assign(m_gids_num_queues, 0);
  m_gids_sq_tail.assign(m_gids_num_queues, 0);
  m_gids_sq_last_doorbell.assign(m_gids_num_queues, 0);
  m_gids_sq_ticket_next.assign(m_gids_num_queues, 0);
  unsigned sq_ring_depth = std::max(1U, m_gids_sq_depth);
  m_gids_sq_turn_counter.assign(m_gids_num_queues * sq_ring_depth, 0);
  m_gids_sq_ready_mark.assign(m_gids_num_queues * sq_ring_depth, 0);
  m_gids_sq_completion_mark.assign(m_gids_num_queues * sq_ring_depth, 0);
  m_gids_sq_completion_seq.assign(m_gids_num_queues * sq_ring_depth, ~0ULL);
  m_gids_sq_completion_head.assign(m_gids_num_queues, 0);
  m_gids_swarmio_sq_fetched_pos.assign(m_gids_num_queues, 0);
  m_gids_cq_head.assign(m_gids_num_queues, 0);
  m_gids_cq_consume_head.assign(m_gids_num_queues, 0);
  m_gids_cq_tail.assign(m_gids_num_queues, 0);
  m_gids_cq_last_doorbell.assign(m_gids_num_queues, 0);
  unsigned cq_ring_depth = std::max(1U, m_gids_cq_depth);
  m_gids_cq_consume_mark.assign(m_gids_num_queues * cq_ring_depth, 0);
  m_gids_cq_consume_seq.assign(m_gids_num_queues * cq_ring_depth, ~0ULL);
  m_gids_cq_visible_mark.assign(m_gids_num_queues * cq_ring_depth, 0);
  m_gids_cq_visible_seq.assign(m_gids_num_queues * cq_ring_depth, ~0ULL);
  m_gids_cq_release_cid_mark.assign(m_gids_num_queues * cq_ring_depth, 0);
  m_gids_sq_phase.assign(m_gids_num_queues, true);
  m_gids_cq_phase.assign(m_gids_num_queues, true);
  init_gids_global_queue_state();
  m_gids_storage_issue_queue_selections.assign(m_gids_num_queues, 0);
  m_gids_direct_io_queue_selections.assign(m_gids_num_queues, 0);
  // Request-level histogram bounded to 64 queues so QP1024 configs keep the
  // statistics line readable; queues past the bound are not counted here.
  m_gids_queue_requests_by_queue.assign(std::min(m_gids_num_queues, 64U), 0);
  // One bucket per controller BaM's `% n_ctrls` can name.
  m_gids_bam_ctrl_round_robin_selections.assign(gids_bam_ctrl_count(), 0);
  m_gids_direct_io_pending_by_queue.assign(m_gids_num_queues, 0);
  m_gids_direct_io_pending_by_worker.assign(
      m_gids_swarmio_num_service_units *
          m_gids_swarmio_workers_per_service_unit,
      0);
  unsigned num_sms = m_gpu ? m_gpu->get_config().num_shader() : 1;
  if (num_sms == 0) num_sms = 1;
  if (m_partition_id == 0 ||
      s_gids_micro_op_sm_next_ready.size() != num_sms) {
    s_gids_micro_op_sm_next_ready.assign(num_sms, 0);
    s_gids_micro_op_warp_next_ready.clear();
    s_gids_micro_op_warp_last_kind.clear();
    s_gids_replay_ldst_sm_cycle.assign(num_sms, 0);
    s_gids_replay_ldst_sm_slots_used.assign(num_sms, 0);
    s_gids_replay_ldst_warp_next_ready.clear();
    s_gids_control_warp_next_dispatch.clear();
    s_gids_pcie_fabric_next_ready.clear();
    s_gids_pcie_fabric_busy_intervals.clear();
    s_gids_storage_sched_next_ready.assign(m_gids_storage_sched_instances, 0);
    s_gids_storage_next_sched_instance = 0;
    s_gids_direct_io_queue_ticket = 0;
    s_gids_direct_io_controller_ticket = 0;
    s_gids_direct_io_controller_queue_tickets.assign(m_gids_active_ssds, 0);
    s_gids_global_sq_total_occupancy = 0;
    s_gids_global_cq_total_occupancy = 0;
    s_gids_global_cid_total_occupancy = 0;
    s_gids_global_sq_occupancy_max = 0;
    s_gids_global_cq_occupancy_max = 0;
    s_gids_global_cid_occupancy_max = 0;
    s_gids_global_sq_total_occupancy_max = 0;
    s_gids_global_cq_total_occupancy_max = 0;
    s_gids_global_cid_total_occupancy_max = 0;
  } else if (s_gids_storage_sched_next_ready.size() !=
             m_gids_storage_sched_instances) {
    s_gids_storage_sched_next_ready.assign(m_gids_storage_sched_instances, 0);
    s_gids_storage_next_sched_instance = 0;
  }
  if (s_gids_direct_io_controller_queue_tickets.size() <
      m_gids_active_ssds) {
    s_gids_direct_io_controller_queue_tickets.resize(m_gids_active_ssds, 0);
  }

  const char *backend = getenv("GIDS_BACKEND");
  if (backend && (strcmp(backend, "fixed") == 0 ||
                  strcmp(backend, "fixed_latency") == 0)) {
    printf("GIDS fixed-latency backend enabled: partition=%u latency=%u "
           "queue_limit=%u\n",
           m_partition_id, m_fixed_latency, m_queue_limit);
  } else {
    m_backend_kind = BACKEND_ACCELSIM_NATIVE;
    printf("GIDS AccelSim-native sidecar enabled: partition=%u "
           "queue_limit=%u dram_latency=%u\n",
           m_partition_id, m_queue_limit, m_config->dram_latency);
  }
  if (m_gids_enabled && m_backend_kind != BACKEND_ACCELSIM_NATIVE) {
    printf("GIDS_ENABLE requires GIDS_BACKEND=native or accelsim so "
           "non-storage-window GPU memory uses the normal AccelSim "
           "L2->dram_t path. Use the standalone fixed backend only with "
           "GIDS_ENABLE=0.\n");
    abort();
  }
  const char *storage_backend_model =
      env_str("GIDS_STORAGE_BACKEND_MODEL", "swarmio_artifact");
  if (strcmp(storage_backend_model, "target_ssd_envelope") == 0 ||
      strcmp(storage_backend_model, "target") == 0 ||
      strcmp(storage_backend_model, "ssd") == 0 ||
      strcmp(storage_backend_model, "TARGET_SSD_ENVELOPE") == 0) {
    m_gids_storage_backend_model = GIDS_STORAGE_TARGET_SSD_ENVELOPE;
  } else if (strcmp(storage_backend_model, "swarmio_artifact") == 0 ||
             strcmp(storage_backend_model, "swarmio") == 0 ||
             strcmp(storage_backend_model, "SWARMIO_ARTIFACT") == 0) {
    m_gids_storage_backend_model = GIDS_STORAGE_SWARMIO_ARTIFACT;
  } else {
    printf("GIDS_STORAGE_BACKEND_MODEL=%s is not supported; use "
           "target_ssd_envelope or swarmio_artifact\n",
           storage_backend_model);
    abort();
  }
  if (m_gids_storage_device_model != "per_device" &&
      m_gids_storage_device_model != "PER_DEVICE" &&
      m_gids_storage_device_model != "legacy_global" &&
      m_gids_storage_device_model != "LEGACY_GLOBAL") {
    printf("GIDS_STORAGE_DEVICE_MODEL=%s is not supported; use "
           "per_device or legacy_global\n",
           m_gids_storage_device_model.c_str());
    abort();
  }
  if (m_gids_storage_controllers_per_ssd == 0) {
    printf("GIDS_STORAGE_CONTROLLERS_PER_SSD must be greater than zero\n");
    abort();
  }
  if (m_gids_enabled && env_str("GIDS_STORAGE_PROFILE_ID", "")[0] &&
      !gids_storage_uses_per_device_model()) {
    fprintf(stderr, "GIDS named storage profiles require "
                    "target_ssd_envelope/per_device\n");
    abort();
  }
  if (m_gids_storage_read_tail_probability_ppm > 1000000 ||
      m_gids_storage_write_tail_probability_ppm > 1000000) {
    printf("GIDS storage tail probability must be <= 1000000 ppm\n");
    abort();
  }
  if (m_partition_id == 0) {
    g_gids_ssd_array.reset();
    g_gids_storage_service.reset();
    s_gids_storage_service_parked.clear();
    if (g_gids_storage_trace_record) {
      fclose(g_gids_storage_trace_record);
      g_gids_storage_trace_record = NULL;
    }
  }
  if (m_gids_enabled &&
      m_gids_storage_service_kind != GIDS_STORAGE_SERVICE_LEGACY &&
      !gids_storage_uses_per_device_model()) {
    fprintf(stderr,
            "GIDS_STORAGE_SERVICE=%s requires "
            "GIDS_STORAGE_BACKEND_MODEL=target_ssd_envelope with "
            "GIDS_STORAGE_DEVICE_MODEL=per_device (the storage service fronts "
            "the per-device SSD array only)\n",
            storage_service_name());
    abort();
  }
  if (m_gids_enabled && gids_storage_uses_per_device_model()) {
    init_gids_ssd_array_model();
  }
  const char *dram_cache_path = env_str("GIDS_DRAM_CACHE_PATH", "native");
  if (strcmp(dram_cache_path, "native") == 0 ||
      strcmp(dram_cache_path, "accelsim") == 0 ||
      strcmp(dram_cache_path, "NATIVE") == 0 ||
      strcmp(dram_cache_path, "ACCELSIM") == 0 ||
      strcmp(dram_cache_path, "hbm") == 0 ||
      strcmp(dram_cache_path, "HBM") == 0) {
    if (m_backend_kind != BACKEND_ACCELSIM_NATIVE) {
      printf("GIDS_DRAM_CACHE_PATH=native requires "
             "GIDS_BACKEND=native or accelsim\n");
      abort();
    }
    m_gids_dram_cache_path = GIDS_DRAM_CACHE_NATIVE;
  }
  const char *control_path = env_str("GIDS_CONTROL_PATH", "native");
  if (strcmp(control_path, "native") == 0 ||
      strcmp(control_path, "accelsim") == 0 ||
      strcmp(control_path, "NATIVE") == 0 ||
      strcmp(control_path, "ACCELSIM") == 0 ||
      strcmp(control_path, "hbm") == 0 ||
      strcmp(control_path, "HBM") == 0) {
    if (m_backend_kind != BACKEND_ACCELSIM_NATIVE) {
      printf("GIDS_CONTROL_PATH=native requires "
             "GIDS_BACKEND=native or accelsim\n");
      abort();
    }
    m_gids_control_path = GIDS_CONTROL_NATIVE;
  }
  const char *control_addr_layout =
      env_str("GIDS_CONTROL_ADDR_LAYOUT", "bam_buffered");
  if (strcmp(control_addr_layout, "bam_buffered") == 0 ||
      strcmp(control_addr_layout, "bam_allocated") == 0 ||
      strcmp(control_addr_layout, "BAM_BUFFERED") == 0) {
    m_gids_control_addr_layout = GIDS_CONTROL_ADDR_BAM_BUFFERED;
  } else if (strcmp(control_addr_layout, "bam_contiguous") == 0 ||
      strcmp(control_addr_layout, "bam") == 0 ||
      strcmp(control_addr_layout, "contiguous") == 0 ||
      strcmp(control_addr_layout, "BAM_CONTIGUOUS") == 0) {
    m_gids_control_addr_layout = GIDS_CONTROL_ADDR_BAM_CONTIGUOUS;
  } else if (strcmp(control_addr_layout, "legacy_partition_stride") == 0 ||
             strcmp(control_addr_layout, "legacy") == 0 ||
             strcmp(control_addr_layout, "partition_stride") == 0 ||
             strcmp(control_addr_layout, "LEGACY_PARTITION_STRIDE") == 0) {
    m_gids_control_addr_layout = GIDS_CONTROL_ADDR_LEGACY_PARTITION_STRIDE;
  } else {
    printf("GIDS_CONTROL_ADDR_LAYOUT=%s is not supported; use "
           "bam_buffered, bam_contiguous, or legacy_partition_stride\n",
           control_addr_layout);
    abort();
  }
  const char *replay_hierarchy = env_str("GIDS_CACHE_REPLAY_HIERARCHY", "sidecar");
  const char *control_hierarchy = env_str("GIDS_CONTROL_HIERARCHY", "sidecar");
  if (strcmp(control_hierarchy, "native_l2_icnt") == 0) {
    m_gids_native_l2_control = true;
  } else if (strcmp(control_hierarchy, "sidecar") != 0) {
    fprintf(stderr, "Unsupported GIDS_CONTROL_HIERARCHY=%s; use sidecar or native_l2_icnt\n",
            control_hierarchy);
    abort();
  }
  if (strcmp(replay_hierarchy, "native_l2_icnt") == 0) {
    m_gids_native_l2_replay = true;
  } else if (strcmp(replay_hierarchy, "sidecar") != 0) {
    fprintf(stderr, "Unsupported GIDS_CACHE_REPLAY_HIERARCHY=%s\n", replay_hierarchy);
    abort();
  }
  if (native_child_path() != NATIVE_CHILD_CLUSTER_ICNT &&
      (!m_gids_native_l2_replay || !m_gids_native_l2_control)) {
    fprintf(stderr,
            "GIDS_NATIVE_CHILD_PATH=%s routes the native_l2_icnt children "
            "through the SMs; set GIDS_CACHE_REPLAY_HIERARCHY=native_l2_icnt "
            "and GIDS_CONTROL_HIERARCHY=native_l2_icnt\n",
            native_child_path_name());
    abort();
  }
  // Default policy follows the storage API mode so legacy evidence rows keep
  // reproducing: legacy range_all diverted every global atomic before the
  // guard existed (count_only), while nothing under the typed API depends on
  // storage atomics (abort).  An explicit env value always wins.
  const char *storage_atomic_policy_default =
      m_gids_storage_api_explicit ? "abort" : "count_only";
  const char *storage_atomic_policy_env = getenv("GIDS_STORAGE_ATOMIC_POLICY");
  // Same unset/empty rule as env_str().
  m_gids_storage_atomic_policy_from_env =
      storage_atomic_policy_env && storage_atomic_policy_env[0];
  const char *storage_atomic_policy = m_gids_storage_atomic_policy_from_env
                                          ? storage_atomic_policy_env
                                          : storage_atomic_policy_default;
  if (strcmp(storage_atomic_policy, "count_only") == 0) {
    m_gids_storage_atomic_policy = GIDS_STORAGE_ATOMIC_COUNT_ONLY;
  } else if (strcmp(storage_atomic_policy, "abort") == 0) {
    m_gids_storage_atomic_policy = GIDS_STORAGE_ATOMIC_ABORT;
  } else {
    fprintf(stderr,
            "Unsupported GIDS_STORAGE_ATOMIC_POLICY=%s; use abort or "
            "count_only\n",
            storage_atomic_policy);
    abort();
  }
  if (m_gids_enabled &&
      m_gids_storage_atomic_policy == GIDS_STORAGE_ATOMIC_COUNT_ONLY) {
    // One backend exists per memory partition; warn once per process.
    static bool warned_count_only = false;
    if (!warned_count_only) {
      warned_count_only = true;
      fprintf(stderr,
              "GIDS: storage atomics are counted, not modeled "
              "(GIDS_STORAGE_ATOMIC_POLICY=count_only); under "
              "GIDS_CACHE_REPLAY_HIERARCHY=native_l2_icnt their RMW result is "
              "dropped - results are not functionally valid for kernels that "
              "atomically update storage-backed data\n");
      fflush(stderr);
    }
  }
  m_gids_control_shared_addresses = env_bool("GIDS_CONTROL_SHARED_ADDRESSES", false);
  m_gids_metadata_atomic_serialization = env_bool("GIDS_METADATA_ATOMIC_SERIALIZATION", false);
  m_gids_metadata_atomic_unit_cycles = env_u32("GIDS_METADATA_ATOMIC_UNIT_CYCLES", 0);
  if (m_gids_metadata_atomic_unit_cycles && !m_gids_metadata_atomic_serialization) {
    fprintf(stderr,
            "GIDS_METADATA_ATOMIC_UNIT_CYCLES=%u requires GIDS_METADATA_ATOMIC_SERIALIZATION=1 "
            "(the atomic unit shortens the RMW gate hold; without the gate there is nothing to shorten)\n",
            m_gids_metadata_atomic_unit_cycles);
    abort();
  }
  // GIDS_METADATA_ATOMIC_GATE_BYTES: the exclusion domain of the RMW gate.
  // 0 (historical) keys the gate by the exact word address; a power of two
  // (32 = one L2 sector, 128 = one line) keys it by the aligned block, so
  // same-block RMWs on different words (BaM's adjacent hit_cnt / access_cnt
  // statistics words, four neighbouring page-state words) serialize like they
  // do in an L2 slice's atomic unit.
  m_gids_metadata_atomic_gate_bytes = env_u32("GIDS_METADATA_ATOMIC_GATE_BYTES", 0);
  if (m_gids_metadata_atomic_gate_bytes &&
      (m_gids_metadata_atomic_gate_bytes & (m_gids_metadata_atomic_gate_bytes - 1))) {
    fprintf(stderr,
            "GIDS_METADATA_ATOMIC_GATE_BYTES=%u must be 0 (exact word) or a power of two\n",
            m_gids_metadata_atomic_gate_bytes);
    abort();
  }
  if (m_gids_metadata_atomic_gate_bytes && !m_gids_metadata_atomic_serialization) {
    fprintf(stderr,
            "GIDS_METADATA_ATOMIC_GATE_BYTES=%u requires GIDS_METADATA_ATOMIC_SERIALIZATION=1\n",
            m_gids_metadata_atomic_gate_bytes);
    abort();
  }
  const char *atomic_unit_handoff = env_str("GIDS_METADATA_ATOMIC_UNIT_HANDOFF", "partition");
  if (strcmp(atomic_unit_handoff, "fifo") == 0) {
    m_gids_metadata_atomic_unit_fifo = true;
  } else if (strcmp(atomic_unit_handoff, "partition") != 0) {
    fprintf(stderr,
            "Unsupported GIDS_METADATA_ATOMIC_UNIT_HANDOFF=%s (partition | fifo)\n",
            atomic_unit_handoff);
    abort();
  }
  if (m_gids_metadata_atomic_unit_fifo && !m_gids_metadata_atomic_serialization) {
    fprintf(stderr,
            "GIDS_METADATA_ATOMIC_UNIT_HANDOFF=fifo requires GIDS_METADATA_ATOMIC_SERIALIZATION=1\n");
    abort();
  }
  m_gids_metadata_atomic_single_phase = env_bool("GIDS_METADATA_ATOMIC_SINGLE_PHASE", false);
  if (m_gids_metadata_atomic_single_phase && !m_gids_metadata_atomic_serialization) {
    fprintf(stderr,
            "GIDS_METADATA_ATOMIC_SINGLE_PHASE=1 requires GIDS_METADATA_ATOMIC_SERIALIZATION=1 "
            "(without the gate an atomic control word is already one write chunk)\n");
    abort();
  }
  m_gids_metadata_atomic_traffic = env_str("GIDS_METADATA_ATOMIC_TRAFFIC", "legacy");
  if (m_gids_metadata_atomic_traffic != "legacy" &&
      m_gids_metadata_atomic_traffic != "read_write" &&
      m_gids_metadata_atomic_traffic != "single") {
    fprintf(stderr, "Unsupported GIDS_METADATA_ATOMIC_TRAFFIC; use legacy, read_write or single\n");
    abort();
  }
  if (m_gids_metadata_atomic_traffic != "legacy" && m_gids_metadata_atomic_single_phase) {
    fprintf(stderr, "Explicit GIDS_METADATA_ATOMIC_TRAFFIC conflicts with GIDS_METADATA_ATOMIC_SINGLE_PHASE=1\n");
    abort();
  }
  m_gids_metadata_atomic_two_phase =
      m_gids_metadata_atomic_traffic == "read_write" ||
      (m_gids_metadata_atomic_traffic == "legacy" &&
       m_gids_metadata_atomic_serialization && !m_gids_metadata_atomic_single_phase);
  if (m_gids_metadata_atomic_two_phase && !gids_control_uses_native()) {
    fprintf(stderr, "GIDS read_write atomic traffic requires native control\n");
    abort();
  }
  const char *dma_visibility = env_str("GIDS_DMA_VISIBILITY", "legacy_post_cq");
  if (strcmp(dma_visibility, "data_before_cq") == 0) {
    m_gids_dma_before_cq = true;
  } else if (strcmp(dma_visibility, "legacy_post_cq") != 0) {
    fprintf(stderr, "Unsupported GIDS_DMA_VISIBILITY=%s\n", dma_visibility);
    abort();
  }
  if ((m_gids_native_l2_replay || m_gids_dma_before_cq) &&
      (!gids_dram_cache_uses_native() || !pre_l2_intercept_enabled() ||
       m_gids_completion_path != "cache_slot_replay")) {
    fprintf(stderr, "GIDS v2 replay/DMA requires native cache, pre_l2_pseudo_op interception and cache_slot_replay completion\n");
    abort();
  }
  if (m_gids_metadata_atomic_serialization &&
      (!gids_control_uses_native() || !m_gids_control_shared_addresses)) {
    fprintf(stderr, "GIDS metadata atomic serialization requires native control and shared addresses\n");
    abort();
  }
  if (m_gids_dma_before_cq && m_gids_bam_io_consistency_second_read) {
    fprintf(stderr, "GIDS data_before_cq plus physical second-read ordering is not validated; use separate legacy second-read experiments\n");
    abort();
  }
  if (m_gids_dma_before_cq && !gids_control_uses_native()) {
    fprintf(stderr, "GIDS data_before_cq requires native control for the CQ visibility dependency\n");
    abort();
  }
  if (m_gids_native_l2_replay) {
    m_memory_partition_unit->validate_gids_native_replay_configuration();
    if (m_gids_cache_page_size % 128 || m_gids_dram_cache_base % 128) {
      fprintf(stderr, "GIDS native_l2_icnt requires 128-byte-aligned cache base and page size\n");
      abort();
    }
    m_gids_native_replay_config_validated = true;
  }
  m_gids_control_layout_reserve_depth = env_u32("GIDS_CONTROL_LAYOUT_RESERVE_DEPTH", 0);
  try {
    gids::v2::control_layout_depth(m_gids_sq_depth, m_gids_control_layout_reserve_depth);
    gids::v2::control_layout_depth(m_gids_cq_depth, m_gids_control_layout_reserve_depth);
    gids::v2::control_layout_depth(m_gids_cid_count, m_gids_control_layout_reserve_depth);
  } catch (const std::invalid_argument &error) {
    fprintf(stderr, "GIDS_CONTROL_LAYOUT_RESERVE_DEPTH: %s\n", error.what());
    abort();
  }
  if (m_gids_control_layout_reserve_depth &&
      m_gids_control_addr_layout == GIDS_CONTROL_ADDR_LEGACY_PARTITION_STRIDE) {
    fprintf(stderr, "GIDS reserved control layout requires bam_buffered or bam_contiguous\n");
    abort();
  }
  if (m_gids_control_shared_addresses &&
      m_gids_control_addr_layout == GIDS_CONTROL_ADDR_LEGACY_PARTITION_STRIDE) {
    fprintf(stderr, "GIDS shared addresses reject partition-private legacy layout\n");
    abort();
  }
  // Every control-layout parameter is known from here on.
  if (region_placement_heap()) place_gids_region_in_heap();
  m_gids_control_response_wakeup = env_bool("GIDS_CONTROL_RESPONSE_WAKEUP", false);
  if (m_partition_id == 0) {
    g_gids_metadata_atomic_gate.reset();
    g_gids_response_addresses.reset();
  }
  if (gids_control_uses_native() && gids_dram_cache_uses_native()) {
    if (m_gids_hit_latency != 0 || m_gids_miss_issue_latency != 0 ||
        m_gids_busy_wait_latency != 0 || m_gids_fill_latency != 0 ||
        m_gids_metadata_latency != 0 ||
        m_gids_metadata_bw_bytes_per_cycle != 0 ||
        m_gids_logical_access_latency != 0 ||
        m_gids_logical_access_bw_bytes_per_cycle != 0 ||
        m_gids_dram_cache_latency != 0 ||
        m_gids_dram_cache_bw_bytes_per_cycle != 0 ||
        m_gids_control_latency != 0 ||
        m_gids_control_bw_bytes_per_cycle != 0) {
      printf("GIDS native mode rejects additive timing knobs. Use native "
             "metadata/control/HBM traffic, SQ/CQ protocol, and SwarmIO "
             "service timing instead.\n");
      abort();
    }
  }
  if (m_gids_native_l2_control) {
    if (!gids_control_uses_native()) {
      fprintf(stderr, "GIDS_CONTROL_HIERARCHY=native_l2_icnt requires GIDS_CONTROL_PATH=native\n");
      abort();
    }
    if (m_gids_control_native_req_bytes == 0 || m_gids_control_native_req_bytes > 32 ||
        32 % m_gids_control_native_req_bytes != 0) {
      fprintf(stderr, "GIDS_CONTROL_HIERARCHY=native_l2_icnt requires control chunks of at most one "
                      "32-byte sector (GIDS_CONTROL_NATIVE_REQ_BYTES=%u)\n",
              m_gids_control_native_req_bytes);
      abort();
    }
  }
  if (m_gids_intercept_path != "l2_miss" &&
      m_gids_intercept_path != "pre_l2_pseudo_op") {
    printf("GIDS_INTERCEPT_PATH=%s is not supported; use l2_miss or "
           "pre_l2_pseudo_op\n",
           m_gids_intercept_path.c_str());
    abort();
  }
  if (m_gids_completion_path != "original_mem_fetch" &&
      m_gids_completion_path != "cache_slot_replay") {
    printf("GIDS_COMPLETION_PATH=%s is not supported; use "
           "original_mem_fetch or cache_slot_replay\n",
           m_gids_completion_path.c_str());
    abort();
  }
  if (m_gids_micro_op_stream_policy != "unified" &&
      m_gids_micro_op_stream_policy != "split_replay" &&
      m_gids_micro_op_stream_policy != "async_replay") {
    printf("GIDS_MICRO_OP_STREAM_POLICY=%s is not supported; use unified, "
           "split_replay, or async_replay\n",
           m_gids_micro_op_stream_policy.c_str());
    abort();
  }
  if (m_gids_intercept_path == "pre_l2_pseudo_op") {
    printf("GIDS_DIAG partition=%u pre_l2_pseudo_op is enabled in "
           "shader memory stage: storage-window global accesses are diverted "
           "before normal L1/L2 miss handling when the native sidecar backend "
           "is active.\n",
           m_partition_id);
  }
  if (m_gids_completion_path == "cache_slot_replay") {
    printf("GIDS_DIAG partition=%u cache_slot_replay is enabled in "
           "replay-gated mode: cache-slot target addresses are accessed "
           "through native HBM events before the shader completion token is "
           "released.\n",
           m_partition_id);
  }
  const char *replacement_policy = env_str("GIDS_CACHE_REPLACEMENT", "clock");
  if (strcmp(replacement_policy, "lru") == 0 ||
      strcmp(replacement_policy, "LRU") == 0 ||
      strcmp(replacement_policy, "oldest") == 0 ||
      strcmp(replacement_policy, "OLDEST") == 0) {
    m_gids_cache_replacement_policy = GIDS_CACHE_REPLACE_LRU;
  } else {
    m_gids_cache_replacement_policy = GIDS_CACHE_REPLACE_CLOCK;
  }
  if (m_gids_enabled) {
    reload_gids_storage_windows_if_needed();
    printf("GIDS control host optimization: enabled=%u partition=%u\n",
           m_gids_control_host_optimization ? 1 : 0, m_partition_id);
    printf("GIDS backend enabled: partition=%u base=0x%llx size=%s "
           "window_file=%s window_fallback=%s window_count=%zu "
           "window_bytes=%llu cache_prepopulate_windows=%u "
           "page=%llu block=%llu cache_pages=%llu queues=%u qdepth=%u "
           "active_ssds=%u qps_per_ssd=%u storage_pages_per_ssd=%llu "
           "storage_queue_mapping=%s storage_data_mapping=%s "
           "storage_latency=%llu target_miops=%.6f target_partitions=%u "
           "effective_target_miops=%.6f target_unit=%llu "
           "storage_model=%s sched_instances=%u "
           "swarmio_io_unit=%llu service_units=%u workers_per_su=%u "
           "worker_q=%u commit_q=%u max_fetch=%u dma_batch=%u dma_descs=%u "
           "worker_dma_issue=%llu commit_cycles=%llu agg=%u "
           "dsa_peak_miops=%.6f service_units_per_dsa=%u "
           "sustained_eff=%.6f nonagg_cap_miops=%.6f "
           "sq_depth=%u cq_depth=%u cid_count=%u sq_db=%llu cq_db=%llu "
           "cq_poll=%llu cq_scan_depth=%u "
           "pcie_bpc=%llu pcie_base=%llu pcie_g2d_lanes=%u "
           "pcie_d2g_lanes=%u pcie_mmio_lanes=%u "
           "metadata_bytes=%llu "
           "control_path=%s control_base=0x%llx "
           "control_addr_layout=%s "
           "control_qdepth=%u control_native_req=%u "
           "control_buffer_alignment=%u "
           "sq_entry_bytes=%llu cq_entry_bytes=%llu doorbell_bytes=%llu "
           "bam_prp_entry_bytes=%llu bam_prp2=%u "
           "bam_cmd_header_bytes=%llu bam_cmd_data_ptr_bytes=%llu "
           "bam_cmd_rw_blks_bytes=%llu bam_second_read=%u "
           "replacement=%s "
           "logical_unit=%llu "
           "dram_cache_qdepth=%u dram_cache_path=%s "
           "dram_cache_base=0x%llx dram_cache_native_req=%u "
           "intercept_path=%s completion_path=%s "
           "micro_op_stream_policy=%s "
           "write_allocate=%u direct_io=%u direct_io_early_release=%u "
           "direct_io_async_depth=%u direct_io_producer_commands=%u "
           "direct_io_producer_residency=%u "
           "direct_io_batch_poll=%u direct_io_eager_sq=%u "
           "direct_io_poll_group_policy=%s "
           "direct_io_queue_policy=%s direct_io_drain_mode=%s "
           "poll_async_explicit_stages=%u direct_io_request_bytes=%llu\n",
           m_partition_id, m_gids_storage_base,
           m_gids_range_all ? "all" : "bounded",
           m_gids_storage_window_file.empty()
               ? "none"
               : m_gids_storage_window_file.c_str(),
           m_gids_storage_window_fallback_legacy ? "legacy" : "none",
           m_gids_storage_windows.size(), m_gids_storage_window_bytes,
           m_gids_cache_prepopulate_windows ? 1 : 0,
           m_gids_cache_page_size,
           m_gids_storage_block_size, m_gids_cache_pages, m_gids_num_queues,
           m_gids_storage_queue_depth,
           m_gids_active_ssds, m_gids_queue_pairs_per_ssd,
           m_gids_storage_pages_per_ssd,
           m_gids_storage_queue_mapping.c_str(),
           m_gids_storage_data_mapping.c_str(),
           m_gids_storage_latency,
           m_gids_storage_target_miops,
           m_gids_storage_target_partitions,
           gids_storage_effective_target_miops(),
           m_gids_storage_target_unit_bytes,
           m_gids_storage_backend_model == GIDS_STORAGE_SWARMIO_ARTIFACT
               ? "swarmio_artifact"
               : "target_ssd_envelope",
           m_gids_storage_sched_instances,
           m_gids_swarmio_io_unit_bytes,
           m_gids_swarmio_num_service_units,
           m_gids_swarmio_workers_per_service_unit,
           m_gids_swarmio_worker_queue_size,
           m_gids_swarmio_commit_queue_size,
           m_gids_swarmio_max_fetch_sqes,
           m_gids_swarmio_dma_batch_size,
           m_gids_swarmio_dma_descs_per_worker,
           m_gids_swarmio_worker_dma_issue_cycles,
           m_gids_swarmio_commit_cycles,
           m_gids_swarmio_aggregated_timing ? 1 : 0,
           m_gids_swarmio_dsa_peak_miops,
           m_gids_swarmio_service_units_per_dsa,
           m_gids_swarmio_sustained_efficiency,
           m_gids_swarmio_nonagg_timing_cap_miops,
           m_gids_sq_depth, m_gids_cq_depth, m_gids_cid_count,
           m_gids_sq_doorbell_cycles, m_gids_cq_doorbell_cycles,
           m_gids_cq_poll_cycles, m_gids_cq_scan_depth,
           m_gids_pcie_fabric_bytes_per_cycle,
           m_gids_pcie_fabric_base_cycles,
           m_gids_pcie_fabric_g2d_lanes,
           m_gids_pcie_fabric_d2g_lanes,
           m_gids_pcie_fabric_mmio_lanes,
           m_gids_metadata_bytes,
           gids_control_uses_native() ? "native" : "local",
           m_gids_control_base,
           gids_control_addr_layout_name(),
           m_gids_control_queue_depth,
           m_gids_control_native_req_bytes,
           m_gids_control_buffer_alignment,
           m_gids_sq_entry_bytes,
           m_gids_cq_entry_bytes,
           m_gids_doorbell_bytes,
           m_gids_bam_prp_entry_bytes,
           m_gids_bam_prp2_enabled ? 1 : 0,
           m_gids_bam_cmd_header_bytes,
           m_gids_bam_cmd_data_ptr_bytes,
           m_gids_bam_cmd_rw_blks_bytes,
           m_gids_bam_io_consistency_second_read ? 1 : 0,
           m_gids_cache_replacement_policy == GIDS_CACHE_REPLACE_CLOCK
               ? "clock"
               : "lru",
           m_gids_logical_access_unit_bytes,
           m_gids_dram_cache_queue_depth,
           gids_dram_cache_uses_native() ? "native" : "local",
           m_gids_dram_cache_base,
           m_gids_dram_cache_native_req_bytes,
           m_gids_intercept_path.c_str(),
           m_gids_completion_path.c_str(),
           m_gids_micro_op_stream_policy.c_str(),
           m_gids_write_allocate ? 1 : 0,
           m_gids_direct_io_mode ? 1 : 0,
           m_gids_direct_io_early_shader_release ? 1 : 0,
           m_gids_direct_io_async_depth,
           gids_direct_io_commands_per_producer(),
           m_gids_direct_io_producer_residency,
           m_gids_direct_io_batch_poll ? 1 : 0,
           m_gids_direct_io_eager_sq ? 1 : 0,
           m_gids_direct_io_poll_group_policy.c_str(),
           m_gids_direct_io_queue_policy.c_str(),
           m_gids_direct_io_drain_mode.c_str(),
           m_gids_poll_async_explicit_stages ? 1 : 0,
           m_gids_direct_io_request_bytes);
    if (m_partition_id == 0 && !gids_storage_uses_swarmio_artifact()) {
      printf("GIDS SSD array config: partition=%u scheduler=%s "
             "devices=%u controllers_per_ssd=%u controller_qdepth=%u "
             "read_latency=%llu write_latency=%llu "
             "shared_target_miops=%.6f "
             "read_target_miops=%.6f write_target_miops=%.6f "
             "read_miops_per_ssd=%.6f write_miops_per_ssd=%.6f "
             "shared_gbps=%.6f read_gbps=%.6f write_gbps=%.6f "
             "shared_gbps_per_ssd=%.6f "
             "read_gbps_per_ssd=%.6f write_gbps_per_ssd=%.6f "
             "read_jitter=%llu write_jitter=%llu "
             "read_tail_extra=%llu write_tail_extra=%llu "
             "read_tail_ppm=%u write_tail_ppm=%u tail_seed=%llu\n",
             m_partition_id, m_gids_storage_device_model.c_str(),
             m_gids_active_ssds, m_gids_storage_controllers_per_ssd,
             m_gids_storage_controller_queue_depth,
             m_gids_storage_read_latency, m_gids_storage_write_latency,
             gids_storage_effective_target_miops(),
             m_gids_storage_read_target_miops,
             m_gids_storage_write_target_miops,
             m_gids_storage_read_miops_per_ssd,
             m_gids_storage_write_miops_per_ssd,
             m_gids_storage_shared_bandwidth_gbps,
             m_gids_storage_read_bandwidth_gbps,
             m_gids_storage_write_bandwidth_gbps,
             m_gids_storage_shared_bandwidth_gbps_per_ssd,
             m_gids_storage_read_bandwidth_gbps_per_ssd,
             m_gids_storage_write_bandwidth_gbps_per_ssd,
             m_gids_storage_read_jitter_cycles,
             m_gids_storage_write_jitter_cycles,
             m_gids_storage_read_tail_extra_cycles,
             m_gids_storage_write_tail_extra_cycles,
             m_gids_storage_read_tail_probability_ppm,
             m_gids_storage_write_tail_probability_ppm,
             m_gids_storage_tail_seed);
    }
    // The simulator may subsequently spawn external commands that share
    // stdout (e.g. binary checksums). Flush complete configuration records
    // before that happens so buffered fragments cannot be interleaved with
    // child output and invalidate source-bound profile evidence.
    if (env_str("GIDS_STORAGE_PROFILE_ID", "")[0]) fflush(stdout);
  }
}

gids_backend_t::~gids_backend_t() {
  g_gids_response_addresses.erase_owner(this);
  for (std::map<unsigned long long, gids_storage_service_parked_t>::iterator
           it = s_gids_storage_service_parked.begin();
       it != s_gids_storage_service_parked.end();) {
    if (it->second.owner == this) {
      it = s_gids_storage_service_parked.erase(it);
    } else {
      ++it;
    }
  }
  if (m_partition_id == 0 && g_gids_storage_trace_record) {
    fclose(g_gids_storage_trace_record);
    g_gids_storage_trace_record = NULL;
  }
  m_gids_cq_release_ready_events.clear();
  m_gids_storage_write_completion_ready_events.clear();
  m_gids_cq_poll_ready_waiters.clear();
  m_gids_storage_issue_ready_events.clear();
  for (std::deque<gids_probe_event_t *>::iterator it =
           m_gids_probe_events.begin();
       it != m_gids_probe_events.end(); ++it) {
    delete *it;
  }
  for (std::list<gids_storage_issue_event_t *>::iterator it =
           m_gids_storage_issue_events.begin();
       it != m_gids_storage_issue_events.end(); ++it) {
    unregister_gids_storage_issue_worker_waiter(*it);
    delete *it;
  }
  for (std::deque<gids_fill_commit_event_t *>::iterator it =
           m_gids_fill_commit_events.begin();
       it != m_gids_fill_commit_events.end(); ++it) {
    delete *it;
  }
  for (std::list<gids_storage_write_completion_event_t *>::iterator it =
           m_gids_storage_write_completion_events.begin();
       it != m_gids_storage_write_completion_events.end(); ++it) {
    delete *it;
  }
  for (std::deque<gids_replay_completion_event_t *>::iterator it =
           m_gids_replay_completion_events.begin();
       it != m_gids_replay_completion_events.end(); ++it) {
    delete *it;
  }
  for (std::list<gids_cq_release_event_t *>::iterator it =
           m_gids_cq_releases.begin();
       it != m_gids_cq_releases.end(); ++it) {
    delete *it;
  }
  for (std::deque<gids_dram_cache_event_t *>::iterator it =
           m_gids_dram_cache_events.begin();
       it != m_gids_dram_cache_events.end(); ++it) {
    delete *it;
  }
  // Every live control event has exactly one creation-table entry, including
  // retained-ready objects that intentionally reside in no work queue.
  for (std::map<unsigned long long, gids_control_event_t *>::iterator it =
           m_gids_control_events_by_creation.begin();
       it != m_gids_control_events_by_creation.end(); ++it) {
    delete it->second;
  }
  delete m_returnq;
}

void gids_backend_t::init_gids_global_cache_state() {
  if (!s_gids_global_cache) {
    s_gids_global_cache = new gids_global_cache_state_t();
  }
  m_gids_global_cache = s_gids_global_cache;

  // Accel-Sim's Python/API modes can construct more than one simulator in the
  // same process.  Partition zero denotes the beginning of a new GPU instance;
  // reset the process-static shared state instead of leaking cache contents and
  // page tickets from the preceding run.
  if (!m_gids_global_cache->initialized || m_partition_id == 0) {
    m_gids_global_cache->initialized = true;
    m_gids_global_cache->owner_partition = m_partition_id;
    m_gids_global_cache->page_size = m_gids_cache_page_size;
    m_gids_global_cache->cache_pages = m_gids_cache_pages;
    m_gids_global_cache->dram_cache_base = m_gids_dram_cache_base;
    m_gids_global_cache->clock_hand = 0;
    m_gids_global_cache->page_ticket_next = 0;
    m_gids_global_cache->ctrl_counter_next = 0;
    m_gids_global_cache->prepopulate_done = false;
    m_gids_global_cache->metadata_resident_current = 0;
    m_gids_global_cache->metadata_resident_max = 0;
    m_gids_global_cache->metadata_resident_entry_cycles = 0;
    m_gids_global_cache->metadata_busy_current = 0;
    m_gids_global_cache->metadata_busy_max = 0;
    m_gids_global_cache->metadata_busy_entry_cycles = 0;
    m_gids_global_cache->cache.assign(
        static_cast<size_t>(m_gids_cache_pages), gids_cache_entry_t());
    m_gids_global_cache->tag_to_slot.clear();
    m_gids_global_cache->probe_groups.clear();
    m_gids_global_cache->page_pins.clear();
    m_gids_global_cache->pending_pin_releases.clear();
    m_gids_global_cache->pin_generation_next = 0;
    return;
  }

  if (m_gids_global_cache->page_size != m_gids_cache_page_size ||
      m_gids_global_cache->cache_pages != m_gids_cache_pages ||
      m_gids_global_cache->dram_cache_base != m_gids_dram_cache_base) {
    printf("GIDS global cache configuration mismatch: owner_partition=%u "
           "partition=%u owner_page=%llu page=%llu owner_pages=%llu "
           "pages=%llu owner_base=0x%llx base=0x%llx\n",
           m_gids_global_cache->owner_partition, m_partition_id,
           m_gids_global_cache->page_size, m_gids_cache_page_size,
           m_gids_global_cache->cache_pages, m_gids_cache_pages,
           m_gids_global_cache->dram_cache_base, m_gids_dram_cache_base);
    abort();
  }
}

void gids_backend_t::init_gids_global_queue_state() {
  if (!s_gids_global_queue) {
    s_gids_global_queue = new gids_global_queue_state_t();
  }

  // See init_gids_global_cache_state(): partition zero starts a fresh simulator
  // instance, so all process-static queue/protocol state must be reinitialized.
  bool reset = !s_gids_global_queue->initialized || m_partition_id == 0;
  if (reset) {
    gids_global_queue_state_t &qs = *s_gids_global_queue;
    unsigned sq_ring_depth = std::max(1U, m_gids_sq_depth);
    unsigned cq_ring_depth = std::max(1U, m_gids_cq_depth);
    qs.initialized = true;
    qs.owner_partition = m_partition_id;
    qs.num_queues = m_gids_num_queues;
    qs.sq_depth = m_gids_sq_depth;
    qs.cq_depth = m_gids_cq_depth;
    qs.cid_count = m_gids_cid_count;
    qs.storage_queue_depth = m_gids_storage_queue_depth;
    qs.swarmio_num_service_units = m_gids_swarmio_num_service_units;
    qs.swarmio_workers_per_service_unit =
        m_gids_swarmio_workers_per_service_unit;
    qs.swarmio_worker_queue_size = m_gids_swarmio_worker_queue_size;
    qs.swarmio_commit_queue_size = m_gids_swarmio_commit_queue_size;
    qs.sq_occupancy.assign(m_gids_num_queues, 0);
    qs.cq_occupancy.assign(m_gids_num_queues, 0);
    qs.cid_occupancy.assign(m_gids_num_queues, 0);
    qs.cid_ticket_next.assign(m_gids_num_queues, 0);
    qs.cid_locked.assign(
        m_gids_num_queues * std::max(1U, m_gids_cid_count), 0);
    qs.storage_inflight_by_queue.assign(m_gids_num_queues, 0);
    const unsigned swarmio_worker_count =
        m_gids_swarmio_num_service_units *
        m_gids_swarmio_workers_per_service_unit;
    qs.swarmio_worker_occupancy.assign(swarmio_worker_count, 0);
    qs.swarmio_commit_queue_releases.assign(
        m_gids_swarmio_num_service_units,
        std::deque<unsigned long long>());
    qs.swarmio_worker_next_ready.assign(swarmio_worker_count, 0);
    qs.swarmio_committer_next_ready.assign(
        m_gids_swarmio_num_service_units, 0);
    qs.storage_total_occupancy = 0;
    qs.storage_total_occupancy_max = 0;
    qs.storage_queue_occupancy_max = 0;
    qs.occupancy_last_account_cycle = now();
    qs.storage_occupancy_entry_cycles = 0;
    qs.sq_occupancy_entry_cycles = 0;
    qs.cq_occupancy_entry_cycles = 0;
    qs.cid_occupancy_entry_cycles = 0;
    qs.swarmio_worker_total_occupancy = 0;
    qs.swarmio_worker_total_occupancy_max = 0;
    qs.swarmio_worker_queue_occupancy_max = 0;
    qs.swarmio_commit_total_occupancy = 0;
    qs.swarmio_commit_total_occupancy_max = 0;
    qs.swarmio_commit_queue_occupancy_max = 0;
    qs.swarmio_commit_next_release_cycle = ~0ULL;
    qs.storage_request_table_current = 0;
    qs.storage_request_table_max = 0;
    qs.storage_request_table_entry_cycles = 0;
    qs.storage_dependency_request_cycles = 0;
    qs.storage_ldst_outstanding_current = 0;
    qs.storage_ldst_outstanding_max = 0;
    qs.storage_ldst_outstanding_entry_cycles = 0;
    qs.storage_warp_refcount.clear();
    qs.storage_warp_start_cycle.clear();
    qs.storage_retained_warp_max = 0;
    qs.storage_retained_warp_cycles = 0;
    qs.storage_cta_refcount.clear();
    qs.storage_cta_start_cycle.clear();
    qs.storage_cta_registers.clear();
    qs.storage_cta_shared_bytes.clear();
    qs.storage_retained_cta_max = 0;
    qs.storage_retained_cta_cycles = 0;
    qs.storage_retained_register_cycles = 0;
    qs.storage_retained_shared_byte_cycles = 0;
    qs.storage_scoreboard_refcount.clear();
    qs.storage_scoreboard_start_cycle.clear();
    qs.storage_scoreboard_entry_max = 0;
    qs.storage_scoreboard_entry_cycles = 0;
    qs.direct_io_pending_by_queue.assign(m_gids_num_queues, 0);
    qs.direct_io_pending_by_worker.assign(
        m_gids_swarmio_num_service_units *
            m_gids_swarmio_workers_per_service_unit,
        0);
    qs.sq_head.assign(m_gids_num_queues, 0);
    qs.sq_release_head.assign(m_gids_num_queues, 0);
    qs.sq_tail.assign(m_gids_num_queues, 0);
    qs.sq_last_doorbell.assign(m_gids_num_queues, 0);
    qs.sq_tail_release_next_ready.assign(m_gids_num_queues, 0);
    qs.sq_ticket_next.assign(m_gids_num_queues, 0);
    qs.sq_turn_counter.assign(m_gids_num_queues * sq_ring_depth, 0);
    qs.sq_ready_mark.assign(m_gids_num_queues * sq_ring_depth, 0);
    qs.sq_completion_mark.assign(m_gids_num_queues * sq_ring_depth, 0);
    qs.sq_completion_seq.assign(m_gids_num_queues * sq_ring_depth, ~0ULL);
    qs.sq_completion_head.assign(m_gids_num_queues, 0);
    qs.swarmio_sq_fetched_pos.assign(m_gids_num_queues, 0);
    qs.cq_head.assign(m_gids_num_queues, 0);
    qs.cq_consume_head.assign(m_gids_num_queues, 0);
    qs.cq_tail.assign(m_gids_num_queues, 0);
    qs.cq_last_doorbell.assign(m_gids_num_queues, 0);
    qs.cq_consume_mark.assign(m_gids_num_queues * cq_ring_depth, 0);
    qs.cq_consume_seq.assign(m_gids_num_queues * cq_ring_depth, ~0ULL);
    qs.cq_consume_sqhd.assign(m_gids_num_queues * cq_ring_depth, ~0ULL);
    qs.cq_consume_sqhd_max.assign(m_gids_num_queues, 0);
    qs.cq_visible_mark.assign(m_gids_num_queues * cq_ring_depth, 0);
    qs.cq_visible_seq.assign(m_gids_num_queues * cq_ring_depth, ~0ULL);
    qs.cq_release_cid_mark.assign(m_gids_num_queues * cq_ring_depth, 0);
    qs.cq_pos_lock_next_ready.assign(m_gids_num_queues * cq_ring_depth, 0);
    qs.cq_head_release_next_ready.assign(m_gids_num_queues, 0);
    qs.sq_phase.assign(m_gids_num_queues, true);
    qs.cq_phase.assign(m_gids_num_queues, true);
    s_gids_global_sq_total_occupancy = 0;
    s_gids_global_cq_total_occupancy = 0;
    s_gids_global_cid_total_occupancy = 0;
    s_gids_global_sq_occupancy_max = 0;
    s_gids_global_cq_occupancy_max = 0;
    s_gids_global_cid_occupancy_max = 0;
    s_gids_global_sq_total_occupancy_max = 0;
    s_gids_global_cq_total_occupancy_max = 0;
    s_gids_global_cid_total_occupancy_max = 0;
    s_gids_direct_io_resource_waiters.clear();
    s_gids_direct_io_worker_waiters.clear();
    s_gids_storage_issue_worker_waiters.clear();
    return;
  }

  if (s_gids_global_queue->num_queues != m_gids_num_queues ||
      s_gids_global_queue->sq_depth != m_gids_sq_depth ||
      s_gids_global_queue->cq_depth != m_gids_cq_depth ||
      s_gids_global_queue->cid_count != m_gids_cid_count ||
      s_gids_global_queue->storage_queue_depth !=
          m_gids_storage_queue_depth ||
      s_gids_global_queue->swarmio_num_service_units !=
          m_gids_swarmio_num_service_units ||
      s_gids_global_queue->swarmio_workers_per_service_unit !=
          m_gids_swarmio_workers_per_service_unit ||
      s_gids_global_queue->swarmio_worker_queue_size !=
          m_gids_swarmio_worker_queue_size ||
      s_gids_global_queue->swarmio_commit_queue_size !=
          m_gids_swarmio_commit_queue_size) {
    printf("GIDS global queue configuration mismatch: owner_partition=%u "
           "partition=%u owner_queues=%u queues=%u owner_sq=%u sq=%u "
           "owner_cq=%u cq=%u owner_cid=%u cid=%u "
           "owner_storage_qd=%u storage_qd=%u owner_su=%u su=%u "
           "owner_workers_per_su=%u workers_per_su=%u "
           "owner_worker_q=%u worker_q=%u owner_commit_q=%u commit_q=%u\n",
           s_gids_global_queue->owner_partition, m_partition_id,
           s_gids_global_queue->num_queues, m_gids_num_queues,
           s_gids_global_queue->sq_depth, m_gids_sq_depth,
           s_gids_global_queue->cq_depth, m_gids_cq_depth,
           s_gids_global_queue->cid_count, m_gids_cid_count,
           s_gids_global_queue->storage_queue_depth,
           m_gids_storage_queue_depth,
           s_gids_global_queue->swarmio_num_service_units,
           m_gids_swarmio_num_service_units,
           s_gids_global_queue->swarmio_workers_per_service_unit,
           m_gids_swarmio_workers_per_service_unit,
           s_gids_global_queue->swarmio_worker_queue_size,
           m_gids_swarmio_worker_queue_size,
           s_gids_global_queue->swarmio_commit_queue_size,
           m_gids_swarmio_commit_queue_size);
    abort();
  }
}

gids_backend_t::gids_global_queue_state_t &
gids_backend_t::gids_queue_state() {
  if (!s_gids_global_queue) init_gids_global_queue_state();
  return *s_gids_global_queue;
}

const gids_backend_t::gids_global_queue_state_t &
gids_backend_t::gids_queue_state() const {
  if (!s_gids_global_queue) {
    const_cast<gids_backend_t *>(this)->init_gids_global_queue_state();
  }
  return *s_gids_global_queue;
}

bool gids_backend_t::owns_gids_global_cache() const {
  return m_gids_global_cache &&
         m_gids_global_cache->owner_partition == m_partition_id;
}

std::vector<gids_backend_t::gids_cache_entry_t>
    &gids_backend_t::gids_cache_state() {
  return m_gids_global_cache ? m_gids_global_cache->cache : m_gids_cache;
}

const std::vector<gids_backend_t::gids_cache_entry_t>
    &gids_backend_t::gids_cache_state() const {
  return m_gids_global_cache ? m_gids_global_cache->cache : m_gids_cache;
}

std::map<unsigned long long, unsigned>
    &gids_backend_t::gids_tag_to_slot_state() {
  return m_gids_global_cache ? m_gids_global_cache->tag_to_slot
                             : m_gids_tag_to_slot;
}

const std::map<unsigned long long, unsigned>
    &gids_backend_t::gids_tag_to_slot_state() const {
  return m_gids_global_cache ? m_gids_global_cache->tag_to_slot
                             : m_gids_tag_to_slot;
}

unsigned &gids_backend_t::gids_clock_hand_state() {
  return m_gids_global_cache ? m_gids_global_cache->clock_hand
                             : m_gids_clock_hand;
}

unsigned long long gids_backend_t::next_gids_page_ticket() {
  if (m_gids_global_cache) {
    return ++m_gids_global_cache->page_ticket_next;
  }
  return ++m_gids_page_ticket_next;
}

void gids_backend_t::set_gids_page_state(gids_cache_entry_t *entry,
                                         gids_page_state_t state) {
  if (entry == NULL) return;
  if (m_gids_global_cache && entry->state != state) {
    gids_global_cache_state_t &cache_state = *m_gids_global_cache;
    const unsigned long long current_cycle = now();
    const unsigned long long elapsed =
        current_cycle >= entry->state_enter_cycle
            ? current_cycle - entry->state_enter_cycle
            : 0;
    const bool was_resident = entry->state != GIDS_PAGE_INVALID;
    const bool becomes_resident = state != GIDS_PAGE_INVALID;
    const bool was_busy = entry->state == GIDS_PAGE_BUSY;
    const bool becomes_busy = state == GIDS_PAGE_BUSY;
    if (was_resident) {
      cache_state.metadata_resident_entry_cycles += elapsed;
    }
    if (was_busy) cache_state.metadata_busy_entry_cycles += elapsed;
    if (!was_resident && becomes_resident) {
      cache_state.metadata_resident_current++;
      cache_state.metadata_resident_max =
          std::max(cache_state.metadata_resident_max,
                   cache_state.metadata_resident_current);
    } else if (was_resident && !becomes_resident) {
      if (cache_state.metadata_resident_current == 0) {
        fprintf(stderr, "GIDS cache metadata resident underflow\n");
        abort();
      }
      cache_state.metadata_resident_current--;
    }
    if (!was_busy && becomes_busy) {
      cache_state.metadata_busy_current++;
      cache_state.metadata_busy_max =
          std::max(cache_state.metadata_busy_max,
                   cache_state.metadata_busy_current);
    } else if (was_busy && !becomes_busy) {
      if (cache_state.metadata_busy_current == 0) {
        fprintf(stderr, "GIDS cache metadata busy underflow\n");
        abort();
      }
      cache_state.metadata_busy_current--;
    }
    entry->state_enter_cycle = current_cycle;
  }
  entry->state = state;
  entry->state_flags = 0;
  if (state == GIDS_PAGE_BUSY) {
    entry->state_flags |= GIDS_PAGE_FLAG_BUSY;
  } else if (state == GIDS_PAGE_VALID) {
    entry->state_flags |= GIDS_PAGE_FLAG_VALID;
  } else if (state == GIDS_PAGE_DIRTY) {
    entry->state_flags |= GIDS_PAGE_FLAG_VALID | GIDS_PAGE_FLAG_DIRTY;
  }
}

void gids_backend_t::acquire_gids_page_ref(unsigned slot) {
  std::vector<gids_cache_entry_t> &cache = gids_cache_state();
  if (slot >= cache.size()) return;
  cache[slot].refcount++;
  m_gids_cache_slot_ref_acquires++;
}

void gids_backend_t::release_gids_page_ref(unsigned slot) {
  std::vector<gids_cache_entry_t> &cache = gids_cache_state();
  if (slot >= cache.size()) return;
  if (cache[slot].refcount > 0) {
    cache[slot].refcount--;
    m_gids_cache_slot_ref_releases++;
  }
}

unsigned gids_backend_t::try_acquire_gids_probe_ref(
    unsigned long long storage_page) {
  std::vector<gids_cache_entry_t> &cache = gids_cache_state();
  const std::map<unsigned long long, unsigned> &tag_to_slot =
      gids_tag_to_slot_state();
  std::map<unsigned long long, unsigned>::const_iterator found =
      tag_to_slot.find(storage_page);
  if (found == tag_to_slot.end()) return ~0U;
  unsigned slot = found->second;
  if (slot >= cache.size()) return ~0U;
  gids_cache_entry_t &entry = cache[slot];
  if (entry.storage_page != storage_page) return ~0U;
  if (entry.state != GIDS_PAGE_VALID && entry.state != GIDS_PAGE_DIRTY) {
    return ~0U;
  }
  acquire_gids_page_ref(slot);
  return slot;
}

// Integer and boolean knobs fail loudly on a value that is not what it looks
// like ("64MiB", "1e6", "yess").  The historical parsers silently truncated
// or fell back to the default; the accepted spellings are unchanged.
unsigned gids_backend_t::env_u32(const char *name, unsigned default_value) {
  return static_cast<unsigned>(env_u64(name, default_value));
}

unsigned long long gids_backend_t::env_u64(
    const char *name, unsigned long long default_value) {
  const char *value = getenv(name);
  unsigned long long parsed = default_value;
  switch (gids::env::parse_u64(value, &parsed)) {
    case gids::env::U64_EMPTY:
      return default_value;
    case gids::env::U64_VALUE:
      return parsed;
    case gids::env::U64_INVALID:
      break;
  }
  fprintf(stderr,
          "GIDS: %s=%s is not an unsigned integer (decimal, 0x hex or leading-0 "
          "octal, no unit suffix)\n",
          name, value);
  abort();
}

bool gids_backend_t::env_bool(const char *name, bool default_value) {
  const char *value = getenv(name);
  switch (gids::env::parse_bool(value)) {
    case gids::env::BOOL_EMPTY:
      return default_value;
    case gids::env::BOOL_TRUE:
      return true;
    case gids::env::BOOL_FALSE:
      return false;
    case gids::env::BOOL_INVALID:
      break;
  }
  fprintf(stderr,
          "GIDS: %s=%s is not a boolean; use true/false, yes/no, on/off or 1/0 "
          "(any letter case)\n",
          name, value);
  abort();
}

double gids_backend_t::env_double(const char *name, double default_value) {
  const char *value = getenv(name);
  if (!value || !value[0]) return default_value;
  char *end = NULL;
  double parsed = strtod(value, &end);
  if (end == value) return default_value;
  return parsed;
}

const char *gids_backend_t::env_str(const char *name,
                                     const char *default_value) {
  const char *value = getenv(name);
  if (!value || !value[0]) return default_value;
  return value;
}

// One parse per process: the ldst_units read it at construction (before the
// first CUDA call constructs any backend) and the backend at its own
// construction, so the cores enforce exactly the value print() echoes.
unsigned gids_backend_t::sm_max_outstanding() {
  static const unsigned limit = env_u32("GIDS_SM_MAX_OUTSTANDING", 0);
  return limit;
}

// One parse per process for the same reason: the shader cores read the
// model at construction, the backend echoes it.  Strict like the other
// string knobs: anything but the two spellings aborts instead of running
// `future` silently.
bool gids_backend_t::storage_call_blocking() {
  static const bool blocking = [] {
    const char *value = env_str("GIDS_STORAGE_CALL_MODEL", "future");
    if (strcmp(value, "blocking") == 0) return true;
    if (strcmp(value, "future") == 0) return false;
    fprintf(stderr,
            "Unsupported GIDS_STORAGE_CALL_MODEL=%s; use future or blocking\n",
            value);
    abort();
  }();
  return blocking;
}

const char *gids_backend_t::storage_call_model_name() {
  return storage_call_blocking() ? "blocking" : "future";
}

// One parse per process: the shader cores, the partitions and gpgpu_sim (the
// VM region) all read it.
gids_backend_t::native_child_path_t gids_backend_t::native_child_path() {
  static const native_child_path_t path = [] {
    const char *value = env_str("GIDS_NATIVE_CHILD_PATH", "cluster_icnt");
    if (strcmp(value, "cluster_icnt") == 0) return NATIVE_CHILD_CLUSTER_ICNT;
    if (strcmp(value, "sm_tlb") == 0) return NATIVE_CHILD_SM_TLB;
    if (strcmp(value, "sm_ldst") == 0) return NATIVE_CHILD_SM_LDST;
    fprintf(stderr,
            "Unsupported GIDS_NATIVE_CHILD_PATH=%s; use cluster_icnt, sm_tlb "
            "or sm_ldst\n",
            value);
    abort();
  }();
  return path;
}

const char *gids_backend_t::native_child_path_name() {
  switch (native_child_path()) {
    case NATIVE_CHILD_SM_TLB: return "sm_tlb";
    case NATIVE_CHILD_SM_LDST: return "sm_ldst";
    default: return "cluster_icnt";
  }
}

bool gids_backend_t::region_placement_heap() {
  static const bool heap = [] {
    const char *value = env_str("GIDS_REGION_PLACEMENT", "fixed");
    if (strcmp(value, "fixed") == 0) return false;
    if (strcmp(value, "heap") == 0) return true;
    fprintf(stderr, "Unsupported GIDS_REGION_PLACEMENT=%s; use fixed or heap\n",
            value);
    abort();
  }();
  return heap;
}

unsigned long long gids_backend_t::gids_region_pa(unsigned long long addr) const {
  if (!region_placement_heap() || !m_gpu) return addr;
  return m_gpu->vm_device_physical(addr);
}

void gids_backend_t::place_gids_region_in_heap() {
  if (!m_gpu) {
    fprintf(stderr, "GIDS_REGION_PLACEMENT=heap needs the simulated GPU\n");
    abort();
  }
  // The region keeps the fixed layout relative to its start (cache slots, a
  // 1 MiB gap, control words), so its size is the fixed region's end.
  const unsigned long long cache_bytes =
      m_gids_cache_pages * m_gids_cache_page_size;
  const unsigned long long assigned_base = m_gids_dram_cache_base;
  m_gids_dram_cache_base = 0;
  m_gids_control_base = cache_bytes + 0x100000ULL;
  unsigned long long start = 0, end = 0;
  gids_modeled_hbm_region(&start, &end);
  const unsigned long long bytes = end - start;
  if (m_partition_id == 0) {
    // The partitions (and their backends) are built with the simulator,
    // before the program's first cudaMalloc, so the program's buffers --
    // the storage window included -- are allocated after this block and can
    // never cover it.  2 MiB alignment is a multiple of every translation
    // page size and of the 64 KiB pages BaM aligns its DMA buffers to.
    const unsigned long long align = 2ULL << 20;
    const unsigned long long raw =
        reinterpret_cast<unsigned long long>(m_gpu->gpu_malloc(bytes + align));
    g_gids_heap_region.base = (raw + align - 1) & ~(align - 1);
    g_gids_heap_region.bytes = bytes;
    printf("GIDS region: heap [0x%llx, 0x%llx) cache_bytes=%llu "
           "control_offset=0x%llx\n",
           g_gids_heap_region.base, g_gids_heap_region.base + bytes, cache_bytes,
           cache_bytes + 0x100000ULL);
  } else if (bytes != g_gids_heap_region.bytes ||
             assigned_base != g_gids_heap_region.base) {
    fprintf(stderr, "GIDS heap region mismatch: partition=%u bytes=%llu/%llu "
                    "base=0x%llx/0x%llx\n",
            m_partition_id, bytes, g_gids_heap_region.bytes, assigned_base,
            g_gids_heap_region.base);
    abort();
  }
  m_gids_dram_cache_base = g_gids_heap_region.base;
  m_gids_control_base = m_gids_dram_cache_base + cache_bytes + 0x100000ULL;
  // init_gids_global_cache_state recorded the cache base before the region
  // existed; every partition now agrees on the heap one.
  m_gids_global_cache->dram_cache_base = m_gids_dram_cache_base;
}

void gids_backend_t::gids_modeled_hbm_region(unsigned long long *base,
                                             unsigned long long *end) const {
  // Every cache-slot address is below the cache end; every control word is
  // below the start of a virtual kind past the last one (the region bases
  // are prefix sums of the kinds' spans), or below the last partition's
  // stride in the legacy layout.
  const unsigned long long cache_end =
      m_gids_dram_cache_base + m_gids_cache_pages * m_gids_cache_page_size;
  unsigned long long control_end;
  if (m_gids_control_addr_layout == GIDS_CONTROL_ADDR_LEGACY_PARTITION_STRIDE) {
    const unsigned parts = m_config ? std::max(1U, m_config->m_n_mem) : 1U;
    control_end = m_gids_control_base + parts * 0x10000000ULL;
  } else {
    control_end = gids_control_addr(GIDS_CONTROL_EVENT_KIND_COUNT, 0, 0) +
                  2ULL * 1024 * 1024;
  }
  *base = std::min(m_gids_dram_cache_base, m_gids_control_base);
  *end = std::max(cache_end, control_end);
}

// One parse per process each: shader_core_config::max_cta reads them on the
// first CTA issue (before any backend exists), gpgpu_sim records them per
// kernel and the backend echoes them, so every reader sees one value.
unsigned gids_backend_t::bam_extra_regs_per_thread() {
  static const unsigned extra = env_u32("GIDS_BAM_EXTRA_REGS_PER_THREAD", 0);
  return extra;
}

unsigned gids_backend_t::bam_extra_shmem_per_cta() {
  static const unsigned extra = env_u32("GIDS_BAM_EXTRA_SHMEM_PER_CTA", 0);
  return extra;
}

// One parse per process: the shader cores read the accounting mode at
// construction (their scheduler check is a single bool), the backend books
// debt under it and echoes it.  Strict like the other string knobs: anything
// but the two spellings aborts instead of running `none` silently.
bool gids_backend_t::control_issue_steal_slots() {
  static const bool steal = [] {
    const char *value = env_str("GIDS_CONTROL_ISSUE_ACCOUNTING", "none");
    if (strcmp(value, "steal_slots") == 0) return true;
    if (strcmp(value, "none") == 0) return false;
    fprintf(stderr,
            "Unsupported GIDS_CONTROL_ISSUE_ACCOUNTING=%s; use none or "
            "steal_slots\n",
            value);
    abort();
  }();
  return steal;
}

const char *gids_backend_t::control_issue_accounting_name() {
  return control_issue_steal_slots() ? "steal_slots" : "none";
}

// One parse per process: every partition fronts the same process-global
// service, so all of them must agree on the kind the print echoes.  Strict
// like the other string knobs: anything but the four spellings aborts
// instead of running `legacy` silently.
gids_backend_t::gids_storage_service_kind_t
gids_backend_t::storage_service_kind() {
  static const gids_storage_service_kind_t kind = [] {
    const char *value = env_str("GIDS_STORAGE_SERVICE", "legacy");
    if (strcmp(value, "legacy") == 0) return GIDS_STORAGE_SERVICE_LEGACY;
    if (strcmp(value, "envelope") == 0) return GIDS_STORAGE_SERVICE_ENVELOPE;
    if (strcmp(value, "trace") == 0) return GIDS_STORAGE_SERVICE_TRACE;
    if (strcmp(value, "hybrid") == 0) return GIDS_STORAGE_SERVICE_HYBRID;
    fprintf(stderr,
            "Unsupported GIDS_STORAGE_SERVICE=%s; use legacy, envelope, trace "
            "or hybrid\n",
            value);
    abort();
  }();
  return kind;
}

const char *gids_backend_t::storage_service_kind_name(
    gids_storage_service_kind_t kind) {
  switch (kind) {
    case GIDS_STORAGE_SERVICE_LEGACY:
      return "legacy";
    case GIDS_STORAGE_SERVICE_ENVELOPE:
      return "envelope";
    case GIDS_STORAGE_SERVICE_TRACE:
      return "trace";
    case GIDS_STORAGE_SERVICE_HYBRID:
      return "hybrid";
  }
  return "legacy";
}

const char *gids_backend_t::storage_service_name() {
  return storage_service_kind_name(storage_service_kind());
}

unsigned long long gids_backend_t::now() const {
  return m_gpu->gpu_sim_cycle + m_gpu->gpu_tot_sim_cycle;
}

unsigned long long gids_backend_t::native_starvation_cycles() {
  static const unsigned long long cycles =
      env_u64("GIDS_NATIVE_STARVATION_CYCLES", 4096);
  return cycles;
}

bool gids_backend_t::full(bool is_write) const {
  (void)is_write;
  if (native_sidecar()) return false;
  if (m_queue_limit == 0) return false;
  bool is_full = m_pending.size() >= m_queue_limit;
  if (is_full) m_num_backend_full++;
  return is_full;
}

bool gids_backend_t::full(const mem_fetch *data) const {
  unsigned long long storage_page = 0;
  if (data && gids_request_storage_page(data, &storage_page)) {
    unsigned queue_id =
        m_gids_direct_io_mode
            ? gids_direct_io_queue_for_request_peek(data, storage_page)
            : gids_queue_for_page(storage_page, data);
    if (m_gids_direct_io_mode) {
      if (data->gids_async_token) {
        const auto &state = gids_queue_state();
        const size_t cid_index = size_t(queue_id) * m_gids_cid_count +
                                 (data->gids_async_token & 65535);
        if (cid_index >= state.cid_locked.size() || state.cid_locked[cid_index]) return true;
      }
      unsigned active_lanes = 1;
      if (data) {
        active_lanes =
            static_cast<unsigned>(data->get_access_warp_mask().count());
        if (active_lanes == 0) active_lanes = 1;
      }
      unsigned resident_producers =
          gids_direct_io_producer_residency(active_lanes);
      unsigned long long commands =
          static_cast<unsigned long long>(gids_direct_io_commands_per_producer()) *
          resident_producers;
      unsigned long long admit_commands = 1;
      m_gids_direct_io_burst_precheck_commands += commands;
      bool storage_queue_full = false;
      bool bam_queue_full = false;
      bool worker_queue_full = false;
      const gids_global_queue_state_t &qs = gids_queue_state();

      if (m_gids_storage_queue_depth > 0 &&
          queue_id < qs.storage_inflight_by_queue.size() &&
          qs.storage_inflight_by_queue[queue_id] + admit_commands >
              m_gids_storage_queue_depth) {
        storage_queue_full = true;
      }

      if (queue_id >= qs.sq_occupancy.size() ||
          queue_id >= qs.cq_occupancy.size() ||
          queue_id >= qs.cid_occupancy.size()) {
        bam_queue_full = true;
      } else {
        m_gids_bam_queue_admission_checks++;
        if (m_gids_sq_depth > 0 &&
            qs.sq_occupancy[queue_id] + admit_commands > m_gids_sq_depth) {
          m_gids_sq_full++;
          m_gids_bam_sq_admission_blocks++;
          bam_queue_full = true;
        }
        if (m_gids_cq_depth > 0 &&
            qs.cq_occupancy[queue_id] + admit_commands > m_gids_cq_depth) {
          m_gids_cq_full++;
          m_gids_bam_cq_admission_blocks++;
          bam_queue_full = true;
        }
        if (m_gids_cid_count > 0 &&
            qs.cid_occupancy[queue_id] + admit_commands > m_gids_cid_count) {
          m_gids_cid_full++;
          m_gids_bam_cid_admission_blocks++;
          bam_queue_full = true;
        }
      }

      if (gids_storage_uses_swarmio_artifact() &&
          m_gids_swarmio_worker_queue_size > 0) {
        unsigned worker_id = gids_swarmio_worker_for_queue(queue_id);
        if (worker_id >= qs.swarmio_worker_occupancy.size() ||
            qs.swarmio_worker_occupancy[worker_id] + admit_commands >
                m_gids_swarmio_worker_queue_size) {
          worker_queue_full = true;
        }
      }

      bool is_full = storage_queue_full || bam_queue_full || worker_queue_full;
      if (is_full) {
        m_gids_backend_full++;
        m_gids_direct_io_burst_precheck_blocks++;
        m_gids_direct_io_burst_precheck_blocked_commands += commands;
        if (storage_queue_full || bam_queue_full) m_gids_queue_full++;
        if (worker_queue_full) {
          m_gids_queue_full++;
          m_gids_swarmio_worker_queue_full++;
        }
      }
      return is_full;
    }
    const std::map<unsigned long long, unsigned> &tag_to_slot =
        gids_tag_to_slot_state();
    const std::vector<gids_cache_entry_t> &cache = gids_cache_state();
    std::map<unsigned long long, unsigned>::const_iterator found =
        tag_to_slot.find(storage_page);
    if (found != tag_to_slot.end()) {
      const gids_cache_entry_t &entry = cache[found->second];
      if (entry.state == GIDS_PAGE_VALID || entry.state == GIDS_PAGE_DIRTY) {
        bool is_full = gids_dram_cache_queue_full();
        if (is_full) {
          m_gids_backend_full++;
          m_gids_dram_cache_full++;
        }
        return is_full;
      }
      return false;
    }

    bool writeback = data->get_access_type() == L1_WRBK_ACC ||
                     data->get_access_type() == L2_WRBK_ACC;
    bool is_write = data->get_is_write() || writeback;
    bool needs_cache_slot = !is_write || m_gids_write_allocate;
    /*
     * Full GIDS misses should enter the software cache API and wait there.
     * BaM GPU threads can acquire cache/page state and then spin on queue
     * protocol state; blocking at the memory-partition admission point would
     * hide that internal control path. Direct raw I/O keeps the conservative
     * precheck above because it bypasses the cache-probe retry machinery.
     */
    (void)needs_cache_slot;
    return false;
  }
  return full(data ? data->get_is_write() : false);
}

void gids_backend_t::push(mem_fetch *data) {
  data->set_status(IN_PARTITION_MC_INTERFACE_QUEUE, now());
  m_stats->memlatstat_dram_access(data);
  m_num_pushes++;
  if (data->get_access_type() == L1_WRBK_ACC ||
      data->get_access_type() == L2_WRBK_ACC) {
    m_num_writebacks++;
  } else if (data->get_is_write()) {
    m_num_writes++;
  } else {
    m_num_reads++;
  }

  unsigned long long storage_page = 0;
  unsigned long long page_offset = 0;
  bool gids_req =
      gids_request_storage_mapping(data, &storage_page, &page_offset);
  record_gids_storage_window_access(data, gids_req);
  if (gids_req) {
    // M5: storage stores are accepted under every hierarchy. Under
    // native_l2_icnt the store's replay child is an L2 write into the
    // DRAM-cache slot (issue_gids_native_cache_replay, is_write); the slot's
    // L2 lines are dropped before a dirty write-back DMA reads the slot from
    // HBM (issue_gids_dram_cache_native), so the DMA sees the written page.
    // data_before_cq orders fills only; write-backs keep their own CQ order.
    data->set_gids_backend_request(true);
    if (!data->has_gids_storage_page() ||
        !data->has_gids_storage_page_offset()) {
      data->set_gids_storage_mapping(storage_page, page_offset);
    }
    push_gids(data);
    return;
  }

  unsigned long long ready_cycle =
      m_backend_kind == BACKEND_FIXED ? now() + m_fixed_latency : 0;
  m_pending.push_back({ready_cycle, data});
}

bool gids_backend_t::native_sidecar() const {
  return m_backend_kind == BACKEND_ACCELSIM_NATIVE;
}

bool gids_backend_t::handles_request(const mem_fetch *data) const {
  if (data && data->is_gids_native_replay()) return false;
  // Translated data requests and page-walk reads carry physical addresses;
  // storage windows are virtual and are claimed before translation (pre-L2
  // intercept), so a physical address must never be matched against them.
  if (data && data->vm_physical()) return false;
  // Under pre-L2 interception every storage-window access is diverted at the
  // SM (push_gids_pre_l2), so a request reaching the L2-to-DRAM boundary is
  // GPU-memory traffic even when its address lies inside a storage window.
  // The window is a cudaMalloc'd alias that can cover the simulator-owned
  // control structures and DRAM cache (GIDS_CONTROL_BASE, GIDS_DRAM_CACHE_BASE):
  // the write-back of a dirty line that a native control child wrote (a slot
  // lock, an SQ entry, a PRP list) used to be taken as a storage write, parked
  // in the backend with a DRAM-issue credit that never came back, until the
  // partition had no credit left and none of its L2 misses reached DRAM.
  if (data && pre_l2_intercept_enabled() && !data->is_gids_pre_l2_direct())
    return false;
  return is_gids_request(data);
}

bool gids_backend_t::handles_addr(unsigned long long addr) const {
  unsigned long long storage_page = 0;
  return gids_addr_to_page(addr, &storage_page);
}

bool gids_backend_t::handles_access(unsigned long long addr,
                                    unsigned long long bytes) const {
  unsigned long long storage_page = 0;
  return gids_addr_range_to_page(addr, bytes, &storage_page);
}

bool gids_backend_t::storage_page_for_access(
    unsigned long long addr, unsigned long long bytes,
    unsigned long long *storage_page) const {
  return gids_addr_range_to_page(addr, bytes, storage_page);
}

bool gids_backend_t::storage_mapping_for_access(
    unsigned long long addr, unsigned long long bytes,
    unsigned long long *storage_page,
    unsigned long long *page_offset) const {
  return gids_addr_range_to_mapping(addr, bytes, storage_page, page_offset);
}

bool gids_backend_t::pre_l2_intercept_enabled() const {
  return native_sidecar() && m_gids_intercept_path == "pre_l2_pseudo_op";
}

void gids_backend_t::storage_atomic_divert(const char *opcode,
                                           unsigned long long addr,
                                           unsigned sm_id, unsigned warp_id) {
  if (m_gids_storage_atomic_policy == GIDS_STORAGE_ATOMIC_COUNT_ONLY) {
    m_gids_storage_atomic_diverts++;
    return;
  }
  fprintf(stderr,
          "GIDS: atomic %s to storage-backed address 0x%llx from SM %u warp "
          "%u; storage atomics are not modeled by the typed API (see "
          "docs/bam_compat_plan.md; set GIDS_STORAGE_ATOMIC_POLICY=count_only "
          "to count instead of abort)\n",
          opcode ? opcode : "atomic", addr, sm_id, warp_id);
  // Preserve the buffered stdout evidence (probe case lines, statistics)
  // that precedes the abort when stdout is redirected to a file.
  fflush(stdout);
  fflush(stderr);
  abort();
}

void gids_backend_t::account_native_l2_writeback(unsigned bytes, bool completed) {
  if (completed) {
    ++m_gids_dirty_l2_writeback_completions;
    m_gids_dirty_l2_writeback_completed_bytes += bytes;
    m_gids_traffic[GIDS_ORIGIN_GPU_REPLAY].complete(bytes);
    assert(m_gids_dirty_l2_writeback_completions <= m_gids_dirty_l2_writeback_requests);
    assert(m_gids_dirty_l2_writeback_completed_bytes <= m_gids_dirty_l2_writeback_bytes);
  } else {
    ++m_gids_dirty_l2_writeback_requests;
    m_gids_dirty_l2_writeback_bytes += bytes;
    m_gids_traffic[GIDS_ORIGIN_GPU_REPLAY].issue(bytes, true);
  }
}

void gids_backend_t::complete_native_dram_event(
    void *payload, bool control_event, unsigned long long ready_cycle,
    unsigned completed_bytes) {
  if (control_event) {
    gids_control_event_t *event =
        static_cast<gids_control_event_t *>(payload);
    if (!event) return;
    m_gids_traffic[gids_control_traffic_origin(event->kind)].complete(completed_bytes);
    event->completed_chunks++;
    event->max_completion_cycle =
        std::max(event->max_completion_cycle, ready_cycle);
    if (event->atomic_phase_chunks &&
        event->completed_chunks == event->atomic_phase_chunks) {
      event->atomic_read_ready_cycle = event->max_completion_cycle;
      ++m_gids_atomic_read_phases;
      trace_gids_control(event, "atomic_read_response", event->atomic_read_ready_cycle);
      notify_gids_control_response_ready();
    }
    if (event->completed_chunks >= event->total_chunks) {
      event->ready_cycle = event->max_completion_cycle;
      if (event->atomic_phase_chunks) {
        if (!event->atomic_write_phase_started ||
            (m_gids_metadata_atomic_serialization &&
             !(event->atomic_gate_owned || event->atomic_gate_released_early)) ||
            !event->atomic_read_ready_cycle ||
            event->ready_cycle < event->atomic_read_ready_cycle) {
          ++m_gids_atomic_ordering_violations;
          fprintf(stderr, "GIDS atomic completion ordering violation\n");
          abort();
        }
        ++m_gids_atomic_completed_write_phases;
      }
      if (event->atomic_gate_owned) {
        // The round trip finished before the timed atomic-unit release (unit
        // cycles longer than the memory latency): drop the calendar entry.
        cancel_gids_atomic_unit_release(event);
        release_gids_atomic_gate(event);
        trace_gids_control(event, "atomic_release", event->ready_cycle);
        const std::set<gids_backend_t *> subscribers =
            g_gids_response_addresses.subscribers(gids_atomic_gate_key(event->addr));
        for (auto owner : subscribers) owner->notify_gids_control_response_ready();
        event->atomic_gate_owned = false;
        ++m_gids_atomic_releases;
      }
      // Completion, rather than object retirement, returns the finite
      // admission slot.  Retained-ready events are dependency records only;
      // charging them would deadlock a dependency chain longer than depth.
      release_gids_control_admission(event, event->ready_cycle);
      trace_gids_control(event, "complete", event->ready_cycle);
      if (event->poll_async_stage != GIDS_POLL_ASYNC_NONE &&
          event->poll_async_stage < GIDS_POLL_ASYNC_STAGE_COUNT) {
        m_gids_poll_async_stage_completed[event->poll_async_stage]++;
        const char *stages[] = {"none", "cq_visible", "poll",
            "position_lock", "contiguous_head", "sqhd", "cid_release_control"};
        trace_gids_io(event->trace_io_id, stages[event->poll_async_stage],
                      event->ready_cycle, 0, event->creation_sequence);
      }
      if (event->dormant_native_wait) {
        std::map<gids_control_event_t *,
                 std::list<gids_control_event_t *>::iterator>::iterator
            dormant = m_gids_control_native_wait_iters.find(event);
        if (dormant != m_gids_control_native_wait_iters.end()) {
          m_gids_control_native_wait_events.erase(dormant->second);
          m_gids_control_native_wait_iters.erase(dormant);
        }
        event->dormant_native_wait = false;
        event->dormant_wake_cycle = 0;
        m_gids_control_events.push_back(event);
      }
      m_gids_control_force_scan = true;
      if (m_gids_control_next_scan_cycle == 0 ||
          event->ready_cycle < m_gids_control_next_scan_cycle) {
        m_gids_control_next_scan_cycle = event->ready_cycle;
      }
      // GIDS_BAM_PUBLISH_EVENTS: the miss's BUSY PAGE_STATE RMW is a storage
      // issue dependency too; without the knob no issue waits on that kind
      // and the lookup finds no waiter.  GIDS_BAM_STAT_ATOMICS: so is the
      // miss's ctrl_counter RMW (a BAM_EXTRA_READS write).
      bool wakes_storage_issue =
          gids_control_is_bam_stat_atomic(event) ||
          event->kind == GIDS_CONTROL_BAM_QUEUE_TICKET ||
          event->kind == GIDS_CONTROL_BAM_QUEUE_LOCK ||
          event->kind == GIDS_CONTROL_BAM_CID_TICKET ||
          event->kind == GIDS_CONTROL_BAM_CID_STATE ||
          event->kind == GIDS_CONTROL_SQ_ENTRY ||
          event->kind == GIDS_CONTROL_SQ_DOORBELL ||
          event->kind == GIDS_CONTROL_BAM_PRP_TABLE ||
          event->kind == GIDS_CONTROL_BAM_NVM_CMD_HEADER ||
          event->kind == GIDS_CONTROL_BAM_NVM_CMD_DATA_PTR ||
          event->kind == GIDS_CONTROL_BAM_NVM_CMD_RW_BLKS ||
          event->kind == GIDS_CONTROL_SWARMIO_SQ_FETCH ||
          event->kind == GIDS_CONTROL_BAM_PAGE_STATE;
      if (wakes_storage_issue) {
        notify_gids_storage_issue_dependency_ready(event);
      }
      bool wakes_cq_release =
          event->kind == GIDS_CONTROL_CQ_ENTRY ||
          event->kind == GIDS_CONTROL_CQ_POLL ||
          event->kind == GIDS_CONTROL_BAM_QUEUE_TICKET ||
          event->kind == GIDS_CONTROL_BAM_CQ_POS_LOCK ||
          event->kind == GIDS_CONTROL_BAM_CQ_TAIL ||
          event->kind == GIDS_CONTROL_BAM_CQ_HEAD_MARK ||
          event->kind == GIDS_CONTROL_BAM_QUEUE_LOCK ||
          event->kind == GIDS_CONTROL_BAM_SQ_HEAD ||
          event->kind == GIDS_CONTROL_BAM_CID_STATE ||
          event->kind == GIDS_CONTROL_SWARMIO_COMMIT_DESC;
      if (wakes_cq_release) {
        notify_gids_cq_release_dependency_ready(event);
      }
      if (event->kind == GIDS_CONTROL_CQ_POLL) {
        notify_gids_cq_poll_dependency_ready(event);
      }
      if (event->kind == GIDS_CONTROL_BAM_PAGE_STATE) {
        notify_gids_bam_busy_poll_read_ready(event);
        notify_gids_bam_publish_ready(event);
      }
      notify_gids_storage_write_completion_dependency_ready(event);
      notify_gids_control_issue_dependency_ready(event);
      unsigned long long service_cycles =
          event->ready_cycle >= event->dispatch_cycle
              ? event->ready_cycle - event->dispatch_cycle
              : 0;
      m_gids_control_memory_service_cycles += service_cycles;
      m_gids_control_native_completions++;
    }
    return;
  }

  gids_dram_cache_event_t *event =
      static_cast<gids_dram_cache_event_t *>(payload);
  if (!event) return;
  const unsigned origin = event->kind == GIDS_DRAM_CACHE_HIT_RETURN
                              ? GIDS_ORIGIN_GPU_REPLAY : GIDS_ORIGIN_SSD_DMA;
  m_gids_traffic[origin].complete(completed_bytes);
  event->completed_chunks++;
  event->max_completion_cycle =
      std::max(event->max_completion_cycle, ready_cycle);
  if (event->completed_chunks >= event->total_chunks) {
    event->ready_cycle = event->max_completion_cycle;
    m_gids_dram_cache_native_completions++;
  }
}

void gids_backend_t::complete(mem_fetch *data) {
  // A scheduled completion is only dependency-ready; the original request
  // still occupies the backend return path until this point.  Retire its GIDS
  // transaction here so resource-lifetime counters include return-queue
  // backpressure instead of ending optimistically at schedule time.
  complete_gids_transaction(data, now());
  data->set_status(IN_PARTITION_MC_RETURNQ, now());

  if (data->get_access_type() != L1_WRBK_ACC &&
      data->get_access_type() != L2_WRBK_ACC) {
    bool is_write = data->get_is_write();
    bool gids_req = data->is_gids_backend_request() ||
                    data->is_gids_pre_l2_direct() || is_gids_request(data);
    data->set_reply();
    m_returnq->push(data);
    m_num_returns++;
    if (is_write) {
      m_num_write_returns++;
      if (gids_req) m_gids_completed_writes++;
    } else {
      m_num_read_returns++;
      if (gids_req) m_gids_completed_reads++;
    }
  } else {
    m_memory_partition_unit->set_done(data);
    delete data;
  }
}

void gids_backend_t::schedule_completed(mem_fetch *data,
                                         unsigned long long ready_cycle) {
  m_completed.push_back({ready_cycle, data});
}

void gids_backend_t::begin_gids_resource_tracking(gids_transaction_t *tx) {
  if (!tx || !s_gids_global_queue || tx->resource_tracking_active) return;
  gids_global_queue_state_t &qs = *s_gids_global_queue;
  tx->resource_tracking_active = true;

  qs.storage_request_table_current++;
  qs.storage_request_table_max = std::max(
      qs.storage_request_table_max, qs.storage_request_table_current);
  qs.storage_ldst_outstanding_current++;
  qs.storage_ldst_outstanding_max = std::max(
      qs.storage_ldst_outstanding_max,
      qs.storage_ldst_outstanding_current);

  // Stores may proceed asynchronously until a fence/exit.  Only reads own a
  // scheduler-visible dependency and scoreboard destination, while every
  // transaction owns a request-table/LDST outstanding entry.
  if (tx->is_write) return;

  std::map<unsigned long long, unsigned long long>::iterator warp =
      qs.storage_warp_refcount.find(tx->warp_resource_key);
  if (warp == qs.storage_warp_refcount.end()) {
    qs.storage_warp_refcount[tx->warp_resource_key] = 1;
    qs.storage_warp_start_cycle[tx->warp_resource_key] = tx->arrival_cycle;
    qs.storage_retained_warp_max =
        std::max<unsigned long long>(qs.storage_retained_warp_max,
                                     qs.storage_warp_refcount.size());
  } else {
    warp->second++;
  }

  if (tx->shader_resource_context_valid) {
    std::map<unsigned long long, unsigned long long>::iterator cta =
        qs.storage_cta_refcount.find(tx->cta_resource_key);
    if (cta == qs.storage_cta_refcount.end()) {
      qs.storage_cta_refcount[tx->cta_resource_key] = 1;
      qs.storage_cta_start_cycle[tx->cta_resource_key] = tx->arrival_cycle;
      qs.storage_cta_registers[tx->cta_resource_key] = tx->cta_registers;
      qs.storage_cta_shared_bytes[tx->cta_resource_key] = tx->cta_shared_bytes;
      qs.storage_retained_cta_max =
          std::max<unsigned long long>(qs.storage_retained_cta_max,
                                       qs.storage_cta_refcount.size());
    } else {
      cta->second++;
    }
  }

  for (size_t i = 0; i < tx->scoreboard_resource_keys.size(); ++i) {
    const unsigned long long key = tx->scoreboard_resource_keys[i];
    std::map<unsigned long long, unsigned long long>::iterator entry =
        qs.storage_scoreboard_refcount.find(key);
    if (entry == qs.storage_scoreboard_refcount.end()) {
      qs.storage_scoreboard_refcount[key] = 1;
      qs.storage_scoreboard_start_cycle[key] = tx->arrival_cycle;
      qs.storage_scoreboard_entry_max =
          std::max<unsigned long long>(qs.storage_scoreboard_entry_max,
                                       qs.storage_scoreboard_refcount.size());
    } else {
      entry->second++;
    }
  }
}

void gids_backend_t::complete_gids_resource_tracking(
    gids_transaction_t *tx, unsigned long long ready_cycle) {
  if (!tx || !s_gids_global_queue || !tx->resource_tracking_active) return;
  gids_global_queue_state_t &qs = *s_gids_global_queue;
  const unsigned long long lifetime =
      ready_cycle >= tx->arrival_cycle ? ready_cycle - tx->arrival_cycle : 0;
  qs.storage_request_table_entry_cycles += lifetime;
  qs.storage_ldst_outstanding_entry_cycles += lifetime;
  if (qs.storage_request_table_current == 0 ||
      qs.storage_ldst_outstanding_current == 0) {
    fprintf(stderr,
            "GIDS resource tracking underflow: partition=%u tx=%llu\n",
            m_partition_id, tx->id);
    abort();
  }
  qs.storage_request_table_current--;
  qs.storage_ldst_outstanding_current--;

  if (!tx->is_write) {
    qs.storage_dependency_request_cycles += lifetime;
    std::map<unsigned long long, unsigned long long>::iterator warp =
        qs.storage_warp_refcount.find(tx->warp_resource_key);
    if (warp == qs.storage_warp_refcount.end() || warp->second == 0) {
      fprintf(stderr, "GIDS retained-warp tracking underflow: key=%llu\n",
              tx->warp_resource_key);
      abort();
    }
    if (--warp->second == 0) {
      const unsigned long long start =
          qs.storage_warp_start_cycle[tx->warp_resource_key];
      if (ready_cycle >= start)
        qs.storage_retained_warp_cycles += ready_cycle - start;
      qs.storage_warp_refcount.erase(warp);
      qs.storage_warp_start_cycle.erase(tx->warp_resource_key);
    }

    if (tx->shader_resource_context_valid) {
      std::map<unsigned long long, unsigned long long>::iterator cta =
          qs.storage_cta_refcount.find(tx->cta_resource_key);
      if (cta == qs.storage_cta_refcount.end() || cta->second == 0) {
        fprintf(stderr, "GIDS retained-CTA tracking underflow: key=%llu\n",
                tx->cta_resource_key);
        abort();
      }
      if (--cta->second == 0) {
        const unsigned long long start =
            qs.storage_cta_start_cycle[tx->cta_resource_key];
        const unsigned long long cta_cycles =
            ready_cycle >= start ? ready_cycle - start : 0;
        qs.storage_retained_cta_cycles += cta_cycles;
        qs.storage_retained_register_cycles +=
            cta_cycles * qs.storage_cta_registers[tx->cta_resource_key];
        qs.storage_retained_shared_byte_cycles +=
            cta_cycles * qs.storage_cta_shared_bytes[tx->cta_resource_key];
        qs.storage_cta_refcount.erase(cta);
        qs.storage_cta_start_cycle.erase(tx->cta_resource_key);
        qs.storage_cta_registers.erase(tx->cta_resource_key);
        qs.storage_cta_shared_bytes.erase(tx->cta_resource_key);
      }
    }

    for (size_t i = 0; i < tx->scoreboard_resource_keys.size(); ++i) {
      const unsigned long long key = tx->scoreboard_resource_keys[i];
      std::map<unsigned long long, unsigned long long>::iterator entry =
          qs.storage_scoreboard_refcount.find(key);
      if (entry == qs.storage_scoreboard_refcount.end() || entry->second == 0) {
        fprintf(stderr, "GIDS scoreboard tracking underflow: key=%llu\n", key);
        abort();
      }
      if (--entry->second == 0) {
        const unsigned long long start = qs.storage_scoreboard_start_cycle[key];
        if (ready_cycle >= start)
          qs.storage_scoreboard_entry_cycles += ready_cycle - start;
        qs.storage_scoreboard_refcount.erase(entry);
        qs.storage_scoreboard_start_cycle.erase(key);
      }
    }
  }
  tx->resource_tracking_active = false;
}

unsigned long long gids_backend_t::begin_gids_transaction(
    mem_fetch *data, unsigned long long arrival_cycle,
    unsigned long long storage_page, unsigned queue_id, bool is_write,
    bool direct_io, unsigned long long replay_chunks_expected,
    bool skip_match_page) {
  if (data == NULL) return 0;
  data->set_gids_backend_request(true);
  gids_transaction_t tx;
  tx.id = ++m_gids_next_transaction_id;
  gids_control_phase_trace_t::instance().record(
      "request", data->get_request_uid(), "admission", arrival_cycle,
      m_partition_id, 0, data->get_addr(), queue_id, false, false, now());
  tx.arrival_cycle = arrival_cycle;
  tx.storage_va = data->get_addr();
  tx.storage_page = storage_page;
  tx.byte_offset = gids_page_offset(tx.storage_va);
  tx.queue_id = queue_id;
  tx.sm_id = data->get_sid();
  tx.warp_id = data->get_wid();
  tx.warp_resource_key =
      (static_cast<unsigned long long>(tx.sm_id) << 32) | tx.warp_id;
  if (data->has_gids_shader_resource_context()) {
    tx.shader_resource_context_valid = true;
    tx.cta_resource_key =
        (static_cast<unsigned long long>(tx.sm_id) << 32) |
        data->get_gids_hw_cta_id();
    tx.cta_registers = data->get_gids_cta_registers();
    tx.cta_shared_bytes = data->get_gids_cta_shared_bytes();
  }
  tx.lane_mask = 0;
  const active_mask_t &active_mask = data->get_access_warp_mask();
  for (unsigned lane = 0; lane < active_mask.size() && lane < 64; ++lane) {
    if (active_mask.test(lane)) {
      tx.lane_mask |= (1ULL << lane);
    }
  }
  tx.is_write = is_write;
  tx.direct_io = direct_io;
  tx.legacy_l2_miss_bridge = !data->is_gids_pre_l2_direct();
  tx.original_mf = data;
  tx.replay_chunks_expected = direct_io ? 0 : replay_chunks_expected;
  tx.replay_chunks_completed = 0;
  tx.state = direct_io ? GIDS_TX_STORAGE_ISSUED : GIDS_TX_CACHE_PROBE;
  if (!is_write) {
    const warp_inst_t &inst = data->get_inst();
    std::set<unsigned long long> unique_scoreboard_keys;
    for (unsigned output = 0; output < MAX_OUTPUT_VALUES; ++output) {
      if (inst.out[output] <= 0) continue;
      const unsigned long long key =
          (static_cast<unsigned long long>(tx.sm_id) << 48) |
          (static_cast<unsigned long long>(tx.warp_id) << 32) |
          static_cast<unsigned>(inst.out[output]);
      unique_scoreboard_keys.insert(key);
    }
    tx.scoreboard_resource_keys.assign(unique_scoreboard_keys.begin(),
                                       unique_scoreboard_keys.end());
  }
  begin_gids_resource_tracking(&tx);
  m_gids_transactions[tx.id] = tx;
  m_gids_transaction_by_req[data] = tx.id;
  m_gids_transactions_created++;
  m_gids_transactions_inflight++;
  if (tx.legacy_l2_miss_bridge) {
    m_gids_transactions_legacy_l2_bridge++;
  } else {
    m_gids_pre_l2_pseudo_ops++;
  }
  if (direct_io) {
    return arrival_cycle;
  }
  // GIDS_BAM_PROBE_GROUPING=warp_page: a follower sector's page match was
  // done by its group's leader (BaM's __match_any_sync runs once per warp
  // instruction); its own dispatch is the group's probe-ready cycle.
  if (skip_match_page) return arrival_cycle;
  unsigned long long match_ready =
      issue_gids_micro_op(GIDS_UOP_MATCH_PAGE, data, arrival_cycle, 1, 0,
                          false);
  return match_ready;
}

void gids_backend_t::record_gids_cache_slot_replay(
    mem_fetch *data, unsigned slot, unsigned long long storage_page,
    unsigned long long page_offset, unsigned long long bytes,
    unsigned long long replay_cycle) {
  if (data == NULL) return;
  m_gids_cache_slot_replay_requests++;
  m_gids_cache_slot_replay_bytes += bytes;
  std::map<const mem_fetch *, unsigned long long>::iterator by_req =
      m_gids_transaction_by_req.find(data);
  if (by_req == m_gids_transaction_by_req.end()) {
    m_gids_cache_slot_replay_orphan_requests++;
    return;
  }
  std::map<unsigned long long, gids_transaction_t>::iterator tx =
      m_gids_transactions.find(by_req->second);
  if (tx == m_gids_transactions.end()) {
    m_gids_cache_slot_replay_orphan_requests++;
    return;
  }
  tx->second.cache_slot = slot;
  tx->second.storage_page = storage_page;
  unsigned long long cache_slot_addr = gids_cache_addr(slot, page_offset);
  tx->second.cache_slot_addr = cache_slot_addr;
  tx->second.replay_token_created_cycle = replay_cycle;
  tx->second.replay_token_addr = cache_slot_addr;
  tx->second.replay_token_bytes += bytes;
  tx->second.replay_token_pending = true;
  tx->second.state = GIDS_TX_CACHE_SLOT_REPLAY_PENDING;
  data->add_gids_cache_slot_replay(cache_slot_addr, bytes);
  m_gids_shader_replay_tokens_created++;
  (void)replay_cycle;
}

void gids_backend_t::complete_gids_transaction(mem_fetch *data,
                                               unsigned long long ready_cycle) {
  if (data == NULL) return;
  std::map<const mem_fetch *, unsigned long long>::iterator by_req =
      m_gids_transaction_by_req.find(data);
  if (by_req == m_gids_transaction_by_req.end()) return;
  std::map<unsigned long long, gids_transaction_t>::iterator tx =
      m_gids_transactions.find(by_req->second);
  if (tx != m_gids_transactions.end()) {
    if (tx->second.state != GIDS_TX_COMPLETED) {
      gids_control_phase_trace_t::instance().record(
          "request", data->get_request_uid(), "complete", ready_cycle,
          m_partition_id, 0, data->get_addr(), tx->second.queue_id,
          true, false, now());
      complete_gids_resource_tracking(&tx->second, ready_cycle);
      if (s_gids_global_queue &&
          ready_cycle >= tx->second.arrival_cycle) {
        unsigned long long latency =
            ready_cycle - tx->second.arrival_cycle;
        s_gids_global_queue->transaction_latencies.push_back(latency);
        s_gids_global_queue->transaction_latency_sum += latency;
        s_gids_global_queue->transaction_latency_max = std::max(
            s_gids_global_queue->transaction_latency_max, latency);
      }
      m_gids_transactions_completed++;
      if (m_gids_transactions_inflight > 0) m_gids_transactions_inflight--;
      tx->second.replay_token_completed_cycle = ready_cycle;
      tx->second.replay_token_pending = false;
      if (data->gids_async_token) ++m_gids_async_completion_tokens;
      else m_gids_shader_completion_tokens++;
      m_gids_original_mem_fetch_completions++;
      if (tx->second.legacy_l2_miss_bridge &&
          ready_cycle > tx->second.arrival_cycle) {
        m_gids_normal_l2_mshr_held_cycles_by_gids +=
            ready_cycle - tx->second.arrival_cycle;
      }
      tx->second.state = GIDS_TX_COMPLETED;
    }
    if (data->has_gids_cache_slot_replay()) {
      m_gids_cache_slot_replay_return_annotations++;
      m_gids_cache_slot_replay_return_chunks +=
          data->get_gids_cache_slot_replay_chunks();
      m_gids_cache_slot_replay_return_bytes +=
          data->get_gids_cache_slot_replay_bytes();
    }
    m_gids_transactions.erase(tx);
  }
  m_gids_transaction_by_req.erase(by_req);
}

bool gids_backend_t::complete_gids_replay_chunk(
    mem_fetch *data, unsigned long long ready_cycle,
    bool cache_slot_replay_completion) {
  if (data == NULL) return true;
  std::map<const mem_fetch *, unsigned long long>::iterator by_req =
      m_gids_transaction_by_req.find(data);
  if (by_req == m_gids_transaction_by_req.end()) {
    m_gids_cache_slot_replay_orphan_completions++;
    return true;
  }
  std::map<unsigned long long, gids_transaction_t>::iterator tx =
      m_gids_transactions.find(by_req->second);
  if (tx == m_gids_transactions.end()) {
    m_gids_cache_slot_replay_orphan_completions++;
    return true;
  }
  if (tx->second.state == GIDS_TX_COMPLETED) return false;
  if (tx->second.replay_chunks_expected == 0) {
    tx->second.replay_chunks_expected = 1;
  }
  tx->second.replay_chunks_completed++;
  if (cache_slot_replay_completion) {
    m_gids_cache_slot_replay_completions++;
    m_gids_shader_replay_tokens_completed++;
  }
  tx->second.replay_token_completed_cycle =
      std::max(tx->second.replay_token_completed_cycle, ready_cycle);
  if (tx->second.replay_chunks_completed <
      tx->second.replay_chunks_expected) {
    tx->second.replay_token_pending = true;
    return false;
  }
  tx->second.replay_token_pending = false;
  return true;
}

void gids_backend_t::record_gids_micro_op(
    gids_micro_op_kind_t kind, const mem_fetch *data,
    unsigned long long count, unsigned long long cycles,
    unsigned long long memory_bytes, bool atomic_op) {
  if (kind >= GIDS_UOP_COUNT || count == 0) return;
  m_gids_micro_op_counts[kind] += count;
  m_gids_micro_op_cycles[kind] += cycles;
  m_gids_micro_op_memory_bytes[kind] += memory_bytes;
  if (atomic_op) m_gids_micro_op_atomic_ops[kind] += count;

  if (data == NULL) return;
  std::map<const mem_fetch *, unsigned long long>::iterator by_req =
      m_gids_transaction_by_req.find(data);
  if (by_req == m_gids_transaction_by_req.end()) return;
  std::map<unsigned long long, gids_transaction_t>::iterator tx =
      m_gids_transactions.find(by_req->second);
  if (tx == m_gids_transactions.end()) return;
  if (tx->second.sm_id == 0) tx->second.sm_id = data->get_sid();
  if (tx->second.warp_id == 0) tx->second.warp_id = data->get_wid();
  if (tx->second.lane_mask == 0) {
    const active_mask_t &active_mask = data->get_access_warp_mask();
    for (unsigned lane = 0; lane < active_mask.size() && lane < 64; ++lane) {
      if (active_mask.test(lane)) {
        tx->second.lane_mask |= (1ULL << lane);
      }
    }
  }
}

unsigned long long gids_backend_t::issue_gids_micro_op(
    gids_micro_op_kind_t kind, const mem_fetch *data,
    unsigned long long cycle, unsigned long long count,
    unsigned long long memory_bytes, bool atomic_op) {
  if (kind >= GIDS_UOP_COUNT || count == 0) return cycle;

  unsigned num_sms = m_gpu ? m_gpu->get_config().num_shader() : 1;
  if (num_sms == 0) num_sms = 1;
  if (s_gids_micro_op_sm_next_ready.size() != num_sms) {
    s_gids_micro_op_sm_next_ready.assign(num_sms, 0);
    s_gids_micro_op_warp_next_ready.clear();
    s_gids_micro_op_warp_last_kind.clear();
  }

  unsigned sm_id = m_partition_id % num_sms;
  unsigned warp_id = 0;
  // GIDS_CONTROL_ISSUE_ACCOUNTING: a micro-op is attributed to an SM when a
  // virtual-warp key names one or the requesting mem_fetch carries one; the
  // partition-side fallback (sm_id = partition) is bookkeeping only and
  // books no issue debt.
  bool sm_attributed = false;
  unsigned long long effective_warp_key =
      m_gids_micro_op_warp_key_override != 0
          ? m_gids_micro_op_warp_key_override
          : m_gids_virtual_warp_key_override;
  if (effective_warp_key != 0) {
    unsigned long long encoded_sm =
        (effective_warp_key >> 32) & 0xffffffffULL;
    if (encoded_sm > 0) {
      sm_id = static_cast<unsigned>((encoded_sm - 1) % num_sms);
      sm_attributed = true;
    }
    warp_id = static_cast<unsigned>(effective_warp_key & 0xffffffffULL);
  } else if (data) {
    sm_id = data->get_sid() % num_sms;
    warp_id = data->get_wid();
    sm_attributed = true;
  } else {
    warp_id = (1U << 20) + m_partition_id;
  }

  unsigned schedulers = 1;
  if (m_gpu && m_gpu->getShaderCoreConfig() &&
      m_gpu->getShaderCoreConfig()->gpgpu_num_sched_per_core > 0) {
    schedulers = m_gpu->getShaderCoreConfig()->gpgpu_num_sched_per_core;
  }
  unsigned long long issue_cycles =
      (count + static_cast<unsigned long long>(schedulers) - 1) /
      static_cast<unsigned long long>(schedulers);
  if (issue_cycles == 0) issue_cycles = 1;

  bool replay_uop = kind == GIDS_UOP_CACHE_SLOT_REPLAY;
  bool split_replay =
      replay_uop &&
      (m_gids_micro_op_stream_policy == "split_replay" ||
       m_gids_micro_op_stream_policy == "async_replay");
  bool async_replay =
      replay_uop && m_gids_micro_op_stream_policy == "async_replay";
  unsigned long long stream_id = split_replay ? 1ULL : 0ULL;
  unsigned long long warp_key =
      (stream_id << 60) | (static_cast<unsigned long long>(sm_id) << 32) |
      warp_id;
  unsigned long long warp_ready =
      async_replay ? cycle : s_gids_micro_op_warp_next_ready[warp_key];
  unsigned long long sm_ready = s_gids_micro_op_sm_next_ready[sm_id];
  unsigned long long dependency_ready = std::max(cycle, warp_ready);
  unsigned long long issue_start = std::max(dependency_ready, sm_ready);
  unsigned long long scoreboard_wait =
      warp_ready > cycle ? warp_ready - cycle : 0;
  unsigned long long sm_wait =
      sm_ready > dependency_ready ? sm_ready - dependency_ready : 0;
  unsigned long long issue_done = issue_start + issue_cycles;
  if (!async_replay && scoreboard_wait > 0) {
    std::unordered_map<unsigned long long,
                       gids_micro_op_kind_t>::const_iterator last =
        s_gids_micro_op_warp_last_kind.find(warp_key);
    if (last != s_gids_micro_op_warp_last_kind.end() &&
        last->second < GIDS_UOP_COUNT) {
      size_t edge_index =
          static_cast<size_t>(last->second) * GIDS_UOP_COUNT +
          static_cast<size_t>(kind);
      if (edge_index < m_gids_micro_op_scoreboard_wait_edge_by_kind.size()) {
        m_gids_micro_op_scoreboard_wait_edge_by_kind[edge_index] +=
            scoreboard_wait;
      }
    }
  }

  if (!async_replay) {
    s_gids_micro_op_warp_next_ready[warp_key] = issue_done;
    s_gids_micro_op_warp_last_kind[warp_key] = kind;
  }
  s_gids_micro_op_sm_next_ready[sm_id] = issue_done;
  // GIDS_CONTROL_ISSUE_ACCOUNTING: the same count / issue_start / schedulers
  // the calendar just charged, booked on the shader core.
  book_gids_control_issue_debt(sm_attributed, sm_id, issue_start, count,
                               schedulers);
  m_gids_micro_op_issue_cycles[kind] += issue_cycles;
  m_gids_micro_op_scoreboard_wait_by_kind[kind] += scoreboard_wait;
  m_gids_micro_op_sm_wait_by_kind[kind] += sm_wait;
  m_gids_micro_op_max_issue_wait_by_kind[kind] = std::max(
      m_gids_micro_op_max_issue_wait_by_kind[kind], issue_start - cycle);
  m_gids_micro_op_scoreboard_wait_cycles += scoreboard_wait;
  m_gids_micro_op_sm_issue_wait_cycles += sm_wait;
  m_gids_micro_op_max_issue_wait_cycles = std::max(
      m_gids_micro_op_max_issue_wait_cycles, issue_start - cycle);

  record_gids_micro_op(kind, data, count, issue_cycles, memory_bytes,
                       atomic_op);
  return issue_done;
}

void gids_backend_t::book_gids_control_issue_debt(
    bool sm_attributed, unsigned sm_id, unsigned long long issue_start,
    unsigned long long count, unsigned schedulers) {
  if (count == 0 || !m_gpu) return;
  if (!sm_attributed) {
    m_gids_control_issue_debt_unattributed += count;
    m_gpu->gids_count_control_issue_debt_unattributed(count);
    return;
  }
  if (schedulers == 0) schedulers = 1;
  m_gids_control_issue_debt_booked += count;
  // count micro-ops over ceil(count / schedulers) consecutive cycles from
  // issue_start, `schedulers` slots per cycle and the remainder last: the
  // cycles the calendar reserved (issue_cycles) with one slot per scheduler
  // per cycle, which is what scheduler_unit::cycle consumes.
  unsigned long long remaining = count;
  for (unsigned long long offset = 0; remaining > 0; ++offset) {
    unsigned long long slots =
        remaining < schedulers ? remaining
                               : static_cast<unsigned long long>(schedulers);
    m_gpu->gids_add_control_issue_debt(sm_id, issue_start + offset, slots);
    remaining -= slots;
  }
}

unsigned long long gids_backend_t::gids_micro_op_phase_warp_key(
    unsigned long long virtual_warp_key, unsigned phase,
    unsigned virtual_index) const {
  if (virtual_warp_key == 0) return 0;
  unsigned long long sm_part = virtual_warp_key & 0xffffffff00000000ULL;
  unsigned long long warp_part = virtual_warp_key & 0xffffffffULL;
  unsigned long long lane_part =
      virtual_index == ~0U
          ? 0ULL
          : static_cast<unsigned long long>(
                virtual_index % gids_direct_io_virtual_warp_group_size());
  unsigned long long phase_part =
      ((warp_part & 0x003fffffULL) << 10) |
      (static_cast<unsigned long long>(phase & 0x1fU) << 5) | lane_part;
  return sm_part | phase_part;
}

unsigned gids_backend_t::gids_replay_ldst_issue_slots() const {
  unsigned issue_slots = 1;
  if (m_gpu && m_gpu->getShaderCoreConfig()) {
    const shader_core_config *shader_config = m_gpu->getShaderCoreConfig();
    unsigned clock_slots = shader_config->mem_unit_ports
                               ? shader_config->mem_unit_ports
                               : shader_config->mem_warp_parts;
    if (clock_slots == 0) clock_slots = 1;
    unsigned scheduler_slots = shader_config->sub_core_model
                                   ? shader_config->gpgpu_num_sched_per_core
                                   : 1;
    if (scheduler_slots == 0) scheduler_slots = 1;
    issue_slots = scheduler_slots * clock_slots;
  }
  if (issue_slots == 0) issue_slots = 1;
  return issue_slots;
}

unsigned long long gids_backend_t::issue_gids_cache_slot_replay_ldst(
    const mem_fetch *data, unsigned long long cycle,
    unsigned long long bytes) {
  unsigned num_sms = m_gpu ? m_gpu->get_config().num_shader() : 1;
  if (num_sms == 0) num_sms = 1;
  if (s_gids_replay_ldst_sm_cycle.size() != num_sms ||
      s_gids_replay_ldst_sm_slots_used.size() != num_sms) {
    s_gids_replay_ldst_sm_cycle.assign(num_sms, 0);
    s_gids_replay_ldst_sm_slots_used.assign(num_sms, 0);
    s_gids_replay_ldst_warp_next_ready.clear();
  }

  unsigned sm_id = m_partition_id % num_sms;
  unsigned warp_id = 0;
  if (m_gids_virtual_warp_key_override != 0) {
    unsigned long long encoded_sm =
        (m_gids_virtual_warp_key_override >> 32) & 0xffffffffULL;
    if (encoded_sm > 0) sm_id = static_cast<unsigned>((encoded_sm - 1) % num_sms);
    warp_id = static_cast<unsigned>(m_gids_virtual_warp_key_override &
                                    0xffffffffULL);
  } else if (data) {
    sm_id = data->get_sid() % num_sms;
    warp_id = data->get_wid();
  } else {
    warp_id = (1U << 20) + m_partition_id;
  }

  unsigned issue_slots = gids_replay_ldst_issue_slots();
  unsigned long long warp_key =
      (static_cast<unsigned long long>(sm_id) << 32) | warp_id;
  unsigned long long warp_ready =
      s_gids_replay_ldst_warp_next_ready[warp_key];
  unsigned long long issue_cycle = std::max(cycle, warp_ready);
  unsigned long long requested_cycle = cycle;

  while (true) {
    if (s_gids_replay_ldst_sm_cycle[sm_id] != issue_cycle) {
      s_gids_replay_ldst_sm_cycle[sm_id] = issue_cycle;
      s_gids_replay_ldst_sm_slots_used[sm_id] = 0;
    }
    if (s_gids_replay_ldst_sm_slots_used[sm_id] < issue_slots) {
      s_gids_replay_ldst_sm_slots_used[sm_id]++;
      break;
    }
    issue_cycle++;
  }

  unsigned long long issue_done = issue_cycle + 1;
  s_gids_replay_ldst_warp_next_ready[warp_key] = issue_done;
  m_gids_shader_replay_ldst_instructions++;
  m_gids_shader_replay_ldst_issue_cycles++;
  if (issue_cycle > requested_cycle) {
    unsigned long long wait = issue_cycle - requested_cycle;
    m_gids_shader_replay_ldst_wait_cycles += wait;
    m_gids_shader_replay_ldst_max_wait_cycles =
        std::max(m_gids_shader_replay_ldst_max_wait_cycles, wait);
  }
  (void)bytes;
  return issue_done;
}

unsigned long long gids_backend_t::gids_bam_nanosleep_cycles(
    unsigned long long ns) const {
  if (!m_gids_bam_nanosleep_ns) return ns;
  // ceil(ns * f_core / 1e9); ns <= 256 and f_core < 2^33 keep the product
  // well inside 64 bits.
  return (ns * m_gids_bam_core_clock_hz + 999999999ULL) / 1000000000ULL;
}

unsigned long long gids_backend_t::apply_gids_bam_lock_spin(
    unsigned long long cycle, unsigned long long lock_ready_cycle,
    gids_control_event_kind_t kind, unsigned long long lock_bytes,
    unsigned queue_id, unsigned long long lock_index, const mem_fetch *data,
    std::vector<gids_control_event_t *> *retry_reads,
    unsigned long long *retries, unsigned long long *backoff_cycles,
    unsigned long long *max_backoff_cycles) {
  if (lock_ready_cycle <= cycle) return cycle;

  bool emit_reads = m_gids_bam_lock_retry_reads && queue_id != ~0U;
  unsigned long long retry_cycle = cycle;
  unsigned long long slept_cycles = 0;
  unsigned long long rounds = 0;
  unsigned long long ns = 8;
  while (retry_cycle < lock_ready_cycle) {
    if (emit_reads) {
      // The failed `word.load()` of this round; its return (local control
      // memory) precedes the sleep, as in the device loop.
      gids_control_event_t *read_event = NULL;
      unsigned long long read_ready = schedule_gids_control_memory_ready(
          retry_cycle, lock_bytes, kind, false, queue_id, lock_index, data,
          NULL, &read_event);
      m_gids_bam_lock_retry_reads_issued++;
      if (read_event && retry_reads) retry_reads->push_back(read_event);
      retry_cycle = std::max(retry_cycle, read_ready);
    }
    unsigned long long sleep_cycles = gids_bam_nanosleep_cycles(ns);
    retry_cycle += sleep_cycles;
    slept_cycles += sleep_cycles;
    rounds++;
    if (ns < 256) {
      ns *= 2;
      if (ns > 256) ns = 256;
    }
  }

  *retries += rounds;
  *backoff_cycles += slept_cycles;
  *max_backoff_cycles = std::max(*max_backoff_cycles, retry_cycle - cycle);
  return retry_cycle;
}

unsigned long long gids_backend_t::apply_gids_bam_queue_lock_backoff(
    unsigned long long cycle, unsigned long long lock_ready_cycle,
    unsigned queue_id, unsigned long long lock_index, const mem_fetch *data,
    std::vector<gids_control_event_t *> *retry_reads) {
  return apply_gids_bam_lock_spin(
      cycle, lock_ready_cycle, GIDS_CONTROL_BAM_QUEUE_LOCK,
      std::max(1ULL, m_gids_bam_queue_lock_bytes), queue_id, lock_index, data,
      retry_reads, &m_gids_bam_queue_lock_retries,
      &m_gids_bam_queue_lock_backoff_cycles,
      &m_gids_bam_queue_lock_max_backoff_cycles);
}

unsigned long long gids_backend_t::apply_gids_bam_cq_pos_lock_backoff(
    unsigned long long cycle, unsigned long long lock_ready_cycle,
    unsigned queue_id, unsigned long long lock_index, const mem_fetch *data,
    std::vector<gids_control_event_t *> *retry_reads) {
  return apply_gids_bam_lock_spin(
      cycle, lock_ready_cycle, GIDS_CONTROL_BAM_CQ_POS_LOCK,
      std::max(1ULL, m_gids_bam_queue_lock_bytes), queue_id, lock_index, data,
      retry_reads, &m_gids_bam_cq_pos_lock_retries,
      &m_gids_bam_cq_pos_lock_backoff_cycles,
      &m_gids_bam_cq_pos_lock_max_backoff_cycles);
}

void gids_backend_t::record_gids_pcie_request(
    gids_pcie_event_kind_t kind, unsigned long long bytes) {
  if (kind >= GIDS_PCIE_COUNT) return;
  m_gids_pcie_requests[kind]++;
  m_gids_pcie_bytes[kind] += bytes;
}

gids_backend_t::gids_pcie_fabric_lane_t
gids_backend_t::gids_pcie_fabric_lane(gids_pcie_event_kind_t kind) const {
  switch (kind) {
    case GIDS_PCIE_MMIO_DOORBELL:
      return GIDS_PCIE_FABRIC_MMIO;
    case GIDS_PCIE_SQE_FETCH:
    case GIDS_PCIE_PRP_FETCH:
    case GIDS_PCIE_WRITE_DATA_DMA:
      return GIDS_PCIE_FABRIC_GPU_TO_DEVICE;
    case GIDS_PCIE_READ_DATA_DMA:
    case GIDS_PCIE_CQE_WRITE:
      return GIDS_PCIE_FABRIC_DEVICE_TO_GPU;
    default:
      return GIDS_PCIE_FABRIC_GPU_TO_DEVICE;
  }
}

unsigned gids_backend_t::gids_pcie_fabric_lane_count(
    gids_pcie_fabric_lane_t lane) const {
  switch (lane) {
    case GIDS_PCIE_FABRIC_GPU_TO_DEVICE:
      return std::max(1U, m_gids_pcie_fabric_g2d_lanes);
    case GIDS_PCIE_FABRIC_DEVICE_TO_GPU:
      return std::max(1U, m_gids_pcie_fabric_d2g_lanes);
    case GIDS_PCIE_FABRIC_MMIO:
      return std::max(1U, m_gids_pcie_fabric_mmio_lanes);
    default:
      return 1;
  }
}

unsigned long long gids_backend_t::schedule_gids_pcie_fabric_ready(
    unsigned long long dispatch_cycle, gids_pcie_event_kind_t kind,
    unsigned long long bytes) {
  if (kind >= GIDS_PCIE_COUNT) return dispatch_cycle;
  record_gids_pcie_request(kind, bytes);
  if (s_gids_pcie_fabric_next_ready.size() != GIDS_PCIE_FABRIC_COUNT) {
    s_gids_pcie_fabric_next_ready.assign(
        GIDS_PCIE_FABRIC_COUNT, std::vector<unsigned long long>());
  }

  gids_pcie_fabric_lane_t lane = gids_pcie_fabric_lane(kind);
  unsigned lane_count = gids_pcie_fabric_lane_count(lane);
  if (s_gids_pcie_fabric_next_ready[lane].size() != lane_count) {
    s_gids_pcie_fabric_next_ready[lane].assign(lane_count, 0);
  }
  if (s_gids_pcie_fabric_busy_intervals.size() != GIDS_PCIE_FABRIC_COUNT) {
    s_gids_pcie_fabric_busy_intervals.assign(
        GIDS_PCIE_FABRIC_COUNT,
        std::vector<std::map<unsigned long long, unsigned long long> >());
  }
  if (s_gids_pcie_fabric_busy_intervals[lane].size() != lane_count) {
    s_gids_pcie_fabric_busy_intervals[lane].assign(
        lane_count, std::map<unsigned long long, unsigned long long>());
  }
  unsigned long long service_cycles = m_gids_pcie_fabric_base_cycles;
  if (bytes > 0 && m_gids_pcie_fabric_bytes_per_cycle > 0) {
    service_cycles +=
        (bytes + m_gids_pcie_fabric_bytes_per_cycle - 1) /
        m_gids_pcie_fabric_bytes_per_cycle;
  }
  if (bytes > 0 && service_cycles == 0) service_cycles = 1;

  const auto transfer = gids::io::reserve(
      s_gids_pcie_fabric_busy_intervals[lane], dispatch_cycle, service_cycles);
  const unsigned selected_lane = transfer.lane;
  const unsigned long long start_cycle = transfer.start;
  unsigned long long queue_delay =
      start_cycle >= dispatch_cycle ? start_cycle - dispatch_cycle : 0;
  const unsigned long long ready_cycle = transfer.end;
  if (service_cycles > 0) {
    s_gids_pcie_fabric_next_ready[lane][selected_lane] =
        std::max(s_gids_pcie_fabric_next_ready[lane][selected_lane],
                 ready_cycle);
  }

  m_gids_pcie_fabric_events[lane]++;
  m_gids_pcie_fabric_bytes[lane] += bytes;
  m_gids_pcie_fabric_service_cycles[lane] += service_cycles;
  m_gids_pcie_fabric_queue_delay_cycles[lane] += queue_delay;
  m_gids_pcie_fabric_max_queue_delay[lane] =
      std::max(m_gids_pcie_fabric_max_queue_delay[lane], queue_delay);
  return ready_cycle;
}

void gids_backend_t::drain_completed() {
  for (std::deque<completed_req_t>::iterator it = m_completed.begin();
       it != m_completed.end() && !m_returnq->full();) {
    if (it->ready_cycle > now()) {
      ++it;
      continue;
    }
    mem_fetch *data = it->req;
    it = m_completed.erase(it);
    complete(data);
  }
}

bool gids_backend_t::is_gids_request(const mem_fetch *data) const {
  unsigned long long storage_page = 0;
  return gids_request_storage_page(data, &storage_page);
}

bool gids_backend_t::gids_request_storage_page(
    const mem_fetch *data, unsigned long long *storage_page) const {
  return gids_request_storage_mapping(data, storage_page, NULL);
}

bool gids_backend_t::gids_request_storage_mapping(
    const mem_fetch *data, unsigned long long *storage_page,
    unsigned long long *page_offset) const {
  if (!m_gids_enabled || data == NULL) return false;
  if ((data->is_gids_backend_request() || data->is_gids_pre_l2_direct()) &&
      data->has_gids_storage_page()) {
    if (storage_page) *storage_page = data->get_gids_storage_page();
    if (page_offset) {
      *page_offset = data->has_gids_storage_page_offset()
                         ? data->get_gids_storage_page_offset()
                         : gids_page_offset(data->get_addr());
    }
    return true;
  }
  return gids_addr_range_to_mapping(data->get_addr(), gids_request_bytes(data),
                                    storage_page, page_offset);
}

bool gids_backend_t::gids_addr_to_page(
    unsigned long long addr, unsigned long long *storage_page) const {
  return gids_addr_range_to_page(addr, 1, storage_page);
}

bool gids_backend_t::gids_addr_range_to_page(
    unsigned long long addr, unsigned long long bytes,
    unsigned long long *storage_page) const {
  return gids_addr_range_to_mapping(addr, bytes, storage_page, NULL);
}

bool gids_backend_t::gids_addr_range_to_mapping(
    unsigned long long addr, unsigned long long bytes,
    unsigned long long *storage_page,
    unsigned long long *page_offset) const {
  if (!m_gids_enabled) return false;
  unsigned long long page_size =
      m_gids_cache_page_size == 0 ? 1 : m_gids_cache_page_size;
  if (bytes == 0) bytes = 1;
  if (m_gids_storage_api_explicit || !m_gids_storage_window_file.empty()) {
    reload_gids_storage_windows_if_needed();
    for (std::vector<gids_storage_window_t>::const_iterator it =
             m_gids_storage_windows.begin();
         it != m_gids_storage_windows.end(); ++it) {
      unsigned long long offset = 0;
      if (!range_contains_span(it->base, it->size, addr, bytes, &offset)) {
        continue;
      }
      if (storage_page) {
        *storage_page = it->storage_page_base + offset / page_size;
      }
      if (page_offset) *page_offset = offset % page_size;
      return true;
    }
    static bool debug_window_lookup =
        env_bool("GIDS_DEBUG_WINDOW_LOOKUP", false);
    static unsigned long long debug_window_lookup_prints = 0;
    if (debug_window_lookup && debug_window_lookup_prints < 64) {
      printf("GIDS_DEBUG window_lookup_miss partition=%u addr=0x%llx "
             "bytes=%llu window_count=%zu window_bytes=%llu loaded_once=%u "
             "mtime=%lld size_on_disk=%lld reloads=%llu fallback=%u\n",
             m_partition_id, addr, bytes, m_gids_storage_windows.size(),
             m_gids_storage_window_bytes,
             m_gids_storage_window_loaded_once ? 1 : 0,
             m_gids_storage_window_mtime, m_gids_storage_window_size_on_disk,
             m_gids_storage_window_reloads,
             m_gids_storage_window_fallback_legacy ? 1 : 0);
      for (std::vector<gids_storage_window_t>::const_iterator it =
               m_gids_storage_windows.begin();
           it != m_gids_storage_windows.end(); ++it) {
        printf("GIDS_DEBUG window partition=%u base=0x%llx size=0x%llx "
               "storage_page_base=%llu\n",
               m_partition_id, it->base, it->size, it->storage_page_base);
      }
      debug_window_lookup_prints++;
    }
    if (m_gids_storage_api_explicit || !m_gids_storage_window_fallback_legacy ||
        !m_gids_storage_windows.empty()) {
      return false;
    }
  }
  bool legacy_range_all = m_gids_storage_size == 0;
  if (legacy_range_all) {
    if (storage_page) *storage_page = addr / page_size;
    if (page_offset) *page_offset = addr % page_size;
    return true;
  }

  unsigned long long offset = 0;
  if (!range_contains_span(m_gids_storage_base, m_gids_storage_size, addr,
                           bytes, &offset)) {
    return false;
  }
  if (storage_page) {
    *storage_page = offset / page_size;
  }
  if (page_offset) *page_offset = offset % page_size;
  return true;
}

void gids_backend_t::reload_gids_storage_windows_if_needed() const {
  if (!m_gids_enabled) return;
  if (m_gids_storage_api_explicit) {
    std::vector<gids::api::storage_registration> registrations;
    if (!gids::api::simulator_storage_registry().snapshot_if_changed(
            &m_gids_storage_api_generation, &registrations)) return;
    std::vector<gids_storage_window_t> windows;
    unsigned long long total_bytes = 0;
    for (const gids::api::storage_registration &entry : registrations) {
      windows.push_back(gids_storage_window_t(
          entry.address, entry.bytes, entry.storage_offset / m_gids_cache_page_size));
      total_bytes += entry.bytes;
    }
    m_gids_storage_windows.swap(windows);
    m_gids_storage_window_bytes = total_bytes;
    m_gids_storage_window_loaded_once = true;
    m_gids_storage_window_reloads++;
    m_gids_cache_prepopulate_done = false;
    // Prepopulation remains once per shared cache, before its first use.
    // Later registrations are cold; resetting occupied native slots here
    // would violate replay/cache invalidation ownership.
    prepopulate_gids_cache_from_windows();
    return;
  }
  if (m_gids_storage_window_file.empty()) return;
  unsigned long long current_cycle = now();
  if (m_gids_storage_window_loaded_once &&
      !m_gids_storage_windows.empty() &&
      m_gids_storage_window_reload_cycles != 0 &&
      current_cycle < m_gids_storage_window_next_reload_cycle) {
    return;
  }
  m_gids_storage_window_next_reload_cycle =
      current_cycle + m_gids_storage_window_reload_cycles;

  struct stat st;
  if (stat(m_gids_storage_window_file.c_str(), &st) != 0) {
    if (m_gids_storage_window_loaded_once &&
        !m_gids_storage_windows.empty()) {
      m_gids_storage_windows.clear();
      m_gids_storage_window_bytes = 0;
      m_gids_storage_window_reloads++;
    }
    m_gids_storage_window_mtime = -1;
    m_gids_storage_window_size_on_disk = -1;
    m_gids_storage_window_loaded_once = true;
    return;
  }

  long long mtime = static_cast<long long>(st.st_mtime);
  long long size_on_disk = static_cast<long long>(st.st_size);
  if (m_gids_storage_window_loaded_once && !m_gids_storage_windows.empty() &&
      m_gids_storage_window_mtime == mtime &&
      m_gids_storage_window_size_on_disk == size_on_disk) {
    return;
  }

  std::ifstream input(m_gids_storage_window_file.c_str());
  if (!input.good()) {
    if (m_gids_storage_window_strict) {
      printf("GIDS failed to open storage window file: %s\n",
             m_gids_storage_window_file.c_str());
      abort();
    }
    return;
  }

  std::vector<gids_storage_window_t> windows;
  unsigned long long total_bytes = 0;
  unsigned long long next_storage_page = 0;
  unsigned long long malformed = 0;
  std::string line;
  while (std::getline(input, line)) {
    size_t comment = line.find('#');
    if (comment != std::string::npos) line.erase(comment);
    std::replace(line.begin(), line.end(), ',', ' ');
    std::istringstream tokens(line);
    std::string base_token;
    std::string size_token;
    std::string offset_token;
    if (!(tokens >> base_token)) continue;
    if (!(tokens >> size_token)) {
      malformed++;
      continue;
    }

    unsigned long long base = 0;
    unsigned long long size = 0;
    unsigned long long storage_offset = 0;
    bool has_offset = static_cast<bool>(tokens >> offset_token);
    bool ok = parse_u64_token(base_token, &base) &&
              parse_u64_token(size_token, &size);
    if (has_offset) {
      ok = ok && parse_u64_token(offset_token, &storage_offset);
    }
    if (!ok || size == 0) {
      malformed++;
      continue;
    }

    unsigned long long storage_page_base =
        has_offset ? storage_offset / m_gids_cache_page_size : next_storage_page;
    windows.push_back(gids_storage_window_t(base, size, storage_page_base));
    total_bytes += size;
    next_storage_page =
        storage_page_base +
        (size + m_gids_cache_page_size - 1) / m_gids_cache_page_size;
  }

  if (malformed != 0 && m_gids_storage_window_strict) {
    printf("GIDS malformed storage window lines: file=%s malformed=%llu\n",
           m_gids_storage_window_file.c_str(), malformed);
    abort();
  }

  m_gids_storage_windows.swap(windows);
  m_gids_storage_window_bytes = total_bytes;
  m_gids_cache_prepopulate_done = false;
  prepopulate_gids_cache_from_windows();
  m_gids_storage_window_malformed_lines += malformed;
  m_gids_storage_window_mtime = mtime;
  m_gids_storage_window_size_on_disk = size_on_disk;
  m_gids_storage_window_loaded_once = true;
  m_gids_storage_window_reloads++;
}

void gids_backend_t::prepopulate_gids_cache_from_windows() const {
  if (!m_gids_cache_prepopulate_windows || !m_gids_enabled ||
      m_gids_direct_io_mode || m_gids_storage_windows.empty() ||
      m_gids_cache_prepopulate_done || m_gids_cache_page_size == 0 ||
      m_gids_global_cache == NULL ||
      m_gids_global_cache->cache.empty()) {
    return;
  }
  if (m_gids_global_cache->prepopulate_done) {
    m_gids_cache_prepopulate_done = true;
    return;
  }

  std::vector<gids_cache_entry_t> &cache = m_gids_global_cache->cache;
  std::map<unsigned long long, unsigned> &tag_to_slot =
      m_gids_global_cache->tag_to_slot;
  for (size_t i = 0; i < cache.size(); ++i) {
    cache[i] = gids_cache_entry_t();
  }
  m_gids_global_cache->metadata_resident_current = 0;
  m_gids_global_cache->metadata_resident_max = 0;
  m_gids_global_cache->metadata_resident_entry_cycles = 0;
  m_gids_global_cache->metadata_busy_current = 0;
  m_gids_global_cache->metadata_busy_max = 0;
  m_gids_global_cache->metadata_busy_entry_cycles = 0;
  tag_to_slot.clear();
  unsigned long long next_slot = 0;
  unsigned long long loaded_pages = 0;
  for (std::vector<gids_storage_window_t>::const_iterator window =
           m_gids_storage_windows.begin();
       window != m_gids_storage_windows.end() && next_slot < cache.size();
       ++window) {
    unsigned long long pages =
        (window->size + m_gids_cache_page_size - 1) / m_gids_cache_page_size;
    for (unsigned long long page = 0; page < pages && next_slot < cache.size();
         ++page) {
      unsigned long long storage_page = window->storage_page_base + page;
      if (tag_to_slot.find(storage_page) != tag_to_slot.end()) continue;
      gids_cache_entry_t &entry = cache[static_cast<size_t>(next_slot)];
      entry = gids_cache_entry_t();
      entry.state = GIDS_PAGE_VALID;
      entry.state_flags = GIDS_PAGE_FLAG_VALID;
      entry.storage_page = storage_page;
      entry.refcount = 0;
      entry.page_ticket = ++m_gids_global_cache->page_ticket_next;
      entry.last_touch_cycle = now();
      entry.state_enter_cycle = now();
      entry.referenced = true;
      entry.pending_dirty = false;
      entry.waiters.clear();
      tag_to_slot[storage_page] = static_cast<unsigned>(next_slot);
      copy_gids_storage_page_to_cache_slot(static_cast<unsigned>(next_slot),
                                           storage_page);
      next_slot++;
      loaded_pages++;
    }
  }
  m_gids_global_cache->metadata_resident_current = loaded_pages;
  m_gids_global_cache->metadata_resident_max = loaded_pages;
  if (!cache.empty()) {
    m_gids_global_cache->clock_hand =
        static_cast<unsigned>(loaded_pages % cache.size());
  }
  m_gids_global_cache->prepopulate_done = true;
  m_gids_cache_prepopulate_done = true;
}

void gids_backend_t::record_gids_storage_window_access(
    const mem_fetch *data, bool matched) {
  if (!m_gids_enabled || data == NULL ||
      (!m_gids_storage_api_explicit && m_gids_storage_window_file.empty())) {
    return;
  }
  if (matched) {
    m_gids_storage_window_matched_accesses++;
  } else {
    m_gids_storage_window_unmatched_accesses++;
  }
}

unsigned gids_backend_t::gids_ssd_for_storage_page(
    unsigned long long storage_page, unsigned long long *local_page) const {
  unsigned controller_count = std::max(1U, m_gids_active_ssds);
  controller_count = std::min(controller_count, m_gids_num_queues);
  unsigned controller = 0;
  unsigned long long local = storage_page;
  if (m_gids_storage_data_mapping == "striped") {
    controller = static_cast<unsigned>(storage_page % controller_count);
    local = storage_page / controller_count;
  } else if (m_gids_storage_pages_per_ssd > 0) {
    controller = static_cast<unsigned>(
        (storage_page / m_gids_storage_pages_per_ssd) % controller_count);
    local = storage_page % m_gids_storage_pages_per_ssd;
  } else {
    controller = static_cast<unsigned>(storage_page % controller_count);
    local = storage_page / controller_count;
  }
  if (local_page) *local_page = local;
  return controller;
}

unsigned gids_backend_t::gids_queue_for_page(unsigned long long storage_page,
                                             const mem_fetch *data,
                                             unsigned sm_override) const {
  if (m_gids_num_queues == 0) return 0;
  if (m_gids_storage_queue_mapping == "bam_smid") {
    // BaM page_cache.h:1341/1274: the leader lane of every warp resident on
    // an SM picks SQ `get_smid() % n_qps` of the chosen controller, so all
    // warps of one SM share one QP per SSD.  The controller is the SSD that
    // holds the page under the data mapping; BaM's per-miss
    // `ctrl_counter->fetch_add(1) % n_ctrls` for REPLICATE ranges is not
    // reproduced here (separate knob).  The evicting warp's SM also picks the
    // dirty-victim write-back queue (page_cache.h:610/617), so callers pass
    // the requester for that path too.
    unsigned long long local_page = 0;
    const unsigned controller =
        gids_ssd_for_storage_page(storage_page, &local_page);
    const unsigned local_queue_count = gids_queue_count_for_ssd(controller);
    assert(local_queue_count != 0);
    const unsigned sm_id =
        sm_override != ~0U ? sm_override : (data ? data->get_sid() : ~0U);
    if (sm_id == ~0U) {
      // No originating SM (no mem_fetch, or an L2-generated write-back with
      // sid -1): keep the page rule on the same SSD and count the fallback.
      m_gids_queue_mapping_smid_fallbacks++;
      return gids_queue_base_for_ssd(controller) +
             static_cast<unsigned>(local_page % local_queue_count);
    }
    m_gids_queue_mapping_smid_choices++;
    return gids_queue_base_for_ssd(controller) + sm_id % local_queue_count;
  }
  if (m_gids_storage_queue_mapping == "ssd_data_mapping") {
    unsigned long long local_page = 0;
    const unsigned controller =
        gids_ssd_for_storage_page(storage_page, &local_page);
    const unsigned local_queue_count = gids_queue_count_for_ssd(controller);
    assert(local_queue_count != 0);
    return gids_queue_base_for_ssd(controller) +
           static_cast<unsigned>(local_page % local_queue_count);
  }
  return static_cast<unsigned>(storage_page % m_gids_num_queues);
}

unsigned gids_backend_t::gids_queue_count_for_ssd(unsigned ssd_id) const {
  if (m_gids_num_queues == 0 || m_gids_active_ssds == 0 ||
      ssd_id >= m_gids_active_ssds) {
    return 0;
  }
  const unsigned base = m_gids_num_queues / m_gids_active_ssds;
  const unsigned remainder = m_gids_num_queues % m_gids_active_ssds;
  return base + (ssd_id < remainder ? 1U : 0U);
}

unsigned gids_backend_t::gids_queue_base_for_ssd(unsigned ssd_id) const {
  if (m_gids_active_ssds == 0 || ssd_id >= m_gids_active_ssds) {
    return m_gids_num_queues;
  }
  const unsigned base = m_gids_num_queues / m_gids_active_ssds;
  const unsigned remainder = m_gids_num_queues % m_gids_active_ssds;
  return ssd_id * base + std::min(ssd_id, remainder);
}

unsigned gids_backend_t::gids_ssd_for_queue(unsigned queue_id) const {
  if (m_gids_num_queues == 0 || m_gids_active_ssds == 0) return 0;
  queue_id %= m_gids_num_queues;
  const unsigned base = m_gids_num_queues / m_gids_active_ssds;
  const unsigned remainder = m_gids_num_queues % m_gids_active_ssds;
  const unsigned wide_span = (base + 1U) * remainder;
  if (queue_id < wide_span) return queue_id / (base + 1U);
  assert(base != 0);
  return remainder + (queue_id - wide_span) / base;
}

unsigned gids_backend_t::gids_bam_ctrl_count() const {
  unsigned controller_count = std::max(1U, m_gids_active_ssds);
  return std::min(controller_count, std::max(1U, m_gids_num_queues));
}

unsigned long long gids_backend_t::gids_bam_ctrl_counter_fetch_add() {
  gids_global_cache_state_t *cache = m_gids_global_cache;
  assert(cache != NULL);
  return cache->ctrl_counter_next++;
}

unsigned gids_backend_t::gids_bam_ctrl_round_robin_queue(
    unsigned queue_id, unsigned long long ticket, const mem_fetch *data) const {
  // BaM page_cache.h:1152/1273: `ctrl = ctrl_counter % n_ctrls`, then the
  // queue inside that controller.  Under GIDS_STORAGE_QUEUE_MAPPING=bam_smid
  // that queue is `get_smid() % n_qps` of the chosen controller
  // (page_cache.h:1341), recomputed here from the requester's SM: the
  // page-derived queue_id only knows `sm % n_qps` of the HOME SSD, which
  // differs when the queue pairs split unevenly.  Without a resolvable SM
  // (no request, or an L2 write-back with sid -1) and under the page rules
  // the local index queue_id had in its own SSD's group is kept, so only
  // the SSD changes.
  if (m_gids_num_queues == 0) return 0;
  const unsigned controller =
      static_cast<unsigned>(ticket % gids_bam_ctrl_count());
  const unsigned local_queue_count = gids_queue_count_for_ssd(controller);
  assert(local_queue_count != 0);
  if (m_gids_storage_queue_mapping == "bam_smid") {
    const unsigned sm_id = data ? data->get_sid() : ~0U;
    if (sm_id != ~0U) {
      return gids_queue_base_for_ssd(controller) + sm_id % local_queue_count;
    }
  }
  const unsigned home_ssd = gids_ssd_for_queue(queue_id);
  const unsigned local_queue =
      (queue_id % m_gids_num_queues) - gids_queue_base_for_ssd(home_ssd);
  return gids_queue_base_for_ssd(controller) + local_queue % local_queue_count;
}

unsigned long long gids_backend_t::gids_storage_window_index_for_page(
    unsigned long long storage_page) const {
  if (m_gids_cache_page_size == 0) return 0;
  if (!m_gids_storage_api_explicit && m_gids_storage_window_file.empty()) {
    return 0;
  }
  reload_gids_storage_windows_if_needed();
  for (size_t i = 0; i < m_gids_storage_windows.size(); ++i) {
    const gids_storage_window_t &window = m_gids_storage_windows[i];
    unsigned long long pages =
        (window.size + m_gids_cache_page_size - 1) / m_gids_cache_page_size;
    if (storage_page >= window.storage_page_base &&
        storage_page < window.storage_page_base + pages) {
      return static_cast<unsigned long long>(i);
    }
  }
  return 0;
}

unsigned gids_backend_t::gids_direct_io_queue_for_request_peek(
    const mem_fetch *data, unsigned long long storage_page,
    unsigned sm_override) const {
  if (m_gids_num_queues == 0) return 0;
  if (data && data->gids_async_token) return data->gids_async_qp;
  unsigned controller_count = std::max(1U, m_gids_active_ssds);
  controller_count = std::min(controller_count, m_gids_num_queues);
  if (s_gids_direct_io_controller_queue_tickets.size() < controller_count) {
    s_gids_direct_io_controller_queue_tickets.resize(controller_count, 0);
  }
  if (m_gids_direct_io_queue_policy == "page_hash" ||
      m_gids_direct_io_queue_policy == "storage_page") {
    return gids_queue_for_page(storage_page, data, sm_override);
  }
  if (m_gids_direct_io_queue_policy == "bam_sm_mod") {
    unsigned sm_id =
        sm_override != ~0U ? sm_override : (data ? data->get_sid() : m_partition_id);
    return sm_id % m_gids_num_queues;
  }
  if (m_gids_direct_io_queue_policy == "bam_qp_interleaved") {
    const unsigned logical_qp = static_cast<unsigned>(
        s_gids_direct_io_queue_ticket % m_gids_num_queues);
    const unsigned controller = logical_qp % controller_count;
    const unsigned local_queue = logical_qp / controller_count;
    const unsigned local_queue_count = gids_queue_count_for_ssd(controller);
    assert(local_queue < local_queue_count);
    return gids_queue_base_for_ssd(controller) + local_queue;
  }
  if (m_gids_direct_io_queue_policy == "bam_ctrl_round_robin" ||
      m_gids_direct_io_queue_policy == "bam_ctrl_sm" ||
      m_gids_direct_io_queue_policy == "bam_ctrl_round_robin_sm_queue") {
    unsigned controller = 0;
    unsigned local_queue = 0;
    if (m_gids_direct_io_queue_policy == "bam_ctrl_sm") {
      unsigned sm_id =
          sm_override != ~0U ? sm_override : (data ? data->get_sid() : m_partition_id);
      controller = sm_id % controller_count;
    } else {
      controller = static_cast<unsigned>(
          s_gids_direct_io_controller_ticket % controller_count);
    }
    const unsigned local_queue_count = gids_queue_count_for_ssd(controller);
    assert(local_queue_count != 0);
    if (m_gids_direct_io_queue_policy ==
        "bam_ctrl_round_robin_sm_queue") {
      unsigned sm_id =
          sm_override != ~0U ? sm_override
                             : (data ? data->get_sid() : m_partition_id);
      local_queue = sm_id % local_queue_count;
    } else {
      local_queue = static_cast<unsigned>(
          s_gids_direct_io_controller_queue_tickets[controller] %
          local_queue_count);
    }
    return gids_queue_base_for_ssd(controller) + local_queue;
  }
  if (m_gids_direct_io_queue_policy != "bam_round_robin" &&
      m_gids_direct_io_queue_policy != "round_robin") {
    static bool warned = false;
    if (!warned) {
      printf("Unknown GIDS_DIRECT_IO_QUEUE_POLICY=%s; using "
             "bam_round_robin\n",
             m_gids_direct_io_queue_policy.c_str());
      warned = true;
    }
  }
  return static_cast<unsigned>(
      s_gids_direct_io_queue_ticket % m_gids_num_queues);
}

unsigned gids_backend_t::gids_direct_io_sm_from_virtual_warp_key(
    const mem_fetch *data, unsigned long long virtual_warp_key) const {
  if (virtual_warp_key != 0) {
    unsigned sm_plus_one = static_cast<unsigned>(virtual_warp_key >> 32);
    if (sm_plus_one > 0) return sm_plus_one - 1;
  }
  return data ? data->get_sid() : m_partition_id;
}

bool gids_backend_t::gids_direct_io_queue_binding_enabled() const {
  return m_gids_direct_io_queue_policy == "bam_round_robin" ||
         m_gids_direct_io_queue_policy == "round_robin" ||
         m_gids_direct_io_queue_policy == "bam_qp_interleaved" ||
         m_gids_direct_io_queue_policy == "bam_ctrl_round_robin" ||
         m_gids_direct_io_queue_policy == "bam_ctrl_sm" ||
         m_gids_direct_io_queue_policy == "bam_ctrl_round_robin_sm_queue" ||
         m_gids_direct_io_queue_policy == "bam_sm_mod";
}

unsigned gids_backend_t::gids_direct_io_queue_for_request(
    const mem_fetch *data, unsigned long long storage_page,
    unsigned sm_override) {
  unsigned queue_id =
      gids_direct_io_queue_for_request_peek(data, storage_page, sm_override);
  advance_gids_direct_io_queue_ticket(data, sm_override);
  record_gids_direct_io_queue_selection(queue_id);
  return queue_id;
}

void gids_backend_t::advance_gids_direct_io_queue_ticket(
    const mem_fetch *data, unsigned sm_override) {
  if (m_gids_num_queues > 0) {
    unsigned controller_count = std::max(1U, m_gids_active_ssds);
    controller_count = std::min(controller_count, m_gids_num_queues);
    if (s_gids_direct_io_controller_queue_tickets.size() <
        controller_count) {
      s_gids_direct_io_controller_queue_tickets.resize(controller_count, 0);
    }
    if (m_gids_direct_io_queue_policy == "bam_ctrl_round_robin") {
      unsigned controller = static_cast<unsigned>(
          s_gids_direct_io_controller_ticket % controller_count);
      s_gids_direct_io_controller_ticket++;
      s_gids_direct_io_controller_queue_tickets[controller]++;
    } else if (m_gids_direct_io_queue_policy == "bam_ctrl_sm") {
      unsigned sm_id =
          sm_override != ~0U ? sm_override : (data ? data->get_sid() : m_partition_id);
      unsigned controller = sm_id % controller_count;
      s_gids_direct_io_controller_queue_tickets[controller]++;
    } else if (m_gids_direct_io_queue_policy ==
               "bam_ctrl_round_robin_sm_queue") {
      s_gids_direct_io_controller_ticket++;
    } else if (m_gids_direct_io_queue_policy == "bam_round_robin" ||
               m_gids_direct_io_queue_policy == "round_robin" ||
               m_gids_direct_io_queue_policy == "bam_qp_interleaved" ||
               (m_gids_direct_io_queue_policy != "page_hash" &&
               m_gids_direct_io_queue_policy != "storage_page" &&
               m_gids_direct_io_queue_policy != "bam_sm_mod")) {
      s_gids_direct_io_queue_ticket++;
    }
  }
}

void gids_backend_t::record_gids_direct_io_queue_selection(
    unsigned queue_id) {
  if (queue_id < m_gids_direct_io_queue_selections.size()) {
    m_gids_direct_io_queue_selections[queue_id]++;
  }
}

unsigned gids_backend_t::gids_direct_io_commands_per_producer() const {
  if (m_gids_direct_io_producer_commands > 0) {
    return std::max(1U, m_gids_direct_io_producer_commands);
  }
  return std::max(1U, m_gids_direct_io_async_depth);
}

unsigned gids_backend_t::gids_direct_io_producer_residency(
    unsigned active_lanes) const {
  if (m_gids_direct_io_producer_residency > 0) {
    return m_gids_direct_io_producer_residency;
  }
  return std::max(1U, active_lanes);
}

unsigned gids_backend_t::gids_direct_io_virtual_warp_group_size() const {
  return 32;
}

unsigned gids_backend_t::gids_direct_io_virtual_warp_group_index(
    unsigned virtual_index) const {
  return virtual_index / gids_direct_io_virtual_warp_group_size();
}

unsigned long long gids_backend_t::gids_direct_io_virtual_warp_key(
    const mem_fetch *data, unsigned virtual_index) const {
  if (!data) return 0;
  unsigned num_sms = m_gpu ? m_gpu->get_config().num_shader() : 1;
  if (num_sms == 0) num_sms = 1;
  unsigned base_sm = data->get_sid() % num_sms;
  unsigned base_warp = data->get_wid();
  unsigned group_size = gids_direct_io_virtual_warp_group_size();
  if (group_size == 0) group_size = 1;
  unsigned long long virtual_group_index =
      static_cast<unsigned long long>(virtual_index / group_size);
  unsigned long long producer_span =
      std::max(1U, m_gids_direct_io_producer_residency);
  unsigned long long virtual_group_span =
      (producer_span + static_cast<unsigned long long>(group_size) - 1ULL) /
      static_cast<unsigned long long>(group_size);
  if (virtual_group_span == 0) virtual_group_span = 1;
  unsigned long long address_tag = data->get_addr() >> 5;
  address_tag ^= address_tag >> 17;
  address_tag ^= address_tag >> 31;
  unsigned long long warp_space =
      std::max(1ULL, static_cast<unsigned long long>(num_sms) * 2048ULL);
  unsigned long long virtual_warp_offset =
      virtual_group_index + (address_tag % warp_space) * virtual_group_span;
  unsigned virtual_sm =
      (base_sm + static_cast<unsigned>(virtual_warp_offset % num_sms)) %
      num_sms;
  unsigned virtual_warp =
      base_warp + static_cast<unsigned>(virtual_warp_offset / num_sms);
  return (static_cast<unsigned long long>(virtual_sm + 1) << 32) |
         static_cast<unsigned long long>(virtual_warp);
}

bool gids_backend_t::gids_direct_io_drain_quiesce_active() const {
  return m_gids_direct_io_mode && m_gids_direct_io_drain_mode != "producer_budget" &&
         m_gpu && m_gpu->gids_max_cycle_drain_active();
}

void gids_backend_t::add_gids_direct_io_pending_command(unsigned queue_id,
                                                        unsigned worker_id) {
  gids_global_queue_state_t &qs = gids_queue_state();
  if (queue_id < m_gids_direct_io_pending_by_queue.size()) {
    m_gids_direct_io_pending_by_queue[queue_id]++;
  }
  if (queue_id < qs.direct_io_pending_by_queue.size()) {
    qs.direct_io_pending_by_queue[queue_id]++;
  }
  if (worker_id < m_gids_direct_io_pending_by_worker.size()) {
    m_gids_direct_io_pending_by_worker[worker_id]++;
  }
  if (worker_id < qs.direct_io_pending_by_worker.size()) {
    qs.direct_io_pending_by_worker[worker_id]++;
  }
  m_gids_direct_io_pending_commands++;
  m_gids_direct_io_pending_commands_max =
      std::max(m_gids_direct_io_pending_commands_max,
               m_gids_direct_io_pending_commands);
  sample_gids_direct_io_queue_pressure();
}

void gids_backend_t::remove_gids_direct_io_pending_command(unsigned queue_id,
                                                           unsigned worker_id) {
  gids_global_queue_state_t &qs = gids_queue_state();
  if (queue_id < m_gids_direct_io_pending_by_queue.size() &&
      m_gids_direct_io_pending_by_queue[queue_id] > 0) {
    m_gids_direct_io_pending_by_queue[queue_id]--;
  }
  if (queue_id < qs.direct_io_pending_by_queue.size() &&
      qs.direct_io_pending_by_queue[queue_id] > 0) {
    qs.direct_io_pending_by_queue[queue_id]--;
  }
  if (worker_id < m_gids_direct_io_pending_by_worker.size() &&
      m_gids_direct_io_pending_by_worker[worker_id] > 0) {
    m_gids_direct_io_pending_by_worker[worker_id]--;
  }
  if (worker_id < qs.direct_io_pending_by_worker.size() &&
      qs.direct_io_pending_by_worker[worker_id] > 0) {
    qs.direct_io_pending_by_worker[worker_id]--;
  }
  if (m_gids_direct_io_pending_commands > 0) {
    m_gids_direct_io_pending_commands--;
  }
  sample_gids_direct_io_queue_pressure();
}

unsigned long long gids_backend_t::gids_direct_io_pending_for_queue(
    unsigned queue_id) const {
  const gids_global_queue_state_t &qs = gids_queue_state();
  if (queue_id < qs.direct_io_pending_by_queue.size()) {
    return qs.direct_io_pending_by_queue[queue_id];
  }
  if (queue_id >= m_gids_direct_io_pending_by_queue.size()) return 0;
  return m_gids_direct_io_pending_by_queue[queue_id];
}

unsigned long long gids_backend_t::gids_direct_io_pending_for_worker(
    unsigned worker_id) const {
  const gids_global_queue_state_t &qs = gids_queue_state();
  if (worker_id < qs.direct_io_pending_by_worker.size()) {
    return qs.direct_io_pending_by_worker[worker_id];
  }
  if (worker_id >= m_gids_direct_io_pending_by_worker.size()) return 0;
  return m_gids_direct_io_pending_by_worker[worker_id];
}

unsigned gids_backend_t::gids_swarmio_service_unit_for_queue(
    unsigned queue_id) const {
  return queue_id % m_gids_swarmio_num_service_units;
}

unsigned gids_backend_t::gids_swarmio_worker_for_queue(
    unsigned queue_id) const {
  unsigned service_unit = gids_swarmio_service_unit_for_queue(queue_id);
  unsigned local_worker =
      (queue_id / m_gids_swarmio_num_service_units) %
      m_gids_swarmio_workers_per_service_unit;
  return service_unit * m_gids_swarmio_workers_per_service_unit +
         local_worker;
}

unsigned gids_backend_t::gids_swarmio_service_unit_for_worker(
    unsigned worker_id) const {
  unsigned workers_per_service_unit =
      std::max(1U, m_gids_swarmio_workers_per_service_unit);
  return worker_id / workers_per_service_unit;
}

bool gids_backend_t::gids_storage_queue_full(unsigned queue_id) const {
  if (m_gids_storage_queue_depth == 0) return false;
  const gids_global_queue_state_t &qs = gids_queue_state();
  if (queue_id >= qs.storage_inflight_by_queue.size()) return true;
  return qs.storage_inflight_by_queue[queue_id] >=
         m_gids_storage_queue_depth;
}

bool gids_backend_t::gids_bam_queue_full(
    unsigned queue_id, bool require_free_cid,
    gids_bam_queue_status_t *status_out) const {
  gids_bam_queue_status_t status;
  const gids_global_queue_state_t &qs = gids_queue_state();
  if (queue_id >= qs.sq_occupancy.size() ||
      queue_id >= qs.cq_occupancy.size() ||
      queue_id >= qs.cid_occupancy.size()) {
    status.invalid = true;
    if (status_out) *status_out = status;
    return true;
  }
  m_gids_bam_queue_admission_checks++;
  if (m_gids_sq_depth > 0 &&
      qs.sq_occupancy[queue_id] >= m_gids_sq_depth) {
    m_gids_sq_full++;
    m_gids_bam_sq_admission_blocks++;
    status.sq_full = true;
  }
  if (m_gids_cq_depth > 0 &&
      qs.cq_occupancy[queue_id] >= m_gids_cq_depth) {
    m_gids_cq_full++;
    m_gids_bam_cq_admission_blocks++;
    status.cq_full = true;
  }
  if (require_free_cid && m_gids_cid_count > 0 &&
      qs.cid_occupancy[queue_id] >= m_gids_cid_count) {
    m_gids_cid_full++;
    m_gids_bam_cid_admission_blocks++;
    status.cid_full = true;
  }
  if (status_out) *status_out = status;
  return status.any_full();
}

bool gids_backend_t::gids_completion_cq_full(unsigned queue_id) const {
  if (m_gids_cq_depth == 0) return false;
  const gids_global_queue_state_t &qs = gids_queue_state();
  if (queue_id >= qs.cq_occupancy.size()) return true;
  if (qs.cq_occupancy[queue_id] < m_gids_cq_depth) return false;
  m_gids_cq_full++;
  return true;
}

bool gids_backend_t::gids_swarmio_worker_queue_full(
    unsigned queue_id) const {
  if (!gids_storage_uses_swarmio_artifact()) return false;
  if (m_gids_swarmio_worker_queue_size == 0) return false;
  unsigned worker_id = gids_swarmio_worker_for_queue(queue_id);
  const gids_global_queue_state_t &qs = gids_queue_state();
  if (worker_id >= qs.swarmio_worker_occupancy.size()) return true;
  return qs.swarmio_worker_occupancy[worker_id] >=
         m_gids_swarmio_worker_queue_size;
}

bool gids_backend_t::gids_swarmio_commit_queue_full(
    unsigned worker_id) const {
  if (!gids_storage_uses_swarmio_artifact()) return false;
  if (m_gids_swarmio_commit_queue_size == 0) return false;
  unsigned service_unit = gids_swarmio_service_unit_for_worker(worker_id);
  const gids_global_queue_state_t &qs = gids_queue_state();
  if (service_unit >= qs.swarmio_commit_queue_releases.size()) {
    return true;
  }
  return qs.swarmio_commit_queue_releases[service_unit].size() >=
         m_gids_swarmio_commit_queue_size;
}

unsigned long long gids_backend_t::gids_swarmio_commit_queue_next_release(
    unsigned worker_id) const {
  if (!gids_storage_uses_swarmio_artifact()) return 0;
  unsigned service_unit = gids_swarmio_service_unit_for_worker(worker_id);
  const gids_global_queue_state_t &qs = gids_queue_state();
  if (service_unit >= qs.swarmio_commit_queue_releases.size()) return 0;
  const std::deque<unsigned long long> &releases =
      qs.swarmio_commit_queue_releases[service_unit];
  return releases.empty() ? 0 : releases.front();
}

void gids_backend_t::account_gids_swarmio_commit_queue_wait(
    unsigned worker_id, unsigned long long cycle,
    unsigned long long *ready_cycle) {
  m_gids_swarmio_commit_queue_full++;
  unsigned long long next_release =
      gids_swarmio_commit_queue_next_release(worker_id);
  if (next_release <= cycle) return;
  unsigned long long wait_cycles = next_release - cycle;
  m_gids_swarmio_commit_queue_wait_events++;
  m_gids_swarmio_commit_queue_wait_cycles += wait_cycles;
  m_gids_swarmio_commit_queue_wait_max_cycles =
      std::max(m_gids_swarmio_commit_queue_wait_max_cycles, wait_cycles);
  if (ready_cycle && *ready_cycle < next_release) {
    *ready_cycle = next_release;
  }
}

void gids_backend_t::release_gids_swarmio_worker(unsigned worker_id) {
  if (!gids_storage_uses_swarmio_artifact()) return;
  gids_global_queue_state_t &qs = gids_queue_state();
  if (worker_id >= qs.swarmio_worker_occupancy.size() ||
      qs.swarmio_worker_occupancy[worker_id] == 0 ||
      qs.swarmio_worker_total_occupancy == 0) {
    fprintf(stderr,
            "GIDS SwarmIO worker release invariant failed: partition=%u "
            "worker=%u\n",
            m_partition_id, worker_id);
    abort();
  }
  qs.swarmio_worker_occupancy[worker_id]--;
  qs.swarmio_worker_total_occupancy--;
  if (worker_id < m_gids_swarmio_worker_occupancy.size() &&
      m_gids_swarmio_worker_occupancy[worker_id] > 0) {
    m_gids_swarmio_worker_occupancy[worker_id]--;
  }
  // Already-materialized storage issues have completed their producer/SQ
  // work and therefore own the oldest claim on the released worker slot.
  // Wake one of those first.  Only wake a dormant logical producer when no
  // storage issue is parked for this worker; otherwise both would race for a
  // single slot and recreate the high-QP retry scan this queue avoids.
  if (wake_gids_storage_issue_worker_waiters(worker_id, 1, now()) == 0) {
    wake_gids_direct_io_worker_waiters(worker_id, 1, now());
  }
}

bool gids_backend_t::gids_dram_cache_queue_full() const {
  if (m_gids_dram_cache_queue_depth == 0) return false;
  return (m_gids_dram_cache_events.size() +
          m_gids_dram_cache_deferred_events.size()) >=
         m_gids_dram_cache_queue_depth;
}

bool gids_backend_t::gids_dram_cache_uses_native() const {
  return m_gids_dram_cache_path == GIDS_DRAM_CACHE_NATIVE;
}

bool gids_backend_t::gids_control_uses_native() const {
  return m_gids_control_path == GIDS_CONTROL_NATIVE;
}

bool gids_backend_t::gids_storage_uses_swarmio_artifact() const {
  return m_gids_storage_backend_model == GIDS_STORAGE_SWARMIO_ARTIFACT;
}

bool gids_backend_t::gids_storage_uses_per_device_model() const {
  if (m_gids_storage_backend_model != GIDS_STORAGE_TARGET_SSD_ENVELOPE) {
    return false;
  }
  return m_gids_storage_device_model == "per_device" ||
         m_gids_storage_device_model == "PER_DEVICE";
}

// GIDS_STORAGE_DEVICE_OVERRIDES (M5, heterogeneous arrays): per-device
// envelope fields layered over the uniform *_PER_SSD values, so an array can
// pair devices of different classes (BaM's nvm_array_bench_two_asymetrical_ssds
// row: one Optane, one Samsung, REPLICATE round robin). Syntax:
//   "<device>:<field>=<value>[,<field>=<value>...][;<device>:...]"
// fields: read_latency / write_latency (core cycles), read_miops / write_miops,
// read_gbps / write_gbps / shared_gbps, read_jitter (cycles), controllers,
// controller_qdepth. Unset (default) leaves every device at the uniform
// values; an unknown device, field or a malformed value aborts.
void gids_backend_t::apply_gids_storage_device_overrides(
    unsigned device_id, gids::ssd_device_config *device) const {
  const char *spec = getenv("GIDS_STORAGE_DEVICE_OVERRIDES");
  if (!spec || !*spec) return;
  std::string text(spec);
  size_t start = 0;
  while (start < text.size()) {
    size_t end = text.find(';', start);
    if (end == std::string::npos) end = text.size();
    std::string entry = text.substr(start, end - start);
    start = end + 1;
    if (entry.empty()) continue;
    const size_t colon = entry.find(':');
    if (colon == std::string::npos) {
      fprintf(stderr, "GIDS_STORAGE_DEVICE_OVERRIDES: entry '%s' lacks '<device>:'\n", entry.c_str());
      abort();
    }
    char *endptr = NULL;
    const unsigned long target = strtoul(entry.c_str(), &endptr, 10);
    if (endptr != entry.c_str() + colon) {
      fprintf(stderr, "GIDS_STORAGE_DEVICE_OVERRIDES: bad device index in '%s'\n", entry.c_str());
      abort();
    }
    if (target >= m_gids_active_ssds) {
      fprintf(stderr, "GIDS_STORAGE_DEVICE_OVERRIDES: device %lu >= GIDS_ACTIVE_SSDS=%u\n",
              target, m_gids_active_ssds);
      abort();
    }
    if (target != device_id) continue;
    std::string fields = entry.substr(colon + 1);
    size_t fstart = 0;
    while (fstart < fields.size()) {
      size_t fend = fields.find(',', fstart);
      if (fend == std::string::npos) fend = fields.size();
      std::string field = fields.substr(fstart, fend - fstart);
      fstart = fend + 1;
      if (field.empty()) continue;
      const size_t eq = field.find('=');
      if (eq == std::string::npos) {
        fprintf(stderr, "GIDS_STORAGE_DEVICE_OVERRIDES: '%s' is not <field>=<value>\n", field.c_str());
        abort();
      }
      const std::string name = field.substr(0, eq);
      const std::string value_text = field.substr(eq + 1);
      errno = 0;
      char *vend = NULL;
      const double value = strtod(value_text.c_str(), &vend);
      if (errno || vend == value_text.c_str() || !vend || *vend || value < 0.0) {
        fprintf(stderr, "GIDS_STORAGE_DEVICE_OVERRIDES: bad value in '%s'\n", field.c_str());
        abort();
      }
      if (name == "read_latency") device->read_latency.base_cycles = static_cast<uint64_t>(value);
      else if (name == "write_latency") device->write_latency.base_cycles = static_cast<uint64_t>(value);
      else if (name == "read_jitter") device->read_latency.uniform_jitter_cycles = static_cast<uint64_t>(value);
      else if (name == "read_miops") device->read_iops = value * 1000000.0;
      else if (name == "write_miops") device->write_iops = value * 1000000.0;
      else if (name == "read_gbps") device->read_bandwidth_bytes_per_second = value * 1000000000.0;
      else if (name == "write_gbps") device->write_bandwidth_bytes_per_second = value * 1000000000.0;
      else if (name == "shared_gbps") device->shared_bandwidth_bytes_per_second = value * 1000000000.0;
      else if (name == "controllers") device->controller_count = static_cast<uint32_t>(value);
      else if (name == "controller_qdepth") device->controller_queue_depth = static_cast<uint32_t>(value);
      else {
        fprintf(stderr, "GIDS_STORAGE_DEVICE_OVERRIDES: unknown field '%s'\n", name.c_str());
        abort();
      }
      device->overridden = true;
    }
  }
  if (device->overridden) {
    printf("GIDS SSD device override: device=%u read_latency=%llu write_latency=%llu "
           "read_iops=%.17g write_iops=%.17g read_bps=%.17g write_bps=%.17g shared_bps=%.17g "
           "controllers=%u controller_qdepth=%u\n",
           device_id, static_cast<unsigned long long>(device->read_latency.base_cycles),
           static_cast<unsigned long long>(device->write_latency.base_cycles), device->read_iops,
           device->write_iops, device->read_bandwidth_bytes_per_second,
           device->write_bandwidth_bytes_per_second, device->shared_bandwidth_bytes_per_second,
           device->controller_count, device->controller_queue_depth);
  }
}

void gids_backend_t::init_gids_ssd_array_model() {
  if (g_gids_ssd_array) {
    init_gids_storage_service();
    return;
  }

  const std::string profile_id = env_str("GIDS_STORAGE_PROFILE_ID", "");
  std::string media_family, latency_semantics;
  uint64_t profile_request_bytes = 0;
  if (!profile_id.empty()) {
    media_family = env_str("GIDS_STORAGE_PROFILE_MEDIA", "");
    latency_semantics = env_str("GIDS_STORAGE_PROFILE_LATENCY_SEMANTICS", "");
    if (strcmp(env_str("GIDS_STORAGE_PROFILE_READ_ONLY", ""), "1") != 0 ||
        !parse_profile_request_bytes(getenv("GIDS_STORAGE_PROFILE_REQUEST_BYTES"),
                                     &profile_request_bytes)) {
      fprintf(stderr, "GIDS named storage profiles require "
                      "GIDS_STORAGE_PROFILE_READ_ONLY=1 and a positive decimal "
                      "GIDS_STORAGE_PROFILE_REQUEST_BYTES\n");
      abort();
    }
    if (m_gids_storage_target_unit_bytes != profile_request_bytes) {
      fprintf(stderr, "GIDS profile request size must equal the calibrated "
                      "storage target IOPS unit: request=%llu unit=%llu\n",
              static_cast<unsigned long long>(profile_request_bytes),
              m_gids_storage_target_unit_bytes);
      abort();
    }
  }

  gids::ssd_array_config array_config;
  array_config.core_clock_hz = 1000000000ULL;
  if (m_gpu && m_gpu->get_config().get_core_freq() > 0) {
    array_config.core_clock_hz = m_gpu->get_config().get_core_freq();
  }
  array_config.num_queues = m_gids_num_queues;
  array_config.aggregate_target_miops =
      gids_storage_effective_target_miops();

  const double target_partition_divisor = static_cast<double>(
      std::max(1U, m_gids_storage_target_partitions));
  if (m_gids_storage_shared_bandwidth_gbps > 0.0) {
    array_config.aggregate_shared_bandwidth_bytes_per_second =
        m_gids_storage_shared_bandwidth_gbps * 1000000000.0 /
        target_partition_divisor;
  }
  if (m_gids_storage_read_target_miops > 0.0) {
    array_config.aggregate_read_iops =
        m_gids_storage_read_target_miops * 1000000.0 /
        target_partition_divisor;
  }
  if (m_gids_storage_write_target_miops > 0.0) {
    array_config.aggregate_write_iops =
        m_gids_storage_write_target_miops * 1000000.0 /
        target_partition_divisor;
  }
  if (m_gids_storage_read_bandwidth_gbps > 0.0) {
    array_config.aggregate_read_bandwidth_bytes_per_second =
        m_gids_storage_read_bandwidth_gbps * 1000000000.0 /
        target_partition_divisor;
  }
  if (m_gids_storage_write_bandwidth_gbps > 0.0) {
    array_config.aggregate_write_bandwidth_bytes_per_second =
        m_gids_storage_write_bandwidth_gbps * 1000000000.0 /
        target_partition_divisor;
  }

  array_config.devices.reserve(m_gids_active_ssds);
  for (unsigned device_id = 0; device_id < m_gids_active_ssds; ++device_id) {
    gids::ssd_device_config device;
    device.device_id = device_id;
    std::ostringstream name;
    if (!profile_id.empty()) name << profile_id << "-";
    name << "ssd" << device_id;
    device.name = name.str();
    if (!profile_id.empty()) {
      device.profile_id = profile_id;
      device.media_family = media_family;
      device.latency_semantics = latency_semantics;
      device.profile_request_bytes = profile_request_bytes;
      device.profile_read_only = true;
    }
    device.controller_count = m_gids_storage_controllers_per_ssd;
    device.controller_queue_depth = m_gids_storage_controller_queue_depth;
    device.read_iops = m_gids_storage_read_miops_per_ssd * 1000000.0;
    device.write_iops = m_gids_storage_write_miops_per_ssd * 1000000.0;
    device.shared_bandwidth_bytes_per_second =
        m_gids_storage_shared_bandwidth_gbps_per_ssd * 1000000000.0;
    device.read_bandwidth_bytes_per_second =
        m_gids_storage_read_bandwidth_gbps_per_ssd * 1000000000.0;
    device.write_bandwidth_bytes_per_second =
        m_gids_storage_write_bandwidth_gbps_per_ssd * 1000000000.0;
    device.read_latency.base_cycles = m_gids_storage_read_latency;
    device.read_latency.uniform_jitter_cycles =
        m_gids_storage_read_jitter_cycles;
    device.read_latency.tail_extra_cycles =
        m_gids_storage_read_tail_extra_cycles;
    device.read_latency.tail_probability_ppm =
        m_gids_storage_read_tail_probability_ppm;
    device.read_latency.seed = m_gids_storage_tail_seed;
    device.write_latency.base_cycles = m_gids_storage_write_latency;
    device.write_latency.uniform_jitter_cycles =
        m_gids_storage_write_jitter_cycles;
    device.write_latency.tail_extra_cycles =
        m_gids_storage_write_tail_extra_cycles;
    device.write_latency.tail_probability_ppm =
        m_gids_storage_write_tail_probability_ppm;
    device.write_latency.seed = m_gids_storage_tail_seed ^ 0x5752495445ULL;
    apply_gids_storage_device_overrides(device_id, &device);
    array_config.devices.push_back(device);
  }

  // Preserve BaM's contiguous QP groups per SSD.  When QP count is not a
  // multiple of SSD count, distribute the remainder over the lowest SSD IDs
  // (QP128/SSD10 => 13 x 8 + 12 x 2).  Never wrap nonexistent tail QPs back
  // to SSD0: that silently destroys the product-count scaling experiment.
  // Controller selection within an SSD is striped across its actual local
  // QPs so an explicit multi-controller product can expose parallel service.
  array_config.queue_mapping.reserve(m_gids_num_queues);
  for (unsigned queue_id = 0; queue_id < m_gids_num_queues; ++queue_id) {
    const unsigned device_id = gids_ssd_for_queue(queue_id);
    const unsigned local_queue =
        queue_id - gids_queue_base_for_ssd(device_id);
    unsigned controller_id =
        local_queue % m_gids_storage_controllers_per_ssd;
    array_config.queue_mapping.push_back(
        gids::ssd_queue_mapping{queue_id, device_id, controller_id});
  }

  try {
    g_gids_ssd_array.reset(new gids::ssd_array_model(array_config));
  } catch (const std::exception &error) {
    fprintf(stderr, "GIDS SSD array configuration failed: %s\n",
            error.what());
    abort();
  }
  if (!profile_id.empty()) {
    for (const gids::ssd_device_config &device : g_gids_ssd_array->config().devices) {
      printf("GIDS SSD profile: device=%u id=%s media=%s request_bytes=%llu "
             "read_only=1 latency_semantics=%s core_clock_hz=%llu "
             "controllers=%u controller_qdepth=%u shared_iops=%.17g "
             "read_iops=%.17g write_iops=%.17g "
             "shared_bandwidth_bytes_per_second=%.17g "
             "read_bandwidth_bytes_per_second=%.17g "
             "write_bandwidth_bytes_per_second=%.17g "
             "read_latency=%llu write_latency=%llu\n",
             device.device_id, device.profile_id.c_str(),
             device.media_family.c_str(),
             static_cast<unsigned long long>(device.profile_request_bytes),
             device.latency_semantics.c_str(),
             static_cast<unsigned long long>(g_gids_ssd_array->config().core_clock_hz),
             device.controller_count, device.controller_queue_depth,
             device.shared_iops, device.read_iops, device.write_iops,
             device.shared_bandwidth_bytes_per_second,
             device.read_bandwidth_bytes_per_second,
             device.write_bandwidth_bytes_per_second,
             static_cast<unsigned long long>(device.read_latency.base_cycles),
             static_cast<unsigned long long>(device.write_latency.base_cycles));
    }
    fflush(stdout);
  }
  init_gids_storage_service();
}

unsigned long long gids_backend_t::gids_storage_service_core_clock_hz() const {
  if (g_gids_ssd_array) return g_gids_ssd_array->config().core_clock_hz;
  if (m_gpu && m_gpu->get_config().get_core_freq() > 0) {
    return m_gpu->get_config().get_core_freq();
  }
  return 1000000000ULL;
}

// GIDS_STORAGE_SERVICE: build the process-global service in front of the
// SSD array once the array exists.  The envelope wraps the array (not a
// copy), so the `GIDS SSD array` / `GIDS SSD device` statistics keep
// counting the same object; the trace and hybrid kinds read
// GIDS_STORAGE_TRACE_FILE at construction and fail closed on a malformed or
// missing file.  GIDS_STORAGE_TRACE_RECORD opens the recorder.
void gids_backend_t::init_gids_storage_service() {
  if (g_gids_storage_service ||
      m_gids_storage_service_kind == GIDS_STORAGE_SERVICE_LEGACY) {
    return;
  }
  if (!g_gids_ssd_array) return;
  gids::envelope_storage_service_config_t envelope_config;
  envelope_config.core_clock_hz = g_gids_ssd_array->config().core_clock_hz;
  envelope_config.iops_unit_bytes =
      m_gids_storage_target_unit_bytes == 0 ? 1
                                            : m_gids_storage_target_unit_bytes;
  const char *trace_path = env_str("GIDS_STORAGE_TRACE_FILE", "");
  std::unique_ptr<gids::gids_storage_service_t> service;
  try {
    switch (m_gids_storage_service_kind) {
      case GIDS_STORAGE_SERVICE_ENVELOPE:
        service.reset(new gids::gids_envelope_storage_service_t(
            g_gids_ssd_array.get(), envelope_config));
        break;
      case GIDS_STORAGE_SERVICE_TRACE:
        if (!trace_path[0]) {
          fprintf(stderr,
                  "GIDS_STORAGE_SERVICE=trace requires "
                  "GIDS_STORAGE_TRACE_FILE=<path>\n");
          abort();
        }
        service.reset(new gids::gids_trace_storage_service_t(trace_path));
        break;
      case GIDS_STORAGE_SERVICE_HYBRID: {
        if (!trace_path[0]) {
          fprintf(stderr,
                  "GIDS_STORAGE_SERVICE=hybrid requires "
                  "GIDS_STORAGE_TRACE_FILE=<path> (the reference)\n");
          abort();
        }
        std::unique_ptr<gids::gids_storage_service_t> primary(
            new gids::gids_envelope_storage_service_t(g_gids_ssd_array.get(),
                                                      envelope_config));
        std::unique_ptr<gids::gids_storage_service_t> reference(
            new gids::gids_trace_storage_service_t(trace_path));
        service.reset(new gids::gids_hybrid_storage_service_t(
            std::move(primary), std::move(reference),
            env_u64("GIDS_STORAGE_HYBRID_SAMPLE_EVERY", 1)));
        break;
      }
      case GIDS_STORAGE_SERVICE_LEGACY:
        return;
    }
  } catch (const std::exception &error) {
    fprintf(stderr, "GIDS storage service configuration failed: %s\n",
            error.what());
    abort();
  }
  const char *record_path = env_str("GIDS_STORAGE_TRACE_RECORD", "");
  if (record_path[0]) {
    g_gids_storage_trace_record = fopen(record_path, "w");
    if (!g_gids_storage_trace_record) {
      fprintf(stderr, "GIDS_STORAGE_TRACE_RECORD=%s cannot be opened for "
                      "writing\n",
              record_path);
      abort();
    }
    g_gids_storage_trace_record_path = record_path;
    fprintf(g_gids_storage_trace_record,
            "# GIDS storage trace: lba n_blocks latency_ns (block_size=%llu "
            "service=%s core_clock_hz=%llu)\n",
            m_gids_storage_block_size, service->name(),
            static_cast<unsigned long long>(envelope_config.core_clock_hz));
  }
  g_gids_storage_service = std::move(service);
  printf("GIDS storage service: storage_service=%s service_name=%s "
         "core_clock_hz=%llu iops_unit_bytes=%llu block_size=%llu "
         "trace_file=%s trace_record=%s\n",
         storage_service_kind_name(m_gids_storage_service_kind),
         g_gids_storage_service->name(),
         static_cast<unsigned long long>(envelope_config.core_clock_hz),
         static_cast<unsigned long long>(envelope_config.iops_unit_bytes),
         m_gids_storage_block_size, trace_path[0] ? trace_path : "none",
         record_path[0] ? record_path : "none");
  fflush(stdout);
}

// GIDS_STORAGE_SERVICE: the service side of try_schedule_gids_per_device_ssd.
// The command is submitted at the doorbell time (now), the service's
// prediction supplies the same fields the inline path read from
// ssd_array_model::schedule, and the shared accounting places the PCIe read
// DMA and the statistics exactly as legacy does; the completion event itself
// is created when the completion pops (cycle_gids_storage_service).
bool gids_backend_t::submit_gids_storage_service_request(
    gids_storage_issue_event_t *event, unsigned long long *ready_cycle) {
  if (!g_gids_storage_service) init_gids_storage_service();
  if (!g_gids_storage_service) {
    fprintf(stderr, "GIDS_STORAGE_SERVICE=%s has no service instance\n",
            storage_service_name());
    abort();
  }
  const unsigned long long hz = gids_storage_service_core_clock_hz();
  const unsigned long long block_size =
      m_gids_storage_block_size == 0 ? 512 : m_gids_storage_block_size;
  const unsigned long long bytes =
      event->bytes == 0 ? m_gids_cache_page_size : event->bytes;

  gids::gids_storage_request_t request;
  request.id = ++g_gids_storage_service_next_id;
  request.lba = (event->storage_page * m_gids_cache_page_size) / block_size;
  const unsigned long long n_blocks = (bytes + block_size - 1) / block_size;
  request.n_blocks = static_cast<uint32_t>(
      std::min<unsigned long long>(n_blocks, 0xffffffffULL));
  request.is_write = event->is_write;
  request.queue_id = event->queue_id;
  request.controller = gids_ssd_for_queue(event->queue_id);
  if (event->is_write) {
    request.origin = gids::STORAGE_ORIGIN_WRITEBACK;
  } else if (event->direct_completion) {
    request.origin = gids::STORAGE_ORIGIN_DIRECT_IO;
  } else if (event->second_read_completion) {
    request.origin = gids::STORAGE_ORIGIN_SECOND_READ;
  } else {
    request.origin = gids::STORAGE_ORIGIN_PAGE_FILL;
  }
  request.issue_ps = gids::cycles_to_ps(now(), hz);
  request.size_bytes = bytes;
  request.tag = event->storage_page ^
                (static_cast<unsigned long long>(event->queue_id) << 48) ^
                (event->is_write ? (1ULL << 63) : 0ULL);
  request.prior_queue_ps = gids::cycles_to_ps(
      now() >= event->ssd_arrival_cycle ? now() - event->ssd_arrival_cycle
                                        : 0,
      hz);
  if (event->req && !event->req->get_inst().empty()) {
    request.instruction_key = event->req->get_inst().get_uid();
  } else {
    request.instruction_key = 0;
  }

  int64_t retry_ps = -1;
  if (!g_gids_storage_service->submit(request, &retry_ps)) {
    m_gids_storage_service_refused++;
    if (retry_ps < 0 || gids::ps_to_cycle(retry_ps, hz) <= now()) {
      fprintf(stderr,
              "GIDS SSD controller-full retry has no future release: "
              "queue=%u cycle=%llu\n",
              event->queue_id, now());
      abort();
    }
    if (!event->ssd_controller_waiting) {
      event->ssd_controller_waiting = true;
      m_gids_ssd_controller_full_waits++;
    }
    event->dispatch_cycle = gids::ps_to_cycle(retry_ps, hz);
    return false;
  }
  m_gids_storage_service_submitted++;

  gids::gids_storage_completion_t predicted;
  if (!g_gids_storage_service->predict_completion(request.id, &predicted)) {
    fprintf(stderr,
            "GIDS_STORAGE_SERVICE=%s (%s) offers no completion prediction for "
            "request %llu; the time-ordered host-side placement path is not "
            "implemented (AccelSim2-GIDS/gids/docs/storage_service_interface.md)"
            "\n",
            storage_service_name(), g_gids_storage_service->name(),
            static_cast<unsigned long long>(request.id));
    abort();
  }
  if (g_gids_storage_trace_record) {
    const long long latency_ps =
        static_cast<long long>(predicted.done_ps - request.issue_ps);
    fprintf(g_gids_storage_trace_record, "%llu %u %lld.%03lld\n",
            static_cast<unsigned long long>(request.lba), request.n_blocks,
            latency_ps / 1000, latency_ps % 1000);
    fflush(g_gids_storage_trace_record);
  }
  const unsigned long long ssd_ready_cycle =
      gids::ps_to_cycle(predicted.done_ps, hz);
  event->ssd_service_request_id = request.id;
  event->ssd_service_ready_cycle = ssd_ready_cycle;
  *ready_cycle = account_gids_per_device_ssd_result(
      event, bytes,
      gids::gids_envelope_storage_service_t::iops_units_for(
          bytes, m_gids_storage_target_unit_bytes),
      gids::ps_to_cycle(predicted.service_ps, hz),
      gids::ps_to_cycle(predicted.media_ps, hz),
      gids::ps_to_cycle(predicted.queue_ps, hz), ssd_ready_cycle);
  return true;
}

void gids_backend_t::park_gids_storage_service_request(
    const gids_storage_issue_event_t &event, unsigned long long dispatch_cycle,
    unsigned long long ready_cycle, unsigned long long poll_start_cycle) {
  gids_storage_service_parked_t parked;
  parked.owner = this;
  parked.request_id = event.ssd_service_request_id;
  parked.submit_cycle = now();
  parked.ssd_ready_cycle = event.ssd_service_ready_cycle;
  parked.dispatch_cycle = dispatch_cycle;
  parked.ready_cycle = ready_cycle;
  parked.poll_start_cycle = poll_start_cycle;
  parked.event = event;
  parked.event.control_dependencies.clear();
  if (!s_gids_storage_service_parked
           .insert(std::make_pair(parked.request_id, parked))
           .second) {
    fprintf(stderr,
            "GIDS storage service request %llu parked twice\n",
            static_cast<unsigned long long>(parked.request_id));
    abort();
  }
  m_gids_storage_service_parked++;
  m_gids_storage_service_parked_max =
      std::max(m_gids_storage_service_parked_max,
               m_gids_storage_service_parked);
}

// A popped completion: the service must land on the cycle it predicted
// (the bit-identity contract of the envelope), then the deferred fill /
// write / direct event is created with the placement computed at dispatch.
void gids_backend_t::complete_gids_storage_service_request(
    const gids_storage_service_parked_t &parked,
    const gids::gids_storage_completion_t &completion) {
  const unsigned long long hz = gids_storage_service_core_clock_hz();
  const unsigned long long visible_cycle =
      gids::ps_to_cycle(completion.done_ps, hz);
  if (visible_cycle != parked.ssd_ready_cycle) {
    m_gids_storage_service_prediction_mismatches++;
    fprintf(stderr,
            "GIDS storage service %s completed request %llu at cycle %llu "
            "(done_ps=%lld) but predicted cycle %llu\n",
            g_gids_storage_service ? g_gids_storage_service->name() : "none",
            static_cast<unsigned long long>(parked.request_id), visible_cycle,
            static_cast<long long>(completion.done_ps),
            parked.ssd_ready_cycle);
    abort();
  }
  if (now() > visible_cycle) {
    m_gids_storage_service_late_visibility++;
    m_gids_storage_service_late_visibility_cycles += now() - visible_cycle;
  }
  m_gids_storage_service_completed++;
  if (m_gids_storage_service_parked > 0) m_gids_storage_service_parked--;
  insert_gids_storage_completion_event(parked.event, parked.dispatch_cycle,
                                       parked.ready_cycle,
                                       parked.poll_start_cycle);
}

// Once per backend cycle (and after every storage-issue pass, where a
// zero-latency completion would otherwise wait for the next cycle): let the
// service reach now and pull every completion whose device-done time has
// passed -- O(pending completions), the service returns at the first one
// still in the future.  Every partition calls it; the envelope's advance_to
// is idempotent within a cycle so the SSD array advances once, as before.
void gids_backend_t::cycle_gids_storage_service() {
  if (!g_gids_storage_service) return;
  const unsigned long long hz = gids_storage_service_core_clock_hz();
  g_gids_storage_service->advance_to(gids::cycles_to_ps(now(), hz));
  gids::gids_storage_completion_t completion;
  while (g_gids_storage_service->pop_completion(&completion)) {
    std::map<unsigned long long, gids_storage_service_parked_t>::iterator
        found = s_gids_storage_service_parked.find(completion.id);
    if (found == s_gids_storage_service_parked.end()) {
      fprintf(stderr,
              "GIDS storage service %s completed unknown request %llu\n",
              g_gids_storage_service->name(),
              static_cast<unsigned long long>(completion.id));
      abort();
    }
    gids_storage_service_parked_t parked = found->second;
    s_gids_storage_service_parked.erase(found);
    parked.owner->complete_gids_storage_service_request(parked, completion);
  }
}

unsigned long long gids_backend_t::gids_cache_addr(
    unsigned slot, unsigned long long page_offset) const {
  if (m_gids_cache_page_size == 0) return m_gids_dram_cache_base;
  page_offset %= m_gids_cache_page_size;
  return m_gids_dram_cache_base +
         static_cast<unsigned long long>(slot) * m_gids_cache_page_size +
         page_offset;
}

unsigned long long gids_backend_t::gids_control_addr(
    gids_control_event_kind_t kind, unsigned queue_id,
    unsigned long long index) const {
  // Operation and memory object are different identities. The CQ producer and
  // GPU poll consumer, and the SQ writer and device fetch, share physical cells.
  if (m_gids_control_shared_addresses) {
    if (kind == GIDS_CONTROL_CQ_POLL) kind = GIDS_CONTROL_CQ_ENTRY;
    if (kind == GIDS_CONTROL_SWARMIO_SQ_FETCH) kind = GIDS_CONTROL_SQ_ENTRY;
    if (kind == GIDS_CONTROL_BAM_CLOCK_HAND) index = 0;
  }
  if (m_gids_control_addr_layout == GIDS_CONTROL_ADDR_LEGACY_PARTITION_STRIDE) {
    const unsigned long long partition_stride = 0x10000000ULL;
    const unsigned long long kind_stride = 0x01000000ULL;
    const unsigned long long queue_stride = 0x00010000ULL;
    unsigned long long local_offset =
        static_cast<unsigned long long>(m_partition_id) * partition_stride +
        static_cast<unsigned long long>(kind) * kind_stride +
        static_cast<unsigned long long>(queue_id) * queue_stride;
    return m_gids_control_base + local_offset + index;
  }

  if (m_gids_control_addr_layout == GIDS_CONTROL_ADDR_BAM_BUFFERED) {
    const unsigned long long align = 64ULL * 1024ULL;
    const unsigned long long kind_align = 2ULL * 1024ULL * 1024ULL;
    // BaM allocates queue-metadata buffers separately with cudaMalloc. CUDA
    // allocations are at least 256-byte aligned. The old 128-byte color stride
    // did not reach A100's dramid@8 channel-select bit, so eight logical colors
    // collapsed onto four memory partitions.
    const unsigned long long chunk_color =
        std::max<unsigned long long>(
            std::max(1U, m_gids_control_buffer_alignment),
            std::max(1U, m_gids_control_native_req_bytes));
    const unsigned mem_partitions =
        m_config ? std::max(1U, m_config->m_n_mem) : 8U;
    const unsigned long long color_pad =
        static_cast<unsigned long long>(mem_partitions + 1) * chunk_color;
    const unsigned long long queue_count =
        static_cast<unsigned long long>(std::max(1U, m_gids_num_queues));

    auto buffered_kind_span =
        [&](gids_control_event_kind_t span_kind) -> unsigned long long {
      unsigned long long per_queue_span =
          gids_control_region_per_queue_span(span_kind);
      if (per_queue_span != 0) {
        unsigned long long queue_stride =
            align_up_u64(per_queue_span + color_pad, align);
        return queue_stride * queue_count;
      }
      unsigned long long region_span = gids_control_region_span(span_kind);
      return align_up_u64(region_span + color_pad, align);
    };

    unsigned long long kind_base = 0;
    for (unsigned i = 0; i < static_cast<unsigned>(kind); ++i) {
      kind_base += align_up_u64(
          buffered_kind_span(static_cast<gids_control_event_kind_t>(i)),
          kind_align);
    }

    unsigned long long per_queue_span =
        gids_control_region_per_queue_span(kind);
    unsigned long long local_index = index;
    unsigned long long queue_offset = 0;
    unsigned color_queue = queue_id;
    if (per_queue_span != 0) {
      unsigned long long queue_stride =
          align_up_u64(per_queue_span + color_pad, align);
      queue_offset =
          (static_cast<unsigned long long>(queue_id) % queue_count) *
          queue_stride;
      local_index %= per_queue_span;
    } else {
      unsigned long long region_span = gids_control_region_span(kind);
      if (region_span != 0) local_index %= region_span;
      color_queue = 0;
    }

    unsigned color = (static_cast<unsigned>(kind) * 7U + color_queue * 3U + 1U) %
                     mem_partitions;
    unsigned long long color_offset =
        static_cast<unsigned long long>(color) * chunk_color;
    return m_gids_control_base + kind_base + queue_offset + color_offset +
           local_index;
  }

  unsigned long long per_queue_span =
      gids_control_region_per_queue_span(kind);
  unsigned long long region_span = gids_control_region_span(kind);
  unsigned long long queue_count =
      static_cast<unsigned long long>(std::max(1U, m_gids_num_queues));
  bool queue_scoped = region_span > per_queue_span;
  unsigned long long queue_offset = 0;
  unsigned long long local_index = index;
  if (queue_scoped) {
    queue_offset =
        (static_cast<unsigned long long>(queue_id) % queue_count) *
        per_queue_span;
    if (per_queue_span != 0) local_index %= per_queue_span;
  } else if (region_span != 0) {
    local_index %= region_span;
  }
  return m_gids_control_base + gids_control_region_base(kind) + queue_offset +
         local_index;
}

unsigned long long gids_backend_t::gids_control_region_per_queue_span(
    gids_control_event_kind_t kind) const {
  const unsigned long long padded = 32ULL;
  const unsigned sq = gids::v2::control_layout_depth(m_gids_sq_depth, m_gids_control_layout_reserve_depth);
  const unsigned cq = gids::v2::control_layout_depth(m_gids_cq_depth, m_gids_control_layout_reserve_depth);
  const unsigned cid = gids::v2::control_layout_depth(m_gids_cid_count, m_gids_control_layout_reserve_depth);
  switch (kind) {
    case GIDS_CONTROL_BAM_QUEUE_TICKET:
      return padded + sq * padded;
    case GIDS_CONTROL_BAM_QUEUE_LOCK:
      return 8ULL * padded +
             (static_cast<unsigned long long>(sq) + cq) * padded;
    case GIDS_CONTROL_BAM_CID_TICKET:
      return padded;
    case GIDS_CONTROL_BAM_CID_STATE:
      return cid * padded;
    case GIDS_CONTROL_BAM_CQ_POS_LOCK:
    case GIDS_CONTROL_BAM_CQ_HEAD_MARK:
      return cq * padded;
    case GIDS_CONTROL_BAM_CQ_TAIL:
      return padded;
    case GIDS_CONTROL_SQ_ENTRY:
    case GIDS_CONTROL_SWARMIO_SQ_FETCH:
      return sq * m_gids_sq_entry_bytes;
    case GIDS_CONTROL_CQ_ENTRY:
      return cq * m_gids_cq_entry_bytes;
    case GIDS_CONTROL_CQ_POLL:
      return cq * m_gids_cq_entry_bytes;
    case GIDS_CONTROL_SQ_DOORBELL:
    case GIDS_CONTROL_CQ_DOORBELL:
      return m_gids_doorbell_bytes;
    case GIDS_CONTROL_BAM_SQ_HEAD:
      return padded;
    case GIDS_CONTROL_SWARMIO_COMMIT_DESC:
      return std::max(1U, m_gids_swarmio_commit_queue_size) *
             std::max(1ULL, m_gids_cq_entry_bytes);
    default:
      return 0;
  }
}

unsigned long long gids_backend_t::gids_control_region_span(
    gids_control_event_kind_t kind) const {
  const unsigned long long align = 64ULL * 1024ULL;
  const unsigned long long queue_count =
      static_cast<unsigned long long>(std::max(1U, m_gids_num_queues));
  unsigned long long per_queue_span =
      gids_control_region_per_queue_span(kind);
  if (per_queue_span != 0) {
    return align_up_u64(per_queue_span * queue_count, align);
  }

  unsigned long long page_entries =
      std::max<unsigned long long>(m_gids_cache_pages, 1024ULL * 1024ULL);
  switch (kind) {
    case GIDS_CONTROL_METADATA:
      return align_up_u64(
          std::max<unsigned long long>(page_entries * m_gids_metadata_bytes,
                                       16ULL * 1024ULL * 1024ULL),
          align);
    case GIDS_CONTROL_BAM_PAGE_STATE:
      return align_up_u64(page_entries * m_gids_bam_page_state_bytes, align);
    case GIDS_CONTROL_BAM_TLB_ENTRY:
      return align_up_u64(page_entries * m_gids_bam_tlb_entry_bytes, align);
    case GIDS_CONTROL_BAM_REFCOUNT:
      return align_up_u64(page_entries * m_gids_bam_refcount_bytes, align);
    case GIDS_CONTROL_BAM_SLOT_STATE:
      return align_up_u64(
          std::max(1ULL, m_gids_cache_pages) * m_gids_bam_slot_state_bytes,
          align);
    case GIDS_CONTROL_BAM_SLOT_LOCK:
      return align_up_u64(
          std::max(1ULL, m_gids_cache_pages) * 32ULL, align);
    case GIDS_CONTROL_BAM_CLOCK_HAND:
      return align_up_u64(64ULL, align);
    case GIDS_CONTROL_BAM_WARP_GROUP:
      return align_up_u64(1024ULL * 1024ULL * m_gids_bam_warp_group_bytes,
                          align);
    case GIDS_CONTROL_BAM_PRP_TABLE: {
      unsigned long long prp_entries = m_gids_bam_prp2_enabled ? 2ULL : 1ULL;
      return align_up_u64(
          std::max(1ULL, m_gids_cache_pages) * prp_entries *
              m_gids_bam_prp_entry_bytes,
          align);
    }
    case GIDS_CONTROL_BAM_NVM_CMD_HEADER:
    case GIDS_CONTROL_BAM_NVM_CMD_DATA_PTR:
    case GIDS_CONTROL_BAM_NVM_CMD_RW_BLKS:
      return align_up_u64(1024ULL * 1024ULL, align);
    case GIDS_CONTROL_BAM_PC_Q_HEAD:
    case GIDS_CONTROL_BAM_PC_Q_TAIL:
    case GIDS_CONTROL_BAM_PC_Q_LOCK:
    case GIDS_CONTROL_BAM_EXTRA_READS:
      return align_up_u64(64ULL, align);
    default:
      return align_up_u64(64ULL * 1024ULL, align);
  }
}

unsigned long long gids_backend_t::gids_control_region_base(
    gids_control_event_kind_t kind) const {
  unsigned long long offset = 0;
  for (unsigned i = 0; i < static_cast<unsigned>(kind); ++i) {
    offset += gids_control_region_span(
        static_cast<gids_control_event_kind_t>(i));
  }
  return offset;
}

unsigned long long gids_backend_t::gids_control_layout_fingerprint() const {
  unsigned long long hash = 14695981039346656037ULL;
  for (unsigned kind = 0; kind < GIDS_CONTROL_EVENT_KIND_COUNT; ++kind) {
    const auto object = static_cast<gids_control_event_kind_t>(kind);
    hash = gids::v2::layout_fingerprint_add(hash, gids_control_region_per_queue_span(object));
    hash = gids::v2::layout_fingerprint_add(hash, gids_control_region_span(object));
    for (unsigned queue = 0; queue < std::max(1U, m_gids_num_queues); ++queue) {
      hash = gids::v2::layout_fingerprint_add(hash, gids_control_addr(object, queue, 0));
    }
  }
  return hash;
}

const char *gids_backend_t::gids_control_addr_layout_name() const {
  switch (m_gids_control_addr_layout) {
    case GIDS_CONTROL_ADDR_BAM_BUFFERED:
      return "bam_buffered";
    case GIDS_CONTROL_ADDR_LEGACY_PARTITION_STRIDE:
      return "legacy_partition_stride";
    case GIDS_CONTROL_ADDR_BAM_CONTIGUOUS:
    default:
      return "bam_contiguous";
  }
}

unsigned long long gids_backend_t::gids_sq_in_ticket_offset() const {
  return 0;
}

unsigned long long gids_backend_t::gids_sq_ticket_slot_offset(
    unsigned long long sq_sequence) const {
  const unsigned long long padded = 32ULL;
  unsigned sq_ring_depth = std::max(1U, m_gids_sq_depth);
  unsigned long long ring_pos =
      m_gids_sq_depth == 0 ? 0 : (sq_sequence % sq_ring_depth);
  return padded + ring_pos * padded;
}

unsigned long long gids_backend_t::gids_sq_tail_mark_offset(
    unsigned long long sq_sequence) const {
  const unsigned long long padded = 32ULL;
  unsigned sq_ring_depth = std::max(1U, m_gids_sq_depth);
  unsigned long long ring_pos =
      m_gids_sq_depth == 0 ? 0 : (sq_sequence % sq_ring_depth);
  return 8ULL * padded + ring_pos * padded;
}

unsigned long long gids_backend_t::gids_queue_tail_lock_offset() const {
  const unsigned long long padded = 32ULL;
  return padded;
}

unsigned long long gids_backend_t::gids_queue_head_lock_offset() const {
  return 0;
}

unsigned long long gids_backend_t::gids_cid_ticket_offset() const {
  return 0;
}

unsigned long long gids_backend_t::gids_cid_state_offset(
    unsigned cid_id) const {
  const unsigned long long padded = 32ULL;
  unsigned cid_slots = std::max(1U, m_gids_cid_count);
  return (static_cast<unsigned long long>(cid_id) % cid_slots) * padded;
}

unsigned long long gids_backend_t::gids_page_offset(
    unsigned long long addr) const {
  if (m_gids_cache_page_size == 0) return 0;
  if (m_gids_storage_api_explicit || !m_gids_storage_window_file.empty()) {
    reload_gids_storage_windows_if_needed();
    for (std::vector<gids_storage_window_t>::const_iterator it =
             m_gids_storage_windows.begin();
         it != m_gids_storage_windows.end(); ++it) {
      unsigned long long range_end = it->base + it->size;
      bool in_range = false;
      if (range_end < it->base) {
        in_range = addr >= it->base || addr < range_end;
      } else {
        in_range = addr >= it->base && addr < range_end;
      }
      if (in_range) return (addr - it->base) % m_gids_cache_page_size;
    }
    if (m_gids_storage_api_explicit || !m_gids_storage_window_fallback_legacy ||
        !m_gids_storage_windows.empty()) {
      return addr % m_gids_cache_page_size;
    }
  }
  unsigned long long base = (m_gids_storage_size == 0) ? 0 : m_gids_storage_base;
  return (addr - base) % m_gids_cache_page_size;
}

bool gids_backend_t::gids_storage_page_source_addr(
    unsigned long long storage_page, unsigned long long *addr,
    unsigned long long *bytes) const {
  if (m_gids_cache_page_size == 0) return false;
  if (m_gids_storage_api_explicit || !m_gids_storage_window_file.empty()) {
    if (m_gids_storage_api_explicit) reload_gids_storage_windows_if_needed();
    for (std::vector<gids_storage_window_t>::const_iterator it =
             m_gids_storage_windows.begin();
         it != m_gids_storage_windows.end(); ++it) {
      unsigned long long pages =
          (it->size + m_gids_cache_page_size - 1) / m_gids_cache_page_size;
      if (storage_page < it->storage_page_base ||
          storage_page >= it->storage_page_base + pages) {
        continue;
      }
      unsigned long long page_index = storage_page - it->storage_page_base;
      unsigned long long window_offset = page_index * m_gids_cache_page_size;
      if (window_offset >= it->size) return false;
      if (addr) *addr = it->base + window_offset;
      if (bytes) {
        unsigned long long remaining = it->size - window_offset;
        *bytes = std::min<unsigned long long>(m_gids_cache_page_size, remaining);
      }
      return true;
    }
    return false;
  }

  unsigned long long base = (m_gids_storage_size == 0) ? 0 : m_gids_storage_base;
  unsigned long long storage_offset = storage_page * m_gids_cache_page_size;
  if (m_gids_storage_size != 0 && storage_offset >= m_gids_storage_size) {
    return false;
  }
  if (addr) *addr = base + storage_offset;
  if (bytes) {
    unsigned long long available = m_gids_cache_page_size;
    if (m_gids_storage_size != 0) {
      available = std::min<unsigned long long>(
          available, m_gids_storage_size - storage_offset);
    }
    *bytes = available;
  }
  return true;
}

void gids_backend_t::copy_gids_storage_page_to_cache_slot(
    unsigned slot, unsigned long long storage_page) const {
  if (m_gpu == NULL || m_gids_cache_page_size == 0) return;
  memory_space *global_mem = m_gpu->get_global_memory();
  if (global_mem == NULL) return;

  unsigned long long source_addr = 0;
  unsigned long long valid_bytes = 0;
  if (!gids_storage_page_source_addr(storage_page, &source_addr, &valid_bytes)) {
    return;
  }

  std::vector<unsigned char> page(
      static_cast<size_t>(m_gids_cache_page_size), 0);
  if (valid_bytes != 0) {
    global_mem->read(source_addr, static_cast<size_t>(valid_bytes),
                     &page[0]);
  }
  global_mem->write(gids_cache_addr(slot, 0),
                    static_cast<size_t>(m_gids_cache_page_size), &page[0],
                    NULL, NULL);
}

bool gids_backend_t::gids_request_spans_cache_page(
    const mem_fetch *data, unsigned long long *offset, unsigned long long *bytes,
    unsigned long long *page_remaining) const {
  if (!data || m_gids_cache_page_size == 0) return false;
  unsigned long long request_offset = gids_page_offset(data->get_addr());
  unsigned long long request_bytes = gids_request_bytes(data);
  unsigned long long remaining =
      request_offset < m_gids_cache_page_size
          ? m_gids_cache_page_size - request_offset
          : 0;
  if (offset) *offset = request_offset;
  if (bytes) *bytes = request_bytes;
  if (page_remaining) *page_remaining = remaining;
  return request_bytes > remaining;
}

std::vector<gids_backend_t::gids_request_chunk_t>
gids_backend_t::gids_request_chunks(const mem_fetch *data) const {
  std::vector<gids_request_chunk_t> chunks;
  if (!data) return chunks;
  unsigned long long request_bytes = gids_request_bytes(data);
  unsigned long long first_storage_page = 0;
  unsigned long long first_page_offset = 0;
  if (!gids_request_storage_mapping(data, &first_storage_page,
                                    &first_page_offset)) {
    return chunks;
  }
  if (m_gids_cache_page_size == 0) {
    chunks.push_back(gids_request_chunk_t(
        first_storage_page, 0, request_bytes,
        gids_queue_for_page(first_storage_page, data)));
    return chunks;
  }
  unsigned long long remaining = request_bytes;
  unsigned long long storage_page = first_storage_page;
  unsigned long long page_offset = first_page_offset;
  while (remaining > 0) {
    unsigned long long available =
        page_offset < m_gids_cache_page_size
            ? m_gids_cache_page_size - page_offset
            : m_gids_cache_page_size;
    if (available == 0) available = m_gids_cache_page_size;
    unsigned long long chunk_bytes = std::min(remaining, available);
    chunks.push_back(gids_request_chunk_t(
        storage_page, page_offset, chunk_bytes,
        gids_queue_for_page(storage_page, data)));
    remaining -= chunk_bytes;
    storage_page++;
    page_offset = 0;
  }
  return chunks;
}

unsigned long long gids_backend_t::gids_request_bytes(
    const mem_fetch *data) const {
  if (!data) return 32;
  unsigned bytes = data->get_data_size();
  return bytes == 0 ? 32 : bytes;
}

unsigned long long gids_backend_t::gids_storage_bytes_for_request(
    const mem_fetch *data) const {
  unsigned long long bytes = gids_request_bytes(data);
  // A scalar proxy load can stand for a full logical NVMe command. Keep its
  // transfer size separate from both the media LBA size and native HBM chunks.
  // Zero preserves legacy request-size inference; never truncate a GPU fetch.
  bytes = std::max(bytes, m_gids_direct_io_request_bytes);
  if (bytes == 0) bytes = m_gids_storage_block_size;
  unsigned long long blocks =
      (bytes + m_gids_storage_block_size - 1) / m_gids_storage_block_size;
  if (blocks == 0) blocks = 1;
  return blocks * m_gids_storage_block_size;
}

unsigned long long gids_backend_t::gids_warp_key_for_request(
    const mem_fetch *data) const {
  if (m_gids_virtual_warp_key_override != 0) {
    return m_gids_virtual_warp_key_override;
  }
  if (!data) return 0;
  unsigned num_sms = m_gpu ? m_gpu->get_config().num_shader() : 1;
  if (num_sms == 0) num_sms = 1;
  unsigned sm_id = data->get_sid() % num_sms;
  unsigned warp_id = data->get_wid();
  return (static_cast<unsigned long long>(sm_id + 1) << 32) | warp_id;
}

gids_backend_t::gids_control_event_t *
gids_backend_t::enqueue_gids_control_event(
    unsigned long long dispatch_cycle, unsigned long long addr,
    unsigned long long bytes, gids_control_event_kind_t event_kind,
    bool is_write, const mem_fetch *data,
    gids_control_event_t *issue_after_event) {
  if (!gids_control_uses_native()) return NULL;
  if (bytes == 0) bytes = 32;

  gids_control_event_t *event =
      new gids_control_event_t(dispatch_cycle, addr, bytes, event_kind,
                               is_write);
  assert(m_gids_next_dependency_event_sequence != ~0ULL);
  event->creation_sequence = ++m_gids_next_dependency_event_sequence;
  event->trace_parent_id = data ? data->get_request_uid() : 0;
  event->trace_io_id = m_gids_trace_active_io_id;
  trace_gids_control(event, "created", now());
  if (event->trace_parent_id)
    trace_gids_control(event, "link_parent", now());
  if (event->trace_io_id)
    gids_control_phase_trace_t::instance().record(
        "control", event->creation_sequence, "link_io_token", now(),
        m_partition_id, event->trace_io_id, event->addr,
        static_cast<unsigned>(event->kind), false, false, now());
  std::pair<std::map<unsigned long long, gids_control_event_t *>::iterator,
            bool>
      inserted = m_gids_control_events_by_creation.insert(
          std::make_pair(event->creation_sequence, event));
  assert(inserted.second);
  event->tpc = data ? data->get_tpc() : 0;
  unsigned long long warp_key = gids_warp_key_for_request(data);
  bool gpu_side_control_event =
      event_kind != GIDS_CONTROL_CQ_ENTRY &&
      event_kind != GIDS_CONTROL_SWARMIO_COMMIT_DESC &&
      event_kind != GIDS_CONTROL_SWARMIO_SQ_FETCH;
  if (gpu_side_control_event && warp_key != 0) {
    event->has_warp_key = true;
    event->warp_key = warp_key;
  }
  event->total_chunks =
      static_cast<unsigned>((bytes + m_gids_control_native_req_bytes - 1) /
                            m_gids_control_native_req_bytes);
  if (event->total_chunks == 0) event->total_chunks = 1;
  if (event_kind < GIDS_CONTROL_EVENT_KIND_COUNT) {
    if (m_gids_metadata_atomic_two_phase && gids_control_is_atomic(event)) {
      event->atomic_phase_chunks = event->total_chunks;
      event->total_chunks *= 2;
      ++m_gids_metadata_atomic_two_phase_events;
    }
    size_t kind_index = static_cast<size_t>(event_kind);
    m_gids_control_kind_requests[kind_index]++;
    m_gids_control_kind_bytes[kind_index] += bytes;
    m_gids_control_kind_chunks[kind_index] += event->total_chunks;
  }
  attach_gids_control_issue_dependency(event, issue_after_event);

  // Event construction can analytically run ahead of simulated time.  Keep
  // future/dependency-blocked operations outside finite admission until they
  // are actually eligible; the stable list owns their pointers while timed
  // and dependency callback indices provide O(wakeups) activation.
  event->control_pre_admission_waiting = true;
  m_gids_control_pre_admission_events.push_back(event);
  std::list<gids_control_event_t *>::iterator pre_it =
      m_gids_control_pre_admission_events.end();
  --pre_it;
  m_gids_control_pre_admission_iters[event] = pre_it;
  arm_gids_control_pre_admission(event, now());
  return event;
}

bool gids_backend_t::gids_control_admission_available() const {
  return m_gids_control_queue_depth == 0 ||
         m_gids_control_memory_pending < m_gids_control_queue_depth;
}

bool gids_backend_t::gids_control_pre_admission_ready(
    const gids_control_event_t *event,
    unsigned long long current_cycle) const {
  if (!event || event->dispatch_cycle > current_cycle) return false;
  for (size_t i = 0; i < event->issue_after_events.size(); ++i) {
    const gids_control_event_t *dependency = event->issue_after_events[i];
    if (!dependency) continue;
    if (dependency->ready_cycle == 0 ||
        dependency->ready_cycle > current_cycle) {
      return false;
    }
  }
  return true;
}

void gids_backend_t::remove_gids_control_pre_admission(
    gids_control_event_t *event) {
  if (!event || !event->control_pre_admission_waiting) return;
  std::map<gids_control_event_t *,
           std::multimap<unsigned long long,
                         gids_control_event_t *>::iterator>::iterator timed =
      m_gids_control_pre_admission_timed_iters.find(event);
  if (timed != m_gids_control_pre_admission_timed_iters.end()) {
    m_gids_control_pre_admission_timed_events.erase(timed->second);
    m_gids_control_pre_admission_timed_iters.erase(timed);
  }
  unregister_gids_control_issue_waiter(event);
  std::map<gids_control_event_t *,
           std::list<gids_control_event_t *>::iterator>::iterator found =
      m_gids_control_pre_admission_iters.find(event);
  if (found == m_gids_control_pre_admission_iters.end()) {
    fprintf(stderr,
            "GIDS pre-admission iterator missing: partition=%u kind=%u\n",
            m_partition_id, static_cast<unsigned>(event->kind));
    abort();
  }
  m_gids_control_pre_admission_events.erase(found->second);
  m_gids_control_pre_admission_iters.erase(found);
  event->control_pre_admission_waiting = false;
}

void gids_backend_t::queue_gids_control_for_admission(
    gids_control_event_t *event, unsigned long long ready_cycle) {
  if (!event) return;
  remove_gids_control_pre_admission(event);

  // Older ready operations retain priority.  This call is normally a no-op,
  // but makes same-cycle dependency callbacks deterministic when several
  // slots become available together.
  promote_gids_control_admission_waiters(ready_cycle);
  if (m_gids_control_admission_wait_events.empty() &&
      gids_control_admission_available()) {
    admit_gids_control_event(event, ready_cycle, false);
    return;
  }

  event->control_admission_waiting = true;
  event->control_admission_wait_start = ready_cycle;
  std::pair<std::set<gids_control_event_t *,
                     gids_creation_sequence_less_t<gids_control_event_t> >::iterator,
            bool>
      inserted = m_gids_control_admission_wait_events.insert(event);
  assert(inserted.second);
  m_gids_control_memory_full++;
  m_gids_control_admission_waits++;
  m_gids_control_admission_max_waiting =
      std::max<unsigned long long>(m_gids_control_admission_max_waiting,
                                   m_gids_control_admission_wait_events.size());
}

void gids_backend_t::arm_gids_control_pre_admission(
    gids_control_event_t *event, unsigned long long current_cycle) {
  if (!event || !event->control_pre_admission_waiting) return;

  std::map<gids_control_event_t *,
           std::multimap<unsigned long long,
                         gids_control_event_t *>::iterator>::iterator old_timed =
      m_gids_control_pre_admission_timed_iters.find(event);
  if (old_timed != m_gids_control_pre_admission_timed_iters.end()) {
    m_gids_control_pre_admission_timed_events.erase(old_timed->second);
    m_gids_control_pre_admission_timed_iters.erase(old_timed);
  }

  if (gids_control_pre_admission_ready(event, current_cycle)) {
    queue_gids_control_for_admission(event, current_cycle);
    return;
  }

  bool unknown_dependency = false;
  unsigned long long known_wake_cycle = event->dispatch_cycle;
  for (size_t i = 0; i < event->issue_after_events.size(); ++i) {
    gids_control_event_t *dependency = event->issue_after_events[i];
    if (!dependency) continue;
    if (dependency->ready_cycle == 0) {
      unknown_dependency = true;
    } else {
      known_wake_cycle = std::max(known_wake_cycle,
                                  dependency->ready_cycle);
    }
  }
  if (unknown_dependency) {
    register_gids_control_issue_waiter(event);
  } else {
    unregister_gids_control_issue_waiter(event);
  }
  if (known_wake_cycle > current_cycle) {
    std::multimap<unsigned long long, gids_control_event_t *>::iterator timed =
        m_gids_control_pre_admission_timed_events.insert(
            std::make_pair(known_wake_cycle, event));
    m_gids_control_pre_admission_timed_iters[event] = timed;
  }
}

void gids_backend_t::wake_gids_control_pre_admission_timed(
    unsigned long long current_cycle) {
  std::vector<gids_control_event_t *> ready;
  while (!m_gids_control_pre_admission_timed_events.empty()) {
    std::multimap<unsigned long long, gids_control_event_t *>::iterator it =
        m_gids_control_pre_admission_timed_events.begin();
    if (it->first > current_cycle) break;
    gids_control_event_t *event = it->second;
    m_gids_control_pre_admission_timed_events.erase(it);
    m_gids_control_pre_admission_timed_iters.erase(event);
    if (event && event->control_pre_admission_waiting) ready.push_back(event);
  }
  std::sort(ready.begin(), ready.end(),
            gids_creation_sequence_less_t<gids_control_event_t>());
  for (size_t i = 0; i < ready.size(); ++i) {
    arm_gids_control_pre_admission(ready[i], current_cycle);
  }
}

void gids_backend_t::admit_gids_control_event(
    gids_control_event_t *event, unsigned long long admission_cycle,
    bool from_wait_queue) {
  if (!event || event->control_admitted) return;
  if (!gids_control_admission_available()) {
    fprintf(stderr,
            "GIDS control admission invariant failed: partition=%u "
            "pending=%llu depth=%u\n",
            m_partition_id, m_gids_control_memory_pending,
            m_gids_control_queue_depth);
    abort();
  }

  if (from_wait_queue) {
    assert(event->control_admission_waiting);
    unsigned long long wait_cycles =
        admission_cycle >= event->control_admission_wait_start
            ? admission_cycle - event->control_admission_wait_start
            : 0;
    m_gids_control_admission_promotions++;
    m_gids_control_admission_wait_cycles += wait_cycles;
    m_gids_control_admission_max_wait_cycles =
        std::max(m_gids_control_admission_max_wait_cycles, wait_cycles);
  }
  event->control_admission_waiting = false;
  event->control_admitted = true;
  trace_gids_control(event, "admitted", admission_cycle);
  m_gids_control_memory_pending++;
  if (m_gids_control_queue_depth > 0 &&
      m_gids_control_memory_pending > m_gids_control_queue_depth) {
    fprintf(stderr,
            "GIDS control depth exceeded: partition=%u pending=%llu "
            "depth=%u\n",
            m_partition_id, m_gids_control_memory_pending,
            m_gids_control_queue_depth);
    abort();
  }
  m_gids_control_events.push_back(event);
  if (m_gids_control_next_scan_cycle == 0 ||
      event->dispatch_cycle < m_gids_control_next_scan_cycle) {
    m_gids_control_next_scan_cycle = event->dispatch_cycle;
  }
  m_gids_control_force_scan = true;
  m_gids_control_memory_max_pending =
      std::max<unsigned long long>(m_gids_control_memory_max_pending,
                                   m_gids_control_memory_pending);
}

void gids_backend_t::promote_gids_control_admission_waiters(
    unsigned long long admission_cycle) {
  while (!m_gids_control_admission_wait_events.empty() &&
         gids_control_admission_available()) {
    std::set<gids_control_event_t *,
             gids_creation_sequence_less_t<gids_control_event_t> >::iterator
        first = m_gids_control_admission_wait_events.begin();
    gids_control_event_t *event = *first;
    m_gids_control_admission_wait_events.erase(first);
    admit_gids_control_event(event, admission_cycle, true);
  }
}

void gids_backend_t::release_gids_control_admission(
    gids_control_event_t *event, unsigned long long release_cycle) {
  if (!event || !event->control_admitted) return;
  if (m_gids_control_memory_pending == 0) {
    fprintf(stderr,
            "GIDS control admission underflow: partition=%u kind=%u\n",
            m_partition_id, static_cast<unsigned>(event->kind));
    abort();
  }
  event->control_admitted = false;
  m_gids_control_memory_pending--;
  promote_gids_control_admission_waiters(release_cycle);
}

gids_backend_t::gids_dram_cache_event_t *
gids_backend_t::enqueue_gids_dram_cache_event(
    unsigned long long dispatch_cycle,
    gids_dram_cache_event_kind_t event_kind, mem_fetch *request,
    unsigned target_slot, unsigned long long storage_page,
    unsigned long long addr, unsigned long long bytes, bool is_write) {
  if (bytes == 0) bytes = 32;
  bool native_is_write = is_write;
  if (event_kind == GIDS_DRAM_CACHE_FILL) {
    native_is_write = true;
  } else if (event_kind == GIDS_DRAM_CACHE_DIRTY_WRITEBACK_READ) {
    native_is_write = false;
  }

  gids_backend_t::gids_dram_cache_event_t *event =
      new gids_backend_t::gids_dram_cache_event_t(
          dispatch_cycle, event_kind, request, target_slot, storage_page,
          addr, bytes, native_is_write);
  event->tpc = request ? request->get_tpc() : 0;
  event->native_chunk_bytes =
      m_gids_native_l2_replay && event_kind == GIDS_DRAM_CACHE_HIT_RETURN
          ? 32 : m_gids_dram_cache_native_req_bytes;

  if (gids_dram_cache_uses_native()) {
    m_gids_dram_cache_requests++;
    if (native_is_write) {
      m_gids_dram_cache_write_bytes += bytes;
    } else {
      m_gids_dram_cache_read_bytes += bytes;
    }
    event->total_chunks =
        static_cast<unsigned>((bytes + event->native_chunk_bytes - 1) /
                              event->native_chunk_bytes);
    if (event->total_chunks == 0) event->total_chunks = 1;
  } else {
    event->ready_cycle =
        schedule_gids_dram_cache_ready(dispatch_cycle, bytes, native_is_write);
    event->issue_started = true;
    event->total_chunks = 1;
    event->issued_chunks = 1;
    event->completed_chunks = 1;
    event->max_completion_cycle = event->ready_cycle;
  }

  std::deque<gids_dram_cache_event_t *> &target_queue =
      m_gids_dram_cache_iterating ? m_gids_dram_cache_deferred_events
                                  : m_gids_dram_cache_events;
  target_queue.push_back(event);
  m_gids_dram_cache_max_pending =
      std::max<unsigned long long>(m_gids_dram_cache_max_pending,
                                   m_gids_dram_cache_events.size() +
                                       m_gids_dram_cache_deferred_events.size());
  return event;
}

unsigned long long gids_backend_t::schedule_gids_dram_cache_ready(
    unsigned long long dispatch_cycle, unsigned long long bytes,
    bool is_write) {
  if (bytes == 0) bytes = 32;

  unsigned long long bandwidth_cycles = 0;
  if (m_gids_dram_cache_bw_bytes_per_cycle > 0) {
    bandwidth_cycles =
        (bytes + m_gids_dram_cache_bw_bytes_per_cycle - 1) /
        m_gids_dram_cache_bw_bytes_per_cycle;
    if (bandwidth_cycles == 0) bandwidth_cycles = 1;
  }
  unsigned long long service_cycles =
      m_gids_dram_cache_latency + bandwidth_cycles;

  unsigned long long start_cycle =
      std::max(dispatch_cycle, m_gids_dram_cache_next_ready);
  unsigned long long queue_delay =
      start_cycle >= dispatch_cycle ? start_cycle - dispatch_cycle : 0;
  unsigned long long ready_cycle = start_cycle + service_cycles;
  m_gids_dram_cache_next_ready = ready_cycle;

  m_gids_dram_cache_requests++;
  if (is_write) {
    m_gids_dram_cache_write_bytes += bytes;
  } else {
    m_gids_dram_cache_read_bytes += bytes;
  }
  m_gids_dram_cache_service_cycles += service_cycles;
  m_gids_dram_cache_queue_delay_cycles += queue_delay;
  m_gids_dram_cache_max_queue_delay =
      std::max(m_gids_dram_cache_max_queue_delay, queue_delay);
  return ready_cycle;
}

void gids_backend_t::schedule_gids_dram_cache_hit(
    mem_fetch *data, unsigned long long arrival_cycle,
    unsigned long long dispatch_cycle, unsigned long long storage_page,
    unsigned long long page_offset, unsigned long long bytes, bool is_write,
    bool ref_already_acquired) {
  const std::map<unsigned long long, unsigned> &tag_to_slot =
      gids_tag_to_slot_state();
  std::map<unsigned long long, unsigned>::const_iterator found =
      tag_to_slot.find(storage_page);
  unsigned slot = found == tag_to_slot.end() ? 0 : found->second;
  schedule_gids_cache_slot_replay(data, slot, storage_page, arrival_cycle,
                                  dispatch_cycle, page_offset, bytes, is_write,
                                  true, ref_already_acquired);
}

void gids_backend_t::schedule_gids_cache_slot_replay(
    mem_fetch *data, unsigned slot, unsigned long long storage_page,
    unsigned long long arrival_cycle, unsigned long long dispatch_cycle,
    unsigned long long page_offset, unsigned long long bytes, bool is_write,
    bool cache_hit, bool ref_already_acquired) {
  if (data == NULL) return;
  if (m_gids_native_l2_replay) data->set_gids_native_replay_parent(true);
  if (!ref_already_acquired) acquire_gids_page_ref(slot);
  // GIDS_BAM_PAGE_PIN=1: the warp's pin takes its own reference at the
  // pinned page's first replay (no-op when the knob is off).
  take_gids_bam_page_pin_ref(data, storage_page, slot);
  if (cache_hit) {
    m_gids_dram_cache_hit_requests++;
    if (is_write) {
      m_gids_hbm_hit_write_requests++;
      m_gids_hbm_hit_write_bytes += bytes;
    } else {
      m_gids_hbm_hit_read_requests++;
      m_gids_hbm_hit_read_bytes += bytes;
    }
  }
  record_gids_cache_slot_replay(data, slot, storage_page, page_offset, bytes,
                                dispatch_cycle);
  unsigned long long replay_issue_cycle = issue_gids_micro_op(
      GIDS_UOP_CACHE_SLOT_REPLAY, data, dispatch_cycle, 1, bytes, false);
  if (replay_issue_cycle > dispatch_cycle) {
    m_gids_shader_replay_token_wait_cycles +=
        replay_issue_cycle - dispatch_cycle;
  }
  m_gids_shader_replay_tokens_issued++;
  std::map<const mem_fetch *, unsigned long long>::iterator by_req =
      m_gids_transaction_by_req.find(data);
  if (by_req != m_gids_transaction_by_req.end()) {
    std::map<unsigned long long, gids_transaction_t>::iterator tx =
        m_gids_transactions.find(by_req->second);
    if (tx != m_gids_transactions.end()) {
      tx->second.replay_token_issue_cycle = replay_issue_cycle;
    }
  }
  unsigned long long replay_ldst_cycle =
      issue_gids_cache_slot_replay_ldst(data, replay_issue_cycle, bytes);
  dispatch_cycle = replay_ldst_cycle;
  gids_dram_cache_event_t *event = enqueue_gids_dram_cache_event(
      dispatch_cycle, GIDS_DRAM_CACHE_HIT_RETURN, data, slot, storage_page,
      gids_cache_addr(slot, page_offset), bytes, is_write);
  event->arrival_cycle = arrival_cycle;
  event->queue_id = gids_queue_for_page(storage_page, data);
}

bool gids_backend_t::gids_has_evictable_slot() const {
  const std::vector<gids_cache_entry_t> &cache = gids_cache_state();
  for (size_t i = 0; i < cache.size(); ++i) {
    if (cache[i].state != GIDS_PAGE_BUSY && cache[i].refcount == 0) {
      return true;
    }
  }
  return false;
}

unsigned long long gids_backend_t::next_gids_cache_slot_retry_cycle() const {
  unsigned long long current = now();
  unsigned long long best = 0;
  struct retry_cycle_picker {
    unsigned long long current;
    unsigned long long *best;
    void consider(unsigned long long cycle) const {
      if (cycle <= current) return;
      if (*best == 0 || cycle < *best) *best = cycle;
    }
  } picker = {current, &best};

  for (std::multimap<unsigned long long, gids_fill_event_t>::const_iterator it =
           m_gids_fills.begin();
       it != m_gids_fills.end(); ++it) {
    picker.consider(it->second.ready_cycle);
  }
  for (std::deque<gids_fill_commit_event_t *>::const_iterator it =
           m_gids_fill_commit_events.begin();
       it != m_gids_fill_commit_events.end(); ++it) {
    if (*it) picker.consider((*it)->fill.ready_cycle);
  }
  for (std::deque<gids_dram_cache_event_t *>::const_iterator it =
           m_gids_dram_cache_events.begin();
       it != m_gids_dram_cache_events.end(); ++it) {
    if (*it == NULL) continue;
    picker.consider((*it)->ready_cycle);
    picker.consider((*it)->max_completion_cycle);
    picker.consider((*it)->dispatch_cycle);
  }
  for (std::deque<gids_dram_cache_event_t *>::const_iterator it =
           m_gids_dram_cache_deferred_events.begin();
       it != m_gids_dram_cache_deferred_events.end(); ++it) {
    if (*it == NULL) continue;
    picker.consider((*it)->ready_cycle);
    picker.consider((*it)->max_completion_cycle);
    picker.consider((*it)->dispatch_cycle);
  }
  for (std::multimap<unsigned long long,
                     gids_storage_write_event_t>::const_iterator it =
           m_gids_storage_writes.begin();
       it != m_gids_storage_writes.end(); ++it) {
    picker.consider(it->second.ready_cycle);
  }
  for (std::list<gids_storage_issue_event_t *>::const_iterator it =
           m_gids_storage_issue_events.begin();
       it != m_gids_storage_issue_events.end(); ++it) {
    if (*it) picker.consider((*it)->dispatch_cycle);
  }
  // GIDS_STORAGE_SERVICE: a parked request stands in for the fill / write
  // event legacy would hold at the same ready cycle.
  if (m_gids_storage_service_parked > 0) {
    for (std::map<unsigned long long,
                  gids_storage_service_parked_t>::const_iterator it =
             s_gids_storage_service_parked.begin();
         it != s_gids_storage_service_parked.end(); ++it) {
      if (it->second.owner == this) picker.consider(it->second.ready_cycle);
    }
  }
  for (std::deque<gids_control_event_t *>::const_iterator it =
           m_gids_control_events.begin();
       it != m_gids_control_events.end(); ++it) {
    if (*it == NULL) continue;
    picker.consider((*it)->ready_cycle);
    picker.consider((*it)->max_completion_cycle);
  }
  return best == 0 ? current + 1 : best;
}

bool gids_backend_t::select_gids_slot(unsigned long long storage_page,
                                       unsigned *slot, bool *dirty_victim,
                                       unsigned long long *victim_page) {
  (void)storage_page;
  std::vector<gids_cache_entry_t> &cache = gids_cache_state();
  std::map<unsigned long long, unsigned> &tag_to_slot =
      gids_tag_to_slot_state();
  unsigned &clock_hand = gids_clock_hand_state();
  if (m_gids_control_shared_addresses) m_gids_v2_slot_probes.clear();
  for (size_t scans = 0; scans < cache.size(); ++scans) {
    size_t i = (static_cast<size_t>(clock_hand) + scans) % cache.size();
    if (m_gids_control_shared_addresses) m_gids_v2_slot_probes.push_back(i);
    m_gids_bam_slot_lock_attempts++;
    if (cache[i].state == GIDS_PAGE_INVALID) {
      *slot = static_cast<unsigned>(i);
      *dirty_victim = false;
      *victim_page = 0;
      m_gids_bam_slot_lock_successes++;
      clock_hand = static_cast<unsigned>((i + 1) % cache.size());
      return true;
    }
  }

  bool found = false;
  unsigned victim = 0;
  if (m_gids_cache_replacement_policy == GIDS_CACHE_REPLACE_LRU) {
    unsigned long long oldest = 0;
    for (size_t i = 0; i < cache.size(); ++i) {
      const gids_cache_entry_t &entry = cache[i];
      if (m_gids_control_shared_addresses) m_gids_v2_slot_probes.push_back(i);
      m_gids_replacement_scans++;
      m_gids_bam_slot_lock_attempts++;
      if (entry.state == GIDS_PAGE_BUSY || entry.refcount > 0) {
        m_gids_bam_slot_lock_failures++;
        m_gids_bam_victim_refcount_blocked++;
        // GIDS_BAM_PAGE_PIN=1: a warp's pinned page holds one of those
        // references (BaM: CNT bits of a bam_ptr page keep it resident).
        if (entry.pin_refs > 0) m_gids_bam_page_pinned_evictions_blocked++;
        continue;
      }
      unsigned long long ticket =
          entry.page_ticket == 0 ? entry.last_touch_cycle : entry.page_ticket;
      if (!found || ticket < oldest) {
        found = true;
        victim = static_cast<unsigned>(i);
        oldest = ticket;
      }
    }
  } else {
    const size_t scan_limit = cache.size() * 2;
    for (size_t scans = 0; scans < scan_limit; ++scans) {
      unsigned candidate =
          static_cast<unsigned>(clock_hand % cache.size());
      clock_hand = static_cast<unsigned>((clock_hand + 1) % cache.size());
      gids_cache_entry_t &entry = cache[candidate];
      if (m_gids_control_shared_addresses) m_gids_v2_slot_probes.push_back(candidate);
      m_gids_replacement_scans++;
      m_gids_bam_slot_lock_attempts++;
      if (entry.state == GIDS_PAGE_BUSY || entry.refcount > 0) {
        m_gids_bam_slot_lock_failures++;
        m_gids_bam_victim_refcount_blocked++;
        // GIDS_BAM_PAGE_PIN=1: a warp's pinned page holds one of those
        // references (BaM: CNT bits of a bam_ptr page keep it resident).
        if (entry.pin_refs > 0) m_gids_bam_page_pinned_evictions_blocked++;
        continue;
      }
      if (entry.referenced) {
        entry.referenced = false;
        m_gids_replacement_second_chances++;
        continue;
      }
      found = true;
      victim = candidate;
      break;
    }
  }
  if (!found) return false;

  gids_cache_entry_t &entry = cache[victim];
  m_gids_bam_slot_lock_successes++;
  *slot = victim;
  *dirty_victim = (entry.state == GIDS_PAGE_DIRTY);
  *victim_page = entry.storage_page;
  tag_to_slot.erase(entry.storage_page);
  return true;
}

void gids_backend_t::record_gids_storage_latency(
    unsigned long long latency) {
  m_gids_storage_latency_samples++;
  m_gids_storage_latency_sum += latency;
  m_gids_storage_latency_max =
      std::max(m_gids_storage_latency_max, latency);
}

void gids_backend_t::record_gids_stall(unsigned long long arrival_cycle,
                                        unsigned long long ready_cycle) {
  unsigned long long stall =
      ready_cycle >= arrival_cycle ? ready_cycle - arrival_cycle : 0;
  m_gids_stall_cycles += stall;
  m_gids_max_stall_cycles = std::max(m_gids_max_stall_cycles, stall);
}

unsigned long long gids_backend_t::schedule_gids_cache_metadata_ready(
    unsigned long long dispatch_cycle, unsigned long long bytes) {
  if (bytes == 0) bytes = m_gids_metadata_bytes;
  m_gids_metadata_requests++;
  m_gids_metadata_bytes_total += bytes;

  if (gids_control_uses_native()) {
    schedule_gids_control_memory_event(dispatch_cycle, bytes,
                                       GIDS_CONTROL_METADATA, false, 0,
                                       m_gids_metadata_requests);
    return dispatch_cycle;
  }

  unsigned long long bandwidth_cycles = 0;
  if (m_gids_metadata_bw_bytes_per_cycle > 0) {
    bandwidth_cycles =
        (bytes + m_gids_metadata_bw_bytes_per_cycle - 1) /
        m_gids_metadata_bw_bytes_per_cycle;
    if (bandwidth_cycles == 0) bandwidth_cycles = 1;
  }
  unsigned long long service_cycles =
      m_gids_metadata_latency + bandwidth_cycles;
  unsigned long long start_cycle =
      std::max(dispatch_cycle, m_gids_metadata_next_ready);
  unsigned long long queue_delay =
      start_cycle >= dispatch_cycle ? start_cycle - dispatch_cycle : 0;
  unsigned long long ready_cycle = start_cycle + service_cycles;
  m_gids_metadata_next_ready = ready_cycle;

  m_gids_metadata_service_cycles += service_cycles;
  m_gids_metadata_queue_delay_cycles += queue_delay;
  m_gids_metadata_max_queue_delay =
      std::max(m_gids_metadata_max_queue_delay, queue_delay);
  unsigned long long control_ready = schedule_gids_control_memory_ready(
      dispatch_cycle, bytes, GIDS_CONTROL_METADATA, false, 0,
      m_gids_metadata_requests);
  return std::max(ready_cycle, control_ready);
}

gids_backend_t::gids_control_event_t *
gids_backend_t::schedule_gids_control_memory_event(
    unsigned long long dispatch_cycle, unsigned long long bytes,
    gids_control_event_kind_t event_kind, bool is_write, unsigned queue_id,
    unsigned long long index, const mem_fetch *data,
    gids_control_event_t *issue_after_event) {
  if (bytes == 0) bytes = 32;
  m_gids_control_memory_requests++;
  if (is_write) {
    m_gids_control_memory_write_requests++;
  } else {
    m_gids_control_memory_read_requests++;
  }
  m_gids_control_memory_bytes += bytes;

  if (!gids_control_uses_native()) return NULL;
  gids_control_event_t *event = enqueue_gids_control_event(
      dispatch_cycle, gids_control_addr(event_kind, queue_id, index), bytes,
      event_kind, is_write, data, issue_after_event);
  return event;
}

unsigned long long gids_backend_t::schedule_gids_control_memory_ready(
    unsigned long long dispatch_cycle, unsigned long long bytes,
    gids_control_event_kind_t event_kind, bool is_write, unsigned queue_id,
    unsigned long long index, const mem_fetch *data,
    gids_control_event_t *issue_after_event,
    gids_control_event_t **created_event) {
  if (bytes == 0) bytes = 32;
  if (created_event) *created_event = NULL;
  if (gids_control_uses_native()) {
    gids_control_event_t *event = schedule_gids_control_memory_event(
        dispatch_cycle, bytes, event_kind, is_write, queue_id, index, data,
        issue_after_event);
    if (created_event) *created_event = event;
    return dispatch_cycle;
  }

  unsigned long long bandwidth_cycles = 0;
  if (m_gids_control_bw_bytes_per_cycle > 0) {
    bandwidth_cycles =
        (bytes + m_gids_control_bw_bytes_per_cycle - 1) /
        m_gids_control_bw_bytes_per_cycle;
    if (bandwidth_cycles == 0) bandwidth_cycles = 1;
  }
  unsigned long long service_cycles =
      m_gids_control_latency + bandwidth_cycles;
  unsigned long long start_cycle =
      std::max(dispatch_cycle, m_gids_control_next_ready);
  unsigned long long queue_delay =
      start_cycle >= dispatch_cycle ? start_cycle - dispatch_cycle : 0;
  unsigned long long ready_cycle = start_cycle + service_cycles;
  m_gids_control_next_ready = ready_cycle;

  schedule_gids_control_memory_event(dispatch_cycle, bytes, event_kind,
                                     is_write, queue_id, index, data,
                                     issue_after_event);
  m_gids_control_memory_service_cycles += service_cycles;
  m_gids_control_memory_queue_delay_cycles += queue_delay;
  m_gids_control_memory_max_queue_delay =
      std::max(m_gids_control_memory_max_queue_delay, queue_delay);
  return ready_cycle;
}

gids_backend_t::gids_control_capture_cursor_t
gids_backend_t::begin_gids_control_dependency_capture() const {
  return gids_control_capture_cursor_t(m_gids_next_dependency_event_sequence);
}

std::vector<gids_backend_t::gids_control_event_t *>
gids_backend_t::finish_gids_control_dependency_capture(
    const gids_control_capture_cursor_t &begin) {
  std::vector<gids_control_event_t *> dependencies;
  if (!gids_control_uses_native()) return dependencies;
  // Creation IDs are independent of lifecycle-container movement.  A lookup
  // from the begin cursor captures only newly constructed operations in
  // O(log(live events) + new events), including future/dependency-blocked,
  // admission-waiting, and already-admitted events.
  std::vector<gids_control_event_t *> ordered_events;
  std::map<unsigned long long, gids_control_event_t *>::const_iterator it =
      m_gids_control_events_by_creation.upper_bound(begin.creation_sequence);
  for (; it != m_gids_control_events_by_creation.end(); ++it) {
    if (it->second) ordered_events.push_back(it->second);
  }
  std::set<gids_control_event_t *> captured_events;
  for (size_t i = 0; i < ordered_events.size(); ++i) {
    captured_events.insert(ordered_events[i]);
  }
  // If a newly captured event is an issue predecessor of another captured
  // event, waiting on the descendant already implies waiting on the
  // predecessor.  Keep only dependency-graph leaves.  This preserves native
  // HBM requests while avoiding O(stages) waiter registrations per consumer.
  std::set<gids_control_event_t *> subsumed_events;
  for (std::set<gids_control_event_t *>::const_iterator it =
           captured_events.begin();
       it != captured_events.end(); ++it) {
    gids_control_event_t *event = *it;
    for (size_t dep_index = 0;
         dep_index < event->issue_after_events.size(); ++dep_index) {
      gids_control_event_t *dependency = event->issue_after_events[dep_index];
      if (captured_events.find(dependency) != captured_events.end()) {
        subsumed_events.insert(dependency);
      }
    }
  }
  for (size_t i = 0; i < ordered_events.size(); ++i) {
    gids_control_event_t *event = ordered_events[i];
    if (!event || subsumed_events.find(event) != subsumed_events.end()) {
      if (event) m_gids_control_capture_events_elided++;
      continue;
    }
    retain_gids_control_event(event);
    dependencies.push_back(event);
  }
  return dependencies;
}

bool gids_backend_t::gids_control_dependencies_ready(
    const std::vector<gids_control_event_t *> &dependencies,
    unsigned long long *ready_cycle) const {
  unsigned long long latest_ready = now();
  for (size_t i = 0; i < dependencies.size(); ++i) {
    gids_control_event_t *event = dependencies[i];
    if (!event) continue;
    if (event->ready_cycle == 0 || event->ready_cycle > now()) {
      return false;
    }
    latest_ready = std::max(latest_ready, event->ready_cycle);
  }
  if (ready_cycle) *ready_cycle = latest_ready;
  return true;
}

void gids_backend_t::release_gids_control_dependencies(
    std::vector<gids_control_event_t *> *dependencies) {
  if (!dependencies) return;
  bool released_any = false;
  for (size_t i = 0; i < dependencies->size(); ++i) {
    release_gids_control_event_ref((*dependencies)[i], &released_any);
  }
  if (released_any) {
    m_gids_control_force_scan = true;
    m_gids_control_next_scan_cycle = now();
  }
  dependencies->clear();
}

void gids_backend_t::release_gids_control_dependencies_by_kind(
    std::vector<gids_control_event_t *> *dependencies,
    gids_control_event_kind_t kind) {
  if (!dependencies) return;
  bool released_any = false;
  for (std::vector<gids_control_event_t *>::iterator it =
           dependencies->begin();
       it != dependencies->end();) {
    gids_control_event_t *event = *it;
    if (event && event->kind == kind) {
      release_gids_control_event_ref(event, &released_any);
      it = dependencies->erase(it);
    } else {
      ++it;
    }
  }
  if (released_any) {
    m_gids_control_force_scan = true;
    m_gids_control_next_scan_cycle = now();
  }
}

void gids_backend_t::attach_gids_control_issue_dependency(
    gids_control_event_t *event, gids_control_event_t *dependency) {
  if (!event || !dependency || event == dependency) return;
  retain_gids_control_event(dependency);
  event->issue_after_events.push_back(dependency);
  m_gids_control_issue_dependency_links++;
}

void gids_backend_t::mark_gids_poll_async_stage(
    gids_control_event_t *event, unsigned long long token_id,
    gids_poll_async_stage_t stage) {
  if (!event || token_id == 0 || stage == GIDS_POLL_ASYNC_NONE ||
      stage >= GIDS_POLL_ASYNC_STAGE_COUNT) {
    return;
  }
  if (event->poll_async_stage == GIDS_POLL_ASYNC_NONE) {
    m_gids_poll_async_stage_scheduled[stage]++;
  }
  event->poll_async_token_id = token_id;
  event->poll_async_stage = stage;
}

void gids_backend_t::attach_gids_poll_async_stage_dependency(
    gids_control_event_t *event, gids_control_event_t *dependency,
    unsigned long long token_id, gids_poll_async_stage_t stage) {
  mark_gids_poll_async_stage(event, token_id, stage);
  if (!m_gids_poll_async_explicit_stages || !event || !dependency) return;
  attach_gids_control_issue_dependency(event, dependency);
}

bool gids_backend_t::register_gids_control_issue_waiter(
    gids_control_event_t *event) {
  if (!event || event->issue_waiter_registered) {
    return event && event->issue_pending_dependencies != 0;
  }
  event->issue_pending_dependencies = 0;
  for (size_t i = 0; i < event->issue_after_events.size(); ++i) {
    gids_control_event_t *dependency = event->issue_after_events[i];
    if (!dependency || dependency->ready_cycle != 0) continue;
    std::vector<gids_control_event_t *> &waiters =
        m_gids_control_issue_waiters_by_control[dependency];
    if (std::find(waiters.begin(), waiters.end(), event) == waiters.end()) {
      waiters.push_back(event);
    }
    event->issue_pending_dependencies++;
  }
  if (event->issue_pending_dependencies == 0) return false;
  event->issue_waiter_registered = true;
  return true;
}

void gids_backend_t::unregister_gids_control_issue_waiter(
    gids_control_event_t *event) {
  if (!event || !event->issue_waiter_registered) return;
  for (size_t i = 0; i < event->issue_after_events.size(); ++i) {
    gids_control_event_t *dependency = event->issue_after_events[i];
    std::map<gids_control_event_t *,
             std::vector<gids_control_event_t *> >::iterator found =
        m_gids_control_issue_waiters_by_control.find(dependency);
    if (found == m_gids_control_issue_waiters_by_control.end()) continue;
    std::vector<gids_control_event_t *> &waiters = found->second;
    waiters.erase(std::remove(waiters.begin(), waiters.end(), event),
                  waiters.end());
    if (waiters.empty()) {
      m_gids_control_issue_waiters_by_control.erase(found);
    }
  }
  event->issue_waiter_registered = false;
  event->issue_pending_dependencies = 0;
}

bool gids_backend_t::notify_gids_control_issue_dependency_ready(
    gids_control_event_t *dependency) {
  if (!dependency) return false;
  std::map<gids_control_event_t *,
           std::vector<gids_control_event_t *> >::iterator found =
      m_gids_control_issue_waiters_by_control.find(dependency);
  if (found == m_gids_control_issue_waiters_by_control.end()) return false;

  std::vector<gids_control_event_t *> waiters = found->second;
  m_gids_control_issue_waiters_by_control.erase(found);
  bool woke_any = false;
  for (size_t i = 0; i < waiters.size(); ++i) {
    gids_control_event_t *waiter = waiters[i];
    if (!waiter || !waiter->issue_waiter_registered) continue;
    if (waiter->issue_pending_dependencies > 0) {
      waiter->issue_pending_dependencies--;
    }
    if (waiter->issue_pending_dependencies != 0) continue;
    if (waiter->poll_async_stage != GIDS_POLL_ASYNC_NONE &&
        waiter->poll_async_stage < GIDS_POLL_ASYNC_STAGE_COUNT) {
      m_gids_poll_async_stage_ready_wakeups[waiter->poll_async_stage]++;
    }
    unregister_gids_control_issue_waiter(waiter);
    if (waiter->control_pre_admission_waiting) {
      arm_gids_control_pre_admission(waiter, now());
      woke_any = true;
      continue;
    }
    if (waiter->dormant_issue_dependency_wait) {
      std::map<gids_control_event_t *,
               std::list<gids_control_event_t *>::iterator>::iterator
          dormant = m_gids_control_issue_wait_iters.find(waiter);
      if (dormant != m_gids_control_issue_wait_iters.end()) {
        m_gids_control_issue_wait_events.erase(dormant->second);
        m_gids_control_issue_wait_iters.erase(dormant);
      }
      waiter->dormant_issue_dependency_wait = false;
      waiter->next_issue_cycle = now();
      m_gids_control_events.push_front(waiter);
      m_gids_control_force_scan = true;
      m_gids_control_next_scan_cycle = now();
      woke_any = true;
    } else {
      waiter->next_issue_cycle = now();
      m_gids_control_force_scan = true;
      m_gids_control_next_scan_cycle = now();
      woke_any = true;
    }
  }
  return woke_any;
}

void gids_backend_t::release_gids_control_issue_dependencies(
    gids_control_event_t *event) {
  if (!event || event->issue_after_events.empty()) return;
  unregister_gids_control_issue_waiter(event);
  bool released_any = false;
  for (size_t i = 0; i < event->issue_after_events.size(); ++i) {
    release_gids_control_event_ref(event->issue_after_events[i],
                                   &released_any);
  }
  event->issue_after_events.clear();
  if (released_any) {
    m_gids_control_force_scan = true;
    m_gids_control_next_scan_cycle = now();
  }
}

void gids_backend_t::retain_gids_control_event(
    gids_control_event_t *event) {
  if (!event) return;
  event->retain_count++;
}

void gids_backend_t::release_gids_control_event_ref(
    gids_control_event_t *event, bool *released_any) {
  if (!event || event->retain_count == 0) return;
  event->retain_count--;
  if (released_any) *released_any = true;
  if (event->dormant_retained && event->retain_count == 0) {
    retire_gids_control_event(event);
    return;
  }
  m_gids_control_force_scan = true;
  m_gids_control_next_scan_cycle = now();
}

void gids_backend_t::retire_gids_control_event(
    gids_control_event_t *event) {
  if (!event) return;
  if (event->atomic_gate_queued) {
    // Retired while queued for (or holding a FIFO grant of) its gate key.
    const unsigned long long key = gids_atomic_gate_key(event->addr);
    if (g_gids_metadata_atomic_gate.holds(key, event)) {
      cancel_gids_atomic_unit_release(event);
      release_gids_atomic_gate(event);
      const std::set<gids_backend_t *> subscribers = g_gids_response_addresses.subscribers(key);
      for (auto owner : subscribers) owner->notify_gids_control_response_ready();
    } else {
      g_gids_metadata_atomic_gate.abandon(key, event);
    }
    event->atomic_gate_queued = false;
  }
  if (event->control_admitted || event->control_pre_admission_waiting ||
      event->control_admission_waiting) {
    fprintf(stderr,
            "GIDS retiring unfinished control event: partition=%u kind=%u "
            "admitted=%u pre_admission=%u admission_waiting=%u\n",
            m_partition_id, static_cast<unsigned>(event->kind),
            event->control_admitted ? 1U : 0U,
            event->control_pre_admission_waiting ? 1U : 0U,
            event->control_admission_waiting ? 1U : 0U);
    abort();
  }
  if (event->dormant_native_wait) {
    std::map<gids_control_event_t *,
             std::list<gids_control_event_t *>::iterator>::iterator found =
        m_gids_control_native_wait_iters.find(event);
    if (found != m_gids_control_native_wait_iters.end()) {
      m_gids_control_native_wait_events.erase(found->second);
      m_gids_control_native_wait_iters.erase(found);
    }
    event->dormant_native_wait = false;
  }
  if (event->release_cache_slot_ref &&
      event->cache_slot_to_release != ~0U) {
    release_gids_page_ref(event->cache_slot_to_release);
    event->release_cache_slot_ref = false;
    event->cache_slot_to_release = ~0U;
  }
  event->dormant_retained = false;
  release_gids_control_issue_dependencies(event);
  size_t erased =
      m_gids_control_events_by_creation.erase(event->creation_sequence);
  if (erased != 1) {
    fprintf(stderr,
            "GIDS control creation-table erase failed: partition=%u "
            "sequence=%llu kind=%u\n",
            m_partition_id, event->creation_sequence,
            static_cast<unsigned>(event->kind));
    abort();
  }
  m_gids_control_event_erases++;
  trace_gids_control(event, "retire", now(), true);
  delete event;
}

void gids_backend_t::trace_gids_control(const gids_control_event_t *event,
                                        const char *stage,
                                        unsigned long long cycle,
                                        bool terminal) {
  if (!event) return;
  gids_control_phase_trace_t::instance().record(
      "control", event->creation_sequence, stage, cycle, m_partition_id,
      event->trace_parent_id, event->addr,
      static_cast<unsigned>(event->kind), terminal, false, now());
}

void gids_backend_t::trace_gids_io(unsigned long long id, const char *stage,
                                   unsigned long long cycle,
                                   unsigned long long related,
                                   unsigned long long detail, bool terminal) {
  if (!id) return;
  gids_control_phase_trace_t::instance().record(
      "io_token", id, stage, cycle, m_partition_id, related, 0,
      detail, terminal, false, now());
}

void gids_backend_t::notify_gids_control_response_ready() {
  if (!m_gids_control_response_wakeup || !m_gids_control_response_dormant) return;
  // Do not pop or reorder here. The retained FIFO bucket's original cycle is
  // still the lower bound, even for a response between this partition's two
  // control scans in one simulated cycle.
  m_gids_control_force_scan = true;
}

void gids_backend_t::block_gids_control_event_until(
    gids_control_event_t *event, unsigned long long wake_cycle,
    bool warp_blocked) {
  if (!event) return;
  unsigned long long current_cycle = now();
  if (wake_cycle <= current_cycle) wake_cycle = current_cycle + 1;
  event->dormant_blocked_warp = warp_blocked;
  event->dormant_wake_cycle = wake_cycle;
  m_gids_control_blocked_events.push(wake_cycle, event);
  if (warp_blocked) m_gids_control_event_blocked_warp_dormant++;
}

void gids_backend_t::wake_gids_control_blocked_events(
    unsigned long long current_cycle) {
  gids_control_event_t *event = NULL;
  while (m_gids_control_blocked_events.pop_ready(current_cycle, &event)) {
    if (!event) continue;
    bool was_warp_blocked = event->dormant_blocked_warp;
    event->dormant_blocked_warp = false;
    event->dormant_wake_cycle = 0;
    m_gids_control_events.push_back(event);
    if (was_warp_blocked) m_gids_control_event_blocked_warp_wakeups++;
    m_gids_control_force_scan = true;
  }
}

unsigned long long gids_backend_t::schedule_gids_logical_access_ready(
    unsigned long long dispatch_cycle, const mem_fetch *data) {
  if (m_gids_logical_access_latency == 0 &&
      m_gids_logical_access_bw_bytes_per_cycle == 0 &&
      m_gids_logical_access_unit_bytes == 0) {
    return dispatch_cycle;
  }

  unsigned long long bytes = gids_request_bytes(data);
  unsigned long long ops = 1;
  if (m_gids_logical_access_unit_bytes > 0) {
    ops = (bytes + m_gids_logical_access_unit_bytes - 1) /
          m_gids_logical_access_unit_bytes;
    if (ops == 0) ops = 1;
  }

  unsigned long long bandwidth_cycles = 0;
  if (m_gids_logical_access_bw_bytes_per_cycle > 0) {
    bandwidth_cycles =
        (bytes + m_gids_logical_access_bw_bytes_per_cycle - 1) /
        m_gids_logical_access_bw_bytes_per_cycle;
    if (bandwidth_cycles == 0) bandwidth_cycles = 1;
  }
  unsigned long long service_cycles =
      m_gids_logical_access_latency * ops + bandwidth_cycles;
  unsigned long long start_cycle =
      std::max(dispatch_cycle, m_gids_logical_access_next_ready);
  unsigned long long queue_delay =
      start_cycle >= dispatch_cycle ? start_cycle - dispatch_cycle : 0;
  unsigned long long ready_cycle = start_cycle + service_cycles;
  m_gids_logical_access_next_ready = ready_cycle;

  m_gids_logical_access_requests++;
  m_gids_logical_access_ops += ops;
  m_gids_logical_access_bytes += bytes;
  m_gids_logical_access_service_cycles += service_cycles;
  m_gids_logical_access_queue_delay_cycles += queue_delay;
  m_gids_logical_access_max_queue_delay =
      std::max(m_gids_logical_access_max_queue_delay, queue_delay);
  return ready_cycle;
}

void gids_backend_t::account_gids_global_queue_occupancy(
    unsigned long long cycle) {
  gids_global_queue_state_t &qs = gids_queue_state();
  if (cycle < qs.occupancy_last_account_cycle) return;
  const unsigned long long elapsed =
      cycle - qs.occupancy_last_account_cycle;
  if (elapsed == 0) return;
  qs.storage_occupancy_entry_cycles +=
      qs.storage_total_occupancy * elapsed;
  qs.sq_occupancy_entry_cycles +=
      s_gids_global_sq_total_occupancy * elapsed;
  qs.cq_occupancy_entry_cycles +=
      s_gids_global_cq_total_occupancy * elapsed;
  qs.cid_occupancy_entry_cycles +=
      s_gids_global_cid_total_occupancy * elapsed;
  qs.occupancy_last_account_cycle = cycle;
}

void gids_backend_t::reserve_gids_bam_sq(unsigned queue_id) {
  gids_global_queue_state_t &qs = gids_queue_state();
  if (queue_id < qs.sq_occupancy.size()) {
    account_gids_global_queue_occupancy(now());
    qs.sq_occupancy[queue_id]++;
    if (queue_id < m_gids_sq_occupancy.size()) {
      m_gids_sq_occupancy[queue_id]++;
      m_gids_sq_occupancy_max =
          std::max(m_gids_sq_occupancy_max, m_gids_sq_occupancy[queue_id]);
    }
    m_gids_sq_total_occupancy++;
    s_gids_global_sq_total_occupancy++;
    m_gids_sq_total_occupancy_max =
        std::max(m_gids_sq_total_occupancy_max,
                 m_gids_sq_total_occupancy);
    s_gids_global_sq_occupancy_max =
        std::max(s_gids_global_sq_occupancy_max,
                 qs.sq_occupancy[queue_id]);
    s_gids_global_sq_total_occupancy_max =
        std::max(s_gids_global_sq_total_occupancy_max,
                 s_gids_global_sq_total_occupancy);
  }
  sample_gids_direct_io_queue_pressure();
}

void gids_backend_t::reserve_gids_bam_cid(unsigned queue_id) {
  gids_global_queue_state_t &qs = gids_queue_state();
  if (queue_id < qs.cid_occupancy.size()) {
    account_gids_global_queue_occupancy(now());
    qs.cid_occupancy[queue_id]++;
    if (queue_id < m_gids_cid_occupancy.size()) {
      m_gids_cid_occupancy[queue_id]++;
      m_gids_cid_occupancy_max =
          std::max(m_gids_cid_occupancy_max,
                   m_gids_cid_occupancy[queue_id]);
    }
    m_gids_cid_total_occupancy++;
    s_gids_global_cid_total_occupancy++;
    m_gids_cid_total_occupancy_max =
        std::max(m_gids_cid_total_occupancy_max,
                 m_gids_cid_total_occupancy);
    s_gids_global_cid_occupancy_max =
        std::max(s_gids_global_cid_occupancy_max,
                 qs.cid_occupancy[queue_id]);
    s_gids_global_cid_total_occupancy_max =
        std::max(s_gids_global_cid_total_occupancy_max,
                 s_gids_global_cid_total_occupancy);
    m_gids_cid_allocations++;
  }
  sample_gids_direct_io_queue_pressure();
}

unsigned gids_backend_t::allocate_gids_bam_cid_slot(
    unsigned queue_id, unsigned long long *attempts) {
  if (attempts) *attempts = 0;
  gids_global_queue_state_t &qs = gids_queue_state();
  unsigned cid_slots = std::max(1U, m_gids_cid_count);
  if (queue_id >= qs.cid_ticket_next.size() || qs.cid_locked.empty()) {
    return 0;
  }
  unsigned fallback = 0;
  for (unsigned probe = 0; probe < cid_slots; ++probe) {
    unsigned long long ticket = qs.cid_ticket_next[queue_id]++;
    unsigned cid_id = static_cast<unsigned>(ticket % cid_slots);
    fallback = cid_id;
    if (attempts) (*attempts)++;
    size_t index = static_cast<size_t>(queue_id) * cid_slots + cid_id;
    if (index >= qs.cid_locked.size()) break;
    if (!qs.cid_locked[index]) {
      qs.cid_locked[index] = 1;
      return cid_id;
    }
  }
  return fallback;
}

void gids_backend_t::release_gids_bam_cid_slot(unsigned queue_id,
                                               unsigned cid_id) {
  if (cid_id == ~0U) return;
  gids_global_queue_state_t &qs = gids_queue_state();
  unsigned cid_slots = std::max(1U, m_gids_cid_count);
  size_t index = static_cast<size_t>(queue_id) * cid_slots +
                 static_cast<size_t>(cid_id % cid_slots);
  if (index < qs.cid_locked.size()) {
    qs.cid_locked[index] = 0;
  }
}

void gids_backend_t::reserve_gids_bam_queue(unsigned queue_id,
                                             bool allocate_cid) {
  reserve_gids_bam_sq(queue_id);
  if (allocate_cid) reserve_gids_bam_cid(queue_id);
}

void gids_backend_t::reserve_gids_storage(unsigned queue_id,
                                           unsigned worker_id,
                                           bool allocate_cid) {
  (void)allocate_cid;
  gids_global_queue_state_t &qs = gids_queue_state();
  if (queue_id >= qs.storage_inflight_by_queue.size() ||
      (m_gids_storage_queue_depth > 0 &&
       qs.storage_inflight_by_queue[queue_id] >=
           m_gids_storage_queue_depth)) {
    fprintf(stderr,
            "GIDS storage admission invariant failed: partition=%u "
            "queue=%u occupancy=%llu depth=%u\n",
            m_partition_id, queue_id,
            queue_id < qs.storage_inflight_by_queue.size()
                ? qs.storage_inflight_by_queue[queue_id]
                : ~0ULL,
            m_gids_storage_queue_depth);
    abort();
  }
  if (gids_storage_uses_swarmio_artifact() &&
      (worker_id >= qs.swarmio_worker_occupancy.size() ||
       (m_gids_swarmio_worker_queue_size > 0 &&
        qs.swarmio_worker_occupancy[worker_id] >=
            m_gids_swarmio_worker_queue_size))) {
    fprintf(stderr,
            "GIDS SwarmIO worker admission invariant failed: partition=%u "
            "worker=%u occupancy=%llu depth=%u\n",
            m_partition_id, worker_id,
            worker_id < qs.swarmio_worker_occupancy.size()
                ? qs.swarmio_worker_occupancy[worker_id]
                : ~0ULL,
            m_gids_swarmio_worker_queue_size);
    abort();
  }
  if (queue_id < m_gids_inflight_by_queue.size()) {
    m_gids_inflight_by_queue[queue_id]++;
    m_gids_inflight_storage_total++;
  }
  account_gids_global_queue_occupancy(now());
  qs.storage_inflight_by_queue[queue_id]++;
  qs.storage_total_occupancy++;
  qs.storage_total_occupancy_max =
      std::max(qs.storage_total_occupancy_max,
               qs.storage_total_occupancy);
  qs.storage_queue_occupancy_max =
      std::max(qs.storage_queue_occupancy_max,
               qs.storage_inflight_by_queue[queue_id]);
  if (gids_storage_uses_swarmio_artifact()) {
    qs.swarmio_worker_occupancy[worker_id]++;
    qs.swarmio_worker_total_occupancy++;
    qs.swarmio_worker_total_occupancy_max =
        std::max(qs.swarmio_worker_total_occupancy_max,
                 qs.swarmio_worker_total_occupancy);
    qs.swarmio_worker_queue_occupancy_max =
        std::max(qs.swarmio_worker_queue_occupancy_max,
                 qs.swarmio_worker_occupancy[worker_id]);
    if (worker_id < m_gids_swarmio_worker_occupancy.size()) {
      m_gids_swarmio_worker_occupancy[worker_id]++;
    }
    m_gids_swarmio_worker_queue_max =
        std::max(m_gids_swarmio_worker_queue_max,
                 qs.swarmio_worker_occupancy[worker_id]);
    m_gids_swarmio_service_unit_dispatches++;
  }
  m_gids_max_inflight_storage =
      std::max(m_gids_max_inflight_storage, m_gids_inflight_storage_total);
}

void gids_backend_t::release_gids_storage(unsigned queue_id,
                                           unsigned worker_id) {
  gids_global_queue_state_t &qs = gids_queue_state();
  if (queue_id < m_gids_inflight_by_queue.size() &&
      m_gids_inflight_by_queue[queue_id] > 0) {
    assert(m_gids_inflight_storage_total > 0);
    m_gids_inflight_by_queue[queue_id]--;
    m_gids_inflight_storage_total--;
  }
  if (queue_id >= qs.storage_inflight_by_queue.size() ||
      qs.storage_inflight_by_queue[queue_id] == 0 ||
      qs.storage_total_occupancy == 0) {
    fprintf(stderr,
            "GIDS storage release invariant failed: partition=%u queue=%u\n",
            m_partition_id, queue_id);
    abort();
  }
  account_gids_global_queue_occupancy(now());
  qs.storage_inflight_by_queue[queue_id]--;
  qs.storage_total_occupancy--;
  (void)worker_id;
}

unsigned long long gids_backend_t::schedule_gids_bam_publish_ready(
    unsigned long long dispatch_cycle, gids_control_event_kind_t event_kind,
    unsigned long long bytes, unsigned long long index, unsigned queue_id,
    const mem_fetch *data, gids_control_event_t *issue_after_event,
    gids_control_event_t **created_event) {
  // Every publish is a store or RMW; the PAGE_STATE ones are BaM's
  // `fetch_or(BUSY)` / `fetch_xor(DISABLE_BUSY_ENABLE_VALID)` and count as
  // metadata atomics like the probe's `fetch_add`.
  if (event_kind == GIDS_CONTROL_BAM_PAGE_STATE) {
    m_gids_bam_metadata_atomic_ops++;
    m_gids_bam_metadata_atomic_bytes += bytes;
  }
  m_gids_bam_publish_event_count++;
  m_gids_bam_publish_bytes += bytes;
  return schedule_gids_control_memory_ready(dispatch_cycle, bytes, event_kind,
                                           true, queue_id, index, data,
                                           issue_after_event, created_event);
}

unsigned long long gids_backend_t::schedule_gids_bam_busy_publish_ready(
    unsigned long long dispatch_cycle, unsigned long long storage_page,
    unsigned queue_id, const mem_fetch *data) {
  // BaM acquire_page: `st_new = pages[index].state.fetch_or(BUSY, acquire)`
  // (page_cache.h:1139) before find_slot / read_data.  The RMW's return
  // gates the NVMe command build: the sidecar advances the dispatch cycle,
  // native control memory hands the event to the caller's dependency
  // capture (the cursor is taken before this call).
  return schedule_gids_bam_publish_ready(
      dispatch_cycle, GIDS_CONTROL_BAM_PAGE_STATE, m_gids_bam_page_state_bytes,
      storage_page * m_gids_bam_page_state_bytes, queue_id, data);
}

void gids_backend_t::schedule_gids_bam_fill_publish(
    const gids_fill_event_t &event) {
  // BaM fill commit (page_cache.h:1162-1175): `pages[index].offset =
  // page_trans` (a 4-byte store into the page's metadata entry), then
  // `state.fetch_xor(DISABLE_BUSY_ENABLE_VALID, release)`; the release
  // order puts the offset store before the VALID publish, and the
  // requester's TLB entry write (tlb::acquire, `entry->page = page`,
  // `entry->state.store(st, release)`) follows the RMW's return.  Native
  // control memory chains them with issue_after; the sidecar serializes them
  // through the returned ready cycles.
  const unsigned long long page_offset_bytes = 4;
  unsigned long long metadata_bytes = m_gids_metadata_bytes;
  if (metadata_bytes == 0) metadata_bytes = 64;
  unsigned long long cycle = now();
  m_gids_metadata_requests++;
  m_gids_metadata_bytes_total += page_offset_bytes;
  gids_control_event_t *offset_event = NULL;
  cycle = schedule_gids_bam_publish_ready(
      cycle, GIDS_CONTROL_METADATA, page_offset_bytes,
      (m_gids_control_shared_addresses ? event.storage_page
                                       : m_gids_metadata_requests) *
          metadata_bytes,
      event.queue_id, event.poll_owner, NULL, &offset_event);
  gids_control_event_t *valid_event = NULL;
  cycle = schedule_gids_bam_publish_ready(
      cycle, GIDS_CONTROL_BAM_PAGE_STATE, m_gids_bam_page_state_bytes,
      event.storage_page * m_gids_bam_page_state_bytes, event.queue_id,
      event.poll_owner, offset_event, &valid_event);
  unsigned long long visible_cycle = cycle;
  schedule_gids_bam_publish_ready(
      cycle, GIDS_CONTROL_BAM_TLB_ENTRY, m_gids_bam_tlb_entry_bytes,
      event.storage_page * m_gids_bam_tlb_entry_bytes, event.queue_id,
      event.poll_owner, valid_event, NULL);

  m_gids_bam_publish_pending.push_back(gids_bam_publish_event_t());
  std::list<gids_bam_publish_event_t>::iterator inserted =
      m_gids_bam_publish_pending.end();
  --inserted;
  gids_bam_publish_event_t *publish = &(*inserted);
  publish->self = inserted;
  publish->fill = event;
  publish->fill.publish_committed = true;
  publish->fill_cycle = now();
  if (valid_event) {
    // Native control memory: commit when the VALID RMW completes.
    retain_gids_control_event(valid_event);
    publish->valid_event = valid_event;
    m_gids_bam_publish_by_event[valid_event] = publish;
    return;
  }
  publish->visible_cycle = visible_cycle;
  if (visible_cycle <= now()) {
    finish_gids_bam_publish(publish, now());
    return;
  }
  m_gids_bam_publish_timed.insert(std::make_pair(visible_cycle, publish));
}

void gids_backend_t::finish_gids_bam_publish(
    gids_bam_publish_event_t *publish, unsigned long long visible_cycle) {
  if (visible_cycle > publish->fill_cycle) {
    m_gids_bam_publish_visibility_delay_cycles +=
        visible_cycle - publish->fill_cycle;
  }
  gids_fill_event_t fill = publish->fill;
  m_gids_bam_publish_pending.erase(publish->self);
  finish_gids_fill(fill);
}

void gids_backend_t::notify_gids_bam_publish_ready(
    gids_control_event_t *event) {
  std::map<gids_control_event_t *, gids_bam_publish_event_t *>::iterator
      found = m_gids_bam_publish_by_event.find(event);
  if (found == m_gids_bam_publish_by_event.end()) return;
  m_gids_bam_publish_ready.push_back(found->second);
  m_gids_bam_publish_by_event.erase(found);
}

void gids_backend_t::cycle_gids_bam_publishes() {
  if (m_gids_bam_publish_pending.empty()) return;
  unsigned long long current_cycle = now();
  if (!m_gids_bam_publish_ready.empty()) {
    std::vector<gids_bam_publish_event_t *> ready;
    ready.swap(m_gids_bam_publish_ready);
    for (size_t i = 0; i < ready.size(); ++i) {
      gids_bam_publish_event_t *publish = ready[i];
      gids_control_event_t *valid_event = publish->valid_event;
      unsigned long long visible_cycle =
          std::max(current_cycle, valid_event->ready_cycle);
      publish->valid_event = NULL;
      bool released_any = false;
      release_gids_control_event_ref(valid_event, &released_any);
      finish_gids_bam_publish(publish, visible_cycle);
    }
  }
  while (!m_gids_bam_publish_timed.empty() &&
         m_gids_bam_publish_timed.begin()->first <= current_cycle) {
    gids_bam_publish_event_t *publish =
        m_gids_bam_publish_timed.begin()->second;
    m_gids_bam_publish_timed.erase(m_gids_bam_publish_timed.begin());
    finish_gids_bam_publish(publish, current_cycle);
  }
}

unsigned long long gids_backend_t::gids_bam_stat_word_index(
    gids_bam_stat_word_t word, unsigned long long storage_page) const {
  // Word 0 is page_cache_d_t::ctrl_counter; each range_d_t gets a 64-byte
  // block (one line, two native 32-byte chunks) with its four counters in
  // struct order (page_cache.h:904-907), so the four RMWs of one access hit
  // one line and every SM hits the same line for the same range.
  const unsigned long long word_bytes = 8;
  const unsigned long long range_block_bytes = 64;
  if (word == GIDS_BAM_STAT_CTRL_COUNTER) return 0;
  const unsigned long long range =
      gids_storage_window_index_for_page(storage_page);
  return range_block_bytes * (1 + range) +
         word_bytes * (static_cast<unsigned long long>(word) -
                       GIDS_BAM_STAT_ACCESS_CNT);
}

unsigned long long gids_backend_t::schedule_gids_bam_stat_atomic_ready(
    unsigned long long dispatch_cycle, gids_bam_stat_word_t word,
    unsigned long long storage_page, unsigned queue_id, const mem_fetch *data,
    gids_control_event_t **created_event) {
  // Every word is an 8-byte `fetch_add`.  The event kind is BAM_EXTRA_READS,
  // whose writes count as atomics under this knob (gids_control_is_atomic),
  // so with GIDS_METADATA_ATOMIC_SERIALIZATION=1 they queue on the RMW gate
  // of their word like the page-state and refcount RMWs.  They are not
  // page-metadata atomics and stay out of bam_metadata_atomic_ops.
  const unsigned long long word_bytes = 8;
  m_gids_bam_stat_atomic_events++;
  m_gids_bam_stat_atomic_bytes += word_bytes;
  m_gids_bam_stat_atomic_events_by_word[static_cast<size_t>(word)]++;
  if (word == GIDS_BAM_STAT_CTRL_COUNTER) m_gids_bam_ctrl_counter_events++;
  return schedule_gids_control_memory_ready(
      dispatch_cycle, word_bytes, GIDS_CONTROL_BAM_EXTRA_READS, true,
      queue_id, gids_bam_stat_word_index(word, storage_page), data, NULL,
      created_event);
}

bool gids_backend_t::gids_control_is_bam_stat_atomic(
    const gids_control_event_t *event) const {
  return m_gids_bam_stat_atomics && event != NULL && event->is_write &&
         event->kind == GIDS_CONTROL_BAM_EXTRA_READS;
}

unsigned long long gids_backend_t::schedule_gids_control_dependency_ready(
    unsigned long long dispatch_cycle, unsigned long long bytes,
    gids_control_event_kind_t event_kind, bool is_write, unsigned queue_id,
    unsigned long long index,
    std::vector<gids_control_event_t *> *dependencies,
    const mem_fetch *data) {
  if (bytes == 0) bytes = 32;
  if (!gids_control_uses_native()) {
    return schedule_gids_control_memory_ready(dispatch_cycle, bytes, event_kind,
                                             is_write, queue_id, index, data);
  }
  gids_control_event_t *event = schedule_gids_control_memory_event(
      dispatch_cycle, bytes, event_kind, is_write, queue_id, index, data);
  if (event && dependencies) {
    retain_gids_control_event(event);
    dependencies->push_back(event);
  }
  return dispatch_cycle;
}

unsigned long long gids_backend_t::schedule_gids_bam_cache_probe_ready(
    unsigned long long dispatch_cycle, mem_fetch *data,
    unsigned long long storage_page, unsigned queue_id, bool is_write,
    std::vector<gids_control_event_t *> *dependencies,
    const gids_bam_probe_group_t *group) {
  (void)is_write;
  unsigned long long cycle = dispatch_cycle;
  unsigned long long metadata_bytes = m_gids_metadata_bytes;
  if (metadata_bytes == 0) metadata_bytes = 64;
  unsigned long long probe_bytes =
      metadata_bytes + m_gids_bam_tlb_entry_bytes +
      m_gids_bam_page_state_bytes + m_gids_bam_warp_group_bytes;
  cycle = issue_gids_micro_op(GIDS_UOP_CACHE_PROBE, data, cycle, 1,
                              probe_bytes, true);

  m_gids_metadata_requests++;
  m_gids_metadata_bytes_total += metadata_bytes;
  cycle = schedule_gids_control_dependency_ready(
      cycle, metadata_bytes, GIDS_CONTROL_METADATA, false, queue_id,
      (m_gids_control_shared_addresses ? storage_page : m_gids_metadata_requests) * metadata_bytes,
      dependencies, data);

  m_gids_bam_tlb_lookups++;
  cycle = schedule_gids_control_dependency_ready(
      cycle, m_gids_bam_tlb_entry_bytes, GIDS_CONTROL_BAM_TLB_ENTRY, false,
      queue_id, storage_page * m_gids_bam_tlb_entry_bytes, dependencies, data);

  if (m_gids_bam_stat_atomics) {
    // BaM acquire_page (page_cache.h:1126): `access_cnt.fetch_add(count)`
    // is the first statement, ahead of the state fetch_add.  Its return is
    // unused, so it is neither a probe dependency nor a cycle advance.
    schedule_gids_bam_stat_atomic_ready(cycle, GIDS_BAM_STAT_ACCESS_CNT,
                                        storage_page, queue_id, data);
  }

  m_gids_bam_state_fetch_adds++;
  m_gids_bam_metadata_atomic_ops++;
  m_gids_bam_metadata_atomic_bytes += m_gids_bam_page_state_bytes;
  cycle = schedule_gids_control_dependency_ready(
      cycle, m_gids_bam_page_state_bytes, GIDS_CONTROL_BAM_PAGE_STATE, true,
      queue_id, storage_page * m_gids_bam_page_state_bytes, dependencies,
      data);

  m_gids_bam_refcount_acquires++;
  m_gids_bam_metadata_atomic_ops++;
  m_gids_bam_metadata_atomic_bytes += m_gids_bam_refcount_bytes;
  cycle = issue_gids_micro_op(GIDS_UOP_REF_ACQUIRE, data, cycle, 1,
                              m_gids_bam_refcount_bytes, true);
  cycle = schedule_gids_control_dependency_ready(
      cycle, m_gids_bam_refcount_bytes, GIDS_CONTROL_BAM_REFCOUNT, true,
      queue_id, storage_page * m_gids_bam_refcount_bytes, dependencies, data);

  // Coalescing statistics: one warp group per probe sequence.  Under
  // GIDS_BAM_PROBE_GROUPING=warp_page the group's lanes are BaM's
  // popc(eq_mask) over the whole warp instruction (booked when the group was
  // created); under `sector` they are this sector's active lanes, so a
  // coalesced 32-lane read of 4-byte elements is four 8-lane groups.
  if (group == NULL) {
    unsigned long long request_bytes = gids_request_bytes(data);
    unsigned long long lanes = 0;
    if (data) lanes = data->get_access_warp_mask().count();
    unsigned long long lane_bytes = 4;
    if (lanes == 0) {
      lanes = (request_bytes + lane_bytes - 1) / lane_bytes;
    }
    if (lanes == 0) lanes = 1;
    if (lanes > m_gids_bam_warp_size) lanes = m_gids_bam_warp_size;
    m_gids_bam_warp_groups++;
    m_gids_bam_warp_leaders++;
    if (lanes < m_gids_bam_warp_size) m_gids_bam_warp_divergent_groups++;
    if (lanes > 1) m_gids_bam_warp_coalesced_lanes += lanes - 1;
  }
  cycle = schedule_gids_control_dependency_ready(
      cycle, m_gids_bam_warp_group_bytes, GIDS_CONTROL_BAM_WARP_GROUP, false,
      queue_id, m_gids_bam_warp_groups * m_gids_bam_warp_group_bytes,
      dependencies, data);
  return cycle;
}

unsigned long long gids_backend_t::schedule_gids_bam_refcount_release_ready(
    unsigned long long dispatch_cycle, unsigned long long storage_page,
    unsigned queue_id, const mem_fetch *data,
    std::vector<gids_control_event_t *> *dependencies,
    unsigned release_slot_override) {
  m_gids_bam_refcount_releases++;
  m_gids_bam_metadata_atomic_ops++;
  m_gids_bam_metadata_atomic_bytes += m_gids_bam_refcount_bytes;
  unsigned release_slot = release_slot_override;
  if (release_slot == ~0U && data) {
    std::map<const mem_fetch *, unsigned long long>::iterator by_req =
        m_gids_transaction_by_req.find(data);
    if (by_req != m_gids_transaction_by_req.end()) {
      std::map<unsigned long long, gids_transaction_t>::iterator tx =
          m_gids_transactions.find(by_req->second);
      if (tx != m_gids_transactions.end() && tx->second.cache_slot != ~0U) {
        release_slot = tx->second.cache_slot;
      }
    }
  }
  dispatch_cycle = issue_gids_micro_op(GIDS_UOP_REF_RELEASE, data,
                                       dispatch_cycle, 1,
                                       m_gids_bam_refcount_bytes, true);
  unsigned long long index = storage_page * m_gids_bam_refcount_bytes;
  if (gids_control_uses_native()) {
    gids_control_event_t *event = schedule_gids_control_memory_event(
        dispatch_cycle, m_gids_bam_refcount_bytes, GIDS_CONTROL_BAM_REFCOUNT,
        true, queue_id, index, data);
    if (event && release_slot != ~0U) {
      event->release_cache_slot_ref = true;
      event->cache_slot_to_release = release_slot;
    }
    if (event && dependencies) {
      retain_gids_control_event(event);
      dependencies->push_back(event);
    }
    return dispatch_cycle;
  }
  unsigned long long ready_cycle = schedule_gids_control_memory_ready(
      dispatch_cycle, m_gids_bam_refcount_bytes, GIDS_CONTROL_BAM_REFCOUNT,
      true, queue_id, index);
  if (release_slot != ~0U) {
    m_gids_refcount_release_events.push_back(
        gids_refcount_release_event_t(ready_cycle, release_slot));
  }
  return ready_cycle;
}

// GIDS_BAM_PROBE_GROUPING=warp_page / GIDS_BAM_PAGE_PIN=1 helpers.  The group
// and pin tables live in the device-wide gids_global_cache_state_t (one page
// spans every memory partition under the 256-byte interleave, and a warp's
// consecutive instructions land on different partitions); the counters stay
// per partition and are summed by the summary like every other statistic.

unsigned long long gids_backend_t::gids_bam_probe_group_inst_uid(
    const mem_fetch *data) {
  return data ? data->get_inst_uid() : 0;
}

bool gids_backend_t::gids_bam_request_has_warp(const mem_fetch *data) {
  // The same guard the grouping applies (inst uid 0 = no instruction): an
  // L1_WRBK_ACC / L2_WRBK_ACC write-back is generated by the cache with
  // sid/wid -1 and no warp_inst_t, so it belongs to no warp's bam_ptr.
  return data != NULL && data->get_inst_uid() != 0 &&
         data->get_sid() != ~0U && data->get_wid() != ~0U;
}

unsigned long long gids_backend_t::gids_bam_probe_group_member_bytes(
    const mem_fetch *data) const {
  // A group's members are the requests the L2 forwards for one warp
  // instruction: one per L2 atom (its 32-byte sector under a sectored L2,
  // its line otherwise).  Without an attached L2 configuration the
  // request's own size stands in (the unit the leader itself arrived in).
  if (m_config && !m_config->m_L2_config.disabled()) {
    const unsigned atom = m_config->m_L2_config.get_atom_sz();
    if (atom != 0) return atom;
  }
  const unsigned long long bytes = gids_request_bytes(data);
  return bytes == 0 ? SECTOR_SIZE : bytes;
}

gids_backend_t::gids_bam_probe_group_t *
gids_backend_t::find_gids_bam_probe_group(unsigned long long inst_uid,
                                          unsigned long long storage_page) {
  if (!m_gids_global_cache || inst_uid == 0) return NULL;
  std::map<std::pair<unsigned long long, unsigned long long>,
           gids_bam_probe_group_t>::iterator found =
      m_gids_global_cache->probe_groups.find(
          std::make_pair(inst_uid, storage_page));
  if (found == m_gids_global_cache->probe_groups.end()) return NULL;
  return &found->second;
}

void gids_backend_t::gids_bam_probe_group_eq_mask(
    mem_fetch *data, unsigned long long storage_page,
    unsigned long long *lane_mask, unsigned *expected_sectors) const {
  // BaM coalesce_page: `eq_mask = __match_any_sync(mask, gaddr)` -- the
  // active lanes whose element lies on the same page as the master's.  The
  // instruction copy on the mem_fetch still carries every lane's first
  // address, so the mask is known when the first member arrives.  The
  // members to expect are the distinct L2 units
  // (gids_bam_probe_group_member_bytes: the L2's sector or line, not a
  // fixed 32 bytes) the lanes' elements touch, split at page boundaries the
  // way gids_request_chunks() splits a request: a unit that straddles two
  // pages is one member of each page's group.
  *lane_mask = 0;
  *expected_sectors = 0;
  const warp_inst_t *inst = data ? data->get_inst_ptr() : NULL;
  if (inst == NULL || inst->empty()) return;
  const active_mask_t &active = inst->get_active_mask();
  const unsigned long long data_bytes = inst->data_size == 0 ? 1 : inst->data_size;
  const unsigned long long unit = gids_bam_probe_group_member_bytes(data);
  const unsigned long long page_size =
      m_gids_cache_page_size == 0 ? 1 : m_gids_cache_page_size;
  std::set<unsigned long long> members;
  for (unsigned lane = 0; lane < active.size() && lane < 64; ++lane) {
    if (!active.test(lane) || !inst->has_addr(lane)) continue;
    const unsigned long long addr = inst->get_addr(lane);
    unsigned long long page = 0;
    if (gids_addr_to_page(addr, &page) && page == storage_page) {
      *lane_mask |= (1ULL << lane);
    }
    const unsigned long long first_unit = (addr / unit) * unit;
    const unsigned long long last_unit = ((addr + data_bytes - 1) / unit) * unit;
    for (unsigned long long unit_addr = first_unit; unit_addr <= last_unit;
         unit_addr += unit) {
      // The unit's chunks, as gids_request_chunks() would produce them:
      // its first page from the storage mapping, then one page per
      // page_size bytes of the remainder.
      unsigned long long unit_page = 0;
      unsigned long long unit_offset = 0;
      if (!gids_addr_range_to_mapping(unit_addr, 1, &unit_page,
                                      &unit_offset)) {
        continue;
      }
      unsigned long long remaining = unit;
      unsigned long long chunk_page = unit_page;
      unsigned long long chunk_offset = unit_offset;
      while (remaining > 0) {
        const unsigned long long available =
            chunk_offset < page_size ? page_size - chunk_offset : page_size;
        if (chunk_page == storage_page) members.insert(unit_addr);
        remaining -= std::min(remaining, available);
        chunk_page++;
        chunk_offset = 0;
      }
      if (unit_addr + unit <= unit_addr) break;  // address wrap guard
    }
  }
  *expected_sectors = static_cast<unsigned>(members.size());
}

void gids_backend_t::account_gids_bam_probe_group_lanes(
    gids_bam_probe_group_t *group, unsigned long long lane_mask,
    unsigned long long request_bytes) {
  // Coalescing statistics per (warp instruction, page) group: BaM's count is
  // popc(eq_mask).  Without per-lane addresses the group falls back to the
  // leading sector's lanes, then to bytes / 4, then to one lane, like the
  // sector model; the group then expects only itself.
  if (group->lane_mask == 0) group->lane_mask = lane_mask;
  unsigned long long lanes = 0;
  for (unsigned long long bits = group->lane_mask; bits != 0; bits &= bits - 1) {
    lanes++;
  }
  if (lanes == 0) lanes = (request_bytes + 3) / 4;
  if (lanes == 0) lanes = 1;
  if (lanes > m_gids_bam_warp_size) lanes = m_gids_bam_warp_size;
  group->lanes = static_cast<unsigned>(lanes);
  if (group->expected_sectors == 0) group->expected_sectors = 1;
  m_gids_bam_warp_groups++;
  m_gids_bam_warp_leaders++;
  if (lanes < m_gids_bam_warp_size) m_gids_bam_warp_divergent_groups++;
  if (lanes > 1) m_gids_bam_warp_coalesced_lanes += lanes - 1;
}

gids_backend_t::gids_bam_probe_group_t *
gids_backend_t::create_gids_bam_probe_group(mem_fetch *data,
                                            unsigned long long inst_uid,
                                            unsigned long long storage_page,
                                            unsigned long long arrival_cycle) {
  if (!m_gids_global_cache || data == NULL || inst_uid == 0) return NULL;
  gids_bam_probe_group_t &group =
      m_gids_global_cache
          ->probe_groups[std::make_pair(inst_uid, storage_page)];
  group = gids_bam_probe_group_t();
  group.sm_id = data->get_sid();
  group.warp_id = data->get_wid();
  group.inst_uid = inst_uid;
  group.storage_page = storage_page;
  group.leader_partition = m_partition_id;
  group.created_cycle = arrival_cycle;
  gids_bam_probe_group_eq_mask(data, storage_page, &group.lane_mask,
                               &group.expected_sectors);
  unsigned long long sector_lanes = 0;
  const active_mask_t &sector_mask = data->get_access_warp_mask();
  for (unsigned lane = 0; lane < sector_mask.size() && lane < 64; ++lane) {
    if (sector_mask.test(lane)) sector_lanes |= (1ULL << lane);
  }
  account_gids_bam_probe_group_lanes(&group, sector_lanes,
                                     gids_request_bytes(data));
  group.sectors = 1;
  group.outstanding = 1;
  group.closed = group.sectors >= group.expected_sectors;
  if (group.closed) m_gids_bam_probe_groups_closed_by_count++;
  m_gids_bam_probe_groups_led++;
  m_gids_bam_probe_group_max_sectors =
      std::max<unsigned long long>(m_gids_bam_probe_group_max_sectors, 1);
  return &group;
}

void gids_backend_t::join_gids_bam_probe_group(gids_bam_probe_group_t *group,
                                               unsigned long long arrival_cycle) {
  (void)arrival_cycle;
  group->sectors++;
  group->outstanding++;
  if (!group->closed && group->sectors >= group->expected_sectors) {
    group->closed = true;
    m_gids_bam_probe_groups_closed_by_count++;
  }
  m_gids_bam_probe_group_followers++;
  if (group->leader_partition != m_partition_id) {
    m_gids_bam_probe_group_cross_partition_followers++;
  }
  m_gids_bam_probe_group_max_sectors = std::max<unsigned long long>(
      m_gids_bam_probe_group_max_sectors, group->sectors);
}

void gids_backend_t::retire_gids_bam_probe_group_if_done(
    unsigned long long inst_uid, unsigned long long storage_page) {
  if (!m_gids_global_cache || inst_uid == 0) return;
  std::map<std::pair<unsigned long long, unsigned long long>,
           gids_bam_probe_group_t>::iterator found =
      m_gids_global_cache->probe_groups.find(
          std::make_pair(inst_uid, storage_page));
  if (found == m_gids_global_cache->probe_groups.end()) return;
  if (found->second.closed && found->second.outstanding == 0) {
    m_gids_global_cache->probe_groups.erase(found);
  }
}

unsigned long long
gids_backend_t::schedule_gids_bam_group_refcount_release_ready(
    unsigned long long dispatch_cycle, unsigned long long storage_page,
    unsigned queue_id, mem_fetch *data,
    std::vector<gids_control_event_t *> *dependencies,
    unsigned release_slot) {
  // Historical behaviour: every sector's completion emits its own REF_RELEASE
  // and frees its slot reference when that RMW completes.
  if (!m_gids_bam_probe_group_warp_page && !m_gids_bam_page_pin) {
    return schedule_gids_bam_refcount_release_ready(
        dispatch_cycle, storage_page, queue_id, data, dependencies,
        release_slot);
  }
  unsigned slot = release_slot;
  if (slot == ~0U && data) {
    std::map<const mem_fetch *, unsigned long long>::iterator by_req =
        m_gids_transaction_by_req.find(data);
    if (by_req != m_gids_transaction_by_req.end()) {
      std::map<unsigned long long, gids_transaction_t>::iterator tx =
          m_gids_transactions.find(by_req->second);
      if (tx != m_gids_transactions.end()) slot = tx->second.cache_slot;
    }
  }
  // BaM release_page runs once per (warp instruction, page) group, by the
  // master, after every lane has read (page_cache.h:1408-1437): the group's
  // last completing member emits it; the others only drop the functional
  // slot reference their replay took.  With GIDS_BAM_PAGE_PIN=1 a group the
  // warp's pin covered (it established or hit the pin) is never released by
  // a member: bam_ptr keeps the page and releases it once, at the switch to
  // another page or the warp's exit.  If that release found members still
  // completing it was deferred (pin_release_pending): the last member of the
  // last such group emits the single REF_RELEASE, dropping the pin's slot
  // reference with the RMW and its own directly.  Under `sector` grouping
  // the sector's transaction is its own group of one: it settles against
  // the pin instance that covered it (gids_transaction_t::pin_coverage) --
  // still live: the pin absorbs the release; moved or exited with the
  // sector outstanding: the sector reports to that generation's pending
  // record and the last one emits the single RMW -- never against whatever
  // page the warp's pin holds at completion time.
  const unsigned long long inst_uid = gids_bam_probe_group_inst_uid(data);
  gids_bam_probe_group_t *group =
      m_gids_bam_probe_group_warp_page
          ? find_gids_bam_probe_group(inst_uid, storage_page)
          : NULL;
  bool last_member = true;
  if (group) {
    if (group->outstanding > 0) group->outstanding--;
    last_member = group->outstanding == 0;
  }
  unsigned long long ready_cycle = dispatch_cycle;
  gids_bam_pending_pin_release_t *pending = NULL;
  unsigned long long pending_generation = 0;
  bool pin_absorbs = false;
  if (group && group->pin_release_pending && last_member &&
      m_gids_global_cache) {
    std::map<unsigned long long, gids_bam_pending_pin_release_t>::iterator
        found = m_gids_global_cache->pending_pin_releases.find(
            group->pin_generation);
    if (found != m_gids_global_cache->pending_pin_releases.end()) {
      if (found->second.groups_outstanding > 0) {
        found->second.groups_outstanding--;
      }
      if (found->second.groups_outstanding == 0) {
        pending = &found->second;
        pending_generation = group->pin_generation;
      }
    }
    // A group reports to the record once; a member that joins after this
    // drain (the group was not closed yet) is plain pin-covered.
    group->pin_release_pending = false;
  }
  if (group == NULL && m_gids_bam_page_pin &&
      !m_gids_bam_probe_group_warp_page && m_gids_global_cache) {
    const unsigned long long generation =
        take_gids_bam_pin_coverage(data, storage_page);
    if (generation != 0) {
      gids_bam_page_pin_t *pin = find_gids_bam_page_pin(data);
      if (pin && pin->generation == generation) {
        if (pin->covered_outstanding > 0) pin->covered_outstanding--;
        pin_absorbs = true;
      } else {
        std::map<unsigned long long, gids_bam_pending_pin_release_t>::iterator
            found = m_gids_global_cache->pending_pin_releases.find(generation);
        if (found != m_gids_global_cache->pending_pin_releases.end()) {
          if (found->second.groups_outstanding > 0) {
            found->second.groups_outstanding--;
          }
          if (found->second.groups_outstanding == 0) {
            pending = &found->second;
            pending_generation = generation;
          } else {
            pin_absorbs = true;
          }
        }
      }
    }
  }
  if (pending) {
    // The deferred pin release: one RMW for the pin's REF_ACQUIRE; this
    // member's own slot reference is dropped below like an earlier
    // member's.
    ready_cycle = schedule_gids_bam_pending_pin_release_ready(
        dispatch_cycle, pending, data, dependencies);
    m_gids_global_cache->pending_pin_releases.erase(pending_generation);
  } else if (pin_absorbs ||
             (m_gids_bam_page_pin &&
              ((group && group->pin_covered) ||
               (m_gids_bam_probe_group_warp_page &&
                gids_bam_page_pin_covers(data, storage_page))))) {
    m_gids_bam_page_pin_release_deferrals++;
  } else if (last_member) {
    if (group) m_gids_bam_probe_group_release_events++;
    ready_cycle = schedule_gids_bam_refcount_release_ready(
        dispatch_cycle, storage_page, queue_id, data, dependencies, slot);
    slot = ~0U;
  } else {
    m_gids_bam_probe_group_release_skips++;
  }
  if (slot != ~0U) release_gids_page_ref(slot);
  if (group) retire_gids_bam_probe_group_if_done(inst_uid, storage_page);
  return ready_cycle;
}

gids_backend_t::gids_bam_page_pin_t *gids_backend_t::find_gids_bam_page_pin(
    const mem_fetch *data) {
  if (!m_gids_global_cache || !gids_bam_request_has_warp(data)) return NULL;
  unsigned num_sms = m_gpu ? m_gpu->get_config().num_shader() : 1;
  if (num_sms == 0) num_sms = 1;
  const unsigned long long key =
      (static_cast<unsigned long long>(data->get_sid() % num_sms + 1) << 32) |
      data->get_wid();
  std::map<unsigned long long, gids_bam_page_pin_t>::iterator found =
      m_gids_global_cache->page_pins.find(key);
  if (found == m_gids_global_cache->page_pins.end()) return NULL;
  return &found->second;
}

bool gids_backend_t::gids_bam_page_pin_covers(const mem_fetch *data,
                                              unsigned long long storage_page) {
  // No warp instruction, no bam_ptr: an L2 write-back is covered by no pin.
  if (!gids_bam_request_has_warp(data)) return false;
  const gids_bam_page_pin_t *pin = find_gids_bam_page_pin(data);
  return pin != NULL && pin->storage_page == storage_page;
}

bool gids_backend_t::apply_gids_bam_page_pin(unsigned long long dispatch_cycle,
                                             mem_fetch *data,
                                             unsigned long long storage_page,
                                             unsigned queue_id,
                                             gids_bam_probe_group_t *group) {
  // bam_ptr::operator[] (page_cache.h:459-467): an index inside the pinned
  // page reads `addr[i - start]` directly -- no match, no probe, no
  // acquire; otherwise update_page() releases the pinned page (fini) and
  // acquires the new one.  Returns true for the pinned case, so the caller
  // skips the probe events.
  if (!m_gids_bam_page_pin || !m_gids_global_cache || data == NULL) {
    return false;
  }
  if (!gids_bam_request_has_warp(data)) {
    // An L1_WRBK_ACC / L2_WRBK_ACC write-back (sid/wid -1, no instruction)
    // routed through the leader path: no warp owns a bam_ptr for it, so it
    // neither hits nor establishes a pin (it would otherwise create a
    // phantom pin under the (-1, -1) key that only a switch could release).
    m_gids_bam_page_pin_skipped_no_inst++;
    return false;
  }
  gids_bam_page_pin_t *pin = find_gids_bam_page_pin(data);
  if (pin && pin->storage_page == storage_page) {
    pin->hits++;
    m_gids_bam_page_pin_hits++;
    if (group) {
      group->pin_hit = true;
      group->pin_covered = true;
      group->pin_generation = pin->generation;
    } else {
      // `sector` grouping: the sector is a group of one covered by this
      // pin instance (its completion releases nothing while the pin lives).
      record_gids_bam_pin_coverage(data, storage_page, pin);
    }
    // BaM never enters acquire_page for a pinned index, so neither its
    // access_cnt nor its hit_cnt fetch_add happens (the hit_cnt skip is
    // counted where the hit is served, process_gids_cache_probe).
    if (m_gids_bam_stat_atomics) m_gids_bam_stat_atomic_skipped_pinned++;
    const std::map<unsigned long long, unsigned> &tag_to_slot =
        gids_tag_to_slot_state();
    if (tag_to_slot.find(storage_page) == tag_to_slot.end()) {
      m_gids_bam_page_pin_stale_hits++;
    }
    return true;
  }
  unsigned num_sms = m_gpu ? m_gpu->get_config().num_shader() : 1;
  if (num_sms == 0) num_sms = 1;
  const unsigned long long key =
      (static_cast<unsigned long long>(data->get_sid() % num_sms + 1) << 32) |
      data->get_wid();
  if (pin) {
    // update_page: fini() releases the page the warp held before the new
    // acquire (release_page's fetch_sub, fire-and-forget) -- unless groups
    // on that page still have members completing, in which case the last of
    // them emits it (release_or_defer_gids_bam_page_pin).
    m_gids_bam_page_pin_switches++;
    release_or_defer_gids_bam_page_pin(dispatch_cycle, pin, data);
  } else {
    pin = &m_gids_global_cache->page_pins[key];
  }
  *pin = gids_bam_page_pin_t();
  pin->sm_id = data->get_sid();
  pin->warp_id = data->get_wid();
  pin->storage_page = storage_page;
  pin->queue_id = queue_id;
  pin->partition_id = m_partition_id;
  pin->pinned_cycle = dispatch_cycle;
  pin->generation = ++m_gids_global_cache->pin_generation_next;
  if (group) {
    // The establishing group: its probe sequence carries the pin's one
    // REF_ACQUIRE, so the pin owns the matching REF_RELEASE.
    group->pin_covered = true;
    group->pin_generation = pin->generation;
  } else {
    // `sector` grouping: the establishing sector is a group of one; the
    // pin owns the REF_RELEASE of the REF_ACQUIRE its probe sequence emits.
    record_gids_bam_pin_coverage(data, storage_page, pin);
  }
  return false;
}

void gids_backend_t::take_gids_bam_page_pin_ref(const mem_fetch *data,
                                                unsigned long long storage_page,
                                                unsigned slot) {
  // The pin's slot reference: taken at the pinned page's first replay, when
  // the slot is known (a missed page is BUSY until then and cannot be
  // evicted anyway).  Held until the pin moves or the warp exits.  A
  // request without a warp instruction (L2 write-back) has no pin to hold
  // one for.
  if (!m_gids_bam_page_pin || data == NULL) return;
  if (!gids_bam_request_has_warp(data)) return;
  gids_bam_page_pin_t *pin = find_gids_bam_page_pin(data);
  if (pin == NULL || pin->storage_page != storage_page || pin->ref_held) {
    return;
  }
  std::vector<gids_cache_entry_t> &cache = gids_cache_state();
  if (slot >= cache.size() || cache[slot].storage_page != storage_page) return;
  acquire_gids_page_ref(slot);
  cache[slot].pin_refs++;
  pin->slot = slot;
  pin->ref_held = true;
}

void gids_backend_t::record_gids_bam_pin_coverage(
    const mem_fetch *data, unsigned long long storage_page,
    gids_bam_page_pin_t *pin) {
  // GIDS_BAM_PROBE_GROUPING=sector: no group record exists, so the sector's
  // transaction remembers which pin instance covered its chunk (the pin it
  // established or hit) and the pin counts the sector outstanding until its
  // completion takes the record back.  A pin switch or the warp's exit
  // then knows whether covered sectors are still completing, exactly as it
  // knows about covered groups under warp_page, and defers its REF_RELEASE
  // to the last of them instead of letting each of them -- no longer
  // finding the pin on their page -- emit a release of its own.
  if (pin == NULL || data == NULL) return;
  std::map<const mem_fetch *, unsigned long long>::iterator by_req =
      m_gids_transaction_by_req.find(data);
  if (by_req == m_gids_transaction_by_req.end()) return;
  std::map<unsigned long long, gids_transaction_t>::iterator tx =
      m_gids_transactions.find(by_req->second);
  if (tx == m_gids_transactions.end()) return;
  tx->second.pin_coverage.push_back(
      std::make_pair(storage_page, pin->generation));
  pin->covered_outstanding++;
}

unsigned long long gids_backend_t::take_gids_bam_pin_coverage(
    const mem_fetch *data, unsigned long long storage_page) {
  // The completing chunk's pin generation (0 when no pin covered it: no
  // warp instruction, or warp_page grouping); the record is consumed so a
  // chunk settles against its pin exactly once.
  if (data == NULL) return 0;
  std::map<const mem_fetch *, unsigned long long>::iterator by_req =
      m_gids_transaction_by_req.find(data);
  if (by_req == m_gids_transaction_by_req.end()) return 0;
  std::map<unsigned long long, gids_transaction_t>::iterator tx =
      m_gids_transactions.find(by_req->second);
  if (tx == m_gids_transactions.end()) return 0;
  std::vector<std::pair<unsigned long long, unsigned long long> > &coverage =
      tx->second.pin_coverage;
  for (std::vector<std::pair<unsigned long long, unsigned long long> >::iterator
           it = coverage.begin();
       it != coverage.end(); ++it) {
    if (it->first != storage_page) continue;
    const unsigned long long generation = it->second;
    coverage.erase(it);
    return generation;
  }
  return 0;
}

unsigned long long gids_backend_t::schedule_gids_bam_page_pin_release_ready(
    unsigned long long dispatch_cycle, gids_bam_page_pin_t *pin,
    const mem_fetch *data) {
  // One REF_RELEASE RMW for the pinned page, charged to the pinning warp;
  // the slot reference (if the pin took one) is freed when the RMW
  // completes, exactly like a sector's release.  `data` only names the
  // trace parent; the warp key comes from the pin.
  (void)data;
  unsigned release_slot = ~0U;
  if (pin->ref_held) {
    std::vector<gids_cache_entry_t> &cache = gids_cache_state();
    if (pin->slot < cache.size() && cache[pin->slot].pin_refs > 0) {
      cache[pin->slot].pin_refs--;
    }
    release_slot = pin->slot;
    pin->ref_held = false;
  }
  unsigned num_sms = m_gpu ? m_gpu->get_config().num_shader() : 1;
  if (num_sms == 0) num_sms = 1;
  const unsigned long long old_override = m_gids_virtual_warp_key_override;
  m_gids_virtual_warp_key_override =
      (static_cast<unsigned long long>(pin->sm_id % num_sms + 1) << 32) |
      pin->warp_id;
  unsigned long long ready_cycle = schedule_gids_bam_refcount_release_ready(
      dispatch_cycle, pin->storage_page, pin->queue_id, NULL, NULL,
      release_slot);
  m_gids_virtual_warp_key_override = old_override;
  return ready_cycle;
}

bool gids_backend_t::release_or_defer_gids_bam_page_pin(
    unsigned long long dispatch_cycle, gids_bam_page_pin_t *pin,
    const mem_fetch *data) {
  // BaM release_page for the pinned page runs once (bam_ptr::update_page /
  // fini).  Its REF_ACQUIRE was the establishing leader's; if groups the pin
  // covered still have members completing, emitting the RMW now would let
  // their last members -- which no longer find the pin on their page --
  // emit a second one.  Mark those groups instead and hand the pin's slot
  // reference to a pending record their last member drains.  Under
  // `sector` grouping each covered sector transaction is its own group of
  // one (gids_transaction_t::pin_coverage) and the pin counts them
  // outstanding itself; the last of them settles the pending record the
  // same way.
  unsigned groups_outstanding = 0;
  if (m_gids_bam_probe_group_warp_page && m_gids_global_cache &&
      pin->generation != 0) {
    std::map<std::pair<unsigned long long, unsigned long long>,
             gids_bam_probe_group_t>::iterator it =
        m_gids_global_cache->probe_groups.begin();
    for (; it != m_gids_global_cache->probe_groups.end(); ++it) {
      gids_bam_probe_group_t &group = it->second;
      if (group.pin_generation != pin->generation || group.outstanding == 0) {
        continue;
      }
      group.pin_release_pending = true;
      groups_outstanding++;
    }
  } else if (!m_gids_bam_probe_group_warp_page && m_gids_global_cache &&
             pin->generation != 0) {
    groups_outstanding = pin->covered_outstanding;
  }
  if (groups_outstanding == 0) {
    schedule_gids_bam_page_pin_release_ready(dispatch_cycle, pin, data);
    return false;
  }
  gids_bam_pending_pin_release_t &pending =
      m_gids_global_cache->pending_pin_releases[pin->generation];
  pending = gids_bam_pending_pin_release_t();
  pending.storage_page = pin->storage_page;
  pending.slot = pin->slot;
  pending.ref_held = pin->ref_held;
  pending.queue_id = pin->queue_id;
  pending.sm_id = pin->sm_id;
  pending.warp_id = pin->warp_id;
  pending.partition_id = pin->partition_id;
  pending.groups_outstanding = groups_outstanding;
  // The slot reference and the covered-sector count now belong to the
  // pending record (freed / drained when the deferred RMW is emitted); the
  // pin record is about to be reused/erased.
  pin->covered_outstanding = 0;
  pin->ref_held = false;
  m_gids_bam_page_pin_deferred_releases++;
  return true;
}

unsigned long long gids_backend_t::schedule_gids_bam_pending_pin_release_ready(
    unsigned long long dispatch_cycle, gids_bam_pending_pin_release_t *pending,
    mem_fetch *data, std::vector<gids_control_event_t *> *dependencies) {
  // The deferred pin release, emitted by the last member of the last group
  // the pin covered: one REF_RELEASE RMW (the pin's REF_ACQUIRE's partner)
  // carrying the pin's slot reference; charged to the pinning warp, which
  // is also the member's.
  unsigned release_slot = ~0U;
  if (pending->ref_held) {
    std::vector<gids_cache_entry_t> &cache = gids_cache_state();
    if (pending->slot < cache.size() && cache[pending->slot].pin_refs > 0) {
      cache[pending->slot].pin_refs--;
    }
    release_slot = pending->slot;
    pending->ref_held = false;
  }
  m_gids_bam_probe_group_release_events++;
  return schedule_gids_bam_refcount_release_ready(
      dispatch_cycle, pending->storage_page, pending->queue_id, data,
      dependencies, release_slot);
}

void gids_backend_t::notify_warp_exit(unsigned sm_id, unsigned warp_id) {
  if (!m_gids_bam_probe_group_warp_page && !m_gids_bam_page_pin) return;
  if (!m_gids_enabled || !m_gids_global_cache) return;
  unsigned num_sms = m_gpu ? m_gpu->get_config().num_shader() : 1;
  if (num_sms == 0) num_sms = 1;
  if (m_gids_bam_page_pin) {
    // bam_ptr::fini at the end of the kernel body: the partition whose
    // leader pinned the page releases it (deferred to the last completing
    // member if groups on the page are still draining, e.g. stores).
    const unsigned long long key =
        (static_cast<unsigned long long>(sm_id % num_sms + 1) << 32) | warp_id;
    std::map<unsigned long long, gids_bam_page_pin_t>::iterator found =
        m_gids_global_cache->page_pins.find(key);
    if (found != m_gids_global_cache->page_pins.end() &&
        found->second.partition_id == m_partition_id) {
      m_gids_bam_page_pin_exit_releases++;
      release_or_defer_gids_bam_page_pin(now(), &found->second, NULL);
      m_gids_global_cache->page_pins.erase(found);
    }
  }
  if (m_gids_bam_probe_group_warp_page && owns_gids_global_cache()) {
    // An exited warp issues nothing more: close its groups (their members
    // have all completed -- the warp waited for its loads -- so this erases
    // them, including groups whose expected member count was never met,
    // which the closed_by_warp_exit counter makes visible).
    std::map<std::pair<unsigned long long, unsigned long long>,
             gids_bam_probe_group_t>::iterator it =
        m_gids_global_cache->probe_groups.begin();
    while (it != m_gids_global_cache->probe_groups.end()) {
      gids_bam_probe_group_t &group = it->second;
      if (group.sm_id != sm_id || group.warp_id != warp_id) {
        ++it;
        continue;
      }
      if (!group.closed) {
        group.closed = true;
        m_gids_bam_probe_groups_closed_by_warp_exit++;
      }
      if (group.outstanding == 0) {
        it = m_gids_global_cache->probe_groups.erase(it);
      } else {
        ++it;
      }
    }
  }
}

unsigned long long gids_backend_t::schedule_gids_bam_busy_poll_ready(
    unsigned long long dispatch_cycle, unsigned long long storage_page,
    unsigned queue_id, const mem_fetch *data) {
  // GIDS_BUSY_POLL_MODEL=single: one nanosleep(8) + state load per waiter;
  // the fill callback releases it (visibility is observed instantly).
  unsigned long long sleep_cycles = gids_bam_nanosleep_cycles(8);
  m_gids_bam_busy_state_polls++;
  m_gids_bam_busy_poll_reads++;
  m_gids_bam_busy_poll_cycles += sleep_cycles;
  m_gids_polling_warp_reentries++;
  m_gids_polling_warp_cycles += sleep_cycles;
  m_gids_waiting_warp_events++;
  dispatch_cycle = issue_gids_micro_op(GIDS_UOP_WAIT, data, dispatch_cycle, 1,
                                       m_gids_bam_page_state_bytes, false);
  return schedule_gids_control_memory_ready(
      dispatch_cycle, m_gids_bam_page_state_bytes,
      GIDS_CONTROL_BAM_PAGE_STATE, false, queue_id,
      storage_page * m_gids_bam_page_state_bytes, data);
}

void gids_backend_t::register_gids_bam_busy_poller(
    gids_cache_entry_t *entry, unsigned slot, unsigned long long arrival_cycle,
    unsigned long long metadata_ready, unsigned long long storage_page,
    unsigned queue_id, mem_fetch *data, bool is_write,
    unsigned long long page_offset, unsigned long long request_bytes,
    unsigned long long busy_wait_cycles, bool stat_hit) {
  // The probe's state fetch_add (metadata_ready) saw BUSY; BaM then sleeps
  // 8 ns before its first state load.
  m_gids_bam_busy_state_polls++;
  m_gids_bam_busy_poll_events.push_back(gids_bam_busy_poll_event_t());
  std::list<gids_bam_busy_poll_event_t>::iterator inserted =
      m_gids_bam_busy_poll_events.end();
  --inserted;
  gids_bam_busy_poll_event_t *poller = &(*inserted);
  poller->self = inserted;
  poller->arrival_cycle = arrival_cycle;
  poller->storage_page = storage_page;
  poller->slot = slot;
  poller->queue_id = queue_id;
  poller->req = data;
  poller->make_dirty = is_write;
  poller->page_offset = page_offset;
  poller->bytes = request_bytes;
  poller->busy_wait_cycles = busy_wait_cycles;
  poller->virtual_warp_key = m_gids_virtual_warp_key_override;
  poller->stat_hit = stat_hit;
  entry->busy_pollers.push_back(poller);
  unsigned long long sleep_cycles = gids_bam_nanosleep_cycles(poller->sleep_ns);
  if (poller->sleep_ns < 256) poller->sleep_ns *= 2;
  m_gids_bam_busy_poll_cycles += sleep_cycles;
  m_gids_polling_warp_cycles += sleep_cycles;
  schedule_gids_bam_busy_poll_wake(poller, metadata_ready + sleep_cycles);
}

void gids_backend_t::schedule_gids_bam_busy_poll_wake(
    gids_bam_busy_poll_event_t *poller, unsigned long long wake_cycle) {
  poller->next_poll_cycle = wake_cycle;
  m_gids_bam_busy_poll_timed.insert(std::make_pair(wake_cycle, poller));
}

void gids_backend_t::issue_gids_bam_busy_poll_round(
    gids_bam_busy_poll_event_t *poller, unsigned long long poll_cycle) {
  // BaM acquire_page: `read_state = pages[index].state.load(acquire)` after
  // the sleep.  The load observes the state at its issue cycle.
  poller->rounds++;
  poller->observed_visible =
      poller->visible_cycle != 0 && poller->visible_cycle <= poll_cycle;
  m_gids_bam_busy_poll_rounds++;
  m_gids_bam_busy_poll_reads++;
  m_gids_polling_warp_reentries++;
  m_gids_waiting_warp_events++;
  unsigned long long old_virtual_warp_key = m_gids_virtual_warp_key_override;
  if (poller->virtual_warp_key != 0) {
    m_gids_virtual_warp_key_override = poller->virtual_warp_key;
  }
  unsigned long long dispatch_cycle = issue_gids_micro_op(
      GIDS_UOP_WAIT, poller->req, poll_cycle, 1, m_gids_bam_page_state_bytes,
      false);
  gids_control_event_t *read_event = NULL;
  unsigned long long read_ready = schedule_gids_control_memory_ready(
      dispatch_cycle, m_gids_bam_page_state_bytes,
      GIDS_CONTROL_BAM_PAGE_STATE, false, poller->queue_id,
      poller->storage_page * m_gids_bam_page_state_bytes, poller->req, NULL,
      &read_event);
  m_gids_virtual_warp_key_override = old_virtual_warp_key;
  if (read_event) {
    // Native control memory: resume when the read returns.
    retain_gids_control_event(read_event);
    poller->pending_read = read_event;
    m_gids_bam_busy_poll_by_read[read_event] = poller;
    return;
  }
  finish_gids_bam_busy_poll_read(poller, read_ready);
}

void gids_backend_t::finish_gids_bam_busy_poll_read(
    gids_bam_busy_poll_event_t *poller, unsigned long long read_ready_cycle) {
  if (poller->observed_visible) {
    // First poll at or after visibility: its read completes the waiter.
    unsigned long long visible = read_ready_cycle + poller->busy_wait_cycles;
    if (visible > poller->visible_cycle) {
      m_gids_bam_busy_poll_wait_after_visible_cycles +=
          visible - poller->visible_cycle;
    }
    m_gids_bam_busy_poll_completions++;
    if (m_gids_bam_stat_atomics && poller->stat_hit) {
      // The poll that saw VALID leaves acquire_page through the V_NB case:
      // `hit_cnt.fetch_add(count)` (page_cache.h:1194), return unused; once
      // per group (stat_hit: this poller claimed the group's outcome).
      schedule_gids_bam_stat_atomic_ready(visible, GIDS_BAM_STAT_HIT_CNT,
                                          poller->storage_page,
                                          poller->queue_id, poller->req);
    }
    schedule_gids_cache_slot_replay(poller->req, poller->slot,
                                    poller->storage_page, poller->arrival_cycle,
                                    visible, poller->page_offset, poller->bytes,
                                    poller->make_dirty, false, true);
    m_gids_bam_busy_poll_events.erase(poller->self);
    return;
  }
  unsigned long long sleep_cycles = gids_bam_nanosleep_cycles(poller->sleep_ns);
  if (poller->sleep_ns < 256) poller->sleep_ns *= 2;
  m_gids_bam_busy_poll_cycles += sleep_cycles;
  m_gids_polling_warp_cycles += sleep_cycles;
  schedule_gids_bam_busy_poll_wake(poller, read_ready_cycle + sleep_cycles);
}

void gids_backend_t::notify_gids_bam_busy_poll_read_ready(
    gids_control_event_t *event) {
  std::map<gids_control_event_t *, gids_bam_busy_poll_event_t *>::iterator
      found = m_gids_bam_busy_poll_by_read.find(event);
  if (found == m_gids_bam_busy_poll_by_read.end()) return;
  m_gids_bam_busy_poll_ready.push_back(found->second);
  m_gids_bam_busy_poll_by_read.erase(found);
}

void gids_backend_t::cycle_gids_bam_busy_polls() {
  if (m_gids_bam_busy_poll_events.empty()) return;
  unsigned long long current_cycle = now();
  if (!m_gids_bam_busy_poll_ready.empty()) {
    std::vector<gids_bam_busy_poll_event_t *> ready;
    ready.swap(m_gids_bam_busy_poll_ready);
    for (size_t i = 0; i < ready.size(); ++i) {
      gids_bam_busy_poll_event_t *poller = ready[i];
      gids_control_event_t *read_event = poller->pending_read;
      unsigned long long read_ready =
          std::max(current_cycle, read_event->ready_cycle);
      poller->pending_read = NULL;
      bool released_any = false;
      release_gids_control_event_ref(read_event, &released_any);
      finish_gids_bam_busy_poll_read(poller, read_ready);
    }
  }
  while (!m_gids_bam_busy_poll_timed.empty() &&
         m_gids_bam_busy_poll_timed.begin()->first <= current_cycle) {
    gids_bam_busy_poll_event_t *poller =
        m_gids_bam_busy_poll_timed.begin()->second;
    m_gids_bam_busy_poll_timed.erase(m_gids_bam_busy_poll_timed.begin());
    issue_gids_bam_busy_poll_round(poller, current_cycle);
  }
}

unsigned long long
gids_backend_t::schedule_gids_bam_queue_admission_wait_ready(
    unsigned long long dispatch_cycle, unsigned queue_id,
    unsigned long long wait_cycles, const mem_fetch *data) {
  if (wait_cycles == 0) wait_cycles = 8;
  wait_cycles = std::min<unsigned long long>(wait_cycles, 256);
  // Callers pass BaM's sq_enqueue / enqueue_second nanosleep ladder value.
  wait_cycles = gids_bam_nanosleep_cycles(wait_cycles);
  m_gids_bam_queue_admission_wait_events++;
  m_gids_bam_queue_admission_wait_cycles += wait_cycles;
  m_gids_bam_queue_admission_wait_max_cycles =
      std::max(m_gids_bam_queue_admission_wait_max_cycles, wait_cycles);
  m_gids_polling_warp_reentries++;
  m_gids_polling_warp_cycles += wait_cycles;
  m_gids_waiting_warp_events++;
  dispatch_cycle = issue_gids_micro_op(
      GIDS_UOP_WAIT, data, dispatch_cycle, 1,
      m_gids_bam_queue_ticket_bytes, false);
  dispatch_cycle = schedule_gids_control_memory_ready(
      dispatch_cycle, m_gids_bam_queue_ticket_bytes,
      GIDS_CONTROL_BAM_QUEUE_TICKET, false, queue_id,
      gids_sq_in_ticket_offset(), data);
  return dispatch_cycle + wait_cycles;
}

unsigned long long
gids_backend_t::schedule_gids_bam_queue_resource_wait_ready(
    unsigned long long dispatch_cycle, unsigned queue_id,
    unsigned long long wait_cycles, const mem_fetch *data,
    const gids_bam_queue_status_t &status) {
  if (status.sq_full) {
    return schedule_gids_bam_sq_ticket_turn_wait_ready(
        dispatch_cycle, queue_id, wait_cycles, data);
  }
  return schedule_gids_bam_queue_admission_wait_ready(
      dispatch_cycle, queue_id, wait_cycles, data);
}

unsigned long long
gids_backend_t::schedule_gids_bam_sq_ticket_turn_wait_ready(
    unsigned long long dispatch_cycle, unsigned queue_id,
    unsigned long long wait_cycles, const mem_fetch *data,
    unsigned long long sq_sequence) {
  if (wait_cycles == 0) wait_cycles = 1;
  wait_cycles = gids_bam_nanosleep_cycles(wait_cycles);
  m_gids_sq_ticket_wait_cycles += wait_cycles;
  m_gids_sq_ticket_turn_wait_events++;
  m_gids_sq_ticket_turn_wait_max_cycles =
      std::max(m_gids_sq_ticket_turn_wait_max_cycles, wait_cycles);
  m_gids_polling_warp_reentries++;
  m_gids_polling_warp_cycles += wait_cycles;
  m_gids_waiting_warp_events++;
  dispatch_cycle = issue_gids_micro_op(
      GIDS_UOP_WAIT, data, dispatch_cycle, 1,
      m_gids_bam_queue_ticket_bytes, false);
  dispatch_cycle = schedule_gids_control_memory_ready(
      dispatch_cycle, m_gids_bam_queue_ticket_bytes,
      GIDS_CONTROL_BAM_QUEUE_TICKET, false, queue_id,
      sq_sequence == ~0ULL
          ? gids_sq_in_ticket_offset()
          : gids_sq_ticket_slot_offset(sq_sequence),
      data);
  return dispatch_cycle + wait_cycles;
}

unsigned long long gids_backend_t::schedule_gids_bam_replacement_ready(
    unsigned long long dispatch_cycle, unsigned queue_id,
    unsigned long long slot_attempts, unsigned long long slot_failures,
    unsigned long long replacement_scans, bool dirty_victim,
    const mem_fetch *data, unsigned selected_slot) {
  unsigned long long cycle = dispatch_cycle;
  unsigned long long victim_ops =
      slot_attempts + slot_failures + replacement_scans + (dirty_victim ? 1 : 0);
  unsigned long long victim_bytes =
      slot_attempts * (m_gids_bam_slot_state_bytes +
                       m_gids_bam_slot_lock_bytes) +
      replacement_scans * 8 +
      (dirty_victim ? m_gids_bam_slot_state_bytes : 0);
  if (victim_ops > 0) {
    cycle = issue_gids_micro_op(GIDS_UOP_VICTIM_SELECT, data, cycle,
                                victim_ops, victim_bytes,
                                slot_attempts > 0);
  }
  if (slot_attempts > 0) {
    m_gids_bam_slot_state_reads += slot_attempts;
    if (m_gids_control_shared_addresses) {
      assert(m_gids_v2_slot_probes.size() == slot_attempts);
      for (unsigned probe_slot : m_gids_v2_slot_probes) {
        cycle = schedule_gids_control_memory_ready(
            cycle, m_gids_bam_slot_state_bytes, GIDS_CONTROL_BAM_SLOT_STATE,
            false, queue_id, probe_slot * m_gids_bam_slot_state_bytes, data);
        cycle = schedule_gids_control_memory_ready(
            cycle, m_gids_bam_slot_lock_bytes, GIDS_CONTROL_BAM_SLOT_LOCK,
            true, queue_id, static_cast<unsigned long long>(probe_slot) * 32, data);
      }
    } else {
      cycle = schedule_gids_control_memory_ready(
        cycle, slot_attempts * m_gids_bam_slot_state_bytes,
        GIDS_CONTROL_BAM_SLOT_STATE, false, queue_id,
        m_gids_bam_slot_state_reads * m_gids_bam_slot_state_bytes, data);
      cycle = schedule_gids_control_memory_ready(
        cycle, slot_attempts * m_gids_bam_slot_lock_bytes,
        GIDS_CONTROL_BAM_SLOT_LOCK, true, queue_id,
        m_gids_bam_slot_lock_attempts * m_gids_bam_slot_lock_bytes, data);
    }
    m_gids_bam_metadata_atomic_ops += slot_attempts;
    m_gids_bam_metadata_atomic_bytes += slot_attempts * m_gids_bam_slot_lock_bytes;
  }
  if (slot_failures > 0) {
    m_gids_bam_cache_lock_retries += slot_failures;
  }
  if (replacement_scans > 0) {
    m_gids_bam_clock_hand_updates++;
    cycle = schedule_gids_control_memory_ready(
        cycle, 8, GIDS_CONTROL_BAM_CLOCK_HAND, true, queue_id,
        m_gids_bam_clock_hand_updates * 8, data);
  }
  if (dirty_victim) {
    m_gids_bam_slot_state_writes++;
    cycle = schedule_gids_control_memory_ready(
        cycle, m_gids_bam_slot_state_bytes, GIDS_CONTROL_BAM_SLOT_STATE, true,
        queue_id,
        (m_gids_control_shared_addresses ? selected_slot : m_gids_bam_slot_state_writes) *
            m_gids_bam_slot_state_bytes, data);
  }
  return cycle;
}

unsigned long long gids_backend_t::apply_gids_bam_nvm_command_build(
    unsigned queue_id, unsigned slot, unsigned long long cycle,
    bool is_write, bool include_prp, const mem_fetch *data) {
  unsigned long long prp_entries = m_gids_bam_prp2_enabled ? 2 : 1;
  unsigned long long prp_bytes = prp_entries * m_gids_bam_prp_entry_bytes;
  unsigned long long build_bytes =
      (include_prp ? prp_bytes : 0) + m_gids_bam_cmd_header_bytes +
      m_gids_bam_cmd_data_ptr_bytes + m_gids_bam_cmd_rw_blks_bytes;
  cycle = issue_gids_micro_op(GIDS_UOP_BUILD_NVME_CMD, data, cycle, 1,
                              build_bytes, false);
  if (m_gids_bam_cmd_header_bytes > 0) m_gids_bam_nvm_cmd_headers++;
  unsigned long long prp_index =
      static_cast<unsigned long long>(slot) * prp_bytes;
  if (include_prp && prp_bytes > 0) {
    cycle = schedule_gids_control_memory_ready(
        cycle, prp_bytes, GIDS_CONTROL_BAM_PRP_TABLE, false, queue_id,
        prp_index, data);
    m_gids_bam_prp1_reads++;
    if (m_gids_bam_prp2_enabled) m_gids_bam_prp2_reads++;
    m_gids_bam_prp_table_read_bytes += prp_bytes;
  }
  if (m_gids_bam_cmd_data_ptr_bytes > 0) m_gids_bam_nvm_cmd_data_ptrs++;
  if (m_gids_bam_cmd_rw_blks_bytes > 0) m_gids_bam_nvm_cmd_rw_blks++;
  return cycle;
}

unsigned long long gids_backend_t::apply_gids_bam_cid_allocate(
    unsigned queue_id, unsigned long long cycle, const mem_fetch *data,
    unsigned *cid_id) {
  const unsigned long long word_bytes = 4;
  unsigned long long cid_attempts = 0;
  unsigned allocated_cid;
  if (data && data->gids_async_token) {
    allocated_cid = data->gids_async_token & 65535;
    auto &state = gids_queue_state();
    const size_t index = size_t(queue_id) * m_gids_cid_count + allocated_cid;
    assert(index < state.cid_locked.size() && !state.cid_locked[index]);
    state.cid_locked[index] = 1;
    cid_attempts = 1;
  } else {
    allocated_cid = allocate_gids_bam_cid_slot(queue_id, &cid_attempts);
  }
  if (cid_id) *cid_id = allocated_cid;
  if (cid_attempts == 0) cid_attempts = 1;
  m_gids_bam_cid_ticket_fetch_adds += cid_attempts;
  m_gids_bam_metadata_atomic_ops += cid_attempts;
  m_gids_bam_metadata_atomic_bytes += word_bytes * cid_attempts;
  cycle = issue_gids_micro_op(GIDS_UOP_SQ_RESERVE, data, cycle, 1,
                              word_bytes, true);
  cycle = schedule_gids_control_memory_ready(
      cycle, word_bytes * cid_attempts, GIDS_CONTROL_BAM_CID_TICKET, true,
      queue_id, gids_cid_ticket_offset(), data);

  m_gids_bam_cid_state_fetch_ors += cid_attempts;
  m_gids_bam_metadata_atomic_ops += cid_attempts;
  m_gids_bam_metadata_atomic_bytes += word_bytes * cid_attempts;
  cycle = issue_gids_micro_op(GIDS_UOP_SQ_RESERVE, data, cycle, 1,
                              word_bytes, true);
  cycle = schedule_gids_control_memory_ready(
      cycle, word_bytes * cid_attempts, GIDS_CONTROL_BAM_CID_STATE, true,
      queue_id, gids_cid_state_offset(allocated_cid), data);
  return cycle;
}

unsigned long long gids_backend_t::apply_gids_bam_cid_release(
    unsigned queue_id, unsigned long long cycle, unsigned long long releases,
    const mem_fetch *data, unsigned cid_id,
    const std::vector<gids_control_event_t *> *issue_after_events,
    unsigned long long poll_async_token_id,
    gids_control_event_t **created_event_out) {
  if (created_event_out) *created_event_out = NULL;
  if (releases == 0) return cycle;
  const unsigned long long word_bytes = 4;
  m_gids_bam_cid_state_stores += releases;
  cycle = issue_gids_micro_op(GIDS_UOP_CQ_CONSUME, data, cycle, releases,
                              word_bytes * releases, false);
  gids_control_event_t *created_event = NULL;
  cycle = schedule_gids_control_memory_ready(
      cycle, word_bytes * releases, GIDS_CONTROL_BAM_CID_STATE, true, queue_id,
      cid_id == ~0U ? gids_cid_state_offset(m_gids_bam_cid_state_stores)
                    : gids_cid_state_offset(cid_id),
      data, NULL, &created_event);
  mark_gids_poll_async_stage(created_event, poll_async_token_id,
                             GIDS_POLL_ASYNC_CID_RELEASE);
  if (created_event && issue_after_events) {
    for (size_t i = 0; i < issue_after_events->size(); ++i) {
      attach_gids_control_issue_dependency(created_event,
                                           (*issue_after_events)[i]);
    }
  }
  if (created_event_out) *created_event_out = created_event;
  return cycle;
}

unsigned long long gids_backend_t::apply_gids_bam_second_read_pc_queue(
    unsigned queue_id, unsigned long long cycle, const mem_fetch *data) {
  const unsigned long long word_bytes = 8;
  m_gids_bam_pc_q_head_reads++;
  cycle = schedule_gids_control_memory_ready(
      cycle, word_bytes, GIDS_CONTROL_BAM_PC_Q_HEAD, false, queue_id,
      m_gids_bam_pc_q_head_reads * word_bytes, data);

  m_gids_bam_pc_q_tail_fetch_adds++;
  cycle = schedule_gids_control_memory_ready(
      cycle, word_bytes, GIDS_CONTROL_BAM_PC_Q_TAIL, true, queue_id,
      m_gids_bam_pc_q_tail_fetch_adds * word_bytes, data);

  m_gids_bam_pc_q_lock_acquires++;
  cycle = schedule_gids_control_memory_ready(
      cycle, word_bytes, GIDS_CONTROL_BAM_PC_Q_LOCK, true, queue_id,
      m_gids_bam_pc_q_lock_acquires * word_bytes, data);

  m_gids_bam_pc_q_head_writes++;
  cycle = schedule_gids_control_memory_ready(
      cycle, word_bytes, GIDS_CONTROL_BAM_PC_Q_HEAD, true, queue_id,
      m_gids_bam_pc_q_head_writes * word_bytes, data);

  m_gids_bam_extra_reads_updates++;
  cycle = schedule_gids_control_memory_ready(
      cycle, word_bytes, GIDS_CONTROL_BAM_EXTRA_READS, true, queue_id,
      m_gids_bam_extra_reads_updates * word_bytes, data);
  return cycle;
}

unsigned long long gids_backend_t::apply_gids_bam_second_read_command_update(
    unsigned queue_id, unsigned long long cycle, const mem_fetch *data) {
  (void)queue_id;
  cycle = issue_gids_micro_op(GIDS_UOP_BUILD_NVME_CMD, data, cycle, 1,
                              m_gids_bam_cmd_rw_blks_bytes, false);
  if (m_gids_bam_cmd_rw_blks_bytes > 0) m_gids_bam_nvm_cmd_rw_blks++;
  return cycle;
}

unsigned long long gids_backend_t::apply_gids_sq_ticket_fetch(
    unsigned queue_id, unsigned long long cycle, const mem_fetch *data,
    unsigned long long *sq_sequence) {
  gids_global_queue_state_t &qs = gids_queue_state();
  unsigned long long ticket = queue_id < qs.sq_ticket_next.size()
                                  ? qs.sq_ticket_next[queue_id]
                                  : m_gids_sq_doorbells * 2ULL;
  if (queue_id < qs.sq_ticket_next.size()) {
    qs.sq_ticket_next[queue_id] += 2;
  }
  unsigned long long entry_seq = ticket / 2ULL;
  if (sq_sequence) *sq_sequence = entry_seq;

  m_gids_bam_queue_ticket_fetch_adds++;
  m_gids_bam_metadata_atomic_ops++;
  m_gids_bam_metadata_atomic_bytes += m_gids_bam_queue_ticket_bytes;
  cycle = issue_gids_micro_op(
      GIDS_UOP_SQ_RESERVE, data, cycle, 1,
      m_gids_bam_queue_ticket_bytes + m_gids_bam_queue_lock_bytes, true);
  cycle = schedule_gids_control_memory_ready(
      cycle, m_gids_bam_queue_ticket_bytes, GIDS_CONTROL_BAM_QUEUE_TICKET,
      true, queue_id, gids_sq_in_ticket_offset(), data);
  return cycle;
}

bool gids_backend_t::gids_sq_ticket_turn_ready(
    unsigned queue_id, unsigned long long sq_sequence) const {
  const gids_global_queue_state_t &qs = gids_queue_state();
  unsigned sq_ring_depth = std::max(1U, m_gids_sq_depth);
  unsigned long long expected_turn = sq_sequence / sq_ring_depth;
  unsigned long long ring_pos = sq_sequence % sq_ring_depth;
  size_t ring_index =
      static_cast<size_t>(queue_id) * sq_ring_depth +
      static_cast<size_t>(ring_pos);
  if (ring_index >= qs.sq_turn_counter.size()) return true;
  return qs.sq_turn_counter[ring_index] >= expected_turn;
}

unsigned long long gids_backend_t::apply_gids_sq_commit(
    unsigned queue_id, unsigned long long cycle,
    unsigned long long sq_sequence, const mem_fetch *data,
    bool allocate_cid) {
  gids_global_queue_state_t &qs = gids_queue_state();
  unsigned sq_ring_depth = std::max(1U, m_gids_sq_depth);
  unsigned long long ring_pos = sq_sequence % sq_ring_depth;
  size_t ring_index =
      static_cast<size_t>(queue_id) * sq_ring_depth +
      static_cast<size_t>(ring_pos);

  reserve_gids_bam_sq(queue_id);
  if (allocate_cid) reserve_gids_bam_cid(queue_id);

  cycle = issue_gids_micro_op(GIDS_UOP_SQ_COMMIT, data, cycle, 1,
                              m_gids_sq_entry_bytes, false);
  cycle = schedule_gids_control_memory_ready(
      cycle, m_gids_sq_entry_bytes, GIDS_CONTROL_SQ_ENTRY, true, queue_id,
      ring_pos * m_gids_sq_entry_bytes, data);

  cycle = schedule_gids_control_memory_ready(
      cycle, m_gids_bam_queue_lock_bytes, GIDS_CONTROL_BAM_QUEUE_LOCK, true,
      queue_id, gids_sq_tail_mark_offset(sq_sequence), data);

  if (ring_index < qs.sq_ready_mark.size()) {
    qs.sq_ready_mark[ring_index] = 1;
  }

  if (queue_id < qs.sq_tail_release_next_ready.size()) {
    // Retry reads land in the caller's dependency-capture window, so the
    // storage issue waits for them like the device thread does.
    cycle = apply_gids_bam_queue_lock_backoff(
        cycle, qs.sq_tail_release_next_ready[queue_id], queue_id,
        gids_queue_tail_lock_offset(), data);
  }
  m_gids_bam_queue_lock_acquires++;
  m_gids_bam_metadata_atomic_ops++;
  m_gids_bam_metadata_atomic_bytes += m_gids_bam_queue_lock_bytes;
  cycle = schedule_gids_control_memory_ready(
      cycle, m_gids_bam_queue_lock_bytes, GIDS_CONTROL_BAM_QUEUE_LOCK, true,
      queue_id, gids_queue_tail_lock_offset(), data);

  unsigned long long tail = queue_id < qs.sq_tail.size()
                                ? qs.sq_tail[queue_id]
                                : sq_sequence;
  unsigned long long advanced = 0;
  while (queue_id < qs.sq_tail.size()) {
    unsigned long long tail_pos = qs.sq_tail[queue_id] % sq_ring_depth;
    size_t tail_index =
        static_cast<size_t>(queue_id) * sq_ring_depth +
        static_cast<size_t>(tail_pos);
    if (tail_index >= qs.sq_ready_mark.size() ||
        !qs.sq_ready_mark[tail_index]) {
      break;
    }
    qs.sq_ready_mark[tail_index] = 0;
    qs.sq_tail[queue_id]++;
    advanced++;
    if (m_gids_sq_depth > 0 &&
        (qs.sq_tail[queue_id] % m_gids_sq_depth) == 0) {
      qs.sq_phase[queue_id] = !qs.sq_phase[queue_id];
      m_gids_sq_tail_wraps++;
    }
  }
  if (advanced == 0) {
    m_gids_sq_hole_cycles++;
    if (queue_id < qs.sq_tail_release_next_ready.size()) {
      // The SQ tail lock was still acquired and its mark scan was issued.
      // Preserve that lock hold time even though an earlier SQE left a hole.
      qs.sq_tail_release_next_ready[queue_id] = cycle;
    }
    return cycle;
  }
  if (queue_id < qs.sq_tail_release_next_ready.size()) {
    cycle = std::max(cycle, qs.sq_tail_release_next_ready[queue_id]);
  }
  tail = queue_id < qs.sq_tail.size() ? qs.sq_tail[queue_id]
                                          : tail + advanced;
  bool ring_doorbell = true;
  if (queue_id < qs.sq_last_doorbell.size()) {
    ring_doorbell = qs.sq_last_doorbell[queue_id] != tail;
    qs.sq_last_doorbell[queue_id] = tail;
  }
  if (ring_doorbell) {
    cycle = issue_gids_micro_op(GIDS_UOP_MMIO_DOORBELL, data, cycle, 1,
                                m_gids_doorbell_bytes, false);
    cycle = schedule_gids_pcie_fabric_ready(
        cycle, GIDS_PCIE_MMIO_DOORBELL, m_gids_doorbell_bytes);
    m_gids_sq_doorbells++;
    m_gids_sq_doorbell_batches++;
    m_gids_sq_doorbell_sqe_total += advanced;
  }
  m_gids_sq_doorbell_total_cycles += m_gids_sq_doorbell_cycles;
  cycle += m_gids_sq_doorbell_cycles;
  if (queue_id < qs.sq_tail_release_next_ready.size()) {
    qs.sq_tail_release_next_ready[queue_id] = cycle;
  }
  return cycle;
}

unsigned long long gids_backend_t::apply_gids_sq_issue(
    unsigned queue_id, unsigned long long cycle, const mem_fetch *data,
    unsigned long long *sq_sequence, bool allocate_cid) {
  unsigned long long entry_seq = ~0ULL;
  cycle = apply_gids_sq_ticket_fetch(queue_id, cycle, data, &entry_seq);
  if (sq_sequence) *sq_sequence = entry_seq;
  if (!gids_sq_ticket_turn_ready(queue_id, entry_seq)) {
    const gids_global_queue_state_t &qs = gids_queue_state();
    unsigned sq_ring_depth = std::max(1U, m_gids_sq_depth);
    unsigned long long expected_turn = entry_seq / sq_ring_depth;
    unsigned long long ring_pos = entry_seq % sq_ring_depth;
    size_t ring_index =
        static_cast<size_t>(queue_id) * sq_ring_depth +
        static_cast<size_t>(ring_pos);
    unsigned long long current_turn =
        ring_index < qs.sq_turn_counter.size()
            ? qs.sq_turn_counter[ring_index]
            : expected_turn;
    unsigned long long wait_cycles =
        expected_turn > current_turn ? expected_turn - current_turn : 1;
    cycle = schedule_gids_bam_sq_ticket_turn_wait_ready(
        cycle, queue_id, wait_cycles, data, entry_seq);
  }
  return apply_gids_sq_commit(queue_id, cycle, entry_seq, data, allocate_cid);
}

unsigned long long gids_backend_t::apply_gids_swarmio_dispatch_fetch(
    unsigned queue_id, unsigned long long cycle,
    std::vector<gids_control_event_t *> *dependencies) {
  gids_global_queue_state_t &qs = gids_queue_state();
  if (queue_id >= qs.swarmio_sq_fetched_pos.size()) return cycle;
  unsigned long long tail =
      queue_id < qs.sq_tail.size() ? qs.sq_tail[queue_id] : 0;
  unsigned long long fetched = qs.swarmio_sq_fetched_pos[queue_id];
  if (tail <= fetched) return cycle;

  unsigned long long pending = tail - fetched;
  unsigned long long fetch_limit = m_gids_swarmio_max_fetch_sqes == 0
                                       ? pending
                                       : m_gids_swarmio_max_fetch_sqes;
  unsigned long long fetch_count = std::min(pending, fetch_limit);
  if (fetch_count == 0) fetch_count = 1;
  unsigned long long fetch_bytes = fetch_count * m_gids_sq_entry_bytes;
  unsigned long long fetch_pos =
      m_gids_sq_depth == 0 ? fetched : (fetched % m_gids_sq_depth);

  if (m_gids_sq_depth > 0 && fetch_pos + fetch_count > m_gids_sq_depth) {
    unsigned long long first_count = m_gids_sq_depth - fetch_pos;
    unsigned long long second_count = fetch_count - first_count;
    cycle = schedule_gids_control_dependency_ready(
        cycle, first_count * m_gids_sq_entry_bytes,
        GIDS_CONTROL_SWARMIO_SQ_FETCH, false, queue_id,
        fetch_pos * m_gids_sq_entry_bytes, dependencies);
    cycle = schedule_gids_control_dependency_ready(
        cycle, second_count * m_gids_sq_entry_bytes,
        GIDS_CONTROL_SWARMIO_SQ_FETCH, false, queue_id, 0, dependencies);
  } else {
    cycle = schedule_gids_control_dependency_ready(
        cycle, fetch_bytes, GIDS_CONTROL_SWARMIO_SQ_FETCH, false, queue_id,
        fetch_pos * m_gids_sq_entry_bytes, dependencies);
  }

  qs.swarmio_sq_fetched_pos[queue_id] += fetch_count;
  m_gids_swarmio_dispatch_fetches++;
  m_gids_swarmio_dispatch_sqe_fetched += fetch_count;
  m_gids_swarmio_dispatch_fetch_bytes += fetch_bytes;
  cycle = schedule_gids_pcie_fabric_ready(cycle, GIDS_PCIE_SQE_FETCH,
                                          fetch_bytes);
  m_gids_swarmio_dispatch_max_batch =
      std::max(m_gids_swarmio_dispatch_max_batch, fetch_count);
  return cycle;
}

unsigned long long gids_backend_t::apply_gids_swarmio_worker_dma(
    unsigned worker_id, unsigned long long cycle, unsigned long long bytes) {
  gids_global_queue_state_t &qs = gids_queue_state();
  if (worker_id >= qs.swarmio_worker_next_ready.size()) return cycle;
  if (bytes == 0) bytes = m_gids_cache_page_size;
  unsigned long long descs = (bytes + 4095ULL) / 4096ULL;
  if (descs == 0) descs = 1;
  unsigned long long batch_capacity =
      static_cast<unsigned long long>(
          std::max(1U, m_gids_swarmio_dma_batch_size)) *
      static_cast<unsigned long long>(
          std::max(1U, m_gids_swarmio_dma_descs_per_worker));
  if (batch_capacity == 0) batch_capacity = 1;
  unsigned long long batches =
      (descs + batch_capacity - 1) / batch_capacity;
  if (batches == 0) batches = 1;

  unsigned long long start_cycle =
      std::max(cycle, qs.swarmio_worker_next_ready[worker_id]);
  unsigned long long queue_delay =
      start_cycle >= cycle ? start_cycle - cycle : 0;
  unsigned long long service_cycles =
      m_gids_swarmio_worker_dma_issue_cycles * batches;
  unsigned long long ready_cycle = start_cycle + service_cycles;
  qs.swarmio_worker_next_ready[worker_id] = ready_cycle;

  m_gids_swarmio_worker_dma_requests++;
  m_gids_swarmio_worker_dma_descs += descs;
  m_gids_swarmio_worker_dma_batches += batches;
  m_gids_swarmio_worker_dma_queue_delay_cycles += queue_delay;
  m_gids_swarmio_worker_dma_max_queue_delay =
      std::max(m_gids_swarmio_worker_dma_max_queue_delay, queue_delay);
  return ready_cycle;
}

bool gids_backend_t::apply_gids_swarmio_commit(
    unsigned queue_id, unsigned worker_id, unsigned long long cycle,
    unsigned long long *ready_cycle_out) {
  if (ready_cycle_out) *ready_cycle_out = cycle;
  if (!gids_storage_uses_swarmio_artifact()) return true;
  unsigned workers_per_service_unit =
      std::max(1U, m_gids_swarmio_workers_per_service_unit);
  unsigned service_unit = worker_id / workers_per_service_unit;
  gids_global_queue_state_t &qs = gids_queue_state();
  if (service_unit >= qs.swarmio_committer_next_ready.size()) {
    service_unit = gids_swarmio_service_unit_for_queue(queue_id);
  }
  if (service_unit >= qs.swarmio_committer_next_ready.size()) return true;
  if (gids_swarmio_commit_queue_full(worker_id)) {
    unsigned long long retry_cycle = cycle;
    account_gids_swarmio_commit_queue_wait(worker_id, cycle, &retry_cycle);
    if (ready_cycle_out) *ready_cycle_out = retry_cycle;
    return false;
  }

  unsigned long long start_cycle =
      std::max(cycle, qs.swarmio_committer_next_ready[service_unit]);
  unsigned long long queue_delay =
      start_cycle >= cycle ? start_cycle - cycle : 0;
  unsigned long long ready_cycle = start_cycle + m_gids_swarmio_commit_cycles;
  qs.swarmio_committer_next_ready[service_unit] = ready_cycle;
  if (service_unit < qs.swarmio_commit_queue_releases.size()) {
    qs.swarmio_commit_queue_releases[service_unit].push_back(ready_cycle);
    qs.swarmio_commit_total_occupancy++;
    qs.swarmio_commit_next_release_cycle =
        std::min(qs.swarmio_commit_next_release_cycle, ready_cycle);
    qs.swarmio_commit_total_occupancy_max =
        std::max(qs.swarmio_commit_total_occupancy_max,
                 qs.swarmio_commit_total_occupancy);
    qs.swarmio_commit_queue_occupancy_max =
        std::max<unsigned long long>(
            qs.swarmio_commit_queue_occupancy_max,
            qs.swarmio_commit_queue_releases[service_unit].size());
    m_gids_swarmio_commit_queue_max =
        std::max<unsigned long long>(
            m_gids_swarmio_commit_queue_max,
            qs.swarmio_commit_queue_releases[service_unit].size());
  }
  release_gids_swarmio_worker(worker_id);

  m_gids_swarmio_commit_enqueues++;
  m_gids_swarmio_commit_completions++;
  m_gids_swarmio_commit_queue_delay_cycles += queue_delay;
  m_gids_swarmio_commit_max_queue_delay =
      std::max(m_gids_swarmio_commit_max_queue_delay, queue_delay);
  ready_cycle = schedule_gids_control_memory_ready(
      ready_cycle, m_gids_cq_entry_bytes, GIDS_CONTROL_SWARMIO_COMMIT_DESC,
      true, queue_id, m_gids_swarmio_commit_enqueues * m_gids_cq_entry_bytes);
  if (ready_cycle_out) *ready_cycle_out = ready_cycle;
  return true;
}

void gids_backend_t::release_gids_completion_queue_resources(
    unsigned queue_id, unsigned long long sq_entries_to_release,
    unsigned long long cq_entries_to_release,
    unsigned long long cid_entries_to_release, bool release_cid,
    bool sq_head_target_valid, unsigned long long sq_head_target,
    unsigned cid_id) {
  gids_global_queue_state_t &qs = gids_queue_state();
  account_gids_global_queue_occupancy(now());
  unsigned long long cq_release_count = 0;
  unsigned long long local_cq_release_count = 0;
  if (queue_id < qs.cq_occupancy.size() &&
      qs.cq_occupancy[queue_id] > 0) {
    cq_release_count =
        std::min<unsigned long long>(qs.cq_occupancy[queue_id],
                                     cq_entries_to_release);
    qs.cq_occupancy[queue_id] -= cq_release_count;
    if (queue_id < m_gids_cq_occupancy.size()) {
      local_cq_release_count =
          std::min<unsigned long long>(m_gids_cq_occupancy[queue_id],
                                       cq_release_count);
      m_gids_cq_occupancy[queue_id] -= local_cq_release_count;
    }
    m_gids_cq_total_occupancy =
        m_gids_cq_total_occupancy > local_cq_release_count
            ? m_gids_cq_total_occupancy - local_cq_release_count
            : 0;
    s_gids_global_cq_total_occupancy =
        s_gids_global_cq_total_occupancy > cq_release_count
            ? s_gids_global_cq_total_occupancy - cq_release_count
            : 0;
  }
  if (queue_id < qs.cq_head.size()) {
    unsigned cq_ring_depth = std::max(1U, m_gids_cq_depth);
    for (unsigned long long i = 0; i < cq_release_count; ++i) {
      unsigned long long old_head = qs.cq_head[queue_id];
      size_t index = static_cast<size_t>(queue_id) * cq_ring_depth +
                     static_cast<size_t>(old_head % cq_ring_depth);
      if (index < qs.cq_visible_mark.size() &&
          qs.cq_visible_seq[index] == old_head) {
        qs.cq_visible_mark[index] = 0;
        qs.cq_visible_seq[index] = ~0ULL;
      }
      qs.cq_head[queue_id]++;
      if (m_gids_cq_depth > 0 &&
          (qs.cq_head[queue_id] % m_gids_cq_depth) == 0) {
        m_gids_cq_head_wraps++;
      }
    }
  }

  unsigned long long sq_release_count = 0;
  unsigned long long local_sq_release_count = 0;
  if (queue_id < qs.sq_occupancy.size() &&
      qs.sq_occupancy[queue_id] > 0) {
    if (sq_head_target_valid && m_gids_sq_depth > 0 &&
        queue_id < qs.sq_head.size()) {
      unsigned long long current_head = qs.sq_head[queue_id];
      sq_entries_to_release = sq_head_target > current_head
                                  ? sq_head_target - current_head
                                  : 0;
    }
    sq_release_count =
        std::min<unsigned long long>(qs.sq_occupancy[queue_id],
                                     sq_entries_to_release);
    qs.sq_occupancy[queue_id] -= sq_release_count;
    if (queue_id < m_gids_sq_occupancy.size()) {
      local_sq_release_count =
          std::min<unsigned long long>(m_gids_sq_occupancy[queue_id],
                                       sq_release_count);
      m_gids_sq_occupancy[queue_id] -= local_sq_release_count;
    }
    m_gids_sq_total_occupancy =
        m_gids_sq_total_occupancy > local_sq_release_count
            ? m_gids_sq_total_occupancy - local_sq_release_count
            : 0;
    s_gids_global_sq_total_occupancy =
        s_gids_global_sq_total_occupancy > sq_release_count
            ? s_gids_global_sq_total_occupancy - sq_release_count
            : 0;
  }
  if (queue_id < qs.sq_head.size()) {
    unsigned sq_ring_depth = std::max(1U, m_gids_sq_depth);
    for (unsigned long long i = 0; i < sq_release_count; ++i) {
      unsigned long long old_sq_head = qs.sq_head[queue_id];
      unsigned long long old_pos = old_sq_head % sq_ring_depth;
      size_t old_index =
          static_cast<size_t>(queue_id) * sq_ring_depth +
          static_cast<size_t>(old_pos);
      qs.sq_head[queue_id]++;
      if (old_index < qs.sq_turn_counter.size()) {
        qs.sq_turn_counter[old_index] =
            std::max<unsigned long long>(
                qs.sq_turn_counter[old_index],
                (old_sq_head / sq_ring_depth) + 1);
      }
      if (m_gids_sq_depth > 0 &&
          (qs.sq_head[queue_id] % m_gids_sq_depth) == 0) {
        m_gids_sq_head_wraps++;
      }
      m_gids_sq_head_advance_total++;
    }
  }

  unsigned long long cid_release_count = 0;
  unsigned long long local_cid_release_count = 0;
  if (queue_id < qs.cid_occupancy.size() &&
      qs.cid_occupancy[queue_id] > 0 && cid_entries_to_release > 0) {
    cid_release_count =
        std::min<unsigned long long>(qs.cid_occupancy[queue_id],
                                     cid_entries_to_release);
    qs.cid_occupancy[queue_id] -= cid_release_count;
    if (queue_id < m_gids_cid_occupancy.size()) {
      local_cid_release_count =
          std::min<unsigned long long>(m_gids_cid_occupancy[queue_id],
                                       cid_release_count);
      m_gids_cid_occupancy[queue_id] -= local_cid_release_count;
    }
    m_gids_cid_total_occupancy =
        m_gids_cid_total_occupancy > local_cid_release_count
            ? m_gids_cid_total_occupancy - local_cid_release_count
            : 0;
    s_gids_global_cid_total_occupancy =
        s_gids_global_cid_total_occupancy > cid_release_count
            ? s_gids_global_cid_total_occupancy - cid_release_count
            : 0;
    m_gids_cid_releases += cid_release_count;
    if (release_cid) {
      if (cid_id != ~0U) {
        release_gids_bam_cid_slot(queue_id, cid_id);
      } else {
        for (unsigned long long i = 0; i < cid_release_count; ++i) {
          release_gids_bam_cid_slot(
              queue_id, static_cast<unsigned>(i % std::max(1U, m_gids_cid_count)));
        }
      }
    }
  }

  // A command can be admitted only after all three bounded queue resources
  // become reusable.  Wake at most one FIFO carrier per complete resource
  // tuple; the carrier rechecks the shared queue state before allocation.
  unsigned long long reusable_entries = sq_release_count;
  if (m_gids_cq_depth > 0) {
    reusable_entries = std::min(reusable_entries, cq_release_count);
  }
  if (m_gids_cid_count > 0) {
    reusable_entries = release_cid
                           ? std::min(reusable_entries, cid_release_count)
                           : 0;
  }
  if (reusable_entries > 0) {
    wake_gids_direct_io_resource_waiters(queue_id, reusable_entries, now());
  }
  sample_gids_direct_io_queue_pressure();
}

void gids_backend_t::account_gids_cq_precompletion_polling(
    unsigned long long poll_start_cycle, unsigned long long cqe_visible_cycle) {
  if (poll_start_cycle == 0 || cqe_visible_cycle <= poll_start_cycle) return;
  unsigned long long wait_cycles = cqe_visible_cycle - poll_start_cycle;
  m_gids_cq_poll_wait_cycles += wait_cycles;
  m_gids_cq_poll_wait_max_cycles =
      std::max(m_gids_cq_poll_wait_max_cycles, wait_cycles);
  m_gids_polling_warp_cycles += wait_cycles;
}

void gids_backend_t::enqueue_gids_cq_poll_wait(
    unsigned long long poll_start_cycle, gids_control_event_t *cqe_write_event,
    unsigned queue_id, const mem_fetch *poll_owner,
    unsigned long long poll_index, unsigned long long cq_sequence,
    unsigned long long target_cycle,
    unsigned long long poll_async_token_id) {
  if (poll_start_cycle == 0) return;
  if (cqe_write_event == NULL && target_cycle <= poll_start_cycle) return;
  retain_gids_control_event(cqe_write_event);
  gids_cq_poll_wait_event_t event(poll_start_cycle, cqe_write_event, queue_id,
                                  poll_owner, poll_index, cq_sequence,
                                  target_cycle);
  assert(m_gids_next_dependency_event_sequence != ~0ULL);
  event.creation_sequence = ++m_gids_next_dependency_event_sequence;
  event.poll_async_token_id = poll_async_token_id;
  event.virtual_warp_key = m_gids_virtual_warp_key_override;
  event.next_poll_cycle = std::max(poll_start_cycle, now());
  m_gids_cq_poll_wait_events.push_back(event);
  std::list<gids_cq_poll_wait_event_t>::iterator inserted =
      m_gids_cq_poll_wait_events.end();
  --inserted;
  m_gids_cq_poll_wait_iters[&(*inserted)] = inserted;
  schedule_gids_cq_poll_wait_event(&(*inserted));
}

void gids_backend_t::mark_gids_cq_entry_visible(
    unsigned queue_id, unsigned long long cq_sequence) {
  if (cq_sequence == ~0ULL || m_gids_cq_depth == 0) return;
  gids_global_queue_state_t &qs = gids_queue_state();
  unsigned cq_ring_depth = std::max(1U, m_gids_cq_depth);
  size_t index = static_cast<size_t>(queue_id) * cq_ring_depth +
                 static_cast<size_t>(cq_sequence % cq_ring_depth);
  if (index >= qs.cq_visible_mark.size()) return;
  qs.cq_visible_mark[index] = 1;
  qs.cq_visible_seq[index] = cq_sequence;
}

unsigned long long gids_backend_t::gids_cq_poll_status_bytes() const {
  return std::min<unsigned long long>(4, std::max(1ULL, m_gids_cq_entry_bytes));
}

unsigned long long gids_backend_t::gids_cq_poll_status_offset() const {
  return m_gids_cq_entry_bytes > gids_cq_poll_status_bytes()
             ? m_gids_cq_entry_bytes - gids_cq_poll_status_bytes()
             : 0;
}

unsigned long long gids_backend_t::gids_cq_failed_scan_entries(
    unsigned queue_id) const {
  const gids_global_queue_state_t &qs = gids_queue_state();
  unsigned long long scan_limit =
      m_gids_cq_scan_depth == 0
          ? (m_gids_cq_depth > 1 ? m_gids_cq_depth - 1 : 1)
          : m_gids_cq_scan_depth;
  if (scan_limit == 0) scan_limit = 1;
  if (m_gids_cq_depth == 0 || queue_id >= qs.cq_head.size()) return 1;
  unsigned cq_ring_depth = std::max(1U, m_gids_cq_depth);
  unsigned long long scan_entries = 0;
  unsigned long long seq = qs.cq_head[queue_id];
  while (scan_entries < scan_limit) {
    size_t index = static_cast<size_t>(queue_id) * cq_ring_depth +
                   static_cast<size_t>(seq % cq_ring_depth);
    scan_entries++;
    if (index >= qs.cq_visible_mark.size() ||
        !qs.cq_visible_mark[index] ||
        qs.cq_visible_seq[index] != seq) {
      break;
    }
    seq++;
  }
  return std::max(1ULL, scan_entries);
}

void gids_backend_t::register_gids_cq_poll_waiter(
    gids_cq_poll_wait_event_t *waiter, gids_control_event_t *dependency) {
  if (!waiter || !dependency) return;
  if (dependency->ready_cycle != 0 && dependency->ready_cycle <= now()) return;
  std::vector<gids_control_event_t *> &deps =
      waiter->registered_poll_dependencies;
  if (std::find(deps.begin(), deps.end(), dependency) == deps.end()) {
    deps.push_back(dependency);
  }
  std::vector<gids_cq_poll_wait_event_t *> &waiters =
      m_gids_cq_poll_waiters_by_control[dependency];
  if (std::find(waiters.begin(), waiters.end(), waiter) == waiters.end()) {
    waiters.push_back(waiter);
  }
}

void gids_backend_t::unregister_gids_cq_poll_waiter(
    gids_cq_poll_wait_event_t *waiter) {
  if (!waiter) return;
  for (size_t i = 0; i < waiter->registered_poll_dependencies.size(); ++i) {
    gids_control_event_t *dependency =
        waiter->registered_poll_dependencies[i];
    std::map<gids_control_event_t *,
             std::vector<gids_cq_poll_wait_event_t *> >::iterator found =
        m_gids_cq_poll_waiters_by_control.find(dependency);
    if (found == m_gids_cq_poll_waiters_by_control.end()) continue;
    std::vector<gids_cq_poll_wait_event_t *> &waiters = found->second;
    waiters.erase(std::remove(waiters.begin(), waiters.end(), waiter),
                  waiters.end());
    if (waiters.empty()) {
      m_gids_cq_poll_waiters_by_control.erase(found);
    }
  }
  waiter->registered_poll_dependencies.clear();
  waiter->queued_for_dependency_wake = false;
  m_gids_cq_poll_ready_waiters.erase(waiter);
}

void gids_backend_t::unregister_gids_cq_poll_wait_timed(
    gids_cq_poll_wait_event_t *waiter) {
  if (!waiter) return;
  std::map<gids_cq_poll_wait_event_t *,
           std::multimap<unsigned long long,
                         gids_cq_poll_wait_event_t *>::iterator>::iterator
      found = m_gids_cq_poll_wait_timed_iters.find(waiter);
  if (found == m_gids_cq_poll_wait_timed_iters.end()) return;
  m_gids_cq_poll_wait_timed_events.erase(found->second);
  m_gids_cq_poll_wait_timed_iters.erase(found);
}

void gids_backend_t::schedule_gids_cq_poll_wait_event(
    gids_cq_poll_wait_event_t *waiter) {
  if (!waiter) return;
  unregister_gids_cq_poll_wait_timed(waiter);
  if (m_gids_cq_poll_wait_iters.find(waiter) ==
      m_gids_cq_poll_wait_iters.end()) {
    return;
  }
  unsigned long long wake_cycle =
      std::max(waiter->next_poll_cycle, now());
  if (wake_cycle <= now()) {
    waiter->queued_for_dependency_wake = true;
    m_gids_cq_poll_ready_waiters.insert(waiter);
    m_gids_cq_poll_wait_next_scan_cycle = now();
    return;
  }
  std::multimap<unsigned long long, gids_cq_poll_wait_event_t *>::iterator
      inserted =
          m_gids_cq_poll_wait_timed_events.insert(std::make_pair(wake_cycle,
                                                                 waiter));
  m_gids_cq_poll_wait_timed_iters[waiter] = inserted;
  if (m_gids_cq_poll_wait_next_scan_cycle == 0 ||
      wake_cycle < m_gids_cq_poll_wait_next_scan_cycle) {
    m_gids_cq_poll_wait_next_scan_cycle = wake_cycle;
  }
}

void gids_backend_t::promote_gids_cq_poll_wait_timed_events(
    unsigned long long current_cycle) {
  while (!m_gids_cq_poll_wait_timed_events.empty() &&
         m_gids_cq_poll_wait_timed_events.begin()->first <= current_cycle) {
    gids_cq_poll_wait_event_t *waiter =
        m_gids_cq_poll_wait_timed_events.begin()->second;
    m_gids_cq_poll_wait_timed_iters.erase(waiter);
    m_gids_cq_poll_wait_timed_events.erase(
        m_gids_cq_poll_wait_timed_events.begin());
    if (!waiter) continue;
    if (m_gids_cq_poll_wait_iters.find(waiter) ==
        m_gids_cq_poll_wait_iters.end()) {
      continue;
    }
    waiter->queued_for_dependency_wake = true;
    m_gids_cq_poll_ready_waiters.insert(waiter);
  }
  if (!m_gids_cq_poll_wait_timed_events.empty()) {
    unsigned long long next_cycle =
        m_gids_cq_poll_wait_timed_events.begin()->first;
    if (m_gids_cq_poll_wait_next_scan_cycle == 0 ||
        next_cycle < m_gids_cq_poll_wait_next_scan_cycle) {
      m_gids_cq_poll_wait_next_scan_cycle = next_cycle;
    }
  }
}

bool gids_backend_t::notify_gids_cq_poll_dependency_ready(
    gids_control_event_t *event) {
  if (!event) return false;
  std::map<gids_control_event_t *,
           std::vector<gids_cq_poll_wait_event_t *> >::iterator found =
      m_gids_cq_poll_waiters_by_control.find(event);
  if (found == m_gids_cq_poll_waiters_by_control.end()) return false;

  std::vector<gids_cq_poll_wait_event_t *> waiters = found->second;
  m_gids_cq_poll_waiters_by_control.erase(found);
  bool queued_any = false;
  for (size_t i = 0; i < waiters.size(); ++i) {
    gids_cq_poll_wait_event_t *waiter = waiters[i];
    if (!waiter) continue;
    if (m_gids_cq_poll_wait_iters.find(waiter) ==
        m_gids_cq_poll_wait_iters.end()) {
      continue;
    }
    if (!waiter->queued_for_dependency_wake) {
      waiter->queued_for_dependency_wake = true;
      m_gids_cq_poll_ready_waiters.insert(waiter);
      queued_any = true;
    }
  }
  return queued_any;
}

void gids_backend_t::cycle_gids_cq_poll_waits() {
  unsigned long long current_cycle = now();
  const gids_global_queue_state_t &qs = gids_queue_state();
  if (m_gids_cq_poll_wait_events.empty()) {
    m_gids_cq_poll_wait_next_scan_cycle = 0;
    m_gids_cq_poll_wait_force_scan = false;
    m_gids_cq_poll_ready_waiters.clear();
    m_gids_cq_poll_wait_timed_events.clear();
    m_gids_cq_poll_wait_timed_iters.clear();
    return;
  }
  promote_gids_cq_poll_wait_timed_events(current_cycle);
  bool has_targeted_waiters = !m_gids_cq_poll_ready_waiters.empty();
  if (!m_gids_cq_poll_wait_force_scan && !has_targeted_waiters) {
    return;
  }
  m_gids_cq_poll_wait_scan_cycles++;
  bool full_scan = m_gids_cq_poll_wait_force_scan;
  m_gids_cq_poll_wait_force_scan = false;
  const unsigned long long k_unknown_next_scan = ~0ULL;
  unsigned long long next_scan_cycle = k_unknown_next_scan;
  auto note_next_scan = [&next_scan_cycle](unsigned long long cycle) {
    if (cycle == 0) return;
    if (cycle < next_scan_cycle) next_scan_cycle = cycle;
  };

  auto process_waiter = [this, &qs, current_cycle, &note_next_scan,
                         k_unknown_next_scan](
                            gids_cq_poll_wait_event_t *waiter) -> bool {
    if (!waiter) return true;
    unregister_gids_cq_poll_wait_timed(waiter);
    m_gids_cq_poll_wait_scan_visits++;
    waiter->queued_for_dependency_wake = false;
    m_gids_cq_poll_ready_waiters.erase(waiter);
    if (!waiter->pending_poll_events.empty()) {
      bool pending_ready = true;
      unsigned long long latest_ready = current_cycle;
      bool has_unknown_native_wait = false;
      for (size_t i = 0; i < waiter->pending_poll_events.size(); ++i) {
        gids_control_event_t *poll_event = waiter->pending_poll_events[i];
        if (!poll_event) continue;
        if (poll_event->ready_cycle == 0 ||
            poll_event->ready_cycle > current_cycle) {
          pending_ready = false;
          if (poll_event->ready_cycle == 0) {
            has_unknown_native_wait = true;
          } else {
            note_next_scan(poll_event->ready_cycle);
          }
          break;
        }
        latest_ready = std::max(latest_ready, poll_event->ready_cycle);
      }
      if (!pending_ready) {
        if (has_unknown_native_wait) {
          m_gids_cq_poll_wait_native_sleep_events++;
          note_next_scan(k_unknown_next_scan);
        }
        return false;
      }
      unregister_gids_cq_poll_waiter(waiter);
      bool released_any = false;
      for (size_t i = 0; i < waiter->pending_poll_events.size(); ++i) {
        release_gids_control_event_ref(waiter->pending_poll_events[i],
                                       &released_any);
      }
      waiter->pending_poll_events.clear();
      if (released_any) {
        m_gids_control_force_scan = true;
        m_gids_control_next_scan_cycle = now();
      }
      // sleep_cycles holds BaM's cq_poll nanosleep ladder (8 -> 256);
      // GIDS_BAM_NANOSLEEP_UNIT converts it when it is applied.
      unsigned long long sleep_cycles =
          gids_bam_nanosleep_cycles(waiter->sleep_cycles);
      waiter->next_poll_cycle =
          std::max(latest_ready, current_cycle) +
          std::max(1ULL, m_gids_cq_poll_cycles) + sleep_cycles;
      if (waiter->sleep_cycles < 256) {
        waiter->sleep_cycles = std::min(256ULL, waiter->sleep_cycles * 2);
      }
      schedule_gids_cq_poll_wait_event(waiter);
      note_next_scan(waiter->next_poll_cycle);
      return false;
    }
    gids_control_event_t *event = waiter->cqe_write_event;
    unsigned long long target_ready = waiter->target_cycle;
    if (event != NULL) {
      if (event->ready_cycle != 0) target_ready = event->ready_cycle;
    }
    if (target_ready == 0 || target_ready > current_cycle) {
      if (waiter->next_poll_cycle <= current_cycle) {
        unsigned long long poll_cycle = current_cycle;
        m_gids_cq_poll_wait_rounds++;
        m_gids_cq_poll_attempts++;
        m_gids_cq_poll_misses++;
        m_gids_cq_phase_mismatches++;
        m_gids_polling_warp_reentries++;
        m_gids_waiting_warp_events++;
        unsigned cq_ring_depth = std::max(1U, m_gids_cq_depth);
        unsigned long long poll_status_bytes = gids_cq_poll_status_bytes();
        unsigned long long poll_status_offset = gids_cq_poll_status_offset();
        unsigned long long cq_head = waiter->queue_id < qs.cq_head.size()
                                         ? qs.cq_head[waiter->queue_id]
                                         : 0;
        unsigned long long failed_scan_entries =
            gids_cq_failed_scan_entries(waiter->queue_id);
        unsigned long long failed_scan_bytes =
            failed_scan_entries * poll_status_bytes;
        unsigned long long poll_head_pos =
            m_gids_cq_depth == 0 ? cq_head : (cq_head % cq_ring_depth);
        unsigned long long old_virtual_warp_key =
            m_gids_virtual_warp_key_override;
        if (waiter->virtual_warp_key != 0) {
          m_gids_virtual_warp_key_override = waiter->virtual_warp_key;
        }
        issue_gids_micro_op(GIDS_UOP_CQ_POLL, waiter->poll_owner, poll_cycle, 1,
                            failed_scan_bytes, false);
        auto retain_pending_poll =
            [this, waiter](gids_control_event_t *poll_event) {
              if (!poll_event) return;
              mark_gids_poll_async_stage(poll_event,
                                         waiter->poll_async_token_id,
                                         GIDS_POLL_ASYNC_CQ_POLL);
              retain_gids_control_event(poll_event);
              waiter->pending_poll_events.push_back(poll_event);
              register_gids_cq_poll_waiter(waiter, poll_event);
              m_gids_control_force_scan = true;
              m_gids_control_next_scan_cycle = now();
            };
        if (m_gids_cq_depth > 0 &&
            poll_head_pos + failed_scan_entries > cq_ring_depth) {
          unsigned long long first_entries = cq_ring_depth - poll_head_pos;
          unsigned long long second_entries = failed_scan_entries - first_entries;
          gids_control_event_t *first_poll_event = NULL;
          gids_control_event_t *second_poll_event = NULL;
          schedule_gids_control_memory_ready(
              poll_cycle, first_entries * poll_status_bytes,
              GIDS_CONTROL_CQ_POLL, false, waiter->queue_id,
              poll_head_pos * m_gids_cq_entry_bytes + poll_status_offset,
              waiter->poll_owner, NULL, &first_poll_event);
          schedule_gids_control_memory_ready(
              poll_cycle, second_entries * poll_status_bytes,
              GIDS_CONTROL_CQ_POLL, false, waiter->queue_id,
              poll_status_offset, waiter->poll_owner, NULL,
              &second_poll_event);
          retain_pending_poll(first_poll_event);
          retain_pending_poll(second_poll_event);
        } else {
          gids_control_event_t *poll_event = NULL;
          schedule_gids_control_memory_ready(
              poll_cycle, failed_scan_bytes, GIDS_CONTROL_CQ_POLL, false,
              waiter->queue_id,
              poll_head_pos * m_gids_cq_entry_bytes + poll_status_offset,
              waiter->poll_owner, NULL, &poll_event);
          retain_pending_poll(poll_event);
        }
        m_gids_virtual_warp_key_override = old_virtual_warp_key;
        m_gids_cq_scan_entries += failed_scan_entries;
        m_gids_cq_scan_rounds++;
        if (waiter->pending_poll_events.empty()) {
          unsigned long long step =
              std::max(1ULL, m_gids_cq_poll_cycles) +
              gids_bam_nanosleep_cycles(waiter->sleep_cycles);
          waiter->next_poll_cycle = poll_cycle + step;
          if (waiter->sleep_cycles < 256) {
            waiter->sleep_cycles = std::min(256ULL, waiter->sleep_cycles * 2);
          }
          schedule_gids_cq_poll_wait_event(waiter);
          note_next_scan(waiter->next_poll_cycle);
        } else {
          bool has_unknown_native_wait = false;
          for (size_t i = 0; i < waiter->pending_poll_events.size(); ++i) {
            gids_control_event_t *poll_event =
                waiter->pending_poll_events[i];
            if (!poll_event) continue;
            if (poll_event->ready_cycle == 0) {
              has_unknown_native_wait = true;
            } else {
              note_next_scan(poll_event->ready_cycle);
            }
          }
          if (has_unknown_native_wait) {
            m_gids_cq_poll_wait_native_sleep_events++;
            note_next_scan(k_unknown_next_scan);
          }
        }
      } else {
        schedule_gids_cq_poll_wait_event(waiter);
        note_next_scan(waiter->next_poll_cycle);
      }
      if (event == NULL && target_ready != 0) note_next_scan(target_ready);
      return false;
    }
    mark_gids_cq_entry_visible(waiter->queue_id, waiter->cq_sequence);
    account_gids_cq_precompletion_polling(waiter->poll_start_cycle,
                                          target_ready);
    unregister_gids_cq_poll_waiter(waiter);
    bool released_any = false;
    release_gids_control_event_ref(event, &released_any);
    return true;
  };

  if (full_scan) {
    for (std::list<gids_cq_poll_wait_event_t>::iterator it =
             m_gids_cq_poll_wait_events.begin();
         it != m_gids_cq_poll_wait_events.end();) {
      gids_cq_poll_wait_event_t *waiter = &(*it);
      if (process_waiter(waiter)) {
        unregister_gids_cq_poll_waiter(waiter);
        unregister_gids_cq_poll_wait_timed(waiter);
        m_gids_cq_poll_wait_iters.erase(waiter);
        it = m_gids_cq_poll_wait_events.erase(it);
      } else {
        ++it;
      }
    }
  } else {
    std::vector<gids_cq_poll_wait_event_t *> ready_waiters(
        m_gids_cq_poll_ready_waiters.begin(),
        m_gids_cq_poll_ready_waiters.end());
    m_gids_cq_poll_ready_waiters.clear();
    for (size_t i = 0; i < ready_waiters.size(); ++i) {
      gids_cq_poll_wait_event_t *waiter = ready_waiters[i];
      std::map<gids_cq_poll_wait_event_t *,
               std::list<gids_cq_poll_wait_event_t>::iterator>::iterator
          found = m_gids_cq_poll_wait_iters.find(waiter);
      if (found == m_gids_cq_poll_wait_iters.end()) continue;
      if (process_waiter(waiter)) {
        unregister_gids_cq_poll_waiter(waiter);
        unregister_gids_cq_poll_wait_timed(waiter);
        m_gids_cq_poll_wait_events.erase(found->second);
        m_gids_cq_poll_wait_iters.erase(found);
      }
    }
  }
  if (!m_gids_cq_poll_wait_timed_events.empty()) {
    note_next_scan(m_gids_cq_poll_wait_timed_events.begin()->first);
  }
  if (m_gids_cq_poll_wait_events.empty()) {
    m_gids_cq_poll_wait_next_scan_cycle = 0;
  } else if (next_scan_cycle != k_unknown_next_scan) {
    m_gids_cq_poll_wait_next_scan_cycle = next_scan_cycle;
  } else {
    m_gids_cq_poll_wait_next_scan_cycle = k_unknown_next_scan;
  }
}

unsigned long long gids_backend_t::apply_gids_completion_protocol(
    unsigned queue_id, unsigned long long cycle, bool release_cid,
    const mem_fetch *data, unsigned long long sq_sequence,
    unsigned long long poll_start_cycle,
    unsigned long long cq_poll_group_id, unsigned cid_id) {
  gids_global_queue_state_t &qs = gids_queue_state();
  unsigned long long cq_head = queue_id < qs.cq_head.size()
                                   ? qs.cq_head[queue_id]
                                   : 0;
  unsigned long long cq_tail = queue_id < qs.cq_tail.size()
                                   ? qs.cq_tail[queue_id]
                                   : m_gids_cq_poll_attempts;
  unsigned long long cq_sequence = cq_tail;
  unsigned cq_ring_depth = std::max(1U, m_gids_cq_depth);
  unsigned long long cqe_pos = cq_sequence % cq_ring_depth;
  gids_control_capture_cursor_t release_control_begin =
      begin_gids_control_dependency_capture();
  bool direct_poll_token = m_gids_direct_io_mode;
  unsigned long long poll_async_token_id =
      ++m_gids_next_poll_async_token_id;
  if (direct_poll_token) {
    m_gids_direct_io_poll_tokens_created++;
  }
  unsigned long long protocol_ready = schedule_gids_pcie_fabric_ready(
      cycle, GIDS_PCIE_CQE_WRITE, m_gids_cq_entry_bytes);
  gids_control_event_t *cqe_write_event = NULL;
  std::vector<gids_control_event_t *> cq_poll_read_events;
  if (gids_control_uses_native()) {
    cqe_write_event = schedule_gids_control_memory_event(
        protocol_ready, m_gids_cq_entry_bytes, GIDS_CONTROL_CQ_ENTRY, true,
        queue_id, cqe_pos * m_gids_cq_entry_bytes, data);
    cqe_write_event->dma_visibility_token = m_gids_active_dma_visibility_token;
    if (cqe_write_event->dma_visibility_token) ++m_gids_dma_cq_gate_events;
    mark_gids_poll_async_stage(cqe_write_event, poll_async_token_id,
                               GIDS_POLL_ASYNC_CQ_VISIBILITY);
    enqueue_gids_cq_poll_wait(poll_start_cycle, cqe_write_event, queue_id,
                              data, cqe_pos, cq_sequence, 0,
                              poll_async_token_id);
  } else {
    protocol_ready = schedule_gids_control_memory_ready(
        protocol_ready, m_gids_cq_entry_bytes, GIDS_CONTROL_CQ_ENTRY, true,
        queue_id, cqe_pos * m_gids_cq_entry_bytes, data);
    account_gids_cq_precompletion_polling(poll_start_cycle, protocol_ready);
  }
  cq_tail++;
  if (queue_id < qs.cq_tail.size()) {
    qs.cq_tail[queue_id] = cq_tail;
    if (m_gids_cq_depth > 0 && (cq_tail % m_gids_cq_depth) == 0) {
      qs.cq_phase[queue_id] = !qs.cq_phase[queue_id];
      m_gids_cq_tail_wraps++;
    }
  }
  unsigned long long entries_available =
      cq_tail >= cq_head ? cq_tail - cq_head : 0;
  unsigned long long target_distance =
      cq_sequence >= cq_head ? cq_sequence - cq_head : 0;
  unsigned long long scan_limit =
      m_gids_cq_scan_depth == 0
          ? (m_gids_cq_depth > 1 ? m_gids_cq_depth - 1 : 1)
          : m_gids_cq_scan_depth;
  if (scan_limit == 0) scan_limit = 1;
  unsigned long long entries_needed = target_distance + 1;
  unsigned long long poll_rounds =
      (entries_needed + scan_limit - 1) / scan_limit;
  if (poll_rounds == 0) poll_rounds = 1;
  unsigned long long scan_entries =
      std::min(entries_needed, entries_available);
  if (scan_entries == 0) scan_entries = 1;
  unsigned long long timing_scan_entries = scan_entries;
  const bool direct_virtual_warp_poll_group =
      direct_poll_token && cq_poll_group_id != ~0ULL &&
      (m_gids_direct_io_poll_group_policy == "virtual_warp" ||
       m_gids_direct_io_poll_group_policy == "warp_group");
  if (direct_virtual_warp_poll_group) {
    unsigned long long group_commands = 0;
    std::map<unsigned long long, unsigned long long>::const_iterator count_it =
        m_gids_direct_poll_group_command_count.find(cq_poll_group_id);
    if (count_it != m_gids_direct_poll_group_command_count.end()) {
      group_commands = count_it->second;
    }
    if (group_commands > 1) {
      unsigned long long &charged_scan_entries =
          m_gids_direct_batch_poll_cq_scan_charged_entries[cq_poll_group_id];
      if (scan_entries > charged_scan_entries) {
        timing_scan_entries = scan_entries - charged_scan_entries;
        charged_scan_entries = scan_entries;
      } else {
        timing_scan_entries = 0;
      }
    }
  }
  unsigned long long timing_poll_rounds =
      timing_scan_entries == 0
          ? 0
          : (timing_scan_entries + scan_limit - 1) / scan_limit;
  if (poll_rounds > 1) {
    m_gids_cq_poll_misses += poll_rounds - 1;
    m_gids_cq_phase_mismatches += poll_rounds - 1;
  }
  m_gids_polling_warp_reentries += timing_poll_rounds;
  m_gids_polling_warp_cycles +=
      timing_poll_rounds * std::max(1ULL, m_gids_cq_poll_cycles);
  if (poll_rounds > 1) m_gids_waiting_warp_events += poll_rounds - 1;
  m_gids_cq_scan_entries += timing_scan_entries;
  m_gids_cq_scan_rounds += timing_poll_rounds;
  unsigned long long poll_head_pos =
      m_gids_cq_depth == 0 ? cq_head : (cq_head % m_gids_cq_depth);
  unsigned long long poll_status_bytes = gids_cq_poll_status_bytes();
  unsigned long long poll_status_offset = gids_cq_poll_status_offset();
  unsigned long long poll_scan_bytes = timing_scan_entries * poll_status_bytes;
  if (poll_start_cycle > protocol_ready) {
    protocol_ready = poll_start_cycle;
  }
  unsigned long long direct_cq_poll_begin = protocol_ready;
  if (timing_scan_entries != 0 && m_gids_cq_depth > 0 &&
      poll_head_pos + timing_scan_entries > m_gids_cq_depth) {
    unsigned long long first_entries = m_gids_cq_depth - poll_head_pos;
    unsigned long long second_entries = timing_scan_entries - first_entries;
    gids_control_event_t *first_poll_event = NULL;
    gids_control_event_t *second_poll_event = NULL;
    protocol_ready = issue_gids_micro_op(
        GIDS_UOP_CQ_POLL, data, protocol_ready, timing_poll_rounds,
        poll_scan_bytes, false);
    protocol_ready = schedule_gids_control_memory_ready(
        protocol_ready, poll_status_bytes * first_entries,
        GIDS_CONTROL_CQ_POLL, false, queue_id,
        poll_head_pos * m_gids_cq_entry_bytes + poll_status_offset, data,
        cqe_write_event, &first_poll_event);
    protocol_ready = schedule_gids_control_memory_ready(
        protocol_ready, poll_status_bytes * second_entries,
        GIDS_CONTROL_CQ_POLL, false, queue_id, poll_status_offset, data,
        cqe_write_event, &second_poll_event);
    if (first_poll_event) {
      mark_gids_poll_async_stage(first_poll_event, poll_async_token_id,
                                 GIDS_POLL_ASYNC_CQ_POLL);
      cq_poll_read_events.push_back(first_poll_event);
    }
    if (second_poll_event) {
      mark_gids_poll_async_stage(second_poll_event, poll_async_token_id,
                                 GIDS_POLL_ASYNC_CQ_POLL);
      cq_poll_read_events.push_back(second_poll_event);
    }
  } else if (timing_scan_entries != 0) {
    gids_control_event_t *poll_event = NULL;
    protocol_ready = issue_gids_micro_op(
        GIDS_UOP_CQ_POLL, data, protocol_ready, timing_poll_rounds,
        poll_scan_bytes, false);
    protocol_ready = schedule_gids_control_memory_ready(
        protocol_ready, poll_scan_bytes,
        GIDS_CONTROL_CQ_POLL, false, queue_id,
        poll_head_pos * m_gids_cq_entry_bytes + poll_status_offset, data,
        cqe_write_event, &poll_event);
    if (poll_event) {
      mark_gids_poll_async_stage(poll_event, poll_async_token_id,
                                 GIDS_POLL_ASYNC_CQ_POLL);
      cq_poll_read_events.push_back(poll_event);
    }
  }
  gids_control_event_t *poll_async_stage_tail = NULL;
  auto attach_cq_poll_read_dependencies =
      [this, &cq_poll_read_events,
       cqe_write_event](gids_control_event_t *event) {
        if (!event) return;
        if (cq_poll_read_events.empty()) {
          attach_gids_control_issue_dependency(event, cqe_write_event);
        } else {
          for (size_t i = 0; i < cq_poll_read_events.size(); ++i) {
            attach_gids_control_issue_dependency(event, cq_poll_read_events[i]);
          }
        }
      };
  // Every control event of the consume protocol joins the poll-async stage
  // chain; GIDS_BAM_LOCK_RETRY_READS lock-word loads join it the same way.
  auto attach_cq_consume_stage =
      [this, poll_async_token_id, &poll_async_stage_tail,
       &attach_cq_poll_read_dependencies](
          gids_control_event_t *created_event,
          gids_control_event_kind_t event_kind) {
    gids_poll_async_stage_t stage = GIDS_POLL_ASYNC_CONTIGUOUS_HEAD;
    if (event_kind == GIDS_CONTROL_BAM_CQ_TAIL ||
        event_kind == GIDS_CONTROL_BAM_CQ_POS_LOCK) {
      stage = GIDS_POLL_ASYNC_POSITION_LOCK;
    } else if (event_kind == GIDS_CONTROL_BAM_QUEUE_TICKET ||
               event_kind == GIDS_CONTROL_BAM_SQ_HEAD) {
      stage = GIDS_POLL_ASYNC_SQHD_RELEASE;
    }
    if (m_gids_poll_async_explicit_stages && poll_async_stage_tail) {
      attach_gids_poll_async_stage_dependency(
          created_event, poll_async_stage_tail, poll_async_token_id, stage);
    } else {
      mark_gids_poll_async_stage(created_event, poll_async_token_id, stage);
      attach_cq_poll_read_dependencies(created_event);
    }
    if (created_event) poll_async_stage_tail = created_event;
  };
  auto schedule_cq_consume_control_ready =
      [this, queue_id, data, &attach_cq_consume_stage](
          unsigned long long dispatch_cycle, unsigned long long bytes,
          gids_control_event_kind_t event_kind, bool is_write,
          unsigned long long index) -> unsigned long long {
    gids_control_event_t *created_event = NULL;
    unsigned long long ready = schedule_gids_control_memory_ready(
        dispatch_cycle, bytes, event_kind, is_write, queue_id, index, data,
        NULL, &created_event);
    attach_cq_consume_stage(created_event, event_kind);
    return ready;
  };
  auto attach_cq_consume_lock_retry_reads =
      [&attach_cq_consume_stage](
          std::vector<gids_control_event_t *> *retry_reads,
          gids_control_event_kind_t event_kind) {
    for (size_t i = 0; i < retry_reads->size(); ++i) {
      attach_cq_consume_stage((*retry_reads)[i], event_kind);
    }
    retry_reads->clear();
  };
  std::vector<gids_control_event_t *> lock_retry_reads;
  protocol_ready += m_gids_cq_poll_cycles * timing_scan_entries;
  if (direct_poll_token) {
    record_gids_direct_poll_token_stage(
        direct_cq_poll_begin, protocol_ready,
        m_gids_direct_io_poll_token_cq_poll_cycles,
        m_gids_direct_io_poll_token_cq_poll_max_cycles);
  }
  unsigned long long direct_cq_dequeue_begin = protocol_ready;
  const unsigned long long bam_queue_word_bytes =
      std::max(1ULL, m_gids_bam_queue_ticket_bytes);
  const unsigned long long bam_queue_lock_bytes =
      std::max(1ULL, m_gids_bam_queue_lock_bytes);
  const unsigned long long bam_cq_mark_stride = 32ULL;
  m_gids_bam_metadata_atomic_ops++;
  m_gids_bam_metadata_atomic_bytes += bam_queue_word_bytes;
  protocol_ready = issue_gids_micro_op(
      GIDS_UOP_CQ_CONSUME, data, protocol_ready, 1, bam_queue_word_bytes,
      true);
  protocol_ready = schedule_cq_consume_control_ready(
      protocol_ready, bam_queue_word_bytes, GIDS_CONTROL_BAM_CQ_TAIL, true, 0);
  size_t cq_pos_lock_index =
      static_cast<size_t>(queue_id) * cq_ring_depth +
      static_cast<size_t>(cqe_pos);
  unsigned long long cq_pos_lock_acquire_ready = 0;
  if (cq_pos_lock_index < qs.cq_pos_lock_next_ready.size()) {
    protocol_ready = apply_gids_bam_cq_pos_lock_backoff(
        protocol_ready, qs.cq_pos_lock_next_ready[cq_pos_lock_index],
        queue_id, cqe_pos * bam_queue_lock_bytes, data, &lock_retry_reads);
    attach_cq_consume_lock_retry_reads(&lock_retry_reads,
                                       GIDS_CONTROL_BAM_CQ_POS_LOCK);
    m_gids_bam_cq_pos_lock_acquires++;
    m_gids_bam_metadata_atomic_ops++;
    m_gids_bam_metadata_atomic_bytes += bam_queue_lock_bytes;
    protocol_ready = schedule_cq_consume_control_ready(
        protocol_ready, bam_queue_lock_bytes, GIDS_CONTROL_BAM_CQ_POS_LOCK,
        false, cqe_pos * bam_queue_lock_bytes);
    protocol_ready = schedule_cq_consume_control_ready(
        protocol_ready, bam_queue_lock_bytes, GIDS_CONTROL_BAM_CQ_POS_LOCK,
        true, cqe_pos * bam_queue_lock_bytes);
    cq_pos_lock_acquire_ready = protocol_ready;
  }
  m_gids_bam_metadata_atomic_ops++;
  m_gids_bam_metadata_atomic_bytes += bam_queue_lock_bytes;
  protocol_ready = schedule_cq_consume_control_ready(
      protocol_ready, bam_queue_lock_bytes, GIDS_CONTROL_BAM_CQ_HEAD_MARK, true,
      cqe_pos * bam_cq_mark_stride);
  if (queue_id < qs.cq_head_release_next_ready.size()) {
    protocol_ready = apply_gids_bam_queue_lock_backoff(
        protocol_ready, qs.cq_head_release_next_ready[queue_id], queue_id,
        gids_queue_head_lock_offset(), data, &lock_retry_reads);
    attach_cq_consume_lock_retry_reads(&lock_retry_reads,
                                       GIDS_CONTROL_BAM_QUEUE_LOCK);
  }
  m_gids_bam_queue_lock_acquires++;
  m_gids_bam_metadata_atomic_ops++;
  m_gids_bam_metadata_atomic_bytes += bam_queue_lock_bytes;
  protocol_ready = issue_gids_micro_op(
      GIDS_UOP_CQ_CONSUME, data, protocol_ready, 1,
      bam_queue_lock_bytes + m_gids_cq_entry_bytes, true);
  protocol_ready = schedule_cq_consume_control_ready(
      protocol_ready, bam_queue_lock_bytes, GIDS_CONTROL_BAM_QUEUE_LOCK, true,
      gids_queue_head_lock_offset());
  unsigned long long cq_entries_to_release = 1;
  unsigned long long sq_entries_to_release = sq_sequence == ~0ULL ? 1 : 0;
  unsigned long long cid_entries_to_release = release_cid ? 1 : 0;
  bool sq_head_target_valid = false;
  unsigned long long sq_head_target = ~0ULL;
  unsigned long long sq_release_start_head = ~0ULL;
  unsigned long long advanced = 0;
  if (sq_sequence != ~0ULL && queue_id < qs.sq_head.size()) {
    unsigned long long expected_sq_head = qs.sq_head[queue_id];
    if (sq_sequence != expected_sq_head) {
      m_gids_sq_out_of_order_completions++;
      if (sq_sequence > expected_sq_head) {
        m_gids_sq_completion_holes += sq_sequence - expected_sq_head;
      }
    }
  }
  if (queue_id < qs.cq_consume_head.size()) {
    size_t consume_index =
        static_cast<size_t>(queue_id) * cq_ring_depth +
        static_cast<size_t>(cq_sequence % cq_ring_depth);
    if (consume_index < qs.cq_consume_mark.size()) {
      qs.cq_consume_mark[consume_index] = 1;
      qs.cq_consume_seq[consume_index] = cq_sequence;
    }
    if (consume_index < qs.cq_consume_sqhd.size()) {
      qs.cq_consume_sqhd[consume_index] =
          sq_sequence == ~0ULL ? ~0ULL : (sq_sequence + 1);
    }
    if (consume_index < qs.cq_release_cid_mark.size()) {
      qs.cq_release_cid_mark[consume_index] = release_cid ? 1 : 0;
    }
    unsigned long long scheduled_head = qs.cq_consume_head[queue_id];
    unsigned long long cid_advanced = 0;
    unsigned long long last_contiguous_sqhd = ~0ULL;
    unsigned long long last_entry_sqhd = ~0ULL;
    while (queue_id < qs.cq_consume_head.size()) {
      unsigned long long pos = scheduled_head % cq_ring_depth;
      size_t index = static_cast<size_t>(queue_id) * cq_ring_depth +
                     static_cast<size_t>(pos);
      if (index >= qs.cq_consume_mark.size() ||
          !qs.cq_consume_mark[index] ||
          qs.cq_consume_seq[index] != scheduled_head) {
        break;
      }
      qs.cq_consume_mark[index] = 0;
      qs.cq_consume_seq[index] = ~0ULL;
      if (index < qs.cq_consume_sqhd.size()) {
        if (qs.cq_consume_sqhd[index] != ~0ULL) {
          // A controller reports its SQ head pointer in each CQE, and that
          // pointer never moves back in CQ order; BaM's move_head_cq trusts
          // the last CQE of a sweep. The backend records each command's own
          // slot + 1, which moves back when completions are reordered, so
          // report the largest value seen so far instead.
          last_entry_sqhd = qs.cq_consume_sqhd[index];
          if (queue_id < qs.cq_consume_sqhd_max.size()) {
            qs.cq_consume_sqhd_max[queue_id] = std::max(
                qs.cq_consume_sqhd_max[queue_id], last_entry_sqhd);
            last_contiguous_sqhd = qs.cq_consume_sqhd_max[queue_id];
          } else {
            last_contiguous_sqhd = last_entry_sqhd;
          }
        }
        qs.cq_consume_sqhd[index] = ~0ULL;
      }
      if (index < qs.cq_release_cid_mark.size() &&
          qs.cq_release_cid_mark[index]) {
        cid_advanced++;
      }
      if (index < qs.cq_release_cid_mark.size()) {
        qs.cq_release_cid_mark[index] = 0;
      }
      scheduled_head++;
      advanced++;
    }
    qs.cq_consume_head[queue_id] = scheduled_head;
    cq_entries_to_release = advanced;
    if (last_contiguous_sqhd != ~0ULL &&
        last_contiguous_sqhd != last_entry_sqhd) {
      m_gids_sq_head_target_raises++;
    }
    if (last_contiguous_sqhd != ~0ULL && queue_id < qs.sq_head.size()) {
      unsigned sq_ring_depth = std::max(1U, m_gids_sq_depth);
      unsigned long long current_sq_head =
          queue_id < qs.sq_release_head.size()
              ? qs.sq_release_head[queue_id]
              : qs.sq_head[queue_id];
      unsigned long long target_sq_head = last_contiguous_sqhd;
      sq_head_target_valid = true;
      sq_head_target = target_sq_head;
      sq_release_start_head = current_sq_head;
      if (target_sq_head > current_sq_head) {
        sq_entries_to_release = target_sq_head - current_sq_head;
      } else if (target_sq_head == current_sq_head &&
                 queue_id < qs.sq_occupancy.size() &&
                 qs.sq_occupancy[queue_id] >= sq_ring_depth) {
        sq_entries_to_release = 0;
      } else {
        sq_entries_to_release = 0;
      }
      if (queue_id < qs.sq_release_head.size()) {
        qs.sq_release_head[queue_id] =
            current_sq_head + sq_entries_to_release;
      }
    }
    (void)cid_advanced;
  }
  unsigned long long head_mark_exchange_entries =
      std::min<unsigned long long>(
          advanced + 1ULL,
          static_cast<unsigned long long>(std::max(1U, m_gids_cq_depth)));
  if (head_mark_exchange_entries > 0) {
    m_gids_bam_metadata_atomic_ops += head_mark_exchange_entries;
    m_gids_bam_metadata_atomic_bytes +=
        head_mark_exchange_entries * bam_queue_lock_bytes;
    protocol_ready = issue_gids_micro_op(
        GIDS_UOP_CQ_CONSUME, data, protocol_ready, head_mark_exchange_entries,
        head_mark_exchange_entries * bam_queue_lock_bytes, true);
    unsigned long long exchange_head_pos =
        m_gids_cq_depth == 0 ? cq_head : (cq_head % cq_ring_depth);
    if (m_gids_cq_depth > 0 &&
        exchange_head_pos + head_mark_exchange_entries > cq_ring_depth) {
      unsigned long long first_entries = cq_ring_depth - exchange_head_pos;
      unsigned long long second_entries =
          head_mark_exchange_entries - first_entries;
      protocol_ready = schedule_cq_consume_control_ready(
          protocol_ready, first_entries * bam_queue_lock_bytes,
          GIDS_CONTROL_BAM_CQ_HEAD_MARK, true,
          exchange_head_pos * bam_cq_mark_stride);
      protocol_ready = schedule_cq_consume_control_ready(
          protocol_ready, second_entries * bam_queue_lock_bytes,
          GIDS_CONTROL_BAM_CQ_HEAD_MARK, true, 0);
    } else {
      protocol_ready = schedule_cq_consume_control_ready(
          protocol_ready, head_mark_exchange_entries * bam_queue_lock_bytes,
          GIDS_CONTROL_BAM_CQ_HEAD_MARK, true,
          exchange_head_pos * bam_cq_mark_stride);
    }
  }
  if (sq_entries_to_release > 0 && queue_id < qs.sq_head.size()) {
    unsigned long long sq_head =
        sq_release_start_head == ~0ULL ? qs.sq_head[queue_id]
                                       : sq_release_start_head;
    unsigned long long ticket_release_bytes =
        sq_entries_to_release * bam_queue_word_bytes;
    m_gids_bam_metadata_atomic_ops += sq_entries_to_release + 1;
    m_gids_bam_metadata_atomic_bytes +=
        ticket_release_bytes + bam_queue_word_bytes;
    protocol_ready = issue_gids_micro_op(
        GIDS_UOP_CQ_CONSUME, data, protocol_ready,
        sq_entries_to_release + 1,
        ticket_release_bytes + bam_queue_word_bytes, true);
    if (sq_entries_to_release == 1) {
      protocol_ready = schedule_cq_consume_control_ready(
          protocol_ready, bam_queue_word_bytes,
          GIDS_CONTROL_BAM_QUEUE_TICKET, true,
          gids_sq_ticket_slot_offset(sq_head));
    } else {
      for (unsigned long long i = 0; i < sq_entries_to_release; ++i) {
        protocol_ready = schedule_cq_consume_control_ready(
            protocol_ready, bam_queue_word_bytes,
            GIDS_CONTROL_BAM_QUEUE_TICKET, true,
            gids_sq_ticket_slot_offset(sq_head + i));
      }
    }
    protocol_ready = schedule_cq_consume_control_ready(
        protocol_ready, bam_queue_word_bytes, GIDS_CONTROL_BAM_SQ_HEAD, true,
        0);
  }
  bool ring_doorbell = cq_entries_to_release > 0;
  if (queue_id < qs.cq_last_doorbell.size()) {
    unsigned long long scheduled_head =
        queue_id < qs.cq_consume_head.size()
            ? qs.cq_consume_head[queue_id]
            : cq_sequence + cq_entries_to_release;
    ring_doorbell = cq_entries_to_release > 0 &&
                    qs.cq_last_doorbell[queue_id] != scheduled_head;
    qs.cq_last_doorbell[queue_id] = scheduled_head;
  }
  if (ring_doorbell) {
    if (queue_id < qs.cq_head_release_next_ready.size()) {
      protocol_ready =
          std::max(protocol_ready,
                   qs.cq_head_release_next_ready[queue_id]);
    }
    protocol_ready = issue_gids_micro_op(
        GIDS_UOP_MMIO_DOORBELL, data, protocol_ready, 1,
        m_gids_doorbell_bytes, false);
    protocol_ready = schedule_gids_pcie_fabric_ready(
        protocol_ready, GIDS_PCIE_MMIO_DOORBELL, m_gids_doorbell_bytes);
    protocol_ready += m_gids_cq_doorbell_cycles;
    m_gids_cq_doorbells++;
  }
  if (queue_id < qs.cq_head_release_next_ready.size()) {
    // The queue-head lock is acquired even when this completion cannot move
    // the contiguous head.  Publish its release time unconditionally so an
    // out-of-order hole cannot let a later poll_async head scan overlap it.
    qs.cq_head_release_next_ready[queue_id] = protocol_ready;
  }
  if (cq_pos_lock_index < qs.cq_pos_lock_next_ready.size()) {
    if (cq_pos_lock_acquire_ready != 0 &&
        protocol_ready >= cq_pos_lock_acquire_ready) {
      unsigned long long hold_cycles = protocol_ready - cq_pos_lock_acquire_ready;
      m_gids_bam_cq_pos_lock_hold_cycles += hold_cycles;
      m_gids_bam_cq_pos_lock_max_hold_cycles =
          std::max(m_gids_bam_cq_pos_lock_max_hold_cycles, hold_cycles);
    }
    qs.cq_pos_lock_next_ready[cq_pos_lock_index] = protocol_ready;
  }
  if (direct_poll_token) {
    record_gids_direct_poll_token_stage(
        direct_cq_dequeue_begin, protocol_ready,
        m_gids_direct_io_poll_token_cq_dequeue_cycles,
        m_gids_direct_io_poll_token_cq_dequeue_max_cycles);
  }
  unsigned long long direct_cid_release_begin = protocol_ready;
  std::vector<gids_control_event_t *> cid_release_dependencies;
  if (m_gids_poll_async_explicit_stages && poll_async_stage_tail) {
    cid_release_dependencies.push_back(poll_async_stage_tail);
  } else {
    cid_release_dependencies = cq_poll_read_events;
    if (cid_release_dependencies.empty() && cqe_write_event) {
      cid_release_dependencies.push_back(cqe_write_event);
    }
  }
  gids_control_event_t *cid_release_event = NULL;
  protocol_ready = apply_gids_bam_cid_release(
      queue_id, protocol_ready, cid_entries_to_release, data, cid_id,
      &cid_release_dependencies, poll_async_token_id, &cid_release_event);
  if (cid_release_event) poll_async_stage_tail = cid_release_event;
  if (direct_poll_token) {
    record_gids_direct_poll_token_stage(
        direct_cid_release_begin, protocol_ready,
        m_gids_direct_io_poll_token_cid_release_cycles,
        m_gids_direct_io_poll_token_cid_release_max_cycles);
  }
  if (queue_id < qs.cq_occupancy.size()) {
    account_gids_global_queue_occupancy(now());
    qs.cq_occupancy[queue_id]++;
    if (queue_id < m_gids_cq_occupancy.size()) {
      m_gids_cq_occupancy[queue_id]++;
      m_gids_cq_occupancy_max =
          std::max(m_gids_cq_occupancy_max, m_gids_cq_occupancy[queue_id]);
    }
    m_gids_cq_total_occupancy++;
    s_gids_global_cq_total_occupancy++;
    m_gids_cq_total_occupancy_max =
        std::max(m_gids_cq_total_occupancy_max,
                 m_gids_cq_total_occupancy);
    s_gids_global_cq_occupancy_max =
        std::max(s_gids_global_cq_occupancy_max,
                 qs.cq_occupancy[queue_id]);
    s_gids_global_cq_total_occupancy_max =
        std::max(s_gids_global_cq_total_occupancy_max,
                 s_gids_global_cq_total_occupancy);
  }
  sample_gids_direct_io_queue_pressure();
  m_gids_cq_poll_attempts += poll_rounds;
  m_gids_cq_poll_hits++;
  m_gids_cq_poll_total_cycles += m_gids_cq_poll_cycles * scan_entries;
  m_gids_cq_doorbell_total_cycles += m_gids_cq_doorbell_cycles;

  std::vector<gids_control_event_t *> release_control_deps =
      finish_gids_control_dependency_capture(release_control_begin);
  unsigned long long direct_release_wait_start = protocol_ready;
  unsigned long long release_dependency_ready = protocol_ready;
  bool release_deps_ready = gids_control_dependencies_ready(
      release_control_deps, &release_dependency_ready);
  bool release_now =
      protocol_ready <= now() &&
      (release_control_deps.empty() || release_deps_ready);
  if (release_now) {
    if (!release_control_deps.empty()) {
      protocol_ready = std::max(protocol_ready, release_dependency_ready);
    }
    if (direct_poll_token) {
      if (protocol_ready > direct_release_wait_start) {
        m_gids_direct_io_poll_token_release_wait_events++;
      }
      complete_gids_direct_poll_token_release(direct_release_wait_start,
                                              protocol_ready);
    }
    const unsigned long long trace_cids_before = s_gids_global_cid_total_occupancy;
    release_gids_completion_queue_resources(
        queue_id, sq_entries_to_release, cq_entries_to_release,
        cid_entries_to_release, release_cid, sq_head_target_valid,
        sq_head_target, cid_id);
    trace_gids_io(m_gids_trace_active_io_id, "cq_resource_release", now(), 0,
                  queue_id);
    trace_gids_io(m_gids_trace_active_io_id,
                  s_gids_global_cid_total_occupancy < trace_cids_before
                      ? "cid_release" : "resources_released_without_cid",
                  now(), 0, queue_id, true);
    if (cq_poll_group_id != ~0ULL) {
      unsigned long long &group_next =
          m_gids_direct_batch_poll_next_cycle[cq_poll_group_id];
      if (group_next == ~0ULL || group_next < protocol_ready) {
        group_next = protocol_ready;
        wake_gids_direct_poll_group_waiters(cq_poll_group_id, group_next);
      }
      finish_gids_direct_poll_group_release_wait(cq_poll_group_id,
                                                 protocol_ready);
    }
    release_gids_control_dependencies(&release_control_deps);
  } else {
    gids_cq_release_event_t *release_event =
        new gids_cq_release_event_t(protocol_ready, queue_id, release_cid,
                                    sq_entries_to_release,
                                    cq_entries_to_release,
                                    cid_entries_to_release,
                                    release_control_deps, cid_id);
    assert(m_gids_next_dependency_event_sequence != ~0ULL);
    release_event->creation_sequence =
        ++m_gids_next_dependency_event_sequence;
    release_event->trace_io_id = m_gids_trace_active_io_id;
    release_event->cq_poll_group_id = cq_poll_group_id;
    release_event->sq_head_target_valid = sq_head_target_valid;
    release_event->sq_head_target = sq_head_target;
    release_event->direct_poll_token = direct_poll_token;
    release_event->direct_poll_token_release_wait_start =
        direct_release_wait_start;
    register_gids_cq_release_waiters(release_event);
    m_gids_cq_releases.push_back(release_event);
    std::list<gids_cq_release_event_t *>::iterator inserted =
        m_gids_cq_releases.end();
    --inserted;
    m_gids_cq_release_iters[release_event] = inserted;
    m_gids_cq_release_events++;
    m_gids_cq_release_max_pending =
        std::max<unsigned long long>(m_gids_cq_release_max_pending,
                                     m_gids_cq_releases.size());
    if (cq_poll_group_id != ~0ULL) {
      m_gids_direct_batch_poll_next_cycle[cq_poll_group_id] = ~0ULL;
      start_gids_direct_poll_group_release_wait(cq_poll_group_id,
                                                protocol_ready);
    }
    if (direct_poll_token) {
      m_gids_direct_io_poll_token_release_wait_events++;
    }
    if (release_event->pending_dependencies == 0) {
      schedule_gids_cq_release_event(release_event);
    }
    release_control_deps.clear();
  }
  return protocol_ready;
}

unsigned long long gids_backend_t::gids_storage_sched_delay(
    bool is_write) const {
  unsigned long long explicit_delay = 0;
  if (gids_storage_uses_swarmio_artifact()) {
    explicit_delay = is_write ? m_gids_swarmio_write_sched_cycles
                              : m_gids_swarmio_read_sched_cycles;
  }
  if (explicit_delay > 0) return explicit_delay;
  double target_miops = gids_storage_effective_target_miops();
  if (target_miops <= 0.0) return 0;
  unsigned long long target_unit_bytes = m_gids_storage_target_unit_bytes;
  unsigned long long io_unit_bytes =
      gids_storage_uses_swarmio_artifact() ? m_gids_swarmio_io_unit_bytes
                                           : m_gids_storage_target_unit_bytes;
  if (io_unit_bytes == 0) io_unit_bytes = m_gids_storage_block_size;
  if (target_unit_bytes == 0) target_unit_bytes = io_unit_bytes;
  unsigned long long units_per_target =
      (target_unit_bytes + io_unit_bytes - 1) / io_unit_bytes;
  if (units_per_target == 0) units_per_target = 1;
  double effective_unit_miops =
      target_miops * static_cast<double>(units_per_target);
  double core_clock_mhz = 1000.0;
  if (m_gpu) {
    unsigned core_clock_hz = m_gpu->get_config().get_core_freq();
    if (core_clock_hz > 0) {
      core_clock_mhz = static_cast<double>(core_clock_hz) / 1000000.0;
    }
  }
  double raw_delay =
      (core_clock_mhz * static_cast<double>(m_gids_storage_sched_instances)) /
      effective_unit_miops;
  unsigned long long sched_delay =
      static_cast<unsigned long long>(ceil(raw_delay));
  return sched_delay == 0 ? 1 : sched_delay;
}

double gids_backend_t::gids_storage_effective_target_miops() const {
  double target_miops = m_gids_storage_target_miops;
  if (target_miops <= 0.0) return 0.0;
  if (m_gids_storage_target_partitions > 1) {
    target_miops /= static_cast<double>(m_gids_storage_target_partitions);
  }

  if (!gids_storage_uses_swarmio_artifact()) {
    return target_miops;
  }

  if (m_gids_swarmio_dsa_peak_miops > 0.0 &&
      m_gids_swarmio_sustained_efficiency > 0.0) {
    double service_units =
        static_cast<double>(std::max(1U, m_gids_swarmio_num_service_units));
    double service_units_per_dsa =
        static_cast<double>(std::max(1U,
                                     m_gids_swarmio_service_units_per_dsa));
    double dsa_equivalent = service_units / service_units_per_dsa;
    double resource_cap = dsa_equivalent * m_gids_swarmio_dsa_peak_miops *
                          m_gids_swarmio_sustained_efficiency;
    if (resource_cap > 0.0) target_miops = std::min(target_miops, resource_cap);
  }

  if (!m_gids_swarmio_aggregated_timing &&
      m_gids_swarmio_nonagg_timing_cap_miops > 0.0) {
    target_miops =
        std::min(target_miops, m_gids_swarmio_nonagg_timing_cap_miops);
  }

  return target_miops;
}

unsigned long long gids_backend_t::gids_storage_min_delay(
    bool is_write, unsigned long long sched_delay) const {
  unsigned long long explicit_delay = 0;
  if (gids_storage_uses_swarmio_artifact()) {
    explicit_delay = is_write ? m_gids_swarmio_write_min_latency
                              : m_gids_swarmio_read_min_latency;
  }
  if (explicit_delay > 0) return explicit_delay;
  if (m_gids_storage_latency > sched_delay) {
    return m_gids_storage_latency - sched_delay;
  }
  return 0;
}

unsigned long long gids_backend_t::prepare_gids_per_device_ssd_dispatch(
    unsigned long long dispatch_cycle, unsigned long long bytes,
    bool is_write) {
  if (bytes == 0) bytes = m_gids_cache_page_size;
  dispatch_cycle = schedule_gids_pcie_fabric_ready(
      dispatch_cycle, GIDS_PCIE_SQE_FETCH, m_gids_sq_entry_bytes);
  const unsigned long long nvme_controller_page_bytes = 4096;
  unsigned long long transfer_pages =
      (bytes + nvme_controller_page_bytes - 1) /
      nvme_controller_page_bytes;
  if (transfer_pages > 2) {
    unsigned long long prp_list_fetch_bytes =
        (transfer_pages - 1) * m_gids_bam_prp_entry_bytes;
    dispatch_cycle = schedule_gids_pcie_fabric_ready(
        dispatch_cycle, GIDS_PCIE_PRP_FETCH, prp_list_fetch_bytes);
  }
  if (is_write) {
    dispatch_cycle = schedule_gids_pcie_fabric_ready(
        dispatch_cycle, GIDS_PCIE_WRITE_DATA_DMA, bytes);
  }
  return dispatch_cycle;
}

bool gids_backend_t::try_schedule_gids_per_device_ssd(
    gids_storage_issue_event_t *event,
    unsigned long long *ready_cycle) {
  if (!event || !ready_cycle) return false;
  if (!g_gids_ssd_array) init_gids_ssd_array_model();
  if (m_gids_storage_service_kind != GIDS_STORAGE_SERVICE_LEGACY) {
    return submit_gids_storage_service_request(event, ready_cycle);
  }

  gids::ssd_request request;
  request.dispatch_cycle = now();
  request.queue_id = event->queue_id;
  request.bytes = event->bytes == 0 ? m_gids_cache_page_size : event->bytes;
  request.prior_queue_delay_cycles =
      now() >= event->ssd_arrival_cycle
          ? now() - event->ssd_arrival_cycle
          : 0;
  request.iops_units =
      (request.bytes + m_gids_storage_target_unit_bytes - 1) /
      m_gids_storage_target_unit_bytes;
  if (request.iops_units == 0) request.iops_units = 1;
  request.operation = event->is_write ? gids::ssd_operation::write
                                      : gids::ssd_operation::read;
  request.request_tag =
      event->storage_page ^
      (static_cast<unsigned long long>(event->queue_id) << 48) ^
      (event->is_write ? (1ULL << 63) : 0ULL);

  gids::ssd_schedule_result result = g_gids_ssd_array->schedule(request);
  if (result.status == gids::ssd_schedule_status::controller_queue_full) {
    std::optional<unsigned long long> next_ready =
        g_gids_ssd_array->next_ready_cycle_for_queue(event->queue_id);
    if (!next_ready || *next_ready <= now()) {
      fprintf(stderr,
              "GIDS SSD controller-full retry has no future release: "
              "queue=%u cycle=%llu\n",
              event->queue_id, now());
      abort();
    }
    if (!event->ssd_controller_waiting) {
      event->ssd_controller_waiting = true;
      m_gids_ssd_controller_full_waits++;
    }
    event->dispatch_cycle = *next_ready;
    return false;
  }
  if (result.status == gids::ssd_schedule_status::nonmonotonic_dispatch) {
    fprintf(stderr,
            "GIDS SSD nonmonotonic actual-cycle submit: queue=%u cycle=%llu\n",
            event->queue_id, now());
    abort();
  }
  if (result.status == gids::ssd_schedule_status::unsupported_profile_operation ||
      result.status == gids::ssd_schedule_status::unsupported_profile_request_size) {
    const gids::ssd_device_config *device =
        g_gids_ssd_array->device_config(result.device_id);
    fprintf(stderr,
            "GIDS SSD profile applicability violation: id=%s queue=%u "
            "operation=%s bytes=%llu expected_read_bytes=%llu cycle=%llu\n",
            device ? device->profile_id.c_str() : "unknown", event->queue_id,
            event->is_write ? "write" : "read",
            static_cast<unsigned long long>(request.bytes),
            static_cast<unsigned long long>(device ? device->profile_request_bytes : 0),
            now());
    abort();
  }
  if (!result.accepted()) {
    fprintf(stderr, "GIDS SSD request has invalid queue mapping: queue=%u\n",
            event->queue_id);
    abort();
  }

  *ready_cycle = account_gids_per_device_ssd_result(
      event, request.bytes, request.iops_units,
      std::max(result.iops_service_cycles, result.bandwidth_service_cycles),
      result.sampled_latency_cycles, result.queue_delay_cycles,
      result.ready_cycle);
  return true;
}

unsigned long long gids_backend_t::account_gids_per_device_ssd_result(
    gids_storage_issue_event_t *event, unsigned long long bytes,
    unsigned long long iops_units, unsigned long long service_cycles,
    unsigned long long sampled_latency_cycles,
    unsigned long long queue_delay_cycles,
    unsigned long long ssd_ready_cycle) {
  unsigned long long controller_wait_cycles =
      event->ssd_controller_waiting && now() >= event->ssd_arrival_cycle
          ? now() - event->ssd_arrival_cycle
          : 0;
  if (event->ssd_controller_waiting) {
    m_gids_ssd_controller_full_wait_cycles += controller_wait_cycles;
    m_gids_ssd_controller_full_wait_max_cycles =
        std::max(m_gids_ssd_controller_full_wait_max_cycles,
                 controller_wait_cycles);
    event->ssd_controller_waiting = false;
  }

  m_gids_storage_unit_ops += iops_units;
  m_gids_storage_sched_delay_cycles += service_cycles;
  m_gids_storage_min_delay_cycles += sampled_latency_cycles;
  m_gids_storage_queue_delay_cycles += queue_delay_cycles;
  m_gids_storage_max_queue_delay =
      std::max(m_gids_storage_max_queue_delay, queue_delay_cycles);

  unsigned long long fixed_ready =
      event->ssd_arrival_cycle +
      (event->is_write ? m_gids_storage_write_latency
                       : m_gids_storage_read_latency);
  if (service_cycles > 0 || queue_delay_cycles > 0) {
    m_gids_rate_limited_requests++;
  }
  if (ssd_ready_cycle > fixed_ready) {
    unsigned long long delay = ssd_ready_cycle - fixed_ready;
    m_gids_rate_limit_delay_sum += delay;
    m_gids_rate_limit_delay_max =
        std::max(m_gids_rate_limit_delay_max, delay);
  }

  unsigned long long completed = ssd_ready_cycle;
  if (!event->is_write) {
    completed = schedule_gids_pcie_fabric_ready(
        completed, GIDS_PCIE_READ_DATA_DMA, bytes);
  }
  record_gids_storage_latency(completed - event->ssd_request_start_cycle);
  return completed;
}

unsigned long long gids_backend_t::schedule_gids_storage_ready(
    unsigned long long dispatch_cycle, unsigned queue_id,
    unsigned long long storage_page, unsigned long long bytes, bool is_write,
    unsigned *worker_id) {
  if (worker_id) *worker_id = gids_swarmio_worker_for_queue(queue_id);
  unsigned worker = gids_swarmio_worker_for_queue(queue_id);
  unsigned long long request_start_cycle = dispatch_cycle;
  if (bytes == 0) bytes = m_gids_cache_page_size;
  const bool swarmio_artifact = gids_storage_uses_swarmio_artifact();
  unsigned long long storage_io_unit_bytes =
      swarmio_artifact ? m_gids_swarmio_io_unit_bytes
                       : m_gids_storage_target_unit_bytes;
  if (storage_io_unit_bytes == 0) {
    storage_io_unit_bytes = m_gids_storage_block_size;
  }
  const bool storage_aggregated_timing =
      swarmio_artifact ? m_gids_swarmio_aggregated_timing : true;

  if (!swarmio_artifact) {
    dispatch_cycle = schedule_gids_pcie_fabric_ready(
        dispatch_cycle, GIDS_PCIE_SQE_FETCH, m_gids_sq_entry_bytes);
  }
  const unsigned long long nvme_controller_page_bytes = 4096;
  unsigned long long transfer_pages =
      (bytes + nvme_controller_page_bytes - 1) /
      nvme_controller_page_bytes;
  unsigned long long prp_list_fetch_bytes = 0;
  if (transfer_pages > 2) {
    prp_list_fetch_bytes =
        (transfer_pages - 1) * m_gids_bam_prp_entry_bytes;
  }
  if (prp_list_fetch_bytes > 0) {
    dispatch_cycle = schedule_gids_pcie_fabric_ready(
        dispatch_cycle, GIDS_PCIE_PRP_FETCH, prp_list_fetch_bytes);
  }
  if (swarmio_artifact) {
    dispatch_cycle =
        apply_gids_swarmio_worker_dma(worker, dispatch_cycle, bytes);
  }
  if (is_write) {
    dispatch_cycle = schedule_gids_pcie_fabric_ready(
        dispatch_cycle, GIDS_PCIE_WRITE_DATA_DMA, bytes);
  }

  unsigned long long fixed_ready = dispatch_cycle + m_gids_storage_latency;
  unsigned long long sched_delay = gids_storage_sched_delay(is_write);
  if (sched_delay == 0) {
    unsigned long long ready_cycle = fixed_ready;
    if (!is_write) {
      ready_cycle = schedule_gids_pcie_fabric_ready(
          ready_cycle, GIDS_PCIE_READ_DATA_DMA, bytes);
    }
    record_gids_storage_latency(ready_cycle - request_start_cycle);
    return ready_cycle;
  }

  unsigned long long min_delay =
      gids_storage_min_delay(is_write, sched_delay);
  unsigned long long start_byte =
      storage_page * m_gids_cache_page_size;
  unsigned long long unit_offset =
      start_byte % storage_io_unit_bytes;
  if (s_gids_storage_sched_next_ready.size() !=
      m_gids_storage_sched_instances) {
    s_gids_storage_sched_next_ready.assign(m_gids_storage_sched_instances, 0);
    s_gids_storage_next_sched_instance = 0;
  }
  std::vector<unsigned long long> &storage_sched_next_ready =
      s_gids_storage_sched_next_ready;
  unsigned instance = s_gids_storage_next_sched_instance %
                      m_gids_storage_sched_instances;
  unsigned long long remaining = bytes;
  unsigned long long latest_sched_end = dispatch_cycle;
  unsigned long long queue_delay_sum = 0;

  if (storage_aggregated_timing) {
    unsigned long long first_unit_available =
        storage_io_unit_bytes - unit_offset;
    if (first_unit_available == 0) {
      first_unit_available = storage_io_unit_bytes;
    }
    if (remaining <= first_unit_available) {
      // The common 512-byte GIDS request occupies one scheduling unit.  The
      // general aggregated path below would allocate two instance-sized
      // vectors and scan every scheduler only to update this one entry.
      unsigned long long start_cycle =
          std::max(dispatch_cycle, storage_sched_next_ready[instance]);
      queue_delay_sum = start_cycle >= dispatch_cycle
                            ? start_cycle - dispatch_cycle
                            : 0;
      latest_sched_end = start_cycle + sched_delay;
      storage_sched_next_ready[instance] = latest_sched_end;
      s_gids_storage_next_sched_instance =
          (instance + 1) % m_gids_storage_sched_instances;
      m_gids_storage_unit_ops++;
      m_gids_storage_sched_delay_cycles += sched_delay;
      if (swarmio_artifact) {
        m_gids_swarmio_unit_ops++;
        m_gids_swarmio_sched_delay_cycles += sched_delay;
      }
    } else {
      std::vector<unsigned long long> unit_delay_sum(
          m_gids_storage_sched_instances, 0);
      unsigned long long scan_remaining = remaining;
      unsigned long long scan_unit_offset = unit_offset;
      unsigned scan_instance = instance;
      while (scan_remaining > 0) {
        unsigned long long available =
            storage_io_unit_bytes - scan_unit_offset;
        if (available == 0) available = storage_io_unit_bytes;
        unsigned long long unit_bytes = std::min(scan_remaining, available);
        unit_delay_sum[scan_instance] += sched_delay;
        m_gids_storage_unit_ops++;
        m_gids_storage_sched_delay_cycles += sched_delay;
        if (swarmio_artifact) {
          m_gids_swarmio_unit_ops++;
          m_gids_swarmio_sched_delay_cycles += sched_delay;
        }
        scan_remaining -= unit_bytes;
        scan_unit_offset = 0;
        scan_instance =
            (scan_instance + 1) % m_gids_storage_sched_instances;
      }
      s_gids_storage_next_sched_instance = scan_instance;

      std::vector<unsigned long long> unit_next_ready(
          m_gids_storage_sched_instances, 0);
      for (unsigned i = 0; i < m_gids_storage_sched_instances; ++i) {
        if (unit_delay_sum[i] == 0) {
          unit_next_ready[i] = storage_sched_next_ready[i];
          continue;
        }
        unsigned long long start_cycle =
            std::max(dispatch_cycle, storage_sched_next_ready[i]);
        unsigned long long queue_delay =
            start_cycle >= dispatch_cycle ? start_cycle - dispatch_cycle : 0;
        unit_next_ready[i] = start_cycle;
        storage_sched_next_ready[i] = start_cycle + unit_delay_sum[i];
        queue_delay_sum += queue_delay;
      }

      while (remaining > 0) {
        unsigned long long available =
            storage_io_unit_bytes - unit_offset;
        if (available == 0) available = storage_io_unit_bytes;
        unsigned long long unit_bytes = std::min(remaining, available);
        unit_next_ready[instance] += sched_delay;
        latest_sched_end =
            std::max(latest_sched_end, unit_next_ready[instance]);
        remaining -= unit_bytes;
        unit_offset = 0;
        instance = (instance + 1) % m_gids_storage_sched_instances;
      }
    }

    unsigned long long target_cycle = latest_sched_end + min_delay;
    m_gids_storage_min_delay_cycles += min_delay;
    m_gids_storage_queue_delay_cycles += queue_delay_sum;
    m_gids_storage_max_queue_delay =
        std::max(m_gids_storage_max_queue_delay, queue_delay_sum);
    if (swarmio_artifact) {
      m_gids_swarmio_min_delay_cycles += min_delay;
      m_gids_swarmio_queue_delay_cycles += queue_delay_sum;
      m_gids_swarmio_max_queue_delay =
          std::max(m_gids_swarmio_max_queue_delay, queue_delay_sum);
    }

    if (target_cycle > fixed_ready) {
      unsigned long long delay = target_cycle - fixed_ready;
      m_gids_rate_limit_delay_sum += delay;
      m_gids_rate_limit_delay_max =
          std::max(m_gids_rate_limit_delay_max, delay);
    }
    m_gids_rate_limited_requests++;
    if (!is_write) {
      target_cycle = schedule_gids_pcie_fabric_ready(
          target_cycle, GIDS_PCIE_READ_DATA_DMA, bytes);
    }
    record_gids_storage_latency(target_cycle - request_start_cycle);
    return target_cycle;
  }

  while (remaining > 0) {
    unsigned long long available =
        storage_io_unit_bytes - unit_offset;
    if (available == 0) available = storage_io_unit_bytes;
    unsigned long long unit_bytes = std::min(remaining, available);
    unsigned long long start_cycle =
        std::max(dispatch_cycle, storage_sched_next_ready[instance]);
    unsigned long long queue_delay =
        start_cycle >= dispatch_cycle ? start_cycle - dispatch_cycle : 0;
    unsigned long long end_cycle = start_cycle + sched_delay;
    storage_sched_next_ready[instance] = end_cycle;
    latest_sched_end = std::max(latest_sched_end, end_cycle);
    queue_delay_sum += queue_delay;
    m_gids_storage_unit_ops++;
    m_gids_storage_sched_delay_cycles += sched_delay;
    if (swarmio_artifact) {
      m_gids_swarmio_unit_ops++;
      m_gids_swarmio_sched_delay_cycles += sched_delay;
    }
    remaining -= unit_bytes;
    unit_offset = 0;
    instance = (instance + 1) % m_gids_storage_sched_instances;
  }
  s_gids_storage_next_sched_instance = instance;

  unsigned long long target_cycle = latest_sched_end + min_delay;
  m_gids_storage_min_delay_cycles += min_delay;
  m_gids_storage_queue_delay_cycles += queue_delay_sum;
  m_gids_storage_max_queue_delay =
      std::max(m_gids_storage_max_queue_delay, queue_delay_sum);
  if (swarmio_artifact) {
    m_gids_swarmio_min_delay_cycles += min_delay;
    m_gids_swarmio_queue_delay_cycles += queue_delay_sum;
    m_gids_swarmio_max_queue_delay =
        std::max(m_gids_swarmio_max_queue_delay, queue_delay_sum);
  }

  if (target_cycle > fixed_ready) {
    unsigned long long delay = target_cycle - fixed_ready;
    m_gids_rate_limit_delay_sum += delay;
    m_gids_rate_limit_delay_max =
        std::max(m_gids_rate_limit_delay_max, delay);
  }
  m_gids_rate_limited_requests++;
  if (!is_write) {
    target_cycle = schedule_gids_pcie_fabric_ready(
        target_cycle, GIDS_PCIE_READ_DATA_DMA, bytes);
  }
  record_gids_storage_latency(target_cycle - request_start_cycle);
  (void)s_gids_storage_next_sched_instance;
  return target_cycle;
}

void gids_backend_t::enqueue_gids_storage_issue(
    unsigned long long dispatch_cycle, unsigned long long arrival_cycle,
    mem_fetch *request, unsigned long long storage_page,
    unsigned long long bytes, unsigned queue_id, unsigned worker_id,
    unsigned slot, bool is_write, bool direct_completion,
    unsigned long long sq_sequence,
    const std::vector<gids_control_event_t *> &dependencies,
    bool enqueue_dirty_read_after_writeback,
    unsigned long long dirty_read_arrival_cycle,
    unsigned long long dirty_read_storage_page, unsigned dirty_read_queue_id,
    unsigned dirty_read_slot, bool force_deferred,
    bool second_read_completion, mem_fetch *poll_owner, bool defer_sq_issue,
    bool sq_allocate_cid, unsigned long long cq_poll_start_cycle,
    unsigned long long cq_poll_group_id,
    gids_direct_io_producer_event_t *direct_producer,
    unsigned long long virtual_warp_key, bool direct_pending_accounted,
    unsigned direct_virtual_index, unsigned cid_id, unsigned flush_slot) {
  if (queue_id < m_gids_storage_issue_queue_selections.size()) {
    m_gids_storage_issue_queue_selections[queue_id]++;
  }
  gids_storage_issue_event_t *event = new gids_storage_issue_event_t();
  event->flush_slot = flush_slot;
  assert(m_gids_next_dependency_event_sequence != ~0ULL);
  event->creation_sequence = ++m_gids_next_dependency_event_sequence;
  event->dispatch_cycle = dispatch_cycle;
  event->enqueue_cycle = now();
  event->arrival_cycle = arrival_cycle;
  event->req = request;
  event->storage_page = storage_page;
  event->bytes = bytes;
  event->queue_id = queue_id;
  event->worker_id = worker_id;
  event->slot = slot;
  event->sq_sequence = sq_sequence;
  event->cid_id = cid_id;
  event->sq_defer_start_cycle = dispatch_cycle;
  event->cq_poll_start_cycle = cq_poll_start_cycle;
  event->cq_poll_group_id = cq_poll_group_id;
  event->defer_sq_issue = defer_sq_issue;
  event->sq_allocate_cid = sq_allocate_cid;
  if (event->defer_sq_issue && event->sq_allocate_cid) {
    reserve_gids_bam_cid(queue_id);
    event->sq_cid_reserved = true;
  }
  event->poll_owner = poll_owner ? poll_owner : request;
  trace_gids_io(event->creation_sequence, "created", now());
  if (event->poll_owner)
    trace_gids_io(event->creation_sequence, "link_poll_owner", now(),
                  event->poll_owner->get_request_uid(), queue_id);
  event->is_write = is_write;
  event->direct_completion = direct_completion;
  event->second_read_completion = second_read_completion;
  event->direct_producer = direct_producer;
  event->direct_virtual_index = direct_virtual_index;
  event->direct_pending_accounted = direct_pending_accounted;
  event->virtual_warp_key = virtual_warp_key;
  event->control_dependencies = dependencies;
  event->enqueue_dirty_read_after_writeback =
      enqueue_dirty_read_after_writeback;
  event->dirty_read_arrival_cycle = dirty_read_arrival_cycle;
  event->dirty_read_storage_page = dirty_read_storage_page;
  event->dirty_read_queue_id = dirty_read_queue_id;
  event->dirty_read_slot = dirty_read_slot;
  if (!force_deferred && event->control_dependencies.empty() &&
      issue_gids_storage_request(event)) {
    delete event;
    return;
  }
  m_gids_storage_issue_events.push_back(event);
  std::list<gids_storage_issue_event_t *>::iterator inserted =
      m_gids_storage_issue_events.end();
  --inserted;
  m_gids_storage_issue_iters[event] = inserted;
  m_gids_storage_issue_force_scan = true;
  if (m_gids_storage_issue_next_scan_cycle == 0 ||
      event->dispatch_cycle < m_gids_storage_issue_next_scan_cycle) {
    m_gids_storage_issue_next_scan_cycle = event->dispatch_cycle;
  }
}

bool gids_backend_t::issue_gids_deferred_sq(
    gids_storage_issue_event_t *event) {
  if (!event) return true;
  if (!event->defer_sq_issue || event->sq_commit_done) return true;
  if (event->dispatch_cycle > now()) return false;

  unsigned long long dispatch_cycle = std::max(event->dispatch_cycle, now());
  if (!event->sq_ticket_issued) {
    gids_control_capture_cursor_t control_begin =
        begin_gids_control_dependency_capture();
    event->sq_sequence = ~0ULL;
    unsigned long long old_micro_op_warp_key =
        m_gids_micro_op_warp_key_override;
    if (event->virtual_warp_key != 0) {
      m_gids_micro_op_warp_key_override =
          gids_micro_op_phase_warp_key(event->virtual_warp_key, 3,
                                       event->direct_virtual_index);
    }
    dispatch_cycle = apply_gids_sq_ticket_fetch(
        event->queue_id, dispatch_cycle, event->poll_owner,
        &event->sq_sequence);
    m_gids_micro_op_warp_key_override = old_micro_op_warp_key;
    event->control_dependencies = finish_gids_control_dependency_capture(
        control_begin);
    event->dispatch_cycle = dispatch_cycle;
    event->sq_ticket_issued = true;
    m_gids_sq_resident_ticket_events++;
    return false;
  }

  if (!gids_sq_ticket_turn_ready(event->queue_id, event->sq_sequence)) {
    unsigned long long sleep_cycles = event->sq_retry_sleep_cycles == 0
                                          ? 8
                                          : event->sq_retry_sleep_cycles;
    gids_control_capture_cursor_t control_begin =
        begin_gids_control_dependency_capture();
    dispatch_cycle = schedule_gids_bam_sq_ticket_turn_wait_ready(
        dispatch_cycle, event->queue_id, sleep_cycles, event->poll_owner,
        event->sq_sequence);
    event->control_dependencies = finish_gids_control_dependency_capture(
        control_begin);
    event->dispatch_cycle = std::max(dispatch_cycle, now() + 1);
    event->sq_retry_sleep_cycles =
        std::min<unsigned long long>(sleep_cycles * 2, 256);
    m_gids_sq_resident_ticket_wait_events++;
    return false;
  }

  gids_control_capture_cursor_t control_begin =
      begin_gids_control_dependency_capture();
  unsigned long long old_micro_op_warp_key =
      m_gids_micro_op_warp_key_override;
  if (event->virtual_warp_key != 0) {
    m_gids_micro_op_warp_key_override =
        gids_micro_op_phase_warp_key(event->virtual_warp_key, 4,
                                     event->direct_virtual_index);
  }
  dispatch_cycle = apply_gids_sq_commit(
      event->queue_id, dispatch_cycle, event->sq_sequence,
      event->poll_owner,
      event->sq_allocate_cid && !event->sq_cid_reserved);
  m_gids_micro_op_warp_key_override = old_micro_op_warp_key;
  event->control_dependencies = finish_gids_control_dependency_capture(
      control_begin);
  release_gids_control_dependencies_by_kind(&event->control_dependencies,
                                            GIDS_CONTROL_BAM_QUEUE_LOCK);
  event->dispatch_cycle = dispatch_cycle;
  event->sq_commit_done = true;
  m_gids_sq_resident_ticket_commits++;
  if (event->direct_pending_accounted) {
    remove_gids_direct_io_pending_command(event->queue_id, event->worker_id);
    event->direct_pending_accounted = false;
  }
  if (event->direct_producer) {
    unsigned long long delay =
        dispatch_cycle >= event->sq_defer_start_cycle
            ? dispatch_cycle - event->sq_defer_start_cycle
            : 0;
    m_gids_direct_io_sq_visibility_events++;
    m_gids_direct_io_sq_visibility_cycles += delay;
    m_gids_direct_io_sq_visibility_max_cycles =
        std::max(m_gids_direct_io_sq_visibility_max_cycles, delay);
  }
  return false;
}

bool gids_backend_t::issue_gids_storage_request(
    gids_storage_issue_event_t *event) {
  if (event->ssd_submit_prepared) {
    if (event->dispatch_cycle > now()) return false;
    unsigned long long ready_cycle = 0;
    if (!try_schedule_gids_per_device_ssd(event, &ready_cycle)) return false;
    return finalize_gids_storage_request(
        event, event->ssd_request_start_cycle, ready_cycle, event->worker_id);
  }

  unsigned long long dependency_ready = event->dispatch_cycle;
  if (!gids_control_dependencies_ready(event->control_dependencies,
                                       &dependency_ready)) {
    return false;
  }
  unsigned long long dispatch_cycle =
      std::max(std::max(event->dispatch_cycle, dependency_ready), now());
  event->dispatch_cycle = dispatch_cycle;
  unregister_gids_storage_issue_waiters(event);
  release_gids_control_dependencies(&event->control_dependencies);

  unsigned long long old_virtual_warp_key = m_gids_virtual_warp_key_override;
  if (event->virtual_warp_key != 0) {
    m_gids_virtual_warp_key_override = event->virtual_warp_key;
  }
  if (!issue_gids_deferred_sq(event)) {
    m_gids_virtual_warp_key_override = old_virtual_warp_key;
    return false;
  }
  m_gids_virtual_warp_key_override = old_virtual_warp_key;
  dispatch_cycle = std::max(event->dispatch_cycle, now());

  if (gids_storage_queue_full(event->queue_id)) {
    return false;
  }
  if (gids_swarmio_worker_queue_full(event->queue_id)) {
    park_gids_storage_issue_worker_waiter(
        event, gids_swarmio_worker_for_queue(event->queue_id));
    return false;
  }
  unregister_gids_storage_issue_worker_waiter(event);

  if (gids_storage_uses_swarmio_artifact() &&
      !event->swarmio_dispatch_fetch_done) {
    std::vector<gids_control_event_t *> dependencies;
    old_virtual_warp_key = m_gids_virtual_warp_key_override;
    if (event->virtual_warp_key != 0) {
      m_gids_virtual_warp_key_override = event->virtual_warp_key;
    }
    dispatch_cycle = apply_gids_swarmio_dispatch_fetch(
        event->queue_id, dispatch_cycle, &dependencies);
    m_gids_virtual_warp_key_override = old_virtual_warp_key;
    event->dispatch_cycle = dispatch_cycle;
    event->swarmio_dispatch_fetch_done = true;
    if (!dependencies.empty()) {
      event->control_dependencies = dependencies;
      return false;
    }
  }

  reserve_gids_storage(event->queue_id, event->worker_id);
  trace_gids_io(event->creation_sequence, "admission", now(), 0,
                event->queue_id);
  unsigned worker_id = event->worker_id;
  unsigned long long ready_cycle = 0;
  if (gids_storage_uses_per_device_model()) {
    event->ssd_submit_prepared = true;
    event->ssd_request_start_cycle = dispatch_cycle;
    event->ssd_arrival_cycle = prepare_gids_per_device_ssd_dispatch(
        dispatch_cycle, event->bytes, event->is_write);
    event->dispatch_cycle = event->ssd_arrival_cycle;
    if (event->dispatch_cycle > now()) return false;
    if (!try_schedule_gids_per_device_ssd(event, &ready_cycle)) return false;
  } else {
    ready_cycle = schedule_gids_storage_ready(
        dispatch_cycle, event->queue_id, event->storage_page, event->bytes,
        event->is_write, &worker_id);
  }
  return finalize_gids_storage_request(event, dispatch_cycle, ready_cycle,
                                       worker_id);
}

bool gids_backend_t::finalize_gids_storage_request(
    gids_storage_issue_event_t *event, unsigned long long dispatch_cycle,
    unsigned long long ready_cycle, unsigned worker_id) {
  if (!event) return false;
  unsigned long long poll_start_cycle = dispatch_cycle;
  prepare_gids_storage_completion(event, dispatch_cycle, &ready_cycle,
                                  worker_id, &poll_start_cycle);
  if (event->ssd_service_request_id != 0) {
    // GIDS_STORAGE_SERVICE: the completion event waits for the service to
    // pop the completion (cycle_gids_storage_service).
    park_gids_storage_service_request(*event, dispatch_cycle, ready_cycle,
                                      poll_start_cycle);
    return true;
  }
  insert_gids_storage_completion_event(*event, dispatch_cycle, ready_cycle,
                                       poll_start_cycle);
  return true;
}

void gids_backend_t::prepare_gids_storage_completion(
    gids_storage_issue_event_t *event, unsigned long long dispatch_cycle,
    unsigned long long *ready_cycle, unsigned worker_id,
    unsigned long long *poll_start_cycle) {
  trace_gids_io(event->creation_sequence, "submission", now(), 0,
                event->queue_id);
  if (m_gids_debug_reorder_completions && event->sq_sequence != ~0ULL &&
      (event->sq_sequence % 2) == 0) {
    *ready_cycle += std::max(20000ULL, m_gids_storage_latency * 1024);
  }
  *poll_start_cycle = dispatch_cycle;
  if (event->cq_poll_start_cycle > *poll_start_cycle) {
    *poll_start_cycle = event->cq_poll_start_cycle;
  }
  if (event->cq_poll_group_id == ~0ULL) {
    unsigned long long old_virtual_warp_key =
        m_gids_virtual_warp_key_override;
    if (event->virtual_warp_key != 0) {
      m_gids_virtual_warp_key_override = event->virtual_warp_key;
    }
    enqueue_gids_cq_poll_wait(*poll_start_cycle, NULL, event->queue_id,
                              event->poll_owner, event->sq_sequence, ~0ULL,
                              *ready_cycle);
    m_gids_virtual_warp_key_override = old_virtual_warp_key;
  }
  event->worker_id = worker_id;
  if (event->enqueue_dirty_read_after_writeback) {
    m_gids_writeback_latency_cycles += *ready_cycle - dispatch_cycle;
  }
}

void gids_backend_t::insert_gids_storage_completion_event(
    const gids_storage_issue_event_t &event, unsigned long long dispatch_cycle,
    unsigned long long ready_cycle, unsigned long long poll_start_cycle) {
  if (event.is_write) {
    gids_storage_write_event_t write_event(
        ready_cycle, event.arrival_cycle, event.queue_id, event.worker_id,
        event.storage_page, event.req, event.sq_sequence, event.is_write,
        event.poll_owner, event.cid_id);
    write_event.dispatch_cycle = dispatch_cycle;
    write_event.trace_io_id = event.creation_sequence;
    write_event.cq_poll_start_cycle = poll_start_cycle;
    write_event.cq_poll_group_id = event.cq_poll_group_id;
    write_event.direct_producer = event.direct_producer;
    write_event.direct_virtual_index = event.direct_virtual_index;
    write_event.virtual_warp_key = event.virtual_warp_key;
    write_event.enqueue_dirty_read_after_writeback =
        event.enqueue_dirty_read_after_writeback;
    write_event.flush_slot = event.flush_slot;
    write_event.dirty_read_arrival_cycle = event.dirty_read_arrival_cycle;
    write_event.dirty_read_storage_page = event.dirty_read_storage_page;
    write_event.dirty_read_queue_id = event.dirty_read_queue_id;
    write_event.dirty_read_slot = event.dirty_read_slot;
    m_gids_storage_writes.insert(
        std::make_pair(write_event.ready_cycle, write_event));
  } else if (event.direct_completion) {
    gids_storage_write_event_t direct_event(
        ready_cycle, event.arrival_cycle, event.queue_id, event.worker_id,
        event.storage_page, event.req, event.sq_sequence,
        event.is_write, event.poll_owner, event.cid_id);
    direct_event.dispatch_cycle = dispatch_cycle;
    direct_event.trace_io_id = event.creation_sequence;
    direct_event.cq_poll_start_cycle = poll_start_cycle;
    direct_event.cq_poll_group_id = event.cq_poll_group_id;
    direct_event.direct_producer = event.direct_producer;
    direct_event.direct_virtual_index = event.direct_virtual_index;
    direct_event.virtual_warp_key = event.virtual_warp_key;
    m_gids_storage_writes.insert(
        std::make_pair(direct_event.ready_cycle, direct_event));
  } else {
    gids_fill_event_t fill(
        ready_cycle, event.queue_id, event.worker_id, event.slot,
        event.storage_page, dispatch_cycle, event.sq_sequence,
        event.poll_owner, event.cid_id);
    fill.cq_poll_start_cycle = poll_start_cycle;
    fill.trace_io_id = event.creation_sequence;
    fill.cq_poll_group_id = event.cq_poll_group_id;
    if (event.second_read_completion) {
      fill.first_completion_done = true;
      fill.second_read_pc_queue_issued = true;
      fill.second_read_issued = true;
    }
    m_gids_fills.insert(std::make_pair(fill.ready_cycle, fill));
  }
}

gids_backend_t::gids_direct_io_resource_status_t
gids_backend_t::direct_io_command_resource_status(
    unsigned queue_id, unsigned worker_id, bool account_full) const {
  gids_direct_io_resource_status_t status;
  status.storage_queue_full = gids_storage_queue_full(queue_id);
  status.bam_queue_full =
      gids_bam_queue_full(queue_id, true, &status.bam_status);
  status.worker_queue_full = gids_swarmio_worker_queue_full(queue_id);
  if (status.any_full() && account_full) {
    m_gids_backend_full++;
    if (status.storage_queue_full || status.bam_queue_full) m_gids_queue_full++;
    if (status.worker_queue_full) {
      m_gids_queue_full++;
      m_gids_swarmio_worker_queue_full++;
    }
  }
  (void)worker_id;
  return status;
}

unsigned long long gids_backend_t::allocate_gids_direct_poll_group(
    unsigned long long open_cycle) {
  unsigned long long group_id = m_gids_next_direct_batch_poll_group++;
  m_gids_direct_io_poll_groups_created++;
  m_gids_direct_poll_group_open_cycle[group_id] = open_cycle;
  m_gids_direct_batch_poll_next_cycle[group_id] = 0;
  return group_id;
}

void gids_backend_t::record_gids_direct_poll_group_command(
    unsigned long long group_id) {
  if (group_id == ~0ULL) return;
  m_gids_direct_io_poll_group_commands++;
  m_gids_direct_poll_group_command_count[group_id]++;
}

void gids_backend_t::record_gids_direct_poll_group_barrier(
    unsigned long long group_id, unsigned long long barrier_cycle) {
  if (group_id == ~0ULL) return;
  std::map<unsigned long long, unsigned long long>::iterator open_it =
      m_gids_direct_poll_group_open_cycle.find(group_id);
  unsigned long long open_cycle =
      open_it == m_gids_direct_poll_group_open_cycle.end()
          ? barrier_cycle
          : open_it->second;
  unsigned long long new_barrier = std::max(barrier_cycle, open_cycle);
  unsigned long long &recorded =
      m_gids_direct_poll_group_recorded_barrier_cycle[group_id];
  unsigned long long old_delta =
      recorded > open_cycle ? recorded - open_cycle : 0;
  unsigned long long new_delta =
      new_barrier > open_cycle ? new_barrier - open_cycle : 0;
  if (new_delta > old_delta) {
    m_gids_direct_io_poll_group_barrier_cycles += new_delta - old_delta;
    recorded = new_barrier;
  }
}

void gids_backend_t::start_gids_direct_poll_group_release_wait(
    unsigned long long group_id, unsigned long long start_cycle) {
  if (group_id == ~0ULL) return;
  if (m_gids_direct_poll_group_release_wait_start.find(group_id) ==
      m_gids_direct_poll_group_release_wait_start.end()) {
    m_gids_direct_poll_group_release_wait_start[group_id] = start_cycle;
    m_gids_direct_io_poll_group_release_wait_events++;
  }
}

void gids_backend_t::finish_gids_direct_poll_group_release_wait(
    unsigned long long group_id, unsigned long long ready_cycle) {
  if (group_id == ~0ULL) return;
  std::map<unsigned long long, unsigned long long>::iterator found =
      m_gids_direct_poll_group_release_wait_start.find(group_id);
  if (found == m_gids_direct_poll_group_release_wait_start.end()) return;
  unsigned long long wait_cycles =
      ready_cycle >= found->second ? ready_cycle - found->second : 0;
  m_gids_direct_io_poll_group_release_wait_cycles += wait_cycles;
  m_gids_direct_io_poll_group_release_wait_max_cycles =
      std::max(m_gids_direct_io_poll_group_release_wait_max_cycles,
               wait_cycles);
  m_gids_direct_poll_group_release_wait_start.erase(found);
}

void gids_backend_t::wake_gids_direct_poll_group_waiters(
    unsigned long long group_id, unsigned long long ready_cycle) {
  if (group_id == ~0ULL) return;
  std::map<unsigned long long, std::deque<gids_fill_event_t> >::iterator fills =
      m_gids_direct_poll_group_waiting_fills.find(group_id);
  if (fills != m_gids_direct_poll_group_waiting_fills.end()) {
    while (!fills->second.empty()) {
      gids_fill_event_t event = fills->second.front();
      fills->second.pop_front();
      assert(m_gids_direct_poll_group_waiters > 0);
      m_gids_direct_poll_group_waiters--;
      event.ready_cycle = std::max(event.ready_cycle, ready_cycle);
      m_gids_fills.insert(std::make_pair(event.ready_cycle, event));
    }
    m_gids_direct_poll_group_waiting_fills.erase(fills);
  }

  std::map<unsigned long long,
           std::deque<gids_storage_write_event_t> >::iterator writes =
      m_gids_direct_poll_group_waiting_storage_writes.find(group_id);
  if (writes != m_gids_direct_poll_group_waiting_storage_writes.end()) {
    while (!writes->second.empty()) {
      gids_storage_write_event_t event = writes->second.front();
      writes->second.pop_front();
      assert(m_gids_direct_poll_group_waiters > 0);
      m_gids_direct_poll_group_waiters--;
      event.ready_cycle = std::max(event.ready_cycle, ready_cycle);
      m_gids_storage_writes.insert(std::make_pair(event.ready_cycle, event));
    }
    m_gids_direct_poll_group_waiting_storage_writes.erase(writes);
  }
}

void gids_backend_t::close_gids_direct_poll_group(
    unsigned long long group_id, unsigned long long close_cycle) {
  if (group_id == ~0ULL) return;
  finish_gids_direct_poll_group_release_wait(group_id, close_cycle);
  if (m_gids_direct_poll_group_open_cycle.erase(group_id) != 0) {
    m_gids_direct_io_poll_groups_completed++;
  }
  m_gids_direct_poll_group_recorded_barrier_cycle.erase(group_id);
  m_gids_direct_poll_group_command_count.erase(group_id);
  m_gids_direct_batch_poll_next_cycle.erase(group_id);
  m_gids_direct_batch_poll_barrier_cycle.erase(group_id);
  m_gids_direct_batch_poll_cq_scan_charged_entries.erase(group_id);
}

void gids_backend_t::record_gids_direct_poll_token_stage(
    unsigned long long begin_cycle, unsigned long long end_cycle,
    unsigned long long &cycles, unsigned long long &max_cycles) {
  unsigned long long delta =
      end_cycle >= begin_cycle ? end_cycle - begin_cycle : 0;
  cycles += delta;
  max_cycles = std::max(max_cycles, delta);
}

void gids_backend_t::complete_gids_direct_poll_token_release(
    unsigned long long release_wait_start_cycle,
    unsigned long long ready_cycle) {
  if (release_wait_start_cycle != 0) {
    unsigned long long wait_cycles =
        ready_cycle >= release_wait_start_cycle
            ? ready_cycle - release_wait_start_cycle
            : 0;
    m_gids_direct_io_poll_token_release_wait_cycles += wait_cycles;
    m_gids_direct_io_poll_token_release_wait_max_cycles =
        std::max(m_gids_direct_io_poll_token_release_wait_max_cycles,
                 wait_cycles);
  }
  m_gids_direct_io_poll_tokens_completed++;
}

void gids_backend_t::enqueue_gids_direct_io_producer(
    gids_direct_io_producer_event_t *event, bool push_front) {
  if (!event) return;
  assert(!event->ready_queue_resident);
  // Queue-pressure sampling historically summed only the runnable producer
  // deque, excluding callback-owned dormant carriers.  Account membership at
  // the same enqueue/erase boundaries so the O(1) replacement preserves that
  // definition exactly.
  event->ready_queue_resident = true;
  m_gids_direct_io_ready_producer_inflight_commands +=
      event->inflight_commands;
  if (push_front) {
    m_gids_direct_io_producer_events.push_front(event);
  } else {
    m_gids_direct_io_producer_events.push_back(event);
  }
}

std::deque<gids_backend_t::gids_direct_io_producer_event_t *>::iterator
gids_backend_t::erase_gids_direct_io_producer(
    std::deque<gids_direct_io_producer_event_t *>::iterator it) {
  assert(it != m_gids_direct_io_producer_events.end());
  gids_direct_io_producer_event_t *event = *it;
  if (event) {
    assert(event->ready_queue_resident);
    assert(m_gids_direct_io_ready_producer_inflight_commands >=
           event->inflight_commands);
    m_gids_direct_io_ready_producer_inflight_commands -=
        event->inflight_commands;
    event->ready_queue_resident = false;
  }
  return m_gids_direct_io_producer_events.erase(it);
}

void gids_backend_t::park_gids_direct_io_resource_waiter(
    gids_direct_io_producer_event_t *event, unsigned queue_id) {
  if (!event || event->dormant_resource_wait) return;
  event->dormant_refill_wait = true;
  event->dormant_resource_wait = true;
  event->dormant_refill_wait_start = now();
  event->resource_wait_queue_id = queue_id;
  s_gids_direct_io_resource_waiters[queue_id].push_back(
      std::make_pair(this, event));
}

void gids_backend_t::wake_gids_direct_io_resource_waiters(
    unsigned queue_id, unsigned long long wake_count,
    unsigned long long ready_cycle) {
  std::map<
      unsigned,
      std::deque<std::pair<gids_backend_t *,
                           gids_direct_io_producer_event_t *> > >::iterator it =
      s_gids_direct_io_resource_waiters.find(queue_id);
  if (it == s_gids_direct_io_resource_waiters.end()) return;

  std::deque<std::pair<gids_backend_t *,
                       gids_direct_io_producer_event_t *> > &waiters =
      it->second;
  while (wake_count > 0 && !waiters.empty()) {
    gids_backend_t *owner = waiters.front().first;
    gids_direct_io_producer_event_t *event = waiters.front().second;
    waiters.pop_front();
    if (!owner || !event || !event->dormant_resource_wait ||
        event->resource_wait_queue_id != queue_id) {
      continue;
    }

    unsigned long long effective_ready =
        std::max(ready_cycle, event->dispatch_cycle);
    unsigned long long wait_cycles =
        effective_ready >= event->dormant_refill_wait_start
            ? effective_ready - event->dormant_refill_wait_start
            : 0;
    owner->m_gids_direct_io_producer_dormant_wakeups++;
    owner->m_gids_direct_io_producer_dormant_wait_cycles += wait_cycles;
    if (owner->m_gids_direct_io_dormant_producers > 0) {
      owner->m_gids_direct_io_dormant_producers--;
    }
    event->dormant_refill_wait = false;
    event->dormant_resource_wait = false;
    event->dormant_refill_wait_start = 0;
    event->resource_wait_queue_id = ~0U;
    event->dispatch_cycle = effective_ready;
    owner->enqueue_gids_direct_io_producer(event, true);
    owner->m_gids_direct_io_max_pending_producers =
        std::max<unsigned long long>(
            owner->m_gids_direct_io_max_pending_producers,
            owner->m_gids_direct_io_producer_events.size());
    wake_count--;
  }
  if (waiters.empty()) {
    s_gids_direct_io_resource_waiters.erase(it);
  }
}

void gids_backend_t::park_gids_direct_io_worker_waiter(
    gids_direct_io_producer_event_t *event, unsigned worker_id) {
  if (!event || event->dormant_worker_wait) return;
  event->dormant_refill_wait = true;
  event->dormant_worker_wait = true;
  event->dormant_refill_wait_start = now();
  event->resource_wait_worker_id = worker_id;
  s_gids_direct_io_worker_waiters[worker_id].push_back(
      std::make_pair(this, event));
}

void gids_backend_t::wake_gids_direct_io_worker_waiters(
    unsigned worker_id, unsigned long long wake_count,
    unsigned long long ready_cycle) {
  std::map<
      unsigned,
      std::deque<std::pair<gids_backend_t *,
                           gids_direct_io_producer_event_t *> > >::iterator it =
      s_gids_direct_io_worker_waiters.find(worker_id);
  if (it == s_gids_direct_io_worker_waiters.end()) return;

  std::deque<std::pair<gids_backend_t *,
                       gids_direct_io_producer_event_t *> > &waiters =
      it->second;
  while (wake_count > 0 && !waiters.empty()) {
    gids_backend_t *owner = waiters.front().first;
    gids_direct_io_producer_event_t *event = waiters.front().second;
    waiters.pop_front();
    if (!owner || !event || !event->dormant_worker_wait ||
        event->resource_wait_worker_id != worker_id) {
      continue;
    }

    unsigned long long effective_ready =
        std::max(ready_cycle, event->dispatch_cycle);
    unsigned long long wait_cycles =
        effective_ready >= event->dormant_refill_wait_start
            ? effective_ready - event->dormant_refill_wait_start
            : 0;
    owner->m_gids_direct_io_producer_dormant_wakeups++;
    owner->m_gids_direct_io_producer_dormant_wait_cycles += wait_cycles;
    if (owner->m_gids_direct_io_dormant_producers > 0) {
      owner->m_gids_direct_io_dormant_producers--;
    }
    event->dormant_refill_wait = false;
    event->dormant_worker_wait = false;
    event->dormant_refill_wait_start = 0;
    event->resource_wait_worker_id = ~0U;
    event->dispatch_cycle = effective_ready;
    owner->enqueue_gids_direct_io_producer(event, true);
    owner->m_gids_direct_io_max_pending_producers =
        std::max<unsigned long long>(
            owner->m_gids_direct_io_max_pending_producers,
            owner->m_gids_direct_io_producer_events.size());
    wake_count--;
  }
  if (waiters.empty()) {
    s_gids_direct_io_worker_waiters.erase(it);
  }
}

void gids_backend_t::park_gids_storage_issue_worker_waiter(
    gids_storage_issue_event_t *event, unsigned worker_id) {
  if (!event || event->worker_waiter_registered) return;
  event->worker_waiter_registered = true;
  event->worker_waiter_id = worker_id;
  s_gids_storage_issue_worker_waiters[worker_id].push_back(
      std::make_pair(this, event));
}

void gids_backend_t::unregister_gids_storage_issue_worker_waiter(
    gids_storage_issue_event_t *event) {
  if (!event || !event->worker_waiter_registered) return;
  unsigned worker_id = event->worker_waiter_id;
  std::map<
      unsigned,
      std::deque<std::pair<gids_backend_t *,
                           gids_storage_issue_event_t *> > >::iterator found =
      s_gids_storage_issue_worker_waiters.find(worker_id);
  if (found != s_gids_storage_issue_worker_waiters.end()) {
    std::deque<std::pair<gids_backend_t *, gids_storage_issue_event_t *> >
        &waiters = found->second;
    waiters.erase(
        std::remove_if(
            waiters.begin(), waiters.end(),
            [this, event](
                const std::pair<gids_backend_t *,
                                gids_storage_issue_event_t *> &waiter) {
              return waiter.first == this && waiter.second == event;
            }),
        waiters.end());
    if (waiters.empty()) {
      s_gids_storage_issue_worker_waiters.erase(found);
    }
  }
  event->worker_waiter_registered = false;
  event->worker_waiter_id = ~0U;
}

unsigned long long gids_backend_t::wake_gids_storage_issue_worker_waiters(
    unsigned worker_id, unsigned long long wake_count,
    unsigned long long ready_cycle) {
  std::map<
      unsigned,
      std::deque<std::pair<gids_backend_t *,
                           gids_storage_issue_event_t *> > >::iterator found =
      s_gids_storage_issue_worker_waiters.find(worker_id);
  if (found == s_gids_storage_issue_worker_waiters.end()) return 0;

  std::deque<std::pair<gids_backend_t *, gids_storage_issue_event_t *> >
      &waiters = found->second;
  unsigned long long woken = 0;
  while (wake_count > 0 && !waiters.empty()) {
    gids_backend_t *owner = waiters.front().first;
    gids_storage_issue_event_t *event = waiters.front().second;
    waiters.pop_front();
    if (!owner || !event || !event->worker_waiter_registered ||
        event->worker_waiter_id != worker_id ||
        owner->m_gids_storage_issue_iters.find(event) ==
            owner->m_gids_storage_issue_iters.end()) {
      continue;
    }
    event->worker_waiter_registered = false;
    event->worker_waiter_id = ~0U;
    event->dispatch_cycle = std::max(event->dispatch_cycle, ready_cycle);
    event->next_scan_cycle = 0;
    if (!event->queued_for_dependency_wake) {
      event->queued_for_dependency_wake = true;
      owner->m_gids_storage_issue_ready_events.insert(event);
    }
    wake_count--;
    woken++;
  }
  if (waiters.empty()) {
    s_gids_storage_issue_worker_waiters.erase(found);
  }
  return woken;
}

bool gids_backend_t::issue_gids_direct_io_producer(
    gids_direct_io_producer_event_t *event) {
  if (!event) return true;
  bool batch_poll = m_gids_direct_io_batch_poll && event->total_commands > 1;
  bool resident_poll_groups =
      batch_poll &&
      (m_gids_direct_io_poll_group_policy == "producer" ||
       m_gids_direct_io_poll_group_policy == "resident");
  bool virtual_warp_poll_groups =
      batch_poll &&
      (m_gids_direct_io_poll_group_policy == "virtual_warp" ||
       m_gids_direct_io_poll_group_policy == "warp_group");
  bool producer_poll_groups =
      resident_poll_groups || virtual_warp_poll_groups;
  bool eager_sq = batch_poll && m_gids_direct_io_eager_sq;
#define FLUSH_DIRECT_IO_PENDING_COMMANDS(poll_start_cycle_value)             \
  do {                                                                       \
    unsigned long long direct_poll_start_cycle = (poll_start_cycle_value);   \
    unsigned long long direct_flush_commands =                               \
        event->pending_commands.size();                                      \
    if (!producer_poll_groups && !event->pending_commands.empty() &&         \
        event->cq_poll_group_id == ~0ULL) {                                  \
      event->cq_poll_group_id =                                              \
          allocate_gids_direct_poll_group(direct_poll_start_cycle);          \
    }                                                                        \
    if (!producer_poll_groups && !event->pending_commands.empty()) {         \
      unsigned long long &barrier =                                          \
          m_gids_direct_batch_poll_barrier_cycle[event->cq_poll_group_id];   \
      if (direct_poll_start_cycle > barrier) {                              \
        barrier = direct_poll_start_cycle;                                  \
        record_gids_direct_poll_group_barrier(event->cq_poll_group_id,       \
                                              barrier);                       \
      }                                                                      \
    }                                                                        \
    if (direct_flush_commands != 0) {                                        \
      m_gids_direct_io_batch_flushes++;                                      \
      m_gids_direct_io_batch_flush_commands += direct_flush_commands;        \
      m_gids_direct_io_batch_flush_max_commands = std::max(                  \
          m_gids_direct_io_batch_flush_max_commands, direct_flush_commands); \
    }                                                                        \
    for (std::vector<gids_direct_io_pending_command_t>::iterator pending_it = \
             event->pending_commands.begin();                                \
         pending_it != event->pending_commands.end(); ++pending_it) {        \
      remove_gids_direct_io_pending_command(pending_it->queue_id,            \
                                            pending_it->worker_id);          \
      unsigned long long pending_poll_group =                                \
          pending_it->cq_poll_group_id;                                      \
      if (pending_poll_group == ~0ULL) {                                      \
        pending_poll_group = producer_poll_groups                            \
                                 ? allocate_gids_direct_poll_group(          \
                                       pending_it->dispatch_cycle)           \
                                 : event->cq_poll_group_id;                 \
      }                                                                       \
      unsigned long long pending_poll_start = direct_poll_start_cycle;       \
      if (producer_poll_groups &&                                            \
          pending_it->virtual_index < event->virtual_dispatch_cycles.size()) \
        pending_poll_start =                                                 \
            event->virtual_dispatch_cycles[pending_it->virtual_index];       \
      record_gids_direct_poll_group_command(pending_poll_group);             \
      record_gids_direct_poll_group_barrier(pending_poll_group,              \
                                            pending_poll_start);              \
      enqueue_gids_storage_issue(                                            \
          pending_it->dispatch_cycle, event->arrival_cycle,                  \
          pending_it->completion_request, pending_it->storage_page,          \
          event->bytes, pending_it->queue_id, pending_it->worker_id, 0,      \
          event->is_write, true, ~0ULL, pending_it->control_deps, false, 0,  \
          0, 0, 0, false, false, event->req, true, true,                     \
          pending_poll_start, pending_poll_group, event,                     \
          pending_it->virtual_warp_key, false, pending_it->virtual_index,     \
          pending_it->cid_id);                                               \
      pending_it->control_deps.clear();                                      \
    }                                                                        \
    event->pending_commands.clear();                                         \
  } while (0)
  unsigned long long async_depth =
      static_cast<unsigned long long>(
          std::max(1U, m_gids_direct_io_async_depth)) *
      std::max(1U, event->resident_producers);
  unsigned commands_per_resident = gids_direct_io_commands_per_producer();
  if (commands_per_resident == 0) commands_per_resident = 1;

  if (gids_direct_io_drain_quiesce_active() && !event->drain_quiesced) {
    unsigned original_total_commands = event->total_commands;
    event->total_commands = event->next_command;
    event->drain_quiesced = true;
    m_gids_direct_io_producer_quiesce_events++;
    if (original_total_commands > event->total_commands) {
      m_gids_direct_io_producer_quiesced_commands +=
          original_total_commands - event->total_commands;
    }
    if (event->total_commands == 0 && event->req &&
        !event->completion_released) {
      record_gids_stall(event->arrival_cycle, now());
      schedule_completed(event->req, now());
      event->completion_released = true;
    }
  }

  if (event->next_command < event->total_commands &&
      event->inflight_commands >= async_depth) {
    m_gids_direct_io_producer_async_depth_waits++;
    if (!event->dormant_refill_wait && event->inflight_commands > 0) {
      event->dormant_refill_wait = true;
      event->dormant_refill_wait_start = now();
    }
  }

  while (event->next_command < event->total_commands &&
         event->inflight_commands < async_depth) {
    unsigned resident_count = std::max(1U, event->resident_producers);
    if (event->virtual_dispatch_cycles.size() < resident_count) {
      event->virtual_dispatch_cycles.assign(resident_count,
                                            event->dispatch_cycle);
    }
    if (event->virtual_start_cycles.size() < resident_count) {
      event->virtual_start_cycles.resize(resident_count, event->arrival_cycle);
    }
    if (event->virtual_cq_poll_group_ids.size() < resident_count) {
      event->virtual_cq_poll_group_ids.assign(resident_count, ~0ULL);
    }
    if (event->virtual_commands_issued.size() < resident_count) {
      event->virtual_commands_issued.assign(resident_count, 0);
    }
    if (event->virtual_total_commands_issued.size() < resident_count) {
      event->virtual_total_commands_issued.assign(resident_count, 0);
    }
    if (event->virtual_inflight_commands.size() < resident_count) {
      event->virtual_inflight_commands.assign(resident_count, 0);
    }
    if (event->virtual_poll_group_closed.size() < resident_count) {
      event->virtual_poll_group_closed.assign(resident_count, 0);
    }
    if (event->virtual_resident_completed.size() < resident_count) {
      event->virtual_resident_completed.resize(resident_count, 0);
    }
    unsigned virtual_warp_group_size =
        gids_direct_io_virtual_warp_group_size();
    unsigned virtual_warp_group_count =
        (resident_count + virtual_warp_group_size - 1) /
        virtual_warp_group_size;
    if (virtual_warp_group_count == 0) virtual_warp_group_count = 1;
    if (event->virtual_queue_ids.size() < virtual_warp_group_count) {
      event->virtual_queue_ids.resize(virtual_warp_group_count, ~0U);
    }
    if (event->virtual_worker_ids.size() < virtual_warp_group_count) {
      event->virtual_worker_ids.resize(virtual_warp_group_count, ~0U);
    }
    if (event->virtual_warp_cq_poll_group_ids.size() <
        virtual_warp_group_count) {
      event->virtual_warp_cq_poll_group_ids.resize(virtual_warp_group_count,
                                                   ~0ULL);
    }
    if (event->virtual_warp_commands_issued.size() <
        virtual_warp_group_count) {
      event->virtual_warp_commands_issued.resize(virtual_warp_group_count, 0);
    }
    if (event->virtual_warp_inflight_commands.size() <
        virtual_warp_group_count) {
      event->virtual_warp_inflight_commands.resize(virtual_warp_group_count, 0);
    }
    if (event->virtual_warp_poll_group_closed.size() <
        virtual_warp_group_count) {
      event->virtual_warp_poll_group_closed.resize(virtual_warp_group_count, 0);
    }
    unsigned per_resident_async_depth =
        std::max(1U, m_gids_direct_io_async_depth);
    unsigned batch_commands_per_poll_group =
        batch_poll ? per_resident_async_depth : commands_per_resident;
    if (batch_commands_per_poll_group == 0) batch_commands_per_poll_group = 1;
    batch_commands_per_poll_group =
        std::min(batch_commands_per_poll_group, commands_per_resident);

    unsigned virtual_index = 0;
    unsigned queue_id = 0;
    unsigned worker_id = 0;
    unsigned long long command_dispatch_cycle = event->dispatch_cycle;
    unsigned long long command_storage_page = event->storage_page;
    unsigned long long virtual_warp_key = 0;
    unsigned virtual_warp_group_index = 0;
    bool reused_bound_queue = false;
    gids_direct_io_resource_status_t resource_status;
    gids_direct_io_resource_status_t first_block_status;
    unsigned first_block_virtual_index = 0;
    unsigned first_block_queue_id = 0;
    unsigned first_block_worker_id = 0;
    unsigned long long first_block_dispatch_cycle = event->dispatch_cycle;
    unsigned long long first_block_virtual_warp_key = 0;
    bool found_runnable_resident = false;
    bool saw_refill_wait = false;
    bool saw_dispatch_wait = false;
    bool saw_resource_block = false;
    unsigned long long next_dispatch_cycle = ~0ULL;
    unsigned long long head_of_line_skips = 0;
    unsigned start_index = event->next_command % resident_count;

    for (unsigned attempt = 0; attempt < resident_count; ++attempt) {
      unsigned candidate = (start_index + attempt) % resident_count;
      unsigned total_issued_for_candidate =
          candidate < event->virtual_total_commands_issued.size()
              ? event->virtual_total_commands_issued[candidate]
              : 0;
      if (total_issued_for_candidate >= commands_per_resident) {
        head_of_line_skips++;
        continue;
      }

      unsigned candidate_group_index =
          gids_direct_io_virtual_warp_group_index(candidate);
      if (virtual_warp_poll_groups &&
          candidate_group_index < event->virtual_warp_poll_group_closed.size() &&
          event->virtual_warp_poll_group_closed[candidate_group_index]) {
        if (candidate_group_index <
                event->virtual_warp_inflight_commands.size() &&
            event->virtual_warp_inflight_commands[candidate_group_index] != 0) {
          // Every remaining resident in this contiguous virtual-warp segment
          // observes the same closed group and nonzero group inflight count.
          // The scalar path only records one HOL skip per resident before
          // continuing, so account the identical skips in bulk without
          // revisiting up to 32 lanes.  Stop at the physical group boundary;
          // a circular scan can encounter the prefix of this group later.
          unsigned group_span = std::min(
              std::min(resident_count - attempt, resident_count - candidate),
              virtual_warp_group_size -
                  (candidate % virtual_warp_group_size));
          assert(group_span > 0);
          saw_refill_wait = true;
          head_of_line_skips += group_span;
          attempt += group_span - 1;
          continue;
        }
        event->virtual_warp_poll_group_closed[candidate_group_index] = 0;
        if (candidate_group_index <
            event->virtual_warp_commands_issued.size()) {
          event->virtual_warp_commands_issued[candidate_group_index] = 0;
        }
        if (candidate_group_index <
            event->virtual_warp_cq_poll_group_ids.size()) {
          event->virtual_warp_cq_poll_group_ids[candidate_group_index] = ~0ULL;
        }
      }

      if (resident_poll_groups &&
          event->virtual_poll_group_closed[candidate]) {
        if (event->virtual_inflight_commands[candidate] != 0) {
          saw_refill_wait = true;
          head_of_line_skips++;
          continue;
        }
        event->virtual_poll_group_closed[candidate] = 0;
        event->virtual_commands_issued[candidate] = 0;
        event->virtual_cq_poll_group_ids[candidate] = ~0ULL;
      }
      if (event->virtual_inflight_commands[candidate] >=
          per_resident_async_depth) {
        saw_refill_wait = true;
        head_of_line_skips++;
        continue;
      }

      unsigned long long candidate_dispatch_cycle =
          event->virtual_dispatch_cycles[candidate];
      if (candidate_dispatch_cycle > now()) {
        saw_dispatch_wait = true;
        next_dispatch_cycle = std::min(next_dispatch_cycle,
                                       candidate_dispatch_cycle);
        head_of_line_skips++;
        continue;
      }

      unsigned long long candidate_storage_page =
          event->storage_page +
          static_cast<unsigned long long>(total_issued_for_candidate) *
              resident_count +
          candidate;
      unsigned long long candidate_virtual_warp_key =
          gids_direct_io_virtual_warp_key(event->req, candidate);
      unsigned candidate_sm_id = gids_direct_io_sm_from_virtual_warp_key(
          event->req, candidate_virtual_warp_key);
      bool queue_binding_enabled = gids_direct_io_queue_binding_enabled();
      unsigned binding_index = candidate_group_index;
      bool queue_bound =
          queue_binding_enabled &&
          binding_index < event->virtual_queue_ids.size() &&
          event->virtual_queue_ids[binding_index] != ~0U;
      unsigned candidate_queue_id = 0;
      unsigned candidate_worker_id = 0;
      if (queue_bound) {
        candidate_queue_id = event->virtual_queue_ids[binding_index];
        candidate_worker_id =
            binding_index < event->virtual_worker_ids.size() &&
                    event->virtual_worker_ids[binding_index] != ~0U
                ? event->virtual_worker_ids[binding_index]
                : gids_swarmio_worker_for_queue(candidate_queue_id);
      } else {
        candidate_queue_id = gids_direct_io_queue_for_request_peek(
            event->req, candidate_storage_page, candidate_sm_id);
        candidate_worker_id =
            gids_swarmio_worker_for_queue(candidate_queue_id);
        if (queue_binding_enabled) {
          event->virtual_queue_ids[binding_index] = candidate_queue_id;
          event->virtual_worker_ids[binding_index] = candidate_worker_id;
          m_gids_direct_io_queue_binding_events++;
          advance_gids_direct_io_queue_ticket(event->req, candidate_sm_id);
        }
      }
      gids_direct_io_resource_status_t candidate_status =
          direct_io_command_resource_status(candidate_queue_id,
                                            candidate_worker_id, false);
      if (batch_poll) {
        const gids_global_queue_state_t &qs = gids_queue_state();
        unsigned long long pending_for_queue =
            gids_direct_io_pending_for_queue(candidate_queue_id);
        unsigned long long pending_for_worker =
            gids_direct_io_pending_for_worker(candidate_worker_id);
        if (candidate_queue_id >= qs.sq_occupancy.size() ||
            candidate_queue_id >= qs.cid_occupancy.size()) {
          candidate_status.bam_queue_full = true;
          candidate_status.bam_status.invalid = true;
        } else {
          if (m_gids_sq_depth > 0 &&
              qs.sq_occupancy[candidate_queue_id] + pending_for_queue >=
                  m_gids_sq_depth) {
            candidate_status.bam_queue_full = true;
            candidate_status.bam_status.sq_full = true;
          }
          unsigned long long cid_pressure =
              qs.cid_occupancy[candidate_queue_id];
          if (!eager_sq) cid_pressure += pending_for_queue;
          if (m_gids_cid_count > 0 && cid_pressure >= m_gids_cid_count) {
            candidate_status.bam_queue_full = true;
            candidate_status.bam_status.cid_full = true;
          }
        }
        if (m_gids_storage_queue_depth > 0 &&
            candidate_queue_id < qs.storage_inflight_by_queue.size() &&
            qs.storage_inflight_by_queue[candidate_queue_id] +
                    pending_for_queue >=
                m_gids_storage_queue_depth) {
          candidate_status.storage_queue_full = true;
        }
        if (gids_storage_uses_swarmio_artifact() &&
            m_gids_swarmio_worker_queue_size > 0 &&
            candidate_worker_id < qs.swarmio_worker_occupancy.size() &&
            qs.swarmio_worker_occupancy[candidate_worker_id] +
                    pending_for_worker >=
                m_gids_swarmio_worker_queue_size) {
          candidate_status.worker_queue_full = true;
        }
      }

      bool candidate_sq_only_full =
          candidate_status.bam_queue_full &&
          candidate_status.bam_status.sq_full &&
          !candidate_status.bam_status.cq_full &&
          !candidate_status.bam_status.cid_full &&
          !candidate_status.bam_status.invalid;
      if (batch_poll && candidate_status.bam_status.sq_full) {
        candidate_sq_only_full = false;
      }
      bool candidate_bam_blocks =
          candidate_status.bam_queue_full && !candidate_sq_only_full;
      if (candidate_status.storage_queue_full || candidate_bam_blocks ||
          candidate_status.worker_queue_full) {
        if (!saw_resource_block) {
          first_block_status = candidate_status;
          first_block_virtual_index = candidate;
          first_block_queue_id = candidate_queue_id;
          first_block_worker_id = candidate_worker_id;
          first_block_dispatch_cycle = candidate_dispatch_cycle;
          first_block_virtual_warp_key =
              candidate_virtual_warp_key;
        }
        saw_resource_block = true;
        head_of_line_skips++;
        continue;
      }

      virtual_index = candidate;
      queue_id = candidate_queue_id;
      worker_id = candidate_worker_id;
      command_dispatch_cycle = candidate_dispatch_cycle;
      command_storage_page = candidate_storage_page;
      virtual_warp_key = gids_direct_io_virtual_warp_key(event->req,
                                                        virtual_index);
      virtual_warp_group_index = binding_index;
      reused_bound_queue = queue_bound;
      resource_status = candidate_status;
      found_runnable_resident = true;
      break;
    }

    if (head_of_line_skips > 0) {
      m_gids_direct_io_producer_resident_hol_skips += head_of_line_skips;
    }

    if (!found_runnable_resident) {
      if (saw_resource_block) {
        resource_status = first_block_status;
        virtual_index = first_block_virtual_index;
        queue_id = first_block_queue_id;
        worker_id = first_block_worker_id;
        command_dispatch_cycle = first_block_dispatch_cycle;
        virtual_warp_key = first_block_virtual_warp_key;
        m_gids_direct_io_producer_refill_attempts++;
      } else if (saw_dispatch_wait && next_dispatch_cycle != ~0ULL) {
        m_gids_direct_io_producer_dispatch_waits++;
        event->dispatch_cycle = next_dispatch_cycle;
        return false;
      } else if (saw_refill_wait && event->inflight_commands > 0) {
        m_gids_direct_io_producer_async_depth_waits++;
        if (!event->dormant_refill_wait) {
          event->dormant_refill_wait = true;
          event->dormant_refill_wait_start = now();
        }
        return false;
      } else {
        m_gids_direct_io_producer_dispatch_waits++;
        event->dispatch_cycle = now() + 1;
        return false;
      }
    }

    if (resident_poll_groups &&
        event->virtual_cq_poll_group_ids[virtual_index] == ~0ULL) {
      event->virtual_cq_poll_group_ids[virtual_index] =
          allocate_gids_direct_poll_group(command_dispatch_cycle);
    } else if (virtual_warp_poll_groups &&
               virtual_warp_group_index <
                   event->virtual_warp_cq_poll_group_ids.size() &&
               event->virtual_warp_cq_poll_group_ids[virtual_warp_group_index] ==
                   ~0ULL) {
      unsigned long long group_id =
          allocate_gids_direct_poll_group(command_dispatch_cycle);
      event->virtual_warp_cq_poll_group_ids[virtual_warp_group_index] =
          group_id;
      m_gids_direct_batch_poll_next_cycle[group_id] = ~0ULL;
    } else if (batch_poll && !producer_poll_groups &&
               event->cq_poll_group_id == ~0ULL) {
      event->cq_poll_group_id =
          allocate_gids_direct_poll_group(command_dispatch_cycle);
    }
    m_gids_direct_io_producer_refill_attempts++;
    bool sq_only_full = resource_status.bam_queue_full &&
                        resource_status.bam_status.sq_full &&
                        !resource_status.bam_status.cq_full &&
                        !resource_status.bam_status.cid_full &&
                        !resource_status.bam_status.invalid;
    if (batch_poll && resource_status.bam_status.sq_full) {
      sq_only_full = false;
    }
    bool bam_queue_blocks_issue =
        resource_status.bam_queue_full && !sq_only_full;
    if (resource_status.storage_queue_full || bam_queue_blocks_issue ||
        resource_status.worker_queue_full) {
      if (resource_status.storage_queue_full) {
        m_gids_direct_io_producer_blocked_storage_queue++;
      }
      if (resource_status.worker_queue_full) {
        m_gids_direct_io_producer_blocked_worker_queue++;
      }
      if (bam_queue_blocks_issue) {
        if (resource_status.bam_status.invalid) {
          m_gids_direct_io_producer_blocked_invalid++;
        }
        if (resource_status.bam_status.sq_full) {
          m_gids_direct_io_producer_blocked_sq++;
        }
        if (resource_status.bam_status.cq_full) {
          m_gids_direct_io_producer_blocked_cq++;
        }
        if (resource_status.bam_status.cid_full) {
          m_gids_direct_io_producer_blocked_cid++;
        }
      }
      m_gids_backend_full++;
      if (resource_status.storage_queue_full || bam_queue_blocks_issue)
        m_gids_queue_full++;
      if (resource_status.worker_queue_full) {
        m_gids_queue_full++;
        m_gids_swarmio_worker_queue_full++;
      }
      unsigned long long sleep_cycles =
          event->retry_sleep_cycles == 0 ? 8 : event->retry_sleep_cycles;
      unsigned long long wait_ready =
          std::max(command_dispatch_cycle, now()) + sleep_cycles;
      if (bam_queue_blocks_issue) {
        unsigned long long old_virtual_warp_key =
            m_gids_virtual_warp_key_override;
        if (virtual_warp_key != 0) {
          m_gids_virtual_warp_key_override = virtual_warp_key;
        }
        wait_ready = schedule_gids_bam_queue_resource_wait_ready(
            std::max(command_dispatch_cycle, now()), queue_id, sleep_cycles,
            event->req, resource_status.bam_status);
        m_gids_virtual_warp_key_override = old_virtual_warp_key;
      }
      event->virtual_dispatch_cycles[virtual_index] =
          std::max(wait_ready, now() + 1);
      event->dispatch_cycle = event->virtual_dispatch_cycles[virtual_index];
      event->retry_sleep_cycles =
          std::min<unsigned long long>(sleep_cycles * 2, 256);
      if (batch_poll) {
        FLUSH_DIRECT_IO_PENDING_COMMANDS(std::max(event->dispatch_cycle,
                                                 now()));
      }
      // Park every BaM queue-resource block on the queue release edge.  An
      // incomplete virtual-warp poll group may own inflight commands without
      // being completion-wakeable yet: its CQ poll is intentionally held
      // until the remaining lanes issue.  Waking from the actual CQ/SQ/CID
      // release handles both that case and a carrier with zero inflight work.
      if (bam_queue_blocks_issue && !event->dormant_refill_wait) {
        park_gids_direct_io_resource_waiter(event, queue_id);
      } else if (resource_status.worker_queue_full &&
                 !event->dormant_refill_wait) {
        // Like an incomplete BaM poll group, an incomplete SwarmIO worker
        // batch cannot rely on its own completion callback.  The worker slot
        // release is the dependency that makes another lane issueable.
        park_gids_direct_io_worker_waiter(event, worker_id);
      } else if (event->inflight_commands > 0 &&
                 !event->dormant_refill_wait) {
        event->dormant_refill_wait = true;
        event->dormant_refill_wait_start = now();
      }
      return false;
    }
    event->retry_sleep_cycles = 8;
    if (gids_direct_io_queue_binding_enabled()) {
      if (reused_bound_queue) {
        m_gids_direct_io_queue_binding_reuses++;
      }
    } else {
      unsigned sm_id =
          gids_direct_io_sm_from_virtual_warp_key(event->req, virtual_warp_key);
      advance_gids_direct_io_queue_ticket(event->req, sm_id);
    }
    record_gids_direct_io_queue_selection(queue_id);
    worker_id = gids_swarmio_worker_for_queue(queue_id);

    gids_control_capture_cursor_t control_begin =
        begin_gids_control_dependency_capture();
    unsigned long long old_virtual_warp_key =
        m_gids_virtual_warp_key_override;
    unsigned long long old_micro_op_warp_key =
        m_gids_micro_op_warp_key_override;
    if (virtual_warp_key != 0) {
      m_gids_virtual_warp_key_override = virtual_warp_key;
      m_gids_micro_op_warp_key_override =
          gids_micro_op_phase_warp_key(virtual_warp_key, 1, virtual_index);
    }
    unsigned cid_id = ~0U;
    command_dispatch_cycle = apply_gids_bam_cid_allocate(
        queue_id, command_dispatch_cycle, event->req, &cid_id);
    if (virtual_warp_key != 0) {
      m_gids_micro_op_warp_key_override =
          gids_micro_op_phase_warp_key(virtual_warp_key, 2, virtual_index);
    }
    command_dispatch_cycle = apply_gids_bam_nvm_command_build(
        queue_id, 0, command_dispatch_cycle, event->is_write, false,
        event->req);
    m_gids_virtual_warp_key_override = old_virtual_warp_key;
    m_gids_micro_op_warp_key_override = old_micro_op_warp_key;
    event->virtual_dispatch_cycles[virtual_index] = command_dispatch_cycle;
    event->dispatch_cycle = command_dispatch_cycle;
    std::vector<gids_control_event_t *> control_deps =
        finish_gids_control_dependency_capture(control_begin);
    unsigned long long control_ready_cycle = command_dispatch_cycle;
    if (!control_deps.empty()) {
      unsigned long long deps_ready_cycle = command_dispatch_cycle;
      if (!gids_control_dependencies_ready(control_deps, &deps_ready_cycle) &&
          deps_ready_cycle > command_dispatch_cycle) {
        control_ready_cycle = deps_ready_cycle;
        m_gids_direct_io_producer_control_dep_waits++;
        m_gids_direct_io_producer_control_dep_wait_cycles +=
            deps_ready_cycle - command_dispatch_cycle;
      }
    }
    event->virtual_dispatch_cycles[virtual_index] =
        std::max(event->virtual_dispatch_cycles[virtual_index],
                 control_ready_cycle);
    event->dispatch_cycle = std::max(event->dispatch_cycle,
                                     control_ready_cycle);
    if (event->refill_ready_slots > 0 && event->refill_ready_cycle != 0) {
      unsigned long long refill_gap =
          event->dispatch_cycle > event->refill_ready_cycle
              ? event->dispatch_cycle - event->refill_ready_cycle
              : 0;
      m_gids_direct_io_refill_after_completion_events++;
      m_gids_direct_io_refill_after_completion_cycles += refill_gap;
      m_gids_direct_io_refill_after_completion_max_cycles = std::max(
          m_gids_direct_io_refill_after_completion_max_cycles, refill_gap);
      event->refill_ready_slots--;
      if (event->refill_ready_slots == 0) {
        event->refill_ready_cycle = 0;
      }
    }

    mem_fetch *completion_request = NULL;

    if (event->is_write) {
      m_gids_storage_writeback_requests++;
      m_gids_direct_io_write_requests++;
    } else {
      m_gids_storage_read_requests++;
      m_gids_direct_io_read_requests++;
    }
    m_gids_direct_io_producer_commands_issued++;

    if (batch_poll && eager_sq) {
      unsigned long long group_id = event->cq_poll_group_id;
      if (resident_poll_groups) {
        group_id = event->virtual_cq_poll_group_ids[virtual_index];
      } else if (virtual_warp_poll_groups &&
                 virtual_warp_group_index <
                     event->virtual_warp_cq_poll_group_ids.size()) {
        group_id =
            event->virtual_warp_cq_poll_group_ids[virtual_warp_group_index];
      }
      record_gids_direct_poll_group_command(group_id);
      add_gids_direct_io_pending_command(queue_id, worker_id);
      enqueue_gids_storage_issue(
          command_dispatch_cycle, event->arrival_cycle, completion_request,
          command_storage_page, event->bytes, queue_id, worker_id, 0,
          event->is_write, true, ~0ULL, control_deps, false, 0, 0, 0, 0,
          false, false, event->req, true, true,
          producer_poll_groups ? event->virtual_dispatch_cycles[virtual_index]
                               : event->dispatch_cycle,
          group_id, event, virtual_warp_key, true, virtual_index, cid_id);
      control_deps.clear();
    } else if (batch_poll) {
      gids_direct_io_pending_command_t pending_command;
      pending_command.dispatch_cycle = command_dispatch_cycle;
      pending_command.storage_page = command_storage_page;
      pending_command.queue_id = queue_id;
      pending_command.worker_id = worker_id;
      pending_command.virtual_index = virtual_index;
      pending_command.cq_poll_group_id = event->cq_poll_group_id;
      if (resident_poll_groups) {
        pending_command.cq_poll_group_id =
            event->virtual_cq_poll_group_ids[virtual_index];
      } else if (virtual_warp_poll_groups &&
                 virtual_warp_group_index <
                     event->virtual_warp_cq_poll_group_ids.size()) {
        pending_command.cq_poll_group_id =
            event->virtual_warp_cq_poll_group_ids[virtual_warp_group_index];
      }
      pending_command.completion_request = completion_request;
      pending_command.virtual_warp_key = virtual_warp_key;
      pending_command.cid_id = cid_id;
      pending_command.control_deps = control_deps;
      event->pending_commands.push_back(pending_command);
      add_gids_direct_io_pending_command(queue_id, worker_id);
    } else {
      enqueue_gids_storage_issue(
          command_dispatch_cycle, event->arrival_cycle, completion_request,
          command_storage_page, event->bytes, queue_id, worker_id, 0,
          event->is_write, true, ~0ULL, control_deps, false, 0, 0, 0, 0,
          false, false, event->req, true, true, 0, ~0ULL, event,
          virtual_warp_key, false, virtual_index, cid_id);
    }
    m_gids_direct_io_producer_refill_successes++;
    event->inflight_commands++;
    if (event->ready_queue_resident) {
      m_gids_direct_io_ready_producer_inflight_commands++;
    }
    if (virtual_index < event->virtual_inflight_commands.size()) {
      event->virtual_inflight_commands[virtual_index]++;
    }
    if (virtual_warp_poll_groups &&
        virtual_warp_group_index < event->virtual_warp_inflight_commands.size()) {
      event->virtual_warp_inflight_commands[virtual_warp_group_index]++;
    }
    m_gids_direct_io_inflight_commands_max = std::max(
        m_gids_direct_io_inflight_commands_max,
        static_cast<unsigned long long>(event->inflight_commands));
    event->next_command++;
    if (virtual_index < event->virtual_commands_issued.size()) {
      event->virtual_commands_issued[virtual_index]++;
      if (virtual_index < event->virtual_total_commands_issued.size()) {
        event->virtual_total_commands_issued[virtual_index]++;
      }
      unsigned total_issued_for_virtual =
          virtual_index < event->virtual_total_commands_issued.size()
              ? event->virtual_total_commands_issued[virtual_index]
              : event->virtual_commands_issued[virtual_index];
      bool resident_finished =
          total_issued_for_virtual >= commands_per_resident;
      bool poll_batch_finished =
          event->virtual_commands_issued[virtual_index] >=
          batch_commands_per_poll_group;
      if (resident_poll_groups &&
          (poll_batch_finished || resident_finished) &&
          virtual_index < event->virtual_cq_poll_group_ids.size()) {
        unsigned long long group_id =
            event->virtual_cq_poll_group_ids[virtual_index];
        if (group_id != ~0ULL) {
          unsigned long long &barrier =
              m_gids_direct_batch_poll_barrier_cycle[group_id];
          unsigned long long barrier_cycle =
              event->virtual_dispatch_cycles[virtual_index];
          if (barrier_cycle > barrier) {
            barrier = barrier_cycle;
            record_gids_direct_poll_group_barrier(group_id, barrier);
          }
          if (eager_sq) {
            m_gids_direct_io_batch_flushes++;
            m_gids_direct_io_batch_flush_commands +=
                event->virtual_commands_issued[virtual_index];
            m_gids_direct_io_batch_flush_max_commands = std::max(
                m_gids_direct_io_batch_flush_max_commands,
                static_cast<unsigned long long>(
                    event->virtual_commands_issued[virtual_index]));
          }
        }
        if (virtual_index < event->virtual_poll_group_closed.size()) {
          event->virtual_poll_group_closed[virtual_index] = 1;
        }
      }
    }

    if (virtual_warp_poll_groups &&
        virtual_warp_group_index < event->virtual_warp_commands_issued.size()) {
      event->virtual_warp_commands_issued[virtual_warp_group_index]++;
      unsigned group_first = virtual_warp_group_index *
                             gids_direct_io_virtual_warp_group_size();
      unsigned group_members = 0;
      if (group_first < event->resident_producers) {
        group_members = std::min(
            gids_direct_io_virtual_warp_group_size(),
            event->resident_producers - group_first);
      }
      if (group_members == 0) group_members = 1;
      unsigned long long group_batch_target =
          static_cast<unsigned long long>(group_members) *
          static_cast<unsigned long long>(batch_commands_per_poll_group);
      if (group_batch_target == 0) group_batch_target = 1;
      bool group_residents_finished = true;
      for (unsigned member = 0; member < group_members; ++member) {
        unsigned member_index = group_first + member;
        if (member_index >= event->virtual_total_commands_issued.size() ||
            event->virtual_total_commands_issued[member_index] <
                commands_per_resident) {
          group_residents_finished = false;
          break;
        }
      }
      bool group_batch_finished =
          event->virtual_warp_commands_issued[virtual_warp_group_index] >=
          group_batch_target;
      if ((group_batch_finished || group_residents_finished) &&
          virtual_warp_group_index <
              event->virtual_warp_cq_poll_group_ids.size()) {
        unsigned long long group_id =
            event->virtual_warp_cq_poll_group_ids[virtual_warp_group_index];
        if (group_id != ~0ULL) {
          unsigned long long barrier_cycle = event->dispatch_cycle;
          for (unsigned member = 0; member < group_members; ++member) {
            unsigned member_index = group_first + member;
            if (member_index < event->virtual_dispatch_cycles.size()) {
              barrier_cycle =
                  std::max(barrier_cycle,
                           event->virtual_dispatch_cycles[member_index]);
            }
          }
          unsigned long long &barrier =
              m_gids_direct_batch_poll_barrier_cycle[group_id];
          if (barrier_cycle > barrier) {
            barrier = barrier_cycle;
            record_gids_direct_poll_group_barrier(group_id, barrier);
          }
          unsigned long long &group_next =
              m_gids_direct_batch_poll_next_cycle[group_id];
          if (group_next == ~0ULL || group_next < barrier) {
            group_next = barrier;
            wake_gids_direct_poll_group_waiters(group_id, group_next);
          }
          if (eager_sq) {
            m_gids_direct_io_batch_flushes++;
            m_gids_direct_io_batch_flush_commands +=
                event->virtual_warp_commands_issued[virtual_warp_group_index];
            m_gids_direct_io_batch_flush_max_commands = std::max(
                m_gids_direct_io_batch_flush_max_commands,
                static_cast<unsigned long long>(
                    event->virtual_warp_commands_issued
                        [virtual_warp_group_index]));
          }
        }
        if (virtual_warp_group_index <
            event->virtual_warp_poll_group_closed.size()) {
          event->virtual_warp_poll_group_closed[virtual_warp_group_index] = 1;
        }
      }
    }
  }

  if (batch_poll && event->next_command >= event->total_commands) {
    if (resident_poll_groups) {
      for (size_t virtual_index = 0;
           virtual_index < event->virtual_cq_poll_group_ids.size();
           ++virtual_index) {
        unsigned long long group_id =
            event->virtual_cq_poll_group_ids[virtual_index];
        if (group_id == ~0ULL) continue;
        unsigned long long barrier_cycle = event->dispatch_cycle;
        if (virtual_index < event->virtual_dispatch_cycles.size()) {
          barrier_cycle = event->virtual_dispatch_cycles[virtual_index];
        }
        unsigned long long &barrier =
            m_gids_direct_batch_poll_barrier_cycle[group_id];
        if (barrier_cycle > barrier) {
          barrier = barrier_cycle;
          record_gids_direct_poll_group_barrier(group_id, barrier);
        }
      }
    } else if (virtual_warp_poll_groups) {
      for (size_t group_index = 0;
           group_index < event->virtual_warp_cq_poll_group_ids.size();
           ++group_index) {
        unsigned long long group_id =
            event->virtual_warp_cq_poll_group_ids[group_index];
        if (group_id == ~0ULL) continue;
        unsigned long long barrier_cycle = event->dispatch_cycle;
        unsigned group_first =
            static_cast<unsigned>(group_index) *
            gids_direct_io_virtual_warp_group_size();
        unsigned group_members = 0;
        if (group_first < event->resident_producers) {
          group_members = std::min(
              gids_direct_io_virtual_warp_group_size(),
              event->resident_producers - group_first);
        }
        if (group_members == 0) group_members = 1;
        for (unsigned member = 0; member < group_members; ++member) {
          unsigned member_index = group_first + member;
          if (member_index < event->virtual_dispatch_cycles.size()) {
            barrier_cycle =
                std::max(barrier_cycle,
                         event->virtual_dispatch_cycles[member_index]);
          }
        }
        unsigned long long &barrier =
            m_gids_direct_batch_poll_barrier_cycle[group_id];
        if (barrier_cycle > barrier) {
          barrier = barrier_cycle;
          record_gids_direct_poll_group_barrier(group_id, barrier);
        }
        unsigned long long &group_next =
            m_gids_direct_batch_poll_next_cycle[group_id];
        if (group_next == ~0ULL || group_next < barrier) {
          group_next = barrier;
          wake_gids_direct_poll_group_waiters(group_id, group_next);
        }
        if (group_index < event->virtual_warp_poll_group_closed.size()) {
          event->virtual_warp_poll_group_closed[group_index] = 1;
        }
      }
    } else if (event->cq_poll_group_id != ~0ULL) {
      unsigned long long &barrier =
          m_gids_direct_batch_poll_barrier_cycle[event->cq_poll_group_id];
      if (event->dispatch_cycle > barrier) {
        barrier = event->dispatch_cycle;
        record_gids_direct_poll_group_barrier(event->cq_poll_group_id,
                                              barrier);
      }
    }
  }

  if (batch_poll && !event->pending_commands.empty()) {
    FLUSH_DIRECT_IO_PENDING_COMMANDS(std::max(event->dispatch_cycle, now()));
  }
  #undef FLUSH_DIRECT_IO_PENDING_COMMANDS

  if (event->next_command < event->total_commands &&
      event->inflight_commands >= async_depth) {
    m_gids_direct_io_producer_async_depth_waits++;
    if (!event->dormant_refill_wait && event->inflight_commands > 0) {
      event->dormant_refill_wait = true;
      event->dormant_refill_wait_start = now();
    }
  }

  // Once all logical producers carried by this event have issued their final
  // command, only completion callbacks can change its state.  Keeping the
  // carrier in m_gids_direct_io_producer_events made QP64 revisit every
  // virtual-warp poll-group array on every simulated cycle.  Reuse the same
  // callback-driven dormant path used by async-depth refill waits; the final
  // completion wakes the carrier once so cycle_gids_direct_io_producers() can
  // retire it.
  if (event->next_command >= event->total_commands &&
      event->completed_commands < event->total_commands &&
      event->inflight_commands > 0 && !event->dormant_refill_wait) {
    event->dormant_refill_wait = true;
    event->dormant_refill_wait_start = now();
  }

  if (m_gids_direct_io_early_shader_release && event->req &&
      !event->completion_released) {
    record_gids_stall(event->arrival_cycle, event->dispatch_cycle);
    schedule_completed(event->req, event->dispatch_cycle);
    event->completion_released = true;
  }
  return event->next_command >= event->total_commands &&
         event->completed_commands >= event->total_commands;
}

void gids_backend_t::complete_gids_direct_io_producer_command(
    gids_direct_io_producer_event_t *event, unsigned long long ready_cycle,
    unsigned direct_virtual_index) {
  if (!event) return;
  bool batch_poll = m_gids_direct_io_batch_poll && event->total_commands > 1;
  bool resident_poll_groups =
      batch_poll &&
      (m_gids_direct_io_poll_group_policy == "producer" ||
       m_gids_direct_io_poll_group_policy == "resident");
  bool virtual_warp_poll_groups =
      batch_poll &&
      (m_gids_direct_io_poll_group_policy == "virtual_warp" ||
       m_gids_direct_io_poll_group_policy == "warp_group");
  bool refill_ready = !(resident_poll_groups || virtual_warp_poll_groups);
  unsigned refill_ready_commands = 1;
  if (event->inflight_commands > 0) {
    event->inflight_commands--;
    if (event->ready_queue_resident) {
      assert(m_gids_direct_io_ready_producer_inflight_commands > 0);
      m_gids_direct_io_ready_producer_inflight_commands--;
    }
  }
  if (direct_virtual_index < event->virtual_inflight_commands.size()) {
    if (event->virtual_inflight_commands[direct_virtual_index] > 0) {
      event->virtual_inflight_commands[direct_virtual_index]--;
    }
    unsigned direct_group_index =
        gids_direct_io_virtual_warp_group_index(direct_virtual_index);
    if (direct_group_index < event->virtual_warp_inflight_commands.size() &&
        event->virtual_warp_inflight_commands[direct_group_index] > 0) {
      event->virtual_warp_inflight_commands[direct_group_index]--;
    }
    if (direct_group_index < event->virtual_warp_inflight_commands.size() &&
        event->virtual_warp_inflight_commands[direct_group_index] == 0 &&
        direct_group_index < event->virtual_warp_poll_group_closed.size() &&
        event->virtual_warp_poll_group_closed[direct_group_index]) {
      if (direct_group_index <
          event->virtual_warp_cq_poll_group_ids.size()) {
        unsigned long long group_id =
            event->virtual_warp_cq_poll_group_ids[direct_group_index];
        if (group_id != ~0ULL) {
          close_gids_direct_poll_group(group_id, ready_cycle);
        }
        event->virtual_warp_cq_poll_group_ids[direct_group_index] = ~0ULL;
      }
      if (direct_group_index < event->virtual_warp_commands_issued.size()) {
        refill_ready_commands = std::max(
            1U, event->virtual_warp_commands_issued[direct_group_index]);
      }
      if (direct_group_index < event->virtual_warp_commands_issued.size()) {
        event->virtual_warp_commands_issued[direct_group_index] = 0;
      }
      event->virtual_warp_poll_group_closed[direct_group_index] = 0;
      refill_ready = true;
    }
    if (event->virtual_inflight_commands[direct_virtual_index] == 0 &&
        direct_virtual_index < event->virtual_poll_group_closed.size() &&
        event->virtual_poll_group_closed[direct_virtual_index]) {
      if (direct_virtual_index < event->virtual_cq_poll_group_ids.size()) {
        unsigned long long group_id =
            event->virtual_cq_poll_group_ids[direct_virtual_index];
        if (group_id != ~0ULL) {
          close_gids_direct_poll_group(group_id, ready_cycle);
        }
        event->virtual_cq_poll_group_ids[direct_virtual_index] = ~0ULL;
      }
      if (direct_virtual_index < event->virtual_commands_issued.size()) {
        refill_ready_commands = std::max(
            1U, event->virtual_commands_issued[direct_virtual_index]);
      }
      if (direct_virtual_index < event->virtual_commands_issued.size()) {
        event->virtual_commands_issued[direct_virtual_index] = 0;
      }
      event->virtual_poll_group_closed[direct_virtual_index] = 0;
      if (!virtual_warp_poll_groups) refill_ready = true;
    }
    unsigned commands_per_resident = gids_direct_io_commands_per_producer();
    if (commands_per_resident == 0) commands_per_resident = 1;
    bool issued_all_for_resident =
        direct_virtual_index < event->virtual_total_commands_issued.size() &&
        event->virtual_total_commands_issued[direct_virtual_index] >=
            commands_per_resident;
    bool resident_already_completed =
        direct_virtual_index < event->virtual_resident_completed.size() &&
        event->virtual_resident_completed[direct_virtual_index] != 0;
    if (issued_all_for_resident && !resident_already_completed &&
        event->virtual_inflight_commands[direct_virtual_index] == 0) {
      if (direct_virtual_index >= event->virtual_resident_completed.size()) {
        event->virtual_resident_completed.resize(direct_virtual_index + 1, 0);
      }
      event->virtual_resident_completed[direct_virtual_index] = 1;
      m_gids_direct_io_resident_producers_completed++;
      unsigned long long start_cycle =
          direct_virtual_index < event->virtual_start_cycles.size()
              ? event->virtual_start_cycles[direct_virtual_index]
              : event->arrival_cycle;
      unsigned long long completion_cycles =
          ready_cycle >= start_cycle ? ready_cycle - start_cycle : 0;
      m_gids_direct_io_resident_completion_cycles += completion_cycles;
      m_gids_direct_io_resident_completion_max_cycles =
          std::max(m_gids_direct_io_resident_completion_max_cycles,
                   completion_cycles);
    }
  }
  if (event->completed_commands < event->total_commands) {
    event->completed_commands++;
  }
  if (event->next_command < event->total_commands && refill_ready) {
    if (event->refill_ready_slots == 0 ||
        ready_cycle < event->refill_ready_cycle) {
      event->refill_ready_cycle = ready_cycle;
    }
    event->refill_ready_slots += refill_ready_commands;
  }
  event->dispatch_cycle = std::max(event->dispatch_cycle, ready_cycle);
  if (event->dormant_refill_wait && !event->dormant_resource_wait &&
      !event->dormant_worker_wait && refill_ready) {
    unsigned long long wait_cycles =
        ready_cycle >= event->dormant_refill_wait_start
            ? ready_cycle - event->dormant_refill_wait_start
            : 0;
    m_gids_direct_io_producer_dormant_wakeups++;
    m_gids_direct_io_producer_dormant_wait_cycles += wait_cycles;
    if (m_gids_direct_io_dormant_producers > 0) {
      m_gids_direct_io_dormant_producers--;
    }
    event->dormant_refill_wait = false;
    event->dormant_refill_wait_start = 0;
    enqueue_gids_direct_io_producer(event, true);
    m_gids_direct_io_max_pending_producers =
        std::max<unsigned long long>(m_gids_direct_io_max_pending_producers,
                                     m_gids_direct_io_producer_events.size());
  }
  if (!m_gids_direct_io_early_shader_release && event->req &&
      !event->completion_released &&
      event->completed_commands >= event->total_commands) {
    record_gids_stall(event->arrival_cycle, ready_cycle);
    schedule_completed(event->req, ready_cycle);
    event->completion_released = true;
  }
  if (event->completed_commands >= event->total_commands) {
    if (event->cq_poll_group_id != ~0ULL) {
      close_gids_direct_poll_group(event->cq_poll_group_id, ready_cycle);
      event->cq_poll_group_id = ~0ULL;
    }
    for (size_t i = 0; i < event->virtual_cq_poll_group_ids.size(); ++i) {
      unsigned long long group_id = event->virtual_cq_poll_group_ids[i];
      if (group_id == ~0ULL) continue;
      close_gids_direct_poll_group(group_id, ready_cycle);
      event->virtual_cq_poll_group_ids[i] = ~0ULL;
    }
    for (size_t i = 0; i < event->virtual_warp_cq_poll_group_ids.size(); ++i) {
      unsigned long long group_id = event->virtual_warp_cq_poll_group_ids[i];
      if (group_id == ~0ULL) continue;
      close_gids_direct_poll_group(group_id, ready_cycle);
      event->virtual_warp_cq_poll_group_ids[i] = ~0ULL;
    }
  }
}

bool gids_backend_t::issue_gids_dirty_read_after_writeback(
    gids_dirty_read_issue_event_t *event) {
  if (!event) return true;
  if (event->ready_cycle > now()) return false;
  // The fill read behind a dirty victim's write-back: event->queue_id is the
  // page-derived queue; GIDS_BAM_CTRL_ROUND_ROBIN re-maps it from a peek of
  // the ctrl_counter on every attempt (the fetch_add is in
  // apply_gids_bam_ctrl_counter, once the issue commits).
  unsigned queue_id = event->queue_id;
  if (m_gids_bam_ctrl_round_robin) {
    queue_id = gids_bam_ctrl_round_robin_queue(
        queue_id, m_gids_global_cache->ctrl_counter_next, event->poll_owner);
  }
  bool storage_queue_full = gids_storage_queue_full(queue_id);
  gids_bam_queue_status_t bam_status;
  bool bam_queue_full = gids_bam_queue_full(queue_id, true, &bam_status);
  bool worker_queue_full = gids_swarmio_worker_queue_full(queue_id);
  bool sq_only_full = bam_queue_full && bam_status.sq_full &&
                      !bam_status.cq_full && !bam_status.cid_full &&
                      !bam_status.invalid;
  bool bam_queue_blocks_issue = bam_queue_full && !sq_only_full;
  if (storage_queue_full || bam_queue_blocks_issue || worker_queue_full) {
    m_gids_backend_full++;
    m_gids_queue_full++;
    if (worker_queue_full) m_gids_swarmio_worker_queue_full++;
    unsigned long long wait_ready = now() + 1;
    if (bam_queue_blocks_issue) {
      wait_ready = schedule_gids_bam_queue_resource_wait_ready(
          now(), queue_id, event->retry_sleep_cycles, event->poll_owner,
          bam_status);
    }
    event->ready_cycle = std::max(wait_ready, now() + 1);
    unsigned long long sleep_cycles =
        event->retry_sleep_cycles == 0 ? 8 : event->retry_sleep_cycles;
    event->retry_sleep_cycles =
        std::min<unsigned long long>(sleep_cycles * 2, 256);
    return false;
  }

  unsigned long long dispatch_cycle = std::max(event->ready_cycle, now());
  unsigned worker_id = gids_swarmio_worker_for_queue(queue_id);
  gids_control_capture_cursor_t control_begin =
      begin_gids_control_dependency_capture();
  // BaM picks the controller after find_slot's eviction, i.e. here.
  dispatch_cycle = apply_gids_bam_ctrl_counter(
      dispatch_cycle, event->storage_page, queue_id, event->poll_owner);
  unsigned cid_id = ~0U;
  dispatch_cycle =
      apply_gids_bam_cid_allocate(queue_id, dispatch_cycle, event->poll_owner,
                                  &cid_id);
  dispatch_cycle = apply_gids_bam_nvm_command_build(
      queue_id, event->slot, dispatch_cycle, false, true, event->poll_owner);
  std::vector<gids_control_event_t *> control_deps =
      finish_gids_control_dependency_capture(control_begin);
  apply_gids_bam_read_io_count(dispatch_cycle, event->storage_page, queue_id,
                               event->poll_owner);
  enqueue_gids_storage_issue(dispatch_cycle, event->arrival_cycle, NULL,
                             event->storage_page, m_gids_cache_page_size,
                             queue_id, worker_id, event->slot, false,
                             false, ~0ULL, control_deps, false, 0, 0, 0,
                             0, false, false, event->poll_owner, true, true,
                             0, ~0ULL, NULL, 0, false, ~0U, cid_id);
  return true;
}

void gids_backend_t::enqueue_gids_fill_commit(
    const gids_fill_event_t &fill, bool release_cid,
    const std::vector<gids_control_event_t *> &dependencies) {
  gids_fill_commit_event_t *event = new gids_fill_commit_event_t();
  event->fill = fill;
  event->release_cid = release_cid;
  event->control_dependencies = dependencies;
  if (event->control_dependencies.empty() && finish_gids_fill_commit(event)) {
    delete event;
    return;
  }
  m_gids_fill_commit_events.push_back(event);
}

bool gids_backend_t::finish_gids_fill_commit(gids_fill_commit_event_t *event) {
  unsigned long long dependency_ready = event->fill.ready_cycle;
  if (!gids_control_dependencies_ready(event->control_dependencies,
                                       &dependency_ready)) {
    return false;
  }
  release_gids_control_dependencies(&event->control_dependencies);
  m_gids_storage_read_completions++;
  release_gids_storage(event->fill.queue_id, event->fill.worker_id);
  event->fill.ready_cycle = std::max(event->fill.ready_cycle, dependency_ready);
  record_gids_storage_completion_cycle(event->fill.ready_cycle, false);
  if (m_gids_dma_before_cq) {
    auto ready = m_gids_dma_visibility_ready.find(event->fill.dma_visibility_token);
    assert(ready != m_gids_dma_visibility_ready.end() && ready->second != 0);
    assert(ready->second <= event->fill.ready_cycle);
    m_gids_dma_visibility_ready.erase(ready);
    ++m_gids_dma_visibility_published;
    finish_gids_fill(event->fill);
  } else {
    schedule_gids_dram_cache_fill(event->fill, event->fill.ready_cycle);
  }
  (void)event->release_cid;
  return true;
}

void gids_backend_t::record_gids_storage_completion_cycle(
    unsigned long long cycle, bool direct_io_completion) {
  if (m_gids_storage_first_completion_cycle == 0 ||
      cycle < m_gids_storage_first_completion_cycle) {
    m_gids_storage_first_completion_cycle = cycle;
  }
  if (cycle > m_gids_storage_last_completion_cycle) {
    m_gids_storage_last_completion_cycle = cycle;
  }
  if (direct_io_completion) {
    if (m_gids_direct_io_first_completion_cycle == 0 ||
        cycle < m_gids_direct_io_first_completion_cycle) {
      m_gids_direct_io_first_completion_cycle = cycle;
    }
    if (cycle > m_gids_direct_io_last_completion_cycle) {
      m_gids_direct_io_last_completion_cycle = cycle;
    }
  }
}

void gids_backend_t::enqueue_gids_storage_write_completion(
    unsigned long long arrival_cycle, unsigned long long ready_cycle,
    mem_fetch *request, unsigned long long storage_page, unsigned queue_id,
    unsigned worker_id, bool release_cid, bool is_write,
    const std::vector<gids_control_event_t *> &dependencies,
    bool enqueue_dirty_read_after_writeback,
    unsigned long long dirty_read_arrival_cycle,
    unsigned long long dirty_read_storage_page, unsigned dirty_read_queue_id,
    unsigned dirty_read_slot, mem_fetch *poll_owner,
    gids_direct_io_producer_event_t *direct_producer,
    unsigned long long virtual_warp_key, unsigned direct_virtual_index,
    unsigned cid_id, unsigned flush_slot) {
  gids_storage_write_completion_event_t *event =
      new gids_storage_write_completion_event_t();
  event->flush_slot = flush_slot;
  assert(m_gids_next_dependency_event_sequence != ~0ULL);
  event->creation_sequence = ++m_gids_next_dependency_event_sequence;
  event->arrival_cycle = arrival_cycle;
  event->ready_cycle = ready_cycle;
  event->req = request;
  event->poll_owner = poll_owner;
  event->storage_page = storage_page;
  event->queue_id = queue_id;
  event->worker_id = worker_id;
  event->release_cid = release_cid;
  event->cid_id = cid_id;
  event->is_write = is_write;
  event->direct_producer = direct_producer;
  event->direct_virtual_index = direct_virtual_index;
  event->virtual_warp_key = virtual_warp_key;
  event->control_dependencies = dependencies;
  event->enqueue_dirty_read_after_writeback =
      enqueue_dirty_read_after_writeback;
  event->dirty_read_arrival_cycle = dirty_read_arrival_cycle;
  event->dirty_read_storage_page = dirty_read_storage_page;
  event->dirty_read_queue_id = dirty_read_queue_id;
  event->dirty_read_slot = dirty_read_slot;
  if (event->control_dependencies.empty() &&
      finish_gids_storage_write_completion(event)) {
    delete event;
    return;
  }
  m_gids_storage_write_completion_events.push_back(event);
  std::list<gids_storage_write_completion_event_t *>::iterator inserted =
      m_gids_storage_write_completion_events.end();
  --inserted;
  m_gids_storage_write_completion_iters[event] = inserted;
  register_gids_storage_write_completion_waiters(event);
  if (event->pending_dependencies == 0 &&
      (m_gids_storage_write_completion_next_scan_cycle == 0 ||
       event->ready_cycle < m_gids_storage_write_completion_next_scan_cycle)) {
    m_gids_storage_write_completion_next_scan_cycle = event->ready_cycle;
  }
}

bool gids_backend_t::finish_gids_storage_write_completion(
    gids_storage_write_completion_event_t *event) {
  unsigned long long dependency_ready = event->ready_cycle;
  if (!gids_control_dependencies_ready(event->control_dependencies,
                                       &dependency_ready)) {
    return false;
  }
  dependency_ready = std::max(dependency_ready, event->ready_cycle);
  release_gids_control_dependencies(&event->control_dependencies);
  if (event->is_write) {
    m_gids_storage_writeback_completions++;
  } else {
    m_gids_storage_read_completions++;
  }
  release_gids_storage(event->queue_id, event->worker_id);
  if (m_gids_direct_io_mode) {
    m_gids_direct_io_completions++;
    record_gids_storage_completion_cycle(dependency_ready, true);
    complete_gids_direct_io_producer_command(event->direct_producer,
                                             dependency_ready,
                                             event->direct_virtual_index);
  } else {
    record_gids_storage_completion_cycle(dependency_ready, false);
  }
  if (event->req) {
    if (!m_gids_direct_io_mode) {
      bool cache_slot_replay_completion =
          !(event->is_write && !m_gids_write_allocate);
      std::vector<gids_control_event_t *> release_dependencies;
      schedule_gids_bam_group_refcount_release_ready(
          dependency_ready, event->storage_page, event->queue_id, event->req,
          &release_dependencies, ~0U);
      enqueue_gids_replay_completion(event->arrival_cycle, dependency_ready,
                                     event->req, release_dependencies,
                                     cache_slot_replay_completion);
    } else {
      record_gids_stall(event->arrival_cycle, dependency_ready);
      schedule_completed(event->req, dependency_ready);
    }
  }
  if (event->flush_slot != ~0U) {
    // gidsSimStorageFlush: the page is on the SSD now; the slot stays
    // resident and clean (BaM's flush leaves the page cached, not evicted).
    std::vector<gids_cache_entry_t> &cache = gids_cache_state();
    if (event->flush_slot < cache.size()) {
      gids_cache_entry_t &entry = cache[event->flush_slot];
      if (entry.state == GIDS_PAGE_DIRTY &&
          entry.storage_page == event->storage_page) {
        set_gids_page_state(&entry, GIDS_PAGE_VALID);
      }
    }
    ++m_gids_flush_writebacks_completed;
  }
  if (event->enqueue_dirty_read_after_writeback) {
    gids_dirty_read_issue_event_t *read_event =
        new gids_dirty_read_issue_event_t();
    read_event->ready_cycle = dependency_ready;
    read_event->arrival_cycle = event->dirty_read_arrival_cycle;
    read_event->storage_page = event->dirty_read_storage_page;
    read_event->queue_id = event->dirty_read_queue_id;
    read_event->slot = event->dirty_read_slot;
    read_event->poll_owner = event->poll_owner;
    m_gids_dirty_read_issue_events.push_back(read_event);
  }
  (void)event->release_cid;
  return true;
}

void gids_backend_t::enqueue_gids_replay_completion(
    unsigned long long arrival_cycle, unsigned long long ready_cycle,
    mem_fetch *request,
    const std::vector<gids_control_event_t *> &dependencies,
    bool cache_slot_replay_completion) {
  gids_replay_completion_event_t *event =
      new gids_replay_completion_event_t(arrival_cycle, ready_cycle, request);
  event->cache_slot_replay_completion = cache_slot_replay_completion;
  event->control_dependencies = dependencies;
  if (event->control_dependencies.empty() &&
      finish_gids_replay_completion(event)) {
    delete event;
    return;
  }
  m_gids_replay_completion_events.push_back(event);
}

bool gids_backend_t::finish_gids_replay_completion(
    gids_replay_completion_event_t *event) {
  if (!event) return true;
  unsigned long long dependency_ready = event->ready_cycle;
  if (!gids_control_dependencies_ready(event->control_dependencies,
                                       &dependency_ready)) {
    return false;
  }
  dependency_ready = std::max(dependency_ready, event->ready_cycle);
  release_gids_control_dependencies(&event->control_dependencies);
  if (event->req) {
    if (complete_gids_replay_chunk(event->req, dependency_ready,
                                   event->cache_slot_replay_completion)) {
      record_gids_stall(event->arrival_cycle, dependency_ready);
      schedule_completed(event->req, dependency_ready);
    }
  }
  return true;
}

void gids_backend_t::push_gids(mem_fetch *data) {
  unsigned long long current_cycle = now();
  unsigned long long request_bytes = gids_request_bytes(data);
  unsigned long long storage_page = 0;
  unsigned long long page_offset = 0;
  bool ok = gids_request_storage_mapping(data, &storage_page, &page_offset);
  assert(ok);
  (void)ok;
  if (!data->has_gids_storage_page() ||
      !data->has_gids_storage_page_offset()) {
    data->set_gids_storage_mapping(storage_page, page_offset);
  }

  bool writeback = data->get_access_type() == L1_WRBK_ACC ||
                   data->get_access_type() == L2_WRBK_ACC;
  bool is_write = data->get_is_write() || writeback;

  m_gids_accesses++;
  if (writeback) {
    m_gids_writebacks++;
  } else if (is_write) {
    m_gids_writes++;
  } else {
    m_gids_reads++;
  }

  std::vector<gids_request_chunk_t> chunks = gids_request_chunks(data);
  if (chunks.empty()) return;
  bool cross_page_request = chunks.size() > 1;
  if (!m_gids_direct_io_mode && cross_page_request) {
    m_gids_cross_page_requests++;
    m_gids_cross_page_bytes += request_bytes;
  }

  unsigned queue_id = m_gids_direct_io_mode
                          ? gids_direct_io_queue_for_request_peek(data,
                                                                  storage_page)
                          : chunks.front().queue_id;
  // Per-queue histogram of the queues requests were mapped to (one entry per
  // chunk in cache mode, one per request in direct mode); the storage-issue
  // histogram below only sees misses.
  if (m_gids_direct_io_mode) {
    if (queue_id < m_gids_queue_requests_by_queue.size()) {
      m_gids_queue_requests_by_queue[queue_id]++;
    }
  } else {
    for (size_t i = 0; i < chunks.size(); ++i) {
      if (chunks[i].queue_id < m_gids_queue_requests_by_queue.size()) {
        m_gids_queue_requests_by_queue[chunks[i].queue_id]++;
      }
    }
  }
  // GIDS_BAM_PROBE_GROUPING=warp_page: a chunk whose warp instruction already
  // opened a group on its page follows that group's probe sequence; the
  // page match too was the leader's, so a request made only of followers
  // skips MATCH_PAGE.  Requests without an instruction (L2 write-backs) and
  // the direct raw path stay per sector.
  const unsigned long long group_inst_uid =
      (m_gids_bam_probe_group_warp_page && !m_gids_direct_io_mode)
          ? gids_bam_probe_group_inst_uid(data)
          : 0;
  std::vector<bool> chunk_follows(chunks.size(), false);
  bool all_chunks_follow = group_inst_uid != 0;
  for (size_t i = 0; group_inst_uid != 0 && i < chunks.size(); ++i) {
    chunk_follows[i] =
        find_gids_bam_probe_group(group_inst_uid, chunks[i].storage_page) !=
        NULL;
    if (!chunk_follows[i]) all_chunks_follow = false;
  }
  unsigned long long gids_op_ready = begin_gids_transaction(
      data, current_cycle, storage_page, queue_id, is_write,
      m_gids_direct_io_mode,
      m_gids_direct_io_mode ? 0 : chunks.size(), all_chunks_follow);
  if (m_gids_direct_io_mode) {
    push_gids_direct_io(data, current_cycle, gids_op_ready, storage_page,
                        queue_id, is_write);
    return;
  }

  for (size_t i = 0; i < chunks.size(); ++i) {
    const gids_request_chunk_t &chunk = chunks[i];
    m_gids_cache_probes++;

    // Follower: the group found above must still exist (a group retires
    // only once closed and drained, which cannot happen inside this call,
    // but the lookup is not trusted blindly); a vanished group makes the
    // chunk a leader instead of dereferencing NULL.
    gids_bam_probe_group_t *group =
        chunk_follows[i]
            ? find_gids_bam_probe_group(group_inst_uid, chunk.storage_page)
            : NULL;
    if (chunk_follows[i] && group == NULL) chunk_follows[i] = false;
    if (group) {
      // Follower: no probe events of its own; its functional lookup, replay
      // and completion start at the group's probe-ready cycle.
      join_gids_bam_probe_group(group, current_cycle);
      if (gids_control_uses_native()) {
        gids_probe_event_t *event = new gids_probe_event_t(
            current_cycle, data, chunk.storage_page, chunk.queue_id,
            is_write, writeback, chunk.page_offset, chunk.bytes, NULL, NULL);
        event->pre_acquired_slot =
            try_acquire_gids_probe_ref(chunk.storage_page);
        event->group_inst_uid = group_inst_uid;
        event->group_wait = true;
        m_gids_probe_events.push_back(event);
        continue;
      }
      unsigned long long group_ready =
          std::max(current_cycle, group->probe_ready_cycle);
      if (group_ready > current_cycle) {
        m_gids_bam_probe_group_follower_wait_cycles +=
            group_ready - current_cycle;
      }
      if (!process_gids_cache_probe(
              data, current_cycle, group_ready, chunk.storage_page,
              chunk.queue_id, is_write, writeback, chunk.page_offset,
              chunk.bytes, NULL, NULL, 8)) {
        gids_probe_event_t *event = new gids_probe_event_t(
            current_cycle, data, chunk.storage_page, chunk.queue_id,
            is_write, writeback, chunk.page_offset, chunk.bytes, NULL, NULL);
        unsigned long long sleep_cycles = event->cache_retry_sleep_cycles;
        event->next_probe_cycle = std::max(
            next_gids_cache_slot_retry_cycle(), current_cycle + sleep_cycles);
        event->cache_retry_sleep_cycles =
            std::min<unsigned long long>(sleep_cycles * 2, 256);
        m_gids_probe_events.push_back(event);
      }
      continue;
    }

    // Leader (every sector under GIDS_BAM_PROBE_GROUPING=sector).  With
    // GIDS_BAM_PAGE_PIN=1 a page the warp still pins skips the probe events
    // (bam_ptr's range check only); a pin on another page is released first.
    group = group_inst_uid != 0
                ? create_gids_bam_probe_group(data, group_inst_uid,
                                              chunk.storage_page, current_cycle)
                : NULL;
    const bool pin_hit = apply_gids_bam_page_pin(
        gids_op_ready, data, chunk.storage_page, chunk.queue_id, group);

    if (gids_control_uses_native()) {
      gids_probe_event_t *event = new gids_probe_event_t(
          current_cycle, data, chunk.storage_page, chunk.queue_id, is_write,
          writeback, chunk.page_offset, chunk.bytes, NULL, NULL);
      event->pre_acquired_slot =
          try_acquire_gids_probe_ref(chunk.storage_page);
      event->pin_hit = pin_hit;
      if (!pin_hit) {
        schedule_gids_bam_cache_probe_ready(
            gids_op_ready, data, chunk.storage_page, chunk.queue_id, is_write,
            &event->control_dependencies, group);
      }
      if (group) {
        event->group_inst_uid = group_inst_uid;
        event->group_leader = true;
      }
      m_gids_probe_events.push_back(event);
      continue;
    }

    unsigned long long metadata_ready =
        pin_hit ? gids_op_ready
                : schedule_gids_bam_cache_probe_ready(
                      gids_op_ready, data, chunk.storage_page, chunk.queue_id,
                      is_write, NULL, group);
    if (group) {
      group->probe_ready = true;
      group->probe_ready_cycle = metadata_ready;
    }
    if (!process_gids_cache_probe(
            data, current_cycle, metadata_ready, chunk.storage_page,
            chunk.queue_id, is_write, writeback, chunk.page_offset,
            chunk.bytes, NULL, NULL, 8, pin_hit)) {
      gids_probe_event_t *event = new gids_probe_event_t(
          current_cycle, data, chunk.storage_page, chunk.queue_id, is_write,
          writeback, chunk.page_offset, chunk.bytes, NULL, NULL);
      event->pin_hit = pin_hit;
      unsigned long long sleep_cycles = event->cache_retry_sleep_cycles;
      event->next_probe_cycle = std::max(
          next_gids_cache_slot_retry_cycle(), current_cycle + sleep_cycles);
      event->cache_retry_sleep_cycles =
          std::min<unsigned long long>(sleep_cycles * 2, 256);
      m_gids_probe_events.push_back(event);
    }
  }
}

void gids_backend_t::push_gids_direct_io(mem_fetch *data,
                                         unsigned long long arrival_cycle,
                                         unsigned long long dispatch_cycle,
                                         unsigned long long storage_page,
                                         unsigned queue_id, bool is_write) {
  unsigned worker_id = gids_swarmio_worker_for_queue(queue_id);
  unsigned producer_commands = gids_direct_io_commands_per_producer();
  unsigned active_lanes = 1;
  if (data) {
    active_lanes =
        static_cast<unsigned>(data->get_access_warp_mask().count());
    if (active_lanes == 0) active_lanes = 1;
  }
  m_gids_direct_io_active_lanes += active_lanes;
  m_gids_direct_io_max_active_lanes =
      std::max<unsigned long long>(m_gids_direct_io_max_active_lanes,
                                   active_lanes);
  unsigned long long request_bytes = gids_storage_bytes_for_request(data);
  unsigned resident_producers =
      gids_direct_io_producer_residency(active_lanes);
  unsigned long long total_commands =
      static_cast<unsigned long long>(producer_commands) * resident_producers;
  if (total_commands > ~0U) total_commands = ~0U;
  gids_direct_io_producer_event_t *producer =
      new gids_direct_io_producer_event_t();
  producer->arrival_cycle = arrival_cycle;
  producer->dispatch_cycle = dispatch_cycle;
  producer->req = data;
  producer->storage_page = storage_page;
  producer->bytes = request_bytes;
  producer->queue_id = queue_id;
  producer->worker_id = worker_id;
  producer->resident_producers = resident_producers;
  producer->next_command = 0;
  producer->total_commands = static_cast<unsigned>(total_commands);
  producer->is_write = is_write;
  producer->virtual_dispatch_cycles.assign(resident_producers, dispatch_cycle);
  producer->virtual_start_cycles.assign(resident_producers, arrival_cycle);
  producer->virtual_cq_poll_group_ids.assign(resident_producers, ~0ULL);
  producer->virtual_commands_issued.assign(resident_producers, 0);
  producer->virtual_total_commands_issued.assign(resident_producers, 0);
  producer->virtual_inflight_commands.assign(resident_producers, 0);
  producer->virtual_poll_group_closed.assign(resident_producers, 0);
  producer->virtual_resident_completed.assign(resident_producers, 0);
  unsigned virtual_warp_group_size = gids_direct_io_virtual_warp_group_size();
  unsigned virtual_warp_group_count =
      (resident_producers + virtual_warp_group_size - 1) /
      virtual_warp_group_size;
  if (virtual_warp_group_count == 0) virtual_warp_group_count = 1;
  producer->virtual_queue_ids.assign(virtual_warp_group_count, ~0U);
  producer->virtual_worker_ids.assign(virtual_warp_group_count, ~0U);
  producer->virtual_warp_cq_poll_group_ids.assign(virtual_warp_group_count,
                                                  ~0ULL);
  producer->virtual_warp_commands_issued.assign(virtual_warp_group_count, 0);
  producer->virtual_warp_inflight_commands.assign(virtual_warp_group_count, 0);
  producer->virtual_warp_poll_group_closed.assign(virtual_warp_group_count, 0);
  m_gids_direct_io_producers_started++;
  m_gids_direct_io_logical_producers_started += resident_producers;
  m_gids_direct_io_max_producer_residency =
      std::max<unsigned long long>(m_gids_direct_io_max_producer_residency,
                                   resident_producers);
  m_gids_direct_io_producer_commands_configured += producer->total_commands;

  if (issue_gids_direct_io_producer(producer)) {
    delete producer;
  } else if (producer->dormant_refill_wait) {
    // Initial issue can encounter a full SQ/CQ/CID or SwarmIO worker before
    // the carrier has ever joined the runnable deque.  The dependency waiter
    // owns it until the corresponding release edge wakes it; keeping a second
    // runnable reference here duplicates the same producer and lets the wake
    // path enqueue it twice.  Match cycle_gids_direct_io_producers(), which
    // removes a newly parked carrier from the runnable deque immediately.
    m_gids_direct_io_producer_dormant_wait_events++;
    m_gids_direct_io_dormant_producers++;
    m_gids_direct_io_max_dormant_producers =
        std::max<unsigned long long>(m_gids_direct_io_max_dormant_producers,
                                     m_gids_direct_io_dormant_producers);
  } else {
    enqueue_gids_direct_io_producer(producer, false);
    m_gids_direct_io_max_pending_producers =
        std::max<unsigned long long>(m_gids_direct_io_max_pending_producers,
                                     m_gids_direct_io_producer_events.size());
  }
}

bool gids_backend_t::process_gids_cache_probe(
    mem_fetch *data, unsigned long long arrival_cycle,
    unsigned long long metadata_ready, unsigned long long storage_page,
    unsigned queue_id, bool is_write, bool writeback,
    unsigned long long page_offset, unsigned long long request_bytes,
    unsigned *pre_acquired_slot, unsigned long long *retry_cycle,
    unsigned long long queue_retry_sleep_cycles, bool pin_hit) {
  (void)writeback;
  unsigned pre_slot = pre_acquired_slot ? *pre_acquired_slot : ~0U;
  std::vector<gids_cache_entry_t> &cache = gids_cache_state();
  std::map<unsigned long long, unsigned> &tag_to_slot =
      gids_tag_to_slot_state();
  std::map<unsigned long long, unsigned>::iterator found =
      tag_to_slot.find(storage_page);
  if (found != tag_to_slot.end()) {
    if (found->second >= cache.size() ||
        cache[found->second].storage_page != storage_page) {
      tag_to_slot.erase(found);
      found = tag_to_slot.end();
    }
  }
  if (found != tag_to_slot.end()) {
    gids_cache_entry_t &entry = cache[found->second];
    if (entry.state == GIDS_PAGE_VALID || entry.state == GIDS_PAGE_DIRTY) {
      bool ref_already_acquired = pre_slot == found->second;
      if (pre_slot != ~0U && !ref_already_acquired) {
        release_gids_page_ref(pre_slot);
        if (pre_acquired_slot) *pre_acquired_slot = ~0U;
      }
      m_gids_hits++;
      entry.last_touch_cycle = metadata_ready;
      entry.page_ticket = next_gids_page_ticket();
      entry.referenced = true;
      if (is_write) set_gids_page_state(&entry, GIDS_PAGE_DIRTY);
      if (m_gids_bam_stat_atomics &&
          claim_gids_bam_stat_outcome(data, storage_page)) {
        // BaM acquire_page V_NB (page_cache.h:1194): `hit_cnt.fetch_add(
        // count)` after the offset read, before the data access; return
        // unused.  Once per group: the first member to resolve claimed it
        // above, the others book nothing (stat_atomic_skipped_follower).
        // Not for an access the warp's pin served (the leader's pin hit, or
        // a member of a group whose leader hit it): bam_ptr::operator[]
        // never enters acquire_page for a pinned index
        // (page_cache.h:459-467), so BaM increments nothing.
        bool served_by_pin = pin_hit;
        if (!served_by_pin && m_gids_bam_page_pin &&
            m_gids_bam_probe_group_warp_page) {
          const gids_bam_probe_group_t *group = find_gids_bam_probe_group(
              gids_bam_probe_group_inst_uid(data), storage_page);
          served_by_pin = group != NULL && group->pin_hit;
        }
        if (served_by_pin) {
          m_gids_bam_stat_atomic_skipped_pinned++;
        } else {
          schedule_gids_bam_stat_atomic_ready(metadata_ready,
                                              GIDS_BAM_STAT_HIT_CNT,
                                              storage_page, queue_id, data);
        }
      }
      unsigned long long dispatch_cycle = metadata_ready;
      if (!gids_dram_cache_uses_native()) {
        dispatch_cycle += m_gids_hit_latency;
        m_gids_hit_latency_cycles += m_gids_hit_latency;
      }
      schedule_gids_dram_cache_hit(data, arrival_cycle, dispatch_cycle,
                                   storage_page, page_offset, request_bytes,
                                   is_write, ref_already_acquired);
      if (ref_already_acquired && pre_acquired_slot) {
        *pre_acquired_slot = ~0U;
      }
      return true;
    }

    if (pre_slot != ~0U) {
      release_gids_page_ref(pre_slot);
      if (pre_acquired_slot) *pre_acquired_slot = ~0U;
    }
    assert(entry.state == GIDS_PAGE_BUSY);
    m_gids_busy_waits++;
    unsigned long long busy_wait_cycles =
        gids_control_uses_native() ? 0 : m_gids_busy_wait_latency;
    m_gids_busy_wait_cycles += busy_wait_cycles;
    entry.pending_dirty = entry.pending_dirty || is_write;
    // GIDS_BAM_STAT_ATOMICS=1: the waiter that sees VALID leaves
    // acquire_page through the V_NB case (`hit_cnt.fetch_add(count)`,
    // page_cache.h:1194) -- once per group, so only the member that claims
    // the group's outcome here books it at its visibility.
    const bool stat_hit = claim_gids_bam_stat_outcome(data, storage_page);
    if (m_gids_busy_poll_repeat) {
      register_gids_bam_busy_poller(&entry, found->second, arrival_cycle,
                                    metadata_ready, storage_page, queue_id,
                                    data, is_write, page_offset,
                                    request_bytes, busy_wait_cycles,
                                    stat_hit);
    } else {
      metadata_ready =
          schedule_gids_bam_busy_poll_ready(metadata_ready, storage_page,
                                            queue_id, data);
      entry.waiters.push_back(gids_waiter_t(
          arrival_cycle, metadata_ready + busy_wait_cycles, data, is_write,
          page_offset, request_bytes, this));
      entry.waiters.back().stat_hit = stat_hit;
    }
    m_gids_max_waiters_per_page =
        std::max<unsigned long long>(m_gids_max_waiters_per_page,
                                     static_cast<unsigned long long>(
                                         entry.waiters.size() +
                                         entry.busy_pollers.size()));
    return true;
  }

  if (pre_slot != ~0U) {
    release_gids_page_ref(pre_slot);
    if (pre_acquired_slot) *pre_acquired_slot = ~0U;
  }

  if (is_write && !m_gids_write_allocate) {
    bool storage_queue_full = gids_storage_queue_full(queue_id);
    gids_bam_queue_status_t bam_status;
    bool bam_queue_full = gids_bam_queue_full(queue_id, true, &bam_status);
    bool worker_queue_full = gids_swarmio_worker_queue_full(queue_id);
    bool sq_only_full = bam_queue_full && bam_status.sq_full &&
                        !bam_status.cq_full && !bam_status.cid_full &&
                        !bam_status.invalid;
    bool bam_queue_blocks_issue = bam_queue_full && !sq_only_full;
    if (storage_queue_full || bam_queue_blocks_issue || worker_queue_full) {
      m_gids_backend_full++;
      m_gids_queue_full++;
      unsigned long long wait_ready = metadata_ready;
      if (bam_queue_blocks_issue) {
        wait_ready = schedule_gids_bam_queue_resource_wait_ready(
            metadata_ready, queue_id, queue_retry_sleep_cycles, data,
            bam_status);
      }
      if (retry_cycle) *retry_cycle = std::max(now() + 1, wait_ready);
      return false;
    }
    unsigned long long miss_issue_cycles =
        gids_control_uses_native() ? 0 : m_gids_miss_issue_latency;
    unsigned long long dispatch_cycle = metadata_ready + miss_issue_cycles;
    unsigned worker_id = gids_swarmio_worker_for_queue(queue_id);
    gids_control_capture_cursor_t control_begin =
        begin_gids_control_dependency_capture();
    unsigned cid_id = ~0U;
    dispatch_cycle =
        apply_gids_bam_cid_allocate(queue_id, dispatch_cycle, data, &cid_id);
    dispatch_cycle =
        apply_gids_bam_nvm_command_build(queue_id, 0, dispatch_cycle, true,
                                         true, data);
    std::vector<gids_control_event_t *> control_deps =
        finish_gids_control_dependency_capture(control_begin);
    m_gids_misses++;
    m_gids_miss_issue_cycles += miss_issue_cycles;
    m_gids_storage_writeback_requests++;
    enqueue_gids_storage_issue(dispatch_cycle, arrival_cycle, data,
                               storage_page, request_bytes, queue_id,
                               worker_id, 0, true, true, ~0ULL,
                               control_deps, false, 0, 0, 0, 0, false, false,
                               data, true, true, 0, ~0ULL, NULL, 0, false,
                               ~0U, cid_id);
    return true;
  }

  // GIDS_BAM_CTRL_ROUND_ROBIN=1: the fill's SSD comes from the ctrl_counter
  // (BaM page_cache.h:1152), not from the page.  The ticket is only peeked
  // here so a retried probe (queue full, no slot, victim queue full) does not
  // advance it; the fetch_add happens once, at the miss commit below.  A
  // dirty victim's write-back keeps the page-derived queue (BaM evicts inside
  // find_slot, before this choice) and the fill read that follows it makes
  // its own choice in issue_gids_dirty_read_after_writeback.
  const unsigned page_queue_id = queue_id;
  if (m_gids_bam_ctrl_round_robin) {
    queue_id = gids_bam_ctrl_round_robin_queue(
        queue_id, m_gids_global_cache->ctrl_counter_next, data);
  }

  bool storage_queue_full = gids_storage_queue_full(queue_id);
  gids_bam_queue_status_t bam_status;
  bool bam_queue_full = gids_bam_queue_full(queue_id, true, &bam_status);
  bool worker_queue_full = gids_swarmio_worker_queue_full(queue_id);
  bool sq_only_full = bam_queue_full && bam_status.sq_full &&
                      !bam_status.cq_full && !bam_status.cid_full &&
                      !bam_status.invalid;
  bool bam_queue_blocks_issue = bam_queue_full && !sq_only_full;
  if (storage_queue_full || bam_queue_blocks_issue || worker_queue_full) {
    m_gids_backend_full++;
    m_gids_queue_full++;
    unsigned long long wait_ready = metadata_ready;
    if (bam_queue_blocks_issue) {
      wait_ready = schedule_gids_bam_queue_resource_wait_ready(
          metadata_ready, queue_id, queue_retry_sleep_cycles, data,
          bam_status);
    }
    if (retry_cycle) *retry_cycle = std::max(now() + 1, wait_ready);
    return false;
  }

  unsigned slot = 0;
  bool dirty_victim = false;
  unsigned long long victim_page = 0;
  unsigned long long replacement_scans_before = m_gids_replacement_scans;
  unsigned long long slot_attempts_before = m_gids_bam_slot_lock_attempts;
  unsigned long long slot_failures_before = m_gids_bam_slot_lock_failures;
  if (!select_gids_slot(storage_page, &slot, &dirty_victim, &victim_page)) {
    if (cache.empty()) {
      m_gids_backend_full++;
      m_gids_cache_full++;
    }
    if (retry_cycle) *retry_cycle = next_gids_cache_slot_retry_cycle();
    return false;
  }
  unsigned long long replacement_scans =
      m_gids_replacement_scans - replacement_scans_before;
  unsigned long long slot_attempts =
      m_gids_bam_slot_lock_attempts - slot_attempts_before;
  unsigned long long slot_failures =
      m_gids_bam_slot_lock_failures - slot_failures_before;
  metadata_ready = schedule_gids_bam_replacement_ready(
      metadata_ready, queue_id, slot_attempts, slot_failures,
      replacement_scans, dirty_victim, data, slot);

  unsigned victim_queue_id = queue_id;

  if (dirty_victim) {
    // The requester that evicts the victim issues its write-back, so under
    // bam_smid the victim's queue follows that warp's SM (BaM
    // page_cache.h:610/617), on the SSD that holds the victim page.
    victim_queue_id = gids_queue_for_page(victim_page, data);
    bool victim_storage_queue_full = gids_storage_queue_full(victim_queue_id);
    gids_bam_queue_status_t victim_bam_status;
    bool victim_bam_queue_full =
        gids_bam_queue_full(victim_queue_id, true, &victim_bam_status);
    bool victim_worker_queue_full =
        gids_swarmio_worker_queue_full(victim_queue_id);
    bool victim_sq_only_full = victim_bam_queue_full &&
                               victim_bam_status.sq_full &&
                               !victim_bam_status.cq_full &&
                               !victim_bam_status.cid_full &&
                               !victim_bam_status.invalid;
    bool victim_bam_queue_blocks_issue =
        victim_bam_queue_full && !victim_sq_only_full;
    if (victim_storage_queue_full || victim_bam_queue_blocks_issue ||
        victim_worker_queue_full) {
      tag_to_slot[victim_page] = slot;
      m_gids_backend_full++;
      m_gids_queue_full++;
      unsigned long long wait_ready = metadata_ready;
      if (victim_bam_queue_blocks_issue) {
        wait_ready = schedule_gids_bam_queue_resource_wait_ready(
            metadata_ready, victim_queue_id, queue_retry_sleep_cycles, data,
            victim_bam_status);
      }
      if (retry_cycle) *retry_cycle = std::max(now() + 1, wait_ready);
      return false;
    }
  }

  gids_cache_entry_t &entry = cache[slot];
  if (entry.state != GIDS_PAGE_INVALID) {
    m_gids_evictions++;
    if (dirty_victim) {
      m_gids_dirty_evictions++;
      m_gids_bam_dirty_victim_writebacks++;
    }
  }

  set_gids_page_state(&entry, GIDS_PAGE_BUSY);
  entry.storage_page = storage_page;
  entry.refcount = 0;
  entry.page_ticket = next_gids_page_ticket();
  entry.last_touch_cycle = metadata_ready;
  entry.referenced = true;
  entry.pending_dirty = is_write;
  entry.waiters.clear();
  entry.busy_pollers.clear();
  entry.waiters.push_back(
      gids_waiter_t(arrival_cycle, metadata_ready, data, is_write,
                    page_offset, request_bytes, this));
  tag_to_slot[storage_page] = slot;
  // GIDS_BAM_STAT_ATOMICS=1: the miss is the group's acquire_page outcome
  // (miss_cnt at DMA landing, read_io_cnt / ctrl_counter below, all per
  // fill); claim it so the group's later members, which find the page
  // BUSY or VALID, book no hit_cnt.  The requester's own waiter record
  // (waiters[0]) keeps stat_hit false.
  claim_gids_bam_stat_outcome(data, storage_page);

  m_gids_misses++;
  unsigned long long miss_issue_cycles =
      gids_control_uses_native() ? 0 : m_gids_miss_issue_latency;
  m_gids_miss_issue_cycles += miss_issue_cycles;
  m_gids_storage_read_requests++;

  unsigned long long dispatch_cycle = metadata_ready + miss_issue_cycles;
  // The capture window opens here so that the GIDS_BAM_PUBLISH_EVENTS BUSY
  // RMW below joins the storage issue's control dependencies; nothing between
  // this cursor and the command build creates control events otherwise.
  gids_control_capture_cursor_t control_begin =
      begin_gids_control_dependency_capture();
  if (m_gids_bam_publish_events) {
    dispatch_cycle = schedule_gids_bam_busy_publish_ready(
        dispatch_cycle, storage_page, queue_id, data);
  }
  if (dirty_victim) {
    m_gids_storage_writeback_requests++;
    m_gids_dram_cache_writeback_requests++;
    if (gids_dram_cache_uses_native()) {
      gids_dram_cache_event_t *event = enqueue_gids_dram_cache_event(
          dispatch_cycle, GIDS_DRAM_CACHE_DIRTY_WRITEBACK_READ, data, slot,
          storage_page, gids_cache_addr(slot, 0), m_gids_cache_page_size,
          false);
      event->victim_page = victim_page;
      event->queue_id = page_queue_id;
      event->victim_queue_id = victim_queue_id;
      event->arrival_cycle = arrival_cycle;
      if (m_gids_bam_publish_events) {
        // The write-back's command build happens after the victim read
        // returns (finish_gids_dirty_writeback_read); carry the BUSY RMW.
        event->publish_dependencies =
            finish_gids_control_dependency_capture(control_begin);
      }
      return true;
    }
    dispatch_cycle = schedule_gids_dram_cache_ready(
        dispatch_cycle, m_gids_cache_page_size, false);
    unsigned victim_worker_id =
        gids_swarmio_worker_for_queue(victim_queue_id);
    unsigned victim_cid_id = ~0U;
    dispatch_cycle =
        apply_gids_bam_cid_allocate(victim_queue_id, dispatch_cycle, data,
                                    &victim_cid_id);
    dispatch_cycle = apply_gids_bam_nvm_command_build(
        victim_queue_id, slot, dispatch_cycle, true, true, data);
    std::vector<gids_control_event_t *> writeback_control_deps =
        finish_gids_control_dependency_capture(control_begin);
    enqueue_gids_storage_issue(
        dispatch_cycle, arrival_cycle, NULL, victim_page, m_gids_cache_page_size,
        victim_queue_id, victim_worker_id, slot, true, false, ~0ULL,
        writeback_control_deps, true, arrival_cycle, storage_page,
        page_queue_id, slot, false, false, data, true, true, 0, ~0ULL, NULL,
        0, false, ~0U, victim_cid_id);
    return true;
  }

  unsigned worker_id = gids_swarmio_worker_for_queue(queue_id);
  // Still inside the capture window: the ctrl_counter RMW's return names
  // the controller, so the command build below waits for it.
  dispatch_cycle =
      apply_gids_bam_ctrl_counter(dispatch_cycle, storage_page, queue_id, data);
  unsigned cid_id = ~0U;
  dispatch_cycle =
      apply_gids_bam_cid_allocate(queue_id, dispatch_cycle, data, &cid_id);
  dispatch_cycle =
      apply_gids_bam_nvm_command_build(queue_id, slot, dispatch_cycle, false,
                                       true, data);
  std::vector<gids_control_event_t *> control_deps =
      finish_gids_control_dependency_capture(control_begin);
  apply_gids_bam_read_io_count(dispatch_cycle, storage_page, queue_id, data);
  enqueue_gids_storage_issue(dispatch_cycle, arrival_cycle, NULL, storage_page,
                             m_gids_cache_page_size, queue_id, worker_id, slot,
                             false, false, ~0ULL, control_deps, false, 0,
                             0, 0, 0, false, false, data, true, true, 0,
                             ~0ULL, NULL, 0, false, ~0U, cid_id);
  return true;
}

unsigned long long gids_backend_t::apply_gids_bam_ctrl_counter(
    unsigned long long cycle, unsigned long long storage_page,
    unsigned queue_id, const mem_fetch *data) {
  // BaM acquire_page (page_cache.h:1150-1152): `ctrl = get_backing_ctrl(
  // index); if (ctrl == ALL_CTRLS) ctrl = ctrl_counter->fetch_add(1) %
  // n_ctrls` -- REPLICATE ranges only; striped data names its controller
  // from the page and touches no shared word.  The fetch_add happens once
  // per committed fill whenever either knob is on; the RMW event only under
  // GIDS_BAM_STAT_ATOMICS.  Callers open a dependency capture before this so
  // native control memory makes the storage issue wait for the RMW; the
  // sidecar waits through the returned ready cycle.
  if (!m_gids_bam_stat_atomics && !m_gids_bam_ctrl_round_robin) return cycle;
  if (m_gids_storage_data_mapping != "replicated") return cycle;
  const unsigned long long ticket = gids_bam_ctrl_counter_fetch_add();
  if (m_gids_bam_ctrl_round_robin) {
    const unsigned controller =
        static_cast<unsigned>(ticket % gids_bam_ctrl_count());
    // The caller mapped the queue from a peek of the same counter.
    assert(gids_ssd_for_queue(queue_id) == controller);
    m_gids_bam_ctrl_round_robin_selections[controller]++;
  }
  if (!m_gids_bam_stat_atomics) return cycle;
  return schedule_gids_bam_stat_atomic_ready(
      cycle, GIDS_BAM_STAT_CTRL_COUNTER, storage_page, queue_id, data);
}

void gids_backend_t::apply_gids_bam_read_io_count(
    unsigned long long cycle, unsigned long long storage_page,
    unsigned queue_id, const mem_fetch *data) {
  // BaM acquire_page (page_cache.h:1160): `read_io_cnt.fetch_add(1)` right
  // before read_data; return unused, so it is emitted after the caller closed
  // its dependency capture and never gates the storage issue.
  if (!m_gids_bam_stat_atomics) return;
  schedule_gids_bam_stat_atomic_ready(cycle, GIDS_BAM_STAT_READ_IO_CNT,
                                      storage_page, queue_id, data);
}

bool gids_backend_t::claim_gids_bam_stat_outcome(
    const mem_fetch *data, unsigned long long storage_page) {
  // BaM acquire_page (page_cache.h:1126-1194) runs once per coalesce_page
  // group and increments access_cnt, then hit_cnt (V_NB, or after the BUSY
  // spin) or miss_cnt + read_io_cnt (+ ctrl_counter), once.  Under
  // GIDS_BAM_PROBE_GROUPING=warp_page the group's members resolve their
  // functional lookups separately (each replays its own sector), so the
  // outcome words are booked by whichever member resolves first -- the
  // leader unless its resolution retried behind a follower's -- and every
  // later member is a follower for the statistics: it books nothing.
  // Under `sector` grouping (or for a request without a group: an L2
  // write-back) every sector is its own group and books.
  if (!m_gids_bam_stat_atomics) return false;
  if (!m_gids_bam_probe_group_warp_page) return true;
  gids_bam_probe_group_t *group = find_gids_bam_probe_group(
      gids_bam_probe_group_inst_uid(data), storage_page);
  if (group == NULL) return true;
  if (group->stats_booked) {
    m_gids_bam_stat_atomic_skipped_follower++;
    return false;
  }
  group->stats_booked = true;
  return true;
}

void gids_backend_t::schedule_gids_dram_cache_fill(
    const gids_fill_event_t &event, unsigned long long dispatch_cycle) {
  unsigned long long fill_cycles =
      gids_dram_cache_uses_native() ? 0 : m_gids_fill_latency;
  unsigned long long fill_dispatch = dispatch_cycle + fill_cycles;
  m_gids_fill_latency_cycles += fill_cycles;
  m_gids_dram_cache_fill_requests++;
  gids_dram_cache_event_t *cache_event = enqueue_gids_dram_cache_event(
      fill_dispatch, GIDS_DRAM_CACHE_FILL, event.poll_owner, event.slot,
      event.storage_page, gids_cache_addr(event.slot, 0),
      m_gids_cache_page_size, true);
  cache_event->queue_id = event.queue_id;
  cache_event->worker_id = event.worker_id;
  cache_event->dma_visibility_token = event.dma_visibility_token;
  cache_event->trace_io_id = event.trace_io_id;
}

unsigned long long gids_backend_t::invalidate_gids_cache_slot_l2_range(
    unsigned long long addr, unsigned long long bytes, unsigned tpc) {
  if (bytes == 0) return 0;
  m_gids_cache_slot_l2_invalidation_requests++;
  const unsigned long long line_bytes = SECTOR_SIZE * SECTOR_CHUNCK_SIZE;
  unsigned long long invalidation_hits = 0;
  for (unsigned long long offset = 0; offset < bytes; offset += line_bytes) {
    unsigned long long line_addr = gids_region_pa(addr + offset);
    m_gids_cache_slot_l2_invalidation_lines++;
    memory_partition_unit *target_partition =
        m_gpu ? m_gpu->gids_memory_partition_for_addr_ptr(line_addr, tpc)
              : NULL;
    if (!target_partition) target_partition = m_memory_partition_unit;
    if (target_partition &&
        target_partition->invalidate_gids_l2_line(line_addr, tpc)) {
      invalidation_hits++;
    }
  }
  m_gids_cache_slot_l2_invalidation_hits += invalidation_hits;
  return invalidation_hits;
}

void gids_backend_t::finish_gids_fill(gids_fill_event_t &event) {
  std::vector<gids_cache_entry_t> &cache = gids_cache_state();
  assert(event.slot < cache.size());
  gids_cache_entry_t &entry = cache[event.slot];
  assert(entry.state == GIDS_PAGE_BUSY);
  assert(entry.storage_page == event.storage_page);

  // GIDS_BAM_STAT_ATOMICS=1: BaM's `miss_cnt.fetch_add(count)` follows
  // read_data's return and precedes the VALID publish (page_cache.h:1167);
  // the DMA-landing call is that point (publish_committed marks the
  // re-entry under GIDS_BAM_PUBLISH_EVENTS).  Return unused.
  if (m_gids_bam_stat_atomics && !event.publish_committed) {
    schedule_gids_bam_stat_atomic_ready(now(), GIDS_BAM_STAT_MISS_CNT,
                                        event.storage_page, event.queue_id,
                                        event.poll_owner);
  }
  // GIDS_BAM_PUBLISH_EVENTS=1: the DMA has landed but the page stays BUSY
  // until the offset store / VALID RMW / TLB write publish completes;
  // finish_gids_bam_publish() re-enters here with publish_committed set.
  if (m_gids_bam_publish_events && !event.publish_committed) {
    schedule_gids_bam_fill_publish(event);
    return;
  }

  unsigned long long visible_cycle = now();
  bool make_dirty = entry.pending_dirty;
  set_gids_page_state(&entry,
                      make_dirty ? GIDS_PAGE_DIRTY : GIDS_PAGE_VALID);
  entry.pending_dirty = false;
  entry.last_touch_cycle = visible_cycle;
  entry.page_ticket = next_gids_page_ticket();
  entry.referenced = true;
  m_gids_hbm_fill_requests++;
  m_gids_hbm_fill_bytes += m_gids_cache_page_size;
  copy_gids_storage_page_to_cache_slot(event.slot, event.storage_page);

  for (size_t i = 0; i < entry.waiters.size(); ++i) {
    gids_waiter_t &waiter = entry.waiters[i];
    gids_backend_t *owner = waiter.owner ? waiter.owner : this;
    if (waiter.make_dirty) set_gids_page_state(&entry, GIDS_PAGE_DIRTY);
    unsigned long long waiter_visible =
        std::max(visible_cycle, waiter.visible_cycle);
    if (m_gids_bam_stat_atomics && waiter.stat_hit) {
      // waiters[0] is the requester that missed (process_gids_cache_probe
      // pushes it first after clearing the list, stat_hit false); a later
      // waiter found the page BUSY and, in BaM, leaves acquire_page through
      // the V_NB case once it sees VALID: `hit_cnt.fetch_add(count)`, once
      // per group (stat_hit is set on the member that claimed the group's
      // outcome, claim_gids_bam_stat_outcome).  Return unused.
      owner->schedule_gids_bam_stat_atomic_ready(
          waiter_visible, GIDS_BAM_STAT_HIT_CNT, event.storage_page,
          event.queue_id, waiter.req);
    }
    owner->schedule_gids_cache_slot_replay(
        waiter.req, event.slot, event.storage_page, waiter.arrival_cycle,
        waiter_visible, waiter.page_offset, waiter.bytes,
        waiter.make_dirty, false);
  }
  entry.waiters.clear();
  // GIDS_BUSY_POLL_MODEL=repeat: the page becomes visible now, but each
  // poller only notices at its next poll.  Its probe-time state fetch_add
  // already counted it, so hold the slot for it until that replay retires.
  for (size_t i = 0; i < entry.busy_pollers.size(); ++i) {
    gids_bam_busy_poll_event_t *poller = entry.busy_pollers[i];
    if (poller->make_dirty) set_gids_page_state(&entry, GIDS_PAGE_DIRTY);
    poller->visible_cycle = std::max(1ULL, visible_cycle);
    acquire_gids_page_ref(event.slot);
  }
  entry.busy_pollers.clear();
}

void gids_backend_t::register_gids_storage_issue_waiters(
    gids_storage_issue_event_t *event) {
  if (!event || event->dependency_waiter_registered) return;
  std::set<gids_control_event_t *> pending_dependencies;
  for (size_t i = 0; i < event->control_dependencies.size(); ++i) {
    gids_control_event_t *dependency = event->control_dependencies[i];
    if (!dependency) continue;
    if (dependency->ready_cycle != 0 && dependency->ready_cycle <= now()) {
      continue;
    }
    pending_dependencies.insert(dependency);
  }
  if (pending_dependencies.empty()) return;

  for (std::set<gids_control_event_t *>::const_iterator dep =
           pending_dependencies.begin();
       dep != pending_dependencies.end(); ++dep) {
    std::vector<gids_storage_issue_event_t *> &waiters =
        m_gids_storage_issue_waiters_by_control[*dep];
    if (std::find(waiters.begin(), waiters.end(), event) == waiters.end()) {
      waiters.push_back(event);
    }
  }
  event->dependency_pending_count =
      static_cast<unsigned>(pending_dependencies.size());
  event->dependency_waiter_registered = true;
}

void gids_backend_t::unregister_gids_storage_issue_waiters(
    gids_storage_issue_event_t *event) {
  if (!event || !event->dependency_waiter_registered) return;
  for (std::map<gids_control_event_t *,
                std::vector<gids_storage_issue_event_t *> >::iterator map_it =
           m_gids_storage_issue_waiters_by_control.begin();
       map_it != m_gids_storage_issue_waiters_by_control.end();) {
    std::vector<gids_storage_issue_event_t *> &waiters = map_it->second;
    waiters.erase(std::remove(waiters.begin(), waiters.end(), event),
                  waiters.end());
    if (waiters.empty()) {
      map_it = m_gids_storage_issue_waiters_by_control.erase(map_it);
    } else {
      ++map_it;
    }
  }
  event->dependency_waiter_registered = false;
  event->dependency_pending_count = 0;
  event->queued_for_dependency_wake = false;
  m_gids_storage_issue_ready_events.erase(event);
}

bool gids_backend_t::notify_gids_storage_issue_dependency_ready(
    gids_control_event_t *event) {
  if (!event) return false;
  std::map<gids_control_event_t *,
           std::vector<gids_storage_issue_event_t *> >::iterator found =
      m_gids_storage_issue_waiters_by_control.find(event);
  if (found == m_gids_storage_issue_waiters_by_control.end()) return false;

  std::vector<gids_storage_issue_event_t *> waiters = found->second;
  m_gids_storage_issue_waiters_by_control.erase(found);
  bool queued_any = false;
  for (size_t i = 0; i < waiters.size(); ++i) {
    gids_storage_issue_event_t *waiter = waiters[i];
    if (!waiter || !waiter->dependency_waiter_registered) continue;
    if (waiter->dependency_pending_count > 0) {
      waiter->dependency_pending_count--;
    }
    if (waiter->dependency_pending_count != 0) continue;
    waiter->dependency_waiter_registered = false;
    if (!waiter->queued_for_dependency_wake) {
      waiter->queued_for_dependency_wake = true;
      m_gids_storage_issue_ready_events.insert(waiter);
      queued_any = true;
    }
  }
  // m_gids_storage_issue_ready_events is the dependency-ready queue.  Do not
  // also set m_gids_storage_issue_next_scan_cycle to now(): cycle_gids_storage_
  // issues() interprets a due timed scan as a request to walk the entire
  // storage-issue list.  At BaM QP64 this turned every SQ visibility wakeup
  // into a 65K-entry scan and defeated the ready queue completely.
  return queued_any;
}

void gids_backend_t::unregister_gids_cq_release_timed(
    gids_cq_release_event_t *event) {
  if (!event) return;
  std::map<gids_cq_release_event_t *,
           std::multimap<unsigned long long,
                         gids_cq_release_event_t *>::iterator>::iterator found =
      m_gids_cq_release_timed_iters.find(event);
  if (found == m_gids_cq_release_timed_iters.end()) return;
  m_gids_cq_release_timed_events.erase(found->second);
  m_gids_cq_release_timed_iters.erase(found);
}

void gids_backend_t::schedule_gids_cq_release_event(
    gids_cq_release_event_t *event) {
  if (!event || event->pending_dependencies != 0) return;
  unregister_gids_cq_release_timed(event);
  m_gids_cq_release_ready_events.erase(event);
  event->queued_for_dependency_wake = false;
  if (event->ready_cycle <= now()) {
    event->queued_for_dependency_wake = true;
    m_gids_cq_release_ready_events.insert(event);
    m_gids_cq_release_next_scan_cycle = now();
    return;
  }

  std::multimap<unsigned long long, gids_cq_release_event_t *>::iterator
      inserted = m_gids_cq_release_timed_events.insert(
          std::make_pair(event->ready_cycle, event));
  m_gids_cq_release_timed_iters[event] = inserted;
  if (m_gids_cq_release_next_scan_cycle == 0 ||
      event->ready_cycle < m_gids_cq_release_next_scan_cycle) {
    m_gids_cq_release_next_scan_cycle = event->ready_cycle;
  }
}

void gids_backend_t::promote_gids_cq_release_timed_events(
    unsigned long long current_cycle) {
  while (!m_gids_cq_release_timed_events.empty() &&
         m_gids_cq_release_timed_events.begin()->first <= current_cycle) {
    gids_cq_release_event_t *event =
        m_gids_cq_release_timed_events.begin()->second;
    m_gids_cq_release_timed_iters.erase(event);
    m_gids_cq_release_timed_events.erase(
        m_gids_cq_release_timed_events.begin());
    if (!event) continue;
    if (m_gids_cq_release_iters.find(event) ==
        m_gids_cq_release_iters.end()) {
      continue;
    }
    event->queued_for_dependency_wake = true;
    m_gids_cq_release_ready_events.insert(event);
  }
  if (!m_gids_cq_release_timed_events.empty()) {
    unsigned long long next_cycle = m_gids_cq_release_timed_events.begin()->first;
    if (m_gids_cq_release_next_scan_cycle == 0 ||
        next_cycle < m_gids_cq_release_next_scan_cycle) {
      m_gids_cq_release_next_scan_cycle = next_cycle;
    }
  }
}

void gids_backend_t::register_gids_cq_release_waiters(
    gids_cq_release_event_t *event) {
  if (!event || event->waiter_registered) return;
  event->pending_dependencies = 0;
  for (size_t i = 0; i < event->control_dependencies.size(); ++i) {
    gids_control_event_t *dependency = event->control_dependencies[i];
    if (!dependency) continue;
    if (dependency->ready_cycle != 0 && dependency->ready_cycle <= now()) {
      continue;
    }
    if (std::find(event->registered_dependencies.begin(),
                  event->registered_dependencies.end(), dependency) ==
        event->registered_dependencies.end()) {
      std::vector<gids_cq_release_event_t *> &waiters =
          m_gids_cq_release_waiters_by_control[dependency];
      if (std::find(waiters.begin(), waiters.end(), event) ==
          waiters.end()) {
        waiters.push_back(event);
      }
      event->registered_dependencies.push_back(dependency);
      event->pending_dependencies++;
    }
  }
  if (event->pending_dependencies != 0) {
    event->waiter_registered = true;
    if (!event->dependency_wait_active) {
      event->dependency_wait_active = true;
      event->dependency_wait_start_cycle = now();
      m_gids_cq_release_dependency_wait_events++;
    }
  }
}

void gids_backend_t::unregister_gids_cq_release_waiters(
    gids_cq_release_event_t *event) {
  if (!event || !event->waiter_registered) return;
  for (size_t i = 0; i < event->registered_dependencies.size(); ++i) {
    gids_control_event_t *dependency = event->registered_dependencies[i];
    std::map<gids_control_event_t *,
             std::vector<gids_cq_release_event_t *> >::iterator map_it =
        m_gids_cq_release_waiters_by_control.find(dependency);
    if (map_it == m_gids_cq_release_waiters_by_control.end()) continue;
    std::vector<gids_cq_release_event_t *> &waiters = map_it->second;
    waiters.erase(std::remove(waiters.begin(), waiters.end(), event),
                  waiters.end());
    if (waiters.empty()) {
      m_gids_cq_release_waiters_by_control.erase(map_it);
    }
  }
  event->registered_dependencies.clear();
  event->waiter_registered = false;
  event->pending_dependencies = 0;
  event->queued_for_dependency_wake = false;
  m_gids_cq_release_ready_events.erase(event);
}

bool gids_backend_t::notify_gids_cq_release_dependency_ready(
    gids_control_event_t *event) {
  if (!event) return false;
  std::map<gids_control_event_t *,
           std::vector<gids_cq_release_event_t *> >::iterator found =
      m_gids_cq_release_waiters_by_control.find(event);
  if (found == m_gids_cq_release_waiters_by_control.end()) return false;

  std::vector<gids_cq_release_event_t *> waiters = found->second;
  m_gids_cq_release_waiters_by_control.erase(found);
  bool release_ready = false;
  for (size_t i = 0; i < waiters.size(); ++i) {
    gids_cq_release_event_t *waiter = waiters[i];
    if (!waiter || !waiter->waiter_registered) continue;
    if (waiter->pending_dependencies > 0) {
      waiter->pending_dependencies--;
    }
    if (waiter->pending_dependencies == 0) {
      waiter->waiter_registered = false;
      waiter->registered_dependencies.clear();
      schedule_gids_cq_release_event(waiter);
      release_ready = true;
    }
  }
  if (release_ready) {
    if (!m_gids_cq_release_ready_events.empty()) {
      m_gids_cq_release_next_scan_cycle = now();
    }
  }
  return release_ready;
}

void gids_backend_t::register_gids_storage_write_completion_waiters(
    gids_storage_write_completion_event_t *event) {
  if (!event || event->waiter_registered) return;
  event->pending_dependencies = 0;
  for (size_t i = 0; i < event->control_dependencies.size(); ++i) {
    gids_control_event_t *dependency = event->control_dependencies[i];
    if (!dependency) continue;
    if (dependency->ready_cycle != 0 && dependency->ready_cycle <= now()) {
      continue;
    }
    std::vector<gids_storage_write_completion_event_t *> &waiters =
        m_gids_storage_write_completion_waiters_by_control[dependency];
    if (std::find(event->registered_dependencies.begin(),
                  event->registered_dependencies.end(), dependency) ==
        event->registered_dependencies.end()) {
      if (std::find(waiters.begin(), waiters.end(), event) ==
          waiters.end()) {
        waiters.push_back(event);
      }
      event->registered_dependencies.push_back(dependency);
      event->pending_dependencies++;
    }
  }
  event->waiter_registered = event->pending_dependencies != 0;
}

void gids_backend_t::unregister_gids_storage_write_completion_waiters(
    gids_storage_write_completion_event_t *event) {
  if (!event || !event->waiter_registered) return;
  for (size_t i = 0; i < event->registered_dependencies.size(); ++i) {
    gids_control_event_t *dependency = event->registered_dependencies[i];
    std::map<gids_control_event_t *,
             std::vector<gids_storage_write_completion_event_t *> >::iterator
        map_it =
            m_gids_storage_write_completion_waiters_by_control.find(
                dependency);
    if (map_it == m_gids_storage_write_completion_waiters_by_control.end()) {
      continue;
    }
    std::vector<gids_storage_write_completion_event_t *> &waiters =
        map_it->second;
    waiters.erase(std::remove(waiters.begin(), waiters.end(), event),
                  waiters.end());
    if (waiters.empty()) {
      m_gids_storage_write_completion_waiters_by_control.erase(map_it);
    }
  }
  event->registered_dependencies.clear();
  event->waiter_registered = false;
  event->pending_dependencies = 0;
  event->queued_for_dependency_wake = false;
  m_gids_storage_write_completion_ready_events.erase(event);
}

bool gids_backend_t::notify_gids_storage_write_completion_dependency_ready(
    gids_control_event_t *event) {
  if (!event) return false;
  std::map<gids_control_event_t *,
           std::vector<gids_storage_write_completion_event_t *> >::iterator
      found = m_gids_storage_write_completion_waiters_by_control.find(event);
  if (found == m_gids_storage_write_completion_waiters_by_control.end()) {
    return false;
  }

  std::vector<gids_storage_write_completion_event_t *> waiters =
      found->second;
  m_gids_storage_write_completion_waiters_by_control.erase(found);
  bool queued_any = false;
  for (size_t i = 0; i < waiters.size(); ++i) {
    gids_storage_write_completion_event_t *waiter = waiters[i];
    if (!waiter || !waiter->waiter_registered) continue;
    if (waiter->pending_dependencies > 0) {
      waiter->pending_dependencies--;
    }
    if (waiter->pending_dependencies != 0) continue;
    waiter->waiter_registered = false;
    waiter->registered_dependencies.clear();
    if (!waiter->queued_for_dependency_wake) {
      waiter->queued_for_dependency_wake = true;
      m_gids_storage_write_completion_ready_events.insert(waiter);
      queued_any = true;
    }
  }
  if (queued_any) {
    m_gids_storage_write_completion_next_scan_cycle = now();
  }
  return queued_any;
}

void gids_backend_t::cycle_gids_cq_releases() {
  if (m_gids_cq_releases.empty()) {
    m_gids_cq_release_next_scan_cycle = 0;
    m_gids_cq_release_force_scan = false;
    m_gids_cq_release_ready_events.clear();
    m_gids_cq_release_timed_events.clear();
    m_gids_cq_release_timed_iters.clear();
    return;
  }
  unsigned long long current_cycle = now();
  promote_gids_cq_release_timed_events(current_cycle);
  bool has_targeted_events = !m_gids_cq_release_ready_events.empty();
  bool full_scan_due = m_gids_cq_release_next_scan_cycle == 0 ||
                       m_gids_cq_release_next_scan_cycle <= current_cycle;
  if (!m_gids_cq_release_force_scan && !has_targeted_events &&
      !full_scan_due) {
    return;
  }
  const unsigned long long k_unknown_next_scan = ~0ULL;
  bool full_scan = m_gids_cq_release_force_scan ||
                   (!has_targeted_events && full_scan_due);
  unsigned long long next_scan_cycle = k_unknown_next_scan;
  m_gids_cq_release_force_scan = false;
  m_gids_cq_release_scan_cycles++;
  auto note_next_scan = [&next_scan_cycle](unsigned long long cycle) {
    if (cycle != 0 && cycle < next_scan_cycle) next_scan_cycle = cycle;
  };

  auto process_release_event =
      [this, &note_next_scan,
       k_unknown_next_scan](gids_cq_release_event_t *event) -> bool {
    if (!event) return true;
    event->queued_for_dependency_wake = false;
    m_gids_cq_release_ready_events.erase(event);
    m_gids_cq_release_scan_visits++;
    if (event->ready_cycle > now()) {
      m_gids_cq_release_future_skips++;
      schedule_gids_cq_release_event(event);
      return false;
    }
    unsigned long long dependency_ready = 0;
    if (event->pending_dependencies > 0 &&
        gids_control_dependencies_ready(event->control_dependencies,
                                        &dependency_ready)) {
      unregister_gids_cq_release_waiters(event);
    }
    if (event->pending_dependencies > 0) {
      return false;
    }
    if (!gids_control_dependencies_ready(event->control_dependencies,
                                         &dependency_ready)) {
      if (!event->waiter_registered) {
        register_gids_cq_release_waiters(event);
      }
      if (!event->dependency_wait_active) {
        event->dependency_wait_active = true;
        event->dependency_wait_start_cycle = now();
        m_gids_cq_release_dependency_wait_events++;
      }
      unsigned long long dependency_next_scan = k_unknown_next_scan;
      for (size_t dep_index = 0;
           dep_index < event->control_dependencies.size(); ++dep_index) {
        gids_control_event_t *dependency =
            event->control_dependencies[dep_index];
        if (!dependency) continue;
        if (dependency->kind < GIDS_CONTROL_EVENT_KIND_COUNT) {
          size_t kind_index = static_cast<size_t>(dependency->kind);
          m_gids_cq_release_dependency_blocked_kind[kind_index]++;
          if (dependency->ready_cycle == 0) {
            m_gids_cq_release_dependency_blocked_not_ready_kind[kind_index]++;
          } else if (dependency->ready_cycle > now()) {
            m_gids_cq_release_dependency_blocked_future_kind[kind_index]++;
          }
        }
        if (dependency->ready_cycle == 0) continue;
        if (dependency->ready_cycle > now()) {
          dependency_next_scan =
              std::min(dependency_next_scan, dependency->ready_cycle);
        }
      }
      note_next_scan(dependency_next_scan);
      return false;
    }
    if (event->dependency_wait_active) {
      unsigned long long wait_cycles =
          now() >= event->dependency_wait_start_cycle
              ? now() - event->dependency_wait_start_cycle
              : 0;
      m_gids_cq_release_dependency_wait_cycles += wait_cycles;
      m_gids_cq_release_dependency_max_wait_cycles =
          std::max(m_gids_cq_release_dependency_max_wait_cycles,
                   wait_cycles);
      event->dependency_wait_active = false;
      event->dependency_wait_start_cycle = 0;
    }
    unsigned queue_id = event->queue_id;
    const unsigned long long trace_cids_before = s_gids_global_cid_total_occupancy;
    release_gids_completion_queue_resources(
        queue_id, event->sq_entries_to_release, event->cq_entries_to_release,
        event->cid_entries_to_release, event->release_cid,
        event->sq_head_target_valid, event->sq_head_target, event->cid_id);
    trace_gids_io(event->trace_io_id, "cq_resource_release", now(), 0, queue_id);
    trace_gids_io(event->trace_io_id,
                  s_gids_global_cid_total_occupancy < trace_cids_before
                      ? "cid_release" : "resources_released_without_cid",
                  now(), 0, queue_id, true);
    if (event->cq_poll_group_id != ~0ULL) {
      unsigned long long &group_next =
          m_gids_direct_batch_poll_next_cycle[event->cq_poll_group_id];
      if (group_next == ~0ULL || group_next < now()) {
        group_next = now();
        wake_gids_direct_poll_group_waiters(event->cq_poll_group_id, group_next);
      }
      finish_gids_direct_poll_group_release_wait(event->cq_poll_group_id,
                                                 now());
    }
    if (event->direct_poll_token) {
      complete_gids_direct_poll_token_release(
          event->direct_poll_token_release_wait_start, now());
    }
    unregister_gids_cq_release_waiters(event);
    release_gids_control_dependencies(&event->control_dependencies);
    m_gids_cq_release_completions++;
    return true;
  };

  auto erase_release_event = [this](gids_cq_release_event_t *event) {
    if (!event) return;
    unregister_gids_cq_release_waiters(event);
    unregister_gids_cq_release_timed(event);
    m_gids_cq_release_ready_events.erase(event);
    std::map<gids_cq_release_event_t *,
             std::list<gids_cq_release_event_t *>::iterator>::iterator found =
        m_gids_cq_release_iters.find(event);
    if (found != m_gids_cq_release_iters.end()) {
      m_gids_cq_releases.erase(found->second);
      m_gids_cq_release_iters.erase(found);
    }
    delete event;
  };

  if (full_scan) {
    for (std::list<gids_cq_release_event_t *>::iterator it =
             m_gids_cq_releases.begin();
         it != m_gids_cq_releases.end();) {
      gids_cq_release_event_t *event = *it;
      std::list<gids_cq_release_event_t *>::iterator current = it++;
      if (process_release_event(event)) {
        unregister_gids_cq_release_waiters(event);
        unregister_gids_cq_release_timed(event);
        m_gids_cq_release_ready_events.erase(event);
        m_gids_cq_release_iters.erase(event);
        m_gids_cq_releases.erase(current);
        delete event;
      }
    }
  } else {
    std::vector<gids_cq_release_event_t *> ready_events(
        m_gids_cq_release_ready_events.begin(),
        m_gids_cq_release_ready_events.end());
    m_gids_cq_release_ready_events.clear();
    for (size_t i = 0; i < ready_events.size(); ++i) {
      gids_cq_release_event_t *event = ready_events[i];
      if (m_gids_cq_release_iters.find(event) ==
          m_gids_cq_release_iters.end()) {
        continue;
      }
      if (process_release_event(event)) {
        erase_release_event(event);
      }
    }
  }
  if (!m_gids_cq_release_timed_events.empty()) {
    note_next_scan(m_gids_cq_release_timed_events.begin()->first);
  }
  if (m_gids_cq_releases.empty()) {
    m_gids_cq_release_next_scan_cycle = 0;
  } else if (next_scan_cycle != k_unknown_next_scan) {
    m_gids_cq_release_next_scan_cycle = next_scan_cycle;
  } else {
    m_gids_cq_release_next_scan_cycle = k_unknown_next_scan;
  }
}

void gids_backend_t::cycle_gids_cache_probes() {
  for (std::deque<gids_probe_event_t *>::iterator it =
           m_gids_probe_events.begin();
       it != m_gids_probe_events.end();) {
    gids_probe_event_t *event = *it;
    if (event->next_probe_cycle > now()) {
      ++it;
      continue;
    }
    unsigned long long ready_cycle = now();
    if (event->group_wait) {
      // GIDS_BAM_PROBE_GROUPING=warp_page follower: no control dependencies
      // of its own, it waits for its group's leader to publish the probe-ready
      // cycle (a retired group means the probe completed long ago).
      gids_bam_probe_group_t *group = find_gids_bam_probe_group(
          event->group_inst_uid, event->storage_page);
      if (group && !group->probe_ready) {
        ++it;
        continue;
      }
      if (group) ready_cycle = std::max(ready_cycle, group->probe_ready_cycle);
      if (ready_cycle > event->arrival_cycle) {
        m_gids_bam_probe_group_follower_wait_cycles +=
            ready_cycle - event->arrival_cycle;
      }
      event->group_wait = false;
    } else {
      bool metadata_ready = event->metadata_event == NULL ||
                            event->metadata_event->ready_cycle != 0;
      bool state_ready =
          event->state_event == NULL || event->state_event->ready_cycle != 0;
      // Dependency readiness is a pure query. Its result cannot permit a probe
      // while either prerequisite is unknown, so avoid rescanning that vector.
      // Keep the original predicates and retry cycle; do not predict readiness.
      if (m_gids_control_host_optimization &&
          (!metadata_ready || !state_ready)) {
        ++it;
        continue;
      }
      unsigned long long dependency_ready = now();
      bool deps_ready = gids_control_dependencies_ready(
          event->control_dependencies, &dependency_ready);
      if (!metadata_ready || !state_ready || !deps_ready) {
        ++it;
        continue;
      }

      if (event->metadata_event) {
        ready_cycle =
            std::max(ready_cycle, event->metadata_event->ready_cycle);
        bool released_any = false;
        release_gids_control_event_ref(event->metadata_event, &released_any);
        event->metadata_event = NULL;
      }
      if (event->state_event) {
        ready_cycle = std::max(ready_cycle, event->state_event->ready_cycle);
        bool released_any = false;
        release_gids_control_event_ref(event->state_event, &released_any);
        event->state_event = NULL;
      }
      ready_cycle = std::max(ready_cycle, dependency_ready);
      release_gids_control_dependencies(&event->control_dependencies);
      if (event->group_leader) {
        // The group's probe sequence is complete: followers may proceed.
        gids_bam_probe_group_t *group = find_gids_bam_probe_group(
            event->group_inst_uid, event->storage_page);
        if (group && !group->probe_ready) {
          group->probe_ready = true;
          group->probe_ready_cycle = ready_cycle;
        }
        event->group_leader = false;
      }
    }

    unsigned long long retry_cycle = now() + 1;
    if (!process_gids_cache_probe(event->req, event->arrival_cycle, ready_cycle,
                                  event->storage_page, event->queue_id,
                                  event->is_write, event->writeback,
                                  event->page_offset, event->bytes,
                                  &event->pre_acquired_slot, &retry_cycle,
                                  event->cache_retry_sleep_cycles,
                                  event->pin_hit)) {
      unsigned long long sleep_cycles = event->cache_retry_sleep_cycles;
      if (sleep_cycles == 0) sleep_cycles = 8;
      event->next_probe_cycle =
          std::max(retry_cycle, now() + sleep_cycles);
      event->cache_retry_sleep_cycles =
          std::min<unsigned long long>(sleep_cycles * 2, 256);
      ++it;
      continue;
    }
    it = m_gids_probe_events.erase(it);
    delete event;
  }
}

void gids_backend_t::cycle_gids_direct_io_producers() {
  m_gids_direct_io_max_pending_producers =
      std::max<unsigned long long>(m_gids_direct_io_max_pending_producers,
                                   m_gids_direct_io_producer_events.size());
  for (std::deque<gids_direct_io_producer_event_t *>::iterator it =
           m_gids_direct_io_producer_events.begin();
       it != m_gids_direct_io_producer_events.end();) {
    gids_direct_io_producer_event_t *event = *it;
    if (event && event->dispatch_cycle > now()) {
      ++it;
      continue;
    }
    if (!issue_gids_direct_io_producer(event)) {
      if (event->dormant_refill_wait) {
        it = erase_gids_direct_io_producer(it);
        m_gids_direct_io_producer_dormant_wait_events++;
        m_gids_direct_io_dormant_producers++;
        m_gids_direct_io_max_dormant_producers =
            std::max<unsigned long long>(
                m_gids_direct_io_max_dormant_producers,
                m_gids_direct_io_dormant_producers);
        continue;
      }
      ++it;
      continue;
    }
    it = erase_gids_direct_io_producer(it);
    delete event;
  }
}

void gids_backend_t::sample_gids_direct_io_queue_pressure() {
  // SQ/CQ/CID totals are updated beside every mutation of the GPU-wide queue
  // arrays.  The producer total follows ready-deque membership (not dormant
  // waiters), matching the former scans.
  const unsigned long long producer_inflight =
      m_gids_direct_io_ready_producer_inflight_commands;
  const unsigned long long sq_total = s_gids_global_sq_total_occupancy;
  const unsigned long long cq_total = s_gids_global_cq_total_occupancy;
  const unsigned long long cid_total = s_gids_global_cid_total_occupancy;

  if (producer_inflight == 0 && m_gids_direct_io_pending_commands == 0 &&
      sq_total == 0 && cq_total == 0 && cid_total == 0) {
    return;
  }

  m_gids_direct_io_queue_sample_cycles++;
  m_gids_direct_io_sq_occupancy_sample_sum += sq_total;
  m_gids_direct_io_cq_occupancy_sample_sum += cq_total;
  m_gids_direct_io_cid_occupancy_sample_sum += cid_total;
  m_gids_direct_io_pending_commands_sample_sum +=
      m_gids_direct_io_pending_commands;
  m_gids_direct_io_producer_inflight_sample_sum += producer_inflight;
}

void gids_backend_t::cycle_gids_storage_issues() {
  unsigned long long current_cycle = now();
  if (m_gids_storage_issue_events.empty()) {
    m_gids_storage_issue_next_scan_cycle = 0;
    m_gids_storage_issue_force_scan = false;
    m_gids_storage_issue_ready_events.clear();
    return;
  }
  bool has_targeted_events = !m_gids_storage_issue_ready_events.empty();
  bool full_scan_due = m_gids_storage_issue_next_scan_cycle == 0 ||
                       m_gids_storage_issue_next_scan_cycle <= current_cycle;
  if (!m_gids_storage_issue_force_scan && !has_targeted_events &&
      !full_scan_due) {
    return;
  }
  const unsigned long long k_unknown_next_scan = ~0ULL;
  bool full_scan = m_gids_storage_issue_force_scan || full_scan_due;
  unsigned long long next_scan_cycle =
      full_scan ? k_unknown_next_scan : m_gids_storage_issue_next_scan_cycle;
  m_gids_storage_issue_force_scan = false;

  auto note_next_scan = [&next_scan_cycle,
                         k_unknown_next_scan](unsigned long long cycle) {
    if (cycle == 0 || cycle == k_unknown_next_scan) return;
    if (next_scan_cycle == k_unknown_next_scan ||
        cycle < next_scan_cycle) {
      next_scan_cycle = cycle;
    }
  };

  auto schedule_retry = [this, &note_next_scan, current_cycle,
                         k_unknown_next_scan](
                            gids_storage_issue_event_t *event) {
    if (!event) return;
    if (event->worker_waiter_registered) {
      // A worker release targets this event through the global FIFO waiter
      // queue.  Leaving it on the per-cycle timed path would rescan every
      // blocked QP entry while no worker capacity can have changed.
      event->next_scan_cycle = k_unknown_next_scan;
      return;
    }
    unsigned long long event_next_scan =
        event->dispatch_cycle > current_cycle ? event->dispatch_cycle
                                              : current_cycle + 1;
    unsigned long long dependency_ready = current_cycle;
    bool waiting_on_control =
        !event->control_dependencies.empty() &&
        !gids_control_dependencies_ready(event->control_dependencies,
                                         &dependency_ready);
    if (waiting_on_control) {
      register_gids_storage_issue_waiters(event);
      event_next_scan = k_unknown_next_scan;
      for (size_t i = 0; i < event->control_dependencies.size(); ++i) {
        gids_control_event_t *dependency = event->control_dependencies[i];
        if (!dependency) continue;
        if (dependency->ready_cycle > current_cycle) {
          if (event_next_scan == k_unknown_next_scan ||
              dependency->ready_cycle < event_next_scan) {
            event_next_scan = dependency->ready_cycle;
          }
        }
      }
      if (event_next_scan == k_unknown_next_scan &&
          !event->dependency_waiter_registered) {
        event_next_scan = current_cycle + 1;
      }
    } else {
      unregister_gids_storage_issue_waiters(event);
    }
    event->next_scan_cycle = event_next_scan;
    note_next_scan(event_next_scan);
  };

  auto erase_event = [this](gids_storage_issue_event_t *event) {
    if (!event) return;
    unregister_gids_storage_issue_waiters(event);
    unregister_gids_storage_issue_worker_waiter(event);
    m_gids_storage_issue_ready_events.erase(event);
    std::map<gids_storage_issue_event_t *,
             std::list<gids_storage_issue_event_t *>::iterator>::iterator
        found = m_gids_storage_issue_iters.find(event);
    if (found != m_gids_storage_issue_iters.end()) {
      m_gids_storage_issue_events.erase(found->second);
      m_gids_storage_issue_iters.erase(found);
    }
    delete event;
  };

  auto process_event = [this, &schedule_retry](
                           gids_storage_issue_event_t *event) -> bool {
    if (!event) return true;
    event->queued_for_dependency_wake = false;
    m_gids_storage_issue_ready_events.erase(event);
    event->next_scan_cycle = 0;
    if (!issue_gids_storage_request(event)) {
      schedule_retry(event);
      return false;
    }
    return true;
  };

  if (full_scan) {
    for (std::list<gids_storage_issue_event_t *>::iterator it =
             m_gids_storage_issue_events.begin();
         it != m_gids_storage_issue_events.end();) {
      gids_storage_issue_event_t *event = *it;
      if (!event) {
        it = m_gids_storage_issue_events.erase(it);
        continue;
      }
      if (event->next_scan_cycle == k_unknown_next_scan &&
          !event->queued_for_dependency_wake) {
        ++it;
        continue;
      }
      if (event->next_scan_cycle != 0 &&
          event->next_scan_cycle != k_unknown_next_scan &&
          event->next_scan_cycle > current_cycle) {
        note_next_scan(event->next_scan_cycle);
        ++it;
        continue;
      }
      std::list<gids_storage_issue_event_t *>::iterator current = it++;
      if (process_event(event)) {
        unregister_gids_storage_issue_waiters(event);
        unregister_gids_storage_issue_worker_waiter(event);
        m_gids_storage_issue_ready_events.erase(event);
        m_gids_storage_issue_iters.erase(event);
        m_gids_storage_issue_events.erase(current);
        delete event;
      }
    }
  } else {
    std::vector<gids_storage_issue_event_t *> ready_events(
        m_gids_storage_issue_ready_events.begin(),
        m_gids_storage_issue_ready_events.end());
    m_gids_storage_issue_ready_events.clear();
    for (size_t i = 0; i < ready_events.size(); ++i) {
      gids_storage_issue_event_t *event = ready_events[i];
      if (m_gids_storage_issue_iters.find(event) ==
          m_gids_storage_issue_iters.end()) {
        continue;
      }
      if (process_event(event)) {
        erase_event(event);
      }
    }
  }

  if (m_gids_storage_issue_events.empty()) {
    m_gids_storage_issue_next_scan_cycle = 0;
    m_gids_storage_issue_force_scan = false;
  } else if (next_scan_cycle != k_unknown_next_scan) {
    m_gids_storage_issue_next_scan_cycle = next_scan_cycle;
  } else {
    m_gids_storage_issue_next_scan_cycle = k_unknown_next_scan;
  }
}

void gids_backend_t::cycle_gids_dirty_read_issues() {
  for (std::deque<gids_dirty_read_issue_event_t *>::iterator it =
           m_gids_dirty_read_issue_events.begin();
       it != m_gids_dirty_read_issue_events.end();) {
    gids_dirty_read_issue_event_t *event = *it;
    if (!issue_gids_dirty_read_after_writeback(event)) {
      ++it;
      continue;
    }
    it = m_gids_dirty_read_issue_events.erase(it);
    delete event;
  }
}

void gids_backend_t::cycle_gids_fill_commits() {
  for (std::deque<gids_fill_commit_event_t *>::iterator it =
           m_gids_fill_commit_events.begin();
       it != m_gids_fill_commit_events.end();) {
    gids_fill_commit_event_t *event = *it;
    if (!finish_gids_fill_commit(event)) {
      ++it;
      continue;
    }
    it = m_gids_fill_commit_events.erase(it);
    delete event;
  }
}

void gids_backend_t::cycle_gids_storage_write_completions() {
  const unsigned long long k_unknown_next_scan = ~0ULL;
  if (m_gids_storage_write_completion_events.empty()) {
    m_gids_storage_write_completion_next_scan_cycle = 0;
    m_gids_storage_write_completion_force_scan = false;
    m_gids_storage_write_completion_ready_events.clear();
    return;
  }

  bool has_targeted_events =
      !m_gids_storage_write_completion_ready_events.empty();
  bool full_scan_due =
      m_gids_storage_write_completion_next_scan_cycle != k_unknown_next_scan &&
      (m_gids_storage_write_completion_next_scan_cycle == 0 ||
       m_gids_storage_write_completion_next_scan_cycle <= now());
  if (!m_gids_storage_write_completion_force_scan && !has_targeted_events &&
      !full_scan_due) {
    return;
  }
  bool full_scan =
      m_gids_storage_write_completion_force_scan || full_scan_due;
  m_gids_storage_write_completion_force_scan = false;
  unsigned long long next_scan_cycle =
      full_scan ? k_unknown_next_scan
                : m_gids_storage_write_completion_next_scan_cycle;
  auto note_next_scan = [&next_scan_cycle](unsigned long long cycle) {
    if (cycle == 0) return;
    if (cycle < next_scan_cycle) next_scan_cycle = cycle;
  };

  auto process_completion =
      [this, &note_next_scan](gids_storage_write_completion_event_t *event)
          -> bool {
    if (!event) return true;
    event->queued_for_dependency_wake = false;
    m_gids_storage_write_completion_ready_events.erase(event);
    if (event->ready_cycle > now()) {
      note_next_scan(event->ready_cycle);
      return false;
    }
    unsigned long long dependency_ready = event->ready_cycle;
    if (!gids_control_dependencies_ready(event->control_dependencies,
                                         &dependency_ready)) {
      if (!event->waiter_registered) {
        register_gids_storage_write_completion_waiters(event);
      }
      return false;
    }
    unregister_gids_storage_write_completion_waiters(event);
    return finish_gids_storage_write_completion(event);
  };

  auto erase_completion =
      [this](gids_storage_write_completion_event_t *event) {
    if (!event) return;
    unregister_gids_storage_write_completion_waiters(event);
    m_gids_storage_write_completion_ready_events.erase(event);
    std::map<gids_storage_write_completion_event_t *,
             std::list<gids_storage_write_completion_event_t *>::iterator>::
        iterator found = m_gids_storage_write_completion_iters.find(event);
    if (found != m_gids_storage_write_completion_iters.end()) {
      m_gids_storage_write_completion_events.erase(found->second);
      m_gids_storage_write_completion_iters.erase(found);
    }
    delete event;
  };

  if (full_scan) {
    for (std::list<gids_storage_write_completion_event_t *>::iterator it =
             m_gids_storage_write_completion_events.begin();
         it != m_gids_storage_write_completion_events.end();) {
      gids_storage_write_completion_event_t *event = *it;
      std::list<gids_storage_write_completion_event_t *>::iterator current =
          it++;
      if (event && event->waiter_registered &&
          event->pending_dependencies > 0 &&
          !event->queued_for_dependency_wake) {
        continue;
      }
      if (process_completion(event)) {
        unregister_gids_storage_write_completion_waiters(event);
        m_gids_storage_write_completion_ready_events.erase(event);
        m_gids_storage_write_completion_iters.erase(event);
        m_gids_storage_write_completion_events.erase(current);
        delete event;
      }
    }
  } else {
    std::vector<gids_storage_write_completion_event_t *> ready_events(
        m_gids_storage_write_completion_ready_events.begin(),
        m_gids_storage_write_completion_ready_events.end());
    m_gids_storage_write_completion_ready_events.clear();
    for (size_t i = 0; i < ready_events.size(); ++i) {
      gids_storage_write_completion_event_t *event = ready_events[i];
      if (m_gids_storage_write_completion_iters.find(event) ==
          m_gids_storage_write_completion_iters.end()) {
        continue;
      }
      if (process_completion(event)) {
        erase_completion(event);
      }
    }
  }

  if (m_gids_storage_write_completion_events.empty()) {
    m_gids_storage_write_completion_next_scan_cycle = 0;
  } else {
    m_gids_storage_write_completion_next_scan_cycle = next_scan_cycle;
  }
}

void gids_backend_t::cycle_gids_replay_completions() {
  for (std::deque<gids_replay_completion_event_t *>::iterator it =
           m_gids_replay_completion_events.begin();
       it != m_gids_replay_completion_events.end();) {
    gids_replay_completion_event_t *event = *it;
    if (!finish_gids_replay_completion(event)) {
      ++it;
      continue;
    }
    it = m_gids_replay_completion_events.erase(it);
    delete event;
  }
}

void gids_backend_t::cycle_gids_swarmio_commit_queues() {
  if (!gids_storage_uses_swarmio_artifact()) return;
  gids_global_queue_state_t &qs = gids_queue_state();
  if (qs.swarmio_commit_total_occupancy == 0 ||
      now() < qs.swarmio_commit_next_release_cycle) {
    return;
  }
  unsigned long long next_release_cycle = ~0ULL;
  for (size_t i = 0; i < qs.swarmio_commit_queue_releases.size(); ++i) {
    std::deque<unsigned long long> &releases =
        qs.swarmio_commit_queue_releases[i];
    while (!releases.empty() && releases.front() <= now()) {
      assert(qs.swarmio_commit_total_occupancy > 0);
      releases.pop_front();
      qs.swarmio_commit_total_occupancy--;
    }
    if (!releases.empty()) {
      next_release_cycle = std::min(next_release_cycle, releases.front());
    }
  }
  qs.swarmio_commit_next_release_cycle = next_release_cycle;
  assert((qs.swarmio_commit_total_occupancy == 0) ==
         (qs.swarmio_commit_next_release_cycle == ~0ULL));
}

void gids_backend_t::cycle_gids_storage_writes() {
  for (std::multimap<unsigned long long,
                     gids_storage_write_event_t>::iterator it =
           m_gids_storage_writes.begin();
       it != m_gids_storage_writes.end();) {
    gids_storage_write_event_t &event = it->second;
    if (event.ready_cycle > now()) {
      break;
    }
    if (!event.trace_storage_ready) {
      trace_gids_io(event.trace_io_id, "storage_ready", event.ready_cycle,
                    0, event.queue_id);
      event.trace_storage_ready = true;
    }
    mem_fetch *async_owner = event.req ? event.req : event.poll_owner;
    if (async_owner && async_owner->gids_async_token &&
        !m_gpu->gids_async.data_visible(m_gpu, async_owner)) {
      gids_storage_write_event_t retry = event;
      retry.ready_cycle = now() + 1;
      it = m_gids_storage_writes.erase(it);
      m_gids_storage_writes.insert(std::make_pair(retry.ready_cycle, retry));
      continue;
    }
    if (gids_completion_cq_full(event.queue_id)) {
      gids_storage_write_event_t retry_event = event;
      retry_event.ready_cycle = std::max(retry_event.ready_cycle, now() + 1);
      it = m_gids_storage_writes.erase(it);
      m_gids_storage_writes.insert(
          std::make_pair(retry_event.ready_cycle, retry_event));
      continue;
    }
    if (!event.swarmio_commit_done &&
        gids_swarmio_commit_queue_full(event.worker_id)) {
      gids_storage_write_event_t retry_event = event;
      account_gids_swarmio_commit_queue_wait(retry_event.worker_id, now(),
                                             &retry_event.ready_cycle);
      retry_event.ready_cycle = std::max(retry_event.ready_cycle, now() + 1);
      it = m_gids_storage_writes.erase(it);
      m_gids_storage_writes.insert(
          std::make_pair(retry_event.ready_cycle, retry_event));
      continue;
    }
    unsigned long long completion_cycle = std::max(event.ready_cycle, now());
    if (!event.swarmio_commit_done) {
      gids_control_capture_cursor_t commit_control_begin =
          begin_gids_control_dependency_capture();
      unsigned long long old_virtual_warp_key =
          m_gids_virtual_warp_key_override;
      if (event.virtual_warp_key != 0) {
        m_gids_virtual_warp_key_override = event.virtual_warp_key;
      }
      if (!apply_gids_swarmio_commit(event.queue_id, event.worker_id,
                                     completion_cycle, &completion_cycle)) {
        m_gids_virtual_warp_key_override = old_virtual_warp_key;
        std::vector<gids_control_event_t *> control_deps =
            finish_gids_control_dependency_capture(commit_control_begin);
        release_gids_control_dependencies(&control_deps);
        gids_storage_write_event_t retry_event = event;
        retry_event.ready_cycle = std::max(completion_cycle, now() + 1);
        it = m_gids_storage_writes.erase(it);
        m_gids_storage_writes.insert(
            std::make_pair(retry_event.ready_cycle, retry_event));
        continue;
      }
      m_gids_virtual_warp_key_override = old_virtual_warp_key;
      event.swarmio_commit_done = true;
      event.swarmio_commit_ready_cycle = completion_cycle;
      event.swarmio_commit_dependencies =
          finish_gids_control_dependency_capture(commit_control_begin);
    } else {
      completion_cycle =
          std::max(completion_cycle, event.swarmio_commit_ready_cycle);
    }
    mem_fetch *completion_owner = event.req ? event.req : event.poll_owner;
    unsigned long long poll_start_cycle = completion_cycle;
    if (event.cq_poll_group_id != ~0ULL) {
      std::map<unsigned long long, unsigned long long>::iterator barrier_it =
          m_gids_direct_batch_poll_barrier_cycle.find(event.cq_poll_group_id);
      std::map<unsigned long long, unsigned long long>::iterator group_it =
          m_gids_direct_batch_poll_next_cycle.find(event.cq_poll_group_id);
      if (group_it != m_gids_direct_batch_poll_next_cycle.end() &&
          group_it->second == ~0ULL) {
        gids_storage_write_event_t wait_event = event;
        it = m_gids_storage_writes.erase(it);
        m_gids_direct_poll_group_waiting_storage_writes
            [wait_event.cq_poll_group_id].push_back(wait_event);
        m_gids_direct_poll_group_waiters++;
        continue;
      }
      poll_start_cycle =
          event.cq_poll_start_cycle == 0
              ? completion_cycle
              : std::max(event.cq_poll_start_cycle, completion_cycle);
      if (barrier_it != m_gids_direct_batch_poll_barrier_cycle.end() &&
          barrier_it->second != 0) {
        unsigned long long before_barrier = poll_start_cycle;
        poll_start_cycle = std::max(poll_start_cycle, barrier_it->second);
        if (m_gids_direct_io_mode && poll_start_cycle > before_barrier) {
          record_gids_direct_poll_token_stage(
              before_barrier, poll_start_cycle,
              m_gids_direct_io_poll_token_group_barrier_wait_cycles,
              m_gids_direct_io_poll_token_group_barrier_wait_max_cycles);
        }
      }
      unsigned long long &group_next =
          m_gids_direct_batch_poll_next_cycle[event.cq_poll_group_id];
      if (group_next > poll_start_cycle) {
        unsigned long long before_cursor = poll_start_cycle;
        poll_start_cycle = group_next;
        if (m_gids_direct_io_mode) {
          record_gids_direct_poll_token_stage(
              before_cursor, poll_start_cycle,
              m_gids_direct_io_poll_token_group_cursor_wait_cycles,
              m_gids_direct_io_poll_token_group_cursor_wait_max_cycles);
        }
      }
    }
    unsigned long long old_completion_virtual_warp_key =
        m_gids_virtual_warp_key_override;
    if (event.virtual_warp_key != 0) {
      m_gids_virtual_warp_key_override = event.virtual_warp_key;
    }
    gids_control_capture_cursor_t control_begin =
        begin_gids_control_dependency_capture();
    const unsigned long long old_trace_io_id = m_gids_trace_active_io_id;
    m_gids_trace_active_io_id = event.trace_io_id;
    unsigned long long protocol_ready =
        apply_gids_completion_protocol(event.queue_id, completion_cycle, true,
                                       completion_owner, event.sq_sequence,
                                       poll_start_cycle,
                                       event.cq_poll_group_id, event.cid_id);
    m_gids_trace_active_io_id = old_trace_io_id;
    m_gids_virtual_warp_key_override = old_completion_virtual_warp_key;
    std::vector<gids_control_event_t *> control_deps =
        finish_gids_control_dependency_capture(control_begin);
    control_deps.insert(control_deps.end(),
                        event.swarmio_commit_dependencies.begin(),
                        event.swarmio_commit_dependencies.end());
    enqueue_gids_storage_write_completion(event.arrival_cycle, protocol_ready,
                                          event.req, event.storage_page,
                                          event.queue_id, event.worker_id, true,
                                          event.is_write,
                                          control_deps,
                                          event.enqueue_dirty_read_after_writeback,
                                          event.dirty_read_arrival_cycle,
                                          event.dirty_read_storage_page,
                                          event.dirty_read_queue_id,
                                          event.dirty_read_slot,
                                          event.poll_owner,
                                          event.direct_producer,
                                          event.virtual_warp_key,
                                          event.direct_virtual_index,
                                          event.cid_id,
                                          event.flush_slot);
    it = m_gids_storage_writes.erase(it);
  }
}

void gids_backend_t::cycle_gids_fills() {
  typedef std::multimap<unsigned long long, gids_fill_event_t>::iterator
      fill_iterator;
  auto requeue_fill = [this](fill_iterator current,
                             gids_fill_event_t event) -> fill_iterator {
    if (event.ready_cycle <= now()) event.ready_cycle = now() + 1;
    fill_iterator next = m_gids_fills.erase(current);
    m_gids_fills.insert(std::make_pair(event.ready_cycle, event));
    return next;
  };

  for (fill_iterator it = m_gids_fills.begin();
       it != m_gids_fills.end();) {
    gids_fill_event_t &event = it->second;
    if (event.ready_cycle > now()) {
      break;
    }
    if (!event.trace_storage_ready) {
      trace_gids_io(event.trace_io_id, "storage_ready", event.ready_cycle,
                    0, event.queue_id);
      event.trace_storage_ready = true;
    }
    if (m_gids_dma_before_cq) {
      if (event.dma_visibility_token == 0) {
        if (gids_dram_cache_queue_full()) {
          gids_fill_event_t retry = event;
          retry.ready_cycle = now() + 1;
          it = requeue_fill(it, retry);
          continue;
        }
        event.dma_visibility_token = ++m_gids_dma_visibility_started;
        m_gids_dma_visibility_ready[event.dma_visibility_token] = 0;
        schedule_gids_dram_cache_fill(event, now());
      }
      // Construct the CQ protocol now so GPU polling remains active throughout
      // DMA. Its CQ_ENTRY issue (not the poller) is gated on actual DMA response.
    }
    if (m_gids_bam_io_consistency_second_read &&
        event.first_completion_done && !event.second_read_issued) {
      unsigned long long dependency_ready = now();
      if (!gids_control_dependencies_ready(event.second_read_dependencies,
                                           &dependency_ready)) {
        gids_fill_event_t retry_event = event;
        retry_event.ready_cycle = std::max(dependency_ready, now() + 1);
        it = requeue_fill(it, retry_event);
        continue;
      }
      release_gids_control_dependencies(&event.second_read_dependencies);
      if (!event.second_read_pc_queue_issued) {
        m_gids_storage_read_completions++;
        release_gids_storage(event.queue_id, event.worker_id);
        record_gids_storage_completion_cycle(
            std::max(event.ready_cycle, dependency_ready), false);
        gids_control_capture_cursor_t pc_queue_begin =
            begin_gids_control_dependency_capture();
        unsigned long long pc_queue_ready =
            apply_gids_bam_second_read_pc_queue(
                event.queue_id, std::max(event.ready_cycle, dependency_ready),
                event.poll_owner);
        event.second_read_dependencies =
            finish_gids_control_dependency_capture(pc_queue_begin);
        gids_fill_event_t retry_event = event;
        retry_event.ready_cycle = pc_queue_ready;
        retry_event.dispatch_cycle = pc_queue_ready;
        retry_event.second_read_pc_queue_issued = true;
        it = requeue_fill(it, retry_event);
        continue;
      }
      gids_bam_queue_status_t second_read_bam_status;
      bool second_bam_queue_full =
          gids_bam_queue_full(event.queue_id, false,
                              &second_read_bam_status);
      bool second_sq_only_full = second_bam_queue_full &&
                                  second_read_bam_status.sq_full &&
                                  !second_read_bam_status.cq_full &&
                                  !second_read_bam_status.cid_full &&
                                  !second_read_bam_status.invalid;
      if (second_bam_queue_full && !second_sq_only_full) {
        m_gids_backend_full++;
        m_gids_queue_full++;
        unsigned long long retry_base = std::max(event.ready_cycle, now());
        unsigned long long wait_ready =
            schedule_gids_bam_queue_resource_wait_ready(
                retry_base, event.queue_id,
                event.second_read_retry_sleep_cycles, event.poll_owner,
                second_read_bam_status);
        gids_fill_event_t retry_event = event;
        retry_event.ready_cycle = std::max(wait_ready, now() + 1);
        retry_event.second_read_retry_sleep_cycles =
            std::min(256ULL,
                     std::max(8ULL,
                              event.second_read_retry_sleep_cycles * 2));
        it = requeue_fill(it, retry_event);
        continue;
      }
      event.second_read_retry_sleep_cycles = 8;
      unsigned long long issue_cycle = std::max(event.ready_cycle, now());
      m_gids_bam_io_consistency_second_reads++;
      m_gids_storage_read_requests++;
      if (m_gids_dma_before_cq) {
        m_gids_dma_visibility_ready.erase(event.dma_visibility_token);
      }
      unsigned second_worker_id = gids_swarmio_worker_for_queue(event.queue_id);
      gids_control_capture_cursor_t control_begin =
          begin_gids_control_dependency_capture();
      issue_cycle = apply_gids_bam_second_read_command_update(
          event.queue_id, issue_cycle, event.poll_owner);
      std::vector<gids_control_event_t *> control_deps =
          finish_gids_control_dependency_capture(control_begin);
      enqueue_gids_storage_issue(
          issue_cycle, event.dispatch_cycle, NULL, event.storage_page,
          m_gids_cache_page_size, event.queue_id, second_worker_id, event.slot,
          false, false, ~0ULL, control_deps, false, 0, 0, 0, 0,
          true, true, event.poll_owner, true, false, 0, ~0ULL, NULL, 0,
          false, ~0U, event.cid_id);
      it = m_gids_fills.erase(it);
      continue;
    }
    if (!m_gids_dma_before_cq && gids_dram_cache_queue_full()) {
      m_gids_dram_cache_full++;
      it = requeue_fill(it, event);
      continue;
    }
    if (gids_completion_cq_full(event.queue_id)) {
      it = requeue_fill(it, event);
      continue;
    }
    if (!event.swarmio_commit_done &&
        gids_swarmio_commit_queue_full(event.worker_id)) {
      gids_fill_event_t retry_event = event;
      account_gids_swarmio_commit_queue_wait(retry_event.worker_id, now(),
                                             &retry_event.ready_cycle);
      it = requeue_fill(it, retry_event);
      continue;
    }
    unsigned long long completion_cycle = std::max(event.ready_cycle, now());
    if (!event.swarmio_commit_done) {
      gids_control_capture_cursor_t commit_control_begin =
          begin_gids_control_dependency_capture();
      if (!apply_gids_swarmio_commit(event.queue_id, event.worker_id,
                                     completion_cycle, &completion_cycle)) {
        std::vector<gids_control_event_t *> control_deps =
            finish_gids_control_dependency_capture(commit_control_begin);
        release_gids_control_dependencies(&control_deps);
        gids_fill_event_t retry_event = event;
        retry_event.ready_cycle = std::max(completion_cycle, now() + 1);
        it = requeue_fill(it, retry_event);
        continue;
      }
      event.swarmio_commit_done = true;
      event.swarmio_commit_ready_cycle = completion_cycle;
      event.swarmio_commit_dependencies =
          finish_gids_control_dependency_capture(commit_control_begin);
    } else {
      completion_cycle =
          std::max(completion_cycle, event.swarmio_commit_ready_cycle);
    }
    bool release_cid =
        !(m_gids_bam_io_consistency_second_read &&
          !event.first_completion_done && !event.second_read_issued);
    unsigned long long poll_start_cycle = completion_cycle;
    if (event.cq_poll_group_id != ~0ULL) {
      std::map<unsigned long long, unsigned long long>::iterator barrier_it =
          m_gids_direct_batch_poll_barrier_cycle.find(event.cq_poll_group_id);
      std::map<unsigned long long, unsigned long long>::iterator group_it =
          m_gids_direct_batch_poll_next_cycle.find(event.cq_poll_group_id);
      if (group_it != m_gids_direct_batch_poll_next_cycle.end() &&
          group_it->second == ~0ULL) {
        gids_fill_event_t wait_event = event;
        it = m_gids_fills.erase(it);
        m_gids_direct_poll_group_waiting_fills[wait_event.cq_poll_group_id]
            .push_back(wait_event);
        m_gids_direct_poll_group_waiters++;
        continue;
      }
      poll_start_cycle =
          event.cq_poll_start_cycle == 0
              ? completion_cycle
              : std::max(event.cq_poll_start_cycle, completion_cycle);
      if (barrier_it != m_gids_direct_batch_poll_barrier_cycle.end() &&
          barrier_it->second != 0) {
        unsigned long long before_barrier = poll_start_cycle;
        poll_start_cycle = std::max(poll_start_cycle, barrier_it->second);
        if (m_gids_direct_io_mode && poll_start_cycle > before_barrier) {
          record_gids_direct_poll_token_stage(
              before_barrier, poll_start_cycle,
              m_gids_direct_io_poll_token_group_barrier_wait_cycles,
              m_gids_direct_io_poll_token_group_barrier_wait_max_cycles);
        }
      }
      unsigned long long &group_next =
          m_gids_direct_batch_poll_next_cycle[event.cq_poll_group_id];
      if (group_next > poll_start_cycle) {
        unsigned long long before_cursor = poll_start_cycle;
        poll_start_cycle = group_next;
        if (m_gids_direct_io_mode) {
          record_gids_direct_poll_token_stage(
              before_cursor, poll_start_cycle,
              m_gids_direct_io_poll_token_group_cursor_wait_cycles,
              m_gids_direct_io_poll_token_group_cursor_wait_max_cycles);
        }
      }
    }
    gids_control_capture_cursor_t control_begin =
        begin_gids_control_dependency_capture();
    const unsigned long long old_dma_token = m_gids_active_dma_visibility_token;
    m_gids_active_dma_visibility_token = event.dma_visibility_token;
    const unsigned long long old_trace_io_id = m_gids_trace_active_io_id;
    m_gids_trace_active_io_id = event.trace_io_id;
    unsigned long long protocol_ready = apply_gids_completion_protocol(
        event.queue_id, completion_cycle, release_cid, event.poll_owner,
        event.sq_sequence, poll_start_cycle, event.cq_poll_group_id,
        event.cid_id);
    m_gids_active_dma_visibility_token = old_dma_token;
    m_gids_trace_active_io_id = old_trace_io_id;
    std::vector<gids_control_event_t *> control_deps =
        finish_gids_control_dependency_capture(control_begin);
    control_deps.insert(control_deps.end(),
                        event.swarmio_commit_dependencies.begin(),
                        event.swarmio_commit_dependencies.end());
    if (m_gids_bam_io_consistency_second_read &&
        !event.first_completion_done && !event.second_read_issued) {
      gids_fill_event_t retry_event = event;
      retry_event.ready_cycle = protocol_ready;
      retry_event.dispatch_cycle = protocol_ready;
      retry_event.first_completion_done = true;
      retry_event.second_read_pc_queue_issued = false;
      retry_event.second_read_dependencies = control_deps;
      it = requeue_fill(it, retry_event);
      continue;
    }
    gids_fill_event_t fill = event;
    fill.ready_cycle = protocol_ready;
    enqueue_gids_fill_commit(fill, release_cid, control_deps);
    it = m_gids_fills.erase(it);
  }
}

unsigned gids_backend_t::gids_control_traffic_origin(
    gids_control_event_kind_t kind) const {
  return kind == GIDS_CONTROL_CQ_ENTRY ||
                 kind == GIDS_CONTROL_SWARMIO_COMMIT_DESC ||
                 kind == GIDS_CONTROL_SWARMIO_SQ_FETCH
             ? GIDS_ORIGIN_DEVICE_CONTROL : GIDS_ORIGIN_GPU_CONTROL;
}

bool gids_backend_t::gids_control_is_atomic(const gids_control_event_t *event) const {
  if (!event->is_write) return false;
  switch (event->kind) {
    case GIDS_CONTROL_BAM_PAGE_STATE:
    case GIDS_CONTROL_BAM_REFCOUNT:
    case GIDS_CONTROL_BAM_SLOT_LOCK:
    case GIDS_CONTROL_BAM_CLOCK_HAND:
    case GIDS_CONTROL_BAM_QUEUE_TICKET:
    case GIDS_CONTROL_BAM_QUEUE_LOCK:
    case GIDS_CONTROL_BAM_CID_TICKET:
    case GIDS_CONTROL_BAM_CID_STATE:
    case GIDS_CONTROL_BAM_CQ_POS_LOCK:
    case GIDS_CONTROL_BAM_CQ_TAIL:
    case GIDS_CONTROL_BAM_CQ_HEAD_MARK:
    case GIDS_CONTROL_BAM_PC_Q_LOCK:
      return true;
    case GIDS_CONTROL_BAM_EXTRA_READS:
      // BaM's statistics words (extra_reads, ctrl_counter, the range
      // counters) are `fetch_add`s; GIDS_BAM_STAT_ATOMICS=1 lets them take
      // the RMW gate.  Historically these writes were plain stores.
      return m_gids_bam_stat_atomics;
    default:
      return false;
  }
}

bool gids_backend_t::issue_gids_control_native(
    gids_backend_t::gids_control_event_t *event) {
  if (!event || !gids_control_uses_native()) return true;
  event->response_wait = gids_control_event_t::RESPONSE_NONE;
  if (event->dispatch_cycle > now()) return true;
  if (event->dma_visibility_token != 0 && !event->issue_started) {
    const unsigned long long dma_ready =
        m_gids_dma_visibility_ready.at(event->dma_visibility_token);
    if (dma_ready == 0 || dma_ready > now()) {
      if (event->dma_gate_wait_start == ~0ULL) event->dma_gate_wait_start = now();
      event->next_issue_cycle = now() + 1;
      if (dma_ready == 0) event->response_wait = gids_control_event_t::RESPONSE_DMA;
      return false;
    }
    event->dispatch_cycle = std::max(event->dispatch_cycle, dma_ready);
    if (event->dma_gate_wait_start != ~0ULL) {
      m_gids_dma_cq_gate_wait_cycles += now() - event->dma_gate_wait_start;
      event->dma_gate_wait_start = ~0ULL;
    }
  }
  if (!event->issue_after_events.empty()) {
    bool waiting_for_dependency = false;
    bool waiting_for_unknown_dependency = false;
    unsigned long long next_dependency_check = ~0ULL;
    unsigned long long latest_dependency_ready = event->dispatch_cycle;
    for (size_t i = 0; i < event->issue_after_events.size(); ++i) {
      gids_control_event_t *dependency = event->issue_after_events[i];
      if (!dependency) continue;
      if (dependency->ready_cycle == 0 || dependency->ready_cycle > now()) {
        waiting_for_dependency = true;
        if (dependency->ready_cycle == 0) {
          waiting_for_unknown_dependency = true;
        } else {
          unsigned long long candidate = dependency->ready_cycle;
          if (candidate < next_dependency_check) {
            next_dependency_check = candidate;
          }
        }
      } else {
        latest_dependency_ready =
            std::max(latest_dependency_ready, dependency->ready_cycle);
      }
    }
    if (waiting_for_dependency) {
      if (event->issue_dependency_wait_start == ~0ULL) {
        event->issue_dependency_wait_start = now();
        m_gids_control_issue_dependency_wait_events++;
      }
      if (waiting_for_unknown_dependency &&
          register_gids_control_issue_waiter(event)) {
        event->next_issue_cycle = ~0ULL;
      } else {
        event->next_issue_cycle =
            next_dependency_check == ~0ULL ? now() + 1 : next_dependency_check;
      }
      return false;
    }
    if (event->issue_dependency_wait_start != ~0ULL) {
      unsigned long long wait_cycles = now() - event->issue_dependency_wait_start;
      m_gids_control_issue_dependency_wait_cycles += wait_cycles;
      m_gids_control_issue_dependency_max_wait_cycles =
          std::max(m_gids_control_issue_dependency_max_wait_cycles,
                   wait_cycles);
      event->issue_dependency_wait_start = ~0ULL;
    }
    event->dispatch_cycle =
        std::max(event->dispatch_cycle, latest_dependency_ready);
    release_gids_control_issue_dependencies(event);
    if (event->dispatch_cycle > now()) return true;
  }
  if (event->has_warp_key && !event->warp_dispatch_paced) {
    unsigned long long &warp_next =
        s_gids_control_warp_next_dispatch[event->warp_key];
    unsigned long long ordered_dispatch =
        std::max(event->dispatch_cycle, warp_next);
    unsigned long long wait =
        ordered_dispatch >= event->dispatch_cycle
            ? ordered_dispatch - event->dispatch_cycle
            : 0;
    event->dispatch_cycle = ordered_dispatch;
    warp_next = event->dispatch_cycle + 1;
    event->warp_dispatch_paced = true;
    m_gids_control_warp_ordered_events++;
    m_gids_control_warp_issue_wait_cycles += wait;
    m_gids_control_warp_max_issue_wait_cycles =
        std::max(m_gids_control_warp_max_issue_wait_cycles, wait);
    if (event->dispatch_cycle > now()) return true;
  }
  if (event->next_issue_cycle > now()) return false;
  if (m_gids_metadata_atomic_serialization && gids_control_is_atomic(event) &&
      !event->atomic_gate_owned && !event->atomic_gate_released_early &&
      event->issued_chunks < event->total_chunks) {
    const bool enqueue = m_gids_metadata_atomic_unit_fifo && !event->atomic_gate_queued;
    if (!g_gids_metadata_atomic_gate.acquire(gids_atomic_gate_key(event->addr), event, enqueue)) {
      if (enqueue) {
        event->atomic_gate_queued = true;
        ++m_gids_atomic_fifo_enqueues;
      }
      ++m_gids_atomic_contentions;
      if (event->atomic_contention_start == ~0ULL) {
        event->atomic_contention_start = now();
        ++m_gids_atomic_contended_events;
        trace_gids_control(event, "atomic_contention_begin", now());
      }
      event->response_wait = gids_control_event_t::RESPONSE_ADDRESS;
      event->next_issue_cycle = now() + 1;
      return false;
    }
    event->atomic_gate_owned = true;
    event->atomic_gate_queued = false;
    event->atomic_gate_released_early = false;
    ++m_gids_atomic_acquires;
    if (m_gids_metadata_atomic_unit_cycles) {
      event->atomic_gate_unit_release_cycle = now() + m_gids_metadata_atomic_unit_cycles;
      m_gids_atomic_unit_release_calendar.insert(
          std::make_pair(event->atomic_gate_unit_release_cycle, event));
    }
    if (event->atomic_contention_start != ~0ULL) {
      const unsigned long long wait_cycles =
          now() - event->atomic_contention_start;
      m_gids_atomic_wait_cycles += wait_cycles;
      if (gids_control_is_bam_stat_atomic(event)) {
        // GIDS_BAM_STAT_ATOMICS evidence: the statistics words' share of
        // the RMW-gate queueing.
        m_gids_bam_stat_atomic_serialized_waits++;
        m_gids_bam_stat_atomic_serialized_wait_cycles += wait_cycles;
      }
      event->atomic_contention_start = ~0ULL;
    }
    trace_gids_control(event, "atomic_acquire", now());
  }

  while (event->issued_chunks < event->total_chunks) {
    const unsigned phase_chunks = event->atomic_phase_chunks;
    if (phase_chunks && event->issued_chunks >= phase_chunks &&
        event->completed_chunks < phase_chunks) {
      event->next_issue_cycle = now() + 1;
      event->response_wait = gids_control_event_t::RESPONSE_READ;
      return false;
    }
    const bool chunk_is_write = phase_chunks
        ? event->issued_chunks >= phase_chunks : event->is_write;
    if (phase_chunks && chunk_is_write && !event->atomic_write_phase_started) {
      if ((m_gids_metadata_atomic_serialization &&
           !(event->atomic_gate_owned || event->atomic_gate_released_early)) ||
          event->completed_chunks < phase_chunks ||
          !event->atomic_read_ready_cycle || event->atomic_read_ready_cycle > now()) {
        ++m_gids_atomic_ordering_violations;
        fprintf(stderr, "GIDS atomic write-before-read-response violation\n");
        abort();
      }
      // Eligibility is checked again until a chunk is accepted below.
    }
    const unsigned chunk_index = phase_chunks
        ? event->issued_chunks % phase_chunks : event->issued_chunks;
    unsigned long long offset =
        static_cast<unsigned long long>(chunk_index) *
        m_gids_control_native_req_bytes;
    const unsigned long long va = event->addr + offset;
    unsigned long long addr = gids_region_pa(va);
    unsigned long long remaining = event->bytes - offset;
    unsigned chunk_bytes =
        static_cast<unsigned>(std::min<unsigned long long>(
            remaining, m_gids_control_native_req_bytes));
    unsigned target_partition_id = m_partition_id;
    if (m_gpu) {
      target_partition_id =
          m_gpu->gids_memory_partition_for_addr(addr, event->tpc);
    }
    memory_partition_unit *target_partition =
        m_gpu ? m_gpu->gids_memory_partition_for_addr_ptr(addr, event->tpc)
              : NULL;
    if (!target_partition) target_partition = m_memory_partition_unit;
    if (target_partition_id >= m_gids_control_native_target_read_chunks.size()) {
      size_t new_size = static_cast<size_t>(target_partition_id) + 1;
      m_gids_control_native_target_read_chunks.resize(new_size, 0);
      m_gids_control_native_target_write_chunks.resize(new_size, 0);
      m_gids_control_native_target_rejections.resize(new_size, 0);
    }
    bool accepted = false;
    bool via_l2 = false;
    if (m_gids_native_l2_control && event->has_warp_key &&
        (event->warp_key >> 32) != 0) {
      const unsigned sid = static_cast<unsigned>((event->warp_key >> 32) - 1);
      const unsigned wid = static_cast<unsigned>(event->warp_key & 0xffffffffULL);
      const unsigned num_sms = m_gpu ? m_gpu->get_config().num_shader() : 0;
      // Through the SMs (GIDS_NATIVE_CHILD_PATH) the chunk enters the warp's
      // own SM, whatever cluster the event was booked on (a pin release
      // without a requester carries tpc 0).
      const bool via_sm = native_child_path() != NATIVE_CHILD_CLUSTER_ICNT;
      if (sid < num_sms &&
          (via_sm || m_gpu->getShaderCoreConfig()->sid_to_cluster(sid) == event->tpc)) {
        const unsigned tpc =
            via_sm ? m_gpu->getShaderCoreConfig()->sid_to_cluster(sid) : event->tpc;
        bool unsupported = false;
        accepted = target_partition->issue_gids_native_control_l2(
            this, event, addr, chunk_bytes, chunk_is_write, sid, wid, tpc,
            event->native_refused_since, &unsupported,
            region_placement_heap() ? va : 0);
        via_l2 = !unsupported;
        if (accepted) ++m_gids_control_l2_children;
        else if (via_l2) ++m_gids_control_l2_rejections;
      }
    }
    if (m_gids_native_l2_control && !via_l2) ++m_gids_control_l2_sidecar_fallbacks;
    if (!via_l2) {
      accepted = target_partition->issue_gids_native_dram_access(
            this, event, true, addr, chunk_bytes, chunk_is_write,
            event->tpc,
            static_cast<gids_memory_origin>(gids_control_traffic_origin(event->kind)));
    }
    if (!accepted) {
      if (event->native_refused_since == ~0ULL)
        event->native_refused_since = now();
      m_gids_control_native_rejections++;
      m_gids_control_native_target_rejections[target_partition_id]++;
      if (event->kind < GIDS_CONTROL_EVENT_KIND_COUNT) {
        m_gids_control_kind_native_rejections[
            static_cast<size_t>(event->kind)]++;
        const size_t target_count =
            m_gids_control_native_target_read_chunks.size();
        const size_t flat_index =
            static_cast<size_t>(event->kind) * target_count +
            target_partition_id;
        if (target_count != 0 &&
            flat_index <
                m_gids_control_kind_target_native_rejections.size()) {
          m_gids_control_kind_target_native_rejections[flat_index]++;
        }
      }
      event->next_issue_cycle = now() + 1;
      return false;
    }
    event->native_refused_since = ~0ULL;

    if (!event->issue_started) {
      if (event->dma_visibility_token && !event->dma_gate_issue_checked) {
        ++m_gids_dma_cq_gate_checks;
        const auto ready = m_gids_dma_visibility_ready.find(event->dma_visibility_token);
        if (ready == m_gids_dma_visibility_ready.end() || !ready->second || ready->second > now()) {
          ++m_gids_dma_cq_ordering_violations;
          fprintf(stderr, "GIDS CQ visibility issued before DMA response\n");
          abort();
        }
        event->dma_gate_issue_checked = true;
      }
      event->issue_started = true;
      trace_gids_control(event, "first_issue", now());
      unsigned long long queue_delay =
          now() >= event->dispatch_cycle ? now() - event->dispatch_cycle : 0;
      m_gids_control_memory_queue_delay_cycles += queue_delay;
      m_gids_control_memory_max_queue_delay =
          std::max(m_gids_control_memory_max_queue_delay, queue_delay);
    }
    if (chunk_is_write) {
      m_gids_control_native_write_requests++;
      m_gids_control_native_target_write_chunks[target_partition_id]++;
    } else {
      m_gids_control_native_read_requests++;
      m_gids_control_native_target_read_chunks[target_partition_id]++;
    }
    if (event->kind < GIDS_CONTROL_EVENT_KIND_COUNT) {
      m_gids_control_kind_native_chunks[static_cast<size_t>(event->kind)]++;
      const size_t target_count =
          m_gids_control_native_target_read_chunks.size();
      const size_t flat_index =
          static_cast<size_t>(event->kind) * target_count +
          target_partition_id;
      if (target_count != 0 &&
          flat_index < m_gids_control_kind_target_native_chunks.size()) {
        m_gids_control_kind_target_native_chunks[flat_index]++;
      }
    }
    m_gids_traffic[gids_control_traffic_origin(event->kind)].issue(chunk_bytes, chunk_is_write);
    if (phase_chunks && chunk_is_write && !event->atomic_write_phase_started) {
      trace_gids_control(event, "atomic_write_issue", now());
      event->atomic_write_phase_started = true;
    }
    event->issued_chunks++;
  }
  return true;
}

const void *gids_backend_t::release_gids_atomic_gate(gids_control_event_t *event) {
  const void *granted =
      g_gids_metadata_atomic_gate.release(gids_atomic_gate_key(event->addr), event);
  // FIFO hand-off: the queue head owns the key now; it acquires (and starts
  // its own unit hold) when its partition scans it, this cycle in the
  // pre-pass case.  Its partition is a subscriber of the key (it parked as a
  // RESPONSE_ADDRESS waiter), so the caller's subscriber notification wakes it.
  if (granted) ++m_gids_atomic_fifo_handoffs;
  return granted;
}

void gids_backend_t::begin_gids_atomic_unit_cycle() {
  // GIDS_METADATA_ATOMIC_UNIT_HANDOFF=fifo: timed releases before any
  // partition's control cycle, so every partition sees the same gate state
  // in this simulated cycle and the hand-off costs no partition-order cycle.
  if (!m_gids_metadata_atomic_unit_fifo || !m_gids_metadata_atomic_unit_cycles) return;
  release_gids_atomic_unit_holds(now());
}

void gids_backend_t::release_gids_atomic_unit_holds(unsigned long long current_cycle) {
  // GIDS_METADATA_ATOMIC_UNIT_CYCLES: an L2-slice atomic unit hands the word
  // to the next same-word RMW after its service time; the requester of the
  // released RMW still waits for its own read+write response.
  while (!m_gids_atomic_unit_release_calendar.empty() &&
         m_gids_atomic_unit_release_calendar.begin()->first <= current_cycle) {
    gids_control_event_t *event = m_gids_atomic_unit_release_calendar.begin()->second;
    m_gids_atomic_unit_release_calendar.erase(m_gids_atomic_unit_release_calendar.begin());
    if (!event->atomic_gate_owned) continue;
    release_gids_atomic_gate(event);
    event->atomic_gate_owned = false;
    event->atomic_gate_released_early = true;
    ++m_gids_atomic_releases;
    ++m_gids_atomic_unit_releases;
    trace_gids_control(event, "atomic_unit_release", current_cycle);
    const std::set<gids_backend_t *> subscribers =
        g_gids_response_addresses.subscribers(gids_atomic_gate_key(event->addr));
    for (auto owner : subscribers) owner->notify_gids_control_response_ready();
  }
}

void gids_backend_t::cancel_gids_atomic_unit_release(gids_control_event_t *event) {
  if (!m_gids_metadata_atomic_unit_cycles || !event->atomic_gate_unit_release_cycle) return;
  auto range = m_gids_atomic_unit_release_calendar.equal_range(event->atomic_gate_unit_release_cycle);
  for (auto it = range.first; it != range.second; ++it) {
    if (it->second == event) {
      m_gids_atomic_unit_release_calendar.erase(it);
      break;
    }
  }
  event->atomic_gate_unit_release_cycle = 0;
}

void gids_backend_t::cycle_gids_control_memory() {
  unsigned long long current_cycle = now();
  if (m_gids_metadata_atomic_unit_cycles) release_gids_atomic_unit_holds(current_cycle);
  wake_gids_control_pre_admission_timed(current_cycle);
  promote_gids_control_admission_waiters(current_cycle);
  if (m_gids_control_response_dormant) {
    if (!m_gids_control_force_scan) {
      if (current_cycle >= m_gids_control_response_virtual_next_cycle &&
          m_gids_control_response_last_quiet_cycle != current_cycle) {
        ++m_gids_control_response_quiet_cycles;
        m_gids_control_response_event_checks_avoided +=
            m_gids_control_blocked_events.size();
        m_gids_control_response_last_quiet_cycle = current_cycle;
        m_gids_control_response_virtual_next_cycle = current_cycle + 1;
      }
      return;
    }
    m_gids_control_response_dormant = false;
    ++m_gids_control_response_cohort_wakeups;
    g_gids_response_addresses.erase_owner(this);
    // The physical FIFO bucket did not move while asleep, but the reference
    // first scan would already have requeued it to c+1. A callback between
    // the two owner scans must not make that stale bucket eligible in c.
    if (current_cycle < m_gids_control_response_virtual_next_cycle) {
      std::vector<gids_control_event_t *> cohort;
      gids_control_event_t *event = NULL;
      while (m_gids_control_blocked_events.pop_ready(~0ULL, &event))
        cohort.push_back(event);
      for (auto *waiting : cohort) {
        waiting->dormant_wake_cycle = m_gids_control_response_virtual_next_cycle;
        m_gids_control_blocked_events.push(
            m_gids_control_response_virtual_next_cycle, waiting);
      }
    }
  }
  wake_gids_control_blocked_events(current_cycle);
  if (m_gids_control_events.empty()) {
    if (!m_gids_control_blocked_events.empty()) {
      m_gids_control_next_scan_cycle =
          m_gids_control_blocked_events.next_cycle();
    } else {
      m_gids_control_next_scan_cycle = 0;
    }
    m_gids_control_force_scan = false;
    return;
  }

  if (!m_gids_control_force_scan && m_gids_control_next_scan_cycle != 0 &&
      current_cycle < m_gids_control_next_scan_cycle) {
    return;
  }

  m_gids_control_event_scan_cycles++;
  m_gids_control_force_scan = false;
  unsigned long long next_scan_cycle = ~0ULL;
  auto note_next_scan = [&next_scan_cycle](unsigned long long cycle) {
    if (cycle != 0 && cycle < next_scan_cycle) next_scan_cycle = cycle;
  };

  // This is a lookup-only per-scan scoreboard; no scheduling decision depends
  // on key iteration order.  Hash lookup avoids tree allocation/traversal on
  // the native-HBM rejection hot path while preserving the exact wake cycle.
  std::unordered_map<unsigned long long, unsigned long long>
      blocked_warp_next_scan;
  std::set<unsigned long long> response_blocked_warps;
  std::set<unsigned long long> response_addresses;
  unsigned long long response_waiters = 0;
  unsigned native_rejections_this_cycle = 0;
  const unsigned native_rejection_scan_budget =
      m_config ? std::max(1U, m_config->m_n_mem) : 8U;
  for (std::deque<gids_control_event_t *>::iterator it =
           m_gids_control_events.begin();
       it != m_gids_control_events.end();) {
    gids_control_event_t *event = *it;
    m_gids_control_event_scan_visits++;
    if (event->kind < GIDS_CONTROL_EVENT_KIND_COUNT) {
      m_gids_control_kind_scan_visits[static_cast<size_t>(event->kind)]++;
    }
    bool issued = true;
    if (gids_control_uses_native()) {
      // GIDS_METADATA_ATOMIC_UNIT_HANDOFF=fifo: the queue head already owns its
      // key (release() handed it over) and must issue even when a later RMW of
      // the same warp on the same key was scanned first and parked -- otherwise
      // the two wait on each other and the key never moves again.
      const bool owns_gate =
          event->atomic_gate_owned ||
          (m_gids_metadata_atomic_unit_fifo && event->atomic_gate_queued &&
           g_gids_metadata_atomic_gate.holds(gids_atomic_gate_key(event->addr), event));
      if (gids::v2::defer_for_blocked_warp(
              event->has_warp_key,
              blocked_warp_next_scan.find(event->warp_key) !=
                  blocked_warp_next_scan.end(),
              owns_gate)) {
        m_gids_control_event_blocked_warp_skips++;
        unsigned long long wake_cycle =
            blocked_warp_next_scan[event->warp_key];
        if (m_gids_control_response_wakeup &&
            response_blocked_warps.count(event->warp_key)) {
          event->response_wait = gids_control_event_t::RESPONSE_WARP;
          ++response_waiters;
        }
        note_next_scan(wake_cycle);
        it = m_gids_control_events.erase(it);
        block_gids_control_event_until(event, wake_cycle, true);
        continue;
      }
      bool dispatch_in_future = event->dispatch_cycle > current_cycle;
      issued = issue_gids_control_native(event);
      if (!issued && event->issue_waiter_registered) {
        it = m_gids_control_events.erase(it);
        event->dormant_issue_dependency_wait = true;
        m_gids_control_issue_wait_events.push_back(event);
        std::list<gids_control_event_t *>::iterator inserted =
            m_gids_control_issue_wait_events.end();
        --inserted;
        m_gids_control_issue_wait_iters[event] = inserted;
        continue;
      }
      if (dispatch_in_future || event->dispatch_cycle > current_cycle) {
        m_gids_control_event_future_skips++;
        note_next_scan(event->dispatch_cycle);
        unsigned long long wake_cycle = event->dispatch_cycle;
        it = m_gids_control_events.erase(it);
        block_gids_control_event_until(event, wake_cycle, false);
        note_next_scan(wake_cycle);
        continue;
      } else if (!issued) {
        m_gids_control_event_issue_wait_skips++;
        if (event->kind < GIDS_CONTROL_EVENT_KIND_COUNT) {
          m_gids_control_kind_issue_wait_skips[
              static_cast<size_t>(event->kind)]++;
        }
        note_next_scan(event->next_issue_cycle > current_cycle
                           ? event->next_issue_cycle
                           : current_cycle + 1);
      }
      if (!issued) {
        unsigned long long warp_next_scan =
            event->next_issue_cycle > current_cycle ? event->next_issue_cycle
                                                    : current_cycle + 1;
        if (event->dispatch_cycle > current_cycle &&
            event->dispatch_cycle < warp_next_scan) {
          warp_next_scan = event->dispatch_cycle;
        }
        if (event->has_warp_key) {
          blocked_warp_next_scan[event->warp_key] = warp_next_scan;
          if (m_gids_control_response_wakeup &&
              event->response_wait != gids_control_event_t::RESPONSE_NONE)
            response_blocked_warps.insert(event->warp_key);
          else response_blocked_warps.erase(event->warp_key);
        }
        if (m_gids_control_response_wakeup &&
            event->response_wait != gids_control_event_t::RESPONSE_NONE &&
            warp_next_scan == current_cycle + 1) {
          ++response_waiters;
          if (event->response_wait == gids_control_event_t::RESPONSE_ADDRESS)
            response_addresses.insert(gids_atomic_gate_key(event->addr));
        }
        it = m_gids_control_events.erase(it);
        block_gids_control_event_until(event, warp_next_scan,
                                       event->has_warp_key);
        note_next_scan(warp_next_scan);
        continue;
      }
    }
    if ((gids_control_uses_native() && event->ready_cycle == 0) ||
        event->ready_cycle > current_cycle) {
      if (gids_control_uses_native() && event->ready_cycle == 0 &&
          event->issue_started && event->issued_chunks >= event->total_chunks) {
        it = m_gids_control_events.erase(it);
        event->dormant_native_wait = true;
        event->dormant_wake_cycle = 0;
        m_gids_control_native_wait_events.push_back(event);
        std::list<gids_control_event_t *>::iterator inserted =
            m_gids_control_native_wait_events.end();
        --inserted;
        m_gids_control_native_wait_iters[event] = inserted;
        continue;
      }
      if (event->ready_cycle > current_cycle) {
        note_next_scan(event->ready_cycle);
        unsigned long long wake_cycle = event->ready_cycle;
        it = m_gids_control_events.erase(it);
        block_gids_control_event_until(event, wake_cycle, false);
        note_next_scan(wake_cycle);
        continue;
      }
      ++it;
      if (!issued &&
          ++native_rejections_this_cycle >= native_rejection_scan_budget) {
        note_next_scan(current_cycle + 1);
        break;
      }
      continue;
    }
    if (event->retain_count > 0) {
      m_gids_control_event_retained_ready++;
      if (event->kind < GIDS_CONTROL_EVENT_KIND_COUNT) {
        m_gids_control_kind_retained_ready[
            static_cast<size_t>(event->kind)]++;
      }
      event->dormant_retained = true;
      it = m_gids_control_events.erase(it);
      continue;
    }
    it = m_gids_control_events.erase(it);
    retire_gids_control_event(event);
  }
  if (!m_gids_control_blocked_events.empty()) {
    note_next_scan(m_gids_control_blocked_events.next_cycle());
  }
  if (m_gids_control_events.empty()) {
    if (!m_gids_control_blocked_events.empty()) {
      m_gids_control_next_scan_cycle =
          m_gids_control_blocked_events.next_cycle();
    } else {
      m_gids_control_next_scan_cycle = 0;
    }
    m_gids_control_force_scan = false;
  } else {
    m_gids_control_next_scan_cycle = next_scan_cycle;
  }
  if (m_gids_control_response_wakeup &&
      gids::v2::response_cohort_can_sleep(m_gids_control_blocked_events.size(),
                                         response_waiters,
                                         m_gids_control_events.empty())) {
    m_gids_control_response_dormant = true;
    m_gids_control_response_virtual_next_cycle = current_cycle + 1;
    ++m_gids_control_response_cohort_sleeps;
    for (auto address : response_addresses)
      g_gids_response_addresses.subscribe(address, this);
  }
}

void gids_backend_t::cycle_gids_refcount_releases() {
  for (std::deque<gids_refcount_release_event_t>::iterator it =
           m_gids_refcount_release_events.begin();
       it != m_gids_refcount_release_events.end();) {
    if (it->ready_cycle > now()) {
      ++it;
      continue;
    }
    if (it->slot != ~0U) {
      release_gids_page_ref(it->slot);
    }
    it = m_gids_refcount_release_events.erase(it);
  }
}

bool gids_backend_t::issue_gids_dram_cache_native(
    gids_backend_t::gids_dram_cache_event_t *event) {
  if (!event || !gids_dram_cache_uses_native()) return true;
  if (event->dispatch_cycle > now()) return true;
  if (event->kind == GIDS_DRAM_CACHE_FILL && !event->is_write) {
    printf("GIDS dram cache fill must be a native HBM write: partition=%u "
           "slot=%u page=%llu\n",
           m_partition_id, event->slot, event->storage_page);
    abort();
  }
  if (event->kind == GIDS_DRAM_CACHE_DIRTY_WRITEBACK_READ &&
      event->is_write) {
    printf("GIDS dirty writeback staging must be a native HBM read: "
           "partition=%u slot=%u victim_page=%llu\n",
           m_partition_id, event->slot, event->victim_page);
    abort();
  }

  if (m_gids_native_l2_replay &&
      event->kind == GIDS_DRAM_CACHE_DIRTY_WRITEBACK_READ &&
      !event->dirty_l2_writeback_ready) {
    if (!event->dirty_l2_writeback_started) {
      event->dirty_l2_writeback_started = true;
      event->dirty_l2_writeback_start_cycle = now();
    }
    bool ready = true;
    const unsigned line_bytes = SECTOR_SIZE * SECTOR_CHUNCK_SIZE;
    for (unsigned long long offset = 0; offset < event->bytes; offset += line_bytes) {
      const unsigned long long addr = gids_region_pa(event->addr + offset);
      memory_partition_unit *target = m_gpu->gids_memory_partition_for_addr_ptr(addr, event->tpc);
      assert(target);
      // Evaluate every line even when an earlier line is blocked: independent
      // writebacks overlap, subject to native ports and finite queues.
      if (!target->gids_writeback_l2_line(addr, event->tpc, this)) ready = false;
    }
    if (!ready) return false;
    event->dirty_l2_writeback_ready = true;
    m_gids_dirty_l2_writeback_wait_cycles += now() - event->dirty_l2_writeback_start_cycle;
  }
  if (m_gids_native_l2_replay && event->kind == GIDS_DRAM_CACHE_FILL &&
      !event->issue_started) {
    const unsigned line_bytes = SECTOR_SIZE * SECTOR_CHUNCK_SIZE;
    for (unsigned long long offset = 0; offset < event->bytes; offset += line_bytes) {
      const unsigned long long line_addr = gids_region_pa(event->addr + offset);
      memory_partition_unit *target =
          m_gpu->gids_memory_partition_for_addr_ptr(line_addr, event->tpc);
      if (!target || !target->gids_l2_line_safe_to_invalidate(line_addr, event->tpc)) {
        fprintf(stderr, "GIDS native replay unsafe DMA slot reuse: slot=%u page=%llu addr=%llx\n",
                event->slot, event->storage_page, line_addr);
        abort();
      }
    }
  }
  while (event->issued_chunks < event->total_chunks) {
    if (!event->issue_started) {
      event->issue_started = true;
      unsigned long long queue_delay =
          now() >= event->dispatch_cycle ? now() - event->dispatch_cycle : 0;
      m_gids_dram_cache_queue_delay_cycles += queue_delay;
      m_gids_dram_cache_max_queue_delay =
          std::max(m_gids_dram_cache_max_queue_delay, queue_delay);
    }

    unsigned long long offset =
        static_cast<unsigned long long>(event->issued_chunks) *
        event->native_chunk_bytes;
    const unsigned long long va = event->addr + offset;
    unsigned long long addr = gids_region_pa(va);
    unsigned long long remaining = event->bytes - offset;
    unsigned chunk_bytes =
        static_cast<unsigned>(std::min<unsigned long long>(
            remaining, event->native_chunk_bytes));
    memory_partition_unit *target_partition =
        m_gpu ? m_gpu->gids_memory_partition_for_addr_ptr(addr, event->tpc)
              : NULL;
    if (!target_partition) target_partition = m_memory_partition_unit;
    const unsigned origin = event->kind == GIDS_DRAM_CACHE_HIT_RETURN
                                ? GIDS_ORIGIN_GPU_REPLAY : GIDS_ORIGIN_SSD_DMA;
    const bool replay = m_gids_native_l2_replay && event->kind == GIDS_DRAM_CACHE_HIT_RETURN;
    const bool accepted = replay
        ? target_partition->issue_gids_native_cache_replay(
              this, event, addr, chunk_bytes, event->is_write, event->req, event->tpc,
              event->native_refused_since, region_placement_heap() ? va : 0)
        : target_partition->issue_gids_native_dram_access(
              this, event, false, addr, chunk_bytes, event->is_write,
              event->tpc, static_cast<gids_memory_origin>(origin));
    if (!accepted) {
      if (replay && event->native_refused_since == ~0ULL)
        event->native_refused_since = now();
      m_gids_dram_cache_full++;
      m_gids_dram_cache_native_rejections++;
      return false;
    }
    event->native_refused_since = ~0ULL;

    if (event->is_write) {
      m_gids_dram_cache_native_write_requests++;
    } else {
      m_gids_dram_cache_native_read_requests++;
    }
    if (event->kind == GIDS_DRAM_CACHE_FILL) {
      m_gids_dram_cache_fill_native_write_requests++;
    } else if (event->kind == GIDS_DRAM_CACHE_DIRTY_WRITEBACK_READ) {
      m_gids_dram_cache_writeback_native_read_requests++;
    } else if (event->is_write) {
      m_gids_dram_cache_hit_native_write_requests++;
    } else {
      m_gids_dram_cache_hit_native_read_requests++;
    }
    m_gids_traffic[origin].issue(chunk_bytes, event->is_write);
    event->issued_chunks++;
  }
  return true;
}

bool gids_backend_t::finish_gids_dirty_writeback_read(
    gids_backend_t::gids_dram_cache_event_t *event) {
  unsigned victim_queue_id = event->victim_queue_id;
  unsigned queue_id = event->queue_id;
  bool storage_queue_full = gids_storage_queue_full(victim_queue_id);
  gids_bam_queue_status_t bam_status;
  bool bam_queue_full =
      gids_bam_queue_full(victim_queue_id, true, &bam_status);
  bool worker_queue_full = gids_swarmio_worker_queue_full(victim_queue_id);
  bool sq_only_full = bam_queue_full && bam_status.sq_full &&
                      !bam_status.cq_full && !bam_status.cid_full &&
                      !bam_status.invalid;
  bool bam_queue_blocks_issue = bam_queue_full && !sq_only_full;
  if (storage_queue_full || bam_queue_blocks_issue || worker_queue_full) {
    m_gids_backend_full++;
    m_gids_queue_full++;
    unsigned long long wait_ready = now() + 1;
    if (bam_queue_blocks_issue) {
      wait_ready = schedule_gids_bam_queue_resource_wait_ready(
          now(), victim_queue_id, event->dirty_writeback_retry_sleep_cycles,
          event->req, bam_status);
    }
    event->ready_cycle = std::max(wait_ready, now() + 1);
    unsigned long long sleep_cycles =
        event->dirty_writeback_retry_sleep_cycles == 0
            ? 8
            : event->dirty_writeback_retry_sleep_cycles;
    event->dirty_writeback_retry_sleep_cycles =
        std::min<unsigned long long>(sleep_cycles * 2, 256);
    return false;
  }

  unsigned long long dispatch_cycle = event->ready_cycle;
  unsigned victim_worker_id = gids_swarmio_worker_for_queue(victim_queue_id);
  gids_control_capture_cursor_t control_begin =
      begin_gids_control_dependency_capture();
  unsigned victim_cid_id = ~0U;
  dispatch_cycle =
      apply_gids_bam_cid_allocate(victim_queue_id, dispatch_cycle, event->req,
                                  &victim_cid_id);
  dispatch_cycle = apply_gids_bam_nvm_command_build(
      victim_queue_id, event->slot, dispatch_cycle, true, true, event->req);
  std::vector<gids_control_event_t *> control_deps =
      finish_gids_control_dependency_capture(control_begin);
  // GIDS_BAM_PUBLISH_EVENTS: the miss's BUSY RMW captured at probe time.
  control_deps.insert(control_deps.end(), event->publish_dependencies.begin(),
                      event->publish_dependencies.end());
  event->publish_dependencies.clear();
  if (event->flush_writeback) {
    // No fill follows a flush write-back: the slot is cleaned at completion
    // (flush_slot) and keeps its page.
    enqueue_gids_storage_issue(
        dispatch_cycle, event->arrival_cycle, NULL, event->victim_page,
        m_gids_cache_page_size, victim_queue_id, victim_worker_id, event->slot,
        true, false, ~0ULL, control_deps, false, 0, 0, 0, 0, false, false,
        NULL, true, true, 0, ~0ULL, NULL, 0, false, ~0U, victim_cid_id,
        event->slot);
    return true;
  }
  enqueue_gids_storage_issue(
      dispatch_cycle, event->arrival_cycle, NULL, event->victim_page,
      m_gids_cache_page_size, victim_queue_id, victim_worker_id, event->slot,
      true, false, ~0ULL, control_deps, true, event->arrival_cycle,
      event->storage_page, queue_id, event->slot, false, false, event->req,
      true, true, 0, ~0ULL, NULL, 0, false, ~0U, victim_cid_id);
  return true;
}

// gidsSimStorageFlush (BaM page_cache_t::flush_cache): every DIRTY slot gets
// the dirty-victim write-back chain -- native DRAM-cache read of the page,
// then the storage write on the page's own queue -- without the fill that
// follows an eviction, and turns VALID when the write completes. The host
// calls this while the simulator is idle, so no warp holds a probe on the
// slots; a page written again before its write-back completes simply
// becomes DIRTY again by the ordinary write path.
unsigned long long gids_backend_t::schedule_gids_dirty_flush() {
  ++m_gids_flush_calls;
  if (m_gids_direct_io_mode || m_gids_cache_page_size == 0) return 0;
  std::vector<gids_cache_entry_t> &cache = gids_cache_state();
  unsigned long long scheduled = 0;
  for (unsigned slot = 0; slot < cache.size(); ++slot) {
    gids_cache_entry_t &entry = cache[slot];
    if (entry.state != GIDS_PAGE_DIRTY) continue;
    // A host flush has no requesting warp: the page-derived queue, as a
    // dirty-victim write-back would take under the same mapping.
    const unsigned queue_id = gids_queue_for_page(entry.storage_page, NULL);
    m_gids_storage_writeback_requests++;
    m_gids_dram_cache_writeback_requests++;
    if (gids_dram_cache_uses_native()) {
      gids_dram_cache_event_t *event = enqueue_gids_dram_cache_event(
          now(), GIDS_DRAM_CACHE_DIRTY_WRITEBACK_READ, NULL, slot,
          entry.storage_page, gids_cache_addr(slot, 0),
          m_gids_cache_page_size, false);
      event->victim_page = entry.storage_page;
      event->queue_id = queue_id;
      event->victim_queue_id = queue_id;
      event->arrival_cycle = now();
      event->flush_writeback = true;
    } else {
      // Analytical DRAM-cache path: the page read is a latency term, then
      // the storage write issues directly (mirrors the dirty-victim branch).
      unsigned long long dispatch_cycle = schedule_gids_dram_cache_ready(
          now(), m_gids_cache_page_size, false);
      const unsigned worker_id = gids_swarmio_worker_for_queue(queue_id);
      gids_control_capture_cursor_t control_begin =
          begin_gids_control_dependency_capture();
      unsigned cid_id = ~0U;
      dispatch_cycle = apply_gids_bam_cid_allocate(queue_id, dispatch_cycle,
                                                   NULL, &cid_id);
      dispatch_cycle = apply_gids_bam_nvm_command_build(
          queue_id, slot, dispatch_cycle, true, true, NULL);
      std::vector<gids_control_event_t *> control_deps =
          finish_gids_control_dependency_capture(control_begin);
      enqueue_gids_storage_issue(
          dispatch_cycle, now(), NULL, entry.storage_page,
          m_gids_cache_page_size, queue_id, worker_id, slot, true, false,
          ~0ULL, control_deps, false, 0, 0, 0, 0, false, false, NULL, true,
          true, 0, ~0ULL, NULL, 0, false, ~0U, cid_id, slot);
    }
    ++scheduled;
  }
  m_gids_flush_slots_scheduled += scheduled;
  return scheduled;
}

bool gids_backend_t::finish_gids_dram_cache_event(
    gids_backend_t::gids_dram_cache_event_t *event) {
  if (!event) return true;
  if (gids_dram_cache_uses_native() && !event->completion_accounted) {
    unsigned long long service_cycles =
        event->ready_cycle >= event->dispatch_cycle
            ? event->ready_cycle - event->dispatch_cycle
            : 0;
    m_gids_dram_cache_service_cycles += service_cycles;
    event->completion_accounted = true;
  }

  if (event->kind == GIDS_DRAM_CACHE_HIT_RETURN) {
    unsigned long long ready_cycle =
        schedule_gids_logical_access_ready(event->ready_cycle, event->req);
    std::vector<gids_control_event_t *> release_dependencies;
    // One REF_RELEASE per sector, or per (warp instruction, page) group /
    // pinned page under GIDS_BAM_PROBE_GROUPING / GIDS_BAM_PAGE_PIN.
    ready_cycle = schedule_gids_bam_group_refcount_release_ready(
        ready_cycle, event->storage_page, event->queue_id, event->req,
        &release_dependencies, event->slot);
    enqueue_gids_replay_completion(event->arrival_cycle, ready_cycle,
                                   event->req, release_dependencies);
    return true;
  }

  if (event->kind == GIDS_DRAM_CACHE_FILL) {
    invalidate_gids_cache_slot_l2_range(event->addr, event->bytes,
                                        event->tpc);
    if (event->dma_visibility_token != 0) {
      auto ready = m_gids_dma_visibility_ready.find(event->dma_visibility_token);
      assert(ready != m_gids_dma_visibility_ready.end() && ready->second == 0);
      ready->second = event->ready_cycle;
      notify_gids_control_response_ready();
      trace_gids_io(event->trace_io_id, "dma_visible", event->ready_cycle,
                    0, event->queue_id);
      ++m_gids_dma_visibility_completed;
      return true;
    }
    gids_fill_event_t fill;
    fill.ready_cycle = event->ready_cycle;
    fill.queue_id = event->queue_id;
    fill.worker_id = event->worker_id;
    fill.slot = event->slot;
    fill.storage_page = event->storage_page;
    fill.poll_owner = event->req;
    finish_gids_fill(fill);
    return true;
  }

  assert(event->kind == GIDS_DRAM_CACHE_DIRTY_WRITEBACK_READ);
  return finish_gids_dirty_writeback_read(event);
}

void gids_backend_t::cycle_gids_dram_cache() {
  m_gids_dram_cache_iterating = true;
  for (std::deque<gids_dram_cache_event_t *>::iterator it =
           m_gids_dram_cache_events.begin();
       it != m_gids_dram_cache_events.end();) {
    gids_dram_cache_event_t *event = *it;
    if (gids_dram_cache_uses_native()) {
      issue_gids_dram_cache_native(event);
    }
    if ((gids_dram_cache_uses_native() && event->ready_cycle == 0) ||
        event->ready_cycle > now()) {
      ++it;
      continue;
    }
    if (!finish_gids_dram_cache_event(event)) {
      ++it;
      continue;
    }
    it = m_gids_dram_cache_events.erase(it);
    delete event;
  }
  m_gids_dram_cache_iterating = false;
  while (!m_gids_dram_cache_deferred_events.empty()) {
    m_gids_dram_cache_events.push_back(m_gids_dram_cache_deferred_events.front());
    m_gids_dram_cache_deferred_events.pop_front();
  }
}

void gids_backend_t::cycle() {
  if (m_gids_storage_service_kind == GIDS_STORAGE_SERVICE_LEGACY) {
    if (m_partition_id == 0 && g_gids_ssd_array) {
      g_gids_ssd_array->advance(now());
    }
  } else {
    // GIDS_STORAGE_SERVICE: the service reaches now and every completion
    // whose device-done time has passed becomes the fill / write event
    // legacy would already hold, before this cycle's event passes run.
    cycle_gids_storage_service();
  }
  drain_completed();
  cycle_gids_cq_releases();
  cycle_gids_swarmio_commit_queues();
  cycle_gids_direct_io_producers();
  cycle_gids_storage_issues();
  cycle_gids_storage_service();
  cycle_gids_storage_writes();
  cycle_gids_dirty_read_issues();
  cycle_gids_fills();
  cycle_gids_control_memory();
  cycle_gids_cq_poll_waits();
  cycle_gids_bam_busy_polls();
  cycle_gids_bam_publishes();
  cycle_gids_refcount_releases();
  cycle_gids_cache_probes();
  cycle_gids_storage_issues();
  cycle_gids_storage_service();
  cycle_gids_swarmio_commit_queues();
  cycle_gids_dirty_read_issues();
  cycle_gids_fill_commits();
  cycle_gids_storage_write_completions();
  cycle_gids_replay_completions();
  cycle_gids_dram_cache();
  cycle_gids_control_memory();
  cycle_gids_cq_poll_waits();
  cycle_gids_bam_busy_polls();
  cycle_gids_bam_publishes();
  cycle_gids_refcount_releases();
  cycle_gids_replay_completions();
  cycle_gids_cache_probes();
  cycle_gids_storage_issues();
  cycle_gids_storage_service();
  cycle_gids_swarmio_commit_queues();
  cycle_gids_dirty_read_issues();
  cycle_gids_fill_commits();
  cycle_gids_storage_write_completions();
  cycle_gids_replay_completions();
  cycle_gids_cq_releases();
  cycle_gids_swarmio_commit_queues();
  drain_completed();

  if (native_sidecar()) return;
  if (m_pending.empty() || m_returnq->full()) return;
  if (m_pending.front().ready_cycle > now()) return;

  mem_fetch *data = m_pending.front().req;
  m_pending.pop_front();
  complete(data);
}

mem_fetch *gids_backend_t::return_queue_top() { return m_returnq->top(); }

void gids_backend_t::dump_gids_stall(FILE *fp, unsigned long long now,
                                     unsigned max_events) {
  fprintf(fp, "GIDS_STALL backend %u returnq=%u/%u full_r=%d full_w=%d control_live=%zu",
          m_partition_id, m_returnq->get_n_element(), m_returnq->get_max_len(),
          (int)full(false), (int)full(true), m_gids_control_events_by_creation.size());
  const mem_fetch *top = m_returnq->top();
  if (top)
    fprintf(fp, " returnq_head{type=%d parent=%d pre_l2=%d tpc=%u spid=%u sid=%u status=%s age=%llu}",
            (int)top->get_type(), (int)top->is_gids_native_replay_parent(),
            (int)top->is_gids_pre_l2_direct(), top->get_tpc(), top->get_sub_partition_id(),
            top->get_sid(), mem_fetch::status_name(top->get_status()),
            now - top->get_status_change());
  fprintf(fp, "\n");
  std::vector<const gids_control_event_t *> events;
  for (const auto &entry : m_gids_control_events_by_creation)
    if (entry.second) events.push_back(entry.second);
  const size_t shown = std::min<size_t>(max_events, events.size());
  std::partial_sort(events.begin(), events.begin() + shown, events.end(),
                    [](const gids_control_event_t *a, const gids_control_event_t *b) {
                      return a->dispatch_cycle < b->dispatch_cycle ||
                             (a->dispatch_cycle == b->dispatch_cycle &&
                              a->creation_sequence < b->creation_sequence);
                    });
  for (size_t i = 0; i < shown; ++i) {
    const gids_control_event_t *e = events[i];
    const unsigned long long sid1 = e->has_warp_key ? (e->warp_key >> 32) : 0;
    fprintf(fp, "GIDS_STALL backend %u control seq=%llu kind=%d age=%llu addr=0x%llx bytes=%llu "
                "tpc=%u write=%d chunks{total=%u issued=%u done=%u} next_issue_in=%lld resp_wait=%d "
                "gate{owned=%d queued=%d early=%d phase=%u} dormant{warp=%d native=%d retained=%d "
                "wake=%llu dep=%d deps=%u after=%zu} admitted=%d pre_adm=%d adm_wait=%d "
                "warp=%s%llu:%llu poll_stage=%d started=%d\n",
            m_partition_id, e->creation_sequence, (int)e->kind,
            now >= e->dispatch_cycle ? now - e->dispatch_cycle : 0ULL, e->addr, e->bytes, e->tpc,
            (int)e->is_write, e->total_chunks, e->issued_chunks, e->completed_chunks,
            (long long)e->next_issue_cycle - (long long)now, (int)e->response_wait,
            (int)e->atomic_gate_owned, (int)e->atomic_gate_queued,
            (int)e->atomic_gate_released_early, e->atomic_phase_chunks,
            (int)e->dormant_blocked_warp, (int)e->dormant_native_wait, (int)e->dormant_retained,
            e->dormant_wake_cycle, (int)e->dormant_issue_dependency_wait,
            e->issue_pending_dependencies, e->issue_after_events.size(),
            (int)e->control_admitted, (int)e->control_pre_admission_waiting,
            (int)e->control_admission_waiting, e->has_warp_key ? "" : "none:",
            sid1 ? sid1 - 1 : 0ULL, e->has_warp_key ? (e->warp_key & 0xffffffffULL) : 0ULL,
            (int)e->poll_async_stage, (int)e->issue_started);
  }
}

mem_fetch *gids_backend_t::return_queue_pop() { return m_returnq->pop(); }

bool gids_backend_t::returnq_full() const { return m_returnq->full(); }

unsigned gids_backend_t::que_length() const {
  return static_cast<unsigned>(m_returnq->get_n_element() + m_pending.size() +
                               m_completed.size() + m_gids_fills.size() +
                               m_gids_storage_writes.size() +
                               m_gids_direct_poll_group_waiters +
                               m_gids_cq_releases.size() +
                               m_gids_probe_events.size() +
                               m_gids_storage_issue_events.size() +
                               m_gids_direct_io_producer_events.size() +
                               m_gids_direct_io_dormant_producers +
                               m_gids_dirty_read_issue_events.size() +
                               m_gids_fill_commit_events.size() +
                               m_gids_storage_write_completion_events.size() +
                               m_gids_replay_completion_events.size() +
                               m_gids_control_events_by_creation.size() +
                               m_gids_cq_poll_wait_events.size() +
                               m_gids_refcount_release_events.size() +
                               m_gids_dram_cache_events.size() +
                               m_gids_dram_cache_deferred_events.size() +
                               m_gids_storage_service_parked);
}

bool gids_backend_t::has_pending_work() const {
  if (que_length() > 0) return true;
  if (!m_gids_bam_busy_poll_events.empty()) return true;
  if (!m_gids_bam_publish_pending.empty()) return true;
  if (!m_gids_enabled || !s_gids_global_queue ||
      s_gids_global_queue->owner_partition != m_partition_id) {
    return false;
  }
  const gids_global_queue_state_t &qs = *s_gids_global_queue;
  if (qs.storage_total_occupancy > 0 ||
      qs.swarmio_worker_total_occupancy > 0) {
    return true;
  }
  return qs.swarmio_commit_total_occupancy > 0;
}

void gids_backend_t::print_progress_fields(FILE *fp, bool detailed) const {
  const unsigned long long current_cycle = now();
  // Retain every v1 progress-reader mandatory counter, plus useful host/wait
  // diagnostics. Full terminal records remain mandatory in compact mode.
  static const std::set<std::string> compact_fields = {
      "accesses", "transactions_created", "transactions_completed", "transactions_inflight",
      "storage_requests", "storage_completions", "storage_inflight", "direct_completions",
      "replay_completions", "control_pending", "control_runnable", "control_live",
      "control_wait_admission", "control_pre_admission", "control_pre_admission_timed",
      "control_wait_dependency", "control_wait_native", "control_wait_warp", "control_wait_time",
      "cache_probes_pending", "dram_cache_pending", "storage_issue_pending",
      "sq_occupancy", "cq_occupancy", "cid_occupancy", "control_scan_visits",
      "control_native_rejections", "control_native_completions", "control_oldest_dispatch_age_cycles",
      "fills_pending", "cq_poll_pending", "cache_probe_wait_retry", "dirty_l2_writeback_pending"};
  const auto field = [fp, detailed](const char *name, unsigned long long value) {
    if (!detailed && !compact_fields.count(name)) return;
    fprintf(fp, ",\"%s\":%llu", name, value);
  };
  field("accesses", m_gids_accesses);
  field("transactions_created", m_gids_transactions_created);
  field("transactions_completed", m_gids_transactions_completed);
  field("transactions_inflight", m_gids_transactions_inflight);
  field("storage_requests", m_gids_storage_read_requests +
                                m_gids_storage_writeback_requests);
  field("storage_completions", m_gids_storage_read_completions +
                                   m_gids_storage_writeback_completions);
  field("storage_inflight", m_gids_inflight_storage_total);
  field("direct_completions", m_gids_direct_io_completions);
  field("replay_completions", m_gids_cache_slot_replay_completions);
  field("control_pending", m_gids_control_memory_pending);
  field("bam_probe_groups_open",
        m_gids_global_cache ? m_gids_global_cache->probe_groups.size() : 0);
  field("bam_page_pins_live",
        m_gids_global_cache ? m_gids_global_cache->page_pins.size() : 0);
  field("bam_page_pin_releases_pending",
        m_gids_global_cache ? m_gids_global_cache->pending_pin_releases.size()
                            : 0);
  if (m_gpu && m_gpu->gids_shader_stats()) {
    // GIDS_SM_MAX_OUTSTANDING: entries live in the per-SM request tables
    // (device-wide) and the admission refusals so far, so a run that stalls
    // with a full table is diagnosable from the progress snapshot.
    const shader_core_stats::gids_sm_request_table_totals_t table =
        m_gpu->gids_shader_stats()->gids_sm_request_table_totals();
    field("sm_outstanding_current", table.outstanding_current);
    field("sm_admit_fail_cycles", table.admit_fail_cycles);
    // GIDS_STORAGE_CALL_MODEL: warps held by an outstanding storage access
    // right now, so a run that stalls with blocked warps is diagnosable.
    const shader_core_stats::gids_storage_call_totals_t calls =
        m_gpu->gids_shader_stats()->gids_storage_call_totals();
    field("storage_blocked_warps_current", calls.blocked_warps_current);
    field("storage_block_events", calls.block_events);
    // GIDS_CONTROL_ISSUE_ACCOUNTING: issue slots still owed to the
    // backend's control micro-ops and those consumed so far, so a run whose
    // schedulers are held by control debt is diagnosable.
    const shader_core_stats::gids_control_issue_totals_t control =
        m_gpu->gids_shader_stats()->gids_control_issue_totals();
    field("control_issue_debt_outstanding", control.debt_outstanding);
    field("control_issue_slots_stolen", control.slots_stolen);
  }
  field("control_runnable", m_gids_control_events.size());
  field("control_live", m_gids_control_events_by_creation.size());
  field("control_wait_admission", m_gids_control_admission_wait_events.size());
  field("control_pre_admission", m_gids_control_pre_admission_events.size());
  field("control_pre_admission_timed",
        m_gids_control_pre_admission_timed_events.size());
  field("control_wait_dependency", m_gids_control_issue_wait_events.size());
  field("control_wait_native", m_gids_control_native_wait_events.size());
  field("control_response_dormant", m_gids_control_response_dormant);
  field("control_response_cohort_sleeps", m_gids_control_response_cohort_sleeps);
  field("control_response_cohort_wakeups", m_gids_control_response_cohort_wakeups);
  field("control_response_quiet_cycles", m_gids_control_response_quiet_cycles);
  field("metadata_atomic_contended_events", m_gids_atomic_contended_events);
  field("metadata_atomic_wait_cycles", m_gids_atomic_wait_cycles);
  if (m_partition_id == 0)
    gids_control_phase_trace_t::instance().snapshot(current_cycle);
  unsigned long long warp_wait = 0, time_wait = 0, retained = 0;
  unsigned long long oldest_dispatch_age = 0;
  // This inventory is sampled infrequently and never calls a scheduling or
  // admission predicate (some of those predicates update diagnostic counters).
  for (const auto &entry : m_gids_control_events_by_creation) {
    const gids_control_event_t *event = entry.second;
    if (!event) continue;
    if (event->dormant_blocked_warp) ++warp_wait;
    else if (event->dormant_wake_cycle != 0) ++time_wait;
    if (event->dormant_retained) ++retained;
    if (event->dispatch_cycle <= current_cycle) {
      oldest_dispatch_age = std::max(
          oldest_dispatch_age, current_cycle - event->dispatch_cycle);
    }
  }
  field("control_wait_warp", warp_wait);
  field("control_wait_time", time_wait);
  field("control_retained_ready", retained);
  field("control_oldest_dispatch_age_cycles", oldest_dispatch_age);
  field("cache_probes_pending", m_gids_probe_events.size());
  unsigned long long probe_metadata = 0, probe_state = 0;
  unsigned long long probe_dependencies = 0, probe_retry = 0;
  for (const gids_probe_event_t *event : m_gids_probe_events) {
    if (!event) continue;
    if (event->next_probe_cycle > current_cycle) ++probe_retry;
    if (event->metadata_event && !event->metadata_event->ready_cycle)
      ++probe_metadata;
    if (event->state_event && !event->state_event->ready_cycle) ++probe_state;
    for (const gids_control_event_t *dependency : event->control_dependencies) {
      if (dependency && (!dependency->ready_cycle ||
                         dependency->ready_cycle > current_cycle)) {
        ++probe_dependencies;
        break;
      }
    }
  }
  // Wait inventories can overlap: they are not an exclusive time breakdown.
  field("cache_probe_wait_metadata", probe_metadata);
  field("cache_probe_wait_state", probe_state);
  field("cache_probe_wait_dependencies", probe_dependencies);
  field("cache_probe_wait_retry", probe_retry);
  field("dram_cache_pending", m_gids_dram_cache_events.size() +
                                  m_gids_dram_cache_deferred_events.size());
  field("storage_issue_pending", m_gids_storage_issue_events.size());
  // GIDS_STORAGE_SERVICE: accepted requests whose completion the service
  // has not popped (their fill / write event does not exist yet).
  field("storage_service_parked", m_gids_storage_service_parked);
  field("storage_service_completed", m_gids_storage_service_completed);
  field("fills_pending", m_gids_fills.size());
  field("cq_release_pending", m_gids_cq_releases.size());
  field("cq_poll_pending", m_gids_cq_poll_wait_events.size());
  field("direct_commands_pending", m_gids_direct_io_pending_commands);
  field("direct_producers_dormant", m_gids_direct_io_dormant_producers);
  // Shared resources are emitted by their owner only, so partition sums do
  // not multiply a global occupancy by the number of memory partitions.
  const bool queue_owner = s_gids_global_queue &&
      s_gids_global_queue->owner_partition == m_partition_id;
  field("sq_occupancy", queue_owner ? s_gids_global_sq_total_occupancy : 0);
  field("cq_occupancy", queue_owner ? s_gids_global_cq_total_occupancy : 0);
  field("cid_occupancy", queue_owner ? s_gids_global_cid_total_occupancy : 0);
  field("control_scan_cycles", m_gids_control_event_scan_cycles);
  field("control_scan_visits", m_gids_control_event_scan_visits);
  field("control_warp_skips", m_gids_control_event_blocked_warp_skips);
  field("control_warp_wakeups", m_gids_control_event_blocked_warp_wakeups);
  field("control_native_rejections", m_gids_control_native_rejections);
  field("control_native_completions", m_gids_control_native_completions);
  field("metadata_atomic_pending", m_gids_atomic_acquires - m_gids_atomic_releases);
  field("dirty_l2_writeback_pending", m_gids_dirty_l2_writeback_requests - m_gids_dirty_l2_writeback_completions);
  field("metadata_atomic_read_phases", m_gids_atomic_read_phases);
  field("metadata_atomic_two_phase_events", m_gids_metadata_atomic_two_phase_events);
  field("metadata_atomic_completed_write_phases", m_gids_atomic_completed_write_phases);
  field("metadata_atomic_ordering_violations", m_gids_atomic_ordering_violations);
  field("dma_cq_gate_events", m_gids_dma_cq_gate_events);
  field("dma_cq_gate_checks", m_gids_dma_cq_gate_checks);
  field("dma_cq_gate_wait_cycles", m_gids_dma_cq_gate_wait_cycles);
  field("dma_cq_ordering_violations", m_gids_dma_cq_ordering_violations);
  field("metadata_atomic_contentions", m_gids_atomic_contentions);
  field("control_l2_children", m_gids_control_l2_children);
  field("control_l2_rejections", m_gids_control_l2_rejections);
  field("control_l2_sidecar_fallbacks", m_gids_control_l2_sidecar_fallbacks);
  field("metadata_atomic_unit_cycles", m_gids_metadata_atomic_unit_cycles);
  field("metadata_atomic_gate_bytes", m_gids_metadata_atomic_gate_bytes);
  field("flush_slots_scheduled", m_gids_flush_slots_scheduled);
  field("flush_writebacks_completed", m_gids_flush_writebacks_completed);
  field("metadata_atomic_unit_releases", m_gids_atomic_unit_releases);
  field("metadata_atomic_fifo_enqueues", m_gids_atomic_fifo_enqueues);
  field("metadata_atomic_fifo_handoffs", m_gids_atomic_fifo_handoffs);
  field("metadata_atomic_single_phase", m_gids_metadata_atomic_single_phase ? 1U : 0U);
  field("dma_visibility_pending", m_gids_dma_visibility_ready.size());
  field("dma_visibility_started", m_gids_dma_visibility_started);
  field("dma_visibility_completed", m_gids_dma_visibility_completed);
  field("dma_visibility_published", m_gids_dma_visibility_published);
  const char *traffic_origins[] = {"none", "gpu_control", "gpu_replay", "ssd_dma", "device_control"};
  for (unsigned origin = 1; origin < 5; ++origin) {
    const std::string key = std::string("traffic_") + traffic_origins[origin];
    field((key + "_issued").c_str(), m_gids_traffic[origin].issued);
    field((key + "_completed").c_str(), m_gids_traffic[origin].completed);
    field((key + "_completed_bytes").c_str(), m_gids_traffic[origin].completed_bytes);
  }
  field("dram_native_completions", m_gids_dram_cache_native_completions);
  field("sq_admission_blocks", m_gids_bam_sq_admission_blocks);
  field("cq_admission_blocks", m_gids_bam_cq_admission_blocks);
  field("cid_admission_blocks", m_gids_bam_cid_admission_blocks);
  field("ssd_controller_full_waits", m_gids_ssd_controller_full_waits);
}

void gids_backend_t::print(FILE *fp) const {
  if (m_gids_enabled && m_gids_storage_api_explicit) {
    reload_gids_storage_windows_if_needed();
    fprintf(fp, "gids_storage_api[%u]_mode = explicit\n", m_partition_id);
    fprintf(fp, "gids_storage_api[%u]_generation = %llu\n", m_partition_id,
            static_cast<unsigned long long>(m_gids_storage_api_generation));
    fprintf(fp, "gids_storage_api[%u]_active_windows = %zu\n", m_partition_id,
            m_gids_storage_windows.size());
  }
  if (m_gids_enabled) {
    fprintf(fp, "gids_storage_atomic_policy[%u] = %s\n", m_partition_id,
            m_gids_storage_atomic_policy == GIDS_STORAGE_ATOMIC_COUNT_ONLY
                ? "count_only"
                : "abort");
    fprintf(fp, "gids_storage_atomic_policy_source[%u] = %s\n",
            m_partition_id,
            m_gids_storage_atomic_policy_from_env ? "env" : "default");
    fprintf(fp, "gids_storage_atomic_diverts[%u] = %llu\n", m_partition_id,
            m_gids_storage_atomic_diverts);
  }
  print_v2_stat(fp);
  if (m_memory_partition_unit) m_memory_partition_unit->print_gids_native_replay_stat(fp);
  if (native_sidecar()) {
    fprintf(fp,
            "GIDS AccelSim-native sidecar partition %u: completed=%zu "
            "returnq_full=%u queue_limit=%u dram_latency=%u "
            "native_reads=%llu native_read_completions=%llu "
            "native_writes=%llu native_write_completions=%llu "
            "backend_full=%llu\n",
            m_partition_id, m_completed.size(), m_returnq->full() ? 1 : 0,
            m_queue_limit, m_config->dram_latency, m_num_native_accepted_reads,
            m_num_native_completed_reads, m_num_native_accepted_writes,
            m_num_native_completed_writes, m_num_backend_full);
  } else {
    fprintf(fp,
            "GIDS fixed backend partition %u: pending=%zu completed=%zu "
            "returnq_full=%u latency=%u queue_limit=%u accepted_reads=%llu "
            "completed_reads=%llu accepted_writes=%llu rejected=%llu "
            "rejected_inflight=%llu rejected_native=%llu "
            "backend_full=%llu\n",
            m_partition_id, m_pending.size(), m_completed.size(),
            m_returnq->full() ? 1 : 0, m_fixed_latency, m_queue_limit,
            m_num_reads, m_num_read_returns, m_num_writes, m_num_rejected,
            m_num_rejected_inflight, m_num_rejected_native,
            m_num_backend_full);
  }
  if (m_gids_enabled) {
    reload_gids_storage_windows_if_needed();
    unsigned long long valid_pages = 0;
    unsigned long long dirty_pages = 0;
    unsigned long long busy_pages = 0;
    unsigned long long refcounted_pages = 0;
    unsigned long long live_page_refs = 0;
    unsigned long long inflight = 0;
    unsigned long long reported_cache_pages =
        owns_gids_global_cache() ? m_gids_cache_pages : 0;
    if (owns_gids_global_cache()) {
      const std::vector<gids_cache_entry_t> &cache = gids_cache_state();
      for (size_t i = 0; i < cache.size(); ++i) {
        if (cache[i].state == GIDS_PAGE_VALID) valid_pages++;
        if (cache[i].state == GIDS_PAGE_DIRTY) dirty_pages++;
        if (cache[i].state == GIDS_PAGE_BUSY) busy_pages++;
        if (cache[i].refcount > 0) {
          refcounted_pages++;
          live_page_refs += cache[i].refcount;
        }
      }
    }
    for (size_t i = 0; i < m_gids_inflight_by_queue.size(); ++i) {
      inflight += m_gids_inflight_by_queue[i];
    }
    if (inflight != m_gids_inflight_storage_total) {
      fprintf(stderr,
              "GIDS storage inflight accounting invariant failed: "
              "partition=%u incremental=%llu scanned=%llu\n",
              m_partition_id, m_gids_inflight_storage_total, inflight);
      abort();
    }
    unsigned long long ready_producer_inflight = 0;
    for (std::deque<gids_direct_io_producer_event_t *>::const_iterator it =
             m_gids_direct_io_producer_events.begin();
         it != m_gids_direct_io_producer_events.end(); ++it) {
      if (*it) ready_producer_inflight += (*it)->inflight_commands;
    }
    if (ready_producer_inflight !=
        m_gids_direct_io_ready_producer_inflight_commands) {
      fprintf(stderr,
              "GIDS direct-I/O producer accounting invariant failed: "
              "partition=%u incremental=%llu scanned=%llu\n",
              m_partition_id,
              m_gids_direct_io_ready_producer_inflight_commands,
              ready_producer_inflight);
      abort();
    }
    if (s_gids_global_queue &&
        s_gids_global_queue->owner_partition == m_partition_id) {
      const gids_global_queue_state_t &qs = *s_gids_global_queue;
      std::vector<unsigned long long> transaction_latencies =
          qs.transaction_latencies;
      std::sort(transaction_latencies.begin(), transaction_latencies.end());
      unsigned long long transaction_latency_min =
          transaction_latencies.empty() ? 0 : transaction_latencies.front();
      unsigned long long transaction_latency_p50 =
          sorted_percentile_u64(transaction_latencies, 50);
      unsigned long long transaction_latency_p90 =
          sorted_percentile_u64(transaction_latencies, 90);
      unsigned long long transaction_latency_p99 =
          sorted_percentile_u64(transaction_latencies, 99);
      unsigned long long commit_occupancy = 0;
      unsigned long long commit_next_release_cycle = ~0ULL;
      for (size_t i = 0; i < qs.swarmio_commit_queue_releases.size(); ++i) {
        commit_occupancy += qs.swarmio_commit_queue_releases[i].size();
        if (!qs.swarmio_commit_queue_releases[i].empty()) {
          commit_next_release_cycle =
              std::min(commit_next_release_cycle,
                       qs.swarmio_commit_queue_releases[i].front());
        }
      }
      if (commit_occupancy != qs.swarmio_commit_total_occupancy ||
          commit_next_release_cycle !=
              qs.swarmio_commit_next_release_cycle) {
        fprintf(stderr,
                "GIDS SwarmIO commit accounting invariant failed: "
                "partition=%u incremental=%llu/%llu scanned=%llu/%llu\n",
                m_partition_id, qs.swarmio_commit_total_occupancy,
                qs.swarmio_commit_next_release_cycle, commit_occupancy,
                commit_next_release_cycle);
        abort();
      }
      unsigned long long sq_occupancy = 0;
      unsigned long long cq_occupancy = 0;
      unsigned long long cid_occupancy = 0;
      for (size_t i = 0; i < qs.sq_occupancy.size(); ++i)
        sq_occupancy += qs.sq_occupancy[i];
      for (size_t i = 0; i < qs.cq_occupancy.size(); ++i)
        cq_occupancy += qs.cq_occupancy[i];
      for (size_t i = 0; i < qs.cid_occupancy.size(); ++i)
        cid_occupancy += qs.cid_occupancy[i];
      if (sq_occupancy != s_gids_global_sq_total_occupancy ||
          cq_occupancy != s_gids_global_cq_total_occupancy ||
          cid_occupancy != s_gids_global_cid_total_occupancy) {
        fprintf(stderr,
                "GIDS global queue accounting invariant failed: "
                "partition=%u incremental=%llu/%llu/%llu "
                "scanned=%llu/%llu/%llu\n",
                m_partition_id, s_gids_global_sq_total_occupancy,
                s_gids_global_cq_total_occupancy,
                s_gids_global_cid_total_occupancy, sq_occupancy,
                cq_occupancy, cid_occupancy);
        abort();
      }
      const unsigned long long occupancy_tail_cycles =
          now() >= qs.occupancy_last_account_cycle
              ? now() - qs.occupancy_last_account_cycle
              : 0;
      const unsigned long long storage_occupancy_entry_cycles =
          qs.storage_occupancy_entry_cycles +
          qs.storage_total_occupancy * occupancy_tail_cycles;
      const unsigned long long sq_occupancy_entry_cycles =
          qs.sq_occupancy_entry_cycles + sq_occupancy * occupancy_tail_cycles;
      const unsigned long long cq_occupancy_entry_cycles =
          qs.cq_occupancy_entry_cycles + cq_occupancy * occupancy_tail_cycles;
      const unsigned long long cid_occupancy_entry_cycles =
          qs.cid_occupancy_entry_cycles + cid_occupancy * occupancy_tail_cycles;
      unsigned long long cache_metadata_resident_current = 0;
      unsigned long long cache_metadata_resident_max = 0;
      unsigned long long cache_metadata_resident_entry_cycles = 0;
      unsigned long long cache_metadata_busy_current = 0;
      unsigned long long cache_metadata_busy_max = 0;
      unsigned long long cache_metadata_busy_entry_cycles = 0;
      if (m_gids_global_cache) {
        const gids_global_cache_state_t &cache_state = *m_gids_global_cache;
        cache_metadata_resident_current =
            cache_state.metadata_resident_current;
        cache_metadata_resident_max = cache_state.metadata_resident_max;
        cache_metadata_resident_entry_cycles =
            cache_state.metadata_resident_entry_cycles;
        cache_metadata_busy_current = cache_state.metadata_busy_current;
        cache_metadata_busy_max = cache_state.metadata_busy_max;
        cache_metadata_busy_entry_cycles =
            cache_state.metadata_busy_entry_cycles;
        for (size_t i = 0; i < cache_state.cache.size(); ++i) {
          const gids_cache_entry_t &entry = cache_state.cache[i];
          const unsigned long long state_tail_cycles =
              now() >= entry.state_enter_cycle
                  ? now() - entry.state_enter_cycle
                  : 0;
          if (entry.state != GIDS_PAGE_INVALID)
            cache_metadata_resident_entry_cycles += state_tail_cycles;
          if (entry.state == GIDS_PAGE_BUSY)
            cache_metadata_busy_entry_cycles += state_tail_cycles;
        }
      }
      fprintf(fp,
              "GIDS global resources partition %u: "
              "storage_inflight=%llu storage_inflight_max=%llu "
              "storage_queue_max=%llu worker_occupancy=%llu "
              "worker_occupancy_max=%llu worker_queue_max=%llu "
              "commit_occupancy=%llu commit_occupancy_max=%llu "
              "commit_queue_max=%llu storage_inflight_entry_cycles=%llu "
              "sq_occupancy_current=%llu sq_occupancy_entry_cycles=%llu "
              "cq_occupancy_current=%llu cq_occupancy_entry_cycles=%llu "
              "cid_occupancy_current=%llu cid_occupancy_entry_cycles=%llu "
              "request_table_current=%llu request_table_max=%llu "
              "request_table_entry_cycles=%llu "
              "dependency_request_cycles=%llu "
              "ldst_outstanding_current=%llu ldst_outstanding_max=%llu "
              "ldst_outstanding_entry_cycles=%llu "
              "retained_warps_current=%zu retained_warps_max=%llu "
              "retained_warp_cycles=%llu "
              "retained_ctas_current=%zu retained_ctas_max=%llu "
              "retained_cta_cycles=%llu retained_register_cycles=%llu "
              "retained_shared_byte_cycles=%llu "
              "scoreboard_entries_current=%zu scoreboard_entries_max=%llu "
              "scoreboard_entry_cycles=%llu "
              "cache_metadata_resident_current=%llu "
              "cache_metadata_resident_max=%llu "
              "cache_metadata_resident_entry_cycles=%llu "
              "cache_metadata_busy_current=%llu "
              "cache_metadata_busy_max=%llu "
              "cache_metadata_busy_entry_cycles=%llu "
              "transaction_latency_samples=%zu "
              "transaction_latency_sum=%llu "
              "transaction_latency_min=%llu "
              "transaction_latency_p50=%llu "
              "transaction_latency_p90=%llu "
              "transaction_latency_p99=%llu "
              "transaction_latency_max=%llu\n",
              m_partition_id, qs.storage_total_occupancy,
              qs.storage_total_occupancy_max,
              qs.storage_queue_occupancy_max,
              qs.swarmio_worker_total_occupancy,
              qs.swarmio_worker_total_occupancy_max,
              qs.swarmio_worker_queue_occupancy_max,
              commit_occupancy,
              qs.swarmio_commit_total_occupancy_max,
              qs.swarmio_commit_queue_occupancy_max,
              storage_occupancy_entry_cycles,
              sq_occupancy,
              sq_occupancy_entry_cycles,
              cq_occupancy,
              cq_occupancy_entry_cycles,
              cid_occupancy,
              cid_occupancy_entry_cycles,
              qs.storage_request_table_current,
              qs.storage_request_table_max,
              qs.storage_request_table_entry_cycles,
              qs.storage_dependency_request_cycles,
              qs.storage_ldst_outstanding_current,
              qs.storage_ldst_outstanding_max,
              qs.storage_ldst_outstanding_entry_cycles,
              qs.storage_warp_refcount.size(),
              qs.storage_retained_warp_max,
              qs.storage_retained_warp_cycles,
              qs.storage_cta_refcount.size(),
              qs.storage_retained_cta_max,
              qs.storage_retained_cta_cycles,
              qs.storage_retained_register_cycles,
              qs.storage_retained_shared_byte_cycles,
              qs.storage_scoreboard_refcount.size(),
              qs.storage_scoreboard_entry_max,
              qs.storage_scoreboard_entry_cycles,
              cache_metadata_resident_current,
              cache_metadata_resident_max,
              cache_metadata_resident_entry_cycles,
              cache_metadata_busy_current,
              cache_metadata_busy_max,
              cache_metadata_busy_entry_cycles,
              transaction_latencies.size(),
              qs.transaction_latency_sum,
              transaction_latency_min,
              transaction_latency_p50,
              transaction_latency_p90,
              transaction_latency_p99,
              qs.transaction_latency_max);
    }
    double hit_rate = m_gids_cache_probes == 0
                          ? 0.0
                          : static_cast<double>(m_gids_hits) /
                                static_cast<double>(m_gids_cache_probes);
    unsigned long long micro_ops_total = 0;
    unsigned long long micro_op_cycles = 0;
    unsigned long long micro_op_memory_bytes = 0;
    unsigned long long micro_op_atomic_ops = 0;
    unsigned long long micro_op_issue_cycles = 0;
    unsigned long long pcie_fabric_events = 0;
    unsigned long long pcie_fabric_bytes = 0;
    unsigned long long pcie_fabric_service_cycles = 0;
    unsigned long long pcie_fabric_queue_delay_cycles = 0;
    unsigned long long pcie_fabric_max_queue_delay = 0;
    for (size_t i = 0; i < m_gids_micro_op_counts.size(); ++i) {
      micro_ops_total += m_gids_micro_op_counts[i];
      micro_op_cycles += m_gids_micro_op_cycles[i];
      micro_op_memory_bytes += m_gids_micro_op_memory_bytes[i];
      micro_op_atomic_ops += m_gids_micro_op_atomic_ops[i];
      micro_op_issue_cycles += m_gids_micro_op_issue_cycles[i];
    }
    for (size_t i = 0; i < m_gids_pcie_fabric_events.size(); ++i) {
      pcie_fabric_events += m_gids_pcie_fabric_events[i];
      pcie_fabric_bytes += m_gids_pcie_fabric_bytes[i];
      pcie_fabric_service_cycles += m_gids_pcie_fabric_service_cycles[i];
      pcie_fabric_queue_delay_cycles +=
          m_gids_pcie_fabric_queue_delay_cycles[i];
      pcie_fabric_max_queue_delay = std::max(
          pcie_fabric_max_queue_delay, m_gids_pcie_fabric_max_queue_delay[i]);
    }
    std::string micro_op_scoreboard_wait_by_kind =
        format_u64_csv(m_gids_micro_op_scoreboard_wait_by_kind);
    std::string micro_op_sm_wait_by_kind =
        format_u64_csv(m_gids_micro_op_sm_wait_by_kind);
    std::string micro_op_max_issue_wait_by_kind =
        format_u64_csv(m_gids_micro_op_max_issue_wait_by_kind);
    std::string micro_op_scoreboard_wait_edge_by_kind =
        format_u64_csv(m_gids_micro_op_scoreboard_wait_edge_by_kind);
    std::string control_kind_requests =
        format_u64_csv(m_gids_control_kind_requests);
    std::string control_kind_bytes =
        format_u64_csv(m_gids_control_kind_bytes);
    std::string control_kind_chunks =
        format_u64_csv(m_gids_control_kind_chunks);
    std::string control_kind_native_chunks =
        format_u64_csv(m_gids_control_kind_native_chunks);
    std::string control_kind_native_rejections =
        format_u64_csv(m_gids_control_kind_native_rejections);
    std::string control_native_target_read_chunks =
        format_u64_csv(m_gids_control_native_target_read_chunks);
    std::string control_native_target_write_chunks =
        format_u64_csv(m_gids_control_native_target_write_chunks);
    std::string control_native_target_rejections =
        format_u64_csv(m_gids_control_native_target_rejections);
    std::string control_kind_scan_visits =
        format_u64_csv(m_gids_control_kind_scan_visits);
    std::string control_kind_issue_wait_skips =
        format_u64_csv(m_gids_control_kind_issue_wait_skips);
    std::string control_kind_retained_ready =
        format_u64_csv(m_gids_control_kind_retained_ready);
    std::string cq_release_dependency_blocked_kind =
        format_u64_csv(m_gids_cq_release_dependency_blocked_kind);
    std::string cq_release_dependency_blocked_not_ready_kind =
        format_u64_csv(m_gids_cq_release_dependency_blocked_not_ready_kind);
    std::string cq_release_dependency_blocked_future_kind =
        format_u64_csv(m_gids_cq_release_dependency_blocked_future_kind);
    std::vector<unsigned long long> cq_release_pending_dependency_kind_counts(
        GIDS_CONTROL_EVENT_KIND_COUNT, 0);
    std::vector<unsigned long long>
        cq_release_pending_dependency_ready_kind_counts(
        GIDS_CONTROL_EVENT_KIND_COUNT, 0);
    std::vector<unsigned long long>
        cq_release_pending_dependency_not_ready_kind_counts(
            GIDS_CONTROL_EVENT_KIND_COUNT, 0);
    std::vector<unsigned long long>
        cq_release_pending_dependency_future_kind_counts(
            GIDS_CONTROL_EVENT_KIND_COUNT, 0);
    std::vector<unsigned long long>
        cq_release_pending_dependency_unissued_kind_counts(
            GIDS_CONTROL_EVENT_KIND_COUNT, 0);
    std::vector<unsigned long long>
        cq_release_pending_dependency_partial_kind_counts(
            GIDS_CONTROL_EVENT_KIND_COUNT, 0);
    std::vector<unsigned long long>
        cq_release_pending_dependency_issued_wait_kind_counts(
            GIDS_CONTROL_EVENT_KIND_COUNT, 0);
    std::vector<unsigned long long>
        cq_release_pending_dependency_issue_after_kind_counts(
            GIDS_CONTROL_EVENT_KIND_COUNT, 0);
    std::vector<unsigned long long>
        cq_release_pending_dependency_dispatch_future_kind_counts(
            GIDS_CONTROL_EVENT_KIND_COUNT, 0);
    std::vector<unsigned long long>
        cq_release_pending_dependency_next_issue_future_kind_counts(
            GIDS_CONTROL_EVENT_KIND_COUNT, 0);
    for (std::list<gids_cq_release_event_t *>::const_iterator it =
             m_gids_cq_releases.begin();
         it != m_gids_cq_releases.end(); ++it) {
      const gids_cq_release_event_t *event = *it;
      if (!event) continue;
      for (size_t dep_index = 0;
           dep_index < event->control_dependencies.size(); ++dep_index) {
        gids_control_event_t *dependency =
            event->control_dependencies[dep_index];
        if (!dependency ||
            dependency->kind >= GIDS_CONTROL_EVENT_KIND_COUNT) {
          continue;
        }
        size_t kind_index = static_cast<size_t>(dependency->kind);
        cq_release_pending_dependency_kind_counts[kind_index]++;
        if (dependency->ready_cycle == 0) {
          cq_release_pending_dependency_not_ready_kind_counts[kind_index]++;
        } else if (dependency->ready_cycle > now()) {
          cq_release_pending_dependency_future_kind_counts[kind_index]++;
        } else {
          cq_release_pending_dependency_ready_kind_counts[kind_index]++;
        }
        if (dependency->issued_chunks == 0) {
          cq_release_pending_dependency_unissued_kind_counts[kind_index]++;
        } else if (dependency->issued_chunks < dependency->total_chunks) {
          cq_release_pending_dependency_partial_kind_counts[kind_index]++;
        } else if (dependency->ready_cycle == 0) {
          cq_release_pending_dependency_issued_wait_kind_counts[kind_index]++;
        }
        bool issue_after_wait = false;
        for (size_t issue_dep_index = 0;
             issue_dep_index < dependency->issue_after_events.size();
             ++issue_dep_index) {
          gids_control_event_t *issue_dependency =
              dependency->issue_after_events[issue_dep_index];
          if (!issue_dependency) continue;
          if (issue_dependency->ready_cycle == 0 ||
              issue_dependency->ready_cycle > now()) {
            issue_after_wait = true;
            break;
          }
        }
        if (issue_after_wait) {
          cq_release_pending_dependency_issue_after_kind_counts[kind_index]++;
        }
        if (dependency->dispatch_cycle > now()) {
          cq_release_pending_dependency_dispatch_future_kind_counts[kind_index]++;
        }
        if (dependency->next_issue_cycle > now()) {
          cq_release_pending_dependency_next_issue_future_kind_counts[kind_index]++;
        }
      }
    }
    std::string cq_release_pending_dependency_kind =
        format_u64_csv(cq_release_pending_dependency_kind_counts);
    std::string cq_release_pending_dependency_ready_kind =
        format_u64_csv(cq_release_pending_dependency_ready_kind_counts);
    std::string cq_release_pending_dependency_not_ready_kind =
        format_u64_csv(cq_release_pending_dependency_not_ready_kind_counts);
    std::string cq_release_pending_dependency_future_kind =
        format_u64_csv(cq_release_pending_dependency_future_kind_counts);
    std::string cq_release_pending_dependency_unissued_kind =
        format_u64_csv(cq_release_pending_dependency_unissued_kind_counts);
    std::string cq_release_pending_dependency_partial_kind =
        format_u64_csv(cq_release_pending_dependency_partial_kind_counts);
    std::string cq_release_pending_dependency_issued_wait_kind =
        format_u64_csv(cq_release_pending_dependency_issued_wait_kind_counts);
    std::string cq_release_pending_dependency_issue_after_kind =
        format_u64_csv(cq_release_pending_dependency_issue_after_kind_counts);
    std::string cq_release_pending_dependency_dispatch_future_kind =
        format_u64_csv(
            cq_release_pending_dependency_dispatch_future_kind_counts);
    std::string cq_release_pending_dependency_next_issue_future_kind =
        format_u64_csv(
            cq_release_pending_dependency_next_issue_future_kind_counts);
    unsigned long long storage_issue_pending =
        m_gids_storage_issue_events.size();
    unsigned long long storage_issue_pending_deferred_sq = 0;
    unsigned long long storage_issue_pending_sq_ticket_not_issued = 0;
    unsigned long long storage_issue_pending_sq_commit_wait = 0;
    unsigned long long storage_issue_pending_sq_commit_done = 0;
    unsigned long long storage_issue_pending_with_deps = 0;
    unsigned long long storage_issue_pending_ready_deps = 0;
    unsigned long long storage_issue_pending_not_ready_deps = 0;
    unsigned long long storage_issue_pending_future_deps = 0;
    unsigned long long storage_issue_pending_max_age = 0;
    std::vector<unsigned long long> storage_issue_pending_dependency_kind_counts(
        GIDS_CONTROL_EVENT_KIND_COUNT, 0);
    std::vector<unsigned long long>
        storage_issue_pending_dependency_ready_kind_counts(
            GIDS_CONTROL_EVENT_KIND_COUNT, 0);
    std::vector<unsigned long long>
        storage_issue_pending_dependency_not_ready_kind_counts(
            GIDS_CONTROL_EVENT_KIND_COUNT, 0);
    std::vector<unsigned long long>
        storage_issue_pending_dependency_future_kind_counts(
            GIDS_CONTROL_EVENT_KIND_COUNT, 0);
    std::vector<unsigned long long>
        storage_issue_pending_dependency_unissued_kind_counts(
            GIDS_CONTROL_EVENT_KIND_COUNT, 0);
    std::vector<unsigned long long>
        storage_issue_pending_dependency_partial_kind_counts(
            GIDS_CONTROL_EVENT_KIND_COUNT, 0);
    std::vector<unsigned long long>
        storage_issue_pending_dependency_issued_wait_kind_counts(
            GIDS_CONTROL_EVENT_KIND_COUNT, 0);
    std::vector<unsigned long long>
        storage_issue_pending_dependency_issue_after_kind_counts(
            GIDS_CONTROL_EVENT_KIND_COUNT, 0);
    std::vector<unsigned long long>
        storage_issue_pending_dependency_dispatch_future_kind_counts(
            GIDS_CONTROL_EVENT_KIND_COUNT, 0);
    std::vector<unsigned long long>
        storage_issue_pending_dependency_next_issue_future_kind_counts(
            GIDS_CONTROL_EVENT_KIND_COUNT, 0);
    for (std::list<gids_storage_issue_event_t *>::const_iterator it =
             m_gids_storage_issue_events.begin();
         it != m_gids_storage_issue_events.end(); ++it) {
      const gids_storage_issue_event_t *event = *it;
      if (!event) continue;
      unsigned long long age_base =
          event->enqueue_cycle != 0 ? event->enqueue_cycle
                                    : event->dispatch_cycle;
      if (age_base <= now()) {
        storage_issue_pending_max_age = std::max(
            storage_issue_pending_max_age, now() - age_base);
      }
      if (event->defer_sq_issue) {
        storage_issue_pending_deferred_sq++;
        if (!event->sq_ticket_issued) {
          storage_issue_pending_sq_ticket_not_issued++;
        } else if (!event->sq_commit_done) {
          storage_issue_pending_sq_commit_wait++;
        } else {
          storage_issue_pending_sq_commit_done++;
        }
      }
      if (event->control_dependencies.empty()) continue;
      storage_issue_pending_with_deps++;
      unsigned long long deps_ready_cycle = now();
      if (gids_control_dependencies_ready(event->control_dependencies,
                                          &deps_ready_cycle)) {
        storage_issue_pending_ready_deps++;
      } else if (deps_ready_cycle > now()) {
        storage_issue_pending_future_deps++;
      } else {
        storage_issue_pending_not_ready_deps++;
      }
      for (size_t dep_index = 0;
           dep_index < event->control_dependencies.size(); ++dep_index) {
        gids_control_event_t *dependency =
            event->control_dependencies[dep_index];
        if (!dependency ||
            dependency->kind >= GIDS_CONTROL_EVENT_KIND_COUNT) {
          continue;
        }
        size_t kind_index = static_cast<size_t>(dependency->kind);
        storage_issue_pending_dependency_kind_counts[kind_index]++;
        if (dependency->ready_cycle == 0) {
          storage_issue_pending_dependency_not_ready_kind_counts[kind_index]++;
        } else if (dependency->ready_cycle > now()) {
          storage_issue_pending_dependency_future_kind_counts[kind_index]++;
        } else {
          storage_issue_pending_dependency_ready_kind_counts[kind_index]++;
        }
        if (dependency->issued_chunks == 0) {
          storage_issue_pending_dependency_unissued_kind_counts[kind_index]++;
        } else if (dependency->issued_chunks < dependency->total_chunks) {
          storage_issue_pending_dependency_partial_kind_counts[kind_index]++;
        } else if (dependency->ready_cycle == 0) {
          storage_issue_pending_dependency_issued_wait_kind_counts[kind_index]++;
        }
        bool issue_after_wait = false;
        for (size_t issue_dep_index = 0;
             issue_dep_index < dependency->issue_after_events.size();
             ++issue_dep_index) {
          gids_control_event_t *issue_dependency =
              dependency->issue_after_events[issue_dep_index];
          if (!issue_dependency) continue;
          if (issue_dependency->ready_cycle == 0 ||
              issue_dependency->ready_cycle > now()) {
            issue_after_wait = true;
            break;
          }
        }
        if (issue_after_wait) {
          storage_issue_pending_dependency_issue_after_kind_counts[kind_index]++;
        }
        if (dependency->dispatch_cycle > now()) {
          storage_issue_pending_dependency_dispatch_future_kind_counts[kind_index]++;
        }
        if (dependency->next_issue_cycle > now()) {
          storage_issue_pending_dependency_next_issue_future_kind_counts
              [kind_index]++;
        }
      }
    }
    std::string storage_issue_pending_dependency_kind =
        format_u64_csv(storage_issue_pending_dependency_kind_counts);
    std::string storage_issue_pending_dependency_ready_kind =
        format_u64_csv(storage_issue_pending_dependency_ready_kind_counts);
    std::string storage_issue_pending_dependency_not_ready_kind =
        format_u64_csv(storage_issue_pending_dependency_not_ready_kind_counts);
    std::string storage_issue_pending_dependency_future_kind =
        format_u64_csv(storage_issue_pending_dependency_future_kind_counts);
    std::string storage_issue_pending_dependency_unissued_kind =
        format_u64_csv(storage_issue_pending_dependency_unissued_kind_counts);
    std::string storage_issue_pending_dependency_partial_kind =
        format_u64_csv(storage_issue_pending_dependency_partial_kind_counts);
    std::string storage_issue_pending_dependency_issued_wait_kind =
        format_u64_csv(storage_issue_pending_dependency_issued_wait_kind_counts);
    std::string storage_issue_pending_dependency_issue_after_kind =
        format_u64_csv(storage_issue_pending_dependency_issue_after_kind_counts);
    std::string storage_issue_pending_dependency_dispatch_future_kind =
        format_u64_csv(
            storage_issue_pending_dependency_dispatch_future_kind_counts);
    std::string storage_issue_pending_dependency_next_issue_future_kind =
        format_u64_csv(
            storage_issue_pending_dependency_next_issue_future_kind_counts);
    std::string direct_io_queue_selections =
        format_u64_csv(m_gids_direct_io_queue_selections);
    std::string storage_issue_queue_selections =
        format_u64_csv(m_gids_storage_issue_queue_selections);
    unsigned long long direct_io_poll_tokens_pending =
        m_gids_direct_io_poll_tokens_created >
                m_gids_direct_io_poll_tokens_completed
            ? m_gids_direct_io_poll_tokens_created -
                  m_gids_direct_io_poll_tokens_completed
            : 0;
    unsigned long long direct_io_cq_poll_wait_pending =
        m_gids_direct_io_mode
            ? static_cast<unsigned long long>(
                  m_gids_cq_poll_wait_events.size())
            : 0;
    unsigned long long direct_io_cq_poll_wait_pending_native_reads = 0;
    if (m_gids_direct_io_mode) {
      for (std::list<gids_cq_poll_wait_event_t>::const_iterator it =
               m_gids_cq_poll_wait_events.begin();
           it != m_gids_cq_poll_wait_events.end(); ++it) {
        direct_io_cq_poll_wait_pending_native_reads +=
            static_cast<unsigned long long>(it->pending_poll_events.size());
      }
    }
    unsigned long long direct_io_cq_release_pending = 0;
    unsigned long long direct_io_cq_release_pending_dependencies = 0;
    for (std::list<gids_cq_release_event_t *>::const_iterator it =
             m_gids_cq_releases.begin();
         it != m_gids_cq_releases.end(); ++it) {
      gids_cq_release_event_t *release_event = *it;
      if (!release_event || !release_event->direct_poll_token) continue;
      direct_io_cq_release_pending++;
      direct_io_cq_release_pending_dependencies +=
          static_cast<unsigned long long>(release_event->pending_dependencies);
    }
    unsigned long long direct_io_poll_groups_open =
        static_cast<unsigned long long>(
            m_gids_direct_poll_group_open_cycle.size());
    unsigned long long direct_io_poll_group_release_wait_open =
        static_cast<unsigned long long>(
            m_gids_direct_poll_group_release_wait_start.size());
    unsigned long long control_memory_pending =
        m_gids_control_memory_pending;
    fprintf(fp,
            "GIDS backend partition %u: enabled=1 range_base=0x%llx "
            "range_size=%llu range_all=%u storage_window_count=%zu "
            "storage_window_bytes=%llu storage_window_matched=%llu "
            "storage_window_unmatched=%llu storage_window_reloads=%llu "
            "storage_window_malformed=%llu page=%llu cache_pages=%llu "
            "valid=%llu dirty=%llu busy=%llu refcounted_pages=%llu "
            "live_page_refs=%llu fills=%zu inflight=%llu "
            "qdepth=%u max_waiters_per_page=%llu "
            "hit_rate=%.6f accesses=%llu hits=%llu misses=%llu "
            "cache_probes=%llu busy_waits=%llu queue_full=%llu "
            "sq_full=%llu cq_full=%llu cid_full=%llu "
            "bam_queue_admission_checks=%llu "
            "bam_sq_admission_blocks=%llu "
            "bam_cq_admission_blocks=%llu "
            "bam_cid_admission_blocks=%llu "
            "bam_queue_admission_wait_events=%llu "
            "bam_queue_admission_wait_cycles=%llu "
            "bam_queue_admission_wait_max_cycles=%llu "
            "sq_occupancy_max=%llu cq_occupancy_max=%llu "
            "cid_occupancy_max=%llu "
            "sq_global_occupancy_max=%llu "
            "cq_global_occupancy_max=%llu "
            "cid_global_occupancy_max=%llu "
            "sq_total_occupancy_max=%llu cq_total_occupancy_max=%llu "
            "cid_total_occupancy_max=%llu "
            "sq_global_total_occupancy_max=%llu "
            "cq_global_total_occupancy_max=%llu "
            "cid_global_total_occupancy_max=%llu "
            "cache_full=%llu evictions=%llu dirty_evictions=%llu "
            "storage_reads=%llu storage_writebacks=%llu "
            "storage_read_completions=%llu "
            "storage_writeback_completions=%llu "
            "storage_first_completion_cycle=%llu "
            "storage_last_completion_cycle=%llu "
            "writeback_latency_cycles=%llu "
            "direct_io_reads=%llu direct_io_writes=%llu "
            "direct_io_completions=%llu "
            "direct_io_first_completion_cycle=%llu "
            "direct_io_last_completion_cycle=%llu "
            "direct_io_active_lanes=%llu "
            "direct_io_max_active_lanes=%llu "
            "direct_io_logical_producers_started=%llu "
            "direct_io_max_producer_residency=%llu "
            "direct_io_resident_producers_completed=%llu "
            "direct_io_resident_completion_cycles=%llu "
            "direct_io_resident_completion_max_cycles=%llu "
            "direct_io_producers_started=%llu "
            "direct_io_producer_commands_configured=%llu "
            "direct_io_producer_commands_issued=%llu "
            "direct_io_producer_quiesce_events=%llu "
            "direct_io_producer_quiesced_commands=%llu "
            "direct_io_max_pending_producers=%llu "
            "direct_io_producer_refill_attempts=%llu "
            "direct_io_producer_refill_successes=%llu "
            "direct_io_queue_binding_events=%llu "
            "direct_io_queue_binding_reuses=%llu "
            "direct_io_inflight_commands_max=%llu "
            "direct_io_refill_after_completion_events=%llu "
            "direct_io_refill_after_completion_cycles=%llu "
            "direct_io_refill_after_completion_max_cycles=%llu "
            "direct_io_producer_async_depth_waits=%llu "
            "direct_io_producer_dispatch_waits=%llu "
            "direct_io_producer_dormant_wait_events=%llu "
            "direct_io_producer_dormant_wakeups=%llu "
            "direct_io_producer_dormant_wait_cycles=%llu "
            "direct_io_producer_resident_hol_skips=%llu "
            "direct_io_dormant_producers=%llu "
            "direct_io_max_dormant_producers=%llu "
            "direct_io_producer_control_dep_waits=%llu "
            "direct_io_producer_control_dep_wait_cycles=%llu "
            "direct_io_producer_blocked_storage_queue=%llu "
            "direct_io_producer_blocked_worker_queue=%llu "
            "direct_io_producer_blocked_sq=%llu "
            "direct_io_producer_blocked_cq=%llu "
            "direct_io_producer_blocked_cid=%llu "
            "direct_io_producer_blocked_invalid=%llu "
            "direct_io_pending_commands=%llu "
            "direct_io_pending_commands_max=%llu "
            "direct_io_queue_sample_cycles=%llu "
            "direct_io_sq_occupancy_sample_sum=%llu "
            "direct_io_cq_occupancy_sample_sum=%llu "
            "direct_io_cid_occupancy_sample_sum=%llu "
            "direct_io_pending_commands_sample_sum=%llu "
            "direct_io_producer_inflight_sample_sum=%llu "
            "direct_io_sq_visibility_events=%llu "
            "direct_io_sq_visibility_cycles=%llu "
            "direct_io_sq_visibility_max_cycles=%llu "
            "direct_io_batch_flushes=%llu "
            "direct_io_batch_flush_commands=%llu "
            "direct_io_batch_flush_max_commands=%llu "
            "direct_io_poll_groups_created=%llu "
            "direct_io_poll_groups_completed=%llu "
            "direct_io_poll_group_commands=%llu "
            "direct_io_poll_group_barrier_cycles=%llu "
            "direct_io_poll_group_release_wait_events=%llu "
            "direct_io_poll_group_release_wait_cycles=%llu "
            "direct_io_poll_group_release_wait_max_cycles=%llu "
            "direct_io_poll_tokens_created=%llu "
            "direct_io_poll_tokens_completed=%llu "
            "direct_io_poll_token_group_barrier_wait_cycles=%llu "
            "direct_io_poll_token_group_barrier_wait_max_cycles=%llu "
            "direct_io_poll_token_group_cursor_wait_cycles=%llu "
            "direct_io_poll_token_group_cursor_wait_max_cycles=%llu "
            "direct_io_poll_token_cq_poll_cycles=%llu "
            "direct_io_poll_token_cq_poll_max_cycles=%llu "
            "direct_io_poll_token_cq_dequeue_cycles=%llu "
            "direct_io_poll_token_cq_dequeue_max_cycles=%llu "
            "direct_io_poll_token_cid_release_cycles=%llu "
            "direct_io_poll_token_cid_release_max_cycles=%llu "
            "direct_io_poll_token_release_wait_events=%llu "
            "direct_io_poll_token_release_wait_cycles=%llu "
            "direct_io_poll_token_release_wait_max_cycles=%llu "
            "direct_io_poll_tokens_pending=%llu "
            "direct_io_cq_poll_wait_pending=%llu "
            "direct_io_cq_poll_wait_pending_native_reads=%llu "
            "direct_io_cq_release_pending=%llu "
            "direct_io_cq_release_pending_dependencies=%llu "
            "direct_io_poll_groups_open=%llu "
            "direct_io_poll_group_release_wait_open=%llu "
            "storage_issue_pending=%llu "
            "storage_issue_pending_deferred_sq=%llu "
            "storage_issue_pending_sq_ticket_not_issued=%llu "
            "storage_issue_pending_sq_commit_wait=%llu "
            "storage_issue_pending_sq_commit_done=%llu "
            "storage_issue_pending_with_deps=%llu "
            "storage_issue_pending_ready_deps=%llu "
            "storage_issue_pending_not_ready_deps=%llu "
            "storage_issue_pending_future_deps=%llu "
            "storage_issue_pending_max_age=%llu "
            "storage_issue_pending_dependency_kind=%s "
            "storage_issue_pending_dependency_ready_kind=%s "
            "storage_issue_pending_dependency_not_ready_kind=%s "
            "storage_issue_pending_dependency_future_kind=%s "
            "storage_issue_pending_dependency_unissued_kind=%s "
            "storage_issue_pending_dependency_partial_kind=%s "
            "storage_issue_pending_dependency_issued_wait_kind=%s "
            "storage_issue_pending_dependency_issue_after_kind=%s "
            "storage_issue_pending_dependency_dispatch_future_kind=%s "
            "storage_issue_pending_dependency_next_issue_future_kind=%s "
            "storage_issue_queue_selections=%s "
            "direct_io_queue_selections=%s "
            "direct_io_burst_precheck_commands=%llu "
            "direct_io_burst_precheck_blocks=%llu "
            "direct_io_burst_precheck_blocked_commands=%llu "
            "transactions_created=%llu "
            "transactions_completed=%llu transactions_inflight=%llu "
            "transactions_legacy_l2_bridge=%llu pre_l2_pseudo_ops=%llu "
            "cache_slot_replay_requests=%llu "
            "cache_slot_replay_bytes=%llu "
            "cache_slot_replay_return_annotations=%llu "
            "cache_slot_replay_return_chunks=%llu "
            "cache_slot_replay_return_bytes=%llu "
            "cross_page_requests=%llu cross_page_bytes=%llu "
            "cache_slot_replay_completions=%llu "
            "cache_slot_replay_orphan_requests=%llu "
            "cache_slot_replay_orphan_completions=%llu "
            "cache_slot_ref_acquires=%llu "
            "cache_slot_ref_releases=%llu "
            "cache_slot_l2_invalidation_requests=%llu "
            "cache_slot_l2_invalidation_lines=%llu "
            "cache_slot_l2_invalidation_hits=%llu "
            "shader_replay_tokens_created=%llu "
            "shader_replay_tokens_issued=%llu "
            "shader_replay_tokens_completed=%llu "
            "shader_replay_token_wait_cycles=%llu "
            "shader_replay_ldst_instructions=%llu "
            "shader_replay_ldst_issue_cycles=%llu "
            "shader_replay_ldst_wait_cycles=%llu "
            "shader_replay_ldst_max_wait_cycles=%llu "
            "shader_completion_tokens=%llu "
            "original_mem_fetch_completions=%llu "
            "normal_l2_mshr_held_cycles_by_gids=%llu "
            "micro_ops_total=%llu micro_op_cycles=%llu "
            "micro_op_memory_bytes=%llu micro_op_atomic_ops=%llu "
            "micro_op_issue_cycles=%llu "
            "micro_op_scoreboard_wait_cycles=%llu "
            "micro_op_sm_issue_wait_cycles=%llu "
            "micro_op_max_issue_wait_cycles=%llu "
            "micro_op_scoreboard_wait_by_kind=%s "
            "micro_op_sm_wait_by_kind=%s "
            "micro_op_max_issue_wait_by_kind=%s "
            "micro_op_scoreboard_wait_edge_by_kind=%s "
            "uop_match_page=%llu uop_cache_probe=%llu "
            "uop_ref_acquire=%llu uop_victim_select=%llu "
            "uop_build_nvme_cmd=%llu uop_sq_reserve=%llu "
            "uop_sq_commit=%llu uop_mmio_doorbell=%llu "
            "uop_cq_poll=%llu uop_cq_consume=%llu "
            "uop_cache_slot_replay=%llu "
            "uop_ref_release=%llu uop_wait=%llu hbm_fills=%llu "
            "hbm_fill_bytes=%llu hbm_hit_reads=%llu hbm_hit_writes=%llu "
            "hbm_hit_read_bytes=%llu hbm_hit_write_bytes=%llu "
            "pcie_mmio_doorbells=%llu pcie_mmio_bytes=%llu "
            "pcie_sqe_fetches=%llu pcie_sqe_fetch_bytes=%llu "
            "pcie_prp_fetches=%llu pcie_prp_fetch_bytes=%llu "
            "pcie_read_dma=%llu pcie_read_dma_bytes=%llu "
            "pcie_write_dma=%llu pcie_write_dma_bytes=%llu "
            "pcie_cqe_writes=%llu pcie_cqe_write_bytes=%llu "
            "pcie_fabric_events=%llu pcie_fabric_bytes=%llu "
            "pcie_fabric_service_cycles=%llu "
            "pcie_fabric_queue_delay=%llu "
            "pcie_fabric_max_queue_delay=%llu "
            "pcie_fabric_g2d_events=%llu pcie_fabric_g2d_bytes=%llu "
            "pcie_fabric_g2d_service_cycles=%llu "
            "pcie_fabric_g2d_queue_delay=%llu "
            "pcie_fabric_g2d_max_queue_delay=%llu "
            "pcie_fabric_d2g_events=%llu pcie_fabric_d2g_bytes=%llu "
            "pcie_fabric_d2g_service_cycles=%llu "
            "pcie_fabric_d2g_queue_delay=%llu "
            "pcie_fabric_d2g_max_queue_delay=%llu "
            "pcie_fabric_mmio_events=%llu pcie_fabric_mmio_bytes=%llu "
            "pcie_fabric_mmio_service_cycles=%llu "
            "pcie_fabric_mmio_queue_delay=%llu "
            "pcie_fabric_mmio_max_queue_delay=%llu "
            "storage_unit_ops=%llu storage_sched_delay=%llu "
            "storage_min_delay=%llu storage_queue_delay=%llu "
            "storage_max_queue_delay=%llu "
            "swarmio_unit_ops=%llu swarmio_sched_delay=%llu "
            "swarmio_min_delay=%llu swarmio_queue_delay=%llu "
            "swarmio_max_queue_delay=%llu swarmio_service_dispatches=%llu "
            "swarmio_worker_queue_full=%llu swarmio_worker_queue_max=%llu "
            "swarmio_commit_queue_full=%llu "
            "swarmio_commit_queue_max=%llu "
            "swarmio_commit_queue_wait_events=%llu "
            "swarmio_commit_queue_wait_cycles=%llu "
            "swarmio_commit_queue_wait_max_cycles=%llu "
            "swarmio_dispatch_fetches=%llu "
            "swarmio_dispatch_sqe_fetched=%llu "
            "swarmio_dispatch_fetch_bytes=%llu "
            "swarmio_dispatch_max_batch=%llu "
            "swarmio_worker_dma_requests=%llu "
            "swarmio_worker_dma_descs=%llu "
            "swarmio_worker_dma_batches=%llu "
            "swarmio_worker_dma_queue_delay=%llu "
            "swarmio_worker_dma_max_queue_delay=%llu "
            "swarmio_commit_enqueues=%llu "
            "swarmio_commit_completions=%llu "
            "swarmio_commit_queue_delay=%llu "
            "swarmio_commit_max_queue_delay=%llu "
            "sq_doorbells=%llu cq_doorbells=%llu sq_doorbell_cycles=%llu "
            "cq_doorbell_cycles=%llu cq_poll_attempts=%llu "
            "cq_poll_hits=%llu cq_poll_misses=%llu cq_poll_cycles=%llu "
            "cq_poll_wait_rounds=%llu cq_poll_wait_cycles=%llu "
            "cq_poll_wait_max_cycles=%llu "
            "cq_poll_wait_scan_cycles=%llu "
            "cq_poll_wait_scan_visits=%llu "
            "cq_poll_wait_native_sleep_events=%llu "
            "cq_release_pending=%zu cq_release_max_pending=%llu "
            "cq_release_events=%llu cq_release_completions=%llu "
            "cq_release_scan_cycles=%llu cq_release_scan_visits=%llu "
            "cq_release_future_skips=%llu "
            "cq_release_dependency_wait_events=%llu "
            "cq_release_dependency_wait_cycles=%llu "
            "cq_release_dependency_max_wait_cycles=%llu "
            "cq_release_dependency_blocked_kind=%s "
            "cq_release_dependency_blocked_not_ready_kind=%s "
            "cq_release_dependency_blocked_future_kind=%s "
            "cq_release_pending_dependency_kind=%s "
            "cq_release_pending_dependency_ready_kind=%s "
            "cq_release_pending_dependency_not_ready_kind=%s "
            "cq_release_pending_dependency_future_kind=%s "
            "cq_release_pending_dependency_unissued_kind=%s "
            "cq_release_pending_dependency_partial_kind=%s "
            "cq_release_pending_dependency_issued_wait_kind=%s "
            "cq_release_pending_dependency_issue_after_kind=%s "
            "cq_release_pending_dependency_dispatch_future_kind=%s "
            "cq_release_pending_dependency_next_issue_future_kind=%s "
            "cq_scan_entries=%llu cq_scan_rounds=%llu "
            "cq_phase_mismatches=%llu sq_tail_wraps=%llu "
            "sq_head_wraps=%llu cq_tail_wraps=%llu cq_head_wraps=%llu "
            "sq_ticket_wait_cycles=%llu "
            "sq_ticket_turn_wait_events=%llu "
            "sq_ticket_turn_wait_max_cycles=%llu "
            "sq_resident_ticket_events=%llu "
            "sq_resident_ticket_wait_events=%llu "
            "sq_resident_ticket_commits=%llu "
            "sq_hole_cycles=%llu "
            "sq_doorbell_batches=%llu sq_doorbell_sqe_total=%llu "
            "sq_completion_holes=%llu "
            "sq_out_of_order_completions=%llu "
            "sq_head_advance_total=%llu "
            "polling_warp_reentries=%llu polling_warp_cycles=%llu "
            "waiting_warp_events=%llu "
            "cid_allocations=%llu cid_releases=%llu "
            "metadata_requests=%llu metadata_bytes=%llu "
            "metadata_service_cycles=%llu metadata_queue_delay=%llu "
            "metadata_max_queue_delay=%llu replacement_scans=%llu "
            "replacement_second_chances=%llu "
            "bam_refcount_acquires=%llu bam_refcount_releases=%llu "
            "bam_state_fetch_adds=%llu bam_busy_state_polls=%llu "
            "bam_busy_poll_cycles=%llu bam_slot_lock_attempts=%llu "
            "bam_slot_lock_successes=%llu bam_slot_lock_failures=%llu "
            "bam_victim_refcount_blocked=%llu "
            "bam_dirty_victim_writebacks=%llu "
            "bam_tlb_lookups=%llu bam_metadata_atomic_ops=%llu "
            "bam_metadata_atomic_bytes=%llu "
            "bam_warp_groups=%llu bam_warp_leaders=%llu "
            "bam_warp_coalesced_lanes=%llu "
            "bam_warp_divergent_groups=%llu "
            "bam_cache_lock_retries=%llu "
            "bam_slot_state_reads=%llu bam_slot_state_writes=%llu "
            "bam_clock_hand_updates=%llu "
            "bam_queue_ticket_fetch_adds=%llu "
            "bam_queue_lock_acquires=%llu "
            "bam_queue_lock_retries=%llu "
            "bam_queue_lock_backoff_cycles=%llu "
            "bam_queue_lock_max_backoff_cycles=%llu "
            "bam_cid_ticket_fetch_adds=%llu "
            "bam_cid_state_fetch_ors=%llu "
            "bam_cid_state_stores=%llu "
            "bam_cq_pos_lock_acquires=%llu "
            "bam_cq_pos_lock_retries=%llu "
            "bam_cq_pos_lock_backoff_cycles=%llu "
            "bam_cq_pos_lock_max_backoff_cycles=%llu "
            "bam_cq_pos_lock_hold_cycles=%llu "
            "bam_cq_pos_lock_max_hold_cycles=%llu "
            "bam_prp1_reads=%llu bam_prp2_reads=%llu "
            "bam_prp_table_read_bytes=%llu "
            "bam_nvm_cmd_headers=%llu "
            "bam_nvm_cmd_data_ptrs=%llu "
            "bam_nvm_cmd_rw_blks=%llu bam_second_reads=%llu "
            "bam_pc_q_head_reads=%llu bam_pc_q_head_writes=%llu "
            "bam_pc_q_tail_fetch_adds=%llu "
            "bam_pc_q_lock_acquires=%llu "
            "bam_extra_reads_updates=%llu "
            "control_memory_requests=%llu control_memory_reads=%llu "
            "control_memory_writes=%llu control_memory_bytes=%llu "
            "control_memory_service_cycles=%llu "
            "control_memory_queue_delay=%llu "
            "control_memory_max_queue_delay=%llu "
            "control_memory_full=%llu control_memory_pending=%llu "
            "control_memory_max_pending=%llu "
            "control_native_reads=%llu control_native_writes=%llu "
            "control_native_completions=%llu "
            "control_native_rejections=%llu "
            "control_native_target_read_chunks=%s "
            "control_native_target_write_chunks=%s "
            "control_native_target_rejections=%s "
            "control_warp_ordered_events=%llu "
            "control_warp_issue_wait=%llu "
            "control_warp_max_issue_wait=%llu "
            "control_event_scan_cycles=%llu "
            "control_event_scan_visits=%llu "
            "control_event_future_skips=%llu "
            "control_event_blocked_warp_skips=%llu "
            "control_event_blocked_warp_dormant=%llu "
            "control_event_blocked_warp_wakeups=%llu "
            "control_event_issue_wait_skips=%llu "
            "control_event_retained_ready=%llu "
            "control_event_erases=%llu "
            "control_issue_dependency_links=%llu "
            "control_issue_dependency_wait_events=%llu "
            "control_issue_dependency_wait_cycles=%llu "
            "control_issue_dependency_max_wait_cycles=%llu "
            "control_kind_requests=%s control_kind_bytes=%s "
            "control_kind_chunks=%s control_kind_native_chunks=%s "
            "control_kind_native_rejections=%s "
            "control_kind_scan_visits=%s "
            "control_kind_issue_wait_skips=%s "
            "control_kind_retained_ready=%s "
            "logical_access_requests=%llu logical_access_ops=%llu "
            "logical_access_bytes=%llu logical_access_service_cycles=%llu "
            "logical_access_queue_delay=%llu "
            "logical_access_max_queue_delay=%llu "
            "dram_cache_requests=%llu dram_cache_hit_requests=%llu "
            "dram_cache_fill_requests=%llu "
            "dram_cache_writeback_requests=%llu "
            "dram_cache_read_bytes=%llu dram_cache_write_bytes=%llu "
            "dram_cache_service_cycles=%llu "
            "dram_cache_queue_delay=%llu "
            "dram_cache_max_queue_delay=%llu dram_cache_full=%llu "
            "dram_cache_pending=%zu dram_cache_max_pending=%llu "
            "dram_cache_native_reads=%llu "
            "dram_cache_native_writes=%llu "
            "dram_cache_native_completions=%llu "
            "dram_cache_native_rejections=%llu "
            "dram_cache_fill_native_writes=%llu "
            "dram_cache_hit_native_reads=%llu "
            "dram_cache_hit_native_writes=%llu "
            "dram_cache_writeback_native_reads=%llu "
            "accepted_reads=%llu completed_reads=%llu "
            "accepted_writes=%llu completed_writes=%llu rejected=%u "
            "rejected_inflight=%u rejected_native=%u backend_full=%llu "
            "stall_cycles=%llu max_stall_cycles=%llu "
            "sq_head_target_raises=%llu\n",
            m_partition_id, m_gids_storage_base, m_gids_storage_size,
            m_gids_range_all ? 1 : 0, m_gids_storage_windows.size(),
            m_gids_storage_window_bytes,
            m_gids_storage_window_matched_accesses,
            m_gids_storage_window_unmatched_accesses,
            m_gids_storage_window_reloads,
            m_gids_storage_window_malformed_lines, m_gids_cache_page_size,
            reported_cache_pages, valid_pages, dirty_pages, busy_pages,
            refcounted_pages, live_page_refs, m_gids_fills.size(), inflight,
            m_gids_storage_queue_depth, m_gids_max_waiters_per_page,
            hit_rate, m_gids_accesses, m_gids_hits, m_gids_misses,
            m_gids_cache_probes, m_gids_busy_waits, m_gids_queue_full,
            m_gids_sq_full, m_gids_cq_full, m_gids_cid_full,
            m_gids_bam_queue_admission_checks,
            m_gids_bam_sq_admission_blocks,
            m_gids_bam_cq_admission_blocks,
            m_gids_bam_cid_admission_blocks,
            m_gids_bam_queue_admission_wait_events,
            m_gids_bam_queue_admission_wait_cycles,
            m_gids_bam_queue_admission_wait_max_cycles,
            m_gids_sq_occupancy_max, m_gids_cq_occupancy_max,
            m_gids_cid_occupancy_max,
            s_gids_global_sq_occupancy_max,
            s_gids_global_cq_occupancy_max,
            s_gids_global_cid_occupancy_max,
            m_gids_sq_total_occupancy_max, m_gids_cq_total_occupancy_max,
            m_gids_cid_total_occupancy_max,
            s_gids_global_sq_total_occupancy_max,
            s_gids_global_cq_total_occupancy_max,
            s_gids_global_cid_total_occupancy_max,
            m_gids_cache_full, m_gids_evictions, m_gids_dirty_evictions,
            m_gids_storage_read_requests, m_gids_storage_writeback_requests,
            m_gids_storage_read_completions,
            m_gids_storage_writeback_completions,
            m_gids_storage_first_completion_cycle,
            m_gids_storage_last_completion_cycle,
            m_gids_writeback_latency_cycles,
            m_gids_direct_io_read_requests, m_gids_direct_io_write_requests,
            m_gids_direct_io_completions,
            m_gids_direct_io_first_completion_cycle,
            m_gids_direct_io_last_completion_cycle,
            m_gids_direct_io_active_lanes,
            m_gids_direct_io_max_active_lanes,
            m_gids_direct_io_logical_producers_started,
            m_gids_direct_io_max_producer_residency,
            m_gids_direct_io_resident_producers_completed,
            m_gids_direct_io_resident_completion_cycles,
            m_gids_direct_io_resident_completion_max_cycles,
            m_gids_direct_io_producers_started,
            m_gids_direct_io_producer_commands_configured,
            m_gids_direct_io_producer_commands_issued,
            m_gids_direct_io_producer_quiesce_events,
            m_gids_direct_io_producer_quiesced_commands,
            m_gids_direct_io_max_pending_producers,
            m_gids_direct_io_producer_refill_attempts,
            m_gids_direct_io_producer_refill_successes,
            m_gids_direct_io_queue_binding_events,
            m_gids_direct_io_queue_binding_reuses,
            m_gids_direct_io_inflight_commands_max,
            m_gids_direct_io_refill_after_completion_events,
            m_gids_direct_io_refill_after_completion_cycles,
            m_gids_direct_io_refill_after_completion_max_cycles,
            m_gids_direct_io_producer_async_depth_waits,
            m_gids_direct_io_producer_dispatch_waits,
            m_gids_direct_io_producer_dormant_wait_events,
            m_gids_direct_io_producer_dormant_wakeups,
            m_gids_direct_io_producer_dormant_wait_cycles,
            m_gids_direct_io_producer_resident_hol_skips,
            m_gids_direct_io_dormant_producers,
            m_gids_direct_io_max_dormant_producers,
            m_gids_direct_io_producer_control_dep_waits,
            m_gids_direct_io_producer_control_dep_wait_cycles,
            m_gids_direct_io_producer_blocked_storage_queue,
            m_gids_direct_io_producer_blocked_worker_queue,
            m_gids_direct_io_producer_blocked_sq,
            m_gids_direct_io_producer_blocked_cq,
            m_gids_direct_io_producer_blocked_cid,
            m_gids_direct_io_producer_blocked_invalid,
            m_gids_direct_io_pending_commands,
            m_gids_direct_io_pending_commands_max,
            m_gids_direct_io_queue_sample_cycles,
            m_gids_direct_io_sq_occupancy_sample_sum,
            m_gids_direct_io_cq_occupancy_sample_sum,
            m_gids_direct_io_cid_occupancy_sample_sum,
            m_gids_direct_io_pending_commands_sample_sum,
            m_gids_direct_io_producer_inflight_sample_sum,
            m_gids_direct_io_sq_visibility_events,
            m_gids_direct_io_sq_visibility_cycles,
            m_gids_direct_io_sq_visibility_max_cycles,
            m_gids_direct_io_batch_flushes,
            m_gids_direct_io_batch_flush_commands,
            m_gids_direct_io_batch_flush_max_commands,
            m_gids_direct_io_poll_groups_created,
            m_gids_direct_io_poll_groups_completed,
            m_gids_direct_io_poll_group_commands,
            m_gids_direct_io_poll_group_barrier_cycles,
            m_gids_direct_io_poll_group_release_wait_events,
            m_gids_direct_io_poll_group_release_wait_cycles,
            m_gids_direct_io_poll_group_release_wait_max_cycles,
            m_gids_direct_io_poll_tokens_created,
            m_gids_direct_io_poll_tokens_completed,
            m_gids_direct_io_poll_token_group_barrier_wait_cycles,
            m_gids_direct_io_poll_token_group_barrier_wait_max_cycles,
            m_gids_direct_io_poll_token_group_cursor_wait_cycles,
            m_gids_direct_io_poll_token_group_cursor_wait_max_cycles,
            m_gids_direct_io_poll_token_cq_poll_cycles,
            m_gids_direct_io_poll_token_cq_poll_max_cycles,
            m_gids_direct_io_poll_token_cq_dequeue_cycles,
            m_gids_direct_io_poll_token_cq_dequeue_max_cycles,
            m_gids_direct_io_poll_token_cid_release_cycles,
            m_gids_direct_io_poll_token_cid_release_max_cycles,
            m_gids_direct_io_poll_token_release_wait_events,
            m_gids_direct_io_poll_token_release_wait_cycles,
            m_gids_direct_io_poll_token_release_wait_max_cycles,
            direct_io_poll_tokens_pending,
            direct_io_cq_poll_wait_pending,
            direct_io_cq_poll_wait_pending_native_reads,
            direct_io_cq_release_pending,
            direct_io_cq_release_pending_dependencies,
            direct_io_poll_groups_open,
            direct_io_poll_group_release_wait_open,
            storage_issue_pending,
            storage_issue_pending_deferred_sq,
            storage_issue_pending_sq_ticket_not_issued,
            storage_issue_pending_sq_commit_wait,
            storage_issue_pending_sq_commit_done,
            storage_issue_pending_with_deps,
            storage_issue_pending_ready_deps,
            storage_issue_pending_not_ready_deps,
            storage_issue_pending_future_deps,
            storage_issue_pending_max_age,
            storage_issue_pending_dependency_kind.c_str(),
            storage_issue_pending_dependency_ready_kind.c_str(),
            storage_issue_pending_dependency_not_ready_kind.c_str(),
            storage_issue_pending_dependency_future_kind.c_str(),
            storage_issue_pending_dependency_unissued_kind.c_str(),
            storage_issue_pending_dependency_partial_kind.c_str(),
            storage_issue_pending_dependency_issued_wait_kind.c_str(),
            storage_issue_pending_dependency_issue_after_kind.c_str(),
            storage_issue_pending_dependency_dispatch_future_kind.c_str(),
            storage_issue_pending_dependency_next_issue_future_kind.c_str(),
            storage_issue_queue_selections.c_str(),
            direct_io_queue_selections.c_str(),
            m_gids_direct_io_burst_precheck_commands,
            m_gids_direct_io_burst_precheck_blocks,
            m_gids_direct_io_burst_precheck_blocked_commands,
            m_gids_transactions_created, m_gids_transactions_completed,
            m_gids_transactions_inflight,
            m_gids_transactions_legacy_l2_bridge,
            m_gids_pre_l2_pseudo_ops,
            m_gids_cache_slot_replay_requests,
            m_gids_cache_slot_replay_bytes,
            m_gids_cache_slot_replay_return_annotations,
            m_gids_cache_slot_replay_return_chunks,
            m_gids_cache_slot_replay_return_bytes,
            m_gids_cross_page_requests,
            m_gids_cross_page_bytes,
            m_gids_cache_slot_replay_completions,
            m_gids_cache_slot_replay_orphan_requests,
            m_gids_cache_slot_replay_orphan_completions,
            m_gids_cache_slot_ref_acquires,
            m_gids_cache_slot_ref_releases,
            m_gids_cache_slot_l2_invalidation_requests,
            m_gids_cache_slot_l2_invalidation_lines,
            m_gids_cache_slot_l2_invalidation_hits,
            m_gids_shader_replay_tokens_created,
            m_gids_shader_replay_tokens_issued,
            m_gids_shader_replay_tokens_completed,
            m_gids_shader_replay_token_wait_cycles,
            m_gids_shader_replay_ldst_instructions,
            m_gids_shader_replay_ldst_issue_cycles,
            m_gids_shader_replay_ldst_wait_cycles,
            m_gids_shader_replay_ldst_max_wait_cycles,
            m_gids_shader_completion_tokens,
            m_gids_original_mem_fetch_completions,
            m_gids_normal_l2_mshr_held_cycles_by_gids,
            micro_ops_total, micro_op_cycles, micro_op_memory_bytes,
            micro_op_atomic_ops, micro_op_issue_cycles,
            m_gids_micro_op_scoreboard_wait_cycles,
            m_gids_micro_op_sm_issue_wait_cycles,
            m_gids_micro_op_max_issue_wait_cycles,
            micro_op_scoreboard_wait_by_kind.c_str(),
            micro_op_sm_wait_by_kind.c_str(),
            micro_op_max_issue_wait_by_kind.c_str(),
            micro_op_scoreboard_wait_edge_by_kind.c_str(),
            m_gids_micro_op_counts[GIDS_UOP_MATCH_PAGE],
            m_gids_micro_op_counts[GIDS_UOP_CACHE_PROBE],
            m_gids_micro_op_counts[GIDS_UOP_REF_ACQUIRE],
            m_gids_micro_op_counts[GIDS_UOP_VICTIM_SELECT],
            m_gids_micro_op_counts[GIDS_UOP_BUILD_NVME_CMD],
            m_gids_micro_op_counts[GIDS_UOP_SQ_RESERVE],
            m_gids_micro_op_counts[GIDS_UOP_SQ_COMMIT],
            m_gids_micro_op_counts[GIDS_UOP_MMIO_DOORBELL],
            m_gids_micro_op_counts[GIDS_UOP_CQ_POLL],
            m_gids_micro_op_counts[GIDS_UOP_CQ_CONSUME],
            m_gids_micro_op_counts[GIDS_UOP_CACHE_SLOT_REPLAY],
            m_gids_micro_op_counts[GIDS_UOP_REF_RELEASE],
            m_gids_micro_op_counts[GIDS_UOP_WAIT],
            m_gids_hbm_fill_requests, m_gids_hbm_fill_bytes,
            m_gids_hbm_hit_read_requests, m_gids_hbm_hit_write_requests,
            m_gids_hbm_hit_read_bytes, m_gids_hbm_hit_write_bytes,
            m_gids_pcie_requests[GIDS_PCIE_MMIO_DOORBELL],
            m_gids_pcie_bytes[GIDS_PCIE_MMIO_DOORBELL],
            m_gids_pcie_requests[GIDS_PCIE_SQE_FETCH],
            m_gids_pcie_bytes[GIDS_PCIE_SQE_FETCH],
            m_gids_pcie_requests[GIDS_PCIE_PRP_FETCH],
            m_gids_pcie_bytes[GIDS_PCIE_PRP_FETCH],
            m_gids_pcie_requests[GIDS_PCIE_READ_DATA_DMA],
            m_gids_pcie_bytes[GIDS_PCIE_READ_DATA_DMA],
            m_gids_pcie_requests[GIDS_PCIE_WRITE_DATA_DMA],
            m_gids_pcie_bytes[GIDS_PCIE_WRITE_DATA_DMA],
            m_gids_pcie_requests[GIDS_PCIE_CQE_WRITE],
            m_gids_pcie_bytes[GIDS_PCIE_CQE_WRITE],
            pcie_fabric_events, pcie_fabric_bytes,
            pcie_fabric_service_cycles, pcie_fabric_queue_delay_cycles,
            pcie_fabric_max_queue_delay,
            m_gids_pcie_fabric_events[GIDS_PCIE_FABRIC_GPU_TO_DEVICE],
            m_gids_pcie_fabric_bytes[GIDS_PCIE_FABRIC_GPU_TO_DEVICE],
            m_gids_pcie_fabric_service_cycles
                [GIDS_PCIE_FABRIC_GPU_TO_DEVICE],
            m_gids_pcie_fabric_queue_delay_cycles
                [GIDS_PCIE_FABRIC_GPU_TO_DEVICE],
            m_gids_pcie_fabric_max_queue_delay
                [GIDS_PCIE_FABRIC_GPU_TO_DEVICE],
            m_gids_pcie_fabric_events[GIDS_PCIE_FABRIC_DEVICE_TO_GPU],
            m_gids_pcie_fabric_bytes[GIDS_PCIE_FABRIC_DEVICE_TO_GPU],
            m_gids_pcie_fabric_service_cycles
                [GIDS_PCIE_FABRIC_DEVICE_TO_GPU],
            m_gids_pcie_fabric_queue_delay_cycles
                [GIDS_PCIE_FABRIC_DEVICE_TO_GPU],
            m_gids_pcie_fabric_max_queue_delay
                [GIDS_PCIE_FABRIC_DEVICE_TO_GPU],
            m_gids_pcie_fabric_events[GIDS_PCIE_FABRIC_MMIO],
            m_gids_pcie_fabric_bytes[GIDS_PCIE_FABRIC_MMIO],
            m_gids_pcie_fabric_service_cycles[GIDS_PCIE_FABRIC_MMIO],
            m_gids_pcie_fabric_queue_delay_cycles[GIDS_PCIE_FABRIC_MMIO],
            m_gids_pcie_fabric_max_queue_delay[GIDS_PCIE_FABRIC_MMIO],
            m_gids_storage_unit_ops, m_gids_storage_sched_delay_cycles,
            m_gids_storage_min_delay_cycles,
            m_gids_storage_queue_delay_cycles,
            m_gids_storage_max_queue_delay,
            m_gids_swarmio_unit_ops, m_gids_swarmio_sched_delay_cycles,
            m_gids_swarmio_min_delay_cycles,
            m_gids_swarmio_queue_delay_cycles,
            m_gids_swarmio_max_queue_delay,
            m_gids_swarmio_service_unit_dispatches,
            m_gids_swarmio_worker_queue_full,
            m_gids_swarmio_worker_queue_max,
            m_gids_swarmio_commit_queue_full,
            m_gids_swarmio_commit_queue_max,
            m_gids_swarmio_commit_queue_wait_events,
            m_gids_swarmio_commit_queue_wait_cycles,
            m_gids_swarmio_commit_queue_wait_max_cycles,
            m_gids_swarmio_dispatch_fetches,
            m_gids_swarmio_dispatch_sqe_fetched,
            m_gids_swarmio_dispatch_fetch_bytes,
            m_gids_swarmio_dispatch_max_batch,
            m_gids_swarmio_worker_dma_requests,
            m_gids_swarmio_worker_dma_descs,
            m_gids_swarmio_worker_dma_batches,
            m_gids_swarmio_worker_dma_queue_delay_cycles,
            m_gids_swarmio_worker_dma_max_queue_delay,
            m_gids_swarmio_commit_enqueues,
            m_gids_swarmio_commit_completions,
            m_gids_swarmio_commit_queue_delay_cycles,
            m_gids_swarmio_commit_max_queue_delay,
            m_gids_sq_doorbells, m_gids_cq_doorbells,
            m_gids_sq_doorbell_total_cycles,
            m_gids_cq_doorbell_total_cycles,
            m_gids_cq_poll_attempts, m_gids_cq_poll_hits,
            m_gids_cq_poll_misses, m_gids_cq_poll_total_cycles,
            m_gids_cq_poll_wait_rounds, m_gids_cq_poll_wait_cycles,
            m_gids_cq_poll_wait_max_cycles,
            m_gids_cq_poll_wait_scan_cycles,
            m_gids_cq_poll_wait_scan_visits,
            m_gids_cq_poll_wait_native_sleep_events,
            m_gids_cq_releases.size(),
            m_gids_cq_release_max_pending,
            m_gids_cq_release_events,
            m_gids_cq_release_completions,
            m_gids_cq_release_scan_cycles,
            m_gids_cq_release_scan_visits,
            m_gids_cq_release_future_skips,
            m_gids_cq_release_dependency_wait_events,
            m_gids_cq_release_dependency_wait_cycles,
            m_gids_cq_release_dependency_max_wait_cycles,
            cq_release_dependency_blocked_kind.c_str(),
            cq_release_dependency_blocked_not_ready_kind.c_str(),
            cq_release_dependency_blocked_future_kind.c_str(),
            cq_release_pending_dependency_kind.c_str(),
            cq_release_pending_dependency_ready_kind.c_str(),
            cq_release_pending_dependency_not_ready_kind.c_str(),
            cq_release_pending_dependency_future_kind.c_str(),
            cq_release_pending_dependency_unissued_kind.c_str(),
            cq_release_pending_dependency_partial_kind.c_str(),
            cq_release_pending_dependency_issued_wait_kind.c_str(),
            cq_release_pending_dependency_issue_after_kind.c_str(),
            cq_release_pending_dependency_dispatch_future_kind.c_str(),
            cq_release_pending_dependency_next_issue_future_kind.c_str(),
            m_gids_cq_scan_entries, m_gids_cq_scan_rounds,
            m_gids_cq_phase_mismatches, m_gids_sq_tail_wraps,
            m_gids_sq_head_wraps, m_gids_cq_tail_wraps,
            m_gids_cq_head_wraps,
            m_gids_sq_ticket_wait_cycles,
            m_gids_sq_ticket_turn_wait_events,
            m_gids_sq_ticket_turn_wait_max_cycles,
            m_gids_sq_resident_ticket_events,
            m_gids_sq_resident_ticket_wait_events,
            m_gids_sq_resident_ticket_commits,
            m_gids_sq_hole_cycles,
            m_gids_sq_doorbell_batches, m_gids_sq_doorbell_sqe_total,
            m_gids_sq_completion_holes,
            m_gids_sq_out_of_order_completions,
            m_gids_sq_head_advance_total,
            m_gids_polling_warp_reentries, m_gids_polling_warp_cycles,
            m_gids_waiting_warp_events, m_gids_cid_allocations,
            m_gids_cid_releases,
            m_gids_metadata_requests, m_gids_metadata_bytes_total,
            m_gids_metadata_service_cycles,
            m_gids_metadata_queue_delay_cycles,
            m_gids_metadata_max_queue_delay, m_gids_replacement_scans,
            m_gids_replacement_second_chances,
            m_gids_bam_refcount_acquires, m_gids_bam_refcount_releases,
            m_gids_bam_state_fetch_adds, m_gids_bam_busy_state_polls,
            m_gids_bam_busy_poll_cycles, m_gids_bam_slot_lock_attempts,
            m_gids_bam_slot_lock_successes, m_gids_bam_slot_lock_failures,
            m_gids_bam_victim_refcount_blocked,
            m_gids_bam_dirty_victim_writebacks,
            m_gids_bam_tlb_lookups,
            m_gids_bam_metadata_atomic_ops,
            m_gids_bam_metadata_atomic_bytes,
            m_gids_bam_warp_groups,
            m_gids_bam_warp_leaders,
            m_gids_bam_warp_coalesced_lanes,
            m_gids_bam_warp_divergent_groups,
            m_gids_bam_cache_lock_retries,
            m_gids_bam_slot_state_reads,
            m_gids_bam_slot_state_writes,
            m_gids_bam_clock_hand_updates,
            m_gids_bam_queue_ticket_fetch_adds,
            m_gids_bam_queue_lock_acquires,
            m_gids_bam_queue_lock_retries,
            m_gids_bam_queue_lock_backoff_cycles,
            m_gids_bam_queue_lock_max_backoff_cycles,
            m_gids_bam_cid_ticket_fetch_adds,
            m_gids_bam_cid_state_fetch_ors,
            m_gids_bam_cid_state_stores,
            m_gids_bam_cq_pos_lock_acquires,
            m_gids_bam_cq_pos_lock_retries,
            m_gids_bam_cq_pos_lock_backoff_cycles,
            m_gids_bam_cq_pos_lock_max_backoff_cycles,
            m_gids_bam_cq_pos_lock_hold_cycles,
            m_gids_bam_cq_pos_lock_max_hold_cycles,
            m_gids_bam_prp1_reads,
            m_gids_bam_prp2_reads,
            m_gids_bam_prp_table_read_bytes,
            m_gids_bam_nvm_cmd_headers,
            m_gids_bam_nvm_cmd_data_ptrs,
            m_gids_bam_nvm_cmd_rw_blks,
            m_gids_bam_io_consistency_second_reads,
            m_gids_bam_pc_q_head_reads,
            m_gids_bam_pc_q_head_writes,
            m_gids_bam_pc_q_tail_fetch_adds,
            m_gids_bam_pc_q_lock_acquires,
            m_gids_bam_extra_reads_updates,
            m_gids_control_memory_requests,
            m_gids_control_memory_read_requests,
            m_gids_control_memory_write_requests,
            m_gids_control_memory_bytes,
            m_gids_control_memory_service_cycles,
            m_gids_control_memory_queue_delay_cycles,
            m_gids_control_memory_max_queue_delay,
            m_gids_control_memory_full,
            control_memory_pending,
            m_gids_control_memory_max_pending,
            m_gids_control_native_read_requests,
            m_gids_control_native_write_requests,
            m_gids_control_native_completions,
            m_gids_control_native_rejections,
            control_native_target_read_chunks.c_str(),
            control_native_target_write_chunks.c_str(),
            control_native_target_rejections.c_str(),
            m_gids_control_warp_ordered_events,
            m_gids_control_warp_issue_wait_cycles,
            m_gids_control_warp_max_issue_wait_cycles,
            m_gids_control_event_scan_cycles,
            m_gids_control_event_scan_visits,
            m_gids_control_event_future_skips,
            m_gids_control_event_blocked_warp_skips,
            m_gids_control_event_blocked_warp_dormant,
            m_gids_control_event_blocked_warp_wakeups,
            m_gids_control_event_issue_wait_skips,
            m_gids_control_event_retained_ready,
            m_gids_control_event_erases,
            m_gids_control_issue_dependency_links,
            m_gids_control_issue_dependency_wait_events,
            m_gids_control_issue_dependency_wait_cycles,
            m_gids_control_issue_dependency_max_wait_cycles,
            control_kind_requests.c_str(),
            control_kind_bytes.c_str(),
            control_kind_chunks.c_str(),
            control_kind_native_chunks.c_str(),
            control_kind_native_rejections.c_str(),
            control_kind_scan_visits.c_str(),
            control_kind_issue_wait_skips.c_str(),
            control_kind_retained_ready.c_str(),
            m_gids_logical_access_requests, m_gids_logical_access_ops,
            m_gids_logical_access_bytes,
            m_gids_logical_access_service_cycles,
            m_gids_logical_access_queue_delay_cycles,
            m_gids_logical_access_max_queue_delay,
            m_gids_dram_cache_requests, m_gids_dram_cache_hit_requests,
            m_gids_dram_cache_fill_requests,
            m_gids_dram_cache_writeback_requests,
            m_gids_dram_cache_read_bytes, m_gids_dram_cache_write_bytes,
            m_gids_dram_cache_service_cycles,
            m_gids_dram_cache_queue_delay_cycles,
            m_gids_dram_cache_max_queue_delay, m_gids_dram_cache_full,
            m_gids_dram_cache_events.size() +
                m_gids_dram_cache_deferred_events.size(),
            m_gids_dram_cache_max_pending,
            m_gids_dram_cache_native_read_requests,
            m_gids_dram_cache_native_write_requests,
            m_gids_dram_cache_native_completions,
            m_gids_dram_cache_native_rejections,
            m_gids_dram_cache_fill_native_write_requests,
            m_gids_dram_cache_hit_native_read_requests,
            m_gids_dram_cache_hit_native_write_requests,
            m_gids_dram_cache_writeback_native_read_requests,
            m_gids_reads,
            m_gids_completed_reads, m_gids_writes, m_gids_completed_writes, 0,
            0, 0, m_gids_backend_full, m_gids_stall_cycles,
            m_gids_max_stall_cycles, m_gids_sq_head_target_raises);
    fprintf(fp,
            "GIDS control admission partition %u: depth=%u pending=%llu "
            "max_pending=%llu waiting=%zu pre_admission=%zu timed=%zu "
            "live=%zu max_waiting=%llu waits=%llu "
            "promotions=%llu wait_cycles=%llu max_wait_cycles=%llu\n",
            m_partition_id, m_gids_control_queue_depth,
            m_gids_control_memory_pending,
            m_gids_control_memory_max_pending,
            m_gids_control_admission_wait_events.size(),
            m_gids_control_pre_admission_events.size(),
            m_gids_control_pre_admission_timed_events.size(),
            m_gids_control_events_by_creation.size(),
            m_gids_control_admission_max_waiting,
            m_gids_control_admission_waits,
            m_gids_control_admission_promotions,
            m_gids_control_admission_wait_cycles,
            m_gids_control_admission_max_wait_cycles);
    fprintf(fp,
            "GIDS SSD controller admission partition %u: waits=%llu "
            "wait_cycles=%llu max_wait_cycles=%llu\n",
            m_partition_id, m_gids_ssd_controller_full_waits,
            m_gids_ssd_controller_full_wait_cycles,
            m_gids_ssd_controller_full_wait_max_cycles);
    // GIDS_STORAGE_QUEUE_MAPPING evidence: the resolved mode, how many queue
    // choices bam_smid made from an SM id or fell back to the page rule (both
    // 0 under every other mode), and where this partition's request chunks
    // landed per queue (first 64 queues).
    fprintf(fp,
            "GIDS storage queue mapping partition %u: mode=%s "
            "smid_choices=%llu smid_fallbacks=%llu requests_by_queue=%s\n",
            m_partition_id, m_gids_storage_queue_mapping.c_str(),
            m_gids_queue_mapping_smid_choices,
            m_gids_queue_mapping_smid_fallbacks,
            format_u64_csv(m_gids_queue_requests_by_queue).c_str());
    // GIDS_BAM_NANOSLEEP_UNIT / GIDS_BUSY_POLL_MODEL / GIDS_BAM_LOCK_RETRY_READS
    // evidence: the resolved unit with the core clock and the 8 ns / 256 ns
    // ladder ends in cycles, the poll model with its rounds (repeat only),
    // PAGE_STATE reads (both models), cycles a fill was visible before the
    // completing poll read returned, waiters completed by a poll, pollers
    // still live, and lock-word reads emitted by failed lock rounds.
    fprintf(fp,
            "GIDS BaM poll model partition %u: nanosleep_unit=%s "
            "core_clock_hz=%llu nanosleep_8ns_cycles=%llu "
            "nanosleep_256ns_cycles=%llu busy_poll_model=%s "
            "busy_poll_rounds=%llu busy_poll_reads=%llu "
            "busy_poll_wait_after_visible_cycles=%llu "
            "busy_poll_completions=%llu busy_poll_pending=%zu "
            "lock_retry_reads_enabled=%u lock_retry_reads=%llu\n",
            m_partition_id, m_gids_bam_nanosleep_unit.c_str(),
            m_gids_bam_core_clock_hz, gids_bam_nanosleep_cycles(8),
            gids_bam_nanosleep_cycles(256), m_gids_busy_poll_model.c_str(),
            m_gids_bam_busy_poll_rounds, m_gids_bam_busy_poll_reads,
            m_gids_bam_busy_poll_wait_after_visible_cycles,
            m_gids_bam_busy_poll_completions,
            m_gids_bam_busy_poll_events.size(),
            m_gids_bam_lock_retry_reads ? 1U : 0U,
            m_gids_bam_lock_retry_reads_issued);
    // GIDS_BAM_PUBLISH_EVENTS evidence: whether the miss path publishes its
    // page metadata as control events, how many it emitted (one BUSY RMW per
    // miss; one offset store, VALID RMW and TLB write per fill), their bytes,
    // the cycles fills spent between DMA landing and VALID visibility
    // (summed), and publishes still in flight (0 at a clean drain).
    fprintf(fp,
            "GIDS BaM publish partition %u: publish_events_enabled=%u "
            "publish_events=%llu publish_bytes=%llu "
            "publish_visibility_delay_cycles=%llu publish_pending=%zu\n",
            m_partition_id, m_gids_bam_publish_events ? 1U : 0U,
            m_gids_bam_publish_event_count, m_gids_bam_publish_bytes,
            m_gids_bam_publish_visibility_delay_cycles,
            m_gids_bam_publish_pending.size());
    // GIDS_BAM_STAT_ATOMICS / GIDS_BAM_CTRL_ROUND_ROBIN evidence: the
    // statistics RMWs emitted (access_cnt per access, hit_cnt per hit and
    // released BUSY waiter, miss_cnt / read_io_cnt per fill, ctrl_counter
    // per replicated fill; by word in gids_bam_stat_word_t order), their
    // bytes, how many waited for the RMW gate and for how long, the
    // ctrl_counter RMWs alone with the counter's current value, the fills
    // each SSD received from the round-robin choice, the access_cnt /
    // hit_cnt RMWs not emitted because GIDS_BAM_PAGE_PIN=1 served the
    // access from the warp's pin (BaM's bam_ptr skips acquire_page), and the
    // warp_page group members that booked no outcome RMW because an earlier
    // member had already booked the group's one acquire_page outcome.
    fprintf(fp,
            "GIDS BaM stat atomics partition %u: stat_atomics_enabled=%u "
            "ctrl_round_robin_enabled=%u stat_atomic_events=%llu "
            "stat_atomic_bytes=%llu stat_atomic_events_by_word=%s "
            "stat_atomic_serialized_waits=%llu "
            "stat_atomic_serialized_wait_cycles=%llu ctrl_counter_events=%llu "
            "ctrl_counter_value=%llu ctrl_round_robin_selections=%s "
            "stat_atomic_skipped_pinned=%llu "
            "stat_atomic_skipped_follower=%llu\n",
            m_partition_id, m_gids_bam_stat_atomics ? 1U : 0U,
            m_gids_bam_ctrl_round_robin ? 1U : 0U,
            m_gids_bam_stat_atomic_events, m_gids_bam_stat_atomic_bytes,
            format_u64_csv(m_gids_bam_stat_atomic_events_by_word).c_str(),
            m_gids_bam_stat_atomic_serialized_waits,
            m_gids_bam_stat_atomic_serialized_wait_cycles,
            m_gids_bam_ctrl_counter_events,
            m_gids_global_cache ? m_gids_global_cache->ctrl_counter_next : 0ULL,
            format_u64_csv(m_gids_bam_ctrl_round_robin_selections).c_str(),
            m_gids_bam_stat_atomic_skipped_pinned,
            m_gids_bam_stat_atomic_skipped_follower);
    if (native_child_path() != NATIVE_CHILD_CLUSTER_ICNT)
      printf("GIDS native child path partition %u: path=%s\n", m_partition_id,
             native_child_path_name());
    printf("GIDS anchor knobs partition %u: metadata_atomic_unit_cycles=%u "
           "metadata_atomic_unit_releases=%llu metadata_atomic_gate_bytes=%u "
           "metadata_atomic_unit_handoff=%s metadata_atomic_fifo_enqueues=%llu "
           "metadata_atomic_fifo_handoffs=%llu metadata_atomic_single_phase=%u "
           "control_hierarchy=%s "
           "control_l2_children=%llu control_l2_rejections=%llu "
           "control_l2_sidecar_fallbacks=%llu flush_calls=%llu "
           "flush_slots_scheduled=%llu flush_writebacks_completed=%llu\n",
           m_partition_id, m_gids_metadata_atomic_unit_cycles,
           m_gids_atomic_unit_releases, m_gids_metadata_atomic_gate_bytes,
           m_gids_metadata_atomic_unit_fifo ? "fifo" : "partition",
           m_gids_atomic_fifo_enqueues, m_gids_atomic_fifo_handoffs,
           m_gids_metadata_atomic_single_phase ? 1U : 0U,
           m_gids_native_l2_control ? "native_l2_icnt" : "sidecar",
           m_gids_control_l2_children, m_gids_control_l2_rejections,
           m_gids_control_l2_sidecar_fallbacks, m_gids_flush_calls,
           m_gids_flush_slots_scheduled, m_gids_flush_writebacks_completed);
    // GIDS_BAM_PROBE_GROUPING / GIDS_BAM_PAGE_PIN evidence: the resolved
    // grouping, probe sequences this partition led, sectors that joined a
    // group (and those from another partition than the leader's), the
    // widest group, cycles followers waited for their group's probe, group
    // REF_RELEASEs emitted by a last member and releases skipped by earlier
    // members, groups still open (device-wide; 0 at a clean drain), groups
    // closed because every predicted member joined and groups the warp's
    // exit closed short (a nonzero exit count means the leader's member
    // prediction and the L2's request split disagreed), then the pin: hits
    // (no probe events), page switches (one release each), exit releases,
    // member releases the pin absorbed, hits on a page that was not
    // resident, victim-scan skips caused by a pinned slot, pins live
    // (device-wide; 0 at a clean drain), leader requests without a warp
    // instruction that consulted no pin, pin releases deferred to a covered
    // group's last member, and deferred releases still pending (device-wide;
    // 0 at a clean drain).
    fprintf(fp,
            "GIDS BaM probe grouping partition %u: probe_grouping=%s "
            "page_pin_enabled=%u probe_groups_led=%llu "
            "probe_group_followers=%llu "
            "probe_group_cross_partition_followers=%llu "
            "probe_group_max_sectors=%llu "
            "probe_group_follower_wait_cycles=%llu "
            "probe_group_release_events=%llu probe_group_release_skips=%llu "
            "probe_groups_open=%zu probe_groups_closed_by_count=%llu "
            "probe_groups_closed_by_warp_exit=%llu "
            "page_pin_hits=%llu page_pin_switches=%llu "
            "page_pin_exit_releases=%llu page_pin_release_deferrals=%llu "
            "page_pin_stale_hits=%llu page_pinned_evictions_blocked=%llu "
            "page_pins_live=%zu page_pin_skipped_no_inst=%llu "
            "page_pin_deferred_releases=%llu page_pin_releases_pending=%zu\n",
            m_partition_id, m_gids_bam_probe_grouping.c_str(),
            m_gids_bam_page_pin ? 1U : 0U, m_gids_bam_probe_groups_led,
            m_gids_bam_probe_group_followers,
            m_gids_bam_probe_group_cross_partition_followers,
            m_gids_bam_probe_group_max_sectors,
            m_gids_bam_probe_group_follower_wait_cycles,
            m_gids_bam_probe_group_release_events,
            m_gids_bam_probe_group_release_skips,
            m_gids_global_cache ? m_gids_global_cache->probe_groups.size()
                                : static_cast<size_t>(0),
            m_gids_bam_probe_groups_closed_by_count,
            m_gids_bam_probe_groups_closed_by_warp_exit,
            m_gids_bam_page_pin_hits, m_gids_bam_page_pin_switches,
            m_gids_bam_page_pin_exit_releases,
            m_gids_bam_page_pin_release_deferrals,
            m_gids_bam_page_pin_stale_hits,
            m_gids_bam_page_pinned_evictions_blocked,
            m_gids_global_cache ? m_gids_global_cache->page_pins.size()
                                : static_cast<size_t>(0),
            m_gids_bam_page_pin_skipped_no_inst,
            m_gids_bam_page_pin_deferred_releases,
            m_gids_global_cache
                ? m_gids_global_cache->pending_pin_releases.size()
                : static_cast<size_t>(0));
    // GIDS_SM_MAX_OUTSTANDING evidence: the resolved per-SM request-table
    // depth (0 = unbounded) and the device-wide reduction of the shader
    // cores' table counters (shader_core_stats::gids_sm_*, identical on
    // every partition because the table is per SM, not per partition):
    // storage accesses diverted pre-L2, replies retired by the LDST response
    // path, entries live (0 at a clean drain), the largest per-core
    // high-water mark (<= the limit when set), memory_cycle invocations
    // refused by a full table (GIDS_ADMIT_FAIL) and those that split a
    // multi-sector storage instruction over cycles (GIDS_DIVERGENCE), and
    // the cores that were refused at least once.
    {
      shader_core_stats::gids_sm_request_table_totals_t table =
          {0, 0, 0, 0, 0, 0, 0};
      if (m_gpu && m_gpu->gids_shader_stats())
        table = m_gpu->gids_shader_stats()->gids_sm_request_table_totals();
      fprintf(fp,
              "GIDS SM request table partition %u: sm_max_outstanding=%u "
              "sm_dispatched=%llu sm_returned=%llu "
              "sm_outstanding_current=%llu sm_outstanding_max=%llu "
              "sm_admit_fail_cycles=%llu sm_divergence_stall_cycles=%llu "
              "sm_clamped_cores=%u\n",
              m_partition_id, m_gids_sm_max_outstanding, table.dispatched,
              table.returned, table.outstanding_current,
              table.outstanding_max, table.admit_fail_cycles,
              table.divergence_stall_cycles, table.clamped_cores);
    }
    // GIDS_STORAGE_CALL_MODEL evidence: the resolved model and the
    // device-wide reduction of the shader cores' blocking counters
    // (shader_core_stats::gids_storage_*, identical on every partition):
    // block events (a warp's first outstanding storage access under
    // `blocking`), the sum over warps of their blocked cycles, warps blocked
    // now (0 at a clean drain and always under `future`), the largest
    // per-core count of simultaneously blocked warps, the largest per-warp
    // outstanding count under either model, and the cores that blocked.
    {
      shader_core_stats::gids_storage_call_totals_t calls = {0, 0, 0, 0, 0, 0};
      if (m_gpu && m_gpu->gids_shader_stats())
        calls = m_gpu->gids_shader_stats()->gids_storage_call_totals();
      fprintf(fp,
              "GIDS storage call model partition %u: storage_call_model=%s "
              "storage_block_events=%llu storage_blocked_warp_cycles=%llu "
              "storage_blocked_warps_current=%llu "
              "storage_blocked_warps_max=%llu "
              "storage_warp_outstanding_max=%llu storage_blocked_cores=%u\n",
              m_partition_id,
              m_gids_storage_call_blocking ? "blocking" : "future",
              calls.block_events, calls.blocked_warp_cycles,
              calls.blocked_warps_current, calls.blocked_warps_max,
              calls.warp_outstanding_max, calls.blocked_cores);
    }
    // GIDS_BAM_EXTRA_REGS_PER_THREAD / GIDS_BAM_EXTRA_SHMEM_PER_CTA
    // evidence: the resolved extras and gpgpu_sim's cumulative per-launch
    // record (identical on every partition): kernel launches recorded, those
    // whose resource-limited CTA/SM count the extras lowered, those that
    // actually ran with fewer co-resident CTAs per SM (a grid smaller than
    // the shader count hides a lowered limit), the smallest CTA/SM count
    // any launch ran with, and the largest effective per-thread register
    // and per-CTA shared-memory footprint seen.
    {
      gpgpu_sim::gids_kernel_resource_totals_t totals = {0, 0, 0, 0, 0, 0};
      if (m_gpu) totals = m_gpu->gids_kernel_resource_totals();
      fprintf(fp,
              "GIDS BaM kernel resources partition %u: "
              "extra_regs_per_thread=%u extra_shmem_per_cta=%u launches=%llu "
              "extra_limited_launches=%llu occupancy_reduced_launches=%llu "
              "max_cta_per_sm_min=%llu effective_regs_per_thread_max=%llu "
              "effective_smem_per_cta_max=%llu\n",
              m_partition_id, m_gids_bam_extra_regs_per_thread,
              m_gids_bam_extra_shmem_per_cta, totals.launches,
              totals.extra_limited_launches,
              totals.occupancy_reduced_launches, totals.max_cta_per_sm_min,
              totals.effective_regs_per_thread_max,
              totals.effective_smem_per_cta_max);
    }
    // GIDS_CONTROL_ISSUE_ACCOUNTING evidence: the resolved mode and the
    // device-wide reduction of the shader cores' issue-debt counters
    // (shader_core_stats::gids_control_issue_*, identical on every
    // partition): control micro-op issue slots the calendars charged to
    // shader cores (either mode), scheduler cycles that consumed one under
    // steal_slots, slots still owed, the largest per-core queue depth,
    // slots booked for a cycle already past, micro-ops with no SM
    // attribution (device-wide) and the cores that lost a slot -- followed
    // by this partition's own share (slots it booked, micro-ops it could
    // not attribute).
    {
      shader_core_stats::gids_control_issue_totals_t control =
          {0, 0, 0, 0, 0, 0, 0, 0, 0};
      if (m_gpu && m_gpu->gids_shader_stats())
        control = m_gpu->gids_shader_stats()->gids_control_issue_totals();
      fprintf(fp,
              "GIDS control issue accounting partition %u: "
              "control_issue_accounting=%s control_issue_debt_added=%llu "
              "control_issue_slots_stolen=%llu "
              "control_issue_debt_outstanding=%llu "
              "control_issue_debt_max=%llu control_issue_debt_late=%llu "
              "control_issue_debt_wait_cycles=%llu "
              "control_issue_debt_expired=%llu "
              "control_issue_debt_unattributed=%llu "
              "control_issue_stolen_cores=%u "
              "partition_control_issue_debt_booked=%llu "
              "partition_control_issue_debt_unattributed=%llu\n",
              m_partition_id,
              m_gids_control_issue_steal_slots ? "steal_slots" : "none",
              control.debt_added, control.slots_stolen,
              control.debt_outstanding, control.debt_max, control.debt_late,
              control.debt_wait_cycles, control.debt_expired,
              control.debt_unattributed, control.stolen_cores,
              m_gids_control_issue_debt_booked,
              m_gids_control_issue_debt_unattributed);
    }
    // GIDS_STORAGE_SERVICE evidence: the resolved kind, this partition's
    // share of the service traffic (submissions the service accepted,
    // admission refusals retried like legacy, completions popped, records
    // parked now -- 0 at a clean drain -- and at most, completions popped
    // after the cycle they became visible and by how many cycles, predictions
    // the popped completion contradicted -- always 0, a mismatch aborts) and
    // the process-global service's own counters (`service_*`, and the trace
    // / hybrid tokens), identical on every partition.
    {
      std::string service_tokens;
      if (g_gids_storage_service) {
        g_gids_storage_service->append_stats(&service_tokens);
      }
      fprintf(fp,
              "GIDS storage service partition %u: storage_service=%s "
              "service_name=%s storage_service_submitted=%llu "
              "storage_service_refused=%llu storage_service_completed=%llu "
              "storage_service_parked=%llu storage_service_parked_max=%llu "
              "storage_service_late_visibility=%llu "
              "storage_service_late_visibility_cycles=%llu "
              "storage_service_prediction_mismatches=%llu "
              "storage_service_core_clock_hz=%llu%s\n",
              m_partition_id,
              storage_service_kind_name(m_gids_storage_service_kind),
              g_gids_storage_service ? g_gids_storage_service->name()
                                     : "inline",
              m_gids_storage_service_submitted,
              m_gids_storage_service_refused,
              m_gids_storage_service_completed,
              m_gids_storage_service_parked,
              m_gids_storage_service_parked_max,
              m_gids_storage_service_late_visibility,
              m_gids_storage_service_late_visibility_cycles,
              m_gids_storage_service_prediction_mismatches,
              gids_storage_service_core_clock_hz(), service_tokens.c_str());
      if (g_gids_storage_trace_record) fflush(g_gids_storage_trace_record);
    }
    if (m_partition_id == 0 && gids_storage_uses_per_device_model() &&
        g_gids_ssd_array) {
      g_gids_ssd_array->advance(now());
      const gids::ssd_array_stats &ssd_stats = g_gids_ssd_array->stats();
      fprintf(fp,
              "GIDS SSD array: scheduler=per_device attempts=%llu "
              "accepted=%llu completed=%llu inflight=%llu max_inflight=%llu "
              "invalid_queue=%llu controller_full=%llu nonmonotonic=%llu\n",
              static_cast<unsigned long long>(ssd_stats.submit_attempts),
              static_cast<unsigned long long>(ssd_stats.accepted),
              static_cast<unsigned long long>(ssd_stats.completed),
              static_cast<unsigned long long>(ssd_stats.inflight_current),
              static_cast<unsigned long long>(ssd_stats.inflight_max),
              static_cast<unsigned long long>(
                  ssd_stats.rejected_invalid_queue),
              static_cast<unsigned long long>(
                  ssd_stats.rejected_controller_queue_full),
              static_cast<unsigned long long>(
                  ssd_stats.rejected_nonmonotonic_dispatch));
      for (size_t device_index = 0;
           device_index < ssd_stats.devices.size(); ++device_index) {
        const gids::ssd_device_stats &device =
            ssd_stats.devices[device_index];
        fprintf(fp,
                "GIDS SSD device %u: accepted=%llu completed=%llu reads=%llu "
                "writes=%llu read_bytes=%llu write_bytes=%llu inflight=%llu "
                "max_inflight=%llu queue_cycles=%llu max_queue=%llu "
                "sampled_latency_cycles=%llu max_sampled_latency=%llu "
                "tails=%llu iops_limited=%llu bandwidth_limited=%llu "
                "shared_iops_limited=%llu direction_iops_limited=%llu "
                "shared_bandwidth_limited=%llu "
                "direction_bandwidth_limited=%llu\n",
                device.device_id,
                static_cast<unsigned long long>(device.accepted),
                static_cast<unsigned long long>(device.completed),
                static_cast<unsigned long long>(device.reads),
                static_cast<unsigned long long>(device.writes),
                static_cast<unsigned long long>(device.bytes_read),
                static_cast<unsigned long long>(device.bytes_written),
                static_cast<unsigned long long>(device.inflight_current),
                static_cast<unsigned long long>(device.inflight_max),
                static_cast<unsigned long long>(device.queue_delay_cycles),
                static_cast<unsigned long long>(device.queue_delay_max),
                static_cast<unsigned long long>(
                    device.sampled_latency_cycles),
                static_cast<unsigned long long>(
                    device.sampled_latency_max),
                static_cast<unsigned long long>(device.tail_samples),
                static_cast<unsigned long long>(
                    device.iops_limited_requests),
                static_cast<unsigned long long>(
                    device.bandwidth_limited_requests),
                static_cast<unsigned long long>(
                    device.shared_iops_limited_requests),
                static_cast<unsigned long long>(
                    device.direction_iops_limited_requests),
                static_cast<unsigned long long>(
                    device.shared_bandwidth_limited_requests),
                static_cast<unsigned long long>(
                    device.direction_bandwidth_limited_requests));
      }
    }
    fprintf(fp,
            "GIDS poll_async partition %u: explicit_stages=%u "
            "stage_scheduled=%s stage_completed=%s stage_ready_wakeups=%s "
            "capture_events_elided=%llu\n",
            m_partition_id, m_gids_poll_async_explicit_stages ? 1 : 0,
            format_u64_csv(m_gids_poll_async_stage_scheduled).c_str(),
            format_u64_csv(m_gids_poll_async_stage_completed).c_str(),
            format_u64_csv(m_gids_poll_async_stage_ready_wakeups).c_str(),
            m_gids_control_capture_events_elided);
    fprintf(fp,
            "GIDS control target map partition %u: memory_partitions=%zu "
            "buffer_alignment=%u kind_native_chunks_by_target=%s "
            "kind_native_rejections_by_target=%s\n",
            m_partition_id,
            m_gids_control_native_target_read_chunks.size(),
            m_gids_control_buffer_alignment,
            format_u64_csv(m_gids_control_kind_target_native_chunks).c_str(),
            format_u64_csv(
                m_gids_control_kind_target_native_rejections).c_str());
  }
}

void gids_backend_t::print_v2_stat(FILE *fp) const {
  const char *prefix =
      native_sidecar() ? "gids_native_sidecar" : "gids_native_backend";
  fprintf(fp, "%s[%u]_traffic_accounting_version = 2\n", prefix, m_partition_id);
  fprintf(fp, "%s[%u]_control_response_wakeup = %u\n", prefix, m_partition_id,
          m_gids_control_response_wakeup);
  fprintf(fp, "%s[%u]_control_phase_trace_enabled = %u\n", prefix, m_partition_id,
          gids_control_phase_trace_t::instance().enabled());
  fprintf(fp, "%s[%u]_control_response_dormant = %u\n", prefix, m_partition_id,
          m_gids_control_response_dormant);
  fprintf(fp, "%s[%u]_control_response_cohort_sleeps = %llu\n", prefix, m_partition_id,
          m_gids_control_response_cohort_sleeps);
  fprintf(fp, "%s[%u]_control_response_cohort_wakeups = %llu\n", prefix, m_partition_id,
          m_gids_control_response_cohort_wakeups);
  fprintf(fp, "%s[%u]_control_response_quiet_cycles = %llu\n", prefix, m_partition_id,
          m_gids_control_response_quiet_cycles);
  // This is a counterfactual opportunity estimate. Actual host-work savings
  // must use matched flag-off/on scan_visits deltas, not this estimate alone.
  fprintf(fp, "%s[%u]_control_response_estimated_checks_avoided = %llu\n", prefix, m_partition_id,
          m_gids_control_response_event_checks_avoided);
  fprintf(fp, "%s[%u]_metadata_atomic_contended_events = %llu\n", prefix, m_partition_id,
          m_gids_atomic_contended_events);
  fprintf(fp, "%s[%u]_metadata_atomic_wait_cycles = %llu\n", prefix, m_partition_id,
          m_gids_atomic_wait_cycles);
  fprintf(fp, "%s[%u]_review_accounting_version = 1\n", prefix, m_partition_id);
  fprintf(fp, "%s[%u]_native_replay_config_validated = %u\n", prefix, m_partition_id,
          m_gids_native_replay_config_validated);
  fprintf(fp, "%s[%u]_control_layout_reserve_depth = %u\n", prefix, m_partition_id,
          m_gids_control_layout_reserve_depth);
  fprintf(fp, "%s[%u]_control_layout_fingerprint = %llu\n", prefix, m_partition_id,
          gids_control_layout_fingerprint());
  fprintf(fp, "%s[%u]_metadata_atomic_read_phases = %llu\n", prefix, m_partition_id,
          m_gids_atomic_read_phases);
  fprintf(fp, "%s[%u]_metadata_atomic_completed_write_phases = %llu\n", prefix, m_partition_id,
          m_gids_atomic_completed_write_phases);
  fprintf(fp, "%s[%u]_metadata_atomic_ordering_violations = %llu\n", prefix, m_partition_id,
          m_gids_atomic_ordering_violations);
  fprintf(fp, "%s[%u]_dma_cq_gate_events = %llu\n", prefix, m_partition_id, m_gids_dma_cq_gate_events);
  fprintf(fp, "%s[%u]_dma_cq_gate_checks = %llu\n", prefix, m_partition_id, m_gids_dma_cq_gate_checks);
  fprintf(fp, "%s[%u]_dma_cq_gate_wait_cycles = %llu\n", prefix, m_partition_id, m_gids_dma_cq_gate_wait_cycles);
  fprintf(fp, "%s[%u]_dma_cq_ordering_violations = %llu\n", prefix, m_partition_id, m_gids_dma_cq_ordering_violations);
  fprintf(fp, "%s[%u]_cache_replay_hierarchy = %s\n", prefix, m_partition_id,
          m_gids_native_l2_replay ? "native_l2_icnt" : "sidecar");
  fprintf(fp, "%s[%u]_control_shared_addresses = %u\n", prefix, m_partition_id,
          m_gids_control_shared_addresses);
  fprintf(fp, "%s[%u]_metadata_atomic_serialization = %u\n", prefix, m_partition_id,
          m_gids_metadata_atomic_serialization);
  fprintf(fp, "%s[%u]_metadata_atomic_traffic = %s\n", prefix, m_partition_id,
          m_gids_metadata_atomic_traffic.c_str());
  fprintf(fp, "%s[%u]_metadata_atomic_two_phase = %u\n", prefix, m_partition_id,
          m_gids_metadata_atomic_two_phase);
  fprintf(fp, "%s[%u]_metadata_atomic_two_phase_events = %llu\n", prefix, m_partition_id,
          m_gids_metadata_atomic_two_phase_events);
  // Echo in the native evidence namespace too; generic gids_backend statistics
  // are not consumed by the strict v2 native execution-contract collector.
  fprintf(fp, "%s[%u]_control_issue_accounting = %s\n", prefix, m_partition_id,
          m_gids_control_issue_steal_slots ? "steal_slots" : "none");
  fprintf(fp, "%s[%u]_dma_visibility = %s\n", prefix, m_partition_id,
          m_gids_dma_before_cq ? "data_before_cq" : "legacy_post_cq");
  const char *origins[] = {"none", "gpu_control", "gpu_replay", "ssd_dma", "device_control"};
  for (unsigned origin = 1; origin < 5; ++origin) {
    const gids::v2::traffic_ledger &ledger = m_gids_traffic[origin];
    fprintf(fp, "%s[%u]_traffic_%s_issued = %llu\n", prefix, m_partition_id, origins[origin], ledger.issued);
    fprintf(fp, "%s[%u]_traffic_%s_completed = %llu\n", prefix, m_partition_id, origins[origin], ledger.completed);
    fprintf(fp, "%s[%u]_traffic_%s_read_bytes = %llu\n", prefix, m_partition_id, origins[origin], ledger.read_bytes);
    fprintf(fp, "%s[%u]_traffic_%s_write_bytes = %llu\n", prefix, m_partition_id, origins[origin], ledger.write_bytes);
    fprintf(fp, "%s[%u]_traffic_%s_completed_bytes = %llu\n", prefix, m_partition_id, origins[origin], ledger.completed_bytes);
  }
  fprintf(fp, "%s[%u]_metadata_atomic_acquires = %llu\n", prefix, m_partition_id, m_gids_atomic_acquires);
  fprintf(fp, "%s[%u]_metadata_atomic_releases = %llu\n", prefix, m_partition_id, m_gids_atomic_releases);
  fprintf(fp, "%s[%u]_control_hierarchy = %s\n", prefix, m_partition_id,
          m_gids_native_l2_control ? "native_l2_icnt" : "sidecar");
  fprintf(fp, "%s[%u]_control_l2_children = %llu\n", prefix, m_partition_id, m_gids_control_l2_children);
  fprintf(fp, "%s[%u]_control_l2_rejections = %llu\n", prefix, m_partition_id, m_gids_control_l2_rejections);
  fprintf(fp, "%s[%u]_control_l2_sidecar_fallbacks = %llu\n", prefix, m_partition_id, m_gids_control_l2_sidecar_fallbacks);
  fprintf(fp, "%s[%u]_metadata_atomic_unit_cycles = %u\n", prefix, m_partition_id, m_gids_metadata_atomic_unit_cycles);
  fprintf(fp, "%s[%u]_metadata_atomic_gate_bytes = %u\n", prefix, m_partition_id, m_gids_metadata_atomic_gate_bytes);
  fprintf(fp, "%s[%u]_dirty_writeback_l2_drops = %llu\n", prefix, m_partition_id, m_gids_dirty_writeback_l2_drops);
  fprintf(fp, "%s[%u]_async_completion_tokens = %llu\n", prefix, m_partition_id, m_gids_async_completion_tokens);
  fprintf(fp, "%s[%u]_dirty_l2_writeback_requests = %llu\n", prefix, m_partition_id, m_gids_dirty_l2_writeback_requests);
  fprintf(fp, "%s[%u]_dirty_l2_writeback_completions = %llu\n", prefix, m_partition_id, m_gids_dirty_l2_writeback_completions);
  fprintf(fp, "%s[%u]_dirty_l2_writeback_bytes = %llu\n", prefix, m_partition_id, m_gids_dirty_l2_writeback_bytes);
  fprintf(fp, "%s[%u]_dirty_l2_writeback_completed_bytes = %llu\n", prefix, m_partition_id, m_gids_dirty_l2_writeback_completed_bytes);
  fprintf(fp, "%s[%u]_dirty_l2_writeback_wait_cycles = %llu\n", prefix, m_partition_id, m_gids_dirty_l2_writeback_wait_cycles);
  fprintf(fp, "%s[%u]_dirty_l2_writeback_pending = %llu\n", prefix, m_partition_id, m_gids_dirty_l2_writeback_requests - m_gids_dirty_l2_writeback_completions);
  fprintf(fp, "%s[%u]_flush_calls = %llu\n", prefix, m_partition_id, m_gids_flush_calls);
  fprintf(fp, "%s[%u]_flush_slots_scheduled = %llu\n", prefix, m_partition_id, m_gids_flush_slots_scheduled);
  fprintf(fp, "%s[%u]_flush_writebacks_completed = %llu\n", prefix, m_partition_id, m_gids_flush_writebacks_completed);
  fprintf(fp, "%s[%u]_metadata_atomic_unit_releases = %llu\n", prefix, m_partition_id, m_gids_atomic_unit_releases);
  fprintf(fp, "%s[%u]_metadata_atomic_unit_handoff = %s\n", prefix, m_partition_id,
          m_gids_metadata_atomic_unit_fifo ? "fifo" : "partition");
  fprintf(fp, "%s[%u]_metadata_atomic_fifo_enqueues = %llu\n", prefix, m_partition_id, m_gids_atomic_fifo_enqueues);
  fprintf(fp, "%s[%u]_metadata_atomic_fifo_handoffs = %llu\n", prefix, m_partition_id, m_gids_atomic_fifo_handoffs);
  fprintf(fp, "%s[%u]_metadata_atomic_single_phase = %u\n", prefix, m_partition_id,
          m_gids_metadata_atomic_single_phase ? 1U : 0U);
  fprintf(fp, "%s[%u]_metadata_atomic_contentions = %llu\n", prefix, m_partition_id, m_gids_atomic_contentions);
  fprintf(fp, "%s[%u]_metadata_atomic_pending = %llu\n", prefix, m_partition_id, m_gids_atomic_acquires - m_gids_atomic_releases);
  fprintf(fp, "%s[%u]_dma_visibility_started = %llu\n", prefix, m_partition_id, m_gids_dma_visibility_started);
  fprintf(fp, "%s[%u]_dma_visibility_completed = %llu\n", prefix, m_partition_id, m_gids_dma_visibility_completed);
  fprintf(fp, "%s[%u]_dma_visibility_published = %llu\n", prefix, m_partition_id, m_gids_dma_visibility_published);
  fprintf(fp, "%s[%u]_dma_visibility_pending = %zu\n", prefix, m_partition_id, m_gids_dma_visibility_ready.size());
}

void gids_backend_t::print_stat(FILE *fp) {
  const char *prefix = native_sidecar() ? "gids_native_sidecar" : "gids_native_backend";
  print_v2_stat(fp);
  fprintf(fp, "%s[%u]_pushes = %llu\n", prefix, m_partition_id, m_num_pushes);
  fprintf(fp, "%s[%u]_reads = %llu\n", prefix, m_partition_id, m_num_reads);
  fprintf(fp, "%s[%u]_writes = %llu\n", prefix, m_partition_id, m_num_writes);
  fprintf(fp, "%s[%u]_writebacks = %llu\n", prefix, m_partition_id,
          m_num_writebacks);
  fprintf(fp, "%s[%u]_returns = %llu\n", prefix, m_partition_id,
          m_num_returns);
  fprintf(fp, "%s[%u]_read_returns = %llu\n", prefix, m_partition_id,
          m_num_read_returns);
  fprintf(fp, "%s[%u]_write_returns = %llu\n", prefix, m_partition_id,
          m_num_write_returns);
  fprintf(fp, "%s[%u]_rejected = %llu\n", prefix, m_partition_id,
          m_num_rejected);
  fprintf(fp, "%s[%u]_rejected_inflight = %llu\n", prefix, m_partition_id,
          m_num_rejected_inflight);
  fprintf(fp, "%s[%u]_rejected_native = %llu\n", prefix, m_partition_id,
          m_num_rejected_native);
  fprintf(fp, "%s[%u]_backend_full = %llu\n", prefix, m_partition_id,
          m_num_backend_full);
  if (native_sidecar()) {
    fprintf(fp, "%s[%u]_accepted_reads = %llu\n", prefix, m_partition_id,
            m_num_native_accepted_reads);
    fprintf(fp, "%s[%u]_accepted_writes = %llu\n", prefix, m_partition_id,
            m_num_native_accepted_writes);
    fprintf(fp, "%s[%u]_completed_reads = %llu\n", prefix, m_partition_id,
            m_num_native_completed_reads);
    fprintf(fp, "%s[%u]_completed_writes = %llu\n", prefix, m_partition_id,
            m_num_native_completed_writes);
  }
  if (m_gids_enabled) {
    const char *gids_prefix = "gids_backend";
    fprintf(fp, "%s[%u]_accesses = %llu\n", gids_prefix, m_partition_id,
            m_gids_accesses);
    fprintf(fp, "%s[%u]_reads = %llu\n", gids_prefix, m_partition_id,
            m_gids_reads);
    fprintf(fp, "%s[%u]_writes = %llu\n", gids_prefix, m_partition_id,
            m_gids_writes);
    fprintf(fp, "%s[%u]_writebacks = %llu\n", gids_prefix, m_partition_id,
            m_gids_writebacks);
    fprintf(fp, "%s[%u]_completed_reads = %llu\n", gids_prefix,
            m_partition_id, m_gids_completed_reads);
    fprintf(fp, "%s[%u]_completed_writes = %llu\n", gids_prefix,
            m_partition_id, m_gids_completed_writes);
    fprintf(fp, "%s[%u]_cache_probes = %llu\n", gids_prefix, m_partition_id,
            m_gids_cache_probes);
    fprintf(fp, "%s[%u]_hits = %llu\n", gids_prefix, m_partition_id,
            m_gids_hits);
    fprintf(fp, "%s[%u]_misses = %llu\n", gids_prefix, m_partition_id,
            m_gids_misses);
    fprintf(fp, "%s[%u]_busy_waits = %llu\n", gids_prefix, m_partition_id,
            m_gids_busy_waits);
    fprintf(fp, "%s[%u]_queue_full = %llu\n", gids_prefix, m_partition_id,
            m_gids_queue_full);
    fprintf(fp, "%s[%u]_sq_full = %llu\n", gids_prefix, m_partition_id,
            m_gids_sq_full);
    fprintf(fp, "%s[%u]_cq_full = %llu\n", gids_prefix, m_partition_id,
            m_gids_cq_full);
    fprintf(fp, "%s[%u]_cid_full = %llu\n", gids_prefix, m_partition_id,
            m_gids_cid_full);
    fprintf(fp, "%s[%u]_bam_queue_admission_checks = %llu\n", gids_prefix,
            m_partition_id, m_gids_bam_queue_admission_checks);
    fprintf(fp, "%s[%u]_bam_sq_admission_blocks = %llu\n", gids_prefix,
            m_partition_id, m_gids_bam_sq_admission_blocks);
    fprintf(fp, "%s[%u]_bam_cq_admission_blocks = %llu\n", gids_prefix,
            m_partition_id, m_gids_bam_cq_admission_blocks);
    fprintf(fp, "%s[%u]_bam_cid_admission_blocks = %llu\n", gids_prefix,
            m_partition_id, m_gids_bam_cid_admission_blocks);
    fprintf(fp, "%s[%u]_bam_queue_admission_wait_events = %llu\n",
            gids_prefix, m_partition_id,
            m_gids_bam_queue_admission_wait_events);
    fprintf(fp, "%s[%u]_bam_queue_admission_wait_cycles = %llu\n",
            gids_prefix, m_partition_id,
            m_gids_bam_queue_admission_wait_cycles);
    fprintf(fp, "%s[%u]_bam_queue_admission_wait_max_cycles = %llu\n",
            gids_prefix, m_partition_id,
            m_gids_bam_queue_admission_wait_max_cycles);
    fprintf(fp, "%s[%u]_sq_occupancy_max = %llu\n", gids_prefix,
            m_partition_id, m_gids_sq_occupancy_max);
    fprintf(fp, "%s[%u]_cq_occupancy_max = %llu\n", gids_prefix,
            m_partition_id, m_gids_cq_occupancy_max);
    fprintf(fp, "%s[%u]_cid_occupancy_max = %llu\n", gids_prefix,
            m_partition_id, m_gids_cid_occupancy_max);
    fprintf(fp, "%s[%u]_sq_total_occupancy_max = %llu\n", gids_prefix,
            m_partition_id, m_gids_sq_total_occupancy_max);
    fprintf(fp, "%s[%u]_cq_total_occupancy_max = %llu\n", gids_prefix,
            m_partition_id, m_gids_cq_total_occupancy_max);
    fprintf(fp, "%s[%u]_cid_total_occupancy_max = %llu\n", gids_prefix,
            m_partition_id, m_gids_cid_total_occupancy_max);
    fprintf(fp, "%s[%u]_sq_global_occupancy_max = %llu\n", gids_prefix,
            m_partition_id, s_gids_global_sq_occupancy_max);
    fprintf(fp, "%s[%u]_cq_global_occupancy_max = %llu\n", gids_prefix,
            m_partition_id, s_gids_global_cq_occupancy_max);
    fprintf(fp, "%s[%u]_cid_global_occupancy_max = %llu\n", gids_prefix,
            m_partition_id, s_gids_global_cid_occupancy_max);
    fprintf(fp, "%s[%u]_sq_global_total_occupancy_max = %llu\n",
            gids_prefix, m_partition_id,
            s_gids_global_sq_total_occupancy_max);
    fprintf(fp, "%s[%u]_cq_global_total_occupancy_max = %llu\n",
            gids_prefix, m_partition_id,
            s_gids_global_cq_total_occupancy_max);
    fprintf(fp, "%s[%u]_cid_global_total_occupancy_max = %llu\n",
            gids_prefix, m_partition_id,
            s_gids_global_cid_total_occupancy_max);
    fprintf(fp, "%s[%u]_backend_full = %llu\n", gids_prefix, m_partition_id,
            m_gids_backend_full);
    fprintf(fp, "%s[%u]_cache_full = %llu\n", gids_prefix, m_partition_id,
            m_gids_cache_full);
    fprintf(fp, "%s[%u]_evictions = %llu\n", gids_prefix, m_partition_id,
            m_gids_evictions);
    fprintf(fp, "%s[%u]_dirty_evictions = %llu\n", gids_prefix,
            m_partition_id, m_gids_dirty_evictions);
    fprintf(fp, "%s[%u]_storage_read_requests = %llu\n", gids_prefix,
            m_partition_id, m_gids_storage_read_requests);
    fprintf(fp, "%s[%u]_storage_writeback_requests = %llu\n", gids_prefix,
            m_partition_id, m_gids_storage_writeback_requests);
    fprintf(fp, "%s[%u]_storage_read_completions = %llu\n", gids_prefix,
            m_partition_id, m_gids_storage_read_completions);
    fprintf(fp, "%s[%u]_storage_writeback_completions = %llu\n", gids_prefix,
            m_partition_id, m_gids_storage_writeback_completions);
    fprintf(fp, "%s[%u]_storage_first_completion_cycle = %llu\n",
            gids_prefix, m_partition_id,
            m_gids_storage_first_completion_cycle);
    fprintf(fp, "%s[%u]_storage_last_completion_cycle = %llu\n", gids_prefix,
            m_partition_id, m_gids_storage_last_completion_cycle);
    fprintf(fp, "%s[%u]_direct_io_read_requests = %llu\n", gids_prefix,
            m_partition_id, m_gids_direct_io_read_requests);
    fprintf(fp, "%s[%u]_direct_io_write_requests = %llu\n", gids_prefix,
            m_partition_id, m_gids_direct_io_write_requests);
    fprintf(fp, "%s[%u]_direct_io_completions = %llu\n", gids_prefix,
            m_partition_id, m_gids_direct_io_completions);
    fprintf(fp, "%s[%u]_direct_io_first_completion_cycle = %llu\n",
            gids_prefix, m_partition_id,
            m_gids_direct_io_first_completion_cycle);
    fprintf(fp, "%s[%u]_direct_io_last_completion_cycle = %llu\n",
            gids_prefix, m_partition_id,
            m_gids_direct_io_last_completion_cycle);
    fprintf(fp, "%s[%u]_direct_io_active_lanes = %llu\n", gids_prefix,
            m_partition_id, m_gids_direct_io_active_lanes);
    fprintf(fp, "%s[%u]_direct_io_max_active_lanes = %llu\n", gids_prefix,
            m_partition_id, m_gids_direct_io_max_active_lanes);
    fprintf(fp, "%s[%u]_direct_io_logical_producers_started = %llu\n",
            gids_prefix, m_partition_id,
            m_gids_direct_io_logical_producers_started);
    fprintf(fp, "%s[%u]_direct_io_max_producer_residency = %llu\n",
            gids_prefix, m_partition_id,
            m_gids_direct_io_max_producer_residency);
    fprintf(fp, "%s[%u]_direct_io_resident_producers_completed = %llu\n",
            gids_prefix, m_partition_id,
            m_gids_direct_io_resident_producers_completed);
    fprintf(fp, "%s[%u]_direct_io_resident_completion_cycles = %llu\n",
            gids_prefix, m_partition_id,
            m_gids_direct_io_resident_completion_cycles);
    fprintf(fp, "%s[%u]_direct_io_resident_completion_max_cycles = %llu\n",
            gids_prefix, m_partition_id,
            m_gids_direct_io_resident_completion_max_cycles);
    fprintf(fp, "%s[%u]_direct_io_producers_started = %llu\n", gids_prefix,
            m_partition_id, m_gids_direct_io_producers_started);
    fprintf(fp, "%s[%u]_direct_io_producer_commands_configured = %llu\n",
            gids_prefix, m_partition_id,
            m_gids_direct_io_producer_commands_configured);
    fprintf(fp, "%s[%u]_direct_io_producer_commands_issued = %llu\n",
            gids_prefix, m_partition_id,
            m_gids_direct_io_producer_commands_issued);
    fprintf(fp, "%s[%u]_direct_io_producer_quiesce_events = %llu\n",
            gids_prefix, m_partition_id,
            m_gids_direct_io_producer_quiesce_events);
    fprintf(fp, "%s[%u]_direct_io_producer_quiesced_commands = %llu\n",
            gids_prefix, m_partition_id,
            m_gids_direct_io_producer_quiesced_commands);
    fprintf(fp, "%s[%u]_direct_io_max_pending_producers = %llu\n", gids_prefix,
            m_partition_id, m_gids_direct_io_max_pending_producers);
    fprintf(fp, "%s[%u]_direct_io_producer_refill_attempts = %llu\n",
            gids_prefix, m_partition_id,
            m_gids_direct_io_producer_refill_attempts);
    fprintf(fp, "%s[%u]_direct_io_producer_refill_successes = %llu\n",
            gids_prefix, m_partition_id,
            m_gids_direct_io_producer_refill_successes);
    fprintf(fp, "%s[%u]_direct_io_queue_binding_events = %llu\n",
            gids_prefix, m_partition_id,
            m_gids_direct_io_queue_binding_events);
    fprintf(fp, "%s[%u]_direct_io_queue_binding_reuses = %llu\n",
            gids_prefix, m_partition_id,
            m_gids_direct_io_queue_binding_reuses);
    fprintf(fp, "%s[%u]_direct_io_inflight_commands_max = %llu\n", gids_prefix,
            m_partition_id, m_gids_direct_io_inflight_commands_max);
    fprintf(fp,
            "%s[%u]_direct_io_refill_after_completion_events = %llu\n",
            gids_prefix, m_partition_id,
            m_gids_direct_io_refill_after_completion_events);
    fprintf(fp,
            "%s[%u]_direct_io_refill_after_completion_cycles = %llu\n",
            gids_prefix, m_partition_id,
            m_gids_direct_io_refill_after_completion_cycles);
    fprintf(fp,
            "%s[%u]_direct_io_refill_after_completion_max_cycles = %llu\n",
            gids_prefix, m_partition_id,
            m_gids_direct_io_refill_after_completion_max_cycles);
    fprintf(fp, "%s[%u]_direct_io_producer_async_depth_waits = %llu\n",
            gids_prefix, m_partition_id,
            m_gids_direct_io_producer_async_depth_waits);
    fprintf(fp, "%s[%u]_direct_io_producer_dispatch_waits = %llu\n",
            gids_prefix, m_partition_id,
            m_gids_direct_io_producer_dispatch_waits);
    fprintf(fp, "%s[%u]_direct_io_producer_dormant_wait_events = %llu\n",
            gids_prefix, m_partition_id,
            m_gids_direct_io_producer_dormant_wait_events);
    fprintf(fp, "%s[%u]_direct_io_producer_dormant_wakeups = %llu\n",
            gids_prefix, m_partition_id,
            m_gids_direct_io_producer_dormant_wakeups);
    fprintf(fp, "%s[%u]_direct_io_producer_dormant_wait_cycles = %llu\n",
            gids_prefix, m_partition_id,
            m_gids_direct_io_producer_dormant_wait_cycles);
    fprintf(fp, "%s[%u]_direct_io_producer_resident_hol_skips = %llu\n",
            gids_prefix, m_partition_id,
            m_gids_direct_io_producer_resident_hol_skips);
    fprintf(fp, "%s[%u]_direct_io_dormant_producers = %llu\n", gids_prefix,
            m_partition_id, m_gids_direct_io_dormant_producers);
    fprintf(fp, "%s[%u]_direct_io_max_dormant_producers = %llu\n",
            gids_prefix, m_partition_id,
            m_gids_direct_io_max_dormant_producers);
    fprintf(fp, "%s[%u]_direct_io_producer_control_dep_waits = %llu\n",
            gids_prefix, m_partition_id,
            m_gids_direct_io_producer_control_dep_waits);
    fprintf(fp,
            "%s[%u]_direct_io_producer_control_dep_wait_cycles = %llu\n",
            gids_prefix, m_partition_id,
            m_gids_direct_io_producer_control_dep_wait_cycles);
    fprintf(fp, "%s[%u]_direct_io_producer_blocked_storage_queue = %llu\n",
            gids_prefix, m_partition_id,
            m_gids_direct_io_producer_blocked_storage_queue);
    fprintf(fp, "%s[%u]_direct_io_producer_blocked_worker_queue = %llu\n",
            gids_prefix, m_partition_id,
            m_gids_direct_io_producer_blocked_worker_queue);
    fprintf(fp, "%s[%u]_direct_io_producer_blocked_sq = %llu\n",
            gids_prefix, m_partition_id,
            m_gids_direct_io_producer_blocked_sq);
    fprintf(fp, "%s[%u]_direct_io_producer_blocked_cq = %llu\n",
            gids_prefix, m_partition_id,
            m_gids_direct_io_producer_blocked_cq);
    fprintf(fp, "%s[%u]_direct_io_producer_blocked_cid = %llu\n",
            gids_prefix, m_partition_id,
            m_gids_direct_io_producer_blocked_cid);
    fprintf(fp, "%s[%u]_direct_io_producer_blocked_invalid = %llu\n",
            gids_prefix, m_partition_id,
            m_gids_direct_io_producer_blocked_invalid);
    fprintf(fp, "%s[%u]_direct_io_pending_commands = %llu\n", gids_prefix,
            m_partition_id, m_gids_direct_io_pending_commands);
    fprintf(fp, "%s[%u]_direct_io_pending_commands_max = %llu\n",
            gids_prefix, m_partition_id,
            m_gids_direct_io_pending_commands_max);
    fprintf(fp, "%s[%u]_direct_io_queue_sample_cycles = %llu\n",
            gids_prefix, m_partition_id,
            m_gids_direct_io_queue_sample_cycles);
    fprintf(fp, "%s[%u]_direct_io_sq_occupancy_sample_sum = %llu\n",
            gids_prefix, m_partition_id,
            m_gids_direct_io_sq_occupancy_sample_sum);
    fprintf(fp, "%s[%u]_direct_io_cq_occupancy_sample_sum = %llu\n",
            gids_prefix, m_partition_id,
            m_gids_direct_io_cq_occupancy_sample_sum);
    fprintf(fp, "%s[%u]_direct_io_cid_occupancy_sample_sum = %llu\n",
            gids_prefix, m_partition_id,
            m_gids_direct_io_cid_occupancy_sample_sum);
    fprintf(fp, "%s[%u]_direct_io_pending_commands_sample_sum = %llu\n",
            gids_prefix, m_partition_id,
            m_gids_direct_io_pending_commands_sample_sum);
    fprintf(fp, "%s[%u]_direct_io_producer_inflight_sample_sum = %llu\n",
            gids_prefix, m_partition_id,
            m_gids_direct_io_producer_inflight_sample_sum);
    fprintf(fp, "%s[%u]_direct_io_sq_visibility_events = %llu\n",
            gids_prefix, m_partition_id,
            m_gids_direct_io_sq_visibility_events);
    fprintf(fp, "%s[%u]_direct_io_sq_visibility_cycles = %llu\n",
            gids_prefix, m_partition_id,
            m_gids_direct_io_sq_visibility_cycles);
    fprintf(fp, "%s[%u]_direct_io_sq_visibility_max_cycles = %llu\n",
            gids_prefix, m_partition_id,
            m_gids_direct_io_sq_visibility_max_cycles);
    fprintf(fp, "%s[%u]_direct_io_batch_flushes = %llu\n", gids_prefix,
            m_partition_id, m_gids_direct_io_batch_flushes);
    fprintf(fp, "%s[%u]_direct_io_batch_flush_commands = %llu\n", gids_prefix,
            m_partition_id, m_gids_direct_io_batch_flush_commands);
    fprintf(fp, "%s[%u]_direct_io_batch_flush_max_commands = %llu\n",
            gids_prefix, m_partition_id,
            m_gids_direct_io_batch_flush_max_commands);
    fprintf(fp, "%s[%u]_direct_io_poll_groups_created = %llu\n",
            gids_prefix, m_partition_id,
            m_gids_direct_io_poll_groups_created);
    fprintf(fp, "%s[%u]_direct_io_poll_groups_completed = %llu\n",
            gids_prefix, m_partition_id,
            m_gids_direct_io_poll_groups_completed);
    fprintf(fp, "%s[%u]_direct_io_poll_group_commands = %llu\n",
            gids_prefix, m_partition_id,
            m_gids_direct_io_poll_group_commands);
    fprintf(fp, "%s[%u]_direct_io_poll_group_barrier_cycles = %llu\n",
            gids_prefix, m_partition_id,
            m_gids_direct_io_poll_group_barrier_cycles);
    fprintf(fp,
            "%s[%u]_direct_io_poll_group_release_wait_events = %llu\n",
            gids_prefix, m_partition_id,
            m_gids_direct_io_poll_group_release_wait_events);
    fprintf(fp,
            "%s[%u]_direct_io_poll_group_release_wait_cycles = %llu\n",
            gids_prefix, m_partition_id,
            m_gids_direct_io_poll_group_release_wait_cycles);
    fprintf(fp,
            "%s[%u]_direct_io_poll_group_release_wait_max_cycles = %llu\n",
            gids_prefix, m_partition_id,
            m_gids_direct_io_poll_group_release_wait_max_cycles);
    fprintf(fp, "%s[%u]_direct_io_poll_tokens_created = %llu\n",
            gids_prefix, m_partition_id,
            m_gids_direct_io_poll_tokens_created);
    fprintf(fp, "%s[%u]_direct_io_poll_tokens_completed = %llu\n",
            gids_prefix, m_partition_id,
            m_gids_direct_io_poll_tokens_completed);
    fprintf(fp,
            "%s[%u]_direct_io_poll_token_group_barrier_wait_cycles = %llu\n",
            gids_prefix, m_partition_id,
            m_gids_direct_io_poll_token_group_barrier_wait_cycles);
    fprintf(fp,
            "%s[%u]_direct_io_poll_token_group_barrier_wait_max_cycles = %llu\n",
            gids_prefix, m_partition_id,
            m_gids_direct_io_poll_token_group_barrier_wait_max_cycles);
    fprintf(fp,
            "%s[%u]_direct_io_poll_token_group_cursor_wait_cycles = %llu\n",
            gids_prefix, m_partition_id,
            m_gids_direct_io_poll_token_group_cursor_wait_cycles);
    fprintf(fp,
            "%s[%u]_direct_io_poll_token_group_cursor_wait_max_cycles = %llu\n",
            gids_prefix, m_partition_id,
            m_gids_direct_io_poll_token_group_cursor_wait_max_cycles);
    fprintf(fp, "%s[%u]_direct_io_poll_token_cq_poll_cycles = %llu\n",
            gids_prefix, m_partition_id,
            m_gids_direct_io_poll_token_cq_poll_cycles);
    fprintf(fp, "%s[%u]_direct_io_poll_token_cq_poll_max_cycles = %llu\n",
            gids_prefix, m_partition_id,
            m_gids_direct_io_poll_token_cq_poll_max_cycles);
    fprintf(fp, "%s[%u]_direct_io_poll_token_cq_dequeue_cycles = %llu\n",
            gids_prefix, m_partition_id,
            m_gids_direct_io_poll_token_cq_dequeue_cycles);
    fprintf(fp, "%s[%u]_direct_io_poll_token_cq_dequeue_max_cycles = %llu\n",
            gids_prefix, m_partition_id,
            m_gids_direct_io_poll_token_cq_dequeue_max_cycles);
    fprintf(fp, "%s[%u]_direct_io_poll_token_cid_release_cycles = %llu\n",
            gids_prefix, m_partition_id,
            m_gids_direct_io_poll_token_cid_release_cycles);
    fprintf(fp,
            "%s[%u]_direct_io_poll_token_cid_release_max_cycles = %llu\n",
            gids_prefix, m_partition_id,
            m_gids_direct_io_poll_token_cid_release_max_cycles);
    fprintf(fp,
            "%s[%u]_direct_io_poll_token_release_wait_events = %llu\n",
            gids_prefix, m_partition_id,
            m_gids_direct_io_poll_token_release_wait_events);
    fprintf(fp,
            "%s[%u]_direct_io_poll_token_release_wait_cycles = %llu\n",
            gids_prefix, m_partition_id,
            m_gids_direct_io_poll_token_release_wait_cycles);
    fprintf(fp,
            "%s[%u]_direct_io_poll_token_release_wait_max_cycles = %llu\n",
            gids_prefix, m_partition_id,
            m_gids_direct_io_poll_token_release_wait_max_cycles);
    unsigned long long direct_io_poll_tokens_pending =
        m_gids_direct_io_poll_tokens_created >
                m_gids_direct_io_poll_tokens_completed
            ? m_gids_direct_io_poll_tokens_created -
                  m_gids_direct_io_poll_tokens_completed
            : 0;
    unsigned long long direct_io_cq_poll_wait_pending =
        m_gids_direct_io_mode
            ? static_cast<unsigned long long>(
                  m_gids_cq_poll_wait_events.size())
            : 0;
    unsigned long long direct_io_cq_poll_wait_pending_native_reads = 0;
    if (m_gids_direct_io_mode) {
      for (std::list<gids_cq_poll_wait_event_t>::const_iterator it =
               m_gids_cq_poll_wait_events.begin();
           it != m_gids_cq_poll_wait_events.end(); ++it) {
        direct_io_cq_poll_wait_pending_native_reads +=
            static_cast<unsigned long long>(it->pending_poll_events.size());
      }
    }
    unsigned long long direct_io_cq_release_pending = 0;
    unsigned long long direct_io_cq_release_pending_dependencies = 0;
    for (std::list<gids_cq_release_event_t *>::const_iterator it =
             m_gids_cq_releases.begin();
         it != m_gids_cq_releases.end(); ++it) {
      gids_cq_release_event_t *release_event = *it;
      if (!release_event || !release_event->direct_poll_token) continue;
      direct_io_cq_release_pending++;
      direct_io_cq_release_pending_dependencies +=
          static_cast<unsigned long long>(release_event->pending_dependencies);
    }
    unsigned long long direct_io_poll_groups_open =
        static_cast<unsigned long long>(
            m_gids_direct_poll_group_open_cycle.size());
    unsigned long long direct_io_poll_group_release_wait_open =
        static_cast<unsigned long long>(
            m_gids_direct_poll_group_release_wait_start.size());
    fprintf(fp, "%s[%u]_direct_io_poll_tokens_pending = %llu\n",
            gids_prefix, m_partition_id, direct_io_poll_tokens_pending);
    fprintf(fp, "%s[%u]_direct_io_cq_poll_wait_pending = %llu\n",
            gids_prefix, m_partition_id, direct_io_cq_poll_wait_pending);
    fprintf(fp,
            "%s[%u]_direct_io_cq_poll_wait_pending_native_reads = %llu\n",
            gids_prefix, m_partition_id,
            direct_io_cq_poll_wait_pending_native_reads);
    fprintf(fp, "%s[%u]_direct_io_cq_release_pending = %llu\n",
            gids_prefix, m_partition_id, direct_io_cq_release_pending);
    fprintf(fp,
            "%s[%u]_direct_io_cq_release_pending_dependencies = %llu\n",
            gids_prefix, m_partition_id,
            direct_io_cq_release_pending_dependencies);
    fprintf(fp, "%s[%u]_direct_io_poll_groups_open = %llu\n",
            gids_prefix, m_partition_id, direct_io_poll_groups_open);
    fprintf(fp,
            "%s[%u]_direct_io_poll_group_release_wait_open = %llu\n",
            gids_prefix, m_partition_id,
            direct_io_poll_group_release_wait_open);
    fprintf(fp, "%s[%u]_storage_issue_queue_selections = %s\n", gids_prefix,
            m_partition_id,
            format_u64_csv(m_gids_storage_issue_queue_selections).c_str());
    fprintf(fp, "%s[%u]_direct_io_queue_selections = %s\n", gids_prefix,
            m_partition_id,
            format_u64_csv(m_gids_direct_io_queue_selections).c_str());
    fprintf(fp, "%s[%u]_direct_io_burst_precheck_commands = %llu\n",
            gids_prefix, m_partition_id,
            m_gids_direct_io_burst_precheck_commands);
    fprintf(fp, "%s[%u]_direct_io_burst_precheck_blocks = %llu\n",
            gids_prefix, m_partition_id,
            m_gids_direct_io_burst_precheck_blocks);
    fprintf(fp,
            "%s[%u]_direct_io_burst_precheck_blocked_commands = %llu\n",
            gids_prefix, m_partition_id,
            m_gids_direct_io_burst_precheck_blocked_commands);
    fprintf(fp, "%s[%u]_transactions_created = %llu\n", gids_prefix,
            m_partition_id, m_gids_transactions_created);
    fprintf(fp, "%s[%u]_transactions_completed = %llu\n", gids_prefix,
            m_partition_id, m_gids_transactions_completed);
    fprintf(fp, "%s[%u]_transactions_inflight = %llu\n", gids_prefix,
            m_partition_id, m_gids_transactions_inflight);
    fprintf(fp, "%s[%u]_transactions_legacy_l2_bridge = %llu\n",
            gids_prefix, m_partition_id,
            m_gids_transactions_legacy_l2_bridge);
    fprintf(fp, "%s[%u]_pre_l2_pseudo_ops = %llu\n", gids_prefix,
            m_partition_id, m_gids_pre_l2_pseudo_ops);
    fprintf(fp, "%s[%u]_cache_slot_replay_requests = %llu\n",
            gids_prefix, m_partition_id,
            m_gids_cache_slot_replay_requests);
    fprintf(fp, "%s[%u]_cache_slot_replay_bytes = %llu\n", gids_prefix,
            m_partition_id, m_gids_cache_slot_replay_bytes);
    fprintf(fp, "%s[%u]_cache_slot_replay_return_annotations = %llu\n",
            gids_prefix, m_partition_id,
            m_gids_cache_slot_replay_return_annotations);
    fprintf(fp, "%s[%u]_cache_slot_replay_return_chunks = %llu\n",
            gids_prefix, m_partition_id,
            m_gids_cache_slot_replay_return_chunks);
    fprintf(fp, "%s[%u]_cache_slot_replay_return_bytes = %llu\n",
            gids_prefix, m_partition_id,
            m_gids_cache_slot_replay_return_bytes);
    fprintf(fp, "%s[%u]_cross_page_requests = %llu\n", gids_prefix,
            m_partition_id, m_gids_cross_page_requests);
    fprintf(fp, "%s[%u]_cross_page_bytes = %llu\n", gids_prefix,
            m_partition_id, m_gids_cross_page_bytes);
    fprintf(fp, "%s[%u]_cache_slot_replay_completions = %llu\n",
            gids_prefix, m_partition_id,
            m_gids_cache_slot_replay_completions);
    fprintf(fp, "%s[%u]_cache_slot_replay_orphan_requests = %llu\n",
            gids_prefix, m_partition_id,
            m_gids_cache_slot_replay_orphan_requests);
    fprintf(fp, "%s[%u]_cache_slot_replay_orphan_completions = %llu\n",
            gids_prefix, m_partition_id,
            m_gids_cache_slot_replay_orphan_completions);
    fprintf(fp, "%s[%u]_cache_slot_ref_acquires = %llu\n", gids_prefix,
            m_partition_id, m_gids_cache_slot_ref_acquires);
    fprintf(fp, "%s[%u]_cache_slot_ref_releases = %llu\n", gids_prefix,
            m_partition_id, m_gids_cache_slot_ref_releases);
    fprintf(fp, "%s[%u]_cache_slot_l2_invalidation_requests = %llu\n",
            gids_prefix, m_partition_id,
            m_gids_cache_slot_l2_invalidation_requests);
    fprintf(fp, "%s[%u]_cache_slot_l2_invalidation_lines = %llu\n",
            gids_prefix, m_partition_id,
            m_gids_cache_slot_l2_invalidation_lines);
    fprintf(fp, "%s[%u]_cache_slot_l2_invalidation_hits = %llu\n",
            gids_prefix, m_partition_id,
            m_gids_cache_slot_l2_invalidation_hits);
    fprintf(fp, "%s[%u]_shader_replay_tokens_created = %llu\n",
            gids_prefix, m_partition_id,
            m_gids_shader_replay_tokens_created);
    fprintf(fp, "%s[%u]_shader_replay_tokens_issued = %llu\n",
            gids_prefix, m_partition_id,
            m_gids_shader_replay_tokens_issued);
    fprintf(fp, "%s[%u]_shader_replay_tokens_completed = %llu\n",
            gids_prefix, m_partition_id,
            m_gids_shader_replay_tokens_completed);
    fprintf(fp, "%s[%u]_shader_replay_token_wait_cycles = %llu\n",
            gids_prefix, m_partition_id,
            m_gids_shader_replay_token_wait_cycles);
    fprintf(fp, "%s[%u]_shader_replay_ldst_instructions = %llu\n",
            gids_prefix, m_partition_id,
            m_gids_shader_replay_ldst_instructions);
    fprintf(fp, "%s[%u]_shader_replay_ldst_issue_cycles = %llu\n",
            gids_prefix, m_partition_id,
            m_gids_shader_replay_ldst_issue_cycles);
    fprintf(fp, "%s[%u]_shader_replay_ldst_wait_cycles = %llu\n",
            gids_prefix, m_partition_id,
            m_gids_shader_replay_ldst_wait_cycles);
    fprintf(fp, "%s[%u]_shader_replay_ldst_max_wait_cycles = %llu\n",
            gids_prefix, m_partition_id,
            m_gids_shader_replay_ldst_max_wait_cycles);
    fprintf(fp, "%s[%u]_shader_completion_tokens = %llu\n", gids_prefix,
            m_partition_id, m_gids_shader_completion_tokens);
    fprintf(fp, "%s[%u]_original_mem_fetch_completions = %llu\n",
            gids_prefix, m_partition_id,
            m_gids_original_mem_fetch_completions);
    fprintf(fp, "%s[%u]_normal_l2_mshr_held_cycles_by_gids = %llu\n",
            gids_prefix, m_partition_id,
            m_gids_normal_l2_mshr_held_cycles_by_gids);
    fprintf(fp, "%s[%u]_hbm_fill_requests = %llu\n", gids_prefix,
            m_partition_id, m_gids_hbm_fill_requests);
    fprintf(fp, "%s[%u]_hbm_fill_bytes = %llu\n", gids_prefix,
            m_partition_id, m_gids_hbm_fill_bytes);
    fprintf(fp, "%s[%u]_hbm_hit_read_requests = %llu\n", gids_prefix,
            m_partition_id, m_gids_hbm_hit_read_requests);
    fprintf(fp, "%s[%u]_hbm_hit_write_requests = %llu\n", gids_prefix,
            m_partition_id, m_gids_hbm_hit_write_requests);
    fprintf(fp, "%s[%u]_hbm_hit_read_bytes = %llu\n", gids_prefix,
            m_partition_id, m_gids_hbm_hit_read_bytes);
    fprintf(fp, "%s[%u]_hbm_hit_write_bytes = %llu\n", gids_prefix,
            m_partition_id, m_gids_hbm_hit_write_bytes);
    fprintf(fp, "%s[%u]_pcie_mmio_doorbells = %llu\n", gids_prefix,
            m_partition_id, m_gids_pcie_requests[GIDS_PCIE_MMIO_DOORBELL]);
    fprintf(fp, "%s[%u]_pcie_mmio_bytes = %llu\n", gids_prefix,
            m_partition_id, m_gids_pcie_bytes[GIDS_PCIE_MMIO_DOORBELL]);
    fprintf(fp, "%s[%u]_pcie_sqe_fetches = %llu\n", gids_prefix,
            m_partition_id, m_gids_pcie_requests[GIDS_PCIE_SQE_FETCH]);
    fprintf(fp, "%s[%u]_pcie_sqe_fetch_bytes = %llu\n", gids_prefix,
            m_partition_id, m_gids_pcie_bytes[GIDS_PCIE_SQE_FETCH]);
    fprintf(fp, "%s[%u]_pcie_prp_fetches = %llu\n", gids_prefix,
            m_partition_id, m_gids_pcie_requests[GIDS_PCIE_PRP_FETCH]);
    fprintf(fp, "%s[%u]_pcie_prp_fetch_bytes = %llu\n", gids_prefix,
            m_partition_id, m_gids_pcie_bytes[GIDS_PCIE_PRP_FETCH]);
    fprintf(fp, "%s[%u]_pcie_read_dma = %llu\n", gids_prefix,
            m_partition_id, m_gids_pcie_requests[GIDS_PCIE_READ_DATA_DMA]);
    fprintf(fp, "%s[%u]_pcie_read_dma_bytes = %llu\n", gids_prefix,
            m_partition_id, m_gids_pcie_bytes[GIDS_PCIE_READ_DATA_DMA]);
    fprintf(fp, "%s[%u]_pcie_write_dma = %llu\n", gids_prefix,
            m_partition_id, m_gids_pcie_requests[GIDS_PCIE_WRITE_DATA_DMA]);
    fprintf(fp, "%s[%u]_pcie_write_dma_bytes = %llu\n", gids_prefix,
            m_partition_id, m_gids_pcie_bytes[GIDS_PCIE_WRITE_DATA_DMA]);
    fprintf(fp, "%s[%u]_pcie_cqe_writes = %llu\n", gids_prefix,
            m_partition_id, m_gids_pcie_requests[GIDS_PCIE_CQE_WRITE]);
	    fprintf(fp, "%s[%u]_pcie_cqe_write_bytes = %llu\n", gids_prefix,
	            m_partition_id, m_gids_pcie_bytes[GIDS_PCIE_CQE_WRITE]);
	    fprintf(fp, "%s[%u]_pcie_fabric_g2d_events = %llu\n", gids_prefix,
	            m_partition_id,
	            m_gids_pcie_fabric_events[GIDS_PCIE_FABRIC_GPU_TO_DEVICE]);
	    fprintf(fp, "%s[%u]_pcie_fabric_g2d_bytes = %llu\n", gids_prefix,
	            m_partition_id,
	            m_gids_pcie_fabric_bytes[GIDS_PCIE_FABRIC_GPU_TO_DEVICE]);
	    fprintf(fp, "%s[%u]_pcie_fabric_g2d_service_cycles = %llu\n",
	            gids_prefix, m_partition_id,
	            m_gids_pcie_fabric_service_cycles
	                [GIDS_PCIE_FABRIC_GPU_TO_DEVICE]);
	    fprintf(fp, "%s[%u]_pcie_fabric_g2d_queue_delay_cycles = %llu\n",
	            gids_prefix, m_partition_id,
	            m_gids_pcie_fabric_queue_delay_cycles
	                [GIDS_PCIE_FABRIC_GPU_TO_DEVICE]);
	    fprintf(fp, "%s[%u]_pcie_fabric_d2g_events = %llu\n", gids_prefix,
	            m_partition_id,
	            m_gids_pcie_fabric_events[GIDS_PCIE_FABRIC_DEVICE_TO_GPU]);
	    fprintf(fp, "%s[%u]_pcie_fabric_d2g_bytes = %llu\n", gids_prefix,
	            m_partition_id,
	            m_gids_pcie_fabric_bytes[GIDS_PCIE_FABRIC_DEVICE_TO_GPU]);
	    fprintf(fp, "%s[%u]_pcie_fabric_d2g_service_cycles = %llu\n",
	            gids_prefix, m_partition_id,
	            m_gids_pcie_fabric_service_cycles
	                [GIDS_PCIE_FABRIC_DEVICE_TO_GPU]);
	    fprintf(fp, "%s[%u]_pcie_fabric_d2g_queue_delay_cycles = %llu\n",
	            gids_prefix, m_partition_id,
	            m_gids_pcie_fabric_queue_delay_cycles
	                [GIDS_PCIE_FABRIC_DEVICE_TO_GPU]);
	    fprintf(fp, "%s[%u]_pcie_fabric_mmio_events = %llu\n", gids_prefix,
	            m_partition_id,
	            m_gids_pcie_fabric_events[GIDS_PCIE_FABRIC_MMIO]);
	    fprintf(fp, "%s[%u]_pcie_fabric_mmio_bytes = %llu\n", gids_prefix,
	            m_partition_id,
	            m_gids_pcie_fabric_bytes[GIDS_PCIE_FABRIC_MMIO]);
	    fprintf(fp, "%s[%u]_pcie_fabric_mmio_service_cycles = %llu\n",
	            gids_prefix, m_partition_id,
	            m_gids_pcie_fabric_service_cycles[GIDS_PCIE_FABRIC_MMIO]);
	    fprintf(fp, "%s[%u]_pcie_fabric_mmio_queue_delay_cycles = %llu\n",
	            gids_prefix, m_partition_id,
	            m_gids_pcie_fabric_queue_delay_cycles[GIDS_PCIE_FABRIC_MMIO]);
	    fprintf(fp, "%s[%u]_dram_cache_requests = %llu\n", gids_prefix,
	            m_partition_id, m_gids_dram_cache_requests);
    fprintf(fp, "%s[%u]_dram_cache_hit_requests = %llu\n", gids_prefix,
            m_partition_id, m_gids_dram_cache_hit_requests);
    fprintf(fp, "%s[%u]_dram_cache_fill_requests = %llu\n", gids_prefix,
            m_partition_id, m_gids_dram_cache_fill_requests);
    fprintf(fp, "%s[%u]_dram_cache_writeback_requests = %llu\n", gids_prefix,
            m_partition_id, m_gids_dram_cache_writeback_requests);
    fprintf(fp, "%s[%u]_dram_cache_read_bytes = %llu\n", gids_prefix,
            m_partition_id, m_gids_dram_cache_read_bytes);
    fprintf(fp, "%s[%u]_dram_cache_write_bytes = %llu\n", gids_prefix,
            m_partition_id, m_gids_dram_cache_write_bytes);
    fprintf(fp, "%s[%u]_dram_cache_service_cycles = %llu\n", gids_prefix,
            m_partition_id, m_gids_dram_cache_service_cycles);
    fprintf(fp, "%s[%u]_dram_cache_queue_delay_cycles = %llu\n", gids_prefix,
            m_partition_id, m_gids_dram_cache_queue_delay_cycles);
    fprintf(fp, "%s[%u]_dram_cache_max_queue_delay = %llu\n", gids_prefix,
            m_partition_id, m_gids_dram_cache_max_queue_delay);
    fprintf(fp, "%s[%u]_dram_cache_full = %llu\n", gids_prefix,
            m_partition_id, m_gids_dram_cache_full);
    fprintf(fp, "%s[%u]_dram_cache_max_pending = %llu\n", gids_prefix,
            m_partition_id, m_gids_dram_cache_max_pending);
    fprintf(fp, "%s[%u]_metadata_requests = %llu\n", gids_prefix,
            m_partition_id, m_gids_metadata_requests);
    fprintf(fp, "%s[%u]_metadata_bytes = %llu\n", gids_prefix,
            m_partition_id, m_gids_metadata_bytes_total);
    fprintf(fp, "%s[%u]_metadata_service_cycles = %llu\n", gids_prefix,
            m_partition_id, m_gids_metadata_service_cycles);
    fprintf(fp, "%s[%u]_metadata_queue_delay_cycles = %llu\n", gids_prefix,
            m_partition_id, m_gids_metadata_queue_delay_cycles);
    fprintf(fp, "%s[%u]_metadata_max_queue_delay = %llu\n", gids_prefix,
            m_partition_id, m_gids_metadata_max_queue_delay);
    fprintf(fp, "%s[%u]_control_memory_requests = %llu\n", gids_prefix,
            m_partition_id, m_gids_control_memory_requests);
    fprintf(fp, "%s[%u]_control_memory_read_requests = %llu\n", gids_prefix,
            m_partition_id, m_gids_control_memory_read_requests);
    fprintf(fp, "%s[%u]_control_memory_write_requests = %llu\n", gids_prefix,
            m_partition_id, m_gids_control_memory_write_requests);
    fprintf(fp, "%s[%u]_control_memory_bytes = %llu\n", gids_prefix,
            m_partition_id, m_gids_control_memory_bytes);
    fprintf(fp, "%s[%u]_control_memory_service_cycles = %llu\n", gids_prefix,
            m_partition_id, m_gids_control_memory_service_cycles);
    fprintf(fp, "%s[%u]_control_memory_queue_delay_cycles = %llu\n",
            gids_prefix, m_partition_id,
            m_gids_control_memory_queue_delay_cycles);
    fprintf(fp, "%s[%u]_control_memory_max_queue_delay = %llu\n",
            gids_prefix, m_partition_id,
            m_gids_control_memory_max_queue_delay);
    fprintf(fp, "%s[%u]_control_memory_full = %llu\n", gids_prefix,
            m_partition_id, m_gids_control_memory_full);
    fprintf(fp, "%s[%u]_control_memory_max_pending = %llu\n", gids_prefix,
            m_partition_id, m_gids_control_memory_max_pending);
    fprintf(fp, "%s[%u]_control_memory_pending = %llu\n", gids_prefix,
            m_partition_id, m_gids_control_memory_pending);
    fprintf(fp, "%s[%u]_control_admission_waiting = %zu\n", gids_prefix,
            m_partition_id, m_gids_control_admission_wait_events.size());
    fprintf(fp, "%s[%u]_control_pre_admission = %zu\n", gids_prefix,
            m_partition_id, m_gids_control_pre_admission_events.size());
    fprintf(fp, "%s[%u]_control_pre_admission_timed = %zu\n", gids_prefix,
            m_partition_id,
            m_gids_control_pre_admission_timed_events.size());
    fprintf(fp, "%s[%u]_control_live_events = %zu\n", gids_prefix,
            m_partition_id, m_gids_control_events_by_creation.size());
    fprintf(fp, "%s[%u]_control_admission_waits = %llu\n", gids_prefix,
            m_partition_id, m_gids_control_admission_waits);
    fprintf(fp, "%s[%u]_control_admission_promotions = %llu\n", gids_prefix,
            m_partition_id, m_gids_control_admission_promotions);
    fprintf(fp, "%s[%u]_control_admission_wait_cycles = %llu\n", gids_prefix,
            m_partition_id, m_gids_control_admission_wait_cycles);
    fprintf(fp, "%s[%u]_control_admission_max_wait_cycles = %llu\n",
            gids_prefix, m_partition_id,
            m_gids_control_admission_max_wait_cycles);
    fprintf(fp, "%s[%u]_control_admission_max_waiting = %llu\n", gids_prefix,
            m_partition_id, m_gids_control_admission_max_waiting);
    fprintf(fp, "%s[%u]_control_native_read_requests = %llu\n",
            gids_prefix, m_partition_id,
            m_gids_control_native_read_requests);
    fprintf(fp, "%s[%u]_control_native_write_requests = %llu\n",
            gids_prefix, m_partition_id,
            m_gids_control_native_write_requests);
    fprintf(fp, "%s[%u]_control_native_completions = %llu\n",
            gids_prefix, m_partition_id,
            m_gids_control_native_completions);
    fprintf(fp, "%s[%u]_control_native_rejections = %llu\n",
            gids_prefix, m_partition_id,
            m_gids_control_native_rejections);
    fprintf(fp, "%s[%u]_control_native_target_read_chunks = %s\n",
            gids_prefix, m_partition_id,
            format_u64_csv(m_gids_control_native_target_read_chunks).c_str());
    fprintf(fp, "%s[%u]_control_native_target_write_chunks = %s\n",
            gids_prefix, m_partition_id,
            format_u64_csv(m_gids_control_native_target_write_chunks).c_str());
    fprintf(fp, "%s[%u]_control_native_target_rejections = %s\n",
            gids_prefix, m_partition_id,
            format_u64_csv(m_gids_control_native_target_rejections).c_str());
    fprintf(fp, "%s[%u]_control_buffer_alignment = %u\n", gids_prefix,
            m_partition_id, m_gids_control_buffer_alignment);
    fprintf(fp, "%s[%u]_control_kind_target_native_chunks = %s\n",
            gids_prefix, m_partition_id,
            format_u64_csv(
                m_gids_control_kind_target_native_chunks).c_str());
    fprintf(fp, "%s[%u]_control_kind_target_native_rejections = %s\n",
            gids_prefix, m_partition_id,
            format_u64_csv(
                m_gids_control_kind_target_native_rejections).c_str());
    fprintf(fp, "%s[%u]_control_warp_ordered_events = %llu\n",
            gids_prefix, m_partition_id,
            m_gids_control_warp_ordered_events);
    fprintf(fp, "%s[%u]_control_warp_issue_wait_cycles = %llu\n",
            gids_prefix, m_partition_id,
            m_gids_control_warp_issue_wait_cycles);
    fprintf(fp, "%s[%u]_control_warp_max_issue_wait_cycles = %llu\n",
            gids_prefix, m_partition_id,
            m_gids_control_warp_max_issue_wait_cycles);
    fprintf(fp, "%s[%u]_control_event_scan_cycles = %llu\n", gids_prefix,
            m_partition_id, m_gids_control_event_scan_cycles);
    fprintf(fp, "%s[%u]_control_event_scan_visits = %llu\n", gids_prefix,
            m_partition_id, m_gids_control_event_scan_visits);
    fprintf(fp, "%s[%u]_control_event_future_skips = %llu\n", gids_prefix,
            m_partition_id, m_gids_control_event_future_skips);
    fprintf(fp, "%s[%u]_control_event_blocked_warp_skips = %llu\n",
            gids_prefix, m_partition_id,
            m_gids_control_event_blocked_warp_skips);
    fprintf(fp, "%s[%u]_control_event_blocked_warp_dormant = %llu\n",
            gids_prefix, m_partition_id,
            m_gids_control_event_blocked_warp_dormant);
    fprintf(fp, "%s[%u]_control_event_blocked_warp_wakeups = %llu\n",
            gids_prefix, m_partition_id,
            m_gids_control_event_blocked_warp_wakeups);
    fprintf(fp, "%s[%u]_control_event_issue_wait_skips = %llu\n",
            gids_prefix, m_partition_id,
            m_gids_control_event_issue_wait_skips);
    fprintf(fp, "%s[%u]_control_event_retained_ready = %llu\n", gids_prefix,
            m_partition_id, m_gids_control_event_retained_ready);
    fprintf(fp, "%s[%u]_control_event_erases = %llu\n", gids_prefix,
            m_partition_id, m_gids_control_event_erases);
    fprintf(fp, "%s[%u]_control_issue_dependency_links = %llu\n",
            gids_prefix, m_partition_id,
            m_gids_control_issue_dependency_links);
    fprintf(fp, "%s[%u]_control_issue_dependency_wait_events = %llu\n",
            gids_prefix, m_partition_id,
            m_gids_control_issue_dependency_wait_events);
    fprintf(fp, "%s[%u]_control_issue_dependency_wait_cycles = %llu\n",
            gids_prefix, m_partition_id,
            m_gids_control_issue_dependency_wait_cycles);
    fprintf(fp, "%s[%u]_control_issue_dependency_max_wait_cycles = %llu\n",
            gids_prefix, m_partition_id,
            m_gids_control_issue_dependency_max_wait_cycles);
    std::string control_kind_scan_visits =
        format_u64_csv(m_gids_control_kind_scan_visits);
    std::string control_kind_issue_wait_skips =
        format_u64_csv(m_gids_control_kind_issue_wait_skips);
    std::string control_kind_retained_ready =
        format_u64_csv(m_gids_control_kind_retained_ready);
    fprintf(fp, "%s[%u]_control_kind_scan_visits = %s\n", gids_prefix,
            m_partition_id, control_kind_scan_visits.c_str());
    fprintf(fp, "%s[%u]_control_kind_issue_wait_skips = %s\n",
            gids_prefix, m_partition_id,
            control_kind_issue_wait_skips.c_str());
    fprintf(fp, "%s[%u]_control_kind_retained_ready = %s\n", gids_prefix,
            m_partition_id, control_kind_retained_ready.c_str());
    fprintf(fp, "%s[%u]_replacement_scans = %llu\n", gids_prefix,
            m_partition_id, m_gids_replacement_scans);
    fprintf(fp, "%s[%u]_replacement_second_chances = %llu\n", gids_prefix,
            m_partition_id, m_gids_replacement_second_chances);
    fprintf(fp, "%s[%u]_bam_refcount_acquires = %llu\n", gids_prefix,
            m_partition_id, m_gids_bam_refcount_acquires);
    fprintf(fp, "%s[%u]_bam_refcount_releases = %llu\n", gids_prefix,
            m_partition_id, m_gids_bam_refcount_releases);
    fprintf(fp, "%s[%u]_bam_state_fetch_adds = %llu\n", gids_prefix,
            m_partition_id, m_gids_bam_state_fetch_adds);
    fprintf(fp, "%s[%u]_bam_busy_state_polls = %llu\n", gids_prefix,
            m_partition_id, m_gids_bam_busy_state_polls);
    fprintf(fp, "%s[%u]_bam_busy_poll_cycles = %llu\n", gids_prefix,
            m_partition_id, m_gids_bam_busy_poll_cycles);
    // GIDS_BAM_NANOSLEEP_UNIT / GIDS_BUSY_POLL_MODEL / GIDS_BAM_LOCK_RETRY_READS
    // evidence (see the `GIDS BaM poll model partition N:` line).
    fprintf(fp, "%s[%u]_bam_nanosleep_unit = %s\n", gids_prefix,
            m_partition_id, m_gids_bam_nanosleep_unit.c_str());
    fprintf(fp, "%s[%u]_bam_nanosleep_core_clock_hz = %llu\n", gids_prefix,
            m_partition_id, m_gids_bam_core_clock_hz);
    fprintf(fp, "%s[%u]_bam_nanosleep_8ns_cycles = %llu\n", gids_prefix,
            m_partition_id, gids_bam_nanosleep_cycles(8));
    fprintf(fp, "%s[%u]_bam_nanosleep_256ns_cycles = %llu\n", gids_prefix,
            m_partition_id, gids_bam_nanosleep_cycles(256));
    fprintf(fp, "%s[%u]_busy_poll_model = %s\n", gids_prefix,
            m_partition_id, m_gids_busy_poll_model.c_str());
    fprintf(fp, "%s[%u]_bam_busy_poll_rounds = %llu\n", gids_prefix,
            m_partition_id, m_gids_bam_busy_poll_rounds);
    fprintf(fp, "%s[%u]_bam_busy_poll_reads = %llu\n", gids_prefix,
            m_partition_id, m_gids_bam_busy_poll_reads);
    fprintf(fp, "%s[%u]_bam_busy_poll_wait_after_visible_cycles = %llu\n",
            gids_prefix, m_partition_id,
            m_gids_bam_busy_poll_wait_after_visible_cycles);
    fprintf(fp, "%s[%u]_bam_busy_poll_completions = %llu\n", gids_prefix,
            m_partition_id, m_gids_bam_busy_poll_completions);
    fprintf(fp, "%s[%u]_bam_busy_poll_pending = %zu\n", gids_prefix,
            m_partition_id, m_gids_bam_busy_poll_events.size());
    fprintf(fp, "%s[%u]_bam_lock_retry_reads_enabled = %u\n", gids_prefix,
            m_partition_id, m_gids_bam_lock_retry_reads ? 1U : 0U);
    fprintf(fp, "%s[%u]_bam_lock_retry_reads = %llu\n", gids_prefix,
            m_partition_id, m_gids_bam_lock_retry_reads_issued);
    // GIDS_BAM_PUBLISH_EVENTS evidence (see the `GIDS BaM publish partition
    // N:` line).
    fprintf(fp, "%s[%u]_bam_publish_events_enabled = %u\n", gids_prefix,
            m_partition_id, m_gids_bam_publish_events ? 1U : 0U);
    fprintf(fp, "%s[%u]_bam_publish_events = %llu\n", gids_prefix,
            m_partition_id, m_gids_bam_publish_event_count);
    fprintf(fp, "%s[%u]_bam_publish_bytes = %llu\n", gids_prefix,
            m_partition_id, m_gids_bam_publish_bytes);
    fprintf(fp, "%s[%u]_bam_publish_visibility_delay_cycles = %llu\n",
            gids_prefix, m_partition_id,
            m_gids_bam_publish_visibility_delay_cycles);
    fprintf(fp, "%s[%u]_bam_publish_pending = %zu\n", gids_prefix,
            m_partition_id, m_gids_bam_publish_pending.size());
    // GIDS_BAM_STAT_ATOMICS / GIDS_BAM_CTRL_ROUND_ROBIN evidence (see the
    // `GIDS BaM stat atomics partition N:` line).
    fprintf(fp, "%s[%u]_bam_stat_atomics_enabled = %u\n", gids_prefix,
            m_partition_id, m_gids_bam_stat_atomics ? 1U : 0U);
    fprintf(fp, "%s[%u]_bam_ctrl_round_robin_enabled = %u\n", gids_prefix,
            m_partition_id, m_gids_bam_ctrl_round_robin ? 1U : 0U);
    fprintf(fp, "%s[%u]_bam_stat_atomic_events = %llu\n", gids_prefix,
            m_partition_id, m_gids_bam_stat_atomic_events);
    fprintf(fp, "%s[%u]_bam_stat_atomic_bytes = %llu\n", gids_prefix,
            m_partition_id, m_gids_bam_stat_atomic_bytes);
    fprintf(fp, "%s[%u]_bam_stat_atomic_events_by_word = %s\n", gids_prefix,
            m_partition_id,
            format_u64_csv(m_gids_bam_stat_atomic_events_by_word).c_str());
    fprintf(fp, "%s[%u]_bam_stat_atomic_serialized_waits = %llu\n",
            gids_prefix, m_partition_id,
            m_gids_bam_stat_atomic_serialized_waits);
    fprintf(fp, "%s[%u]_bam_stat_atomic_serialized_wait_cycles = %llu\n",
            gids_prefix, m_partition_id,
            m_gids_bam_stat_atomic_serialized_wait_cycles);
    fprintf(fp, "%s[%u]_bam_ctrl_counter_events = %llu\n", gids_prefix,
            m_partition_id, m_gids_bam_ctrl_counter_events);
    fprintf(fp, "%s[%u]_bam_ctrl_counter_value = %llu\n", gids_prefix,
            m_partition_id,
            m_gids_global_cache ? m_gids_global_cache->ctrl_counter_next
                                : 0ULL);
    fprintf(fp, "%s[%u]_bam_ctrl_round_robin_selections = %s\n", gids_prefix,
            m_partition_id,
            format_u64_csv(m_gids_bam_ctrl_round_robin_selections).c_str());
    fprintf(fp, "%s[%u]_bam_stat_atomic_skipped_pinned = %llu\n", gids_prefix,
            m_partition_id, m_gids_bam_stat_atomic_skipped_pinned);
    fprintf(fp, "%s[%u]_bam_stat_atomic_skipped_follower = %llu\n",
            gids_prefix, m_partition_id,
            m_gids_bam_stat_atomic_skipped_follower);
    // GIDS_BAM_PROBE_GROUPING / GIDS_BAM_PAGE_PIN evidence (see the `GIDS BaM
    // probe grouping partition N:` line).
    fprintf(fp, "%s[%u]_bam_probe_grouping = %s\n", gids_prefix,
            m_partition_id, m_gids_bam_probe_grouping.c_str());
    fprintf(fp, "%s[%u]_bam_page_pin_enabled = %u\n", gids_prefix,
            m_partition_id, m_gids_bam_page_pin ? 1U : 0U);
    fprintf(fp, "%s[%u]_bam_probe_groups_led = %llu\n", gids_prefix,
            m_partition_id, m_gids_bam_probe_groups_led);
    fprintf(fp, "%s[%u]_bam_probe_group_followers = %llu\n", gids_prefix,
            m_partition_id, m_gids_bam_probe_group_followers);
    fprintf(fp, "%s[%u]_bam_probe_group_cross_partition_followers = %llu\n",
            gids_prefix, m_partition_id,
            m_gids_bam_probe_group_cross_partition_followers);
    fprintf(fp, "%s[%u]_bam_probe_group_max_sectors = %llu\n", gids_prefix,
            m_partition_id, m_gids_bam_probe_group_max_sectors);
    fprintf(fp, "%s[%u]_bam_probe_group_follower_wait_cycles = %llu\n",
            gids_prefix, m_partition_id,
            m_gids_bam_probe_group_follower_wait_cycles);
    fprintf(fp, "%s[%u]_bam_probe_group_release_events = %llu\n",
            gids_prefix, m_partition_id,
            m_gids_bam_probe_group_release_events);
    fprintf(fp, "%s[%u]_bam_probe_group_release_skips = %llu\n",
            gids_prefix, m_partition_id, m_gids_bam_probe_group_release_skips);
    fprintf(fp, "%s[%u]_bam_probe_groups_open = %zu\n", gids_prefix,
            m_partition_id,
            m_gids_global_cache ? m_gids_global_cache->probe_groups.size()
                                : static_cast<size_t>(0));
    fprintf(fp, "%s[%u]_bam_probe_groups_closed_by_count = %llu\n",
            gids_prefix, m_partition_id,
            m_gids_bam_probe_groups_closed_by_count);
    fprintf(fp, "%s[%u]_bam_probe_groups_closed_by_warp_exit = %llu\n",
            gids_prefix, m_partition_id,
            m_gids_bam_probe_groups_closed_by_warp_exit);
    fprintf(fp, "%s[%u]_bam_page_pin_hits = %llu\n", gids_prefix,
            m_partition_id, m_gids_bam_page_pin_hits);
    fprintf(fp, "%s[%u]_bam_page_pin_switches = %llu\n", gids_prefix,
            m_partition_id, m_gids_bam_page_pin_switches);
    fprintf(fp, "%s[%u]_bam_page_pin_exit_releases = %llu\n", gids_prefix,
            m_partition_id, m_gids_bam_page_pin_exit_releases);
    fprintf(fp, "%s[%u]_bam_page_pin_release_deferrals = %llu\n",
            gids_prefix, m_partition_id,
            m_gids_bam_page_pin_release_deferrals);
    fprintf(fp, "%s[%u]_bam_page_pin_stale_hits = %llu\n", gids_prefix,
            m_partition_id, m_gids_bam_page_pin_stale_hits);
    fprintf(fp, "%s[%u]_bam_page_pinned_evictions_blocked = %llu\n",
            gids_prefix, m_partition_id,
            m_gids_bam_page_pinned_evictions_blocked);
    fprintf(fp, "%s[%u]_bam_page_pins_live = %zu\n", gids_prefix,
            m_partition_id,
            m_gids_global_cache ? m_gids_global_cache->page_pins.size()
                                : static_cast<size_t>(0));
    fprintf(fp, "%s[%u]_bam_page_pin_skipped_no_inst = %llu\n", gids_prefix,
            m_partition_id, m_gids_bam_page_pin_skipped_no_inst);
    fprintf(fp, "%s[%u]_bam_page_pin_deferred_releases = %llu\n",
            gids_prefix, m_partition_id, m_gids_bam_page_pin_deferred_releases);
    fprintf(fp, "%s[%u]_bam_page_pin_releases_pending = %zu\n", gids_prefix,
            m_partition_id,
            m_gids_global_cache
                ? m_gids_global_cache->pending_pin_releases.size()
                : static_cast<size_t>(0));
    {
      // GIDS_SM_MAX_OUTSTANDING: the same device-wide request-table
      // reduction as the `GIDS SM request table partition N:` line.
      shader_core_stats::gids_sm_request_table_totals_t table =
          {0, 0, 0, 0, 0, 0, 0};
      if (m_gpu && m_gpu->gids_shader_stats())
        table = m_gpu->gids_shader_stats()->gids_sm_request_table_totals();
      fprintf(fp, "%s[%u]_sm_max_outstanding = %u\n", gids_prefix,
              m_partition_id, m_gids_sm_max_outstanding);
      fprintf(fp, "%s[%u]_sm_dispatched = %llu\n", gids_prefix,
              m_partition_id, table.dispatched);
      fprintf(fp, "%s[%u]_sm_returned = %llu\n", gids_prefix, m_partition_id,
              table.returned);
      fprintf(fp, "%s[%u]_sm_outstanding_current = %llu\n", gids_prefix,
              m_partition_id, table.outstanding_current);
      fprintf(fp, "%s[%u]_sm_outstanding_max = %llu\n", gids_prefix,
              m_partition_id, table.outstanding_max);
      fprintf(fp, "%s[%u]_sm_admit_fail_cycles = %llu\n", gids_prefix,
              m_partition_id, table.admit_fail_cycles);
      fprintf(fp, "%s[%u]_sm_divergence_stall_cycles = %llu\n", gids_prefix,
              m_partition_id, table.divergence_stall_cycles);
      fprintf(fp, "%s[%u]_sm_clamped_cores = %u\n", gids_prefix,
              m_partition_id, table.clamped_cores);
    }
    {
      // GIDS_STORAGE_CALL_MODEL: the same device-wide reduction as the
      // `GIDS storage call model partition N:` line.
      shader_core_stats::gids_storage_call_totals_t calls = {0, 0, 0, 0, 0, 0};
      if (m_gpu && m_gpu->gids_shader_stats())
        calls = m_gpu->gids_shader_stats()->gids_storage_call_totals();
      fprintf(fp, "%s[%u]_storage_call_model = %s\n", gids_prefix,
              m_partition_id,
              m_gids_storage_call_blocking ? "blocking" : "future");
      fprintf(fp, "%s[%u]_storage_block_events = %llu\n", gids_prefix,
              m_partition_id, calls.block_events);
      fprintf(fp, "%s[%u]_storage_blocked_warp_cycles = %llu\n", gids_prefix,
              m_partition_id, calls.blocked_warp_cycles);
      fprintf(fp, "%s[%u]_storage_blocked_warps_current = %llu\n",
              gids_prefix, m_partition_id, calls.blocked_warps_current);
      fprintf(fp, "%s[%u]_storage_blocked_warps_max = %llu\n", gids_prefix,
              m_partition_id, calls.blocked_warps_max);
      fprintf(fp, "%s[%u]_storage_warp_outstanding_max = %llu\n",
              gids_prefix, m_partition_id, calls.warp_outstanding_max);
      fprintf(fp, "%s[%u]_storage_blocked_cores = %u\n", gids_prefix,
              m_partition_id, calls.blocked_cores);
    }
    {
      // GIDS_BAM_EXTRA_REGS_PER_THREAD / GIDS_BAM_EXTRA_SHMEM_PER_CTA: the
      // same cumulative record as the `GIDS BaM kernel resources partition
      // N:` line.
      gpgpu_sim::gids_kernel_resource_totals_t totals = {0, 0, 0, 0, 0, 0};
      if (m_gpu) totals = m_gpu->gids_kernel_resource_totals();
      fprintf(fp, "%s[%u]_bam_extra_regs_per_thread = %u\n", gids_prefix,
              m_partition_id, m_gids_bam_extra_regs_per_thread);
      fprintf(fp, "%s[%u]_bam_extra_shmem_per_cta = %u\n", gids_prefix,
              m_partition_id, m_gids_bam_extra_shmem_per_cta);
      fprintf(fp, "%s[%u]_kernel_launches_recorded = %llu\n", gids_prefix,
              m_partition_id, totals.launches);
      fprintf(fp, "%s[%u]_kernel_extra_limited_launches = %llu\n",
              gids_prefix, m_partition_id, totals.extra_limited_launches);
      fprintf(fp, "%s[%u]_kernel_occupancy_reduced_launches = %llu\n",
              gids_prefix, m_partition_id,
              totals.occupancy_reduced_launches);
      fprintf(fp, "%s[%u]_kernel_max_cta_per_sm_min = %llu\n", gids_prefix,
              m_partition_id, totals.max_cta_per_sm_min);
      fprintf(fp, "%s[%u]_kernel_effective_regs_per_thread_max = %llu\n",
              gids_prefix, m_partition_id,
              totals.effective_regs_per_thread_max);
      fprintf(fp, "%s[%u]_kernel_effective_smem_per_cta_max = %llu\n",
              gids_prefix, m_partition_id,
              totals.effective_smem_per_cta_max);
    }
    {
      // GIDS_CONTROL_ISSUE_ACCOUNTING: the same device-wide reduction as
      // the `GIDS control issue accounting partition N:` line plus this
      // partition's own share.
      shader_core_stats::gids_control_issue_totals_t control =
          {0, 0, 0, 0, 0, 0, 0, 0, 0};
      if (m_gpu && m_gpu->gids_shader_stats())
        control = m_gpu->gids_shader_stats()->gids_control_issue_totals();
      fprintf(fp, "%s[%u]_control_issue_accounting = %s\n", gids_prefix,
              m_partition_id,
              m_gids_control_issue_steal_slots ? "steal_slots" : "none");
      fprintf(fp, "%s[%u]_control_issue_debt_added = %llu\n", gids_prefix,
              m_partition_id, control.debt_added);
      fprintf(fp, "%s[%u]_control_issue_slots_stolen = %llu\n", gids_prefix,
              m_partition_id, control.slots_stolen);
      fprintf(fp, "%s[%u]_control_issue_debt_outstanding = %llu\n",
              gids_prefix, m_partition_id, control.debt_outstanding);
      fprintf(fp, "%s[%u]_control_issue_debt_max = %llu\n", gids_prefix,
              m_partition_id, control.debt_max);
      fprintf(fp, "%s[%u]_control_issue_debt_late = %llu\n", gids_prefix,
              m_partition_id, control.debt_late);
      fprintf(fp, "%s[%u]_control_issue_debt_wait_cycles = %llu\n",
              gids_prefix, m_partition_id, control.debt_wait_cycles);
      fprintf(fp, "%s[%u]_control_issue_debt_expired = %llu\n", gids_prefix,
              m_partition_id, control.debt_expired);
      fprintf(fp, "%s[%u]_control_issue_debt_unattributed = %llu\n",
              gids_prefix, m_partition_id, control.debt_unattributed);
      fprintf(fp, "%s[%u]_control_issue_stolen_cores = %u\n", gids_prefix,
              m_partition_id, control.stolen_cores);
      fprintf(fp, "%s[%u]_partition_control_issue_debt_booked = %llu\n",
              gids_prefix, m_partition_id, m_gids_control_issue_debt_booked);
      fprintf(fp, "%s[%u]_partition_control_issue_debt_unattributed = %llu\n",
              gids_prefix, m_partition_id,
              m_gids_control_issue_debt_unattributed);
    }
    {
      // GIDS_STORAGE_SERVICE: the same per-partition counters as the
      // `GIDS storage service partition N:` line plus the service's totals.
      fprintf(fp, "%s[%u]_storage_service = %s\n", gids_prefix,
              m_partition_id,
              storage_service_kind_name(m_gids_storage_service_kind));
      fprintf(fp, "%s[%u]_storage_service_submitted = %llu\n", gids_prefix,
              m_partition_id, m_gids_storage_service_submitted);
      fprintf(fp, "%s[%u]_storage_service_refused = %llu\n", gids_prefix,
              m_partition_id, m_gids_storage_service_refused);
      fprintf(fp, "%s[%u]_storage_service_completed = %llu\n", gids_prefix,
              m_partition_id, m_gids_storage_service_completed);
      fprintf(fp, "%s[%u]_storage_service_parked = %llu\n", gids_prefix,
              m_partition_id, m_gids_storage_service_parked);
      fprintf(fp, "%s[%u]_storage_service_parked_max = %llu\n", gids_prefix,
              m_partition_id, m_gids_storage_service_parked_max);
      fprintf(fp, "%s[%u]_storage_service_late_visibility = %llu\n",
              gids_prefix, m_partition_id,
              m_gids_storage_service_late_visibility);
      fprintf(fp, "%s[%u]_storage_service_late_visibility_cycles = %llu\n",
              gids_prefix, m_partition_id,
              m_gids_storage_service_late_visibility_cycles);
      fprintf(fp, "%s[%u]_storage_service_prediction_mismatches = %llu\n",
              gids_prefix, m_partition_id,
              m_gids_storage_service_prediction_mismatches);
      fprintf(fp, "%s[%u]_storage_service_total_submitted = %llu\n",
              gids_prefix, m_partition_id,
              g_gids_storage_service
                  ? static_cast<unsigned long long>(
                        g_gids_storage_service->submitted())
                  : 0ULL);
      fprintf(fp, "%s[%u]_storage_service_total_completed = %llu\n",
              gids_prefix, m_partition_id,
              g_gids_storage_service
                  ? static_cast<unsigned long long>(
                        g_gids_storage_service->completed())
                  : 0ULL);
      fprintf(fp, "%s[%u]_storage_service_total_pending = %llu\n",
              gids_prefix, m_partition_id,
              g_gids_storage_service
                  ? static_cast<unsigned long long>(
                        g_gids_storage_service->pending())
                  : 0ULL);
    }
    fprintf(fp, "%s[%u]_bam_slot_lock_attempts = %llu\n", gids_prefix,
            m_partition_id, m_gids_bam_slot_lock_attempts);
    fprintf(fp, "%s[%u]_bam_slot_lock_successes = %llu\n", gids_prefix,
            m_partition_id, m_gids_bam_slot_lock_successes);
    fprintf(fp, "%s[%u]_bam_slot_lock_failures = %llu\n", gids_prefix,
            m_partition_id, m_gids_bam_slot_lock_failures);
    fprintf(fp, "%s[%u]_bam_victim_refcount_blocked = %llu\n", gids_prefix,
            m_partition_id, m_gids_bam_victim_refcount_blocked);
    fprintf(fp, "%s[%u]_bam_dirty_victim_writebacks = %llu\n", gids_prefix,
            m_partition_id, m_gids_bam_dirty_victim_writebacks);
    fprintf(fp, "%s[%u]_bam_tlb_lookups = %llu\n", gids_prefix,
            m_partition_id, m_gids_bam_tlb_lookups);
    fprintf(fp, "%s[%u]_bam_metadata_atomic_ops = %llu\n", gids_prefix,
            m_partition_id, m_gids_bam_metadata_atomic_ops);
    fprintf(fp, "%s[%u]_bam_metadata_atomic_bytes = %llu\n", gids_prefix,
            m_partition_id, m_gids_bam_metadata_atomic_bytes);
    fprintf(fp, "%s[%u]_bam_warp_groups = %llu\n", gids_prefix,
            m_partition_id, m_gids_bam_warp_groups);
    fprintf(fp, "%s[%u]_bam_warp_leaders = %llu\n", gids_prefix,
            m_partition_id, m_gids_bam_warp_leaders);
    fprintf(fp, "%s[%u]_bam_warp_coalesced_lanes = %llu\n", gids_prefix,
            m_partition_id, m_gids_bam_warp_coalesced_lanes);
    fprintf(fp, "%s[%u]_bam_warp_divergent_groups = %llu\n", gids_prefix,
            m_partition_id, m_gids_bam_warp_divergent_groups);
    fprintf(fp, "%s[%u]_bam_cache_lock_retries = %llu\n", gids_prefix,
            m_partition_id, m_gids_bam_cache_lock_retries);
    fprintf(fp, "%s[%u]_bam_slot_state_reads = %llu\n", gids_prefix,
            m_partition_id, m_gids_bam_slot_state_reads);
    fprintf(fp, "%s[%u]_bam_slot_state_writes = %llu\n", gids_prefix,
            m_partition_id, m_gids_bam_slot_state_writes);
    fprintf(fp, "%s[%u]_bam_clock_hand_updates = %llu\n", gids_prefix,
            m_partition_id, m_gids_bam_clock_hand_updates);
    fprintf(fp, "%s[%u]_bam_queue_ticket_fetch_adds = %llu\n", gids_prefix,
            m_partition_id, m_gids_bam_queue_ticket_fetch_adds);
    fprintf(fp, "%s[%u]_bam_queue_lock_acquires = %llu\n", gids_prefix,
            m_partition_id, m_gids_bam_queue_lock_acquires);
    fprintf(fp, "%s[%u]_bam_queue_lock_retries = %llu\n", gids_prefix,
            m_partition_id, m_gids_bam_queue_lock_retries);
    fprintf(fp, "%s[%u]_bam_queue_lock_backoff_cycles = %llu\n", gids_prefix,
            m_partition_id, m_gids_bam_queue_lock_backoff_cycles);
    fprintf(fp, "%s[%u]_bam_queue_lock_max_backoff_cycles = %llu\n",
            gids_prefix, m_partition_id,
            m_gids_bam_queue_lock_max_backoff_cycles);
    // GIDS_STORAGE_QUEUE_MAPPING evidence: the resolved mode, how many queue
    // choices bam_smid made from an SM id or fell back to the page rule (both
    // 0 under every other mode), and where requests landed per queue.
    fprintf(fp, "%s[%u]_storage_queue_mapping = %s\n", gids_prefix,
            m_partition_id, m_gids_storage_queue_mapping.c_str());
    fprintf(fp, "%s[%u]_queue_mapping_smid_choices = %llu\n", gids_prefix,
            m_partition_id, m_gids_queue_mapping_smid_choices);
    fprintf(fp, "%s[%u]_queue_mapping_smid_fallbacks = %llu\n", gids_prefix,
            m_partition_id, m_gids_queue_mapping_smid_fallbacks);
    fprintf(fp, "%s[%u]_queue_requests_by_queue = %s\n", gids_prefix,
            m_partition_id,
            format_u64_csv(m_gids_queue_requests_by_queue).c_str());
    fprintf(fp, "%s[%u]_bam_cid_ticket_fetch_adds = %llu\n", gids_prefix,
            m_partition_id, m_gids_bam_cid_ticket_fetch_adds);
    fprintf(fp, "%s[%u]_bam_cid_state_fetch_ors = %llu\n", gids_prefix,
            m_partition_id, m_gids_bam_cid_state_fetch_ors);
    fprintf(fp, "%s[%u]_bam_cid_state_stores = %llu\n", gids_prefix,
            m_partition_id, m_gids_bam_cid_state_stores);
    fprintf(fp, "%s[%u]_bam_cq_pos_lock_acquires = %llu\n", gids_prefix,
            m_partition_id, m_gids_bam_cq_pos_lock_acquires);
    fprintf(fp, "%s[%u]_bam_cq_pos_lock_retries = %llu\n", gids_prefix,
            m_partition_id, m_gids_bam_cq_pos_lock_retries);
    fprintf(fp, "%s[%u]_bam_cq_pos_lock_backoff_cycles = %llu\n", gids_prefix,
            m_partition_id, m_gids_bam_cq_pos_lock_backoff_cycles);
    fprintf(fp, "%s[%u]_bam_cq_pos_lock_max_backoff_cycles = %llu\n",
            gids_prefix, m_partition_id,
            m_gids_bam_cq_pos_lock_max_backoff_cycles);
    fprintf(fp, "%s[%u]_bam_cq_pos_lock_hold_cycles = %llu\n", gids_prefix,
            m_partition_id, m_gids_bam_cq_pos_lock_hold_cycles);
    fprintf(fp, "%s[%u]_bam_cq_pos_lock_max_hold_cycles = %llu\n", gids_prefix,
            m_partition_id, m_gids_bam_cq_pos_lock_max_hold_cycles);
    fprintf(fp, "%s[%u]_bam_prp1_reads = %llu\n", gids_prefix,
            m_partition_id, m_gids_bam_prp1_reads);
    fprintf(fp, "%s[%u]_bam_prp2_reads = %llu\n", gids_prefix,
            m_partition_id, m_gids_bam_prp2_reads);
    fprintf(fp, "%s[%u]_bam_prp_table_read_bytes = %llu\n", gids_prefix,
            m_partition_id, m_gids_bam_prp_table_read_bytes);
    fprintf(fp, "%s[%u]_bam_nvm_cmd_headers = %llu\n", gids_prefix,
            m_partition_id, m_gids_bam_nvm_cmd_headers);
    fprintf(fp, "%s[%u]_bam_nvm_cmd_data_ptrs = %llu\n", gids_prefix,
            m_partition_id, m_gids_bam_nvm_cmd_data_ptrs);
    fprintf(fp, "%s[%u]_bam_nvm_cmd_rw_blks = %llu\n", gids_prefix,
            m_partition_id, m_gids_bam_nvm_cmd_rw_blks);
    fprintf(fp, "%s[%u]_bam_second_reads = %llu\n", gids_prefix,
            m_partition_id, m_gids_bam_io_consistency_second_reads);
    fprintf(fp, "%s[%u]_bam_pc_q_head_reads = %llu\n", gids_prefix,
            m_partition_id, m_gids_bam_pc_q_head_reads);
    fprintf(fp, "%s[%u]_bam_pc_q_head_writes = %llu\n", gids_prefix,
            m_partition_id, m_gids_bam_pc_q_head_writes);
    fprintf(fp, "%s[%u]_bam_pc_q_tail_fetch_adds = %llu\n", gids_prefix,
            m_partition_id, m_gids_bam_pc_q_tail_fetch_adds);
    fprintf(fp, "%s[%u]_bam_pc_q_lock_acquires = %llu\n", gids_prefix,
            m_partition_id, m_gids_bam_pc_q_lock_acquires);
    fprintf(fp, "%s[%u]_bam_extra_reads_updates = %llu\n", gids_prefix,
            m_partition_id, m_gids_bam_extra_reads_updates);
    fprintf(fp, "%s[%u]_logical_access_requests = %llu\n", gids_prefix,
            m_partition_id, m_gids_logical_access_requests);
    fprintf(fp, "%s[%u]_logical_access_ops = %llu\n", gids_prefix,
            m_partition_id, m_gids_logical_access_ops);
    fprintf(fp, "%s[%u]_logical_access_bytes = %llu\n", gids_prefix,
            m_partition_id, m_gids_logical_access_bytes);
    fprintf(fp, "%s[%u]_logical_access_service_cycles = %llu\n", gids_prefix,
            m_partition_id, m_gids_logical_access_service_cycles);
    fprintf(fp, "%s[%u]_logical_access_queue_delay_cycles = %llu\n",
            gids_prefix, m_partition_id,
            m_gids_logical_access_queue_delay_cycles);
    fprintf(fp, "%s[%u]_logical_access_max_queue_delay = %llu\n",
            gids_prefix, m_partition_id,
            m_gids_logical_access_max_queue_delay);
    fprintf(fp, "%s[%u]_hit_latency_cycles = %llu\n", gids_prefix,
            m_partition_id, m_gids_hit_latency_cycles);
    fprintf(fp, "%s[%u]_miss_issue_cycles = %llu\n", gids_prefix,
            m_partition_id, m_gids_miss_issue_cycles);
    fprintf(fp, "%s[%u]_sq_doorbells = %llu\n", gids_prefix, m_partition_id,
            m_gids_sq_doorbells);
    fprintf(fp, "%s[%u]_cq_doorbells = %llu\n", gids_prefix, m_partition_id,
            m_gids_cq_doorbells);
    fprintf(fp, "%s[%u]_sq_doorbell_cycles = %llu\n", gids_prefix,
            m_partition_id, m_gids_sq_doorbell_total_cycles);
    fprintf(fp, "%s[%u]_cq_doorbell_cycles = %llu\n", gids_prefix,
            m_partition_id, m_gids_cq_doorbell_total_cycles);
    fprintf(fp, "%s[%u]_cq_poll_attempts = %llu\n", gids_prefix,
            m_partition_id, m_gids_cq_poll_attempts);
    fprintf(fp, "%s[%u]_cq_poll_hits = %llu\n", gids_prefix,
            m_partition_id, m_gids_cq_poll_hits);
    fprintf(fp, "%s[%u]_cq_poll_misses = %llu\n", gids_prefix,
            m_partition_id, m_gids_cq_poll_misses);
    fprintf(fp, "%s[%u]_cq_poll_cycles = %llu\n", gids_prefix,
            m_partition_id, m_gids_cq_poll_total_cycles);
    fprintf(fp, "%s[%u]_cq_poll_wait_rounds = %llu\n", gids_prefix,
            m_partition_id, m_gids_cq_poll_wait_rounds);
    fprintf(fp, "%s[%u]_cq_poll_wait_cycles = %llu\n", gids_prefix,
            m_partition_id, m_gids_cq_poll_wait_cycles);
    fprintf(fp, "%s[%u]_cq_poll_wait_max_cycles = %llu\n", gids_prefix,
            m_partition_id, m_gids_cq_poll_wait_max_cycles);
    fprintf(fp, "%s[%u]_cq_poll_wait_scan_cycles = %llu\n", gids_prefix,
            m_partition_id, m_gids_cq_poll_wait_scan_cycles);
    fprintf(fp, "%s[%u]_cq_poll_wait_scan_visits = %llu\n", gids_prefix,
            m_partition_id, m_gids_cq_poll_wait_scan_visits);
    fprintf(fp, "%s[%u]_cq_poll_wait_native_sleep_events = %llu\n",
            gids_prefix, m_partition_id,
            m_gids_cq_poll_wait_native_sleep_events);
    fprintf(fp, "%s[%u]_poll_async_explicit_stages = %u\n", gids_prefix,
            m_partition_id, m_gids_poll_async_explicit_stages ? 1 : 0);
    fprintf(fp, "%s[%u]_poll_async_stage_scheduled = %s\n", gids_prefix,
            m_partition_id,
            format_u64_csv(m_gids_poll_async_stage_scheduled).c_str());
    fprintf(fp, "%s[%u]_poll_async_stage_completed = %s\n", gids_prefix,
            m_partition_id,
            format_u64_csv(m_gids_poll_async_stage_completed).c_str());
    fprintf(fp, "%s[%u]_poll_async_stage_ready_wakeups = %s\n", gids_prefix,
            m_partition_id,
            format_u64_csv(m_gids_poll_async_stage_ready_wakeups).c_str());
    fprintf(fp, "%s[%u]_control_capture_events_elided = %llu\n", gids_prefix,
            m_partition_id, m_gids_control_capture_events_elided);
    fprintf(fp, "%s[%u]_cq_release_pending = %zu\n", gids_prefix,
            m_partition_id, m_gids_cq_releases.size());
    fprintf(fp, "%s[%u]_cq_release_max_pending = %llu\n", gids_prefix,
            m_partition_id, m_gids_cq_release_max_pending);
    fprintf(fp, "%s[%u]_cq_release_events = %llu\n", gids_prefix,
            m_partition_id, m_gids_cq_release_events);
    fprintf(fp, "%s[%u]_cq_release_completions = %llu\n", gids_prefix,
            m_partition_id, m_gids_cq_release_completions);
    fprintf(fp, "%s[%u]_cq_release_scan_cycles = %llu\n", gids_prefix,
            m_partition_id, m_gids_cq_release_scan_cycles);
    fprintf(fp, "%s[%u]_cq_release_scan_visits = %llu\n", gids_prefix,
            m_partition_id, m_gids_cq_release_scan_visits);
    fprintf(fp, "%s[%u]_cq_release_future_skips = %llu\n", gids_prefix,
            m_partition_id, m_gids_cq_release_future_skips);
    fprintf(fp, "%s[%u]_cq_release_dependency_wait_events = %llu\n",
            gids_prefix, m_partition_id,
            m_gids_cq_release_dependency_wait_events);
    fprintf(fp, "%s[%u]_cq_release_dependency_wait_cycles = %llu\n",
            gids_prefix, m_partition_id,
            m_gids_cq_release_dependency_wait_cycles);
    fprintf(fp, "%s[%u]_cq_release_dependency_max_wait_cycles = %llu\n",
            gids_prefix, m_partition_id,
            m_gids_cq_release_dependency_max_wait_cycles);
    fprintf(fp, "%s[%u]_cq_release_dependency_blocked_kind = %s\n",
            gids_prefix, m_partition_id,
            format_u64_csv(m_gids_cq_release_dependency_blocked_kind).c_str());
    fprintf(fp,
            "%s[%u]_cq_release_dependency_blocked_not_ready_kind = %s\n",
            gids_prefix, m_partition_id,
            format_u64_csv(
                m_gids_cq_release_dependency_blocked_not_ready_kind).c_str());
    fprintf(fp, "%s[%u]_cq_release_dependency_blocked_future_kind = %s\n",
            gids_prefix, m_partition_id,
            format_u64_csv(
                m_gids_cq_release_dependency_blocked_future_kind).c_str());
    fprintf(fp, "%s[%u]_cq_scan_entries = %llu\n", gids_prefix,
            m_partition_id, m_gids_cq_scan_entries);
    fprintf(fp, "%s[%u]_cq_scan_rounds = %llu\n", gids_prefix,
            m_partition_id, m_gids_cq_scan_rounds);
    fprintf(fp, "%s[%u]_cq_phase_mismatches = %llu\n", gids_prefix,
            m_partition_id, m_gids_cq_phase_mismatches);
    fprintf(fp, "%s[%u]_sq_tail_wraps = %llu\n", gids_prefix,
            m_partition_id, m_gids_sq_tail_wraps);
    fprintf(fp, "%s[%u]_sq_head_wraps = %llu\n", gids_prefix,
            m_partition_id, m_gids_sq_head_wraps);
    fprintf(fp, "%s[%u]_cq_tail_wraps = %llu\n", gids_prefix,
            m_partition_id, m_gids_cq_tail_wraps);
    fprintf(fp, "%s[%u]_cq_head_wraps = %llu\n", gids_prefix,
            m_partition_id, m_gids_cq_head_wraps);
    fprintf(fp, "%s[%u]_sq_ticket_wait_cycles = %llu\n", gids_prefix,
            m_partition_id, m_gids_sq_ticket_wait_cycles);
    fprintf(fp, "%s[%u]_sq_ticket_turn_wait_events = %llu\n", gids_prefix,
            m_partition_id, m_gids_sq_ticket_turn_wait_events);
    fprintf(fp, "%s[%u]_sq_ticket_turn_wait_max_cycles = %llu\n",
            gids_prefix, m_partition_id,
            m_gids_sq_ticket_turn_wait_max_cycles);
    fprintf(fp, "%s[%u]_sq_hole_cycles = %llu\n", gids_prefix,
            m_partition_id, m_gids_sq_hole_cycles);
    fprintf(fp, "%s[%u]_sq_doorbell_batches = %llu\n", gids_prefix,
            m_partition_id, m_gids_sq_doorbell_batches);
    fprintf(fp, "%s[%u]_sq_doorbell_sqe_total = %llu\n", gids_prefix,
            m_partition_id, m_gids_sq_doorbell_sqe_total);
    fprintf(fp, "%s[%u]_sq_completion_holes = %llu\n", gids_prefix,
            m_partition_id, m_gids_sq_completion_holes);
    fprintf(fp, "%s[%u]_sq_out_of_order_completions = %llu\n", gids_prefix,
            m_partition_id, m_gids_sq_out_of_order_completions);
    fprintf(fp, "%s[%u]_sq_head_advance_total = %llu\n", gids_prefix,
            m_partition_id, m_gids_sq_head_advance_total);
    fprintf(fp, "%s[%u]_sq_head_target_raises = %llu\n", gids_prefix,
            m_partition_id, m_gids_sq_head_target_raises);
    fprintf(fp, "%s[%u]_polling_warp_reentries = %llu\n", gids_prefix,
            m_partition_id, m_gids_polling_warp_reentries);
    fprintf(fp, "%s[%u]_polling_warp_cycles = %llu\n", gids_prefix,
            m_partition_id, m_gids_polling_warp_cycles);
    fprintf(fp, "%s[%u]_waiting_warp_events = %llu\n", gids_prefix,
            m_partition_id, m_gids_waiting_warp_events);
    fprintf(fp, "%s[%u]_cid_allocations = %llu\n", gids_prefix,
            m_partition_id, m_gids_cid_allocations);
    fprintf(fp, "%s[%u]_cid_releases = %llu\n", gids_prefix,
            m_partition_id, m_gids_cid_releases);
    fprintf(fp, "%s[%u]_busy_wait_cycles = %llu\n", gids_prefix,
            m_partition_id, m_gids_busy_wait_cycles);
    fprintf(fp, "%s[%u]_fill_latency_cycles = %llu\n", gids_prefix,
            m_partition_id, m_gids_fill_latency_cycles);
    fprintf(fp, "%s[%u]_writeback_latency_cycles = %llu\n", gids_prefix,
            m_partition_id, m_gids_writeback_latency_cycles);
    fprintf(fp, "%s[%u]_stall_cycles = %llu\n", gids_prefix, m_partition_id,
            m_gids_stall_cycles);
    fprintf(fp, "%s[%u]_max_stall_cycles = %llu\n", gids_prefix,
            m_partition_id, m_gids_max_stall_cycles);
    fprintf(fp, "%s[%u]_storage_latency_samples = %llu\n", gids_prefix,
            m_partition_id, m_gids_storage_latency_samples);
    fprintf(fp, "%s[%u]_storage_latency_sum = %llu\n", gids_prefix,
            m_partition_id, m_gids_storage_latency_sum);
    fprintf(fp, "%s[%u]_storage_latency_max = %llu\n", gids_prefix,
            m_partition_id, m_gids_storage_latency_max);
    fprintf(fp, "%s[%u]_rate_limited_requests = %llu\n", gids_prefix,
            m_partition_id, m_gids_rate_limited_requests);
    fprintf(fp, "%s[%u]_rate_limit_delay_sum = %llu\n", gids_prefix,
            m_partition_id, m_gids_rate_limit_delay_sum);
    fprintf(fp, "%s[%u]_rate_limit_delay_max = %llu\n", gids_prefix,
            m_partition_id, m_gids_rate_limit_delay_max);
    fprintf(fp, "%s[%u]_storage_unit_ops = %llu\n", gids_prefix,
            m_partition_id, m_gids_storage_unit_ops);
    fprintf(fp, "%s[%u]_storage_sched_delay_cycles = %llu\n", gids_prefix,
            m_partition_id, m_gids_storage_sched_delay_cycles);
    fprintf(fp, "%s[%u]_storage_min_delay_cycles = %llu\n", gids_prefix,
            m_partition_id, m_gids_storage_min_delay_cycles);
    fprintf(fp, "%s[%u]_storage_queue_delay_cycles = %llu\n", gids_prefix,
            m_partition_id, m_gids_storage_queue_delay_cycles);
    fprintf(fp, "%s[%u]_storage_max_queue_delay = %llu\n", gids_prefix,
            m_partition_id, m_gids_storage_max_queue_delay);
    fprintf(fp, "%s[%u]_ssd_controller_full_waits = %llu\n", gids_prefix,
            m_partition_id, m_gids_ssd_controller_full_waits);
    fprintf(fp, "%s[%u]_ssd_controller_full_wait_cycles = %llu\n",
            gids_prefix, m_partition_id,
            m_gids_ssd_controller_full_wait_cycles);
    fprintf(fp, "%s[%u]_ssd_controller_full_wait_max_cycles = %llu\n",
            gids_prefix, m_partition_id,
            m_gids_ssd_controller_full_wait_max_cycles);
    if (m_partition_id == 0 && gids_storage_uses_per_device_model() &&
        g_gids_ssd_array) {
      g_gids_ssd_array->advance(now());
      const gids::ssd_array_stats &ssd_stats = g_gids_ssd_array->stats();
      fprintf(fp, "%s_ssd_array_submit_attempts = %llu\n", gids_prefix,
              static_cast<unsigned long long>(ssd_stats.submit_attempts));
      fprintf(fp, "%s_ssd_array_accepted = %llu\n", gids_prefix,
              static_cast<unsigned long long>(ssd_stats.accepted));
      fprintf(fp, "%s_ssd_array_completed = %llu\n", gids_prefix,
              static_cast<unsigned long long>(ssd_stats.completed));
      fprintf(fp, "%s_ssd_array_inflight = %llu\n", gids_prefix,
              static_cast<unsigned long long>(ssd_stats.inflight_current));
      fprintf(fp, "%s_ssd_array_max_inflight = %llu\n", gids_prefix,
              static_cast<unsigned long long>(ssd_stats.inflight_max));
      fprintf(fp, "%s_ssd_array_invalid_queue = %llu\n", gids_prefix,
              static_cast<unsigned long long>(
                  ssd_stats.rejected_invalid_queue));
      fprintf(fp, "%s_ssd_array_nonmonotonic = %llu\n", gids_prefix,
              static_cast<unsigned long long>(
                  ssd_stats.rejected_nonmonotonic_dispatch));
      fprintf(fp, "%s_ssd_array_controller_full = %llu\n", gids_prefix,
              static_cast<unsigned long long>(
                  ssd_stats.rejected_controller_queue_full));
      for (size_t device_index = 0;
           device_index < ssd_stats.devices.size(); ++device_index) {
        const gids::ssd_device_stats &device =
            ssd_stats.devices[device_index];
        fprintf(fp, "%s_ssd[%u]_accepted = %llu\n", gids_prefix,
                device.device_id,
                static_cast<unsigned long long>(device.accepted));
        fprintf(fp, "%s_ssd[%u]_completed = %llu\n", gids_prefix,
                device.device_id,
                static_cast<unsigned long long>(device.completed));
        fprintf(fp, "%s_ssd[%u]_reads = %llu\n", gids_prefix,
                device.device_id,
                static_cast<unsigned long long>(device.reads));
        fprintf(fp, "%s_ssd[%u]_writes = %llu\n", gids_prefix,
                device.device_id,
                static_cast<unsigned long long>(device.writes));
        fprintf(fp, "%s_ssd[%u]_read_bytes = %llu\n", gids_prefix,
                device.device_id,
                static_cast<unsigned long long>(device.bytes_read));
        fprintf(fp, "%s_ssd[%u]_write_bytes = %llu\n", gids_prefix,
                device.device_id,
                static_cast<unsigned long long>(device.bytes_written));
        fprintf(fp, "%s_ssd[%u]_max_inflight = %llu\n", gids_prefix,
                device.device_id,
                static_cast<unsigned long long>(device.inflight_max));
        fprintf(fp, "%s_ssd[%u]_queue_delay_cycles = %llu\n", gids_prefix,
                device.device_id,
                static_cast<unsigned long long>(device.queue_delay_cycles));
        fprintf(fp, "%s_ssd[%u]_queue_delay_max = %llu\n", gids_prefix,
                device.device_id,
                static_cast<unsigned long long>(device.queue_delay_max));
        fprintf(fp, "%s_ssd[%u]_tail_samples = %llu\n", gids_prefix,
                device.device_id,
                static_cast<unsigned long long>(device.tail_samples));
        fprintf(fp, "%s_ssd[%u]_iops_limited = %llu\n", gids_prefix,
                device.device_id,
                static_cast<unsigned long long>(
                    device.iops_limited_requests));
        fprintf(fp, "%s_ssd[%u]_bandwidth_limited = %llu\n", gids_prefix,
                device.device_id,
                static_cast<unsigned long long>(
                    device.bandwidth_limited_requests));
        fprintf(fp, "%s_ssd[%u]_shared_iops_limited = %llu\n", gids_prefix,
                device.device_id,
                static_cast<unsigned long long>(
                    device.shared_iops_limited_requests));
        fprintf(fp, "%s_ssd[%u]_direction_iops_limited = %llu\n",
                gids_prefix, device.device_id,
                static_cast<unsigned long long>(
                    device.direction_iops_limited_requests));
        fprintf(fp, "%s_ssd[%u]_shared_bandwidth_limited = %llu\n",
                gids_prefix, device.device_id,
                static_cast<unsigned long long>(
                    device.shared_bandwidth_limited_requests));
        fprintf(fp, "%s_ssd[%u]_direction_bandwidth_limited = %llu\n",
                gids_prefix, device.device_id,
                static_cast<unsigned long long>(
                    device.direction_bandwidth_limited_requests));
      }
    }
    fprintf(fp, "%s[%u]_swarmio_unit_ops = %llu\n", gids_prefix,
            m_partition_id, m_gids_swarmio_unit_ops);
    fprintf(fp, "%s[%u]_swarmio_sched_delay_cycles = %llu\n", gids_prefix,
            m_partition_id, m_gids_swarmio_sched_delay_cycles);
    fprintf(fp, "%s[%u]_swarmio_min_delay_cycles = %llu\n", gids_prefix,
            m_partition_id, m_gids_swarmio_min_delay_cycles);
    fprintf(fp, "%s[%u]_swarmio_queue_delay_cycles = %llu\n", gids_prefix,
            m_partition_id, m_gids_swarmio_queue_delay_cycles);
    fprintf(fp, "%s[%u]_swarmio_max_queue_delay = %llu\n", gids_prefix,
            m_partition_id, m_gids_swarmio_max_queue_delay);
    fprintf(fp, "%s[%u]_swarmio_service_dispatches = %llu\n", gids_prefix,
            m_partition_id, m_gids_swarmio_service_unit_dispatches);
    fprintf(fp, "%s[%u]_swarmio_worker_queue_full = %llu\n", gids_prefix,
            m_partition_id, m_gids_swarmio_worker_queue_full);
    fprintf(fp, "%s[%u]_swarmio_worker_queue_max = %llu\n", gids_prefix,
            m_partition_id, m_gids_swarmio_worker_queue_max);
    fprintf(fp, "%s[%u]_swarmio_commit_queue_full = %llu\n", gids_prefix,
            m_partition_id, m_gids_swarmio_commit_queue_full);
    fprintf(fp, "%s[%u]_swarmio_commit_queue_max = %llu\n", gids_prefix,
            m_partition_id, m_gids_swarmio_commit_queue_max);
    fprintf(fp, "%s[%u]_swarmio_commit_queue_wait_events = %llu\n",
            gids_prefix, m_partition_id,
            m_gids_swarmio_commit_queue_wait_events);
    fprintf(fp, "%s[%u]_swarmio_commit_queue_wait_cycles = %llu\n",
            gids_prefix, m_partition_id,
            m_gids_swarmio_commit_queue_wait_cycles);
    fprintf(fp, "%s[%u]_swarmio_commit_queue_wait_max_cycles = %llu\n",
            gids_prefix, m_partition_id,
            m_gids_swarmio_commit_queue_wait_max_cycles);
    fprintf(fp, "%s[%u]_swarmio_dispatch_fetches = %llu\n", gids_prefix,
            m_partition_id, m_gids_swarmio_dispatch_fetches);
    fprintf(fp, "%s[%u]_swarmio_dispatch_sqe_fetched = %llu\n",
            gids_prefix, m_partition_id, m_gids_swarmio_dispatch_sqe_fetched);
    fprintf(fp, "%s[%u]_swarmio_dispatch_fetch_bytes = %llu\n",
            gids_prefix, m_partition_id, m_gids_swarmio_dispatch_fetch_bytes);
    fprintf(fp, "%s[%u]_swarmio_dispatch_max_batch = %llu\n", gids_prefix,
            m_partition_id, m_gids_swarmio_dispatch_max_batch);
    fprintf(fp, "%s[%u]_swarmio_worker_dma_requests = %llu\n", gids_prefix,
            m_partition_id, m_gids_swarmio_worker_dma_requests);
    fprintf(fp, "%s[%u]_swarmio_worker_dma_descs = %llu\n", gids_prefix,
            m_partition_id, m_gids_swarmio_worker_dma_descs);
    fprintf(fp, "%s[%u]_swarmio_worker_dma_batches = %llu\n", gids_prefix,
            m_partition_id, m_gids_swarmio_worker_dma_batches);
    fprintf(fp, "%s[%u]_swarmio_worker_dma_queue_delay_cycles = %llu\n",
            gids_prefix, m_partition_id,
            m_gids_swarmio_worker_dma_queue_delay_cycles);
    fprintf(fp, "%s[%u]_swarmio_worker_dma_max_queue_delay = %llu\n",
            gids_prefix, m_partition_id,
            m_gids_swarmio_worker_dma_max_queue_delay);
    fprintf(fp, "%s[%u]_swarmio_commit_enqueues = %llu\n", gids_prefix,
            m_partition_id, m_gids_swarmio_commit_enqueues);
    fprintf(fp, "%s[%u]_swarmio_commit_completions = %llu\n", gids_prefix,
            m_partition_id, m_gids_swarmio_commit_completions);
    fprintf(fp, "%s[%u]_swarmio_commit_queue_delay_cycles = %llu\n",
            gids_prefix, m_partition_id,
            m_gids_swarmio_commit_queue_delay_cycles);
    fprintf(fp, "%s[%u]_swarmio_commit_max_queue_delay = %llu\n",
            gids_prefix, m_partition_id,
            m_gids_swarmio_commit_max_queue_delay);
    fprintf(fp, "%s[%u]_max_inflight_storage = %llu\n", gids_prefix,
            m_partition_id, m_gids_max_inflight_storage);
    fprintf(fp, "%s[%u]_max_waiters_per_page = %llu\n", gids_prefix,
            m_partition_id, m_gids_max_waiters_per_page);
  }
}

void gids_backend_t::visualize() const {}

void gids_backend_t::visualizer_print(gzFile visualizer_file) const {
  (void)visualizer_file;
}

void gids_backend_t::set_dram_power_stats(
    unsigned &cmd, unsigned &activity, unsigned &nop, unsigned &act,
    unsigned &pre, unsigned &rd, unsigned &wr, unsigned &wr_WB,
    unsigned &req) const {
  cmd = 0;
  activity = 0;
  nop = 0;
  act = 0;
  pre = 0;
  rd = static_cast<unsigned>(m_num_reads);
  wr = static_cast<unsigned>(m_num_writes);
  wr_WB = static_cast<unsigned>(m_num_writebacks);
  req = static_cast<unsigned>(m_num_pushes);
}
