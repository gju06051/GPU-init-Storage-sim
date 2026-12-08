#include <cuda_runtime.h>
#include <gids/storage.hpp>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <vector>

#include "gids_sim_alloc.hpp"

namespace {

constexpr std::size_t kDefaultRecordBytes = 512;
constexpr std::uint32_t kAccessRead = 0;
constexpr std::uint32_t kAccessWrite = 1;
constexpr std::uint32_t kAccessMixed = 2;
constexpr std::uint32_t kProducerBounded = 0;
constexpr std::uint32_t kProducerPersistent = 1;
constexpr std::uint32_t kProducerPersistentBurst = 2;
constexpr std::uint32_t kQueueMapRoundRobin = 0;
constexpr std::uint32_t kQueueMapPerSsd = 1;
constexpr std::uint32_t kDataMapReplicated = 0;
constexpr std::uint32_t kDataMapStriped = 1;
constexpr std::uint32_t kWritePatternRatio = 0;
constexpr std::uint32_t kWritePatternBurst = 1;
constexpr std::uint32_t kAllocGids = 0;
constexpr std::uint32_t kAllocNative = 1;
constexpr std::uint32_t kAllocApi = 2;
constexpr std::uint32_t kDefaultBurstLoads = 4;
constexpr std::uint32_t kMaxBurstLoads = 32;

std::uint64_t mix64(std::uint64_t x) {
  x += 0x9e3779b97f4a7c15ull;
  x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ull;
  x = (x ^ (x >> 27)) * 0x94d049bb133111ebull;
  return x ^ (x >> 31);
}

__global__ void scada_random_access_kernel(std::uint64_t *storage,
                                           std::uint32_t *page_indices,
                                           std::uint64_t *sink,
                                           std::uint32_t words_per_record,
                                           std::uint32_t total_threads,
                                           std::uint32_t reads_per_thread,
                                           std::uint32_t access_mode,
                                           std::uint32_t producer_mode,
                                           std::uint32_t partition_spread,
                                           std::uint32_t mixed_write_percent,
                                           std::uint32_t write_pattern,
                                           std::uint32_t burst_loads,
                                           std::uint32_t compute_iterations) {
  std::uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
  if (tid >= total_threads) return;

  std::uint64_t local = 0;
  std::uint32_t base = tid * reads_per_thread;
  if (producer_mode == kProducerPersistentBurst &&
      access_mode == kAccessRead) {
    std::uint32_t effective_burst_loads = burst_loads;
    if (effective_burst_loads == 0) effective_burst_loads = 1;
    if (effective_burst_loads > kMaxBurstLoads) {
      effective_burst_loads = kMaxBurstLoads;
    }
    for (std::uint32_t access = 0; access < reads_per_thread;
         access += effective_burst_loads) {
      std::uint32_t request_id[kMaxBurstLoads] = {};
      std::uint32_t page[kMaxBurstLoads] = {};
      std::uint32_t word[kMaxBurstLoads] = {};
      std::uint64_t value[kMaxBurstLoads] = {};
      bool active[kMaxBurstLoads] = {};

#pragma unroll
      for (std::uint32_t lane = 0; lane < kMaxBurstLoads; ++lane) {
        if (lane >= effective_burst_loads) continue;
        std::uint32_t current = access + lane;
        active[lane] = current < reads_per_thread;
        if (!active[lane]) continue;
        request_id[lane] = current * total_threads + tid;
        page[lane] = page_indices[request_id[lane]];
        if (partition_spread != 0 && words_per_record > 1) {
          word[lane] =
              (request_id[lane] * 33u + (request_id[lane] >> 3)) %
              words_per_record;
        }
        std::uint64_t *record =
            storage + static_cast<std::size_t>(page[lane]) * words_per_record;
        value[lane] = record[word[lane]];
      }

#pragma unroll
      for (std::uint32_t lane = 0; lane < kMaxBurstLoads; ++lane) {
        if (lane >= effective_burst_loads) continue;
        if (!active[lane]) continue;
        local ^= value[lane] + page[lane] + request_id[lane] + word[lane];
      }
    }
    sink[tid] = local;
    return;
  }

  for (std::uint32_t access = 0; access < reads_per_thread; ++access) {
    std::uint32_t request_id =
        (producer_mode == kProducerPersistent ||
         producer_mode == kProducerPersistentBurst)
            ? access * total_threads + tid
            : base + access;
    std::uint32_t page = page_indices[request_id];
    std::uint64_t *record =
        storage + static_cast<std::size_t>(page) * words_per_record;
    bool mixed_write = false;
    if (access_mode == kAccessMixed) {
      std::uint32_t percentile =
          write_pattern == kWritePatternBurst
              ? ((request_id / 32u) % 100u)
              : (request_id % 100u);
      mixed_write = percentile < mixed_write_percent;
    }
    bool do_write = access_mode == kAccessWrite || mixed_write;
    std::uint32_t word = 0;
    if (partition_spread != 0 && words_per_record > 1) {
      word = (request_id * 33u + (request_id >> 3)) % words_per_record;
    }

    // One touch per record is enough for the simulator to model a
    // storage-backed page fill/writeback when GIDS_CACHE_PAGE_SIZE equals the
    // record size. The write path intentionally mutates the storage-backed
    // array so BaM-like dirty page eviction and writeback are visible.
    if (do_write) {
      std::uint64_t value =
          local ^ (static_cast<std::uint64_t>(page) << 32) ^ request_id;
      record[word] = value;
      local ^= value + record[word];
    } else {
      // A volatile load plus the empty value constraint fixes the request
      // before the independent arithmetic in program order.  The arithmetic
      // does not consume the load result, so the scheduler may issue it while
      // the GIDS destination register is outstanding; the final XOR is the
      // explicit dependency point.
      volatile std::uint64_t *volatile_record = record + word;
      std::uint64_t loaded = *volatile_record;
      asm volatile("" : "+l"(loaded));
      std::uint64_t independent =
          (static_cast<std::uint64_t>(tid) << 32) ^ request_id ^ page;
      for (std::uint32_t step = 0; step < compute_iterations; ++step) {
        independent ^= independent >> 13;
        independent *= 0x9e3779b97f4a7c15ull;
        independent += static_cast<std::uint64_t>(step) + 0x85ebca6bull;
      }
      local ^= loaded + page + request_id + word + independent;
    }
  }
  sink[tid] = local;
}

// Explicit API companion to the frozen legacy kernel above. Only the storage
// operand is a typed handle; request indices and output remain ordinary CUDA
// pointers. The request ordering and independent-compute dependency match the
// corresponding legacy read paths, but this is a new kernel/code identity.
__global__ void scada_storage_api_read_kernel(
    gids::storage_view<std::uint64_t> storage,
    const std::uint32_t *page_indices, std::uint64_t *sink,
    std::uint32_t words_per_record, std::uint32_t total_threads,
    std::uint32_t reads_per_thread, std::uint32_t producer_mode,
    std::uint32_t partition_spread, std::uint32_t burst_loads,
    std::uint32_t compute_iterations) {
  std::uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
  if (tid >= total_threads) return;
  std::uint64_t local = 0;
  const std::uint32_t base = tid * reads_per_thread;
  if (producer_mode == kProducerPersistentBurst) {
    std::uint32_t effective_burst_loads = burst_loads;
    if (effective_burst_loads == 0) effective_burst_loads = 1;
    if (effective_burst_loads > kMaxBurstLoads)
      effective_burst_loads = kMaxBurstLoads;
    for (std::uint32_t access = 0; access < reads_per_thread;
         access += effective_burst_loads) {
      std::uint32_t request_id[kMaxBurstLoads] = {};
      std::uint32_t page[kMaxBurstLoads] = {};
      std::uint32_t word[kMaxBurstLoads] = {};
      std::uint64_t value[kMaxBurstLoads] = {};
      bool active[kMaxBurstLoads] = {};
#pragma unroll
      for (std::uint32_t lane = 0; lane < kMaxBurstLoads; ++lane) {
        if (lane >= effective_burst_loads) continue;
        std::uint32_t current = access + lane;
        active[lane] = current < reads_per_thread;
        if (!active[lane]) continue;
        request_id[lane] = current * total_threads + tid;
        page[lane] = page_indices[request_id[lane]];
        if (partition_spread != 0 && words_per_record > 1)
          word[lane] = (request_id[lane] * 33u + (request_id[lane] >> 3)) %
                       words_per_record;
        value[lane] = storage.read(
            static_cast<std::size_t>(page[lane]) * words_per_record + word[lane]);
      }
#pragma unroll
      for (std::uint32_t lane = 0; lane < kMaxBurstLoads; ++lane) {
        if (lane >= effective_burst_loads || !active[lane]) continue;
        local ^= value[lane] + page[lane] + request_id[lane] + word[lane];
      }
    }
    sink[tid] = local;
    return;
  }
  for (std::uint32_t access = 0; access < reads_per_thread; ++access) {
    std::uint32_t request_id = producer_mode == kProducerPersistent
                                  ? access * total_threads + tid
                                  : base + access;
    std::uint32_t page = page_indices[request_id];
    std::uint32_t word = 0;
    if (partition_spread != 0 && words_per_record > 1)
      word = (request_id * 33u + (request_id >> 3)) % words_per_record;
    std::uint64_t loaded = storage.read(
        static_cast<std::size_t>(page) * words_per_record + word);
    asm volatile("" : "+l"(loaded));
    std::uint64_t independent =
        (static_cast<std::uint64_t>(tid) << 32) ^ request_id ^ page;
    for (std::uint32_t step = 0; step < compute_iterations; ++step) {
      independent ^= independent >> 13;
      independent *= 0x9e3779b97f4a7c15ull;
      independent += static_cast<std::uint64_t>(step) + 0x85ebca6bull;
    }
    local ^= loaded + page + request_id + word + independent;
  }
  sink[tid] = local;
}

bool arg_eq(const char *a, const char *b) { return std::strcmp(a, b) == 0; }

std::uint64_t parse_u64_arg(int argc, char **argv, const char *name,
                            std::uint64_t value) {
  for (int i = 1; i + 1 < argc; ++i) {
    if (arg_eq(argv[i], name)) {
      return static_cast<std::uint64_t>(std::strtoull(argv[i + 1], nullptr, 0));
    }
  }
  return value;
}

std::uint32_t parse_u32_arg(int argc, char **argv, const char *name,
                            std::uint32_t value) {
  return static_cast<std::uint32_t>(parse_u64_arg(argc, argv, name, value));
}

const char *parse_str_arg(int argc, char **argv, const char *name,
                          const char *value) {
  for (int i = 1; i + 1 < argc; ++i) {
    if (arg_eq(argv[i], name)) return argv[i + 1];
  }
  return value;
}

const char *env_str(const char *name, const char *value) {
  const char *text = std::getenv(name);
  if (text == nullptr || text[0] == '\0') return value;
  return text;
}

std::uint64_t env_u64(const char *name, std::uint64_t value) {
  const char *text = std::getenv(name);
  if (text == nullptr || text[0] == '\0') return value;
  return static_cast<std::uint64_t>(std::strtoull(text, nullptr, 0));
}

std::uint32_t env_u32(const char *name, std::uint32_t value) {
  return static_cast<std::uint32_t>(env_u64(name, value));
}

bool check_cuda(cudaError_t err, const char *where) {
  if (err == cudaSuccess) return true;
  std::fprintf(stderr, "%s failed: %s\n", where, cudaGetErrorString(err));
  return false;
}

bool parse_access_mode(const char *text, std::uint32_t *mode) {
  if (std::strcmp(text, "read") == 0) {
    *mode = kAccessRead;
    return true;
  }
  if (std::strcmp(text, "write") == 0) {
    *mode = kAccessWrite;
    return true;
  }
  if (std::strcmp(text, "mixed") == 0) {
    *mode = kAccessMixed;
    return true;
  }
  return false;
}

bool parse_producer_mode(const char *text, std::uint32_t *mode) {
  if (std::strcmp(text, "bounded") == 0) {
    *mode = kProducerBounded;
    return true;
  }
  if (std::strcmp(text, "persistent") == 0) {
    *mode = kProducerPersistent;
    return true;
  }
  if (std::strcmp(text, "persistent_burst") == 0 ||
      std::strcmp(text, "persistent-burst") == 0) {
    *mode = kProducerPersistentBurst;
    return true;
  }
  return false;
}

bool parse_queue_mapping(const char *text, std::uint32_t *mode) {
  if (std::strcmp(text, "round_robin") == 0 ||
      std::strcmp(text, "round-robin") == 0) {
    *mode = kQueueMapRoundRobin;
    return true;
  }
  if (std::strcmp(text, "per_ssd") == 0 ||
      std::strcmp(text, "per-ssd") == 0) {
    *mode = kQueueMapPerSsd;
    return true;
  }
  return false;
}

bool parse_data_mapping(const char *text, std::uint32_t *mode) {
  if (std::strcmp(text, "replicated") == 0) {
    *mode = kDataMapReplicated;
    return true;
  }
  if (std::strcmp(text, "striped") == 0) {
    *mode = kDataMapStriped;
    return true;
  }
  return false;
}

bool parse_write_pattern(const char *text, std::uint32_t *mode) {
  if (std::strcmp(text, "ratio") == 0 ||
      std::strcmp(text, "alternating") == 0) {
    *mode = kWritePatternRatio;
    return true;
  }
  if (std::strcmp(text, "burst") == 0) {
    *mode = kWritePatternBurst;
    return true;
  }
  return false;
}

bool parse_alloc_mode(const char *text, std::uint32_t *mode) {
  if (std::strcmp(text, "api") == 0) {
    *mode = kAllocApi;
    return true;
  }
  if (std::strcmp(text, "gids") == 0 ||
      std::strcmp(text, "storage") == 0 ||
      std::strcmp(text, "storage_backed") == 0 ||
      std::strcmp(text, "storage-backed") == 0) {
    *mode = kAllocGids;
    return true;
  }
  if (std::strcmp(text, "native") == 0 ||
      std::strcmp(text, "cuda") == 0 ||
      std::strcmp(text, "hbm") == 0) {
    *mode = kAllocNative;
    return true;
  }
  return false;
}

bool parse_on_off(const char *text, bool *value) {
  if (std::strcmp(text, "on") == 0 || std::strcmp(text, "true") == 0 ||
      std::strcmp(text, "1") == 0) {
    *value = true;
    return true;
  }
  if (std::strcmp(text, "off") == 0 || std::strcmp(text, "false") == 0 ||
      std::strcmp(text, "0") == 0) {
    *value = false;
    return true;
  }
  return false;
}

const char *producer_mode_name(std::uint32_t mode) {
  switch (mode) {
    case kProducerBounded:
      return "bounded";
    case kProducerPersistent:
      return "persistent";
    case kProducerPersistentBurst:
      return "persistent_burst";
    default:
      return "unknown";
  }
}

const char *queue_mapping_name(std::uint32_t mode) {
  switch (mode) {
    case kQueueMapRoundRobin:
      return "round_robin";
    case kQueueMapPerSsd:
      return "per_ssd";
    default:
      return "unknown";
  }
}

const char *data_mapping_name(std::uint32_t mode) {
  switch (mode) {
    case kDataMapReplicated:
      return "replicated";
    case kDataMapStriped:
      return "striped";
    default:
      return "unknown";
  }
}

const char *write_pattern_name(std::uint32_t mode) {
  switch (mode) {
    case kWritePatternRatio:
      return "ratio";
    case kWritePatternBurst:
      return "burst";
    default:
      return "unknown";
  }
}

const char *alloc_mode_name(std::uint32_t mode) {
  switch (mode) {
    case kAllocApi:
      return "api";
    case kAllocGids:
      return "gids";
    case kAllocNative:
      return "native";
    default:
      return "unknown";
  }
}

const char *access_mode_name(std::uint32_t mode) {
  switch (mode) {
    case kAccessRead:
      return "read";
    case kAccessWrite:
      return "write";
    case kAccessMixed:
      return "mixed";
    default:
      return "unknown";
  }
}

std::uint64_t choose_stride(std::uint64_t pages) {
  if (pages <= 2) return 1;
  std::uint64_t stride = pages / 2 + 1;
  if ((stride & 1ull) == 0) ++stride;
  while (stride < pages) {
    std::uint64_t a = stride;
    std::uint64_t b = pages;
    while (b != 0) {
      std::uint64_t t = a % b;
      a = b;
      b = t;
    }
    if (a == 1) return stride;
    stride += 2;
  }
  return 1;
}

}  // namespace

int main(int argc, char **argv) {
  std::uint64_t total_threads =
      env_u64("GIDS_SCADA_THREADS", 512);
  std::uint32_t reads_per_thread =
      env_u32("GIDS_SCADA_READS_PER_THREAD", 8);
  std::uint32_t passes = env_u32("GIDS_SCADA_PASSES", 1);
  std::uint32_t active_ssds = env_u32("GIDS_SCADA_ACTIVE_SSDS", 1);
  std::uint32_t queue_pairs = env_u32("GIDS_SCADA_QUEUE_PAIRS", 8);
  std::uint32_t queue_pairs_per_ssd =
      env_u32("GIDS_SCADA_QUEUE_PAIRS_PER_SSD", 0);
  std::uint64_t record_bytes =
      env_u64("GIDS_SCADA_RECORD_BYTES", kDefaultRecordBytes);
  std::uint64_t locality_pages =
      env_u64("GIDS_SCADA_LOCALITY_PAGES", 8192);
  std::uint32_t block_size = env_u32("GIDS_SCADA_BLOCK_SIZE", 256);
  std::uint64_t seed = env_u64("GIDS_SCADA_SEED", 1);
  std::uint32_t burst_loads =
      env_u32("GIDS_SCADA_BURST_LOADS", kDefaultBurstLoads);
  std::uint32_t compute_iterations =
      env_u32("GIDS_SCADA_COMPUTE_ITERATIONS", 0);
  std::uint32_t mixed_write_percent =
      env_u32("GIDS_SCADA_MIXED_WRITE_PERCENT", 50);
  const char *access_mode_text = env_str("GIDS_SCADA_MODE", "read");
  const char *producer_mode_text =
      env_str("GIDS_SCADA_PRODUCER_MODE", "bounded");
  const char *queue_mapping_text =
      env_str("GIDS_SCADA_QUEUE_MAPPING", "round_robin");
  const char *data_mapping_text =
      env_str("GIDS_SCADA_DATA_MAPPING", "replicated");
  const char *write_pattern_text =
      env_str("GIDS_SCADA_WRITE_PATTERN", "ratio");
  const char *partition_spread_text =
      env_str("GIDS_SCADA_PARTITION_SPREAD", "on");
  const bool explicit_api_mode =
      std::strcmp(env_str("GIDS_STORAGE_API_MODE", "legacy"), "explicit") == 0;
  const char *alloc_mode_text =
      env_str("GIDS_SCADA_ALLOC_MODE", explicit_api_mode ? "api" : "gids");

  total_threads = parse_u64_arg(argc, argv, "--threads", total_threads);
  reads_per_thread =
      parse_u32_arg(argc, argv, "--reads-per-thread", reads_per_thread);
  passes = parse_u32_arg(argc, argv, "--passes", passes);
  active_ssds = parse_u32_arg(argc, argv, "--active-ssds", active_ssds);
  queue_pairs = parse_u32_arg(argc, argv, "--queue-pairs", queue_pairs);
  queue_pairs = parse_u32_arg(argc, argv, "--qps", queue_pairs);
  queue_pairs_per_ssd =
      parse_u32_arg(argc, argv, "--queue-pairs-per-ssd", queue_pairs_per_ssd);
  record_bytes = parse_u64_arg(argc, argv, "--record-bytes", record_bytes);
  locality_pages = parse_u64_arg(argc, argv, "--locality-pages", locality_pages);
  block_size = parse_u32_arg(argc, argv, "--block-size", block_size);
  seed = parse_u64_arg(argc, argv, "--seed", seed);
  burst_loads = parse_u32_arg(argc, argv, "--burst-loads", burst_loads);
  compute_iterations = parse_u32_arg(
      argc, argv, "--compute-iterations", compute_iterations);
  mixed_write_percent = parse_u32_arg(argc, argv, "--mixed-write-percent",
                                      mixed_write_percent);
  access_mode_text =
      parse_str_arg(argc, argv, "--mode", access_mode_text);
  producer_mode_text = parse_str_arg(argc, argv, "--producer-mode",
                                     producer_mode_text);
  queue_mapping_text = parse_str_arg(argc, argv, "--queue-mapping",
                                     queue_mapping_text);
  data_mapping_text = parse_str_arg(argc, argv, "--data-mapping",
                                    data_mapping_text);
  write_pattern_text = parse_str_arg(argc, argv, "--write-pattern",
                                     write_pattern_text);
  partition_spread_text = parse_str_arg(argc, argv, "--partition-spread",
                                        partition_spread_text);
  alloc_mode_text = parse_str_arg(argc, argv, "--alloc-mode",
                                  alloc_mode_text);

  std::uint32_t access_mode = kAccessRead;
  bool valid_access_mode = parse_access_mode(access_mode_text, &access_mode);
  std::uint32_t producer_mode = kProducerBounded;
  bool valid_producer_mode =
      parse_producer_mode(producer_mode_text, &producer_mode);
  std::uint32_t queue_mapping = kQueueMapRoundRobin;
  bool valid_queue_mapping =
      parse_queue_mapping(queue_mapping_text, &queue_mapping);
  std::uint32_t data_mapping = kDataMapReplicated;
  bool valid_data_mapping = parse_data_mapping(data_mapping_text, &data_mapping);
  std::uint32_t write_pattern = kWritePatternRatio;
  bool valid_write_pattern =
      parse_write_pattern(write_pattern_text, &write_pattern);
  std::uint32_t alloc_mode = kAllocGids;
  bool valid_alloc_mode = parse_alloc_mode(alloc_mode_text, &alloc_mode);
  bool partition_spread = true;
  bool valid_partition_spread =
      parse_on_off(partition_spread_text, &partition_spread);

  if (total_threads == 0 || reads_per_thread == 0 || passes == 0 ||
      active_ssds == 0 || queue_pairs == 0 ||
      record_bytes < sizeof(std::uint64_t) ||
      (record_bytes % sizeof(std::uint64_t)) != 0 || locality_pages == 0 ||
      block_size == 0 || burst_loads == 0 || burst_loads > kMaxBurstLoads ||
      mixed_write_percent > 100 || !valid_access_mode || !valid_producer_mode ||
      !valid_queue_mapping || !valid_data_mapping || !valid_write_pattern ||
      !valid_alloc_mode || !valid_partition_spread) {
    std::fprintf(
        stderr,
        "usage: gids_scada_random_read_proxy [--threads N] "
        "[--reads-per-thread N] [--passes N] "
        "[--active-ssds N] [--queue-pairs N|--qps N] "
        "[--queue-pairs-per-ssd N] "
        "[--record-bytes 512] [--locality-pages N] [--block-size N] "
        "[--seed N] [--burst-loads 1..32] [--compute-iterations N] "
        "[--mode read|write|mixed] "
        "[--producer-mode bounded|persistent|persistent_burst] "
        "[--queue-mapping round_robin|per_ssd] "
        "[--data-mapping replicated|striped] "
        "[--mixed-write-percent 0..100] [--write-pattern ratio|burst] "
        "[--partition-spread on|off] [--alloc-mode gids|native|api]\n");
    return 2;
  }
  if (alloc_mode == kAllocApi && access_mode != kAccessRead) {
    std::fprintf(stderr, "SCADA typed storage API supports read mode only; "
                         "write and mixed modes are not implemented\n");
    return 2;
  }
  if (explicit_api_mode && alloc_mode == kAllocGids) {
    std::fprintf(stderr, "GIDS_STORAGE_API_MODE=explicit requires --alloc-mode "
                         "api for storage or native for ordinary CUDA memory\n");
    return 2;
  }
  if (alloc_mode == kAllocApi) {
    const std::uint64_t max_index = std::numeric_limits<std::uint32_t>::max();
    const std::uint64_t max_bytes = std::numeric_limits<std::size_t>::max();
    // Validate before multiplying the new typed path's request/allocation
    // dimensions. Keep the historical legacy shape validation below intact.
    if (total_threads > max_index ||
        reads_per_thread > max_index / total_threads ||
        locality_pages > max_index / active_ssds ||
        record_bytes / sizeof(std::uint64_t) > max_index ||
        locality_pages * active_ssds > max_bytes / record_bytes) {
      std::fprintf(stderr, "SCADA typed storage dimensions exceed supported "
                           "32-bit request indices or allocation size\n");
      return 2;
    }
  }

  if (queue_pairs_per_ssd == 0) {
    queue_pairs_per_ssd =
        queue_mapping == kQueueMapPerSsd
            ? (queue_pairs + active_ssds - 1) / active_ssds
            : queue_pairs;
  }
  std::uint32_t total_queue_pairs =
      queue_mapping == kQueueMapPerSsd ? queue_pairs_per_ssd * active_ssds
                                       : queue_pairs;

  std::uint64_t total_pages =
      static_cast<std::uint64_t>(active_ssds) * locality_pages;
  std::uint64_t requests_per_pass = total_threads * reads_per_thread;
  std::uint64_t total_requests = requests_per_pass * passes;
  std::uint64_t words_per_record = record_bytes / sizeof(std::uint64_t);
  std::uint64_t total_words = total_pages * words_per_record;
  std::uint64_t total_bytes = total_words * sizeof(std::uint64_t);
  std::uint64_t permutation_stride = choose_stride(locality_pages);
  if (total_threads > std::numeric_limits<std::uint32_t>::max() ||
      requests_per_pass > std::numeric_limits<std::uint32_t>::max() ||
      total_pages > std::numeric_limits<std::uint32_t>::max() ||
      words_per_record > std::numeric_limits<std::uint32_t>::max()) {
    std::fprintf(stderr,
                 "gids_scada_random_read_proxy keeps the simulated request "
                 "stream in 32-bit indices; reduce threads, reads, pages, or "
                 "record bytes\n");
    return 2;
  }

  std::vector<std::uint32_t> host_indices(
      static_cast<std::size_t>(requests_per_pass));
  std::uint32_t ssd_count = active_ssds == 0 ? 1 : active_ssds;
  std::vector<std::uint64_t> ssd_ordinals(static_cast<std::size_t>(ssd_count));
  for (std::uint64_t request_id = 0; request_id < requests_per_pass;
       ++request_id) {
    std::uint32_t qp =
        static_cast<std::uint32_t>(request_id % total_queue_pairs);
    std::uint32_t ssd =
        queue_mapping == kQueueMapPerSsd
            ? (qp / queue_pairs_per_ssd) % ssd_count
            : (qp % ssd_count);
    std::uint64_t page = 0;
    if (data_mapping == kDataMapStriped) {
      page = (request_id * permutation_stride + mix64(seed)) % total_pages;
    } else {
      std::uint64_t local_ordinal =
          ssd_ordinals[static_cast<std::size_t>(ssd)]++;
      std::uint64_t permuted =
          (local_ordinal * permutation_stride + mix64(seed + ssd)) %
          locality_pages;
      page = static_cast<std::uint64_t>(ssd) * locality_pages + permuted;
    }
    host_indices[static_cast<std::size_t>(request_id)] =
        static_cast<std::uint32_t>(page);
  }

  gids_sim::gids_array<std::uint64_t> storage;
  gids::storage_array<std::uint64_t> api_storage;
  std::uint64_t *storage_data = nullptr;
  const auto release_storage = [&]() -> bool {
    if (alloc_mode == kAllocApi)
      return check_cuda(api_storage.release(), "storage_array release");
    if (alloc_mode == kAllocGids)
      gids_sim::gids_free_array(&storage);
    else
      cudaFree(storage_data);
    return true;
  };
  if (alloc_mode == kAllocApi) {
    if (!check_cuda(api_storage.allocate(static_cast<std::size_t>(total_words)),
                    "storage_array allocate")) {
      release_storage();
      return 1;
    }
  } else if (alloc_mode == kAllocGids) {
    if (!check_cuda(gids_sim::gids_malloc_array(
                        &storage, static_cast<std::size_t>(total_words),
                        "gids_scada_random_read_proxy"),
                    "gids_malloc_array storage")) {
      return 1;
    }
    storage_data = storage.data;
  } else {
    if (!check_cuda(cudaMalloc(reinterpret_cast<void **>(&storage_data),
                               static_cast<std::size_t>(total_words) *
                                   sizeof(std::uint64_t)),
                    "cudaMalloc native storage")) {
      return 1;
    }
    if (!check_cuda(cudaMemset(storage_data, 0,
                               static_cast<std::size_t>(total_words) *
                                   sizeof(std::uint64_t)),
                    "cudaMemset native storage")) {
      cudaFree(storage_data);
      return 1;
    }
  }

  std::uint64_t *sink = nullptr;
  if (!check_cuda(cudaMalloc(reinterpret_cast<void **>(&sink),
                             static_cast<std::size_t>(total_threads) *
                                 sizeof(std::uint64_t)),
                  "cudaMalloc sink")) {
    release_storage();
    return 1;
  }
  if (!check_cuda(cudaMemset(sink, 0,
                             static_cast<std::size_t>(total_threads) *
                                 sizeof(std::uint64_t)),
                  "cudaMemset sink")) {
    cudaFree(sink);
    release_storage();
    return 1;
  }

  std::uint32_t *page_indices = nullptr;
  if (!check_cuda(cudaMalloc(reinterpret_cast<void **>(&page_indices),
                             host_indices.size() * sizeof(std::uint32_t)),
                  "cudaMalloc page_indices")) {
    cudaFree(sink);
    release_storage();
    return 1;
  }
  if (!check_cuda(cudaMemcpy(page_indices, host_indices.data(),
                             host_indices.size() * sizeof(std::uint32_t),
                             cudaMemcpyHostToDevice),
                  "cudaMemcpy page_indices")) {
    cudaFree(page_indices);
    cudaFree(sink);
    release_storage();
    return 1;
  }

  // Host-only diagnostics: do not add a validation kernel to the measured
  // single-kernel interval. Large cold streams can put indices/sink above
  // 4 GiB even though each page index is itself a valid uint32_t.
  std::vector<std::uint32_t> sorted_indices(host_indices);
  std::sort(sorted_indices.begin(), sorted_indices.end());
  const std::size_t unique_pages = static_cast<std::size_t>(
      std::unique(sorted_indices.begin(), sorted_indices.end()) -
      sorted_indices.begin());
  if (alloc_mode == kAllocApi) {
    std::printf("GIDS SCADA typed storage: storage_offset=%llu "
                "storage_bytes=%llu storage_elements=%llu sink_base=0x%llx "
                "indices_base=0x%llx indices=%llu unique_pages=%llu "
                "total_pages=%llu\n",
                static_cast<unsigned long long>(api_storage.storage_offset()),
                static_cast<unsigned long long>(total_bytes),
                static_cast<unsigned long long>(api_storage.size()),
                static_cast<unsigned long long>(reinterpret_cast<std::uintptr_t>(sink)),
                static_cast<unsigned long long>(reinterpret_cast<std::uintptr_t>(page_indices)),
                static_cast<unsigned long long>(host_indices.size()),
                static_cast<unsigned long long>(unique_pages),
                static_cast<unsigned long long>(total_pages));
  } else {
    std::printf("GIDS SCADA host address stream: storage_base=0x%llx "
              "storage_bytes=%llu storage_end=0x%llx sink_base=0x%llx "
              "indices_base=0x%llx indices=%llu unique_pages=%llu "
              "total_pages=%llu\n",
              static_cast<unsigned long long>(
                  reinterpret_cast<std::uintptr_t>(storage_data)),
              static_cast<unsigned long long>(total_bytes),
              static_cast<unsigned long long>(
                  reinterpret_cast<std::uintptr_t>(storage_data) + total_bytes),
              static_cast<unsigned long long>(
                  reinterpret_cast<std::uintptr_t>(sink)),
              static_cast<unsigned long long>(
                  reinterpret_cast<std::uintptr_t>(page_indices)),
              static_cast<unsigned long long>(host_indices.size()),
              static_cast<unsigned long long>(unique_pages),
              static_cast<unsigned long long>(total_pages));
  }
  std::fflush(stdout);

  std::uint64_t blocks = (total_threads + block_size - 1) / block_size;
  for (std::uint32_t pass = 0; pass < passes; ++pass) {
    if (alloc_mode == kAllocApi) {
      scada_storage_api_read_kernel<<<static_cast<unsigned>(blocks), block_size>>>(
          api_storage.view(), page_indices, sink,
          static_cast<std::uint32_t>(words_per_record),
          static_cast<std::uint32_t>(total_threads), reads_per_thread,
          producer_mode, partition_spread ? 1u : 0u, burst_loads,
          compute_iterations);
    } else {
      scada_random_access_kernel<<<static_cast<unsigned>(blocks), block_size>>>(
        storage_data, page_indices, sink,
        static_cast<std::uint32_t>(words_per_record),
        static_cast<std::uint32_t>(total_threads), reads_per_thread,
        access_mode, producer_mode, partition_spread ? 1u : 0u,
        mixed_write_percent, write_pattern, burst_loads, compute_iterations);
    }
    if (!check_cuda(cudaGetLastError(), "scada_random_access_kernel launch")) {
      cudaFree(page_indices);
      cudaFree(sink);
      release_storage();
      return 1;
    }
    if (!check_cuda(cudaDeviceSynchronize(), "cudaDeviceSynchronize")) {
      cudaFree(page_indices);
      cudaFree(sink);
      release_storage();
      return 1;
    }
  }

  std::vector<std::uint64_t> host_sink(static_cast<std::size_t>(total_threads));
  if (!check_cuda(cudaMemcpy(host_sink.data(), sink,
                             host_sink.size() * sizeof(std::uint64_t),
                             cudaMemcpyDeviceToHost),
                  "cudaMemcpy sink")) {
    cudaFree(page_indices);
    cudaFree(sink);
    release_storage();
    return 1;
  }
  std::uint64_t checksum = 0;
  for (std::size_t i = 0; i < host_sink.size(); ++i) {
    checksum ^= host_sink[i] + mix64(static_cast<std::uint64_t>(i));
  }

  std::printf("gids_scada_random_read_proxy mode=%s "
              "alloc=%s producer=%s queue_mapping=%s data_mapping=%s "
              "write_pattern=%s mixed_write_percent=%u "
              "partition_spread=%s "
              "threads=%llu reads_per_thread=%u passes=%u burst_loads=%u "
              "compute_iterations=%u "
              "requests=%llu active_ssds=%u queue_pairs=%u "
              "queue_pairs_per_ssd=%u total_queue_pairs=%u "
              "record_bytes=%llu "
              "locality_pages=%llu total_pages=%llu storage_bytes=%llu "
              "block_size=%u seed=%llu stride=%llu checksum=%llu\n",
              access_mode_name(access_mode), alloc_mode_name(alloc_mode),
              producer_mode_name(producer_mode),
              queue_mapping_name(queue_mapping),
              data_mapping_name(data_mapping),
              write_pattern_name(write_pattern), mixed_write_percent,
              partition_spread ? "on" : "off",
              static_cast<unsigned long long>(total_threads),
              reads_per_thread, passes, burst_loads, compute_iterations,
              static_cast<unsigned long long>(total_requests), active_ssds,
              queue_pairs, queue_pairs_per_ssd, total_queue_pairs,
              static_cast<unsigned long long>(record_bytes),
              static_cast<unsigned long long>(locality_pages),
              static_cast<unsigned long long>(total_pages),
              static_cast<unsigned long long>(total_bytes), block_size,
              static_cast<unsigned long long>(seed),
              static_cast<unsigned long long>(permutation_stride),
              static_cast<unsigned long long>(checksum));

  cudaFree(page_indices);
  cudaFree(sink);
  return release_storage() ? 0 : 1;
}
