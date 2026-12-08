// Paired numeric analytics fixtures: CUDA-native hardware baseline and explicit
// simulator-only GIDS reads. These are NOT libcudf kernels, official TPC queries,
// a hardware BaM backend, or a cuFile/RMM allocator replacement.
#include <cuda_runtime.h>
#include <gids/storage.hpp>

#include <cerrno>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

using word = std::uint64_t;
static constexpr unsigned threads = 256;
static constexpr word fnv_offset = 14695981039346656037ULL;

static void checked(cudaError_t status, const char *what) {
  if (status != cudaSuccess)
    throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(status));
}

static word number(const char *value, const std::string &option) {
  if (!value[0] || std::strspn(value, "0123456789") != std::strlen(value))
    throw std::invalid_argument(option + " requires an unsigned decimal integer");
  errno = 0;
  char *end = nullptr;
  const word result = std::strtoull(value, &end, 10);
  if (errno == ERANGE || !end || *end)
    throw std::invalid_argument(option + " is out of range");
  return result;
}

struct Options {
  std::string op = "filter_reduce", placement = "memory";
  unsigned rows = 4096, warmup = 0, repetitions = 1;
  word seed = 1;
  bool reference_only = false;
};

static Options parse_options(int argc, char **argv) {
  Options opt;
  std::set<std::string> seen;
  for (int i = 1; i < argc; ++i) {
    const std::string key = argv[i];
    if (key == "--help") {
      std::puts("Usage: gids_analytics_workloads [--op filter_reduce|gather]\n"
                "  [--rows N] [--seed N] [--placement memory|storage|mixed]\n"
                "  [--warmup N] [--repetitions N] [--reference-only]\n"
                "Numeric cuDF-inspired semantics, NOT libcudf or official TPC Q6.\n"
                "filter_reduce: predicate < 1000 of 10000, then dependent measure read.\n"
                "mixed: predicate in native memory, measure in read-only storage.\n"
                "storage: both immutable filter columns in read-only storage.\n"
                "gather: indices always native; storage and mixed both store only values.\n"
                "All mutable masks, outputs and reduction state remain native.\n"
                "Storage requires the explicit simulator runtime; no hardware GIDS fallback.\n"
                "--reference-only produces CPU oracle/hash/ledger, never CUDA timing.\n"
                "Limits: rows 1..2^24, warmup 0..10000, repetitions 1..10000.");
      std::exit(0);
    }
    if (!seen.insert(key).second) throw std::invalid_argument("duplicate option: " + key);
    if (key == "--reference-only") { opt.reference_only = true; continue; }
    if (i + 1 == argc) throw std::invalid_argument("missing value for " + key);
    const char *value = argv[++i];
    if (key == "--op") opt.op = value;
    else if (key == "--placement") opt.placement = value;
    else if (key == "--seed") opt.seed = number(value, key);
    else if (key == "--rows" || key == "--warmup" || key == "--repetitions") {
      const word n = number(value, key);
      const word bound = key == "--rows" ? (1ULL << 24) : 10000;
      if (n > bound || (!n && key != "--warmup"))
        throw std::invalid_argument(key + " outside supported limits");
      if (key == "--rows") opt.rows = static_cast<unsigned>(n);
      else if (key == "--warmup") opt.warmup = static_cast<unsigned>(n);
      else opt.repetitions = static_cast<unsigned>(n);
    } else throw std::invalid_argument("unknown option: " + key);
  }
  if (opt.op != "filter_reduce" && opt.op != "gather")
    throw std::invalid_argument("unsupported op: " + opt.op);
  if (opt.placement != "memory" && opt.placement != "storage" && opt.placement != "mixed")
    throw std::invalid_argument("unsupported placement: " + opt.placement);
  // Sizes above imply < 2^30 requested device bytes and an exact uint64 sum:
  // values <= 1,000,000 and rows <= 2^24. No signed or floating-point reduction.
  if (std::size_t(opt.rows) > std::numeric_limits<std::size_t>::max() / sizeof(word))
    throw std::invalid_argument("rows overflow host size_t");
  return opt;
}

static word mix64(word value) {
  value += 0x9e3779b97f4a7c15ULL;
  value = (value ^ (value >> 30)) * 0xbf58476d1ce4e5b9ULL;
  value = (value ^ (value >> 27)) * 0x94d049bb133111ebULL;
  return value ^ (value >> 31);
}

// Hash ABI v1: FNV-1a64 over unsigned 64-bit words in little-endian byte order.
// Domain IDs, shapes, and values are explicit, independent of host endianness.
static word hash_word(word hash, word value) {
  for (unsigned byte = 0; byte < 8; ++byte) {
    hash ^= (value >> (8 * byte)) & 255;
    hash *= 1099511628211ULL;
  }
  return hash;
}

template <typename T> static word hash_vector(word hash, const std::vector<T> &values) {
  hash = hash_word(hash, values.size());
  for (T value : values) hash = hash_word(hash, static_cast<word>(value));
  return hash;
}

template <typename T> struct ReadView {
  const T *native;
  gids::storage_view<T> storage;
  unsigned in_storage;
  __device__ __forceinline__ T read(unsigned index) const {
    return in_storage ? storage.read(index) : native[index];
  }
};

template <typename T> struct Array {
  T *native = nullptr;
  gids::storage_array<T> storage;
  bool in_storage = false;
  Array() = default;
  Array(const Array &) = delete;
  Array &operator=(const Array &) = delete;
  ~Array() {
    const cudaError_t status = release();
    if (status != cudaSuccess)
      std::fprintf(stderr, "gids_analytics_workloads: cleanup failed: %s\n", cudaGetErrorString(status));
  }
  void allocate(unsigned count, bool selected = false) {
    in_storage = selected;
    if (selected) checked(storage.allocate(count), "storage allocate");
    else checked(cudaMalloc(reinterpret_cast<void **>(&native), std::size_t(count) * sizeof(T)), "native allocate");
  }
  void upload(const std::vector<T> &host) {
    if (in_storage) checked(storage.upload(host.data(), host.size()), "functional storage upload (not SSD I/O)");
    else checked(cudaMemcpy(native, host.data(), host.size() * sizeof(T), cudaMemcpyHostToDevice), "native upload");
  }
  void download(std::vector<T> &host) const {
    checked(cudaMemcpy(host.data(), native, host.size() * sizeof(T), cudaMemcpyDeviceToHost), "native download");
  }
  ReadView<T> view() const { return {native, storage.view(), in_storage ? 1U : 0U}; }
  cudaError_t release() {
    if (in_storage) return storage.release();
    if (!native) return cudaSuccess;
    const cudaError_t result = cudaFree(native);
    if (result == cudaSuccess) native = nullptr;
    return result;
  }
};

struct Event {
  cudaEvent_t value = nullptr;
  ~Event() {
    if (value) {
      const cudaError_t status = cudaEventDestroy(value);
      if (status != cudaSuccess)
        std::fprintf(stderr, "gids_analytics_workloads: event cleanup failed: %s\n", cudaGetErrorString(status));
    }
  }
  void create() { checked(cudaEventCreate(&value), "event create"); }
  void release() { if (value) { checked(cudaEventDestroy(value), "event destroy"); value = nullptr; } }
};

__global__ void gather(ReadView<word> values, const unsigned *indices, word *output, unsigned rows) {
  const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < rows) output[i] = values.read(indices[i]);
}

__global__ void filter_reduce(ReadView<unsigned> predicate, ReadView<word> measure,
                              unsigned *mask, word *contributions, word *partials, unsigned rows) {
  __shared__ word sums[threads];
  const unsigned lane = threadIdx.x, i = blockIdx.x * blockDim.x + lane;
  word value = 0;
  if (i < rows) {
    const bool selected = predicate.read(i) < 1000U;
    // Preserve the dependency: unselected rows must not request their measure.
    if (selected) value = measure.read(i);
    mask[i] = selected ? 1U : 0U;
    contributions[i] = value;
  }
  sums[lane] = value;
  __syncthreads();
  for (unsigned stride = threads / 2; stride; stride >>= 1) {
    if (lane < stride) sums[lane] += sums[lane + stride];
    __syncthreads();
  }
  if (lane == 0) partials[blockIdx.x] = sums[0];
}

__global__ void reduce_partials(const word *partials, word *total, unsigned count) {
  __shared__ word sums[threads];
  const unsigned lane = threadIdx.x;
  word value = 0;
  for (unsigned i = lane; i < count; i += threads) value += partials[i];
  sums[lane] = value;
  __syncthreads();
  for (unsigned stride = threads / 2; stride; stride >>= 1) {
    if (lane < stride) sums[lane] += sums[lane + stride];
    __syncthreads();
  }
  if (lane == 0) total[0] = sums[0];
}

struct Allocation {
  const char *name;
  word bytes;
  bool storage, immutable;
};

static void print_ledger(const std::vector<Allocation> &allocations) {
  word native = 0, storage = 0, backing = 0, input = 0, mutable_bytes = 0;
  std::printf("{\"scope\":\"requested_device_allocations_not_global_HBM_capacity\",\"arrays\":[");
  for (std::size_t i = 0; i < allocations.size(); ++i) {
    const Allocation &a = allocations[i];
    const word padded = a.storage ? ((a.bytes + 127) / 128) * 128 : 0;
    if (a.storage) { storage += a.bytes; backing += padded; } else native += a.bytes;
    if (a.immutable) input += a.bytes; else mutable_bytes += a.bytes;
    std::printf("%s{\"name\":\"%s\",\"placement\":\"%s\",\"immutable\":%s,"
                "\"logical_bytes\":%llu,\"storage_functional_backing_bytes\":%llu}",
                i ? "," : "", a.name, a.storage ? "storage" : "native", a.immutable ? "true" : "false",
                static_cast<unsigned long long>(a.bytes), static_cast<unsigned long long>(padded));
  }
  std::printf("],\"native_resident_bytes\":%llu,\"storage_logical_bytes\":%llu,"
              "\"storage_functional_backing_bytes\":%llu,\"immutable_input_bytes\":%llu,"
              "\"mutable_state_bytes\":%llu,\"workload_allocation_bytes\":%llu,"
              "\"cache_and_runtime_overhead_included\":false,\"global_capacity_enforced\":false}",
              static_cast<unsigned long long>(native), static_cast<unsigned long long>(storage),
              static_cast<unsigned long long>(backing), static_cast<unsigned long long>(input),
              static_cast<unsigned long long>(mutable_bytes), static_cast<unsigned long long>(native + storage));
}

static int run(const Options &opt) {
  const bool filter = opt.op == "filter_reduce";
  const bool value_storage = opt.placement != "memory";
  const bool predicate_storage = filter && opt.placement == "storage";
  // Even a native-memory run can be intercepted by the simulator. Its event
  // clocks are wall-clock time, NOT simulated cycles; never publish them here.
  const bool simulator = dlsym(RTLD_DEFAULT, "gidsSimStorageApiVersion") != nullptr;
  if (!opt.reference_only && value_storage && !gids::detail::storage_runtime().supported())
    throw std::runtime_error("storage placement requires GIDS_STORAGE_API_MODE=explicit and the simulator runtime; hardware GIDS is not implemented");

  const unsigned blocks = (opt.rows + threads - 1) / threads;
  std::vector<word> values(opt.rows), expected(opt.rows), actual(opt.rows);
  std::vector<unsigned> selectors(opt.rows), expected_mask(filter ? opt.rows : 0), actual_mask(filter ? opt.rows : 0);
  std::vector<word> expected_partials(filter ? blocks : 0, 0), actual_partials(filter ? blocks : 0), actual_total(filter ? 1 : 0);
  word selected = 0, expected_sum = 0;
  for (unsigned i = 0; i < opt.rows; ++i) {
    values[i] = mix64(opt.seed ^ word(i) ^ 0xa0761d6478bd642fULL) % 1000000ULL + 1;
    const word selector = mix64(opt.seed ^ word(i) ^ 0xe7037ed1a0b428dbULL);
    selectors[i] = static_cast<unsigned>(selector % (filter ? 10000U : opt.rows));
  }
  for (unsigned i = 0; i < opt.rows; ++i) {
    if (filter) {
      expected_mask[i] = selectors[i] < 1000U ? 1U : 0U;
      selected += expected_mask[i];
      expected[i] = expected_mask[i] ? values[i] : 0;
      expected_partials[i / threads] += expected[i];
    } else { expected[i] = values[selectors[i]]; ++selected; }
    expected_sum += expected[i];
  }
  word dataset_hash = hash_word(fnv_offset, filter ? 1 : 2);
  dataset_hash = hash_word(hash_word(dataset_hash, opt.rows), opt.seed);
  dataset_hash = hash_vector(hash_vector(dataset_hash, values), selectors);
  word workload_hash = hash_word(hash_word(fnv_offset, 1), filter ? 1 : 2);
  workload_hash = hash_word(hash_word(hash_word(workload_hash, dataset_hash), threads), filter ? 1000 : 0);
  const word expected_hash = hash_word(hash_vector(hash_vector(hash_vector(fnv_offset, expected),
      expected_mask), expected_partials), expected_sum);
  const std::vector<Allocation> ledger = filter ? std::vector<Allocation>{
      {"predicate", word(opt.rows) * 4, predicate_storage, true},
      {"measure", word(opt.rows) * 8, value_storage, true},
      {"mask", word(opt.rows) * 4, false, false}, {"contributions", word(opt.rows) * 8, false, false},
      {"reduction_partials", word(blocks) * 8, false, false}, {"reduction_total", 8, false, false}}
      : std::vector<Allocation>{{"values", word(opt.rows) * 8, value_storage, true},
      {"indices", word(opt.rows) * 4, false, true}, {"output", word(opt.rows) * 8, false, false}};
  std::vector<float> times;
  bool oracle_ok = true;
  unsigned completed_warmup = 0, completed_repetitions = 0;
  word output_hash = expected_hash, result_sum = expected_sum;
  if (!opt.reference_only) {
    Array<word> input, output, partials, total;
    Array<unsigned> selector, mask;
    input.allocate(opt.rows, value_storage); input.upload(values);
    selector.allocate(opt.rows, predicate_storage); selector.upload(selectors);
    output.allocate(opt.rows);
    if (filter) { mask.allocate(opt.rows); partials.allocate(blocks); total.allocate(1); }
    Event start, stop;
    if (!simulator) { start.create(); stop.create(); }
    for (unsigned iteration = 0; iteration < opt.warmup + opt.repetitions; ++iteration) {
      const bool measured = iteration >= opt.warmup;
      std::printf("GIDS_ANALYTICS_ROI_BEGIN {\"phase\":\"%s\",\"iteration\":%u}\n",
                  measured ? "measured" : "warmup", measured ? iteration - opt.warmup : iteration);
      std::fflush(stdout);
      if (!simulator && measured) checked(cudaEventRecord(start.value), "event record start");
      if (filter) {
        filter_reduce<<<blocks, threads>>>(selector.view(), input.view(), mask.native, output.native, partials.native, opt.rows);
        checked(cudaGetLastError(), "filter_reduce launch");
        reduce_partials<<<1, threads>>>(partials.native, total.native, blocks);
        checked(cudaGetLastError(), "reduce_partials launch");
      } else {
        gather<<<blocks, threads>>>(input.view(), selector.native, output.native, opt.rows);
        checked(cudaGetLastError(), "gather launch");
      }
      if (!simulator && measured) checked(cudaEventRecord(stop.value), "event record stop");
      checked(cudaDeviceSynchronize(), "kernel completion");
      if (!simulator && measured) {
        float elapsed = 0;
        checked(cudaEventElapsedTime(&elapsed, start.value, stop.value), "event elapsed time");
        if (!std::isfinite(elapsed) || elapsed < 0)
          throw std::runtime_error("CUDA event returned an invalid elapsed time");
        times.push_back(elapsed);
      }
      if (measured) ++completed_repetitions; else ++completed_warmup;
      std::printf("GIDS_ANALYTICS_ROI_END {\"phase\":\"%s\",\"iteration\":%u}\n",
                  measured ? "measured" : "warmup", measured ? iteration - opt.warmup : iteration);
      std::fflush(stdout);
      output.download(actual);
      if (filter) { mask.download(actual_mask); partials.download(actual_partials); total.download(actual_total); }
      result_sum = 0;
      for (word value : actual) result_sum += value;
      output_hash = hash_word(hash_vector(hash_vector(hash_vector(fnv_offset, actual), actual_mask), actual_partials), result_sum);
      if (actual != expected || actual_mask != expected_mask || actual_partials != expected_partials ||
          result_sum != expected_sum || (filter && actual_total[0] != expected_sum)) {
        oracle_ok = false;
        std::fprintf(stderr, "gids_analytics_workloads: complete-value oracle mismatch in %s iteration %u\n",
                     measured ? "measured" : "warmup", measured ? iteration - opt.warmup : iteration);
        break;
      }
    }
    // Report errors from normal cleanup, while destructors also cover failures.
    start.release(); stop.release();
    checked(total.release(), "total release"); checked(partials.release(), "partials release");
    checked(mask.release(), "mask release"); checked(output.release(), "output release");
    checked(selector.release(), "selector release"); checked(input.release(), "input release");
  }
  const char *kind = opt.reference_only ? "host_reference" :
      (simulator ? "simulator" : "hardware_cuda_native");
  const char *timing_source = opt.reference_only ? "none_cpu_reference" :
      (simulator ? "external_simulator_cycle_log_required" : "cuda_events_hardware");
  const word scalar_reads = word(opt.rows) + (filter ? selected : opt.rows);
  const word storage_reads = value_storage ? (filter ? selected + (predicate_storage ? opt.rows : 0) : opt.rows) : 0;
  std::printf("GIDS_ANALYTICS_RESULT {\"schema_version\":1,\"fixture_version\":1,"
              "\"model_scope\":\"cudf_inspired_numeric_operator_not_libcudf_or_TPC\","
              "\"execution_kind\":\"%s\",\"op\":\"%s\",\"placement\":\"%s\",\"rows\":%u,"
              "\"seed\":%llu,\"warmup\":%u,\"repetitions\":%u,\"threads_per_block\":%u,"
              "\"completed_warmup\":%u,\"completed_repetitions\":%u,"
              "\"dataset_hash\":\"%016llx\",\"workload_hash\":\"%016llx\","
              "\"output_hash\":\"%016llx\",\"expected_output_hash\":\"%016llx\","
              "\"hash_algorithm\":\"fnv1a64_le_u64_v1_noncryptographic\",\"oracle_ok\":%s,"
              "\"oracle_scope\":\"%s\",\"selected_rows\":%llu,\"reference_sum\":%llu,\"result_sum\":%llu,"
              "\"hardware_GIDS_implemented\":false,\"storage_upload_is_functional_only\":true,"
              "\"logical_read_counts_scope\":\"per_repetition_algorithmic_scalar_reads_not_transactions\","
              "\"logical_input_reads\":%llu,\"logical_storage_reads\":%llu,\"logical_reads_by_array\":{\"%s\":%u,\"%s\":%llu},"
              "\"memory_accounting\":",
              kind, opt.op.c_str(), opt.placement.c_str(), opt.rows,
              static_cast<unsigned long long>(opt.seed), opt.warmup, opt.repetitions, threads,
              completed_warmup, completed_repetitions,
              static_cast<unsigned long long>(dataset_hash), static_cast<unsigned long long>(workload_hash),
              static_cast<unsigned long long>(output_hash), static_cast<unsigned long long>(expected_hash), oracle_ok ? "true" : "false",
              opt.reference_only ? "CPU_reference_only_no_device_validation" : "all_output_values_masks_partials_and_total_each_iteration",
              static_cast<unsigned long long>(selected), static_cast<unsigned long long>(expected_sum),
              static_cast<unsigned long long>(result_sum), static_cast<unsigned long long>(scalar_reads),
              static_cast<unsigned long long>(storage_reads), filter ? "predicate" : "indices", opt.rows,
              filter ? "measure" : "values", static_cast<unsigned long long>(filter ? selected : opt.rows));
  print_ledger(ledger);
  std::printf(",\"timing\":{\"source\":\"%s\",\"roi\":\"operator_pipeline_span_excludes_upload_download_oracle\","
              "\"caveat\":\"hardware events include device idle/host launch gaps; simulator cycles require audited matching ROI\","
              "\"kernels_per_repetition\":%u,\"simulated_cycles\":null,\"samples_ms\":[", timing_source, filter ? 2 : 1);
  for (std::size_t i = 0; i < times.size(); ++i) std::printf("%s%.9g", i ? "," : "", static_cast<double>(times[i]));
  std::printf("]}}\n");
  return oracle_ok ? 0 : 4;
}

int main(int argc, char **argv) {
  try { return run(parse_options(argc, argv)); }
  catch (const std::exception &error) {
    std::fprintf(stderr, "gids_analytics_workloads: %s\n", error.what());
    return 2;
  }
}
