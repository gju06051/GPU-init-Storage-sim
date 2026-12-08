#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

// Functional probe for the simulator's PTX atomic model. nvcc lowers an
// atomic whose result is used to `atom.global.<op>.<type>` and an atomic
// whose result is discarded to the result-less `red.global.<op>.<type>`;
// both forms must execute as the same read-modify-write in the simulator.
// The probe covers 64-bit min/max (u64 and s64), f32/u32/s32 reductions, and
// per-lane distinct addresses. It is a correctness regression, not a timing
// or hardware-calibration workload.

namespace {

constexpr unsigned kBlocks = 4;
constexpr unsigned kThreadsPerBlock = 256;
constexpr unsigned kThreads = kBlocks * kThreadsPerBlock;
constexpr unsigned kHistogramBins = 64;

constexpr std::uint64_t kU64Init = ~0ull;
constexpr std::uint64_t kU64MaxInit = 0ull;
constexpr long long kS64MinInit = 0x7fffffffffffffffll;
constexpr long long kS64MaxInit = (-0x7fffffffffffffffll) - 1;
constexpr unsigned kU32MinInit = 0xffffffffu;
constexpr unsigned kU32MaxInit = 0u;
constexpr float kF32Increment = 0.25f;

struct counters_t {
  unsigned long long min_u64_used;      // atom.global.min.u64
  unsigned long long max_u64_used;      // atom.global.max.u64
  unsigned long long min_u64_red;       // red.global.min.u64
  unsigned long long max_u64_red;       // red.global.max.u64
  long long min_s64_used;               // atom.global.min.s64
  long long max_s64_red;                // red.global.max.s64
  float sum_f32_red;                    // red.global.add.f32
  unsigned min_u32_red;                 // red.global.min.u32
  unsigned max_u32_red;                 // red.global.max.u32
  int add_s32_red;                      // red.global.add.u32
  int add_s32_used;                     // atom.global.add.u32
  unsigned histogram_red[kHistogramBins];  // red.global.add.u32, per-lane addr
};

struct results_t {
  unsigned long long old_min_u64[kThreads];
  unsigned long long old_max_u64[kThreads];
  long long old_min_s64[kThreads];
  int old_add_s32[kThreads];
};

// Per-thread candidate values. The 64-bit values order their high and low
// words in opposite directions so a 32-bit-truncated comparison would pick
// the wrong extremum; the signed values are negative so an unsigned
// comparison would as well. One unsigned candidate carries the top bit so a
// signed comparison of the u64 forms would pick it as the minimum instead of
// the maximum (the other candidates alone never distinguish the two).
constexpr unsigned kU64TopBitThread = kThreads / 2;

__host__ __device__ inline unsigned long long u64_value(unsigned i) {
  const unsigned long long hi =
      (i == kU64TopBitThread ? 0x80000000ull : 0ull) | (1000u + i);
  return (hi << 32) | (0xffffffffu - i);
}

__host__ __device__ inline long long s64_value(unsigned i) {
  return -static_cast<long long>(i + 1) * (1ll << 33) + static_cast<long long>(i);
}

__host__ __device__ inline unsigned u32_value(unsigned i) {
  return 0xffff0000u - 7u * i;
}

__global__ void atomic_probe_kernel(counters_t *counters, results_t *results) {
  const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
  const unsigned long long v64 = u64_value(i);
  const long long s64 = s64_value(i);
  const unsigned v32 = u32_value(i);

  // (a) 64-bit min/max with the result used -> atom.global.{min,max}.u64
  results->old_min_u64[i] = atomicMin(&counters->min_u64_used, v64);
  results->old_max_u64[i] = atomicMax(&counters->max_u64_used, v64);
  // (b) 64-bit min/max with the result discarded -> red.global.{min,max}.u64
  atomicMin(&counters->min_u64_red, v64);
  atomicMax(&counters->max_u64_red, v64);
  // signed 64-bit: used -> atom.global.min.s64, discarded -> red.global.max.s64
  results->old_min_s64[i] = atomicMin(&counters->min_s64_used, s64);
  atomicMax(&counters->max_s64_red, s64);
  // (c) float add with the result discarded -> red.global.add.f32
  atomicAdd(&counters->sum_f32_red, kF32Increment);
  // (d) 32-bit unsigned min/max with the result discarded -> red.global.{min,max}.u32
  atomicMin(&counters->min_u32_red, v32);
  atomicMax(&counters->max_u32_red, v32);
  // (e) int add discarded -> red.global.add.u32; used -> atom.global.add.u32
  atomicAdd(&counters->add_s32_red, 1);
  results->old_add_s32[i] = atomicAdd(&counters->add_s32_used, 1);
  // per-lane distinct addresses through the result-less form
  atomicAdd(&counters->histogram_red[i % kHistogramBins], 1u);
}

void checked(cudaError_t result, const char *operation) {
  if (result != cudaSuccess) {
    std::fprintf(stderr, "GIDS_PTX_ATOMIC_PROBE_ERROR operation=%s cuda=%s\n",
                 operation, cudaGetErrorString(result));
    std::exit(2);
  }
}

struct case_tally_t {
  unsigned total = 0;
  unsigned failures = 0;
  void record(const char *name, bool pass, const char *detail) {
    ++total;
    if (!pass) ++failures;
    std::printf("GIDS_PTX_ATOMIC_PROBE_CASE name=%s status=%s %s\n", name,
                pass ? "PASS" : "FAIL", detail);
  }
};

template <typename T>
bool returned_values_consistent(const T *old, unsigned count, T init, T final,
                                T (*value)(unsigned), bool is_min) {
  // Every returned old value is either the initial value or a candidate that
  // some thread wrote, and it is never on the wrong side of the final
  // extremum. Exactly one thread must observe the initial value.
  std::vector<T> candidates(count);
  for (unsigned i = 0; i < count; ++i) candidates[i] = value(i);
  std::sort(candidates.begin(), candidates.end());
  unsigned saw_init = 0;
  for (unsigned i = 0; i < count; ++i) {
    if (old[i] == init) {
      ++saw_init;
      continue;
    }
    if (!std::binary_search(candidates.begin(), candidates.end(), old[i]))
      return false;
    if (is_min ? (old[i] < final) : (old[i] > final)) return false;
  }
  return saw_init == 1;
}

}  // namespace

int main() {
  counters_t host_counters;
  std::memset(&host_counters, 0, sizeof(host_counters));
  host_counters.min_u64_used = kU64Init;
  host_counters.max_u64_used = kU64MaxInit;
  host_counters.min_u64_red = kU64Init;
  host_counters.max_u64_red = kU64MaxInit;
  host_counters.min_s64_used = kS64MinInit;
  host_counters.max_s64_red = kS64MaxInit;
  host_counters.sum_f32_red = 0.0f;
  host_counters.min_u32_red = kU32MinInit;
  host_counters.max_u32_red = kU32MaxInit;

  counters_t *counters = nullptr;
  results_t *results = nullptr;
  checked(cudaMalloc(&counters, sizeof(counters_t)), "cudaMalloc counters");
  checked(cudaMalloc(&results, sizeof(results_t)), "cudaMalloc results");
  checked(cudaMemcpy(counters, &host_counters, sizeof(counters_t),
                     cudaMemcpyHostToDevice),
          "cudaMemcpy counters H2D");
  checked(cudaMemset(results, 0, sizeof(results_t)), "cudaMemset results");

  atomic_probe_kernel<<<kBlocks, kThreadsPerBlock>>>(counters, results);
  checked(cudaGetLastError(), "launch");
  checked(cudaDeviceSynchronize(), "cudaDeviceSynchronize");

  std::vector<results_t> host_results(1);
  checked(cudaMemcpy(&host_counters, counters, sizeof(counters_t),
                     cudaMemcpyDeviceToHost),
          "cudaMemcpy counters D2H");
  checked(cudaMemcpy(host_results.data(), results, sizeof(results_t),
                     cudaMemcpyDeviceToHost),
          "cudaMemcpy results D2H");
  const results_t &r = host_results[0];

  unsigned long long expected_min_u64 = kU64Init, expected_max_u64 = kU64MaxInit;
  long long expected_min_s64 = kS64MinInit, expected_max_s64 = kS64MaxInit;
  unsigned expected_min_u32 = kU32MinInit, expected_max_u32 = kU32MaxInit;
  for (unsigned i = 0; i < kThreads; ++i) {
    expected_min_u64 = std::min(expected_min_u64, u64_value(i));
    expected_max_u64 = std::max(expected_max_u64, u64_value(i));
    expected_min_s64 = std::min(expected_min_s64, s64_value(i));
    expected_max_s64 = std::max(expected_max_s64, s64_value(i));
    expected_min_u32 = std::min(expected_min_u32, u32_value(i));
    expected_max_u32 = std::max(expected_max_u32, u32_value(i));
  }
  // kThreads * 0.25 stays far below 2^24, so every partial sum is exact
  // regardless of the order the reductions are applied in.
  const float expected_sum_f32 = static_cast<float>(kThreads) * kF32Increment;

  case_tally_t tally;
  char detail[256];

  std::snprintf(detail, sizeof(detail), "expected=0x%llx actual=0x%llx",
                expected_min_u64, host_counters.min_u64_used);
  tally.record("atom_min_u64_value",
               host_counters.min_u64_used == expected_min_u64, detail);
  tally.record("atom_min_u64_returned",
               returned_values_consistent<unsigned long long>(
                   r.old_min_u64, kThreads, kU64Init, expected_min_u64,
                   u64_value, true),
               "returned old values are consistent with a serialized RMW");

  std::snprintf(detail, sizeof(detail), "expected=0x%llx actual=0x%llx",
                expected_max_u64, host_counters.max_u64_used);
  tally.record("atom_max_u64_value",
               host_counters.max_u64_used == expected_max_u64, detail);
  tally.record("atom_max_u64_returned",
               returned_values_consistent<unsigned long long>(
                   r.old_max_u64, kThreads, kU64MaxInit, expected_max_u64,
                   u64_value, false),
               "returned old values are consistent with a serialized RMW");

  std::snprintf(detail, sizeof(detail), "expected=0x%llx actual=0x%llx",
                expected_min_u64, host_counters.min_u64_red);
  tally.record("red_min_u64_value",
               host_counters.min_u64_red == expected_min_u64, detail);
  std::snprintf(detail, sizeof(detail), "expected=0x%llx actual=0x%llx",
                expected_max_u64, host_counters.max_u64_red);
  tally.record("red_max_u64_value",
               host_counters.max_u64_red == expected_max_u64, detail);

  std::snprintf(detail, sizeof(detail), "expected=%lld actual=%lld",
                expected_min_s64, host_counters.min_s64_used);
  tally.record("atom_min_s64_value",
               host_counters.min_s64_used == expected_min_s64, detail);
  tally.record("atom_min_s64_returned",
               returned_values_consistent<long long>(
                   r.old_min_s64, kThreads, kS64MinInit, expected_min_s64,
                   s64_value, true),
               "returned old values are consistent with a serialized RMW");
  std::snprintf(detail, sizeof(detail), "expected=%lld actual=%lld",
                expected_max_s64, host_counters.max_s64_red);
  tally.record("red_max_s64_value",
               host_counters.max_s64_red == expected_max_s64, detail);

  std::snprintf(detail, sizeof(detail), "expected=%.6f actual=%.6f",
                expected_sum_f32, host_counters.sum_f32_red);
  tally.record("red_add_f32_value",
               host_counters.sum_f32_red == expected_sum_f32, detail);

  std::snprintf(detail, sizeof(detail), "expected=0x%x actual=0x%x",
                expected_min_u32, host_counters.min_u32_red);
  tally.record("red_min_u32_value",
               host_counters.min_u32_red == expected_min_u32, detail);
  std::snprintf(detail, sizeof(detail), "expected=0x%x actual=0x%x",
                expected_max_u32, host_counters.max_u32_red);
  tally.record("red_max_u32_value",
               host_counters.max_u32_red == expected_max_u32, detail);

  std::snprintf(detail, sizeof(detail), "expected=%u actual=%d", kThreads,
                host_counters.add_s32_red);
  tally.record("red_add_s32_value",
               host_counters.add_s32_red == static_cast<int>(kThreads), detail);
  std::snprintf(detail, sizeof(detail), "expected=%u actual=%d", kThreads,
                host_counters.add_s32_used);
  tally.record("atom_add_s32_value",
               host_counters.add_s32_used == static_cast<int>(kThreads), detail);
  {
    // The returned old values of a serialized counter form a permutation of
    // 0..kThreads-1.
    std::vector<int> olds(r.old_add_s32, r.old_add_s32 + kThreads);
    std::sort(olds.begin(), olds.end());
    bool permutation = true;
    for (unsigned i = 0; i < kThreads; ++i)
      permutation = permutation && olds[i] == static_cast<int>(i);
    tally.record("atom_add_s32_returned", permutation,
                 "returned old values form a permutation of 0..N-1");
  }
  {
    bool histogram_ok = true;
    unsigned first_bad = 0;
    for (unsigned b = 0; b < kHistogramBins; ++b) {
      if (host_counters.histogram_red[b] != kThreads / kHistogramBins) {
        if (histogram_ok) first_bad = b;
        histogram_ok = false;
      }
    }
    std::snprintf(detail, sizeof(detail),
                  "expected=%u per bin first_mismatch_bin=%u actual=%u",
                  kThreads / kHistogramBins, first_bad,
                  host_counters.histogram_red[first_bad]);
    tally.record("red_add_u32_per_lane_address", histogram_ok, detail);
  }

  checked(cudaFree(counters), "cudaFree counters");
  checked(cudaFree(results), "cudaFree results");

  if (tally.failures == 0) {
    std::printf("GIDS_PTX_ATOMIC_PROBE PASS cases=%u failures=0\n", tally.total);
    return 0;
  }
  std::printf("GIDS_PTX_ATOMIC_PROBE FAIL cases=%u failures=%u\n", tally.total,
              tally.failures);
  return 1;
}
