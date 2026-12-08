#include <cuda_runtime.h>
#include <dlfcn.h>
#include <gids/storage_abi.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "gids_sim_alloc.hpp"

// Executable probe for the pre-L2 storage atomic guard
// (GIDS_STORAGE_ATOMIC_POLICY, docs/bam_compat_plan.md). It is the simulator
// side of gids/scripts/test_storage_atomic_guard.py: the Python tests pin the
// source wiring, this binary makes the guard fire.
//
// The typed API (gids::storage_view<T>) has no writable accessor, so a kernel
// cannot obtain an atomic-capable pointer into a storage_array. The probe
// therefore registers a plain cudaMalloc buffer directly through the C ABI
// (gidsSimStorageRegister, resolved with dlsym the way gids/storage.hpp does)
// when GIDS_STORAGE_API_MODE=explicit. In legacy mode it appends the buffer
// to the runner's TSV window file (GIDS_STORAGE_WINDOW_FILE, the historical
// gids_sim_alloc.hpp shim) when one is configured and otherwise relies on the
// GIDS_STORAGE_BASE/SIZE window (SIZE=0: every address). This bypass is
// deliberate and lives only in this probe; it is not a supported API path.
//
// Two kernels run in order: a control kernel that only loads from the
// registered range (must produce the uploaded sum), then a kernel issuing one
// atom.global.add.u32 per lane into that range. Under policy abort the second
// launch terminates the simulator with the documented stderr message; under
// count_only it completes and gids_storage_atomic_diverts is exported. The
// atomic outcome is reported but not judged: whether the RMW is applied is
// exactly what count_only does not model.
//
// Build: `make gids_storage_atomic_guard_probe` in gpu_benchmark/benchmarks/
// prepare (OFFICIAL_MEMORY_NVCCFLAGS, -I../../../gids/include, -ldl;
// depends on src/gids_sim_alloc.hpp and the gids/ API headers). Run:
// gids/scripts/run_storage_atomic_guard_probe.py.

namespace {

constexpr unsigned kWords = 1024;          // one 4 KiB page of unsigned
constexpr unsigned kBytes = kWords * sizeof(unsigned);
constexpr unsigned kControlThreads = 128;
constexpr unsigned kAtomicLanes = 32;
constexpr const char *kMarker = "GIDS_STORAGE_ATOMIC_GUARD_PROBE";

__host__ __device__ inline unsigned word_value(unsigned i) {
  return 0x100u + 3u * i;
}

// Loads only: every thread sums a strided subset and stores one partial into
// native memory. No atomics anywhere in this kernel.
__global__ void control_load_kernel(const unsigned *words, unsigned count,
                                    unsigned long long *partial) {
  unsigned long long sum = 0;
  for (unsigned w = threadIdx.x; w < count; w += blockDim.x) sum += words[w];
  partial[threadIdx.x] = sum;
}

// One atomicAdd per lane, result used -> atom.global.add.u32, each lane to a
// distinct word inside the registered range.
__global__ void atomic_add_kernel(unsigned *words, unsigned *old) {
  old[threadIdx.x] = atomicAdd(&words[threadIdx.x], 1u);
}

void fail(const char *operation, const char *detail) {
  std::fprintf(stderr, "%s_ERROR operation=%s %s\n", kMarker, operation,
               detail);
  std::fflush(stderr);
  std::exit(2);
}

void checked(cudaError_t result, const char *operation) {
  if (result != cudaSuccess) {
    char detail[128];
    std::snprintf(detail, sizeof(detail), "cuda=%s",
                  cudaGetErrorString(result));
    fail(operation, detail);
  }
}

struct case_tally_t {
  unsigned total = 0;
  unsigned failures = 0;
  void record(const char *name, bool pass, const char *detail) {
    ++total;
    if (!pass) ++failures;
    std::printf("%s_CASE name=%s status=%s %s\n", kMarker, name,
                pass ? "PASS" : "FAIL", detail);
    std::fflush(stdout);
  }
};

// The simulator's storage ABI, resolved at run time from the loaded
// libcudart.so exactly as gids::detail::storage_runtime does.
struct storage_abi_t {
  typedef uint32_t (*version_fn)();
  typedef int (*register_fn)(uint64_t, uint64_t, uint64_t, uint64_t *,
                             uint64_t *);
  typedef int (*unregister_fn)(uint64_t);
  version_fn version;
  register_fn register_range;
  unregister_fn unregister_range;
  storage_abi_t()
      : version(reinterpret_cast<version_fn>(
            dlsym(RTLD_DEFAULT, "gidsSimStorageApiVersion"))),
        register_range(reinterpret_cast<register_fn>(
            dlsym(RTLD_DEFAULT, "gidsSimStorageRegister"))),
        unregister_range(reinterpret_cast<unregister_fn>(
            dlsym(RTLD_DEFAULT, "gidsSimStorageUnregister"))) {}
  bool resolved() const {
    return version && register_range && unregister_range &&
           version() == GIDS_STORAGE_API_VERSION;
  }
};

bool explicit_mode() {
  const char *mode = std::getenv("GIDS_STORAGE_API_MODE");
  return mode && std::strcmp(mode, "explicit") == 0;
}

}  // namespace

int main() {
  const bool explicit_api = explicit_mode();
  std::vector<unsigned> pattern(kWords);
  unsigned long long expected_sum = 0;
  for (unsigned i = 0; i < kWords; ++i) {
    pattern[i] = word_value(i);
    expected_sum += pattern[i];
  }

  unsigned *words = nullptr;
  unsigned long long *partial = nullptr;
  unsigned *old = nullptr;
  checked(cudaMalloc(reinterpret_cast<void **>(&words), kBytes),
          "cudaMalloc words");
  checked(cudaMalloc(reinterpret_cast<void **>(&partial),
                     kControlThreads * sizeof(unsigned long long)),
          "cudaMalloc partial");
  checked(cudaMalloc(reinterpret_cast<void **>(&old),
                     kAtomicLanes * sizeof(unsigned)),
          "cudaMalloc old");
  checked(cudaMemcpy(words, pattern.data(), kBytes, cudaMemcpyHostToDevice),
          "cudaMemcpy words H2D");
  checked(cudaMemset(partial, 0, kControlThreads * sizeof(unsigned long long)),
          "cudaMemset partial");
  checked(cudaMemset(old, 0, kAtomicLanes * sizeof(unsigned)), "cudaMemset old");

  // Registration. The ABI refuses a busy simulator, so synchronize first (the
  // same ownership boundary gids::storage_array::allocate establishes).
  storage_abi_t abi;
  uint64_t registration_id = 0;
  uint64_t storage_offset = 0;
  const uint64_t address =
      static_cast<uint64_t>(reinterpret_cast<std::uintptr_t>(words));
  if (explicit_api) {
    if (!abi.resolved()) {
      fail("dlsym", "gidsSimStorage* ABI not exported by the loaded libcudart");
    }
    checked(cudaDeviceSynchronize(), "cudaDeviceSynchronize before register");
    const int status = abi.register_range(address, kBytes,
                                          GIDS_STORAGE_AUTO_OFFSET,
                                          &storage_offset, &registration_id);
    if (status != GIDS_STORAGE_SUCCESS) {
      char detail[128];
      std::snprintf(detail, sizeof(detail), "status=%d address=0x%llx bytes=%u",
                    status, static_cast<unsigned long long>(address), kBytes);
      fail("gidsSimStorageRegister", detail);
    }
    std::printf("%s_REGISTRATION mode=explicit address=0x%llx bytes=%u "
                "storage_offset=%llu registration_id=%llu\n",
                kMarker, static_cast<unsigned long long>(address), kBytes,
                static_cast<unsigned long long>(storage_offset),
                static_cast<unsigned long long>(registration_id));
  } else {
    // Legacy mode: append the buffer to the TSV window file when the runner
    // configured one (--gids-storage-window-file auto); otherwise the
    // GIDS_STORAGE_BASE/SIZE window (SIZE=0 means every address) must cover
    // the buffer and nothing is registered here.
    const char *window_file = std::getenv("GIDS_STORAGE_WINDOW_FILE");
    const bool tsv_window = window_file && window_file[0];
    if (tsv_window &&
        gids_sim::register_storage_window(words, kBytes, 0, "guard_probe") != 0) {
      fail("register_storage_window", "GIDS_STORAGE_WINDOW_FILE not writable");
    }
    std::printf("%s_REGISTRATION mode=legacy address=0x%llx bytes=%u "
                "window=%s\n",
                kMarker, static_cast<unsigned long long>(address), kBytes,
                tsv_window ? "GIDS_STORAGE_WINDOW_FILE" : "GIDS_STORAGE_BASE/SIZE");
  }
  std::fflush(stdout);

  case_tally_t tally;
  char detail[256];

  // (1) Control: loads only.
  control_load_kernel<<<1, kControlThreads>>>(words, kWords, partial);
  checked(cudaGetLastError(), "launch control_load_kernel");
  checked(cudaDeviceSynchronize(), "cudaDeviceSynchronize control");
  std::vector<unsigned long long> host_partial(kControlThreads, 0);
  checked(cudaMemcpy(host_partial.data(), partial,
                     kControlThreads * sizeof(unsigned long long),
                     cudaMemcpyDeviceToHost),
          "cudaMemcpy partial D2H");
  unsigned long long actual_sum = 0;
  for (unsigned i = 0; i < kControlThreads; ++i) actual_sum += host_partial[i];
  std::snprintf(detail, sizeof(detail), "expected=%llu actual=%llu",
                expected_sum, actual_sum);
  tally.record("control_load_sum", actual_sum == expected_sum, detail);

  // (2) Atomic into the registered range. Under policy abort the simulator
  // terminates the process inside this launch; nothing below runs.
  std::printf("%s_ATOMIC_LAUNCH lanes=%u address=0x%llx\n", kMarker,
              kAtomicLanes, static_cast<unsigned long long>(address));
  std::fflush(stdout);
  atomic_add_kernel<<<1, kAtomicLanes>>>(words, old);
  checked(cudaGetLastError(), "launch atomic_add_kernel");
  checked(cudaDeviceSynchronize(), "cudaDeviceSynchronize atomic");
  std::vector<unsigned> host_words(kWords, 0), host_old(kAtomicLanes, 0);
  checked(cudaMemcpy(host_words.data(), words, kBytes, cudaMemcpyDeviceToHost),
          "cudaMemcpy words D2H");
  checked(cudaMemcpy(host_old.data(), old, kAtomicLanes * sizeof(unsigned),
                     cudaMemcpyDeviceToHost),
          "cudaMemcpy old D2H");
  unsigned incremented = 0, returned_old = 0, untouched_tail = 0;
  for (unsigned i = 0; i < kAtomicLanes; ++i) {
    if (host_words[i] == pattern[i] + 1u) ++incremented;
    if (host_old[i] == pattern[i]) ++returned_old;
  }
  for (unsigned i = kAtomicLanes; i < kWords; ++i) {
    if (host_words[i] == pattern[i]) ++untouched_tail;
  }
  // Observed, not judged: count_only documents that the RMW may be dropped.
  std::printf("%s_ATOMIC_OBSERVED lanes=%u incremented=%u returned_old=%u "
              "untouched_tail=%u of %u\n",
              kMarker, kAtomicLanes, incremented, returned_old, untouched_tail,
              kWords - kAtomicLanes);
  std::fflush(stdout);

  if (explicit_api) {
    checked(cudaDeviceSynchronize(), "cudaDeviceSynchronize before unregister");
    const int status = abi.unregister_range(registration_id);
    std::snprintf(detail, sizeof(detail), "status=%d registration_id=%llu",
                  status, static_cast<unsigned long long>(registration_id));
    tally.record("unregister_succeeds", status == GIDS_STORAGE_SUCCESS, detail);
  }
  checked(cudaFree(words), "cudaFree words");
  checked(cudaFree(partial), "cudaFree partial");
  checked(cudaFree(old), "cudaFree old");

  if (tally.failures == 0) {
    std::printf("%s PASS cases=%u failures=0\n", kMarker, tally.total);
    std::fflush(stdout);
    return 0;
  }
  std::printf("%s FAIL cases=%u failures=%u\n", kMarker, tally.total,
              tally.failures);
  std::fflush(stdout);
  return 1;
}
