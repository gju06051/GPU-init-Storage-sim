#include <cuda_runtime.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>

// Functional probe for the simulator's libcudart entry points that BaM's
// benchmarks call before any storage work: cudaDeviceGetPCIBusId,
// cudaMallocManaged, cudaMemAdvise, cudaMemPrefetchAsync, cudaHostRegister /
// cudaHostUnregister and cudaHostGetDevicePointer on a registered range.
// Under the simulator the registered range is aliased (the host address is
// the device address, and its bytes are snapshotted into simulated memory
// when the device pointer is requested); the kernel below checks that
// snapshot. This is an API correctness regression, not a timing workload.

namespace {

constexpr unsigned kWords = 256;

__global__ void sum_kernel(const unsigned *words, unsigned count,
                           unsigned long long *out) {
  if (threadIdx.x == 0 && blockIdx.x == 0) {
    unsigned long long sum = 0;
    for (unsigned i = 0; i < count; ++i) sum += words[i];
    *out = sum;
  }
}

struct case_tally_t {
  unsigned total = 0;
  unsigned failures = 0;
  void record(const char *name, bool pass, const char *detail) {
    ++total;
    if (!pass) ++failures;
    std::printf("GIDS_CUDART_API_PROBE_CASE name=%s status=%s %s\n", name,
                pass ? "PASS" : "FAIL", detail);
  }
};

void describe(char *detail, size_t size, cudaError_t expected,
              cudaError_t actual) {
  std::snprintf(detail, size, "expected=%d actual=%d (%s)",
                static_cast<int>(expected), static_cast<int>(actual),
                cudaGetErrorString(actual));
}

}  // namespace

int main() {
  case_tally_t tally;
  char detail[256];
  cudaError_t err;

  // cudaDeviceGetPCIBusId: synthetic "domain:bus:device.function" string.
  {
    char id[32];
    std::memset(id, 'x', sizeof(id));
    err = cudaDeviceGetPCIBusId(id, 15, 0);
    std::snprintf(detail, sizeof(detail), "cuda=%d id=%.15s",
                  static_cast<int>(err), id);
    tally.record("pci_bus_id_device0",
                 err == cudaSuccess && std::strcmp(id, "0000:00:00.0") == 0,
                 detail);
    std::memset(id, 'x', sizeof(id));
    err = cudaDeviceGetPCIBusId(id, 5, 0);
    std::snprintf(detail, sizeof(detail), "cuda=%d id=%.5s",
                  static_cast<int>(err), id);
    tally.record("pci_bus_id_truncated_to_len",
                 err == cudaSuccess && std::strcmp(id, "0000") == 0 &&
                     id[5] == 'x',
                 detail);
    err = cudaDeviceGetPCIBusId(id, 0, 0);
    describe(detail, sizeof(detail), cudaErrorInvalidValue, err);
    tally.record("pci_bus_id_zero_len_rejected", err == cudaErrorInvalidValue,
                 detail);
    err = cudaDeviceGetPCIBusId(id, 15, -1);
    describe(detail, sizeof(detail), cudaErrorInvalidDevice, err);
    tally.record("pci_bus_id_bad_device_rejected",
                 err == cudaErrorInvalidDevice, detail);
  }

  // cudaMallocManaged behaves as a device allocation reachable by cudaMemcpy.
  unsigned *managed = nullptr;
  {
    err = cudaMallocManaged(reinterpret_cast<void **>(&managed),
                            kWords * sizeof(unsigned), cudaMemAttachGlobal);
    std::snprintf(detail, sizeof(detail), "cuda=%d ptr=%p",
                  static_cast<int>(err), static_cast<void *>(managed));
    tally.record("malloc_managed_allocates", err == cudaSuccess && managed,
                 detail);
    unsigned pattern[kWords], readback[kWords];
    for (unsigned i = 0; i < kWords; ++i) pattern[i] = 0x1000u + 3u * i;
    std::memset(readback, 0, sizeof(readback));
    bool ok = managed &&
              cudaMemcpy(managed, pattern, sizeof(pattern),
                         cudaMemcpyHostToDevice) == cudaSuccess &&
              cudaMemcpy(readback, managed, sizeof(readback),
                         cudaMemcpyDeviceToHost) == cudaSuccess &&
              std::memcmp(pattern, readback, sizeof(pattern)) == 0;
    tally.record("malloc_managed_memcpy_roundtrip", ok,
                 "H2D then D2H through the managed pointer preserves bytes");
    err = cudaMemAdvise(managed, kWords * sizeof(unsigned),
                        cudaMemAdviseSetReadMostly, 0);
    describe(detail, sizeof(detail), cudaSuccess, err);
    tally.record("mem_advise_noop_succeeds", err == cudaSuccess, detail);
    err = cudaMemPrefetchAsync(managed, kWords * sizeof(unsigned), 0, 0);
    describe(detail, sizeof(detail), cudaSuccess, err);
    tally.record("mem_prefetch_async_noop_succeeds", err == cudaSuccess,
                 detail);
  }

  // cudaHostRegister / cudaHostGetDevicePointer / cudaHostUnregister.
  {
    // aligned_alloc requires the size to be a multiple of the alignment; the
    // probe only uses the first kWords words of the page.
    static_assert(kWords * sizeof(unsigned) <= 4096, "one page of words");
    unsigned *host = static_cast<unsigned *>(std::aligned_alloc(4096, 4096));
    if (host == nullptr) {
      std::fprintf(stderr, "GIDS_CUDART_API_PROBE_ERROR operation=aligned_alloc\n");
      return 2;
    }
    unsigned long long expected_sum = 0;
    for (unsigned i = 0; i < kWords; ++i) {
      host[i] = 0x5000u + 7u * i;
      expected_sum += host[i];
    }
    err = cudaHostRegister(host, kWords * sizeof(unsigned),
                           cudaHostRegisterDefault);
    describe(detail, sizeof(detail), cudaSuccess, err);
    tally.record("host_register_succeeds", err == cudaSuccess, detail);
    err = cudaHostRegister(host, kWords * sizeof(unsigned),
                           cudaHostRegisterDefault);
    describe(detail, sizeof(detail), cudaErrorHostMemoryAlreadyRegistered, err);
    tally.record("host_register_twice_rejected",
                 err == cudaErrorHostMemoryAlreadyRegistered, detail);
    err = cudaHostRegister(nullptr, 16, cudaHostRegisterDefault);
    describe(detail, sizeof(detail), cudaErrorInvalidValue, err);
    tally.record("host_register_null_rejected", err == cudaErrorInvalidValue,
                 detail);

    void *device = nullptr;
    err = cudaHostGetDevicePointer(&device, host, 0);
    std::snprintf(detail, sizeof(detail), "cuda=%d host=%p device=%p",
                  static_cast<int>(err), static_cast<void *>(host), device);
    tally.record("registered_pointer_aliases_itself",
                 err == cudaSuccess && device == static_cast<void *>(host),
                 detail);
    void *interior = nullptr;
    err = cudaHostGetDevicePointer(&interior, host + 64, 0);
    std::snprintf(detail, sizeof(detail), "cuda=%d host=%p device=%p",
                  static_cast<int>(err), static_cast<void *>(host + 64),
                  interior);
    tally.record("registered_interior_pointer_aliases_itself",
                 err == cudaSuccess &&
                     interior == static_cast<void *>(host + 64),
                 detail);

    // A kernel reading through the aliased pointer sees the host snapshot.
    unsigned long long *device_sum = nullptr;
    unsigned long long host_sum = 0;
    bool kernel_ok =
        cudaMalloc(&device_sum, sizeof(*device_sum)) == cudaSuccess &&
        cudaMemset(device_sum, 0, sizeof(*device_sum)) == cudaSuccess;
    if (kernel_ok) {
      sum_kernel<<<1, 32>>>(static_cast<const unsigned *>(device), kWords,
                            device_sum);
      kernel_ok = cudaGetLastError() == cudaSuccess &&
                  cudaDeviceSynchronize() == cudaSuccess &&
                  cudaMemcpy(&host_sum, device_sum, sizeof(host_sum),
                             cudaMemcpyDeviceToHost) == cudaSuccess;
    }
    std::snprintf(detail, sizeof(detail), "expected=%llu actual=%llu",
                  expected_sum, host_sum);
    tally.record("kernel_reads_registered_snapshot",
                 kernel_ok && host_sum == expected_sum, detail);

    err = cudaHostUnregister(host);
    describe(detail, sizeof(detail), cudaSuccess, err);
    tally.record("host_unregister_succeeds", err == cudaSuccess, detail);
    err = cudaHostUnregister(host);
    describe(detail, sizeof(detail), cudaErrorHostMemoryNotRegistered, err);
    tally.record("host_unregister_twice_rejected",
                 err == cudaErrorHostMemoryNotRegistered, detail);
    std::free(host);
  }

  if (tally.failures == 0) {
    std::printf("GIDS_CUDART_API_PROBE PASS cases=%u failures=0\n", tally.total);
    return 0;
  }
  std::printf("GIDS_CUDART_API_PROBE FAIL cases=%u failures=%u\n", tally.total,
              tally.failures);
  return 1;
}
