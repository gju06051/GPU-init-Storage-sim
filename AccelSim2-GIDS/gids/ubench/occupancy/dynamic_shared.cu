// CTA residency bounded by shared memory: a kernel's static bytes, the
// launch's dynamic bytes and the driver's per-CTA reserve. Each case launches
// 16 CTAs of 128 threads per SM (the thread limit), so every SM fills to its
// limit; each CTA counts itself in a per-SM counter while it holds its shared
// memory (spinning SPIN clock64 ticks), and the counter's peak on an SM is the
// number of CTAs that were resident there at once.
//
// The expected count is CUDA 12.3's occupancy calculator (cuda_occupancy.h,
// header-only host code) on the A100's documented properties: 164 KB of
// shared memory per SM, a CTA allocated roundup(static + dynamic + 1 KB,
// 128 B), at most 32 CTAs, 2048 threads and 65536 registers per SM, 48 KB per
// CTA without opt-in. The cases sit on the boundaries that tell the reserve
// and the 128-byte rounding apart (comments: CTAs per SM with each rule).
//
// It prints one `DYNAMIC_SHARED` line per case with the expected count, the
// runtime's cudaOccupancyMaxActiveBlocksPerMultiprocessor, the lowest and
// highest peak over the SMs and the shared words read back wrong, and exits 1
// if any case differs. usage: dynamic_shared [SPIN] (default 16000 ticks,
// 4000 simulator cycles; a GPU needs ~20000000).
#include <cuda_occupancy.h>
#include <cuda_runtime.h>
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <vector>

#define CHECK(call) do { \
  const cudaError_t error = (call); \
  if (error != cudaSuccess) { \
    std::fprintf(stderr, "%s: %s\n", #call, cudaGetErrorString(error)); \
    std::exit(1); \
  } \
} while (0)

constexpr unsigned threads = 128, ctas_per_sm = 16, static_words = 2048;  // 8 KB static

extern __shared__ unsigned dyn[];

__device__ unsigned smid() {
  unsigned id;
  asm volatile("mov.u32 %0, %%smid;" : "=r"(id));
  return id;
}

// Writes a tag per word of `words` shared words and counts the words read back
// wrong (an array that overlaps another, or storage the CTA does not have).
__device__ unsigned touch(unsigned *words, unsigned n, unsigned tag) {
  for (unsigned i = threadIdx.x; i < n; i += blockDim.x) words[i] = tag ^ (blockIdx.x << 16) ^ i;
  __syncthreads();
  unsigned bad = 0;
  for (unsigned i = threadIdx.x; i < n; i += blockDim.x) bad += words[i] != (tag ^ (blockIdx.x << 16) ^ i);
  return bad;
}

// One thread per CTA counts the CTA as resident on its SM, spins, and leaves;
// the rest wait at the barrier, so the CTA's resources stay held throughout.
__device__ void hold(unsigned *live, unsigned *peak, long long spin) {
  if (threadIdx.x == 0) {
    const unsigned sm = smid();
    atomicMax(&peak[sm], atomicAdd(&live[sm], 1) + 1);
    const long long start = clock64();
    while (clock64() - start < spin) {
    }
    atomicSub(&live[sm], 1);
  }
  __syncthreads();
}

__global__ void dynamic_only(unsigned *live, unsigned *peak, unsigned *bad, unsigned dyn_words, long long spin) {
  const unsigned wrong = touch(dyn, dyn_words, 0xD0000000u);
  if (wrong) atomicAdd(bad, wrong);
  hold(live, peak, spin);
}

__global__ void static_8k(unsigned *live, unsigned *peak, unsigned *bad, unsigned dyn_words, long long spin) {
  __shared__ unsigned stat[static_words];
  const unsigned wrong = touch(stat, static_words, 0xA0000000u) + touch(dyn, dyn_words, 0xD0000000u);
  if (wrong) atomicAdd(bad, wrong);
  hold(live, peak, spin);
}

typedef void (*kernel_t)(unsigned *, unsigned *, unsigned *, unsigned, long long);

struct probe_case {
  const char *name;
  kernel_t kernel;
  unsigned dynamic;  // bytes, a multiple of 4
};

// A100 (sm_80) as documented: cudaDevAttr* values of an A100 80GB PCIe.
cudaOccDeviceProp a100() {
  cudaOccDeviceProp p;
  p.computeMajor = 8;
  p.computeMinor = 0;
  p.maxThreadsPerBlock = 1024;
  p.maxThreadsPerMultiprocessor = 2048;
  p.regsPerBlock = 65536;
  p.regsPerMultiprocessor = 65536;
  p.warpSize = 32;
  p.sharedMemPerBlock = 49152;
  p.sharedMemPerMultiprocessor = 167936;  // 164 KB
  p.numSms = 108;
  p.sharedMemPerBlockOptin = 166912;      // 163 KB
  p.reservedSharedMemPerBlock = 1024;
  return p;
}

int expected(const cudaFuncAttributes &attr, unsigned dynamic) {
  cudaOccFuncAttributes f;
  f.maxThreadsPerBlock = 1024;
  f.numRegs = attr.numRegs;
  f.sharedSizeBytes = attr.sharedSizeBytes;
  f.numBlockBarriers = 1;
  const cudaOccDeviceProp props = a100();
  cudaOccDeviceState state;
  cudaOccResult result;
  if (cudaOccMaxActiveBlocksPerMultiprocessor(&result, &props, &f, &state, threads, dynamic) != CUDA_OCC_SUCCESS)
    return -1;
  return result.activeBlocksPerMultiprocessor;
}

int main(int argc, char **argv) {
  const long long spin = argc > 1 ? std::atoll(argv[1]) : 16000;
  // CTAs per SM: calculator (reserve and 128 B) / reserve without rounding / static + dynamic only.
  const probe_case cases[] = {
      {"no_shared", dynamic_only, 0},           // 16 / 16 / 16: threads bind, no shared memory
      {"dyn_100", dynamic_only, 100},           // 16 / 16 / 16: 1152 B allocated
      {"dyn_20480", dynamic_only, 20480},       //  7 /  7 /  8: 21504 B
      {"dyn_32520", dynamic_only, 32520},       //  4 /  5 /  5: 33544 B rounds up to 33664
      {"dyn_32768", dynamic_only, 32768},       //  4 /  4 /  5: 33792 B
      {"dyn_41984", dynamic_only, 41984},       //  3 /  3 /  4: 43008 B
      {"dyn_49152", dynamic_only, 49152},       //  3 /  3 /  3: 50176 B, the most without opt-in
      {"static_8k", static_8k, 0},              // 16 / 16 / 16: 9216 B, threads bind
      {"static_8k_dyn_24576", static_8k, 24576}, //  4 /  4 /  5: 8192 + 24576 + 1024 = 33792 B
  };
  int device = 0, sms = 0;
  CHECK(cudaGetDevice(&device));
  CHECK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device));
  // %smid can exceed the SM count on a GPU with disabled SMs; size by a bound.
  const unsigned slots = 256;
  unsigned *live, *peak, *bad;
  CHECK(cudaMalloc(&live, slots * sizeof(unsigned)));
  CHECK(cudaMalloc(&peak, slots * sizeof(unsigned)));
  CHECK(cudaMalloc(&bad, sizeof(unsigned)));
  int failures = 0;
  for (const probe_case &c : cases) {
    cudaFuncAttributes attr;
    CHECK(cudaFuncGetAttributes(&attr, c.kernel));
    int runtime = 0;
    CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&runtime, c.kernel, threads, c.dynamic));
    const int want = expected(attr, c.dynamic);
    CHECK(cudaMemset(live, 0, slots * sizeof(unsigned)));
    CHECK(cudaMemset(peak, 0, slots * sizeof(unsigned)));
    CHECK(cudaMemset(bad, 0, sizeof(unsigned)));
    const unsigned grid = ctas_per_sm * sms;
    c.kernel<<<grid, threads, c.dynamic>>>(live, peak, bad, c.dynamic / 4, spin);
    CHECK(cudaGetLastError());
    CHECK(cudaDeviceSynchronize());
    std::vector<unsigned> host_live(slots), host_peak(slots);
    unsigned host_bad = 0;
    CHECK(cudaMemcpy(host_live.data(), live, slots * sizeof(unsigned), cudaMemcpyDeviceToHost));
    CHECK(cudaMemcpy(host_peak.data(), peak, slots * sizeof(unsigned), cudaMemcpyDeviceToHost));
    CHECK(cudaMemcpy(&host_bad, bad, sizeof(unsigned), cudaMemcpyDeviceToHost));
    unsigned lo = ~0u, hi = 0, used = 0, left = 0;
    for (unsigned s = 0; s < slots; ++s) {
      left += host_live[s];
      if (!host_peak[s]) continue;
      ++used;
      lo = std::min(lo, host_peak[s]);
      hi = std::max(hi, host_peak[s]);
    }
    const bool pass = want > 0 && runtime == want && lo == (unsigned)want && hi == (unsigned)want &&
                      used == (unsigned)sms && host_bad == 0 && left == 0;
    failures += !pass;
    std::printf("DYNAMIC_SHARED case=%s static=%zu dynamic=%u regs=%d block=%u grid=%u sms_used=%u expected=%d "
                "runtime=%d peak_min=%u peak_max=%u bad=%u %s\n",
                c.name, attr.sharedSizeBytes, c.dynamic, attr.numRegs, threads, grid, used, want, runtime, lo, hi,
                host_bad, pass ? "PASS" : "FAIL");
  }
  std::printf("DYNAMIC_SHARED %s (%d of %zu cases differ)\n", failures ? "FAIL" : "PASS", failures,
              sizeof(cases) / sizeof(cases[0]));
  return failures ? 1 : 0;
}
