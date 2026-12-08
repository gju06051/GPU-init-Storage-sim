// Functional regression for the PTX loader's shared-memory layout: a kernel's
// static __shared__ arrays and its extern __shared__ (dynamic) arrays must not
// overlap. CUDA 12 moves a __shared__ variable used by one kernel into that
// kernel's PTX scope, while extern __shared__ stays at module scope; hardware
// puts dynamic shared memory after the kernel's static allocation, and every
// extern __shared__ array of a kernel starts at the same address.
//
// Each kernel writes distinct values to its static and dynamic arrays, then
// reads both back. Kernels differ in static size (none, 36 bytes, 1,200
// bytes, and one array shared with another kernel, which nvcc keeps at module
// scope) so each kernel's dynamic base is checked on its own. Two kernels
// read the dynamic array through a function that is not inlined: ptxas
// compiles a copy of it per calling kernel, with that kernel's base.
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>

#define CHECK(call) do { \
  const cudaError_t error = (call); \
  if (error != cudaSuccess) { \
    std::fprintf(stderr, "%s: %s\n", #call, cudaGetErrorString(error)); \
    std::exit(1); \
  } \
} while (0)

constexpr unsigned threads = 128, blocks = 2;
constexpr unsigned dyn_words = threads;  // dynamic bytes per block: threads * 4

extern __shared__ unsigned dyn[];       // nvcc declares every extern array .align 16
extern __shared__ uint4 dyn16[];        // the same storage as dyn
__shared__ unsigned common_words[5];    // used by two kernels: stays at module scope

// Offsets per block: static array, its bytes, dyn, dyn16; then the mismatch count.
struct layout { unsigned stat, stat_bytes, dyn, dyn16, bad; };

__device__ unsigned shared_offset(const void *p) {
  return static_cast<unsigned>(__cvta_generic_to_shared(p));
}

__device__ __noinline__ unsigned dyn_load(unsigned i) { return dyn[i]; }

// Static words are tagged 0xA..., dynamic words 0xD...; any overlap leaves one
// of the two tags in the other array.
template <unsigned N, bool via_callee = false>
__device__ void check(unsigned *stat, layout *out) {
  const unsigned t = threadIdx.x, b = blockIdx.x;
  for (unsigned i = t; i < N; i += blockDim.x) stat[i] = 0xA0000000u | (b << 16) | i;
  dyn[t] = 0xD0000000u | (b << 16) | t;
  __syncthreads();
  unsigned bad = 0;
  for (unsigned i = t; i < N; i += blockDim.x) bad += stat[i] != (0xA0000000u | (b << 16) | i);
  bad += (via_callee ? dyn_load(t) : dyn[t]) != (0xD0000000u | (b << 16) | t);
  // dyn16 must alias dyn: its first vector holds dyn[0..3]
  if (t == 0) {
    const uint4 v = dyn16[0];
    bad += v.x != (0xD0000000u | (b << 16) | 0) || v.y != (0xD0000000u | (b << 16) | 1) ||
           v.z != (0xD0000000u | (b << 16) | 2) || v.w != (0xD0000000u | (b << 16) | 3);
  }
  atomicAdd(&out[b].bad, bad);
  if (t == 0) {
    out[b].stat = shared_offset(stat);
    out[b].stat_bytes = N * sizeof(unsigned);
    out[b].dyn = shared_offset(dyn);
    out[b].dyn16 = shared_offset(dyn16);
  }
}

__global__ void no_static(layout *out) {
  const unsigned t = threadIdx.x, b = blockIdx.x;
  dyn[t] = 0xD0000000u | (b << 16) | t;
  __syncthreads();
  atomicAdd(&out[b].bad, dyn[t] != (0xD0000000u | (b << 16) | t));
  if (t == 0) {
    out[b].stat = out[b].stat_bytes = 0;
    out[b].dyn = shared_offset(dyn);
    out[b].dyn16 = shared_offset(dyn16);
  }
}

__global__ void small_static(layout *out) {
  __shared__ unsigned words[9];  // 36 bytes, not a multiple of 16
  check<9>(words, out);
}

__global__ void large_static(layout *out) {
  __shared__ unsigned words[300];  // 1,200 bytes
  check<300>(words, out);
}

__global__ void callee_small(layout *out) {
  __shared__ unsigned words[9];
  check<9, true>(words, out);
}

__global__ void callee_large(layout *out) {
  __shared__ unsigned words[300];
  check<300, true>(words, out);
}

__global__ void module_static_a(layout *out) { check<5>(common_words, out); }
__global__ void module_static_b(layout *out) { check<5>(common_words, out); }

int main() {
  struct { const char *name; void (*kernel)(layout *); } kernels[] = {
      {"no_static", no_static}, {"small_static", small_static}, {"large_static", large_static},
      {"callee_small", callee_small}, {"callee_large", callee_large},
      {"module_static_a", module_static_a}, {"module_static_b", module_static_b}};
  layout *d_out, h_out[blocks];
  CHECK(cudaMalloc(&d_out, sizeof(h_out)));
  bool all = true;
  for (const auto &k : kernels) {
    CHECK(cudaMemset(d_out, 0, sizeof(h_out)));
    k.kernel<<<blocks, threads, dyn_words * sizeof(unsigned)>>>(d_out);
    CHECK(cudaGetLastError());
    CHECK(cudaDeviceSynchronize());
    CHECK(cudaMemcpy(h_out, d_out, sizeof(h_out), cudaMemcpyDeviceToHost));
    for (unsigned b = 0; b < blocks; b++) {
      const layout &l = h_out[b];
      const unsigned dyn_bytes = dyn_words * sizeof(unsigned);
      const bool apart = l.stat_bytes == 0 || l.dyn >= l.stat + l.stat_bytes || l.dyn + dyn_bytes <= l.stat;
      const bool ok = l.bad == 0 && apart && l.dyn == l.dyn16 && l.dyn16 % 16 == 0;
      all &= ok;
      std::printf("EXTERN_SHARED %s block=%u static=0x%x+%u dyn=0x%x dyn16=0x%x mismatches=%u %s\n", k.name, b,
                  l.stat, l.stat_bytes, l.dyn, l.dyn16, l.bad, ok ? "PASS" : "FAIL");
    }
  }
  CHECK(cudaFree(d_out));
  std::printf("EXTERN_SHARED %s\n", all ? "PASS" : "FAIL");
  return all ? 0 : 1;
}
