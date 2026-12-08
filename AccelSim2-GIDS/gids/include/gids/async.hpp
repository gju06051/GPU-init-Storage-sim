#ifndef GIDS_ASYNC_HPP
#define GIDS_ASYNC_HPP
#include <cuda_runtime.h>
#include <cstdint>

// Simulator device-call ABI. The real GPU fallback reports unsupported.
// Volatile assembly and noinline preserve the call for the PTX front-end.
#if defined(__CUDACC__)
extern "C" __device__ __noinline__ inline unsigned long long gids_sim_async_v1(
    unsigned long long op, unsigned long long qp, unsigned long long storage,
    unsigned long long buffer, unsigned long long bytes, unsigned long long depth,
    unsigned long long token, unsigned long long flags) {
  unsigned long long result;
  asm volatile("mov.u64 %0, -1;" : "=l"(result) : "l"(op), "l"(qp), "l"(storage),
      "l"(buffer), "l"(bytes), "l"(depth), "l"(token), "l"(flags) : "memory");
  return result;
}
namespace gids {
struct async_token { unsigned long long value; };
// QP is a configured global backend queue index. Zero token = finite busy;
// all-ones = unsupported/invalid. No implicit blocking submit on a full QP.
__device__ __forceinline__ async_token try_submit_raw(
    unsigned qp, unsigned depth, unsigned long long storage_address,
    void *buffer, unsigned bytes, bool write = false, bool short_generation = false) {
  __threadfence();  // prior buffer stores must be visible before DMA
  return {gids_sim_async_v1(0, qp, storage_address, reinterpret_cast<unsigned long long>(buffer),
                          bytes, depth, 0, (write ? 1 : 0) | (short_generation ? 2 : 0))};
}
// 0 pending, 1 ready/consumed, 2 cancellation drained, -1 invalid/stale/foreign-owner.
__device__ __forceinline__ int poll_raw(unsigned qp, async_token token, bool consume = true) {
  return static_cast<int>(gids_sim_async_v1(consume ? 1 : 2, qp, 0, 0, 0, 0, token.value, 0));
}
__device__ __forceinline__ int cancel_raw(unsigned qp, async_token token) {
  return static_cast<int>(gids_sim_async_v1(3, qp, 0, 0, 0, 0, token.value, 0));
}
__device__ __forceinline__ void wait_raw(unsigned qp, async_token token) {
  int status;
  while ((status = poll_raw(qp, token)) == 0) __nanosleep(32);
  if (status != 1) __trap();
  asm volatile("" ::: "memory");
}
// DMA-buffer access must bypass L1. Concurrent access while a token owns a
// buffer is invalid; .cg keeps unrelated ordinary CUDA memory unchanged.
__device__ __forceinline__ unsigned long long dma_load(const unsigned long long *p) {
  unsigned long long value;
  asm volatile("ld.global.cg.u64 %0, [%1];" : "=l"(value) : "l"(p) : "memory");
  return value;
}
__device__ __forceinline__ void dma_store(unsigned long long *p, unsigned long long value) {
  asm volatile("st.global.cg.u64 [%0], %1;" :: "l"(p), "l"(value) : "memory");
}
}
#endif
#endif
