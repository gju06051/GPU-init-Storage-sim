#ifndef __UTIL_H__
#define __UTIL_H__

// GIDS bam_compat shim of BaM include/util.h.

#include <cstdint>
#include <cstdio>
#include <cstdlib>

#include "gids_bam_compat.h"
#include "host_util.h"
#include "nvm_util.h"

// Same semantics as BaM: report, and exit only when the caller asks (default
// false), so a failing runtime call is logged but does not stop the benchmark.
#define cuda_err_chk(ans) { gpuAssert((ans), __FILE__, __LINE__); }

#ifndef __CUDACC__
inline void gpuAssert(int code, const char *file, int line, bool abort = false) {
  if (code != 0) {
    fprintf(stderr, "Assert: %i %s %d\n", code, file, line);
    if (abort) exit(1);
  }
}
#else
inline void gpuAssert(cudaError_t code, const char *file, int line, bool abort = false) {
  if (code != cudaSuccess) {
    fprintf(stderr, "GPUassert: %s %s %d\n", cudaGetErrorString(code), file, line);
    if (abort) exit(1);
  }
}
#endif

#define CEIL(X, Y, Z) ((X + Y - 1) >> Z)

#ifndef HEXDUMP_COLS
#define HEXDUMP_COLS 16
#endif

// Simulator device printf accepts %u/%d/%f only; hexdump therefore prints
// decimal bytes when compiled for the device.
inline __device__ void hexdump(void *mem, unsigned int len) {
  unsigned int i;
  for (i = 0; i < len + ((len % HEXDUMP_COLS) ? (HEXDUMP_COLS - len % HEXDUMP_COLS) : 0); i++) {
    if (i % HEXDUMP_COLS == 0) printf("\n%u: ", i);
    if (i < len) printf("%u ", 0xFF & ((char *)mem)[i]);
    else printf("   ");
  }
  printf("\n");
}

template <typename T>
void __ignore(T &&) {}

// Warp memcpy, assumes alignment at type T and num is a count in type T.
template <typename T>
inline __device__ void warp_memcpy(T *dest, const T *src, size_t num) {
#if defined(__CUDA_ARCH__)
  uint32_t mask = __activemask();
#else
  uint32_t mask = 1;
#endif
  uint32_t active_cnt = __popc(mask);
  uint32_t lane = lane_id();
  uint32_t prior_mask = lane ? (mask >> (32 - lane)) : 0;  // BaM shifts by 32 on lane 0
  uint32_t prior_count = __popc(prior_mask);
  for (size_t i = prior_count; i < num; i += active_cnt) dest[i] = src[i];
}

#endif  // __UTIL_H__
