#ifndef __HOST_UTIL_H_
#define __HOST_UTIL_H_

// GIDS bam_compat shim of BaM include/host_util.h: host fallbacks for the warp
// intrinsics so BaM device helpers parse in a host-only (g++) translation unit.

#include <ctime>

#include "gids_bam_compat.h"

#ifndef __CUDACC__

template <typename T>
inline __host__ void __nanosleep(T ns) {
  struct timespec request, remaining;
  request.tv_sec = 0;
  request.tv_nsec = static_cast<long>(ns);
  nanosleep(&request, &remaining);
}

template <typename T>
inline __host__ T __activemask() {
  return static_cast<T>(1);
}

template <typename T>
inline __host__ int __popc(T v) {
  if (sizeof(T) == 4) return __builtin_popcount(static_cast<unsigned>(v));
  if (sizeof(T) == 8) return __builtin_popcountll(static_cast<unsigned long long>(v));
  return 0;
}

template <typename T>
inline __host__ int __ffs(T v) {
  if (sizeof(T) == 4) return __builtin_ffs(static_cast<int>(v));
  if (sizeof(T) == 8) return __builtin_ffsll(static_cast<long long>(v));
  return 0;
}

template <typename T>
inline __host__ void __syncwarp(T mask) {
  (void)mask;
}

template <typename T>
inline __host__ T __shfl_sync(unsigned mask, T var, int srcLane, int width = 32) {
  (void)mask;
  (void)srcLane;
  (void)width;
  return var;
}

template <typename T>
inline __host__ unsigned int __match_any_sync(unsigned mask, T var) {
  (void)mask;
  (void)var;
  return 1;
}

#endif  // !__CUDACC__

#endif  // __HOST_UTIL_H_
