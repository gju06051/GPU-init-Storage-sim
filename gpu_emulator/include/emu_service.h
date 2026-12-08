// SSD service-envelope arithmetic shared by the CUDA kernel and host tests.
// The caller reserves cost_ps on one shared virtual clock per device, advancing
// it to at least the fetch time first (idle time must not bank rate credit).
#pragma once
#include <cstdint>

#ifdef __CUDACC__
#define EMU_SERVICE_INLINE __host__ __device__ __forceinline__
#else
#define EMU_SERVICE_INLINE inline
#endif

namespace emu {
namespace service {

EMU_SERVICE_INLINE uint64_t cost_ps(uint64_t bytes, uint64_t ps_per_cmd, uint64_t ps_per_byte) {
    const uint64_t bandwidth_cost = bytes * ps_per_byte;
    return bandwidth_cost > ps_per_cmd ? bandwidth_cost : ps_per_cmd;
}

// rate_end_ps is relative to base_ns, after reserving this command's cost.
EMU_SERVICE_INLINE uint64_t due_ns(uint64_t fetch_ns, uint64_t base_ns, uint64_t rate_end_ps,
                                  uint64_t latency_ns, bool sum) {
    const uint64_t rate_done = base_ns + rate_end_ps / 1000 + (rate_end_ps % 1000 != 0);
    const uint64_t lat_done = fetch_ns + latency_ns;
    return sum ? rate_done + latency_ns : (rate_done > lat_done ? rate_done : lat_done);
}

}  // namespace service
}  // namespace emu
#undef EMU_SERVICE_INLINE
