#ifndef GIDS_IO_SERVICE_H
#define GIDS_IO_SERVICE_H

// SSD command service, independent of BaM software costs and PCIe transport.
// Preserves the GPU emulator's effective-rate envelope. Rates cover one SSD;
// sharing this calendar explicitly shares its service capacity.
#include "gids_io_calendar.h"
#include <cstdint>

namespace gids {
namespace io {

inline uint64_t checked_multiply(uint64_t a, uint64_t b) {
  if (a && b > UINT64_MAX / a)
    throw std::overflow_error("I/O service cost overflow");
  return a * b;
}

struct service_envelope {
  uint64_t command_ps = 0;
  uint64_t byte_ps = 0;
  uint64_t latency_ps = 0;
  bool sum_latency = false;
};

inline uint64_t command_due(uint64_t ready_ps, uint64_t bytes,
                            const service_envelope &profile, uint64_t &vclock_ps) {
  const uint64_t cost = std::max(profile.command_ps, checked_multiply(bytes, profile.byte_ps));
  const uint64_t rate_done = cost ? checked_add(std::max(vclock_ps, ready_ps), cost) : ready_ps;
  const uint64_t done = profile.sum_latency ? checked_add(rate_done, profile.latency_ps)
      : std::max(rate_done, checked_add(ready_ps, profile.latency_ps));
  if (cost) vclock_ps = rate_done;  // no idle credit; an ideal command reserves no slot
  return done;
}

}  // namespace io
}  // namespace gids
#endif
