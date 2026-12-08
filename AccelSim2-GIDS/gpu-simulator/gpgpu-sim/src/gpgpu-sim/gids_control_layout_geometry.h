#ifndef GIDS_CONTROL_LAYOUT_GEOMETRY_H
#define GIDS_CONTROL_LAYOUT_GEOMETRY_H

#include <algorithm>
#include <stdexcept>

namespace gids {
namespace v2 {

// Allocation geometry is independent of active admission/ring capacity. Zero
// retains the legacy allocation policy; a reserved layout must fit every ring.
inline unsigned control_layout_depth(unsigned logical, unsigned reserved) {
  if (reserved && (!logical || logical > reserved))
    throw std::invalid_argument("reserved control layout must cover finite logical depth");
  return reserved ? reserved : std::max(1U, logical);
}

inline unsigned long long layout_fingerprint_add(unsigned long long hash,
                                                 unsigned long long value) {
  for (unsigned byte = 0; byte != 8; ++byte) {
    hash ^= (value >> (byte * 8)) & 255ULL;
    hash *= 1099511628211ULL;
  }
  return hash;
}

}  // namespace v2
}  // namespace gids
#endif
