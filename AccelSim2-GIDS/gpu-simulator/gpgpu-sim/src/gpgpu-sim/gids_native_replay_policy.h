#ifndef GIDS_NATIVE_REPLAY_POLICY_H
#define GIDS_NATIVE_REPLAY_POLICY_H

#include <cstdint>

// Address arithmetic shared by the native injector and its standalone tests.
// Logical bytes are tracked separately from the physical sector transaction.
struct gids_native_replay_sector_t {
  std::uint64_t addr;
  unsigned index;
};

inline bool gids_describe_native_replay_sector(
    std::uint64_t addr, unsigned bytes, unsigned sector_bytes,
    unsigned line_bytes, gids_native_replay_sector_t *sector) {
  if (!sector || !sector_bytes || !line_bytes || line_bytes % sector_bytes ||
      !bytes || bytes > sector_bytes || bytes > sector_bytes - addr % sector_bytes)
    return false;
  sector->addr = addr - addr % sector_bytes;
  sector->index = (sector->addr % line_bytes) / sector_bytes;
  return true;
}

#endif
