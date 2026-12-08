#ifndef GIDS_STORAGE_REGISTRY_H
#define GIDS_STORAGE_REGISTRY_H

#include <atomic>
#include <cstdint>
#include <mutex>
#include <vector>

namespace gids {
namespace api {

struct storage_registration {
  std::uint64_t address;
  std::uint64_t bytes;
  std::uint64_t storage_offset;
  std::uint64_t registration_id;
};

// Host lifecycle changes are permitted only at a simulator idle boundary.
// The runtime bridge enforces that boundary; this class provides the validated,
// thread-safe registry and snapshots shared by all memory partitions.
class storage_registry {
 public:
  storage_registry();
  bool configure(std::uint64_t page_size);
  std::uint64_t page_size() const;
  int register_window(std::uint64_t address, std::uint64_t bytes,
                      std::uint64_t requested_offset,
                      std::uint64_t *actual_offset,
                      std::uint64_t *registration_id);
  int unregister_window(std::uint64_t registration_id);
  bool snapshot_if_changed(std::uint64_t *generation,
                           std::vector<storage_registration> *windows) const;

 private:
  struct logical_extent {
    std::uint64_t offset;
    std::uint64_t bytes;
  };
  mutable std::mutex mutex_;
  std::atomic<std::uint64_t> generation_;
  std::uint64_t page_size_;
  std::uint64_t next_offset_;
  std::uint64_t next_id_;
  std::vector<storage_registration> windows_;
  // Never reuse a logical extent: old software/native cache entries may still
  // contain its data after unregister. Virtual addresses may be reused at idle.
  std::vector<logical_extent> reserved_;
};

storage_registry &simulator_storage_registry();

}  // namespace api
}  // namespace gids

#endif
