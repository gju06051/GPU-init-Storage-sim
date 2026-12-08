#include "gids_storage_registry.h"

#include <algorithm>
#include <limits>

namespace gids {
namespace api {
namespace {
bool overlap(std::uint64_t a, std::uint64_t a_bytes, std::uint64_t b,
             std::uint64_t b_bytes) {
  // All admitted extents have already passed non-wrapping range checks.
  return a < b + b_bytes && b < a + a_bytes;
}
}  // namespace

storage_registry::storage_registry()
    : generation_(1), page_size_(0), next_offset_(0), next_id_(1) {}

bool storage_registry::configure(std::uint64_t page_size) {
  std::lock_guard<std::mutex> lock(mutex_);
  if (page_size == 0 || (page_size_ != 0 && page_size_ != page_size))
    return false;
  page_size_ = page_size;
  return true;
}

std::uint64_t storage_registry::page_size() const {
  std::lock_guard<std::mutex> lock(mutex_);
  return page_size_;
}

int storage_registry::register_window(std::uint64_t address,
                                      std::uint64_t bytes,
                                      std::uint64_t requested_offset,
                                      std::uint64_t *actual_offset,
                                      std::uint64_t *registration_id) {
  std::lock_guard<std::mutex> lock(mutex_);
  const std::uint64_t limit = std::numeric_limits<std::uint64_t>::max();
  if (page_size_ == 0) return 2;
  if (!actual_offset || !registration_id || actual_offset == registration_id ||
      address == 0 || bytes == 0 || bytes > limit - address ||
      bytes > limit - (page_size_ - 1))
    return 1;
  const std::uint64_t rounded =
      ((bytes + page_size_ - 1) / page_size_) * page_size_;
  const std::uint64_t offset =
      requested_offset == limit ? next_offset_ : requested_offset;
  if (offset % page_size_ != 0 || rounded > limit - offset) return 1;
  for (const storage_registration &window : windows_) {
    if (overlap(address, bytes, window.address, window.bytes)) return 1;
  }
  for (const logical_extent &extent : reserved_) {
    if (overlap(offset, rounded, extent.offset, extent.bytes)) return 1;
  }
  if (next_id_ == limit || generation_.load() == limit) return 4;
  // Reserve both capacities before mutating to keep allocation failure atomic.
  windows_.reserve(windows_.size() + 1);
  reserved_.reserve(reserved_.size() + 1);
  windows_.push_back({address, bytes, offset, next_id_});
  reserved_.push_back({offset, rounded});
  *actual_offset = offset;
  *registration_id = next_id_++;
  next_offset_ = std::max(next_offset_, offset + rounded);
  generation_.fetch_add(1, std::memory_order_release);
  return 0;
}

int storage_registry::unregister_window(std::uint64_t registration_id) {
  std::lock_guard<std::mutex> lock(mutex_);
  if (page_size_ == 0) return 2;
  const auto found = std::find_if(
      windows_.begin(), windows_.end(),
      [registration_id](const storage_registration &window) {
        return window.registration_id == registration_id;
      });
  if (found == windows_.end()) return 1;
  if (generation_.load() == std::numeric_limits<std::uint64_t>::max()) return 4;
  windows_.erase(found);
  generation_.fetch_add(1, std::memory_order_release);
  return 0;
}

bool storage_registry::snapshot_if_changed(
    std::uint64_t *generation,
    std::vector<storage_registration> *windows) const {
  if (!generation || !windows ||
      *generation == generation_.load(std::memory_order_acquire))
    return false;
  std::lock_guard<std::mutex> lock(mutex_);
  *windows = windows_;
  *generation = generation_.load(std::memory_order_relaxed);
  return true;
}

storage_registry &simulator_storage_registry() {
  static storage_registry registry;
  return registry;
}

}  // namespace api
}  // namespace gids
