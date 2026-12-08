#ifndef GIDS_BAM_API_CAPACITY_HPP
#define GIDS_BAM_API_CAPACITY_HPP

// Host-only requested-allocation ledger for the synthetic BaM API workload.
// This is an opt-in frontend admission check, NOT a global cudaMalloc guard.
// Native bytes omit allocator padding; reserved bytes are a caller estimate of
// other resident state/overheads. Storage's functional simulator backing is not
// counted as modeled native HBM residency.
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace gids_bam_capacity {
typedef std::uint64_t bytes_t;

inline bytes_t add(bytes_t a, bytes_t b) {
  if (b > std::numeric_limits<bytes_t>::max() - a)
    throw std::overflow_error("capacity byte sum overflow");
  return a + b;
}

inline bytes_t multiply(bytes_t a, bytes_t b) {
  if (a && b > std::numeric_limits<bytes_t>::max() / a)
    throw std::overflow_error("capacity byte product overflow");
  return a * b;
}

inline bytes_t round_up(bytes_t value, bytes_t quantum) {
  if (!quantum) throw std::invalid_argument("capacity rounding quantum is zero");
  const bytes_t remainder = value % quantum;
  return remainder ? add(value, quantum - remainder) : value;
}

inline bytes_t effective_cache_bytes(bytes_t requested, bytes_t page_bytes,
                                     bytes_t page_override = 0) {
  if (!page_bytes) throw std::invalid_argument("cache page size is zero");
  if (page_override) return multiply(page_override, page_bytes);
  return requested ? round_up(requested, page_bytes) : page_bytes;
}

struct Array {
  std::string name;
  bool immutable_input;
  bool storage;
  bytes_t elements;
  bytes_t element_bytes;
  bytes_t logical_bytes;
  bytes_t native_resident_bytes;
  bytes_t storage_functional_backing_bytes;
  bytes_t storage_logical_page_rounded_bytes;
  bytes_t storage_page_rounded_bytes;
};

struct Budget {
  bool configured = false;
  bytes_t hbm_bytes = 0;
  bytes_t cache_bytes = 0;
  bytes_t reserved_bytes = 0;
};

struct Ledger {
  explicit Ledger(bytes_t page_size, bytes_t cache_size)
      : page_bytes(page_size), cache_capacity_bytes(cache_size) {
    if (!page_bytes || !cache_capacity_bytes || cache_capacity_bytes % page_bytes)
      throw std::invalid_argument("cache capacity must be positive whole pages");
  }

  void append(const std::string &name, bytes_t elements, bytes_t element_size,
              bool immutable, bool in_storage) {
    if (name.empty() || !elements || !element_size)
      throw std::invalid_argument("capacity array needs a name and nonzero shape");
    if (!immutable && in_storage)
      throw std::invalid_argument("mutable arrays cannot use read-only storage");
    for (const Array &array : arrays)
      if (array.name == name) throw std::invalid_argument("duplicate capacity array: " + name);
    const bytes_t logical = multiply(elements, element_size);
    const bytes_t backing = in_storage ? round_up(logical, 128) : 0;
    const bytes_t logical_pages = in_storage ? round_up(logical, page_bytes) : 0;
    const bytes_t backing_pages = in_storage ? round_up(backing, page_bytes) : 0;
    const Array array = {name, immutable, in_storage, elements, element_size, logical,
                         in_storage ? 0 : logical, backing, logical_pages, backing_pages};
    // Compute before mutation so an overflow never leaves a partial ledger.
    const bytes_t next_input = add(immutable_input_bytes, immutable ? logical : 0);
    const bytes_t next_mutable = add(mutable_state_bytes, immutable ? 0 : logical);
    const bytes_t next_workload = add(workload_allocation_bytes, logical);
    const bytes_t next_native = add(native_resident_bytes, array.native_resident_bytes);
    const bytes_t next_storage = add(storage_logical_bytes, in_storage ? logical : 0);
    const bytes_t next_backing = add(storage_functional_backing_bytes, backing);
    const bytes_t next_logical_pages = add(storage_logical_page_rounded_bytes, logical_pages);
    const bytes_t next_pages = add(storage_page_rounded_bytes, backing_pages);
    arrays.push_back(array);
    immutable_input_bytes = next_input;
    mutable_state_bytes = next_mutable;
    workload_allocation_bytes = next_workload;
    native_resident_bytes = next_native;
    storage_logical_bytes = next_storage;
    storage_functional_backing_bytes = next_backing;
    storage_logical_page_rounded_bytes = next_logical_pages;
    storage_page_rounded_bytes = next_pages;
  }

  bytes_t native_and_cache_bytes() const {
    return add(native_resident_bytes, cache_capacity_bytes);
  }

  bytes_t admit(const Budget &budget) const {
    if (!budget.configured) return 0;
    if (!budget.hbm_bytes || !budget.cache_bytes)
      throw std::invalid_argument("HBM and declared cache budgets must be positive");
    if (budget.cache_bytes != cache_capacity_bytes)
      throw std::invalid_argument("--cache-bytes differs from effective GIDS cache-slot capacity");
    const bytes_t required = add(native_and_cache_bytes(), budget.reserved_bytes);
    if (required > budget.hbm_bytes)
      throw std::invalid_argument("HBM frontend budget exceeded before CUDA allocation: requested_native=" +
          std::to_string(native_resident_bytes) + " cache=" + std::to_string(cache_capacity_bytes) +
          " reserved=" + std::to_string(budget.reserved_bytes) +
          " required=" + std::to_string(required) + " budget=" + std::to_string(budget.hbm_bytes));
    return required;
  }

  bytes_t page_bytes;
  bytes_t cache_capacity_bytes;
  std::vector<Array> arrays;
  bytes_t immutable_input_bytes = 0;
  bytes_t mutable_state_bytes = 0;
  bytes_t workload_allocation_bytes = 0;
  bytes_t native_resident_bytes = 0;
  bytes_t storage_logical_bytes = 0;
  bytes_t storage_functional_backing_bytes = 0;
  bytes_t storage_logical_page_rounded_bytes = 0;
  bytes_t storage_page_rounded_bytes = 0;
};
}  // namespace gids_bam_capacity
#endif
