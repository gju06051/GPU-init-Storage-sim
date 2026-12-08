// CPU-only arithmetic/admission checks. No CUDA or simulator timing evidence.
#include "gids_bam_api_capacity.hpp"

#include <cassert>
#include <functional>
#include <limits>
#include <string>

using namespace gids_bam_capacity;

template <typename Error> static void rejects(const std::function<void()> &function) {
  bool rejected = false;
  try { function(); } catch (const Error &) { rejected = true; }
  assert(rejected);
}

static Ledger graph(bool rows_storage, bool columns_storage) {
  Ledger result(4096, 1048576);
  result.append("row_offsets", 257, 8, true, rows_storage);
  result.append("col_indices", 1024, 8, true, columns_storage);
  result.append("state_current", 256, 4, false, false);
  result.append("state_next", 256, 4, false, false);
  return result;
}

static Budget budget(bytes_t hbm, bytes_t cache = 1048576, bytes_t reserve = 64) {
  Budget result;
  result.configured = true;
  result.hbm_bytes = hbm;
  result.cache_bytes = cache;
  result.reserved_bytes = reserve;
  return result;
}

int main(int argc, char **argv) {
  assert(argc == 2);
  const std::string name = argv[1];
  const bytes_t maximum = std::numeric_limits<bytes_t>::max();
  if (name == "arithmetic") {
    assert(add(0, 0) == 0 && add(3, 7) == 10);
    assert(multiply(0, maximum) == 0 && multiply(8, 257) == 2056);
    assert(round_up(0, 4096) == 0 && round_up(4096, 4096) == 4096);
    assert(round_up(4097, 4096) == 8192 && round_up(2056, 128) == 2176);
    rejects<std::overflow_error>([&] { add(maximum, 1); });
    rejects<std::overflow_error>([&] { multiply(maximum, 2); });
    rejects<std::overflow_error>([&] { round_up(maximum, 128); });
    rejects<std::invalid_argument>([] { round_up(1, 0); });
  } else if (name == "memory") {
    const Ledger value = graph(false, false);
    assert(value.immutable_input_bytes == 10248);
    assert(value.mutable_state_bytes == 2048);
    assert(value.workload_allocation_bytes == 12296);
    assert(value.native_resident_bytes == 12296);
    assert(value.storage_logical_bytes == 0);
    assert(value.storage_functional_backing_bytes == 0);
    assert(value.storage_page_rounded_bytes == 0);
  } else if (name == "mixed") {
    const Ledger value = graph(false, true);
    assert(value.native_resident_bytes == 4104);
    assert(value.storage_logical_bytes == 8192);
    assert(value.storage_functional_backing_bytes == 8192);
    assert(value.storage_page_rounded_bytes == 8192);
    assert(value.native_resident_bytes + value.storage_logical_bytes == value.workload_allocation_bytes);
  } else if (name == "storage") {
    const Ledger value = graph(true, true);
    assert(value.native_resident_bytes == 2048);
    assert(value.storage_logical_bytes == 10248);
    assert(value.storage_functional_backing_bytes == 10368);
    assert(value.storage_logical_page_rounded_bytes == 12288);
    assert(value.storage_page_rounded_bytes == 12288);
    assert(value.arrays[0].logical_bytes == 2056);
    assert(value.arrays[0].storage_functional_backing_bytes == 2176);
    assert(value.arrays[2].native_resident_bytes == 1024);
  } else if (name == "short_backing") {
    Ledger value(64, 4096);
    value.append("values", 1, 8, true, true);
    assert(value.storage_logical_bytes == 8);
    assert(value.storage_functional_backing_bytes == 128);
    assert(value.storage_logical_page_rounded_bytes == 64);
    assert(value.storage_page_rounded_bytes == 128);
  } else if (name == "admission_boundary") {
    const Ledger value = graph(false, true);
    const bytes_t required = 4104 + 1048576 + 64;
    assert(value.admit(budget(required)) == required);
    rejects<std::invalid_argument>([&] { value.admit(budget(required - 1)); });
    assert(value.admit(budget(required - 64, 1048576, 0)) == required - 64);
  } else if (name == "storage_excluded_from_residency") {
    Ledger value(4096, 1048576);
    value.append("large_storage_input", 100ULL * 1024 * 1024, 1, true, true);
    value.append("output", 1, 8, false, false);
    const Budget supplied = budget(2ULL * 1024 * 1024);
    assert(value.immutable_input_bytes > supplied.hbm_bytes);
    assert(value.admit(supplied) == 1048576 + 8 + 64);
    assert(value.storage_functional_backing_bytes > supplied.hbm_bytes);
  } else if (name == "cache_configuration") {
    assert(effective_cache_bytes(4097, 4096) == 8192);
    assert(effective_cache_bytes(0, 4096) == 4096);
    assert(effective_cache_bytes(4097, 4096, 3) == 12288);
    assert(effective_cache_bytes(maximum, 4096, 2) == 8192);
    rejects<std::overflow_error>([&] { effective_cache_bytes(maximum, 4096); });
    rejects<std::overflow_error>([&] { effective_cache_bytes(0, 4096, maximum); });
    rejects<std::invalid_argument>([] { effective_cache_bytes(4096, 0); });
    rejects<std::invalid_argument>([] { Ledger value(4096, 8193); });
    rejects<std::invalid_argument>([] { Ledger value(0, 4096); });
  } else if (name == "invalid_budget") {
    const Ledger value = graph(false, true);
    rejects<std::invalid_argument>([&] { value.admit(budget(2000000, 4096)); });
    rejects<std::invalid_argument>([&] { value.admit(budget(0)); });
    rejects<std::invalid_argument>([&] { value.admit(budget(2000000, 0)); });
    rejects<std::overflow_error>([&] { value.admit(budget(maximum, 1048576, maximum)); });
  } else if (name == "invalid_array") {
    Ledger value(4096, 1048576);
    rejects<std::invalid_argument>([&] { value.append("state", 10, 4, false, true); });
    rejects<std::invalid_argument>([&] { value.append("", 1, 4, true, false); });
    rejects<std::invalid_argument>([&] { value.append("zero", 0, 4, true, false); });
    rejects<std::invalid_argument>([&] { value.append("zero", 1, 0, true, false); });
    assert(value.arrays.empty() && value.workload_allocation_bytes == 0);
    value.append("values", 1, 8, true, false);
    rejects<std::invalid_argument>([&] { value.append("values", 1, 8, true, false); });
    assert(value.arrays.size() == 1 && value.workload_allocation_bytes == 8);
  } else if (name == "overflow_is_transactional") {
    Ledger value(4096, 4096);
    value.append("large", maximum - 8, 1, true, false);
    rejects<std::overflow_error>([&] { value.append("next", 9, 1, true, false); });
    assert(value.arrays.size() == 1 && value.workload_allocation_bytes == maximum - 8);
    assert(value.native_resident_bytes == maximum - 8);
    rejects<std::overflow_error>([&] { value.native_and_cache_bytes(); });
    Ledger storage(4096, 4096);
    rejects<std::overflow_error>([&] { storage.append("large", maximum, 1, true, true); });
    assert(storage.arrays.empty() && storage.workload_allocation_bytes == 0);
  } else if (name == "unconfigured") {
    const Ledger value = graph(false, true);
    const Budget absent;
    assert(!absent.configured && value.admit(absent) == 0);
    assert(value.native_and_cache_bytes() == 4104 + 1048576);
  } else {
    assert(false && "unknown scenario");
  }
}
