#include <gids/storage.hpp>
#include "../../gpu_benchmark/benchmarks/prepare/src/gids_sim_alloc.hpp"

#include <cassert>
#include <cstdint>
#include <cstring>
#include <map>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

using View = gids::storage_view<float>;
using Span = gids::storage_span<float>;
using Owner = gids::storage_array<float>;

template <typename T, typename = void> struct has_data : std::false_type {};
template <typename T>
struct has_data<T, std::void_t<decltype(std::declval<T>().data())>>
    : std::true_type {};
template <typename T, typename = void> struct has_store : std::false_type {};
template <typename T>
struct has_store<T, std::void_t<decltype(std::declval<T>().store(0, 1.0f))>>
    : std::true_type {};

static_assert(std::is_trivially_copyable<View>::value, "view must pass by value");
static_assert(!std::is_convertible<View, float *>::value, "no writable pointer");
static_assert(!std::is_convertible<View, const float *>::value, "no raw pointer");
static_assert(!std::is_convertible<Owner, float *>::value, "no owner pointer");
static_assert(!std::is_constructible<View, const float *, std::size_t>::value,
              "users cannot wrap unregistered pointers as storage");
static_assert(!std::is_copy_constructible<Owner>::value, "single ownership");
static_assert(!std::is_copy_assignable<Owner>::value, "single ownership");
static_assert(!has_data<View>::value && !has_data<Owner>::value,
              "no public data escape hatch");
static_assert(!has_store<View>::value, "read-only device interface");
static_assert(std::is_same<decltype(std::declval<const View>().read(0)), float>::value,
              "read returns value, not writable reference");
static_assert(std::is_same<decltype(std::declval<const View>().load(0)), float>::value,
              "load returns value, not writable reference");
// storage_span: the explicit read-write handle. It is the only way to write
// through the typed API, it never converts to a raw pointer, and it hands out
// the read-only view without exposing its address.
static_assert(std::is_trivially_copyable<Span>::value, "span must pass by value");
static_assert(has_store<Span>::value, "span is the read-write interface");
static_assert(!has_data<Span>::value, "no public data escape hatch on the span");
static_assert(!std::is_convertible<Span, float *>::value, "no writable pointer");
static_assert(!std::is_convertible<Span, const float *>::value, "no raw pointer");
static_assert(!std::is_constructible<Span, float *, std::size_t>::value,
              "users cannot wrap unregistered pointers as writable storage");
static_assert(std::is_same<decltype(std::declval<const Span>().read(0)), float>::value,
              "span read returns value");
static_assert(std::is_same<decltype(std::declval<const Span>().view()), View>::value,
              "span hands out the read-only view");
static_assert(!std::is_convertible<View, Span>::value, "a view never widens to a span");

namespace fake {
struct Registration { void *address; std::size_t bytes; };
std::map<void *, std::size_t> allocations;
std::map<std::uint64_t, Registration> registrations;
std::vector<std::string> events;
unsigned malloc_calls = 0, free_calls = 0, copy_calls = 0, sync_calls = 0;
unsigned register_calls = 0, unregister_calls = 0, version_calls = 0;
cudaError_t malloc_result = cudaSuccess, free_result = cudaSuccess;
cudaError_t copy_result = cudaSuccess, sync_result = cudaSuccess;
int register_result = GIDS_STORAGE_SUCCESS, unregister_result = GIDS_STORAGE_SUCCESS;
bool defer_copies = false, copy_pending = false, pending_survives_sync = false;
bool runtime_initialized = false;
std::uint32_t version = GIDS_STORAGE_API_VERSION;
std::uint64_t next_id = 1, next_offset = 0;

void explicit_mode() {
  assert(setenv("GIDS_STORAGE_API_MODE", "explicit", 1) == 0);
}
void empty() {
  assert(allocations.empty());
  assert(registrations.empty());
}
}  // namespace fake

cudaError_t cudaMalloc(void **address, std::size_t bytes) {
  fake::runtime_initialized = true;
  ++fake::malloc_calls;
  fake::events.push_back("allocate");
  if (fake::malloc_result != cudaSuccess) return fake::malloc_result;
  void *value = std::malloc(bytes);
  if (!value) return cudaErrorMemoryAllocation;
  fake::allocations[value] = bytes;
  *address = value;
  return cudaSuccess;
}

cudaError_t cudaFree(void *address) {
  ++fake::free_calls;
  fake::events.push_back("free");
  if (fake::free_result != cudaSuccess) return fake::free_result;
  if (!address) return cudaSuccess;
  const auto found = fake::allocations.find(address);
  assert(found != fake::allocations.end());
  for (const auto &entry : fake::registrations)
    assert(entry.second.address != address);  // unregister must precede free
  fake::allocations.erase(found);
  std::free(address);
  return cudaSuccess;
}

cudaError_t cudaMemcpy(void *destination, const void *source, std::size_t bytes,
                      cudaMemcpyKind kind) {
  ++fake::copy_calls;
  fake::events.push_back("copy");
  if (fake::copy_result != cudaSuccess) return fake::copy_result;
  assert(kind == cudaMemcpyHostToDevice);
  std::memcpy(destination, source, bytes);
  if (fake::defer_copies) fake::copy_pending = true;
  return cudaSuccess;
}

cudaError_t cudaDeviceSynchronize() {
  // A host-only client has no CUDA fatbinary constructor to initialize the
  // simulator. Its first allocation must bootstrap before synchronization.
  assert(fake::runtime_initialized);
  ++fake::sync_calls;
  fake::events.push_back("synchronize");
  if (fake::sync_result == cudaSuccess && !fake::pending_survives_sync)
    fake::copy_pending = false;
  return fake::sync_result;
}

#ifndef GIDS_TEST_MISSING_ABI
extern "C" std::uint32_t gidsSimStorageApiVersion() {
  ++fake::version_calls;
  return fake::version;
}

extern "C" int gidsSimStorageRegister(std::uint64_t address, std::uint64_t bytes,
                                      std::uint64_t requested_offset,
                                      std::uint64_t *actual_offset,
                                      std::uint64_t *registration_id) {
  ++fake::register_calls;
  fake::events.push_back("register");
  if (fake::register_result != GIDS_STORAGE_SUCCESS) return fake::register_result;
  if (fake::copy_pending) return GIDS_STORAGE_BUSY;
  void *pointer = reinterpret_cast<void *>(static_cast<std::uintptr_t>(address));
  assert(fake::allocations.at(pointer) == bytes);
  const std::uint64_t id = fake::next_id++;
  const std::uint64_t offset = requested_offset == GIDS_STORAGE_AUTO_OFFSET
                                 ? fake::next_offset : requested_offset;
  fake::next_offset = offset + ((bytes + 4095) / 4096) * 4096;
  fake::registrations[id] = {pointer, static_cast<std::size_t>(bytes)};
  *actual_offset = offset;
  *registration_id = id;
  return GIDS_STORAGE_SUCCESS;
}

extern "C" int gidsSimStorageUnregister(std::uint64_t registration_id) {
  ++fake::unregister_calls;
  fake::events.push_back("unregister");
  if (fake::unregister_result != GIDS_STORAGE_SUCCESS)
    return fake::unregister_result;
  assert(fake::registrations.erase(registration_id) == 1);
  return GIDS_STORAGE_SUCCESS;
}
#endif

void test_mode_and_version() {
  Owner array;
  assert(unsetenv("GIDS_STORAGE_API_MODE") == 0);
  assert(array.allocate(4) == cudaErrorNotSupported);
  for (const char *mode : {"legacy", "", "unknown", "EXPLICIT"}) {
    assert(setenv("GIDS_STORAGE_API_MODE", mode, 1) == 0);
    assert(array.allocate(4) == cudaErrorNotSupported);
  }
  assert(fake::malloc_calls == 0 && fake::version_calls == 0 && fake::sync_calls == 0);
  fake::explicit_mode();
  fake::version = GIDS_STORAGE_API_VERSION + 1;
  assert(array.allocate(4) == cudaErrorNotSupported);
  assert(fake::malloc_calls == 0 && fake::register_calls == 0 && fake::sync_calls == 0);
  fake::version = GIDS_STORAGE_API_VERSION;
  assert(array.allocate(4) == cudaSuccess);
  assert(array.release() == cudaSuccess);
}

void test_invalid_allocation() {
  fake::explicit_mode();
  Owner array;
  assert(array.size() == 0 && array.view().size() == 0);
  assert(array.allocate(0) == cudaErrorInvalidValue);
  assert(array.allocate(std::numeric_limits<std::size_t>::max() / sizeof(float) + 1)
         == cudaErrorInvalidValue);
  assert(fake::malloc_calls == 0);
  assert(array.allocate(4, 8192) == cudaSuccess);
  assert(array.storage_offset() == 8192);
  assert(array.allocate(8) == cudaErrorInvalidValue);
  assert(fake::malloc_calls == 1 && fake::register_calls == 1);
  assert(array.release() == cudaSuccess);
  assert(array.size() == 0 && array.view().size() == 0 && array.storage_offset() == 0);
  const unsigned free_calls = fake::free_calls, sync_calls = fake::sync_calls;
  assert(array.release() == cudaSuccess);
  assert(fake::free_calls == free_calls && fake::sync_calls == sync_calls);
}

void test_mixed_memory() {
  fake::explicit_mode();
  void *ordinary = nullptr;
  assert(cudaMalloc(&ordinary, 64) == cudaSuccess);
  assert(fake::register_calls == 0 && fake::registrations.empty());
  Owner first, second;
  assert(first.allocate(4) == cudaSuccess);
  assert(second.allocate(4) == cudaSuccess);
  assert(first.storage_offset() == 0 && second.storage_offset() == 4096);
  const float input[] = {1.0f, 2.0f, 3.0f, 4.0f};
  assert(first.upload(input, 4) == cudaSuccess);
  const View view = first.view();
  assert(view.size() == 4 && view.read(2) == 3.0f && view.load(3) == 4.0f);
  // The span aliases the same registered window: a write is visible to the
  // view (host-side here; on the device it is the intercepted storage store).
  const Span span = first.span();
  assert(span.size() == 4 && span.read(1) == 2.0f && span.view().size() == 4);
  span.write(1, 20.0f);
  span.store(0, 10.0f);
  assert(view.read(1) == 20.0f && span.view().read(0) == 10.0f);
  assert(Owner().span().size() == 0);
  assert(first.release() == cudaSuccess);
  assert(second.release() == cudaSuccess);
  assert(cudaFree(ordinary) == cudaSuccess);
  assert(fake::register_calls == 2 && fake::unregister_calls == 2);
}

void test_upload_bounds() {
  fake::explicit_mode();
  Owner array;
  const float input[] = {10.0f, 20.0f, 30.0f, 40.0f};
  assert(array.upload(input, 1) == cudaErrorInvalidValue);
  assert(array.allocate(4) == cudaSuccess);
  assert(array.upload(nullptr, 1) == cudaErrorInvalidValue);
  assert(array.upload(input, 5) == cudaErrorInvalidValue);
  assert(array.upload(input, 1, 4) == cudaErrorInvalidValue);
  assert(array.upload(input, 0, 5) == cudaErrorInvalidValue);
  assert(array.upload(input, std::numeric_limits<std::size_t>::max(), 1)
         == cudaErrorInvalidValue);
  assert(array.upload(input, 1, std::numeric_limits<std::size_t>::max())
         == cudaErrorInvalidValue);
  assert(fake::copy_calls == 0);
  assert(array.upload(nullptr, 0, 4) == cudaSuccess);
  assert(fake::copy_calls == 0);
  assert(array.upload(input, 4) == cudaSuccess);
  assert(array.upload(input, 2, 2) == cudaSuccess);
  assert(array.view().read(2) == 10.0f && array.view().read(3) == 20.0f);
  fake::copy_result = cudaErrorUnknown;
  assert(array.upload(input, 4) == cudaErrorUnknown);
  assert(array.release() == cudaSuccess);
}

void test_malloc_failure() {
  fake::explicit_mode();
  Owner array;
  fake::malloc_result = cudaErrorMemoryAllocation;
  assert(array.allocate(4) == cudaErrorMemoryAllocation);
  assert(fake::register_calls == 0 && fake::free_calls == 0 && array.size() == 0);
  assert(fake::sync_calls == 0);
  fake::malloc_result = cudaSuccess;
  assert(array.allocate(4) == cudaSuccess);
  assert(array.release() == cudaSuccess);
}

void test_allocate_sync_failure(bool failed_cleanup) {
  fake::explicit_mode();
  Owner array;
  fake::sync_result = cudaErrorUnknown;
  if (failed_cleanup) fake::free_result = cudaErrorUnknown;
  assert(array.allocate(4) == cudaErrorUnknown);
  assert(fake::sync_calls == 1 && fake::malloc_calls == 1 && fake::register_calls == 0);
  assert((fake::events == std::vector<std::string>{"allocate", "synchronize", "free"}));
  assert(fake::allocations.size() == (failed_cleanup ? 1U : 0U) && fake::registrations.empty());
  assert(array.size() == (failed_cleanup ? 4U : 0U) && array.view().size() == 0);
  if (failed_cleanup) {
    assert(array.allocate(4) == cudaErrorInvalidValue);
    assert(array.release() == cudaErrorUnknown);
    assert(array.size() == 4 && array.view().size() == 0 && fake::unregister_calls == 0);
  }
  fake::sync_result = cudaSuccess;
  fake::free_result = cudaSuccess;
  assert(array.release() == cudaSuccess);
  assert(fake::allocations.empty() && fake::unregister_calls == 0);
  fake::events.clear();
  assert(array.allocate(4) == cudaSuccess);
  assert((fake::events == std::vector<std::string>{"allocate", "synchronize", "register"}));
  assert(array.release() == cudaSuccess);
}

void test_allocate_after_pending_upload(bool storage_input) {
  fake::explicit_mode();
  fake::defer_copies = true;
  const float input[] = {1.0f, 2.0f, 3.0f, 4.0f};
  Owner first, second;
  void *ordinary = nullptr;
  if (storage_input) {
    assert(first.allocate(4) == cudaSuccess);
    assert(first.upload(input, 4) == cudaSuccess);
  } else {
    assert(cudaMalloc(&ordinary, sizeof(input)) == cudaSuccess);
    assert(cudaMemcpy(ordinary, input, sizeof(input), cudaMemcpyHostToDevice) == cudaSuccess);
  }
  assert(fake::copy_pending);
  fake::events.clear();
  assert(second.allocate(4) == cudaSuccess);
  assert((fake::events == std::vector<std::string>{"allocate", "synchronize", "register"}));
  assert(!fake::copy_pending && second.view().size() == 4);
  assert(second.release() == cudaSuccess);
  if (storage_input) assert(first.release() == cudaSuccess);
  else assert(cudaFree(ordinary) == cudaSuccess);
}

void test_allocate_busy_after_sync() {
  fake::explicit_mode();
  Owner array;
  // Model a cycle-limit synchronize return or work queued by another host
  // thread after synchronization. The registry must still reject mutation.
  fake::copy_pending = true;
  fake::pending_survives_sync = true;
  assert(array.allocate(4) == cudaErrorNotReady);
  assert((fake::events == std::vector<std::string>{"allocate", "synchronize", "register", "free"}));
  assert(fake::register_calls == 1 && fake::registrations.empty() && fake::allocations.empty());
  assert(array.size() == 0 && array.view().size() == 0);
  fake::pending_survives_sync = false;
  assert(array.allocate(4) == cudaSuccess);
  assert(array.release() == cudaSuccess);
}

void test_register_failure(bool failed_cleanup) {
  fake::explicit_mode();
  Owner array;
  fake::register_result = GIDS_STORAGE_INVALID_VALUE;
  if (failed_cleanup) fake::free_result = cudaErrorUnknown;
  assert(array.allocate(4) == cudaErrorInvalidValue);
  assert(array.view().size() == 0 && fake::registrations.empty());
  assert(array.size() == (failed_cleanup ? 4U : 0U));
  const float value = 1.0f;
  assert(array.upload(&value, 1) == cudaErrorInvalidValue);
  if (failed_cleanup) assert(array.allocate(4) == cudaErrorInvalidValue);
  fake::free_result = cudaSuccess;
  assert(array.release() == cudaSuccess);
  assert(fake::unregister_calls == 0);
  fake::register_result = GIDS_STORAGE_SUCCESS;
  assert(array.allocate(4) == cudaSuccess);
  assert(array.release() == cudaSuccess);
}

void test_sync_failure() {
  fake::explicit_mode();
  Owner array;
  assert(array.allocate(4) == cudaSuccess);
  fake::sync_result = cudaErrorUnknown;
  assert(array.release() == cudaErrorUnknown);
  assert(array.size() == 4 && array.view().size() == 4);
  assert(fake::unregister_calls == 0 && fake::free_calls == 0);
  fake::sync_result = cudaSuccess;
  fake::events.clear();
  assert(array.release() == cudaSuccess);
  assert((fake::events == std::vector<std::string>{"synchronize", "unregister", "free"}));
}

void test_unregister_failure() {
  fake::explicit_mode();
  Owner array;
  assert(array.allocate(4) == cudaSuccess);
  fake::unregister_result = GIDS_STORAGE_BUSY;
  assert(array.release() == cudaErrorNotReady);
  assert(array.size() == 4 && array.view().size() == 4 && fake::free_calls == 0);
  assert(fake::registrations.size() == 1);
  fake::unregister_result = GIDS_STORAGE_SUCCESS;
  assert(array.release() == cudaSuccess);
  assert(fake::unregister_calls == 2 && fake::free_calls == 1);
}

void test_release_mode_change() {
  fake::explicit_mode();
  Owner array;
  assert(array.allocate(4) == cudaSuccess);
  assert(unsetenv("GIDS_STORAGE_API_MODE") == 0);
  assert(array.release() == cudaErrorNotSupported);
  assert(array.view().size() == 4 && fake::unregister_calls == 0 && fake::free_calls == 0);
  fake::explicit_mode();
  assert(array.release() == cudaSuccess);
}

void test_free_failure_retry() {
  fake::explicit_mode();
  Owner array;
  assert(array.allocate(4) == cudaSuccess);
  fake::free_result = cudaErrorUnknown;
  assert(array.release() == cudaErrorUnknown);
  assert(array.size() == 4 && array.view().size() == 0);
  assert(fake::registrations.empty() && fake::allocations.size() == 1);
  assert(fake::unregister_calls == 1 && fake::free_calls == 1);
  const float value = 0;
  assert(array.upload(&value, 1) == cudaErrorInvalidValue);
  assert(array.allocate(4) == cudaErrorInvalidValue);
  fake::free_result = cudaSuccess;
  assert(array.release() == cudaSuccess);
  assert(fake::unregister_calls == 1 && fake::free_calls == 2);
}

void test_explicit_destructor_contract() {
  fake::explicit_mode();
  unsigned syncs_after_allocate = 0;
  {
    Owner array;
    assert(array.allocate(4) == cudaSuccess);
    syncs_after_allocate = fake::sync_calls;
  }
  assert(fake::sync_calls == syncs_after_allocate && fake::unregister_calls == 0 && fake::free_calls == 0);
  assert(fake::registrations.size() == 1 && fake::allocations.size() == 1);
  // Test-harness cleanup only: destruction deliberately does not own this work.
  void *address = fake::registrations.begin()->second.address;
  fake::registrations.clear();
  assert(cudaFree(address) == cudaSuccess);
}

void test_legacy_helper_guard() {
  fake::explicit_mode();
  gids_sim::gids_array<float> legacy;
  assert(gids_sim::gids_malloc_array(&legacy, 4) == cudaErrorNotSupported);
  assert(gids_sim::register_storage_window(nullptr, 128, 0, "legacy") == -1);
  assert(fake::malloc_calls == 0 && legacy.data == nullptr);
  assert(unsetenv("GIDS_STORAGE_API_MODE") == 0);
  assert(unsetenv("GIDS_STORAGE_WINDOW_FILE") == 0);
  assert(gids_sim::gids_malloc_array(&legacy, 4) == cudaSuccess);
  assert(fake::malloc_calls == 1 && fake::register_calls == 0);
  gids_sim::gids_free_array(&legacy);
}

void test_status_mapping() {
  assert(gids::detail::cuda_status(GIDS_STORAGE_SUCCESS) == cudaSuccess);
  assert(gids::detail::cuda_status(GIDS_STORAGE_INVALID_VALUE) == cudaErrorInvalidValue);
  assert(gids::detail::cuda_status(GIDS_STORAGE_UNSUPPORTED) == cudaErrorNotSupported);
  assert(gids::detail::cuda_status(GIDS_STORAGE_BUSY) == cudaErrorNotReady);
  assert(gids::detail::cuda_status(GIDS_STORAGE_INTERNAL_ERROR) == cudaErrorUnknown);
  assert(gids::detail::cuda_status(123456) == cudaErrorUnknown);
}

int main(int argc, char **argv) {
  assert(argc == 2);
  const std::string scenario = argv[1];
  if (scenario == "missing_abi") {
    fake::explicit_mode();
    Owner array;
    assert(array.allocate(4) == cudaErrorNotSupported);
    assert(fake::malloc_calls == 0 && fake::register_calls == 0);
  } else if (scenario == "mode_version") test_mode_and_version();
  else if (scenario == "invalid_allocation") test_invalid_allocation();
  else if (scenario == "mixed_memory") test_mixed_memory();
  else if (scenario == "upload_bounds") test_upload_bounds();
  else if (scenario == "malloc_failure") test_malloc_failure();
  else if (scenario == "allocate_sync_failure") test_allocate_sync_failure(false);
  else if (scenario == "allocate_sync_cleanup_failure") test_allocate_sync_failure(true);
  else if (scenario == "allocate_after_native_upload") test_allocate_after_pending_upload(false);
  else if (scenario == "allocate_after_storage_upload") test_allocate_after_pending_upload(true);
  else if (scenario == "allocate_busy_after_sync") test_allocate_busy_after_sync();
  else if (scenario == "register_failure") test_register_failure(false);
  else if (scenario == "register_cleanup_failure") test_register_failure(true);
  else if (scenario == "sync_failure") test_sync_failure();
  else if (scenario == "unregister_failure") test_unregister_failure();
  else if (scenario == "release_mode_change") test_release_mode_change();
  else if (scenario == "free_failure_retry") test_free_failure_retry();
  else if (scenario == "explicit_destructor") test_explicit_destructor_contract();
  else if (scenario == "status_mapping") test_status_mapping();
  else if (scenario == "legacy_helper_guard") test_legacy_helper_guard();
  else assert(false && "unknown test scenario");
  fake::empty();
}
