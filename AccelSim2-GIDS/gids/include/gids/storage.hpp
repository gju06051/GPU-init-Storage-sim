#ifndef GIDS_STORAGE_HPP
#define GIDS_STORAGE_HPP

#include <cuda_runtime.h>
#include <dlfcn.h>

#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <type_traits>

#include "storage_abi.h"

#if defined(__CUDACC__)
#define GIDS_DEVICE __device__ __forceinline__
#define GIDS_HOST_DEVICE __host__ __device__
#else
#define GIDS_DEVICE inline
#define GIDS_HOST_DEVICE
#endif

namespace gids {

template <typename T> class storage_array;
template <typename T> class storage_span;

// A storage handle, not a CUDA pointer: only explicit, read-only device access
// (storage_span<T> below is the explicit read-write handle). The simulator
// lowers these loads through registered address windows. This is not a new
// PTX address space or a hardware cuFile/BaM implementation.
template <typename T>
class storage_view {
  static_assert(std::is_arithmetic<T>::value && sizeof(T) <= 8,
                "storage views currently support scalar arithmetic reads only");
 public:
  GIDS_HOST_DEVICE storage_view() : address_(nullptr), count_(0) {}
  GIDS_HOST_DEVICE std::size_t size() const { return count_; }
  // As for CUDA array indexing, callers must provide index < size().
  GIDS_DEVICE T read(std::size_t index) const { return address_[index]; }
  GIDS_DEVICE T load(std::size_t index) const { return read(index); }

 private:
  friend class storage_array<T>;
  friend class storage_span<T>;
  storage_view(const T *address, std::size_t count)
      : address_(address), count_(count) {}
  const T *address_;
  std::size_t count_;
};

// The writable counterpart of storage_view, handed out only by
// storage_array<T>::span(). A store through it is a GIDS storage write: the
// simulator's software cache takes the dirty line (GIDS_WRITE_ALLOCATE) and
// writes it back to the SSD on eviction / flush, exactly as the
// gids_dirty_write_proxy path does. storage_view stays read-only so a kernel
// that only reads cannot write by accident; BaM's array_d_t::seq_write /
// bam_ref assignment map onto this handle.
template <typename T>
class storage_span {
  static_assert(std::is_arithmetic<T>::value && sizeof(T) <= 8,
                "storage spans currently support scalar arithmetic elements only");
 public:
  GIDS_HOST_DEVICE storage_span() : address_(nullptr), count_(0) {}
  GIDS_HOST_DEVICE std::size_t size() const { return count_; }
  GIDS_DEVICE T read(std::size_t index) const { return address_[index]; }
  GIDS_DEVICE T load(std::size_t index) const { return read(index); }
  GIDS_DEVICE void write(std::size_t index, T value) const { address_[index] = value; }
  GIDS_DEVICE void store(std::size_t index, T value) const { write(index, value); }
  // Opaque raw-I/O address for the simulator async ABI, not a native pointer.
  GIDS_DEVICE std::uint64_t async_address(std::size_t index = 0) const {
    return reinterpret_cast<std::uint64_t>(address_ + index);
  }
  GIDS_HOST_DEVICE storage_view<T> view() const { return storage_view<T>(address_, count_); }

 private:
  friend class storage_array<T>;
  storage_span(T *address, std::size_t count) : address_(address), count_(count) {}
  T *address_;
  std::size_t count_;
};

namespace detail {
struct storage_runtime {
  typedef uint32_t (*version_fn)();
  typedef int (*register_fn)(uint64_t, uint64_t, uint64_t, uint64_t *, uint64_t *);
  typedef int (*unregister_fn)(uint64_t);
  typedef int (*flush_fn)(uint64_t *);
  version_fn version;
  register_fn register_range;
  unregister_fn unregister_range;
  flush_fn flush_dirty;  // optional: older runtimes lack gidsSimStorageFlush
  storage_runtime()
      : version(reinterpret_cast<version_fn>(dlsym(RTLD_DEFAULT, "gidsSimStorageApiVersion"))),
        register_range(reinterpret_cast<register_fn>(dlsym(RTLD_DEFAULT, "gidsSimStorageRegister"))),
        unregister_range(reinterpret_cast<unregister_fn>(dlsym(RTLD_DEFAULT, "gidsSimStorageUnregister"))),
        flush_dirty(reinterpret_cast<flush_fn>(dlsym(RTLD_DEFAULT, "gidsSimStorageFlush"))) {}
  bool supported() const {
    const char *mode = std::getenv("GIDS_STORAGE_API_MODE");
    return mode && std::strcmp(mode, "explicit") == 0 && version &&
           register_range && unregister_range && version() == GIDS_STORAGE_API_VERSION;
  }
};

inline cudaError_t cuda_status(int value) {
  switch (value) {
    case GIDS_STORAGE_SUCCESS: return cudaSuccess;
    case GIDS_STORAGE_INVALID_VALUE: return cudaErrorInvalidValue;
    case GIDS_STORAGE_UNSUPPORTED: return cudaErrorNotSupported;
    case GIDS_STORAGE_BUSY: return cudaErrorNotReady;
    default: return cudaErrorUnknown;
  }
}
}  // namespace detail

// Write every dirty software-cache page back to storage (BaM
// page_cache_t::flush_cache). Host-only; call with no kernel in flight. The
// write-backs are simulated inside the next launched work, so callers that
// want them accounted before proceeding launch an empty kernel (or any
// kernel) and synchronize. `scheduled` receives the number of dirty pages.
// cudaErrorNotSupported: the runtime has no flush entry point.
inline cudaError_t storage_flush(std::size_t *scheduled = nullptr) {
  detail::storage_runtime api;
  if (!api.supported()) return cudaErrorNotSupported;
  if (!api.flush_dirty) return cudaErrorNotSupported;
  cudaError_t result = cudaDeviceSynchronize();
  if (result != cudaSuccess) return result;
  std::uint64_t count = 0;
  result = detail::cuda_status(api.flush_dirty(&count));
  if (scheduled) *scheduled = static_cast<std::size_t>(count);
  return result;
}

// Host-owned, noncopyable allocation. allocate() and release() synchronize before
// changing registry ownership and report synchronization/registration errors.
// Destroying an owner does not perform hidden CUDA work. Keep the owner and all
// views alive until release() succeeds.
template <typename T>
class storage_array {
  static_assert(std::is_arithmetic<T>::value && sizeof(T) <= 8,
                "storage arrays currently support scalar arithmetic reads only");
 public:
  storage_array() : address_(nullptr), count_(0), offset_(0), registration_(0) {}
  storage_array(const storage_array &) = delete;
  storage_array &operator=(const storage_array &) = delete;

  cudaError_t allocate(std::size_t count,
                       std::uint64_t storage_offset = GIDS_STORAGE_AUTO_OFFSET) {
    if (address_ || count == 0 ||
        count > std::numeric_limits<std::size_t>::max() / sizeof(T))
      return cudaErrorInvalidValue;
    const std::size_t bytes = count * sizeof(T);
    // Routing tests the complete coalesced transaction. Own the tail padding
    // too, so a short scalar array cannot spill its last 32/128-B fetch into
    // an unregistered range. cudaMalloc supplies the backing alignment.
    if (bytes > std::numeric_limits<std::size_t>::max() - 127)
      return cudaErrorInvalidValue;
    const std::size_t backing_bytes = ((bytes + 127) / 128) * 128;
    detail::storage_runtime api;
    if (!api.supported()) return cudaErrorNotSupported;
    T *address = nullptr;
    // cudaMalloc initializes the simulator context even for a host-only client
    // that has not registered a CUDA fatbinary. Synchronization comes after
    // this backing allocation, but before publishing its storage registration.
    cudaError_t result = cudaMalloc(reinterpret_cast<void **>(&address), backing_bytes);
    if (result != cudaSuccess) return result;
    // An upload can drain its stream before the simulator thread acknowledges
    // inactivity. Establish the stronger idle ownership boundary here. Keep
    // the ABI BUSY guard: a cycle-limit shutdown can synchronize with GIDS work
    // pending, or another host thread can enqueue work after synchronization.
    result = cudaDeviceSynchronize();
    std::uint64_t offset = 0, registration = 0;
    if (result == cudaSuccess)
      result = detail::cuda_status(api.register_range(
          static_cast<std::uint64_t>(reinterpret_cast<std::uintptr_t>(address)),
          backing_bytes, storage_offset, &offset, &registration));
    if (result != cudaSuccess) {
      // Neither a failed synchronization nor a failed registration publishes a
      // registry entry. Preserve failed-free ownership so release() can retry.
      cudaError_t cleanup = cudaFree(address);
      if (cleanup != cudaSuccess) { address_ = address; count_ = count; }
      return result;
    }
    address_ = address;
    count_ = count;
    offset_ = offset;
    registration_ = registration;
    return cudaSuccess;
  }

  // Functional setup only, not modeled SSD I/O. Call before measured kernels.
  cudaError_t upload(const T *host, std::size_t count, std::size_t offset = 0) {
    if (!address_ || !registration_ || offset > count_ || count > count_ - offset ||
        (count && !host)) return cudaErrorInvalidValue;
    if (count == 0) return cudaSuccess;
    return cudaMemcpy(address_ + offset, host, count * sizeof(T), cudaMemcpyHostToDevice);
  }

  // Functional inspection only, the mirror of upload(): the window's current
  // contents (storage stores land here at issue). Call with no kernel in flight.
  cudaError_t download(T *host, std::size_t count, std::size_t offset = 0) const {
    if (!address_ || !registration_ || offset > count_ || count > count_ - offset ||
        (count && !host)) return cudaErrorInvalidValue;
    if (count == 0) return cudaSuccess;
    return cudaMemcpy(host, address_ + offset, count * sizeof(T), cudaMemcpyDeviceToHost);
  }

  storage_view<T> view() const {
    return registration_ ? storage_view<T>(address_, count_) : storage_view<T>();
  }
  // Read-write handle over the same registered window (see storage_span).
  storage_span<T> span() const {
    return registration_ ? storage_span<T>(address_, count_) : storage_span<T>();
  }
  std::size_t size() const { return count_; }
  std::uint64_t storage_offset() const { return offset_; }

  cudaError_t release() {
    if (!address_) return cudaSuccess;
    cudaError_t result = cudaDeviceSynchronize();
    if (result != cudaSuccess) return result;
    if (registration_) {
      detail::storage_runtime api;
      if (!api.supported()) return cudaErrorNotSupported;
      result = detail::cuda_status(api.unregister_range(registration_));
      if (result != cudaSuccess) return result;
      registration_ = 0;
    }
    result = cudaFree(address_);
    if (result != cudaSuccess) return result;
    address_ = nullptr;
    count_ = 0;
    offset_ = 0;
    return cudaSuccess;
  }

 private:
  T *address_;
  std::size_t count_;
  std::uint64_t offset_;
  std::uint64_t registration_;
};

}  // namespace gids

#undef GIDS_DEVICE
#undef GIDS_HOST_DEVICE
#endif
