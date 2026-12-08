#ifndef GIDS_BAM_COMPAT_H
#define GIDS_BAM_COMPAT_H

// Internal support header for the BaM-compatible shim (not a BaM header name).
//
// The shim lets the unmodified BaM benchmarks compile against the GIDS typed
// storage API (gids::storage_array<T> / gids::storage_view<T>). It is a
// source-compatible facade, not a BaM implementation: there is no page cache,
// no NVMe queue and no DMA model in these headers. Cache behaviour, queueing
// and SSD timing are simulator-owned; the shim only VALIDATES BaM constructor
// arguments against the resolved GIDS_* environment and fails loudly on a
// mismatch (validation, not configuration).
//
// Environment read by the shim:
//   GIDS_CACHE_PAGE_SIZE            page size the ABI gate accepts (default 4096)
//   GIDS_CACHE_CAPACITY_BYTES       cache capacity (default 64 MiB), or
//   GIDS_CACHE_PAGES                explicit page count (overrides capacity)
//   GIDS_SQ_DEPTH                   BaM queueDepth must match when set
//   GIDS_NUM_QUEUES                 total queue pairs (n_ctrls * numQueues) when set
//   GIDS_BAM_COMPAT_STRICT          boolean (default true); false downgrades
//                                   validation errors to warnings
//   GIDS_BAM_COMPAT_COUNT_ACCESSES  boolean (default false); true enables
//                                   per-range device access counters
//   GIDS_BAM_SSD_IMAGE              "<byte_offset>=<path>[:<skip>];..." emulated
//                                   SSD image used to initialise range contents
//
// Booleans accept exactly the simulator's spellings (gids_env_parse.h):
// true/false, yes/no, on/off, 1/0 in any letter case with surrounding
// whitespace; an empty value means the default and any other text throws
// std::runtime_error. Unsigned integers are strtoull base 0, whole string.

#include <cuda_runtime.h>

// BaM's headers transitively supply these to the benchmarks (bfs uses assert
// without including <cassert>); keep the same transitive surface.
#include <algorithm>
#include <cassert>
#include <cmath>
#include <iostream>
#include <memory>

#include <cctype>
#include <cerrno>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

#include <gids/storage.hpp>

// Host-only builds (the g++ header unit test) see none of the CUDA keywords.
// nvcc always defines them before any user header through cuda_runtime.h.
#ifndef __device__
#define __device__
#endif
#ifndef __host__
#define __host__
#endif
#ifndef __global__
#define __global__
#endif
#ifndef __forceinline__
#define __forceinline__ inline
#endif
#ifndef __align__
#define __align__(x)
#endif

namespace gids_bam_compat {

// ---------------------------------------------------------------------------
// Unsupported-operation trap.
//
// Device code prints a fixed literal and executes `trap`. The simulator's
// device printf understands only %u/%d/%f, so every message is a literal with
// no conversions, and `trap` aborts the whole simulation (the first thread to
// reach it ends the run). Host code routes through host_trap(), whose default
// behaviour is fprintf + abort; the header unit test installs a hook that
// throws instead so trapping paths can be asserted.
// ---------------------------------------------------------------------------
typedef void (*trap_hook_t)(const char *message);

inline trap_hook_t &trap_hook() {
  static trap_hook_t hook = nullptr;
  return hook;
}

__host__ __device__ inline void host_trap(const char *message) {
#if defined(__CUDA_ARCH__)
  (void)message;
  __trap();
#else
  if (trap_hook()) trap_hook()(message);
  std::fprintf(stderr, "%s\n", message);
  std::abort();
#endif
}

}  // namespace gids_bam_compat

#if defined(__CUDA_ARCH__)
#define GIDS_BAM_COMPAT_TRAP(message)                    \
  do {                                                   \
    printf("GIDS bam_compat: " message "\n");            \
    __trap();                                            \
  } while (0)
#else
#define GIDS_BAM_COMPAT_TRAP(message) \
  ::gids_bam_compat::host_trap("GIDS bam_compat: " message)
#endif

namespace gids_bam_compat {

// Device-side counter increment used only when access counting is enabled.
__host__ __device__ inline void count_increment(unsigned long long *counter) {
#if defined(__CUDA_ARCH__)
  atomicAdd(counter, 1ULL);
#else
  ++*counter;
#endif
}

// Every BaM seq_read() performs a page-cache access with acquire/release
// atomics, so the compiler can neither delete an unused read nor hoist a
// repeated one out of a loop (array's `req_count += (*dr)[tid]` discards the
// value; BaM still issues the I/O). In the shim the typed load IS the storage
// access, so the same guarantee is restored with two zero-instruction asms:
// a compiler barrier before the load and an empty asm that consumes the value
// after it. The emitted PTX stays a plain ld.global of the element type.
__host__ __device__ inline void compiler_barrier() {
#if defined(__CUDA_ARCH__)
  asm volatile("" ::: "memory");
#endif
}

template <typename T>
__host__ __device__ inline void keep_load(T value) {
#if defined(__CUDA_ARCH__)
  if constexpr (std::is_same<T, double>::value) {
    asm volatile("" ::"d"(value));
  } else if constexpr (std::is_same<T, float>::value) {
    asm volatile("" ::"f"(value));
  } else if constexpr (sizeof(T) == 8) {
    asm volatile("" ::"l"(value));
  } else if constexpr (sizeof(T) == 4) {
    asm volatile("" ::"r"(value));
  } else if constexpr (sizeof(T) == 2) {
    asm volatile("" ::"h"(value));
  } else {
    const unsigned int widened = static_cast<unsigned int>(value);
    asm volatile("" ::"r"(widened));
  }
#else
  (void)value;
#endif
}

// ---------------------------------------------------------------------------
// Host helpers.
// ---------------------------------------------------------------------------
inline std::string cuda_error_text(cudaError_t code) {
  // The simulator's cudaGetErrorString knows few codes; keep the number so a
  // storage_array::allocate failure (cudaErrorNotReady = simulator busy,
  // cudaErrorInvalidValue = geometry / overlap, cudaErrorNotSupported =
  // registry unavailable) stays identifiable.
#if defined(__CUDACC__)
  return std::string(cudaGetErrorString(code)) + " (cudaError " + std::to_string(static_cast<int>(code)) + ")";
#else
  return "cudaError " + std::to_string(static_cast<int>(code));
#endif
}

inline const char *env_text(const char *name) {
  const char *value = std::getenv(name);
  return (value && value[0]) ? value : nullptr;
}

inline std::uint64_t parse_u64(const char *text, const char *what) {
  if (!text || !text[0] || text[0] == '-')
    throw std::runtime_error(std::string("GIDS bam_compat: ") + what +
                             " is not an unsigned integer");
  char *end = nullptr;
  errno = 0;
  const unsigned long long value = std::strtoull(text, &end, 0);
  if (errno || !end || end == text || *end)
    throw std::runtime_error(std::string("GIDS bam_compat: ") + what +
                             " is not an unsigned integer: '" + text + "'");
  return static_cast<std::uint64_t>(value);
}

inline std::uint64_t env_u64(const char *name, std::uint64_t fallback,
                             bool *was_set = nullptr) {
  const char *text = env_text(name);
  if (was_set) *was_set = text != nullptr;
  return text ? parse_u64(text, name) : fallback;
}

// Same accepted set as gids::env::parse_bool in the simulator
// (gpu-simulator/gpgpu-sim/src/gpgpu-sim/gids_env_parse.h): the shim cannot
// include that header (it is not on the benchmark include path), so the
// spellings are mirrored here and pinned by bam_compat_header_unit.cc.
inline bool is_space(char c) { return std::isspace(static_cast<unsigned char>(c)) != 0; }

// The value with surrounding whitespace (std::isspace, as the simulator)
// removed; empty when nothing else is there.
inline std::string trimmed(const char *text) {
  std::string value(text ? text : "");
  std::size_t first = 0, last = value.size();
  while (first < last && is_space(value[first])) ++first;
  while (last > first && is_space(value[last - 1])) --last;
  return value.substr(first, last - first);
}

inline bool parse_bool(const char *text, const char *what) {
  if (!text) throw std::runtime_error(std::string("GIDS bam_compat: ") + what + " has no value");
  std::string value = trimmed(text);
  if (value.empty())
    throw std::runtime_error(std::string("GIDS bam_compat: ") + what + " is empty");
  for (char &c : value) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
  static const char *const true_tokens[] = {"1", "true", "yes", "on"};
  static const char *const false_tokens[] = {"0", "false", "no", "off"};
  for (const char *token : true_tokens)
    if (value == token) return true;
  for (const char *token : false_tokens)
    if (value == token) return false;
  throw std::runtime_error(std::string("GIDS bam_compat: ") + what + "='" + text +
                           "' is not a boolean (accepted: true/false, yes/no, on/off, 1/0, "
                           "any letter case)");
}

// Unset, empty or whitespace-only means the default, exactly as the
// simulator's env_bool (BOOL_EMPTY).
inline bool env_bool(const char *name, bool fallback) {
  const char *text = std::getenv(name);
  if (!text || trimmed(text).empty()) return fallback;
  return parse_bool(text, name);
}

inline bool strict() { return env_bool("GIDS_BAM_COMPAT_STRICT", true); }

inline bool count_accesses_enabled() {
  return env_bool("GIDS_BAM_COMPAT_COUNT_ACCESSES", false);
}

// Parse every shim boolean once so a misspelt value fails at the first shim
// object (Controller) instead of at the first validation mismatch, which
// strict() alone would only reach lazily.
inline void check_environment_booleans() {
  (void)strict();
  (void)count_accesses_enabled();
}

// Validation failure: throw under GIDS_BAM_COMPAT_STRICT (default), warn when
// the operator explicitly set GIDS_BAM_COMPAT_STRICT to a false spelling.
inline void fail_validation(const std::string &message) {
  if (strict()) throw std::runtime_error("GIDS bam_compat: " + message);
  std::fprintf(stderr, "GIDS bam_compat WARNING (GIDS_BAM_COMPAT_STRICT=%s): %s\n",
               env_text("GIDS_BAM_COMPAT_STRICT"), message.c_str());
}

inline void info(const std::string &message) {
  std::fprintf(stderr, "GIDS bam_compat: %s\n", message.c_str());
}

// Resolved GIDS cache geometry, mirroring gids_backend.cc and the ABI gate.
// The ABI page-size gate reads GIDS_CACHE_PAGE_SIZE only (not GIDS_PAGE_SIZE).
inline std::uint64_t configured_page_size() {
  return env_u64("GIDS_CACHE_PAGE_SIZE", 4096);
}

inline std::uint64_t configured_cache_pages(std::uint64_t page_size) {
  bool pages_set = false;
  const std::uint64_t pages = env_u64("GIDS_CACHE_PAGES", 0, &pages_set);
  if (pages_set && pages) return pages;
  const std::uint64_t capacity =
      env_u64("GIDS_CACHE_CAPACITY_BYTES", 64ULL * 1024ULL * 1024ULL);
  std::uint64_t result = page_size ? (capacity + page_size - 1) / page_size : 0;
  return result ? result : 1;
}

inline unsigned floor_log2(std::uint64_t value) {
  unsigned result = 0;
  while (value > 1) { value >>= 1; ++result; }
  return result;
}

// ---------------------------------------------------------------------------
// Emulated SSD image: GIDS_BAM_SSD_IMAGE="<byte_offset>=<path>[:<skip>];..."
//
// Each segment places file bytes [skip, file_size) at SSD byte offset
// `byte_offset`. Segments must not overlap and every file must exist. The
// optional ":<skip>" suffix is recognised only when the text after the last
// ':' parses as an unsigned integer, so paths containing ':' remain usable.
// Upload is functional initialisation, not modeled SSD I/O.
// ---------------------------------------------------------------------------
struct image_segment {
  std::uint64_t offset;
  std::string path;
  std::uint64_t skip;
  std::uint64_t length;  // bytes contributed = file_size - skip
  std::uint64_t end() const { return offset + length; }
};

inline std::vector<image_segment> parse_image_spec(const std::string &spec) {
  std::vector<image_segment> segments;
  std::size_t begin = 0;
  while (begin <= spec.size()) {
    std::size_t end = spec.find(';', begin);
    if (end == std::string::npos) end = spec.size();
    std::string entry = spec.substr(begin, end - begin);
    begin = end + 1;
    const std::size_t first = entry.find_first_not_of(" \t");
    if (first == std::string::npos) continue;
    entry = entry.substr(first, entry.find_last_not_of(" \t") - first + 1);
    const std::size_t equals = entry.find('=');
    if (equals == std::string::npos || equals == 0 || equals + 1 >= entry.size())
      throw std::runtime_error(
          "GIDS bam_compat: GIDS_BAM_SSD_IMAGE entry '" + entry +
          "' is not <byte_offset>=<path>[:<skip>]");
    image_segment segment;
    segment.offset = parse_u64(entry.substr(0, equals).c_str(),
                               "GIDS_BAM_SSD_IMAGE byte offset");
    std::string path = entry.substr(equals + 1);
    segment.skip = 0;
    const std::size_t colon = path.rfind(':');
    if (colon != std::string::npos && colon + 1 < path.size()) {
      const std::string suffix = path.substr(colon + 1);
      char *tail = nullptr;
      errno = 0;
      const unsigned long long skip = std::strtoull(suffix.c_str(), &tail, 0);
      if (!errno && tail && *tail == '\0' && suffix[0] != '-') {
        segment.skip = static_cast<std::uint64_t>(skip);
        path = path.substr(0, colon);
      }
    }
    if (path.empty())
      throw std::runtime_error("GIDS bam_compat: GIDS_BAM_SSD_IMAGE entry '" +
                               entry + "' has an empty path");
    struct stat status;
    if (::stat(path.c_str(), &status) != 0)
      throw std::runtime_error("GIDS bam_compat: GIDS_BAM_SSD_IMAGE file '" +
                               path + "' cannot be read: " + std::strerror(errno));
    const std::uint64_t size = static_cast<std::uint64_t>(status.st_size);
    if (segment.skip > size)
      throw std::runtime_error("GIDS bam_compat: GIDS_BAM_SSD_IMAGE skip " +
                               std::to_string(segment.skip) + " exceeds the size of '" +
                               path + "' (" + std::to_string(size) + " bytes)");
    segment.path = path;
    segment.length = size - segment.skip;
    if (segment.length > UINT64_MAX - segment.offset)
      throw std::runtime_error("GIDS bam_compat: GIDS_BAM_SSD_IMAGE segment '" +
                               entry + "' overflows the 64-bit offset space");
    for (const image_segment &other : segments) {
      if (segment.length && other.length && segment.offset < other.end() &&
          other.offset < segment.end())
        throw std::runtime_error(
            "GIDS bam_compat: GIDS_BAM_SSD_IMAGE segments overlap: '" + other.path +
            "' at " + std::to_string(other.offset) + " (+" +
            std::to_string(other.length) + ") and '" + path + "' at " +
            std::to_string(segment.offset) + " (+" + std::to_string(segment.length) + ")");
    }
    segments.push_back(segment);
  }
  return segments;
}

// Parsed once per process; the environment is not expected to change after
// the first range_t is constructed.
inline const std::vector<image_segment> &image_segments() {
  static const std::vector<image_segment> segments = [] {
    const char *spec = env_text("GIDS_BAM_SSD_IMAGE");
    return spec ? parse_image_spec(spec) : std::vector<image_segment>();
  }();
  return segments;
}

inline const image_segment *covering_segment(
    const std::vector<image_segment> &segments, std::uint64_t byte_offset) {
  for (const image_segment &segment : segments)
    if (segment.offset <= byte_offset && byte_offset < segment.end()) return &segment;
  return nullptr;
}

// Copy `elements` whole elements, starting at element `first` of the array
// (SSD byte offset `array_offset + first * sizeof(T)`), from the image
// segment that holds those bytes. Reads in 8 MiB chunks with pread.
template <typename Array, typename T>
void upload_elements(Array &array, const image_segment &segment, std::uint64_t array_offset,
                     std::uint64_t first, std::uint64_t elements, const T *) {
  const int fd = ::open(segment.path.c_str(), O_RDONLY);
  if (fd < 0)
    throw std::runtime_error("GIDS bam_compat: cannot open image file '" + segment.path +
                             "': " + std::strerror(errno));
  const std::size_t chunk_elements = (8U << 20) / sizeof(T);
  std::vector<T> buffer;
  std::uint64_t done = 0;
  try {
    while (done < elements) {
      const std::size_t count = static_cast<std::size_t>(
          elements - done < chunk_elements ? elements - done : chunk_elements);
      buffer.resize(count);
      const std::uint64_t file_offset =
          segment.skip + (array_offset + (first + done) * sizeof(T) - segment.offset);
      std::size_t got = 0;
      while (got < count * sizeof(T)) {
        const ssize_t n = ::pread(fd, reinterpret_cast<char *>(buffer.data()) + got,
                                  count * sizeof(T) - got,
                                  static_cast<off_t>(file_offset + got));
        if (n < 0 && errno == EINTR) continue;
        if (n <= 0)
          throw std::runtime_error("GIDS bam_compat: short read from image file '" +
                                   segment.path + "' at offset " +
                                   std::to_string(file_offset + got));
        got += static_cast<std::size_t>(n);
      }
      const cudaError_t status = array.upload(buffer.data(), count, first + done);
      if (status != cudaSuccess)
        throw std::runtime_error("GIDS bam_compat: image upload failed: " +
                                 cuda_error_text(status));
      done += count;
    }
  } catch (...) {
    ::close(fd);
    throw;
  }
  ::close(fd);
}

// Initialise the array covering SSD bytes [byte_offset, byte_offset + bytes)
// from every image segment that intersects it, whole elements only (a
// segment boundary inside an element leaves that element untouched). Returns
// the number of bytes uploaded; 0 when no segment intersects the range.
template <typename Array, typename T>
std::uint64_t upload_from_image(Array &array, const std::vector<image_segment> &segments,
                                std::uint64_t byte_offset, std::uint64_t bytes, const T *tag) {
  std::uint64_t total = 0;
  const std::uint64_t range_end = byte_offset + bytes;
  for (const image_segment &segment : segments) {
    const std::uint64_t lo = segment.offset > byte_offset ? segment.offset : byte_offset;
    const std::uint64_t hi = segment.end() < range_end ? segment.end() : range_end;
    if (lo >= hi) continue;
    const std::uint64_t first = (lo - byte_offset + sizeof(T) - 1) / sizeof(T);
    const std::uint64_t end = (hi - byte_offset) / sizeof(T);
    if (end <= first) continue;
    upload_elements(array, segment, byte_offset, first, end - first, tag);
    total += (end - first) * sizeof(T);
  }
  return total;
}

// ---------------------------------------------------------------------------
// Raw-queue device window (M5: block / iodepth-block / readwrite).
//
// BaM's raw-queue benchmarks submit NVMe commands themselves: nvm_cmd_t built
// in registers, sq_enqueue, cq_poll, one command per thread of `req_size`
// bytes at LBA `lba`, DMA'd into a page-cache slot. The shim maps that onto
// the simulator's direct-IO mode (GIDS_DIRECT_IO_MODE=1, the same model the
// Stage-1 direct-raw rows reproduced the artifact block bench with): one
// registered storage window stands for the SSD's LBA space, and each command
// is one intercepted access to block `lba` of that window -- the backend
// turns it into a raw command of GIDS_DIRECT_IO_REQUEST_BYTES on the queue
// its policy picks, models doorbell, SSD service, PCIe DMA and CQ poll, and
// returns it to the warp. The benchmark's own queue choice (smid / round
// robin) is executed but not consulted for routing; the payload lands in the
// slot as GIDS_BAM_RAW_PAYLOAD says (see raw_device_t::payload).
//
//   GIDS_BAM_RAW_DEVICE_BYTES  size of the LBA space (0 = raw API unavailable,
//                              the default; the launcher sets it from
//                              --num_blks x 512 / the file size)
//   GIDS_BAM_RAW_PAYLOAD       none | first_word (default) | copy
// ---------------------------------------------------------------------------
struct raw_device_t {
  gids::storage_span<std::uint64_t> span;  // the LBA space as 64-bit words (empty = none)
  std::uint64_t bytes = 0;  // registered bytes
  std::uint32_t payload = 1;  // 0 none, 1 first_word, 2 copy
  std::uint64_t image_bytes = 0;  // bytes uploaded from GIDS_BAM_SSD_IMAGE
};

inline raw_device_t &raw_device_state() {
  static raw_device_t state;
  return state;
}
inline gids::storage_array<std::uint64_t> &raw_device_array() {
  static gids::storage_array<std::uint64_t> array;
  return array;
}

inline std::uint32_t raw_payload_mode() {
  const char *text = std::getenv("GIDS_BAM_RAW_PAYLOAD");
  if (!text || !*text || std::strcmp(text, "first_word") == 0) return 1;
  if (std::strcmp(text, "none") == 0) return 0;
  if (std::strcmp(text, "copy") == 0) return 2;
  throw std::runtime_error("GIDS bam_compat: GIDS_BAM_RAW_PAYLOAD must be none, first_word or copy");
}

inline std::string &raw_dump_spec() {
  static std::string spec;
  return spec;
}

inline void raw_device_dump_at_exit() {
  const std::string &spec = raw_dump_spec();
  if (spec.empty()) return;
  std::string path = spec;
  std::uint64_t bytes = raw_device_state().bytes;
  const std::size_t colon = spec.rfind(':');
  if (colon != std::string::npos && colon + 1 < spec.size() &&
      std::all_of(spec.begin() + colon + 1, spec.end(), [](char c) { return std::isdigit(static_cast<unsigned char>(c)); })) {
    path = spec.substr(0, colon);
    bytes = std::min<std::uint64_t>(bytes, std::strtoull(spec.c_str() + colon + 1, nullptr, 10));
  }
  if (bytes == 0) return;
  std::vector<std::uint64_t> words((bytes + 7) / 8);
  cudaError_t status = cudaDeviceSynchronize();
  if (status == cudaSuccess) status = raw_device_array().download(words.data(), words.size(), 0);
  if (status != cudaSuccess) {
    std::fprintf(stderr, "GIDS bam_compat: raw device dump failed: %s\n", cuda_error_text(status).c_str());
    return;
  }
  FILE *out = std::fopen(path.c_str(), "wb");
  if (!out) {
    std::fprintf(stderr, "GIDS bam_compat: raw device dump cannot open %s\n", path.c_str());
    return;
  }
  const std::size_t written = std::fwrite(words.data(), 1, static_cast<std::size_t>(bytes), out);
  std::fclose(out);
  std::fprintf(stderr, "GIDS bam_compat: raw device dump: %zu of %llu bytes to %s\n", written,
               static_cast<unsigned long long>(bytes), path.c_str());
}

// Created by the first Controller of the process when GIDS_BAM_RAW_DEVICE_BYTES
// is set: one window at storage offset 0, page-rounded, functionally
// initialised from every GIDS_BAM_SSD_IMAGE segment it covers.
inline const raw_device_t &raw_device() {
  raw_device_t &state = raw_device_state();
  static bool resolved = false;
  if (resolved) return state;
  resolved = true;
  bool set = false;
  const std::uint64_t requested = env_u64("GIDS_BAM_RAW_DEVICE_BYTES", 0, &set);
  if (!set || requested == 0) return state;
  const std::uint64_t page_size = configured_page_size();
  const std::uint64_t bytes = ((requested + page_size - 1) / page_size) * page_size;
  gids::storage_array<std::uint64_t> &array = raw_device_array();
  cudaError_t status = array.allocate(bytes / sizeof(std::uint64_t), 0);
  if (status != cudaSuccess)
    throw std::runtime_error("GIDS bam_compat: raw device window of " + std::to_string(bytes) +
                             " B at storage offset 0 failed: " + cuda_error_text(status) +
                             " [GIDS_BAM_RAW_DEVICE_BYTES; requires GIDS_STORAGE_API_MODE=explicit]");
  state.payload = raw_payload_mode();
  state.image_bytes = upload_from_image(array, image_segments(), 0, bytes,
                                        static_cast<const std::uint64_t *>(nullptr));
  // The typed API hands out no raw pointer: the raw functions address block
  // `lba` as word (lba * block_size) / 8 of this span, exactly as range_d_t
  // reads through its view.
  state.span = array.span();
  state.bytes = bytes;
  info("raw device window: " + std::to_string(bytes) + " B at storage offset 0 (" +
       std::to_string(state.image_bytes) + " B from GIDS_BAM_SSD_IMAGE), payload mode " +
       std::to_string(state.payload));
  // GIDS_BAM_RAW_DUMP=<path>[:<bytes>]: at exit, write the window's first
  // <bytes> (default: all) to <path> -- the functional evidence of a raw-write
  // run (readwrite -o 1), since the emulated SSD lives only in this process.
  const char *dump = std::getenv("GIDS_BAM_RAW_DUMP");
  if (dump && *dump) {
    raw_dump_spec() = dump;
    std::atexit(&raw_device_dump_at_exit);
  }
  return state;
}

}  // namespace gids_bam_compat

#endif  // GIDS_BAM_COMPAT_H
