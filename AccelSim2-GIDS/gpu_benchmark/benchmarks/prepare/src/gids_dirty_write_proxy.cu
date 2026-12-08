#include <cuda_runtime.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>

#include "gids_sim_alloc.hpp"

namespace {

__global__ void write_pages_kernel(std::uint64_t *data, std::size_t stride_words,
                                   std::size_t pages, unsigned passes) {
  std::size_t tid = blockIdx.x * blockDim.x + threadIdx.x;
  std::size_t nthreads = gridDim.x * blockDim.x;
  for (unsigned pass = 0; pass < passes; ++pass) {
    for (std::size_t page = tid; page < pages; page += nthreads) {
      data[page * stride_words] =
          (static_cast<std::uint64_t>(pass) << 32) ^
          static_cast<std::uint64_t>(page);
    }
  }
}

__global__ void read_pages_kernel(const std::uint64_t *data,
                                  std::size_t stride_words,
                                  std::size_t pages, unsigned passes,
                                  std::uint64_t *sink) {
  std::size_t tid = blockIdx.x * blockDim.x + threadIdx.x;
  std::size_t nthreads = gridDim.x * blockDim.x;
  std::uint64_t local = 0;
  for (unsigned pass = 0; pass < passes; ++pass) {
    for (std::size_t page = tid; page < pages; page += nthreads) {
      local ^= data[page * stride_words] + static_cast<std::uint64_t>(pass);
    }
  }
  if (sink != nullptr) sink[tid] = local;
}

__global__ void mixed_native_gids_pointer_read_kernel(
    const std::uint64_t *native_data, const std::uint64_t *gids_data,
    std::size_t stride_words, std::size_t pages, std::uint64_t *sink) {
  std::size_t tid = blockIdx.x * blockDim.x + threadIdx.x;
  bool use_gids = (threadIdx.x & 1U) != 0;
  const std::uint64_t *base = use_gids ? gids_data : native_data;
  std::size_t page = pages == 0 ? 0 : ((threadIdx.x >> 1U) % pages);
  std::uint64_t value = base[page * stride_words];
  sink[tid] = value ^ (use_gids ? 0x9e3779b97f4a7c15ULL : 0ULL);
}

std::size_t parse_size_arg(int argc, char **argv, const char *name,
                           std::size_t default_value) {
  for (int i = 1; i + 1 < argc; ++i) {
    if (std::strcmp(argv[i], name) == 0) {
      return static_cast<std::size_t>(std::strtoull(argv[i + 1], nullptr, 0));
    }
  }
  return default_value;
}

unsigned parse_u32_arg(int argc, char **argv, const char *name,
                       unsigned default_value) {
  return static_cast<unsigned>(parse_size_arg(argc, argv, name, default_value));
}

const char *parse_str_arg(int argc, char **argv, const char *name,
                          const char *default_value) {
  for (int i = 1; i + 1 < argc; ++i) {
    if (std::strcmp(argv[i], name) == 0) return argv[i + 1];
  }
  return default_value;
}

bool check_cuda(cudaError_t err, const char *where) {
  if (err == cudaSuccess) return true;
  std::fprintf(stderr, "%s failed: %s\n", where, cudaGetErrorString(err));
  return false;
}

}  // namespace

int main(int argc, char **argv) {
  std::size_t pages = parse_size_arg(argc, argv, "--pages", 8);
  std::size_t page_size = parse_size_arg(argc, argv, "--page-size", 4096);
  unsigned passes = parse_u32_arg(argc, argv, "--passes", 1);
  unsigned blocks = parse_u32_arg(argc, argv, "--blocks", 1);
  unsigned threads = parse_u32_arg(argc, argv, "--threads", 32);
  const char *mode = parse_str_arg(argc, argv, "--mode", "write");
  const char *alloc_mode = parse_str_arg(argc, argv, "--alloc", "gids");
  const char *sink_mode = parse_str_arg(argc, argv, "--sink-mode", "device");
  std::size_t manual_window_bytes =
      parse_size_arg(argc, argv, "--manual-window-bytes", 0);

  if (pages == 0 || page_size < sizeof(std::uint64_t) ||
      (page_size % sizeof(std::uint64_t)) != 0 || passes == 0 ||
      blocks == 0 || threads == 0 ||
      (std::strcmp(mode, "write") != 0 && std::strcmp(mode, "read") != 0 &&
       std::strcmp(mode, "readwrite") != 0 &&
       std::strcmp(mode, "mixedptr") != 0) ||
      (std::strcmp(alloc_mode, "gids") != 0 &&
       std::strcmp(alloc_mode, "cuda") != 0) ||
      (std::strcmp(sink_mode, "device") != 0 &&
       std::strcmp(sink_mode, "none") != 0)) {
    std::fprintf(stderr,
                 "usage: gids_dirty_write_proxy [--pages N] [--page-size B] "
                 "[--passes N] [--blocks N] [--threads N] "
                 "[--mode write|read|readwrite|mixedptr] [--alloc gids|cuda] "
                 "[--manual-window-bytes B] [--sink-mode device|none]\n");
    return 2;
  }

  std::size_t bytes = pages * page_size;
  std::size_t stride_words = page_size / sizeof(std::uint64_t);
  gids_sim::gids_array<std::uint64_t> storage;
  if (std::strcmp(alloc_mode, "gids") == 0) {
    if (!check_cuda(gids_sim::gids_malloc_array(
                        &storage, pages * stride_words,
                        "gids_dirty_write_proxy"),
                    "gids_malloc_array")) {
      return 1;
    }
  } else {
    storage.count = pages * stride_words;
    storage.bytes = bytes;
    if (!check_cuda(cudaMalloc(reinterpret_cast<void **>(&storage.data),
                               storage.bytes),
                    "cudaMalloc storage")) {
      return 1;
    }
    if (manual_window_bytes != 0 &&
        gids_sim::register_storage_window(storage.data, manual_window_bytes, 0,
                                          "gids_dirty_write_proxy_manual") != 0) {
      std::fprintf(stderr, "register_storage_window failed\n");
      gids_sim::gids_free_array(&storage);
      return 1;
    }
  }

  if (std::strcmp(mode, "write") == 0 ||
      std::strcmp(mode, "readwrite") == 0) {
    write_pages_kernel<<<blocks, threads>>>(storage.data, stride_words, pages,
                                            passes);
    if (!check_cuda(cudaGetLastError(), "write_pages_kernel launch")) {
      gids_sim::gids_free_array(&storage);
      return 1;
    }
  }

  std::uint64_t *sink = nullptr;
  std::uint64_t host_sink = 0;
  std::uint64_t *native_data = nullptr;
  bool use_device_sink = std::strcmp(sink_mode, "device") == 0;
  if (std::strcmp(mode, "read") == 0 ||
      std::strcmp(mode, "readwrite") == 0 ||
      std::strcmp(mode, "mixedptr") == 0) {
    std::size_t sink_elems =
        static_cast<std::size_t>(blocks) * static_cast<std::size_t>(threads);
    if (use_device_sink) {
      if (!check_cuda(cudaMalloc(&sink, sink_elems * sizeof(std::uint64_t)),
                      "cudaMalloc sink")) {
        gids_sim::gids_free_array(&storage);
        return 1;
      }
      if (!check_cuda(cudaMemset(sink, 0, sink_elems * sizeof(std::uint64_t)),
                      "cudaMemset sink")) {
        cudaFree(sink);
        gids_sim::gids_free_array(&storage);
        return 1;
      }
    }
    if (std::strcmp(mode, "mixedptr") == 0) {
      if (!use_device_sink) {
        std::fprintf(stderr, "mixedptr mode requires --sink-mode device\n");
        gids_sim::gids_free_array(&storage);
        return 2;
      }
      if (!check_cuda(cudaMalloc(&native_data, bytes),
                      "cudaMalloc native_data")) {
        cudaFree(sink);
        gids_sim::gids_free_array(&storage);
        return 1;
      }
      if (!check_cuda(cudaMemset(native_data, 0x5a, bytes),
                      "cudaMemset native_data")) {
        cudaFree(native_data);
        cudaFree(sink);
        gids_sim::gids_free_array(&storage);
        return 1;
      }
      mixed_native_gids_pointer_read_kernel<<<blocks, threads>>>(
          native_data, storage.data, stride_words, pages, sink);
    } else {
      read_pages_kernel<<<blocks, threads>>>(storage.data, stride_words, pages,
                                             passes, sink);
    }
    if (!check_cuda(cudaGetLastError(), "read_pages_kernel launch")) {
      if (native_data) cudaFree(native_data);
      cudaFree(sink);
      gids_sim::gids_free_array(&storage);
      return 1;
    }
    if (use_device_sink) {
      if (!check_cuda(cudaMemcpy(&host_sink, sink, sizeof(std::uint64_t),
                                 cudaMemcpyDeviceToHost),
                      "cudaMemcpy sink")) {
        if (native_data) cudaFree(native_data);
        cudaFree(sink);
        gids_sim::gids_free_array(&storage);
        return 1;
      }
    }
    if (native_data) cudaFree(native_data);
    if (sink) cudaFree(sink);
  }

  if (!check_cuda(cudaDeviceSynchronize(), "cudaDeviceSynchronize")) {
    gids_sim::gids_free_array(&storage);
    return 1;
  }

  std::printf("gids_dirty_write_proxy pages=%zu page_size=%zu bytes=%zu "
              "passes=%u blocks=%u threads=%u mode=%s alloc=%s "
              "manual_window_bytes=%zu sink_mode=%s sink=%llu\n",
              pages, page_size, bytes, passes, blocks, threads, mode,
              alloc_mode, manual_window_bytes, sink_mode,
              static_cast<unsigned long long>(host_sink));
  gids_sim::gids_free_array(&storage);
  return 0;
}
