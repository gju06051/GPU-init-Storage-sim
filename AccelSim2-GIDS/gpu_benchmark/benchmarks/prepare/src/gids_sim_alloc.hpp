#ifndef GIDS_SIM_ALLOC_HPP
#define GIDS_SIM_ALLOC_HPP

#include <cuda_runtime.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace gids_sim {

// This is the historical TSV shim, not the typed programming API. Reject a
// mixed configuration instead of silently leaving storage on the native path.
inline bool explicit_storage_api_selected() {
  const char *mode = std::getenv("GIDS_STORAGE_API_MODE");
  return mode && std::strcmp(mode, "explicit") == 0;
}

inline int register_storage_window(const void *ptr, std::size_t bytes,
                                   std::uint64_t storage_offset,
                                   const char *label) {
  if (explicit_storage_api_selected()) return -1;
  const char *path = std::getenv("GIDS_STORAGE_WINDOW_FILE");
  if (path == nullptr || path[0] == '\0') return 0;

  FILE *file = std::fopen(path, "a");
  if (file == nullptr) return -1;
  std::fprintf(file, "0x%llx 0x%llx 0x%llx %s\n",
               static_cast<unsigned long long>(
                   reinterpret_cast<std::uintptr_t>(ptr)),
               static_cast<unsigned long long>(bytes),
               static_cast<unsigned long long>(storage_offset),
               label == nullptr ? "gids_alloc" : label);
  std::fclose(file);
  return 0;
}

template <typename T>
struct gids_array {
  gids_array() : data(nullptr), count(0), bytes(0) {}
  T *data;
  std::size_t count;
  std::size_t bytes;
};

template <typename T>
cudaError_t gids_malloc_array(gids_array<T> *array, std::size_t count,
                              const char *label = "gids_array",
                              std::uint64_t storage_offset = 0) {
  if (array == nullptr) return cudaErrorInvalidValue;
  if (explicit_storage_api_selected()) return cudaErrorNotSupported;
  array->data = nullptr;
  array->count = count;
  array->bytes = count * sizeof(T);
  cudaError_t err = cudaMalloc(reinterpret_cast<void **>(&array->data),
                               array->bytes);
  if (err != cudaSuccess) return err;
  if (register_storage_window(array->data, array->bytes, storage_offset,
                              label) != 0) {
    cudaFree(array->data);
    array->data = nullptr;
    array->count = 0;
    array->bytes = 0;
    return cudaErrorUnknown;
  }
  return cudaSuccess;
}

template <typename T>
void gids_free_array(gids_array<T> *array) {
  if (array == nullptr || array->data == nullptr) return;
  cudaFree(array->data);
  array->data = nullptr;
  array->count = 0;
  array->bytes = 0;
}

}  // namespace gids_sim

#endif  // GIDS_SIM_ALLOC_HPP
