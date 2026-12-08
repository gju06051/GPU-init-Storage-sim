#ifndef GIDS_TEST_CUDA_RUNTIME_H
#define GIDS_TEST_CUDA_RUNTIME_H

// CPU-only test double. Never put this directory on production include paths.
#include <cstddef>

enum cudaError_t {
  cudaSuccess = 0,
  cudaErrorInvalidValue = 1,
  cudaErrorMemoryAllocation = 2,
  cudaErrorNotReady = 600,
  cudaErrorNotSupported = 801,
  cudaErrorUnknown = 999
};

enum cudaMemcpyKind {
  cudaMemcpyHostToHost = 0,
  cudaMemcpyHostToDevice = 1,
  cudaMemcpyDeviceToHost = 2,
  cudaMemcpyDeviceToDevice = 3
};

cudaError_t cudaMalloc(void **address, std::size_t bytes);
cudaError_t cudaFree(void *address);
cudaError_t cudaMemcpy(void *destination, const void *source, std::size_t bytes,
                      cudaMemcpyKind kind);
cudaError_t cudaDeviceSynchronize();

#endif
