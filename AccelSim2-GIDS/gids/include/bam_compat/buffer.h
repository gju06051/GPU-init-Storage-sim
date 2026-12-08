#ifndef __BENCHMARK_BUFFER_H__
#define __BENCHMARK_BUFFER_H__

// GIDS bam_compat shim of BaM include/buffer.h.
//
// createBuffer() is a real device allocation (cudaMalloc + cudaMemset(0))
// released through the shared_ptr deleter, exactly what the shim's host
// objects need for their device mirrors. createDma() returns a synthetic
// descriptor over a device allocation: there is no DMA mapping in GIDS and
// the io addresses are the device addresses themselves.

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <memory>
#include <new>
#include <stdexcept>
#include <string>
#include <vector>

#include "gids_bam_compat.h"
#include "nvm_error.h"
#include "nvm_types.h"
#include "nvm_util.h"
#include "util.h"

using error = std::runtime_error;
using std::string;

typedef std::shared_ptr<nvm_dma_t> DmaPtr;
typedef std::shared_ptr<void> BufferPtr;

inline BufferPtr createBuffer(size_t size) {
  void *buffer = nullptr;
  cudaError_t err = cudaHostAlloc(&buffer, size, cudaHostAllocDefault);
  if (err != cudaSuccess)
    throw error(string("Failed to allocate host memory: ") +
                gids_bam_compat::cuda_error_text(err));
  return BufferPtr(buffer, [](void *ptr) { cudaFreeHost(ptr); });
}

inline BufferPtr createBuffer(size_t size, int cudaDevice) {
  if (cudaDevice < 0) return createBuffer(size);
  void *buffer = nullptr;
  cudaError_t err = cudaMalloc(&buffer, size ? size : 1);
  if (err != cudaSuccess)
    throw error(string("Failed to allocate device memory: ") +
                gids_bam_compat::cuda_error_text(err));
  err = cudaMemset(buffer, 0, size ? size : 1);
  if (err != cudaSuccess) {
    cudaFree(buffer);
    throw error(string("Failed to clear device memory: ") +
                gids_bam_compat::cuda_error_text(err));
  }
  return BufferPtr(buffer, [](void *ptr) { cudaFree(ptr); });
}

inline DmaPtr createDma(const nvm_ctrl_t *ctrl, size_t size, int cudaDevice) {
  const size_t page_size = (ctrl && ctrl->page_size) ? ctrl->page_size : 4096;
  const size_t n_pages = (size + page_size - 1) / page_size;
  BufferPtr backing = createBuffer(n_pages * page_size, cudaDevice);
  std::vector<uint64_t> *ioaddrs = new std::vector<uint64_t>(n_pages ? n_pages : 1);
  for (size_t i = 0; i < ioaddrs->size(); ++i)
    (*ioaddrs)[i] = reinterpret_cast<uint64_t>(backing.get()) + i * page_size;
  nvm_dma_t *dma = new nvm_dma_t;
  dma->vaddr = backing.get();
  dma->local = cudaDevice < 0;
  dma->contiguous = 1;
  dma->page_size = page_size;
  dma->n_ioaddrs = n_pages;
  dma->ioaddrs = ioaddrs->data();
  return DmaPtr(dma, [backing, ioaddrs](nvm_dma_t *descriptor) {
    delete ioaddrs;
    delete descriptor;
  });
}

inline DmaPtr createDma(const nvm_ctrl_t *ctrl, size_t size) { return createDma(ctrl, size, -1); }

inline DmaPtr createDma(const nvm_ctrl_t *ctrl, size_t size, uint32_t adapter, uint32_t id) {
  (void)adapter;
  (void)id;
  return createDma(ctrl, size, -1);
}

inline DmaPtr createDma(const nvm_ctrl_t *ctrl, size_t size, int cudaDevice, uint32_t adapter,
                        uint32_t id) {
  (void)adapter;
  (void)id;
  return createDma(ctrl, size, cudaDevice);
}

#endif  // __BENCHMARK_BUFFER_H__
