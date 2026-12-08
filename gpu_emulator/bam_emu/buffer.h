#ifndef __BENCHMARK_BUFFER_H__
#define __BENCHMARK_BUFFER_H__

// gpu_emulator replacement for BaM's include/buffer.h.
//
// BaM maps each DMA region through libnvm and its kernel module so that the
// NVMe controller can reach it. Under emulation the controller is a CUDA
// kernel on the same GPU, so a DMA region is plain cudaMalloc memory and
// each MPS-sized "I/O address" is the GPU virtual address of that page; the
// emulator dereferences PRPs directly. Sizes, the 64 KiB (DMA) and 32 B
// (buffer) alignment and the zero fill follow BaM's getDeviceMemory*(), so
// the device-side structures keep BaM's alignment. Device memory comes from
// bam_emu::device_malloc (gpu_pages.h): cudaMalloc, or with
// GPU_UBENCH_GPU_PAGES=64k memory the GPU maps with 64 KiB pages.
//
// Deleters call cudaFree, which synchronizes the device: destroy these
// objects only after the emulator kernel has stopped.

#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <memory>
#include <new>
#include <stdexcept>
#include <string>

#include "cuda.h"
#include <cuda_runtime.h>
#include "gpu_pages.h"
#include "nvm_types.h"
#include "nvm_util.h"
#include "util.h"

using error = std::runtime_error;
using std::string;

typedef std::shared_ptr<nvm_dma_t> DmaPtr;

typedef std::shared_ptr<void> BufferPtr;

namespace bam_emu {

inline void cuda_check(cudaError_t err, const char* what) {
    if (err != cudaSuccess) throw error(string(what) + ": " + cudaGetErrorString(err));
}

// Descriptor with one MPS-sized I/O address per page, as libnvm builds it.
inline nvm_dma_t* make_dma_descriptor(void* vaddr, uint64_t io_base, size_t size, size_t page_size,
                                      bool local) {
    size_t n = (size + page_size - 1) / page_size;
    nvm_dma_t* dma = (nvm_dma_t*)std::calloc(1, sizeof(nvm_dma_t) + n * sizeof(uint64_t));
    if (!dma) throw error("make_dma_descriptor: out of host memory");
    dma->vaddr = vaddr;
    dma->local = local ? 1 : 0;
    dma->contiguous = 1;
    dma->page_size = page_size;
    dma->n_ioaddrs = n;
    for (size_t i = 0; i < n; i++) dma->ioaddrs[i] = io_base + i * page_size;
    return dma;
}

}  // namespace bam_emu

// Host memory. BaM: posix_memalign + nvm_dma_map_host. Emulation: mapped
// pinned memory, whose device alias serves as the I/O address.
inline DmaPtr createDma(const nvm_ctrl_t* ctrl, size_t size) {
    void* host = nullptr;
    bam_emu::cuda_check(cudaHostAlloc(&host, size, cudaHostAllocMapped), "createDma(host): cudaHostAlloc");
    std::memset(host, 0, size);
    void* dev = nullptr;
    bam_emu::cuda_check(cudaHostGetDevicePointer(&dev, host, 0), "createDma(host): cudaHostGetDevicePointer");
    nvm_dma_t* dma = bam_emu::make_dma_descriptor(host, (uint64_t)dev, size, ctrl->page_size, false);
    return DmaPtr(dma, [host](nvm_dma_t* d) {
        std::free(d);
        cudaFreeHost(host);
    });
}

inline DmaPtr createDma(const nvm_ctrl_t* ctrl, size_t size, int cudaDevice) {
    if (cudaDevice < 0) {
        return createDma(ctrl, size);
    }
    bam_emu::cuda_check(cudaSetDevice(cudaDevice), "createDma: cudaSetDevice");
    void* orig = nullptr;
    bam_emu::cuda_check(bam_emu::device_malloc(&orig, size + 64 * 1024, cudaDevice, bam_emu::MemKind::dma), "createDma: device_malloc");
    void* buf = (void*)((((uint64_t)orig) + (64 * 1024)) & 0xffffffffff0000);
    bam_emu::cuda_check(cudaMemset(buf, 0, size), "createDma: cudaMemset");
    nvm_dma_t* dma = bam_emu::make_dma_descriptor(buf, (uint64_t)buf, size, ctrl->page_size, true);
    return DmaPtr(dma, [orig](nvm_dma_t* d) {
        std::free(d);
        cudaFree(orig);
    });
}

inline BufferPtr createBuffer(size_t size) {
    void* buffer = nullptr;
    bam_emu::cuda_check(cudaHostAlloc(&buffer, size, cudaHostAllocDefault), "createBuffer: cudaHostAlloc");
    return BufferPtr(buffer, [](void* ptr) { cudaFreeHost(ptr); });
}

inline BufferPtr createBuffer(size_t size, int cudaDevice) {
    if (cudaDevice < 0) {
        return createBuffer(size);
    }
    bam_emu::cuda_check(cudaSetDevice(cudaDevice), "createBuffer: cudaSetDevice");
    void* orig = nullptr;
    bam_emu::cuda_check(bam_emu::device_malloc(&orig, size + 128, cudaDevice, bam_emu::MemKind::buffer), "createBuffer: device_malloc");
    bam_emu::cuda_check(cudaMemset(orig, 0, size + 128), "createBuffer: cudaMemset");
    void* buf = (void*)((((uint64_t)orig) + (128)) & 0xffffffffffffe0);
    return BufferPtr(buf, [orig](void* ptr) {
        __ignore(ptr);
        cudaFree(orig);
    });
}

#endif
