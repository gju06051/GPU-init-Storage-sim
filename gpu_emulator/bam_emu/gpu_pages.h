// GPU page size of the device memory that bam_emu hands to BaM, and of
// cache_bench's direct array.
//
//   2m  : cudaMalloc, which the driver maps with 2 MiB pages (the default);
//   64k : managed memory, resident on the GPU, with one preferred-location
//         advice per 1 MiB. The advice splits the driver's ranges below
//         2 MiB, so the driver maps them with 64 KiB pages. Managed memory
//         without the split is mapped with 2 MiB pages once resident.
// src/page_probe.cu measures the page size each method gives.
//
// Settings: GPU_UBENCH_GPU_PAGES for all memory (cache_bench --gpu-pages),
// and per kind of BaM memory, overriding it:
//   GPU_UBENCH_GPU_PAGES_DMA     createDma: cache pages, queues, PRP lists
//   GPU_UBENCH_GPU_PAGES_BUFFER  createBuffer: page states, page and slot
//                                translation arrays, counters
// Kept apart from emu_config.h, which host-only tests compile without CUDA.
#pragma once

#include <cuda_runtime.h>

#include <cstdint>
#include <cstdlib>
#include <stdexcept>
#include <string>

namespace bam_emu {

enum class GpuPages : uint32_t { p2m = 0, p64k = 1 };

// dma: createDma; buffer: createBuffer; other: memory outside BaM (cache_bench's
// direct array), which follows the setting for all memory.
enum class MemKind : uint32_t { dma = 0, buffer = 1, other = 2 };

inline const char* gpu_pages_name(GpuPages p) { return p == GpuPages::p64k ? "64k" : "2m"; }

inline bool parse_gpu_pages(const std::string& s, GpuPages& p) {
    if (s == "2m") p = GpuPages::p2m;
    else if (s == "64k") p = GpuPages::p64k;
    else return false;
    return true;
}

struct GpuPagesConfig {
    GpuPages all = GpuPages::p2m;
    int dma = -1;     // a GpuPages value, or -1: follow `all`
    int buffer = -1;
};

inline GpuPagesConfig& gpu_pages_config() {
    static GpuPagesConfig c = [] {
        GpuPagesConfig x;
        auto read = [](const char* var, GpuPages& p) {
            const char* v = std::getenv(var);
            if (!v || !*v) return false;
            if (!parse_gpu_pages(v, p)) throw std::runtime_error(std::string("bad ") + var + ": " + v + " (want 2m|64k)");
            return true;
        };
        read("GPU_UBENCH_GPU_PAGES", x.all);
        GpuPages p;
        if (read("GPU_UBENCH_GPU_PAGES_DMA", p)) x.dma = (int)p;
        if (read("GPU_UBENCH_GPU_PAGES_BUFFER", p)) x.buffer = (int)p;
        return x;
    }();
    return c;
}

// The setting for all memory (what --gpu-pages sets).
inline GpuPages& gpu_pages() { return gpu_pages_config().all; }

inline GpuPages gpu_pages_for(MemKind k) {
    const GpuPagesConfig& c = gpu_pages_config();
    const int v = k == MemKind::dma ? c.dma : k == MemKind::buffer ? c.buffer : -1;
    return v < 0 ? c.all : (GpuPages)v;
}

// Device memory of the kind's page size; free it with cudaFree.
inline cudaError_t device_malloc(void** p, size_t bytes, int device, MemKind kind = MemKind::other) {
    if (gpu_pages_for(kind) == GpuPages::p2m) return cudaMalloc(p, bytes);
    cudaError_t e = cudaMallocManaged(p, bytes);
    const size_t chunk = 1u << 20;
    for (size_t o = 0; e == cudaSuccess && o < bytes; o += chunk)
        e = cudaMemAdvise((char*)*p + o, bytes - o < chunk ? bytes - o : chunk, cudaMemAdviseSetPreferredLocation,
                          device);
    if (e == cudaSuccess) e = cudaMemPrefetchAsync(*p, bytes, device, 0);
    if (e == cudaSuccess) e = cudaStreamSynchronize(0);
    return e;
}

}  // namespace bam_emu
