#include <cuda_runtime.h>
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <exception>
#include <vector>

// Include these in the same order as the upstream host application. Only
// controller setup is replaced; the clock cache, array API, SQ and CQ service
// below come from the pinned AGILE distribution.
#include "agile_swcache.h"
#include "agile_ctrl.h"
#include "cache_impl.h"
#include "table_impl.h"
#include "page_read_fixture.cuh"
#include "sim_transport.h"
#include "../bam_emu/emu_config.h"

namespace {

using GPUCache = GPUClockReplacementCache<DisableCPUCache, SimpleShareTable>;
using Control = AgileCtrl<GPUCache, DisableCPUCache, SimpleShareTable>;
using Hierarchy = AgileCacheHierarchy<GPUCache, DisableCPUCache, SimpleShareTable>;
constexpr unsigned kDepth = 64;

// The two CTAs can progress independently, including when the simulator runs
// only one CUDA kernel at a time. CTA 0 is the upstream one-warp CQ service for
// queue 0. CTA 1 consumes exactly one 64-bit word per lane and page.
__global__ void agile_page_read(Control* ctrl, unsigned pages, unsigned prefetch_pages,
                                std::uint64_t* words) {
    if (blockIdx.x == 0) {
        ctrl->pollingService2();
        return;
    }
    AgileLockChain chain;
    auto array = ctrl->getArrayWrap<std::uint64_t>(chain);
    for (unsigned page = 0; page < pages; ++page) {
        if (prefetch_pages && prefetch_pages < pages - page)
            ctrl->prefetch(0, page + prefetch_pages);
        const std::size_t word = std::size_t(page) * gd_io::words_per_page + threadIdx.x;
        words[std::size_t(page) * gd_io::warp_words + threadIdx.x] = array[0][word];
    }
    __syncwarp();
    if (threadIdx.x == 0) {
        __threadfence();
        atomicExch(ctrl->stop_signal, 1u);
    }
}

class DeviceObjects {
public:
    template <typename T>
    T* allocate(std::size_t count = 1) {
        T* ptr;
        cuda_err_chk(cudaMalloc(&ptr, count * sizeof(T)));
        allocations_.push_back(ptr);
        return ptr;
    }

    template <typename T>
    void copy(T* dest, const T& src) {
        cuda_err_chk(cudaMemcpy(dest, &src, sizeof(T), cudaMemcpyHostToDevice));
    }

    ~DeviceObjects() {
        for (void* p : allocations_) cudaFree(p);
    }

private:
    std::vector<void*> allocations_;
};

int run(int argc, char** argv) {
    const auto options = gd_io::page_read_options(argc, argv);
    // The upstream cache computes its byte offset in 32 bits, and its SQ
    // stores the starting 512-byte LBA in DW10 with DW11 set to zero.
    if (options.cache_pages > (1u << 20))
        throw std::invalid_argument("AGILE supports at most 2^20 4 KiB cache slots");
    if (options.pages > (1u << 29))
        throw std::invalid_argument("AGILE supports at most 2^29 4 KiB SSD pages");
    if (options.pages > bam_emu::config().capacity_bytes / gd_io::page_bytes)
        throw std::invalid_argument("requested pages exceed the simulated NVMe namespace capacity");
    gdio_agile::SimTransport transport(1, kDepth);
    const auto& io = transport.queue(0);
    DeviceObjects objects;
    AgileQueuePair pair(io.sq, io.cq, io.sq_doorbell, io.cq_doorbell, kDepth, 0, 0);
    cuda_err_chk(cudaMemset(pair.sq.cmd_status, 0, kDepth * sizeof(unsigned)));
    auto* device_pair = objects.allocate<AgileQueuePair>();
    objects.copy(device_pair, pair);
    AgileNvmeDev drive(1, kDepth);
    drive.pairs = device_pair;
    AgilePollingList polling{};
    polling.pairs = device_pair;
    polling.num_pairs = 1;

    // The simulator ABI accepts simulated device addresses for PRP1.
    // Give every 4 KiB cache slot a page-aligned DMA destination, independently
    // of the alignment chosen by the simulated CUDA allocator.
    const std::size_t cache_bytes = std::size_t(options.cache_pages) * gd_io::page_bytes;
    auto* storage = objects.allocate<unsigned char>(cache_bytes + gd_io::page_bytes - 1);
    const auto aligned = (reinterpret_cast<std::uintptr_t>(storage) + gd_io::page_bytes - 1)
                       & ~std::uintptr_t(gd_io::page_bytes - 1);
    cuda_err_chk(cudaMemset(reinterpret_cast<void*>(aligned), 0xff, cache_bytes));
    GPUCache cache(options.cache_pages, gd_io::page_bytes, options.pages);
    cache.setPinedMem(reinterpret_cast<void*>(aligned), aligned);
    cuda_err_chk(cudaMemset(cache.cache_status, 0, sizeof(unsigned) * options.cache_pages));
    cuda_err_chk(cudaMemset(cache.cache_ref, 0, sizeof(unsigned) * options.cache_pages));
    cuda_err_chk(cudaMemset(cache.bufChain, 0, sizeof(AgileBuf*) * options.cache_pages));
    // A dummy slot keeps the disabled CPU cache's upstream constructor from
    // requesting zero bytes. DisableCPUCache always bypasses it.
    DisableCPUCache cpu_cache(1, gd_io::page_bytes);
    SimpleShareTable share_table(std::max(1u, options.cache_pages / 4));
    Control ctrl{};
    Hierarchy hierarchy{};
    auto* device_ctrl = objects.allocate<Control>();
    auto* device_hierarchy = objects.allocate<Hierarchy>();
    auto* device_cache = objects.allocate<GPUCache>();
    auto* device_cpu_cache = objects.allocate<DisableCPUCache>();
    auto* device_share_table = objects.allocate<SimpleShareTable>();
    ctrl.dev = objects.allocate<AgileNvmeDev>();
    ctrl.list = objects.allocate<AgilePollingList>();
    ctrl.stop_signal = objects.allocate<unsigned>();
    ctrl.buf_size = gd_io::page_bytes;
    ctrl.cache_hierarchy = device_hierarchy;
    hierarchy.gpu_cache = device_cache;
    hierarchy.cpu_cache = device_cpu_cache;
    hierarchy.share_table = device_share_table;
    hierarchy.ctrl = device_ctrl;
    cache.setCacheHierarchy(device_hierarchy);
    cpu_cache.setCacheHierarchy(device_hierarchy);
    objects.copy(ctrl.dev, drive);
    objects.copy(ctrl.list, polling);
    objects.copy(device_ctrl, ctrl);
    objects.copy(device_hierarchy, hierarchy);
    objects.copy(device_cache, cache);
    objects.copy(device_cpu_cache, cpu_cache);
    objects.copy(device_share_table, share_table);

    const std::size_t stride = std::size_t(options.pages) * gd_io::warp_words;
    std::vector<std::uint64_t> words(stride * options.passes);
    auto* output = objects.allocate<std::uint64_t>(words.size());
    cuda_err_chk(cudaMemset(output, 0xff, words.size() * sizeof(*output)));
    for (unsigned pass = 0; pass < options.passes; ++pass) {
        cuda_err_chk(cudaMemset(ctrl.stop_signal, 0, sizeof(unsigned)));
        agile_page_read<<<2, gd_io::warp_words>>>(device_ctrl, options.pages, options.prefetch_pages,
                                                  output + pass * stride);
        cuda_err_chk(cudaGetLastError());
        cuda_err_chk(cudaDeviceSynchronize());
    }
    cuda_err_chk(cudaMemcpy(words.data(), output, words.size() * sizeof(*output),
                            cudaMemcpyDeviceToHost));
    transport.close();
    return gd_io::verify_page_reads("agile", options, words.data());
}

}  // namespace

int main(int argc, char** argv) {
    try {
        return run(argc, argv);
    } catch (const std::exception& error) {
        std::fprintf(stderr, "agile page read: %s\n", error.what());
        return 1;
    }
}
