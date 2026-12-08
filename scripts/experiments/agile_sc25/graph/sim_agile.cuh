#pragma once

#include <cuda_runtime.h>
#include <algorithm>
#include <cstdint>
#include <limits>
#include <memory>
#include <stdexcept>
#include <vector>
#include "agile_swcache.h"
#include "agile_ctrl.h"
#include "cache_impl.h"
#include "table_impl.h"
#include "sim_transport.h"

namespace sc25 {
using GPUCache = GPUClockReplacementCache<DisableCPUCache, SimpleShareTable>;
using Control = AgileCtrl<GPUCache, DisableCPUCache, SimpleShareTable>;
using Hierarchy = AgileCacheHierarchy<GPUCache, DisableCPUCache, SimpleShareTable>;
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

class AgileContext {
    DeviceObjects objects;
    gdio_agile::SimTransport transport;
public:
    Control* device_ctrl;
    unsigned* stop_signal;

    AgileContext(unsigned slots, unsigned backing_pages, unsigned queues = 1, unsigned depth = 64)
        : transport(queues, depth) {
        if (!slots || slots > (1u << 20) || !backing_pages || backing_pages > (1u << 29))
            throw std::invalid_argument("invalid AGILE cache or backing extent");
        if (depth < 64 || (depth & (depth - 1)))
            throw std::invalid_argument("AGILE requires a power-of-two queue depth of at least 64");
        auto* device_pair = objects.allocate<AgileQueuePair>(queues);
        for (unsigned i = 0; i < queues; ++i) {
            const auto& io = transport.queue(i);
            AgileQueuePair pair(io.sq, io.cq, io.sq_doorbell, io.cq_doorbell, depth, i, 0);
            cuda_err_chk(cudaMemset(pair.sq.cmd_status, 0, depth * sizeof(unsigned)));
            objects.copy(device_pair + i, pair);
        }
        AgileNvmeDev drive(queues, depth);
        drive.pairs = device_pair;
        AgilePollingList polling{};
        polling.pairs = device_pair;
        polling.num_pairs = queues;
        // The simulator ABI accepts simulated device addresses for PRP1.
        // Give every 4 KiB cache slot a page-aligned DMA destination, independently
        // of the alignment chosen by the simulated CUDA allocator.
        const std::size_t cache_bytes = std::size_t(slots) * 4096u;
        auto* storage = objects.allocate<unsigned char>(cache_bytes + 4096u - 1);
        const auto aligned = (reinterpret_cast<std::uintptr_t>(storage) + 4096u - 1)
                           & ~std::uintptr_t(4096u - 1);
        cuda_err_chk(cudaMemset(reinterpret_cast<void*>(aligned), 0xff, cache_bytes));
        GPUCache cache(slots, 4096u, backing_pages);
        cache.setPinedMem(reinterpret_cast<void*>(aligned), aligned);
        cuda_err_chk(cudaMemset(cache.cache_status, 0, sizeof(unsigned) * slots));
        cuda_err_chk(cudaMemset(cache.cache_ref, 0, sizeof(unsigned) * slots));
        cuda_err_chk(cudaMemset(cache.bufChain, 0, sizeof(AgileBuf*) * slots));
        // A dummy slot keeps the disabled CPU cache's upstream constructor from
        // requesting zero bytes. DisableCPUCache always bypasses it.
        DisableCPUCache cpu_cache(1, 4096u);
        SimpleShareTable share_table(std::max(1u, slots / 4));
        Control ctrl{};
        Hierarchy hierarchy{};
        device_ctrl = objects.allocate<Control>();
        auto* device_hierarchy = objects.allocate<Hierarchy>();
        auto* device_cache = objects.allocate<GPUCache>();
        auto* device_cpu_cache = objects.allocate<DisableCPUCache>();
        auto* device_share_table = objects.allocate<SimpleShareTable>();
        ctrl.dev = objects.allocate<AgileNvmeDev>();
        ctrl.list = objects.allocate<AgilePollingList>();
        ctrl.stop_signal = stop_signal = objects.allocate<unsigned>();
        ctrl.buf_size = 4096u;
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

    }
    void reset_service() { cuda_err_chk(cudaMemset(stop_signal, 0, sizeof(unsigned))); }
    void close() { transport.close(); }
};
} // namespace sc25
