// BaM's warm-hit software path on device memory (2026-10-03), standalone so it builds
// with memory-order qualifiers (the suite's GIDS build rejects them for bench-sim).
// - sw / sw2: benchmarks/bam/k_probe.cuh hit_probe_sw, unchanged (plain atomics and two
//   __threadfence per access; sw2 adds the L1-bypassing loads and three descriptor loads).
// - acqrel / acqrel2: the same path with BaM's own orders (libcu++ atomic_ref, as in
//   page_cache.h): relaxed range counters, acquire page-state add, release page-state sub.
// Chase over 64 pages of 4 KiB, all 32 lanes on one page (spread 0), after a warm pass.
// Output: HIT_SW <variant> warps=<n> cyc=<cycles per step, mean over warps>
// usage: hit_sw_probe [iters_w1] [iters_w352]
#include <cuda/atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

constexpr unsigned kFull = 0xffffffffu;
__device__ __forceinline__ uint32_t lane_id_() { return threadIdx.x & 31; }
__device__ __forceinline__ uint64_t global_warp() { return (blockIdx.x * (uint64_t)blockDim.x + threadIdx.x) / 32; }
__device__ __forceinline__ uint64_t clk() { uint64_t t; asm volatile("mov.u64 %0, %%clock64;" : "=l"(t)::"memory"); return t; }
__device__ __forceinline__ uint64_t probe_start(uint64_t w, uint32_t lane, uint64_t n_pages, uint32_t spread) {
    return (w * 7 + (spread ? lane * (n_pages / 32) : 0)) % n_pages;
}
using ARef = cuda::atomic_ref<unsigned long long, cuda::thread_scope_device>;

// ORDERS 0: hit_probe_sw as in the suite; 1: BaM's libcu++ orders
template <int ORDERS>
__global__ void hit_sw(const int64_t* data, uint64_t n_pages, uint32_t page_elems, uint32_t spread, uint32_t iters,
                       uint32_t chase, uint64_t n_warps, unsigned long long* page_state, const uint64_t* page_slot,
                       unsigned long long* counters, const uint64_t* desc, uint32_t full, int64_t* sink,
                       unsigned long long* cycles) {
    const uint32_t lane = lane_id_(), count = spread ? 1u : 32u;
    const bool master = spread || lane == 0;
    const uint64_t w = global_warp();
    if (w >= n_warps) return;
    uint64_t page = probe_start(w, lane, n_pages, spread);
    int64_t cur = (int64_t)(page * page_elems + lane), acc = 0;
    const uint64_t t0 = clk();
    for (uint32_t t = 0; t < iters; t++) {
        const uint64_t pg = (uint64_t)cur / page_elems, sub = (uint64_t)cur - pg * page_elems;
        uint64_t slot = 0;
        if (master) {
            uint64_t d = 0;
            if (full) d = __ldcg(desc + __ldcg(desc + __ldcg(desc)));  // desc = {1, 2, 0}: d == 0
            unsigned long long state;
            if (ORDERS == 0) {
                atomicAdd(counters, (unsigned long long)count);
                state = atomicAdd(page_state + pg + d, (unsigned long long)count);
                __threadfence();
                atomicAdd(counters + 1, (unsigned long long)count);
            } else {
                ARef(counters[0]).fetch_add(count, cuda::std::memory_order_relaxed);
                state = ARef(page_state[pg + d]).fetch_add(count, cuda::std::memory_order_acquire);
                ARef(counters[1]).fetch_add(count, cuda::std::memory_order_relaxed);
            }
            slot = (full ? __ldcg(page_slot + pg) : page_slot[pg]) + (state >> 62);
        }
        if (!spread) slot = __shfl_sync(kFull, slot, 0);
        const int64_t v = full ? __ldcg(data + slot * page_elems + sub) : data[slot * page_elems + sub];
        __syncwarp();
        if (master) {
            if (ORDERS == 0) {
                __threadfence();
                atomicAdd(page_state + pg, (unsigned long long)0 - count);
            } else {
                ARef(page_state[pg]).fetch_sub(count, cuda::std::memory_order_release);
            }
        }
        __syncwarp();
        if (chase) {
            cur = v;
        } else {
            acc ^= v;
            page = page + 1 == n_pages ? 0 : page + 1;
            cur = (int64_t)(page * page_elems + lane);
        }
    }
    const uint64_t t1 = clk();
    sink[w * 32 + lane] = chase ? cur : acc;
    if (lane == 0) cycles[w] = t1 - t0;
}

int main(int argc, char** argv) {
    const uint32_t it1 = argc > 1 ? atoi(argv[1]) : 256, it352 = argc > 2 ? atoi(argv[2]) : 64;
    const uint64_t n_pages = 64, page_elems = 512, max_warps = 352;
    std::vector<int64_t> h(n_pages * page_elems);
    for (uint64_t p = 0; p < n_pages; p++)
        for (uint64_t e = 0; e < page_elems; e++) h[p * page_elems + e] = (int64_t)(((p + 1) % n_pages) * page_elems + (e % 32));
    std::vector<uint64_t> slot(n_pages);
    for (uint64_t p = 0; p < n_pages; p++) slot[p] = p;
    const uint64_t chain[3] = {1, 2, 0};
    int64_t *data, *sink;
    unsigned long long *state, *counters, *cycles;
    uint64_t *page_slot, *desc;
    cudaMalloc(&data, h.size() * 8), cudaMalloc(&sink, max_warps * 32 * 8), cudaMalloc(&state, n_pages * 8);
    cudaMalloc(&counters, 16), cudaMalloc(&cycles, max_warps * 8), cudaMalloc(&page_slot, n_pages * 8), cudaMalloc(&desc, 24);
    cudaMemcpy(data, h.data(), h.size() * 8, cudaMemcpyHostToDevice);
    cudaMemcpy(page_slot, slot.data(), n_pages * 8, cudaMemcpyHostToDevice);
    cudaMemcpy(desc, chain, 24, cudaMemcpyHostToDevice);
    cudaMemset(state, 0, n_pages * 8), cudaMemset(counters, 0, 16);
    struct V { const char* name; int orders; uint32_t full; };
    const V vs[] = {{"sw", 0, 0}, {"sw2", 0, 1}, {"acqrel", 1, 0}, {"acqrel2", 1, 1}};
    std::vector<unsigned long long> hc(max_warps);
    for (const V& v : vs) {
        for (uint64_t nw : {1ull, (unsigned long long)max_warps}) {
            const uint32_t iters = nw == 1 ? it1 : it352, threads = nw == 1 ? 32 : 128;
            const uint32_t blocks = (uint32_t)((nw * 32 + threads - 1) / threads);
            for (int rep = 0; rep < 2; rep++) {  // rep 0 warms L2 and the TLB
                if (v.orders == 0)
                    hit_sw<0><<<blocks, threads>>>(data, n_pages, page_elems, 0, iters, 1, nw, state, page_slot, counters, desc, v.full, sink, cycles);
                else
                    hit_sw<1><<<blocks, threads>>>(data, n_pages, page_elems, 0, iters, 1, nw, state, page_slot, counters, desc, v.full, sink, cycles);
                if (cudaDeviceSynchronize() != cudaSuccess) { printf("HIT_SW error %s\n", v.name); return 1; }
            }
            cudaMemcpy(hc.data(), cycles, nw * 8, cudaMemcpyDeviceToHost);
            double c = 0;
            for (uint64_t w = 0; w < nw; w++) c += hc[w];
            printf("HIT_SW %s warps=%llu cyc=%.1f\n", v.name, (unsigned long long)nw, c / nw / iters);
            fflush(stdout);
        }
    }
    return 0;
}
