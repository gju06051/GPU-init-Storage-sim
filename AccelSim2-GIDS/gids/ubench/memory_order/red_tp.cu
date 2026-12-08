// Red throughput under contention (2026-10-03). Every SM runs W warps; every warp issues
// `iters` reds back to back and times them with clock64. Shapes:
// - one: lane 0 of every warp adds to one address (all warps contend);
// - warp: lane 0 of every warp adds to its own address (no contention);
// - lanes_same: all 32 lanes of every warp add to one address per warp;
// - lanes_line: the 32 lanes add to 32 consecutive words of one line per warp.
// Output: RED_TP <shape> ... issue_cyc=<cycles per red until the warp issued them all>
//         drained_cyc=<... until a __threadfence after them returned> sum=<check>
// usage: red_tp [iters]
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

__device__ __forceinline__ uint64_t clk() { uint64_t t; asm volatile("mov.u64 %0, %%clock64;" : "=l"(t)::"memory"); return t; }
__device__ __forceinline__ void red_add(unsigned long long* p) { asm volatile("red.global.add.u64 [%0], 1;" ::"l"(p) : "memory"); }

template <int SHAPE>
__global__ void k_red(unsigned long long* buf, int iters, unsigned long long* cycles) {
    const unsigned lane = threadIdx.x & 31, w = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    unsigned long long* p = SHAPE == 0 ? buf : SHAPE == 1 ? buf + 16 * (w + 1) : SHAPE == 2 ? buf + 16 * (w + 1) : buf + 16 * (w + 1) + lane;
    const bool on = SHAPE >= 2 || lane == 0;
    const uint64_t t0 = clk();
    if (on)
        for (int i = 0; i < iters; i++) red_add(p);
    __syncwarp();
    const uint64_t t1 = clk();
    __threadfence();  // waits until the warp's reds are performed
    const uint64_t t2 = clk();
    if (lane == 0) cycles[2 * w] = t1 - t0, cycles[2 * w + 1] = t2 - t0;
}

int main(int argc, char** argv) {
    const int iters = argc > 1 ? atoi(argv[1]) : 256;
    int sms = 0;
    cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, 0);
    const char* names[] = {"one", "warp", "lanes_same", "lanes_line"};
    unsigned long long *buf, *cycles;
    const int max_warps = sms * 32;
    cudaMalloc(&buf, 8ull * 16 * (max_warps + 2)), cudaMalloc(&cycles, 16ull * max_warps);
    std::vector<unsigned long long> h(2 * max_warps), hb(16 * (max_warps + 2));
    for (int shape = 0; shape < 4; shape++) {
        for (int W : {1, 8, 32}) {
            cudaMemset(buf, 0, 8ull * 16 * (max_warps + 2));
            const int nw = sms * W;
            if (shape == 0) k_red<0><<<sms, 32 * W>>>(buf, iters, cycles);
            if (shape == 1) k_red<1><<<sms, 32 * W>>>(buf, iters, cycles);
            if (shape == 2) k_red<2><<<sms, 32 * W>>>(buf, iters, cycles);
            if (shape == 3) k_red<3><<<sms, 32 * W>>>(buf, iters, cycles);
            if (cudaDeviceSynchronize() != cudaSuccess) { printf("RED_TP error\n"); return 1; }
            cudaMemcpy(h.data(), cycles, 16ull * nw, cudaMemcpyDeviceToHost);
            cudaMemcpy(hb.data(), buf, 8ull * 16 * (max_warps + 2), cudaMemcpyDeviceToHost);
            double c = 0, d = 0;
            unsigned long long sum = 0;
            for (int i = 0; i < nw; i++) c += h[2 * i], d += h[2 * i + 1];
            for (auto v : hb) sum += v;
            printf("RED_TP %s warps_per_sm=%d warps=%d issue_cyc=%.1f drained_cyc=%.1f sum=%llu\n", names[shape], W, nw,
                   c / nw / iters, d / nw / iters, sum);
            fflush(stdout);
        }
    }
    return 0;
}
