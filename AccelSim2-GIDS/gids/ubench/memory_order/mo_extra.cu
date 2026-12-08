// Two follow-up questions (2026-10-03), RTX 3090 only.
// 1. Is the expensive-fence state per warp or per SM? Warp 0 of a block runs fences only;
//    warp 1 of the same block runs L1-hit loads (or nothing). Report warp 0's fence cost.
// 2. CCTL.IVALL after an acquire load: one SM vs every SM running the chain.
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#define DEV __device__ __forceinline__
DEV uint64_t clk() { uint64_t t; asm volatile("mov.u64 %0, %%clock64;" : "=l"(t)::"memory"); return t; }
DEV uint64_t ld_ca(const uint64_t* p) { uint64_t v; asm volatile("ld.global.ca.u64 %0, [%1];" : "=l"(v) : "l"(p) : "memory"); return v; }
DEV uint64_t ld_rlx(const uint64_t* p) { uint64_t v; asm volatile("ld.relaxed.gpu.global.u64 %0, [%1];" : "=l"(v) : "l"(p) : "memory"); return v; }
DEV uint64_t ld_acq(const uint64_t* p) { uint64_t v; asm volatile("ld.acquire.gpu.global.u64 %0, [%1];" : "=l"(v) : "l"(p) : "memory"); return v; }
DEV void f_gpu() { asm volatile("fence.acq_rel.gpu;" ::: "memory"); }

__global__ void k_neighbor(uint64_t* buf, uint64_t z, int iters, int other_loads, volatile int* stop, uint64_t* out) {
    const int warp = threadIdx.x / 32;
    if (warp == 0) {
        uint64_t s = 0, x = 0;
        for (int i = 0; i < iters; i++) { const uint64_t a = clk(); f_gpu(); s += clk() - a; x = x * 3 + 1; }
        if (threadIdx.x == 0) { out[0] = s; out[1] = x; *stop = 1; }
    } else if (other_loads) {
        uint64_t x = 0; long n = 0;
        while (!*stop) { x = ld_ca(buf + 64 + (x & z)); n++; }
        if (threadIdx.x == 32) out[2] = n + x;
    }
}

template <int ACQ>
__global__ void k_chain(uint64_t* buf, uint64_t z, int iters, uint64_t* out) {
    uint64_t* b = buf + blockIdx.x * 16;
    uint64_t x = 0;
    const uint64_t t0 = clk();
    for (int i = 0; i < iters; i++) x = ACQ ? ld_acq(b + (x & z)) : ld_rlx(b + (x & z));
    out[3 * blockIdx.x] = clk() - t0, out[3 * blockIdx.x + 1] = x;
}

int main() {
    uint64_t *buf, *out, h[3 * 128];
    int* stop;
    cudaMalloc(&buf, 1 << 20), cudaMalloc(&out, sizeof h), cudaMalloc(&stop, 4);
    cudaMemset(buf, 0, 1 << 20);
    for (int other = 0; other < 2; other++) {
        cudaMemset(stop, 0, 4);
        k_neighbor<<<1, 64>>>(buf, 0, 4096, other, stop, out);
        cudaDeviceSynchronize();
        cudaMemcpy(h, out, 24, cudaMemcpyDeviceToHost);
        printf("MO_EXTRA neighbor_loads=%d fence_cyc=%.1f\n", other, (double)h[0] / 4096);
    }
    int sms;
    cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, 0);
    for (int acq = 0; acq < 2; acq++)
        for (int blocks : {1, 2, 8, sms}) {
            if (acq) k_chain<1><<<blocks, 1>>>(buf, 0, 2048, out); else k_chain<0><<<blocks, 1>>>(buf, 0, 2048, out);
            cudaDeviceSynchronize();
            cudaMemcpy(h, out, 24 * blocks, cudaMemcpyDeviceToHost);
            double c = 0;
            for (int i = 0; i < blocks; i++) c += h[3 * i];
            printf("MO_EXTRA chain %s blocks=%d cyc=%.1f\n", acq ? "acquire" : "relaxed", blocks, c / blocks / 2048);
        }
    return 0;
}
