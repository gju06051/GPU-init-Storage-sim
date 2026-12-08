// Simulator timing probe: one warp runs a fixed chain of one instruction kind per
// kernel, so per-kernel gpu_sim_cycle shows each kind's modeled cost. Used to find
// which construct in the BaM ports dominates simulated time; not a benchmark.
#include <cstdint>
#include <cstdio>

constexpr int kIters = 64;

__global__ void k_empty(float* out) { out[threadIdx.x] = 0.f; }

__global__ void k_fadd_rn(float* out) {
    float a = threadIdx.x;
    for (int i = 0; i < kIters; i++) a = __fadd_rn(a, __fmul_rn(a, 0.5f));
    out[threadIdx.x] = a;
}

__global__ void k_fadd(float* out) {
    float a = threadIdx.x;
    for (int i = 0; i < kIters; i++) a = a + a * 0.5f;
    out[threadIdx.x] = a;
}

__global__ void k_shfl_xor(float* out) {
    float a = threadIdx.x;
    for (int i = 0; i < kIters; i++) a += __shfl_xor_sync(0xffffffffu, a, i & 31);
    out[threadIdx.x] = a;
}

__global__ void k_syncwarp(float* out) {
    float a = threadIdx.x;
    for (int i = 0; i < kIters; i++) {
        a += 1.f;
        __syncwarp();
    }
    out[threadIdx.x] = a;
}

__global__ void k_ballot(float* out) {
    unsigned a = threadIdx.x;
    for (int i = 0; i < kIters; i++) a += __ballot_sync(0xffffffffu, (a >> (i & 7)) & 1);
    out[threadIdx.x] = a;
}

__global__ void k_div64(float* out, uint64_t d) {
    uint64_t a = threadIdx.x + 1000000007ull;
    for (int i = 0; i < kIters; i++) a = a / d + a % d + 12345;
    out[threadIdx.x] = (float)a;
}

__global__ void k_loads(const uint32_t* next, float* out) {
    uint32_t p = threadIdx.x;
    for (int i = 0; i < kIters; i++) p = next[p];
    out[threadIdx.x] = (float)p;
}

int main() {
    float* out;
    uint32_t* next;
    cudaMalloc(&out, 32 * sizeof(float));
    cudaMalloc(&next, 4096 * sizeof(uint32_t));
    uint32_t h[4096];
    for (int i = 0; i < 4096; i++) h[i] = (uint32_t)((i * 97 + 31) % 4096);
    cudaMemcpy(next, h, sizeof(h), cudaMemcpyHostToDevice);
    k_empty<<<1, 32>>>(out);
    k_fadd<<<1, 32>>>(out);
    k_fadd_rn<<<1, 32>>>(out);
    k_shfl_xor<<<1, 32>>>(out);
    k_syncwarp<<<1, 32>>>(out);
    k_ballot<<<1, 32>>>(out);
    k_div64<<<1, 32>>>(out, 7);
    k_loads<<<1, 32>>>(next, out);
    cudaDeviceSynchronize();
    float r[32];
    cudaMemcpy(r, out, sizeof(r), cudaMemcpyDeviceToHost);
    std::printf("probe done %f\n", r[0]);
    return 0;
}
