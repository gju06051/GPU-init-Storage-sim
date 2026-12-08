// Real-GPU probe of warp-shuffle timing, for the simulator's SHFL latency/initiation
// values (canonical GIDS configs give only five of the six -ptx_opcode_*_int fields,
// leaving SHFL uninitialized). One warp; clock64() around fully unrolled chains:
//   latency:    dependent __shfl_xor_sync chain        -> cycles per shuffle
//   initiation: 8 independent chains interleaved       -> cycles per shuffle issue
// ALU chains of the same shape calibrate the measurement against IADD/FADD.
#include <cstdint>
#include <cstdio>

constexpr int kN = 256;

__global__ void probe(uint64_t* out, uint32_t seed) {
    uint32_t a = threadIdx.x ^ seed;
    uint32_t v[8];
    for (int i = 0; i < 8; i++) v[i] = a + i;
    __syncwarp();
    // dependent shuffle chain
    uint64_t t0 = clock64();
#pragma unroll
    for (int i = 0; i < kN; i++) a = __shfl_xor_sync(0xffffffffu, a, 1);
    uint64_t t1 = clock64();
    // 8 independent shuffle chains
#pragma unroll
    for (int i = 0; i < kN / 8; i++)
#pragma unroll
        for (int j = 0; j < 8; j++) v[j] = __shfl_xor_sync(0xffffffffu, v[j], 1);
    uint64_t t2 = clock64();
    // dependent integer add chain (reference)
#pragma unroll
    for (int i = 0; i < kN; i++) asm volatile("add.u32 %0, %0, 1;" : "+r"(a));
    uint64_t t3 = clock64();
    uint32_t s = a;
    for (int j = 0; j < 8; j++) s += v[j];
    if (threadIdx.x == 0) {
        out[0] = t1 - t0;
        out[1] = t2 - t1;
        out[2] = t3 - t2;
        out[3] = s;
    }
}

int main() {
    uint64_t* d;
    cudaMalloc(&d, 4 * sizeof(uint64_t));
    uint64_t h[4];
    double best[3] = {1e30, 1e30, 1e30};
    for (int rep = 0; rep < 20; rep++) {
        probe<<<1, 32>>>(d, rep);
        cudaMemcpy(h, d, sizeof(h), cudaMemcpyDeviceToHost);
        for (int k = 0; k < 3; k++) best[k] = best[k] < h[k] ? best[k] : (double)h[k];
    }
    cudaDeviceProp p;
    cudaGetDeviceProperties(&p, 0);
    std::printf("{\"gpu\":\"%s\",\"sm\":\"%d.%d\",\"shfl_dependent_cycles\":%.2f,\"shfl_independent_issue_cycles\":%.2f,"
                "\"iadd_dependent_cycles\":%.2f,\"chain_length\":%d,\"note\":\"min of 20 launches, clock64 per op\"}\n",
                p.name, p.major, p.minor, best[0] / kN, best[1] / kN, best[2] / kN, kN);
    return 0;
}
