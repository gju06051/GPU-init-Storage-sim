// How many bytes an L2 miss fetches from DRAM: one warp-wide pass over a buffer much larger than the L2, every
// thread loading one 4-byte word at a fixed stride, so each 128-byte line is touched in one or a few 32-byte
// sectors. Under Nsight Compute, dram__sectors_read.sum over the sectors the kernel requested
// (lts__t_sectors_srcunit_tex_op_read.sum) gives the DRAM fill granularity: 2.0 when a miss to one sector also
// fetches the other sector of its 64-byte half line.
//
//   dram_fill_gpu [--mb 256] [--stride 128] [--ld weak|cg]
//
// --stride is in bytes between consecutive threads' words (128: one sector per line; 64: sectors 0 and 2; 32:
// every sector). Output: DRAM_FILL mb= stride= ld= words= ms=
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>

#define CK(x)                                                                                   \
    do {                                                                                        \
        cudaError_t e_ = (x);                                                                   \
        if (e_ != cudaSuccess) { std::fprintf(stderr, "%s: %s\n", #x, cudaGetErrorString(e_)); std::exit(1); } \
    } while (0)

template <bool CG>
__global__ void touch(const uint32_t* buf, uint64_t words, uint32_t stride_words, uint32_t* sink) {
    uint32_t acc = 0;
    for (uint64_t i = blockIdx.x * (uint64_t)blockDim.x + threadIdx.x; i < words; i += (uint64_t)gridDim.x * blockDim.x) {
        const uint32_t* p = buf + i * stride_words;
        uint32_t v;
        if (CG) asm volatile("ld.global.cg.u32 %0, [%1];" : "=r"(v) : "l"(p));
        else asm volatile("ld.global.u32 %0, [%1];" : "=r"(v) : "l"(p));
        acc += v;
    }
    if (acc == 0x9e3779b9u) *sink = acc;  // keeps the loads
}

int main(int argc, char** argv) {
    double mb = 256;
    uint32_t stride = 128;
    bool cg = false;
    for (int i = 1; i < argc; i++) {
        std::string f = argv[i];
        if (f == "--mb" && i + 1 < argc) mb = std::atof(argv[++i]);
        else if (f == "--stride" && i + 1 < argc) stride = static_cast<uint32_t>(std::atoi(argv[++i]));
        else if (f == "--ld" && i + 1 < argc) cg = std::string(argv[++i]) == "cg";
        else { std::fprintf(stderr, "usage: %s [--mb N] [--stride bytes] [--ld weak|cg]\n", argv[0]); return 2; }
    }
    if (stride < 4 || stride % 4) { std::fprintf(stderr, "--stride: a multiple of 4\n"); return 2; }
    const uint64_t bytes = static_cast<uint64_t>(mb * (1 << 20));
    const uint64_t words = bytes / stride;
    uint32_t *buf = nullptr, *sink = nullptr;
    CK(cudaMalloc(&buf, bytes));
    CK(cudaMalloc(&sink, sizeof(uint32_t)));
    CK(cudaMemset(buf, 1, bytes));
    // evict the buffer from the L2 with a second buffer of the same size
    uint32_t* flush = nullptr;
    CK(cudaMalloc(&flush, bytes));
    CK(cudaMemset(flush, 2, bytes));
    CK(cudaDeviceSynchronize());
    cudaEvent_t a, b;
    CK(cudaEventCreate(&a));
    CK(cudaEventCreate(&b));
    CK(cudaEventRecord(a));
    if (cg) touch<true><<<432, 256>>>(buf, words, stride / 4, sink);
    else touch<false><<<432, 256>>>(buf, words, stride / 4, sink);
    CK(cudaEventRecord(b));
    CK(cudaGetLastError());
    CK(cudaEventSynchronize(b));
    float ms = 0;
    CK(cudaEventElapsedTime(&ms, a, b));
    std::printf("DRAM_FILL mb=%g stride=%u ld=%s words=%llu ms=%.3f\n", mb, stride, cg ? "cg" : "weak",
                (unsigned long long)words, ms);
    return 0;
}
