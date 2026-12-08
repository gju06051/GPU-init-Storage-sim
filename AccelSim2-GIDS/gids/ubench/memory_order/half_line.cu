// Which L2 line a request for half of a 128-byte line reaches: kernel `write_even` stores whole even lines,
// then `read_half` reads 64 bytes of each even line with ld.global.cg (16 lanes of 4 bytes), the lower or
// the upper half. Every read should hit the line the first kernel wrote; a simulator that sends the upper
// half's sectors to the next line instead misses there. Compare the L2's read hits and misses of each
// `read_half` launch (GPGPU-Sim: L2_cache_stats_breakdown[GLOBAL_ACC_R][HIT|MISS] per kernel).
// --fill read brings the even lines into the L2 with whole-line ld.global.cg reads (`read_full`) instead:
// GPGPU-Sim's older coalescing (-gpgpu_coalesce_arch 13) sends a warp's half-line read to the L2 as one
// 64-byte request, the path that split such requests one line too far, but its whole-line stores to a
// sector L2 come back as four acknowledgements for one store.
//
//   half_line_gpu [--lines 4096] [--fill write|read]
//
// Output: HALF_LINE half=lower|upper lines= fill= sum= (the sum of the words read; written even lines hold 1, 2,
// ..., with --fill read every word is 0)
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>

#define CK(x)                                                                                   \
    do {                                                                                        \
        cudaError_t e_ = (x);                                                                   \
        if (e_ != cudaSuccess) { std::fprintf(stderr, "%s: %s\n", #x, cudaGetErrorString(e_)); std::exit(1); } \
    } while (0)

// one warp per even line: 32 lanes x 4 bytes
__global__ void write_even(unsigned* buf, unsigned lines) {
    const unsigned w = (blockIdx.x * blockDim.x + threadIdx.x) / 32, lane = threadIdx.x % 32;
    if (2 * w < lines) buf[2 * w * 32 + lane] = w + 1;
}

// one warp per even line: 32 lanes x 4 bytes read past the L1
__global__ void read_full(const unsigned* buf, unsigned lines, unsigned long long* sum) {
    const unsigned w = (blockIdx.x * blockDim.x + threadIdx.x) / 32, lane = threadIdx.x % 32;
    unsigned v = 0;
    if (2 * w < lines) {
        const unsigned* p = buf + 2 * w * 32 + lane;
        asm volatile("ld.global.cg.u32 %0, [%1];" : "=r"(v) : "l"(p));
    }
    if (v) atomicAdd(sum, (unsigned long long)v);
}

// one warp per even line, 16 lanes on one 64-byte half
__global__ void read_half(const unsigned* buf, unsigned lines, unsigned upper, unsigned long long* sum) {
    const unsigned w = (blockIdx.x * blockDim.x + threadIdx.x) / 32, lane = threadIdx.x % 32;
    unsigned v = 0;
    if (2 * w < lines && lane < 16) {
        const unsigned* p = buf + 2 * w * 32 + upper * 16 + lane;
        asm volatile("ld.global.cg.u32 %0, [%1];" : "=r"(v) : "l"(p));
    }
    if (v) atomicAdd(sum, (unsigned long long)v);
}

int main(int argc, char** argv) {
    unsigned lines = 4096;
    std::string fill = "write";
    for (int i = 1; i < argc; i++) {
        std::string f = argv[i];
        if (f == "--lines" && i + 1 < argc) lines = static_cast<unsigned>(std::atoi(argv[++i]));
        else if (f == "--fill" && i + 1 < argc && (std::string(argv[i + 1]) == "write" || std::string(argv[i + 1]) == "read"))
            fill = argv[++i];
        else { std::fprintf(stderr, "usage: %s [--lines N] [--fill write|read]\n", argv[0]); return 2; }
    }
    unsigned* buf = nullptr;
    unsigned long long* sum = nullptr;
    CK(cudaMalloc(&buf, (size_t)lines * 128));
    CK(cudaMalloc(&sum, sizeof(unsigned long long)));
    CK(cudaMemset(buf, 0, (size_t)lines * 128));
    const unsigned warps = (lines + 1) / 2, threads = warps * 32;
    if (fill == "write") {
        write_even<<<(threads + 127) / 128, 128>>>(buf, lines);
    } else {
        CK(cudaMemset(sum, 0, sizeof(unsigned long long)));
        read_full<<<(threads + 127) / 128, 128>>>(buf, lines, sum);
    }
    CK(cudaDeviceSynchronize());
    for (unsigned upper = 0; upper < 2; upper++) {
        CK(cudaMemset(sum, 0, sizeof(unsigned long long)));
        read_half<<<(threads + 127) / 128, 128>>>(buf, lines, upper, sum);
        CK(cudaDeviceSynchronize());
        unsigned long long h = 0;
        CK(cudaMemcpy(&h, sum, sizeof(h), cudaMemcpyDeviceToHost));
        std::printf("HALF_LINE half=%s lines=%u fill=%s sum=%llu\n", upper ? "upper" : "lower", lines, fill.c_str(), h);
    }
    return 0;
}
