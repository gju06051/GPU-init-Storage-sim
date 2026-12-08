// L2 latency against working-set size from one SM: a dependent chase over a random cyclic order of the 128-byte
// lines of a buffer (as RRZE gpu-benches' gpu-latency and Luo et al., arXiv 2501.12084). On GA100, whose two L2
// halves keep copies of each other's lines (DGNA, arXiv 2607.19922; NVIDIA patent US 10,915,445), one SM sees near
// latency up to about half the L2 and a mix of near, far and DRAM beyond, because the copies take room.
//
//   l2sweep_gpu [--sm 0] [--mb 2,4,8,12,16,20,24,28,32,40,48,64] [--steps 65536] [--ld weak|cg]
//               [--warm-lanes 32] [--warm-coalesced]
//
// One warp on SM --sm walks the whole cycle once (warm: --warm-lanes lanes each walk their share of the cycle, so
// every line is touched from that SM with that many loads in flight; with --warm-coalesced all 32 lanes follow one
// chain together, each loading its own 4-byte word of every line), then lane 0 alone times --steps loads (fewer if
// the buffer has fewer lines). Output: L2SWEEP sm= ld= mb= lines= steps= cycles_per_load= (cycles of %clock64; the simulator's count 4
// per core cycle).
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <numeric>
#include <random>
#include <sstream>
#include <string>
#include <vector>

#define CK(x)                                                                                   \
    do {                                                                                        \
        cudaError_t e_ = (x);                                                                   \
        if (e_ != cudaSuccess) { std::fprintf(stderr, "%s: %s\n", #x, cudaGetErrorString(e_)); std::exit(1); } \
    } while (0)

constexpr uint64_t kWordsPerLine = 16;  // 128 B

__device__ __forceinline__ unsigned smid() { unsigned r; asm volatile("mov.u32 %0, %%smid;" : "=r"(r)); return r; }
__device__ __forceinline__ uint64_t clk() { uint64_t t; asm volatile("mov.u64 %0, %%clock64;" : "=l"(t)::"memory"); return t; }
template <bool CG>
__device__ __forceinline__ uint64_t ld(const uint64_t* p) {
    uint64_t v;
    if (CG) asm volatile("ld.global.cg.u64 %0, [%1];" : "=l"(v) : "l"(p) : "memory");
    else asm volatile("ld.global.u64 %0, [%1];" : "=l"(v) : "l"(p) : "memory");
    return v;
}

// Each line's first word holds the word index of the next line of the cycle; starts[l] is where lane l's 32nd of
// the cycle begins.
template <bool CG>
__global__ void chase(const uint64_t* buf, const uint64_t* starts, uint64_t seg, int lanes, bool coalesced,
                      uint64_t steps, int want, double* out, int* claim) {
    __shared__ int mine;
    __shared__ uint64_t ends[32];
    if (threadIdx.x == 0) mine = smid() == static_cast<unsigned>(want) && atomicCAS(claim, 0, 1) == 0;
    __syncthreads();
    if (!mine) return;
    uint64_t w = 0;
    if (coalesced) {  // every lane reads its 4-byte word of the line; the chain is lane 0's word
        const uint32_t* words = reinterpret_cast<const uint32_t*>(buf);
        for (uint64_t i = 0; i < seg * lanes; i++) {
            uint32_t v;
            if (CG) asm volatile("ld.global.cg.u32 %0, [%1];" : "=r"(v) : "l"(words + 2 * w + threadIdx.x) : "memory");
            else asm volatile("ld.global.u32 %0, [%1];" : "=r"(v) : "l"(words + 2 * w + threadIdx.x) : "memory");
            w = __shfl_sync(0xffffffffu, static_cast<uint64_t>(v), 0);  // the low word holds the next index
        }
    } else if (threadIdx.x < lanes) {
        w = starts[threadIdx.x];
        for (uint64_t i = 0; i < seg; i++) w = ld<CG>(buf + w);
    }
    ends[threadIdx.x] = w;
    __syncwarp();
    if (threadIdx.x) return;
    // The timed chase starts at line 0 only after every lane's warm chase: its start depends on their ends through
    // an and with 0 the compiler cannot see through (else it drops the warm-up as dead code).
    uint64_t all = 0, x;
    for (int l = 0; l < 32; l++) all ^= ends[l];
    asm volatile("and.b64 %0, %1, 0;" : "=l"(x) : "l"(all));
    const uint64_t t0 = clk();
    for (uint64_t i = 0; i < steps; i++) x = ld<CG>(buf + x);
    uint64_t s;
    asm volatile("add.u64 %0, %1, %2;" : "=l"(s) : "l"(x), "l"(t0));
    const uint64_t t1 = clk();
    out[0] = static_cast<double>(t1 - t0) / static_cast<double>(steps);
    out[1] = static_cast<double>(s);
}

int main(int argc, char** argv) {
    int sm = 0;
    uint64_t steps = 65536;
    bool cg = false, coalesced = false;
    int lanes = 32;
    std::vector<double> mbs = {2, 4, 8, 12, 16, 20, 24, 28, 32, 40, 48, 64};
    for (int i = 1; i < argc; i++) {
        std::string f = argv[i];
        if (f == "--sm" && i + 1 < argc) sm = std::atoi(argv[++i]);
        else if (f == "--steps" && i + 1 < argc) steps = std::strtoull(argv[++i], nullptr, 10);
        else if (f == "--ld" && i + 1 < argc) cg = std::string(argv[++i]) == "cg";
        else if (f == "--warm-lanes" && i + 1 < argc) lanes = std::max(1, std::min(32, std::atoi(argv[++i])));
        else if (f == "--warm-coalesced") coalesced = true;
        else if (f == "--mb" && i + 1 < argc) {
            mbs.clear();
            std::stringstream ss(argv[++i]);
            for (std::string t; std::getline(ss, t, ',');) mbs.push_back(std::atof(t.c_str()));
        } else { std::fprintf(stderr, "usage: %s [--sm N] [--mb a,b,..] [--steps N] [--ld weak|cg]\n", argv[0]); return 2; }
    }
    cudaDeviceProp prop;
    CK(cudaGetDeviceProperties(&prop, 0));
    std::printf("L2SWEEP_GPU name=\"%s\" sms=%d l2_bytes=%d clock_khz=%d\n", prop.name, prop.multiProcessorCount,
                prop.l2CacheSize, prop.clockRate);
    double* out = nullptr;
    int* claim = nullptr;
    uint64_t* d_starts = nullptr;
    CK(cudaMalloc(&d_starts, 32 * sizeof(uint64_t)));
    CK(cudaMalloc(&out, 2 * sizeof(double)));
    CK(cudaMalloc(&claim, sizeof(int)));
    std::mt19937_64 rng(12345);
    for (double mb : mbs) {
        const uint64_t lines = static_cast<uint64_t>(mb * (1 << 20)) / (kWordsPerLine * 8);
        // Sattolo: one cycle through every line
        std::vector<uint64_t> next(lines);
        std::iota(next.begin(), next.end(), 0);
        for (uint64_t i = lines - 1; i > 0; i--) std::swap(next[i], next[std::uniform_int_distribution<uint64_t>(0, i - 1)(rng)]);
        std::vector<uint64_t> img(lines * kWordsPerLine, 0);
        for (uint64_t i = 0; i < lines; i++) img[i * kWordsPerLine] = next[i] * kWordsPerLine;
        uint64_t* buf = nullptr;
        CK(cudaMalloc(&buf, img.size() * 8));
        CK(cudaMemcpy(buf, img.data(), img.size() * 8, cudaMemcpyHostToDevice));
        const uint64_t n = std::min(steps, lines), seg = (lines + lanes - 1) / lanes;
        std::vector<uint64_t> starts(32, 0);
        for (uint64_t i = 0, x = 0; i < lanes * seg; i++) {  // lane l starts l * seg lines along the cycle
            if (i % seg == 0) starts[i / seg] = x * kWordsPerLine;
            x = next[x];
        }
        CK(cudaMemcpy(d_starts, starts.data(), 32 * sizeof(uint64_t), cudaMemcpyHostToDevice));
        double r[2] = {0, 0};
        for (int blocks = prop.multiProcessorCount * 4;; blocks *= 2) {
            CK(cudaMemset(claim, 0, sizeof(int)));
            if (cg) chase<true><<<blocks, 32>>>(buf, d_starts, seg, lanes, coalesced, n, sm, out, claim);
            else chase<false><<<blocks, 32>>>(buf, d_starts, seg, lanes, coalesced, n, sm, out, claim);
            CK(cudaGetLastError());
            CK(cudaDeviceSynchronize());
            int c = 0;
            CK(cudaMemcpy(&c, claim, sizeof(int), cudaMemcpyDeviceToHost));
            if (c) break;
            if (blocks > prop.multiProcessorCount * 64) { std::fprintf(stderr, "SM %d never ran\n", sm); return 1; }
        }
        CK(cudaMemcpy(r, out, sizeof(r), cudaMemcpyDeviceToHost));
        std::printf("L2SWEEP sm=%d ld=%s mb=%g lines=%llu steps=%llu cycles_per_load=%.1f warm=%s%d\n", sm,
                    cg ? "cg" : "weak", mb, (unsigned long long)lines, (unsigned long long)n, r[0],
                    coalesced ? "coalesced" : "lanes", coalesced ? 32 : lanes);
        std::fflush(stdout);
        CK(cudaFree(buf));
    }
    return 0;
}
