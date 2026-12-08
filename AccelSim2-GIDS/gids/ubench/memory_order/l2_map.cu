// L2 hit latency by line and SM. One thread, on the SM --sm names (or on every SM in turn), chases each
// 128-byte line of a small buffer with a dependent ld.global.cg pointer chase (L1 bypassed; the line warm in L2) and
// reports cycles per load for every line. mo_ubench's ld_cg chases one line from one SM; the Accel-Sim tuner's
// l2_lat walks 256 consecutive lines. On a GPU whose L2 is split into partitions (GA100: two), a line's
// latency depends on the partition that holds it relative to the SM, and the two measurements differ.
//
//   l2map_gpu [--sm N | --all-sms] [--lines 1024] [--reps 32] [--dump] [--passes 1] [--series 0]
//
// Output: L2MAP sm= pass= lines= reps= mean= min= p10= p50= p90= max=; with --dump one L2MAP_LINES sm= pass= line
// holding every line's cycles (comma-separated, line order); --passes N repeats the map on each SM; --series K
// times every load of the chase on its own for the first K lines (L2MAP_SERIES sm= line= cycles=, a clock read
// and a dependent add included in each).
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#define CK(x)                                                                                   \
    do {                                                                                        \
        cudaError_t e_ = (x);                                                                   \
        if (e_ != cudaSuccess) { std::fprintf(stderr, "%s: %s\n", #x, cudaGetErrorString(e_)); std::exit(1); } \
    } while (0)

__device__ __forceinline__ unsigned smid() { unsigned r; asm volatile("mov.u32 %0, %%smid;" : "=r"(r)); return r; }
__device__ __forceinline__ uint64_t clk() { uint64_t t; asm volatile("mov.u64 %0, %%clock64;" : "=l"(t)::"memory"); return t; }
__device__ __forceinline__ uint64_t ld_cg(const uint64_t* p) {
    uint64_t v;
    asm volatile("ld.global.cg.u64 %0, [%1];" : "=l"(v) : "l"(p) : "memory");
    return v;
}

constexpr int kWordsPerLine = 16;  // 128 B

// Each line's first word holds its own address: a pure pointer chase (as the tuner's l2_lat, no address
// arithmetic between loads). The add before the second clock read waits for the last load, so every timed
// load completes inside the window.
__global__ void l2map(const uint64_t* buf, int lines, int reps, int want, float* out, int* claim) {
    if (threadIdx.x || smid() != static_cast<unsigned>(want) || atomicCAS(claim, 0, 1) != 0) return;
    for (int i = 0; i < lines; i++) {
        uint64_t x = ld_cg(buf + static_cast<size_t>(i) * kWordsPerLine);  // warm: fills the line if it missed
        x = ld_cg(reinterpret_cast<const uint64_t*>(x));
        const uint64_t t0 = clk();
        for (int r = 0; r < reps; r++) x = ld_cg(reinterpret_cast<const uint64_t*>(x));
        uint64_t s;
        asm volatile("add.u64 %0, %1, %2;" : "=l"(s) : "l"(x), "l"(t0));
        const uint64_t t1 = clk();
        out[i] = static_cast<float>(t1 - t0) / reps + (s == 0 ? 1e9f : 0.f);
    }
}

// --series: every load of the chase timed on its own (clock, load, dependent add, clock), for the first lines.
__global__ void l2series(const uint64_t* buf, int lines, int reps, int want, uint32_t* out, int* claim) {
    if (threadIdx.x || smid() != static_cast<unsigned>(want) || atomicCAS(claim, 0, 1) != 0) return;
    for (int i = 0; i < lines; i++) {
        uint64_t x = reinterpret_cast<uint64_t>(buf + static_cast<size_t>(i) * kWordsPerLine);
        for (int r = 0; r < reps; r++) {
            const uint64_t t0 = clk();
            x = ld_cg(reinterpret_cast<const uint64_t*>(x));
            uint64_t s;
            asm volatile("add.u64 %0, %1, %2;" : "=l"(s) : "l"(x), "l"(t0));
            const uint64_t t1 = clk();
            out[static_cast<size_t>(i) * reps + r] = static_cast<uint32_t>(t1 - t0) + (s == 0 ? 1u << 30 : 0u);
        }
    }
}

int main(int argc, char** argv) {
    int sm = 0, lines = 1024, reps = 32, series = 0, passes = 1;
    bool all = false, dump = false;
    for (int i = 1; i < argc; i++) {
        std::string f = argv[i];
        if (f == "--all-sms") all = true;
        else if (f == "--dump") dump = true;
        else if (f == "--sm" && i + 1 < argc) sm = std::atoi(argv[++i]);
        else if (f == "--lines" && i + 1 < argc) lines = std::atoi(argv[++i]);
        else if (f == "--reps" && i + 1 < argc) reps = std::atoi(argv[++i]);
        else if (f == "--series" && i + 1 < argc) series = std::atoi(argv[++i]);
        else if (f == "--passes" && i + 1 < argc) passes = std::atoi(argv[++i]);
        else { std::fprintf(stderr, "usage: %s [--sm N | --all-sms] [--lines N] [--reps N] [--dump] [--passes N] [--series LINES]\n", argv[0]); return 2; }
    }
    cudaDeviceProp prop;
    CK(cudaGetDeviceProperties(&prop, 0));
    const int nsm = prop.multiProcessorCount;
    uint64_t* buf;
    float* out;
    int* claim;
    CK(cudaMalloc(&buf, static_cast<size_t>(lines) * kWordsPerLine * 8));
    {
        std::vector<uint64_t> img(static_cast<size_t>(lines) * kWordsPerLine, 0);
        for (int i = 0; i < lines; i++) img[static_cast<size_t>(i) * kWordsPerLine] = reinterpret_cast<uint64_t>(buf + static_cast<size_t>(i) * kWordsPerLine);
        CK(cudaMemcpy(buf, img.data(), img.size() * 8, cudaMemcpyHostToDevice));
    }
    CK(cudaMalloc(&out, lines * sizeof(float)));
    CK(cudaMalloc(&claim, sizeof(int)));
    std::printf("L2MAP_GPU name=\"%s\" sms=%d l2_bytes=%d clock_khz=%d\n", prop.name, nsm, prop.l2CacheSize, prop.clockRate);
    std::vector<float> h(lines);
    uint32_t* sout = nullptr;
    if (series) CK(cudaMalloc(&sout, static_cast<size_t>(series) * reps * sizeof(uint32_t)));
    // a one-warp block per SM slot, more each try, until one lands on SM s
    auto on_sm = [&](int s, auto launch) {
        for (int tries = 0; tries < 8; tries++) {
            CK(cudaMemset(claim, 0, sizeof(int)));
            launch(nsm * 4 * (tries + 1));
            CK(cudaGetLastError());
            CK(cudaDeviceSynchronize());
            int c = 0;
            CK(cudaMemcpy(&c, claim, sizeof(int), cudaMemcpyDeviceToHost));
            if (c == 1) return true;
        }
        std::printf("L2MAP sm=%d no block landed on it\n", s);
        return false;
    };
    for (int s = all ? 0 : sm; s < (all ? nsm : sm + 1); s++) {
        for (int pass = 0; pass < passes; pass++) {
            if (!on_sm(s, [&](int blocks) { l2map<<<blocks, 32>>>(buf, lines, reps, s, out, claim); })) break;
            CK(cudaMemcpy(h.data(), out, lines * sizeof(float), cudaMemcpyDeviceToHost));
            std::vector<float> v = h;
            std::sort(v.begin(), v.end());
            double mean = 0;
            for (float c : v) mean += c;
            mean /= lines;
            auto q = [&](double f) { return v[std::min<size_t>(lines - 1, static_cast<size_t>(f * lines))]; };
            std::printf("L2MAP sm=%d pass=%d lines=%d reps=%d mean=%.1f min=%.1f p10=%.1f p50=%.1f p90=%.1f max=%.1f\n", s,
                        pass, lines, reps, mean, v[0], q(0.1), q(0.5), q(0.9), v[lines - 1]);
            if (dump) {
                std::printf("L2MAP_LINES sm=%d pass=%d cycles=", s, pass);
                for (int i = 0; i < lines; i++) std::printf(i ? ",%.0f" : "%.0f", h[i]);
                std::printf("\n");
            }
        }
        if (series && on_sm(s, [&](int blocks) { l2series<<<blocks, 32>>>(buf, series, reps, s, sout, claim); })) {
            std::vector<uint32_t> t(static_cast<size_t>(series) * reps);
            CK(cudaMemcpy(t.data(), sout, t.size() * sizeof(uint32_t), cudaMemcpyDeviceToHost));
            for (int i = 0; i < series; i++) {
                std::printf("L2MAP_SERIES sm=%d line=%d cycles=", s, i);
                for (int r = 0; r < reps; r++) std::printf(r ? ",%u" : "%u", t[static_cast<size_t>(i) * reps + r]);
                std::printf("\n");
            }
        }
    }
    return 0;
}
