// Follow-up to yield_probe.cu: three questions about one warp whose lanes sit in different loops.
// A victim lane runs 64 unrolled passes of  do { r = atom.exch(own, 0); } while (r);  (never iterates: one
// loop-header YIELD and one returning atomic a pass); the other lanes spin as in yield_probe.cu
// (one atomic and one strong load an iteration, no sleep).
//   C  time slice: the spinners burn `spin_alu` ALU-only iterations inside every loop iteration (no YIELD
//      there), so one spinner turn lasts up to tens of thousands of cycles; and G: the victim burns `gap`
//      ALU iterations between passes. Is a long turn ever cut short?
//   O  code order: ORDER 1 has the victim's passes first in the source (ptxas still places the spinner loops first);
//      ORDER 2 has the spinner loop in a function of its own, after the kernel's code (higher addresses).
//   T  three groups: spinners in two different loops (two counters) and the victim: how many iterations
//      does each loop make per victim pass?
// Times are %clock64 (SM cycles on a GPU; 4 per cycle in GPGPU-Sim). Output: CSV (see the header line).
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#define DEV __device__ __forceinline__
DEV uint64_t clk() { uint64_t t; asm volatile("mov.u64 %0, %%clock64;" : "=l"(t)::"memory"); return t; }
DEV uint32_t ld_rlx(const uint32_t* p) { uint32_t v; asm volatile("ld.relaxed.gpu.b32 %0, [%1];" : "=r"(v) : "l"(p) : "memory"); return v; }
DEV void st_rlx(uint32_t* p, uint32_t v) { asm volatile("st.relaxed.gpu.b32 [%0], %1;" :: "l"(p), "r"(v) : "memory"); }
DEV uint32_t exch_rlx(uint32_t* p, uint32_t v) { uint32_t o; asm volatile("atom.exch.relaxed.gpu.b32 %0, [%1], %2;" : "=r"(o) : "l"(p), "r"(v) : "memory"); return o; }
DEV uint32_t add_rlx(uint32_t* p, uint32_t v) { uint32_t o; asm volatile("atom.add.relaxed.gpu.u32 %0, [%1], %2;" : "=r"(o) : "l"(p), "r"(v) : "memory"); return o; }

constexpr int kPasses = 64;
constexpr int kLine = 32;                 // uint32 words per 128-byte line
constexpr int kStop = 0, kCtrA = 1, kCtrB = 2, kOwn = 4, kLocks = kOwn + 32, kWords = (kLocks + 64) * kLine;
constexpr int kStat = 10;

struct Ctx { uint32_t *stop, *ctr_a, *ctr_b, *own, *locks; };
struct Params { uint32_t victim_mask, spin_a_mask, spin_b_mask, gap, start_delay, spin_alu, max_iters; };

// ORDER 2: the spinner loop in a function of its own, which ptxas places after the kernel's code (higher addresses)
__device__ __noinline__ uint32_t spin_fn(const Ctx* ctx, uint32_t max_iters, uint64_t* iters_out) {
    uint64_t iters = 0;
    uint32_t acc = 0;
    while (ld_rlx(ctx->stop) == 0 && iters < max_iters) {
        const uint32_t t = add_rlx(ctx->ctr_a, 1);
        acc += ld_rlx(ctx->locks + (t & 63) * kLine);
        iters++;
    }
    *iters_out = iters;
    return acc;
}

template <int ORDER>
__global__ void probe2(Params p, const Ctx* ctx0, const uint32_t* sel, uint64_t* rec, uint64_t* stat) {
    const uint32_t lane = threadIdx.x & 31, bit = 1u << lane;
    const Ctx* const ctx = ctx0 + sel[lane];   // sel[] is all zero: the pointers are per-lane values to ptxas
    const uint64_t t0 = clk();
    uint64_t role = 0, iters = 0, a0 = 0, a1 = 0, b0 = 0, b1 = 0, ta = 0, tb = 0;
    uint32_t acc = 0, y = lane + 7;
    auto spin_a = [&]() {
        role = 2;
        while (ld_rlx(ctx->stop) == 0 && iters < p.max_iters) {
            const uint32_t t = add_rlx(ctx->ctr_a, 1);
            acc += ld_rlx(ctx->locks + (t & 63) * kLine);
            for (uint32_t i = 0; i < p.spin_alu; i++) y = y * 1664525u + 1013904223u;
            iters++;
        }
    };
    auto spin_b = [&]() {
        role = 3;
        while (ld_rlx(ctx->stop) == 0 && iters < p.max_iters) {
            const uint32_t t = add_rlx(ctx->ctr_b, 1);
            acc += ld_rlx(ctx->locks + ((t + 32) & 63) * kLine);
            iters++;
        }
    };
    auto victim = [&]() {
        role = 1;
        uint32_t x = lane + 1;
        uint32_t* const own = ctx->own + lane * kLine;
        for (uint32_t i = 0; i < p.start_delay; i++) x = x * 1664525u + 1013904223u;
        a0 = ld_rlx(ctx->ctr_a);
        b0 = ld_rlx(ctx->ctr_b);
        ta = clk();
#pragma unroll
        for (int m = 0; m < kPasses; m++) {
            const uint64_t a = clk();
            uint32_t r;
            do { r = exch_rlx(own, 0); } while (r != 0);
            acc += r;
            const uint64_t b = clk();
            rec[m] = b - a;
            for (uint32_t i = 0; i < p.gap; i++) x = x * 1664525u + 1013904223u;
        }
        tb = clk();
        a1 = ld_rlx(ctx->ctr_a);
        b1 = ld_rlx(ctx->ctr_b);
        acc += x;
        iters = kPasses;
        st_rlx(ctx->stop, 1);
    };
    if (ORDER == 0) {
        if (p.spin_a_mask & bit) spin_a();
        else if (p.spin_b_mask & bit) spin_b();
        else if (p.victim_mask & bit) victim();
    } else if (ORDER == 1) {
        if (p.victim_mask & bit) victim();
        else if (p.spin_b_mask & bit) spin_b();
        else if (p.spin_a_mask & bit) spin_a();
    } else {
        if (p.victim_mask & bit) victim();
        else if (p.spin_a_mask & bit) { role = 2; uint64_t n = 0; acc += spin_fn(ctx, p.max_iters, &n); iters = n; }
    }
    uint64_t* s = stat + lane * kStat;
    s[0] = role; s[1] = iters; s[2] = clk() - t0; s[3] = a0; s[4] = a1; s[5] = b0; s[6] = b1; s[7] = ta - t0; s[8] = tb - t0; s[9] = acc + y;
}

static uint32_t mask_of(int lo, int n) { uint32_t m = 0; for (int i = 0; i < n; i++) m |= 1u << ((lo + i) & 31); return m; }
struct Config { std::string name; int order; Params p; };

int main(int argc, char** argv) {
    int reps = 3;
    std::string only;
    for (int i = 1; i < argc; i++) {
        if (!strncmp(argv[i], "--reps=", 7)) reps = atoi(argv[i] + 7);
        else only = argv[i];
    }
    std::vector<Config> cfgs;
    auto add = [&](std::string name, int order, uint32_t am, uint32_t bm, uint32_t gap, uint32_t alu) {
        Params p{};
        p.victim_mask = 1u; p.spin_a_mask = am; p.spin_b_mask = bm; p.gap = gap; p.start_delay = 4000; p.spin_alu = alu; p.max_iters = 300000;
        cfgs.push_back({name, order, p});
    };
    for (uint32_t d : {0u, 1000u, 4000u, 8000u, 16000u, 32000u}) add("C_d" + std::to_string(d), 0, mask_of(1, 4), 0, 0, d);   // long spinner turns
    for (uint32_t g : {3000u, 12000u, 30000u}) add("G_g" + std::to_string(g), 0, mask_of(1, 4), 0, g, 0);                  // long victim turns
    for (int k : {1, 4, 16}) add("O0_k" + std::to_string(k), 0, mask_of(1, k), 0, 0, 0);                                   // spinner loop first
    for (int k : {1, 4, 16}) add("O1_k" + std::to_string(k), 1, mask_of(1, k), 0, 0, 0);                                   // victim passes first
    for (int k : {1, 4, 16}) add("O2_k" + std::to_string(k), 2, mask_of(1, k), 0, 0, 0);                                   // spinner loop in a function (after the kernel)
    add("T_a4_b4", 0, mask_of(1, 4), mask_of(16, 4), 0, 0);                                                                // two spinner loops
    add("T_a1_b16", 0, mask_of(1, 1), mask_of(16, 16), 0, 0);
    add("T_a16_b1", 0, mask_of(1, 16), mask_of(24, 1), 0, 0);
    add("T1_a4_b4", 1, mask_of(1, 4), mask_of(16, 4), 0, 0);

    uint32_t *w, *sel;
    Ctx* ctx;
    uint64_t *rec, *stat;
    if (cudaMalloc(&w, kWords * sizeof(uint32_t)) != cudaSuccess || cudaMalloc(&rec, kPasses * sizeof(uint64_t)) != cudaSuccess ||
        cudaMalloc(&stat, 32 * kStat * sizeof(uint64_t)) != cudaSuccess || cudaMalloc(&ctx, sizeof(Ctx)) != cudaSuccess ||
        cudaMalloc(&sel, 32 * sizeof(uint32_t)) != cudaSuccess) { fprintf(stderr, "cudaMalloc failed\n"); return 1; }
    const Ctx hctx{w + kStop * kLine, w + kCtrA * kLine, w + kCtrB * kLine, w + kOwn * kLine, w + kLocks * kLine};
    cudaMemcpy(ctx, &hctx, sizeof(Ctx), cudaMemcpyHostToDevice);
    cudaMemset(sel, 0, 32 * sizeof(uint32_t));
    std::vector<uint64_t> hrec(kPasses), hstat(32 * kStat);
    printf("kind,cfg,rep,order,k_a,k_b,gap,alu,lane,role,a,b,c,d,e,f,g,h\n");
    for (const Config& c : cfgs) {
        if (!only.empty() && c.name.find(only) == std::string::npos) continue;
        for (int r = -1; r < reps; r++) {   // rep -1: warm-up, not printed
            cudaMemset(w, 0, kWords * sizeof(uint32_t));
            cudaMemset(rec, 0, kPasses * sizeof(uint64_t));
            cudaMemset(stat, 0, 32 * kStat * sizeof(uint64_t));
            if (c.order == 0) probe2<0><<<1, 32>>>(c.p, ctx, sel, rec, stat);
            else if (c.order == 1) probe2<1><<<1, 32>>>(c.p, ctx, sel, rec, stat);
            else probe2<2><<<1, 32>>>(c.p, ctx, sel, rec, stat);
            if (cudaDeviceSynchronize() != cudaSuccess) { fprintf(stderr, "kernel failed: %s\n", c.name.c_str()); return 1; }
            cudaMemcpy(hrec.data(), rec, hrec.size() * sizeof(uint64_t), cudaMemcpyDeviceToHost);
            cudaMemcpy(hstat.data(), stat, hstat.size() * sizeof(uint64_t), cudaMemcpyDeviceToHost);
            if (r < 0) continue;
            char head[160];
            snprintf(head, sizeof head, "%s,%d,%d,%d,%d,%u,%u", c.name.c_str(), r, c.order, __builtin_popcount(c.p.spin_a_mask),
                     __builtin_popcount(c.p.spin_b_mask), c.p.gap, c.p.spin_alu);
            for (int l = 0; l < 32; l++) {
                const uint64_t* s = &hstat[l * kStat];
                if (!s[0]) continue;
                // lane row: a iterations, b cycles in the kernel, c/d counter A before/after the victim's window, e/f counter B, g/h window
                printf("lane,%s,%d,%llu,%llu,%llu,%llu,%llu,%llu,%llu,%llu,%llu\n", head, l, (unsigned long long)s[0], (unsigned long long)s[1],
                       (unsigned long long)s[2], (unsigned long long)s[3], (unsigned long long)s[4], (unsigned long long)s[5],
                       (unsigned long long)s[6], (unsigned long long)s[7], (unsigned long long)s[8]);
            }
            for (int m = 0; m < kPasses; m++)   // pass row: a pass index, b cycles
                printf("pass,%s,0,1,%d,%llu,,,,,,\n", head, m, (unsigned long long)hrec[m]);
            fflush(stdout);
        }
    }
    return 0;
}
