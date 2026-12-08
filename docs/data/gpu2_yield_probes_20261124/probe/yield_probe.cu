// How long does one lane of a warp wait at a loop-header YIELD while other lanes of the same warp spin?
// One CTA of one warp (32 lanes). Every lane has a role:
//   victim   64 timed passes, fully unrolled (no enclosing loop); a pass is
//              body 0: do { r = atom.exch(own, 0); } while (r);   never iterates: ptxas's YIELD at the loop
//                      header runs once, then one returning atomic
//              body 1: r = atom.exch(own, 0);                     the same atomic, no loop, no YIELD
//              body 2: while (ld.relaxed(own)) {}                 never iterates: a strong load, then YIELD
//            with `gap` ALU-only iterations (no memory access, no YIELD) between passes
//   spinner  while (!ld.relaxed(stop)) { t = atom.add(ctr, 1); v = ld.relaxed(locks[t % 64]); ... }
//            as BaM's find_slot: no sleep, one YIELD an iteration. div 1: odd tickets take a longer path
//            (one more returning atomic and strong load), so the spinning lanes diverge every iteration.
//   sleeper  while (!ld.acquire(stop)) { nanosleep(8..256); }     as BaM's lanes waiting for a page
// The victims read the spinners' shared counter before and after their passes, so the spinners' progress
// during the victims' window is known. Times are %clock64 (SM cycles on a GPU; 4 per cycle in GPGPU-Sim).
// Output: one CSV row per victim pass and one per lane (see the header line).
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#define DEV __device__ __forceinline__
DEV uint64_t clk() { uint64_t t; asm volatile("mov.u64 %0, %%clock64;" : "=l"(t)::"memory"); return t; }
DEV uint32_t ld_rlx(const uint32_t* p) { uint32_t v; asm volatile("ld.relaxed.gpu.b32 %0, [%1];" : "=r"(v) : "l"(p) : "memory"); return v; }
DEV uint32_t ld_acq(const uint32_t* p) { uint32_t v; asm volatile("ld.acquire.gpu.b32 %0, [%1];" : "=r"(v) : "l"(p) : "memory"); return v; }
DEV void st_rlx(uint32_t* p, uint32_t v) { asm volatile("st.relaxed.gpu.b32 [%0], %1;" :: "l"(p), "r"(v) : "memory"); }
DEV uint32_t exch_rlx(uint32_t* p, uint32_t v) { uint32_t o; asm volatile("atom.exch.relaxed.gpu.b32 %0, [%1], %2;" : "=r"(o) : "l"(p), "r"(v) : "memory"); return o; }
DEV uint32_t add_rlx(uint32_t* p, uint32_t v) { uint32_t o; asm volatile("atom.add.relaxed.gpu.u32 %0, [%1], %2;" : "=r"(o) : "l"(p), "r"(v) : "memory"); return o; }
DEV void nsleep(uint32_t ns) { asm volatile("nanosleep.u32 %0;" :: "r"(ns) : "memory"); }

constexpr int kPasses = 64;
constexpr int kLine = 32;                 // uint32 words per 128-byte line
constexpr int kStop = 0, kCtr = 1, kDone = 2, kOwn = 4, kLocks = kOwn + 32, kWords = (kLocks + 64) * kLine;
constexpr int kStat = 8;                  // per lane: role, iterations, cycles, ctr before, ctr after, t before, t after, acc

struct Ctx { uint32_t *stop, *ctr, *done, *own, *locks; };

struct Params {
    uint32_t victim_mask, spin_mask, sleep_mask;
    uint32_t n_victims, gap, start_delay, spin_div, max_iters, sleeper_polls;
};

template <int BODY>
__global__ void probe(Params p, const Ctx* ctx0, const uint32_t* sel, uint64_t* rec, uint64_t* stat) {
    const uint32_t lane = threadIdx.x & 31, bit = 1u << lane;
    const Ctx* const ctx = ctx0 + sel[lane];
#define stop (ctx->stop)
#define ctr (ctx->ctr)
#define done (ctx->done)
#define own (ctx->own + lane * kLine)
#define locks (ctx->locks)
    const uint64_t t0 = clk();
    uint64_t role = 0, iters = 0, c0 = 0, c1 = 0, ta = 0, tb = 0;
    uint32_t acc = 0;
    if (p.spin_mask & bit) {
        role = 2;
        while (ld_rlx(stop) == 0 && iters < p.max_iters) {
            const uint32_t t = add_rlx(ctr, 1);
            acc += ld_rlx(locks + (t & 63) * kLine);
            if (p.spin_div && (t & 1)) {
                acc += exch_rlx(own, 0);
                acc += ld_rlx(locks + ((t + 7) & 63) * kLine);
            }
            iters++;
        }
    } else if (p.sleep_mask & bit) {
        role = 3;
        uint32_t ns = 8, r = add_rlx(own, 1);
        bool fail = true;
        do {
            if (r >= 0x80000000u || iters >= p.sleeper_polls) fail = false;
            if (fail) {
                nsleep(ns);
                if (ns < 256) ns *= 2;
                r = ld_acq(stop) ? 0x80000000u : 0;
                iters++;
            }
        } while (fail);
        if (p.n_victims == 0 && add_rlx(done, 1) == 0) st_rlx(stop, 1);   // the first sleeper to finish stops the rest
    } else if (p.victim_mask & bit) {
        role = 1;
        uint32_t x = lane + 1;
        for (uint32_t i = 0; i < p.start_delay; i++) x = x * 1664525u + 1013904223u;
        c0 = ld_rlx(ctr);
        ta = clk();
#pragma unroll
        for (int m = 0; m < kPasses; m++) {
            const uint64_t a = clk();
            if (BODY == 0) {
                uint32_t r;
                do { r = exch_rlx(own, 0); } while (r != 0);
                acc += r;
            } else if (BODY == 1) {
                acc += exch_rlx(own, 0);
            } else {
                while (ld_rlx(own) != 0) { }
            }
            const uint64_t b = clk();
            rec[lane * kPasses + m] = b - a;
            for (uint32_t i = 0; i < p.gap; i++) x = x * 1664525u + 1013904223u;
        }
        tb = clk();
        c1 = ld_rlx(ctr);
        acc += x;
        iters = kPasses;
        if (add_rlx(done, 1) + 1 == p.n_victims) st_rlx(stop, 1);          // the last victim stops the others
    }
    uint64_t* s = stat + lane * kStat;
#undef stop
#undef ctr
#undef done
#undef own
#undef locks
    s[0] = role; s[1] = iters; s[2] = clk() - t0; s[3] = c0; s[4] = c1; s[5] = ta - t0; s[6] = tb - t0; s[7] = acc;
}

static uint32_t mask_of(int lo, int n) { uint32_t m = 0; for (int i = 0; i < n; i++) m |= 1u << ((lo + i) & 31); return m; }

struct Config { std::string name; int body; Params p; };

int main(int argc, char** argv) {
    int reps = 4;
    std::string only;
    for (int i = 1; i < argc; i++) {
        if (!strncmp(argv[i], "--reps=", 7)) reps = atoi(argv[i] + 7);
        else only = argv[i];
    }
    std::vector<Config> cfgs;
    auto add = [&](std::string name, int body, uint32_t vm, uint32_t sm, uint32_t zm, uint32_t gap, uint32_t div) {
        Params p{};
        p.victim_mask = vm; p.spin_mask = sm; p.sleep_mask = zm;
        p.n_victims = __builtin_popcount(vm); p.gap = gap; p.start_delay = 4000; p.spin_div = div;
        p.max_iters = 300000; p.sleeper_polls = 256;
        cfgs.push_back({name, body, p});
    };
    const int ks[] = {0, 1, 2, 3, 4, 6, 8, 12, 16, 24, 31};
    for (int k : ks) add("A_k" + std::to_string(k), 0, 1u, mask_of(1, k), 0, 0, 0);                 // victim lane 0, spinners 1..k
    for (int k : {0, 4, 16}) add("N_k" + std::to_string(k), 1, 1u, mask_of(1, k), 0, 0, 0);         // no YIELD in the pass
    for (int k : {0, 4, 16}) add("L_k" + std::to_string(k), 2, 1u, mask_of(1, k), 0, 0, 0);         // strong-load loop header
    for (int k : {1, 2, 4, 8, 16, 31}) add("D_k" + std::to_string(k), 0, 1u, mask_of(1, k), 0, 0, 1);  // spinners diverge
    for (int k : {1, 4, 16}) add("G_k" + std::to_string(k), 0, 1u, mask_of(1, k), 0, 3000, 0);     // ALU gap between passes
    add("P_v31_s0", 0, 1u << 31, mask_of(0, 8), 0, 0, 0);      // victim position against the spinners' lanes
    add("P_v31_s23", 0, 1u << 31, mask_of(23, 8), 0, 0, 0);
    add("P_v15_s16", 0, 1u << 15, mask_of(16, 8), 0, 0, 0);
    add("P_v15_s7", 0, 1u << 15, mask_of(7, 8), 0, 0, 0);
    add("P_v0_s24", 0, 1u, mask_of(24, 8), 0, 0, 0);
    for (int g : {2, 4, 8, 16}) add("V_g" + std::to_string(g), 0, mask_of(0, g), mask_of(24, 8), 0, 0, 0);  // several victims
    for (int k : {0, 1, 4, 8, 16}) add("Z_k" + std::to_string(k), 0, 0, mask_of(0, k), mask_of(16, 8), 0, 0);  // 8 sleepers
    for (int k : {4, 16}) add("ZV_k" + std::to_string(k), 0, 1u << 31, mask_of(0, k), mask_of(16, 8), 0, 0);  // + a victim

    uint32_t *w, *sel;
    Ctx* ctx;
    uint64_t *rec, *stat;
    if (cudaMalloc(&w, kWords * sizeof(uint32_t)) != cudaSuccess || cudaMalloc(&rec, 32 * kPasses * sizeof(uint64_t)) != cudaSuccess ||
        cudaMalloc(&stat, 32 * kStat * sizeof(uint64_t)) != cudaSuccess || cudaMalloc(&ctx, sizeof(Ctx)) != cudaSuccess || cudaMalloc(&sel, 32 * sizeof(uint32_t)) != cudaSuccess) { fprintf(stderr, "cudaMalloc failed\n"); return 1; }
    const Ctx hctx{w + kStop * kLine, w + kCtr * kLine, w + kDone * kLine, w + kOwn * kLine, w + kLocks * kLine};
    cudaMemcpy(ctx, &hctx, sizeof(Ctx), cudaMemcpyHostToDevice);
    cudaMemset(sel, 0, 32 * sizeof(uint32_t));
    std::vector<uint64_t> hrec(32 * kPasses), hstat(32 * kStat);
    printf("kind,cfg,rep,body,k_spin,n_victims,n_sleepers,gap,div,lane,role,a,b,c,d,e,f\n");
    for (const Config& c : cfgs) {
        if (!only.empty() && c.name.find(only) == std::string::npos) continue;
        for (int r = -1; r < reps; r++) {   // rep -1: warm-up, not printed
            cudaMemset(w, 0, kWords * sizeof(uint32_t));
            cudaMemset(rec, 0, 32 * kPasses * sizeof(uint64_t));
            cudaMemset(stat, 0, 32 * kStat * sizeof(uint64_t));
            if (c.body == 0) probe<0><<<1, 32>>>(c.p, ctx, sel, rec, stat);
            else if (c.body == 1) probe<1><<<1, 32>>>(c.p, ctx, sel, rec, stat);
            else probe<2><<<1, 32>>>(c.p, ctx, sel, rec, stat);
            if (cudaDeviceSynchronize() != cudaSuccess) { fprintf(stderr, "kernel failed: %s\n", c.name.c_str()); return 1; }
            cudaMemcpy(hrec.data(), rec, hrec.size() * sizeof(uint64_t), cudaMemcpyDeviceToHost);
            cudaMemcpy(hstat.data(), stat, hstat.size() * sizeof(uint64_t), cudaMemcpyDeviceToHost);
            if (r < 0) continue;
            const int k = __builtin_popcount(c.p.spin_mask), nz = __builtin_popcount(c.p.sleep_mask);
            for (int l = 0; l < 32; l++) {
                const uint64_t* s = &hstat[l * kStat];
                if (!s[0]) continue;
                // lane row: a iterations, b cycles in the kernel, c counter before, d counter after, e window start, f window end
                printf("lane,%s,%d,%d,%d,%u,%d,%u,%u,%d,%llu,%llu,%llu,%llu,%llu,%llu,%llu\n", c.name.c_str(), r, c.body, k, c.p.n_victims, nz,
                       c.p.gap, c.p.spin_div, l, (unsigned long long)s[0], (unsigned long long)s[1], (unsigned long long)s[2],
                       (unsigned long long)s[3], (unsigned long long)s[4], (unsigned long long)s[5], (unsigned long long)s[6]);
                if (s[0] != 1) continue;
                for (int m = 0; m < kPasses; m++)   // pass row: a pass index, b cycles
                    printf("pass,%s,%d,%d,%d,%u,%d,%u,%u,%d,1,%d,%llu,,,,\n", c.name.c_str(), r, c.body, k, c.p.n_victims, nz, c.p.gap,
                           c.p.spin_div, l, m, (unsigned long long)hrec[l * kPasses + m]);
            }
        }
    }
    cudaFree(w); cudaFree(rec); cudaFree(stat); cudaFree(ctx); cudaFree(sel);
    return 0;
}
