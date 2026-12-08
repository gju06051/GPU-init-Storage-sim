// Cost of PTX memory ordering on the GPU and on the simulator (2026-10-03).
// Every test runs one dependent chain of `iters` steps and reports SM cycles per step
// (clock64) and nanoseconds per step (%globaltimer). Single-thread tests launch <<<1,1>>>;
// `tp_*` tests launch every SM with W warps and report the mean per-warp cycles per step. MO_SM=n runs the
// single-thread tests on SM n (a grid over every SM, the block on SM n claims the test); by default they run
// wherever the block scheduler puts one block (the simulator: the next SM for each kernel).
// Output lines: MO_UBENCH <test> warps=<n> iters=<n> cyc=<cycles/step> ns=<ns/step> sink=<v>
// usage: mo_ubench [iters] [tp_iters] [filter-substring]
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#define DEV __device__ __forceinline__
DEV uint64_t clk() { uint64_t t; asm volatile("mov.u64 %0, %%clock64;" : "=l"(t)::"memory"); return t; }
DEV unsigned smid() { unsigned r; asm volatile("mov.u32 %0, %%smid;" : "=r"(r)); return r; }
#ifdef MO_SIM  // the simulator has no %globaltimer
DEV uint64_t gtime() { return 0; }
#else
DEV uint64_t gtime() { uint64_t t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t)::"memory"); return t; }
#endif

// ---- loads --------------------------------------------------------------------------
#define LD(name, ptx) \
    DEV uint64_t name(const uint64_t* p) { uint64_t v; asm volatile(ptx " %0, [%1];" : "=l"(v) : "l"(p) : "memory"); return v; }
LD(ld_ca, "ld.global.ca.u64")
LD(ld_cg, "ld.global.cg.u64")
LD(ld_vol, "ld.volatile.global.u64")
LD(ld_rlx_cta, "ld.relaxed.cta.global.u64")
LD(ld_rlx_gpu, "ld.relaxed.gpu.global.u64")
LD(ld_rlx_sys, "ld.relaxed.sys.global.u64")
LD(ld_acq_cta, "ld.acquire.cta.global.u64")
LD(ld_acq_gpu, "ld.acquire.gpu.global.u64")
LD(ld_acq_sys, "ld.acquire.sys.global.u64")

// ---- atomics, written the way libcu++ writes them (operation, then order, then scope) ----
#define AT(name, ptx) \
    DEV uint64_t name(uint64_t* p, uint64_t b) { uint64_t v; asm volatile(ptx " %0, [%1], %2;" : "=l"(v) : "l"(p), "l"(b) : "memory"); return v; }
#define AT_SCOPES(order)                                     \
    AT(at_##order##_cta, "atom.add." #order ".cta.global.u64") \
    AT(at_##order##_gpu, "atom.add." #order ".gpu.global.u64") \
    AT(at_##order##_sys, "atom.add." #order ".sys.global.u64")
AT_SCOPES(relaxed)
AT_SCOPES(acquire)
AT_SCOPES(release)
AT_SCOPES(acq_rel)
DEV uint64_t at_plain(uint64_t* p, uint64_t b) { return atomicAdd((unsigned long long*)p, (unsigned long long)b); }

// ---- fences and ordered stores ---------------------------------------------------------
#define FN(name, ptx) DEV void name() { asm volatile(ptx ";" ::: "memory"); }
FN(f_sc_cta, "fence.sc.cta")
FN(f_sc_gpu, "fence.sc.gpu")
FN(f_sc_sys, "fence.sc.sys")
FN(f_ar_cta, "fence.acq_rel.cta")
FN(f_ar_gpu, "fence.acq_rel.gpu")
FN(f_ar_sys, "fence.acq_rel.sys")
FN(f_membar_gl, "membar.gl")
#define ST(name, ptx) DEV void name(uint64_t* p, uint64_t v) { asm volatile(ptx " [%0], %1;" ::"l"(p), "l"(v) : "memory"); }
ST(st_wb, "st.global.u64")
ST(st_rlx_gpu, "st.relaxed.gpu.global.u64")
ST(st_rel_cta, "st.release.cta.global.u64")
ST(st_rel_gpu, "st.release.gpu.global.u64")
ST(st_rel_sys, "st.release.sys.global.u64")
DEV void red_rel_gpu(uint64_t* p, uint64_t v) { asm volatile("red.release.gpu.global.add.u64 [%0], %1;" ::"l"(p), "l"(v) : "memory"); }
DEV void red_rlx_gpu(uint64_t* p, uint64_t v) { asm volatile("red.relaxed.gpu.global.add.u64 [%0], %1;" ::"l"(p), "l"(v) : "memory"); }

struct Args {
    uint64_t* buf;   // 1 MiB scratch: chains at [0], store lines from [4096]
    uint64_t* flag;  // separate line for ordered accesses
    uint64_t z;      // 0 at run time: makes addresses depend on the previous value
    int iters;
    uint64_t* out;   // per warp: cycles, ns, sink
    int want;        // MO_SM: the SM that runs a single-thread test (-1: any)
    int* claim;
};

// One timed loop: warm up with 8 steps, then time `iters` steps.
#define TIMED(BODY)                                                         \
    uint64_t x = 0;                                                         \
    for (int i = 0; i < 8; i++) { BODY; }                                   \
    const uint64_t t0 = clk(), g0 = gtime();                                \
    for (int i = 0; i < a.iters; i++) { BODY; }                             \
    const uint64_t t1 = clk(), g1 = gtime();                                \
    const uint64_t w = a.want >= 0 ? 0 : (blockIdx.x * blockDim.x + threadIdx.x) / 32; \
    if ((threadIdx.x & 31) == 0) {                                          \
        a.out[3 * w] = t1 - t0, a.out[3 * w + 1] = g1 - g0, a.out[3 * w + 2] = x; \
    }

#define KERNEL(name, BODY) __global__ void k_##name(Args a) {                                    \
    if (a.want >= 0 && (smid() != static_cast<unsigned>(a.want) || atomicCAS(a.claim, 0, 1) != 0)) return; \
    uint64_t* b = a.buf; uint64_t* f = a.flag; (void)b; (void)f; TIMED(BODY) }

// loads: dependent chain on one warm line
KERNEL(ld_ca, x = ld_ca(b + (x & a.z)))
KERNEL(ld_cg, x = ld_cg(b + (x & a.z)))
KERNEL(ld_volatile, x = ld_vol(b + (x & a.z)))
KERNEL(ld_relaxed_cta, x = ld_rlx_cta(b + (x & a.z)))
KERNEL(ld_relaxed_gpu, x = ld_rlx_gpu(b + (x & a.z)))
KERNEL(ld_relaxed_sys, x = ld_rlx_sys(b + (x & a.z)))
KERNEL(ld_acquire_cta, x = ld_acq_cta(b + (x & a.z)))
KERNEL(ld_acquire_gpu, x = ld_acq_gpu(b + (x & a.z)))
KERNEL(ld_acquire_sys, x = ld_acq_sys(b + (x & a.z)))
// atomics: dependent chain on one address
KERNEL(atom_plain, x = at_plain(b + (x & a.z), 1) & a.z)
#define AT_KERNELS(order)                                                     \
    KERNEL(atom_##order##_cta, x = at_##order##_cta(b + (x & a.z), 1) & a.z) \
    KERNEL(atom_##order##_gpu, x = at_##order##_gpu(b + (x & a.z), 1) & a.z) \
    KERNEL(atom_##order##_sys, x = at_##order##_sys(b + (x & a.z), 1) & a.z)
AT_KERNELS(relaxed)
AT_KERNELS(acquire)
AT_KERNELS(release)
AT_KERNELS(acq_rel)
// seq_cst RMW as libcu++ emits it: fence.sc then the acquire RMW
KERNEL(atom_seq_cst_cta, f_sc_cta(); x = at_acquire_cta(b + (x & a.z), 1) & a.z)
KERNEL(atom_seq_cst_gpu, f_sc_gpu(); x = at_acquire_gpu(b + (x & a.z), 1) & a.z)
KERNEL(atom_seq_cst_sys, f_sc_sys(); x = at_acquire_sys(b + (x & a.z), 1) & a.z)
// fences with nothing outstanding
KERNEL(fence_sc_cta, f_sc_cta(); x = x * 3 + 1)
KERNEL(fence_sc_gpu, f_sc_gpu(); x = x * 3 + 1)
KERNEL(fence_sc_sys, f_sc_sys(); x = x * 3 + 1)
KERNEL(fence_acq_rel_cta, f_ar_cta(); x = x * 3 + 1)
KERNEL(fence_acq_rel_gpu, f_ar_gpu(); x = x * 3 + 1)
KERNEL(fence_acq_rel_sys, f_ar_sys(); x = x * 3 + 1)
KERNEL(membar_gl, f_membar_gl(); x = x * 3 + 1)
KERNEL(threadfence, __threadfence(); x = x * 3 + 1)
// stores to one line: plain, relaxed, release (each release waits for the previous store)
KERNEL(st_plain, st_wb(f, x); x = x * 3 + 1)
KERNEL(st_relaxed_gpu, st_rlx_gpu(f, x); x = x * 3 + 1)
KERNEL(st_release_cta, st_rel_cta(f, x); x = x * 3 + 1)
KERNEL(st_release_gpu, st_rel_gpu(f, x); x = x * 3 + 1)
KERNEL(st_release_sys, st_rel_sys(f, x); x = x * 3 + 1)
KERNEL(red_relaxed_gpu, red_rlx_gpu(f, 1); x = x * 3 + 1)
KERNEL(red_release_gpu, red_rel_gpu(f, 1); x = x * 3 + 1)
// k stores to distinct lines, then a fence: the fence waits for the stores' acks
#define STF(k, FENCE) KERNEL(st##k##_##FENCE, for (int j = 0; j < k; j++) st_wb(b + 4096 + ((i * k + j) & 1023) * 16, x); FENCE(); x = x * 3 + 1)
STF(1, f_sc_gpu)
STF(4, f_sc_gpu)
STF(16, f_sc_gpu)
STF(1, f_ar_gpu)
STF(4, f_ar_gpu)
STF(16, f_ar_gpu)
STF(4, f_sc_cta)
STF(4, f_sc_sys)
// stores without a fence (throughput reference for the above)
KERNEL(st4_nofence, for (int j = 0; j < 4; j++) st_wb(b + 4096 + ((i * 4 + j) & 1023) * 16, x); x = x * 3 + 1)
// k independent stores then a release store: the release waits for the k stores
KERNEL(st4_release_gpu, for (int j = 0; j < 4; j++) st_wb(b + 4096 + ((i * 4 + j) & 1023) * 16, x); st_rel_gpu(f, x); x = x * 3 + 1)
// an L2 load in flight when the fence comes: does the fence wait for loads?
KERNEL(ldcg_fence_sc_gpu, const uint64_t v = ld_cg(b + 8192 + (i & 63) * 16); f_sc_gpu(); x = x * 3 + v)
KERNEL(ldcg_nofence, const uint64_t v = ld_cg(b + 8192 + (i & 63) * 16); x = x * 3 + v)
// acquire, then a load of a line that was in L1: CCTL.IVALL makes it miss
KERNEL(l1_after_relaxed_gpu, const uint64_t v = ld_ca(b + 64 + (x & a.z)); x = ld_rlx_gpu(f + (v & a.z)) + v)
KERNEL(l1_after_acquire_gpu, const uint64_t v = ld_ca(b + 64 + (x & a.z)); x = ld_acq_gpu(f + (v & a.z)) + v)
KERNEL(l1_after_acquire_cta, const uint64_t v = ld_ca(b + 64 + (x & a.z)); x = ld_acq_cta(f + (v & a.z)) + v)
KERNEL(l1_after_atom_acquire_gpu, const uint64_t v = ld_ca(b + 64 + (x & a.z)); x = (at_acquire_gpu(f + (v & a.z), 1) & a.z) + v)
KERNEL(l1_after_atom_relaxed_gpu, const uint64_t v = ld_ca(b + 64 + (x & a.z)); x = (at_relaxed_gpu(f + (v & a.z), 1) & a.z) + v)
KERNEL(l1_after_fence_acq_rel_gpu, const uint64_t v = ld_ca(b + 64 + (x & a.z)); f_ar_gpu(); x = x + v)
KERNEL(l1_after_fence_sc_cta, const uint64_t v = ld_ca(b + 64 + (x & a.z)); f_sc_cta(); x = x + v)
KERNEL(l1_only, const uint64_t v = ld_ca(b + 64 + (x & a.z)); x = x + v)
// an independent L1 load right after an acquire load: does it wait for the acquire?
KERNEL(acq_then_indep_l1, const uint64_t v = ld_acq_gpu(f + (x & a.z)); const uint64_t u = ld_ca(b + 64); x = (v & a.z) + u)
KERNEL(rlx_then_indep_l1, const uint64_t v = ld_rlx_gpu(f + (x & a.z)); const uint64_t u = ld_ca(b + 64); x = (v & a.z) + u)

// Throughput: every warp of the grid runs the chain on its own line (tp_*)
#define TPK(name, BODY) \
    __global__ void k_tp_##name(Args a) { uint64_t* b = a.buf + ((blockIdx.x * blockDim.x + threadIdx.x) / 32) * 16; uint64_t* f = b; (void)f; TIMED(BODY) }
TPK(fence_sc_gpu, f_sc_gpu(); x = x * 3 + 1)
TPK(fence_acq_rel_gpu, f_ar_gpu(); x = x * 3 + 1)
TPK(fence_sc_cta, f_sc_cta(); x = x * 3 + 1)
TPK(atom_relaxed_gpu, if ((threadIdx.x & 31) == 0) x = at_relaxed_gpu(b + (x & a.z), 1) & a.z)
TPK(atom_acquire_gpu, if ((threadIdx.x & 31) == 0) x = at_acquire_gpu(b + (x & a.z), 1) & a.z)
TPK(atom_release_gpu, if ((threadIdx.x & 31) == 0) x = at_release_gpu(b + (x & a.z), 1) & a.z)
TPK(st_release_gpu, if ((threadIdx.x & 31) == 0) st_rel_gpu(b, x); x = x * 3 + 1)
TPK(ld_relaxed_gpu, if ((threadIdx.x & 31) == 0) x = ld_rlx_gpu(b + (x & a.z)))
TPK(ld_acquire_gpu, if ((threadIdx.x & 31) == 0) x = ld_acq_gpu(b + (x & a.z)))

struct Test { const char* name; void (*k)(Args); bool tp; };
#define T(n) {#n, k_##n, false}
#define TP(n) {"tp_" #n, k_tp_##n, true}
static const Test kTests[] = {
    T(ld_ca), T(ld_cg), T(ld_volatile), T(ld_relaxed_cta), T(ld_relaxed_gpu), T(ld_relaxed_sys),
    T(ld_acquire_cta), T(ld_acquire_gpu), T(ld_acquire_sys), T(atom_plain),
    T(atom_relaxed_cta), T(atom_relaxed_gpu), T(atom_relaxed_sys), T(atom_acquire_cta), T(atom_acquire_gpu),
    T(atom_acquire_sys), T(atom_release_cta), T(atom_release_gpu), T(atom_release_sys), T(atom_acq_rel_cta),
    T(atom_acq_rel_gpu), T(atom_acq_rel_sys), T(atom_seq_cst_cta), T(atom_seq_cst_gpu), T(atom_seq_cst_sys),
    T(fence_sc_cta), T(fence_sc_gpu), T(fence_sc_sys), T(fence_acq_rel_cta), T(fence_acq_rel_gpu),
    T(fence_acq_rel_sys), T(membar_gl), T(threadfence), T(st_plain), T(st_relaxed_gpu), T(st_release_cta),
    T(st_release_gpu), T(st_release_sys), T(red_relaxed_gpu), T(red_release_gpu), T(st1_f_sc_gpu),
    T(st4_f_sc_gpu), T(st16_f_sc_gpu), T(st1_f_ar_gpu), T(st4_f_ar_gpu), T(st16_f_ar_gpu), T(st4_f_sc_cta),
    T(st4_f_sc_sys), T(st4_nofence), T(st4_release_gpu), T(ldcg_fence_sc_gpu), T(ldcg_nofence),
    T(l1_after_relaxed_gpu), T(l1_after_acquire_gpu), T(l1_after_acquire_cta), T(l1_after_atom_acquire_gpu),
    T(l1_after_atom_relaxed_gpu), T(l1_after_fence_acq_rel_gpu), T(l1_after_fence_sc_cta), T(l1_only),
    T(acq_then_indep_l1), T(rlx_then_indep_l1),
    TP(fence_sc_gpu), TP(fence_acq_rel_gpu), TP(fence_sc_cta), TP(atom_relaxed_gpu), TP(atom_acquire_gpu),
    TP(atom_release_gpu), TP(st_release_gpu), TP(ld_relaxed_gpu), TP(ld_acquire_gpu),
};

int main(int argc, char** argv) {
    const int iters = argc > 1 ? atoi(argv[1]) : 1024, tp_iters = argc > 2 ? atoi(argv[2]) : 256;
    const char* filter = argc > 3 ? argv[3] : "";
    const char* wenv = getenv("MO_TP_WARPS");  // warps per SM for tp_* tests, comma list
    std::vector<int> tp_warps;
    for (const char* s = wenv ? wenv : "1,8,32"; *s;) { tp_warps.push_back(atoi(s)); while (*s && *s != ',') s++; if (*s) s++; }
    int sms = 0;
    cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, 0);
    const int dev_sms = sms, want = getenv("MO_SM") ? atoi(getenv("MO_SM")) : -1;
    if (getenv("MO_SMS")) sms = atoi(getenv("MO_SMS"));
    const size_t words = (1 << 20) / 8 * 64;  // 64 MiB: room for one line per warp
    uint64_t *buf, *flag, *out;
    int* claim;
    cudaMalloc(&buf, words * 8), cudaMalloc(&flag, 4096), cudaMalloc(&out, 3 * 8 * 65536);
    cudaMalloc(&claim, sizeof(int));
    cudaMemset(buf, 0, words * 8), cudaMemset(flag, 0, 4096);
    std::vector<uint64_t> h(3 * 65536);
    if (want >= 0) printf("MO_UBENCH_SM %d (single-thread tests)\n", want);
    for (const Test& t : kTests) {
        if (*filter && !strstr(t.name, filter)) continue;
        std::vector<int> ws = t.tp ? tp_warps : std::vector<int>{1};
        for (int W : ws) {
            const bool pin = !t.tp && want >= 0;
            const int threads = t.tp ? 32 * W : 1, blocks = t.tp ? sms : pin ? 4 * dev_sms : 1, nw = t.tp ? sms * W : 1;
            cudaMemset(flag, 0, 4096), cudaMemset(claim, 0, sizeof(int));
            Args a{buf, flag, 0, t.tp ? tp_iters : iters, out, pin ? want : -1, claim};
            t.k<<<blocks, threads>>>(a);
            cudaError_t e = cudaDeviceSynchronize();
            if (e != cudaSuccess) { printf("MO_UBENCH %s error %s\n", t.name, cudaGetErrorString(e)); return 1; }
            int c = 1;
            if (pin) cudaMemcpy(&c, claim, sizeof(int), cudaMemcpyDeviceToHost);
            if (!c) { printf("MO_UBENCH %s error SM %d never ran\n", t.name, want); return 1; }
            cudaMemcpy(h.data(), out, 3 * 8 * nw, cudaMemcpyDeviceToHost);
            double cyc = 0, ns = 0;
            for (int w = 0; w < nw; w++) cyc += h[3 * w], ns += h[3 * w + 1];
            cyc /= (double)nw * a.iters, ns /= (double)nw * a.iters;
            printf("MO_UBENCH %s warps=%d iters=%d cyc=%.1f ns=%.2f sink=%llu\n", t.name, nw, a.iters, cyc, ns,
                   (unsigned long long)h[2]);
            fflush(stdout);
        }
    }
    return 0;
}
