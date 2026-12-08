// Cost of one fence as a function of what came before it (2026-10-03).
// Per step: a prior memory operation P whose result is consumed (or a store), a spin of
// `gap` cycles, then the fence, timed alone with clock64 right before and after it.
// Output: MO_FENCE <fence> <prior> gap=<g> fence_cyc=<mean cycles of the fence alone> step_cyc=<mean step>
// usage: mo_fence [iters] [filter]
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>

#define DEV __device__ __forceinline__
DEV uint64_t clk() { uint64_t t; asm volatile("mov.u64 %0, %%clock64;" : "=l"(t)::"memory"); return t; }
DEV uint64_t ld_ca(const uint64_t* p) { uint64_t v; asm volatile("ld.global.ca.u64 %0, [%1];" : "=l"(v) : "l"(p) : "memory"); return v; }
DEV uint64_t ld_cg(const uint64_t* p) { uint64_t v; asm volatile("ld.global.cg.u64 %0, [%1];" : "=l"(v) : "l"(p) : "memory"); return v; }
DEV uint64_t at_rlx(uint64_t* p) { uint64_t v; asm volatile("atom.add.relaxed.gpu.global.u64 %0, [%1], 1;" : "=l"(v) : "l"(p) : "memory"); return v; }
DEV void st_wb(uint64_t* p, uint64_t v) { asm volatile("st.global.u64 [%0], %1;" ::"l"(p), "l"(v) : "memory"); }
DEV void red_rlx(uint64_t* p) { asm volatile("red.relaxed.gpu.global.add.u64 [%0], 1;" ::"l"(p) : "memory"); }
DEV void f_ar_gpu() { asm volatile("fence.acq_rel.gpu;" ::: "memory"); }
DEV void f_sc_gpu() { asm volatile("fence.sc.gpu;" ::: "memory"); }
DEV void f_sc_cta() { asm volatile("fence.sc.cta;" ::: "memory"); }
DEV void f_sc_sys() { asm volatile("fence.sc.sys;" ::: "memory"); }
// spin until `gap` cycles after t (gap 0: no spin)
DEV uint64_t spin(uint64_t t, uint32_t gap) { uint64_t n = t; while (n - t < gap) n = clk(); return n; }

enum Prior { NONE, LD_CG, LD_CA_HIT, LD_CA_MISS, ATOM, ST, RED, ST_NOWAIT, LD_CG_NOWAIT };  // ST_NOWAIT == ST
static const char* kPrior[] = {"none", "ld_cg", "ld_ca_hit", "ld_ca_miss", "atom", "st", "red", "st_inflight", "ld_cg_inflight"};

template <int FENCE>
__global__ void k_fence(uint64_t* buf, uint64_t z, int prior, uint32_t gap, int iters, uint64_t* out) {
    uint64_t x = 0, fsum = 0;
    const uint64_t s0 = clk();
    for (int i = 0; i < iters + 4; i++) {
        uint64_t* line = buf + 4096 + (uint64_t)(i & 255) * 16;  // a new line per step (L1 miss for ld_ca_miss)
        uint64_t v = 0;
        switch (prior) {
            case LD_CG: v = ld_cg(buf + (x & z)); break;
            case LD_CA_HIT: v = ld_ca(buf + 64 + (x & z)); break;
            case LD_CA_MISS: v = ld_ca(line + (x & z)); break;
            case ATOM: v = at_rlx(buf + 128 + (x & z)); break;
            case ST: case ST_NOWAIT: st_wb(line, x); break;
            case RED: red_rlx(buf + 192); break;
            case LD_CG_NOWAIT: v = ld_cg(line); break;
            default: break;
        }
        // wait for the result before the gap (a branch on it), except for stores and the
        // in-flight load, whose gap starts at issue
        if (prior != ST && prior != ST_NOWAIT && prior != LD_CG_NOWAIT && prior != RED && (v & z) == 1) out[3] = v;
        uint64_t t = clk();
        t = spin(t, gap);
        const uint64_t a = clk();
        if (FENCE == 0) f_ar_gpu(); else if (FENCE == 1) f_sc_gpu(); else if (FENCE == 2) f_sc_cta(); else f_sc_sys();
        const uint64_t b = clk();
        if (i >= 4) fsum += b - a;
        x = x * 3 + v + (b & z);
    }
    out[0] = fsum, out[1] = clk() - s0, out[2] = x;
}

int main(int argc, char** argv) {
    const int iters = argc > 1 ? atoi(argv[1]) : 256;
    const char* filter = argc > 2 ? argv[2] : "";
    uint64_t *buf, *out, h[3];
    cudaMalloc(&buf, 8 << 20), cudaMalloc(&out, 64);
    cudaMemset(buf, 0, 8 << 20);
    const char* fname[] = {"fence_acq_rel_gpu", "fence_sc_gpu", "fence_sc_cta", "fence_sc_sys"};
    const uint32_t gaps[] = {0, 50, 100, 200, 400, 800};
    for (int f = 0; f < 4; f++) {
        for (int p = 0; p < 9; p++) {
            if (p == ST_NOWAIT) continue;
            for (uint32_t g : gaps) {
                if (f >= 2 && g != 0 && g != 400) continue;  // cta and sys: two gaps
                char name[96];
                snprintf(name, sizeof name, "%s %s gap=%u", fname[f], kPrior[p], g);
                if (*filter && !strstr(name, filter)) continue;
                const int n = f == 3 ? iters / 4 : iters;
                if (f == 0) k_fence<0><<<1, 1>>>(buf, 0, p, g, n, out);
                if (f == 1) k_fence<1><<<1, 1>>>(buf, 0, p, g, n, out);
                if (f == 2) k_fence<2><<<1, 1>>>(buf, 0, p, g, n, out);
                if (f == 3) k_fence<3><<<1, 1>>>(buf, 0, p, g, n, out);
                if (cudaDeviceSynchronize() != cudaSuccess) { printf("MO_FENCE error %s\n", name); return 1; }
                cudaMemcpy(h, out, sizeof h, cudaMemcpyDeviceToHost);
                printf("MO_FENCE %s fence_cyc=%.1f step_cyc=%.1f\n", name, (double)h[0] / n, (double)h[1] / (n + 4));
                fflush(stdout);
            }
        }
    }
    return 0;
}
