// What limits stack (thread-local memory) traffic on an SM?  BaM's all-hit pass on an A100 (cache -T 1, statistics off)
// takes ~2,140 cycles a warp at 1 M threads for 341 word loads + 162 word stores of spilled registers (sm_80, 32
// registers under __launch_bounds__(64,32)); kernels with global loads only pass more than 2 L1 sectors a cycle an SM.
// Is the limit per local sector, per memory instruction, or on the stores (write-through to the L2)?  Does an
// acquire's CCTL.IVALL drop the stack's L1 lines?  How long is a lone warp's chain of stack loads?
// One kernel, the traffic chosen by template arguments; 64-thread blocks, an iteration is:
//   KIND  0 none      the loop and its arithmetic only
//         1 ldl       16 independent loads of stack words (32 lanes x 4 B = 128 contiguous bytes each)
//         2 stl       16 stores of stack words
//         3 stl_ldl   4 loads of the words the previous iteration stored, then 4 stores to them
//         4 mix       19 loads + 7 stores, as the SASS of BaM's bam_ptr loop
//         5 gld       16 independent loads from the warp's own 4 KiB of GLOBAL memory, laid out like the stack
//                     (lane l reads word 32 k + l: 128 contiguous bytes a load, L1 hits after the first touch)
//         6 gst       16 stores to that global memory
//         7 chase      8 stack loads, each address taken from the previous load
//         8 ldl64     16 independent loads of 8-byte stack words (256 contiguous bytes each)
//         9 gchase     8 global loads in the warp's 4 KiB, each address taken from the previous load
//   ACQ   1 lane 0 does an atom.add.acquire.gpu on the warp's own word every iteration (sm_80 emits CCTL.IVALL after it)
//   LANES 32 every lane runs the loop; 8 only lanes 0-7 do (a word access is then 32 bytes = one sector)
// Stack words are read and written with ld.local / st.local in inline PTX, so every access is one LDL / STL
// (a volatile pointer to the frame gives generic LD.E / ST.E instead; '.volatile' is not allowed on '.local';
// ptxas forwards a store to a load of the same word inside a block).  Independent accesses alternate between two
// sets of words (off) so that no load is loop-invariant.  Check the loop bodies in the SASS (cuobjdump -sass).
// Build for the GPU's own architecture:  nvcc -O3 -std=c++17 -arch=sm_80 local_probe.cu -o local_probe
// Output (CSV): config, threads, iterations, repetition, kernel time by cudaEvent (us), by %globaltimer (us).
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>
#include <cuda_runtime.h>

#define DEV __device__ __forceinline__
DEV uint64_t gt() { uint64_t t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t)::"memory"); return t; }
DEV uint32_t ldl(const uint32_t* p) { uint32_t v; asm volatile("{ .reg .u64 t; cvta.to.local.u64 t, %1; ld.local.u32 %0, [t]; }" : "=r"(v) : "l"(p) : "memory"); return v; }
DEV void stl(uint32_t* p, uint32_t v) { asm volatile("{ .reg .u64 t; cvta.to.local.u64 t, %0; st.local.u32 [t], %1; }" :: "l"(p), "r"(v) : "memory"); }
DEV uint64_t ldl64(const uint64_t* p) { uint64_t v; asm volatile("{ .reg .u64 t; cvta.to.local.u64 t, %1; ld.local.u64 %0, [t]; }" : "=l"(v) : "l"(p) : "memory"); return v; }
DEV void stl64(uint64_t* p, uint64_t v) { asm volatile("{ .reg .u64 t; cvta.to.local.u64 t, %0; st.local.u64 [t], %1; }" :: "l"(p), "l"(v) : "memory"); }
DEV uint32_t ldg(const uint32_t* p) { uint32_t v; asm volatile("ld.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory"); return v; }
DEV void stg(uint32_t* p, uint32_t v) { asm volatile("st.global.u32 [%0], %1;" :: "l"(p), "r"(v) : "memory"); }
DEV uint32_t add_acq(uint32_t* p, uint32_t v) { uint32_t o; asm volatile("atom.add.acquire.gpu.u32 %0, [%1], %2;" : "=r"(o) : "l"(p), "r"(v) : "memory"); return o; }

struct Args { uint32_t* gmem; uint32_t* words; uint64_t* out; uint64_t* t0; uint64_t* t1; uint32_t iters; };

template <int KIND, int ACQ, int LANES>
__global__ void local_pass(Args a) {
    const uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t lane = tid & 31, warp = tid >> 5;
    uint32_t f[44];                                          // a 176-byte frame, as BaM's kernel
    uint64_t f8[22];                                         // the same size in 8-byte words (KIND 8 only)
#define L(k) ldl(&f[k])
#define S(k, x) stl(&f[k], (x))
    if (KIND == 8) { for (int k = 0; k < 22; k++) stl64(&f8[k], k + lane); }
    else if (KIND == 7) { for (int k = 0; k < 44; k++) S(k, (uint32_t)((k * 5 + 3) % 44)); }
    else { for (int k = 0; k < 44; k++) S(k, k + lane); }
    uint32_t* const g = a.gmem + (uint64_t)warp * 1024;      // the warp's own 4 KiB of global memory
    const uint64_t start = gt();
    uint32_t v = tid, c = lane % 32;
    if (lane < LANES) {
#pragma unroll 1
        for (uint32_t i = 0; i < a.iters; i++) {
            const uint32_t off = (i & 1) * 16;               // the independent accesses alternate between two word sets
            if (ACQ && lane == 0) v += add_acq(&a.words[warp * 8], 0) & 1;
            if (KIND == 1) {
                uint32_t s = 0;
                for (int k = 0; k < 16; k++) s += L(k + off);
                v += s;
            } else if (KIND == 2) {
                for (int k = 0; k < 16; k++) S(k + off, v + k);
                v += i;
            } else if (KIND == 3) {                // each word is loaded an iteration after its store
                uint32_t s = v;
                for (int k = 0; k < 4; k++) s += L(k * 7 + 2);
                for (int k = 0; k < 4; k++) S(k * 7 + 2, s + k);
                v = s + 1;
            } else if (KIND == 4) {                // no word is loaded after its store in the same iteration
                uint32_t s = L(6) + L(3) + L(38) + L(30);                                // 4 loads
                S(6, s); S(3, v); S(38, i);                                              // 3 stores
                s += L(35) + L(21) + L(34) + L(17);                                      // 4 loads
                s += L(22) + L(42) + L(18) + L(41) + L(25) + L(26);                      // 6 loads
                s += L(39) + L(31) + L(37) + L(29) + L(36);                              // 5 loads
                S(30, s); S(29, v); S(37, s + 1); S(36, i);                              // 4 stores
                v += s;
            } else if (KIND == 5) {
                const uint32_t* const gp = g + off * 32 + lane;      // one base, constant offsets (keeps the registers at 32)
                uint32_t s = 0;
                for (int k = 0; k < 16; k++) s += ldg(gp + k * 32);
                v += s;
            } else if (KIND == 6) {                                  // rewrites the chase table with its own values
                uint32_t* const gp = g + off * 32 + lane;
                const uint32_t nx = off ? 19 : 3;                    // ((k + off) * 5 + 3) % 32 = (5 k + nx) % 32
                for (int k = 0; k < 16; k++) stg(gp + k * 32, (uint32_t)((k * 5 + nx) & 31));
                v += i;
            } else if (KIND == 7) {
                for (int k = 0; k < 8; k++) c = L(c);
                v += c;
            } else if (KIND == 8) {
                uint64_t s = 0;
                const uint64_t* const fp = f8 + (i & 1) * 6;         // words 0-15 or 6-21
                for (int k = 0; k < 16; k++) s += ldl64(fp + k);
                v += (uint32_t)s + (uint32_t)(s >> 32);              // both halves are used, so the loads stay 8 bytes wide
            } else if (KIND == 9) {
                for (int k = 0; k < 8; k++) c = ldg(&g[c * 32 + lane]);
                v += c;
            } else {
                v = v * 1664525u + 1013904223u;
            }
        }
    }
    a.out[tid] = v + c + (KIND == 8 ? (uint32_t)ldl64(&f8[1]) : L(1));
#undef L
#undef S
    a.t0[tid] = start;
    a.t1[tid] = gt();
}

struct Config { const char* name; void (*launch)(Args, uint32_t); };
template <int K, int Q, int N> static void go(Args a, uint32_t threads) { local_pass<K, Q, N><<<threads / 64, 64>>>(a); }
static const Config kConfigs[] = {
    {"none", go<0, 0, 32>}, {"ldl", go<1, 0, 32>}, {"stl", go<2, 0, 32>}, {"stl_ldl", go<3, 0, 32>}, {"mix", go<4, 0, 32>},
    {"gld", go<5, 0, 32>}, {"gst", go<6, 0, 32>}, {"chase", go<7, 0, 32>}, {"gchase", go<9, 0, 32>}, {"ldl64", go<8, 0, 32>},
    {"none_l8", go<0, 0, 8>}, {"ldl_l8", go<1, 0, 8>}, {"stl_l8", go<2, 0, 8>}, {"mix_l8", go<4, 0, 8>},
    {"none_acq", go<0, 1, 32>}, {"ldl_acq", go<1, 1, 32>}, {"mix_acq", go<4, 1, 32>}, {"gld_acq", go<5, 1, 32>}, {"chase_acq", go<7, 1, 32>},
};
#define CK(x) do { cudaError_t e = (x); if (e != cudaSuccess) { fprintf(stderr, "%s: %s\n", #x, cudaGetErrorString(e)); exit(1); } } while (0)

int main(int argc, char** argv) {
    int reps = 5; uint32_t max_threads = 221184, one_size = 0; std::vector<uint32_t> iters = {128, 512}; std::string only;
    for (int i = 1; i < argc; i++) {
        if (!strncmp(argv[i], "--reps=", 7)) reps = atoi(argv[i] + 7);
        else if (!strncmp(argv[i], "--max-threads=", 14)) max_threads = (uint32_t)atol(argv[i] + 14);
        else if (!strncmp(argv[i], "--threads=", 10)) one_size = max_threads = (uint32_t)atol(argv[i] + 10);
        else if (!strncmp(argv[i], "--iters=", 8)) { iters.clear(); for (char* p = strtok(argv[i] + 8, ","); p; p = strtok(nullptr, ",")) iters.push_back((uint32_t)atol(p)); }
        else if (!strncmp(argv[i], "--configs=", 10)) only = std::string(",") + (argv[i] + 10) + ",";
    }
    const std::vector<uint32_t> sizes = {6912, 27648, 55296, 110592, 221184, 442368, 1048576};
    const size_t warps = max_threads / 32;
    Args a;
    {   // every warp's 4 KiB: word 32 k + lane holds the next k of the global chase
        std::vector<uint32_t> init(warps * 1024);
        for (size_t w = 0; w < warps; w++) for (uint32_t k = 0; k < 32; k++) for (uint32_t l = 0; l < 32; l++) init[w * 1024 + k * 32 + l] = (k * 5 + 3) % 32;
        CK(cudaMalloc(&a.gmem, warps * 4096)); CK(cudaMemcpy(a.gmem, init.data(), warps * 4096, cudaMemcpyHostToDevice));
    }
    CK(cudaMalloc(&a.words, warps * 32)); CK(cudaMemset(a.words, 0, warps * 32));
    CK(cudaMalloc(&a.out, (size_t)max_threads * 8)); CK(cudaMalloc(&a.t0, (size_t)max_threads * 8)); CK(cudaMalloc(&a.t1, (size_t)max_threads * 8));
    std::vector<uint64_t> h0(max_threads), h1(max_threads);
    cudaEvent_t e0, e1; CK(cudaEventCreate(&e0)); CK(cudaEventCreate(&e1));
    printf("config,threads,iters,rep,event_us,timer_us\n");
    for (const Config& c : kConfigs) {
        if (!only.empty() && only.find(std::string(",") + c.name + ",") == std::string::npos) continue;
        for (uint32_t n : sizes) {
            if (n > max_threads || (one_size && n != one_size)) continue;
            for (uint32_t it : iters) {
                a.iters = it;
                for (int r = 0; r < reps; r++) {
                    CK(cudaEventRecord(e0)); c.launch(a, n); CK(cudaEventRecord(e1)); CK(cudaEventSynchronize(e1));
                    float ms = 0; CK(cudaEventElapsedTime(&ms, e0, e1));
                    CK(cudaMemcpy(h0.data(), a.t0, (size_t)n * 8, cudaMemcpyDeviceToHost)); CK(cudaMemcpy(h1.data(), a.t1, (size_t)n * 8, cudaMemcpyDeviceToHost));
                    const uint64_t first = *std::min_element(h0.begin(), h0.begin() + n), last = *std::max_element(h1.begin(), h1.begin() + n);
                    printf("%s,%u,%u,%d,%.3f,%.3f\n", c.name, n, it, r, ms * 1000.0, (last - first) / 1000.0);
                    fflush(stdout);
                }
            }
        }
    }
    return 0;
}
