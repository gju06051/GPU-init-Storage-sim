// How fast one emulator warp moves 4 KiB payloads (gpu_emulator/include/emu_ssd.cuh, move_segment and
// move_round): the per-command loop (eight 16-byte loads per lane in flight, then the stores) against groups of G
// commands staged in shared memory with cp.async (all of a group's loads in flight together). One warp on one SM
// copies `cmds` pages from a source buffer to a destination buffer, as the emulator copies image pages into BaM's
// page cache; the source is either L2-resident (hot) or not (cold, a buffer larger than the L2 walked once).
//
//   copy_probe [--cmds 1024] [--src-mb 1] [--groups 1,2,4,8,16,32]
//
// Output: COPY_PROBE method= group= src_mb= cmds= ns_per_cmd=
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <sstream>
#include <string>
#include <vector>

#define CK(x)                                                                                   \
    do {                                                                                        \
        cudaError_t e_ = (x);                                                                   \
        if (e_ != cudaSuccess) { std::fprintf(stderr, "%s: %s\n", #x, cudaGetErrorString(e_)); std::exit(1); } \
    } while (0)

__device__ __forceinline__ uint64_t gtime() { uint64_t t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t)); return t; }
__device__ __forceinline__ uint4 ld_volatile_v4(const uint4* p) {
    uint4 v;
    asm volatile("ld.volatile.global.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
    return v;
}
__device__ __forceinline__ void cp_async16(uint4* smem_dst, const uint4* gsrc) {
    const unsigned d = (unsigned)__cvta_generic_to_shared(smem_dst);
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(d), "l"(__cvta_generic_to_global(gsrc)) : "memory");
}
__device__ __forceinline__ void cp_async_wait_all() {
    asm volatile("cp.async.commit_group;\n\tcp.async.wait_group 0;" ::: "memory");
}

// method 0: the per-command loop; method 1: staged groups of `group` commands
__global__ void copy_kernel(const uint4* src, uint4* dst, uint32_t cmds, uint32_t src_pages, uint32_t method,
                            uint32_t group, unsigned long long* out) {
    extern __shared__ __align__(16) uint4 slots[];
    const uint32_t lane = threadIdx.x;
    const uint64_t t0 = gtime();
    if (method == 0) {
        for (uint32_t c = 0; c < cmds; ++c) {
            const uint4* s = src + (uint64_t)((c * 2654435761u) % src_pages) * 256;
            uint4* d = dst + (uint64_t)c * 256;
            uint4 v[8];
#pragma unroll
            for (int u = 0; u < 8; ++u) v[u] = ld_volatile_v4(s + lane + u * 32);
#pragma unroll
            for (int u = 0; u < 8; ++u) d[lane + u * 32] = v[u];
        }
    } else if (method == 2) {  // two commands per iteration: sixteen 16-byte loads per lane in flight
        uint32_t c = 0;
        for (; c + 1 < cmds; c += 2) {
            const uint4* s0 = src + (uint64_t)((c * 2654435761u) % src_pages) * 256;
            const uint4* s1 = src + (uint64_t)(((c + 1) * 2654435761u) % src_pages) * 256;
            uint4* d0 = dst + (uint64_t)c * 256;
            uint4* d1 = dst + (uint64_t)(c + 1) * 256;
            uint4 v[16];
#pragma unroll
            for (int u = 0; u < 8; ++u) v[u] = ld_volatile_v4(s0 + lane + u * 32);
#pragma unroll
            for (int u = 0; u < 8; ++u) v[8 + u] = ld_volatile_v4(s1 + lane + u * 32);
#pragma unroll
            for (int u = 0; u < 8; ++u) d0[lane + u * 32] = v[u];
#pragma unroll
            for (int u = 0; u < 8; ++u) d1[lane + u * 32] = v[8 + u];
        }
        for (; c < cmds; ++c) {
            const uint4* s = src + (uint64_t)((c * 2654435761u) % src_pages) * 256;
            uint4* d = dst + (uint64_t)c * 256;
            uint4 v[8];
#pragma unroll
            for (int u = 0; u < 8; ++u) v[u] = ld_volatile_v4(s + lane + u * 32);
#pragma unroll
            for (int u = 0; u < 8; ++u) d[lane + u * 32] = v[u];
        }
    } else if (method == 3) {  // the per-command loop with weak loads (ld.global.cg)
        for (uint32_t c = 0; c < cmds; ++c) {
            const uint4* s = src + (uint64_t)((c * 2654435761u) % src_pages) * 256;
            uint4* d = dst + (uint64_t)c * 256;
            uint4 v[8];
#pragma unroll
            for (int u = 0; u < 8; ++u) v[u] = __ldcg(s + lane + u * 32);
#pragma unroll
            for (int u = 0; u < 8; ++u) d[lane + u * 32] = v[u];
        }
    } else {
        for (uint32_t c0 = 0; c0 < cmds; c0 += group) {
            const uint32_t g = cmds - c0 < group ? cmds - c0 : group;
            for (uint32_t c = 0; c < g; ++c) {
                const uint4* s = src + (uint64_t)(((c0 + c) * 2654435761u) % src_pages) * 256;
                for (uint32_t i = lane; i < 256; i += 32) cp_async16(slots + c * 256 + i, s + i);
            }
            cp_async_wait_all();
            for (uint32_t c = 0; c < g; ++c) {
                uint4* d = dst + (uint64_t)(c0 + c) * 256;
                for (uint32_t i = lane; i < 256; i += 32) d[i] = slots[c * 256 + i];
            }
        }
    }
    __threadfence();
    if (lane == 0) out[0] = gtime() - t0;
}

int main(int argc, char** argv) {
    uint32_t cmds = 1024;
    double src_mb = 1;
    std::vector<uint32_t> groups = {1, 2, 4, 8, 16, 32};
    for (int i = 1; i < argc; i++) {
        std::string f = argv[i];
        if (f == "--cmds" && i + 1 < argc) cmds = static_cast<uint32_t>(std::atoi(argv[++i]));
        else if (f == "--src-mb" && i + 1 < argc) src_mb = std::atof(argv[++i]);
        else if (f == "--groups" && i + 1 < argc) {
            groups.clear();
            std::stringstream ss(argv[++i]);
            for (std::string t; std::getline(ss, t, ',');) groups.push_back(static_cast<uint32_t>(std::atoi(t.c_str())));
        } else { std::fprintf(stderr, "usage: %s [--cmds N] [--src-mb N] [--groups a,b]\n", argv[0]); return 2; }
    }
    const uint32_t src_pages = static_cast<uint32_t>(src_mb * 256);
    uint4 *src = nullptr, *dst = nullptr;
    unsigned long long* out = nullptr;
    CK(cudaMalloc(&src, (size_t)src_pages * 4096));
    CK(cudaMalloc(&dst, (size_t)cmds * 4096));
    CK(cudaMalloc(&out, sizeof(unsigned long long)));
    CK(cudaMemset(src, 1, (size_t)src_pages * 4096));
    CK(cudaFuncSetAttribute(copy_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, 32 * 4096));
    auto run = [&](uint32_t method, uint32_t group) {
        double best = 1e30;
        for (int rep = 0; rep < 5; ++rep) {
            copy_kernel<<<1, 32, method == 1 ? group * 4096 : 0>>>(src, dst, cmds, src_pages, method, group, out);
            CK(cudaGetLastError());
            CK(cudaDeviceSynchronize());
            unsigned long long ns = 0;
            CK(cudaMemcpy(&ns, out, sizeof(ns), cudaMemcpyDeviceToHost));
            best = std::min(best, (double)ns / cmds);
        }
        static const char* names[] = {"loop", "staged", "loop2", "loop_cg"};
        std::printf("COPY_PROBE method=%s group=%u src_mb=%g cmds=%u ns_per_cmd=%.1f\n", names[method], group, src_mb,
                    cmds, best);
        std::fflush(stdout);
    };
    run(0, 1);
    run(2, 2);
    run(3, 1);
    for (uint32_t g : groups) if (g >= 1 && g <= 32) run(1, g);
    return 0;
}
