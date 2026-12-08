// Independent thread scheduling (ITS) probes (2026-10-11): how one warp's diverged lanes share the
// warp, on a GPU and in the simulator. Every test runs one block; times are SM cycles from %clock64
// (the simulator build, -DITS_SIM, divides its 4-per-cycle %clock64 by 4) relative to the test's start.
//   sleep    one lane (and a full warp) times __nanosleep(ns)
//   release  lane 0 clears the other lanes' flags one by one (a dependent load and an exchange per
//            flag, as BaM's move_tail clears tail marks); the others spin on their own flag, with
//            BaM's 8..256 ns back-off (mode sleep) or without (mode spin). Lanes that leave early
//            ran while lane 0 was still in its loop.
//   scan     a second warp posts 32 "completion" words at once; each lane of warp 0 scans from word
//            0 to its own (BaM's cq_poll), then runs K dependent atomics (its dequeue). The gap
//            between lanes' detections tells whether a lane's post-detection work runs alone.
//   chains   lanes 0-15 and 16-31 take different branches, each a dependent chain of N L2 loads
//            (mode load) or lanes 16-31 sleep N times (mode sleep): do the two paths overlap?
//   merge    a merge loop that breaks out of divergent branches (case 28's jaccard): active lanes
//            per loop iteration, from __activemask().
// Output: ITS <test> <key>=<value> ... lanes=<v0>,<v1>,...  (per-lane values, cycles)
// usage: its_probe [test-filter]
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#define DEV __device__ __forceinline__
#ifdef ITS_SIM
DEV uint64_t clk() { uint64_t t; asm volatile("mov.u64 %0, %%clock64;" : "=l"(t)::"memory"); return t >> 2; }
#else
DEV uint64_t clk() { uint64_t t; asm volatile("mov.u64 %0, %%clock64;" : "=l"(t)::"memory"); return t; }
#endif
DEV uint32_t lane_id() { return threadIdx.x & 31; }
DEV uint32_t ld_rlx(const uint32_t* p) { uint32_t v; asm volatile("ld.relaxed.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory"); return v; }
DEV uint32_t ld_vol(const uint32_t* p) { uint32_t v; asm volatile("ld.volatile.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory"); return v; }
DEV uint64_t ld_cg64(const uint64_t* p) { uint64_t v; asm volatile("ld.global.cg.u64 %0, [%1];" : "=l"(v) : "l"(p) : "memory"); return v; }
DEV void st_rlx(uint32_t* p, uint32_t v) { asm volatile("st.relaxed.gpu.global.u32 [%0], %1;" :: "l"(p), "r"(v) : "memory"); }
DEV uint32_t exch_rlx(uint32_t* p, uint32_t v) { uint32_t o; asm volatile("atom.exch.relaxed.gpu.global.b32 %0, [%1], %2;" : "=r"(o) : "l"(p), "r"(v) : "memory"); return o; }
DEV uint32_t add_rlx(uint32_t* p, uint32_t v) { uint32_t o; asm volatile("atom.add.relaxed.gpu.global.u32 %0, [%1], %2;" : "=r"(o) : "l"(p), "r"(v) : "memory"); return o; }
DEV void nsleep(uint32_t ns) { asm volatile("nanosleep.u32 %0;" :: "r"(ns) : "memory"); }

#define ITS_SLEEPS {0, 8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096}
constexpr int kSleeps[] = ITS_SLEEPS;
__constant__ int kSleepsD[] = ITS_SLEEPS;
constexpr int kNumSleeps = sizeof(kSleeps) / sizeof(kSleeps[0]);
constexpr int kSleepReps = 32;

// out[i * kSleepReps + r]: cycles of one __nanosleep(kSleeps[i]) (lane 0)
__global__ void sleep_kernel(uint64_t* out) {
    for (int i = 0; i < kNumSleeps; i++) {
#pragma unroll 1
        for (int r = 0; r < kSleepReps; r++) {
            const uint64_t t0 = clk();
            nsleep(kSleepsD[i]);
            const uint64_t t1 = clk();
            if (lane_id() == 0) out[i * kSleepReps + r] = t1 - t0;
        }
    }
}

// flags[32] (lane 0 clears 1..31), head: a word lane 0 loads before each exchange (as move_tail
// loads the queue head); t[lane]: exit time, t[32 + k]: lane 0's time after clearing flag k.
__global__ void release_kernel(uint32_t* flags, const uint32_t* head, int sleep, uint64_t max_spin, uint64_t* t) {
    const uint32_t lane = lane_id();
    st_rlx(flags + lane, 1);
    __syncwarp();
    const uint64_t t0 = clk();
    if (lane == 0) {
        uint32_t dep = 0;
#pragma unroll 1
        for (uint32_t k = 1; k < 32; k++) {
            dep = ld_rlx(head + (dep & 1));   // head[0] == 0: a dependent load, then the exchange
            exch_rlx(flags + k + (dep & 1), 0);
            t[32 + k] = clk() - t0;
        }
        t[0] = clk() - t0;
    } else {
        uint32_t ns = 8;
        uint64_t n = 0;
        while (ld_rlx(flags + lane) != 0 && ++n < max_spin) {
            if (sleep) {
                nsleep(ns);
                if (ns < 256) ns *= 2;
            }
        }
        t[lane] = (n >= max_spin) ? ~0ull : clk() - t0;
    }
}

// Warp 1 waits `delay` cycles, then posts cqe[0..31]; each lane of warp 0 scans cqe from 0 to its own
// word (stops at the first unposted one, then backs off), then runs `k` dependent atomics on its own
// word, each after a fence.acq_rel.gpu with `fence`. t[lane]: detection, t[32 + lane]: end of the atomics.
__global__ void scan_kernel(uint32_t* cqe, uint32_t* words, uint64_t delay, int k, int fence, uint64_t* t) {
    const uint32_t lane = lane_id();
    __shared__ uint64_t t0_s;
    if (threadIdx.x == 0) t0_s = clk();
    __syncthreads();
    const uint64_t t0 = t0_s;
    if (threadIdx.x >= 32) {
        while (clk() - t0 < delay) {
        }
        st_rlx(cqe + lane, 1);
        return;
    }
    uint32_t ns = 8;
    bool found = false;
    while (!found) {
#pragma unroll 1
        for (uint32_t i = 0; i < 32; i++) {
            const uint32_t v = ld_vol(cqe + i);
            if (i == lane && v) { found = true; break; }
            if (!v) break;
        }
        if (!found) {
            nsleep(ns);
            if (ns < 256) ns *= 2;
        }
    }
    t[lane] = clk() - t0;
    uint32_t dep = 0;
#pragma unroll 1
    for (int j = 0; j < k; j++) {
        if (fence) asm volatile("fence.acq_rel.gpu;" ::: "memory");  // BaM's acq_rel atomics: MEMBAR first
        dep = add_rlx(words + lane * 32 + (dep & 1), 1);
    }
    t[32 + lane] = clk() - t0 + (dep & 0);
}

// Lanes 0-15 chase a ring of 8-byte words with L2 loads (ld.cg); lanes 16-31 chase another ring
// (mode 0) or sleep 256 ns per step (mode 1), or lanes 16-31 return at once (mode 2: one path alone).
// t[lane]: end of its path.
__global__ void chains_kernel(const uint64_t* ring_a, const uint64_t* ring_b, uint32_t n, int mode, uint64_t* t,
                              uint64_t* sink) {
    const uint32_t lane = lane_id();
    const uint64_t t0 = clk();
    uint64_t idx = lane & 15;
    if (lane < 16) {
#pragma unroll 1
        for (uint32_t i = 0; i < n; i++) idx = ld_cg64(ring_a + idx);
    } else if (mode == 0) {
#pragma unroll 1
        for (uint32_t i = 0; i < n; i++) idx = ld_cg64(ring_b + idx);
    } else if (mode == 2) {
        idx = 0;
    } else {
#pragma unroll 1
        for (uint32_t i = 0; i < n; i++) nsleep(256);
    }
    t[lane] = clk() - t0;
    sink[lane] = idx;
}

// The merge of two sorted lists per lane (jaccard's intersection): breaks out of its divergent
// branches. t[lane]: matches; act[0]: loop-head arrivals summed over lanes, act[1]: iterations seen
// by lane 0 with the lanes active there, act[2]: lane 0's iterations.
__global__ void merge_kernel(const uint32_t* a, const uint32_t* b, uint32_t n, unsigned long long* act, uint64_t* t) {
    const uint32_t lane = lane_id();
    const uint32_t* pa = a + lane * n;
    const uint32_t* pb = b + lane * n;
    uint32_t i = 0, j = 0, c = 0;
    while (i < n && j < n) {
        const unsigned m = __activemask();
        if (lane == __ffs(m) - 1) {
            atomicAdd(act, (unsigned long long)__popc(m));
            atomicAdd(act + 1, 1ull);
        }
        const uint32_t x = pa[i], y = pb[j];
        if (x < y) {
            i++;
        } else if (x > y) {
            j++;
        } else {
            c++;
            if (c > n / 2) break;  // the early exit that makes the loop exit the branches' post-dominator
            i++;
            j++;
        }
    }
    t[lane] = c;
}

// Warp-synchronous instructions whose lanes name different member masks, as BaM's coalesce_page does
// (__shfl_sync and __any_sync over eq_mask, the lanes on one page): the warp in `groups` groups of 32 / groups
// lanes, each group with its own mask (match = 1: the masks from __match_any_sync, as BaM computes them); per
// round a shuffle, a vote and, with atom = 1, an atomic and a fence by each group's first lane. t[0]: lane 0's
// cycles for `iters` rounds.
__global__ void masks_kernel(uint32_t groups, uint32_t iters, int match, int atom, unsigned long long* ctr,
                             uint64_t* t) {
    const uint32_t lane = lane_id();
    const uint32_t size = 32 / groups, first = lane / size * size;
    unsigned mask = size == 32 ? 0xffffffffu : ((1u << size) - 1u) << first;
    if (match) mask = __match_any_sync(0xffffffffu, first);
    uint64_t v = lane, acc = 0;
    __syncwarp();
    const uint64_t c0 = clk();
    for (uint32_t i = 0; i < iters; i++) {
        v = __shfl_sync(mask, v + i, first);
        acc += __any_sync(mask, (v & 1) != 0);
        if (atom && lane == first) {
            atomicAdd(ctr + 1 + first, 1ull);
            __threadfence();
        }
    }
    __syncwarp();
    const uint64_t c1 = clk();
    if (lane == 0) t[0] = c1 - c0;
    if (acc == 12345678u) ctr[0] = v;  // keeps the loop live
}

#define CK(x)                                                                                \
    do {                                                                                     \
        cudaError_t e_ = (x);                                                                \
        if (e_ != cudaSuccess) {                                                             \
            std::fprintf(stderr, "%s:%d %s\n", __FILE__, __LINE__, cudaGetErrorString(e_)); \
            std::exit(1);                                                                    \
        }                                                                                    \
    } while (0)

static void print_lanes(const char* head, const std::vector<uint64_t>& v, size_t from, size_t n) {
    std::printf("%s lanes=", head);
    for (size_t i = 0; i < n; i++) {
        const uint64_t x = v[from + i];
        if (x == ~0ull) std::printf("%sx", i ? "," : "");
        else std::printf("%s%llu", i ? "," : "", (unsigned long long)x);
    }
    std::printf("\n");
}

static bool want(const char* filter, const char* test) { return !filter || std::strstr(test, filter); }

int main(int argc, char** argv) {
    const char* filter = argc > 1 ? argv[1] : nullptr;
    uint64_t* d_t = nullptr;
    CK(cudaMalloc(&d_t, 4096 * sizeof(uint64_t)));
    std::vector<uint64_t> h(4096);
    char head[256];

    if (want(filter, "sleep")) {
        for (int threads : {1, 32}) {
            sleep_kernel<<<1, threads>>>(d_t);
            CK(cudaDeviceSynchronize());
            CK(cudaMemcpy(h.data(), d_t, kNumSleeps * kSleepReps * sizeof(uint64_t), cudaMemcpyDeviceToHost));
            for (int i = 0; i < kNumSleeps; i++) {
                std::vector<uint64_t> s(h.begin() + i * kSleepReps + 1, h.begin() + (i + 1) * kSleepReps);  // first rep warms
                std::sort(s.begin(), s.end());
                std::printf("ITS sleep threads=%d ns=%d min=%llu med=%llu max=%llu\n", threads, kSleeps[i],
                            (unsigned long long)s.front(), (unsigned long long)s[s.size() / 2],
                            (unsigned long long)s.back());
            }
        }
    }

    if (want(filter, "release")) {
        uint32_t *flags = nullptr, *headw = nullptr;
        CK(cudaMalloc(&flags, 64 * sizeof(uint32_t)));
        CK(cudaMalloc(&headw, 64 * sizeof(uint32_t)));
        CK(cudaMemset(headw, 0, 64 * sizeof(uint32_t)));
        for (int sleep : {1, 0}) {
            for (int rep = 0; rep < 3; rep++) {
                CK(cudaMemset(d_t, 0, 64 * sizeof(uint64_t)));
                release_kernel<<<1, 32>>>(flags, headw, sleep, 1ull << 22, d_t);
                CK(cudaDeviceSynchronize());
                CK(cudaMemcpy(h.data(), d_t, 64 * sizeof(uint64_t), cudaMemcpyDeviceToHost));
                std::snprintf(head, sizeof head, "ITS release mode=%s rep=%d", sleep ? "sleep" : "spin", rep);
                print_lanes(head, h, 0, 32);
                std::snprintf(head, sizeof head, "ITS release_lane0 mode=%s rep=%d", sleep ? "sleep" : "spin", rep);
                print_lanes(head, h, 33, 31);
            }
        }
        CK(cudaFree(flags));
        CK(cudaFree(headw));
    }

    if (want(filter, "scan")) {
        uint32_t *cqe = nullptr, *words = nullptr;
        CK(cudaMalloc(&cqe, 32 * sizeof(uint32_t)));
        CK(cudaMalloc(&words, 32 * 32 * sizeof(uint32_t)));
        for (int fence : {0, 1}) {
            for (int k : {0, 4, 8}) {
                if (fence && !k) continue;
                for (int rep = 0; rep < 3; rep++) {
                    CK(cudaMemset(cqe, 0, 32 * sizeof(uint32_t)));
                    CK(cudaMemset(d_t, 0, 64 * sizeof(uint64_t)));
                    scan_kernel<<<1, 64>>>(cqe, words, 20000, k, fence, d_t);
                    CK(cudaDeviceSynchronize());
                    CK(cudaMemcpy(h.data(), d_t, 64 * sizeof(uint64_t), cudaMemcpyDeviceToHost));
                    std::snprintf(head, sizeof head, "ITS scan_seen work=%s k=%d rep=%d", fence ? "fence_atom" : "atom", k, rep);
                    print_lanes(head, h, 0, 32);
                    std::snprintf(head, sizeof head, "ITS scan_done work=%s k=%d rep=%d", fence ? "fence_atom" : "atom", k, rep);
                    print_lanes(head, h, 32, 32);
                }
            }
        }
        CK(cudaFree(cqe));
        CK(cudaFree(words));
    }

    if (want(filter, "chains")) {
        const uint32_t ring = 1 << 16;  // 512 KiB per ring: L2-resident, not L1
        std::vector<uint64_t> r(ring);
        for (uint32_t i = 0; i < ring; i++) r[i] = (i + 4099) % ring;  // stride 4099 words: a new line each step
        uint64_t *ra = nullptr, *rb = nullptr;
        CK(cudaMalloc(&ra, ring * sizeof(uint64_t)));
        CK(cudaMalloc(&rb, ring * sizeof(uint64_t)));
        CK(cudaMemcpy(ra, r.data(), ring * sizeof(uint64_t), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(rb, r.data(), ring * sizeof(uint64_t), cudaMemcpyHostToDevice));
        const char* modes[] = {"load", "sleep", "alone"};
        for (int mode : {2, 0, 1}) {
            for (int rep = 0; rep < 3; rep++) {
                chains_kernel<<<1, 32>>>(ra, rb, 256, mode, d_t, d_t + 2048);
                CK(cudaDeviceSynchronize());
                CK(cudaMemcpy(h.data(), d_t, 32 * sizeof(uint64_t), cudaMemcpyDeviceToHost));
                std::snprintf(head, sizeof head, "ITS chains mode=%s n=256 rep=%d", modes[mode], rep);
                print_lanes(head, h, 0, 32);
            }
        }
        CK(cudaFree(ra));
        CK(cudaFree(rb));
    }

    if (want(filter, "merge")) {
        const uint32_t n = 256;
        std::vector<uint32_t> a(32 * n), b(32 * n);
        uint32_t s = 12345;
        auto rnd = [&]() { s = s * 1103515245u + 12345u; return (s >> 8) & 0xffff; };
        for (uint32_t l = 0; l < 32; l++) {
            uint32_t x = 0, y = 0;
            for (uint32_t i = 0; i < n; i++) {
                x += 1 + rnd() % 4;
                y += 1 + rnd() % 4;
                a[l * n + i] = x;
                b[l * n + i] = y;
            }
        }
        uint32_t *da = nullptr, *db = nullptr;
        unsigned long long* act = nullptr;
        CK(cudaMalloc(&da, a.size() * sizeof(uint32_t)));
        CK(cudaMalloc(&db, b.size() * sizeof(uint32_t)));
        CK(cudaMalloc(&act, 4 * sizeof(unsigned long long)));
        CK(cudaMemcpy(da, a.data(), a.size() * sizeof(uint32_t), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(db, b.data(), b.size() * sizeof(uint32_t), cudaMemcpyHostToDevice));
        CK(cudaMemset(act, 0, 4 * sizeof(unsigned long long)));
        merge_kernel<<<1, 32>>>(da, db, n, act, d_t);
        CK(cudaDeviceSynchronize());
        unsigned long long ha[4];
        CK(cudaMemcpy(ha, act, sizeof ha, cudaMemcpyDeviceToHost));
        std::printf("ITS merge n=%u loop_heads=%llu active_lanes_sum=%llu active_per_head=%.2f\n", n, ha[1], ha[0],
                    ha[1] ? (double)ha[0] / ha[1] : 0.0);
        CK(cudaFree(da));
        CK(cudaFree(db));
        CK(cudaFree(act));
    }
    if (want(filter, "masks")) {
        unsigned long long* ctr = nullptr;
        CK(cudaMalloc(&ctr, 64 * sizeof(unsigned long long)));
        CK(cudaMemset(ctr, 0, 64 * sizeof(unsigned long long)));
        const uint32_t iters = 256;
        for (int atom = 0; atom < 2; atom++)
            for (int match = 0; match < 2; match++)
                for (uint32_t groups = 1; groups <= 32; groups *= 2) {
                    masks_kernel<<<1, 32>>>(groups, 4, match, atom, ctr, d_t);  // warm-up
                    masks_kernel<<<1, 32>>>(groups, iters, match, atom, ctr, d_t);
                    CK(cudaDeviceSynchronize());
                    uint64_t c = 0;
                    CK(cudaMemcpy(&c, d_t, sizeof c, cudaMemcpyDeviceToHost));
                    std::printf("ITS masks groups=%u match=%d atom=%d cycles=%llu per_round=%.1f\n", groups, match,
                                atom, (unsigned long long)c, (double)c / iters);
                }
        CK(cudaFree(ctr));
    }
    CK(cudaFree(d_t));
    return 0;
}
