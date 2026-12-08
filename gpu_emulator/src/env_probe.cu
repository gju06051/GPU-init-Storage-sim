// env_probe: properties of the GPU that the other benchmarks rely on.
//
//   globaltimer   update granularity of %globaltimer (all cross-SM timestamps
//                 in this suite use it) and SM cycles per ns
//   stalls        longest gap between consecutive %globaltimer reads of a
//                 spinning warp on every SM: time slicing with other contexts
//                 or preemption shows up here and corrupts latency results
//   nanosleep     actual duration of __nanosleep(n) for BaM's backoff range
//   exclusivity   whether a CTA holding the whole shared memory keeps other
//                 CTAs off its SM, the emulator's placement assumption
//   eager         whether CUDA module loading is eager (required)
#include "emu_ssd.cuh"
#include "provenance.h"
#include "ubench_common.h"

#include <algorithm>
#include <vector>

namespace {

using emu::globaltimer_ns;
using emu::smid;

// Smallest non-zero step of %globaltimer and cycles per ns over `ns` ns.
__global__ void timer_kernel(uint64_t ns, unsigned long long* out) {
    uint64_t t_prev = globaltimer_ns(), t0 = t_prev, min_step = ~0ull, steps = 0;
    const long long c0 = clock64();
    for (;;) {
        const uint64_t t = globaltimer_ns();
        if (t != t_prev) {
            if (t - t_prev < min_step) min_step = t - t_prev;
            ++steps;
            t_prev = t;
        }
        if (t - t0 >= ns) break;
    }
    const long long c1 = clock64();
    out[0] = min_step;
    out[1] = steps;
    out[2] = t_prev - t0;
    out[3] = (unsigned long long)(c1 - c0);
}

// One warp per SM (grid = #SMs, big CTAs so they spread), spinning for `ns`.
__global__ void stall_kernel(uint64_t ns, unsigned long long* max_gap, uint32_t* smid_of) {
    if (threadIdx.x != 0) return;
    const uint64_t t0 = globaltimer_ns();
    uint64_t prev = t0, gap = 0;
    for (;;) {
        const uint64_t t = globaltimer_ns();
        if (t - prev > gap) gap = t - prev;
        prev = t;
        if (t - t0 >= ns) break;
    }
    max_gap[blockIdx.x] = gap;
    smid_of[blockIdx.x] = smid();
}

__global__ void nanosleep_kernel(uint32_t req, int reps, unsigned long long* out) {
    unsigned long long mn = ~0ull, mx = 0, sum = 0;
    for (int i = 0; i < reps; i++) {
        const long long c0 = clock64();
        __nanosleep(req);
        const long long c1 = clock64();
        const unsigned long long d = (unsigned long long)(c1 - c0);
        mn = d < mn ? d : mn;
        mx = d > mx ? d : mx;
        sum += d;
    }
    out[0] = mn;
    out[1] = sum / reps;
    out[2] = mx;
}

__global__ void hog_kernel(volatile unsigned int* stop, uint32_t* smid_of, unsigned int* started) {
    extern __shared__ unsigned char smem[];
    if (threadIdx.x == 0) {
        smem[0] = 1;
        smid_of[blockIdx.x] = smid();
        atomicAdd_system(started, 1u);
        while (*stop == 0) __nanosleep(1000);
    }
}

__global__ void tenant_kernel(uint32_t* sm_mask) {
    if (threadIdx.x == 0) {
        const uint32_t s = smid();
        atomicOr(&sm_mask[s >> 5], 1u << (s & 31));
    }
    const long long c0 = clock64();
    while (clock64() - c0 < 20000) {
    }
}

__global__ void stop_hog(unsigned int* stop) { *(volatile unsigned int*)stop = 1; }

int run(int argc, char** argv) {
    emu::require_eager_loading();
    ub::Args args(argc, argv);
    const int device = (int)args.u64("device", 0, "CUDA device");
    const double stall_ms = args.f64("stall-ms", 500, "spin time per SM for the stall probe (ms)");
    const uint32_t hogs = (uint32_t)args.u64("hogs", 4, "max-smem CTAs in the exclusivity probe");
    const std::string out = args.str("out", "", "append the JSON record to this file");
    const std::string label = args.str("label", "", "free-form label");
    args.finish("env_probe", "timer, stall, nanosleep and SM-exclusivity probes");

    UB_CHECK(cudaSetDevice(device));
    cudaDeviceProp prop;
    UB_CHECK(cudaGetDeviceProperties(&prop, device));
    const int sms = prop.multiProcessorCount;
    if (hogs < 1 || (int)hogs >= sms) throw std::runtime_error("--hogs must be 1.." + std::to_string(sms - 1));
    if (stall_ms <= 0) throw std::runtime_error("--stall-ms must be positive");
    unsigned long long* d_out = nullptr;
    UB_CHECK(cudaMalloc(&d_out, 64 * sizeof(unsigned long long)));

    // globaltimer granularity and SM clock
    timer_kernel<<<1, 1>>>(20000000ull, d_out);
    UB_CHECK(cudaDeviceSynchronize());
    unsigned long long tm[4];
    UB_CHECK(cudaMemcpy(tm, d_out, sizeof(tm), cudaMemcpyDeviceToHost));
    const double cycles_per_ns = (double)tm[3] / (double)tm[2];

    // stalls
    std::vector<unsigned long long> gaps(sms);
    std::vector<uint32_t> gap_sm(sms);
    unsigned long long* d_gaps = nullptr;
    uint32_t* d_gap_sm = nullptr;
    UB_CHECK(cudaMalloc(&d_gaps, sms * sizeof(unsigned long long)));
    UB_CHECK(cudaMalloc(&d_gap_sm, sms * sizeof(uint32_t)));
    stall_kernel<<<sms, 1024>>>((uint64_t)(stall_ms * 1e6), d_gaps, d_gap_sm);
    UB_CHECK(cudaDeviceSynchronize());
    UB_CHECK(cudaMemcpy(gaps.data(), d_gaps, sms * sizeof(unsigned long long), cudaMemcpyDeviceToHost));
    UB_CHECK(cudaMemcpy(gap_sm.data(), d_gap_sm, sms * sizeof(uint32_t), cudaMemcpyDeviceToHost));
    const unsigned long long worst_gap = *std::max_element(gaps.begin(), gaps.end());
    std::vector<unsigned long long> sorted = gaps;
    std::sort(sorted.begin(), sorted.end());

    // nanosleep
    ub::Json ns_json;
    // Requests between 1 and 32 us as well: on the RTX 3090 a sleep lasted
    // ~2^11 SM cycles for n <= 1000 ns and ~2^15 for 10 us at 1.69 and
    // 1.98 GHz alike, i.e. whole cycle counts rather than a time.
    for (uint32_t req : {0u, 8u, 32u, 128u, 256u, 1000u, 2000u, 4000u, 8000u, 10000u, 16000u, 32000u}) {
        nanosleep_kernel<<<1, 1>>>(req, 2000, d_out);
        UB_CHECK(cudaDeviceSynchronize());
        unsigned long long r[3];
        UB_CHECK(cudaMemcpy(r, d_out, sizeof(r), cudaMemcpyDeviceToHost));
        ub::Json j;
        j.kv("min_ns", r[0] / cycles_per_ns).kv("mean_ns", r[1] / cycles_per_ns).kv("max_ns", r[2] / cycles_per_ns)
            .kv("min_cycles", (uint64_t)r[0]).kv("mean_cycles", (uint64_t)r[1]).kv("max_cycles", (uint64_t)r[2]);
        ns_json.raw(std::to_string(req), j.str());
    }

    // SM exclusivity of max-shared-memory CTAs
    unsigned int* d_stop = nullptr;
    uint32_t *d_hog_sm = nullptr, *d_mask = nullptr;
    unsigned int* h_started = nullptr;
    unsigned int* d_started = nullptr;
    UB_CHECK(cudaMalloc(&d_stop, sizeof(unsigned int)));
    UB_CHECK(cudaMemset(d_stop, 0, sizeof(unsigned int)));
    UB_CHECK(cudaMalloc(&d_hog_sm, hogs * sizeof(uint32_t)));
    UB_CHECK(cudaMalloc(&d_mask, 32 * sizeof(uint32_t)));
    UB_CHECK(cudaMemset(d_mask, 0, 32 * sizeof(uint32_t)));
    UB_CHECK(cudaHostAlloc(&h_started, sizeof(unsigned int), cudaHostAllocMapped));
    *h_started = 0;
    UB_CHECK(cudaHostGetDevicePointer((void**)&d_started, h_started, 0));
    UB_CHECK(cudaFuncSetAttribute(hog_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                  (int)prop.sharedMemPerBlockOptin));
    UB_CHECK(cudaFuncSetAttribute(hog_kernel, cudaFuncAttributePreferredSharedMemoryCarveout,
                                  cudaSharedmemCarveoutMaxShared));
    cudaStream_t s_hog, s_ten;
    UB_CHECK(cudaStreamCreateWithFlags(&s_hog, cudaStreamNonBlocking));
    UB_CHECK(cudaStreamCreateWithFlags(&s_ten, cudaStreamNonBlocking));
    hog_kernel<<<hogs, 32, prop.sharedMemPerBlockOptin, s_hog>>>(d_stop, d_hog_sm, d_started);
    UB_CHECK(cudaGetLastError());
    const auto t_hog = std::chrono::steady_clock::now();
    while (*(volatile unsigned int*)h_started < hogs) {
        if (std::chrono::duration<double>(std::chrono::steady_clock::now() - t_hog).count() > 10.0) {
            std::fprintf(stderr, "env_probe: only %u of %u max-smem CTAs became resident\n",
                         *(volatile unsigned int*)h_started, hogs);
            std::fflush(nullptr);
            std::_Exit(ub::kExitTimeout);  // the resident hogs spin until stopped
        }
    }
    tenant_kernel<<<sms * 16, 128, 0, s_ten>>>(d_mask);
    stop_hog<<<1, 1, 0, s_ten>>>(d_stop);
    UB_CHECK(cudaDeviceSynchronize());
    std::vector<uint32_t> hog_sm(hogs), mask(32);
    UB_CHECK(cudaMemcpy(hog_sm.data(), d_hog_sm, hogs * sizeof(uint32_t), cudaMemcpyDeviceToHost));
    UB_CHECK(cudaMemcpy(mask.data(), d_mask, 32 * sizeof(uint32_t), cudaMemcpyDeviceToHost));
    int tenant_sms = 0, overlap = 0;
    for (uint32_t w : mask) tenant_sms += __builtin_popcount(w);
    for (uint32_t sm : hog_sm) overlap += (mask[sm >> 5] >> (sm & 31)) & 1;

    ub::Json timer;
    timer.kv("min_step_ns", (uint64_t)tm[0])
        .kv("mean_step_ns", tm[1] ? (double)tm[2] / tm[1] : 0.0)
        .kv("sm_cycles_per_ns", cycles_per_ns);
    ub::Json stalls;
    stalls.kv("spin_ms", stall_ms)
        .kv("max_gap_ns", (uint64_t)worst_gap)
        .kv("median_sm_max_gap_ns", (uint64_t)sorted[sorted.size() / 2])
        .kv("sms_with_gap_over_100us", (uint64_t)std::count_if(gaps.begin(), gaps.end(),
                                                               [](unsigned long long g) { return g > 100000; }));
    ub::Json excl;
    excl.kv("hog_ctas", hogs)
        .kv("hog_smem_bytes", (uint64_t)prop.sharedMemPerBlockOptin)
        .kv("tenant_sms", tenant_sms)
        .kv("expected_tenant_sms", sms - (int)hogs)
        .kv("overlap", overlap)
        .kv("ok", overlap == 0 && tenant_sms == sms - (int)hogs);
    ub::Json rec;
    rec.kv("bench", "env_probe")
        .kv("label", label)
        .kv("git", GPU_UBENCH_GIT_REV)
        .raw("cmdline", args.cmdline_json())
        .raw("env", ub::env_json())
        .raw("device", ub::device_json(device))
        .kv("eager_module_loading", emu::eager_loading_active())
        .raw("globaltimer", timer.str())
        .raw("stalls", stalls.str())
        .raw("nanosleep", ns_json.str())
        .raw("sm_exclusivity", excl.str());
    ub::emit(rec.str(), out);

    const bool ok = emu::eager_loading_active() && overlap == 0 && worst_gap < 100000;
    if (!ok)
        std::fprintf(stderr,
                     "env_probe: WARNING -- %s%s%s\n", emu::eager_loading_active() ? "" : "lazy module loading; ",
                     overlap ? "max-smem CTAs do not keep their SMs; " : "",
                     worst_gap >= 100000 ? "stalls over 100 us (time slicing/preemption?) -- latency results are unreliable" : "");
    return ok ? 0 : 1;
}

}  // namespace

int main(int argc, char** argv) {
    return ub::guarded_main("env_probe", [&] { return run(argc, argv); });
}
