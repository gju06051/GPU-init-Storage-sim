// page_probe: the GPU page size an allocation method gives (--test=page), and
// the reach of each TLB level at that page size (--test=reach), read from
// the latency of a one-thread pointer chase.
//
// One thread on one SM (--sm) chases a cycle of lines with ld.global.cg, which
// bypasses the L1 data cache: every access is translated and served by the
// L2. On GA102 an L1 TLB miss that hits the GPC TLB costs ~10 SM cycles, the
// shared TLB ~100, a page walk ~400 (the TLB microbenchmarks of the
// simulator's address-translation work, docs/address_translation/hw_ubench.md).
//
// --test=page. Layouts of 16 and 32 lines:
//   s64k  lines 64 KiB apart inside one 2 MiB block
//   s2m   lines 2 MiB apart, one per block (the control: n translations)
//   s4k   lines 4 KiB apart inside one 128 KiB region
// delta(layout) = cycles per access with 32 lines minus with 16. A layout
// whose 32 lines need more than 16 translations pays the L1 miss on every
// access:
//   2 MiB pages: s64k 1 translation, s4k 1;
//   64 KiB pages: s64k 32, s4k 2;
//   4 KiB pages: s64k 32, s4k 32.
//
// --test=reach. A TLB entry covers an aligned range of 16 pages (1 MiB with
// 64 KiB pages, 32 MiB with 2 MiB pages). Layouts:
//   range  one line in each of n ranges: n translations, each in its own
//          entry. The cycles per access step up when n exceeds a level's
//          entries: L1, then the GPC TLB, then the shared TLB (walks).
//   pages  all 16 pages of each of n ranges (16 n lines, n <= 1536), visited
//          range by range: if a walk or fill installs the whole range, only a
//          range's first page misses a level that the range layout misses on
//          every access.
// The lines stay L2-resident (n lines of 128 B, their offsets inside a page
// spread over the page), so the steps are translation only.
//
// Allocation methods (--alloc):
//   2m       cudaMalloc (bam_emu::device_malloc with 2 MiB pages)
//   64k      managed memory with a preferred-location advice per 1 MiB
//            (bam_emu::device_malloc with 64 KiB pages)
//   managed  managed memory, one advice for the whole range, prefetched: the
//            same memory without the split (page test only)
#include "emu_ssd.cuh"
#include "gpu_pages.h"
#include "provenance.h"
#include "ubench_common.h"

#include <algorithm>
#include <sstream>
#include <vector>

namespace {

__global__ void link_kernel(const uint64_t* lines, uint32_t n) {
    for (uint32_t k = 0; k < n; k++) *(uint64_t*)lines[k] = lines[(k + 1) % n];
}

__device__ __forceinline__ uint64_t ld_cg(uint64_t a) {
    uint64_t v;
    asm volatile("ld.global.cg.u64 %0, [%1];" : "=l"(v) : "l"(a) : "memory");
    return v;
}

// Launched with several one-thread blocks per SM; the first block on SM `sm`
// chases, the others exit. out[0] cycles over rounds * n dependent loads,
// out[1] the chain's end (kept live), out[2] the SM, out[3] the winner flag.
__global__ void chase_kernel(uint64_t start, uint32_t n, uint32_t rounds, uint32_t sm,
                             unsigned long long* out) {
    uint32_t my_sm;
    asm volatile("mov.u32 %0, %%smid;" : "=r"(my_sm));
    if (my_sm != sm || atomicCAS(&out[3], 0ull, 1ull) != 0ull) return;
    uint64_t p = start;
    for (uint32_t k = 0; k < 2 * n; k++) p = ld_cg(p);  // warm the TLBs and the L2
    const long long t0 = clock64();
    for (uint64_t k = 0; k < (uint64_t)rounds * n; k++) p = ld_cg(p);
    const long long t1 = clock64();
    out[0] = (unsigned long long)(t1 - t0);
    out[1] = p;
    out[2] = my_sm;
}

struct Chaser {
    uint64_t* d_lines = nullptr;
    unsigned long long* d_out = nullptr;
    uint32_t cap = 0, sm = 0, grid = 0;

    Chaser(uint32_t max_lines, uint32_t sm_, uint32_t n_sms) : cap(max_lines), sm(sm_), grid(n_sms * 8) {
        UB_CHECK(cudaMalloc(&d_lines, cap * sizeof(uint64_t)));
        UB_CHECK(cudaMalloc(&d_out, 4 * sizeof(unsigned long long)));
    }
    ~Chaser() {
        cudaFree(d_lines);
        cudaFree(d_out);
    }
    // Cycles per access over `rounds` passes through the lines at base + offs.
    double run(uint8_t* base, const std::vector<uint64_t>& offs, uint32_t rounds) {
        const uint32_t n = (uint32_t)offs.size();
        if (n > cap) throw std::runtime_error("page_probe: too many lines");
        std::vector<uint64_t> lines(n);
        for (uint32_t k = 0; k < n; k++) lines[k] = (uint64_t)(base + offs[k]);
        UB_CHECK(cudaMemcpy(d_lines, lines.data(), n * sizeof(uint64_t), cudaMemcpyHostToDevice));
        link_kernel<<<1, 1>>>(d_lines, n);
        UB_CHECK(cudaGetLastError());
        UB_CHECK(cudaMemset(d_out, 0, 4 * sizeof(unsigned long long)));
        chase_kernel<<<grid, 1>>>(lines[0], n, rounds, sm, d_out);
        UB_CHECK(cudaGetLastError());
        unsigned long long out[4];
        UB_CHECK(cudaMemcpy(out, d_out, sizeof(out), cudaMemcpyDeviceToHost));
        if (!out[3] || out[2] != sm) throw std::runtime_error("page_probe: no block ran on SM " + std::to_string(sm));
        return (double)out[0] / ((double)rounds * n);
    }
};

void* allocate(const std::string& method, size_t bytes, int device) {
    void* p = nullptr;
    if (method == "managed") {
        UB_CHECK(cudaMallocManaged(&p, bytes));
        UB_CHECK(cudaMemAdvise(p, bytes, cudaMemAdviseSetPreferredLocation, device));
        UB_CHECK(cudaMemPrefetchAsync(p, bytes, device, 0));
        UB_CHECK(cudaDeviceSynchronize());
        return p;
    }
    bam_emu::GpuPages pages;
    if (!bam_emu::parse_gpu_pages(method, pages)) throw std::runtime_error("--alloc: unknown method " + method);
    bam_emu::gpu_pages() = pages;
    UB_CHECK(bam_emu::device_malloc(&p, bytes, device));
    UB_CHECK(cudaMemset(p, 0, bytes));
    UB_CHECK(cudaDeviceSynchronize());
    return p;
}

double median(std::vector<double> v) {
    std::sort(v.begin(), v.end());
    return v[v.size() / 2];
}

constexpr uint64_t K4 = 4ull << 10, K64 = 64ull << 10, M2 = 2ull << 20;

// --test=page: the page size from three layouts of 16 and 32 lines.
void page_test(ub::Json& r, uint8_t* p, uint64_t bytes, uint32_t reps, uint32_t rounds, Chaser& ch) {
    const uint64_t span = 8 * M2 + (uint64_t)reps * 40 * M2;  // the s2m layout's last line
    if (bytes < span + 34 * M2)
        throw std::runtime_error("--mib too small for --reps (needs " + std::to_string((span + 34 * M2) >> 20) + ")");
    // 2 MiB-aligned blocks well inside the allocation, 40 blocks apart per repetition.
    const uint64_t first = ((uint64_t)p + 8 * M2 + M2 - 1) / M2 * M2 - (uint64_t)p;
    struct Layout {
        const char* name;
        uint64_t stride;
    };
    const Layout layouts[] = {{"s64k", K64}, {"s2m", M2}, {"s4k", K4}};
    ub::Json cyc;
    double med[3][2] = {};
    for (int li = 0; li < 3; li++) {
        for (int ni = 0; ni < 2; ni++) {
            const uint32_t n = ni ? 32 : 16;
            std::vector<double> v;
            for (uint32_t rep = 0; rep < reps; rep++) {
                const uint64_t blk = first + (uint64_t)rep * 40 * M2;
                std::vector<uint64_t> offs(n);
                for (uint32_t k = 0; k < n; k++)  // s2m keeps s64k's offsets inside each block
                    offs[k] = layouts[li].stride == M2 ? blk + (uint64_t)k * M2 + (k * K64) % M2
                                                       : blk + (uint64_t)k * layouts[li].stride;
                v.push_back(ch.run(p, offs, rounds));
            }
            med[li][ni] = median(v);
            cyc.kv(std::string(layouts[li].name) + "_n" + std::to_string(n), med[li][ni]);
        }
    }
    const double d64k = med[0][1] - med[0][0], d2m = med[1][1] - med[1][0], d4k = med[2][1] - med[2][0];
    // The control (s2m) shows what one L1 TLB miss per access costs.
    const char* page = d2m < 5 ? "unknown" : d4k > d2m / 2 ? "4k" : d64k > d2m / 2 ? "64k" : "2m";
    r.kv("reps", reps)
        .kv("rounds", rounds)
        .raw("cycles_per_access", cyc.str())
        .kv("delta_s64k", d64k)
        .kv("delta_s2m", d2m)
        .kv("delta_s4k", d4k)
        .kv("page_size", page);
}

// --test=reach: cycles per access against the number of ranges touched.
void reach_test(ub::Json& r, uint8_t* p, uint64_t bytes, uint64_t page_bytes, const std::vector<uint32_t>& ns,
                const std::string& layout, uint32_t reps, uint64_t accesses, Chaser& ch) {
    const uint64_t range = 16 * page_bytes;
    const uint64_t first = ((uint64_t)p + range - 1) / range * range - (uint64_t)p;  // range-aligned
    const uint64_t n_ranges = (bytes - first) / range;
    const bool pages = layout == "pages";
    std::string ns_json = "[", cyc_json = "[", ranges_json = "[";
    for (uint32_t n : ns) {
        const uint64_t ranges = pages ? (n + 15) / 16 : n;
        if (ranges + reps > n_ranges) continue;  // does not fit this allocation
        const uint32_t rounds = (uint32_t)std::max<uint64_t>(2, accesses / n);
        std::vector<double> v;
        for (uint32_t rep = 0; rep < reps; rep++) {  // each repetition starts one range later
            std::vector<uint64_t> offs(n);
            for (uint32_t k = 0; k < n; k++) {
                const uint64_t rg = pages ? k / 16 : k, pg = pages ? k % 16 : 0;
                // Spread the lines over the page, so that they do not share L2 sets.
                const uint64_t in_page = ((uint64_t)k * 37 % (page_bytes / 128)) * 128;
                offs[k] = first + (rg + rep) * range + pg * page_bytes + in_page;
            }
            v.push_back(ch.run(p, offs, rounds));
        }
        char buf[64];
        std::snprintf(buf, sizeof buf, "%.2f", median(v));
        const bool first_n = ns_json.size() == 1;
        ns_json += (first_n ? "" : ",") + std::to_string(n);
        ranges_json += (first_n ? "" : ",") + std::to_string(ranges);
        cyc_json += std::string(first_n ? "" : ",") + buf;
    }
    r.kv("layout", layout)
        .kv("page_bytes", page_bytes)
        .kv("range_bytes", range)
        .kv("reps", reps)
        .kv("accesses_per_point", accesses)
        .raw("lines", ns_json + "]")
        .raw("ranges", ranges_json + "]")
        .raw("cycles_per_access", cyc_json + "]");
}

std::vector<uint32_t> parse_list(const std::string& s) {
    std::vector<uint32_t> v;
    std::stringstream ss(s);
    std::string item;
    while (std::getline(ss, item, ','))
        if (!item.empty()) v.push_back((uint32_t)std::stoul(item));
    return v;
}

}  // namespace

int run_all(int argc, char** argv) {
    emu::require_eager_loading();
    ub::Args args(argc, argv);
    const int device = (int)args.u64("device", 0, "CUDA device");
    const std::string test = args.choice("test", {"page", "reach"}, "page size, or TLB reach at a page size");
    const std::string allocs = args.str("alloc", test == "page" ? "2m,64k,managed" : "64k,2m",
                                        "allocation methods: 2m|64k|managed");
    const uint64_t mib = args.u64("mib", test == "page" ? 1024 : 12288, "allocation size (MiB)");
    const uint32_t reps = (uint32_t)args.u64("reps", test == "page" ? 7 : 3, "repetitions, each on other lines");
    const uint32_t rounds = (uint32_t)args.u64("rounds", 64, "page test: timed cycles through the lines");
    const std::string layouts = args.str("layouts", "range,pages", "reach test: range|pages");
    const std::string ns_s = args.str(
        "lines",
        "8,16,17,24,32,64,128,256,512,768,896,1024,1152,1280,1536,1792,2048,2304,2560,3072,3584,4096,5120,6144,8192,"
        "10240,12288",
        "reach test: numbers of ranges touched (range layout: one line each; pages layout: 16 lines each, up to "
        "1536 ranges so that the lines stay L2-resident)");
    const uint64_t accesses = args.u64("accesses", 1u << 19, "reach test: timed accesses per point");
    const uint32_t sm = (uint32_t)args.u64("sm", 0, "SM that runs the chase");
    const std::string out = args.str("out", "", "append JSON records to this file");
    const std::string label = args.str("label", "", "free-form label");
    args.finish("page_probe", "GPU page size and TLB reach of an allocation method, from pointer-chase latency");
    if (reps == 0 || rounds == 0 || accesses == 0) throw std::runtime_error("--reps, --rounds and --accesses must be >= 1");

    UB_CHECK(cudaSetDevice(device));
    UB_CHECK(cudaFree(0));
    cudaDeviceProp prop;
    UB_CHECK(cudaGetDeviceProperties(&prop, device));
    if ((int)sm >= prop.multiProcessorCount) throw std::runtime_error("--sm beyond the GPU's SMs");
    const std::string dev_json = ub::device_json(device);
    const std::vector<uint32_t> ns = parse_list(ns_s);
    constexpr uint32_t kMaxPagesRanges = 1536;  // 24,576 lines of 128 B: 3 MiB of the L2
    uint32_t max_n = 16 * kMaxPagesRanges;
    for (uint32_t n : ns) max_n = std::max(max_n, n);
    Chaser ch(max_n, sm, (uint32_t)prop.multiProcessorCount);

    std::stringstream ss(allocs);
    std::string method;
    while (std::getline(ss, method, ',')) {
        if (method.empty()) continue;
        if (test == "reach" && method == "managed") throw std::runtime_error("--test=reach takes --alloc=2m|64k");
        const uint64_t bytes = mib << 20;
        uint8_t* p = (uint8_t*)allocate(method, bytes, device);
        std::vector<std::string> todo{test};
        if (test == "reach") {
            todo.clear();
            std::stringstream ls(layouts);
            std::string l;
            while (std::getline(ls, l, ','))
                if (!l.empty()) {
                    if (l != "range" && l != "pages") throw std::runtime_error("--layouts: range|pages");
                    todo.push_back(l);
                }
        }
        for (const std::string& what : todo) {
            ub::Json r;
            r.kv("bench", "page_probe")
                .kv("label", label)
                .kv("git", GPU_UBENCH_GIT_REV)
                .raw("device", dev_json)
                .kv("test", test)
                .kv("alloc", method)
                .kv("bytes", bytes)
                .kv("sm", sm);
            if (test == "page") {
                page_test(r, p, bytes, reps, rounds, ch);
            } else {
                std::vector<uint32_t> use;  // lines
                for (uint32_t n : ns) {
                    if (what == "range") use.push_back(n);
                    else if (n <= kMaxPagesRanges) use.push_back(16 * n);
                }
                reach_test(r, p, bytes, method == "64k" ? K64 : M2, use, what, reps, accesses, ch);
            }
            r.raw("cmdline", args.cmdline_json()).raw("env", ub::env_json());
            ub::emit(r.str(), out);
        }
        UB_CHECK(cudaFree(p));
    }
    return 0;
}

int main(int argc, char** argv) { return ub::guarded_main("page_probe", [&] { return run_all(argc, argv); }); }
