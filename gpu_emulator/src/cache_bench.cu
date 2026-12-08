// cache_bench: BaM's GPU software page cache on a real GPU.
//
// The dataset is an array of 64-bit words on the emulated SSD (pattern data:
// word i holds i, so every value read is checked). BaM's page_cache_t,
// range_t and array_t are used unchanged; misses go through BaM's read_data()
// to the emulator. The same index stream also runs over a plain device array
// ("direct") when it fits, which isolates the cache's software cost.
// --gpu-pages=64k maps BaM's memory and the direct array with 64 KiB GPU
// pages instead of cudaMalloc's 2 MiB (bam_emu/gpu_pages.h);
// --gpu-pages-dma and --gpu-pages-buffer set BaM's createDma and createBuffer
// memory apart.
//
//   --mode=elem  each thread reads one word per index        (arr[idx])
//   --mode=row   each warp reads one row of --row bytes      (GIDS feature
//                gather: lane l reads words row*W + l + 32k)
//   --mode=probe the hit probe's shapes (benchmarks/bam/k_probe.cuh): --probe-warps
//                warps, one or 32 pages a warp access (--probe-spread), dependent
//                or independent reads (--probe-chase), over --probe-pages pages
//   --api=seq_read  array_d_t::seq_read per word (BaM's operator[])
//   --api=bam_ptr   one bam_ptr per row, as GIDS's feature gather does: the
//                   page is acquired once per page crossing. BaM's non-const
//                   bam_ptr::operator[] marks the page DIRTY even for reads,
//                   so evicting it later issues a write (row mode only).
//   --dist=seq|uniform|zipf over the items of --working-set bytes
//
// Passes: an optional warm-up pass over every item of the working set (cold
// misses), then --passes measured passes. Each measured pass reads its own
// --accesses-long segment of the index stream (--fresh-passes=1), so the
// footprint grows with the passes instead of repeating one segment; per-pass
// times and reads issued (pages loaded) are reported.
// --hit-only stops the emulator before the measured passes; it requires a
// working set that fits the cache and is resident after warm-up.
// --preload builds that warm state directly (page states VALID, slot
// translations, pattern data) without the emulator, so the measured kernels
// run alone and Nsight Compute's kernel replay can profile them.
// --profile-range=passes makes every measured BaM pass a cudaProfilerStart/
// Stop range (only without a running emulator: --preload or --hit-only);
// --profile-range=run brackets everything from the emulator's start (or the
// preload) to its end, which Nsight Compute's app-range replay can profile
// while the emulator runs. NVTX ranges mark preload, warm-up and every pass.
// Every kernel also measures the SM clock it ran at (clock64 against
// %globaltimer per warp), since the clock moves between runs.
#include "page_cache.h"
#include "provenance.h"

#include "emu_cli.h"
#include "emu_ssd.cuh"
#include "gpu_pages.h"
#include "ub_profile.h"
#include "ubench_common.h"

#include <algorithm>
#include <cmath>
#include <random>
#include <vector>

namespace {

struct Counters {
    unsigned long long sum;
    unsigned long long bad;
    unsigned long long n;
    unsigned long long cycles, ns;  // per-warp clock64 and %globaltimer spans, summed
};

// Each warp's start stamps, in shared memory rather than registers: held in
// registers across the access loops they raised the BaM kernels by up to 26
// registers, and so lowered their occupancy.
__shared__ long long s_clock0[32];
__shared__ unsigned long long s_time0[32];

// Marks the SM and stamps the warp's start for finish().
__device__ __forceinline__ void start(uint32_t* sm_mask) {
    if (threadIdx.x == 0) {
        const uint32_t s = get_smid();
        atomicOr(&sm_mask[s >> 5], 1u << (s & 31));
    }
    if ((threadIdx.x & 31) == 0) {
        s_clock0[threadIdx.x >> 5] = clock64();
        s_time0[threadIdx.x >> 5] = emu::globaltimer_ns();
    }
}

__device__ __forceinline__ void finish(Counters* c, unsigned long long sum, unsigned long long bad,
                                       unsigned long long n) {
    for (int o = 16; o > 0; o >>= 1) {
        sum += __shfl_xor_sync(0xffffffffu, sum, o);
        bad += __shfl_xor_sync(0xffffffffu, bad, o);
        n += __shfl_xor_sync(0xffffffffu, n, o);
    }
    if ((threadIdx.x & 31) == 0) {
        atomicAdd(&c->sum, sum);
        atomicAdd(&c->bad, bad);
        atomicAdd(&c->n, n);
        atomicAdd(&c->cycles, (unsigned long long)(clock64() - s_clock0[threadIdx.x >> 5]));
        atomicAdd(&c->ns, emu::globaltimer_ns() - s_time0[threadIdx.x >> 5]);
    }
}

// elem mode: grid-stride over the index stream, one word per index.
template <bool kBam>
__global__ void elem_kernel(array_d_t<uint64_t>* arr, const uint64_t* direct, const uint64_t* idx, uint64_t n_idx,
                            Counters* c, uint32_t* sm_mask) {
    start(sm_mask);
    unsigned long long sum = 0, bad = 0, n = 0;
    const uint64_t stride = (uint64_t)gridDim.x * blockDim.x;
    const uint64_t n_round = (n_idx + stride - 1) / stride * stride;  // whole warps stay converged
    for (uint64_t k = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x; k < n_round; k += stride) {
        if (k < n_idx) {
            const uint64_t i = idx[k];
            const uint64_t v = kBam ? arr->seq_read(i) : direct[i];
            sum += v;
            bad += (v != i);
            ++n;
        }
    }
    finish(c, sum, bad, n);
}

// row mode: each warp reads whole rows of `row_words` words.
// kApi: 0 direct array, 1 array_d_t::seq_read, 2 bam_ptr per row.
template <int kApi>
__global__ void row_kernel(array_d_t<uint64_t>* arr, const uint64_t* direct, const uint64_t* rows, uint64_t n_rows,
                           uint64_t row_words, Counters* c, uint32_t* sm_mask) {
    start(sm_mask);
    unsigned long long sum = 0, bad = 0, n = 0;
    const uint32_t lane = threadIdx.x & 31;
    const uint64_t warp = ((uint64_t)blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const uint64_t n_warps = ((uint64_t)gridDim.x * blockDim.x) >> 5;
    for (uint64_t r = warp; r < n_rows; r += n_warps) {
        const uint64_t base = rows[r] * row_words;
        if (kApi == 2) {
            bam_ptr<uint64_t> ptr(arr);
            for (uint64_t w = lane; w < row_words; w += 32) {
                const uint64_t i = base + w;
                const uint64_t v = ptr[i];
                sum += v;
                bad += (v != i);
                ++n;
            }
        } else {
            for (uint64_t w = lane; w < row_words; w += 32) {
                const uint64_t i = base + w;
                const uint64_t v = kApi == 1 ? arr->seq_read(i) : direct[i];
                sum += v;
                bad += (v != i);
                ++n;
            }
        }
    }
    finish(c, sum, bad, n);
}

// probe mode: the hit probe's access shapes (benchmarks/bam/k_probe.cuh) on BaM's own
// device code. Exactly n_warps warps issue; lane l of warp w starts at page
// w * 7 + (spread ? l * (n_pages / 32) : 0) and reads word l of a page a step, one page
// (all 32 lanes) or 32 pages (one per lane) a warp access. chase: the next page comes
// from the value just read (pattern data: word i holds i), a dependent chain;
// otherwise the lane steps to the next page itself (independent reads).
// Each warp's clock64 span and SM go to warp_span[w] / warp_sm[w] (an A100's warps finish far apart under
// contention: the kernel lasts as long as the slowest).
template <bool kBam>
__global__ void probe_kernel(array_d_t<uint64_t>* arr, const uint64_t* direct, uint64_t n_pages, uint32_t page_shift,
                             uint32_t spread, uint32_t chase, uint32_t iters, uint64_t n_warps, Counters* c,
                             uint32_t* sm_mask, unsigned long long* warp_span, uint32_t* warp_sm) {
    const uint64_t w = ((uint64_t)blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    if (w >= n_warps) return;
    start(sm_mask);
    const long long w0 = clock64();
    const uint32_t lane = threadIdx.x & 31;
    unsigned long long sum = 0, bad = 0, n = 0;
    uint64_t page = (w * 7 + (spread ? lane * (n_pages / 32) : 0)) % n_pages;
    for (uint32_t t = 0; t < iters; t++) {
        const uint64_t i = (page << page_shift) + lane;
        const uint64_t v = kBam ? arr->seq_read(i) : direct[i];
        sum += v;
        bad += (v != i);
        ++n;
        page = (chase ? v >> page_shift : page) + 1;
        if (page == n_pages) page = 0;
    }
    if (lane == 0) {
        warp_span[w] = (unsigned long long)(clock64() - w0);
        warp_sm[w] = get_smid();
    }
    finish(c, sum, bad, n);
}

// The state BaM leaves after loading pages [0, n_pages) of range 0 into
// slots [0, n_pages): slot unlocked with its translation, page VALID with
// count 0 and its slot as offset, payload as the emulator writes it.
__global__ void preload_kernel(data_page_t* pages, cache_page_t* slots, uint8_t* base, uint64_t page_size,
                               uint64_t n_ranges_bits, uint64_t range_id, uint64_t n_pages) {
    const uint32_t lane = threadIdx.x & 31;
    const uint64_t warp = ((uint64_t)blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const uint64_t n_warps = ((uint64_t)gridDim.x * blockDim.x) >> 5;
    for (uint64_t p = warp; p < n_pages; p += n_warps) {
        uint64_t* dst = reinterpret_cast<uint64_t*>(base + p * page_size);
        const uint64_t w0 = p * page_size / 8;
        for (uint64_t w = lane; w < page_size / 8; w += 32) dst[w] = w0 + w;
        if (lane == 0) {
            slots[p].page_translation = (p << n_ranges_bits) | range_id;
            slots[p].page_take_lock.store(UNLOCKED, simt::memory_order_relaxed);
            pages[p].offset = (uint32_t)p;
            pages[p].state.store(VALID, simt::memory_order_relaxed);
        }
    }
}

__global__ void fill_iota(uint64_t* a, uint64_t n) {
    for (uint64_t i = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (uint64_t)gridDim.x * blockDim.x)
        a[i] = i;
}

// Zipf(alpha) over [0, n) by inverting the continuous approximation of its CDF
// (the YCSB-style generator); item 0 is the most popular. Items are then
// scattered with a fixed permutation-like hash so hot items are not adjacent.
std::vector<uint64_t> make_items(const std::string& dist, double alpha, uint64_t n_items, uint64_t count,
                                 uint64_t seed, bool scatter) {
    std::vector<uint64_t> v(count);
    std::mt19937_64 rng(seed);
    if (dist == "seq") {
        for (uint64_t k = 0; k < count; k++) v[k] = k % n_items;
        return v;
    }
    std::uniform_real_distribution<double> u01(0.0, 1.0);
    if (dist == "uniform") {
        std::uniform_int_distribution<uint64_t> u(0, n_items - 1);
        for (auto& x : v) x = u(rng);
    } else if (dist == "zipf") {
        if (std::fabs(alpha - 1.0) < 1e-9) alpha = 1.0 - 1e-6;
        const double hn = (std::pow((double)n_items, 1.0 - alpha) - 1.0) / (1.0 - alpha);
        for (auto& x : v) {
            const double r = u01(rng) * hn;
            const double item = std::pow(r * (1.0 - alpha) + 1.0, 1.0 / (1.0 - alpha)) - 1.0;
            x = std::min<uint64_t>(n_items - 1, (uint64_t)item);
        }
    } else {
        throw std::runtime_error("--dist must be seq|uniform|zipf");
    }
    if (scatter) {
        // Bijective on [0, 2^b) (odd multiplier, xorshift); cycle-walk into [0, n_items).
        uint64_t b = 1;
        while ((1ull << b) < n_items) b++;
        const uint64_t mask = (1ull << b) - 1;
        for (auto& x : v) {
            uint64_t y = x;
            do {
                y = (y * 0x9e3779b97f4a7c15ull) & mask;
                y ^= y >> (b / 2 + 1);
            } while (y >= n_items);
            x = y;
        }
    }
    return v;
}

#ifdef GDIO_BAM_RANGE_STATS_DISABLED
constexpr bool kRangeCounters = false;
#else
constexpr bool kRangeCounters = true;
#endif

struct RangeCounts {
    uint64_t access, hit, miss, read_io;
};

// BaM's device code updates the array's own copy of each range (array_t
// copies range_d_t into adt.d_ranges), not range_t::d_range_ptr.
RangeCounts read_counts(const array_t<uint64_t>& a) {
    if (!kRangeCounters) return {};
    alignas(64) unsigned char buf[sizeof(range_d_t<uint64_t>)];
    UB_CHECK(cudaMemcpy(buf, a.adt.d_ranges, sizeof(buf), cudaMemcpyDeviceToHost));
    const range_d_t<uint64_t>* d = reinterpret_cast<const range_d_t<uint64_t>*>(buf);
    return {d->access_cnt.load(), d->hit_cnt.load(), d->miss_cnt.load(), d->read_io_cnt.load()};
}

int run(int argc, char** argv) {
    emu::require_eager_loading();
    ub::Args args(argc, argv);
    const int device = (int)args.u64("device", 0, "CUDA device");
    const emu::Options eo = ub::emu_args(args, false);
    const uint32_t n_ctrls = (uint32_t)args.u64("ctrls", 1, "emulated SSDs");
    const uint32_t n_queues = (uint32_t)args.u64("queues", 128, "queue pairs per SSD");
    const uint64_t qdepth = args.u64("qdepth", 1024, "queue depth");
    const uint64_t page = args.u64("page", 4096, "cache page (BaM page_size)");
    const uint64_t cache = args.u64("cache", 1ull << 30, "cache capacity (bytes)");
    const uint64_t dataset = args.u64("dataset", 16ull << 30, "dataset on the emulated SSD (bytes)");
    const uint64_t wset_arg = args.u64("working-set", 256ull << 20, "bytes the index stream draws from");
    const std::string mode = args.choice("mode", {"elem", "row", "probe"}, "access mode");
    const uint64_t probe_warps = args.u64("probe-warps", 352, "mode=probe: warps that issue");
    const uint64_t probe_pages = args.u64("probe-pages", 64, "mode=probe: pages read (the working set)");
    const uint32_t probe_iters = (uint32_t)args.u64("probe-iters", 64, "mode=probe: reads a lane makes a pass");
    const bool probe_spread = args.flag("probe-spread", true, "mode=probe: 32 pages a warp access (else one)");
    const bool probe_chase = args.flag("probe-chase", false, "mode=probe: the next page from the value read");
    const uint64_t row = args.u64("row", 4096, "row bytes (mode=row)");
    const std::string dist = args.choice("dist", {"uniform", "seq", "zipf"}, "index distribution");
    const std::string api = args.choice("api", {"seq_read", "bam_ptr"}, "BaM access API in row mode");
    const double alpha = args.f64("alpha", 0.99, "zipf exponent");
    const bool scatter = args.flag("scatter", true, "scatter popular items across the working set");
    const uint64_t accesses = args.u64("accesses", 16ull << 20, "words read per pass");
    const bool fresh = args.flag("fresh-passes", true, "each pass reads its own stream segment");
    const uint32_t passes = (uint32_t)args.u64("passes", 3, "measured passes");
    const bool warmup = args.flag("warmup", true, "touch every item of the working set first");
    const bool hit_only = args.flag("hit-only", false, "stop the emulator before the measured passes");
    const bool preload = args.flag("preload", false, "build the warm cache state directly; no emulator");
    const bool direct = args.flag("direct", true, "also run over a plain device array when it fits");
    const uint64_t pad_mib = args.u64("pad-mib", 0, "cudaMalloc this many MiB before BaM's memory, which moves "
                                                   "BaM's allocations (placement experiments)");
    const std::string gpu_pages = args.str("gpu-pages", bam_emu::gpu_pages_name(bam_emu::gpu_pages()),
                                           "GPU page size of BaM's memory and the direct array: 2m (cudaMalloc) | "
                                           "64k (managed memory split per 1 MiB; default GPU_UBENCH_GPU_PAGES)");
    if (!bam_emu::parse_gpu_pages(gpu_pages, bam_emu::gpu_pages()))
        throw std::runtime_error("--gpu-pages=" + gpu_pages + " (want 2m|64k)");
    // Per kind of BaM memory, overriding --gpu-pages (defaults:
    // GPU_UBENCH_GPU_PAGES_DMA / _BUFFER, else --gpu-pages).
    const std::pair<const char*, bam_emu::MemKind> kinds[] = {{"gpu-pages-dma", bam_emu::MemKind::dma},
                                                              {"gpu-pages-buffer", bam_emu::MemKind::buffer}};
    for (const auto& [key, kind] : kinds) {
        const std::string v = args.str(key, "", kind == bam_emu::MemKind::dma
                                                    ? "GPU page size of createDma memory (cache pages, queues)"
                                                    : "GPU page size of createBuffer memory (page states, translation "
                                                      "arrays, counters)");
        bam_emu::GpuPages p;
        if (v.empty()) continue;
        if (!bam_emu::parse_gpu_pages(v, p)) throw std::runtime_error(std::string("--") + key + "=" + v + " (want 2m|64k)");
        (kind == bam_emu::MemKind::dma ? bam_emu::gpu_pages_config().dma : bam_emu::gpu_pages_config().buffer) = (int)p;
    }
    const uint32_t block = (uint32_t)args.u64("block", 128, "threads per CTA (a multiple of 32, <= 1024)");
    const uint32_t ctas_per_sm = (uint32_t)args.u64("ctas-per-sm", 8, "grid = SMs x this");
    const uint64_t seed = args.u64("seed", 1, "index-stream seed");
    const std::string out = args.str("out", "", "append the JSON record to this file");
    const std::string label = args.str("label", "", "free-form label");
    const double timeout_s = args.f64("timeout", 300, "abort if a pass runs longer (s)");
    const bool verbose = args.flag("verbose", false, "print progress to stderr");
    ub::ProfileRange prof(args.str("profile-range", "none", "cudaProfilerStart/Stop window: none|passes|run"),
                          {"passes", "run"});
    args.finish("cache_bench", "BaM software page cache against a GPU-resident emulated SSD");

    bam_emu::SsdConfig& cfg = bam_emu::config();
    const uint32_t lba = cfg.lba_bytes;
    const bool probe = mode == "probe";
    if (probe && (page == 0 || (page & (page - 1)) || page < sizeof(uint64_t) * 32))
        throw std::runtime_error("--mode=probe needs a power-of-two --page of at least 256 B");
    if (probe && (probe_pages < 32 || probe_pages % 32 || probe_warps == 0 || probe_iters == 0))
        throw std::runtime_error("--mode=probe needs --probe-pages a multiple of 32, warps and iters at least 1");
    const uint64_t wset = probe ? probe_pages * page : wset_arg;
    const uint64_t ws_pages = page ? (wset + page - 1) / page : 0;
    if (lba == 0 || page % lba || page < lba) throw std::runtime_error("--page must be a multiple of --lba");
    if (cache < page) throw std::runtime_error("--cache must hold at least one page");
    if (mode == "row" && (row % 256 || row == 0)) throw std::runtime_error("--row must be a multiple of 256 B");
    if (prof.scope() == "passes" && !preload && !hit_only)
        throw std::runtime_error("--profile-range=passes needs --preload or --hit-only: a profiler range cannot "
                                 "start while the emulator kernel runs (use --profile-range=run)");
    if (api == "bam_ptr" && mode != "row") throw std::runtime_error("--api=bam_ptr needs --mode=row");
    if (wset > dataset) throw std::runtime_error("--working-set exceeds --dataset");
    if (wset < (mode == "elem" ? sizeof(uint64_t) : row)) throw std::runtime_error("--working-set holds no item");
    if (block == 0 || block > 1024 || block % 32) throw std::runtime_error("--block must be a multiple of 32, at most 1024");
    if (ctas_per_sm == 0) throw std::runtime_error("--ctas-per-sm must be at least 1");
    if (accesses == 0) throw std::runtime_error("--accesses must be at least 1");
    if (n_ctrls == 0 || n_queues == 0) throw std::runtime_error("--ctrls and --queues must be at least 1");
    if (preload && ws_pages > cache / page) throw std::runtime_error("--preload needs a working set that fits the cache");
    if (hit_only && !preload && (!warmup || ws_pages > cache / page))
        throw std::runtime_error("--hit-only needs --warmup and a working set that fits the cache");
    cfg.capacity_bytes = std::max<uint64_t>(cfg.capacity_bytes, dataset);

    UB_CHECK(cudaSetDevice(device));
    cudaDeviceProp prop;
    UB_CHECK(cudaGetDeviceProperties(&prop, device));
    if (!preload && eo.n_ctas >= prop.multiProcessorCount) throw std::runtime_error("--emu-sms leaves no SM for the workload");

    void* pad = nullptr;  // held until exit: BaM's allocations come after it
    if (pad_mib) UB_CHECK(cudaMalloc(&pad, pad_mib << 20));
    std::vector<Controller*> ctrls;
    for (uint32_t i = 0; i < n_ctrls; i++)
        ctrls.push_back(new Controller(("emu" + std::to_string(i)).c_str(), 1, device, qdepth, n_queues));

    const uint64_t n_pages = cache / page;
    const uint64_t n_elems = dataset / sizeof(uint64_t);
    page_cache_t h_pc(page, n_pages, device, *ctrls[0], (uint64_t)64, ctrls);
    range_t<uint64_t> h_range((uint64_t)0, n_elems, (uint64_t)0, (uint64_t)(dataset / page), (uint64_t)0, page, &h_pc,
                              device);
    std::vector<range_t<uint64_t>*> ranges(1, &h_range);
    array_t<uint64_t> h_array(n_elems, 0, ranges, device);

    // Index streams (items are words in elem mode, rows in row mode).
    const uint64_t item_bytes = mode == "elem" ? sizeof(uint64_t) : row;
    const uint64_t n_items = wset / item_bytes;
    const uint64_t pass_len = mode == "elem" ? accesses : std::max<uint64_t>(1, accesses * sizeof(uint64_t) / row);
    const uint64_t segments = fresh ? passes : 1;
    std::vector<uint64_t> h_idx;  // probe mode computes its indices
    if (!probe) h_idx = make_items(dist, alpha, n_items, pass_len * segments, seed, scatter && dist != "seq");
    uint64_t *d_idx = nullptr, *d_warm = nullptr;
    if (!h_idx.empty()) {
        UB_CHECK(cudaMalloc(&d_idx, h_idx.size() * sizeof(uint64_t)));
        UB_CHECK(cudaMemcpy(d_idx, h_idx.data(), h_idx.size() * sizeof(uint64_t), cudaMemcpyHostToDevice));
    }
    if (warmup && !preload) {  // only the warm-up pass reads the warm list
        std::vector<uint64_t> h_warm(n_items);
        for (uint64_t k = 0; k < n_items; k++) h_warm[k] = k;
        UB_CHECK(cudaMalloc(&d_warm, h_warm.size() * sizeof(uint64_t)));
        UB_CHECK(cudaMemcpy(d_warm, h_warm.data(), h_warm.size() * sizeof(uint64_t), cudaMemcpyHostToDevice));
    }

    // Distinct pages the whole stream touches (all passes); a row may cover
    // several pages.
    uint64_t touched_pages = probe ? probe_pages : 0;
    if (!probe) {
        std::vector<uint64_t> pages;
        pages.reserve(h_idx.size());
        for (uint64_t it : h_idx)
            for (uint64_t pg = it * item_bytes / page; pg <= ((it + 1) * item_bytes - 1) / page; pg++) pages.push_back(pg);
        std::sort(pages.begin(), pages.end());
        touched_pages = std::unique(pages.begin(), pages.end()) - pages.begin();
    }

    // Direct baseline over the working set only (indices never exceed it).
    uint64_t* d_direct = nullptr;
    size_t free_b = 0, total_b = 0;
    UB_CHECK(cudaMemGetInfo(&free_b, &total_b));
    const bool run_direct = direct && wset + (512ull << 20) < free_b;
    if (run_direct) {
        UB_CHECK(bam_emu::device_malloc((void**)&d_direct, wset, device));
        fill_iota<<<prop.multiProcessorCount * 8, 256>>>(d_direct, wset / sizeof(uint64_t));
        UB_CHECK(cudaGetLastError());
    }

    Counters* d_cnt = nullptr;
    uint32_t* d_sm_mask = nullptr;
    unsigned long long* d_warp_span = nullptr;  // probe mode: each warp's span and SM, last pass
    uint32_t* d_warp_sm = nullptr;
    if (probe) {
        UB_CHECK(cudaMalloc(&d_warp_span, probe_warps * sizeof(unsigned long long)));
        UB_CHECK(cudaMalloc(&d_warp_sm, probe_warps * sizeof(uint32_t)));
    }
    UB_CHECK(cudaMalloc(&d_cnt, sizeof(Counters)));
    UB_CHECK(cudaMalloc(&d_sm_mask, 32 * sizeof(uint32_t)));

    emu::Runtime rt(cfg, eo, device);

    cudaStream_t work;
    UB_CHECK(cudaStreamCreateWithFlags(&work, cudaStreamNonBlocking));
    cudaEvent_t e0, e1;
    UB_CHECK(cudaEventCreate(&e0));
    UB_CHECK(cudaEventCreate(&e1));
    UB_CHECK(cudaDeviceSynchronize());

    const uint32_t grid = probe ? (uint32_t)((probe_warps * 32 + block - 1) / block)
                                : (uint32_t)(prop.multiProcessorCount - (preload ? 0 : eo.n_ctas)) * ctas_per_sm;
    uint32_t page_shift = 0;
    while ((sizeof(uint64_t) << page_shift) < page) page_shift++;
    array_d_t<uint64_t>* d_arr = h_array.d_array_ptr;

    auto launch = [&](bool bam, const uint64_t* items, uint64_t n) {
        if (probe) {
            if (bam)
                probe_kernel<true><<<grid, block, 0, work>>>(d_arr, d_direct, probe_pages, page_shift, probe_spread,
                                                            probe_chase, probe_iters, probe_warps, d_cnt, d_sm_mask,
                                                            d_warp_span, d_warp_sm);
            else
                probe_kernel<false><<<grid, block, 0, work>>>(d_arr, d_direct, probe_pages, page_shift, probe_spread,
                                                             probe_chase, probe_iters, probe_warps, d_cnt, d_sm_mask,
                                                             d_warp_span, d_warp_sm);
        } else if (mode == "elem") {
            if (bam) elem_kernel<true><<<grid, block, 0, work>>>(d_arr, d_direct, items, n, d_cnt, d_sm_mask);
            else elem_kernel<false><<<grid, block, 0, work>>>(d_arr, d_direct, items, n, d_cnt, d_sm_mask);
        } else {
            const uint64_t rw = row / sizeof(uint64_t);
            if (!bam) row_kernel<0><<<grid, block, 0, work>>>(d_arr, d_direct, items, n, rw, d_cnt, d_sm_mask);
            else if (api == "bam_ptr") row_kernel<2><<<grid, block, 0, work>>>(d_arr, d_direct, items, n, rw, d_cnt, d_sm_mask);
            else row_kernel<1><<<grid, block, 0, work>>>(d_arr, d_direct, items, n, rw, d_cnt, d_sm_mask);
        }
        UB_CHECK(cudaGetLastError());
    };
    // Runs one pass on the work stream; returns ms and the kernel's counters.
    auto pass = [&](bool bam, const uint64_t* items, uint64_t n, Counters& c) {
        if (verbose) std::fprintf(stderr, "cache_bench: %s pass over %llu items\n", bam ? "bam" : "direct", (unsigned long long)n);
        UB_CHECK(cudaMemsetAsync(d_cnt, 0, sizeof(Counters), work));
        UB_CHECK(cudaEventRecord(e0, work));
        launch(bam, items, n);
        UB_CHECK(cudaEventRecord(e1, work));
        if (!ub::wait_event(e1, timeout_s)) {
            std::fprintf(stderr, "cache_bench: pass did not finish within %.0f s\n", timeout_s);
            if (verbose) {  // synchronous copies on the legacy stream, which the stuck streams do not block
                for (int i = 0; i < 8; i++) {
                    alignas(32) unsigned char b[sizeof(data_page_t)];
                    UB_CHECK(cudaMemcpy(b, h_range.rdt.pages + i, sizeof(b), cudaMemcpyDeviceToHost));
                    const data_page_t* dp = reinterpret_cast<const data_page_t*>(b);
                    std::fprintf(stderr, "  range page %d: state=%08x offset=%u\n", i, dp->state.load(), dp->offset);
                }
                uint32_t ticket = 0;
                UB_CHECK(cudaMemcpy(&ticket, h_pc.pdt.page_ticket, 4, cudaMemcpyDeviceToHost));
                std::fprintf(stderr, "  page_ticket=%u\n", ticket);
                if (kRangeCounters) {
                    const RangeCounts rc = read_counts(h_array);
                    std::fprintf(stderr, "  range counters: access=%llu hit=%llu miss=%llu read_io=%llu\n",
                                 (unsigned long long)rc.access, (unsigned long long)rc.hit, (unsigned long long)rc.miss,
                                 (unsigned long long)rc.read_io);
                }
            }
            std::fflush(nullptr);
            std::_Exit(ub::kExitTimeout);  // no runtime teardown: it would wait for the stuck kernels
        }
        float ms = 0;
        UB_CHECK(cudaEventElapsedTime(&ms, e0, e1));
        UB_CHECK(cudaMemcpy(&c, d_cnt, sizeof(Counters), cudaMemcpyDeviceToHost));
        return (double)ms;
    };

    UB_CHECK(cudaMemset(d_sm_mask, 0, 32 * sizeof(uint32_t)));
    Counters c = {};
    double warm_ms = 0;
    bool emu_stopped = false;
    emu::warm_up(eo.stack_bytes);  // before the first BaM kernel and outside the profiler range
    prof.begin("run");
    if (preload) {
        ub::NvtxRange r("preload");
        preload_kernel<<<prop.multiProcessorCount * 8, 256>>>(h_range.rdt.pages, h_pc.pdt.cache_pages,
                                                             h_pc.pdt.base_addr, page, h_pc.pdt.n_ranges_bits,
                                                             h_range.rdt.range_id, ws_pages);
        UB_CHECK(cudaGetLastError());
        const uint32_t ticket = (uint32_t)ws_pages;
        UB_CHECK(cudaMemcpy(h_pc.pdt.page_ticket, &ticket, sizeof(ticket), cudaMemcpyHostToDevice));
        UB_CHECK(cudaDeviceSynchronize());
        emu_stopped = true;
    } else {
        ub::NvtxRange r("emulator start");
        rt.start();
    }
    RangeCounts rc0 = read_counts(h_array);
    if (warmup && !preload) {
        ub::NvtxRange r("warmup");
        warm_ms = pass(true, d_warm, n_items, c);
    }
    RangeCounts rc_w = read_counts(h_array);
    const uint64_t warm_bad = c.bad;

    if (hit_only && !preload) {
        ub::NvtxRange r("emulator stop");
        rt.stop_after(work);
        rt.join();
        emu_stopped = true;
    }

    std::vector<double> bam_ms, direct_ms, bam_clock;
    std::vector<uint64_t> pass_ios;
    uint64_t bam_bad = 0, direct_bad = 0, bam_words = 0;
    double bam_cycles_last = 0, direct_cycles_last = 0;
    auto segment = [&](uint32_t k) { return probe ? d_idx : d_idx + (fresh ? (uint64_t)k * pass_len : 0); };
    for (uint32_t k = 0; k < passes; k++) {
        const RangeCounts before = read_counts(h_array);
        prof.begin("passes");
        {
            ub::NvtxRange r("bam pass " + std::to_string(k));
            bam_ms.push_back(pass(true, segment(k), pass_len, c));
        }
        prof.end("passes");
        pass_ios.push_back(read_counts(h_array).read_io - before.read_io);
        bam_bad += c.bad;
        bam_words = c.n;
        bam_clock.push_back(c.ns ? (double)c.cycles / (double)c.ns : 0.0);
        bam_cycles_last = (double)c.cycles;
    }
    std::vector<unsigned long long> warp_span;
    std::vector<uint32_t> warp_sm;
    if (probe) {
        warp_span.resize(probe_warps);
        warp_sm.resize(probe_warps);
        UB_CHECK(cudaMemcpy(warp_span.data(), d_warp_span, probe_warps * sizeof(unsigned long long),
                            cudaMemcpyDeviceToHost));
        UB_CHECK(cudaMemcpy(warp_sm.data(), d_warp_sm, probe_warps * sizeof(uint32_t), cudaMemcpyDeviceToHost));
    }
    RangeCounts rc_m = read_counts(h_array);
    if (run_direct)
        for (uint32_t k = 0; k < passes; k++) {
            ub::NvtxRange r("direct pass " + std::to_string(k));
            direct_ms.push_back(pass(false, segment(k), pass_len, c));
            direct_bad += c.bad;
            direct_cycles_last = (double)c.cycles;
        }
    if (!emu_stopped) {
        ub::NvtxRange r("emulator stop");
        rt.stop_after(work);
        rt.join();
    }
    prof.end("run");
    if (preload && kRangeCounters) {
        const RangeCounts rc_end = read_counts(h_array);
        if (rc_end.miss != rc0.miss) throw std::runtime_error("--preload run missed; cache state was incomplete");
    }
    uint32_t sm_mask[32];
    UB_CHECK(cudaMemcpy(sm_mask, d_sm_mask, sizeof(sm_mask), cudaMemcpyDeviceToHost));
    int sm_overlap = 0, workload_sms = 0;
    for (int w = 0; w < 32; w++) workload_sms += __builtin_popcount(sm_mask[w]);
    for (uint32_t s : rt.smids()) sm_overlap += (sm_mask[s >> 5] >> (s & 31)) & 1;
    uint64_t extra_reads = 0;
    UB_CHECK(cudaMemcpy(&extra_reads, h_pc.pdt.extra_reads, sizeof(uint64_t), cudaMemcpyDeviceToHost));

    auto median = [](std::vector<double> v) {
        if (v.empty()) return 0.0;
        std::sort(v.begin(), v.end());
        return v[v.size() / 2];
    };
    const double bam_med = median(bam_ms), dir_med = median(direct_ms);
    const uint64_t words_per_pass = bam_words;
    const uint64_t acc_m = rc_m.access - rc_w.access, hit_m = rc_m.hit - rc_w.hit, miss_m = rc_m.miss - rc_w.miss;

    ub::Json res;
    res.kv("warmup_ms", warm_ms)
        .kv("warmup_bad_words", warm_bad)
        .kv("bam_ms_median", bam_med)
        .kv("bam_words_per_s", bam_med > 0 ? words_per_pass / (bam_med / 1e3) : 0.0)
        .kv("bam_payload_gbps", bam_med > 0 ? words_per_pass * 8.0 / (bam_med / 1e3) / 1e9 : 0.0)
        .kv("direct_payload_gbps", dir_med > 0 ? words_per_pass * 8.0 / (dir_med / 1e3) / 1e9 : 0.0)
        .kv("direct_ms_median", dir_med)
        .kv("direct_words_per_s", dir_med > 0 ? words_per_pass / (dir_med / 1e3) : 0.0)
        .kv("bam_over_direct", dir_med > 0 ? bam_med / dir_med : 0.0)
        .kv("bam_bad_words", bam_bad)
        .kv("direct_bad_words", direct_bad)
        .kv("words_per_pass", words_per_pass)
        .kv("touched_pages", touched_pages)
        .kv("extra_reads", extra_reads)
        .kv("workload_sms", workload_sms)
        .kv("sm_overlap_with_emulator", sm_overlap)
        .kv("emulator_during_measure", !emu_stopped)
        .kv("sm_cycles_per_ns", median(bam_clock));
    res.kv("range_statistics_enabled", kRangeCounters);
    if (kRangeCounters) {
        res.kv("warmup_misses", rc_w.miss - rc0.miss)
            .kv("measured_accesses", acc_m)
            .kv("measured_hit_rate", acc_m ? (double)hit_m / acc_m : 0.0)
            .kv("measured_misses", miss_m)
            .kv("read_ios", rc_m.read_io - rc0.read_io);
    } else {
        for (const char* name : {"warmup_misses", "measured_accesses", "measured_hit_rate",
                                 "measured_misses", "read_ios"})
            res.raw(name, "null");
    }
    if (probe) {  // SM cycles a warp spends per read, from the warps' clock64 spans (last pass of each kind)
        res.kv("probe_bam_cycles_per_step", bam_cycles_last / ((double)probe_warps * probe_iters))
            .kv("probe_direct_cycles_per_step", direct_cycles_last / ((double)probe_warps * probe_iters));
        // the BaM pass's warps one by one: cycles per step and SM (the kernel waits for the slowest)
        std::ostringstream ws, wm;
        ws << "[";
        wm << "[";
        for (size_t i = 0; i < warp_span.size(); i++) {
            ws << (i ? "," : "") << (double)warp_span[i] / probe_iters;
            wm << (i ? "," : "") << warp_sm[i];
        }
        ws << "]";
        wm << "]";
        std::vector<unsigned long long> s = warp_span;
        std::sort(s.begin(), s.end());
        auto q = [&](double f) { return s.empty() ? 0.0 : (double)s[(size_t)(f * (s.size() - 1))] / probe_iters; };
        res.kv("probe_warp_cycles_per_step_p10", q(0.1)).kv("probe_warp_cycles_per_step_p50", q(0.5))
            .kv("probe_warp_cycles_per_step_p90", q(0.9)).kv("probe_warp_cycles_per_step_max", q(1.0))
            .raw("probe_warp_cycles_per_step", ws.str()).raw("probe_warp_sm", wm.str());
    }
    ub::Json bam_list, dir_list;
    {
        std::ostringstream o1, o2;
        o1 << "[";
        for (size_t i = 0; i < bam_ms.size(); i++) o1 << (i ? "," : "") << bam_ms[i];
        o1 << "]";
        o2 << "[";
        for (size_t i = 0; i < direct_ms.size(); i++) o2 << (i ? "," : "") << direct_ms[i];
        o2 << "]";
        std::ostringstream o3;
        o3 << "[";
        for (size_t i = 0; i < pass_ios.size(); i++) o3 << (i ? "," : "") << pass_ios[i];
        o3 << "]";
        std::ostringstream o4;
        o4 << "[";
        for (size_t i = 0; i < bam_clock.size(); i++) o4 << (i ? "," : "") << bam_clock[i];
        o4 << "]";
        res.raw("bam_ms", o1.str()).raw("direct_ms", o2.str()).raw("read_ios_per_pass", kRangeCounters ? o3.str() : "null")
            .raw("bam_sm_cycles_per_ns", o4.str());
    }
    ub::Json cfgj;
    cfgj.kv("mode", mode)
        .kv("api", api)
        .kv("row", row)
        .kv("dist", dist)
        .kv("alpha", alpha)
        .kv("scatter", scatter)
        .kv("page", page)
        .kv("cache", cache)
        .kv("cache_pages", n_pages)
        .kv("dataset", dataset)
        .kv("working_set", wset)
        .kv("accesses", accesses)
        .kv("fresh_passes", fresh)
        .kv("passes", passes)
        .kv("warmup", warmup)
        .kv("hit_only", hit_only)
        .kv("preload", preload)
        .kv("probe_warps", probe ? probe_warps : 0)
        .kv("probe_pages", probe ? probe_pages : 0)
        .kv("probe_iters", probe ? probe_iters : 0)
        .kv("probe_spread", probe && probe_spread)
        .kv("probe_chase", probe && probe_chase)
        .kv("gpu_pages", gpu_pages)
        .kv("gpu_pages_dma", bam_emu::gpu_pages_name(bam_emu::gpu_pages_for(bam_emu::MemKind::dma)))
        .kv("gpu_pages_buffer", bam_emu::gpu_pages_name(bam_emu::gpu_pages_for(bam_emu::MemKind::buffer)))
        .kv("pad_mib", pad_mib)
        .kv("profile_range", prof.scope())
        .kv("block", block)
        .kv("grid", grid)
        .kv("ctrls", n_ctrls)
        .kv("queues_per_ctrl", (uint32_t)ctrls[0]->n_qps);
    ub::Json rec;
    rec.kv("bench", "cache_bench")
        .kv("label", label)
        .kv("git", GPU_UBENCH_GIT_REV)
        .kv("bam_sha256", GPU_UBENCH_BAM_SHA256)
        .raw("cmdline", args.cmdline_json())
        .raw("env", ub::env_json())
        .raw("device", ub::device_json(device))
        .raw("emu", rt.json())
        .raw("config", cfgj.str())
        .raw("result", res.str());
    ub::emit(rec.str(), out);

    UB_CHECK(cudaStreamDestroy(work));
    cudaFree(d_idx);
    cudaFree(d_warm);
    cudaFree(pad);
    cudaFree(d_direct);
    cudaFree(d_cnt);
    cudaFree(d_sm_mask);
    cudaFree(d_warp_span);
    cudaFree(d_warp_sm);
    for (auto* ct : ctrls) delete ct;
    return (bam_bad || direct_bad || warm_bad) ? ub::kExitBadData : 0;
}

}  // namespace

int main(int argc, char** argv) {
    return ub::guarded_main("cache_bench", [&] { return run(argc, argv); });
}
