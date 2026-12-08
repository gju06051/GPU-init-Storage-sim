// atomic_probe: throughput of contended global atomics.
//
// BaM's page-cache and queue metadata are word-sized atomics that many warps
// hit at once (page states, tickets, locks, statistics counters). The GIDS
// simulator serializes same-sector read-modify-writes at the L2 ("one
// same-sector RMW per cycle, FIFO hand-off"). This probe measures, on the
// real GPU, how contended atomics scale with the number of issuing warps
// when the targets are
//   same    one 4 B word
//   sector  the 8 words of one 32 B sector
//   line    one word in each of the 4 sectors of a 128 B line
//   lines2, lines8, lines32
//           one word in each of 2/8/32 adjacent 128 B lines
//   spread  one word per 128 B line, 4096 lines
// for several operations (red = add with unused result, add, or, exch, cas,
// add_acqrel = cuda::atomic_ref fetch_add with acq_rel ordering; 64-bit:
// red64/add64 = atomicAdd on unsigned long long with the result unused/used,
// ref64/ref64_used = cuda::atomic_ref<uint64_t, device> relaxed fetch_add with
// the result unused/used, which is how BaM bumps its range statistics counters
// access_cnt/hit_cnt on every access; 2026-10-13: ld = a volatile load alone,
// red_ld / red_ldsec / red_ldline / red_ldfar = a reduction, then a load of the
// same word, the next word of its sector, a word of another sector of its line,
// a line no atomic touches; add_ldsec = a returning add, then the next word;
// cas_chain = compare-and-swap on the value the last one returned, no load;
// cas_fail = a compare-and-swap that never matches; pair_acqrel / pair_relaxed
// = BaM's page group: fetch_add (acquire), a load of the next word (the page's
// slot), fetch_sub (release), or all relaxed; red_fence = a reduction, then
// __threadfence) and for one
// issuing lane per warp (BaM's leader style) or all 32 lanes. Target pages64:
// 64 words 32 B apart, as BaM's page states.
// 2026-10-26 (an A100's warps on the L2 half away from contended lines run
// several times slower than the near half's): target bam64 = pages64 with
// cache_bench --mode=probe's spread shape (lane l of warp w starts at page
// w * 7 + l * 2 and steps one page an iteration; one warp access touches all
// 16 lines, two sectors each); add_dep = a returning add whose address waits
// for the previous result (one atomic in flight per warp, as BaM's acquire);
// acq_ldsec / acq_ldsec_weak = fetch_add (acquire), then a volatile / weak
// load of the next word; pair_acqrel_weak = pair_acqrel with BaM's weak slot
// read (a weak load from the other half leaves a copy that atomics drop);
// pair_gap_weak = pair_acqrel_weak with --gap-cycles between the slot's value
// and the release (BaM reads the page there).
// 2026-10-28: pair_page_weak = pair_acqrel_weak with BaM's read of the page in
// that place (seq_read on a hit): the 8 B word of lane l at the slot's page,
// once the slot's value is back; 64 pages of 4 KiB in their own allocation,
// target k's page in slot k as cache_bench --preload leaves them (pages64 and
// bam64 only).
// --offsets-kb moves the targets (8 KiB moves them to the other half's
// slices on an A100); --block sets the CTA size (cache_bench's probe: 128).
// Every record carries each warp's clock64 span, SM and %globaltimer at its
// start and after each eighth of its iterations (--records).
// Each measured launch runs inside an NVTX range named
// <target>/<op>/lanes<l>/warps<w>/block<b>/off<KiB> (profilers name the kernel
// after it); the warm-up launch before it has no range. Exactly `warps` warps
// issue (the last CTA may be partial). The SM clock is measured by warp 0 over
// the launch, or, when that is shorter than 100 us (%globaltimer ticks every
// ~1 us), by a 200 us spin right after it (sm_clock_source kernel|spin).
#include "emu_ssd.cuh"
#include "provenance.h"
#include "ub_profile.h"
#include "ubench_common.h"

#include <cuda/atomic>

#include <algorithm>
#include <cstdio>
#include <sstream>
#include <vector>

namespace {

enum Op : int {
    kRed = 0, kAdd, kOr, kExch, kCas, kAddAcqRel, kRed64, kAdd64, kRef64, kRef64Used,
    // 2026-10-13 gap analysis: loads next to atomics, compare-and-swap alone, BaM's page-group pair
    kLd, kRedLd, kRedLdSec, kRedLdLine, kRedLdFar, kAddLdSec, kCasChain, kCasFail, kPairAcqRel, kPairRelaxed,
    kRedFence,
    // 2026-10-26 far-L2 analysis: one atomic in flight per warp, acquire with a volatile or weak load
    kAddDep, kAcqLdSec, kAcqLdSecWeak, kPairAcqRelWeak, kPairGapWeak, kPairPageWeak, kNumOps
};
const char* kOpNames[kNumOps] = {"red", "add", "or", "exch", "cas", "add_acqrel", "red64", "add64", "ref64",
                                 "ref64_used", "ld", "red_ld", "red_ldsec", "red_ldline", "red_ldfar", "add_ldsec",
                                 "cas_chain", "cas_fail", "pair_acqrel", "pair_relaxed", "red_fence",
                                 "add_dep", "acq_ldsec", "acq_ldsec_weak", "pair_acqrel_weak", "pair_gap_weak",
                                 "pair_page_weak"};
constexpr uint32_t kPages = 64, kPageWords = 4096 / 8;  // pair_page_weak's pages: cache_bench's 64 of 4 KiB

// Per-warp records of the measured launch, written by each warp's lane 0: clock64 span, SM, and
// %globaltimer at its start and after each of kChunks equal parts of its iterations.
constexpr int kChunks = 8;
struct WarpRecords {
    unsigned long long* cycles = nullptr;  // [warps]
    unsigned int* sm = nullptr;            // [warps]
    unsigned long long* ns = nullptr;      // [warps][kChunks + 1]
};

// kBamMap: cache_bench --mode=probe's spread shape (lane l of warp w starts at target w * 7 + l * n / 32
// and steps one target an iteration); otherwise target (warp * lanes + lane) % n, the same every iteration.
// zero is 0 at run time (add_dep's address depends on the last result through it); gap is pair_gap_weak's
// spin in clock64 ticks; pages holds pair_page_weak's pages.
template <int OP, bool kBamMap>
__global__ void atomic_kernel(unsigned int* base, uint32_t n_targets, uint32_t stride_words, uint32_t lanes,
                              uint32_t n_warps, uint32_t iters, uint32_t zero, uint32_t gap,
                              const unsigned long long* pages, unsigned long long* sink,
                              unsigned long long* clock_span, WarpRecords rec) {
    const uint32_t lane = threadIdx.x & 31;
    const uint32_t warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    if (warp >= n_warps || lane >= lanes) return;
    const long long c0 = clock64();
    const uint64_t t0 = emu::globaltimer_ns();
    unsigned long long* ns = rec.ns ? rec.ns + (size_t)warp * (kChunks + 1) : nullptr;
    if (lane == 0 && ns) ns[0] = t0;
    uint32_t k = kBamMap ? (warp * 7 + lane * (n_targets / 32)) % n_targets : (warp * lanes + lane) % n_targets;
    uint32_t kp = k;  // the target p points at
    unsigned int* p = base + (size_t)k * stride_words;
    // 64-bit operations use the 8 B word holding p (two 4 B targets of a sector share one).
    unsigned long long* p64 = (unsigned long long*)((uintptr_t)p & ~(uintptr_t)7);
    unsigned int acc = 0, cas_old = 0;
    unsigned long long acc64 = 0;
    uint32_t i = 0;
    for (int c = 1; c <= kChunks; c++) {
        const uint32_t end = (uint32_t)((uint64_t)iters * c / kChunks);
        for (; i < end; i++) {
            if (kBamMap) {
                kp = k;
                p = base + (size_t)k * stride_words;
                p64 = (unsigned long long*)((uintptr_t)p & ~(uintptr_t)7);
                if (++k == n_targets) k = 0;
            }
            if (OP == kRed) {
                atomicAdd(p, 1u);
            } else if (OP == kAdd) {
                acc += atomicAdd(p, 1u);
            } else if (OP == kOr) {
                acc += atomicOr(p, 1u << (i & 31));
            } else if (OP == kExch) {
                acc += atomicExch(p, i);
            } else if (OP == kCas) {
                const unsigned int old = *(volatile unsigned int*)p;
                acc += atomicCAS(p, old, old + 1);
            } else if (OP == kAddAcqRel) {
                cuda::atomic_ref<unsigned int, cuda::thread_scope_device> r(*p);
                acc += r.fetch_add(1u, cuda::memory_order_acq_rel);
            } else if (OP == kRed64) {
                atomicAdd(p64, 1ull);
            } else if (OP == kAdd64) {
                acc64 += atomicAdd(p64, 1ull);
            } else if (OP == kRef64) {
                cuda::atomic_ref<unsigned long long, cuda::thread_scope_device> r(*p64);
                r.fetch_add(1ull, cuda::memory_order_relaxed);
            } else if (OP == kRef64Used) {
                cuda::atomic_ref<unsigned long long, cuda::thread_scope_device> r(*p64);
                acc64 += r.fetch_add(1ull, cuda::memory_order_relaxed);
            } else if (OP == kLd) {  // a volatile load of the target word alone
                acc += *(volatile unsigned int*)p;
            } else if (OP == kRedLd) {  // a reduction, then a load of the same word
                atomicAdd(p, 1u);
                acc += *(volatile unsigned int*)p;
            } else if (OP == kRedLdSec) {  // ... of the next word, in the same 32 B sector (BaM: state, offset)
                atomicAdd(p, 1u);
                acc += *(volatile unsigned int*)(p + 1);
            } else if (OP == kRedLdLine) {  // ... of a word in the line's next sector
                atomicAdd(p, 1u);
                acc += *(volatile unsigned int*)(p + (((uintptr_t)p >> 5 & 1) ? -8 : 8));
            } else if (OP == kRedLdFar) {  // ... of a word 512 KiB on, past every target: a line no atomic touches
                atomicAdd(p, 1u);
                acc += *(volatile unsigned int*)(p + (512u << 10) / 4);
            } else if (OP == kAddLdSec) {  // a returning add, then the next word of its sector (BaM's acquire, offset)
                acc += atomicAdd(p, 1u);
                acc += *(volatile unsigned int*)(p + 1);
            } else if (OP == kCasChain) {  // compare-and-swap on the value the last one returned, no load
                const unsigned int old = atomicCAS(p, cas_old, cas_old + 1);
                cas_old = old == cas_old ? old + 1 : old;
                acc += old;
            } else if (OP == kCasFail) {  // a compare-and-swap that never matches (the word stays below 2^31)
                acc += atomicCAS(p, 0xffffffffu, 0u);
            } else if (OP == kPairAcqRel || OP == kPairRelaxed) {  // BaM's page group: acquire, offset, release
                cuda::atomic_ref<unsigned int, cuda::thread_scope_device> r(*p);
                acc += r.fetch_add(1u, OP == kPairAcqRel ? cuda::memory_order_acquire : cuda::memory_order_relaxed);
                acc += *(volatile unsigned int*)(p + 1);
                r.fetch_sub(1u, OP == kPairAcqRel ? cuda::memory_order_release : cuda::memory_order_relaxed);
            } else if (OP == kAddDep) {  // the next address waits for this result: one atomic in flight per warp
                acc += atomicAdd(p + (acc & zero), 1u);
            } else if (OP == kAcqLdSec || OP == kAcqLdSecWeak) {  // acquire (the L1 invalidated), then the next word
                cuda::atomic_ref<unsigned int, cuda::thread_scope_device> r(*p);
                acc += r.fetch_add(1u, cuda::memory_order_acquire);
                if (OP == kAcqLdSec)  // not a ?: with p[1]: that would make both reads volatile
                    acc += *(volatile unsigned int*)(p + 1);
                else
                    acc += p[1];
            } else if (OP == kPairAcqRelWeak) {  // BaM's page group as BaM reads it: the slot is a weak load
                cuda::atomic_ref<unsigned int, cuda::thread_scope_device> r(*p);
                acc += r.fetch_add(1u, cuda::memory_order_acquire);
                acc += p[1];
                r.fetch_sub(1u, cuda::memory_order_release);
            } else if (OP == kPairGapWeak) {  // ... with a spin between the slot's value and the release
                cuda::atomic_ref<unsigned int, cuda::thread_scope_device> r(*p);
                acc += r.fetch_add(1u, cuda::memory_order_acquire);
                acc += p[1];
                const long long g0 = clock64() + (acc & zero);  // starts once the slot's value is back
                while (clock64() - g0 < (long long)gap) {
                }
                r.fetch_sub(1u, cuda::memory_order_release);
            } else if (OP == kPairPageWeak) {  // ... with BaM's read of the page there instead of a spin
                cuda::atomic_ref<unsigned int, cuda::thread_scope_device> r(*p);
                acc += r.fetch_add(1u, cuda::memory_order_acquire);
                const unsigned int slot = p[1];  // 0 here (BaM's: kp); the page's address waits for it as BaM's
                const unsigned long long v = pages[(size_t)(kp + (slot & zero)) * kPageWords + lane];
                acc += slot + (unsigned int)(v ^ v >> 32);  // all 8 B, as BaM's uint64_t
                r.fetch_sub(1u, cuda::memory_order_release);
            } else {  // kRedFence: a reduction, then __threadfence
                atomicAdd(p, 1u);
                __threadfence();
            }
        }
        if (lane == 0 && ns) ns[c] = emu::globaltimer_ns();
    }
    if ((OP == kAdd64 || OP == kRef64Used) && acc64 == ~0ull) atomicAdd(sink, 1ull);
    if (OP != kRed && OP != kRed64 && OP != kRef64 && OP != kRedFence && acc == 0xffffffffu)
        atomicAdd(sink, 1ull);  // keeps results live
    if (lane == 0 && rec.cycles) {
        rec.cycles[warp] = (unsigned long long)(clock64() - c0);
        rec.sm[warp] = emu::smid();
    }
    if (warp == 0 && lane == 0) {
        clock_span[0] = (unsigned long long)(clock64() - c0);
        clock_span[1] = emu::globaltimer_ns() - t0;
    }
}

__global__ void clock_kernel(uint64_t ns, unsigned long long* clock_span) {
    const long long c0 = clock64();
    const uint64_t t0 = emu::globaltimer_ns();
    uint64_t t;
    do {
        t = emu::globaltimer_ns();
    } while (t - t0 < ns);
    clock_span[0] = (unsigned long long)(clock64() - c0);
    clock_span[1] = t - t0;
}

struct Timing {
    float ms;
    double sm_cycles_per_ns;
    const char* clock_source;
};

// One measured configuration: its targets, who issues, and the launch shape.
struct Cell {
    unsigned int* base;
    uint32_t n_targets, stride, lanes, iters, warps, block;
    bool bam_map;
    uint32_t gap;  // pair_gap_weak's spin, clock64 ticks
    const unsigned long long* pages;  // pair_page_weak's pages
};

template <int OP>
Timing run(const Cell& c, unsigned long long* sink, unsigned long long* clock_span, WarpRecords rec,
           cudaEvent_t e0, cudaEvent_t e1, const std::string& tag) {
    const uint32_t grid = (c.warps * 32 + c.block - 1) / c.block;
    auto launch = [&](uint32_t iters, WarpRecords r) {
        if (c.bam_map)
            atomic_kernel<OP, true><<<grid, c.block>>>(c.base, c.n_targets, c.stride, c.lanes, c.warps, iters, 0u,
                                                       c.gap, c.pages, sink, clock_span, r);
        else
            atomic_kernel<OP, false><<<grid, c.block>>>(c.base, c.n_targets, c.stride, c.lanes, c.warps, iters, 0u,
                                                        c.gap, c.pages, sink, clock_span, r);
    };
    launch(1, WarpRecords{});  // warm
    UB_CHECK(cudaGetLastError());
    UB_CHECK(cudaEventRecord(e0));
    {
        ub::NvtxRange r(tag);
        launch(c.iters, rec);
    }
    UB_CHECK(cudaGetLastError());
    UB_CHECK(cudaEventRecord(e1));
    UB_CHECK(cudaEventSynchronize(e1));
    Timing t = {0, 0, "kernel"};
    UB_CHECK(cudaEventElapsedTime(&t.ms, e0, e1));
    unsigned long long span[2];
    UB_CHECK(cudaMemcpy(span, clock_span, sizeof(span), cudaMemcpyDeviceToHost));
#ifdef GPU_UBENCH_SIM_DEVICE
    if (false) {  // the simulator's clock is its config's: the spin would only cost simulated time
#else
    if (span[1] < 100000) {
#endif
        clock_kernel<<<1, 1>>>(200000, clock_span);
        UB_CHECK(cudaGetLastError());
        UB_CHECK(cudaMemcpy(span, clock_span, sizeof(span), cudaMemcpyDeviceToHost));
        t.clock_source = "spin";
    }
    t.sm_cycles_per_ns = span[1] ? (double)span[0] / (double)span[1] : 0.0;
    return t;
}

}  // namespace

int run_all(int argc, char** argv) {
    emu::require_eager_loading();
    ub::Args args(argc, argv);
    const int device = (int)args.u64("device", 0, "CUDA device");
    const uint32_t iters = (uint32_t)args.u64("iters", 256, "atomics per issuing thread");
    const std::string ops_s = args.str("ops", "red,add,or,exch,cas,add_acqrel", "operations");
    const std::string targets_s = args.str("targets", "same,sector,line,lines2,lines8,lines32,spread", "target patterns");
    const std::string warps_s = args.str("warps", "", "comma list of warp counts, or full (default: 1..full GPU)");
    const std::string lanes_s = args.str("lanes", "1,32", "issuing lanes per warp, 1 and/or 32");
    const std::string offsets_s =
        args.str("offsets-kb", "0", "comma list of target offsets in KiB (an A100's L2 halves alternate every 8)");
    const uint32_t block = (uint32_t)args.u64("block", 256, "threads per CTA, a multiple of 32");
    const bool records = args.flag("records", true, "each warp's span, SM and chunk timestamps in every record");
    const uint32_t gap_cycles =
        (uint32_t)args.u64("gap-cycles", 0, "pair_gap_weak: SM cycles between the slot's value and the release");
#ifdef GPU_UBENCH_SIM_DEVICE
    const uint32_t gap_ticks = gap_cycles * 4;  // GPGPU-Sim's clock64 counts 4 a cycle
#else
    const uint32_t gap_ticks = gap_cycles;
#endif
    const std::string out = args.str("out", "", "append JSON records to this file");
    const std::string label = args.str("label", "", "free-form label");
    args.finish("atomic_probe", "contended global atomic throughput");
    if (iters == 0) throw std::runtime_error("--iters must be at least 1");
    if (block == 0 || block % 32 || block > 1024) throw std::runtime_error("--block takes a multiple of 32 up to 1024");

    UB_CHECK(cudaSetDevice(device));
    cudaDeviceProp prop;
    UB_CHECK(cudaGetDeviceProperties(&prop, device));
    int clock_khz = 0;
    UB_CHECK(cudaDeviceGetAttribute(&clock_khz, cudaDevAttrClockRate, device));
    char bus[32] = {0};
    UB_CHECK(cudaDeviceGetPCIBusId(bus, sizeof(bus), device));
    // What a record needs to be compared across GPUs (the full-GPU warp count).
    ub::Json dev;
    dev.kv("name", prop.name)
        .kv("cc", std::to_string(prop.major) + "." + std::to_string(prop.minor))
        .kv("sms", prop.multiProcessorCount)
        .kv("max_threads_per_sm", prop.maxThreadsPerMultiProcessor)
        .kv("sm_clock_khz", clock_khz)
        .kv("pci_bus_id", bus);
    const std::string dev_json = dev.str();

    auto split = [](const std::string& s) {
        std::vector<std::string> v;
        size_t a = 0;
        while (a <= s.size()) {
            const size_t b = s.find(',', a);
            const std::string t = s.substr(a, b == std::string::npos ? std::string::npos : b - a);
            if (!t.empty()) v.push_back(t);
            if (b == std::string::npos) break;
            a = b + 1;
        }
        return v;
    };
    std::vector<uint32_t> warp_counts;
    const uint32_t full = (uint32_t)prop.multiProcessorCount * (prop.maxThreadsPerMultiProcessor / 32);
    if (warps_s.empty()) {
        for (uint32_t w = 1; w < full; w *= 4) warp_counts.push_back(w);
        warp_counts.push_back(full);
    } else if (warps_s == "full") {
        warp_counts.push_back(full);
    } else {
        for (const auto& t : split(warps_s)) {
            const uint64_t w = ub::Args::parse_size(t);
            if (w == 0 || w > full * 64ull) throw std::runtime_error("bad warp count " + t);
            warp_counts.push_back((uint32_t)w);
        }
    }

    std::vector<uint64_t> offsets;  // bytes
    for (const auto& t : split(offsets_s)) {
        const uint64_t kib = ub::Args::parse_size(t);
        if (kib > (64u << 10)) throw std::runtime_error("bad offset " + t);
        offsets.push_back(kib << 10);
    }
    if (offsets.empty()) throw std::runtime_error("--offsets-kb needs an offset");
    const uint64_t max_offset = *std::max_element(offsets.begin(), offsets.end());
    const uint32_t max_warps = *std::max_element(warp_counts.begin(), warp_counts.end());

    unsigned int* base = nullptr;
    unsigned long long *sink = nullptr, *clock_span = nullptr, *pages = nullptr;
    const size_t span = 4096ull * 128 + (512u << 10) + max_offset;  // the targets, then the far loads' lines
    UB_CHECK(cudaMalloc(&base, span));
    UB_CHECK(cudaMemset(base, 0, span));
    UB_CHECK(cudaMalloc(&pages, kPages * kPageWords * 8));
    UB_CHECK(cudaMemset(pages, 0, kPages * kPageWords * 8));
    UB_CHECK(cudaMalloc(&sink, sizeof(unsigned long long)));
    UB_CHECK(cudaMalloc(&clock_span, 2 * sizeof(unsigned long long)));
    WarpRecords rec;
    if (records) {
        UB_CHECK(cudaMalloc(&rec.cycles, max_warps * sizeof(unsigned long long)));
        UB_CHECK(cudaMalloc(&rec.sm, max_warps * sizeof(unsigned int)));
        UB_CHECK(cudaMalloc(&rec.ns, (size_t)max_warps * (kChunks + 1) * sizeof(unsigned long long)));
    }
    std::vector<unsigned long long> h_cycles(max_warps), h_ns((size_t)max_warps * (kChunks + 1));
    std::vector<unsigned int> h_sm(max_warps);
    cudaEvent_t e0, e1;
    UB_CHECK(cudaEventCreate(&e0));
    UB_CHECK(cudaEventCreate(&e1));

    for (const auto& tgt : split(targets_s)) {
        uint32_t n_targets, stride;  // stride in 4 B words
        if (tgt == "same") n_targets = 1, stride = 1;
        else if (tgt == "sector") n_targets = 8, stride = 1;
        else if (tgt == "line") n_targets = 4, stride = 8;
        else if (tgt == "lines2") n_targets = 2, stride = 32;
        else if (tgt == "lines8") n_targets = 8, stride = 32;
        else if (tgt == "lines32") n_targets = 32, stride = 32;
        else if (tgt == "spread") n_targets = 4096, stride = 32;
        else if (tgt == "pages64" || tgt == "bam64") n_targets = 64, stride = 8;  // BaM's page states, 32 B apart
        else throw std::runtime_error("unknown target " + tgt);
        const bool bam_map = tgt == "bam64";
        for (const auto& op : split(ops_s)) {
            int o = -1;
            for (int i = 0; i < kNumOps; i++)
                if (op == kOpNames[i]) o = i;
            if (o < 0) throw std::runtime_error("unknown op " + op);
            if (o == kPairPageWeak && (n_targets != kPages || stride != 8))
                throw std::runtime_error("pair_page_weak takes pages64 or bam64 (a page per page state)");
            for (const auto& lanes_t : split(lanes_s)) {
                const uint32_t lanes = (uint32_t)ub::Args::parse_size(lanes_t);
                if (lanes != 1 && lanes != 32) throw std::runtime_error("--lanes takes 1 and/or 32");
                for (uint32_t w : warp_counts) {
                    for (uint64_t off : offsets) {
                        const Cell cell = {reinterpret_cast<unsigned int*>(reinterpret_cast<char*>(base) + off),
                                           n_targets, stride, lanes, iters, w, block, bam_map, gap_ticks, pages};
                        const std::string tag = tgt + "/" + op + "/lanes" + std::to_string(lanes) + "/warps" +
                                                std::to_string(w) + "/block" + std::to_string(block) + "/off" +
                                                std::to_string(off >> 10);
                        Timing t;
#define UB_RUN(OP) run<OP>(cell, sink, clock_span, rec, e0, e1, tag)
                        switch (o) {
                            case kRed: t = UB_RUN(kRed); break;
                            case kAdd: t = UB_RUN(kAdd); break;
                            case kOr: t = UB_RUN(kOr); break;
                            case kExch: t = UB_RUN(kExch); break;
                            case kCas: t = UB_RUN(kCas); break;
                            case kAddAcqRel: t = UB_RUN(kAddAcqRel); break;
                            case kRed64: t = UB_RUN(kRed64); break;
                            case kAdd64: t = UB_RUN(kAdd64); break;
                            case kRef64: t = UB_RUN(kRef64); break;
                            case kRef64Used: t = UB_RUN(kRef64Used); break;
                            case kLd: t = UB_RUN(kLd); break;
                            case kRedLd: t = UB_RUN(kRedLd); break;
                            case kRedLdSec: t = UB_RUN(kRedLdSec); break;
                            case kRedLdLine: t = UB_RUN(kRedLdLine); break;
                            case kRedLdFar: t = UB_RUN(kRedLdFar); break;
                            case kAddLdSec: t = UB_RUN(kAddLdSec); break;
                            case kCasChain: t = UB_RUN(kCasChain); break;
                            case kCasFail: t = UB_RUN(kCasFail); break;
                            case kPairAcqRel: t = UB_RUN(kPairAcqRel); break;
                            case kPairRelaxed: t = UB_RUN(kPairRelaxed); break;
                            case kAddDep: t = UB_RUN(kAddDep); break;
                            case kAcqLdSec: t = UB_RUN(kAcqLdSec); break;
                            case kAcqLdSecWeak: t = UB_RUN(kAcqLdSecWeak); break;
                            case kPairAcqRelWeak: t = UB_RUN(kPairAcqRelWeak); break;
                            case kPairGapWeak: t = UB_RUN(kPairGapWeak); break;
                            case kPairPageWeak: t = UB_RUN(kPairPageWeak); break;
                            default: t = UB_RUN(kRedFence); break;
                        }
#undef UB_RUN
                        const double ms = t.ms;
                        const double ops = (double)w * lanes * iters;
                        const double ops_per_ns = ops / (ms * 1e6);
                        char va[32];
                        std::snprintf(va, sizeof(va), "0x%llx", (unsigned long long)(uintptr_t)cell.base);
                        ub::Json r;
                        r.kv("bench", "atomic_probe")
                            .kv("label", label)
                            .kv("git", GPU_UBENCH_GIT_REV)
                            .kv("gpu", prop.name)
                            .raw("device", dev_json)
                            .kv("sm_clock_khz", clock_khz)
                            .kv("sm_cycles_per_ns", t.sm_cycles_per_ns)
                            .kv("sm_clock_source", t.clock_source)
                            .kv("target", tgt)
                            .kv("n_targets", n_targets)
                            .kv("op", op)
                            .kv("lanes_per_warp", lanes)
                            .kv("warps", w)
                            .kv("iters", iters)
                            .kv("block", block)
                            .kv("offset_bytes", off)
                            .kv("target_base", va)
                            .kv("map", bam_map ? "bam" : "linear")
                            .kv("gap_cycles", gap_cycles)
                            .kv("nvtx", tag)
                            .kv("ms", ms)
                            .kv("ops_per_ns", ops_per_ns)
                            .kv("ops_per_ns_per_target", ops_per_ns / n_targets)
                            .kv("ops_per_sm_cycle_per_target",
                                t.sm_cycles_per_ns > 0 ? ops_per_ns / n_targets / t.sm_cycles_per_ns : 0.0);
                        if (records) {  // each warp: SM cycles, SM, and ns from the earliest warp's start
                            UB_CHECK(cudaMemcpy(h_cycles.data(), rec.cycles, w * sizeof(unsigned long long),
                                                cudaMemcpyDeviceToHost));
                            UB_CHECK(cudaMemcpy(h_sm.data(), rec.sm, w * sizeof(unsigned int), cudaMemcpyDeviceToHost));
                            UB_CHECK(cudaMemcpy(h_ns.data(), rec.ns,
                                                (size_t)w * (kChunks + 1) * sizeof(unsigned long long),
                                                cudaMemcpyDeviceToHost));
                            unsigned long long t_min = ~0ull;
                            for (uint32_t i = 0; i < w; i++) t_min = std::min(t_min, h_ns[(size_t)i * (kChunks + 1)]);
                            std::ostringstream cy, sm, ns;
                            for (uint32_t i = 0; i < w; i++) {
                                cy << (i ? "," : "[") << h_cycles[i];
                                sm << (i ? "," : "[") << h_sm[i];
                                ns << (i ? ",[" : "[[");
                                for (int c = 0; c <= kChunks; c++)
                                    ns << (c ? "," : "") << h_ns[(size_t)i * (kChunks + 1) + c] - t_min;
                                ns << "]";
                            }
                            cy << "]";
                            sm << "]";
                            ns << "]";
                            r.kv("chunks", kChunks).raw("warp_cycles", cy.str()).raw("warp_sm", sm.str())
                                .raw("warp_ns", ns.str());
                        }
                        r.raw("cmdline", args.cmdline_json()).raw("env", ub::env_json());
                        ub::emit(r.str(), out);
                    }
                }
            }
        }
    }
    return 0;
}

int main(int argc, char** argv) {
    return ub::guarded_main("atomic_probe", [&] { return run_all(argc, argv); });
}
