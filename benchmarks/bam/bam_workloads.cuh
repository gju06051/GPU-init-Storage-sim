// Device side of the BaM ports of the benchmark workloads (benchmarks/0X_*).
//
// Every kernel is templated on an accessor for its storage-backed arrays:
// Direct<T> reads a plain device array (the "direct" baseline), Bam<T> reads
// through BaM's array_d_t<T> (page cache + NVMe queues). The arithmetic order
// is fixed so that scripts/bam_reference.py reproduces results bit for bit:
// squared L2 uses separately rounded __fsub_rn/__fmul_rn/__fadd_rn, lane l
// takes components l, l+32, ..., then an xor butterfly 16, 8, 4, 2, 1.
#pragma once

#include <climits>
#include <cstdint>

namespace bw {

constexpr unsigned kFull = 0xffffffffu;
constexpr int kMaxDim = 256;           // query registers per lane: kMaxDim / 32
constexpr int kQRegs = kMaxDim / 32;
constexpr int kMaxFanout = 32;
constexpr int kMaxItopk = 128;

// BW_SIM_WORKAROUNDS=0 (default since 2026-10-05) uses the native instructions, which main's
// simulator runs correctly (fix/gids-sim-correctness); 1 keeps the forms that avoid what the
// bench-sim simulator (5eca991) executed wrongly. Both give the same bits on the RTX 3090 and
// on main's simulator (16, 17, 24, 27, 30: results/*/{ubench,gids}/*noworkaround).
#ifndef BW_SIM_WORKAROUNDS
#define BW_SIM_WORKAROUNDS 0
#endif

// 64-bit integers to double through 32-bit halves: one rounding of the exact sum, so the
// same value as cvt.rn.f64.u64. The bench-sim simulator's cvt.rn.f64.u64 / .s64 read the
// destination register instead of the source and gave 0 (sim_int_note.md).
__device__ __forceinline__ double u64_to_f64(uint64_t v) {
#if BW_SIM_WORKAROUNDS
    return __dadd_rn(__dmul_rn((double)(uint32_t)(v >> 32), 4294967296.0), (double)(uint32_t)v);
#else
    return __ull2double_rn(v);
#endif
}

__device__ __forceinline__ double s64_to_f64(int64_t v) {
#if BW_SIM_WORKAROUNDS
    return v < 0 ? -u64_to_f64(0ull - (uint64_t)v) : u64_to_f64((uint64_t)v);
#else
    return __ll2double_rn(v);
#endif
}

template <class T>
struct Direct {
    const T* p;
    __device__ __forceinline__ T operator[](uint64_t i) const { return p[i]; }
};

#ifdef BW_HAVE_BAM
// Read-only BaM access: array_d_t::operator[] const is seq_read (warp-coalesced
// per page, no DIRTY marking).
template <class T>
struct Bam {
    array_d_t<T>* a;
    __device__ __forceinline__ T operator[](uint64_t i) const { return (*a)[i]; }
};
#endif

__device__ __forceinline__ uint32_t lane_id_() { return threadIdx.x & 31; }
__device__ __forceinline__ uint64_t global_warp() { return (blockIdx.x * (uint64_t)blockDim.x + threadIdx.x) >> 5; }
__device__ __forceinline__ uint64_t warp_stride() { return ((uint64_t)gridDim.x * blockDim.x) >> 5; }
__device__ __forceinline__ uint64_t global_thread() { return blockIdx.x * (uint64_t)blockDim.x + threadIdx.x; }
__device__ __forceinline__ uint64_t thread_stride() { return (uint64_t)gridDim.x * blockDim.x; }

// splitmix64 finalizer; bam_reference.mix64.
__host__ __device__ __forceinline__ uint64_t mix64(uint64_t x) {
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ull;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBull;
    return x ^ (x >> 31);
}

#if defined(BW_HAVE_BAM) && defined(BW_PAGE_TRACE)
// Page-reference trace (bam/working_set_20261026.md): the BaM cache's references -- BaM's coalesce_page calls
// bw_page_trace (below) in the master lane of every coalesced access (bam_emu/patches/experiments/page_trace.patch)
// -- of the sampled pages, in the order they pass a global counter. A page is the cache's key: the range id (one
// range per storage array, < 32) and the page within the range (< 2^26). Spatial sampling, up to kTraceSamples
// samples at once (one per page size, e.g. 4 KiB, 64 KiB and 2 MiB units): sample s holds the units of
// 2^unit_shift[s] pages of one range whose salted hash has its low bits zero, R_s = 2^-bits; a reference is
// recorded once if its page is in any sample. The hook is inlined into every BaM kernel, so it is kept lean on
// registers (a 32-bit hash, the raw clock, counters at fixed addresses): past 128 registers a thread, more of them
// cost resident blocks.
constexpr uint32_t kTraceSamples = 3;
struct PageTrace {
    unsigned long long* buf;  // per record: range << 26 | page (low 32 bits) | globaltimer >> 10 (high 32: 1.024 us)
    unsigned long long cap;   // records kept a pass; past it they are counted, not stored
    // a salt's top bit keeps unit ^ salt nonzero for every real unit (fmix32(0) = 0 would sample that unit at
    // every R); a sample that is off has mask ~0
    uint32_t sample_mask[kTraceSamples], unit_shift[kTraceSamples], salt[kTraceSamples];
};
constexpr uint32_t kTraceSlots = 128, kTraceStride = 16;  // one 128-byte line per SM slot, a counter per range
__device__ PageTrace g_page_trace;
__device__ unsigned long long g_trace_count;  // sampled references of the pass
// every reference of the pass, per SM slot and range (range % kTraceStride)
__device__ unsigned long long g_trace_refs[kTraceSlots * kTraceStride];

// murmur3's 32-bit finalizer
__device__ __forceinline__ uint32_t fmix32(uint32_t h) {
    h ^= h >> 16;
    h *= 0x85ebca6bu;
    h ^= h >> 13;
    h *= 0xc2b2ae35u;
    return h ^ (h >> 16);
}

// Starts a pass's trace on the work stream: empty counters.
__global__ void trace_begin() {
    for (uint32_t s = 0; s < kTraceSlots * kTraceStride; s++) g_trace_refs[s] = 0;
    g_trace_count = 0;
}
#endif

// (distance, key) order used by every top-k: smaller distance, then smaller key.
__device__ __forceinline__ bool pair_less(float da, uint64_t ka, float db, uint64_t kb) {
    return da < db || (da == db && ka < kb);
}

__device__ __forceinline__ void warp_min_pair(float& d, uint64_t& k) {
    for (int m = 16; m; m >>= 1) {
        const float od = __shfl_xor_sync(kFull, d, m);
        const uint64_t ok = __shfl_xor_sync(kFull, k, m);
        if (pair_less(od, ok, d, k)) d = od, k = ok;
    }
}

__device__ __forceinline__ void load_query(float (&q)[kQRegs], const float* query, uint32_t dim) {
    for (int t = 0; t < kQRegs; t++) {
        const uint32_t j = lane_id_() + 32 * t;
        q[t] = j < dim ? query[j] : 0.f;
    }
}

// Squared L2 between the warp's query and row elements [base, base + dim) of x;
// warp-collective, every lane gets the result.
template <class A>
__device__ __forceinline__ float warp_l2(const float (&q)[kQRegs], const A& x, uint64_t base, uint32_t dim) {
    float acc = 0.f;
    for (int t = 0; t < kQRegs; t++) {
        const uint32_t j = lane_id_() + 32 * t;
        if (32 * t >= dim) break;
        if (j < dim) {
            const float d = __fsub_rn(q[t], x[base + j]);
            acc = __fadd_rn(acc, __fmul_rn(d, d));
        }
    }
    for (int m = 16; m; m >>= 1) acc = __fadd_rn(acc, __shfl_xor_sync(kFull, acc, m));
    return acc;
}

// k smallest (distance, key) pairs of n candidates, by k rounds of a warp-wide
// minimum above the previous pick; keys must be distinct. Lane 0 writes.
__device__ void warp_select(const float* dist, const uint64_t* key, uint32_t n, uint32_t k, float* out_d,
                            uint64_t* out_k) {
    float last_d = -__int_as_float(0x7f800000);  // -inf
    uint64_t last_k = 0;
    bool first = true;
    for (uint32_t r = 0; r < k; r++) {
        float best_d = __int_as_float(0x7f800000);
        uint64_t best_k = ~0ull;
        for (uint32_t i = lane_id_(); i < n; i += 32) {
            const float d = dist[i];
            const uint64_t kk = key[i];
            if ((first || pair_less(last_d, last_k, d, kk)) && pair_less(d, kk, best_d, best_k)) best_d = d, best_k = kk;
        }
        warp_min_pair(best_d, best_k);
        if (lane_id_() == 0) out_d[r] = best_d, out_k[r] = best_k;
        last_d = best_d, last_k = best_k, first = false;
    }
}

// A row of a (possibly storage-backed) table into registers, lane l holding
// components l, l+32, ...: the warp_l2 operand layout.
template <class A>
__device__ __forceinline__ void load_row(float (&x)[kQRegs], const A& table, uint64_t base, uint32_t dim) {
    for (int t = 0; t < kQRegs; t++) {
        const uint32_t j = lane_id_() + 32 * t;
        if (32 * t >= dim) break;
        x[t] = j < dim ? table[base + j] : 0.f;
    }
}

// warp_select with the candidate index as key.
__device__ void warp_select_index(const float* dist, uint32_t n, uint32_t k, float* out_d, int64_t* out_k) {
    float last_d = 0.f;
    uint64_t last_k = 0;
    for (uint32_t r = 0; r < k; r++) {
        float best_d = __int_as_float(0x7f800000);
        uint64_t best_k = ~0ull;
        for (uint32_t i = lane_id_(); i < n; i += 32)
            if ((r == 0 || pair_less(last_d, last_k, dist[i], i)) && pair_less(dist[i], i, best_d, best_k))
                best_d = dist[i], best_k = i;
        warp_min_pair(best_d, best_k);
        if (lane_id_() == 0) out_d[r] = best_d, out_k[r] = (int64_t)best_k;
        last_d = best_d, last_k = best_k;
    }
}

// ---------------------------------------------------------------- 01 refine
// One warp per (query, candidate): exact distance of the candidate's row.
template <class A>
__global__ void refine_distances(A vectors, const float* queries, const int64_t* candidates, uint32_t n_queries,
                                 uint32_t n_cand, uint32_t dim, float* dist) {
    float q[kQRegs];
    for (uint64_t w = global_warp(); w < (uint64_t)n_queries * n_cand; w += warp_stride()) {
        const uint64_t qi = w / n_cand;
        load_query(q, queries + qi * dim, dim);
        const float d = warp_l2(q, vectors, (uint64_t)candidates[w] * dim, dim);
        if (lane_id_() == 0) dist[w] = d;
    }
}

__global__ void refine_select(const float* dist, const int64_t* candidates, uint32_t n_queries, uint32_t n_cand,
                              uint32_t k, float* out_d, int64_t* out_ids) {
    for (uint64_t qi = global_warp(); qi < n_queries; qi += warp_stride())
        warp_select(dist + qi * n_cand, reinterpret_cast<const uint64_t*>(candidates + qi * n_cand), n_cand, k,
                    out_d + qi * k, reinterpret_cast<uint64_t*>(out_ids + qi * k));
}

// -------------------------------------------------------------- 02 IVF-Flat
// Coarse step: one warp per query scores every center and keeps n_probes lists
// (ties by list id); probe_base[q * n_probes + p] is where that list's padded
// rows start in the query's candidate buffer.
__global__ void ivf_coarse(const float* queries, const float* centers, const int64_t* list_offsets,
                           uint32_t n_queries, uint32_t n_lists, uint32_t n_probes, uint32_t dim, float* center_dist,
                           uint32_t* probes, uint64_t* probe_base, uint64_t* query_rows) {
    float q[kQRegs];
    const Direct<float> c{centers};
    for (uint64_t qi = global_warp(); qi < n_queries; qi += warp_stride()) {
        load_query(q, queries + qi * dim, dim);
        float* cd = center_dist + qi * n_lists;
        for (uint32_t l = 0; l < n_lists; l++) {
            const float d = warp_l2(q, c, (uint64_t)l * dim, dim);
            if (lane_id_() == 0) cd[l] = d;
        }
        __syncwarp();
        // list ids as keys: a small per-warp scratch is avoided by recomputing them
        float last_d = 0.f;
        uint64_t last_k = 0;
        uint64_t base = 0;
        for (uint32_t r = 0; r < n_probes; r++) {
            float best_d = __int_as_float(0x7f800000);
            uint64_t best_k = ~0ull;
            for (uint32_t l = lane_id_(); l < n_lists; l += 32)
                if ((r == 0 || pair_less(last_d, last_k, cd[l], l)) && pair_less(cd[l], l, best_d, best_k))
                    best_d = cd[l], best_k = l;
            warp_min_pair(best_d, best_k);
            if (lane_id_() == 0) {
                probes[qi * n_probes + r] = (uint32_t)best_k;
                probe_base[qi * n_probes + r] = base;
            }
            base += (uint64_t)(list_offsets[best_k + 1] - list_offsets[best_k]);
            last_d = best_d, last_k = best_k;
        }
        if (lane_id_() == 0) query_rows[qi] = base;
    }
}

// Work items of the scan are (query, probe, 32-row group); item_start[i] is the
// first item of (query, probe) pair i = q * n_probes + p, item_start[n] the total.
__global__ void ivf_items(const uint32_t* probes, const int64_t* list_offsets, uint32_t n_pairs, uint64_t* item_start) {
    if (global_thread() != 0) return;
    uint64_t s = 0;
    for (uint32_t i = 0; i < n_pairs; i++) {
        item_start[i] = s;
        const uint32_t l = probes[i];
        s += (uint64_t)(list_offsets[l + 1] - list_offsets[l]) / 32;
    }
    item_start[n_pairs] = s;
}

// Interleaved scan, as cuVS lays lists out: a warp takes one 32-row group of a
// probed list; lane l owns row l and reads chunks of veclen components at
// (chunk * 32 + l) * veclen, so each warp load is contiguous. Distances are a
// sequential float32 sum over components (bam_reference.seq_l2).
template <class A>
__global__ void ivf_scan(A list_data, const float* queries, const int64_t* list_offsets, const uint32_t* list_sizes,
                         const uint32_t* probes, const uint64_t* probe_base, const uint64_t* item_start,
                         uint32_t n_pairs, uint32_t n_probes, uint32_t dim, uint32_t veclen, uint64_t buffer_stride,
                         float* cand_dist, uint64_t* cand_pos) {
    extern __shared__ float s_query[];  // one query per warp
    float* sq = s_query + (threadIdx.x >> 5) * dim;
    const uint32_t lane = lane_id_();
    const uint64_t n_items = item_start[n_pairs];
    for (uint64_t w = global_warp(); w < n_items; w += warp_stride()) {
        uint32_t lo = 0, hi = n_pairs;  // last pair whose first item is <= w
        while (hi - lo > 1) {
            const uint32_t mid = (lo + hi) / 2;
            if (item_start[mid] <= w) lo = mid;
            else hi = mid;
        }
        const uint32_t pair = lo, qi = pair / n_probes;
        const uint64_t g = w - item_start[pair];
        for (uint32_t j = lane; j < dim; j += 32) sq[j] = queries[(uint64_t)qi * dim + j];
        __syncwarp();
        const uint32_t l = probes[pair];
        const uint64_t row = (uint64_t)list_offsets[l] + g * 32 + lane;  // padded global row
        const uint64_t group_base = ((uint64_t)list_offsets[l] + g * 32) * dim;
        float acc = 0.f;
        for (uint32_t c = 0; c < dim / veclen; c++)
            for (uint32_t v = 0; v < veclen; v++) {
                const float d = __fsub_rn(sq[c * veclen + v], list_data[group_base + ((uint64_t)c * 32 + lane) * veclen + v]);
                acc = __fadd_rn(acc, __fmul_rn(d, d));
            }
        const bool valid = g * 32 + lane < list_sizes[l];
        const uint64_t slot = (uint64_t)qi * buffer_stride + probe_base[pair] + g * 32 + lane;
        cand_dist[slot] = valid ? acc : __int_as_float(0x7f800000);
        cand_pos[slot] = valid ? row : ~0ull - row;  // invalid rows sort last and stay distinct
        __syncwarp();
    }
}

template <class A>
__global__ void ivf_select(A list_indices, const float* cand_dist, const uint64_t* cand_pos, const uint64_t* query_rows,
                           uint32_t n_queries, uint64_t buffer_stride, uint64_t padded_rows, uint32_t k, float* out_d,
                           uint64_t* out_pos, int64_t* out_ids) {
    for (uint64_t qi = global_warp(); qi < n_queries; qi += warp_stride()) {
        warp_select(cand_dist + qi * buffer_stride, cand_pos + qi * buffer_stride, (uint32_t)query_rows[qi], k,
                    out_d + qi * k, out_pos + qi * k);
        __syncwarp();
        // map padded positions to dataset ids through the stored list indices
        const uint32_t lane = lane_id_();
        if (lane < k) {
            const uint64_t pos = out_pos[qi * k + lane];
            out_ids[qi * k + lane] = pos < padded_rows ? list_indices[pos] : -1;
        }
        __syncwarp();
    }
}

// ------------------------------------------------------ 03 CAGRA-graph proxy
// One warp per query: best-first search over the CAGRA graph (search width 1),
// itopk candidates ordered by (distance, id), visited bitmap per query.
// The candidate list lives in global scratch, not shared memory: GPGPU-Sim keeps
// the carry of 32-bit adds in the upper register bits and the GIDS ld/st use
// 64-bit addresses, so the compiler's wrapping shared-address arithmetic in the
// insertion shift would hit the wrong shared words (sim_check.cu, sim_addr_note.md).
struct SearchStats {
    uint32_t iterations, evaluations;
};

template <class AV, class AG>
__global__ void graph_search(AV vectors, AG graph, const float* queries, uint32_t n_queries, uint32_t n_rows,
                             uint32_t dim, uint32_t degree, uint32_t itopk, uint32_t n_seeds, uint32_t max_iterations,
                             uint64_t salt, uint32_t k, uint32_t* visited, float* cand_d, uint32_t* cand_id,
                             uint32_t* cand_ex, float* out_d, int64_t* out_ids, SearchStats* stats) {
    const uint32_t lane = lane_id_();
    float q[kQRegs];
    for (uint64_t qi = global_warp(); qi < n_queries; qi += warp_stride()) {
        float* cd = cand_d + qi * itopk;
        uint32_t* cid = cand_id + qi * itopk;
        uint32_t* cex = cand_ex + qi * itopk;  // explored flags
        load_query(q, queries + qi * dim, dim);
        uint32_t* vis = visited + qi * ((n_rows + 31) / 32);
        uint32_t count = 0, evals = 0, iterations = 0;
        // scores the lanes' nodes not visited before and inserts them in order
        auto score = [&](uint32_t node, bool valid) {
            bool fresh = false;
            if (valid) fresh = !(atomicOr(vis + (node >> 5), 1u << (node & 31)) & (1u << (node & 31)));
            uint32_t mask = __ballot_sync(kFull, fresh);
            evals += __popc(mask);
            while (mask) {
                const int src = __ffs(mask) - 1;
                mask &= mask - 1;
                const uint32_t nb = __shfl_sync(kFull, node, src);
                const float d = warp_l2(q, vectors, (uint64_t)nb * dim, dim);
                if (lane == 0 && (count < itopk || pair_less(d, nb, cd[count - 1], cid[count - 1]))) {
                    uint32_t pos = count < itopk ? count++ : itopk - 1;
                    while (pos > 0 && pair_less(d, nb, cd[pos - 1], cid[pos - 1])) {
                        cd[pos] = cd[pos - 1], cid[pos] = cid[pos - 1], cex[pos] = cex[pos - 1];
                        pos--;
                    }
                    cd[pos] = d, cid[pos] = nb, cex[pos] = 0;
                }
                __syncwarp();
                count = __shfl_sync(kFull, count, 0);
            }
        };
        for (uint32_t j0 = 0; j0 < n_seeds; j0 += 32) {
            const uint32_t j = j0 + lane;
            const uint32_t node = (uint32_t)(mix64(salt + qi * 0x9E3779B97F4A7C15ull + j) % n_rows);
            score(node, j < n_seeds);
        }
        while (iterations < max_iterations) {
            int next = -1;
            if (lane == 0)
                for (uint32_t i = 0; i < count; i++)
                    if (!cex[i]) {
                        next = (int)i;
                        cex[i] = 1;
                        break;
                    }
            next = __shfl_sync(kFull, next, 0);
            if (next < 0) break;
            __syncwarp();
            const uint32_t node = cid[next];
            for (uint32_t e0 = 0; e0 < degree; e0 += 32) {
                const uint32_t e = e0 + lane;
                const uint32_t nb = e < degree ? graph[(uint64_t)node * degree + e] : 0u;
                score(nb, e < degree && nb < n_rows);
            }
            iterations++;
        }
        __syncwarp();
        if (lane < k) {
            out_d[qi * k + lane] = cd[lane];
            out_ids[qi * k + lane] = cid[lane];
        }
        if (lane == 0) stats[qi] = {iterations, evals};
        __syncwarp();
    }
}

// --------------------------------------------- ordered stream compaction
// flag(i) decides membership; three kernels keep rows in ascending order:
// per-tile counts, an exclusive scan of the counts, then per-tile scatter.
constexpr uint32_t kTileItems = 4;  // rows per thread per tile

__device__ __forceinline__ uint32_t block_exclusive(uint32_t flag, uint32_t* s_warp, uint32_t& total) {
    const uint32_t lane = lane_id_(), warp = threadIdx.x >> 5, n_warps = blockDim.x >> 5;
    const uint32_t ballot = __ballot_sync(kFull, flag);
    if (lane == 0) s_warp[warp] = __popc(ballot);
    __syncthreads();
    uint32_t before = 0;
    total = 0;
    for (uint32_t w = 0; w < n_warps; w++) {
        if (w < warp) before += s_warp[w];
        total += s_warp[w];
    }
    __syncthreads();
    return before + __popc(ballot & ((1u << lane) - 1));
}

template <class Flag>
__global__ void compact_count(Flag flag, uint64_t n, uint32_t* tile_counts) {
    __shared__ uint32_t s_warp[32];
    const uint64_t tile = (uint64_t)blockDim.x * kTileItems;
    for (uint64_t b = blockIdx.x; b * tile < n; b += gridDim.x) {
        uint32_t sum = 0;
        for (uint32_t it = 0; it < kTileItems; it++) {
            const uint64_t i = b * tile + (uint64_t)it * blockDim.x + threadIdx.x;
            uint32_t total;
            block_exclusive(i < n && flag(i), s_warp, total);
            sum += total;
        }
        if (threadIdx.x == 0) tile_counts[b] = sum;
    }
}

// Exclusive scan by one thread; `n` is a device value so that pipelines whose
// sizes depend on earlier kernels need no host round trip.
__global__ void exclusive_scan_serial(const uint32_t* in, const uint64_t* n, uint64_t* out, uint64_t* total) {
    if (global_thread() != 0) return;
    uint64_t s = 0;
    for (uint64_t i = 0; i < *n; i++) out[i] = s, s += in[i];
    *total = s;
}

__global__ void set_u64(uint64_t* dst, uint64_t value) {
    if (global_thread() == 0) *dst = value;
}

__global__ void fill_i64(int64_t* dst, uint64_t n, int64_t value) {
    for (uint64_t i = global_thread(); i < n; i += thread_stride()) dst[i] = value;
}

template <class Flag, class Emit>
__global__ void compact_scatter(Flag flag, uint64_t n, const uint64_t* tile_offsets, Emit emit) {
    __shared__ uint32_t s_warp[32];
    const uint64_t tile = (uint64_t)blockDim.x * kTileItems;
    for (uint64_t b = blockIdx.x; b * tile < n; b += gridDim.x) {
        uint64_t base = tile_offsets[b];
        for (uint32_t it = 0; it < kTileItems; it++) {
            const uint64_t i = b * tile + (uint64_t)it * blockDim.x + threadIdx.x;
            const bool f = i < n && flag(i);
            uint32_t total;
            const uint32_t pos = block_exclusive(f, s_warp, total);
            if (f) emit(base + pos, i);
            base += total;
        }
    }
}

// ------------------------------------------------------- 04 filter -> gather
struct LessThan {
    const int32_t* pred;
    int32_t threshold;
    __device__ bool operator()(uint64_t i) const { return pred[i] < threshold; }
};

struct EmitIndex {
    int64_t* out;
    __device__ void operator()(uint64_t pos, uint64_t i) const { out[pos] = (int64_t)i; }
};

// Columnar gather: thread per (column, selected row); column c of the stored
// table starts at element c * n_rows.
template <class A>
__global__ void gather_columns(A table, uint64_t n_rows, uint32_t n_cols, const int64_t* rows, const uint64_t* n_sel,
                               int64_t* out) {
    const uint64_t n = *n_sel;
    for (uint64_t t = global_thread(); t < n * n_cols; t += thread_stride()) {
        const uint64_t c = t / n, r = t % n;
        out[c * n + r] = table[c * n_rows + (uint64_t)rows[r]];
    }
}

// --------------------------------------------------------- 05 join -> gather
// Open addressing over the dimension keys (linear probing, power-of-two size);
// slot value = dimension row, empty = -1.
__global__ void hash_build(const int64_t* keys, uint64_t n, int64_t* slot_keys, int64_t* slot_rows, uint64_t mask) {
    for (uint64_t i = global_thread(); i < n; i += thread_stride()) {
        uint64_t s = mix64((uint64_t)keys[i]) & mask;
        for (;;) {
            const unsigned long long prev =
                atomicCAS(reinterpret_cast<unsigned long long*>(slot_keys + s), (unsigned long long)INT64_MIN,
                          (unsigned long long)keys[i]);
            if (prev == (unsigned long long)INT64_MIN) {
                slot_rows[s] = (int64_t)i;
                break;
            }
            s = (s + 1) & mask;
        }
    }
}

// Probe side scans the fact keys from storage; match[i] = dimension row or -1.
template <class A>
__global__ void hash_probe(A fact_keys, uint64_t n, const int64_t* slot_keys, const int64_t* slot_rows, uint64_t mask,
                           int64_t* keys_out, int64_t* match) {
    for (uint64_t i = global_thread(); i < n; i += thread_stride()) {
        const int64_t key = fact_keys[i];
        uint64_t s = mix64((uint64_t)key) & mask;
        int64_t row = -1;
        for (;;) {
            const int64_t k = slot_keys[s];
            if (k == key) {
                row = slot_rows[s];
                break;
            }
            if (k == INT64_MIN) break;
            s = (s + 1) & mask;
        }
        keys_out[i] = key;
        match[i] = row;
    }
}

struct Matched {
    const int64_t* match;
    __device__ bool operator()(uint64_t i) const { return match[i] >= 0; }
};

// Output columns: row_id, key, payload..., dimension value (canonical row order).
template <class A>
__global__ void join_gather(A payload, uint64_t n_rows, uint32_t n_cols, const int64_t* rows, const uint64_t* n_out,
                            const int64_t* keys, const int64_t* match, const int64_t* dim_values, int64_t* out) {
    const uint64_t n = *n_out, width = n_cols + 3;
    for (uint64_t t = global_thread(); t < n * width; t += thread_stride()) {
        const uint64_t c = t / n, r = t % n, row = (uint64_t)rows[r];
        int64_t v;
        if (c == 0) v = (int64_t)row;
        else if (c == 1) v = keys[row];
        else if (c < width - 1) v = payload[(c - 2) * n_rows + row];
        else v = dim_values[match[row]];
        out[c * n + r] = v;
    }
}

// --------------------------------------- 06 neighbor sampling -> feature gather
template <class A>
__global__ void gather_rows(A table, uint32_t width, const int64_t* rows, const uint64_t* n_rows, float* out) {
    const uint64_t n = *n_rows;
    for (uint64_t w = global_warp(); w < n; w += warp_stride())
        for (uint32_t j = lane_id_(); j < width; j += 32) out[w * width + j] = table[(uint64_t)rows[w] * width + j];
}

__global__ void sample_counts(const int64_t* frontier, const uint64_t* n_frontier, const int64_t* offsets,
                              uint32_t fanout, uint32_t* counts) {
    for (uint64_t s = global_thread(); s < *n_frontier; s += thread_stride()) {
        const int64_t v = frontier[s];
        const int64_t degree = offsets[v + 1] - offsets[v];
        counts[s] = (uint32_t)(degree < (int64_t)fanout ? degree : (int64_t)fanout);
    }
}

// Thread per frontier slot: Floyd's distinct positions (bam_reference.floyd_positions),
// then the neighbor ids are read from storage.
template <class A>
__global__ void sample_hop(A indices, const int64_t* frontier, const uint64_t* n_frontier, const int64_t* offsets,
                           const uint64_t* out_base, uint32_t fanout, uint32_t hop, uint64_t salt, int64_t* edges,
                           const uint64_t* edge_count, int64_t* next) {
    const uint64_t edge_base = *edge_count;
    for (uint64_t s = global_thread(); s < *n_frontier; s += thread_stride()) {
        const int64_t v = frontier[s];
        const int64_t start = offsets[v];
        const uint32_t degree = (uint32_t)(offsets[v + 1] - start);
        uint32_t pos[kMaxFanout];
        uint32_t cnt = 0;
        if (degree <= fanout) {
            for (; cnt < degree; cnt++) pos[cnt] = cnt;
        } else {
            const uint64_t key = mix64(salt + hop * 0xD1B54A32D192ED03ull + s * 0x9E3779B97F4A7C15ull + (uint64_t)v);
            for (uint32_t j = degree - fanout; j < degree; j++) {
                const uint32_t t = (uint32_t)(mix64(key + j) % (j + 1));
                bool taken = false;
                for (uint32_t c = 0; c < cnt; c++) taken |= pos[c] == t;
                pos[cnt++] = taken ? j : t;
            }
        }
        const uint64_t base = out_base[s];
        for (uint32_t c = 0; c < cnt; c++) {
            const int64_t minor = indices[(uint64_t)(start + pos[c])];
            int64_t* e = edges + 3 * (edge_base + base + c);
            e[0] = hop, e[1] = v, e[2] = minor;
            next[base + c] = minor;
        }
    }
}

__global__ void mark_nodes(const int64_t* nodes, const uint64_t* n, uint32_t* bitmap) {
    for (uint64_t i = global_thread(); i < *n; i += thread_stride())
        atomicOr(bitmap + (nodes[i] >> 5), 1u << (nodes[i] & 31));
}

// After a hop: its samples are the next frontier and follow the earlier edges.
__global__ void hop_advance(uint64_t* edge_count, const uint64_t* hop_total, uint64_t* n_frontier) {
    if (global_thread() != 0) return;
    *edge_count += *hop_total;
    *n_frontier = *hop_total;
}

struct BitSet {
    const uint32_t* bits;
    __device__ bool operator()(uint64_t i) const { return bits[i >> 5] >> (i & 31) & 1u; }
};

// ------------------------------------------------------- 07 LZ4 decompression
// Stage: a warp copies one compressed chunk from storage into a device buffer,
// 8 B words (chunks start 16 B aligned in the stored blob).
template <class A>
__global__ void stage_chunks(A blob_words, const int64_t* comp_offsets, const int64_t* comp_sizes, uint32_t n_chunks,
                             uint64_t* staging, const int64_t* staging_offsets) {
    for (uint64_t c = global_warp(); c < n_chunks; c += warp_stride()) {
        const uint64_t first = (uint64_t)comp_offsets[c] / 8, words = ((uint64_t)comp_sizes[c] + 7) / 8;
        uint64_t* dst = staging + (uint64_t)staging_offsets[c] / 8;
        for (uint64_t w = lane_id_(); w < words; w += 32) dst[w] = blob_words[first + w];
    }
}

// Raw LZ4 block decode (public block format), a warp per chunk: lane 0 parses
// tokens, all lanes copy literals and matches; a match copies in rounds of at
// most `offset` bytes so overlapping matches read only finished bytes.
__global__ void lz4_decode(const uint8_t* staging, const int64_t* staging_offsets, const int64_t* comp_sizes,
                           const int64_t* raw_offsets, const int64_t* raw_sizes, uint32_t n_chunks, uint8_t* out,
                           int32_t* status) {
    const uint32_t lane = lane_id_();
    for (uint64_t c = global_warp(); c < n_chunks; c += warp_stride()) {
        const uint8_t* src = staging + staging_offsets[c];
        const uint64_t n_src = (uint64_t)comp_sizes[c], limit = (uint64_t)raw_sizes[c];
        uint8_t* dst = out + raw_offsets[c];
        uint64_t ip = 0, op = 0;
        int32_t err = 0;
        while (ip < n_src && !err) {
            uint64_t lit = 0, mlen = 0, offset = 0, next_ip = 0;
            if (lane == 0) {
                uint64_t i = ip;
                const uint8_t token = src[i++];
                lit = token >> 4;
                if (lit == 15)
                    for (uint8_t b = 255; b == 255 && i < n_src;) lit += (b = src[i++]);
                const uint64_t lit_at = i;
                i += lit;
                if (i < n_src) {
                    offset = src[i] | (uint64_t)src[i + 1] << 8;
                    i += 2;
                    mlen = token & 15;
                    if (mlen == 15)
                        for (uint8_t b = 255; b == 255 && i < n_src;) mlen += (b = src[i++]);
                    mlen += 4;
                }
                next_ip = i;
                ip = lit_at;  // literals start
            }
            lit = __shfl_sync(kFull, lit, 0);
            mlen = __shfl_sync(kFull, mlen, 0);
            offset = __shfl_sync(kFull, offset, 0);
            next_ip = __shfl_sync(kFull, next_ip, 0);
            ip = __shfl_sync(kFull, ip, 0);
            if (op + lit + mlen > limit || (mlen && (offset == 0 || offset > op + lit))) {
                err = 1;
                break;
            }
            for (uint64_t j = lane; j < lit; j += 32) dst[op + j] = src[ip + j];
            op += lit;
            __syncwarp();
            for (uint64_t done = 0; done < mlen;) {
                const uint64_t round = offset < mlen - done ? offset : mlen - done;
                for (uint64_t j = lane; j < round; j += 32) dst[op + done + j] = dst[op + done + j - offset];
                __syncwarp();
                done += round;
            }
            op += mlen;
            ip = next_ip;
        }
        if (lane == 0) status[c] = err ? -1 : (int32_t)(op == limit ? 0 : 2);
    }
}

// ------------------------------------------------------ 08 brute-force kNN
// Streams the table once: a warp loads one row from storage and scores it
// against every query; dist is query-major [n_queries][n_rows].
template <class A>
__global__ void knn_scan(A vectors, const float* queries, uint32_t n_rows, uint32_t n_queries, uint32_t dim,
                         float* dist) {
    float x[kQRegs];
    const Direct<float> qs{queries};
    for (uint64_t r = global_warp(); r < n_rows; r += warp_stride()) {
        load_row(x, vectors, r * dim, dim);
        for (uint32_t q = 0; q < n_queries; q++) {
            const float d = warp_l2(x, qs, (uint64_t)q * dim, dim);
            if (lane_id_() == 0) dist[(uint64_t)q * n_rows + r] = d;
        }
    }
}

__global__ void knn_select(const float* dist, uint32_t n_rows, uint32_t n_queries, uint32_t k, float* out_d,
                           int64_t* out_ids) {
    for (uint64_t q = global_warp(); q < n_queries; q += warp_stride())
        warp_select_index(dist + q * n_rows, n_rows, k, out_d + q * k, out_ids + q * k);
}

// ------------------------------------------------------- 09 groupby aggregate
// Keys and values stream from storage; groups live in a native open-addressing
// table (empty slot = INT64_MIN). Integer atomics keep every aggregate exact
// whatever the arrival order.
__device__ __forceinline__ uint64_t group_slot(int64_t* slot_keys, uint64_t mask, int64_t key) {
    uint64_t s = mix64((uint64_t)key) & mask;
    for (;;) {
        const long long prev = (long long)atomicCAS(reinterpret_cast<unsigned long long*>(slot_keys + s),
                                                    (unsigned long long)INT64_MIN, (unsigned long long)key);
        if (prev == INT64_MIN || prev == key) return s;
        s = (s + 1) & mask;
    }
}

template <class AK, class AV>
__global__ void groupby_agg(AK keys, AV values, uint64_t n, int64_t* slot_keys, uint64_t mask,
                            unsigned long long* sum, unsigned long long* count, long long* mn, long long* mx) {
    for (uint64_t i = global_thread(); i < n; i += thread_stride()) {
        const int64_t key = keys[i], v = values[i];
        const uint64_t s = group_slot(slot_keys, mask, key);
        atomicAdd(sum + s, (unsigned long long)v);
        atomicAdd(count + s, 1ull);
        atomicMin(mn + s, (long long)v);
        atomicMax(mx + s, (long long)v);
    }
}

struct Occupied {
    const int64_t* slot_keys;
    __device__ bool operator()(uint64_t i) const { return slot_keys[i] != INT64_MIN; }
};

// Output columns key, sum, count, min, max at stride `cap`, in slot order.
struct EmitGroup {
    const int64_t* slot_keys;
    const unsigned long long *sum, *count;
    const long long *mn, *mx;
    int64_t* out;
    uint64_t cap;
    __device__ void operator()(uint64_t pos, uint64_t i) const {
        out[pos] = slot_keys[i];
        out[cap + pos] = (int64_t)sum[i];
        out[2 * cap + pos] = (int64_t)count[i];
        out[3 * cap + pos] = mn[i];
        out[4 * cap + pos] = mx[i];
    }
};

// --------------------------------------------------- 10 K-Means assignment
// A warp loads one feature row from storage and keeps the nearest centroid
// (strict <: the lowest index wins a tie, as numpy argmin does).
template <class A>
__global__ void kmeans_assign(A features, const float* centroids, uint32_t n_rows, uint32_t n_clusters, uint32_t dim,
                              int32_t* labels, float* min_dist) {
    float x[kQRegs];
    const Direct<float> c{centroids};
    for (uint64_t r = global_warp(); r < n_rows; r += warp_stride()) {
        load_row(x, features, r * dim, dim);
        float best = __int_as_float(0x7f800000);
        uint32_t best_k = 0;
        for (uint32_t k = 0; k < n_clusters; k++) {
            const float d = warp_l2(x, c, (uint64_t)k * dim, dim);
            if (d < best) best = d, best_k = k;
        }
        if (lane_id_() == 0) labels[r] = (int32_t)best_k, min_dist[r] = best;
    }
}

}  // namespace bw

#if defined(BW_HAVE_BAM) && defined(BW_PAGE_TRACE)
// Called by BaM's coalesce_page in the master lane of every coalesced cache access (page_trace.patch): count it
// (per SM and range) and record it when its page is in a sample.
__device__ void bw_page_trace(uint64_t range, uint64_t page) {
    using namespace bw;
    uint32_t smid;
    asm volatile("mov.u32 %0, %%smid;" : "=r"(smid));
    atomicAdd(g_trace_refs + (smid % kTraceSlots) * kTraceStride + range % kTraceStride, 1ull);
    const uint32_t id = (uint32_t)(range << 26 | page);
    bool keep = false;
#pragma unroll
    for (uint32_t s = 0; s < kTraceSamples; s++)
        keep = keep ||
               !(fmix32((id >> g_page_trace.unit_shift[s]) ^ g_page_trace.salt[s]) & g_page_trace.sample_mask[s]);
    if (!keep) return;
    uint64_t t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
    const unsigned long long i = atomicAdd(&g_trace_count, 1ull);
    if (i < g_page_trace.cap) g_page_trace.buf[i] = id | (t >> 10) << 32;
}
#endif

#include "k_table.cuh"
#include "k_graph.cuh"
#include "k_ml.cuh"
#include "k_media.cuh"
#include "k_probe.cuh"
