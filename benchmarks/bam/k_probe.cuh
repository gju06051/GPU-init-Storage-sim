// Diagnostic kernels, not catalog workloads: the warm cost of one storage read by
// access shape (bam/hit_probe.py, hit_cost_analysis.md). Included by bam_workloads.cuh.
#pragma once

namespace bw {

// data holds n_pages pages of page_elems int64; element (page, l), l < 32, stores
// the index of element (page + 1, l). Lane l of warp w starts at page
// w * 7 + (spread ? l * (n_pages / 32) : 0), element l, so every warp access touches
// one page (all 32 lanes) or 32 pages (one per lane). chase: the next index is the
// value just read (a dependent chain, latency); otherwise each lane computes the
// next index itself and xors the values (independent reads, throughput).
__device__ __forceinline__ uint64_t probe_start(uint64_t w, uint32_t lane, uint64_t n_pages, uint32_t spread) {
    return (w * 7 + (spread ? lane * (n_pages / 32) : 0)) % n_pages;
}

template <class A>
__global__ void hit_probe(A data, uint64_t n_pages, uint32_t page_elems, uint32_t spread, uint32_t iters,
                          uint32_t chase, uint64_t n_warps, int64_t* sink) {
    const uint32_t lane = lane_id_();
    const uint64_t w = global_warp();
    if (w >= n_warps) return;
    uint64_t page = probe_start(w, lane, n_pages, spread);
    int64_t cur = (int64_t)(page * page_elems + lane), acc = 0;
    for (uint32_t t = 0; t < iters; t++) {
        const int64_t v = data[(uint64_t)cur];
        if (chase) {
            cur = v;
        } else {
            acc ^= v;
            page = page + 1 == n_pages ? 0 : page + 1;
            cur = (int64_t)(page * page_elems + lane);
        }
    }
    sink[w * 32 + lane] = chase ? cur : acc;
}

// The same reads through BaM's warm-hit software path on device memory
// (array_d_t::seq_read -> coalesce_page -> acquire_page, V_NB case -> release_page):
// per page group the master adds to the two range counters (access_cnt, hit_cnt),
// adds to the page state and fences (BaM: fetch_add with acquire), reads the page's
// slot, broadcasts it, and after the load fences and subtracts (BaM: fetch_sub with
// release). Plain atomics plus __threadfence stand in for the acquire / release
// orders, whose PTX qualifiers the bench-sim simulator could not parse (main parses
// and times them since 2026-10-03). Groups are known here (spread: each lane its own
// page; otherwise the whole warp), so no __match_any_sync, which bench-sim lacked.
// full = 1 adds what the
// acquire's L1 invalidation (CCTL.IVALL) costs BaM: the slot and data loads bypass
// L1 (ld.cg), and the master first walks three dependent descriptor loads (BaM reads
// range, cache and controller fields from global memory on every access).
__global__ void hit_probe_sw(const int64_t* data, uint64_t n_pages, uint32_t page_elems, uint32_t spread,
                             uint32_t iters, uint32_t chase, uint64_t n_warps, unsigned long long* page_state,
                             const uint64_t* page_slot, unsigned long long* counters, const uint64_t* desc,
                             uint32_t full, int64_t* sink) {
    const uint32_t lane = lane_id_(), count = spread ? 1u : 32u;
    const bool master = spread || lane == 0;
    const uint64_t w = global_warp();
    if (w >= n_warps) return;
    uint64_t page = probe_start(w, lane, n_pages, spread);
    int64_t cur = (int64_t)(page * page_elems + lane), acc = 0;
    for (uint32_t t = 0; t < iters; t++) {
        const uint64_t pg = (uint64_t)cur / page_elems, sub = (uint64_t)cur - pg * page_elems;
        uint64_t slot = 0;
        if (master) {
            uint64_t d = 0;
            if (full) d = __ldcg(desc + __ldcg(desc + __ldcg(desc)));  // desc = {1, 2, 0}: d == 0
            atomicAdd(counters, (unsigned long long)count);
            const unsigned long long state = atomicAdd(page_state + pg + d, (unsigned long long)count);
            __threadfence();
            atomicAdd(counters + 1, (unsigned long long)count);
            // BaM branches on the returned state; these bits stay 0
            slot = (full ? __ldcg(page_slot + pg) : page_slot[pg]) + (state >> 62);
        }
        if (!spread) slot = __shfl_sync(kFull, slot, 0);
        const int64_t v = full ? __ldcg(data + slot * page_elems + sub) : data[slot * page_elems + sub];
        __syncwarp();
        if (master) {
            __threadfence();
            atomicAdd(page_state + pg, (unsigned long long)0 - count);
        }
        __syncwarp();
        if (chase) {
            cur = v;
        } else {
            acc ^= v;
            page = page + 1 == n_pages ? 0 : page + 1;
            cur = (int64_t)(page * page_elems + lane);
        }
    }
    sink[w * 32 + lane] = chase ? cur : acc;
}

}  // namespace bw
