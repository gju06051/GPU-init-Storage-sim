// GPU-resident NVMe SSD emulator for BaM's GPU-memory queues.
//
// BaM keeps its NVMe submission/completion queues in GPU memory, rings the SQ
// tail / CQ head doorbells with st.mmio stores, and polls completion entries
// in GPU memory. This emulator plays the SSD controller: a persistent kernel
// on a few SMs that
//   1. polls each SQ tail doorbell,
//   2. fetches the new 64 B commands (opcode, CID, SLBA, NLB, PRP1/PRP2),
//   3. schedules each command at max(fetch + latency, rate completion) (or,
//      with lat_model "sum", rate completion + unloaded latency), the rate
//      completion advancing a per-device virtual clock by max(ps_per_cmd,
//      bytes * ps_per_byte); "fetch" is the time of the queue visit,
//   4. moves the payload through the PRPs (PRP lists included) right after
//      fetching -- BaM reads a buffer only after its completion entry, so
//      only the completion time is observable, and keeping the copy off the
//      completion path keeps the posted latency close to the model; a queue
//      visit fetches at most Options::fetch_cap commands, so one deep queue
//      cannot hold up the completions of the warp's other queues,
//   5. when due, fences and posts a 16 B completion entry with the phase tag,
//      the SQ head it has fetched up to, and the CID,
//   6. never posts into a full CQ (it reads the CQ head doorbell).
// Completion dwords 0 and 1 (command specific / reserved; BaM ignores them)
// carry the low 32 bits of %globaltimer at fetch and at post, so a caller can
// split the device time from the GPU-side protocol time.
//
// Each emulator CTA takes the SM's whole shared memory, so no workload CTA can
// share an emulator SM. Queue q is served by lane q / W of global warp
// q % W (W = total warps), with global warps interleaved across CTAs; warps
// without a queue idle until stop so that every CTA keeps its SM.
//
// While the persistent emulator runs, nothing may wait for the context to go
// idle, which it never does:
//  - modules must load eagerly: call emu::require_eager_loading() before any
//    other CUDA call (with lazy loading, a kernel's first launch waits);
//  - the device printf buffer is set up at the first launch of a kernel that
//    uses printf (BaM's page cache does); Runtime::start() runs one first;
//  - kernels must fit the local-memory reservation, which start() raises to
//    Options::stack_bytes per thread; growing it later waits;
//  - no cudaDeviceSynchronize, cudaFree or process exit() until join()
//    (use std::_Exit to abandon a stuck run).
// Options come from the caller; options_from_env() reads the GPU_UBENCH_EMU_*
// variables for programs that take no emulator arguments (auto_emu.cu).
#pragma once

#include <cuda.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include "ctrl.h"
#include "emu_config.h"
#include "emu_service.h"
#include "emu_image.h"
#include "emu_request.h"

namespace emu {

// ------------------------------------------------------------------ PTX helpers

__device__ __forceinline__ uint64_t globaltimer_ns() {
    uint64_t t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
    return t;
}

__device__ __forceinline__ uint32_t smid() {
    uint32_t r;
    asm volatile("mov.u32 %0, %%smid;" : "=r"(r));
    return r;
}

__device__ __forceinline__ uint32_t ld_acquire_gpu(const volatile uint32_t* p) {
    uint32_t v;
    asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
    return v;
}

__device__ __forceinline__ uint32_t ld_relaxed_gpu(const volatile uint32_t* p) {
    uint32_t v;
    asm volatile("ld.relaxed.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
    return v;
}

__device__ __forceinline__ void fence_acq_rel_gpu() { asm volatile("fence.acq_rel.gpu;" ::: "memory"); }

__device__ __forceinline__ uint4 ld_volatile_v4(const void* p) {
    uint4 v;
    asm volatile("ld.volatile.global.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(p)
                 : "memory");
    return v;
}

__device__ __forceinline__ void st_release_gpu(uint32_t* p, uint32_t v) {
    asm volatile("st.release.gpu.global.u32 [%0], %1;" ::"l"(p), "r"(v) : "memory");
}

// ------------------------------------------------------------------ device data

struct QueueDesc {  // static, per queue pair
    const nvm_cmd_t* sq;
    nvm_cpl_t* cq;
    const volatile uint32_t* sq_db;
    const volatile uint32_t* cq_db;
    struct Inflight* fifo;
    uint32_t sq_mask;
    uint32_t cq_mask;
    uint32_t cq_log2;
    uint32_t fifo_cap;  // power of two
    uint16_t qid;
    uint16_t dev;
    uint32_t pad;
};

// A fetched command not yet completed. The payload moves at fetch, so only
// what the completion entry needs is kept.
struct __align__(16) Inflight {
    uint64_t due_ns;       // %globaltimer ns at which the completion is due
    uint32_t fetch_ns_lo;  // low 32 bits of %globaltimer at fetch (CQE dword 0)
    uint32_t cid_nlb;      // CID in bits 15:0, blocks - 1 in bits 31:16
};

// DataMode::copy: a piece of the device's address space with contents.
struct Region {
    uint64_t dev_start;
    uint64_t bytes;
    uint8_t* mem;  // device-accessible (GPU memory or mapped host memory)
};

struct DevModel {  // per emulated SSD
    uint64_t capacity_lbas;
    uint32_t nsid;
    uint64_t lat_ns;
    uint64_t ps_per_cmd;
    uint64_t ps_per_byte;
    uint64_t write_lat_ns;
    uint64_t write_ps_per_cmd;
    uint64_t write_ps_per_byte;
    uint32_t lba_bytes;
    uint32_t mps;
    const Region* regions;  // DataMode::copy; independent backing for this device
    uint32_t n_regions;
    uint32_t lat_sum;       // 0: due = max(fetch + lat_ns, rate_done); 1: due = rate_done + lat_ns
};

struct QueueStats {
    unsigned long long fetched;
    unsigned long long writes;           // NVM write commands among the fetched
    unsigned long long completed;
    unsigned long long bytes;
    unsigned long long busy_visits;      // loop visits that found work
    unsigned long long cq_full;          // completion batches cut short by a full CQ
    unsigned long long fifo_full_polls;  // polls that could not fetch all new commands
    unsigned long long max_inflight;
    unsigned long long write_sink;       // folds write payloads read in none/pattern mode
    unsigned long long lag_sum_ns;       // sum over commands of (post time - due time)
    unsigned long long lag_max_ns;       // emulator saturation shows up here
    unsigned long long iters;            // loop iterations of the owning warp
    unsigned long long loop_ns;          // time the owning warp spent in the loop
    unsigned long long loop_cycles;      // the same in SM cycles (clock64)
    unsigned long long t_fetch_ns;       // visit time fetching (includes payload)
    unsigned long long t_payload_ns;     // visit time moving payload
    unsigned long long t_cqe_ns;         // visit time completing (FIFO reads, CQE writes, fences)
    unsigned long long iter_max_ns;      // longest loop iteration of the owning warp
    unsigned long long first_fetch_ns;   // first fetch, ns after t_base, + 1 (0: never)
    unsigned long long last_post_ns;     // last completion posted, ns after t_base, + 1
    unsigned long long fast_copies;      // payloads copied by the 4 KiB path (KernelParams::pair_copy)
    unsigned long long fast_pairs;       // ... two at a time
};

struct Control {  // device memory
    unsigned int stop;
    unsigned int pad0;
    unsigned long long t_base_ns;  // %globaltimer at emulator start; virtual clocks count from it
    unsigned int pad[28];
};

struct HostMirror {  // mapped pinned memory
    unsigned int started;
    unsigned int exited;
    unsigned int abort;
    unsigned int pad;
    unsigned long long heartbeat;
};

struct KernelParams {
    const QueueDesc* queues;
    uint32_t n_queues;
    const DevModel* devs;
    unsigned long long* vclock_ps;  // per device
    QueueStats* qstats;
    Control* ctl;
    HostMirror* host;
    uint32_t* cta_smid;
    uint32_t data_mode;
    uint32_t idle_sleep_ns;
    uint32_t post_batch;  // completions per fence/CQE round (1..32)
    unsigned long long* dbg;  // optional: post records of global queue index dbg_q
    uint32_t dbg_q;
    // Commands fetched and not yet completed, over all queues (one atomic per
    // fetch or post batch), and its time series: warp 0 appends (us after
    // t_base, value) pairs every sample_ns.
    unsigned int* inflight;
    uint32_t* series;
    uint32_t series_cap;  // pairs
    uint32_t sample_ns;
    uint32_t* series_n;   // pairs taken (beyond series_cap: not stored)
    uint32_t fetch_cap;   // commands fetched per queue visit (0: all)
    // Copy mode: two consecutive reads of one 16-byte-aligned 4 KiB piece each
    // inside one region copy together, sixteen 16-byte loads per lane in flight
    // instead of eight (1: on; 0: one command at a time).
    uint32_t pair_copy;
    // 1: a visit first posts what is already due, then fetches, then posts
    // again, testing due times against the time of posting; 0: fetch first and
    // test against the visit's start (the emulator until 2026-10-11).
    uint32_t post_first;
};

constexpr uint32_t kFull = 0xffffffffu;
constexpr uint32_t kDbgRecords = 4096;  // post records kept for Options::debug_q
constexpr uint32_t kDbgWords = 6;       // due, post time, visit time, FIFO head, FIFO tail, batch

// ------------------------------------------------------------------ payload

// One physically contiguous piece of a transfer: `len` bytes at `mem`, which
// hold device bytes [dev_off, dev_off + len). Branches are hoisted out of the
// 16 B loops; with them inside, the loops ran several times slower.
__device__ __forceinline__ void move_segment(uint32_t mode, bool is_write, uint8_t* mem, uint64_t len,
                                             uint64_t dev_off, const DevModel& m, uint32_t lane,
                                             unsigned long long& sink) {
    uint4* p16 = reinterpret_cast<uint4*>(mem);
    const uint32_t n16 = (uint32_t)(len >> 4);
    if (mode == (uint32_t)bam_emu::DataMode::copy) {
        // The region holding the whole segment (the common case), if any.
        const Region* r = nullptr;
        for (uint32_t k = 0; k < m.n_regions; ++k) {
            const Region& g = m.regions[k];
            if (dev_off >= g.dev_start && dev_off + len <= g.dev_start + g.bytes) {
                r = &g;
                break;
            }
        }
        if (r) {
            // Eight 16 B loads per lane in flight before the stores: one
            // memory round trip per 4 KiB instead of two (payload copy set the
            // emulator's lateness in copy mode: ~3 us per 4 KiB command).
            uint4* dev16 = reinterpret_cast<uint4*>(r->mem + (dev_off - r->dev_start));
            uint4* src = is_write ? p16 : dev16;
            uint4* dst = is_write ? dev16 : p16;
            uint32_t i = lane;
            for (; i + 7 * 32 < n16; i += 8 * 32) {
                uint4 v[8];
#pragma unroll
                for (int u = 0; u < 8; ++u) v[u] = ld_volatile_v4(src + i + u * 32);
#pragma unroll
                for (int u = 0; u < 8; ++u) dst[i + u * 32] = v[u];
            }
            for (; i < n16; i += 32) dst[i] = ld_volatile_v4(src + i);
            return;
        }
        // Straddling or unmapped: per 16 B, zeros for reads outside every
        // region, writes outside dropped.
        for (uint32_t i = lane; i < n16; i += 32) {
            const uint64_t o = dev_off + 16ull * i;
            uint4* hit = nullptr;
            for (uint32_t k = 0; k < m.n_regions; ++k) {
                const Region& g = m.regions[k];
                if (o >= g.dev_start && o + 16 <= g.dev_start + g.bytes) {
                    hit = reinterpret_cast<uint4*>(g.mem + (o - g.dev_start));
                    break;
                }
            }
            if (!is_write) p16[i] = hit ? *hit : make_uint4(0, 0, 0, 0);
            else if (hit) *hit = ld_volatile_v4(p16 + i);
        }
        return;
    }
    if (!is_write) {
        const uint64_t w0 = dev_off >> 3;  // pattern: device word w holds w
#pragma unroll 4
        for (uint32_t i = lane; i < n16; i += 32) {
            const uint64_t w = w0 + 2ull * i;
            p16[i] = make_uint4((uint32_t)w, (uint32_t)(w >> 32), (uint32_t)(w + 1), (uint32_t)((w + 1) >> 32));
        }
    } else {
        for (uint32_t i = lane; i < n16; i += 32) {
            const uint4 v = ld_volatile_v4(p16 + i);
            sink ^= (unsigned long long)(v.x ^ v.y ^ v.z ^ v.w);
        }
    }
}

// Walk a transfer described by PRP1/PRP2 (NVMe rules: PRP1 may carry an
// offset; PRP2 is the second page when the transfer spans at most two pages,
// else a PRP list). BaM's cache pages are at most 2 MiB, so one list page
// suffices. PRPs hold GPU virtual addresses under emulation.
__device__ __forceinline__ void move_payload(uint32_t mode, uint32_t opc, uint64_t slba, uint64_t prp1,
                                             uint64_t prp2, uint32_t nlb, const DevModel& m, uint32_t lane,
                                             unsigned long long& sink) {
    const uint64_t bytes = (uint64_t)nlb * m.lba_bytes;
    const uint64_t dev_off = slba * m.lba_bytes;
    const bool is_write = (opc == 0x01);
    const uint64_t first = m.mps - (prp1 & (m.mps - 1));
    if (bytes <= first) {
        move_segment(mode, is_write, (uint8_t*)prp1, bytes, dev_off, m, lane, sink);
        return;
    }
    move_segment(mode, is_write, (uint8_t*)prp1, first, dev_off, m, lane, sink);
    uint64_t o = first;
    if (bytes <= first + m.mps) {
        move_segment(mode, is_write, (uint8_t*)prp2, bytes - o, dev_off + o, m, lane, sink);
        return;
    }
    const uint64_t* list = reinterpret_cast<const uint64_t*>(prp2);
    for (uint32_t k = 0; o < bytes; ++k) {
        if (!list[k] || list[k] % m.mps) {
            if (lane == 0) printf("emu: invalid PRP list entry %u\n", k);
            asm volatile("trap;");
        }
        const uint64_t len = bytes - o < m.mps ? bytes - o : m.mps;
        move_segment(mode, is_write, (uint8_t*)list[k], len, dev_off + o, m, lane, sink);
        o += len;
    }
}

// The source of a read that is one 4 KiB page at a 4 KiB-aligned PRP1, inside
// one region of the image (copy mode): what the pair copy below takes; null
// for anything else. Warp-uniform.
__device__ __forceinline__ const uint4* page_source(const DevModel& m, uint32_t opc, uint64_t slba, uint64_t prp1,
                                                    uint32_t nlb) {
    if (opc == 0x01 || (uint64_t)nlb * m.lba_bytes != 4096 || (prp1 & 4095)) return nullptr;
    const uint64_t dev_off = slba * m.lba_bytes;
    for (uint32_t k = 0; k < m.n_regions; ++k) {
        const Region& g = m.regions[k];
        if (dev_off >= g.dev_start && dev_off + 4096 <= g.dev_start + g.bytes) {
            const uint8_t* src = g.mem + (dev_off - g.dev_start);
            return (reinterpret_cast<uint64_t>(src) & 15) ? nullptr : reinterpret_cast<const uint4*>(src);
        }
    }
    return nullptr;
}

// The payloads of one fetch round (nc commands, command k's fields in lane k),
// in fetch order. With KernelParams::pair_copy, two consecutive reads that are
// each one 4 KiB page (page_source) copy together: each lane has both pages'
// sixteen 16-byte loads in flight before its stores, one memory round trip for
// the pair (the copy is latency-bound: one warp moved a 4 KiB page in ~350 ns
// on an idle A100, two in ~510 ns, gpu_emulator/src/copy_probe.cu). `fast`,
// `pairs`: the commands copied that way, and the pairs among them.
__device__ __forceinline__ void move_round(const KernelParams& p, const DevModel& m, uint32_t nc, uint32_t opc,
                                           uint64_t slba, uint64_t prp1, uint64_t prp2, uint32_t nlb,
                                           uint32_t lane, unsigned long long& sink, uint32_t& fast,
                                           uint32_t& pairs) {
    const bool pair_copy = p.pair_copy && p.data_mode == (uint32_t)bam_emu::DataMode::copy;
    for (uint32_t k = 0; k < nc;) {
        const uint32_t o0 = __shfl_sync(kFull, opc, k), n0 = __shfl_sync(kFull, nlb, k);
        const uint64_t l0 = __shfl_sync(kFull, slba, k), a0 = __shfl_sync(kFull, prp1, k);
        if (pair_copy && k + 1 < nc) {
            const uint4* s0 = page_source(m, o0, l0, a0, n0);
            const uint4* s1 = s0 ? page_source(m, __shfl_sync(kFull, opc, k + 1), __shfl_sync(kFull, slba, k + 1),
                                               __shfl_sync(kFull, prp1, k + 1), __shfl_sync(kFull, nlb, k + 1))
                                 : nullptr;
            if (s1) {
                uint4* d0 = reinterpret_cast<uint4*>(a0);
                uint4* d1 = reinterpret_cast<uint4*>(__shfl_sync(kFull, prp1, k + 1));
                uint4 v[16];
#pragma unroll
                for (int u = 0; u < 8; ++u) v[u] = ld_volatile_v4(s0 + lane + u * 32);
#pragma unroll
                for (int u = 0; u < 8; ++u) v[8 + u] = ld_volatile_v4(s1 + lane + u * 32);
#pragma unroll
                for (int u = 0; u < 8; ++u) d0[lane + u * 32] = v[u];
#pragma unroll
                for (int u = 0; u < 8; ++u) d1[lane + u * 32] = v[8 + u];
                fast += 2;
                pairs += 1;
                k += 2;
                continue;
            }
        }
        move_payload(p.data_mode, o0, l0, a0, __shfl_sync(kFull, prp2, k), n0, m, lane, sink);
        ++k;
    }
}

// ------------------------------------------------------------------ the emulator

// At most 8 warps per CTA: the CTA takes the whole shared memory, which
// leaves the SM a small L1, so register spills of a wider CTA would go to L2.
constexpr int kMaxEmuWarps = 8;

// A queue's emulator state. Between visits it lives in the registers of the
// queue's lane; during a visit the whole warp holds a copy.
struct QueueState {
    uint32_t sq_head;   // SQ entries fetched up to here
    uint32_t cq_tail;   // CQ entries posted up to here
    uint32_t f_head;    // in-flight FIFO: [f_head, f_tail) fetched, not yet posted
    uint32_t f_tail;
    uint64_t next_due;  // due time of the FIFO head (~0: empty)
};

__device__ __forceinline__ QueueState shfl_state(const QueueState& s, int j) {
    QueueState v;
    v.sq_head = __shfl_sync(kFull, s.sq_head, j);
    v.cq_tail = __shfl_sync(kFull, s.cq_tail, j);
    v.f_head = __shfl_sync(kFull, s.f_head, j);
    v.f_tail = __shfl_sync(kFull, s.f_tail, j);
    v.next_due = __shfl_sync(kFull, s.next_due, j);
    return v;
}

// Fetches the nf commands after v.sq_head, 32 per round (one per lane):
// reserves each command's rate cost on the device's virtual clock, appends it
// to the in-flight FIFO with its due time and moves its payload. `vnow` is
// the visit's %globaltimer. Returns the number of write commands; lane 0
// accumulates the payload time in payload_ns.
__device__ __forceinline__ uint32_t fetch(const KernelParams& p, const QueueDesc& d, const DevModel& m,
                                          QueueState& v, uint32_t nf, uint64_t vnow, uint64_t t_base,
                                          uint32_t lane, uint64_t& payload_ns, unsigned long long& sink,
                                          uint32_t& fast, uint32_t& pairs) {
    const unsigned long long now_ps = (vnow - t_base) * 1000ull;
    uint32_t n_writes = 0;
    for (uint32_t off = 0; off < nf; off += 32) {
        const uint32_t i = off + lane;
        const bool valid = i < nf;
        uint64_t slba = 0, prp1 = 0, prp2 = 0, cost = 0;
        uint32_t cid = 0, opc = 0, nlb = 0;
        if (valid) {
            const uint4* s = reinterpret_cast<const uint4*>(d.sq + ((v.sq_head + i) & d.sq_mask));
            const uint4 a = ld_volatile_v4(s + 0);  // CDW0: opcode 7:0, CID 31:16
            const uint4 b = ld_volatile_v4(s + 1);  // CDW6-7: PRP1
            const uint4 c = ld_volatile_v4(s + 2);  // CDW8-9: PRP2, CDW10-11: SLBA
            const uint4 x = ld_volatile_v4(s + 3);  // CDW12 15:0: blocks - 1
            opc = a.x & 0xffu;
            cid = a.x >> 16;
            prp1 = (uint64_t)b.z | ((uint64_t)b.w << 32);
            prp2 = (uint64_t)c.x | ((uint64_t)c.y << 32);
            slba = (uint64_t)c.z | ((uint64_t)c.w << 32);
            nlb = (x.x & 0xffffu) + 1;
            const auto error = request_error(opc, a.y, m.nsid, slba, nlb, m.capacity_lbas,
                                             m.lba_bytes, m.mps, prp1, prp2,
                                             p.data_mode != (uint32_t)bam_emu::DataMode::none);
            if (error != RequestError::ok) {
                printf("emu: unsupported request error=%u dev=%u q=%u cid=%u opcode=%u lba=%llu blocks=%u\n",
                       static_cast<unsigned>(error), d.dev, d.qid, cid, opc,
                       static_cast<unsigned long long>(slba), nlb);
                // Fail the CUDA context: BaM's polling path does not propagate
                // NVMe errors, so posting an error CQE could be mistaken for success.
                asm volatile("trap;");
            }
            const bool write = opc == 0x01;
            cost = service::cost_ps((uint64_t)nlb * m.lba_bytes,
                                    write ? m.write_ps_per_cmd : m.ps_per_cmd,
                                    write ? m.write_ps_per_byte : m.ps_per_byte);
        }
        uint64_t incl = cost;  // inclusive prefix sum of the costs over the lanes
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
            const uint64_t t = __shfl_up_sync(kFull, incl, o);
            if (lane >= (uint32_t)o) incl += t;
        }
        const uint64_t total = __shfl_sync(kFull, incl, 31);
        // Reserve [start, start + total) on the device's virtual clock.
        // atomicMax first, so that an idle device banks no credit; atomicAdd
        // then never retries under contention. A device without a rate limit
        // costs nothing, so its commands start now, and no atomic slows the
        // visit (the ideal device's ceiling depends on it).
        unsigned long long start = now_ps;
        if (lane == 0 && total) {
            unsigned long long* vc = p.vclock_ps + d.dev;
            atomicMax(vc, now_ps);
            start = atomicAdd(vc, total);
        }
        start = __shfl_sync(kFull, start, 0);
        n_writes += __popc(__ballot_sync(kFull, valid && opc == 0x01));
        if (valid) {
            Inflight e;
            e.due_ns = service::due_ns(vnow, t_base, start + incl,
                                       opc == 0x01 ? m.write_lat_ns : m.lat_ns, m.lat_sum);
            e.fetch_ns_lo = (uint32_t)vnow;
            e.cid_nlb = cid | ((nlb - 1) << 16);
            d.fifo[(v.f_tail + i) & (d.fifo_cap - 1)] = e;
        }
        uint64_t tpay0 = 0;
        if (lane == 0) tpay0 = globaltimer_ns();
        if (p.data_mode != (uint32_t)bam_emu::DataMode::none) {
            const uint32_t nc = nf - off < 32 ? nf - off : 32;
            move_round(p, m, nc, opc, slba, prp1, prp2, nlb, lane, sink, fast, pairs);
        }
        if (lane == 0) payload_ns += globaltimer_ns() - tpay0;
    }
    __syncwarp();  // FIFO entries written by one lane are read back by others
    v.sq_head += nf;
    v.f_tail += nf;
    if (lane == 0 && p.inflight) atomicAdd(p.inflight, nf);
    return n_writes;
}

struct PostStats {  // warp-uniform
    uint32_t posted = 0;
    bool cq_blocked = false;
    uint64_t last_post = 0;
    unsigned long long bytes = 0, lag_sum = 0, lag_max = 0;
};

// Posts the due commands at the FIFO head in fetch order, at most post_batch
// per round: completion dwords 0-2, a fence (payload and dwords visible),
// then the dword with the phase tag and the CID that BaM polls. Stops at the
// first command not yet due or at a full CQ; v.next_due is then when to come
// back. `q` is the global queue index (debug records).
__device__ __forceinline__ void complete(const KernelParams& p, const QueueDesc& d, const DevModel& m,
                                         QueueState& v, uint64_t vnow, uint32_t lane, uint32_t q, PostStats& ps) {
    unsigned long long my_bytes = 0, my_lag = 0, my_lag_max = 0;  // this lane's posts
    v.next_due = ~0ull;
    while (v.f_head != v.f_tail) {
        const uint32_t inflight = v.f_tail - v.f_head;
        const uint32_t k = inflight < 32 ? inflight : 32;
        Inflight e = {};
        bool ready = false;
        if (lane < k) {
            e = d.fifo[(v.f_head + lane) & (d.fifo_cap - 1)];
            ready = e.due_ns <= vnow;
        }
        const uint32_t rm = __ballot_sync(kFull, ready);
        const uint32_t n_lead = (~rm == 0) ? 32u : (uint32_t)(__ffs(~rm) - 1);  // due entries at the head
        const uint32_t n_ready = n_lead < p.post_batch ? n_lead : p.post_batch;
        if (n_ready == 0) {
            v.next_due = __shfl_sync(kFull, e.due_ns, 0);
            break;
        }
        uint32_t cq_head = 0;
        if (lane == 0) cq_head = ld_acquire_gpu(d.cq_db);
        cq_head = __shfl_sync(kFull, cq_head, 0);
        const uint32_t space = d.cq_mask - ((v.cq_tail - cq_head) & d.cq_mask);
        const uint32_t n_post = n_ready < space ? n_ready : space;
        if (n_post == 0) {
            ps.cq_blocked = true;
            v.next_due = vnow;
            break;
        }
        uint64_t t_post = 0;
        if (lane == 0) t_post = globaltimer_ns();
        t_post = __shfl_sync(kFull, t_post, 0);
        const uint32_t t = v.cq_tail + lane;
        volatile uint32_t* ce = reinterpret_cast<volatile uint32_t*>(d.cq + (t & d.cq_mask));
        if (lane < n_post) {
            ce[0] = e.fetch_ns_lo;
            ce[1] = (uint32_t)t_post;
            ce[2] = (v.sq_head & d.sq_mask) | ((uint32_t)d.qid << 16);
        }
        // Payload (moved at fetch, by any lane) and dwords 0-2 become visible
        // before the dword BaM polls.
        __threadfence();
        __syncwarp();
        if (lane < n_post) {
            const uint32_t phase = (~(t >> d.cq_log2)) & 1u;
            ce[3] = (e.cid_nlb & 0xffffu) | (phase << 16);
            my_bytes += (unsigned long long)((e.cid_nlb >> 16) + 1) * m.lba_bytes;
            const unsigned long long lag = t_post > e.due_ns ? t_post - e.due_ns : 0;
            my_lag += lag;
            my_lag_max = lag > my_lag_max ? lag : my_lag_max;
        }
        if (p.dbg && lane == 0 && q == p.dbg_q) {
            const unsigned long long slot = atomicAdd(p.dbg, 1ull);
            if (slot < kDbgRecords) {
                unsigned long long* r = p.dbg + 1 + slot * kDbgWords;
                r[0] = e.due_ns; r[1] = t_post; r[2] = vnow; r[3] = v.f_head; r[4] = v.f_tail; r[5] = n_post;
            }
        }
        v.f_head += n_post;
        v.cq_tail += n_post;
        ps.posted += n_post;
        ps.last_post = t_post;
        if (lane == 0 && p.inflight) atomicSub(p.inflight, n_post);
        if (n_post < n_ready) {
            ps.cq_blocked = true;
            v.next_due = vnow;
            break;
        }
        if (n_ready == n_lead && n_lead < k) {  // the entry at lane n_ready is not yet due
            v.next_due = __shfl_sync(kFull, e.due_ns, n_ready);
            break;
        }
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        my_bytes += __shfl_xor_sync(kFull, my_bytes, o);
        my_lag += __shfl_xor_sync(kFull, my_lag, o);
        const unsigned long long other = __shfl_xor_sync(kFull, my_lag_max, o);
        my_lag_max = other > my_lag_max ? other : my_lag_max;
    }
    ps.bytes += my_bytes;  // a visit may post twice (KernelParams::post_first)
    ps.lag_sum += my_lag;
    ps.lag_max = my_lag_max > ps.lag_max ? my_lag_max : ps.lag_max;
}

#ifndef GPU_UBENCH_SIM_DEVICE  // on the simulator, the simulator plays the SSD (src/sim_device.cu)
__global__ void __launch_bounds__(32 * kMaxEmuWarps, 1) emulator_kernel(KernelParams p) {
    extern __shared__ __align__(16) unsigned char smem[];  // sized to take the whole SM
    QueueDesc* sdesc = reinterpret_cast<QueueDesc*>(smem);

    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t wid = threadIdx.x >> 5;
    // Global warp index; consecutive queues go to different CTAs (SMs).
    const uint32_t gw = wid * gridDim.x + blockIdx.x;
    const uint32_t n_warps = gridDim.x * (blockDim.x >> 5);

    const uint32_t q = gw + lane * n_warps;  // this lane's queue
    const bool has_q = q < p.n_queues;
    QueueDesc* my_descs = sdesc + wid * 32;
    if (has_q) my_descs[lane] = p.queues[q];
    __syncwarp();

    if (threadIdx.x == 0) {
        p.cta_smid[blockIdx.x] = smid();
        if (blockIdx.x == 0) {
            atomicCAS(&p.ctl->t_base_ns, 0ull, (unsigned long long)globaltimer_ns());
            __threadfence();
        }
        __threadfence_system();
        atomicAdd_system(&p.host->started, 1u);
    }
    // Virtual clocks are in picoseconds since t_base: absolute %globaltimer
    // nanoseconds (~1.8e18) times 1000 would overflow 64 bits.
    uint64_t t_base = 0;
    if (lane == 0)
        while ((t_base = *(volatile unsigned long long*)&p.ctl->t_base_ns) == 0) __nanosleep(100);
    t_base = __shfl_sync(kFull, t_base, 0);

    QueueState s = {0, 0, 0, 0, ~0ull};
    QueueStats st = {};

    // Warps without queues stay resident until stop: the CTA must keep its SM.
    // They poll the device-memory stop word; the host abort word is read
    // over PCIe, so only rarely.
    if (__ballot_sync(kFull, has_q) == 0) {
        if (lane == 0) {
            for (uint32_t k = 1;; ++k) {
                if (ld_acquire_gpu(&p.ctl->stop)) break;
                if ((k & 255u) == 0 && *(volatile unsigned int*)&p.host->abort) break;
                __nanosleep(10000);
            }
        }
        __syncwarp();
    }
    const bool warp_active = __ballot_sync(kFull, has_q) != 0;
    uint64_t iter = 0, prev_now = 0, next_sample = 0;
    uint32_t n_samples = 0;
    const uint64_t loop_t0 = globaltimer_ns();
    const long long loop_c0 = clock64();
    while (warp_active) {
        uint32_t stop = 0;
        uint64_t now = 0;
        if (lane == 0) {
            if ((iter & 7u) == 0) stop = ld_relaxed_gpu(&p.ctl->stop);
            if ((iter & 1023u) == 0) {
                stop |= *(volatile unsigned int*)&p.host->abort;
                if (gw == 0) *(volatile unsigned long long*)&p.host->heartbeat = iter;
            }
            now = globaltimer_ns();
        }
        stop = __shfl_sync(kFull, stop, 0);
        if (stop) break;
        now = __shfl_sync(kFull, now, 0);
        if (p.series && gw == 0 && lane == 0 && now >= next_sample) {
            if (n_samples < p.series_cap) {
                p.series[2 * n_samples] = (uint32_t)((now - t_base) / 1000);
                p.series[2 * n_samples + 1] = ld_relaxed_gpu(p.inflight);
            }
            if (n_samples != ~0u) ++n_samples;
            next_sample = now + p.sample_ns;
        }
        if (iter && now - prev_now > st.iter_max_ns) st.iter_max_ns = now - prev_now;
        prev_now = now;
        ++iter;

        // Poll: every lane looks at its own queue.
        uint32_t n_fetch = 0;
        bool due = false;
        if (has_q) {
            const QueueDesc& d = my_descs[lane];
            const uint32_t db = ld_relaxed_gpu(d.sq_db);
            const uint32_t n_new = (db - s.sq_head) & d.sq_mask;
            const uint32_t space = d.fifo_cap - (s.f_tail - s.f_head);
            n_fetch = n_new < space ? n_new : space;
            if (n_new > space) st.fifo_full_polls++;
            // At most fetch_cap per visit, so that one deep queue cannot hold
            // up the completions of the warp's other queues.
            if (p.fetch_cap && n_fetch > p.fetch_cap) n_fetch = p.fetch_cap;
            due = (s.f_head != s.f_tail) && (s.next_due <= now);
        }
        uint32_t work = __ballot_sync(kFull, n_fetch > 0 || due);
        if (work == 0) {
            if (p.idle_sleep_ns) __nanosleep(p.idle_sleep_ns);
            continue;
        }
        fence_acq_rel_gpu();  // order the SQE reads after the doorbell reads

        // Visit the queues with work, one at a time, with the whole warp.
        while (work) {
            const int j = __ffs(work) - 1;
            work &= work - 1;
            const QueueDesc& d = my_descs[j];
            const DevModel m = p.devs[d.dev];
            QueueState v = shfl_state(s, j);
            const uint32_t nf = __shfl_sync(kFull, n_fetch, j);
            const bool was_due = __shfl_sync(kFull, due ? 1u : 0u, j) != 0;
            uint64_t vnow = 0;
            if (lane == 0) vnow = globaltimer_ns();
            vnow = __shfl_sync(kFull, vnow, 0);

            // Round 0 posts what is already due (KernelParams::post_first), before
            // this visit's fetch and copy; round 1 fetches, copies and posts, with
            // due times against the time of posting under post_first, so that what
            // fell due during the copy goes out in this visit. One copy of
            // complete() serves both rounds.
            PostStats ps;
            uint64_t t_payload = 0, t_fetched = vnow, t_cqe0 = 0;
            uint32_t n_writes = 0, fast = 0, pairs = 0;  // warp-uniform
            for (uint32_t round = (p.post_first && was_due) ? 0u : 1u; round < 2; ++round) {
                uint64_t t_due = vnow;
                if (round == 1) {
                    if (nf) n_writes = fetch(p, d, m, v, nf, vnow, t_base, lane, t_payload, st.write_sink, fast, pairs);
                    if (lane == 0) t_fetched = globaltimer_ns();
                    t_fetched = __shfl_sync(kFull, t_fetched, 0);
                    if (p.post_first) t_due = t_fetched;
                }
                complete(p, d, m, v, t_due, lane, gw + (uint32_t)j * n_warps, ps);
                if (round == 0) {  // the fetch takes its own time
                    if (lane == 0) {
                        const uint64_t t = globaltimer_ns();
                        t_cqe0 = t - vnow;
                        vnow = t;
                    }
                    vnow = __shfl_sync(kFull, vnow, 0);
                    t_fetched = vnow;
                }
            }
            uint64_t t_done = 0;
            if (lane == 0) t_done = globaltimer_ns();

            t_payload = __shfl_sync(kFull, t_payload, 0);
            t_done = __shfl_sync(kFull, t_done, 0);
            t_cqe0 = __shfl_sync(kFull, t_cqe0, 0);
            if (lane == (uint32_t)j) {
                const uint32_t after_fetch = v.f_tail - s.f_head;
                if (after_fetch > st.max_inflight) st.max_inflight = after_fetch;
                if (nf && st.first_fetch_ns == 0) st.first_fetch_ns = vnow - t_base + 1;
                if (ps.posted) st.last_post_ns = ps.last_post - t_base + 1;
                s = v;
                st.fetched += nf;
                st.writes += n_writes;
                st.completed += ps.posted;
                st.bytes += ps.bytes;
                st.busy_visits++;
                st.cq_full += ps.cq_blocked ? 1 : 0;
                st.lag_sum_ns += ps.lag_sum;
                if (ps.lag_max > st.lag_max_ns) st.lag_max_ns = ps.lag_max;
                st.t_fetch_ns += t_fetched - vnow;
                st.t_payload_ns += t_payload;
                st.t_cqe_ns += t_done - t_fetched + t_cqe0;
                st.fast_copies += fast;
                st.fast_pairs += pairs;
            }
        }
    }

    if (p.series_n && gw == 0 && lane == 0) *p.series_n = n_samples;
    st.iters = iter;
    st.loop_ns = globaltimer_ns() - loop_t0;
    st.loop_cycles = (unsigned long long)(clock64() - loop_c0);
    if (has_q) p.qstats[q] = st;
    __syncthreads();
    if (threadIdx.x == 0) {
        __threadfence_system();
        atomicAdd_system(&p.host->exited, 1u);
    }
}
#endif

__global__ void stop_kernel(Control* ctl) { st_release_gpu(&ctl->stop, 1u); }

// Sets up the device printf buffer before the emulator starts.
__global__ void printf_setup_kernel(int never) {
    if (never == 0x7fffffff) printf("emu\n");
}

// ------------------------------------------------------------------ host runtime

inline void check(cudaError_t e, const char* what) {
    if (e != cudaSuccess) throw std::runtime_error(std::string("emu: ") + what + ": " + cudaGetErrorString(e));
}

// Must run before the first CUDA call of the process.
inline void require_eager_loading() { setenv("CUDA_MODULE_LOADING", "EAGER", 1); }

inline bool eager_loading_active() {
#ifdef GPU_UBENCH_SIM_DEVICE
    return true;  // the simulator loads every module up front
#else
    CUmoduleLoadingMode mode;
    if (cuModuleGetLoadingMode(&mode) != CUDA_SUCCESS) return false;
    return mode == CU_MODULE_EAGER_LOADING;
#endif
}

// What the first launch of a BaM kernel would otherwise set up, lazily and
// measured: the local-memory reservation and the device printf buffer
// (BaM's page cache calls printf). Runtime::start() does it before the
// emulator starts; runs without the emulator (cache_bench --preload) call it
// themselves.
inline void warm_up(size_t stack_bytes, cudaStream_t stream = 0) {
#ifdef GPU_UBENCH_SIM_DEVICE
    (void)stack_bytes;
    (void)stream;
    return;
#endif
    size_t stack = 0;
    check(cudaDeviceGetLimit(&stack, cudaLimitStackSize), "cudaDeviceGetLimit(stack)");
    if (stack < stack_bytes) check(cudaDeviceSetLimit(cudaLimitStackSize, stack_bytes), "cudaDeviceSetLimit(stack)");
    printf_setup_kernel<<<1, 1, 0, stream>>>(0);
    check(cudaStreamSynchronize(stream), "printf setup");
}

struct Options {
    int n_ctas = 2;              // emulator SMs
    int warps_per_cta = kMaxEmuWarps;
    uint32_t idle_sleep_ns = 0;  // __nanosleep when no queue has work
    uint32_t fifo_cap = 0;       // commands in flight per queue, a power of two (0: the SQ size)
    uint32_t post_batch = 32;    // completions per fence/CQE round (clamped to 1..32)
    uint32_t fetch_cap = 32;     // commands fetched per queue visit (0: all new ones); larger
                                 // visits hold up the warp's other queues (CQE lateness)
    uint32_t sample_ns = 10000;      // in-flight series period (>= 1 us)
    uint32_t series_cap = 1u << 20;  // series pairs kept (8 MiB; ~10 s at 10 us; 0: no series)
    int debug_q = -1;            // global queue index whose posts are recorded (-1: off)
    uint32_t pair_copy = 1;      // copy mode: two 4 KiB reads copied together (0: one at a time)
    uint32_t post_first = 1;     // post what is due before fetching, due against the post time (0: old order)
    size_t stack_bytes = 2048;   // per-thread local memory reserved before start
    double start_timeout_s = 10.0;
};

// Options from GPU_UBENCH_EMU_{SMS,WARPS,IDLE_NS,FIFO_CAP,POST_BATCH,FETCH_CAP,
// SAMPLE_US,SERIES_CAP,DEBUG_Q,PAIR_COPY,POST_FIRST} over `o`.
inline Options options_from_env(Options o = Options()) {
    auto get = [](const char* k) -> const char* {
        const char* v = std::getenv(k);
        return (v && *v) ? v : nullptr;
    };
    auto u32 = [](const char* k, const char* v) {
        char* end = nullptr;
        const unsigned long x = std::strtoul(v, &end, 0);
        if (!end || *end || x > 0xffffffffull) throw std::runtime_error(std::string("bad ") + k + ": " + v);
        return (uint32_t)x;
    };
    if (const char* v = get("GPU_UBENCH_EMU_SMS")) o.n_ctas = (int)u32("GPU_UBENCH_EMU_SMS", v);
    if (const char* v = get("GPU_UBENCH_EMU_WARPS")) o.warps_per_cta = (int)u32("GPU_UBENCH_EMU_WARPS", v);
    if (const char* v = get("GPU_UBENCH_EMU_IDLE_NS")) o.idle_sleep_ns = u32("GPU_UBENCH_EMU_IDLE_NS", v);
    if (const char* v = get("GPU_UBENCH_EMU_FIFO_CAP")) o.fifo_cap = u32("GPU_UBENCH_EMU_FIFO_CAP", v);
    if (const char* v = get("GPU_UBENCH_EMU_POST_BATCH")) o.post_batch = u32("GPU_UBENCH_EMU_POST_BATCH", v);
    if (const char* v = get("GPU_UBENCH_EMU_FETCH_CAP")) o.fetch_cap = u32("GPU_UBENCH_EMU_FETCH_CAP", v);
    if (const char* v = get("GPU_UBENCH_EMU_SAMPLE_US")) o.sample_ns = (uint32_t)(std::atof(v) * 1000);
    if (const char* v = get("GPU_UBENCH_EMU_SERIES_CAP")) o.series_cap = u32("GPU_UBENCH_EMU_SERIES_CAP", v);
    if (const char* v = get("GPU_UBENCH_EMU_DEBUG_Q")) o.debug_q = std::atoi(v);
    if (const char* v = get("GPU_UBENCH_EMU_PAIR_COPY")) o.pair_copy = u32("GPU_UBENCH_EMU_PAIR_COPY", v);
    if (const char* v = get("GPU_UBENCH_EMU_POST_FIRST")) o.post_first = u32("GPU_UBENCH_EMU_POST_FIRST", v);
    return o;
}

struct Totals {
    uint64_t fetched = 0, writes = 0, completed = 0, bytes = 0, busy_visits = 0, cq_full = 0, fifo_full_polls = 0;
    uint64_t max_inflight = 0, lag_sum_ns = 0, lag_max_ns = 0, iter_max_ns = 0;
    uint64_t fetch_ns = 0, payload_ns = 0, cqe_ns = 0;  // emulator time per phase, summed over queues
    uint64_t fast_copies = 0, fast_pairs = 0;           // payloads by the 4 KiB path, in pairs
    // Over the warps that own queues (queue q belongs to warp q % warps):
    uint32_t warps = 0;
    double warp_busy_mean = 0, warp_busy_max = 0;  // fraction of the loop spent visiting queues
    double iter_mean_ns = 0;                       // mean over warps of loop time / iterations
    double sm_cycles_per_ns = 0;                   // SM clock over the emulator's life
};

// Serves the queues of every Controller registered with bam_emu::registry().
class Runtime {
public:
    Runtime(const bam_emu::SsdConfig& cfg, const Options& opt, int device) : cfg_(cfg), opt_(opt), device_(device) {
        bam_emu::validate_config(cfg_);
        try {
            check(cudaSetDevice(device_), "cudaSetDevice");
            cudaDeviceProp prop;
            check(cudaGetDeviceProperties(&prop, device_), "cudaGetDeviceProperties");
            if (opt_.n_ctas < 1 || opt_.n_ctas >= prop.multiProcessorCount) throw std::runtime_error("emu: bad n_ctas");
            if (opt_.warps_per_cta < 1 || opt_.warps_per_cta > kMaxEmuWarps)
                throw std::runtime_error("emu: warps_per_cta must be 1.." + std::to_string(kMaxEmuWarps));
            opt_.post_batch = std::min<uint32_t>(std::max<uint32_t>(opt_.post_batch, 1), 32);
            opt_.sample_ns = std::max<uint32_t>(opt_.sample_ns, 1000);
            smem_bytes_ = prop.sharedMemPerBlockOptin;

            std::vector<QueueDesc> descs;
            std::vector<DevModel> devs;
            size_t fifo_entries = 0;
            for (Controller* c : bam_emu::registry().controllers()) {
                if (!c) continue;
                DevModel m = {};
                m.capacity_lbas = c->ns.size;
                m.nsid = c->ns.ns_id;
                m.lat_ns = bam_emu::latency_in_effect(cfg_);
                m.lat_sum = cfg_.lat_model == "sum" ? 1u : 0u;
                m.ps_per_cmd = cfg_.ps_per_cmd;
                m.ps_per_byte = cfg_.ps_per_byte;
                m.write_lat_ns = bam_emu::write_latency(cfg_);
                m.write_ps_per_cmd = bam_emu::write_command_cost(cfg_);
                m.write_ps_per_byte = bam_emu::write_byte_cost(cfg_);
                m.lba_bytes = c->ns.lba_data_size;
                m.mps = (uint32_t)c->ctrl->page_size;
                const uint16_t dev = (uint16_t)devs.size();
                devs.push_back(m);
                for (uint16_t i = 0; i < c->n_qps; i++) {
                    QueuePair* qp = c->h_qps[i];
                    QueueDesc d = {};
                    d.sq = (const nvm_cmd_t*)qp->sq.vaddr;
                    d.cq = (nvm_cpl_t*)qp->cq.vaddr;
                    d.sq_db = qp->sq.db;
                    d.cq_db = qp->cq.db;
                    d.sq_mask = qp->sq.qs - 1;
                    d.cq_mask = qp->cq.qs - 1;
                    d.cq_log2 = qp->cq.qs_log2;
                    d.fifo_cap = opt_.fifo_cap ? opt_.fifo_cap : qp->sq.qs;
                    if (d.fifo_cap & (d.fifo_cap - 1)) throw std::runtime_error("emu: fifo_cap must be a power of two");
                    fifo_cap_ = std::max(fifo_cap_, d.fifo_cap);
                    d.qid = qp->sq.no;
                    d.dev = dev;
                    fifo_entries += d.fifo_cap;
                    descs.push_back(d);
                }
            }
            if (descs.empty()) throw std::runtime_error("emu: no emulated controllers registered");
            n_queues_ = (uint32_t)descs.size();
            const uint32_t lanes = 32u * opt_.n_ctas * opt_.warps_per_cta;
            if (n_queues_ > lanes) throw std::runtime_error("emu: more queues than emulator lanes");
#ifndef GPU_UBENCH_SIM_DEVICE  // no emulator kernel runs there
            if ((size_t)opt_.warps_per_cta * 32 * sizeof(QueueDesc) > smem_bytes_)
                throw std::runtime_error("emu: descriptor table exceeds shared memory");
#endif

            if (cfg_.data == bam_emu::DataMode::copy) {
                load_image(static_cast<uint32_t>(devs.size()));
                for (size_t i = 0; i < devs.size(); ++i) {
                    devs[i].regions = d_regions_ + i * regions_per_device_;
                    devs[i].n_regions = regions_per_device_;
                }
            }

            check(cudaMalloc((void**)&d_fifo_, fifo_entries * sizeof(Inflight)), "cudaMalloc(fifo)");
            size_t off = 0;
            for (auto& d : descs) {
                d.fifo = d_fifo_ + off;
                off += d.fifo_cap;
            }
            check(cudaMalloc((void**)&d_queues_, descs.size() * sizeof(QueueDesc)), "cudaMalloc(queues)");
            check(cudaMemcpy(d_queues_, descs.data(), descs.size() * sizeof(QueueDesc), cudaMemcpyHostToDevice),
                  "copy queues");
            check(cudaMalloc((void**)&d_devs_, devs.size() * sizeof(DevModel)), "cudaMalloc(devs)");
            check(cudaMemcpy(d_devs_, devs.data(), devs.size() * sizeof(DevModel), cudaMemcpyHostToDevice), "copy devs");
            n_devs_ = (uint32_t)devs.size();
            check(cudaMalloc((void**)&d_vclock_, devs.size() * sizeof(unsigned long long)), "cudaMalloc(vclock)");
            check(cudaMemset(d_vclock_, 0, devs.size() * sizeof(unsigned long long)), "memset(vclock)");
            check(cudaMalloc((void**)&d_qstats_, descs.size() * sizeof(QueueStats)), "cudaMalloc(qstats)");
            check(cudaMemset(d_qstats_, 0, descs.size() * sizeof(QueueStats)), "memset(qstats)");
            check(cudaMalloc((void**)&d_ctl_, sizeof(Control)), "cudaMalloc(ctl)");
            check(cudaMemset(d_ctl_, 0, sizeof(Control)), "memset(ctl)");
            check(cudaMalloc((void**)&d_cta_smid_, opt_.n_ctas * sizeof(uint32_t)), "cudaMalloc(smid)");
            check(cudaMalloc((void**)&d_inflight_, 2 * sizeof(uint32_t)), "cudaMalloc(inflight)");
            if (opt_.series_cap)
                check(cudaMalloc((void**)&d_series_, (size_t)opt_.series_cap * 2 * sizeof(uint32_t)), "cudaMalloc(series)");
            if (opt_.debug_q >= 0)
                check(cudaMalloc((void**)&d_dbg_, (1 + kDbgRecords * kDbgWords) * sizeof(unsigned long long)), "cudaMalloc(dbg)");
            check(cudaHostAlloc((void**)&host_, sizeof(HostMirror), cudaHostAllocMapped), "cudaHostAlloc(mirror)");
            std::memset((void*)host_, 0, sizeof(HostMirror));
            check(cudaHostGetDevicePointer((void**)&d_host_, (void*)host_, 0), "mirror device pointer");
            check(cudaStreamCreateWithFlags(&stream_, cudaStreamNonBlocking), "cudaStreamCreate");
#ifndef GPU_UBENCH_SIM_DEVICE
            check(cudaFuncSetAttribute(emulator_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem_bytes_),
                  "cudaFuncSetAttribute(smem)");
            check(cudaFuncSetAttribute(emulator_kernel, cudaFuncAttributePreferredSharedMemoryCarveout,
                                       cudaSharedmemCarveoutMaxShared),
                  "cudaFuncSetAttribute(carveout)");
#endif
            check(cudaDeviceSynchronize(), "setup sync");
        } catch (...) {
            release_resources();
            throw;
        }
    }

    ~Runtime() {
        if (running_) {
            // Failing run: stop the emulator but free nothing -- cudaFree
            // would wait for any workload kernel still stuck on its queues.
            host_->abort = 1;
            cudaStreamSynchronize(stream_);
            return;
        }
        release_resources();
    }

    Runtime(const Runtime&) = delete;
    Runtime& operator=(const Runtime&) = delete;

    // Launch and wait until every emulator CTA is resident.
    void start() {
        if (running_) throw std::runtime_error("emu: already running");
        if (!eager_loading_active())
            throw std::runtime_error("emu: CUDA lazy module loading is active; call emu::require_eager_loading() "
                                     "before any CUDA call (or set CUDA_MODULE_LOADING=EAGER)");
        std::memset((void*)host_, 0, sizeof(HostMirror));
        warm_up(opt_.stack_bytes, stream_);
        check(cudaMemsetAsync(d_ctl_, 0, sizeof(Control), stream_), "reset ctl");
        check(cudaMemsetAsync(d_vclock_, 0, n_devs_ * sizeof(unsigned long long), stream_), "reset vclock");
        check(cudaMemsetAsync(d_qstats_, 0, n_queues_ * sizeof(QueueStats), stream_), "reset qstats");
        KernelParams kp = {};
        kp.queues = d_queues_;
        kp.n_queues = n_queues_;
        kp.devs = d_devs_;
        kp.vclock_ps = d_vclock_;
        kp.qstats = d_qstats_;
        kp.ctl = d_ctl_;
        kp.host = d_host_;
        kp.cta_smid = d_cta_smid_;
        kp.data_mode = (uint32_t)cfg_.data;
        kp.idle_sleep_ns = opt_.idle_sleep_ns;
        kp.post_batch = opt_.post_batch;
        check(cudaMemsetAsync(d_inflight_, 0, 2 * sizeof(uint32_t), stream_), "reset inflight");
        kp.inflight = d_inflight_;
        kp.series_n = d_inflight_ + 1;
        kp.series = d_series_;
        kp.series_cap = d_series_ ? opt_.series_cap : 0;
        kp.sample_ns = opt_.sample_ns;
        kp.fetch_cap = opt_.fetch_cap;
        kp.post_first = opt_.post_first ? 1u : 0u;
        kp.pair_copy = opt_.pair_copy ? 1u : 0u;
        kp.dbg_q = ~0u;
        if (d_dbg_) {
            check(cudaMemsetAsync(d_dbg_, 0, (1 + kDbgRecords * kDbgWords) * sizeof(unsigned long long), stream_),
                  "reset dbg");
            kp.dbg = d_dbg_;
            kp.dbg_q = (uint32_t)opt_.debug_q;
        }
#ifdef GPU_UBENCH_SIM_DEVICE
        // the simulator serves the registered queues (src/sim_device.cu)
        (void)kp;
        running_ = true;
        return;
#else
        emulator_kernel<<<opt_.n_ctas, 32 * opt_.warps_per_cta, smem_bytes_, stream_>>>(kp);
        check(cudaGetLastError(), "emulator launch");
        running_ = true;
#endif
        const auto t0 = std::chrono::steady_clock::now();
        while (*(volatile unsigned int*)&host_->started < (unsigned)opt_.n_ctas) {
            if (std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() > opt_.start_timeout_s)
                throw std::runtime_error("emu: emulator CTAs did not become resident");
            std::this_thread::yield();
        }
    }

    // Stop the emulator once all work enqueued so far on `work` has finished.
    void stop_after(cudaStream_t work) {
#ifdef GPU_UBENCH_SIM_DEVICE
        (void)work;
        return;
#endif
        stop_kernel<<<1, 1, 0, work>>>(d_ctl_);
        check(cudaGetLastError(), "stop launch");
    }

    // Wait for the emulator to exit. On timeout, raise the host abort flag.
    void join(double timeout_s = 120.0) {
        if (!running_) return;
        const auto t0 = std::chrono::steady_clock::now();
        bool aborted = false;
        for (;;) {
            cudaError_t e = cudaStreamQuery(stream_);
            if (e == cudaSuccess) break;
            if (e != cudaErrorNotReady) check(e, "emulator stream");
            if (!aborted &&
                std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() > timeout_s) {
                std::fprintf(stderr, "emu: join timeout, heartbeat=%llu; aborting emulator\n",
                             (unsigned long long)host_->heartbeat);
                host_->abort = 1;
                aborted = true;
            }
            std::this_thread::sleep_for(std::chrono::microseconds(200));
        }
        running_ = false;
        qstats_.resize(n_queues_);
        check(cudaMemcpy(qstats_.data(), d_qstats_, n_queues_ * sizeof(QueueStats), cudaMemcpyDeviceToHost),
              "copy qstats");
        smids_.resize(opt_.n_ctas);
        check(cudaMemcpy(smids_.data(), d_cta_smid_, opt_.n_ctas * sizeof(uint32_t), cudaMemcpyDeviceToHost),
              "copy smids");
        uint32_t live[2] = {0, 0};
        check(cudaMemcpy(live, d_inflight_, sizeof(live), cudaMemcpyDeviceToHost), "copy inflight");
        inflight_at_stop_ = live[0];
        series_taken_ = live[1];
        const uint32_t kept = std::min(series_taken_, d_series_ ? opt_.series_cap : 0u);
        series_.resize((size_t)kept * 2);
        if (kept)
            check(cudaMemcpy(series_.data(), d_series_, series_.size() * sizeof(uint32_t), cudaMemcpyDeviceToHost),
                  "copy series");
        if (aborted) throw std::runtime_error("emu: emulator had to be aborted");
    }

    Totals totals() const {
        Totals t;
        const uint32_t n_warps = (uint32_t)(opt_.n_ctas * opt_.warps_per_cta);
        std::vector<uint64_t> busy(n_warps, 0), loop(n_warps, 0), cycles(n_warps, 0), iters(n_warps, 0);
        for (uint32_t q = 0; q < qstats_.size(); q++) {
            const QueueStats& s = qstats_[q];
            t.fetched += s.fetched;
            t.writes += s.writes;
            t.completed += s.completed;
            t.bytes += s.bytes;
            t.busy_visits += s.busy_visits;
            t.cq_full += s.cq_full;
            t.fifo_full_polls += s.fifo_full_polls;
            t.max_inflight = std::max<uint64_t>(t.max_inflight, s.max_inflight);
            t.lag_sum_ns += s.lag_sum_ns;
            t.lag_max_ns = std::max<uint64_t>(t.lag_max_ns, s.lag_max_ns);
            t.iter_max_ns = std::max<uint64_t>(t.iter_max_ns, s.iter_max_ns);
            t.fetch_ns += s.t_fetch_ns;
            t.payload_ns += s.t_payload_ns;
            t.cqe_ns += s.t_cqe_ns;
            t.fast_copies += s.fast_copies;
            t.fast_pairs += s.fast_pairs;
            // Loop time, cycles and iterations are the owning warp's, the
            // same in each of its queues; visit time adds up over them.
            const uint32_t w = q % n_warps;
            busy[w] += s.t_fetch_ns + s.t_cqe_ns;
            loop[w] = s.loop_ns;
            cycles[w] = s.loop_cycles;
            iters[w] = s.iters;
        }
        uint64_t loop_sum = 0, cycle_sum = 0;
        for (uint32_t w = 0; w < n_warps; w++) {
            if (!loop[w]) continue;
            const double f = (double)busy[w] / (double)loop[w];
            t.warp_busy_mean += f;
            t.warp_busy_max = std::max(t.warp_busy_max, f);
            t.iter_mean_ns += iters[w] ? (double)loop[w] / (double)iters[w] : 0.0;
            loop_sum += loop[w];
            cycle_sum += cycles[w];
            t.warps++;
        }
        if (t.warps) {
            t.warp_busy_mean /= t.warps;
            t.iter_mean_ns /= t.warps;
        }
        t.sm_cycles_per_ns = loop_sum ? (double)cycle_sum / (double)loop_sum : 0.0;
        return t;
    }

    // The device side's activity: the window from the first fetch to the last
    // completion over all queues, commands per used queue, and the sampled
    // number of commands in flight inside that window (percentiles over
    // samples, which are ~equally spaced; zero_frac = device idle).
    std::string activity_json() const {
        uint64_t first = ~0ull, last = 0, used = 0, cmin = ~0ull, cmax = 0, csum = 0;
        for (const auto& q : qstats_) {
            if (!q.completed) continue;
            used++;
            csum += q.completed;
            cmin = q.completed < cmin ? q.completed : cmin;
            cmax = q.completed > cmax ? q.completed : cmax;
            if (q.first_fetch_ns && q.first_fetch_ns - 1 < first) first = q.first_fetch_ns - 1;
            if (q.last_post_ns && q.last_post_ns - 1 > last) last = q.last_post_ns - 1;
        }
        const double window_ns = (used && last > first) ? (double)(last - first) : 0.0;
        std::vector<uint32_t> in;
        for (size_t i = 0; i + 1 < series_.size(); i += 2) {
            const uint64_t t = (uint64_t)series_[i] * 1000;
            if (used && t >= first && t <= last) in.push_back(series_[i + 1]);
        }
        std::sort(in.begin(), in.end());
        auto pct = [&](double f) { return in.empty() ? 0.0 : (double)in[(size_t)(f * (in.size() - 1))]; };
        double mean = 0;
        size_t zero = 0;
        for (uint32_t v : in) {
            mean += v;
            zero += v == 0;
        }
        std::ostringstream o;
        o << "\"device_window_ms\":" << window_ns / 1e6 << ",\"device_miops\":"
          << (window_ns > 0 ? (double)csum / window_ns * 1e3 : 0.0) << ",\"queues_used\":" << used
          << ",\"completed_per_queue\":{\"min\":" << (used ? cmin : 0) << ",\"mean\":"
          << (used ? (double)csum / used : 0.0) << ",\"max\":" << cmax << "}"
          << ",\"inflight\":{\"sample_us\":" << opt_.sample_ns / 1e3 << ",\"samples\":" << in.size()
          << ",\"taken\":" << series_taken_ << ",\"cap\":" << (d_series_ ? opt_.series_cap : 0u)
          << ",\"truncated\":" << (series_taken_ > (d_series_ ? opt_.series_cap : 0u) ? "true" : "false")
          << ",\"mean\":" << (in.empty() ? 0.0 : mean / in.size()) << ",\"p10\":" << pct(0.10)
          << ",\"p50\":" << pct(0.50) << ",\"p90\":" << pct(0.90) << ",\"max\":" << (in.empty() ? 0 : in.back())
          << ",\"zero_frac\":" << (in.empty() ? 0.0 : (double)zero / in.size()) << "}";
        return o.str();
    }

    // The in-flight time series as CSV (us after t_base, commands in flight).
    void save_series(const std::string& path) const {
        FILE* f = std::fopen(path.c_str(), "w");
        if (!f) throw std::runtime_error("emu: cannot write " + path);
        std::fprintf(f, "t_us,inflight\n");
        for (size_t i = 0; i + 1 < series_.size(); i += 2) std::fprintf(f, "%u,%u\n", series_[i], series_[i + 1]);
        std::fclose(f);
    }

    // Device pointer to the stop word, for callers that stop the emulator
    // from their own kernels.
    Control* control() const { return d_ctl_; }
    const std::vector<uint32_t>& smids() const { return smids_; }
    const std::vector<QueueStats>& queue_stats() const { return qstats_; }
    uint32_t n_queues() const { return n_queues_; }
    uint32_t n_devices() const { return n_devs_; }
    const Options& options() const { return opt_; }
    size_t smem_bytes() const { return smem_bytes_; }
    bool running() const { return running_; }
    // Options::debug_q: the posts of that queue as kDbgWords words each (due,
    // post time, visit time, FIFO head, FIFO tail, batch size), at most
    // kDbgRecords.
    std::vector<unsigned long long> debug_records() const {
        if (!d_dbg_) return {};
        std::vector<unsigned long long> d(1 + kDbgRecords * kDbgWords);
        check(cudaMemcpy(d.data(), d_dbg_, d.size() * sizeof(d[0]), cudaMemcpyDeviceToHost), "copy dbg");
        d.resize(1 + std::min<unsigned long long>(d[0], kDbgRecords) * kDbgWords);
        d.erase(d.begin());
        return d;
    }

    // Writes region k to <prefix>.r<k> (DataMode::copy); returns the image
    // spec that loads them back at the same offsets.
    std::string save_image(const std::string& prefix, uint32_t device = 0) const {
        if (running_) throw std::runtime_error("cannot save image while emulator is running");
        if (device >= n_devs_) throw std::runtime_error("invalid image device index");
        std::string spec;
        std::vector<char> buf;
        for (size_t local = 0; local < regions_per_device_; local++) {
            const size_t k = device * regions_per_device_ + local;
            const Region& r = regions_[k].region;
            const std::string path = prefix + (n_devs_ > 1 ? ".d" + std::to_string(device) : "") +
                                     ".r" + std::to_string(local);
            std::ofstream f(path, std::ios::binary);
            if (!f) throw std::runtime_error("emu: cannot write " + path);
            const uint64_t chunk = 64ull << 20;
            for (uint64_t o = 0; o < r.bytes; o += chunk) {
                const uint64_t n = std::min(chunk, r.bytes - o);
                if (cfg_.backing_on_host) {
                    f.write((const char*)regions_[k].host + o, (std::streamsize)n);
                } else {
                    buf.resize(n);
                    check(cudaMemcpy(buf.data(), r.mem + o, n, cudaMemcpyDeviceToHost), "save region");
                    f.write(buf.data(), (std::streamsize)n);
                }
                if (!f) throw std::runtime_error("emu: failed image write " + path);
            }
            f.close();
            if (!f) throw std::runtime_error("emu: failed image close " + path);
            spec += (spec.empty() ? "" : ";") + std::to_string(r.dev_start) + "=" + path + ":0";
        }
        return spec;
    }

    uint64_t image_bytes() const {
        uint64_t b = 0;
        for (const auto& r : regions_) b += r.region.bytes;
        return b;
    }

    // Everything that shaped the run (effective options included) and what
    // the emulator saw.
    std::string json() const {
        const Totals t = totals();
        std::ostringstream o;
        o << "{\"profile\":\"" << cfg_.profile << "\",\"lat_ns\":" << cfg_.lat_ns << ",\"lat0_ns\":" << cfg_.lat0_ns
          << ",\"lat_model\":\"" << cfg_.lat_model << "\",\"latency_ns\":" << bam_emu::latency_in_effect(cfg_)
          << ",\"ps_per_cmd\":" << cfg_.ps_per_cmd << ",\"ps_per_byte\":" << cfg_.ps_per_byte
          << ",\"write_latency_ns\":" << bam_emu::write_latency(cfg_)
          << ",\"write_ps_per_cmd\":" << bam_emu::write_command_cost(cfg_)
          << ",\"write_ps_per_byte\":" << bam_emu::write_byte_cost(cfg_)
          << ",\"lba_bytes\":" << cfg_.lba_bytes << ",\"mps\":" << cfg_.mps << ",\"max_queues\":" << cfg_.max_queues
          << ",\"capacity_bytes\":" << cfg_.capacity_bytes << ",\"data\":\"" << bam_emu::data_mode_name(cfg_.data)
          << "\",\"doorbells\":\"" << (cfg_.doorbells == bam_emu::DoorbellMem::gpu ? "gpu" : "host")
          << "\",\"image_regions\":" << regions_.size() << ",\"image_bytes\":" << image_bytes()
          << ",\"image_loaded_bytes\":" << loaded_bytes_
          << ",\"image_scope\":\"per_device\",\"image_regions_per_device\":" << regions_per_device_
          << ",\"backing\":\"" << (cfg_.backing_on_host ? "host" : "gpu") << "\""
          << ",\"n_devices\":" << n_devs_ << ",\"n_queues\":" << n_queues_ << ",\"emu_ctas\":" << opt_.n_ctas
          << ",\"emu_warps_per_cta\":" << opt_.warps_per_cta << ",\"emu_smem_bytes\":" << smem_bytes_
          << ",\"post_batch\":" << opt_.post_batch << ",\"fetch_cap\":" << opt_.fetch_cap
          << ",\"pair_copy\":" << (opt_.pair_copy ? 1 : 0) << ",\"post_first\":" << (opt_.post_first ? 1 : 0)
          << ",\"idle_sleep_ns\":" << opt_.idle_sleep_ns << ",\"fifo_cap\":" << fifo_cap_
          << ",\"fetched\":" << t.fetched << ",\"write_commands\":" << t.writes << ",\"completed\":" << t.completed
          << ",\"bytes\":" << t.bytes << ",\"busy_visits\":" << t.busy_visits << ",\"cq_full\":" << t.cq_full
          << ",\"fifo_full_polls\":" << t.fifo_full_polls << ",\"max_inflight_per_queue\":" << t.max_inflight
          << ",\"inflight_at_stop\":" << inflight_at_stop_
          << ",\"post_lag_mean_ns\":" << (t.completed ? (double)t.lag_sum_ns / t.completed : 0.0)
          << ",\"post_lag_max_ns\":" << t.lag_max_ns
          << ",\"warp_busy_fraction\":{\"mean\":" << t.warp_busy_mean << ",\"max\":" << t.warp_busy_max
          << ",\"warps\":" << t.warps << "}"
          << ",\"iter_mean_ns\":" << t.iter_mean_ns << ",\"iter_max_ns\":" << t.iter_max_ns
          << ",\"sm_cycles_per_ns\":" << t.sm_cycles_per_ns
          << ",\"emu_ns_per_command\":{\"fetch_incl_payload\":" << (t.fetched ? (double)t.fetch_ns / t.fetched : 0.0)
          << ",\"payload\":" << (t.fetched ? (double)t.payload_ns / t.fetched : 0.0)
          << ",\"cqe\":" << (t.completed ? (double)t.cqe_ns / t.completed : 0.0) << "}"
          << ",\"fast_copies\":" << t.fast_copies << ",\"fast_pairs\":" << t.fast_pairs
          << "," << activity_json()
          << ",\"smids\":[";
        for (size_t i = 0; i < smids_.size(); i++) o << (i ? "," : "") << smids_[i];
        o << "]}";
        return o.str();
    }

private:
    void release_resources() {
        if (d_fifo_) cudaFree(d_fifo_);
        if (d_queues_) cudaFree(d_queues_);
        if (d_devs_) cudaFree(d_devs_);
        if (d_vclock_) cudaFree(d_vclock_);
        if (d_qstats_) cudaFree(d_qstats_);
        if (d_ctl_) cudaFree(d_ctl_);
        if (d_cta_smid_) cudaFree(d_cta_smid_);
        if (d_dbg_) cudaFree(d_dbg_);
        if (d_inflight_) cudaFree(d_inflight_);
        if (d_series_) cudaFree(d_series_);
        for (auto& r : regions_) {
            if (cfg_.backing_on_host) { if (r.host) cudaFreeHost(r.host); }
            else if (r.region.mem) cudaFree(r.region.mem);
        }
        if (d_regions_) cudaFree(d_regions_);
        if (host_) cudaFreeHost((void*)host_);
        if (stream_) cudaStreamDestroy(stream_);
    }

    // Builds the DataMode::copy regions from cfg_.image and fills them.
    void load_image(uint32_t devices) {
        const auto resolved = resolve_image(cfg_.image, cfg_.capacity_bytes);
        uint64_t total = 0;
        for (const auto& r : resolved) total += r.segment.bytes;  // non-overlapping, bounded by capacity
        if (devices && total > (~0ull - (256ull << 20)) / devices)
            throw std::runtime_error("SSD image total size overflow");
        total *= devices;
        regions_per_device_ = static_cast<uint32_t>(resolved.size());
        if (!cfg_.backing_on_host) {
            size_t free_b = 0, total_b = 0;
            check(cudaMemGetInfo(&free_b, &total_b), "cudaMemGetInfo");
            if (total + (256ull << 20) > free_b)
                throw std::runtime_error("emu: SSD image needs " + std::to_string(total >> 20) + " MiB of GPU memory, " +
                                         std::to_string(free_b >> 20) + " MiB free (GPU_UBENCH_SSD_BACKING=host "
                                         "keeps it in pinned host memory)");
        }
        std::vector<char> staging;
        for (uint32_t device = 0; device < devices; ++device) {
            for (const auto& resolved_region : resolved) {
                const auto& g = resolved_region.segment;
                HostRegion hr;
                hr.region.dev_start = g.offset;
                hr.region.bytes = g.bytes;
                hr.source = g.file.empty() ? "zero" : g.file;
                regions_.push_back(hr);
                auto& owned = regions_.back();
                if (cfg_.backing_on_host) {
                    check(cudaHostAlloc(&owned.host, g.bytes, cudaHostAllocMapped), "cudaHostAlloc(region)");
                    std::memset(owned.host, 0, g.bytes);
                    check(cudaHostGetDevicePointer((void**)&owned.region.mem, owned.host, 0), "region device pointer");
                } else {
                    check(cudaMalloc((void**)&owned.region.mem, g.bytes), "cudaMalloc(region)");
                    check(cudaMemset(owned.region.mem, 0, g.bytes), "cudaMemset(region)");
                }
                if (!g.file.empty()) {
                    std::ifstream f(g.file, std::ios::binary);
                    if (!f) throw std::runtime_error("cannot reopen SSD image: " + g.file);
                    f.seekg((std::streamoff)g.skip);
                    if (!f) throw std::runtime_error("cannot seek SSD image: " + g.file);
                    const uint64_t chunk = 64ull << 20;
                    for (uint64_t o = 0; o < resolved_region.source_bytes; o += chunk) {
                        const uint64_t want = std::min<uint64_t>(chunk, resolved_region.source_bytes - o);
                        char* dst;
                        if (cfg_.backing_on_host) {
                            dst = (char*)owned.host + o;
                        } else {
                            staging.resize(want);
                            dst = staging.data();
                        }
                        read_image_chunk(f, dst, want, g.file);
                        if (!cfg_.backing_on_host)
                            check(cudaMemcpy(owned.region.mem + o, dst, want, cudaMemcpyHostToDevice), "load region");
                        loaded_bytes_ += want;
                    }
                }
            }
        }
        std::vector<Region> dev;
        for (const auto& r : regions_) dev.push_back(r.region);
        check(cudaMalloc((void**)&d_regions_, dev.size() * sizeof(Region)), "cudaMalloc(regions)");
        check(cudaMemcpy(d_regions_, dev.data(), dev.size() * sizeof(Region), cudaMemcpyHostToDevice), "copy regions");
    }

    uint64_t loaded_bytes_ = 0;
    uint32_t regions_per_device_ = 0;
    bam_emu::SsdConfig cfg_;
    Options opt_;
    int device_;
    size_t smem_bytes_ = 0;

    uint32_t n_queues_ = 0, n_devs_ = 0;
    Inflight* d_fifo_ = nullptr;
    QueueDesc* d_queues_ = nullptr;
    DevModel* d_devs_ = nullptr;
    unsigned long long* d_vclock_ = nullptr;
    QueueStats* d_qstats_ = nullptr;
    uint32_t* d_inflight_ = nullptr;  // [0] commands in flight, [1] series pairs taken
    uint32_t* d_series_ = nullptr;
    uint32_t series_taken_ = 0, inflight_at_stop_ = 0, fifo_cap_ = 0;
    std::vector<uint32_t> series_;    // (us after t_base, commands in flight) pairs
    Control* d_ctl_ = nullptr;
    uint32_t* d_cta_smid_ = nullptr;
    volatile HostMirror* host_ = nullptr;
    HostMirror* d_host_ = nullptr;
    struct HostRegion {
        Region region = {};    // device view
        void* host = nullptr;  // host allocation (host backing)
        std::string source;    // file or "zero"
    };
    std::vector<HostRegion> regions_;
    Region* d_regions_ = nullptr;
    unsigned long long* d_dbg_ = nullptr;  // Options::debug_q post records
    cudaStream_t stream_ = nullptr;
    bool running_ = false;
    std::vector<QueueStats> qstats_;
    std::vector<uint32_t> smids_;
};

}  // namespace emu
