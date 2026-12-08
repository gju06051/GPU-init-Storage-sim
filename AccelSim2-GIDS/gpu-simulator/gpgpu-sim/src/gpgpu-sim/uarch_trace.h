// Copyright (c) 2026 GIDS-sim contributors. See LICENSE.md.
// -gpgpu_uarch_trace: where memory requests spend their time, and which
// hardware stage the request that blocks a sampled warp is in.
//
// Request accounting. Every mem_fetch's life, creation to deletion, is split
// into: the time before its translation starts, the translation itself (the
// gpu_vm request latency, accept to translated), the wait after translation
// to enter the L1 or the interconnect, the SM-local time before its first
// memory-status change (LDST queues, the L1 pipeline, L1 hit latency), and
// the time in each mem_fetch_status after that. Per request class the stage
// sums equal the requests' summed lifetimes. Each kernel's statistics append
// them, and lifetime / translation histograms, to -gpgpu_uarch_trace_file.
//
// Warp-stall attribution. With -gpgpu_pc_sample_period, a sample of a warp
// in long_scoreboard also records the stage of the request it waits for: the
// oldest live request of the warp whose instruction writes a register its
// next instruction needs. A warp waiting on atomics, a membar or memory order
// gets the stage of its oldest live request.
//
// Everything here reads simulator state and writes only its own counters:
// enabling it does not change timing. Off (the default), every hook is a
// single flag test.
#ifndef UARCH_TRACE_H
#define UARCH_TRACE_H

#include <string>
#include <vector>

class mem_fetch;
class gpgpu_sim;

namespace uarch_trace {

// Stage codes: values below 32 are mem_fetch_status values; the others refine
// MEM_FETCH_INITIALIZED, the time before a request enters any memory queue.
enum stage_code {
  ST_PRE_XLAT = 32,         // created; its translation has not started
  ST_XLAT = 33,             // translating (requests: the whole translation)
  ST_XLAT_L1_MISS = 34,     // warp samples: waiting on the L1 TLB's MSHR
  ST_XLAT_GPC = 35,         //   in the GPC TLB's queue or MSHR
  ST_XLAT_L2 = 36,          //   in the L2 TLB's queue or MSHR
  ST_XLAT_WALK_QUEUE = 37,  //   in the page-walk queue
  ST_XLAT_WALK = 38,        //   a walker is walking its page
  ST_XLAT_READY = 39,       // translated; waiting to enter the L1 or the icnt
  ST_SM_LOCAL = 40,         // in the SM before its first memory-status change
  ST_L1_MSHR = 41,          // in the SM, merged into an L1 MSHR entry: waits
                            // for another request's fill (a secondary miss)
  ST_UNACCOUNTED = 61,      // requests: lifetime no stage covers (expected 0)
  ST_NONE = 62,             // warp samples: no live request of the warp
  ST_NA = 63,               // warp samples: state not attributed
  ST_N = 64
};

enum req_class {
  RC_LOAD = 0,
  RC_STORE,
  RC_ATOMIC,
  RC_LOCAL,
  RC_CONST_TEX,
  RC_INST,
  RC_L1_WRBK,
  RC_L2_WRBK,
  RC_PTE,      // page-walk reads (gpu_vm)
  RC_STORAGE,  // GIDS storage-path requests (native backend, SSD DMA, ...)
  RC_DERIVED,  // sector or write children of another request
  RC_OTHER,
  RC_N
};

const char *stage_name(unsigned stage);
const char *class_name(unsigned cls);

// Set once from the options; both false (the default) make every hook a no-op.
extern bool g_requests;  // per-request stage accounting
extern bool g_warps;     // per-warp live requests for stall attribution
void init(gpgpu_sim *gpu, bool requests, bool warps);

// mem_fetch hooks
void on_create(mem_fetch *mf, unsigned long long cycle);
void on_mshr_merge(mem_fetch *mf);  // a cache MSHR hit (L1: the SM-local one)
void on_status(mem_fetch *mf, unsigned old_status, unsigned long long since,
               unsigned long long now);
void on_delete(mem_fetch *mf);

// The stage of the request that blocks warp (sid, wid). regs: the registers
// of the warp's next instruction with long-op writes pending; empty: the
// warp's oldest live request.
unsigned blocking_stage(unsigned sid, unsigned wid,
                        const std::vector<unsigned> &regs);

// Append the request statistics since the last call to path, tagged with the
// kernels whose statistics are being printed, and reset them.
void dump(const char *path, const std::vector<unsigned> &uids,
          const std::vector<std::string> &names);

}  // namespace uarch_trace

#endif
