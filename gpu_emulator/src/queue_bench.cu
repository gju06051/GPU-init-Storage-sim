// queue_bench: BaM's NVMe queue protocol on a real GPU against the emulated SSD.
//
// Every issuing thread repeatedly reads `--io` bytes into its own DMA page,
// as in BaM's block benchmark (benchmarks/block). Two paths:
//   raw  BaM's access_data() sequence (get_cid, sq_enqueue, cq_poll,
//        cq_dequeue, put_cid) with timestamps between the calls. cq_poll gets
//        the head arguments read_data() passes; access_data() itself passes
//        none, which cq_poll dereferences.
//   bam  BaM's read_data(), unchanged, including its enqueue_second() read;
//        only the whole call is timed.
// Emulator timestamps in the completion entry split the wait into
// doorbell->fetch, device service and CQE->poll detection. One command in
// --trace-every (by default enough for ~16k samples), spread evenly over the
// iterations, is recorded for percentiles and --trace-csv; sampling costs
// the protocol ceiling a few percent at 1 in 16, so --trace-every=0 for exact
// ceilings.
// --profile-range brackets the workload kernel alone (workload) or the
// emulator's whole lifetime (run) with cudaProfilerStart/Stop. --threads=0
// --idle-ms=N runs the emulator alone for N ms: the baseline to subtract from
// GPU-wide profiler metrics of runs with a workload.
// --lanes=N issues from the first N lanes of each warp only, and
// --queue-map=thread gives every issuing thread its own queue: they separate
// lanes of one warp contending for a queue from warps doing so. Either one
// switches to separate *_lanes kernels; the default kernels are unchanged.
#include "page_cache.h"
#include "provenance.h"

#include "emu_cli.h"
#include "emu_ssd.cuh"
#include "ub_profile.h"
#include "ubench_common.h"

#include <algorithm>
#include <cinttypes>
#include <vector>

namespace {

enum Phase : int {
    kCid = 0,       // get_cid
    kSubmit,        // command build + sq_enqueue (tickets, SQE copy, tail lock, SQ doorbell)
    kDbToFetch,     // sq_enqueue return -> emulator fetch (negative when fetched earlier)
    kDevice,        // emulator fetch -> CQE post (latency and rate model)
    kPollDetect,    // CQE post -> cq_poll return
    kDequeue,       // cq_dequeue (pos lock, head marks, head lock, CQ doorbell, head wait)
    kCidRelease,    // put_cid
    kTotal,         // whole command
    kNumPhases
};
const char* kPhaseNames[kNumPhases] = {"cid", "submit", "db_to_fetch", "device", "poll_detect",
                                       "dequeue", "cid_release", "total"};

struct Acc {
    unsigned long long n;
    long long sum_ns[kNumPhases];
    unsigned long long sum_cycles_total;
    unsigned long long sum_ns_total_for_clock;
    unsigned long long bad_data;
};

struct TraceRec {
    uint64_t t[6];  // start, cid, submitted, seen, dequeued, end (%globaltimer ns)
    uint64_t fetch, post;
    uint32_t queue, cid_it;  // CID in bits 15:0, iteration in bits 31:16
};

struct KArgs {
    uint64_t n_threads;
    uint32_t reqs;
    uint32_t nblk;
    uint32_t lba_bytes;
    uint32_t io_bytes;
    uint64_t n_lbas;
    uint32_t pattern;  // 0 rand, 1 seq
    uint32_t qmap;     // 0 smid, 1 warp, 2 thread (*_lanes kernels)
    uint32_t verify;
    uint32_t trace_every;
    uint32_t trace_per_thread;  // samples a thread takes at most: ceil(reqs / trace_every)
    uint32_t trace_threads;     // threads that sample (the trace buffer's size / trace_per_thread)
    uint32_t lanes;             // issuing lanes per warp (*_lanes kernels)
};

using emu::globaltimer_ns;

__device__ __forceinline__ uint64_t mix64(uint64_t x) {
    x ^= x >> 33;
    x *= 0xff51afd7ed558ccdull;
    x ^= x >> 33;
    x *= 0xc4ceb9fe1a85ec53ull;
    x ^= x >> 33;
    return x;
}

// 64-bit time from its low 32 bits, nearest to ref.
__device__ __forceinline__ uint64_t widen(uint64_t ref, uint32_t lo) {
    uint64_t t = (ref & ~0xffffffffull) | lo;
    if (t > ref + (1ull << 31)) t -= (1ull << 32);
    else if (t + (1ull << 31) < ref) t += (1ull << 32);
    return t;
}

__device__ __forceinline__ uint64_t ld_volatile_u64(const void* p) {
    uint64_t v;
    asm volatile("ld.volatile.global.u64 %0, [%1];" : "=l"(v) : "l"(p) : "memory");
    return v;
}

__device__ __forceinline__ uint64_t pick_lba(const KArgs& a, uint64_t tid, uint32_t it) {
    const uint64_t k = tid * a.reqs + it;
    const uint64_t slots = a.n_lbas / a.nblk;
    const uint64_t s = a.pattern == 0 ? mix64(k + 0x9e3779b97f4a7c15ull) % slots : k % slots;
    return s * a.nblk;
}

// Thread tid samples iterations it with (tid + it) % trace_every == 0: a
// per-thread phase, so every iteration is sampled alike, 1 in trace_every.
// (The earlier (tid * reqs + it) % trace_every picked the same iterations of
// every thread, only the first when trace_every is a multiple of reqs, which
// biased the percentiles towards the start-up burst.) Each sample has a fixed
// slot, tid * trace_per_thread + it / trace_every: a shared atomic counter in
// the loop slowed BaM's cq_dequeue ~7 % at the protocol ceiling. Returns the
// slot, or -1.
__device__ __forceinline__ uint32_t sample_slot(const KArgs& a, uint32_t tid, uint32_t it) {
    if (!a.trace_every || tid >= a.trace_threads || (tid + it) % a.trace_every) return ~0u;
    return tid * a.trace_per_thread + it / a.trace_every;
}

// The issuing thread's index: the global thread index in the default kernels;
// in the *_lanes kernels lanes [0, a.lanes) of each warp issue, numbered
// consecutively, and the other lanes get ~0 (beyond n_threads: idle).
template <bool kLanes>
__device__ __forceinline__ uint64_t issuing_tid(const KArgs& a) {
    const uint64_t g = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (!kLanes) return g;
    return lane_id() < a.lanes ? (g >> 5) * a.lanes + lane_id() : ~0ull;
}

template <bool kLanes>
__device__ __forceinline__ void pick_queue(Controller** ctrls, page_cache_d_t* pc, const KArgs& a, uint64_t tid,
                                           QueuePair*& qp, uint32_t& queue) {
    uint32_t ctrl = 0, q = 0;
    if (lane_id() == 0) {
        ctrl = pc->ctrl_counter->fetch_add(1, simt::memory_order_relaxed) % (pc->n_ctrls);
        const uint32_t key = a.qmap == 0 ? get_smid() : (uint32_t)((blockIdx.x * blockDim.x + threadIdx.x) >> 5);
        q = key % (ctrls[ctrl]->n_qps);
    }
    ctrl = __shfl_sync(0xffffffffu, ctrl, 0);
    q = __shfl_sync(0xffffffffu, q, 0);
    if (kLanes && a.qmap == 2) q = (uint32_t)(tid % ctrls[ctrl]->n_qps);
    qp = ctrls[ctrl]->d_qps + q;
    queue = ctrl * 65536u + q;
}

__device__ __forceinline__ void mark_sm(uint32_t* sm_mask) {
    if (threadIdx.x == 0) {
        const uint32_t s = get_smid();
        atomicOr(&sm_mask[s >> 5], 1u << (s & 31));
    }
}

__device__ __forceinline__ uint32_t check_data(const page_cache_d_t* pc, uint64_t entry, uint64_t lba,
                                               const KArgs& a) {
    const uint8_t* buf = pc->base_addr + entry * pc->page_size;
    const uint64_t w0 = (lba * a.lba_bytes) >> 3;
    const uint64_t wl = w0 + (a.io_bytes >> 3) - 1;
    return (ld_volatile_u64(buf) != w0) + (ld_volatile_u64(buf + a.io_bytes - 8) != wl);
}

// The kernel's code decides how many issuing threads are resident and how
// fast BaM's inlined queue code spins, so instrumentation must not grow it:
// storing a thread index in the trace took it from 72 to 80 registers (6
// instead of 7 CTAs per SM), which cost the ideal device's 65,536-thread
// rows ~20 %, and forcing it back to 72 slowed cq_dequeue ~9 %. The record
// reports the occupancy (workload_*).
template <bool kLanes>
__device__ __forceinline__ void raw_body(Controller** ctrls, page_cache_d_t* pc, KArgs a, Acc* acc,
                                         TraceRec* trace, uint32_t* sm_mask) {
    mark_sm(sm_mask);
    const uint64_t tid = issuing_tid<kLanes>(a);
    QueuePair* qp;
    uint32_t queue;
    pick_queue<kLanes>(ctrls, pc, a, tid, qp, queue);

    long long sum[kNumPhases] = {0};
    unsigned long long cyc_total = 0, ns_total = 0, bad = 0, n = 0;
    if (tid < a.n_threads) {
        for (uint32_t it = 0; it < a.reqs; ++it) {
            const uint64_t lba = pick_lba(a, tid, it);
            const long long c0 = clock64();
            const uint64_t t0 = globaltimer_ns();
            const uint16_t cid = get_cid(&(qp->sq));
            const uint64_t t1 = globaltimer_ns();
            nvm_cmd_t cmd;
            nvm_cmd_header(&cmd, cid, NVM_IO_READ, qp->nvmNamespace);
            const uint64_t prp1 = pc->prp1[tid];
            const uint64_t prp2 = pc->prps ? pc->prp2[tid] : 0;
            nvm_cmd_data_ptr(&cmd, prp1, prp2);
            nvm_cmd_rw_blks(&cmd, lba, a.nblk);
            (void)sq_enqueue(&qp->sq, &cmd);
            const uint64_t t2 = globaltimer_ns();
            uint32_t head, head_;
            const uint32_t cq_pos = cq_poll(&qp->cq, cid, &head, &head_);
            const uint64_t t3 = globaltimer_ns();
            const volatile uint32_t* ce = ((volatile nvm_cpl_t*)qp->cq.vaddr)[cq_pos].dword;
            const uint32_t fetch_lo = ce[0], post_lo = ce[1];
            cq_dequeue(&qp->cq, cq_pos, &qp->sq, head, head_);
            const uint64_t t4 = globaltimer_ns();
            put_cid(&qp->sq, cid);
            const uint64_t t5 = globaltimer_ns();
            const long long c5 = clock64();

            const uint64_t tf = widen(t3, fetch_lo), tp = widen(t3, post_lo);
            sum[kCid] += (long long)(t1 - t0);
            sum[kSubmit] += (long long)(t2 - t1);
            sum[kDbToFetch] += (long long)tf - (long long)t2;
            sum[kDevice] += (long long)tp - (long long)tf;
            sum[kPollDetect] += (long long)t3 - (long long)tp;
            sum[kDequeue] += (long long)(t4 - t3);
            sum[kCidRelease] += (long long)(t5 - t4);
            sum[kTotal] += (long long)(t5 - t0);
            cyc_total += (unsigned long long)(c5 - c0);
            ns_total += t5 - t0;
            ++n;
            if (a.verify) bad += check_data(pc, tid, lba, a);
            const uint32_t slot = sample_slot(a, (uint32_t)tid, it);
            if (slot != ~0u) {
                TraceRec r;
                r.t[0] = t0; r.t[1] = t1; r.t[2] = t2; r.t[3] = t3; r.t[4] = t4; r.t[5] = t5;
                r.fetch = tf;
                r.post = tp;
                r.queue = queue;
                r.cid_it = cid | (it << 16);
                trace[slot] = r;
            }
        }
    }
    // One atomic per warp and field.
#pragma unroll
    for (int p = 0; p < kNumPhases; ++p) {
        long long v = sum[p];
        for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
        sum[p] = v;
    }
    for (int o = 16; o > 0; o >>= 1) {
        n += __shfl_xor_sync(0xffffffffu, n, o);
        cyc_total += __shfl_xor_sync(0xffffffffu, cyc_total, o);
        ns_total += __shfl_xor_sync(0xffffffffu, ns_total, o);
        bad += __shfl_xor_sync(0xffffffffu, bad, o);
    }
    if (lane_id() == 0 && n) {
        atomicAdd(&acc->n, n);
        for (int p = 0; p < kNumPhases; ++p) atomicAdd((unsigned long long*)&acc->sum_ns[p], (unsigned long long)sum[p]);
        atomicAdd(&acc->sum_cycles_total, cyc_total);
        atomicAdd(&acc->sum_ns_total_for_clock, ns_total);
        atomicAdd(&acc->bad_data, bad);
    }
}

__global__ void __launch_bounds__(128) raw_kernel(Controller** ctrls, page_cache_d_t* pc, KArgs a, Acc* acc,
                                                  TraceRec* trace, uint32_t* sm_mask) {
    raw_body<false>(ctrls, pc, a, acc, trace, sm_mask);
}

__global__ void __launch_bounds__(128) raw_lanes_kernel(Controller** ctrls, page_cache_d_t* pc, KArgs a, Acc* acc,
                                                        TraceRec* trace, uint32_t* sm_mask) {
    raw_body<true>(ctrls, pc, a, acc, trace, sm_mask);
}

template <bool kLanes>
__device__ __forceinline__ void bam_body(Controller** ctrls, page_cache_d_t* pc, KArgs a, Acc* acc,
                                         TraceRec* trace, uint32_t* sm_mask) {
    mark_sm(sm_mask);
    const uint64_t tid = issuing_tid<kLanes>(a);
    QueuePair* qp;
    uint32_t queue;
    pick_queue<kLanes>(ctrls, pc, a, tid, qp, queue);

    unsigned long long total = 0, bad = 0, n = 0;
    if (tid < a.n_threads) {
        for (uint32_t it = 0; it < a.reqs; ++it) {
            const uint64_t lba = pick_lba(a, tid, it);
            const uint64_t t0 = globaltimer_ns();
            read_data(pc, qp, lba, a.nblk, tid);
            const uint64_t t5 = globaltimer_ns();
            total += t5 - t0;
            ++n;
            if (a.verify) bad += check_data(pc, tid, lba, a);
            const uint32_t slot = sample_slot(a, (uint32_t)tid, it);
            if (slot != ~0u) {
                TraceRec r = {};
                r.t[0] = t0;
                r.t[5] = t5;
                r.queue = queue;
                r.cid_it = it << 16;
                trace[slot] = r;
            }
        }
    }
    for (int o = 16; o > 0; o >>= 1) {
        n += __shfl_xor_sync(0xffffffffu, n, o);
        total += __shfl_xor_sync(0xffffffffu, total, o);
        bad += __shfl_xor_sync(0xffffffffu, bad, o);
    }
    if (lane_id() == 0 && n) {
        atomicAdd(&acc->n, n);
        atomicAdd((unsigned long long*)&acc->sum_ns[kTotal], total);
        atomicAdd(&acc->bad_data, bad);
    }
}

__global__ void __launch_bounds__(128) bam_kernel(Controller** ctrls, page_cache_d_t* pc, KArgs a, Acc* acc,
                                                  TraceRec* trace, uint32_t* sm_mask) {
    bam_body<false>(ctrls, pc, a, acc, trace, sm_mask);
}

__global__ void __launch_bounds__(128) bam_lanes_kernel(Controller** ctrls, page_cache_d_t* pc, KArgs a, Acc* acc,
                                                        TraceRec* trace, uint32_t* sm_mask) {
    bam_body<true>(ctrls, pc, a, acc, trace, sm_mask);
}

// Host view of queue state while kernels still run (the timeout path): a
// separate non-blocking stream and pinned buffers allocated up front, since
// cudaFreeHost and friends would wait for the stuck kernels.
class QueueDumper {
public:
    explicit QueueDumper(uint32_t max_q) : max_q_(max_q) {
        UB_CHECK(cudaStreamCreateWithFlags(&s_, cudaStreamNonBlocking));
        UB_CHECK(cudaHostAlloc((void**)&qp_, sizeof(QueuePair) + 64, cudaHostAllocDefault));
        UB_CHECK(cudaHostAlloc((void**)&words_, 64, cudaHostAllocDefault));
    }
    // Never freed: only used when the process is about to be abandoned.
    void dump(const Controller* c) const {
        for (uint32_t q = 0; q < std::min<uint32_t>(max_q_, c->n_qps); q++) {
            UB_CHECK(cudaMemcpyAsync(qp_, c->d_qps + q, sizeof(QueuePair), cudaMemcpyDeviceToHost, s_));
            UB_CHECK(cudaStreamSynchronize(s_));
            const QueuePair* qp = reinterpret_cast<const QueuePair*>(qp_);
            const nvm_queue_t& sqv = qp->sq;
            const nvm_queue_t& cqv = qp->cq;
            UB_CHECK(cudaMemcpyAsync(words_ + 0, (const void*)sqv.db, 4, cudaMemcpyDeviceToHost, s_));
            UB_CHECK(cudaMemcpyAsync(words_ + 1, (const void*)cqv.db, 4, cudaMemcpyDeviceToHost, s_));
            UB_CHECK(cudaMemcpyAsync(words_ + 4, (const void*)cqv.vaddr, 16, cudaMemcpyDeviceToHost, s_));
            UB_CHECK(cudaStreamSynchronize(s_));
            std::fprintf(stderr,
                         "  q%u sq{head=%u tail=%u in_ticket=%u tail_lock=%u db=%u} cq{head=%u tail=%u head_lock=%u "
                         "db=%u} cqe0={%08x %08x %08x %08x}\n",
                         q, sqv.head.load(), sqv.tail.load(), sqv.in_ticket.load(), sqv.tail_lock.load(), words_[0],
                         cqv.head.load(), cqv.tail.load(), cqv.head_lock.load(), words_[1], words_[4], words_[5],
                         words_[6], words_[7]);
        }
    }

private:
    uint32_t max_q_;
    cudaStream_t s_ = nullptr;
    unsigned char* qp_ = nullptr;
    uint32_t* words_ = nullptr;
};

double percentile(std::vector<double>& v, double p) {
    if (v.empty()) return 0;
    const size_t k = std::min(v.size() - 1, (size_t)(p / 100.0 * (v.size() - 1) + 0.5));
    std::nth_element(v.begin(), v.begin() + k, v.end());
    return v[k];
}

int run(int argc, char** argv) {
    emu::require_eager_loading();
    ub::Args args(argc, argv);
    const int device = (int)args.u64("device", 0, "CUDA device");
    const emu::Options eo = ub::emu_args(args, true);
    const uint32_t n_ctrls = (uint32_t)args.u64("ctrls", 1, "emulated SSDs");
    const uint32_t n_queues = (uint32_t)args.u64("queues", 128, "queue pairs per SSD (BaM numQueues)");
    const uint64_t qdepth = args.u64("qdepth", 1024, "queue depth (BaM queueDepth)");
    const uint32_t io = (uint32_t)args.u64("io", 4096, "bytes per command");
    const uint64_t threads = args.u64("threads", 65536, "issuing threads (0: emulator alone, see --idle-ms)");
    const uint32_t block = (uint32_t)args.u64("block", 128, "threads per CTA (32..128, a multiple of 32)");
    const uint32_t reqs = (uint32_t)args.u64("reqs", 8, "commands per thread");
    const std::string path = args.choice("path", {"raw", "bam"}, "raw (instrumented access_data) | bam (read_data)");
    const std::string pattern = args.choice("pattern", {"rand", "seq"}, "LBA pattern");
    const std::string qmap =
        args.choice("queue-map", {"smid", "warp", "thread"}, "queue choice: smid (BaM) | warp | thread");
    const uint32_t lanes = (uint32_t)args.u64("lanes", 32, "issuing lanes per warp (1..32)");
    const bool verify = args.flag("verify", true, "check payload words (pattern mode)");
    const std::string trace_every_s =
        args.str("trace-every", "auto", "sample 1 in N commands (0: off; auto: ~16k samples)");
    const uint64_t trace_cap = args.u64("trace-cap", 1 << 22, "max samples (buffer of 72 B each)");
    const std::string trace_csv = args.str("trace-csv", "", "write samples to this CSV");
    const std::string out = args.str("out", "", "append the JSON record to this file");
    const std::string label = args.str("label", "", "free-form label");
    const double timeout_s = args.f64("timeout", 300, "abort if the workload runs longer (s)");
    const double idle_ms = args.f64("idle-ms", 0, "with --threads=0: how long the emulator runs alone (ms)");
    const bool debug = args.flag("debug", false, "print SM placement, per-queue emulator stats and debug posts");
    ub::ProfileRange prof(args.str("profile-range", "none", "cudaProfilerStart/Stop window: none|workload|run"),
                          {"workload", "run"});
    args.finish("queue_bench", "BaM NVMe queue protocol against a GPU-resident emulated SSD");

    const bam_emu::SsdConfig& cfg = bam_emu::config();
    const uint32_t lba = cfg.lba_bytes;
    if (lba == 0 || io % lba || io < lba) throw std::runtime_error("--io must be a multiple of --lba");
    if (block < 32 || block > 128 || block % 32) throw std::runtime_error("--block must be 32, 64, 96 or 128");
    if (lanes == 0 || lanes > 32) throw std::runtime_error("--lanes must be within 1..32");
    if (threads == 0 && idle_ms <= 0) throw std::runtime_error("--threads=0 needs --idle-ms");
    if (threads && reqs == 0) throw std::runtime_error("--reqs must be at least 1");
    if (n_ctrls == 0 || n_queues == 0) throw std::runtime_error("--ctrls and --queues must be at least 1");
    const bool do_verify = verify && cfg.data == bam_emu::DataMode::pattern;
    const uint32_t trace_every =
        trace_every_s == "auto" ? (uint32_t)std::max<uint64_t>(1, (threads * reqs + 16383) / 16384)
                                : (uint32_t)ub::Args::parse_size(trace_every_s);

    UB_CHECK(cudaSetDevice(device));
    std::vector<Controller*> ctrls;
    for (uint32_t i = 0; i < n_ctrls; i++)
        ctrls.push_back(new Controller(("emu" + std::to_string(i)).c_str(), 1, device, qdepth, n_queues));
    std::vector<Controller*> ctrl_devptrs;
    for (auto* c : ctrls) ctrl_devptrs.push_back((Controller*)c->d_ctrl_ptr);
    Controller** d_ctrls = nullptr;
    UB_CHECK(cudaMalloc(&d_ctrls, sizeof(Controller*) * n_ctrls));
    UB_CHECK(cudaMemcpy(d_ctrls, ctrl_devptrs.data(), sizeof(Controller*) * n_ctrls, cudaMemcpyHostToDevice));

    // One DMA page per issuing thread, as BaM's block benchmark allocates it.
    page_cache_t h_pc(io, std::max<uint64_t>(threads, 1), device, *ctrls[0], (uint64_t)64, ctrls);
    page_cache_d_t* d_pc = h_pc.d_pc_ptr;

    KArgs ka = {};
    ka.n_threads = threads;
    ka.reqs = reqs;
    ka.nblk = io / lba;
    ka.lba_bytes = lba;
    ka.io_bytes = io;
    ka.n_lbas = ctrls[0]->ns.size;
    ka.pattern = pattern == "seq" ? 1 : 0;
    ka.qmap = qmap == "warp" ? 1 : qmap == "thread" ? 2 : 0;
    ka.lanes = lanes;
    const bool lanes_kernels = lanes != 32 || qmap == "thread";
    ka.verify = do_verify ? 1 : 0;
    ka.trace_every = trace_every;
    ka.trace_per_thread = trace_every ? (reqs + trace_every - 1) / trace_every : 0;
    ka.trace_threads = ka.trace_per_thread
                           ? (uint32_t)std::min<uint64_t>(threads, std::min<uint64_t>(trace_cap, 0xffffffffu) / ka.trace_per_thread)
                           : 0;
    const uint64_t trace_slots = (uint64_t)ka.trace_threads * ka.trace_per_thread;

    Acc* d_acc = nullptr;
    TraceRec* d_trace = nullptr;
    uint32_t* d_sm_mask = nullptr;
    UB_CHECK(cudaMalloc(&d_acc, sizeof(Acc)));
    UB_CHECK(cudaMemset(d_acc, 0, sizeof(Acc)));
    UB_CHECK(cudaMalloc(&d_trace, sizeof(TraceRec) * std::max<uint64_t>(1, trace_slots)));
    UB_CHECK(cudaMemset(d_trace, 0, sizeof(TraceRec) * std::max<uint64_t>(1, trace_slots)));
    UB_CHECK(cudaMalloc(&d_sm_mask, 32 * sizeof(uint32_t)));
    UB_CHECK(cudaMemset(d_sm_mask, 0, 32 * sizeof(uint32_t)));

    emu::Runtime rt(cfg, eo, device);
    const QueueDumper dumper(8);
    // How many issuing threads can be resident at once (the rest start as
    // earlier CTAs finish). Queried before the emulator starts.
    cudaFuncAttributes fa;
    int ctas_per_sm = 0, n_sms = 0;
    const void* kfn = path == "raw" ? (lanes_kernels ? (const void*)raw_lanes_kernel : (const void*)raw_kernel)
                                    : (lanes_kernels ? (const void*)bam_lanes_kernel : (const void*)bam_kernel);
    UB_CHECK(cudaFuncGetAttributes(&fa, kfn));
    UB_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&ctas_per_sm, kfn, (int)block, 0));
    UB_CHECK(cudaDeviceGetAttribute(&n_sms, cudaDevAttrMultiProcessorCount, device));
    const uint64_t resident = (uint64_t)ctas_per_sm * (uint64_t)(n_sms - eo.n_ctas) * block / 32 * lanes;

    cudaStream_t work;
    UB_CHECK(cudaStreamCreateWithFlags(&work, cudaStreamNonBlocking));
    cudaEvent_t ev0, ev1;
    UB_CHECK(cudaEventCreate(&ev0));
    UB_CHECK(cudaEventCreate(&ev1));
    UB_CHECK(cudaDeviceSynchronize());

    emu::warm_up(eo.stack_bytes);  // outside the profiler range: raising the stack limit clears local memory
    prof.begin("run");
    {
        ub::NvtxRange r("emulator start");
        rt.start();
    }
    const uint64_t grid_threads = (threads + lanes - 1) / lanes * 32;  // whole warps, `lanes` issuing in each
    const uint32_t grid = (uint32_t)((grid_threads + block - 1) / block);
    prof.begin("workload");
    nvtxRangePushA(threads ? ("workload " + path).c_str() : "emulator idle");
    UB_CHECK(cudaEventRecord(ev0, work));
    if (threads == 0)
        std::this_thread::sleep_for(std::chrono::microseconds((int64_t)(idle_ms * 1e3)));
    else if (path == "raw" && lanes_kernels)
        raw_lanes_kernel<<<grid, block, 0, work>>>(d_ctrls, d_pc, ka, d_acc, d_trace, d_sm_mask);
    else if (path == "raw")
        raw_kernel<<<grid, block, 0, work>>>(d_ctrls, d_pc, ka, d_acc, d_trace, d_sm_mask);
    else if (lanes_kernels)
        bam_lanes_kernel<<<grid, block, 0, work>>>(d_ctrls, d_pc, ka, d_acc, d_trace, d_sm_mask);
    else
        bam_kernel<<<grid, block, 0, work>>>(d_ctrls, d_pc, ka, d_acc, d_trace, d_sm_mask);
    UB_CHECK(cudaGetLastError());
    UB_CHECK(cudaEventRecord(ev1, work));
    if (prof.scope() != "workload") rt.stop_after(work);

    if (!ub::wait_event(ev1, timeout_s)) {
        std::fprintf(stderr, "queue_bench: workload did not finish within %.0f s\n", timeout_s);
        for (auto* c : ctrls) dumper.dump(c);
        std::fflush(nullptr);
        std::_Exit(ub::kExitTimeout);  // no runtime teardown: it would wait for the stuck kernels
    }
    nvtxRangePop();
    prof.end("workload");
    if (prof.scope() == "workload") rt.stop_after(work);
    {
        ub::NvtxRange r("emulator stop");
        rt.join();
    }
    prof.end("run");
    float ms = 0;
    UB_CHECK(cudaEventElapsedTime(&ms, ev0, ev1));

    Acc acc;
    UB_CHECK(cudaMemcpy(&acc, d_acc, sizeof(Acc), cudaMemcpyDeviceToHost));
    uint32_t sm_mask[32];
    UB_CHECK(cudaMemcpy(sm_mask, d_sm_mask, sizeof(sm_mask), cudaMemcpyDeviceToHost));
    std::vector<TraceRec> tr(trace_slots);  // slots of iterations a thread never reached stay empty
    if (trace_slots)
        UB_CHECK(cudaMemcpy(tr.data(), d_trace, trace_slots * sizeof(TraceRec), cudaMemcpyDeviceToHost));
    tr.erase(std::remove_if(tr.begin(), tr.end(), [](const TraceRec& r) { return r.t[5] == 0; }), tr.end());
    const uint64_t n_samples = tr.size();
    uint64_t extra_reads = 0;
    UB_CHECK(cudaMemcpy(&extra_reads, h_pc.pdt.extra_reads, sizeof(uint64_t), cudaMemcpyDeviceToHost));

    int sm_overlap = 0, workload_sms = 0;
    for (int w = 0; w < 32; w++) workload_sms += __builtin_popcount(sm_mask[w]);
    for (uint32_t s : rt.smids()) {
        const int hit = (sm_mask[s >> 5] >> (s & 31)) & 1;
        sm_overlap += hit;
        if (hit && debug) std::fprintf(stderr, "workload ran on emulator SM %u\n", s);
    }
    if (debug) {
        std::fprintf(stderr, "workload SMs:");
        for (int s = 0; s < 1024; s++)
            if ((sm_mask[s >> 5] >> (s & 31)) & 1) std::fprintf(stderr, " %d", s);
        std::fprintf(stderr, "\n");
        const auto& qs = rt.queue_stats();  // per-queue emulator breakdown
        for (size_t i = 0; i < qs.size() && i < 4; i++)
            std::fprintf(stderr,
                         "q%zu iters=%llu loop_ns=%llu visits=%llu completed=%llu | per visit us: fetch %.1f "
                         "(payload %.1f) complete %.1f | iter_max %.1f us\n",
                         i, qs[i].iters, qs[i].loop_ns, qs[i].busy_visits, qs[i].completed,
                         qs[i].busy_visits ? qs[i].t_fetch_ns / 1e3 / qs[i].busy_visits : 0.0,
                         qs[i].busy_visits ? qs[i].t_payload_ns / 1e3 / qs[i].busy_visits : 0.0,
                         qs[i].busy_visits ? qs[i].t_cqe_ns / 1e3 / qs[i].busy_visits : 0.0, qs[i].iter_max_ns / 1e3);
        const std::vector<unsigned long long> d = rt.debug_records();  // --emu-debug-q
        for (size_t i = 0; i < d.size() / emu::kDbgWords && i < 40; i++) {
            const unsigned long long* r = &d[i * emu::kDbgWords];
            std::fprintf(stderr, "post lag_us=%.1f visit_minus_due_us=%.1f fifo_head=%llu fifo_tail=%llu n=%llu\n",
                         ((double)r[1] - (double)r[0]) / 1e3, ((double)r[2] - (double)r[0]) / 1e3, r[3], r[4], r[5]);
        }
    }

    const emu::Totals et = rt.totals();
    const double sec = ms / 1e3;
    ub::Json res;
    res.kv("commands", (uint64_t)acc.n)
        .kv("elapsed_ms", (double)ms)
        .kv("miops", acc.n / sec / 1e6)
        .kv("gbps", (double)acc.n * io / sec / 1e9)
        .kv("device_commands", et.completed)
        .kv("extra_reads", extra_reads)
        .kv("bad_data_words", (uint64_t)acc.bad_data)
        .kv("verified", do_verify)
        .kv("workload_sms", workload_sms)
        .kv("sm_overlap_with_emulator", sm_overlap)
        .kv("little_outstanding", acc.n ? (double)acc.sum_ns[kTotal] / 1e9 / sec : 0.0)
        .kv("workload_regs", fa.numRegs)
        .kv("workload_local_bytes", (uint64_t)fa.localSizeBytes)
        .kv("workload_ctas_per_sm", ctas_per_sm)
        .kv("workload_resident_threads", resident)
        .kv("all_threads_resident", threads <= resident);
    ub::Json mean;
    for (int p = 0; p < kNumPhases; p++)
        if (path == "raw" || p == kTotal) mean.kv(kPhaseNames[p], acc.n ? (double)acc.sum_ns[p] / acc.n : 0.0);
    res.raw("mean_ns", mean.str());
    if (path == "raw" && acc.sum_ns_total_for_clock)
        res.kv("sm_cycles_per_ns", (double)acc.sum_cycles_total / (double)acc.sum_ns_total_for_clock);

    // Percentiles from the sampled commands.
    ub::Json pct;
    auto add_pct = [&](const char* name, std::vector<double>& v) {
        ub::Json j;
        j.kv("p50", percentile(v, 50)).kv("p90", percentile(v, 90)).kv("p99", percentile(v, 99)).kv("n", (uint64_t)v.size());
        pct.raw(name, j.str());
    };
    if (n_samples) {
        std::vector<double> ph[kNumPhases];
        for (const auto& r : tr) {
            ph[kTotal].push_back((double)(r.t[5] - r.t[0]));
            if (path != "raw") continue;
            ph[kCid].push_back((double)(r.t[1] - r.t[0]));
            ph[kSubmit].push_back((double)(r.t[2] - r.t[1]));
            ph[kDbToFetch].push_back((double)((long long)r.fetch - (long long)r.t[2]));
            ph[kDevice].push_back((double)((long long)r.post - (long long)r.fetch));
            ph[kPollDetect].push_back((double)((long long)r.t[3] - (long long)r.post));
            ph[kDequeue].push_back((double)(r.t[4] - r.t[3]));
            ph[kCidRelease].push_back((double)(r.t[5] - r.t[4]));
        }
        for (int p = 0; p < kNumPhases; p++)
            if (!ph[p].empty()) add_pct(kPhaseNames[p], ph[p]);
        res.raw("sampled_ns", pct.str());
    }
    if (!trace_csv.empty() && n_samples) {
        FILE* f = std::fopen(trace_csv.c_str(), "w");
        if (!f) throw std::runtime_error("cannot open " + trace_csv);
        std::fprintf(f, "queue,cid,it,t_start,t_cid,t_submitted,t_fetch,t_post,t_seen,t_dequeued,t_end\n");
        for (const auto& r : tr)
            std::fprintf(f, "%u,%u,%u,%" PRIu64 ",%" PRIu64 ",%" PRIu64 ",%" PRIu64 ",%" PRIu64 ",%" PRIu64 ",%" PRIu64
                            ",%" PRIu64 "\n",
                         r.queue, r.cid_it & 0xffffu, r.cid_it >> 16, r.t[0], r.t[1], r.t[2], r.fetch, r.post, r.t[3],
                         r.t[4], r.t[5]);
        std::fclose(f);
    }

    ub::Json cfgj;
    cfgj.kv("path", path)
        .kv("ctrls", n_ctrls)
        .kv("queues_per_ctrl", (uint32_t)ctrls[0]->n_qps)
        .kv("sq_entries", (uint32_t)ctrls[0]->h_qps[0]->sq.qs)
        .kv("cq_entries", (uint32_t)ctrls[0]->h_qps[0]->cq.qs)
        .kv("lba", lba)
        .kv("io", io)
        .kv("threads", threads)
        .kv("block", block)
        .kv("reqs", reqs)
        .kv("pattern", pattern)
        .kv("queue_map", qmap)
        .kv("lanes", lanes)
        .kv("trace_every", trace_every)
        .kv("trace_method", "phase")
        .kv("trace_threads", (uint64_t)ka.trace_threads)
        .kv("idle_ms", threads ? 0.0 : idle_ms)
        .kv("profile_range", prof.scope());
    ub::Json rec;
    rec.kv("bench", "queue_bench")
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
    cudaFree(d_acc);
    cudaFree(d_trace);
    cudaFree(d_sm_mask);
    cudaFree(d_ctrls);
    for (auto* c : ctrls) delete c;
    return acc.bad_data == 0 ? 0 : ub::kExitBadData;
}

}  // namespace

int main(int argc, char** argv) {
    return ub::guarded_main("queue_bench", [&] { return run(argc, argv); });
}
