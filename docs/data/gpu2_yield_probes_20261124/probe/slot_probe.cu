// How long does a lane wait at a loop-header YIELD while other lanes of its warp are in BaM's own loops?
// The kernel is BaM's range_d_t::acquire_page with page_cache_d_t::find_slot inlined (third_party/bam/include/
// page_cache.h, same statements, same memory orders, same PTX instruction forms as libcu++ emits), with
// read_data replaced by timed passes of BaM's get_cid / put_cid. A lane's role comes from data only:
//   victim    its page is INVALID and its page cache has FREE slots: it becomes the owner, leaves find_slot in
//             the first iteration, then runs 64 unrolled passes; a pass is
//               do { id = cid_ticket.fetch_add(1) & 65535; old = cid[id].fetch_or(LOCKED, acquire); } while (old == LOCKED);
//               cid[id].store(UNLOCKED, release);   [EXTRA more returning atomics]   one load of the searchers' ticket
//             (PASS 1: yield_probe.cu's pass instead, do { r = atom.exch(word, 0); } while (r); no acquire or release)
//             The loop never iterates, so each pass runs ptxas's loop-header YIELD exactly once.
//   searcher  its page is INVALID and every slot of its page cache is taken (in use or LOCKED): it stays in
//             find_slot (a spin loop without sleep) until the victim frees the slots after its passes
//   waiter    its page is BUSY: it stays in acquire_page's nanosleep loop until the victim marks the page VALID
//   idle      its page is VALID: a hit, it returns at once
// The victim samples the searchers' page ticket every pass, so the searchers' attempts per pass are known.
// Times are %clock64 (SM cycles on a GPU; 4 per cycle in GPGPU-Sim). Output: CSV (see the header lines).
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#define DEV __device__ __forceinline__
DEV uint64_t clk() { uint64_t t; asm volatile("mov.u64 %0, %%clock64;" : "=l"(t)::"memory"); return t; }
DEV uint32_t ld_rlx(const uint32_t* p) { uint32_t v; asm volatile("ld.relaxed.gpu.b32 %0, [%1];" : "=r"(v) : "l"(p) : "memory"); return v; }
DEV uint32_t ld_acq(const uint32_t* p) { uint32_t v; asm volatile("ld.acquire.gpu.b32 %0, [%1];" : "=r"(v) : "l"(p) : "memory"); return v; }
DEV void st_rlx(uint32_t* p, uint32_t v) { asm volatile("st.relaxed.gpu.b32 [%0], %1;" :: "l"(p), "r"(v) : "memory"); }
DEV void st_rel(uint32_t* p, uint32_t v) { asm volatile("st.release.gpu.b32 [%0], %1;" :: "l"(p), "r"(v) : "memory"); }
DEV uint32_t add_rlx(uint32_t* p, uint32_t v) { uint32_t o; asm volatile("atom.add.relaxed.gpu.u32 %0, [%1], %2;" : "=r"(o) : "l"(p), "r"(v) : "memory"); return o; }
DEV uint32_t add_acq(uint32_t* p, uint32_t v) { uint32_t o; asm volatile("atom.add.acquire.gpu.u32 %0, [%1], %2;" : "=r"(o) : "l"(p), "r"(v) : "memory"); return o; }
DEV uint32_t or_acq(uint32_t* p, uint32_t v) { uint32_t o; asm volatile("atom.or.acquire.gpu.b32 %0, [%1], %2;" : "=r"(o) : "l"(p), "r"(v) : "memory"); return o; }
DEV uint32_t and_rel(uint32_t* p, uint32_t v) { uint32_t o; asm volatile("atom.and.release.gpu.b32 %0, [%1], %2;" : "=r"(o) : "l"(p), "r"(v) : "memory"); return o; }
DEV uint32_t xor_rel(uint32_t* p, uint32_t v) { uint32_t o; asm volatile("atom.xor.release.gpu.b32 %0, [%1], %2;" : "=r"(o) : "l"(p), "r"(v) : "memory"); return o; }
DEV uint32_t cas_acq(uint32_t* p, uint32_t cmp, uint32_t val) { uint32_t o; asm volatile("atom.cas.acquire.gpu.b32 %0, [%1], %2, %3;" : "=r"(o) : "l"(p), "r"(cmp), "r"(val) : "memory"); return o; }
DEV uint32_t or_rlx(uint32_t* p, uint32_t v) { uint32_t o; asm volatile("atom.or.relaxed.gpu.b32 %0, [%1], %2;" : "=r"(o) : "l"(p), "r"(v) : "memory"); return o; }
DEV uint32_t and_rlx(uint32_t* p, uint32_t v) { uint32_t o; asm volatile("atom.and.relaxed.gpu.b32 %0, [%1], %2;" : "=r"(o) : "l"(p), "r"(v) : "memory"); return o; }
DEV uint32_t exch_rlx(uint32_t* p, uint32_t v) { uint32_t o; asm volatile("atom.exch.relaxed.gpu.b32 %0, [%1], %2;" : "=r"(o) : "l"(p), "r"(v) : "memory"); return o; }
DEV uint32_t cas_rlx(uint32_t* p, uint32_t cmp, uint32_t val) { uint32_t o; asm volatile("atom.cas.relaxed.gpu.b32 %0, [%1], %2, %3;" : "=r"(o) : "l"(p), "r"(cmp), "r"(val) : "memory"); return o; }
DEV void nsleep(uint32_t ns) { asm volatile("nanosleep.u32 %0;" :: "r"(ns) : "memory"); }

// BaM's constants (page_cache.h, nvm_parallel_queue.h)
#define FREE 2
#define LOCKED 1
#define UNLOCKED 0
#define VALID 0x80000000U
#define BUSY 0x40000000U
#define CNT_SHIFT (29ULL)
#define CNT_MASK 0x1fffffffU
#define DISABLE_BUSY_ENABLE_VALID 0xc0000000U
#define DISABLE_BUSY_MASK 0xbfffffffU
#define NV_NB 0x00U
#define V_NB 0x02U

struct __align__(64) CachePage { uint32_t lock; uint32_t pad; uint64_t translation; uint64_t fill[6]; };   // BaM: 64 bytes a slot
struct __align__(32) DataPage { uint32_t state; uint32_t offset; uint64_t fill[3]; };                      // BaM: 32 bytes a page
struct Cache {   // the fields of page_cache_d_t (and of the queue) that the loops read, loaded from memory every time
    uint32_t* page_ticket;
    uint64_t n_pages;
    CachePage* cache_pages;
    DataPage** ranges;
    uint64_t n_ranges_bits, n_ranges_mask;
    uint32_t *cid_ticket, *cid, *exited, *scratch, *vdone;
    uint64_t total_searchers, total_victims;
};
struct Lane { uint32_t sel, sel0, idx, npass, delay, wbase, nwait, vslot; };

constexpr int kPasses = 64, kStat = 12, kTrace = 512;

// page_cache_d_t::find_slot. ORD 0: BaM's memory orders (acquire CAS / fetch_or, release stores / fetch_and, which ptxas
// turns into CCTL.IVALL after and MEMBAR before); ORD 1: the same loop with every operation relaxed.
// TRACE 1: every iteration also stores its start time (one clock read and one plain store) in the lane's ring of kTrace entries.
template <int ORD, int TRACE>
DEV uint32_t find_slot(const Cache* c, uint64_t address, uint64_t range_id, uint64_t& count, uint64_t* tr) {
    bool fail = true;
    const uint64_t global_address = (address << c->n_ranges_bits) | range_id;
    uint32_t page = 0;
    do {
        if (TRACE) tr[count & (kTrace - 1)] = clk();
        page = add_rlx(c->page_ticket, 1) % (c->n_pages);
        uint32_t v = ld_rlx(&c->cache_pages[page].lock);
        if (v == FREE) {
            const bool lock = (ORD ? cas_rlx(&c->cache_pages[page].lock, v, LOCKED) : cas_acq(&c->cache_pages[page].lock, v, LOCKED)) == v;
            if (lock) {
                c->cache_pages[page].translation = global_address;
                if (ORD) st_rlx(&c->cache_pages[page].lock, UNLOCKED); else st_rel(&c->cache_pages[page].lock, UNLOCKED);
                fail = false;
            }
        } else if (v == UNLOCKED) {
            const bool lock = (ORD ? cas_rlx(&c->cache_pages[page].lock, v, LOCKED) : cas_acq(&c->cache_pages[page].lock, v, LOCKED)) == v;
            if (lock) {
                const uint64_t previous_global_address = c->cache_pages[page].translation;
                const uint64_t previous_range = previous_global_address & c->n_ranges_mask;
                const uint64_t previous_address = previous_global_address >> c->n_ranges_bits;
                const uint32_t expected_state = ld_rlx(&c->ranges[previous_range][previous_address].state);
                const uint32_t cnt = expected_state & CNT_MASK;
                const uint32_t b = expected_state & BUSY;
                if ((cnt == 0) && (b == 0)) {
                    const uint32_t new_expected_state = ORD ? or_rlx(&c->ranges[previous_range][previous_address].state, BUSY) : or_acq(&c->ranges[previous_range][previous_address].state, BUSY);
                    if ((new_expected_state & BUSY) == 0) {
                        if ((new_expected_state & CNT_MASK) == 0) {
                            // (BaM writes a dirty page back here; a read-only run never does)
                            fail = false;
                            if (ORD) and_rlx(&c->ranges[previous_range][previous_address].state, CNT_MASK); else and_rel(&c->ranges[previous_range][previous_address].state, CNT_MASK);
                        } else {
                            if (ORD) and_rlx(&c->ranges[previous_range][previous_address].state, DISABLE_BUSY_MASK); else and_rel(&c->ranges[previous_range][previous_address].state, DISABLE_BUSY_MASK);
                        }
                    }
                }
                if (!fail) c->cache_pages[page].translation = global_address;
                if (ORD) st_rlx(&c->cache_pages[page].lock, UNLOCKED); else st_rel(&c->cache_pages[page].lock, UNLOCKED);
            }
        }
        count++;
    } while (fail);
    return page;
}

template <int EXTRA, int PASS, int ORD, int TRACE>
__global__ void slot_probe(const Cache* caches, DataPage* pages, const Lane* lanes, uint64_t* rec, uint32_t* tk, uint64_t* stat, uint64_t* trace) {
    const uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    const Lane* const ln = lanes + tid;
    const uint64_t t0 = clk();
    uint32_t x = tid;
    for (uint32_t i = 0; i < ln->delay; i++) x = x * 1664525u + 1013904223u;   // ALU only: no memory access, no YIELD
    const Cache* const c = caches + ln->sel;
    const uint64_t index = ln->idx;
    uint64_t attempts = 0, polls = 0, t_slot = 0, ta = 0, tb = 0, rounds = 0;
    uint32_t path = 0, page_trans = 0, tk0 = 0, tk1 = 0, acc = 0;

    // ---- range_d_t::acquire_page ----
    bool fail = true;
    unsigned int ns = 8;
    uint32_t read_state, st, st_new;
    read_state = add_acq(&pages[index].state, 1);
    do {
        st = (read_state >> (CNT_SHIFT + 1)) & 0x03;
        switch (st) {
        case NV_NB:   // invalid
            st_new = or_acq(&pages[index].state, BUSY);
            if ((st_new & BUSY) == 0) {
                const uint32_t st_new_st = (st_new >> (CNT_SHIFT + 1)) & 0x03;
                if (st_new_st == NV_NB) {
                    page_trans = find_slot<ORD, TRACE>(c, index, 0, attempts, trace + (uint64_t)tid * kTrace);
                    t_slot = clk() - t0;
                    add_rlx(c->exited, 1);
                    if (ln->npass) {   // in BaM: read_data (get_cid, sq_enqueue, cq_poll, cq_dequeue, put_cid)
                        const Cache* const c0 = caches + ln->sel0;   // the searchers' page cache
                        uint64_t* const r = rec + (uint64_t)ln->vslot * kPasses * 2;
                        uint32_t* const tkv = tk + (uint64_t)ln->vslot * kPasses;
                        tk0 = ld_rlx(c0->page_ticket);
                        ta = clk() - t0;
#pragma unroll
                        for (int m = 0; m < kPasses; m++) {
                            const uint64_t a = clk();
                            uint32_t id = 0, old;
                            if (PASS == 0) {
                                do {   // get_cid
                                    id = add_rlx(c->cid_ticket, 1) & (65535);
                                    old = or_acq(c->cid + id, LOCKED);
                                } while (old == LOCKED);
                            } else {   // yield_probe.cu's pass: one relaxed returning atomic, no acquire or release
                                do { old = exch_rlx(c->cid + ln->vslot, 0); } while (old != 0);
                            }
                            const uint64_t b = clk();
                            if (PASS == 0) st_rel(c->cid + id, UNLOCKED);   // put_cid
                            if (EXTRA >= 1) acc += add_rlx(c->scratch, 1);
                            if (EXTRA >= 2) acc += add_rlx(c->scratch, 1);
                            if (EXTRA >= 3) acc += add_rlx(c->scratch, 1);
                            if (EXTRA >= 4) acc += add_rlx(c->scratch, 1);
                            r[m * 2] = a;
                            r[m * 2 + 1] = b - a;
                            tkv[m] = ld_rlx(c0->page_ticket);
                        }
                        tb = clk() - t0;
                        tk1 = ld_rlx(c0->page_ticket);
                        // end of the measurement: the warp's waiting lanes see their pages valid ...
                        for (uint32_t i = 0; i < ln->nwait; i++) st_rlx(&pages[ln->wbase + i].state, VALID | 1);
                        // ... and, once every warp's victim has finished its passes (they share the searchers' cache),
                        // the searching lanes find free slots until all of them have left find_slot
                        add_rlx(c0->vdone, 1);
                        for (uint32_t i = 0; ld_rlx(c0->vdone) < (uint32_t)c0->total_victims && i < 4000000; i++) { }
                        while (ld_rlx(c0->exited) < (uint32_t)c0->total_searchers && rounds < 400000) {
                            for (uint32_t i = 0; i < (uint32_t)c0->n_pages; i++) st_rlx(&c0->cache_pages[i].lock, FREE);
                            rounds++;
                        }
                    }
                    pages[index].offset = page_trans;
                    xor_rel(&pages[index].state, DISABLE_BUSY_ENABLE_VALID);
                    path = 1;
                    goto done;   // BaM: return page_trans
                } else {
                    and_rel(&pages[index].state, DISABLE_BUSY_MASK);
                }
            }
            break;
        case V_NB:   // valid
            page_trans = pages[index].offset;
            path = 2;
            goto done;   // BaM: return page_trans
        default:
            break;
        }
        if (fail) {
            nsleep(ns);
            if (ns < 256) ns *= 2;
            read_state = ld_acq(&pages[index].state);
            polls++;
        }
    } while (fail);
done:
    uint64_t* const s = stat + (uint64_t)tid * kStat;
    s[0] = path; s[1] = attempts; s[2] = polls; s[3] = t_slot; s[4] = clk() - t0; s[10] = t0;
    s[5] = tk0; s[6] = tk1; s[7] = ta; s[8] = tb; s[9] = rounds; s[11] = (uint64_t)acc + page_trans + x;
}

// ------------------------------------------------------------------------------------------------ host
enum Role { IDLE = 0, VICTIM = 1, SEARCH = 2, WAIT = 3 };
enum Mode { MIX = 0, INUSE = 1, ALLLOCKED = 2 };   // the searchers' 64 slots: 48 LOCKED + 16 in use / all in use / all LOCKED
struct Config {
    std::string name;
    int extra = 0, mode = MIX, k = 0, w = 0, warps = 1, vlane = 0, slo = 1, wlo = -1, pass = 0, ord = 0, trace = 0;
    uint32_t vdelay = 0, stagger = 0;
};

constexpr int kSlots = 64, kVictimSlots = 8192, kTargets = 64, kCid = 65536;

int main(int argc, char** argv) {
    int reps = 3, max_warps_arg = 1 << 20;
    std::string only;
    for (int i = 1; i < argc; i++) {
        if (!strncmp(argv[i], "--reps=", 7)) reps = atoi(argv[i] + 7);
        else if (!strncmp(argv[i], "--max-warps=", 12)) max_warps_arg = atoi(argv[i] + 12);
        else only = argv[i];
    }
    std::vector<Config> cfgs;
    auto add = [&](std::string name, int k, int w, int mode = MIX, int extra = 0, int warps = 1) -> Config& {
        Config c; c.name = name; c.k = k; c.w = w; c.mode = mode; c.extra = extra; c.warps = warps;
        cfgs.push_back(c); return cfgs.back();
    };
    const int ks[] = {0, 1, 2, 3, 4, 6, 8, 12, 16, 24, 31};
    for (int k : ks) add("M_k" + std::to_string(k), k, 0);                                   // searchers only, mixed slots
    for (int k : {1, 4, 8, 16}) add("U_k" + std::to_string(k), k, 0, INUSE);               // every attempt takes the lock
    for (int k : {1, 4, 8, 16}) add("L_k" + std::to_string(k), k, 0, ALLLOCKED);           // every attempt sees LOCKED
    for (int k : {0, 1, 2, 4, 8, 16}) add("MW_k" + std::to_string(k), k, 31 - k);          // + the rest of the warp waits
    for (int w : {4, 16}) add("W_w" + std::to_string(w), 0, w);                             // waiters only
    for (int k : {1, 4, 8, 16}) add("X_k" + std::to_string(k), k, 0, MIX, 4);              // a longer victim turn
    for (int k : {1, 2, 4, 8}) { Config& c = add("TM_k" + std::to_string(k), k, 0); c.trace = 1; }      // with the searchers' iteration times
    for (int k : {2, 4, 8}) { Config& c = add("TMW_k" + std::to_string(k), k, 31 - k); c.trace = 1; }
    for (int k : {1, 4, 16}) { Config& c = add("R_k" + std::to_string(k), k, 0); c.pass = 1; }         // the victim's pass without acquire/release
    for (int k : {1, 4, 16}) { Config& c = add("O_k" + std::to_string(k), k, 0); c.ord = 1; }          // the searchers' loop with relaxed operations
    for (int k : {4, 16}) { Config& c = add("E_k" + std::to_string(k), k, 0); c.vdelay = 3000; }       // the victim enters late, alone
    for (int k : {4, 16}) { Config& c = add("S_k" + std::to_string(k), k, 0); c.stagger = 400; }       // searchers enter one by one
    { Config& c = add("P_v31_s0", 8, 0); c.vlane = 31; c.slo = 0; }                         // lane positions
    { Config& c = add("P_v15_s16", 8, 0); c.vlane = 15; c.slo = 16; }
    { Config& c = add("P_v15_s7", 8, 0); c.vlane = 15; c.slo = 7; }
    for (int k : {1, 4, 8, 16}) add("G108_k" + std::to_string(k), k, 0, MIX, 0, 108);      // every SM, one warp each, shared cache
    for (int k : {1, 4, 8, 16}) add("G512_k" + std::to_string(k), k, 0, MIX, 0, 512);      // 512 warps as the 4x array
    add("G512W_k8", 8, 23, MIX, 0, 512);

    int max_warps = 1;
    for (const Config& c : cfgs) max_warps = std::max(max_warps, c.warps);
    const int max_threads = max_warps * 32, n_data = kTargets + max_threads;
    const int n_words = 16 * 32;   // 16 lines of 128 bytes for the single words
    uint32_t *d_words, *d_cid, *d_tk;
    CachePage *d_cp0, *d_cp1;
    DataPage *d_pages, **d_ranges;
    Cache* d_caches;
    Lane* d_lanes;
    uint64_t *d_rec, *d_stat, *d_trace;
    bool ok = cudaMalloc(&d_words, n_words * sizeof(uint32_t)) == cudaSuccess && cudaMalloc(&d_cid, kCid * sizeof(uint32_t)) == cudaSuccess &&
              cudaMalloc(&d_cp0, kSlots * sizeof(CachePage)) == cudaSuccess && cudaMalloc(&d_cp1, kVictimSlots * sizeof(CachePage)) == cudaSuccess &&
              cudaMalloc(&d_pages, n_data * sizeof(DataPage)) == cudaSuccess && cudaMalloc(&d_ranges, 64 * sizeof(DataPage*)) == cudaSuccess &&
              cudaMalloc(&d_caches, 2 * sizeof(Cache)) == cudaSuccess && cudaMalloc(&d_lanes, max_threads * sizeof(Lane)) == cudaSuccess &&
              cudaMalloc(&d_rec, (size_t)max_warps * kPasses * 2 * sizeof(uint64_t)) == cudaSuccess &&
              cudaMalloc(&d_tk, (size_t)max_warps * kPasses * sizeof(uint32_t)) == cudaSuccess &&
              cudaMalloc(&d_stat, (size_t)max_threads * kStat * sizeof(uint64_t)) == cudaSuccess &&
              cudaMalloc(&d_trace, (size_t)32 * kTrace * sizeof(uint64_t)) == cudaSuccess;
    if (!ok) { fprintf(stderr, "cudaMalloc failed\n"); return 1; }
    std::vector<DataPage*> h_ranges(64, d_pages);
    cudaMemcpy(d_ranges, h_ranges.data(), 64 * sizeof(DataPage*), cudaMemcpyHostToDevice);
    // single words, each on its own 128-byte line: 0 searchers' ticket, 1 victims' ticket, 2 cid ticket, 3 searchers' exited,
    // 4 victims' exited, 5 scratch, 6 victims that finished their passes
    auto word = [&](int i) { return d_words + i * 32; };

    printf("kind,cfg,rep,extra,mode,k,w,warps,warp,lane,role,a,b,c,d,e,f,g,h,i\n");
    std::vector<uint64_t> h_rec((size_t)max_warps * kPasses * 2), h_stat((size_t)max_threads * kStat);
    std::vector<uint32_t> h_tk((size_t)max_warps * kPasses);
    std::vector<uint64_t> h_trace((size_t)32 * kTrace);
    for (const Config& c : cfgs) {
        if (!only.empty() && c.name.find(only) == std::string::npos) continue;
        if (c.warps > max_warps_arg) continue;
        const int nthreads = c.warps * 32;
        // lanes and pages
        std::vector<Lane> h_lanes(nthreads);
        std::vector<int> role(nthreads, IDLE);
        std::vector<DataPage> h_pages(n_data);
        memset(h_pages.data(), 0, n_data * sizeof(DataPage));
        for (int i = 0; i < kTargets; i++) h_pages[i].state = VALID | 1;   // the pages the taken slots hold: in use
        const int wlo = c.wlo >= 0 ? c.wlo : (c.slo + c.k) & 31;
        for (int wp = 0; wp < c.warps; wp++) {
            for (int l = 0; l < 32; l++) {
                const int tid = wp * 32 + l;
                Lane& ln = h_lanes[tid];
                memset(&ln, 0, sizeof ln);
                ln.idx = kTargets + tid;
                int r = IDLE;
                if (l == c.vlane) r = VICTIM;
                else if (((l - c.slo) & 31) < c.k) r = SEARCH;
                else if (((l - wlo) & 31) < c.w) r = WAIT;
                role[tid] = r;
                h_pages[ln.idx].state = r == IDLE ? VALID : r == WAIT ? (BUSY | 1) : 0;
                ln.sel = r == VICTIM ? 1 : 0;
                ln.sel0 = 0;
                ln.npass = r == VICTIM ? kPasses : 0;
                ln.delay = r == VICTIM ? c.vdelay : r == SEARCH ? c.stagger * (uint32_t)((l - c.slo) & 31) : 0;
                ln.wbase = kTargets + wp * 32 + wlo;
                ln.nwait = (wlo + c.w <= 32) ? c.w : 0;   // the waiters' lanes are contiguous in every configuration here
                ln.vslot = wp;
            }
        }
        if (c.w && wlo + c.w > 32) { fprintf(stderr, "%s: waiters wrap\n", c.name.c_str()); return 1; }
        std::vector<CachePage> h_cp0(kSlots), h_cp1(kVictimSlots);
        memset(h_cp0.data(), 0, kSlots * sizeof(CachePage));
        memset(h_cp1.data(), 0, kVictimSlots * sizeof(CachePage));
        for (int i = 0; i < kSlots; i++) {
            const bool locked = c.mode == ALLLOCKED || (c.mode == MIX && (i & 3) != 0);
            h_cp0[i].lock = locked ? LOCKED : UNLOCKED;
            h_cp0[i].translation = (uint64_t)i << 6;   // range 0, page i (in use)
        }
        for (int i = 0; i < kVictimSlots; i++) h_cp1[i].lock = FREE;
        Cache h_caches[2];
        memset(h_caches, 0, sizeof h_caches);
        h_caches[0].page_ticket = word(0); h_caches[0].n_pages = kSlots; h_caches[0].cache_pages = d_cp0;
        h_caches[1].page_ticket = word(1); h_caches[1].n_pages = kVictimSlots; h_caches[1].cache_pages = d_cp1;
        for (int i = 0; i < 2; i++) {
            h_caches[i].ranges = d_ranges; h_caches[i].n_ranges_bits = 6; h_caches[i].n_ranges_mask = 63;
            h_caches[i].cid_ticket = word(2); h_caches[i].cid = d_cid; h_caches[i].scratch = word(5);
            h_caches[i].vdone = word(6); h_caches[i].total_victims = (uint64_t)c.warps;
        }
        h_caches[0].exited = word(3); h_caches[0].total_searchers = (uint64_t)c.k * c.warps;
        h_caches[1].exited = word(4); h_caches[1].total_searchers = 0;

        for (int r = -1; r < reps; r++) {   // rep -1: warm-up, not printed
            cudaMemset(d_words, 0, n_words * sizeof(uint32_t));
            cudaMemset(d_cid, 0, kCid * sizeof(uint32_t));
            cudaMemset(d_rec, 0, (size_t)max_warps * kPasses * 2 * sizeof(uint64_t));
            cudaMemset(d_tk, 0, (size_t)max_warps * kPasses * sizeof(uint32_t));
            cudaMemset(d_stat, 0, (size_t)max_threads * kStat * sizeof(uint64_t));
            cudaMemset(d_trace, 0, (size_t)32 * kTrace * sizeof(uint64_t));
            cudaMemcpy(d_cp0, h_cp0.data(), kSlots * sizeof(CachePage), cudaMemcpyHostToDevice);
            cudaMemcpy(d_cp1, h_cp1.data(), kVictimSlots * sizeof(CachePage), cudaMemcpyHostToDevice);
            cudaMemcpy(d_pages, h_pages.data(), n_data * sizeof(DataPage), cudaMemcpyHostToDevice);
            cudaMemcpy(d_caches, h_caches, sizeof h_caches, cudaMemcpyHostToDevice);
            cudaMemcpy(d_lanes, h_lanes.data(), nthreads * sizeof(Lane), cudaMemcpyHostToDevice);
            if (c.trace && c.warps != 1) { fprintf(stderr, "%s: the trace is for one warp\n", c.name.c_str()); return 1; }
            if (c.pass) slot_probe<0, 1, 0, 0><<<c.warps, 32>>>(d_caches, d_pages, d_lanes, d_rec, d_tk, d_stat, d_trace);
            else if (c.ord) slot_probe<0, 0, 1, 0><<<c.warps, 32>>>(d_caches, d_pages, d_lanes, d_rec, d_tk, d_stat, d_trace);
            else if (c.extra) slot_probe<4, 0, 0, 0><<<c.warps, 32>>>(d_caches, d_pages, d_lanes, d_rec, d_tk, d_stat, d_trace);
            else if (c.trace) slot_probe<0, 0, 0, 1><<<c.warps, 32>>>(d_caches, d_pages, d_lanes, d_rec, d_tk, d_stat, d_trace);
            else slot_probe<0, 0, 0, 0><<<c.warps, 32>>>(d_caches, d_pages, d_lanes, d_rec, d_tk, d_stat, d_trace);
            if (cudaDeviceSynchronize() != cudaSuccess) { fprintf(stderr, "kernel failed: %s\n", c.name.c_str()); return 1; }
            if (r < 0) continue;
            cudaMemcpy(h_rec.data(), d_rec, (size_t)c.warps * kPasses * 2 * sizeof(uint64_t), cudaMemcpyDeviceToHost);
            cudaMemcpy(h_tk.data(), d_tk, (size_t)c.warps * kPasses * sizeof(uint32_t), cudaMemcpyDeviceToHost);
            cudaMemcpy(h_stat.data(), d_stat, (size_t)nthreads * kStat * sizeof(uint64_t), cudaMemcpyDeviceToHost);
            const int shown = std::min(c.warps, 8);   // lane and pass rows of the first warps; one summary row a victim for all
            char head[160];
            for (int wp = 0; wp < c.warps; wp++) {
                snprintf(head, sizeof head, "%s,%d,%d,%d,%d,%d,%d,%d", c.name.c_str(), r, c.extra + 10 * c.pass + 20 * c.ord + 40 * c.trace, c.mode, c.k, c.w, c.warps, wp);
                const uint64_t* sv = &h_stat[(size_t)(wp * 32 + c.vlane) * kStat];
                // victim row: a start of the window, b end, c ticket before, d ticket after, e median pass, f mean pass (passes 8..63),
                //             g searchers' attempts in the window of passes 8..63, h rounds of the release loop, i total cycles
                std::vector<uint64_t> d;
                double sum = 0;
                for (int m = 8; m < kPasses; m++) { d.push_back(h_rec[((size_t)wp * kPasses + m) * 2 + 1]); sum += (double)d.back(); }
                std::sort(d.begin(), d.end());
                const uint32_t att = h_tk[(size_t)wp * kPasses + kPasses - 1] - h_tk[(size_t)wp * kPasses + 7];
                printf("victim,%s,%d,%d,%llu,%llu,%llu,%llu,%llu,%.1f,%u,%llu,%llu\n", head, c.vlane, VICTIM, (unsigned long long)sv[7],
                       (unsigned long long)sv[8], (unsigned long long)sv[5], (unsigned long long)sv[6], (unsigned long long)d[d.size() / 2],
                       sum / d.size(), att, (unsigned long long)sv[9], (unsigned long long)sv[4]);
                if (wp >= shown) continue;
                for (int l = 0; l < 32; l++) {
                    const int tid = wp * 32 + l;
                    if (role[tid] == IDLE) continue;
                    const uint64_t* s = &h_stat[(size_t)tid * kStat];
                    // lane row: a path (1 miss, 2 hit), b attempts in find_slot, c polls in the wait loop, d cycles to the slot, e total cycles
                    printf("lane,%s,%d,%d,%llu,%llu,%llu,%llu,%llu,,,,\n", head, l, role[tid], (unsigned long long)s[0], (unsigned long long)s[1],
                           (unsigned long long)s[2], (unsigned long long)s[3], (unsigned long long)s[4]);
                }
                if (c.trace) {   // iter row: a iteration number, b its start (raw clock), for the last kTrace iterations of every searcher
                    cudaMemcpy(h_trace.data(), d_trace, h_trace.size() * sizeof(uint64_t), cudaMemcpyDeviceToHost);
                    for (int l = 0; l < 32; l++) {
                        if (role[wp * 32 + l] != SEARCH) continue;
                        const uint64_t n = h_stat[(size_t)(wp * 32 + l) * kStat + 1];
                        for (uint64_t i = n > kTrace ? n - kTrace : 0; i < n; i++)
                            printf("iter,%s,%d,%d,%llu,%llu,,,,,,,\n", head, l, SEARCH, (unsigned long long)i, (unsigned long long)h_trace[(size_t)l * kTrace + (i & (kTrace - 1))]);
                    }
                }
                for (int m = 0; m < kPasses; m++)   // pass row: a pass, b start (raw clock), c cycles, d ticket after
                    printf("pass,%s,%d,%d,%d,%llu,%llu,%u,,,,,\n", head, c.vlane, VICTIM, m, (unsigned long long)h_rec[((size_t)wp * kPasses + m) * 2],
                           (unsigned long long)h_rec[((size_t)wp * kPasses + m) * 2 + 1], h_tk[(size_t)wp * kPasses + m]);
            }
            fflush(stdout);
        }
    }
    return 0;
}
