// GA100's two L2 NUMA nodes (DGNA, arXiv 2607.19922): which node serves a line, by who touched it first and by
// the access kind. GA100 alternates the nodes every 8 KB of address (DGNA; l2map_gpu shows the same), so a line's
// home node is its 8 KB chunk's. Lines come from a buffer nothing has touched; on a GPU --flush-mb first streams a
// scratch buffer larger than the L2 through every SM so that none of them is cached.
//
// Calibration: line 63 of every chunk is first touched by SM A and line 62 by SM B; the faster DRAM fill names the
// chunk's home node (DGNA: 385 local, 546 remote cycles on an A100). Each case then runs its steps on fresh lines
// of its chunks. In a step one thread on SM A and one on SM B time one access to every case line for which they
// are the home SM (role home) or the remote SM (role remote): clock, access, dependent use, clock. Every step is
// its own launch, so no step hits in an L1 (flushed between kernels on both).
//
//   numa_probe_gpu [--a 0] [--b 2] [--chunks 8] [--lines 8] [--flush-mb 0] [--case NAME]
//
// Output: NUMA_PROBE name= sms= clock_khz= a= b=; NUMA_CAL chunk= a= b= home=A|B|?; one NUMA_STEP case= step=
// role= op= n= med= p10= p90= values= per step (cycles of %clock64: the simulator's count 4 per core cycle).
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#define CK(x)                                                                                   \
    do {                                                                                        \
        cudaError_t e_ = (x);                                                                   \
        if (e_ != cudaSuccess) { std::fprintf(stderr, "%s: %s\n", #x, cudaGetErrorString(e_)); std::exit(1); } \
    } while (0)

constexpr int kWordsPerLine = 16;     // 128 B
constexpr int kLinesPerChunk = 64;    // 8 KB
constexpr int kWordsPerChunk = kWordsPerLine * kLinesPerChunk;

enum Op : int { LD = 0, LD_CG, LD_NC, LD_RLX, LD_ACQ, LD_VOL, ATOM, ST, OP_COUNT };
const char* const kOpName[OP_COUNT] = {"ld", "ld_cg", "ld_nc", "ld_relaxed_gpu", "ld_acquire_gpu", "ld_volatile",
                                       "atom_add", "st_fence"};
enum Role : int { HOME = 0, REMOTE = 1 };

__device__ __forceinline__ unsigned smid() { unsigned r; asm volatile("mov.u32 %0, %%smid;" : "=r"(r)); return r; }
__device__ __forceinline__ uint64_t clk() { uint64_t t; asm volatile("mov.u64 %0, %%clock64;" : "=l"(t)::"memory"); return t; }

__device__ __forceinline__ uint64_t access(int op, uint64_t* p) {
    uint64_t v = 0;
    switch (op) {
        case LD: asm volatile("ld.global.u64 %0, [%1];" : "=l"(v) : "l"(p) : "memory"); break;
        case LD_CG: asm volatile("ld.global.cg.u64 %0, [%1];" : "=l"(v) : "l"(p) : "memory"); break;
        case LD_NC: asm volatile("ld.global.nc.u64 %0, [%1];" : "=l"(v) : "l"(p) : "memory"); break;
        case LD_RLX: asm volatile("ld.relaxed.gpu.global.u64 %0, [%1];" : "=l"(v) : "l"(p) : "memory"); break;
        case LD_ACQ: asm volatile("ld.acquire.gpu.global.u64 %0, [%1];" : "=l"(v) : "l"(p) : "memory"); break;
        case LD_VOL: asm volatile("ld.volatile.global.u64 %0, [%1];" : "=l"(v) : "l"(p) : "memory"); break;
        case ATOM: asm volatile("atom.global.add.u64 %0, [%1], 1;" : "=l"(v) : "l"(p) : "memory"); break;
        case ST:
            asm volatile("st.global.u64 [%0], %1;" ::"l"(p), "l"(static_cast<uint64_t>(7)) : "memory");
            asm volatile("fence.sc.gpu;" ::: "memory");
            v = 1;
            break;
    }
    return v;
}

// One thread on SM A (who 0) and one on SM B (who 1); each times the lines whose who[] is its own.
__global__ void step(uint64_t* buf, const int* line, const signed char* who, int n, int sm_a, int sm_b, int op,
                     int sector, uint32_t* out, int* claim) {
    const unsigned s = smid();
    const int me = s == static_cast<unsigned>(sm_a) ? 0 : s == static_cast<unsigned>(sm_b) ? 1 : -1;
    if (threadIdx.x || me < 0 || atomicCAS(claim + me, 0, 1) != 0) return;
    for (int k = 0; k < n; k++) {
        if (who[k] != me) continue;
        uint64_t* p = buf + static_cast<size_t>(line[k]) * kWordsPerLine + sector * 4;
        const uint64_t t0 = clk();
        const uint64_t v = access(op, p);
        uint64_t s_;
        asm volatile("add.u64 %0, %1, %2;" : "=l"(s_) : "l"(v), "l"(t0));
        const uint64_t t1 = clk();
        out[k] = static_cast<uint32_t>(t1 - t0) | (s_ == 0 ? 0x80000000u : 0u);
    }
}

__global__ void flush(const uint64_t* p, size_t words, uint64_t* sink) {
    uint64_t acc = 0;
    for (size_t i = (blockIdx.x * static_cast<size_t>(blockDim.x) + threadIdx.x) * 4; i < words;
         i += static_cast<size_t>(gridDim.x) * blockDim.x * 4)
        acc += p[i];
    if (acc == 42) *sink = acc;
}

struct Step {
    int role, op, sector = 0;  // sector: which 32-byte sector of the line the access touches
    Step(int r, int o, int sec = 0) : role(r), op(o), sector(sec) {}
};
struct Case {
    const char* name;
    std::vector<Step> steps;
};

// DGNA Figure 11 / Table 5 cases, the open questions for a localization model (does a second remote read hit a
// local copy; do strong loads and atomics use it; what do writes leave behind), and each access kind once.
const std::vector<Case> kCases = {
    {"home_first", {{HOME, LD}, {REMOTE, LD}, {REMOTE, LD}, {REMOTE, LD}, {HOME, LD}}},
    {"remote_first", {{REMOTE, LD}, {HOME, LD}, {REMOTE, LD}, {HOME, LD}}},
    {"cg_after_home_first", {{HOME, LD}, {REMOTE, LD_CG}, {REMOTE, LD_CG}, {REMOTE, LD}, {REMOTE, LD_CG}}},
    {"cg_after_remote_first", {{REMOTE, LD}, {REMOTE, LD_CG}, {HOME, LD_CG}, {REMOTE, LD}}},
    {"cg_first", {{REMOTE, LD_CG}, {REMOTE, LD}, {HOME, LD}, {REMOTE, LD_CG}}},
    {"strong_loads", {{HOME, LD}, {REMOTE, LD}, {REMOTE, LD}, {REMOTE, LD_RLX}, {REMOTE, LD_ACQ}, {REMOTE, LD_VOL},
                      {REMOTE, LD}}},
    {"nc_loads", {{HOME, LD}, {REMOTE, LD_NC}, {REMOTE, LD_NC}, {REMOTE, LD}}},
    {"atomic_remote", {{HOME, LD}, {REMOTE, LD}, {REMOTE, LD}, {REMOTE, ATOM}, {REMOTE, ATOM}, {REMOTE, LD},
                       {HOME, LD}}},
    {"atomic_home", {{REMOTE, LD}, {HOME, ATOM}, {REMOTE, LD}, {HOME, LD}}},
    {"write_home", {{REMOTE, LD}, {HOME, ST}, {REMOTE, LD}, {HOME, LD}}},
    {"write_remote", {{HOME, LD}, {REMOTE, ST}, {HOME, LD}, {REMOTE, LD}}},
    {"write_remote_first", {{REMOTE, LD}, {REMOTE, ST}, {HOME, LD}, {REMOTE, LD}}},
    // Follow-ups: what removes a remote copy, how long it lasts, and the home-only write and atomic.
    {"remote_cg_after_copy", {{HOME, LD}, {REMOTE, LD}, {REMOTE, LD}, {REMOTE, LD_CG}, {REMOTE, LD}}},
    {"home_cg_after_copy", {{HOME, LD}, {REMOTE, LD}, {REMOTE, LD}, {HOME, LD_CG}, {REMOTE, LD}}},
    {"remote_first_cg_then_ld", {{REMOTE, LD}, {REMOTE, LD_CG}, {REMOTE, LD}, {REMOTE, LD}}},
    {"copy_lifetime", {{HOME, LD}, {REMOTE, LD}, {REMOTE, LD}, {REMOTE, LD}, {REMOTE, LD}, {REMOTE, LD}}},
    {"nc_first", {{REMOTE, LD_NC}, {HOME, LD}, {REMOTE, LD}}},
    {"home_only_write", {{HOME, LD}, {HOME, ST}, {HOME, LD}, {REMOTE, LD}}},
    {"home_only_atomic", {{HOME, LD}, {HOME, ATOM}, {HOME, ATOM}, {REMOTE, LD}}},
    // Granularity: does a copy cover the sector a remote load asked for or its whole line, and does a write drop a
    // copy's sector or its line? (sector s of the line: @s)
    {"copy_fill_granularity", {{HOME, LD}, {REMOTE, LD}, {REMOTE, LD, 1}, {REMOTE, LD, 2}, {REMOTE, LD, 3},
                               {REMOTE, LD, 1}}},
    {"remote_fill_granularity", {{REMOTE, LD}, {REMOTE, LD, 1}, {REMOTE, LD, 3}, {HOME, LD, 2}}},
    {"invalidate_granularity", {{HOME, LD}, {REMOTE, LD}, {REMOTE, LD, 1}, {REMOTE, LD, 1}, {REMOTE, LD, 2},
                                {REMOTE, LD, 2}, {HOME, ST}, {REMOTE, LD, 1}, {REMOTE, LD, 2}, {REMOTE, LD}}},
};

static uint32_t pct(std::vector<uint32_t> v, double f) {
    if (v.empty()) return 0;
    std::sort(v.begin(), v.end());
    return v[std::min(v.size() - 1, static_cast<size_t>(f * v.size()))];
}

int main(int argc, char** argv) {
    int a = 0, b = 2, chunks = 8, lines = 8, flush_mb = 0;
    std::string only;
    for (int i = 1; i < argc; i++) {
        std::string f = argv[i];
        if (f == "--a" && i + 1 < argc) a = std::atoi(argv[++i]);
        else if (f == "--b" && i + 1 < argc) b = std::atoi(argv[++i]);
        else if (f == "--chunks" && i + 1 < argc) chunks = std::atoi(argv[++i]);
        else if (f == "--lines" && i + 1 < argc) lines = std::atoi(argv[++i]);
        else if (f == "--flush-mb" && i + 1 < argc) flush_mb = std::atoi(argv[++i]);
        else if (f == "--case" && i + 1 < argc) only = argv[++i];
        else { std::fprintf(stderr, "usage: %s [--a SM] [--b SM] [--chunks N] [--lines N] [--flush-mb MB] [--case NAME]\n", argv[0]); return 2; }
    }
    if (lines < 1 || lines > 62 || chunks < 2) { std::fprintf(stderr, "need 1 <= --lines <= 62, --chunks >= 2\n"); return 2; }
    cudaDeviceProp prop;
    CK(cudaGetDeviceProperties(&prop, 0));
    if (a == b || a >= prop.multiProcessorCount || b >= prop.multiProcessorCount) { std::fprintf(stderr, "bad --a/--b\n"); return 2; }
    std::printf("NUMA_PROBE name=\"%s\" sms=%d clock_khz=%d a=%d b=%d chunks=%d lines=%d\n", prop.name,
                prop.multiProcessorCount, prop.clockRate, a, b, chunks, lines);

    std::vector<const Case*> cases;
    for (const Case& c : kCases)
        if (only.empty() || only == c.name) cases.push_back(&c);
    const int n_chunks = static_cast<int>(cases.size()) * chunks;
    uint64_t* raw = nullptr;
    CK(cudaMalloc(&raw, static_cast<size_t>(n_chunks + 1) * kWordsPerChunk * 8));
    uint64_t* buf = reinterpret_cast<uint64_t*>((reinterpret_cast<uintptr_t>(raw) + 8191) & ~uintptr_t(8191));
    if (flush_mb > 0) {  // after the probe buffer: evicts whatever the allocation left in the L2
        uint64_t *scratch = nullptr, *sink = nullptr;
        const size_t words = static_cast<size_t>(flush_mb) << 17;
        CK(cudaMalloc(&scratch, words * 8));
        CK(cudaMalloc(&sink, 8));
        flush<<<prop.multiProcessorCount * 8, 256>>>(scratch, words, sink);
        CK(cudaDeviceSynchronize());
    }

    const int max_n = n_chunks * 64;
    int *d_line = nullptr, *claim = nullptr;
    signed char* d_who = nullptr;
    uint32_t* d_out = nullptr;
    CK(cudaMalloc(&d_line, max_n * sizeof(int)));
    CK(cudaMalloc(&d_who, max_n));
    CK(cudaMalloc(&d_out, max_n * sizeof(uint32_t)));
    CK(cudaMalloc(&claim, 2 * sizeof(int)));
    // One step: SM A and SM B each time their lines. If one of them got no block, the launch is repeated with a
    // larger grid; the claims are not reset, so the SM that already ran does not touch its lines a second time.
    auto run = [&](const std::vector<int>& line, const std::vector<signed char>& who, int op, int sector = 0) {
        const int n = static_cast<int>(line.size());
        CK(cudaMemcpy(d_line, line.data(), n * sizeof(int), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_who, who.data(), n, cudaMemcpyHostToDevice));
        CK(cudaMemset(d_out, 0, n * sizeof(uint32_t)));
        CK(cudaMemset(claim, 0, 2 * sizeof(int)));
        for (int blocks = prop.multiProcessorCount * 4;; blocks *= 2) {
            step<<<blocks, 32>>>(buf, d_line, d_who, n, a, b, op, sector, d_out, claim);
            CK(cudaGetLastError());
            CK(cudaDeviceSynchronize());
            int c[2];
            CK(cudaMemcpy(c, claim, sizeof(c), cudaMemcpyDeviceToHost));
            if (c[0] && c[1]) break;
            if (blocks > prop.multiProcessorCount * 64) { std::fprintf(stderr, "SM %d or %d never ran\n", a, b); std::exit(1); }
        }
        std::vector<uint32_t> out(n);
        CK(cudaMemcpy(out.data(), d_out, n * sizeof(uint32_t), cudaMemcpyDeviceToHost));
        return out;
    };

    // Calibration: home node of every chunk from two first touches.
    std::vector<int> home(n_chunks, -1);  // 0: SM A's node, 1: SM B's
    {
        std::vector<int> line;
        std::vector<signed char> who;
        for (int c = 0; c < n_chunks; c++) {
            line.push_back(c * kLinesPerChunk + 63), who.push_back(0);
            line.push_back(c * kLinesPerChunk + 62), who.push_back(1);
        }
        std::vector<uint32_t> out = run(line, who, LD);
        for (int c = 0; c < n_chunks; c++) {
            const int la = out[2 * c] & 0x7fffffff, lb = out[2 * c + 1] & 0x7fffffff;
            const int margin = (la + lb) / 16;  // ~6 %: DGNA's local/remote DRAM differ by 40 %
            home[c] = la + margin < lb ? 0 : lb + margin < la ? 1 : -1;
            std::printf("NUMA_CAL chunk=%d a=%d b=%d home=%s\n", c, la, lb, home[c] == 0 ? "A" : home[c] == 1 ? "B" : "?");
        }
    }

    for (size_t ci = 0; ci < cases.size(); ci++) {
        const Case& cs = *cases[ci];
        std::vector<int> line;
        std::vector<int> line_home;
        for (int c = static_cast<int>(ci) * chunks; c < static_cast<int>(ci + 1) * chunks; c++) {
            if (home[c] < 0) continue;
            for (int l = 0; l < lines; l++) line.push_back(c * kLinesPerChunk + l), line_home.push_back(home[c]);
        }
        for (size_t si = 0; si < cs.steps.size(); si++) {
            const int role = cs.steps[si].role, op = cs.steps[si].op, sector = cs.steps[si].sector;
            std::vector<signed char> who(line.size());
            for (size_t k = 0; k < line.size(); k++) who[k] = static_cast<signed char>(role == HOME ? line_home[k] : 1 - line_home[k]);
            std::vector<uint32_t> out = run(line, who, op, sector);
            std::vector<uint32_t> v;
            std::string vals;
            for (uint32_t x : out) {
                v.push_back(x & 0x7fffffff);
                if (!vals.empty()) vals += ',';
                vals += std::to_string(x & 0x7fffffff);
            }
            std::printf("NUMA_STEP case=%s step=%zu role=%s op=%s%s n=%zu med=%u p10=%u p90=%u values=%s\n", cs.name,
                        si, role == HOME ? "home" : "remote", kOpName[op],
                        sector ? (std::string("@s") + std::to_string(sector)).c_str() : "", v.size(), pct(v, .5),
                        pct(v, .1), pct(v, .9), vals.c_str());
        }
    }
    std::fflush(stdout);
    return 0;
}
