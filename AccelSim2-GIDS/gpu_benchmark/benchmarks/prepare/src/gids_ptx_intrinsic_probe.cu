#include <cuda_runtime.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

// Functional probe for the simulator's PTX bit-manipulation model. nvcc
// lowers __ffs(x) to `brev.b32; bfind.shiftamt.u32; add 1`, __ffsll to
// `neg.s64; and.b64; clz.b64; 64 - clz`, __clz/__clzll to clz.b32/.b64,
// __brev/__brevll to brev.b32/.b64 and __popc/__popcll to popc.b32/.b64.
// BaM's warp leader election (`__ffs(__activemask()) - 1`, page_cache.h
// coalesce_page and util.h warp_memcpy) is the first of these executed by
// every BaM benchmark; a PTX front end without the `.shiftamt` modifier
// rejects the whole module at load time. The plain and .shiftamt forms of
// bfind for all four operand types are exercised through inline PTX so the
// signed and 64-bit paths of bfind_impl are covered even though no CUDA
// intrinsic reaches them.
//
// The frontier-compaction kernel replays the rest of BaM's leader idiom
// (bfs/main.cu kernel_frontier_coalesce_pc and siblings): the leader adds the
// winner count to a global counter and broadcasts the returned base with
// `__shfl_sync(mask, base, leader)`, which nvcc lowers to two
// `shfl.sync.idx.b32 d|p, a, b, c, membermask` under the divergent mask;
// every winner then stores at base + rank. Both simulator defects this
// guards against were silent: the `d|p` destination was written in the
// ptxplus `p|r` order (the register received the zero/sign flags, so every
// broadcast read back as 0 or 1), and the executing lane was taken to be the
// number of lanes already executed, which only holds while the active lanes
// are 0..n-1. Correctness regression, not a timing workload.

namespace {

constexpr unsigned kWarpSize = 32;
constexpr unsigned kBlocks = 2;
constexpr unsigned kThreadsPerBlock = 256;
constexpr unsigned kThreads = kBlocks * kThreadsPerBlock;
constexpr unsigned kWarps = kThreads / kWarpSize;
constexpr unsigned kLeaderPatterns = 8;
constexpr unsigned kMaxInputs = 128;
constexpr unsigned kBfindNone = 0xffffffffu;
constexpr std::uint8_t kSentinelByte = 0xee;

// Per-input intrinsic results, indexed like the input tables.
struct results32_t {
  int ffs[kMaxInputs];                     // __ffs      -> brev.b32 + bfind.shiftamt.u32
  int clz[kMaxInputs];                     // __clz      -> clz.b32
  unsigned brev[kMaxInputs];               // __brev     -> brev.b32
  int popc[kMaxInputs];                    // __popc     -> popc.b32
  unsigned bfind_u32[kMaxInputs];          // bfind.u32           (inline PTX)
  unsigned bfind_s32[kMaxInputs];          // bfind.s32           (inline PTX)
  unsigned bfind_shiftamt_u32[kMaxInputs]; // bfind.shiftamt.u32  (inline PTX)
  unsigned bfind_shiftamt_s32[kMaxInputs]; // bfind.shiftamt.s32  (inline PTX)
};

struct results64_t {
  int ffs[kMaxInputs];                     // __ffsll    -> neg.s64 + and.b64 + clz.b64
  int clz[kMaxInputs];                     // __clzll    -> clz.b64
  unsigned long long brev[kMaxInputs];     // __brevll   -> brev.b64
  int popc[kMaxInputs];                    // __popcll   -> popc.b64
  unsigned bfind_u64[kMaxInputs];          // bfind.u64           (inline PTX)
  unsigned bfind_s64[kMaxInputs];          // bfind.s64           (inline PTX)
  unsigned bfind_shiftamt_u64[kMaxInputs]; // bfind.shiftamt.u64  (inline PTX)
  unsigned bfind_shiftamt_s64[kMaxInputs]; // bfind.shiftamt.s64  (inline PTX)
};

// Per-lane observations of the leader election. Lanes the pattern leaves
// inactive must never write, so the host pre-fills every slot with a
// sentinel and checks that those slots still hold it afterwards.
struct leader_results_t {
  unsigned mask[kWarps][kWarpSize];
  int leader[kWarps][kWarpSize];
  int active_count[kWarps][kWarpSize];
  unsigned is_leader[kWarps][kWarpSize];
};

// Per-lane observations of the frontier compaction. `base` is the 64-bit
// value the leader received from atomicAdd as seen by every active lane after
// the __shfl_sync broadcast, `broadcast32` a 32-bit lane-dependent value
// shuffled from the leader, `rank` the lane's index among the active lanes,
// and `slot` holds the writer's global thread id at base + rank, so the host
// can check that the winners of all warps compacted into [0, counter)
// without overlap. Inactive lanes and unused slots keep the sentinel.
struct compaction_results_t {
  unsigned long long base[kWarps][kWarpSize];
  unsigned broadcast32[kWarps][kWarpSize];
  unsigned rank[kWarps][kWarpSize];
  unsigned slot[kThreads];
  unsigned long long counter;
};

__device__ __forceinline__ unsigned ptx_bfind_u32(unsigned a) {
  unsigned d;
  asm("bfind.u32 %0, %1;" : "=r"(d) : "r"(a));
  return d;
}
__device__ __forceinline__ unsigned ptx_bfind_s32(unsigned a) {
  unsigned d;
  asm("bfind.s32 %0, %1;" : "=r"(d) : "r"(a));
  return d;
}
__device__ __forceinline__ unsigned ptx_bfind_shiftamt_u32(unsigned a) {
  unsigned d;
  asm("bfind.shiftamt.u32 %0, %1;" : "=r"(d) : "r"(a));
  return d;
}
__device__ __forceinline__ unsigned ptx_bfind_shiftamt_s32(unsigned a) {
  unsigned d;
  asm("bfind.shiftamt.s32 %0, %1;" : "=r"(d) : "r"(a));
  return d;
}
__device__ __forceinline__ unsigned ptx_bfind_u64(unsigned long long a) {
  unsigned d;
  asm("bfind.u64 %0, %1;" : "=r"(d) : "l"(a));
  return d;
}
__device__ __forceinline__ unsigned ptx_bfind_s64(unsigned long long a) {
  unsigned d;
  asm("bfind.s64 %0, %1;" : "=r"(d) : "l"(a));
  return d;
}
__device__ __forceinline__ unsigned ptx_bfind_shiftamt_u64(unsigned long long a) {
  unsigned d;
  asm("bfind.shiftamt.u64 %0, %1;" : "=r"(d) : "l"(a));
  return d;
}
__device__ __forceinline__ unsigned ptx_bfind_shiftamt_s64(unsigned long long a) {
  unsigned d;
  asm("bfind.shiftamt.s64 %0, %1;" : "=r"(d) : "l"(a));
  return d;
}

__global__ void intrinsic_kernel(const unsigned *in32, unsigned n32,
                                 const unsigned long long *in64, unsigned n64,
                                 results32_t *r32, results64_t *r64) {
  const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n32) {
    const unsigned x = in32[i];
    r32->ffs[i] = __ffs(static_cast<int>(x));
    r32->clz[i] = __clz(static_cast<int>(x));
    r32->brev[i] = __brev(x);
    r32->popc[i] = __popc(x);
    r32->bfind_u32[i] = ptx_bfind_u32(x);
    r32->bfind_s32[i] = ptx_bfind_s32(x);
    r32->bfind_shiftamt_u32[i] = ptx_bfind_shiftamt_u32(x);
    r32->bfind_shiftamt_s32[i] = ptx_bfind_shiftamt_s32(x);
  }
  if (i < n64) {
    const unsigned long long y = in64[i];
    r64->ffs[i] = __ffsll(static_cast<long long>(y));
    r64->clz[i] = __clzll(static_cast<long long>(y));
    r64->brev[i] = __brevll(y);
    r64->popc[i] = __popcll(y);
    r64->bfind_u64[i] = ptx_bfind_u64(y);
    r64->bfind_s64[i] = ptx_bfind_s64(y);
    r64->bfind_shiftamt_u64[i] = ptx_bfind_shiftamt_u64(y);
    r64->bfind_shiftamt_s64[i] = ptx_bfind_shiftamt_s64(y);
  }
}

// PTX memory-consistency forms (cub::DeviceScan's decoupled look-back emits
// ld.relaxed.gpu.v2.u64 / st.relaxed.gpu.v2.u64; libcu++ atomics emit the
// acquire / release / fence.acq_rel.gpu forms). The front end parses them as
// the plain load / store / membar.gl of the same width; this kernel pins that
// every form round-trips its value.
struct scoped_order_results_t {
  unsigned long long acquire_u64[kThreads];   // st.relaxed.gpu.u64 -> fence.acq_rel.gpu -> ld.acquire.gpu.u64
  unsigned relaxed_u32[kThreads];             // st.release.gpu.u32 -> ld.relaxed.gpu.u32
  unsigned long long v2_lo[kThreads];         // st.relaxed.gpu.v2.u64 -> ld.relaxed.gpu.v2.u64
  unsigned long long v2_hi[kThreads];
};

__global__ void scoped_order_kernel(unsigned long long *cell64, unsigned *cell32,
                                    unsigned long long *pair64, scoped_order_results_t *out) {
  const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= kThreads) return;
  const unsigned long long x = 0x9e3779b97f4a7c15ULL * (i + 1ULL);
  unsigned long long *c64 = cell64 + i;
  unsigned *c32 = cell32 + i;
  unsigned long long *p64 = pair64 + 2ULL * i;
  unsigned long long y = 0, a = 0, b = 0;
  unsigned z = 0;
  asm volatile("st.relaxed.gpu.global.u64 [%0], %1;" ::"l"(c64), "l"(x) : "memory");
  asm volatile("fence.acq_rel.gpu;" ::: "memory");
  asm volatile("ld.acquire.gpu.global.u64 %0, [%1];" : "=l"(y) : "l"(c64) : "memory");
  asm volatile("st.release.gpu.global.u32 [%0], %1;" ::"l"(c32), "r"(static_cast<unsigned>(y)) : "memory");
  asm volatile("ld.relaxed.gpu.global.u32 %0, [%1];" : "=r"(z) : "l"(c32) : "memory");
  asm volatile("st.relaxed.gpu.global.v2.u64 [%0], {%1, %2};" ::"l"(p64), "l"(x), "l"(~x) : "memory");
  asm volatile("ld.relaxed.gpu.global.v2.u64 {%0, %1}, [%2];" : "=l"(a), "=l"(b) : "l"(p64) : "memory");
  out->acquire_u64[i] = y;
  out->relaxed_u32[i] = z;
  out->v2_lo[i] = a;
  out->v2_hi[i] = b;
}

// Which lanes of a warp take the divergent branch for each pattern. Pattern 0
// is the full warp; the others leave lanes inactive so the elected leader is
// not lane 0, including the top lane alone (mask 0x80000000: the bit that
// brev moves to position 0 and bfind.shiftamt reports as 31).
__host__ __device__ inline bool lane_active(unsigned pattern, unsigned lane) {
  switch (pattern) {
    case 0: return true;                                    // full warp: leader 0
    case 1: return (lane & 1u) != 0u;                       // odd lanes: leader 1
    case 2: return lane >= 17u;                             // top 15 lanes: leader 17
    case 3: return lane == 31u;                             // top lane alone: leader 31
    case 4: return lane == 5u || lane == 9u || lane == 30u; // sparse: leader 5
    case 5: return (lane & 3u) == 3u;                       // 3, 7, ..., 31: leader 3
    case 6: return lane >= 8u && lane < 24u;                // middle 16: leader 8
    case 7: return lane == 0u || lane == 31u;               // both ends: leader 0
    default: return false;
  }
}

__host__ __device__ inline unsigned warp_pattern(unsigned warp) {
  return warp % kLeaderPatterns;
}

__global__ void leader_election_kernel(leader_results_t *results) {
  const unsigned thread = blockIdx.x * blockDim.x + threadIdx.x;
  const unsigned warp = thread / kWarpSize;
  const unsigned lane = threadIdx.x % kWarpSize;
  if (lane_active(warp_pattern(warp), lane)) {
    // BaM's warp leader election, verbatim (page_cache.h coalesce_page).
    unsigned mask = __activemask();
    int leader = __ffs(mask) - 1;
    results->mask[warp][lane] = mask;
    results->leader[warp][lane] = leader;
    results->active_count[warp][lane] = __popc(mask);
    results->is_leader[warp][lane] = (lane == static_cast<unsigned>(leader)) ? 1u : 0u;
  }
}

__global__ void frontier_compaction_kernel(compaction_results_t *results) {
  const unsigned thread = blockIdx.x * blockDim.x + threadIdx.x;
  const unsigned warp = thread / kWarpSize;
  const unsigned lane = threadIdx.x % kWarpSize;
  if (lane_active(warp_pattern(warp), lane)) {
    // BaM's frontier compaction, verbatim (bfs/main.cu
    // kernel_frontier_coalesce_pc): the leader claims popc(mask) slots and
    // broadcasts the 64-bit base; `pos` is deliberately left undefined on
    // the other lanes, as in BaM, so a shuffle that reads the wrong lane or
    // writes the wrong register is visible.
    uint32_t mask = __activemask();
    uint32_t leader = __ffs(mask) - 1;
    unsigned long long pos;
    if (lane == leader) pos = atomicAdd(&results->counter, static_cast<unsigned long long>(__popc(mask)));
    pos = __shfl_sync(mask, pos, leader);
    const unsigned rank = __popc(mask & ((1u << lane) - 1u));
    results->base[warp][lane] = pos;
    results->broadcast32[warp][lane] = __shfl_sync(mask, lane * 100u + 7u, leader);
    results->rank[warp][lane] = rank;
    const unsigned long long slot = pos + rank;
    if (slot < kThreads) results->slot[slot] = thread;
  }
}

// ---- host reference implementations (deliberately loop-based, no builtins)

int ref_ffs64(unsigned long long x) {
  for (int i = 0; i < 64; ++i)
    if ((x >> i) & 1ull) return i + 1;
  return 0;
}
int ref_ffs32(unsigned x) { return ref_ffs64(x); }

int ref_clz(unsigned long long x, int bits) {
  for (int i = bits - 1; i >= 0; --i)
    if ((x >> i) & 1ull) return bits - 1 - i;
  return bits;
}

unsigned long long ref_brev(unsigned long long x, int bits) {
  unsigned long long r = 0;
  for (int i = 0; i < bits; ++i)
    if ((x >> i) & 1ull) r |= 1ull << (bits - 1 - i);
  return r;
}

int ref_popc(unsigned long long x) {
  int n = 0;
  for (int i = 0; i < 64; ++i) n += static_cast<int>((x >> i) & 1ull);
  return n;
}

// PTX ISA bfind{.shiftamt}.{u32,s32,u64,s64}, transcribed from the spec.
unsigned ref_bfind(unsigned long long a, int bits, bool is_signed, bool shiftamt) {
  const int msb = bits - 1;
  const unsigned long long type_mask = bits == 32 ? 0xffffffffull : ~0ull;
  a &= type_mask;
  if (is_signed && ((a >> msb) & 1ull)) a = ~a & type_mask;
  unsigned d = kBfindNone;
  for (int i = msb; i >= 0; --i) {
    if ((a >> i) & 1ull) {
      d = static_cast<unsigned>(i);
      break;
    }
  }
  if (shiftamt && d != kBfindNone) d = static_cast<unsigned>(msb) - d;
  return d;
}

void checked(cudaError_t result, const char *operation) {
  if (result != cudaSuccess) {
    std::fprintf(stderr, "GIDS_PTX_INTRINSIC_PROBE_ERROR operation=%s cuda=%s\n",
                 operation, cudaGetErrorString(result));
    std::exit(2);
  }
}

struct case_tally_t {
  unsigned total = 0;
  unsigned failures = 0;
  void record(const char *name, bool pass, const char *detail) {
    ++total;
    if (!pass) ++failures;
    std::printf("GIDS_PTX_INTRINSIC_PROBE_CASE name=%s status=%s %s\n", name,
                pass ? "PASS" : "FAIL", detail);
  }
};

// Compare one result column against a reference over every input; the
// detail line names the first mismatching input.
template <typename In, typename Out, typename Ref>
void check_column(case_tally_t &tally, const char *name, const std::vector<In> &inputs,
                  const Out *actual, Ref reference) {
  char detail[256];
  for (unsigned i = 0; i < inputs.size(); ++i) {
    const Out expected = reference(inputs[i]);
    if (actual[i] != expected) {
      std::snprintf(detail, sizeof(detail),
                    "input=0x%llx expected=0x%llx actual=0x%llx index=%u",
                    static_cast<unsigned long long>(inputs[i]),
                    static_cast<unsigned long long>(expected),
                    static_cast<unsigned long long>(actual[i]), i);
      tally.record(name, false, detail);
      return;
    }
  }
  std::snprintf(detail, sizeof(detail), "inputs=%zu all match reference", inputs.size());
  tally.record(name, true, detail);
}

std::vector<unsigned> inputs32() {
  std::vector<unsigned> v = {0u, 1u, 0x80000000u, 0xffffffffu, 0x7fffffffu, 0xfffffffeu,
                             0x00008000u, 0x0000ffffu, 0xffff0000u, 0xdeadbeefu,
                             0x12345678u, 0x80000001u, 0xc0000000u, 0x00000003u};
  for (unsigned k = 0; k < 32; ++k) v.push_back(1u << k);
  return v;
}

std::vector<unsigned long long> inputs64() {
  std::vector<unsigned long long> v = {
      0ull, 1ull, 0x8000000000000000ull, 0xffffffffffffffffull, 0x7fffffffffffffffull,
      0xfffffffffffffffeull, 0x00000000ffffffffull, 0xffffffff00000000ull,
      0x0000000100000000ull, 0x0123456789abcdefull, 0x8000000000000001ull,
      0x00000000deadbeefull, 0xdeadbeef00000000ull, 0xc000000000000000ull};
  for (unsigned k = 0; k < 64; ++k) v.push_back(1ull << k);
  return v;
}

const char *pattern_case_name(unsigned pattern) {
  static const char *const names[kLeaderPatterns] = {
      "leader_full_warp",     "leader_odd_lanes",     "leader_upper_lanes",
      "leader_top_lane_only", "leader_sparse_lanes",  "leader_stride4_lanes",
      "leader_middle_lanes",  "leader_both_ends"};
  return names[pattern];
}

}  // namespace

int main() {
  const std::vector<unsigned> host_in32 = inputs32();
  const std::vector<unsigned long long> host_in64 = inputs64();
  if (host_in32.size() > kMaxInputs || host_in64.size() > kMaxInputs ||
      host_in32.size() > kThreads || host_in64.size() > kThreads) {
    std::fprintf(stderr, "GIDS_PTX_INTRINSIC_PROBE_ERROR operation=input_tables cuda=too_many_inputs\n");
    return 2;
  }

  unsigned *in32 = nullptr;
  unsigned long long *in64 = nullptr;
  results32_t *r32 = nullptr;
  results64_t *r64 = nullptr;
  leader_results_t *leader = nullptr;
  compaction_results_t *compaction = nullptr;
  unsigned long long *cell64 = nullptr;
  unsigned *cell32 = nullptr;
  unsigned long long *pair64 = nullptr;
  scoped_order_results_t *scoped = nullptr;
  checked(cudaMalloc(&cell64, kThreads * sizeof(unsigned long long)), "cudaMalloc cell64");
  checked(cudaMalloc(&cell32, kThreads * sizeof(unsigned)), "cudaMalloc cell32");
  checked(cudaMalloc(&pair64, 2ULL * kThreads * sizeof(unsigned long long)), "cudaMalloc pair64");
  checked(cudaMalloc(&scoped, sizeof(scoped_order_results_t)), "cudaMalloc scoped");
  checked(cudaMemset(cell64, 0, kThreads * sizeof(unsigned long long)), "cudaMemset cell64");
  checked(cudaMemset(cell32, 0, kThreads * sizeof(unsigned)), "cudaMemset cell32");
  checked(cudaMemset(pair64, 0, 2ULL * kThreads * sizeof(unsigned long long)), "cudaMemset pair64");
  checked(cudaMemset(scoped, kSentinelByte, sizeof(scoped_order_results_t)), "cudaMemset scoped");
  checked(cudaMalloc(&in32, host_in32.size() * sizeof(unsigned)), "cudaMalloc in32");
  checked(cudaMalloc(&in64, host_in64.size() * sizeof(unsigned long long)), "cudaMalloc in64");
  checked(cudaMalloc(&r32, sizeof(results32_t)), "cudaMalloc r32");
  checked(cudaMalloc(&r64, sizeof(results64_t)), "cudaMalloc r64");
  checked(cudaMalloc(&leader, sizeof(leader_results_t)), "cudaMalloc leader");
  checked(cudaMalloc(&compaction, sizeof(compaction_results_t)), "cudaMalloc compaction");
  checked(cudaMemcpy(in32, host_in32.data(), host_in32.size() * sizeof(unsigned),
                     cudaMemcpyHostToDevice),
          "cudaMemcpy in32 H2D");
  checked(cudaMemcpy(in64, host_in64.data(), host_in64.size() * sizeof(unsigned long long),
                     cudaMemcpyHostToDevice),
          "cudaMemcpy in64 H2D");
  checked(cudaMemset(r32, kSentinelByte, sizeof(results32_t)), "cudaMemset r32");
  checked(cudaMemset(r64, kSentinelByte, sizeof(results64_t)), "cudaMemset r64");
  checked(cudaMemset(leader, kSentinelByte, sizeof(leader_results_t)), "cudaMemset leader");
  checked(cudaMemset(compaction, kSentinelByte, sizeof(compaction_results_t)),
          "cudaMemset compaction");
  // The slot counter starts at zero; everything else keeps the sentinel.
  checked(cudaMemset(&compaction->counter, 0, sizeof(unsigned long long)),
          "cudaMemset compaction counter");

  intrinsic_kernel<<<kBlocks, kThreadsPerBlock>>>(
      in32, static_cast<unsigned>(host_in32.size()), in64,
      static_cast<unsigned>(host_in64.size()), r32, r64);
  checked(cudaGetLastError(), "launch intrinsic_kernel");
  leader_election_kernel<<<kBlocks, kThreadsPerBlock>>>(leader);
  checked(cudaGetLastError(), "launch leader_election_kernel");
  frontier_compaction_kernel<<<kBlocks, kThreadsPerBlock>>>(compaction);
  checked(cudaGetLastError(), "launch frontier_compaction_kernel");
  checked(cudaDeviceSynchronize(), "cudaDeviceSynchronize");

  std::vector<results32_t> host_r32(1);
  std::vector<results64_t> host_r64(1);
  std::vector<leader_results_t> host_leader(1);
  std::vector<compaction_results_t> host_compaction(1);
  checked(cudaMemcpy(host_r32.data(), r32, sizeof(results32_t), cudaMemcpyDeviceToHost),
          "cudaMemcpy r32 D2H");
  checked(cudaMemcpy(host_r64.data(), r64, sizeof(results64_t), cudaMemcpyDeviceToHost),
          "cudaMemcpy r64 D2H");
  checked(cudaMemcpy(host_leader.data(), leader, sizeof(leader_results_t),
                     cudaMemcpyDeviceToHost),
          "cudaMemcpy leader D2H");
  checked(cudaMemcpy(host_compaction.data(), compaction, sizeof(compaction_results_t),
                     cudaMemcpyDeviceToHost),
          "cudaMemcpy compaction D2H");
  const results32_t &a32 = host_r32[0];
  const results64_t &a64 = host_r64[0];
  const leader_results_t &lr = host_leader[0];
  const compaction_results_t &cr = host_compaction[0];

  case_tally_t tally;
  char detail[256];

  // 32-bit intrinsics and every bfind form on the 32-bit table.
  check_column(tally, "ffs_u32", host_in32, a32.ffs, [](unsigned x) { return ref_ffs32(x); });
  check_column(tally, "clz_u32", host_in32, a32.clz, [](unsigned x) { return ref_clz(x, 32); });
  check_column(tally, "brev_b32", host_in32, a32.brev,
               [](unsigned x) { return static_cast<unsigned>(ref_brev(x, 32)); });
  check_column(tally, "popc_b32", host_in32, a32.popc, [](unsigned x) { return ref_popc(x); });
  check_column(tally, "bfind_u32", host_in32, a32.bfind_u32,
               [](unsigned x) { return ref_bfind(x, 32, false, false); });
  check_column(tally, "bfind_s32", host_in32, a32.bfind_s32,
               [](unsigned x) { return ref_bfind(x, 32, true, false); });
  check_column(tally, "bfind_shiftamt_u32", host_in32, a32.bfind_shiftamt_u32,
               [](unsigned x) { return ref_bfind(x, 32, false, true); });
  check_column(tally, "bfind_shiftamt_s32", host_in32, a32.bfind_shiftamt_s32,
               [](unsigned x) { return ref_bfind(x, 32, true, true); });

  // 64-bit intrinsics and every bfind form on the 64-bit table.
  check_column(tally, "ffs_u64", host_in64, a64.ffs,
               [](unsigned long long x) { return ref_ffs64(x); });
  check_column(tally, "clz_u64", host_in64, a64.clz,
               [](unsigned long long x) { return ref_clz(x, 64); });
  check_column(tally, "brev_b64", host_in64, a64.brev,
               [](unsigned long long x) { return ref_brev(x, 64); });
  check_column(tally, "popc_b64", host_in64, a64.popc,
               [](unsigned long long x) { return ref_popc(x); });
  check_column(tally, "bfind_u64", host_in64, a64.bfind_u64,
               [](unsigned long long x) { return ref_bfind(x, 64, false, false); });
  check_column(tally, "bfind_s64", host_in64, a64.bfind_s64,
               [](unsigned long long x) { return ref_bfind(x, 64, true, false); });
  check_column(tally, "bfind_shiftamt_u64", host_in64, a64.bfind_shiftamt_u64,
               [](unsigned long long x) { return ref_bfind(x, 64, false, true); });
  check_column(tally, "bfind_shiftamt_s64", host_in64, a64.bfind_shiftamt_s64,
               [](unsigned long long x) { return ref_bfind(x, 64, true, true); });

  // Leader election: every active lane of every warp with this pattern must
  // observe the pattern's mask, popc, and leader, and exactly the leader lane
  // must identify itself.
  unsigned sentinel_u = 0;
  int sentinel_i = 0;
  std::memset(&sentinel_u, kSentinelByte, sizeof(sentinel_u));
  std::memset(&sentinel_i, kSentinelByte, sizeof(sentinel_i));
  bool inactive_untouched = true;
  unsigned first_touched_warp = 0, first_touched_lane = 0;
  for (unsigned pattern = 0; pattern < kLeaderPatterns; ++pattern) {
    unsigned expected_mask = 0;
    for (unsigned lane = 0; lane < kWarpSize; ++lane)
      if (lane_active(pattern, lane)) expected_mask |= 1u << lane;
    const int expected_leader = ref_ffs32(expected_mask) - 1;
    const int expected_count = ref_popc(expected_mask);
    bool pass = true;
    unsigned warps_checked = 0;
    detail[0] = '\0';
    for (unsigned warp = 0; warp < kWarps; ++warp) {
      if (warp_pattern(warp) != pattern) continue;
      ++warps_checked;
      unsigned leaders = 0;
      for (unsigned lane = 0; lane < kWarpSize; ++lane) {
        if (!lane_active(pattern, lane)) {
          if (lr.mask[warp][lane] != sentinel_u || lr.leader[warp][lane] != sentinel_i ||
              lr.active_count[warp][lane] != sentinel_i ||
              lr.is_leader[warp][lane] != sentinel_u) {
            if (inactive_untouched) {
              first_touched_warp = warp;
              first_touched_lane = lane;
            }
            inactive_untouched = false;
          }
          continue;
        }
        leaders += lr.is_leader[warp][lane] == 1u ? 1u : 0u;
        const bool lane_ok = lr.mask[warp][lane] == expected_mask &&
                             lr.leader[warp][lane] == expected_leader &&
                             lr.active_count[warp][lane] == expected_count &&
                             lr.is_leader[warp][lane] ==
                                 (lane == static_cast<unsigned>(expected_leader) ? 1u : 0u);
        if (!lane_ok && pass) {
          pass = false;
          std::snprintf(detail, sizeof(detail),
                        "warp=%u lane=%u expected_mask=0x%08x actual_mask=0x%08x "
                        "expected_leader=%d actual_leader=%d expected_count=%d actual_count=%d "
                        "is_leader=%u",
                        warp, lane, expected_mask, lr.mask[warp][lane], expected_leader,
                        lr.leader[warp][lane], expected_count, lr.active_count[warp][lane],
                        lr.is_leader[warp][lane]);
        }
      }
      if (leaders != 1u && pass) {
        pass = false;
        std::snprintf(detail, sizeof(detail), "warp=%u self_identified_leaders=%u expected=1",
                      warp, leaders);
      }
    }
    if (pass) {
      std::snprintf(detail, sizeof(detail), "mask=0x%08x leader=%d active=%d warps=%u",
                    expected_mask, expected_leader, expected_count, warps_checked);
    }
    tally.record(pattern_case_name(pattern), pass && warps_checked > 0, detail);
  }
  std::snprintf(detail, sizeof(detail), "first_touched_warp=%u first_touched_lane=%u",
                first_touched_warp, first_touched_lane);
  tally.record("leader_inactive_lanes_untouched", inactive_untouched,
               inactive_untouched ? "inactive lanes kept the sentinel" : detail);

  // Frontier compaction: the 32-bit broadcast must reach every active lane
  // of every pattern, the 64-bit base must be the leader's on every active
  // lane of a warp, ranks must be dense, and the claimed slots of all warps
  // must tile [0, counter) with every active thread exactly once.
  unsigned long long sentinel_ull = 0;
  std::memset(&sentinel_ull, kSentinelByte, sizeof(sentinel_ull));
  unsigned total_active = 0;
  bool broadcast32_ok = true, base_ok = true, ranks_ok = true, compaction_untouched = true;
  char broadcast32_detail[256] = "every active lane read the leader's value";
  char base_detail[256] = "every active lane read the leader's atomicAdd result";
  char rank_detail[256] = "ranks are dense per warp";
  char untouched_detail[256] = "inactive lanes kept the sentinel";
  for (unsigned warp = 0; warp < kWarps; ++warp) {
    const unsigned pattern = warp_pattern(warp);
    unsigned expected_mask = 0;
    for (unsigned lane = 0; lane < kWarpSize; ++lane)
      if (lane_active(pattern, lane)) expected_mask |= 1u << lane;
    const int expected_leader = ref_ffs32(expected_mask) - 1;
    const unsigned long long leader_base =
        expected_leader >= 0 ? cr.base[warp][static_cast<unsigned>(expected_leader)] : sentinel_ull;
    unsigned rank = 0;
    for (unsigned lane = 0; lane < kWarpSize; ++lane) {
      if (!lane_active(pattern, lane)) {
        if (cr.base[warp][lane] != sentinel_ull || cr.broadcast32[warp][lane] != sentinel_u ||
            cr.rank[warp][lane] != sentinel_u) {
          if (compaction_untouched)
            std::snprintf(untouched_detail, sizeof(untouched_detail),
                          "warp=%u lane=%u base=0x%llx broadcast32=0x%x rank=0x%x", warp, lane,
                          cr.base[warp][lane], cr.broadcast32[warp][lane], cr.rank[warp][lane]);
          compaction_untouched = false;
        }
        continue;
      }
      ++total_active;
      const unsigned expected_broadcast = static_cast<unsigned>(expected_leader) * 100u + 7u;
      if (cr.broadcast32[warp][lane] != expected_broadcast && broadcast32_ok) {
        broadcast32_ok = false;
        std::snprintf(broadcast32_detail, sizeof(broadcast32_detail),
                      "warp=%u lane=%u mask=0x%08x leader=%d expected=%u actual=0x%x", warp, lane,
                      expected_mask, expected_leader, expected_broadcast,
                      cr.broadcast32[warp][lane]);
      }
      if ((cr.base[warp][lane] != leader_base || leader_base == sentinel_ull ||
           leader_base + ref_popc(expected_mask) > cr.counter) && base_ok) {
        base_ok = false;
        std::snprintf(base_detail, sizeof(base_detail),
                      "warp=%u lane=%u mask=0x%08x leader=%d leader_base=0x%llx actual=0x%llx counter=%llu",
                      warp, lane, expected_mask, expected_leader, leader_base,
                      cr.base[warp][lane], cr.counter);
      }
      if (cr.rank[warp][lane] != rank && ranks_ok) {
        ranks_ok = false;
        std::snprintf(rank_detail, sizeof(rank_detail),
                      "warp=%u lane=%u mask=0x%08x expected_rank=%u actual=0x%x", warp, lane,
                      expected_mask, rank, cr.rank[warp][lane]);
      }
      ++rank;
    }
  }
  tally.record("shfl_broadcast_u32_from_leader", broadcast32_ok, broadcast32_detail);
  tally.record("shfl_broadcast_u64_base_uniform", base_ok, base_detail);
  tally.record("compaction_ranks_are_dense", ranks_ok, rank_detail);

  bool slots_ok = cr.counter == total_active;
  std::snprintf(detail, sizeof(detail), "counter=%llu active_threads=%u", cr.counter, total_active);
  if (slots_ok) {
    std::vector<unsigned> seen(kThreads, 0);
    for (unsigned slot = 0; slot < kThreads && slots_ok; ++slot) {
      const unsigned writer = cr.slot[slot];
      if (slot >= cr.counter) {
        if (writer != sentinel_u) {
          slots_ok = false;
          std::snprintf(detail, sizeof(detail), "slot=%u beyond counter=%llu holds 0x%x", slot,
                        cr.counter, writer);
        }
        continue;
      }
      const bool writer_active =
          writer < kThreads && lane_active(warp_pattern(writer / kWarpSize), writer % kWarpSize);
      if (!writer_active || seen[writer]++) {
        slots_ok = false;
        std::snprintf(detail, sizeof(detail), "slot=%u writer=0x%x active=%d duplicate=%d", slot,
                      writer, writer_active ? 1 : 0, writer_active && seen[writer] > 1 ? 1 : 0);
      }
    }
    if (slots_ok)
      std::snprintf(detail, sizeof(detail), "counter=%llu slots hold every active thread once",
                    cr.counter);
  }
  tally.record("compaction_slots_are_a_permutation", slots_ok, detail);
  tally.record("compaction_inactive_lanes_untouched", compaction_untouched, untouched_detail);

  scoped_order_kernel<<<kBlocks, kThreadsPerBlock>>>(cell64, cell32, pair64, scoped);
  checked(cudaGetLastError(), "scoped_order_kernel launch");
  checked(cudaDeviceSynchronize(), "scoped_order_kernel sync");
  scoped_order_results_t so;
  checked(cudaMemcpy(&so, scoped, sizeof(so), cudaMemcpyDeviceToHost), "cudaMemcpy scoped D2H");
  bool acquire_ok = true, relaxed32_ok = true, v2_ok = true;
  char acquire_detail[256], relaxed32_detail[256], v2_detail[256];
  std::snprintf(acquire_detail, sizeof(acquire_detail), "threads=%u st.relaxed.gpu.u64 -> fence.acq_rel.gpu -> ld.acquire.gpu.u64 round-trip", kThreads);
  std::snprintf(relaxed32_detail, sizeof(relaxed32_detail), "threads=%u st.release.gpu.u32 -> ld.relaxed.gpu.u32 round-trip", kThreads);
  std::snprintf(v2_detail, sizeof(v2_detail), "threads=%u st.relaxed.gpu.v2.u64 -> ld.relaxed.gpu.v2.u64 round-trip", kThreads);
  for (unsigned i = 0; i < kThreads; ++i) {
    const unsigned long long x = 0x9e3779b97f4a7c15ULL * (i + 1ULL);
    if (acquire_ok && so.acquire_u64[i] != x) {
      acquire_ok = false;
      std::snprintf(acquire_detail, sizeof(acquire_detail), "thread=%u expected=0x%llx actual=0x%llx", i, x, so.acquire_u64[i]);
    }
    if (relaxed32_ok && so.relaxed_u32[i] != static_cast<unsigned>(x)) {
      relaxed32_ok = false;
      std::snprintf(relaxed32_detail, sizeof(relaxed32_detail), "thread=%u expected=0x%x actual=0x%x", i, static_cast<unsigned>(x), so.relaxed_u32[i]);
    }
    if (v2_ok && (so.v2_lo[i] != x || so.v2_hi[i] != ~x)) {
      v2_ok = false;
      std::snprintf(v2_detail, sizeof(v2_detail), "thread=%u expected={0x%llx,0x%llx} actual={0x%llx,0x%llx}", i, x, ~x, so.v2_lo[i], so.v2_hi[i]);
    }
  }
  tally.record("scoped_st_relaxed_fence_ld_acquire_u64", acquire_ok, acquire_detail);
  tally.record("scoped_st_release_ld_relaxed_u32", relaxed32_ok, relaxed32_detail);
  tally.record("scoped_v2_u64_round_trip", v2_ok, v2_detail);
  checked(cudaFree(cell64), "cudaFree cell64");
  checked(cudaFree(cell32), "cudaFree cell32");
  checked(cudaFree(pair64), "cudaFree pair64");
  checked(cudaFree(scoped), "cudaFree scoped");

  checked(cudaFree(in32), "cudaFree in32");
  checked(cudaFree(in64), "cudaFree in64");
  checked(cudaFree(r32), "cudaFree r32");
  checked(cudaFree(r64), "cudaFree r64");
  checked(cudaFree(leader), "cudaFree leader");
  checked(cudaFree(compaction), "cudaFree compaction");

  if (tally.failures == 0) {
    std::printf("GIDS_PTX_INTRINSIC_PROBE PASS cases=%u failures=0\n", tally.total);
    return 0;
  }
  std::printf("GIDS_PTX_INTRINSIC_PROBE FAIL cases=%u failures=%u\n", tally.total,
              tally.failures);
  return 1;
}
