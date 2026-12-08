// GPU TLB microbenchmarks for real NVIDIA GPUs (not for the simulator).
//
// They answer the open questions of docs/address_translation/hw_profile.md
// section 4 on the GPU they run on; method and a recorded run are in
// docs/address_translation/hw_ubench.md, and run_gpu_tlb_ubench.py runs them
// all.
//
// Every measurement is a single-thread chain of dependent 8-byte loads with
// ld.global.cg (L1D bypassed, so every access is translated and served by the
// L2). Latencies are SM cycles (%clock64). Pages are 2 MiB (cudaMalloc and
// the VMM API with its 2 MiB granularity), so a 16-sub-entry range is 32 MiB.
//
//   l1alias    one 2 MiB physical page mapped at 32 consecutive virtual
//              pages; the same N lines read through one virtual page or
//              through N of them: the extra cycles are translation only
//              (L1 TLB reach; also the page size)
//   l1share    SM A chases 12 pages while SM B chases 12 other pages, for
//              every B: A slows down only if A and B share an L1 TLB
//   subfill    first touch of the 16 pages of one 32 MiB range after one of
//              them was walked; the data lines are made L2-resident through a
//              second virtual alias of the same physical memory, so only the
//              translation of the first touch is cold
//   l3fill     kernel 1 walks page 0 of a range on SM A; kernel 2 on SM B
//              touches page 5 of the range for the first time: which level
//              received the other pages of the range
//   flush      kernel 1 translates a page; kernel 2 touches it again after a
//              gap (none, sync, sleep, cudaMalloc, a VMM map or unmap): a walk
//              means the TLBs were flushed between the launches. With kernel
//              2 on another SM, the extra cycles over an L1 TLB hit tell which
//              level still held the translation
//   reach2m    one 2 MiB physical page mapped at the first page of up to
//              --max-ranges 32 MiB ranges (or every --stride-pages pages): a
//              cyclic chase over N of them against the same N lines through
//              one virtual page; the extra cycles over that are translation
//              only, and their steps the capacity of each TLB level in
//              ranges at 2 MiB pages (page_probe --test=reach does 64 KiB)
//
// Build: make (sm_86 by default; ARCH=80 for the A100).
#include <cuda.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <thread>
#include <vector>

#define CK(x)                                                              \
  do {                                                                     \
    cudaError_t e_ = (x);                                                  \
    if (e_ != cudaSuccess) {                                               \
      fprintf(stderr, "%s:%d %s: %s\n", __FILE__, __LINE__, #x,            \
              cudaGetErrorString(e_));                                     \
      exit(1);                                                             \
    }                                                                      \
  } while (0)
#define CKD(x)                                                             \
  do {                                                                     \
    CUresult r_ = (x);                                                     \
    if (r_ != CUDA_SUCCESS) {                                              \
      const char *s_ = nullptr;                                            \
      cuGetErrorString(r_, &s_);                                           \
      fprintf(stderr, "%s:%d %s: %s\n", __FILE__, __LINE__, #x, s_);       \
      exit(1);                                                             \
    }                                                                      \
  } while (0)

static const uint64_t KiB = 1ULL << 10, MiB = 1ULL << 20;
static const uint64_t PAGE = 2 * MiB;     // cudaMalloc / VMM page size
static const uint64_t RANGE = 16 * PAGE;  // one 16-sub-entry TLB range
static const int MAXSEQ = 256;

// ------------------------------------------------------------------ device --
__device__ __forceinline__ uint64_t ld_cg(const uint8_t *base, uint64_t off) {
  uint64_t v;
  asm volatile("ld.global.cg.u64 %0, [%1];"
               : "=l"(v)
               : "l"(base + off)
               : "memory");
  return v;
}
__device__ __forceinline__ int ld_cg32(const int *p) {
  int v;
  asm volatile("ld.global.cg.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
  return v;
}
__device__ __forceinline__ long long clk() {
  long long t;
  asm volatile("mov.u64 %0, %%clock64;" : "=l"(t)::"memory");
  return t;
}
__device__ __forceinline__ unsigned long long gtimer() {
  unsigned long long t;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t)::"memory");
  return t;
}
__device__ __forceinline__ unsigned smid() {
  unsigned r;
  asm volatile("mov.u32 %0, %%smid;" : "=r"(r));
  return r;
}

__device__ __forceinline__ uint64_t chase(const uint8_t *base, uint64_t off,
                                          int n) {
  for (int i = 0; i < n; ++i) off = ld_cg(base, off);
  return off;
}

// Control block of one launch (one 2 MiB page of its own).
struct ctl_t {
  int claim[2];
  int arrive;
  int done;
  int abort;
  unsigned sm[2];
  unsigned long long cycles, ns;
  unsigned long long sink[2];
  unsigned lat[MAXSEQ];
};

// The block that runs a role: the first block to arrive on SM `want`
// (want < 0: the first block anywhere).
__device__ bool claim(ctl_t *c, int role, int want) {
  if (want >= 0 && smid() != static_cast<unsigned>(want)) return false;
  return atomicCAS(&c->claim[role], 0, 1) == 0;
}

// Average chase: `rounds` timed rounds of a cyclic chain of n elements after
// `warm` untimed rounds.
__global__ void k_rounds(const uint8_t *base, uint64_t start, int n, int warm,
                         int rounds, int want, ctl_t *c) {
  if (threadIdx.x || !claim(c, 0, want)) return;
  __shared__ volatile uint64_t sh[1];
  uint64_t off = start;
  for (int r = 0; r < warm; ++r) off = chase(base, off, n);
  sh[0] = off;
  const unsigned long long g0 = gtimer();
  const long long t0 = clk();
  for (int r = 0; r < rounds; ++r) off = chase(base, off, n);
  sh[0] = off;
  const long long t1 = clk();
  const unsigned long long g1 = gtimer();
  c->cycles = t1 - t0;
  c->ns = g1 - g0;
  c->sink[0] = off;
  c->sm[0] = smid();
}

// Two concurrent chases: role 0 on SM a is timed, role 1 on SM b runs until
// role 0 is done. Both start after a barrier.
__global__ void k_pair(const uint8_t *base, uint64_t start_a, int n_a,
                       uint64_t start_b, int n_b, int sm_a, int sm_b, int warm,
                       int rounds, ctl_t *c) {
  if (threadIdx.x) return;
  int role = -1;
  if (claim(c, 0, sm_a))
    role = 0;
  else if (sm_b >= 0 && claim(c, 1, sm_b))
    role = 1;
  if (role < 0) return;
  c->sm[role] = smid();
  const int need = sm_b >= 0 ? 2 : 1;
  atomicAdd(&c->arrive, 1);
  const long long tw = clk();
  while (atomicAdd(&c->arrive, 0) < need) {
    if (clk() - tw > (1LL << 33)) {
      atomicExch(&c->abort, 1);
      return;
    }
  }
  __shared__ volatile uint64_t sh[1];
  if (role == 0) {
    uint64_t off = start_a;
    for (int r = 0; r < warm; ++r) off = chase(base, off, n_a);
    sh[0] = off;
    const long long t0 = clk();
    for (int r = 0; r < rounds; ++r) off = chase(base, off, n_a);
    sh[0] = off;
    const long long t1 = clk();
    c->cycles = t1 - t0;
    c->sink[0] = off;
    atomicExch(&c->done, 1);
  } else {
    uint64_t off = start_b;
    for (long r = 0; r < (1L << 26); ++r) {
      off = chase(base, off, n_b);
      if (ld_cg32(&c->done)) break;
    }
    c->sink[1] = off;
  }
}

// A dependent sequence of n accesses. When warm_base is set, the sequence is
// first walked untimed through warm_base (another virtual alias of the same
// memory), which makes its lines L2-resident without translating `base`.
// Then every access through `base` is timed. The latencies stay in shared
// memory until the end, so the timed part touches no other page.
__global__ void k_seq(const uint8_t *warm_base, const uint8_t *base,
                      uint64_t start, int n, int want, ctl_t *c) {
  if (threadIdx.x || !claim(c, 0, want)) return;
  __shared__ unsigned lat[MAXSEQ];
  __shared__ volatile uint64_t sh[1];
  uint64_t off = start;
  if (warm_base) off = chase(warm_base, start, n);
  sh[0] = off;
  off = start;
  for (int i = 0; i < n; ++i) {
    const long long t0 = clk();
    off = ld_cg(base, off);
    sh[0] = off;  // the next clock read waits for the load
    const long long t1 = clk();
    lat[i] = static_cast<unsigned>(t1 - t0);
  }
  for (int i = 0; i < n; ++i) c->lat[i] = lat[i];
  c->sink[0] = off;
  c->sm[0] = smid();
}

__global__ void k_spin(long long cycles) {
  const long long t0 = clk();
  while (clk() - t0 < cycles) {
  }
}

// -------------------------------------------------------------------- host --
struct opts {
  std::string test;
  int reps = 5;
  int sm_a = 0;
  int warm = 4, rounds = 2000;
  std::string order = "fwd";
  std::string gap = "none";
  int sm_b = -1;  // flush: SM of the second kernel (-1 = same as the first)
  int max_ranges = 8192;   // reach2m: aliases mapped (VA = max_ranges x stride)
  int stride_pages = 16;   // reach2m: pages between aliases (16 = one per range)
  long accesses = 200000;  // reach2m: timed accesses per point (rounds = this / N)
};

static int g_sms = 0;

static ctl_t *new_ctl() {
  ctl_t *c = nullptr;
  CK(cudaMalloc(&c, PAGE));  // a 2 MiB page of its own
  CK(cudaMemset(c, 0, sizeof(ctl_t)));
  return c;
}
static ctl_t get_ctl(const ctl_t *c) {
  ctl_t h;
  CK(cudaMemcpy(&h, c, sizeof(h), cudaMemcpyDeviceToHost));
  return h;
}

// Writes a dependent sequence over `lines` (byte offsets of 128-byte lines,
// repeats allowed) into the memory at device pointer `dev`: visit k of a line
// uses its word k (at most 4, all in the first 32-byte sector, so warming one
// visit warms the sector of all). Returns the offset of the first word.
static uint64_t build_seq(uint8_t *dev, const std::vector<uint64_t> &lines,
                          bool cyclic) {
  const size_t n = lines.size();
  std::vector<uint64_t> word(n);
  std::vector<std::pair<uint64_t, int>> seen;
  for (size_t i = 0; i < n; ++i) {
    int k = 0;
    for (auto &s : seen)
      if (s.first == lines[i]) k = ++s.second;
    if (k == 0) seen.push_back({lines[i], 0});
    if (k > 3) {
      fprintf(stderr, "a line is visited more than 4 times\n");
      exit(1);
    }
    word[i] = lines[i] + 8ULL * k;
  }
  for (size_t i = 0; i < n; ++i) {
    const uint64_t next = (i + 1 < n) ? word[i + 1] : (cyclic ? word[0] : 0);
    CK(cudaMemcpy(dev + word[i], &next, 8, cudaMemcpyHostToDevice));
  }
  return word[0];
}

// A 128-byte line inside page p: spread over L2 sets by page index.
static uint64_t line_of(uint64_t page_off, unsigned salt) {
  return page_off + (static_cast<uint64_t>(salt) * 4224) % (PAGE - 4096);
}

static double median(std::vector<double> v) {
  std::sort(v.begin(), v.end());
  const size_t n = v.size();
  return n % 2 ? v[n / 2] : 0.5 * (v[n / 2 - 1] + v[n / 2]);
}

// cudaMalloc memory aligned to one TLB range.
static uint8_t *alloc_aligned(size_t bytes, uint8_t **raw) {
  CK(cudaMalloc(raw, bytes + RANGE));
  const uint64_t a = reinterpret_cast<uint64_t>(*raw);
  return reinterpret_cast<uint8_t *>((a + RANGE - 1) / RANGE * RANGE);
}

static double rounds_per_access(const uint8_t *base, uint64_t start, int n,
                                const opts &o, int want, unsigned *sm,
                                double *ghz) {
  ctl_t *c = new_ctl();
  k_rounds<<<g_sms * 8, 1>>>(base, start, n, o.warm, o.rounds, want, c);
  CK(cudaDeviceSynchronize());
  ctl_t h = get_ctl(c);
  CK(cudaFree(c));
  if (sm) *sm = h.sm[0];
  if (ghz) *ghz = h.ns ? static_cast<double>(h.cycles) / h.ns : 0;
  return static_cast<double>(h.cycles) / (static_cast<double>(n) * o.rounds);
}

static int t_l1share(const opts &o) {
  uint8_t *raw;
  uint8_t *base = alloc_aligned(256 * MiB, &raw);
  // chain A: 12 pages of range 0; chain B: 12 pages of range 2
  std::vector<uint64_t> la, lb;
  for (int i = 0; i < 12; ++i) {
    la.push_back(line_of(i * PAGE, i));
    lb.push_back(line_of(2 * RANGE + i * PAGE, 16 + i));
  }
  const uint64_t sa = build_seq(base, la, true);
  const uint64_t sb = build_seq(base, lb, true);
  auto pair = [&](int sm_b, unsigned *placed_b) {
    std::vector<double> v;
    for (int r = 0; r < o.reps; ++r) {
      ctl_t *c = new_ctl();
      k_pair<<<g_sms * 8, 1>>>(base, sa, 12, sb, 12, o.sm_a, sm_b, o.warm,
                               o.rounds, c);
      CK(cudaDeviceSynchronize());
      ctl_t h = get_ctl(c);
      CK(cudaFree(c));
      if (h.abort) return -1.0;
      if (placed_b) *placed_b = h.sm[1];
      v.push_back(static_cast<double>(h.cycles) / (12.0 * o.rounds));
    }
    return median(v);
  };
  printf("UBENCH test=l1share sm_a=%d sm_b=none cycles_per_access=%.1f\n",
         o.sm_a, pair(-1, nullptr));
  for (int b = 0; b < g_sms; ++b) {
    if (b == o.sm_a) continue;
    unsigned placed = 0;
    const double v = pair(b, &placed);
    printf("UBENCH test=l1share sm_a=%d sm_b=%d placed_b=%u "
           "cycles_per_access=%.1f\n",
           o.sm_a, b, placed, v);
  }
  CK(cudaFree(raw));
  return 0;
}

// ------------------------------------------------------------- VMM aliases --
struct vmm_mem {
  CUmemGenericAllocationHandle h = 0;
  size_t bytes = 0;
  std::vector<CUdeviceptr> views;
};

static CUdeviceptr map_view(vmm_mem &m, int dev) {
  CUdeviceptr va = 0;
  CKD(cuMemAddressReserve(&va, m.bytes, 2 * RANGE, 0, 0));
  CKD(cuMemMap(va, m.bytes, 0, m.h, 0));
  CUmemAccessDesc acc = {};
  acc.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
  acc.location.id = dev;
  acc.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
  CKD(cuMemSetAccess(va, m.bytes, &acc, 1));
  m.views.push_back(va);
  return va;
}

static void vmm_create(vmm_mem &m, size_t bytes, int dev) {
  CUmemAllocationProp prop = {};
  prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
  prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
  prop.location.id = dev;
  size_t gran = 0;
  CKD(cuMemGetAllocationGranularity(&gran, &prop,
                                    CU_MEM_ALLOC_GRANULARITY_RECOMMENDED));
  m.bytes = (bytes + gran - 1) / gran * gran;
  CKD(cuMemCreate(&m.h, m.bytes, &prop, 0));
  printf("UBENCH vmm granularity=%zu bytes=%zu\n", gran, m.bytes);
}

static void vmm_destroy(vmm_mem &m) {
  for (CUdeviceptr va : m.views) {
    CKD(cuMemUnmap(va, m.bytes));
    CKD(cuMemAddressFree(va, m.bytes));
  }
  CKD(cuMemRelease(m.h));
}

static uint8_t *U(CUdeviceptr p) { return reinterpret_cast<uint8_t *>(p); }

static std::vector<unsigned> run_seq(const uint8_t *warm, const uint8_t *base,
                                     uint64_t start, int n, int want,
                                     unsigned *sm) {
  ctl_t *c = new_ctl();
  k_seq<<<want >= 0 ? g_sms * 8 : 1, 1>>>(warm, base, start, n, want, c);
  CK(cudaDeviceSynchronize());
  ctl_t h = get_ctl(c);
  CK(cudaFree(c));
  if (sm) *sm = h.sm[0];
  return std::vector<unsigned>(h.lat, h.lat + n);
}

// First touch of the 16 pages of range 0 in `order`, a walk reference (page
// 0 of range 1), then a second touch of range 0 in reverse order.
static int t_subfill(const opts &o, int dev) {
  vmm_mem m;
  vmm_create(m, 4 * RANGE, dev);
  uint8_t *warm = U(map_view(m, dev));
  std::vector<int> pages;
  if (o.order == "fwd") {
    for (int p = 0; p < 16; ++p) pages.push_back(p);
  } else if (o.order == "mid") {  // page 5 first
    pages.push_back(5);
    for (int p = 0; p < 16; ++p)
      if (p != 5) pages.push_back(p);
  } else if (o.order == "rev") {
    for (int p = 15; p >= 0; --p) pages.push_back(p);
  } else {
    fprintf(stderr, "unknown order %s\n", o.order.c_str());
    return 2;
  }
  std::vector<uint64_t> lines;
  std::vector<std::string> label;
  for (int p : pages) {
    lines.push_back(line_of(p * PAGE, p));
    label.push_back("first_p" + std::to_string(p));
  }
  lines.push_back(line_of(RANGE, 40));
  label.push_back("walkref_r1p0");
  for (int i = static_cast<int>(pages.size()) - 1; i >= 0; --i) {
    lines.push_back(line_of(pages[i] * PAGE, pages[i]));
    label.push_back("second_p" + std::to_string(pages[i]));
  }
  const uint64_t start = build_seq(warm, lines, false);
  const int n = static_cast<int>(lines.size());
  std::vector<std::vector<double>> lat(n);
  unsigned sm = 0;
  for (int r = 0; r < o.reps; ++r) {
    uint8_t *fresh = U(map_view(m, dev));  // never translated before
    std::vector<unsigned> l = run_seq(warm, fresh, start, n, -1, &sm);
    for (int i = 0; i < n; ++i) lat[i].push_back(l[i]);
  }
  for (int i = 0; i < n; ++i) {
    std::vector<double> v = lat[i];
    printf("UBENCH test=subfill order=%s pos=%d access=%s sm=%u "
           "median=%.0f min=%.0f max=%.0f\n",
           o.order.c_str(), i, label[i].c_str(), sm, median(v),
           *std::min_element(v.begin(), v.end()),
           *std::max_element(v.begin(), v.end()));
  }
  vmm_destroy(m);
  return 0;
}

// Kernel 1 translates range 0 (pages 0-2); after the gap, kernel 2 touches
// page 0 again, then page 0 of range 1 (walk reference, data warmed through
// the other alias), then page 0 once more (hit reference). Gap "inkernel"
// runs both sequences in one kernel (no launch boundary).
static int t_flush(const opts &o, int dev) {
  vmm_mem m;
  vmm_create(m, 4 * RANGE, dev);
  uint8_t *warm = U(map_view(m, dev));
  const uint64_t p0 = line_of(0, 0), p1 = line_of(PAGE, 1),
                 p2 = line_of(2 * PAGE, 2), r1 = line_of(RANGE, 40);
  // One chain p0 p1 p2 | p0 r1 p0 (a separate word per visit): kernel 1
  // runs its first three accesses, kernel 2 the last three, starting at the
  // second visit of p0 (its word 1).
  const std::vector<uint64_t> both = {p0, p1, p2, p0, r1, p0};
  const bool inkernel = o.gap == "inkernel";
  const uint64_t start_both = build_seq(warm, both, false);
  const uint64_t start_second = p0 + 8;
  const int sm_a = o.sm_a;
  const int sm_b = o.sm_b >= 0 ? o.sm_b : o.sm_a;
  // Other memory whose mappings the vmmmap / vmmunmap gaps change.
  vmm_mem other;
  vmm_create(other, 2 * PAGE, dev);
  for (int r = 0; r < o.reps; ++r) map_view(other, dev);
  std::vector<std::vector<double>> lat(3);
  unsigned placed_a = 0, placed_b = 0;
  for (int r = 0; r < o.reps; ++r) {
    uint8_t *fresh = U(map_view(m, dev));
    std::vector<unsigned> l;
    if (inkernel) {
      std::vector<unsigned> all =
          run_seq(warm, fresh, start_both, 6, sm_a, &placed_a);
      l.assign(all.begin() + 3, all.end());
      placed_b = placed_a;
    } else {
      // kernel 1 warms p0-p2 through the other alias and translates them in
      // the fresh view
      ctl_t *c1 = new_ctl(), *c2 = new_ctl();
      k_seq<<<g_sms * 8, 1>>>(warm, fresh, start_both, 3, sm_a, c1);
      if (o.gap == "none") {
      } else if (o.gap == "sync") {
        CK(cudaDeviceSynchronize());
      } else if (o.gap.rfind("sleep", 0) == 0) {
        CK(cudaDeviceSynchronize());
        std::this_thread::sleep_for(
            std::chrono::milliseconds(atoi(o.gap.c_str() + 5)));
      } else if (o.gap == "malloc") {
        CK(cudaDeviceSynchronize());
        void *tmp = nullptr;
        CK(cudaMalloc(&tmp, PAGE));
        CK(cudaFree(tmp));
      } else if (o.gap == "vmmmap") {  // a new mapping of other memory
        CK(cudaDeviceSynchronize());
        map_view(other, dev);
      } else if (o.gap == "vmmunmap") {  // remove a mapping of other memory
        CK(cudaDeviceSynchronize());
        const CUdeviceptr va = other.views.back();
        other.views.pop_back();
        CKD(cuMemUnmap(va, other.bytes));
        CKD(cuMemAddressFree(va, other.bytes));
      } else {
        fprintf(stderr, "unknown gap %s\n", o.gap.c_str());
        return 2;
      }
      // kernel 2 first warms its three lines through the other alias (this
      // makes r1 L2-resident without translating it in the fresh view)
      k_seq<<<g_sms * 8, 1>>>(warm, fresh, start_second, 3, sm_b, c2);
      CK(cudaDeviceSynchronize());
      ctl_t h1 = get_ctl(c1), h2 = get_ctl(c2);
      CK(cudaFree(c1));
      CK(cudaFree(c2));
      placed_a = h1.sm[0];
      placed_b = h2.sm[0];
      l.assign(h2.lat, h2.lat + 3);
    }
    for (int i = 0; i < 3; ++i) lat[i].push_back(l[i]);
  }
  int walked = 0;  // repetitions in which kernel 2's first access walked
  for (int r = 0; r < o.reps; ++r)
    if (lat[0][r] > lat[2][r] + 200) ++walked;
  printf("UBENCH test=flush gap=%s sm_1=%u sm_2=%u reps=%d again_walked=%d\n",
         o.gap.c_str(), placed_a, placed_b, o.reps, walked);
  const char *names[3] = {"again_p0", "walkref_r1p0", "hitref_p0"};
  for (int i = 0; i < 3; ++i) {
    std::vector<double> v = lat[i];
    printf("UBENCH test=flush gap=%s sm_1=%u sm_2=%u access=%s median=%.0f "
           "min=%.0f max=%.0f\n",
           o.gap.c_str(), placed_a, placed_b, names[i], median(v),
           *std::min_element(v.begin(), v.end()),
           *std::max_element(v.begin(), v.end()));
  }
  vmm_destroy(m);
  vmm_destroy(other);
  return 0;
}

// Kernel 1 on SM A walks page 0 of range 0; kernel 2 on SM B touches page 5
// of that range for the first time, then page 0 of range 1 (walk reference),
// then page 5 again (hit reference). The TLBs keep their contents across
// launches (test flush), so the first touch of page 5 costs what the level
// holding it costs from SM B.
static int t_l3fill(const opts &o, int dev) {
  vmm_mem m;
  vmm_create(m, 4 * RANGE, dev);
  uint8_t *warm = U(map_view(m, dev));
  const uint64_t p0 = line_of(0, 0), p5 = line_of(5 * PAGE, 5),
                 r1 = line_of(RANGE, 40);
  const std::vector<uint64_t> seq = {p0, p5, r1, p5};
  const uint64_t start = build_seq(warm, seq, false);
  const uint64_t start_second = p5;  // p5 word 0
  const int sm_b = o.sm_b >= 0 ? o.sm_b : o.sm_a;
  std::vector<std::vector<double>> lat(3);
  unsigned placed_a = 0, placed_b = 0;
  for (int r = 0; r < o.reps; ++r) {
    uint8_t *fresh = U(map_view(m, dev));
    ctl_t *c1 = new_ctl(), *c2 = new_ctl();
    k_seq<<<g_sms * 8, 1>>>(warm, fresh, start, 1, o.sm_a, c1);
    CK(cudaDeviceSynchronize());
    k_seq<<<g_sms * 8, 1>>>(warm, fresh, start_second, 3, sm_b, c2);
    CK(cudaDeviceSynchronize());
    ctl_t h1 = get_ctl(c1), h2 = get_ctl(c2);
    CK(cudaFree(c1));
    CK(cudaFree(c2));
    placed_a = h1.sm[0];
    placed_b = h2.sm[0];
    for (int i = 0; i < 3; ++i) lat[i].push_back(h2.lat[i]);
  }
  const char *names[3] = {"first_p5", "walkref_r1p0", "hitref_p5"};
  for (int i = 0; i < 3; ++i) {
    printf("UBENCH test=l3fill sm_1=%u sm_2=%u access=%s median=%.0f "
           "min=%.0f max=%.0f\n",
           placed_a, placed_b, names[i], median(lat[i]),
           *std::min_element(lat[i].begin(), lat[i].end()),
           *std::max_element(lat[i].begin(), lat[i].end()));
  }
  vmm_destroy(m);
  return 0;
}

// One physical 2 MiB page mapped at 32 consecutive virtual 2 MiB pages. N
// lines of it (64 KiB apart) are chased through one virtual page ("one") or
// line i through virtual page i ("spread"): same physical lines, same L2
// latencies, 1 versus N translations. "one" also shows the page size: were
// the mapping made of 64 KiB pages, its N lines would be N pages as well.
static int t_l1alias(const opts &o, int dev) {
  vmm_mem m;
  vmm_create(m, PAGE, dev);
  CUdeviceptr va = 0;
  const size_t span = 32 * PAGE;
  CKD(cuMemAddressReserve(&va, span, RANGE, 0, 0));
  for (int i = 0; i < 32; ++i)
    CKD(cuMemMap(va + i * PAGE, PAGE, 0, m.h, 0));
  CUmemAccessDesc acc = {};
  acc.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
  acc.location.id = dev;
  acc.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
  CKD(cuMemSetAccess(va, span, &acc, 1));
  uint8_t *base = U(va);
  for (int n = 4; n <= 32; ++n) {
    for (const char *layout : {"one", "spread"}) {
      std::vector<uint64_t> lines;
      for (int i = 0; i < n; ++i) {
        const uint64_t phys = i * 64 * KiB + (i % 8) * 512;
        lines.push_back(phys + (layout[0] == 's' ? i * PAGE : 0));
      }
      // The chain words are the same physical words in both layouts, so
      // each layout rewrites them before it runs.
      const uint64_t start = build_seq(base, lines, true);
      std::vector<double> v;
      unsigned sm = 0;
      double ghz = 0;
      for (int r = 0; r < o.reps; ++r)
        v.push_back(rounds_per_access(base, start, n, o, o.sm_a, &sm, &ghz));
      printf("UBENCH test=l1alias layout=%s lines=%d sm=%u "
             "cycles_per_access=%.1f sm_ghz=%.3f\n",
             layout, n, sm, median(v), ghz);
    }
  }
  for (int i = 0; i < 32; ++i) CKD(cuMemUnmap(va + i * PAGE, PAGE));
  CKD(cuMemAddressFree(va, span));
  CKD(cuMemRelease(m.h));
  return 0;
}

// reach2m: N aliases of one 2 MiB physical page, element i at alias i and
// physical line i (distinct lines, all L2-resident), each word holding the
// offset of element i+1 from the reservation's base; against the same lines
// through alias 0 only.
static int t_reach2m(const opts &o, int dev) {
  vmm_mem m;
  vmm_create(m, PAGE, dev);
  const uint64_t stride = static_cast<uint64_t>(o.stride_pages) * PAGE;
  const uint64_t span = static_cast<uint64_t>(o.max_ranges) * stride;
  CUdeviceptr va = 0;
  CKD(cuMemAddressReserve(&va, span, RANGE, 0, 0));
  CUmemAccessDesc acc = {};
  acc.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
  acc.location.id = dev;
  acc.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
  for (int i = 0; i < o.max_ranges; ++i) {
    CKD(cuMemMap(va + i * stride, PAGE, 0, m.h, 0));
    CKD(cuMemSetAccess(va + i * stride, PAGE, &acc, 1));
  }
  uint8_t *base = U(va);
  const int lines_per_page = static_cast<int>(PAGE / 128);
  std::vector<uint64_t> img(PAGE / 8);
  const int ns[] = {1, 4, 8, 12, 16, 17, 20, 24, 32, 48, 64, 128, 256, 512,
                    768, 1024, 1280, 1536, 1792, 2048, 2304, 2560, 3072,
                    3584, 4096, 4608, 5120, 6144, 7168, 8192};
  for (int n : ns) {
    if (n > o.max_ranges || n > lines_per_page) continue;
    for (const char *layout : {"one", "spread"}) {
      const bool spread = layout[0] == 's';
      std::fill(img.begin(), img.end(), 0);
      auto off = [&](int i) {  // element i: alias i (spread) or 0, line i
        return (spread ? static_cast<uint64_t>(i) * stride : 0) +
               static_cast<uint64_t>(i) * 128;
      };
      for (int i = 0; i < n; ++i) img[(static_cast<uint64_t>(i) * 128) / 8] = off((i + 1) % n);
      CK(cudaMemcpy(base, img.data(), PAGE, cudaMemcpyHostToDevice));
      opts r = o;
      r.rounds = static_cast<int>(std::max<long>(2, o.accesses / n));
      r.warm = 2;
      std::vector<double> v;
      unsigned sm = 0;
      double ghz = 0;
      for (int k = 0; k < o.reps; ++k)
        v.push_back(rounds_per_access(base, off(0), n, r, o.sm_a, &sm, &ghz));
      printf("UBENCH test=reach2m layout=%s ranges=%d stride_pages=%d sm=%u "
             "cycles_per_access=%.1f sm_ghz=%.3f\n",
             layout, n, o.stride_pages, sm, median(v), ghz);
      fflush(stdout);
    }
  }
  for (int i = 0; i < o.max_ranges; ++i) CKD(cuMemUnmap(va + i * stride, PAGE));
  CKD(cuMemAddressFree(va, span));
  CKD(cuMemRelease(m.h));
  return 0;
}

static void usage() {
  fprintf(stderr,
          "usage: gpu_tlb_ubench l1alias|l1share|subfill|l3fill|flush|reach2m "
          "[--reps N] [--sm A] [--sm2 B] [--rounds R]\n"
          "       [--max-ranges N] [--stride-pages P] [--accesses A]\n"
          "       [--warm W] [--order fwd|mid|rev] [--gap none|sync|sleepMS|"
          "malloc|vmmmap|vmmunmap|inkernel]\n");
  exit(2);
}

int main(int argc, char **argv) {
  if (argc < 2) usage();
  opts o;
  o.test = argv[1];
  for (int i = 2; i < argc; ++i) {
    const std::string a = argv[i];
    auto val = [&]() {
      if (i + 1 >= argc) usage();
      return std::string(argv[++i]);
    };
    if (a == "--reps") o.reps = atoi(val().c_str());
    else if (a == "--sm") o.sm_a = atoi(val().c_str());
    else if (a == "--sm2") o.sm_b = atoi(val().c_str());
    else if (a == "--rounds") o.rounds = atoi(val().c_str());
    else if (a == "--warm") o.warm = atoi(val().c_str());
    else if (a == "--order") o.order = val();
    else if (a == "--gap") o.gap = val();
    else if (a == "--max-ranges") o.max_ranges = atoi(val().c_str());
    else if (a == "--stride-pages") o.stride_pages = atoi(val().c_str());
    else if (a == "--accesses") o.accesses = atol(val().c_str());
    else usage();
  }
  int dev = 0;
  CK(cudaSetDevice(dev));
  CK(cudaFree(0));
  cudaDeviceProp prop;
  CK(cudaGetDeviceProperties(&prop, dev));
  g_sms = prop.multiProcessorCount;
  printf("UBENCH device=\"%s\" sms=%d cc=%d.%d l2_bytes=%d\n", prop.name,
         g_sms, prop.major, prop.minor, prop.l2CacheSize);
  k_spin<<<g_sms, 32>>>(400000000LL);  // raise the clocks first
  CK(cudaDeviceSynchronize());
  if (o.test == "l1share") return t_l1share(o);
  if (o.test == "subfill") return t_subfill(o, dev);
  if (o.test == "flush") return t_flush(o, dev);
  if (o.test == "l3fill") return t_l3fill(o, dev);
  if (o.test == "l1alias") return t_l1alias(o, dev);
  if (o.test == "reach2m") return t_reach2m(o, dev);
  usage();
  return 2;
}
