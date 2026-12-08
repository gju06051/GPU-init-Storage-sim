// GPU address-translation probe for the gpu_vm timing model
// (docs/address_translation/validation.md).
//
// Every mode touches device memory with a controlled page footprint and checks
// the functional result on the host, so a translation bug that corrupted data
// placement, dropped a request or completed one twice cannot pass silently.
// The simulator's translation statistics are checked separately by
// gids/scripts/run_vm_translation_validation.py.
//
// Output: one line "VM_PROBE_RESULT mode=<m> status=PASS|FAIL ..." per run.

#include <cuda_runtime.h>

#include <algorithm>
#include <cinttypes>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#define CHECK(call)                                                        \
  do {                                                                     \
    cudaError_t err__ = (call);                                            \
    if (err__ != cudaSuccess) {                                            \
      fprintf(stderr, "CUDA error %s at %s:%d\n", cudaGetErrorString(err__), \
              __FILE__, __LINE__);                                         \
      exit(2);                                                             \
    }                                                                      \
  } while (0)

static uint64_t splitmix(uint64_t x) {
  x += 0x9E3779B97F4A7C15ULL;
  x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
  x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
  return x ^ (x >> 31);
}

struct options {
  std::string mode = "gather";
  size_t bytes = 64ull << 20;   // footprint of the data array
  unsigned stride = 65536;      // bytes between consecutive thread targets
  unsigned threads = 128;
  unsigned blocks = 64;
  unsigned iters = 1;           // accesses per thread (gather/stride) or kernels
  unsigned long long seed = 1;
  // Contents of the data arrays (the values are host-verified either way):
  // random (default), linear (constant stride), small (8-bit values) or
  // mixed (alternating 32 B sectors of linear and random words).  Only the
  // compressibility of the data depends on it (speculative-translation
  // schemes that embed page information in compressed sectors).
  std::string pattern = "random";
  // chase mode (TLB-hierarchy checks, docs/address_translation/hw_profile.md)
  std::vector<int> chase_sms = {0};  // SM of each chain
  unsigned chase_regions = 16;       // regions per chain
  uint64_t chase_region_bytes = 1ull << 20;
  unsigned chase_pages = 1;          // pages used in each region
  uint64_t chase_page_bytes = 65536;
  unsigned chase_set_lines = 0;      // 0: consecutive regions, else XOR set
  unsigned chase_set_start = 20;     // lowest VA bit of the XOR function
  unsigned chase_set = 0;            // target set
  int chase_slice = -1;              // -1: any, else XOR of VA[46:25]
};

// ---------------------------------------------------------------- kernels ---
__global__ void k_stream(const uint32_t *a, const uint32_t *b, uint32_t *out,
                         size_t n) {
  for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n;
       i += (size_t)gridDim.x * blockDim.x)
    out[i] = a[i] + b[i];
}

// Each access reads one word; idx[] holds word indices chosen on the host.
__global__ void k_gather(const uint32_t *data, const uint64_t *idx,
                         uint32_t *out, size_t n) {
  size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
  if (i < n) out[i] = data[idx[i]];
}

// Same gather but with ld.global.cg (bypasses the L1D).
__global__ void k_gather_cg(const uint32_t *data, const uint64_t *idx,
                            uint32_t *out, size_t n) {
  size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
  if (i < n) out[i] = __ldcg(data + idx[i]);
}

// .nc explicitly selects L1D even when gmem_skip_L1D is set. Repeat the
// same-line load so a miss reply incorrectly bypassing L1D leaves the second
// load waiting in an unfilled MSHR. Volatile PTX preserves both requests.
__global__ void k_gather_nc(const uint32_t *data, const uint64_t *idx,
                            uint32_t *out, size_t n) {
  size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
  if (i < n) {
    const uint32_t *p = data + idx[i];
    uint32_t a, b;
    asm volatile("ld.global.nc.u32 %0, [%1];" : "=r"(a) : "l"(p));
    asm volatile("ld.global.nc.u32 %0, [%1];" : "=r"(b) : "l"(p));
    out[i] = a + b;
  }
}

__global__ void k_scatter(uint32_t *data, const uint64_t *idx, size_t n) {
  size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
  if (i < n) data[idx[i]] = static_cast<uint32_t>(i * 2654435761u + 7u);
}

// The returned old value is stored so nvcc emits atom.global.add (with a
// result) rather than red.global.add, whose Accel-Sim 2.0 functional model is
// not reliable (see the repository README on red.* lowerings).
__global__ void k_atomic(uint32_t *counters, const uint64_t *idx,
                         uint32_t *old_out, size_t n) {
  size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
  if (i < n) old_out[i] = atomicAdd(counters + idx[i], 1u);
}

// Byte loads around page boundaries: thread t reads byte (boundary +
// (t % 8) - 4) of boundary t / 8.
__global__ void k_boundary(const uint8_t *data, const uint64_t *pos,
                           uint32_t *out, size_t n) {
  size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
  if (i < n) out[i] = data[pos[i]];
}

// Dynamically indexed per-thread array -> local memory (not registers).
__global__ void k_local(const uint32_t *seed, uint32_t *out, size_t n,
                        unsigned rounds) {
  size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
  if (i >= n) return;
  volatile uint32_t buf[64];
  uint32_t x = seed[i];
  for (unsigned k = 0; k < 64; ++k) buf[k] = x + k;
  uint32_t acc = 0;
  for (unsigned r = 0; r < rounds; ++r) {
    const unsigned j = (x + r * 13u) & 63u;
    acc += buf[j];
    buf[(j * 7u) & 63u] = acc;
  }
  out[i] = acc;
}

// Pointer chases pinned to SMs: chain j runs on SM chase_sms[j] (one thread;
// blocks on other SMs exit).  The grid has one block per SM, so every SM runs
// at most one chain; no atomic claim is used (the tested SM90 config loses
// atomics in its L2 request coalescer, docs/address_translation/validation.md
// §4).  Each chain element is an 8-byte word holding the byte offset of the
// next element, so every load depends on the previous one.  The last round's
// cycles are reported per chain.
__global__ void k_chase(const uint8_t *base, const int *sms, int chains,
                        const uint64_t *starts, const uint32_t *lens,
                        unsigned rounds, int *placed,
                        unsigned long long *cycles, unsigned long long *sums) {
  unsigned smid;
  asm volatile("mov.u32 %0, %%smid;" : "=r"(smid));
  int slot = -1;
  for (int j = 0; j < chains; ++j)
    if (sms[j] == static_cast<int>(smid)) slot = j;
  if (slot < 0 || threadIdx.x != 0) return;
  placed[slot] = static_cast<int>(smid);
  uint64_t off = starts[slot];
  const uint32_t len = lens[slot];  // read once: only the chain is chased
  unsigned long long sum = 0, last = 0;
  for (unsigned r = 0; r < rounds; ++r) {
    const unsigned long long t0 = clock64();
    for (uint32_t i = 0; i < len; ++i) {
      off = *reinterpret_cast<const volatile uint64_t *>(base + off);
      sum += off;
    }
    last = clock64() - t0;
  }
  cycles[slot] = last;
  sums[slot] = sum;
}

// ------------------------------------------------------------------ helpers --
static void usage() {
  fprintf(stderr,
          "usage: gids_vm_translation_probe --mode "
          "stream|gather|gather_cg|gather_nc|stride|same_page|scatter|atomic|boundary|"
          "local|multi_kernel|mixed|chase\n"
          "       [--bytes N] [--stride B] [--threads T] [--blocks G] "
          "[--iters K] [--seed S] [--pattern random|linear|small|mixed]\n"
          "       chase: [--chase-sms 0,1] [--chase-regions K] "
          "[--chase-region-bytes B] [--chase-pages P] [--chase-page-bytes Q]\n"
          "              [--chase-set-lines n --chase-set-start s --chase-set S "
          "[--chase-slice 0|1]]\n");
  exit(1);
}

static options parse(int argc, char **argv) {
  options o;
  for (int i = 1; i < argc; ++i) {
    std::string a = argv[i];
    auto next = [&](void) -> const char * {
      if (i + 1 >= argc) usage();
      return argv[++i];
    };
    if (a == "--mode") o.mode = next();
    else if (a == "--bytes") o.bytes = strtoull(next(), nullptr, 0);
    else if (a == "--stride") o.stride = strtoul(next(), nullptr, 0);
    else if (a == "--threads") o.threads = strtoul(next(), nullptr, 0);
    else if (a == "--blocks") o.blocks = strtoul(next(), nullptr, 0);
    else if (a == "--iters") o.iters = strtoul(next(), nullptr, 0);
    else if (a == "--seed") o.seed = strtoull(next(), nullptr, 0);
    else if (a == "--pattern") o.pattern = next();
    else if (a == "--chase-sms") {
      o.chase_sms.clear();
      std::string list = next();
      size_t pos = 0;
      while (pos <= list.size()) {
        const size_t comma = list.find(',', pos);
        o.chase_sms.push_back(atoi(list.substr(pos, comma - pos).c_str()));
        if (comma == std::string::npos) break;
        pos = comma + 1;
      }
    } else if (a == "--chase-regions") o.chase_regions = strtoul(next(), nullptr, 0);
    else if (a == "--chase-region-bytes") o.chase_region_bytes = strtoull(next(), nullptr, 0);
    else if (a == "--chase-pages") o.chase_pages = strtoul(next(), nullptr, 0);
    else if (a == "--chase-page-bytes") o.chase_page_bytes = strtoull(next(), nullptr, 0);
    else if (a == "--chase-set-lines") o.chase_set_lines = strtoul(next(), nullptr, 0);
    else if (a == "--chase-set-start") o.chase_set_start = strtoul(next(), nullptr, 0);
    else if (a == "--chase-set") o.chase_set = strtoul(next(), nullptr, 0);
    else if (a == "--chase-slice") o.chase_slice = atoi(next());
    else usage();
  }
  if (o.threads == 0 || o.blocks == 0 || o.bytes < 4096 || o.iters == 0)
    usage();
  if (o.pattern != "random" && o.pattern != "linear" && o.pattern != "small" &&
      o.pattern != "mixed")
    usage();
  return o;
}

static std::string g_pattern = "random";

static uint32_t data_word(uint64_t i, uint64_t seed) {
  const uint32_t r = static_cast<uint32_t>(splitmix(i ^ (seed << 32)));
  if (g_pattern == "linear") return static_cast<uint32_t>(i * 3 + seed * 7);
  if (g_pattern == "small") return r & 0xFFu;
  if (g_pattern == "mixed" && ((i >> 3) & 1) == 0)
    return static_cast<uint32_t>(i * 3 + seed * 7);
  return r;
}

struct device_array {
  void *ptr = nullptr;
  size_t bytes = 0;
  explicit device_array(size_t b) : bytes(b) { CHECK(cudaMalloc(&ptr, b)); }
  ~device_array() { cudaFree(ptr); }
  template <typename T> T *as() const { return static_cast<T *>(ptr); }
};

template <typename T>
static void upload(device_array &d, const std::vector<T> &h) {
  CHECK(cudaMemcpy(d.ptr, h.data(), h.size() * sizeof(T),
                   cudaMemcpyHostToDevice));
}
template <typename T>
static std::vector<T> download(const device_array &d, size_t n) {
  std::vector<T> h(n);
  CHECK(cudaMemcpy(h.data(), d.ptr, n * sizeof(T), cudaMemcpyDeviceToHost));
  return h;
}

static int report(const options &o, bool pass, uint64_t checksum,
                  uint64_t checked, uint64_t errors) {
  printf("VM_PROBE_RESULT mode=%s status=%s checked=%" PRIu64 " errors=%" PRIu64
         " checksum=0x%016" PRIx64 " bytes=%zu stride=%u threads=%u blocks=%u "
         "iters=%u seed=%llu%s%s\n",
         o.mode.c_str(), pass ? "PASS" : "FAIL", checked, errors, checksum,
         o.bytes, o.stride, o.threads, o.blocks, o.iters, o.seed,
         o.pattern == "random" ? "" : " pattern=",
         o.pattern == "random" ? "" : o.pattern.c_str());
  return pass ? 0 : 1;
}

// Word indices for the gather-type modes.
static std::vector<uint64_t> make_indices(const options &o, size_t n,
                                          size_t words) {
  std::vector<uint64_t> idx(n);
  const size_t stride_words = std::max<size_t>(1, o.stride / 4);
  for (size_t i = 0; i < n; ++i) {
    if (o.mode == "stride") {
      // thread i -> word i*stride (+ its iteration), one page per thread
      idx[i] = (i * stride_words) % words;
    } else if (o.mode == "same_page") {
      idx[i] = (splitmix(i + o.seed) % 1024);  // all in the first 4 KiB
    } else {
      idx[i] = splitmix(i * 0x100000001B3ULL + o.seed) % words;
    }
  }
  return idx;
}

// --------------------------------------------------------------------- main --
// XOR set function of the published NVIDIA TLBs (TunneLs, CCS'23, Fig. 6-7):
// line i XORs VA bits start+i, start+i+lines, ... up to bit 46.
static unsigned xor_set(uint64_t va, unsigned lines, unsigned start) {
  unsigned set = 0;
  for (unsigned b = start; b <= 46; ++b)
    set ^= static_cast<unsigned>((va >> b) & 1u) << ((b - start) % lines);
  return set;
}
static unsigned xor_slice(uint64_t va) {  // XOR of VA[46:25] (Fig. 8)
  unsigned s = 0;
  for (unsigned b = 25; b <= 46; ++b) s ^= static_cast<unsigned>((va >> b) & 1u);
  return s;
}

static int run_chase(const options &o) {
  const int chains = static_cast<int>(o.chase_sms.size());
  if (chains == 0 || o.chase_regions == 0 || o.chase_pages == 0 ||
      o.chase_pages * o.chase_page_bytes > o.chase_region_bytes)
    usage();
  // A large allocation of which only the chain words are ever written.
  uint8_t *base = nullptr;
  CHECK(cudaMalloc(&base, o.bytes));
  const uint64_t va0 = reinterpret_cast<uint64_t>(base);
  const uint64_t first =
      ((va0 + o.chase_region_bytes - 1) / o.chase_region_bytes) *
          o.chase_region_bytes - va0;
  // Regions: consecutive, or those whose VA falls into the target XOR set
  // (and slice); chain j takes regions [j*K, (j+1)*K).
  std::vector<uint64_t> regions;
  const size_t need = static_cast<size_t>(chains) * o.chase_regions;
  for (uint64_t off = first; off + o.chase_region_bytes <= o.bytes &&
                             regions.size() < need;
       off += o.chase_region_bytes) {
    const uint64_t va = va0 + off;
    if (o.chase_set_lines &&
        xor_set(va, o.chase_set_lines, o.chase_set_start) != o.chase_set)
      continue;
    if (o.chase_slice >= 0 && static_cast<int>(xor_slice(va)) != o.chase_slice)
      continue;
    regions.push_back(off);
  }
  if (regions.size() < need) {
    fprintf(stderr, "chase: --bytes %zu holds only %zu of %zu regions\n",
            o.bytes, regions.size(), need);
    return 2;
  }
  // Chain order: page 0 of every region, then page 1 of every region, ...
  // (cyclic, so an LRU structure smaller than the chain misses every access).
  std::vector<uint64_t> h_starts(chains);
  std::vector<uint32_t> h_lens(chains);
  std::vector<unsigned long long> expect(chains, 0);
  for (int j = 0; j < chains; ++j) {
    std::vector<uint64_t> elems;
    for (unsigned p = 0; p < o.chase_pages; ++p)
      for (unsigned r = 0; r < o.chase_regions; ++r)
        elems.push_back(regions[static_cast<size_t>(j) * o.chase_regions + r] +
                        p * o.chase_page_bytes);
    for (size_t i = 0; i < elems.size(); ++i) {
      const uint64_t next = elems[(i + 1) % elems.size()];
      CHECK(cudaMemcpy(base + elems[i], &next, sizeof(next),
                       cudaMemcpyHostToDevice));
      expect[j] += static_cast<unsigned long long>(next) * o.iters;
    }
    h_starts[j] = elems[0];
    h_lens[j] = static_cast<uint32_t>(elems.size());
  }
  int *d_sms, *d_placed;
  uint64_t *d_starts;
  uint32_t *d_lens;
  unsigned long long *d_cycles, *d_sums;
  CHECK(cudaMalloc(&d_sms, chains * sizeof(int)));
  CHECK(cudaMalloc(&d_placed, chains * sizeof(int)));
  CHECK(cudaMalloc(&d_starts, chains * sizeof(uint64_t)));
  CHECK(cudaMalloc(&d_lens, chains * sizeof(uint32_t)));
  CHECK(cudaMalloc(&d_cycles, chains * sizeof(unsigned long long)));
  CHECK(cudaMalloc(&d_sums, chains * sizeof(unsigned long long)));
  CHECK(cudaMemcpy(d_sms, o.chase_sms.data(), chains * sizeof(int),
                   cudaMemcpyHostToDevice));
  std::vector<int> minus(chains, -1);
  CHECK(cudaMemcpy(d_placed, minus.data(), chains * sizeof(int),
                   cudaMemcpyHostToDevice));
  CHECK(cudaMemcpy(d_starts, h_starts.data(), chains * sizeof(uint64_t),
                   cudaMemcpyHostToDevice));
  CHECK(cudaMemcpy(d_lens, h_lens.data(), chains * sizeof(uint32_t),
                   cudaMemcpyHostToDevice));
  cudaDeviceProp prop;
  CHECK(cudaGetDeviceProperties(&prop, 0));
  k_chase<<<prop.multiProcessorCount, 1>>>(base, d_sms, chains, d_starts,
                                           d_lens, o.iters, d_placed, d_cycles,
                                           d_sums);
  CHECK(cudaGetLastError());
  CHECK(cudaDeviceSynchronize());
  std::vector<int> placed(chains);
  std::vector<unsigned long long> cycles(chains), sums(chains);
  CHECK(cudaMemcpy(placed.data(), d_placed, chains * sizeof(int),
                   cudaMemcpyDeviceToHost));
  CHECK(cudaMemcpy(cycles.data(), d_cycles, chains * sizeof(unsigned long long),
                   cudaMemcpyDeviceToHost));
  CHECK(cudaMemcpy(sums.data(), d_sums, chains * sizeof(unsigned long long),
                   cudaMemcpyDeviceToHost));
  uint64_t errors = 0, checksum = 0;
  for (int j = 0; j < chains; ++j) {
    if (placed[j] != o.chase_sms[j] || sums[j] != expect[j]) ++errors;
    checksum ^= sums[j] * (2 * static_cast<uint64_t>(j) + 1);
    printf("VM_PROBE_CHASE chain=%d sm=%d placed=%d accesses=%u rounds=%u "
           "last_round_cycles=%llu per_access=%.1f\n",
           j, o.chase_sms[j], placed[j], h_lens[j], o.iters, cycles[j],
           h_lens[j] ? static_cast<double>(cycles[j]) / h_lens[j] : 0.0);
  }
  cudaFree(d_sms);
  cudaFree(d_placed);
  cudaFree(d_starts);
  cudaFree(d_lens);
  cudaFree(d_cycles);
  cudaFree(d_sums);
  cudaFree(base);
  return report(o, errors == 0, checksum, static_cast<uint64_t>(chains), errors);
}

int main(int argc, char **argv) {
  const options o = parse(argc, argv);
  g_pattern = o.pattern;
  if (o.mode == "chase") return run_chase(o);
  const size_t words = o.bytes / 4;
  const size_t n = static_cast<size_t>(o.threads) * o.blocks;
  const dim3 grid(o.blocks), block(o.threads);
  uint64_t checksum = 0, checked = 0, errors = 0;

  std::vector<uint32_t> h_data(words);
  for (size_t i = 0; i < words; ++i) h_data[i] = data_word(i, o.seed);

  if (o.mode == "stream") {
    device_array a(o.bytes), b(o.bytes), c(o.bytes);
    std::vector<uint32_t> hb(words);
    for (size_t i = 0; i < words; ++i) hb[i] = data_word(i, o.seed + 1);
    upload(a, h_data);
    upload(b, hb);
    for (unsigned it = 0; it < o.iters; ++it)
      k_stream<<<grid, block>>>(a.as<uint32_t>(), b.as<uint32_t>(),
                                c.as<uint32_t>(), words);
    CHECK(cudaDeviceSynchronize());
    std::vector<uint32_t> hc = download<uint32_t>(c, words);
    for (size_t i = 0; i < words; ++i) {
      const uint32_t want = h_data[i] + hb[i];
      ++checked;
      if (hc[i] != want) ++errors;
      checksum = splitmix(checksum ^ hc[i]);
    }
    return report(o, errors == 0, checksum, checked, errors);
  }

  if (o.mode == "gather" || o.mode == "gather_cg" || o.mode == "gather_nc" ||
      o.mode == "stride" || o.mode == "same_page" || o.mode == "multi_kernel") {
    device_array data(o.bytes), out(n * 4), idx(n * 8);
    upload(data, h_data);
    const unsigned kernels = (o.mode == "multi_kernel") ? o.iters : 1;
    for (unsigned k = 0; k < kernels; ++k) {
      options ok = o;
      ok.seed = o.seed + k;  // a different random page set per launch
      std::vector<uint64_t> h_idx = make_indices(ok, n, words);
      upload(idx, h_idx);
      if (o.mode == "gather_cg")
        k_gather_cg<<<grid, block>>>(data.as<uint32_t>(), idx.as<uint64_t>(),
                                     out.as<uint32_t>(), n);
      else if (o.mode == "gather_nc")
        k_gather_nc<<<grid, block>>>(data.as<uint32_t>(), idx.as<uint64_t>(),
                                     out.as<uint32_t>(), n);
      else
        k_gather<<<grid, block>>>(data.as<uint32_t>(), idx.as<uint64_t>(),
                                  out.as<uint32_t>(), n);
      CHECK(cudaDeviceSynchronize());
      std::vector<uint32_t> h_out = download<uint32_t>(out, n);
      for (size_t i = 0; i < n; ++i) {
        ++checked;
        const uint32_t want = h_data[h_idx[i]] * (o.mode == "gather_nc" ? 2u : 1u);
        if (h_out[i] != want) ++errors;
        checksum = splitmix(checksum ^ h_out[i]);
      }
    }
    return report(o, errors == 0, checksum, checked, errors);
  }

  if (o.mode == "scatter") {
    device_array data(o.bytes), idx(n * 8);
    upload(data, h_data);
    // Distinct target words so the final value of every word is defined.
    std::vector<uint64_t> h_idx(n);
    const uint64_t words_per_slot = std::max<uint64_t>(1, words / n);
    for (size_t i = 0; i < n; ++i)
      h_idx[i] = (i * words_per_slot +
                  splitmix(i + o.seed) % words_per_slot) % words;
    upload(idx, h_idx);
    k_scatter<<<grid, block>>>(data.as<uint32_t>(), idx.as<uint64_t>(), n);
    CHECK(cudaDeviceSynchronize());
    std::vector<uint32_t> h_out = download<uint32_t>(data, words);
    std::vector<uint32_t> expect = h_data;
    for (size_t i = 0; i < n; ++i)
      expect[h_idx[i]] = static_cast<uint32_t>(i * 2654435761u + 7u);
    for (size_t i = 0; i < words; ++i) {
      ++checked;
      if (h_out[i] != expect[i]) ++errors;
      checksum = splitmix(checksum ^ h_out[i]);
    }
    return report(o, errors == 0, checksum, checked, errors);
  }

  if (o.mode == "atomic") {
    device_array counters(o.bytes), idx(n * 8), old_out(n * 4);
    std::vector<uint32_t> zeros(words, 0);
    upload(counters, zeros);
    // Four threads (in different warps and SMs) per target so atomics to the
    // same word and page coincide; targets are --stride bytes apart.  Run it
    // with the L2 request coalescer off (-gpgpu_lrc_enabled 0): the
    // unmodified simulator's LRC merges same-sector atomics from different
    // SMs and executes only one of them (reproduced without address
    // translation; docs/address_translation/validation.md).
    const size_t targets = std::max<size_t>(1, n / 4);
    const size_t stride_words = std::max<size_t>(1, o.stride / 4);
    std::vector<uint64_t> h_idx(n);
    for (size_t i = 0; i < n; ++i)
      h_idx[i] = ((i % targets) * stride_words) % words;
    upload(idx, h_idx);
    std::vector<uint32_t> expect(words, 0);
    for (unsigned it = 0; it < o.iters; ++it) {
      k_atomic<<<grid, block>>>(counters.as<uint32_t>(), idx.as<uint64_t>(),
                                old_out.as<uint32_t>(), n);
      CHECK(cudaDeviceSynchronize());
      // Every returned old value of a target must be distinct and lie in
      // [value before the launch, value after the launch).
      std::vector<uint32_t> h_old = download<uint32_t>(old_out, n);
      std::vector<std::vector<uint32_t>> seen(words);
      std::vector<uint32_t> before = expect;
      for (size_t i = 0; i < n; ++i) ++expect[h_idx[i]];
      std::vector<uint64_t> touched;
      for (size_t i = 0; i < n; ++i) {
        const uint64_t w = h_idx[i];
        if (seen[w].empty()) touched.push_back(w);
        seen[w].push_back(h_old[i]);
      }
      for (uint64_t w : touched) {
        std::vector<uint32_t> v = seen[w];
        std::sort(v.begin(), v.end());
        for (size_t k = 0; k < v.size(); ++k) {
          ++checked;
          if (v[k] != before[w] + k) ++errors;
        }
      }
    }
    std::vector<uint32_t> h_out = download<uint32_t>(counters, words);
    for (size_t i = 0; i < words; ++i) {
      ++checked;
      if (h_out[i] != expect[i]) ++errors;
      checksum = splitmix(checksum ^ h_out[i]);
    }
    return report(o, errors == 0, checksum, checked, errors);
  }

  if (o.mode == "boundary") {
    device_array data(o.bytes), out(n * 4), pos(n * 8);
    const std::vector<uint8_t> h_bytes(
        reinterpret_cast<const uint8_t *>(h_data.data()),
        reinterpret_cast<const uint8_t *>(h_data.data()) + o.bytes);
    upload(data, h_bytes);
    // Boundaries every 4 KiB (a multiple of every supported page size's
    // boundary set is covered by sweeping 4 KiB steps across 2 MiB).
    std::vector<uint64_t> h_pos(n);
    const uint64_t boundaries = o.bytes / 4096 - 1;
    for (size_t i = 0; i < n; ++i) {
      const uint64_t b = 1 + (i / 8) % boundaries;
      h_pos[i] = b * 4096 + (i % 8) - 4;
    }
    upload(pos, h_pos);
    k_boundary<<<grid, block>>>(data.as<uint8_t>(), pos.as<uint64_t>(),
                                out.as<uint32_t>(), n);
    CHECK(cudaDeviceSynchronize());
    std::vector<uint32_t> h_out = download<uint32_t>(out, n);
    for (size_t i = 0; i < n; ++i) {
      ++checked;
      if (h_out[i] != h_bytes[h_pos[i]]) ++errors;
      checksum = splitmix(checksum ^ h_out[i]);
    }
    return report(o, errors == 0, checksum, checked, errors);
  }

  if (o.mode == "local") {
    device_array seed(n * 4), out(n * 4);
    std::vector<uint32_t> h_seed(n);
    for (size_t i = 0; i < n; ++i) h_seed[i] = data_word(i, o.seed);
    upload(seed, h_seed);
    const unsigned rounds = 32 * o.iters;
    k_local<<<grid, block>>>(seed.as<uint32_t>(), out.as<uint32_t>(), n,
                             rounds);
    CHECK(cudaDeviceSynchronize());
    std::vector<uint32_t> h_out = download<uint32_t>(out, n);
    for (size_t i = 0; i < n; ++i) {
      uint32_t buf[64];
      const uint32_t x = h_seed[i];
      for (unsigned k = 0; k < 64; ++k) buf[k] = x + k;
      uint32_t acc = 0;
      for (unsigned r = 0; r < rounds; ++r) {
        const unsigned j = (x + r * 13u) & 63u;
        acc += buf[j];
        buf[(j * 7u) & 63u] = acc;
      }
      ++checked;
      if (h_out[i] != acc) ++errors;
      checksum = splitmix(checksum ^ h_out[i]);
    }
    return report(o, errors == 0, checksum, checked, errors);
  }

  if (o.mode == "mixed") {
    // gather + scatter to a disjoint half + atomics, three kernels.
    device_array data(o.bytes), out(n * 4), idx(n * 8), cnt(4096 * 4);
    upload(data, h_data);
    const size_t half = words / 2;
    std::vector<uint64_t> h_idx(n);
    for (size_t i = 0; i < n; ++i) h_idx[i] = splitmix(i + o.seed) % half;
    upload(idx, h_idx);
    k_gather<<<grid, block>>>(data.as<uint32_t>(), idx.as<uint64_t>(),
                              out.as<uint32_t>(), n);
    std::vector<uint64_t> h_sidx(n);
    const uint64_t slots = std::max<uint64_t>(1, half / n);
    for (size_t i = 0; i < n; ++i) h_sidx[i] = half + (i * slots) % half;
    device_array sidx(n * 8);
    upload(sidx, h_sidx);
    k_scatter<<<grid, block>>>(data.as<uint32_t>(), sidx.as<uint64_t>(), n);
    std::vector<uint32_t> zeros(4096, 0);
    upload(cnt, zeros);
    std::vector<uint64_t> h_aidx(n);
    for (size_t i = 0; i < n; ++i) h_aidx[i] = (i * 97) % 4096;
    device_array aidx(n * 8), aold(n * 4);
    upload(aidx, h_aidx);
    k_atomic<<<grid, block>>>(cnt.as<uint32_t>(), aidx.as<uint64_t>(),
                              aold.as<uint32_t>(), n);
    CHECK(cudaDeviceSynchronize());
    std::vector<uint32_t> h_out = download<uint32_t>(out, n);
    for (size_t i = 0; i < n; ++i) {
      ++checked;
      if (h_out[i] != h_data[h_idx[i]]) ++errors;
      checksum = splitmix(checksum ^ h_out[i]);
    }
    std::vector<uint32_t> h_d = download<uint32_t>(data, words);
    std::vector<uint32_t> expect = h_data;
    for (size_t i = 0; i < n; ++i)
      expect[h_sidx[i]] = static_cast<uint32_t>(i * 2654435761u + 7u);
    for (size_t i = half; i < words; ++i) {
      ++checked;
      if (h_d[i] != expect[i]) ++errors;
      checksum = splitmix(checksum ^ h_d[i]);
    }
    const uint64_t errors_before_atomics = errors;
    std::vector<uint32_t> h_c = download<uint32_t>(cnt, 4096);
    std::vector<uint32_t> ec(4096, 0);
    for (size_t i = 0; i < n; ++i) ++ec[h_aidx[i]];
    for (size_t i = 0; i < 4096; ++i) {
      ++checked;
      if (h_c[i] != ec[i]) ++errors;
      checksum = splitmix(checksum ^ h_c[i]);
    }
    printf("VM_PROBE_DETAIL mode=mixed load_store_errors=%" PRIu64
           " atomic_errors=%" PRIu64 "\n",
           errors_before_atomics, errors - errors_before_atomics);
    return report(o, errors == 0, checksum, checked, errors);
  }

  usage();
  return 1;
}
