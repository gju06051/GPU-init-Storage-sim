// BaM ports of the benchmark workloads (benchmarks/0X_*): one source, two backends.
//
//   -DBW_BACKEND_UBENCH  real GPU: BaM's device code (staged by gpu_ubench) against
//                        gpu_ubench's GPU-resident emulated SSD.
//   -DBW_BACKEND_GIDS    GIDS simulator: the same BaM API through the bam_compat shim.
//   -DBW_BACKEND_SIMDEV  GIDS simulator running BaM's own device code (as BW_BACKEND_UBENCH, the
//                        emulator's host side) against the simulator's NVMe device
//                        (AccelSim2-GIDS/gids/include/gids/nvme_sim_abi.h; gpu_emulator/src/sim_device.cu
//                        registers each Controller), with the GIDS backend's argument parsing.
//
// Inputs come from a bundle directory written by benchmarks/bam/bundle.py:
// params.txt (key=value), image.bin (the SSD image: storage-backed arrays at
// page-aligned offsets) and in_<name>.bin (device-resident inputs). Outputs go
// to --out as pass<p>_<name>.bin plus record.json; bundle.py checks them.
//
// --mode=bam reads storage-backed arrays through BaM (array_d_t, read-only
// seq_read); --mode=direct copies them into plain device memory first and runs
// the same kernels (the native control).
#if defined(BW_BACKEND_UBENCH)
#include "page_cache.h"
#include "provenance.h"
#include "emu_cli.h"
#include "ub_profile.h"
#define BW_CHECK UB_CHECK
#elif defined(BW_BACKEND_GIDS) || defined(BW_BACKEND_SIMDEV)
#include <buffer.h>
#include <ctrl.h>
#include <page_cache.h>
#include <util.h>
#define BW_CHECK(call)                                                                                     \
    do {                                                                                                   \
        cudaError_t bw_err_ = (call);                                                                      \
        if (bw_err_ != cudaSuccess) {                                                                      \
            std::fprintf(stderr, "%s:%d: %s: %s\n", __FILE__, __LINE__, #call, cudaGetErrorString(bw_err_)); \
            std::exit(2);                                                                                  \
        }                                                                                                  \
    } while (0)
#else
#error "define BW_BACKEND_UBENCH, BW_BACKEND_GIDS or BW_BACKEND_SIMDEV"
#endif
// BaM's own device code and the emulator's host side (Controller, SsdConfig): real GPU or the simulator's device
#if defined(BW_BACKEND_UBENCH) || defined(BW_BACKEND_SIMDEV)
#define BW_REAL_BAM 1
#endif
#define BW_HAVE_BAM 1
#include "bam_workloads.cuh"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <map>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using bw::Bam;
using bw::Direct;

#if defined(BW_BACKEND_UBENCH)
constexpr const char* kBackend = "ubench";
#elif defined(BW_BACKEND_SIMDEV)
constexpr const char* kBackend = "simdev";
#else
constexpr const char* kBackend = "gids";
#endif

// ------------------------------------------------------------------ options
struct KeyValues {
    std::map<std::string, std::string> kv;
    std::string at(const std::string& k) const {
        auto it = kv.find(k);
        if (it == kv.end()) throw std::runtime_error("missing key " + k);
        return it->second;
    }
    uint64_t u64(const std::string& k) const { return std::stoull(at(k), nullptr, 0); }
    // an optional bound: the 2026-10-14 input tiers give output and table sizes the CPU reference knows, where
    // the fixture's buffers took the worst case of n_rows (GiBs at those tiers)
    uint64_t u64(const std::string& k, uint64_t def) const { return kv.count(k) ? u64(k) : def; }
    std::string str(const std::string& k, const std::string& def) const { return kv.count(k) ? at(k) : def; }
    std::vector<uint64_t> list(const std::string& k) const {
        std::vector<uint64_t> out;
        std::stringstream ss(at(k));
        for (std::string item; std::getline(ss, item, ',');) out.push_back(std::stoull(item));
        return out;
    }
};

KeyValues read_params(const std::string& path) {
    KeyValues p;
    std::ifstream f(path);
    if (!f) throw std::runtime_error("cannot open " + path);
    for (std::string line; std::getline(f, line);) {
        if (line.empty() || line[0] == '#') continue;
        const size_t eq = line.find('=');
        if (eq == std::string::npos) throw std::runtime_error("bad params line: " + line);
        p.kv[line.substr(0, eq)] = line.substr(eq + 1);
    }
    return p;
}

struct Options {
    std::string bundle, out, mode = "bam";
    uint64_t passes = 2, page = 4096, cache = 64ull << 20, queues = 16, qdepth = 1024, ctrls = 1;
    uint64_t block = 128, blocks_per_sm = 4;
    uint64_t grid_sms = 0;  // SMs the grid cap counts (0: the workload's SMs)
    double timeout = 300;
    // passes whose outputs are written (outside the timed region): "all", or a comma list of pass numbers
    // where "last" is the last pass (the 2026-10-14 input tiers write GiBs a pass)
    std::string save_passes = "all";
#if defined(BW_PAGE_TRACE)
    // page-reference trace (bam/working_set_20261026.md): comma lists, one entry per sample (at most
    // bw::kTraceSamples): sample s keeps R = 2^-trace_bits[s] of the units of 2^trace_unit[s] pages; at most
    // trace_cap records a pass
    std::string trace_bits = "0", trace_unit = "0";
    uint64_t trace_cap = 1ull << 27;
#endif
};
#if defined(BW_PAGE_TRACE) && !defined(BW_BACKEND_UBENCH)
#error "BW_PAGE_TRACE needs the real BaM backend (BW_BACKEND_UBENCH)"
#endif
#if defined(BW_PAGE_TRACE) && !defined(BW_PAGE_TRACE_HOOK)
#error "BW_PAGE_TRACE needs BaM's hook: stage bam_emu/patches/experiments/page_trace.patch (UBENCH_BAM_PATCHES)"
#endif

bool saves_pass(const Options& o, uint64_t p) {
    if (o.save_passes == "all") return true;
    std::stringstream ss(o.save_passes);
    std::string t;
    while (std::getline(ss, t, ',')) {
        if (t == "last" ? p + 1 == o.passes : (!t.empty() && std::stoull(t) == p)) return true;
    }
    return false;
}

// ------------------------------------------------------------------ host I/O
std::vector<char> read_file(const std::string& path, uint64_t offset, uint64_t bytes) {
    std::ifstream f(path, std::ios::binary);
    if (!f) throw std::runtime_error("cannot open " + path);
    f.seekg(0, std::ios::end);
    const uint64_t size = (uint64_t)f.tellg();
    if (offset + bytes > size) throw std::runtime_error(path + ": short file for requested range");
    std::vector<char> buf(bytes);
    f.seekg((std::streamoff)offset);
    f.read(buf.data(), (std::streamsize)bytes);
    return buf;
}

void write_file(const std::string& path, const void* data, uint64_t bytes) {
    std::ofstream f(path, std::ios::binary | std::ios::trunc);
    f.write(static_cast<const char*>(data), (std::streamsize)bytes);
    if (!f) throw std::runtime_error("cannot write " + path);
}

template <class T>
T* dalloc(uint64_t n) {
    T* p = nullptr;
    BW_CHECK(cudaMalloc(&p, std::max<uint64_t>(n, 1) * sizeof(T)));
    return p;
}

template <class T>
T* upload_input(const std::string& bundle, const std::string& name, uint64_t n) {
    const std::vector<char> host = read_file(bundle + "/in_" + name + ".bin", 0, n * sizeof(T));
    T* d = dalloc<T>(n);
    BW_CHECK(cudaMemcpy(d, host.data(), n * sizeof(T), cudaMemcpyHostToDevice));
    return d;
}

template <class T>
std::vector<T> download(const T* d, uint64_t n) {
    std::vector<T> h(n);
    if (n) BW_CHECK(cudaMemcpy(h.data(), d, n * sizeof(T), cudaMemcpyDeviceToHost));
    return h;
}

uint64_t download_count(const uint64_t* d) { return download(d, 1)[0]; }

// ------------------------------------------------------------- storage arrays
// One BaM range + array per storage-backed array, each at its own page-aligned
// offset of the image (GIDS registers every range at a distinct offset).
template <class T>
struct StorageArray {
    uint64_t offset = 0, count = 0;
    range_t<T>* range = nullptr;
    array_t<T>* array = nullptr;
    T* direct = nullptr;
};

struct Storage {
    bool bam = true;
    uint64_t page = 4096;
    page_cache_t* cache = nullptr;
    std::vector<Controller*> ctrls;
    std::map<std::string, StorageArray<float>> f32;
    std::map<std::string, StorageArray<int64_t>> i64;
    std::map<std::string, StorageArray<uint32_t>> u32;
    std::map<std::string, StorageArray<uint64_t>> u64;
    std::map<std::string, StorageArray<double>> f64;
    std::map<std::string, StorageArray<uint8_t>> u8;

    template <class T>
    std::map<std::string, StorageArray<T>>& table() {
        if constexpr (std::is_same_v<T, float>) return f32;
        else if constexpr (std::is_same_v<T, int64_t>) return i64;
        else if constexpr (std::is_same_v<T, uint32_t>) return u32;
        else if constexpr (std::is_same_v<T, uint64_t>) return u64;
        else if constexpr (std::is_same_v<T, double>) return f64;
        else return u8;
    }

    template <class T>
    void add(const KeyValues& p, const std::string& bundle, const std::string& name, int device) {
        StorageArray<T> a;
        a.offset = p.u64("storage." + name + ".offset");
        a.count = p.u64("storage." + name + ".count");
        if (a.offset % page) throw std::runtime_error(name + ": storage offset is not page aligned");
        if (bam) {
            const uint64_t pages = (a.count * sizeof(T) + page - 1) / page;
            a.range = new range_t<T>((uint64_t)0, a.count, a.offset / page, pages, (uint64_t)0, page, cache, device);
            std::vector<range_t<T>*> ranges(1, a.range);
            a.array = new array_t<T>(a.count, a.offset, ranges, device);
        } else {
            const std::vector<char> host = read_file(bundle + "/image.bin", a.offset, a.count * sizeof(T));
            a.direct = dalloc<T>(a.count);
            BW_CHECK(cudaMemcpy(a.direct, host.data(), a.count * sizeof(T), cudaMemcpyHostToDevice));
        }
        table<T>()[name] = a;
    }

    template <class T>
    const StorageArray<T>& get(const std::string& name) {
        auto& t = table<T>();
        auto it = t.find(name);
        if (it == t.end()) throw std::runtime_error("storage array not declared: " + name);
        return it->second;
    }
};

template <bool kBam, class T>
auto accessor(Storage& s, const std::string& name) {
    const StorageArray<T>& a = s.get<T>(name);
    if constexpr (kBam) return Bam<T>{a.array->d_array_ptr};
    else return Direct<T>{a.direct};
}

// ------------------------------------------------------------- launch shapes
struct Launch {
    uint32_t block = 128, max_blocks = 1;
    cudaStream_t stream = 0;
    uint32_t grid_threads(uint64_t threads) const {
        return (uint32_t)std::max<uint64_t>(1, std::min<uint64_t>((threads + block - 1) / block, max_blocks));
    }
    uint32_t grid_warps(uint64_t warps) const { return grid_threads(warps * 32); }
};

void check_launch() { BW_CHECK(cudaGetLastError()); }

// Waits for `e`; on the real GPU with a timeout because the emulator kernel
// keeps the device busy (a stuck BaM pass must not hang the process).
bool wait_for(cudaEvent_t e, double timeout_s) {
#if defined(BW_BACKEND_UBENCH)
    return ub::wait_event(e, timeout_s);
#else
    (void)e, (void)timeout_s;
    BW_CHECK(cudaDeviceSynchronize());
    return true;
#endif
}

// Iterative workloads (BFS, components, DBSCAN) read a device flag between
// launches: drain the work stream first (a non-blocking stream, so a plain
// cudaMemcpy would not wait for it). An iteration may take as long as a pass
// (--timeout; a BFS level of the 32 GiB input tier at SSD x1 takes over 300 s).
double g_sync_timeout_s = 300;

void sync_stream(const Launch& L) {
    cudaEvent_t e;
    BW_CHECK(cudaEventCreate(&e));
    BW_CHECK(cudaEventRecord(e, L.stream));
    if (!wait_for(e, g_sync_timeout_s)) {
        std::fprintf(stderr, "bam_workloads: iteration did not finish within %.0f s\n", g_sync_timeout_s);
        std::fflush(nullptr);
        std::_Exit(3);
    }
    BW_CHECK(cudaEventDestroy(e));
}

struct Outputs {
    std::string dir;
    uint64_t pass = 0;
    std::vector<std::string> names;
    std::string path(const std::string& name) {
        if (std::find(names.begin(), names.end(), name) == names.end()) names.push_back(name);  // first saved pass
        return dir + "/pass" + std::to_string(pass) + "_" + name + ".bin";
    }
    template <class T>
    void save(const std::string& name, const std::vector<T>& v) {
        write_file(path(name), v.data(), v.size() * sizeof(T));
    }
    // A device array, copied out in pieces (the scaled input tiers write GiBs a pass): the bytes save() writes.
    template <class T>
    void save_dev(const std::string& name, const T* d, uint64_t n) { save_dev_cols(name, d, 1, n, n); }
    // cols columns of n elements each, column c at d + c * stride, written one after another.
    template <class T>
    void save_dev_cols(const std::string& name, const T* d, uint64_t cols, uint64_t stride, uint64_t n) {
        std::ofstream f(path(name), std::ios::binary | std::ios::trunc);
        std::vector<T> buf(std::max<uint64_t>(1, std::min<uint64_t>(n, (64ull << 20) / sizeof(T))));
        for (uint64_t c = 0; c < cols; c++)
            for (uint64_t i = 0; i < n; i += buf.size()) {
                const uint64_t m = std::min<uint64_t>(buf.size(), n - i);
                BW_CHECK(cudaMemcpy(buf.data(), d + c * stride + i, m * sizeof(T), cudaMemcpyDeviceToHost));
                f.write(reinterpret_cast<const char*>(buf.data()), (std::streamsize)(m * sizeof(T)));
            }
        if (!f) throw std::runtime_error("cannot write output " + name);
    }
};

// Compaction tiles: the fixture's buffers take a bound for any block size (n / kTileItems), GiBs at the scaled
// input tiers, where the bound uses the launch's block (set in run() when the bundle names a tier).
uint64_t g_tile_block = 1;
uint64_t tile_bound(uint64_t n) { return n / (bw::kTileItems * g_tile_block) + 1; }

// Stream compaction over host-known n rows: tile counts, serial scan, scatter.
template <class Flag, class Emit>
void compact(const Launch& L, Flag flag, uint64_t n, uint32_t* tile_counts, uint64_t* tile_offsets, uint64_t* d_tiles,
             uint64_t* total, Emit emit) {
    const uint64_t tile = (uint64_t)L.block * bw::kTileItems, tiles = (n + tile - 1) / tile;
    const uint32_t grid = (uint32_t)std::max<uint64_t>(1, std::min<uint64_t>(tiles, L.max_blocks));
    bw::compact_count<<<grid, L.block, 0, L.stream>>>(flag, n, tile_counts);
    bw::set_u64<<<1, 1, 0, L.stream>>>(d_tiles, tiles);
    bw::exclusive_scan_serial<<<1, 1, 0, L.stream>>>(tile_counts, d_tiles, tile_offsets, total);
    bw::compact_scatter<<<grid, L.block, 0, L.stream>>>(flag, n, tile_offsets, emit);
    check_launch();
}

// ------------------------------------------------------------------ workloads
struct Workload {
    virtual ~Workload() = default;
    virtual void declare(Storage& s, const KeyValues& p, const std::string& bundle, int device) = 0;
    virtual void setup(const KeyValues& p, const std::string& bundle) = 0;
    virtual void run(Storage& s, const Launch& L, bool bam) = 0;
    virtual void save(Outputs& o) = 0;
};

// warp_l2 keeps a row in kQRegs registers per lane.
uint64_t checked_dim(const KeyValues& p) {
    const uint64_t dim = p.u64("dim");
    if (dim == 0 || dim > (uint64_t)bw::kMaxDim) throw std::runtime_error("dim must be in 1.." + std::to_string(bw::kMaxDim));
    return dim;
}

#define BW_DISPATCH(s, L, bam) \
    if (bam) pass<true>(s, L); \
    else pass<false>(s, L)

struct Refine : Workload {
    uint64_t n_rows, dim, nq, nc, k;
    float *queries, *dist, *out_d;
    int64_t *cands, *out_ids;
    void declare(Storage& s, const KeyValues& p, const std::string& b, int dev) override {
        s.add<float>(p, b, "vectors", dev);
    }
    void setup(const KeyValues& p, const std::string& b) override {
        n_rows = p.u64("n_rows"), dim = checked_dim(p), nq = p.u64("n_queries"), nc = p.u64("n_cand"), k = p.u64("k");
        queries = upload_input<float>(b, "queries", nq * dim);
        cands = upload_input<int64_t>(b, "candidates", nq * nc);
        dist = dalloc<float>(nq * nc), out_d = dalloc<float>(nq * k), out_ids = dalloc<int64_t>(nq * k);
    }
    template <bool kBam>
    void pass(Storage& s, const Launch& L) {
        bw::refine_distances<<<L.grid_warps(nq * nc), L.block, 0, L.stream>>>(
            accessor<kBam, float>(s, "vectors"), queries, cands, nq, nc, dim, dist);
        bw::refine_select<<<L.grid_warps(nq), L.block, 0, L.stream>>>(dist, cands, nq, nc, k, out_d, out_ids);
        check_launch();
    }
    void run(Storage& s, const Launch& L, bool bam) override { BW_DISPATCH(s, L, bam); }
    void save(Outputs& o) override {
        o.save_dev("ids", out_ids, nq * k);
        o.save_dev("distances", out_d, nq * k);
    }
};

struct IvfFlat : Workload {
    uint64_t n_lists, n_probes, dim, nq, k, veclen, padded_rows, stride;
    float *queries, *centers, *center_dist, *cand_dist, *out_d;
    int64_t *list_offsets, *out_ids;
    uint32_t *list_sizes, *probes;
    uint64_t *probe_base, *query_rows, *item_start, *cand_pos, *out_pos;
    void declare(Storage& s, const KeyValues& p, const std::string& b, int dev) override {
        s.add<float>(p, b, "list_data", dev);
        s.add<int64_t>(p, b, "list_indices", dev);
    }
    void setup(const KeyValues& p, const std::string& b) override {
        n_lists = p.u64("n_lists"), n_probes = p.u64("n_probes"), dim = checked_dim(p), nq = p.u64("n_queries");
        k = p.u64("k"), veclen = p.u64("veclen"), padded_rows = p.u64("padded_rows"), stride = p.u64("buffer_stride");
        if (dim % veclen) throw std::runtime_error("dim must be a multiple of veclen");
        queries = upload_input<float>(b, "queries", nq * dim);
        centers = upload_input<float>(b, "centers", n_lists * dim);
        list_offsets = upload_input<int64_t>(b, "list_offsets", n_lists + 1);
        list_sizes = upload_input<uint32_t>(b, "list_sizes", n_lists);
        center_dist = dalloc<float>(nq * n_lists), probes = dalloc<uint32_t>(nq * n_probes);
        probe_base = dalloc<uint64_t>(nq * n_probes), query_rows = dalloc<uint64_t>(nq);
        item_start = dalloc<uint64_t>(nq * n_probes + 1);
        cand_dist = dalloc<float>(nq * stride), cand_pos = dalloc<uint64_t>(nq * stride);
        out_d = dalloc<float>(nq * k), out_pos = dalloc<uint64_t>(nq * k), out_ids = dalloc<int64_t>(nq * k);
    }
    template <bool kBam>
    void pass(Storage& s, const Launch& L) {
        bw::ivf_coarse<<<L.grid_warps(nq), L.block, 0, L.stream>>>(queries, centers, list_offsets, nq, n_lists,
                                                                     n_probes, dim, center_dist, probes, probe_base,
                                                                     query_rows);
        bw::ivf_items<<<1, 1, 0, L.stream>>>(probes, list_offsets, nq * n_probes, item_start);
        const size_t smem = (L.block / 32) * dim * sizeof(float);
        bw::ivf_scan<<<L.grid_warps(nq * stride / 32), L.block, smem, L.stream>>>(
            accessor<kBam, float>(s, "list_data"), queries, list_offsets, list_sizes, probes, probe_base, item_start,
            nq * n_probes, n_probes, dim, veclen, stride, cand_dist, cand_pos);
        bw::ivf_select<<<L.grid_warps(nq), L.block, 0, L.stream>>>(accessor<kBam, int64_t>(s, "list_indices"),
                                                                     cand_dist, cand_pos, query_rows, nq, stride,
                                                                     padded_rows, k, out_d, out_pos, out_ids);
        check_launch();
    }
    void run(Storage& s, const Launch& L, bool bam) override { BW_DISPATCH(s, L, bam); }
    void save(Outputs& o) override {
        o.save_dev("ids", out_ids, nq * k);
        o.save_dev("distances", out_d, nq * k);
        o.save_dev("probes", probes, nq * n_probes);
        o.save_dev("query_rows", query_rows, nq);
    }
};

struct GraphSearch : Workload {
    uint64_t n_rows, dim, degree, nq, k, itopk, n_seeds, max_it, salt;
    float *queries, *out_d, *cand_d;
    int64_t* out_ids;
    uint32_t *visited, *cand_id, *cand_ex;
    bw::SearchStats* stats;
    void declare(Storage& s, const KeyValues& p, const std::string& b, int dev) override {
        s.add<float>(p, b, "vectors", dev);
        s.add<uint32_t>(p, b, "graph", dev);
    }
    void setup(const KeyValues& p, const std::string& b) override {
        n_rows = p.u64("n_rows"), dim = checked_dim(p), degree = p.u64("degree"), nq = p.u64("n_queries");
        k = p.u64("k"), itopk = p.u64("itopk"), n_seeds = p.u64("n_seeds"), max_it = p.u64("max_iterations");
        salt = p.u64("salt");
        if (k > 32 || k > itopk || itopk > bw::kMaxItopk) throw std::runtime_error("need k <= 32, k <= itopk <= 128");
        queries = upload_input<float>(b, "queries", nq * dim);
        out_d = dalloc<float>(nq * k), out_ids = dalloc<int64_t>(nq * k);
        visited = dalloc<uint32_t>(nq * ((n_rows + 31) / 32));
        cand_d = dalloc<float>(nq * itopk), cand_id = dalloc<uint32_t>(nq * itopk), cand_ex = dalloc<uint32_t>(nq * itopk);
        stats = dalloc<bw::SearchStats>(nq);
    }
    template <bool kBam>
    void pass(Storage& s, const Launch& L) {
        BW_CHECK(cudaMemsetAsync(visited, 0, nq * ((n_rows + 31) / 32) * sizeof(uint32_t), L.stream));
        bw::graph_search<<<L.grid_warps(nq), L.block, 0, L.stream>>>(
            accessor<kBam, float>(s, "vectors"), accessor<kBam, uint32_t>(s, "graph"), queries, nq, n_rows, dim,
            degree, itopk, n_seeds, max_it, salt, k, visited, cand_d, cand_id, cand_ex, out_d, out_ids, stats);
        check_launch();
    }
    void run(Storage& s, const Launch& L, bool bam) override { BW_DISPATCH(s, L, bam); }
    void save(Outputs& o) override {
        o.save_dev("ids", out_ids, nq * k);
        o.save_dev("distances", out_d, nq * k);
        o.save_dev("stats", reinterpret_cast<uint32_t*>(stats), nq * 2);
    }
};

struct FilterGather : Workload {
    uint64_t n_rows, n_cols, tiles, max_sel;
    int32_t threshold;
    int32_t* pred;
    uint32_t* tile_counts;
    uint64_t *tile_offsets, *d_tiles, *n_sel;
    int64_t *sel, *out;
    void declare(Storage& s, const KeyValues& p, const std::string& b, int dev) override {
        s.add<int64_t>(p, b, "payload", dev);
    }
    void setup(const KeyValues& p, const std::string& b) override {
        n_rows = p.u64("n_rows"), n_cols = p.u64("n_cols"), threshold = (int32_t)p.u64("threshold");
        pred = upload_input<int32_t>(b, "predicate", n_rows);
        tiles = tile_bound(n_rows);  // upper bound for the block size
        tile_counts = dalloc<uint32_t>(tiles), tile_offsets = dalloc<uint64_t>(tiles);
        d_tiles = dalloc<uint64_t>(1), n_sel = dalloc<uint64_t>(1);
        max_sel = p.u64("max_selected", n_rows);  // the rows the predicate keeps, when the bundle knows them
        sel = dalloc<int64_t>(max_sel), out = dalloc<int64_t>(max_sel * n_cols);
    }
    template <bool kBam>
    void pass(Storage& s, const Launch& L) {
        compact(L, bw::LessThan{pred, threshold}, n_rows, tile_counts, tile_offsets, d_tiles, n_sel,
                bw::EmitIndex{sel});
        bw::gather_columns<<<L.grid_threads(n_rows * n_cols), L.block, 0, L.stream>>>(
            accessor<kBam, int64_t>(s, "payload"), n_rows, n_cols, sel, n_sel, out);
        check_launch();
    }
    void run(Storage& s, const Launch& L, bool bam) override { BW_DISPATCH(s, L, bam); }
    void save(Outputs& o) override {
        const uint64_t n = download_count(n_sel);
        o.save_dev("selected", sel, n);
        o.save_dev("columns", out, n * n_cols);
    }
};

struct JoinGather : Workload {
    uint64_t n_fact, n_dim, n_cols, slots, tiles, max_out;
    int64_t *dim_keys, *dim_values, *slot_keys, *slot_rows, *keys, *match, *rows, *out;
    uint32_t* tile_counts;
    uint64_t *tile_offsets, *d_tiles, *n_out;
    void declare(Storage& s, const KeyValues& p, const std::string& b, int dev) override {
        s.add<int64_t>(p, b, "fact_keys", dev);
        s.add<int64_t>(p, b, "payload", dev);
    }
    void setup(const KeyValues& p, const std::string& b) override {
        n_fact = p.u64("n_fact"), n_dim = p.u64("n_dim"), n_cols = p.u64("n_cols");
        slots = 1;
        while (slots < 2 * n_dim) slots <<= 1;
        dim_keys = upload_input<int64_t>(b, "dim_keys", n_dim);
        dim_values = upload_input<int64_t>(b, "dim_values", n_dim);
        slot_keys = dalloc<int64_t>(slots), slot_rows = dalloc<int64_t>(slots);
        max_out = p.u64("max_out", n_fact);  // the joined rows, when the bundle knows them
        keys = dalloc<int64_t>(n_fact), match = dalloc<int64_t>(n_fact), rows = dalloc<int64_t>(max_out);
        tiles = tile_bound(n_fact);
        tile_counts = dalloc<uint32_t>(tiles), tile_offsets = dalloc<uint64_t>(tiles);
        d_tiles = dalloc<uint64_t>(1), n_out = dalloc<uint64_t>(1);
        out = dalloc<int64_t>(max_out * (n_cols + 3));
    }
    template <bool kBam>
    void pass(Storage& s, const Launch& L) {
        bw::fill_i64<<<L.grid_threads(slots), L.block, 0, L.stream>>>(slot_keys, slots, INT64_MIN);
        bw::hash_build<<<L.grid_threads(n_dim), L.block, 0, L.stream>>>(dim_keys, n_dim, slot_keys, slot_rows,
                                                                         slots - 1);
        bw::hash_probe<<<L.grid_threads(n_fact), L.block, 0, L.stream>>>(accessor<kBam, int64_t>(s, "fact_keys"),
                                                                          n_fact, slot_keys, slot_rows, slots - 1,
                                                                          keys, match);
        compact(L, bw::Matched{match}, n_fact, tile_counts, tile_offsets, d_tiles, n_out, bw::EmitIndex{rows});
        bw::join_gather<<<L.grid_threads(n_fact * (n_cols + 3)), L.block, 0, L.stream>>>(
            accessor<kBam, int64_t>(s, "payload"), n_fact, n_cols, rows, n_out, keys, match, dim_values, out);
        check_launch();
    }
    void run(Storage& s, const Launch& L, bool bam) override { BW_DISPATCH(s, L, bam); }
    void save(Outputs& o) override {
        const uint64_t n = download_count(n_out);
        o.save_dev("columns", out, n * (n_cols + 3));
    }
};

struct SampleGather : Workload {
    uint64_t n_vertices, n_edges, feat_dim, n_seeds, n_replay = 0, salt, max_frontier = 0, max_edges = 0, tiles;
    std::vector<uint64_t> fanouts;
    bool online = true;
    int64_t *offsets, *seeds, *replay = nullptr, *front_a, *front_b, *edges, *nodes;
    uint32_t *counts, *bitmap, *tile_counts;
    uint64_t *out_base, *hop_total, *n_front, *edge_count, *n_nodes, *tile_offsets, *d_tiles, *d_seeds;
    float* feats;
    void declare(Storage& s, const KeyValues& p, const std::string& b, int dev) override {
        s.add<int64_t>(p, b, "indices", dev);
        s.add<float>(p, b, "features", dev);
    }
    void setup(const KeyValues& p, const std::string& b) override {
        n_vertices = p.u64("n_vertices"), n_edges = p.u64("n_edges"), feat_dim = p.u64("feat_dim");
        n_seeds = p.u64("n_seeds"), salt = p.u64("salt"), fanouts = p.list("fanouts");
        online = p.str("sample_mode", "online") == "online";
        offsets = upload_input<int64_t>(b, "offsets", n_vertices + 1);
        seeds = upload_input<int64_t>(b, "seeds", n_seeds);
        if (!online) n_replay = p.u64("n_replay"), replay = upload_input<int64_t>(b, "replay_nodes", n_replay);
        uint64_t width = n_seeds;
        for (uint64_t f : fanouts) {
            if (f > (uint64_t)bw::kMaxFanout) throw std::runtime_error("fanout above kMaxFanout");
            width *= f, max_frontier = std::max(max_frontier, width), max_edges += width;
        }
        max_frontier = std::max(max_frontier, n_seeds);
        front_a = dalloc<int64_t>(max_frontier), front_b = dalloc<int64_t>(max_frontier);
        counts = dalloc<uint32_t>(max_frontier), out_base = dalloc<uint64_t>(max_frontier);
        edges = dalloc<int64_t>(3 * max_edges), hop_total = dalloc<uint64_t>(1), n_front = dalloc<uint64_t>(1);
        edge_count = dalloc<uint64_t>(1), n_nodes = dalloc<uint64_t>(1), d_seeds = dalloc<uint64_t>(1);
        bitmap = dalloc<uint32_t>((n_vertices + 31) / 32);
        tiles = tile_bound(n_vertices);
        tile_counts = dalloc<uint32_t>(tiles), tile_offsets = dalloc<uint64_t>(tiles), d_tiles = dalloc<uint64_t>(1);
        // the sampled nodes, when the bundle knows them (else every vertex)
        const uint64_t max_nodes = p.u64("max_nodes", std::max(n_vertices, n_replay));
        nodes = dalloc<int64_t>(max_nodes);
        feats = dalloc<float>(max_nodes * feat_dim);
    }
    template <bool kBam>
    void pass(Storage& s, const Launch& L) {
        if (online) {
            BW_CHECK(cudaMemcpyAsync(front_a, seeds, n_seeds * sizeof(int64_t), cudaMemcpyDeviceToDevice, L.stream));
            bw::set_u64<<<1, 1, 0, L.stream>>>(n_front, n_seeds);
            bw::set_u64<<<1, 1, 0, L.stream>>>(d_seeds, n_seeds);
            bw::set_u64<<<1, 1, 0, L.stream>>>(edge_count, 0);
            BW_CHECK(cudaMemsetAsync(bitmap, 0, (n_vertices + 31) / 32 * sizeof(uint32_t), L.stream));
            bw::mark_nodes<<<L.grid_threads(n_seeds), L.block, 0, L.stream>>>(seeds, d_seeds, bitmap);
            int64_t *cur = front_a, *nxt = front_b;
            for (uint32_t h = 0; h < fanouts.size(); h++) {
                bw::sample_counts<<<L.grid_threads(max_frontier), L.block, 0, L.stream>>>(cur, n_front, offsets,
                                                                                          fanouts[h], counts);
                bw::exclusive_scan_serial<<<1, 1, 0, L.stream>>>(counts, n_front, out_base, hop_total);
                bw::sample_hop<<<L.grid_threads(max_frontier), L.block, 0, L.stream>>>(
                    accessor<kBam, int64_t>(s, "indices"), cur, n_front, offsets, out_base, fanouts[h], h, salt,
                    edges, edge_count, nxt);
                bw::mark_nodes<<<L.grid_threads(max_frontier * fanouts[h]), L.block, 0, L.stream>>>(nxt, hop_total,
                                                                                                    bitmap);
                bw::hop_advance<<<1, 1, 0, L.stream>>>(edge_count, hop_total, n_front);
                std::swap(cur, nxt);
            }
            compact(L, bw::BitSet{bitmap}, n_vertices, tile_counts, tile_offsets, d_tiles, n_nodes,
                    bw::EmitIndex{nodes});
        } else {
            BW_CHECK(cudaMemcpyAsync(nodes, replay, n_replay * sizeof(int64_t), cudaMemcpyDeviceToDevice, L.stream));
            bw::set_u64<<<1, 1, 0, L.stream>>>(n_nodes, n_replay);
        }
        const uint64_t max_nodes = online ? n_vertices : n_replay;
        bw::gather_rows<<<L.grid_warps(max_nodes), L.block, 0, L.stream>>>(accessor<kBam, float>(s, "features"),
                                                                            feat_dim, nodes, n_nodes, feats);
        check_launch();
    }
    void run(Storage& s, const Launch& L, bool bam) override { BW_DISPATCH(s, L, bam); }
    void save(Outputs& o) override {
        const uint64_t nn = download_count(n_nodes);
        if (online) o.save_dev("edges", edges, 3 * download_count(edge_count));
        o.save_dev("nodes", nodes, nn);
        o.save_dev("features", feats, nn * feat_dim);
    }
};

struct Lz4 : Workload {
    uint64_t n_chunks, blob_words, raw_total = 0;
    int64_t *comp_offsets, *comp_sizes, *raw_sizes, *raw_offsets;
    uint64_t* staging;
    uint8_t* out;
    int32_t* status;
    void declare(Storage& s, const KeyValues& p, const std::string& b, int dev) override {
        s.add<uint64_t>(p, b, "blob", dev);
    }
    void setup(const KeyValues& p, const std::string& b) override {
        n_chunks = p.u64("n_chunks"), blob_words = p.u64("storage.blob.count");
        comp_offsets = upload_input<int64_t>(b, "comp_offsets", n_chunks);
        comp_sizes = upload_input<int64_t>(b, "comp_sizes", n_chunks);
        raw_sizes = upload_input<int64_t>(b, "raw_sizes", n_chunks);
        std::vector<int64_t> sizes = download(raw_sizes, n_chunks), offs(n_chunks);
        for (uint64_t c = 0; c < n_chunks; c++) offs[c] = (int64_t)raw_total, raw_total += (uint64_t)sizes[c];
        raw_offsets = dalloc<int64_t>(n_chunks);
        BW_CHECK(cudaMemcpy(raw_offsets, offs.data(), n_chunks * sizeof(int64_t), cudaMemcpyHostToDevice));
        staging = dalloc<uint64_t>(blob_words), out = dalloc<uint8_t>(raw_total), status = dalloc<int32_t>(n_chunks);
    }
    template <bool kBam>
    void pass(Storage& s, const Launch& L) {
        // staging mirrors the blob layout, so staging offsets equal the stored offsets
        bw::stage_chunks<<<L.grid_warps(n_chunks), L.block, 0, L.stream>>>(accessor<kBam, uint64_t>(s, "blob"),
                                                                             comp_offsets, comp_sizes, n_chunks,
                                                                             staging, comp_offsets);
        bw::lz4_decode<<<L.grid_warps(n_chunks), L.block, 0, L.stream>>>(
            reinterpret_cast<const uint8_t*>(staging), comp_offsets, comp_sizes, raw_offsets, raw_sizes, n_chunks,
            out, status);
        check_launch();
    }
    void run(Storage& s, const Launch& L, bool bam) override { BW_DISPATCH(s, L, bam); }
    void save(Outputs& o) override {
        o.save_dev("decoded", out, raw_total);
        o.save_dev("status", status, n_chunks);
    }
};

struct Knn : Workload {
    uint64_t n_rows, dim, nq, k;
    float *queries, *dist, *out_d;
    int64_t* out_ids;
    void declare(Storage& s, const KeyValues& p, const std::string& b, int dev) override {
        s.add<float>(p, b, "vectors", dev);
    }
    void setup(const KeyValues& p, const std::string& b) override {
        n_rows = p.u64("n_rows"), dim = checked_dim(p), nq = p.u64("n_queries"), k = p.u64("k");
        queries = upload_input<float>(b, "queries", nq * dim);
        dist = dalloc<float>(nq * n_rows), out_d = dalloc<float>(nq * k), out_ids = dalloc<int64_t>(nq * k);
    }
    template <bool kBam>
    void pass(Storage& s, const Launch& L) {
        bw::knn_scan<<<L.grid_warps(n_rows), L.block, 0, L.stream>>>(accessor<kBam, float>(s, "vectors"), queries,
                                                                      n_rows, nq, dim, dist);
        bw::knn_select<<<L.grid_warps(nq), L.block, 0, L.stream>>>(dist, n_rows, nq, k, out_d, out_ids);
        check_launch();
    }
    void run(Storage& s, const Launch& L, bool bam) override { BW_DISPATCH(s, L, bam); }
    void save(Outputs& o) override {
        o.save_dev("ids", out_ids, nq * k);
        o.save_dev("distances", out_d, nq * k);
    }
};

struct GroupBy : Workload {
    uint64_t n_rows, slots, tiles, max_groups;
    int64_t *slot_keys, *out;
    unsigned long long *sum, *count;
    long long *mn, *mx;
    uint32_t* tile_counts;
    uint64_t *tile_offsets, *d_tiles, *n_groups;
    void declare(Storage& s, const KeyValues& p, const std::string& b, int dev) override {
        s.add<int64_t>(p, b, "keys", dev);
        s.add<int64_t>(p, b, "values", dev);
    }
    void setup(const KeyValues& p, const std::string& b) override {
        n_rows = p.u64("n_rows");
        max_groups = p.u64("max_groups", n_rows);  // distinct keys, when the bundle knows them
        slots = 1;
        while (slots < 2 * max_groups) slots <<= 1;  // any key count up to max_groups fits
        slot_keys = dalloc<int64_t>(slots), mn = dalloc<long long>(slots), mx = dalloc<long long>(slots);
        sum = dalloc<unsigned long long>(slots), count = dalloc<unsigned long long>(slots);
        tiles = tile_bound(slots);
        tile_counts = dalloc<uint32_t>(tiles), tile_offsets = dalloc<uint64_t>(tiles);
        d_tiles = dalloc<uint64_t>(1), n_groups = dalloc<uint64_t>(1);
        out = dalloc<int64_t>(5 * max_groups);
    }
    template <bool kBam>
    void pass(Storage& s, const Launch& L) {
        bw::fill_i64<<<L.grid_threads(slots), L.block, 0, L.stream>>>(slot_keys, slots, INT64_MIN);
        bw::fill_i64<<<L.grid_threads(slots), L.block, 0, L.stream>>>(reinterpret_cast<int64_t*>(mx), slots,
                                                                       INT64_MIN);
        bw::fill_i64<<<L.grid_threads(slots), L.block, 0, L.stream>>>(reinterpret_cast<int64_t*>(mn), slots,
                                                                       INT64_MAX);
        BW_CHECK(cudaMemsetAsync(sum, 0, slots * sizeof(unsigned long long), L.stream));
        BW_CHECK(cudaMemsetAsync(count, 0, slots * sizeof(unsigned long long), L.stream));
        bw::groupby_agg<<<L.grid_threads(n_rows), L.block, 0, L.stream>>>(
            accessor<kBam, int64_t>(s, "keys"), accessor<kBam, int64_t>(s, "values"), n_rows, slot_keys, slots - 1,
            sum, count, mn, mx);
        compact(L, bw::Occupied{slot_keys}, slots, tile_counts, tile_offsets, d_tiles, n_groups,
                bw::EmitGroup{slot_keys, sum, count, mn, mx, out, max_groups});
        check_launch();
    }
    void run(Storage& s, const Launch& L, bool bam) override { BW_DISPATCH(s, L, bam); }
    void save(Outputs& o) override {
        o.save_dev_cols("groups", out, 5, max_groups, download_count(n_groups));
    }
};

struct KMeansAssign : Workload {
    uint64_t n_rows, dim, n_clusters;
    float *centroids, *min_d;
    int32_t* labels;
    void declare(Storage& s, const KeyValues& p, const std::string& b, int dev) override {
        s.add<float>(p, b, "features", dev);
    }
    void setup(const KeyValues& p, const std::string& b) override {
        n_rows = p.u64("n_rows"), dim = checked_dim(p), n_clusters = p.u64("n_clusters");
        centroids = upload_input<float>(b, "centroids", n_clusters * dim);
        labels = dalloc<int32_t>(n_rows), min_d = dalloc<float>(n_rows);
    }
    template <bool kBam>
    void pass(Storage& s, const Launch& L) {
        bw::kmeans_assign<<<L.grid_warps(n_rows), L.block, 0, L.stream>>>(accessor<kBam, float>(s, "features"),
                                                                           centroids, n_rows, n_clusters, dim, labels,
                                                                           min_d);
        check_launch();
    }
    void run(Storage& s, const Launch& L, bool bam) override { BW_DISPATCH(s, L, bam); }
    void save(Outputs& o) override {
        o.save_dev("labels", labels, n_rows);
        o.save_dev("min_distances", min_d, n_rows);
    }
};

// Stable LSD radix sort of (key, perm) pairs with the k_table kernels, 8-bit digits
// over key_bits; returns the buffers that hold the sorted keys and permutation.
std::pair<int64_t*, int64_t*> radix_sort(const Launch& L, int64_t* k_in, int64_t* k_out, int64_t* p_in, int64_t* p_out,
                                         uint32_t* hist, uint64_t n, uint64_t key_bits) {
    const uint64_t tiles = (n + bw::kSortTile - 1) / bw::kSortTile;
    for (uint64_t shift = 0; shift < key_bits; shift += 8) {
        BW_CHECK(cudaMemsetAsync(hist, 0, tiles * 256 * sizeof(uint32_t), L.stream));
        bw::sort_histogram<<<L.grid_threads(n), L.block, 0, L.stream>>>(k_in, n, (uint32_t)shift, hist);
        bw::sort_scan<<<1, 1, 0, L.stream>>>(hist, tiles);
        bw::sort_scatter<<<L.grid_threads(tiles), L.block, 0, L.stream>>>(k_in, p_in, n, (uint32_t)shift, hist, k_out,
                                                                            p_out);
        std::swap(k_in, k_out), std::swap(p_in, p_out);
    }
    return {k_in, p_in};
}

uint32_t* radix_hist(uint64_t n) { return dalloc<uint32_t>((n + bw::kSortTile - 1) / bw::kSortTile * 256); }

#include "host_table.inc"
#include "host_graph.inc"
#include "host_ml.inc"
#include "host_media.inc"
#include "host_probe.inc"

std::unique_ptr<Workload> make_workload(const std::string& name) {
    for (auto make : {make_table, make_graph, make_ml, make_media, make_probe})
        if (std::unique_ptr<Workload> w = make(name)) return w;
    if (name == "refine") return std::make_unique<Refine>();
    if (name == "ivf_flat") return std::make_unique<IvfFlat>();
    if (name == "graph_search") return std::make_unique<GraphSearch>();
    if (name == "filter_gather") return std::make_unique<FilterGather>();
    if (name == "join_gather") return std::make_unique<JoinGather>();
    if (name == "sample_gather") return std::make_unique<SampleGather>();
    if (name == "lz4") return std::make_unique<Lz4>();
    if (name == "knn") return std::make_unique<Knn>();
    if (name == "groupby") return std::make_unique<GroupBy>();
    if (name == "kmeans_assign") return std::make_unique<KMeansAssign>();
    throw std::runtime_error("unknown workload " + name);
}

std::string json_string(const std::string& s) {
    std::string o = "\"";
    for (char c : s) o += (c == '"' || c == '\\') ? std::string("\\") + c : std::string(1, c);
    return o + "\"";
}

#if defined(BW_REAL_BAM) && !defined(GDIO_BAM_RANGE_STATS_DISABLED)
// BaM's own per-range counters (real BaM only; the shim's simulator owns its statistics).
std::string range_counts_json(Storage& s) {
    std::ostringstream o;
    o << "{";
    bool first = true;
    auto one = [&](const std::string& name, auto& a) {
        if (!a.array) return;
        using T = typename std::remove_reference_t<decltype(*a.array->adt.d_ranges)>;
        alignas(64) unsigned char buf[sizeof(T)];
        BW_CHECK(cudaMemcpy(buf, a.array->adt.d_ranges, sizeof(buf), cudaMemcpyDeviceToHost));
        const T* d = reinterpret_cast<const T*>(buf);
        o << (first ? "" : ",") << json_string(name) << ":{\"access\":" << d->access_cnt.load()
          << ",\"hit\":" << d->hit_cnt.load() << ",\"miss\":" << d->miss_cnt.load()
          << ",\"read_io\":" << d->read_io_cnt.load() << "}";
        first = false;
    };
    for (auto& [n, a] : s.f32) one(n, a);
    for (auto& [n, a] : s.i64) one(n, a);
    for (auto& [n, a] : s.u32) one(n, a);
    for (auto& [n, a] : s.u64) one(n, a);
    for (auto& [n, a] : s.f64) one(n, a);
    for (auto& [n, a] : s.u8) one(n, a);
    return o.str() + "}";
}
#endif

#if defined(BW_PAGE_TRACE)
// The trace's pages per storage array: name -> [range id, first page in the image, pages]. Checks the record's
// field widths (bw_page_trace: range << 26 | page) and that no unit ^ salt is 0 (range id < 32).
std::string trace_ranges_json(Storage& s) {
    std::ostringstream o;
    o << "{";
    bool first = true;
    auto one = [&](const std::string& name, auto& a) {
        if (!a.range) return;
        const auto& d = a.range->rdt;
        if (d.range_id >= 32 || d.page_count > (1ull << 26))
            throw std::runtime_error(name + ": the page trace needs range id < 32 and < 2^26 pages");
        o << (first ? "" : ",") << json_string(name) << ":[" << d.range_id << "," << d.page_start << ","
          << d.page_count << "]";
        first = false;
    };
    for (auto& [n, a] : s.f32) one(n, a);
    for (auto& [n, a] : s.i64) one(n, a);
    for (auto& [n, a] : s.u32) one(n, a);
    for (auto& [n, a] : s.u64) one(n, a);
    for (auto& [n, a] : s.f64) one(n, a);
    for (auto& [n, a] : s.u8) one(n, a);
    return o.str() + "}";
}
#endif

int run(int argc, char** argv) {
#if defined(BW_BACKEND_UBENCH)
    emu::require_eager_loading();
    ub::Args a(argc, argv);
    Options opt;
    opt.bundle = a.str("bundle", "", "bundle directory (bundle.py)");
    opt.out = a.str("out", "", "output directory");
    opt.mode = a.choice("mode", {"bam", "direct"}, "storage access");
    opt.passes = a.u64("passes", opt.passes, "passes over the workload (pass 0 starts with a cold cache)");
    opt.page = a.u64("page", opt.page, "BaM cache page");
    opt.cache = a.u64("cache", opt.cache, "BaM cache capacity (bytes)");
    opt.queues = a.u64("queues", opt.queues, "queue pairs per SSD");
    opt.qdepth = a.u64("qdepth", opt.qdepth, "queue depth");
    opt.ctrls = a.u64("ctrls", opt.ctrls, "emulated SSDs");
    opt.block = a.u64("block", opt.block, "threads per CTA");
    opt.blocks_per_sm = a.u64("blocks-per-sm", opt.blocks_per_sm, "grid cap = workload SMs x this");
    opt.grid_sms = a.u64("grid-sms", opt.grid_sms, "SMs the grid cap counts instead of the workload's (0: those)");
    opt.timeout = a.f64("timeout", opt.timeout, "seconds per pass before giving up");
    opt.save_passes = a.str("save-passes", opt.save_passes, "passes whose outputs are written: all, or e.g. 0,last");
#if defined(BW_PAGE_TRACE)
    opt.trace_bits = a.str("trace-bits", opt.trace_bits,
                           "page trace: per sample (comma list), record 2^-bits of the sampling units");
    opt.trace_unit = a.str("trace-unit", opt.trace_unit, "page trace: per sample, log2 pages per sampling unit");
    opt.trace_cap = a.u64("trace-cap", opt.trace_cap, "page trace: records kept per pass (8 B each)");
#endif
    const emu::Options eo = ub::emu_args(a, true);
    // run: cudaProfilerStart/Stop around the emulator's whole life (bam) or all passes (direct), for Nsight
    // Compute's app-range replay (gpu_emulator/profiling/profile.py range); a range cannot start while the
    // emulator kernel runs. Every pass is also an NVTX range ("bam pass 1"), for ncu --nvtx-include and nsys.
    ub::ProfileRange prof(a.str("profile-range", "none", "cudaProfilerStart/Stop window: none|run"), {"run"});
    a.finish("bam_workloads", "BaM ports of the benchmarks/0X workloads on the emulated SSD");
#else
    Options opt;
    for (int i = 1; i < argc; i++) {
        std::string s(argv[i]);
        const size_t eq = s.find('=');
        if (s.rfind("--", 0) != 0 || eq == std::string::npos) throw std::runtime_error("bad argument " + s);
        const std::string k = s.substr(2, eq - 2), v = s.substr(eq + 1);
        if (k == "bundle") opt.bundle = v;
        else if (k == "out") opt.out = v;
        else if (k == "mode") opt.mode = v;
        else if (k == "passes") opt.passes = std::stoull(v);
        else if (k == "page") opt.page = std::stoull(v);
        else if (k == "cache") opt.cache = std::stoull(v);
        else if (k == "queues") opt.queues = std::stoull(v);
        else if (k == "qdepth") opt.qdepth = std::stoull(v);
        else if (k == "ctrls") opt.ctrls = std::stoull(v);
        else if (k == "block") opt.block = std::stoull(v);
        else if (k == "blocks-per-sm") opt.blocks_per_sm = std::stoull(v);
        else if (k == "grid-sms") opt.grid_sms = std::stoull(v);
        else if (k == "save-passes") opt.save_passes = v;
        else throw std::runtime_error("unknown option --" + k);
    }
    if (opt.mode != "bam" && opt.mode != "direct") throw std::runtime_error("--mode must be bam or direct");
#endif
    if (opt.bundle.empty() || opt.out.empty()) throw std::runtime_error("--bundle and --out are required");
    if (opt.block % 32 || opt.block == 0 || opt.block > 1024) throw std::runtime_error("--block: multiple of 32");
    g_sync_timeout_s = opt.timeout;
    const bool bam = opt.mode == "bam";
    const KeyValues params = read_params(opt.bundle + "/params.txt");
    const std::string name = params.at("workload");
    if (params.kv.count("tier")) g_tile_block = opt.block;
    std::unique_ptr<Workload> w = make_workload(name);

    const int device = 0;
    BW_CHECK(cudaSetDevice(device));
    cudaDeviceProp prop;
    BW_CHECK(cudaGetDeviceProperties(&prop, device));
    Storage storage;
    storage.bam = bam;
    storage.page = opt.page;
#if defined(BW_REAL_BAM)
    bam_emu::SsdConfig& cfg = bam_emu::config();
    if (bam) {
        cfg.data = bam_emu::DataMode::copy;
        cfg.image = "0=" + opt.bundle + "/image.bin:0";
        cfg.capacity_bytes = std::max<uint64_t>(cfg.capacity_bytes, params.u64("image_bytes"));
    }
#endif
#if defined(BW_BACKEND_UBENCH)
    const int workload_sms = prop.multiProcessorCount - (bam ? eo.n_ctas : 0);
#else
    const int workload_sms = prop.multiProcessorCount;
#endif
    if (bam) {
        for (uint64_t i = 0; i < opt.ctrls; i++)
            storage.ctrls.push_back(new Controller(("/dev/libnvm" + std::to_string(i)).c_str(), 1, device,
                                                   opt.qdepth, opt.queues));
        storage.cache = new page_cache_t(opt.page, opt.cache / opt.page, device, *storage.ctrls[0], (uint64_t)64,
                                         storage.ctrls);
    }
    w->declare(storage, params, opt.bundle, device);  // every range exists before any kernel runs
    w->setup(params, opt.bundle);

    Launch L;
    L.block = (uint32_t)opt.block;
    // --grid-sms fixes the grid across GPUs: the emulator keeps 2 of the A100's 108 SMs and the simulator none
    const int64_t grid_sms = opt.grid_sms ? (int64_t)opt.grid_sms : (int64_t)workload_sms;
    L.max_blocks = (uint32_t)std::max<int64_t>(1, grid_sms * (int64_t)opt.blocks_per_sm);
#if defined(BW_BACKEND_UBENCH)
    BW_CHECK(cudaStreamCreateWithFlags(&L.stream, cudaStreamNonBlocking));  // the emulator kernel never idles
#endif
    std::vector<cudaEvent_t> marks(2 * opt.passes);
    for (auto& e : marks) BW_CHECK(cudaEventCreate(&e));
    BW_CHECK(cudaDeviceSynchronize());
#if defined(BW_BACKEND_UBENCH)
    std::unique_ptr<emu::Runtime> rt;
    if (bam) {
        rt = std::make_unique<emu::Runtime>(cfg, eo, device);
        // outside the profiler range: raising the stack limit clears local memory (start() does it otherwise)
        if (prof.scope() != "none") emu::warm_up(eo.stack_bytes);
    }
    prof.begin("run");
    if (rt) rt->start();
#endif
#if defined(BW_REAL_BAM)
    std::vector<std::string> pass_counts;
#endif
#if defined(BW_PAGE_TRACE)
    std::vector<unsigned long long> trace_counts, trace_refs;
    std::vector<std::vector<unsigned long long>> trace_refs_by_range;  // per pass: range % kTraceStride
    bw::PageTrace trace{};
    std::string trace_ranges, trace_samples;
    std::vector<uint64_t> trace_bits, trace_unit;
    if (bam) {
        trace_ranges = trace_ranges_json(storage);
        auto list = [](const std::string& s) {
            std::vector<uint64_t> v;
            std::stringstream ss(s);
            for (std::string x; std::getline(ss, x, ',');) v.push_back(std::stoull(x));
            return v;
        };
        trace_bits = list(opt.trace_bits);
        trace_unit = list(opt.trace_unit);
        if (trace_bits.empty() || trace_bits.size() > bw::kTraceSamples || trace_unit.size() != trace_bits.size())
            throw std::runtime_error("page trace: --trace-bits and --trace-unit need 1-3 entries each, as many");
        trace.buf = dalloc<unsigned long long>(opt.trace_cap);
        trace.cap = opt.trace_cap;
        std::ostringstream o;
        for (uint32_t s = 0; s < bw::kTraceSamples; s++) {
            trace.salt[s] = 0xf1e2d3c5u + s * 0x02d2d2d2u;  // top bit set: see bw::PageTrace
            trace.sample_mask[s] = ~0u, trace.unit_shift[s] = 0;
            if (s >= trace_bits.size()) continue;
            if (trace_bits[s] > 32 || trace_unit[s] > 26)
                throw std::runtime_error("page trace: --trace-bits <= 32 and --trace-unit <= 26");
            trace.sample_mask[s] = trace_bits[s] >= 32 ? ~0u : (1u << trace_bits[s]) - 1;
            trace.unit_shift[s] = (uint32_t)trace_unit[s];
            o << (s ? "," : "") << "{\"bits\":" << trace_bits[s] << ",\"unit_shift\":" << trace_unit[s]
              << ",\"salt\":" << trace.salt[s] << "}";
        }
        trace_samples = o.str();
        BW_CHECK(cudaMemcpyToSymbol(bw::g_page_trace, &trace, sizeof(trace)));
    }
#endif
    Outputs outs;
    outs.dir = opt.out;
    std::vector<float> pass_ms;
    for (uint64_t p = 0; p < opt.passes; p++) {
#if defined(BW_BACKEND_UBENCH)
        ub::NvtxRange pass_range(std::string(bam ? "bam" : "direct") + " pass " + std::to_string(p));
#endif
#if defined(BW_PAGE_TRACE)
        if (bam) bw::trace_begin<<<1, 1, 0, L.stream>>>();  // before the pass's start mark
#endif
        BW_CHECK(cudaEventRecord(marks[2 * p], L.stream));
        w->run(storage, L, bam);
        BW_CHECK(cudaEventRecord(marks[2 * p + 1], L.stream));
        if (!wait_for(marks[2 * p + 1], opt.timeout)) {
            std::fprintf(stderr, "bam_workloads: pass %llu did not finish within %.0f s\n", (unsigned long long)p,
                         opt.timeout);
            std::fflush(nullptr);
            std::_Exit(3);
        }
        float ms = 0;
        BW_CHECK(cudaEventElapsedTime(&ms, marks[2 * p], marks[2 * p + 1]));
        pass_ms.push_back(ms);
        outs.pass = p;
        if (saves_pass(opt, p)) w->save(outs);
#if defined(BW_REAL_BAM) && !defined(GDIO_BAM_RANGE_STATS_DISABLED)
        if (bam) pass_counts.push_back(range_counts_json(storage));
#endif
#if defined(BW_PAGE_TRACE)
        if (bam) {  // the pass's records, outside the timed region
            unsigned long long n = 0;
            BW_CHECK(cudaMemcpyFromSymbol(&n, bw::g_trace_count, sizeof(n)));
            trace_counts.push_back(n);
            std::vector<unsigned long long> slots(bw::kTraceSlots * bw::kTraceStride);
            BW_CHECK(cudaMemcpyFromSymbol(slots.data(), bw::g_trace_refs, slots.size() * sizeof(slots[0])));
            unsigned long long refs = 0;
            std::vector<unsigned long long> by_range(bw::kTraceStride, 0);
            for (size_t i = 0; i < slots.size(); i++) refs += slots[i], by_range[i % bw::kTraceStride] += slots[i];
            trace_refs.push_back(refs);
            trace_refs_by_range.push_back(by_range);
            outs.save_dev("trace", trace.buf, std::min<unsigned long long>(n, trace.cap));
        }
#endif
    }
#if defined(BW_BACKEND_UBENCH)
    if (rt) {
        rt->stop_after(L.stream);
        rt->join();
    }
    BW_CHECK(cudaDeviceSynchronize());
    prof.end("run");
#endif
    std::ostringstream rec;
    rec << "{\"bench\":\"bam_workloads\",\"backend\":\"" << kBackend << "\",\"workload\":" << json_string(name)
        << ",\"mode\":\"" << opt.mode << "\",\"passes\":" << opt.passes << ",\"page\":" << opt.page
        << ",\"cache\":" << opt.cache << ",\"queues\":" << opt.queues << ",\"qdepth\":" << opt.qdepth
        << ",\"ctrls\":" << opt.ctrls << ",\"block\":" << opt.block << ",\"max_blocks\":" << L.max_blocks
        << ",\"save_passes\":" << json_string(opt.save_passes)
        << ",\"device_sms\":" << prop.multiProcessorCount << ",\"workload_sms\":" << workload_sms
        << ",\"grid_sms\":" << grid_sms;
    rec << ",\"pass_ms\":[";
    for (size_t i = 0; i < pass_ms.size(); i++) rec << (i ? "," : "") << pass_ms[i];
    rec << "],\"outputs\":[";
    for (size_t i = 0; i < outs.names.size(); i++) rec << (i ? "," : "") << json_string(outs.names[i]);
    rec << "]";
#if defined(GDIO_BAM_RANGE_STATS_DISABLED)
    rec << ",\"range_statistics_enabled\":false";
#endif
#if defined(BW_BACKEND_UBENCH)
    rec << ",\"git\":\"" << GPU_UBENCH_GIT_REV << "\",\"bam_sha256\":\"" << GPU_UBENCH_BAM_SHA256 << "\""
        << ",\"device\":" << ub::device_json(device) << ",\"env\":" << ub::env_json();
    if (rt) {
        rec << ",\"emu\":" << rt->json() << ",\"range_counts\":[";
        for (size_t i = 0; i < pass_counts.size(); i++) rec << (i ? "," : "") << pass_counts[i];
        rec << "]";
    }
#if defined(BW_PAGE_TRACE)
    if (bam) {  // "bits" and "unit_shift": sample 0, as the one-sample traces had them
        rec << ",\"trace\":{\"bits\":" << trace_bits[0] << ",\"unit_shift\":" << trace_unit[0] << ",\"samples\":["
            << trace_samples << "],\"cap\":" << opt.trace_cap
            << ",\"id\":\"range << 26 | page\",\"hash\":\"fmix32((id >> unit_shift) ^ salt) & (2^bits - 1) == 0\""
            << ",\"time\":\"globaltimer >> 10, low 32 bits\",\"ranges\":" << trace_ranges << ",\"counts\":[";
        for (size_t i = 0; i < trace_counts.size(); i++) rec << (i ? "," : "") << trace_counts[i];
        rec << "],\"refs\":[";
        for (size_t i = 0; i < trace_refs.size(); i++) rec << (i ? "," : "") << trace_refs[i];
        rec << "],\"refs_by_range\":[";  // per pass, index range % 16
        for (size_t i = 0; i < trace_refs_by_range.size(); i++) {
            rec << (i ? "," : "") << "[";
            for (size_t r = 0; r < trace_refs_by_range[i].size(); r++)
                rec << (r ? "," : "") << trace_refs_by_range[i][r];
            rec << "]";
        }
        rec << "]}";
    }
#endif
#elif defined(BW_BACKEND_SIMDEV)
    if (bam) {
        rec << ",\"range_counts\":[";
        for (size_t i = 0; i < pass_counts.size(); i++) rec << (i ? "," : "") << pass_counts[i];
        rec << "]";
    }
#endif
    rec << "}";
    write_file(opt.out + "/record.json", rec.str().data(), rec.str().size());
    std::printf("BW_RECORD %s\n", rec.str().c_str());
    std::fflush(stdout);
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    try {
        return run(argc, argv);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "bam_workloads: error: %s\n", e.what());
        std::fflush(nullptr);
        std::_Exit(2);
    }
}
