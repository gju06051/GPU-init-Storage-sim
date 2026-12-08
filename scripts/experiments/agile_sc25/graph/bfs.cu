// Original AGILE, BaM and native GPU frontier functions, staged by run.py.
#if defined(GRAPH_AGILE)
#include "sim_agile.cuh"
#define AGILE_CTRL sc25::Control
#elif defined(GRAPH_BAM)
#include "page_cache.h"
#define BLOCK_NUM 1024ULL
using EdgeT = uint32_t;
#endif
#define MYINFINITY 0xffffffffu
#include <algorithm>
#include <cstdio>
#include <queue>
#include "graph_io.cuh"
#include "figure11_kernel.cuh"

namespace {
using graph_io::upload;
using graph_io::check;
using graph_io::read_file;
constexpr unsigned page_bytes = 4096;
constexpr unsigned warp = 32;
constexpr unsigned source = 1;

#if defined(GRAPH_AGILE)
__global__ void agile_bfs(sc25::Control* ctrl, unsigned size, unsigned level,
                          unsigned* changed, unsigned* offsets, unsigned* levels, unsigned* done) {
    if (!blockIdx.x) {
        ctrl->pollingService2();
        return;
    }
    bfs_kernel(ctrl, size, level, changed, offsets, levels, (gridDim.x - 1) * blockDim.x);
    __syncthreads();
    if (!threadIdx.x) {
        __threadfence();
        if (atomicAdd(done, 1u) == gridDim.x - 2) atomicExch(ctrl->stop_signal, 1u);
    }
}
#endif

int run(const std::string& fixture) {
    const auto rows = read_file<unsigned>(fixture + "/rows.bin");
    const auto cols = read_file<unsigned>(fixture + "/cols.bin");
    if (rows.size() <= source + 1 || rows.size() > (1u << 24) || rows.front()
        || rows.back() != cols.size() || !std::is_sorted(rows.begin(), rows.end()))
        throw std::runtime_error("invalid CSR");
    const unsigned nodes = rows.size() - 1;
    for (auto c : cols) if (c >= nodes) throw std::runtime_error("invalid neighbor");
    const unsigned pages = (cols.size() * sizeof(unsigned) + page_bytes - 1) / page_bytes;
    unsigned slots = 1;
    while (slots < pages) slots <<= 1;
    const unsigned blocks = (nodes + warp - 1) / warp;
    std::vector<unsigned> seed(nodes, MYINFINITY), out(nodes);
    seed[source] = 0;
    auto oracle = seed;
    std::queue<unsigned> q;
    q.push(source);
    while (!q.empty()) {
        auto u = q.front();
        q.pop();
        for (unsigned i = rows[u]; i < rows[u + 1]; ++i) {
            auto v = cols[i];
            if (oracle[v] == MYINFINITY) {
                oracle[v] = oracle[u] + 1;
                q.push(v);
            }
        }
    }
    auto* d_levels = upload(seed);
    auto* d_rows = upload(rows);
    auto* d_changed = upload(std::vector<unsigned>{1});
#if defined(GRAPH_AGILE)
    const char* mode = "agile";
    sc25::AgileContext ctx(slots, pages);
    unsigned* done = upload(std::vector<unsigned>{0});
#elif defined(GRAPH_BAM)
    const char* mode = "bam";
    Controller ctrl("gdio_graph_bam", 1, 0, 64, 1);
    std::vector<Controller*> controllers{&ctrl};
    page_cache_t cache(page_bytes, slots, 0, ctrl, 64, controllers);
    const size_t words = size_t(pages) * (page_bytes / sizeof(unsigned));
    range_t<unsigned> range(0, words, 0, pages, 0, page_bytes, &cache, 0);
    std::vector<range_t<unsigned>*> ranges{&range};
    array_t<unsigned> arr(words, 0, ranges, 0);
#else
    const char* mode = "raw";
    auto* d_cols = upload(cols);
#endif
    bool success = true;
    for (unsigned pass = 0; pass < 2; ++pass) {
        check(cudaMemcpy(d_levels, seed.data(), nodes * sizeof(unsigned), cudaMemcpyHostToDevice));
        unsigned level = 0, changed = 0;
        do {
            if (level >= nodes) throw std::runtime_error("unexpected BFS depth");
            check(cudaMemset(d_changed, 0, sizeof(unsigned)));
#if defined(GRAPH_AGILE)
            ctx.reset_service();
            check(cudaMemset(done, 0, sizeof(unsigned)));
            agile_bfs<<<blocks + 1, warp>>>(ctx.device_ctrl, nodes, level, d_changed, d_rows, d_levels, done);
#elif defined(GRAPH_BAM)
            kernel_baseline_pc<<<blocks, warp>>>(arr.d_array_ptr, d_levels, level, nodes, d_rows, d_changed);
#else
            bfs_kernel_gpu<<<blocks, warp>>>(d_cols, d_rows, d_levels, nodes, level, d_changed);
#endif
            check(cudaGetLastError());
            check(cudaDeviceSynchronize());
            check(cudaMemcpy(&changed, d_changed, sizeof(unsigned), cudaMemcpyDeviceToHost));
            ++level;
        } while (changed);
        check(cudaMemcpy(out.data(), d_levels, nodes * sizeof(unsigned), cudaMemcpyDeviceToHost));
        unsigned wrong = 0, visited = 0, maxdist = 0;
        for (unsigned v = 0; v < nodes; ++v) {
            wrong += oracle[v] != out[v];
            if (oracle[v] != MYINFINITY) {
                ++visited;
                maxdist = std::max(maxdist, oracle[v]);
            }
        }
        std::printf("GDIO_GRAPH_RESULT {\"mode\":\"%s\",\"pass\":%u,\"nodes\":%u,"
                    "\"edges\":%zu,\"pages\":%u,\"cache_pages\":%u,\"source\":%u,"
                    "\"visited\":%u,\"levels\":%u,\"mismatches\":%u}\n",
                    mode, pass, nodes, cols.size(), pages, slots, source, visited, level, wrong);
        success = success && wrong == 0 && level == maxdist + 1;
    }
#if defined(GRAPH_AGILE)
    ctx.close();
#endif
    return success ? 0 : 1;
}
}

int main(int argc, char** argv) {
    try {
        if (argc != 2) throw std::invalid_argument("expected a CSR fixture directory");
        return run(argv[1]);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "BFS experiment: %s\n", e.what());
        return 1;
    }
}
