// The three kernels in figure11_kernel.cuh are extracted from the pinned AGILE
// release by run.py. Only the simulated service launch convention is adapted.
#if defined(GRAPH_AGILE)
#include "sim_agile.cuh"
#define AGILE_CTRL sc25::Control
#elif defined(GRAPH_BAM)
#include "page_cache.h"
#endif
#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <charconv>
#include <string_view>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>
#include "figure11_kernel.cuh"
#include "graph_io.cuh"

namespace {
constexpr unsigned warp = 32;
constexpr unsigned page_size = 4096;

using graph_io::check;
using graph_io::upload;
using graph_io::read_file;

#if defined(GRAPH_AGILE)
#if defined(SC25_AGILE_LARGE_CTA)
__global__ __launch_bounds__(1024)
#else
__global__
#endif
void agile_spmv(sc25::Control* ctrl, unsigned* offsets, unsigned weight_offset,
                           float damping, float* vec, float* output, float* norm,
                           unsigned nodes, unsigned* done) {
    if (!blockIdx.x) {
#if defined(SC25_AGILE_LARGE_CTA) || defined(SC25_AGILE_WIDE_CTA)
        if (threadIdx.x < warp) ctrl->pollingService2();
#else
        ctrl->pollingService2();
#endif
        return;
    }
    pragerank_itr(ctrl, offsets, weight_offset, damping, vec, output, norm, nodes,
                  (gridDim.x - 1) * blockDim.x);
    __syncthreads();
    if (!threadIdx.x) {
        __threadfence();
        if (atomicAdd(done, 1u) == gridDim.x - 2)
            atomicExch(ctrl->stop_signal, 1u);
    }
}
#endif

int run(const std::string& fixture, unsigned app_threads) {
    auto rows = read_file<unsigned>(fixture + "/rows.bin");
    auto cols = read_file<unsigned>(fixture + "/cols.bin");
    auto vals = read_file<float>(fixture + "/vals.bin");
    if (rows.size() < 2 || rows.size() > (1u << 24) || rows.front() || rows.back() != cols.size()
        || cols.size() != vals.size() || !std::is_sorted(rows.begin(), rows.end()))
        throw std::runtime_error("invalid CSR");
    const unsigned nodes = rows.size() - 1;
    for (auto col : cols) if (col >= nodes) throw std::runtime_error("bad CSR source");
    const unsigned data_pages = (cols.size() * sizeof(unsigned) + page_size - 1) / page_size;
    const unsigned weight_offset = data_pages * (page_size / sizeof(unsigned));
    const unsigned total_pages = 2 * data_pages;
    unsigned cache_pages = 1;
    while (cache_pages < total_pages) cache_pages <<= 1;
    const unsigned blocks = (nodes + app_threads - 1) / app_threads;

    auto* d_rows = upload(rows);
    std::vector<float> vec(nodes, 1.f / nodes), out(nodes);
    float* d_vec = upload(vec);
    float* d_out = upload(out);
    float* d_norm = upload(std::vector<float>{0.f});
    constexpr float damping = 0.85f;
#if defined(GRAPH_AGILE)
    const char* mode = "agile";
    sc25::AgileContext ctx(cache_pages, total_pages);
    unsigned* done = upload(std::vector<unsigned>{0});
#elif defined(GRAPH_BAM)
    const char* mode = "bam";
    Controller controller("gdio_graph_bam", 1, 0, 64, 1);
    std::vector<Controller*> cs{&controller};
    page_cache_t cache(page_size, cache_pages, 0, controller, 64, cs);
    range_t<unsigned> range(0, size_t(total_pages) * page_size / 4, 0, total_pages,
                            0, page_size, &cache, 0);
    std::vector<range_t<unsigned>*> ranges{&range};
    array_t<unsigned> arr(size_t(total_pages) * page_size / 4, 0, ranges, 0);
#else
    const char* mode = "raw";
    auto* d_cols = upload(cols);
    auto* d_vals = upload(vals);
#endif
    bool passed = true;
    for (unsigned pass = 0; pass < 3; ++pass) {
        // Keep the row/vector input identical for cold and warm. A third,
        // untimed oracle with distinct vector elements also validates columns.
        if (pass == 2) {
            for (unsigned i = 0; i < nodes; ++i)
                vec[i] = (1.f + float(i % 17)) / nodes;
            check(cudaMemcpy(d_vec, vec.data(), sizeof(float) * nodes, cudaMemcpyHostToDevice));
        }
        check(cudaMemset(d_out, 0xff, sizeof(float) * nodes));
        check(cudaMemset(d_norm, 0, sizeof(float)));
#if defined(GRAPH_AGILE)
        ctx.reset_service();
        check(cudaMemset(done, 0, sizeof(unsigned)));
        agile_spmv<<<blocks + 1, app_threads>>>(ctx.device_ctrl, d_rows, weight_offset, damping, d_vec,
                                          d_out, d_norm, nodes, done);
#elif defined(GRAPH_BAM)
        pagerank_itr<<<blocks, app_threads>>>(arr.d_array_ptr, d_rows, nodes, weight_offset,
                                       d_vec, d_out, damping, d_norm);
#else
        pagerank_kernel_gpu<<<blocks, app_threads>>>(d_cols, d_vals, d_rows, nodes, d_vec,
                                               d_out, damping, d_norm);
#endif
        check(cudaGetLastError());
        check(cudaDeviceSynchronize());
        float norm;
        check(cudaMemcpy(out.data(), d_out, sizeof(float) * nodes, cudaMemcpyDeviceToHost));
        check(cudaMemcpy(&norm, d_norm, sizeof(norm), cudaMemcpyDeviceToHost));
        double oracle_norm = 0.0, max_error = 0.0;
        unsigned mismatches = 0;
        for (unsigned row = 0; row < nodes; ++row) {
            double sum = 0.0;
            for (unsigned j = rows[row]; j < rows[row + 1]; ++j)
                sum += double(vals[j]) * vec[cols[j]];
            const double target = sum * damping + (1.0 - damping) / nodes;
            const double error = std::abs(out[row] - target);
            max_error = std::max(max_error, error);
            if (!std::isfinite(out[row]) || error > 2e-6 * std::max(.01, std::abs(target)))
                ++mismatches;
            oracle_norm += (target - vec[row]) * (target - vec[row]);
        }
        const bool norm_ok = std::isfinite(norm)
                             && std::abs(norm - oracle_norm) <= 2e-5 * std::max(oracle_norm, 1e-7);
        std::printf("GDIO_GRAPH_RESULT {\"mode\":\"%s\",\"pass\":%u,\"nodes\":%u,"
                    "\"edges\":%zu,\"pages\":%u,\"cache_pages\":%u,\"app_threads\":%u,\"mismatches\":%u,"
                    "\"max_abs_error\":%.9g,\"norm2\":%.9g,\"oracle_norm2\":%.9g,"
                    "\"norm_ok\":%s}\n", mode, pass, nodes, cols.size(), total_pages, cache_pages,
                    app_threads, mismatches, max_error, double(norm), oracle_norm, norm_ok ? "true" : "false");
        passed = passed && !mismatches && norm_ok;
    }
#if defined(GRAPH_AGILE)
    ctx.close();
#endif
    return passed ? 0 : 1;
}
}
int main(int argc, char** argv) {
    try {
        if (argc < 2 || argc > 3) throw std::invalid_argument("expected CSR directory [threads_per_CTA]");
        unsigned threads = warp;
        if (argc == 3) {
            const std::string_view arg = argv[2];
            const auto parsed = std::from_chars(arg.begin(), arg.end(), threads);
            if (parsed.ec != std::errc{} || parsed.ptr != arg.end() || !threads
                || threads > 1024 || threads % warp)
                throw std::invalid_argument("threads_per_CTA must be a warp multiple from 32 to 1024");
        }
#if defined(GRAPH_AGILE) && !defined(SC25_AGILE_LARGE_CTA) && !defined(SC25_AGILE_WIDE_CTA)
        if (threads != warp)
            throw std::invalid_argument("use run.py --app-threads agile=N to build for a wider service CTA");
#endif
        return run(argv[1], threads);
    } catch (const std::exception& error) {
        std::fprintf(stderr, "graph experiment: %s\n", error.what());
        return 1;
    }
}
