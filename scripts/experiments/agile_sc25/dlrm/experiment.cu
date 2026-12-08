#include <cuda_runtime.h>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <vector>

#if DLRM_AGILE
#include "sim_agile.cuh"
#define AGILE_CTRL sc25::Control
#else
#include "page_cache.h"
#endif
// The build extracts these kernel definitions from the pinned paper artifact.
#include "dlrm_kernels.cuh"

namespace {

constexpr int epochs = 2;
constexpr int slots = 32;
constexpr int table_rows = 16;
constexpr int sparse = 26;
constexpr int dense = 13;

void check(cudaError_t error) {
    if (error != cudaSuccess) throw std::runtime_error(cudaGetErrorString(error));
}

template<class T>
T* device_buffer(const std::vector<T>& values) {
    T* result;
    check(cudaMalloc(&result, sizeof(T) * values.size()));
    check(cudaMemcpy(result, values.data(), sizeof(T) * values.size(), cudaMemcpyHostToDevice));
    return result;
}

__host__ __device__ int weight(unsigned input, unsigned dim) {
    return int((input * 7 + dim * 3) % 9) - 4;
}

// Small dense-side projection with ReLU. Both backends execute the same math.
__global__ void project(const float* inputs, float* projected, unsigned batch, unsigned width) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= batch * width) return;
    float sum = 0;
    for (unsigned d = 0; d < dense; ++d)
        sum += inputs[i / width * dense + d] * weight(d, i % width);
    projected[i] = fmaxf(0, sum);
}

// The simulator's CLOCK64_REG advances by 4 for each A100 core cycle.
__global__ void marker(unsigned long long* ticks, unsigned* stop) {
    *ticks = clock64();
    if (stop) atomicExch(stop, 1u);
}

#if DLRM_AGILE
__global__ void serve(sc25::Control* ctrl) { ctrl->pollingService2(); }
#endif

int run(const std::string& mode, unsigned batch, unsigned width) {
    if ((batch != 1 && batch != 2 && batch != 16) || (width != 1024 && width != 64))
        throw std::invalid_argument("supported batch sizes: 1, 2, 16; embedding widths: 64, 1024");
    const bool prefetch = mode == "agile_async";
#if DLRM_AGILE
    if (!prefetch && mode != "agile_sync") throw std::invalid_argument("unknown AGILE mode");
#else
    if (mode != "bam") throw std::invalid_argument("unknown BaM mode");
#endif
    const unsigned table_pages = (table_rows * width * sizeof(float) + 4095) / 4096;
    std::vector<unsigned> ids(epochs * batch * sparse);
    std::vector<float> inputs(epochs * batch * dense);
    for (unsigned row = 0; row < epochs * batch; ++row) {
        for (unsigned i = 0; i < sparse; ++i)
            ids[row * sparse + i] = (row / batch) * 8 + ((row % batch) % 2) * 4 + (3 * i) % 4;
        for (unsigned d = 0; d < dense; ++d)
            inputs[row * dense + d] = int((17 * row + 5 * d) % 19) - 9;
    }
    auto* dev_ids = device_buffer(ids);
    auto* dev_inputs = device_buffer(inputs);
    std::vector<float> results(epochs * batch * 2 * width, NAN);
    auto* output = device_buffer(results);
    auto* means = device_buffer(std::vector<float>(batch * width, NAN));
    auto* projected = device_buffer(std::vector<float>(batch * width, NAN));
    std::vector<unsigned long long> ticks(2);
    auto* timer = device_buffer(ticks);
    cudaStream_t app;
    check(cudaStreamCreate(&app));
    unsigned* stop = nullptr;
#if DLRM_AGILE
    sc25::AgileContext context(slots, table_pages, 1, 64);
    context.reset_service();
    auto* array = context.device_ctrl;
    stop = context.stop_signal;
    cudaStream_t service;
    check(cudaStreamCreate(&service));
    serve<<<1, 32, 0, service>>>(array);
#else
    Controller controller("dlrm_bam", 1, 0, 64, 1);
    std::vector<Controller*> controllers{&controller};
    page_cache_t cache(4096, slots, 0, controller, 64, controllers);
    uint64_t words = uint64_t(table_rows) * width;
    range_t<uint32_t> range(0, words, 0, table_pages, 0, 4096, &cache, 0);
    std::vector<range_t<uint32_t>*> ranges{&range};
    array_t<uint32_t> storage(words, 0, ranges, 0);
    auto* array = storage.d_array_ptr;
#endif

    marker<<<1, 1, 0, app>>>(timer, nullptr);
    const unsigned vector_blocks = (batch * width + 127) / 128;
    for (unsigned step = 0; step <= epochs; ++step) {
#if DLRM_AGILE
        // The artifact queues prefetch for n before computing minibatch n-1.
        if (prefetch && step < epochs)
            prefetch_embedding_kernel<<<(batch * sparse + 127) / 128, 128, 0, app>>>(
                array, dev_ids + step * batch * sparse, 0, batch, sparse, width);
#endif
        if (!step) continue;
        unsigned row = (step - 1) * batch;
        project<<<vector_blocks, 128, 0, app>>>(dev_inputs + row * dense, projected, batch, width);
        mean_embedding_kernel<<<vector_blocks, 128, 0, app>>>(
            array, dev_ids + row * sparse, means, 0, batch, sparse, width);
        concate_kernel<<<1, 128, 0, app>>>(projected, means, output + row * 2 * width, batch, width);
    }
    marker<<<1, 1, 0, app>>>(timer + 1, stop);
    check(cudaGetLastError());
    check(cudaDeviceSynchronize());
    check(cudaMemcpy(results.data(), output, results.size() * sizeof(float), cudaMemcpyDeviceToHost));
    check(cudaMemcpy(ticks.data(), timer, sizeof(unsigned long long) * 2, cudaMemcpyDeviceToHost));
    unsigned errors = 0;
    for (unsigned row = 0; row < epochs * batch; ++row) {
        for (unsigned d = 0; d < width; ++d) {
            float mean = 0, projection = 0;
            for (unsigned i = 0; i < sparse; ++i) {
                unsigned id = ids[row * sparse + i];
                mean += (int((id * 47 + d * 7) % 101) - 50) * 0.125f;
            }
            for (unsigned i = 0; i < dense; ++i)
                projection += inputs[row * dense + i] * weight(i, d);
            float value = results[row * 2 * width + d];
            errors += !(std::isfinite(value) && std::abs(value - mean / sparse) <= 1e-5f);
            errors += results[row * 2 * width + width + d] != std::fmax(0.0f, projection);
        }
    }
    printf("DLRM_RESULT mode=%s batch=%u width=%u checked=%zu errors=%u cycles=%llu\n",
           mode.c_str(), batch, width, results.size(), errors, (ticks[1] - ticks[0]) / 4);
    check(cudaStreamDestroy(app));
#if DLRM_AGILE
    check(cudaStreamDestroy(service));
    context.close();
#endif
    for (void* ptr : std::vector<void*>{dev_ids, dev_inputs, output, means, projected, timer})
        check(cudaFree(ptr));
    return errors || ticks[1] <= ticks[0] ? 1 : 0;
}

}  // namespace

int main(int argc, char** argv) {
    try {
        if (argc != 4) throw std::invalid_argument("expected MODE BATCH WIDTH");
        return run(argv[1], std::stoul(argv[2]), std::stoul(argv[3]));
    } catch (const std::exception& error) {
        std::fprintf(stderr, "DLRM: %s\n", error.what());
        return 1;
    }
}
