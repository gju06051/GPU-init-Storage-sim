#include "page_read_fixture.cuh"
#include "page_cache.h"

#include <vector>

__global__ void bam_page_read(const array_d_t<uint64_t>* array, uint64_t* out,
                              unsigned pages) {
    for (unsigned page = 0; page < pages; ++page) {
        const size_t index = size_t(page) * gd_io::words_per_page + threadIdx.x;
        out[size_t(page) * gd_io::warp_words + threadIdx.x] = array->seq_read(index);
    }
}

int main(int argc, char** argv) {
    try {
        const auto opts = gd_io::page_read_options(argc, argv);
        if (opts.prefetch_pages) throw std::invalid_argument("prefetch is only supported in AGILE mode");
        if (opts.pages > bam_emu::config().capacity_bytes / gd_io::page_bytes)
            throw std::invalid_argument("requested pages exceed the simulated NVMe namespace capacity");
        Controller controller("gd_io_bam", 1, 0, 64, 1);
        std::vector<Controller*> controllers{&controller};
        page_cache_t cache(gd_io::page_bytes, opts.cache_pages, 0, controller, 64, controllers);
        const uint64_t words = uint64_t(opts.pages) * gd_io::words_per_page;
        range_t<uint64_t> range(0, words, 0, opts.pages, 0, gd_io::page_bytes, &cache, 0);
        std::vector<range_t<uint64_t>*> ranges{&range};
        array_t<uint64_t> array(words, 0, ranges, 0);

        std::vector<uint64_t> result(size_t(opts.passes) * opts.pages * gd_io::warp_words);
        uint64_t* device_result;
        const size_t bytes = result.size() * sizeof(uint64_t);
        cuda_err_chk(cudaMalloc(&device_result, bytes));
        cuda_err_chk(cudaMemset(device_result, 0xff, bytes));
        for (unsigned pass = 0; pass < opts.passes; ++pass) {
            auto* dst = device_result + size_t(pass) * opts.pages * gd_io::warp_words;
            bam_page_read<<<1, gd_io::warp_words>>>(array.d_array_ptr, dst, opts.pages);
            cuda_err_chk(cudaGetLastError());
            cuda_err_chk(cudaDeviceSynchronize());
        }
        cuda_err_chk(cudaMemcpy(result.data(), device_result, bytes, cudaMemcpyDeviceToHost));
        cuda_err_chk(cudaFree(device_result));
        return gd_io::verify_page_reads("bam", opts, result.data());
    } catch (const std::exception& e) {
        std::fprintf(stderr, "BaM page_read: %s\n", e.what());
        return 1;
    }
}
