// A cold and a dependent warm read by one warp, then two warps reading a new page.
// The pattern SSD stores word i at offset 8*i. Verify every receiving lane.
#include "page_cache.h"

#include <array>
#include <cstdint>
#include <cstdio>
#include <vector>

constexpr unsigned page_bytes = 4096;
constexpr unsigned words_per_page = page_bytes / sizeof(uint64_t);
constexpr unsigned single_page = 1;
constexpr unsigned shared_page = 2;

__device__ __forceinline__ uint64_t measured_read(array_d_t<uint64_t>* array,
                                                   uint64_t word) {
    // Retained by nvcc in the PTX. The trace maps the next real instruction
    // to the logical access. The comment does not execute on the GPU.
    asm volatile("// GDIO_BAM_REQUEST %0" : "+l"(word) :: "memory");
    return array->seq_read(word);
}

extern "C" __global__ void gdio_bam_single_probe(array_d_t<uint64_t>* array, uint64_t* out) {
    const unsigned lane = threadIdx.x;
    uint64_t word = single_page * words_per_page + lane;
    #pragma unroll 1
    for (unsigned pass = 0; pass < 2; ++pass) {
        const uint64_t value = measured_read(array, word);
        out[pass * warpSize + lane] = value;
        // The next access needs this lane's actual first value, and still
        // addresses the same page. seq_read probes the BaM cache each time.
        word = single_page * words_per_page + ((value + 1) & 31);
    }
}

extern "C" __global__ void gdio_bam_shared_probe(array_d_t<uint64_t>* array, uint64_t* out) {
    const unsigned thread = threadIdx.x;
    const uint64_t word = shared_page * words_per_page + thread;
    out[thread] = measured_read(array, word);
}

int main() {
    cuda_err_chk(cudaSetDevice(0));
    Controller controller("/dev/libnvm0", 1, 0, 1024, 16);
    std::vector<Controller*> controllers{&controller};
    constexpr unsigned pages = 4;
    page_cache_t cache(page_bytes, pages, 0, controller, 64, controllers);
    range_t<uint64_t> range(0, pages * words_per_page, 0, pages, 0, page_bytes, &cache, 0);
    std::vector<range_t<uint64_t>*> ranges{&range};
    array_t<uint64_t> array(pages * words_per_page, 0, ranges, 0);

    std::array<uint64_t, 128> values{};
    uint64_t* out = nullptr;
    cuda_err_chk(cudaMalloc(&out, sizeof(values)));
    cuda_err_chk(cudaMemset(out, 0xff, sizeof(values)));
    gdio_bam_single_probe<<<1, 32>>>(array.d_array_ptr, out);
    cuda_err_chk(cudaGetLastError());
    cuda_err_chk(cudaDeviceSynchronize());
    array.print_reset_stats();
    gdio_bam_shared_probe<<<1, 64>>>(array.d_array_ptr, out + 64);
    cuda_err_chk(cudaGetLastError());
    cuda_err_chk(cudaDeviceSynchronize());
    array.print_reset_stats();
    cuda_err_chk(cudaMemcpy(values.data(), out, sizeof(values), cudaMemcpyDeviceToHost));
    cuda_err_chk(cudaFree(out));
    for (unsigned i = 0; i < values.size(); ++i) {
        const uint64_t expected = i < 32 ? single_page * words_per_page + i :
                                  i < 64 ? single_page * words_per_page + ((i + 1) & 31) :
                                           shared_page * words_per_page + i - 64;
        if (values[i] != expected) {
            std::fprintf(stderr, "payload mismatch output[%u]: expected %llu observed %llu\n",
                         i, (unsigned long long)expected, (unsigned long long)values[i]);
            return 1;
        }
    }
    std::puts("GDIO_BAM_REQUEST_PROBE PASS single=64 shared=64");
    return 0;
}
