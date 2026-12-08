// Where a grid's blocks run, launch after launch: each block records %smid. On an A100 the L2 halves' copies only
// help a kernel that re-reads data from the same SMs as the launch that copied it, so this decides whether a warm
// pass finds its cold pass's copies (docs/l2_numa_localization_20261010.md). A different kernel runs between the
// launches, as between a framework's cold and warm passes.
//
//   cta_place_gpu [--grids 108,216,424,432] [--block 128] [--launches 4]
//
// Output: CTA_PLACE grid= block= launch= sms=<SM of block 0>,<SM of block 1>,... and, per grid, CTA_SAME grid=
// launches= same_as_first=<blocks on the same SM in every launch>/<blocks>.
#include <cstdio>
#include <cstdlib>
#include <sstream>
#include <string>
#include <vector>

#define CK(x)                                                                                   \
    do {                                                                                        \
        cudaError_t e_ = (x);                                                                   \
        if (e_ != cudaSuccess) { std::fprintf(stderr, "%s: %s\n", #x, cudaGetErrorString(e_)); std::exit(1); } \
    } while (0)

__device__ __forceinline__ unsigned smid() { unsigned r; asm volatile("mov.u32 %0, %%smid;" : "=r"(r)); return r; }

// Every block stays until all have started (a grid that fits at once), so none is placed after another finished.
__global__ void place(int* sm, unsigned* started, unsigned total) {
    if (threadIdx.x == 0) {
        sm[blockIdx.x] = static_cast<int>(smid());
        atomicAdd(started, 1u);
        while (atomicAdd(started, 0u) < total) {
        }
    }
    __syncthreads();
}

// The kernel between the launches: other SMs, other block counts.
__global__ void other(unsigned* sink) {
    if (threadIdx.x == 0) atomicAdd(sink, smid());
}

int main(int argc, char** argv) {
    std::vector<int> grids = {108, 216, 424, 432};
    int block = 128, launches = 4;
    for (int i = 1; i < argc; i++) {
        std::string f = argv[i];
        if (f == "--block" && i + 1 < argc) block = std::atoi(argv[++i]);
        else if (f == "--launches" && i + 1 < argc) launches = std::atoi(argv[++i]);
        else if (f == "--grids" && i + 1 < argc) {
            grids.clear();
            std::stringstream ss(argv[++i]);
            for (std::string t; std::getline(ss, t, ',');) grids.push_back(std::atoi(t.c_str()));
        } else { std::fprintf(stderr, "usage: %s [--grids a,b] [--block N] [--launches N]\n", argv[0]); return 2; }
    }
    cudaDeviceProp prop;
    CK(cudaGetDeviceProperties(&prop, 0));
    std::printf("CTA_PLACE_GPU name=\"%s\" sms=%d\n", prop.name, prop.multiProcessorCount);
    int* d_sm = nullptr;
    unsigned *d_started = nullptr, *d_sink = nullptr;
    int maxg = 0;
    for (int g : grids) maxg = g > maxg ? g : maxg;
    CK(cudaMalloc(&d_sm, maxg * sizeof(int)));
    CK(cudaMalloc(&d_started, sizeof(unsigned)));
    CK(cudaMalloc(&d_sink, sizeof(unsigned)));
    for (int g : grids) {
        std::vector<std::vector<int>> runs;
        for (int l = 0; l < launches; l++) {
            other<<<37 + 11 * l, 64>>>(d_sink);  // a different kernel before every launch
            CK(cudaMemset(d_started, 0, sizeof(unsigned)));
            CK(cudaMemset(d_sm, 0xff, g * sizeof(int)));
            place<<<g, block>>>(d_sm, d_started, static_cast<unsigned>(g));
            CK(cudaGetLastError());
            CK(cudaDeviceSynchronize());
            std::vector<int> h(g);
            CK(cudaMemcpy(h.data(), d_sm, g * sizeof(int), cudaMemcpyDeviceToHost));
            std::printf("CTA_PLACE grid=%d block=%d launch=%d sms=", g, block, l);
            for (int b = 0; b < g; b++) std::printf(b ? ",%d" : "%d", h[b]);
            std::printf("\n");
            runs.push_back(h);
        }
        int same = 0;
        for (int b = 0; b < g; b++) {
            bool s = true;
            for (int l = 1; l < launches; l++) s = s && runs[l][b] == runs[0][b];
            same += s;
        }
        std::printf("CTA_SAME grid=%d launches=%d same_as_first=%d/%d\n", g, launches, same, g);
        std::fflush(stdout);
    }
    return 0;
}
