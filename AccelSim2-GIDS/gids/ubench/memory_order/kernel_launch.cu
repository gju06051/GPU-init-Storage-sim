// What a kernel launch costs on the GPU beyond its blocks' work: Nsight Systems' kernel duration of trivial
// kernels (no work, one store, one store per thread) by grid and block size, each launch alone (a device
// synchronize between launches), and the span its blocks run (%globaltimer at the first block's start and the
// last block's end, kernel `span`), so that duration - span is the launch's own cost on the GPU. The validation
// compares the simulator's kernel cycles with these durations (gpu_emulator/a100/analyze_validation.py).
//
//   kernel_launch_gpu [--grids 1,108,216,424,432,1080,4320,10800] [--blocks 32,128,256,1024] [--reps 20]
//
// Run it under `nsys profile -t cuda`; the kernels' names say what they are (empty, store1, fill, span) and
// their launch order is grid-major, block, then kernel, `reps` launches each. The simulator build (-DMO_SIM)
// leaves out `span`. Output: KLAUNCH kernel= grid=
// block= reps= span_ns_med= span_ns_min= (span only) and KLAUNCH_EVENT kernel= grid= block= event_us_med=
// (cudaEvent pairs around each launch, for runs without nsys).
#include <algorithm>
#include <cstdint>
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

__device__ __forceinline__ unsigned long long gtime() {
#ifdef MO_SIM  // the simulator build: no %globaltimer (the span kernel is skipped there)
    return 0;
#else
    unsigned long long t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
    return t;
#endif
}

__global__ void empty() {}

__global__ void store1(unsigned long long* p) {  // the frameworks' set_u64: one thread writes one word
    if (blockIdx.x == 0 && threadIdx.x == 0) *p = 1;
}

__global__ void fill(unsigned* p) {  // the frameworks' fill_i32: every thread writes its word
    p[blockIdx.x * (size_t)blockDim.x + threadIdx.x] = blockIdx.x;
}

// t[0]: earliest block start, t[1]: latest block end (thread 0 of each block, after its block's barrier)
__global__ void span(unsigned long long* t) {
    unsigned long long s = 0;
    if (threadIdx.x == 0) s = gtime();
    __syncthreads();
    if (threadIdx.x == 0) {
        atomicMin(&t[0], s);
        atomicMax(&t[1], gtime());
    }
}

static std::vector<int> ints(const char* s) {
    std::vector<int> v;
    std::stringstream ss(s);
    for (std::string t; std::getline(ss, t, ',');) v.push_back(std::atoi(t.c_str()));
    return v;
}

int main(int argc, char** argv) {
    std::vector<int> grids = {1, 108, 216, 424, 432, 1080, 4320, 10800}, blocks = {32, 128, 256, 1024};
    int reps = 20;
    for (int i = 1; i < argc; i++) {
        std::string f = argv[i];
        if (f == "--grids" && i + 1 < argc) grids = ints(argv[++i]);
        else if (f == "--blocks" && i + 1 < argc) blocks = ints(argv[++i]);
        else if (f == "--reps" && i + 1 < argc) reps = std::atoi(argv[++i]);
        else { std::fprintf(stderr, "usage: %s [--grids a,b] [--blocks a,b] [--reps N]\n", argv[0]); return 2; }
    }
    size_t max_threads = 0;
    for (int g : grids)
        for (int b : blocks) max_threads = std::max(max_threads, (size_t)g * b);
    unsigned long long *word = nullptr, *t = nullptr;
    unsigned* buf = nullptr;
    CK(cudaMalloc(&word, sizeof(unsigned long long)));
    CK(cudaMalloc(&t, 2 * sizeof(unsigned long long)));
    CK(cudaMalloc(&buf, max_threads * sizeof(unsigned)));
    cudaEvent_t a, b;
    CK(cudaEventCreate(&a));
    CK(cudaEventCreate(&b));
    for (int i = 0; i < 3; i++) empty<<<1, 32>>>();  // warm up the context and the module
    CK(cudaDeviceSynchronize());
    const char* names[] = {"empty", "store1", "fill", "span"};
#ifdef MO_SIM
    const int kKernels = 3;  // the simulator's kernel cycles are the reference there
#else
    const int kKernels = 4;
#endif
    for (int g : grids)
        for (int bs : blocks)
            for (int k = 0; k < kKernels; k++) {
                std::vector<double> ev, sp;
                for (int r = 0; r < reps; r++) {
                    if (k == 3) {
                        const unsigned long long init[2] = {~0ull, 0ull};
                        CK(cudaMemcpy(t, init, sizeof(init), cudaMemcpyHostToDevice));
                    }
                    CK(cudaEventRecord(a));
                    if (k == 0) empty<<<g, bs>>>();
                    else if (k == 1) store1<<<g, bs>>>(word);
                    else if (k == 2) fill<<<g, bs>>>(buf);
                    else span<<<g, bs>>>(t);
                    CK(cudaEventRecord(b));
                    CK(cudaGetLastError());
                    CK(cudaDeviceSynchronize());
                    float ms = 0;
                    CK(cudaEventElapsedTime(&ms, a, b));
                    ev.push_back(ms * 1e3);
                    if (k == 3) {
                        unsigned long long h[2];
                        CK(cudaMemcpy(h, t, sizeof(h), cudaMemcpyDeviceToHost));
                        sp.push_back((double)(h[1] - h[0]));
                    }
                }
                std::sort(ev.begin(), ev.end());
                std::printf("KLAUNCH_EVENT kernel=%s grid=%d block=%d reps=%d event_us_med=%.3f\n", names[k], g, bs,
                            reps, ev[ev.size() / 2]);
                if (k == 3) {
                    std::sort(sp.begin(), sp.end());
                    std::printf("KLAUNCH kernel=span grid=%d block=%d reps=%d span_ns_med=%.0f span_ns_min=%.0f\n", g,
                                bs, reps, sp[sp.size() / 2], sp[0]);
                }
                std::fflush(stdout);
            }
    return 0;
}
