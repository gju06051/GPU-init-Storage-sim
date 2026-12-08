// Functional checks of PTX constructs the BaM ports use, run under the simulator.
// Each case writes what it read; the host prints expected vs observed. Not a benchmark.
#include <cstdint>
#include <cstdio>

// s[i - 1] for a runtime i: nvcc emits ld.shared with a negative immediate, [%r+-4].
__global__ void k_shared_neg(const int* idx, int* out) {
    __shared__ int s[64];
    for (int i = threadIdx.x; i < 64; i += blockDim.x) s[i] = 100 + i;
    __syncthreads();
    if (threadIdx.x == 0) {
        const int i = idx[0];
        out[0] = s[i - 1];
        out[1] = s[i];
        out[2] = s[i + 1];
    }
}

// The same through dynamic shared memory and a pointer that walks down (insertion-sort shift).
__global__ void k_shared_shift(const int* idx, int* out) {
    extern __shared__ int d[];
    for (int i = threadIdx.x; i < 64; i += blockDim.x) d[i] = 200 + i;
    __syncthreads();
    if (threadIdx.x == 0) {
        int pos = idx[0];
        while (pos > idx[1]) {
            d[pos] = d[pos - 1];
            pos--;
        }
        d[pos] = -1;
    }
    __syncthreads();
    for (int i = threadIdx.x; i < 64; i += blockDim.x) out[i] = d[i];
}

__global__ void k_global_neg(const int* a, const int* idx, int* out) {
    if (threadIdx.x == 0) {
        const int i = idx[0];
        out[0] = a[i - 1];
        out[1] = a[i - 2];
    }
}

int main() {
    int h_idx[2] = {5, 2}, *idx, *out, *a;
    cudaMalloc(&idx, sizeof(h_idx));
    cudaMalloc(&out, 64 * sizeof(int));
    cudaMalloc(&a, 64 * sizeof(int));
    int h_a[64];
    for (int i = 0; i < 64; i++) h_a[i] = 300 + i;
    cudaMemcpy(idx, h_idx, sizeof(h_idx), cudaMemcpyHostToDevice);
    cudaMemcpy(a, h_a, sizeof(h_a), cudaMemcpyHostToDevice);
    int h[64];
    k_shared_neg<<<1, 32>>>(idx, out);
    cudaMemcpy(h, out, 3 * sizeof(int), cudaMemcpyDeviceToHost);
    std::printf("SIMCHECK shared_neg expect 104 105 106 got %d %d %d\n", h[0], h[1], h[2]);
    k_shared_shift<<<1, 32, 64 * sizeof(int)>>>(idx, out);
    cudaMemcpy(h, out, 64 * sizeof(int), cudaMemcpyDeviceToHost);
    std::printf("SIMCHECK shared_shift expect 200 201 -1 202 203 204 206 got %d %d %d %d %d %d %d\n", h[0], h[1], h[2],
                h[3], h[4], h[5], h[6]);
    k_global_neg<<<1, 32>>>(a, idx, out);
    cudaMemcpy(h, out, 2 * sizeof(int), cudaMemcpyDeviceToHost);
    std::printf("SIMCHECK global_neg expect 304 303 got %d %d\n", h[0], h[1]);
    return 0;
}
