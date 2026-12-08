// Functional checks for reds (atomics without a destination), 2026-10-03.
// Every printed value is independent of the threads' interleaving, so the simulator
// must print exactly what the GPU prints. Prefix RED_PROBE.
// usage: red_probe [skip_predicated]   (any argument: skip the predicated kernels)
#include <cstdint>
#include <cstdio>
#include <cstdlib>

#define DEV __device__ __forceinline__
DEV void red_add_u64(unsigned long long* p, unsigned long long v) { asm volatile("red.global.add.u64 [%0], %1;" ::"l"(p), "l"(v) : "memory"); }
DEV unsigned long long ld_vol(const unsigned long long* p) { unsigned long long v; asm volatile("ld.volatile.global.u64 %0, [%1];" : "=l"(v) : "l"(p) : "memory"); return v; }

// 1. one thread: each red is visible to the same thread's next load
__global__ void k_self(unsigned long long* x, float* f, int* m, unsigned long long* b, unsigned* bad) {
    unsigned miss = 0;
    for (int i = 0; i < 64; i++) {
        atomicAdd(x, 1ull);  // red.global.add.u64
        if (ld_vol(x) != (unsigned long long)(i + 1)) miss++;
        atomicAdd(f, 0.5f);  // red.global.add.f32
        if (*(volatile float*)f != 0.5f * (i + 1)) miss++;
        atomicMax(m, i * 3);  // red.global.max.s32
        if (*(volatile int*)m != i * 3) miss++;
        atomicOr(b, 1ull << i);  // red.global.or.b64
        if (*(volatile unsigned long long*)b != (i == 63 ? ~0ull : (2ull << i) - 1)) miss++;
    }
    bad[0] = miss;
}

// 2. histogram over many threads: unused-result atomicAdd/atomicXor/atomicMin
__global__ void k_hist(unsigned* bins, unsigned long long* big, unsigned* x, int* mn, double* d) {
    const unsigned t = blockIdx.x * blockDim.x + threadIdx.x;
    for (int j = 0; j < 16; j++) {
        atomicAdd(bins + (t * 7 + j) % 64, 1u);
        atomicAdd(big + (t + j) % 8, (unsigned long long)t);
        atomicXor(x + (j & 3), 1u << (t % 32));
        atomicMin(mn + (j & 7), (int)(1000 - t));
        atomicAdd(d, 0.25);
    }
}

// 3. producer / consumer: red, fence, flag; the consumer must see the red
__global__ void k_flag(unsigned long long* data, unsigned long long* flag, unsigned long long* seen) {
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        red_add_u64(data, 5);
        __threadfence();
        asm volatile("st.volatile.global.u64 [%0], %1;" ::"l"(flag), "l"(1ull) : "memory");
    } else if (blockIdx.x == 1 && threadIdx.x == 0) {
        while (ld_vol(flag) == 0) {
        }
        __threadfence();
        seen[0] = ld_vol(data);
    }
}

// 4. a red, then an atom with a result on the same address, same thread
__global__ void k_mix(unsigned long long* x, unsigned long long* olds) {
    for (int i = 0; i < 8; i++) {
        red_add_u64(x, 2);
        olds[i] = atomicAdd(x, 1ull);  // atom: sees 3*i + 2
    }
}

// 5. a predicated red (lanes 0..4 of each warp), as hand-written PTX can have it
__global__ void k_pred(unsigned long long* c) {
    const unsigned lane = threadIdx.x & 31;
    asm volatile("{ .reg .pred p; setp.lt.u32 p, %1, 5; @p red.global.add.u64 [%0], 1; }" ::"l"(c), "r"(lane) : "memory");
}

// 6. a predicated atom with a result (lanes 0..4 of each warp)
__global__ void k_pred_atom(unsigned long long* c, unsigned long long* sink) {
    const unsigned lane = threadIdx.x & 31;
    unsigned long long old = 0;
    asm volatile("{ .reg .pred p; setp.lt.u32 p, %2, 5; @p atom.global.add.u64 %0, [%1], 1; }"
                 : "+l"(old) : "l"(c), "r"(lane) : "memory");
    sink[blockIdx.x * blockDim.x + threadIdx.x] = old;
}

int main(int argc, char** argv) {
    const bool skip_pred = argc > 1;
    unsigned long long *x, *b, *big, *data, *flag, *seen, *olds, *c;
    float* f;
    int *m, *mn;
    unsigned *bad, *bins, *xr;
    double* d;
    cudaMalloc(&x, 8), cudaMalloc(&b, 8), cudaMalloc(&big, 64), cudaMalloc(&data, 8), cudaMalloc(&flag, 8);
    cudaMalloc(&seen, 8), cudaMalloc(&olds, 64), cudaMalloc(&c, 8), cudaMalloc(&f, 4), cudaMalloc(&m, 4);
    cudaMalloc(&mn, 32), cudaMalloc(&bad, 4), cudaMalloc(&bins, 256), cudaMalloc(&xr, 16), cudaMalloc(&d, 8);
    cudaMemset(x, 0, 8), cudaMemset(b, 0, 8), cudaMemset(big, 0, 64), cudaMemset(data, 0, 8), cudaMemset(flag, 0, 8);
    cudaMemset(seen, 0, 8), cudaMemset(olds, 0, 64), cudaMemset(c, 0, 8), cudaMemset(f, 0, 4), cudaMemset(bad, 0, 4);
    cudaMemset(bins, 0, 256), cudaMemset(xr, 0, 16), cudaMemset(d, 0, 8);
    const int big_mn[8] = {1 << 30, 1 << 30, 1 << 30, 1 << 30, 1 << 30, 1 << 30, 1 << 30, 1 << 30};
    const int m0 = -1;
    cudaMemcpy(mn, big_mn, 32, cudaMemcpyHostToDevice), cudaMemcpy(m, &m0, 4, cudaMemcpyHostToDevice);

    k_self<<<1, 1>>>(x, f, m, b, bad);
    k_hist<<<4, 256>>>(bins, big, xr, mn, d);
    k_flag<<<2, 32>>>(data, flag, seen);
    k_mix<<<1, 1>>>(data + 0, olds);  // data is 5 after k_flag
    unsigned long long *c2, *sink;
    cudaMalloc(&c2, 8), cudaMalloc(&sink, 128 * 8), cudaMemset(c2, 0, 8);
    if (!skip_pred) k_pred<<<2, 64>>>(c), k_pred_atom<<<2, 64>>>(c2, sink);
    if (cudaDeviceSynchronize() != cudaSuccess) { printf("RED_PROBE error\n"); return 1; }

    unsigned hbad, hbins[64], hxr[4];
    unsigned long long hx, hb, hbig[8], hseen, holds[8], hc;
    float hf;
    int hm, hmn[8];
    double hd;
    cudaMemcpy(&hbad, bad, 4, cudaMemcpyDeviceToHost), cudaMemcpy(&hx, x, 8, cudaMemcpyDeviceToHost);
    cudaMemcpy(&hb, b, 8, cudaMemcpyDeviceToHost), cudaMemcpy(&hf, f, 4, cudaMemcpyDeviceToHost);
    cudaMemcpy(&hm, m, 4, cudaMemcpyDeviceToHost), cudaMemcpy(hbins, bins, 256, cudaMemcpyDeviceToHost);
    cudaMemcpy(hbig, big, 64, cudaMemcpyDeviceToHost), cudaMemcpy(hxr, xr, 16, cudaMemcpyDeviceToHost);
    cudaMemcpy(hmn, mn, 32, cudaMemcpyDeviceToHost), cudaMemcpy(&hd, d, 8, cudaMemcpyDeviceToHost);
    cudaMemcpy(&hseen, seen, 8, cudaMemcpyDeviceToHost), cudaMemcpy(holds, olds, 64, cudaMemcpyDeviceToHost);
    cudaMemcpy(&hc, c, 8, cudaMemcpyDeviceToHost);
    printf("RED_PROBE self misses=%u x=%llu f=%.1f m=%d b=%llx\n", hbad, hx, hf, hm, hb);
    unsigned long long bsum = 0;
    for (int i = 0; i < 64; i++) bsum = bsum * 31 + hbins[i];
    printf("RED_PROBE hist bins[0]=%u bins[63]=%u hash=%llu big=%llu,%llu,%llu,%llu,%llu,%llu,%llu,%llu\n", hbins[0],
           hbins[63], bsum, hbig[0], hbig[1], hbig[2], hbig[3], hbig[4], hbig[5], hbig[6], hbig[7]);
    printf("RED_PROBE hist xor=%x,%x,%x,%x min=%d,%d,%d,%d,%d,%d,%d,%d d=%.2f\n", hxr[0], hxr[1], hxr[2], hxr[3], hmn[0],
           hmn[1], hmn[2], hmn[3], hmn[4], hmn[5], hmn[6], hmn[7], hd);
    printf("RED_PROBE flag seen=%llu\n", hseen);
    printf("RED_PROBE mix olds=%llu,%llu,%llu,%llu,%llu,%llu,%llu,%llu\n", holds[0], holds[1], holds[2], holds[3],
           holds[4], holds[5], holds[6], holds[7]);
    unsigned long long hc2 = 0;
    cudaMemcpy(&hc2, c2, 8, cudaMemcpyDeviceToHost);
    if (!skip_pred) printf("RED_PROBE pred red=%llu atom=%llu\n", hc, hc2);
    return 0;
}
