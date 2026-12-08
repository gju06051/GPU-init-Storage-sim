// Fused multiply-add under the simulator: a*b + c where one rounding (fused) and
// two roundings (multiply, then add) differ. Not a benchmark.
#include <cmath>
#include <cstdio>

__global__ void k_fma(const float* f, const double* d, float* of, double* od) {
    if (threadIdx.x == 0) {
        of[0] = __fmaf_rn(f[0], f[1], f[2]);           // fma.rn.f32
        of[1] = f[0] * f[1] + f[2];                    // nvcc contracts to fma.rn.f32 by default
        of[2] = __fadd_rn(__fmul_rn(f[0], f[1]), f[2]);  // mul.rn + add.rn, never fused
        od[0] = __fma_rn(d[0], d[1], d[2]);            // fma.rn.f64
        od[1] = __dadd_rn(__dmul_rn(d[0], d[1]), d[2]);
    }
}

int main() {
    // (1 + 2^-12)^2 - (1 + 2^-11) = 2^-24 exactly; rounding the product first gives 0.
    const float hf[3] = {1.0f + 0x1p-12f, 1.0f + 0x1p-12f, -(1.0f + 0x1p-11f)};
    const double hd[3] = {1.0 + 0x1p-27, 1.0 + 0x1p-27, -(1.0 + 0x1p-26)};
    float *f, *of, rf[3];
    double *d, *od, rd[2];
    cudaMalloc(&f, sizeof(hf));
    cudaMalloc(&d, sizeof(hd));
    cudaMalloc(&of, sizeof(rf));
    cudaMalloc(&od, sizeof(rd));
    cudaMemcpy(f, hf, sizeof(hf), cudaMemcpyHostToDevice);
    cudaMemcpy(d, hd, sizeof(hd), cudaMemcpyHostToDevice);
    k_fma<<<1, 32>>>(f, d, of, od);
    cudaMemcpy(rf, of, sizeof(rf), cudaMemcpyDeviceToHost);
    cudaMemcpy(rd, od, sizeof(rd), cudaMemcpyDeviceToHost);
    printf("FMA_PROBE f32 fused-expected %a  __fmaf_rn %a  a*b+c %a  mul_rn+add_rn %a\n", std::fma(hf[0], hf[1], hf[2]),
           rf[0], rf[1], rf[2]);
    printf("FMA_PROBE f64 fused-expected %a  __fma_rn %a  mul_rn+add_rn %a\n", std::fma(hd[0], hd[1], hd[2]), rd[0],
           rd[1]);
    return 0;
}
