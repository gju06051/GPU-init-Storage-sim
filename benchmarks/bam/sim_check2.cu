// Functional checks of integer/float64 constructs used by the 16, 17 and 23 ports, run
// under the simulator and on a real GPU; the host prints every result. Not a benchmark.
#include <cstdint>
#include <cstdio>

constexpr unsigned kFull = 0xffffffffu;

__global__ void k_convert(const unsigned long long* u, const long long* s, double* out) {
    if (threadIdx.x == 0) {
        for (int i = 0; i < 4; i++) {
            out[i] = (double)u[i];                       // cvt.rn.f64.u64
            out[4 + i] = (double)s[i];                   // cvt.rn.f64.s64
            out[8 + i] = __ddiv_rn((double)u[i], 3.0);  // div.rn.f64
        }
    }
}

// varint decode with a variable 64-bit shift, as snappy_decode does
__global__ void k_varint(const uint8_t* src, unsigned long long* out) {
    uint64_t ip = 0, length = 0;
    if (threadIdx.x == 0)
        for (uint32_t shift = 0;; shift += 7) {
            const uint8_t b = src[ip++];
            length |= (uint64_t)(b & 0x7f) << shift;
            if (b < 0x80) break;
        }
    ip = __shfl_sync(kFull, ip, 0);
    length = __shfl_sync(kFull, length, 0);
    if (threadIdx.x == 5) out[0] = ip, out[1] = length;
}

__global__ void k_shfl64(unsigned long long* out) {
    uint64_t v = threadIdx.x == 0 ? 0x123456789abcdefull : 7;
    v = __shfl_sync(kFull, v, 0);
    double d = threadIdx.x == 0 ? 0.1 : 2.0;
    d = __shfl_sync(kFull, d, 0);
    if (threadIdx.x == 9) out[0] = v, out[1] = (unsigned long long)__double_as_longlong(d);
}

int main() {
    const unsigned long long hu[4] = {1, 986, 32128, 1ull << 40};
    const long long hs[4] = {1, -986, 32128, -(1ll << 40)};
    const uint8_t hv[4] = {0x80, 0x80, 0x04, 0x00};  // varint 65536
    unsigned long long *u, *o2, *o3;
    long long* s;
    double *o1, r1[12];
    uint8_t* v;
    unsigned long long r2[2], r3[2];
    cudaMalloc(&u, sizeof(hu));
    cudaMalloc(&s, sizeof(hs));
    cudaMalloc(&v, sizeof(hv));
    cudaMalloc(&o1, sizeof(r1));
    cudaMalloc(&o2, sizeof(r2));
    cudaMalloc(&o3, sizeof(r3));
    cudaMemcpy(u, hu, sizeof(hu), cudaMemcpyHostToDevice);
    cudaMemcpy(s, hs, sizeof(hs), cudaMemcpyHostToDevice);
    cudaMemcpy(v, hv, sizeof(hv), cudaMemcpyHostToDevice);
    k_convert<<<1, 32>>>(u, s, o1);
    k_varint<<<1, 32>>>(v, o2);
    k_shfl64<<<1, 32>>>(o3);
    cudaMemcpy(r1, o1, sizeof(r1), cudaMemcpyDeviceToHost);
    cudaMemcpy(r2, o2, sizeof(r2), cudaMemcpyDeviceToHost);
    cudaMemcpy(r3, o3, sizeof(r3), cudaMemcpyDeviceToHost);
    for (int i = 0; i < 4; i++)
        printf("SIM_CHECK2 u64->f64 %llu -> %a (want %a) | s64->f64 %lld -> %a (want %a) | u/3 %a (want %a)\n", hu[i],
               r1[i], (double)hu[i], hs[i], r1[4 + i], (double)hs[i], r1[8 + i], (double)hu[i] / 3.0);
    printf("SIM_CHECK2 varint ip %llu length %llu (want 3 65536)\n", r2[0], r2[1]);
    printf("SIM_CHECK2 shfl64 %llx (want 123456789abcdef) double bits %llx (want %llx)\n", r3[0], r3[1],
           (unsigned long long)0x3fb999999999999aull);
    return 0;
}
