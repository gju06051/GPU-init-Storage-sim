// inst_lat: what one PTX instruction costs a warp, per opcode and type.
//
// ptxas turns some PTX instructions into several SASS instructions (a 64-bit add into IADD3 and
// IADD3.X, a 64-bit compare into two ISETPs, a division into a reciprocal and Newton steps or a
// subroutine call); GPGPU-Sim issues each PTX instruction once with its class's latency. For each
// operation below this measures, on a GPU and in the simulator:
//   lat  one warp, a dependent chain (x = op(x, y, z)): cycles per operation;
//   tp   one block of 1,024 threads on one SM, four independent chains a thread: warp-operations
//        per SM cycle (4 = one a cycle per scheduler).
// y and z are kernel parameters, so ptxas cannot fold them; their values keep x in the range
// that selects the path the name says (div_u64_s: both operands below 2^32; div_u64_b: above;
// div_rn_f64_zero: a zero dividend, ptxas's slow path). Chains ptxas folds anyway (32-bit adds and
// multiplies by the same register, bitwise operations, integer conversions) are left out.
// Output: INST_LAT op= lat_cyc= tp_wops_per_cyc= (one line per operation).
// The simulator build (-DINST_SIM) divides %clock64, which GPGPU-Sim returns as 4 x the core cycle
// count, by 4.
#include <cuda_runtime.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#define DEV __device__ __forceinline__
#ifdef INST_SIM
DEV uint64_t clk() { uint64_t t; asm volatile("mov.u64 %0, %%clock64;" : "=l"(t)::"memory"); return t >> 2; }
#else
DEV uint64_t clk() { uint64_t t; asm volatile("mov.u64 %0, %%clock64;" : "=l"(t)::"memory"); return t; }
#endif

#define CK(x)                                                                                    \
    do {                                                                                         \
        cudaError_t e_ = (x);                                                                    \
        if (e_ != cudaSuccess) {                                                                 \
            std::fprintf(stderr, "%s:%d %s\n", __FILE__, __LINE__, cudaGetErrorString(e_));      \
            std::exit(1);                                                                        \
        }                                                                                        \
    } while (0)

// An operation: x's type and constraint, y's and z's, the PTX (%0 = x, %1 = y, %2 = z), and the
// starting values.
#define OPDEF(NAME, TX_, CX, TY_, CY, TZ_, CZ, ASM, X0, Y0, Z0)                                    \
    struct NAME {                                                                                \
        using TX = TX_;                                                                          \
        using TY = TY_;                                                                          \
        using TZ = TZ_;                                                                          \
        static const char* name() { return #NAME; }                                              \
        DEV static void run(TX& x, TY y, TZ z) { asm volatile(ASM : "+" CX(x) : CY(y), CZ(z)); } \
        static TX x0() { return (TX)(X0); }                                                      \
        static TY y0() { return (TY)(Y0); }                                                      \
        static TZ z0() { return (TZ)(Z0); }                                                      \
    };

using u32 = uint32_t;
using u64 = uint64_t;
using s64 = int64_t;
// 64-bit integers
OPDEF(add_s64, s64, "l", s64, "l", s64, "l", "add.s64 %0, %0, %1;", 1, 1, 0)
OPDEF(mul_lo_s64, s64, "l", s64, "l", s64, "l", "mul.lo.s64 %0, %0, %1;", 3, 1, 0)
OPDEF(mad_lo_s64, s64, "l", s64, "l", s64, "l", "mad.lo.s64 %0, %0, %1, %2;", 3, 1, 0)
OPDEF(mad_wide_u32, u64, "l", u32, "r", u32, "r", "mad.wide.u32 %0, %1, %2, %0;", 1, 3, 5)
OPDEF(shl_b64, u64, "l", u32, "r", u32, "r", "shl.b64 %0, %0, %1;", 3, 0, 0)
OPDEF(shr_u64, u64, "l", u32, "r", u32, "r", "shr.u64 %0, %0, %1;", 3, 0, 0)
OPDEF(setp_selp_u64, u64, "l", u64, "l", u64, "l",
      "{ .reg .pred p; setp.lt.u64 p, %0, %1; selp.b64 %0, %0, %2, p; }", 3, 1ull << 40, 0)
OPDEF(min_u64, u64, "l", u64, "l", u64, "l", "min.u64 %0, %0, %1;", 3, 1ull << 40, 0)
OPDEF(mul_hi_u64, u64, "l", u64, "l", u64, "l", "mul.hi.u64 %0, %0, %1;", 3, ~0ull, 0)
OPDEF(div_u64_s, u64, "l", u64, "l", u64, "l", "div.u64 %0, %0, %1;", 12345, 1, 0)
OPDEF(div_u64_b, u64, "l", u64, "l", u64, "l", "div.u64 %0, %0, %1;", 1ull << 40, 1, 0)
OPDEF(rem_u64_s, u64, "l", u64, "l", u64, "l", "rem.u64 %0, %0, %1;", 12345, 1ull << 31, 0)
OPDEF(rem_u64_b, u64, "l", u64, "l", u64, "l", "rem.u64 %0, %0, %1;", 1ull << 40, 1ull << 41, 0)
OPDEF(div_s64_s, s64, "l", s64, "l", s64, "l", "div.s64 %0, %0, %1;", 12345, 1, 0)
// 32-bit integers
OPDEF(mad_lo_u32, u32, "r", u32, "r", u32, "r", "mad.lo.u32 %0, %0, %1, %2;", 3, 1, 0)
OPDEF(shl_b32, u32, "r", u32, "r", u32, "r", "shl.b32 %0, %0, %1;", 3, 0, 0)
OPDEF(setp_selp_u32, u32, "r", u32, "r", u32, "r",
      "{ .reg .pred p; setp.lt.u32 p, %0, %1; selp.b32 %0, %0, %2, p; }", 3, 1u << 30, 0)
OPDEF(popc_b32, u32, "r", u32, "r", u32, "r", "popc.b32 %0, %0;", 255, 0, 0)
OPDEF(bfe_u32, u32, "r", u32, "r", u32, "r", "bfe.u32 %0, %0, %1, %2;", 3, 0, 32)
OPDEF(mul_hi_u32, u32, "r", u32, "r", u32, "r", "mul.hi.u32 %0, %0, %1;", 3, ~0u, 0)
OPDEF(div_u32, u32, "r", u32, "r", u32, "r", "div.u32 %0, %0, %1;", 12345, 1, 0)
OPDEF(rem_u32, u32, "r", u32, "r", u32, "r", "rem.u32 %0, %0, %1;", 12345, 1u << 31, 0)
// 32-bit floating point
OPDEF(add_f32, float, "f", float, "f", float, "f", "add.rn.f32 %0, %0, %1;", 1.5f, 0.0f, 0.0f)
OPDEF(fma_f32, float, "f", float, "f", float, "f", "fma.rn.f32 %0, %0, %1, %2;", 1.5f, 1.0f, 0.0f)
OPDEF(div_rn_f32, float, "f", float, "f", float, "f", "div.rn.f32 %0, %0, %1;", 3.0f, 1.0f, 0.0f)
OPDEF(div_full_f32, float, "f", float, "f", float, "f", "div.full.f32 %0, %0, %1;", 3.0f, 1.0f, 0.0f)
OPDEF(rcp_rn_f32, float, "f", float, "f", float, "f", "rcp.rn.f32 %0, %0;", 2.0f, 0.0f, 0.0f)
OPDEF(sqrt_rn_f32, float, "f", float, "f", float, "f", "sqrt.rn.f32 %0, %0;", 2.0f, 0.0f, 0.0f)
OPDEF(sin_approx_f32, float, "f", float, "f", float, "f", "sin.approx.f32 %0, %0;", 1.0f, 0.0f, 0.0f)
// 64-bit floating point
OPDEF(add_f64, double, "d", double, "d", double, "d", "add.rn.f64 %0, %0, %1;", 1.5, 0.0, 0.0)
OPDEF(fma_f64, double, "d", double, "d", double, "d", "fma.rn.f64 %0, %0, %1, %2;", 1.5, 1.0, 0.0)
OPDEF(div_rn_f64, double, "d", double, "d", double, "d", "div.rn.f64 %0, %0, %1;", 3.0, 1.0, 0.0)
OPDEF(div_rn_f64_zero, double, "d", double, "d", double, "d", "div.rn.f64 %0, %0, %1;", 0.0, 1.0, 0.0)
OPDEF(rcp_rn_f64, double, "d", double, "d", double, "d", "rcp.rn.f64 %0, %0;", 2.0, 0.0, 0.0)
OPDEF(sqrt_rn_f64, double, "d", double, "d", double, "d", "sqrt.rn.f64 %0, %0;", 2.0, 0.0, 0.0)
OPDEF(cvt_f64_u64, double, "d", double, "d", double, "d",
      "{ .reg .u64 t; cvt.rzi.u64.f64 t, %0; cvt.rn.f64.u64 %0, t; }", 3.0, 0.0, 0.0)
OPDEF(cvt_f64_s32, double, "d", double, "d", double, "d",
      "{ .reg .s32 t; cvt.rzi.s32.f64 t, %0; cvt.rn.f64.s32 %0, t; }", 3.0, 0.0, 0.0)

constexpr int kUnroll = 16;

template <class Op>
__global__ void lat_kernel(typename Op::TX* io, typename Op::TY y, typename Op::TZ z, uint32_t iters,
                           unsigned long long* out) {
    typename Op::TX x = io[threadIdx.x];
    __syncwarp();
    const uint64_t c0 = clk();
    for (uint32_t i = 0; i < iters; i++) {
#pragma unroll
        for (int u = 0; u < kUnroll; u++) Op::run(x, y, z);
    }
    const uint64_t c1 = clk();
    io[threadIdx.x] = x;
    if (threadIdx.x == 0) out[0] = c1 - c0;
}

template <class Op>
__global__ void tp_kernel(typename Op::TX* io, typename Op::TY y, typename Op::TZ z, uint32_t iters,
                          unsigned long long* out) {
    using TX = typename Op::TX;
    TX x0 = io[threadIdx.x], x1 = x0, x2 = x0, x3 = x0;
    __syncthreads();
    const uint64_t c0 = clk();
    for (uint32_t i = 0; i < iters; i++) {
#pragma unroll
        for (int u = 0; u < kUnroll; u++) {
            Op::run(x0, y, z);
            Op::run(x1, y, z);
            Op::run(x2, y, z);
            Op::run(x3, y, z);
        }
    }
    const uint64_t c1 = clk();
    io[threadIdx.x] = x0;
    io[blockDim.x + threadIdx.x] = x1;
    io[2 * blockDim.x + threadIdx.x] = x2;
    io[3 * blockDim.x + threadIdx.x] = x3;
    if ((threadIdx.x & 31) == 0) out[threadIdx.x >> 5] = c1 - c0;
}

struct Result {
    double lat, tp;
};

template <class Op>
Result measure(uint32_t lat_iters, uint32_t tp_iters) {
    using TX = typename Op::TX;
    const int block = 1024, warps = block / 32;
    TX* io = nullptr;
    unsigned long long* out = nullptr;
    CK(cudaMalloc(&io, 4 * block * sizeof(TX)));
    CK(cudaMalloc(&out, warps * sizeof(unsigned long long)));
    std::vector<TX> h(4 * block, Op::x0());
    CK(cudaMemcpy(io, h.data(), h.size() * sizeof(TX), cudaMemcpyHostToDevice));
    std::vector<unsigned long long> span(warps);
    lat_kernel<Op><<<1, 32>>>(io, Op::y0(), Op::z0(), 1, out);  // warm-up: the instruction cache
    CK(cudaDeviceSynchronize());
    CK(cudaMemcpy(io, h.data(), h.size() * sizeof(TX), cudaMemcpyHostToDevice));
    lat_kernel<Op><<<1, 32>>>(io, Op::y0(), Op::z0(), lat_iters, out);
    CK(cudaDeviceSynchronize());
    CK(cudaMemcpy(span.data(), out, sizeof(unsigned long long), cudaMemcpyDeviceToHost));
    Result r;
    r.lat = (double)span[0] / ((double)lat_iters * kUnroll);
    CK(cudaMemcpy(io, h.data(), h.size() * sizeof(TX), cudaMemcpyHostToDevice));
    tp_kernel<Op><<<1, block>>>(io, Op::y0(), Op::z0(), tp_iters, out);
    CK(cudaDeviceSynchronize());
    CK(cudaMemcpy(span.data(), out, warps * sizeof(unsigned long long), cudaMemcpyDeviceToHost));
    unsigned long long longest = 0;
    for (unsigned long long s : span) longest = s > longest ? s : longest;
    r.tp = (double)warps * 4 * tp_iters * kUnroll / (double)longest;
    CK(cudaFree(io));
    CK(cudaFree(out));
    return r;
}

template <class Op>
void one(const std::vector<std::string>& only, uint32_t lat_iters, uint32_t tp_iters) {
    if (!only.empty()) {
        bool want = false;
        for (const auto& o : only) want |= o == Op::name();
        if (!want) return;
    }
    const Result r = measure<Op>(lat_iters, tp_iters);
    std::printf("INST_LAT op=%s lat_cyc=%.2f tp_wops_per_cyc=%.3f\n", Op::name(), r.lat, r.tp);
    std::fflush(stdout);
}

int main(int argc, char** argv) {
    uint32_t lat_iters = 64, tp_iters = 16;
    std::vector<std::string> only;
    for (int i = 1; i < argc; i++) {
        if (!std::strncmp(argv[i], "--lat-iters=", 12)) lat_iters = (uint32_t)std::atoi(argv[i] + 12);
        else if (!std::strncmp(argv[i], "--tp-iters=", 11)) tp_iters = (uint32_t)std::atoi(argv[i] + 11);
        else if (!std::strncmp(argv[i], "--ops=", 6)) {
            std::string s = argv[i] + 6;
            size_t a = 0;
            while (a <= s.size()) {
                const size_t b = s.find(',', a);
                const std::string t = s.substr(a, b == std::string::npos ? std::string::npos : b - a);
                if (!t.empty()) only.push_back(t);
                if (b == std::string::npos) break;
                a = b + 1;
            }
        } else {
            std::fprintf(stderr, "usage: %s [--lat-iters=N] [--tp-iters=N] [--ops=a,b]\n", argv[0]);
            return 2;
        }
    }
#define ONE(N) one<N>(only, lat_iters, tp_iters);
    ONE(add_s64) ONE(mul_lo_s64) ONE(mad_lo_s64) ONE(mad_wide_u32) ONE(shl_b64)
    ONE(shr_u64) ONE(setp_selp_u64) ONE(min_u64) ONE(mul_hi_u64)
    ONE(div_u64_s) ONE(div_u64_b) ONE(rem_u64_s) ONE(rem_u64_b) ONE(div_s64_s)

    ONE(mad_lo_u32) ONE(shl_b32) ONE(setp_selp_u32) ONE(popc_b32) ONE(bfe_u32)
    ONE(mul_hi_u32) ONE(div_u32) ONE(rem_u32)
    ONE(add_f32) ONE(fma_f32) ONE(div_rn_f32) ONE(div_full_f32) ONE(rcp_rn_f32) ONE(sqrt_rn_f32)
    ONE(sin_approx_f32)
    ONE(add_f64) ONE(fma_f64) ONE(div_rn_f64) ONE(div_rn_f64_zero) ONE(rcp_rn_f64) ONE(sqrt_rn_f64)
    ONE(cvt_f64_u64) ONE(cvt_f64_s32)
#undef ONE
    return 0;
}
