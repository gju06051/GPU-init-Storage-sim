#include <cuda_runtime.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>

// A sparse cudaMalloc reservation crosses the simulator's 4-GiB boundary;
// only these small buffers are initialized. This is an address-correctness
// regression, not a GIDS performance or hardware-calibration workload.
struct alignas(16) buffer_t {
  std::uint32_t scalar[32];
  std::uint64_t wide[16];
  uint4 vector[8];
  std::uint32_t address32[32];
};

__global__ void address_width_kernel(const buffer_t *input, buffer_t *output,
                                     bool test_address32) {
  __shared__ std::uint32_t shared_control[32];
  const unsigned tid = threadIdx.x;
  std::uint32_t scalar;
  asm volatile("ld.global.u32 %0, [%1];"
               : "=r"(scalar) : "l"(&input->scalar[tid]) : "memory");
  asm volatile("st.global.u32 [%0], %1;"
               : : "l"(&output->scalar[tid]), "r"(scalar) : "memory");
  if (tid < 16) {
    std::uint64_t wide;
    asm volatile("ld.global.u64 %0, [%1];"
                 : "=l"(wide) : "l"(&input->wide[tid]) : "memory");
    asm volatile("st.global.u64 [%0], %1;"
                 : : "l"(&output->wide[tid]), "l"(wide) : "memory");
  }
  if (tid < 8) {
    uint4 value;
    asm volatile("ld.global.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(value.x), "=r"(value.y), "=r"(value.z), "=r"(value.w)
                 : "l"(&input->vector[tid]) : "memory");
    asm volatile("st.global.v4.u32 [%0], {%1,%2,%3,%4};"
                 : : "l"(&output->vector[tid]), "r"(value.x), "r"(value.y),
                     "r"(value.z), "r"(value.w) : "memory");
  }
  if (test_address32) {
    // Explicit .u32 shared-space addresses must retain their old behavior.
    // Recent architectures require 64-bit global pointers, even below 4 GiB.
    std::uint32_t address = static_cast<std::uint32_t>(
        __cvta_generic_to_shared(&shared_control[tid]));
    std::uint32_t value = input->address32[tid];
    asm volatile("st.shared.u32 [%0], %1;"
                 : : "r"(address), "r"(value) : "memory");
    asm volatile("ld.shared.u32 %0, [%1];"
                 : "=r"(value) : "r"(address) : "memory");
    output->address32[tid] = value;
  }
}

static void checked(cudaError_t result, const char *operation) {
  if (result != cudaSuccess) {
    std::fprintf(stderr, "PTX_ADDRESS_WIDTH_ERROR operation=%s cuda=%s\n",
                 operation, cudaGetErrorString(result));
    std::exit(2);
  }
}

static void fill(buffer_t *buffer, std::uint32_t tag) {
  for (unsigned i = 0; i < 32; ++i) {
    buffer->scalar[i] = tag + 19u * i + 1;
    buffer->address32[i] = tag + 37u * i + 7;
  }
  for (unsigned i = 0; i < 16; ++i)
    buffer->wide[i] = (static_cast<std::uint64_t>(tag + i) << 32) | (91u + i);
  for (unsigned i = 0; i < 8; ++i)
    buffer->vector[i] = make_uint4(tag + i, tag + 2 * i + 1,
                                  tag + 3 * i + 2, tag + 4 * i + 3);
}

int main() {
  static_assert(sizeof(buffer_t) == 512, "fixed sparse regression layout");
  constexpr std::uintptr_t boundary = 1ull << 32;
  buffer_t *low_input = nullptr, *low_output = nullptr;
  buffer_t *high_input = nullptr, *high_output = nullptr;
  void *padding = nullptr;
  checked(cudaMalloc(reinterpret_cast<void **>(&low_input), sizeof(buffer_t)),
          "low_input");
  checked(cudaMalloc(reinterpret_cast<void **>(&low_output), sizeof(buffer_t)),
          "low_output");
  const std::uintptr_t next = reinterpret_cast<std::uintptr_t>(low_output) +
                              sizeof(buffer_t);
  if (next >= boundary || next < 0xc0000000ull) {
    std::fprintf(stderr, "PTX_ADDRESS_WIDTH_ERROR simulator_heap_required\n");
    return 2;
  }
  checked(cudaMalloc(&padding, boundary - next), "sparse_boundary_reservation");
  checked(cudaMalloc(reinterpret_cast<void **>(&high_input), sizeof(buffer_t)),
          "high_input");
  checked(cudaMalloc(reinterpret_cast<void **>(&high_output), sizeof(buffer_t)),
          "high_output");
  if (reinterpret_cast<std::uintptr_t>(high_input) != boundary ||
      reinterpret_cast<std::uintptr_t>(high_output) <= boundary) {
    std::fprintf(stderr, "PTX_ADDRESS_WIDTH_ERROR high_allocation_required\n");
    return 2;
  }
  std::printf("PTX_ADDRESS_WIDTH_LAYOUT low_input=0x%llx low_output=0x%llx "
              "high_input=0x%llx high_output=0x%llx padding_bytes=%llu\n",
              static_cast<unsigned long long>(reinterpret_cast<std::uintptr_t>(low_input)),
              static_cast<unsigned long long>(reinterpret_cast<std::uintptr_t>(low_output)),
              static_cast<unsigned long long>(reinterpret_cast<std::uintptr_t>(high_input)),
              static_cast<unsigned long long>(reinterpret_cast<std::uintptr_t>(high_output)),
              static_cast<unsigned long long>(boundary - next));
  std::fflush(stdout);

  buffer_t low{}, high{}, low_result{}, high_result{};
  fill(&low, 0x10000u);
  fill(&high, 0x30000u);
  checked(cudaMemcpy(low_input, &low, sizeof(low), cudaMemcpyHostToDevice), "copy_low");
  checked(cudaMemcpy(high_input, &high, sizeof(high), cudaMemcpyHostToDevice), "copy_high");
  checked(cudaMemset(low_output, 0, sizeof(low)), "clear_low");
  checked(cudaMemset(high_output, 0, sizeof(high)), "clear_high");
  address_width_kernel<<<1, 32>>>(low_input, low_output, true);
  checked(cudaGetLastError(), "launch_low");
  address_width_kernel<<<1, 32>>>(high_input, high_output, false);
  checked(cudaGetLastError(), "launch_high");
  checked(cudaDeviceSynchronize(), "synchronize");
  checked(cudaMemcpy(&low_result, low_output, sizeof(low), cudaMemcpyDeviceToHost), "read_low");
  checked(cudaMemcpy(&high_result, high_output, sizeof(high), cudaMemcpyDeviceToHost), "read_high");
  std::memset(high.address32, 0, sizeof(high.address32));

  const char *names[] = {"low_scalar32", "low_scalar64", "low_vector4",
                         "low_address32", "high_scalar32", "high_scalar64",
                         "high_vector4", "high_untouched_control"};
  unsigned failures = 0;
  for (unsigned i = 0; i < 8; ++i) {
    const unsigned char *expected = reinterpret_cast<const unsigned char *>(i < 4 ? &low : &high);
    const unsigned char *actual = reinterpret_cast<const unsigned char *>(i < 4 ? &low_result : &high_result);
    const bool pass = std::memcmp(expected + (i % 4) * 128,
                                  actual + (i % 4) * 128, 128) == 0;
    std::printf("PTX_ADDRESS_WIDTH_CASE name=%s status=%s\n", names[i], pass ? "PASS" : "FAIL");
    if (!pass) ++failures;
  }
  checked(cudaFree(high_output), "free_high_output");
  checked(cudaFree(high_input), "free_high_input");
  checked(cudaFree(padding), "free_padding");
  checked(cudaFree(low_output), "free_low_output");
  checked(cudaFree(low_input), "free_low_input");
  std::printf("PTX_ADDRESS_WIDTH_RESULT status=%s cases=8 failures=%u\n",
              failures == 0 ? "PASS" : "FAIL", failures);
  std::fflush(stdout);
  return failures == 0 ? 0 : 1;
}
