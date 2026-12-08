#include <cuda_runtime.h>
#include <gids/storage.hpp>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

using word = std::uint64_t;

static void checked(cudaError_t result, const char *operation) {
  if (result != cudaSuccess) {
    std::fprintf(stderr, "storage_api: %s failed: %s\n", operation, cudaGetErrorString(result));
    std::exit(2);
  }
}

// Storage objects are explicit; indices, input and output are native pointers.
__global__ void mixed_read(gids::storage_view<word> first,
                           gids::storage_view<word> second,
                           const unsigned *indices, const word *native_input,
                           word *output, unsigned pages, unsigned stride) {
  unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < pages) {
    unsigned index = indices[i];
    output[i] = first.read(index * stride) + second.read(index * stride) + native_input[i];
  }
}

__global__ void native_read(const word *first, const word *second,
                            const unsigned *indices, const word *native_input,
                            word *output, unsigned pages, unsigned stride) {
  unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < pages) {
    unsigned index = indices[i];
    output[i] = first[index * stride] + second[index * stride] + native_input[i];
  }
}

int main(int argc, char **argv) {
  const char *mode = "mixed";
  bool tiny = false;
  for (int i = 1; i < argc; ++i) {
    if (!std::strcmp(argv[i], "--mode") && i + 1 < argc) mode = argv[++i];
    else if (!std::strcmp(argv[i], "--tiny")) tiny = true;
    else { std::fprintf(stderr, "unknown argument: %s\n", argv[i]); return 2; }
  }
  const bool native = !std::strcmp(mode, "native");
  const bool lifecycle = !std::strcmp(mode, "lifecycle");
  if (!native && !lifecycle && std::strcmp(mode, "mixed")) return 2;
  const unsigned pages = tiny ? 1 : 4;
  const unsigned stride = tiny ? 1 : 512;
  const unsigned count = pages * stride;
  std::vector<word> first(count, 0), second(count, 0), host_native(pages), result(pages);
  std::vector<unsigned> host_indices(pages);
  for (unsigned i = 0; i < pages; ++i) {
    first[i * stride] = 11 + i;
    second[i * stride] = 101 + i;
    host_native[i] = 1000 + i;
    host_indices[i] = i;
  }
  gids::storage_array<word> a, b;
  word *native_a = nullptr, *native_b = nullptr, *input = nullptr, *output = nullptr;
  unsigned *indices = nullptr;
  if (native) {
    checked(cudaMalloc(reinterpret_cast<void **>(&native_a), count * sizeof(word)), "native a");
    checked(cudaMalloc(reinterpret_cast<void **>(&native_b), count * sizeof(word)), "native b");
    checked(cudaMemcpy(native_a, first.data(), count * sizeof(word), cudaMemcpyHostToDevice), "init native a");
    checked(cudaMemcpy(native_b, second.data(), count * sizeof(word), cudaMemcpyHostToDevice), "init native b");
  } else {
    checked(a.allocate(count), "storage a.allocate");
    checked(b.allocate(count), "storage b.allocate");
    if (a.storage_offset() == b.storage_offset()) return 3;
    checked(a.upload(first.data(), count), "storage a.upload");
    checked(b.upload(second.data(), count), "storage b.upload");
  }
  checked(cudaMalloc(reinterpret_cast<void **>(&input), pages * sizeof(word)), "native input");
  checked(cudaMalloc(reinterpret_cast<void **>(&output), pages * sizeof(word)), "native output");
  checked(cudaMalloc(reinterpret_cast<void **>(&indices), pages * sizeof(unsigned)), "native indices");
  checked(cudaMemcpy(input, host_native.data(), pages * sizeof(word), cudaMemcpyHostToDevice), "init input");
  checked(cudaMemcpy(indices, host_indices.data(), pages * sizeof(unsigned), cudaMemcpyHostToDevice), "init indices");
  const unsigned rounds = lifecycle ? 2 : 1;
  for (unsigned round = 0; round < rounds; ++round) {
    if (round) {
      const std::uint64_t retired_offset = a.storage_offset();
      checked(a.release(), "storage a.release between kernels");
      checked(a.allocate(count), "storage a.reallocate");
      if (a.storage_offset() <= retired_offset || a.storage_offset() == b.storage_offset()) return 3;
      for (unsigned i = 0; i < pages; ++i) first[i * stride] += 200;
      checked(a.upload(first.data(), count), "storage a.reupload");
    }
    if (native) native_read<<<1, 32>>>(native_a, native_b, indices, input, output, pages, stride);
    else mixed_read<<<1, 32>>>(a.view(), b.view(), indices, input, output, pages, stride);
    checked(cudaGetLastError(), "kernel launch");
    checked(cudaDeviceSynchronize(), "kernel completion");
    checked(cudaMemcpy(result.data(), output, pages * sizeof(word), cudaMemcpyDeviceToHost), "read output");
    for (unsigned i = 0; i < pages; ++i) {
      if (result[i] != first[i * stride] + second[i * stride] + host_native[i]) {
        std::fprintf(stderr, "storage_api mismatch round=%u index=%u actual=%llu\n",
                     round, i, static_cast<unsigned long long>(result[i]));
        return 4;
      }
    }
  }
  if (native) { checked(cudaFree(native_a), "free native a"); checked(cudaFree(native_b), "free native b"); }
  else { checked(a.release(), "storage a.release"); checked(b.release(), "storage b.release"); }
  checked(cudaFree(indices), "free indices");
  checked(cudaFree(input), "free input");
  checked(cudaFree(output), "free output");
  std::printf("GIDS_STORAGE_API_CHECK PASS mode=%s pages=%u rounds=%u storage_reads=%u\n",
              mode, pages, rounds, native ? 0 : pages * rounds * 2);
  return 0;
}
