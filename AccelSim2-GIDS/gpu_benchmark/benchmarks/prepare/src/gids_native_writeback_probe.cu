// Bounded mechanism fixture, not an out-of-core workload or hardware oracle.
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <gids/storage.hpp>

using word = unsigned long long;
constexpr unsigned pages = 3;
constexpr unsigned stride = 4096 / sizeof(word);

__global__ void write_probe(gids::storage_span<word> data, unsigned sectors) {
  for (unsigned page = 0; page < pages; ++page)
    for (unsigned sector = 0; sector < sectors; ++sector)
      data.write(page * stride + sector * 4, 101 + page * 7 + sector);
}
__global__ void read_probe(gids::storage_view<word> data, word *out, unsigned sectors) {
  for (unsigned page = 0; page < pages; ++page)
    for (unsigned sector = 0; sector < sectors; ++sector)
      out[page * 4 + sector] = data.read(page * stride + sector * 4);
}
__global__ void flush_window() {}

void check(cudaError_t status) {
  if (status != cudaSuccess) {
    std::fprintf(stderr, "writeback_probe CUDA error: %s\n", cudaGetErrorString(status));
    std::exit(1);
  }
}

int main(int argc, char **argv) {
  const unsigned sectors = argc == 2 ? std::strtoul(argv[1], nullptr, 10) : 0;
  if (sectors != 1 && sectors != 4) return 2;
  gids::storage_array<word> storage;
  check(storage.allocate(pages * stride));
  write_probe<<<1, 1>>>(storage.span(), sectors);
  check(cudaGetLastError());
  check(cudaDeviceSynchronize());
  std::size_t scheduled = 0;
  check(gids::storage_flush(&scheduled));
  flush_window<<<1, 1>>>();
  check(cudaGetLastError());
  check(cudaDeviceSynchronize());
  word *out = nullptr;
  check(cudaMalloc(&out, pages * 4 * sizeof(word)));
  read_probe<<<1, 1>>>(storage.view(), out, sectors);
  check(cudaGetLastError());
  word observed[pages * 4] = {};
  check(cudaMemcpy(observed, out, sizeof(observed), cudaMemcpyDeviceToHost));
  unsigned errors = 0;
  for (unsigned page = 0; page < pages; ++page)
    for (unsigned sector = 0; sector < sectors; ++sector)
      errors += observed[page * 4 + sector] != 101 + page * 7 + sector;
  check(cudaFree(out));
  check(storage.release());
  std::printf("writeback_probe sectors=%u pages=%u flush_scheduled=%zu errors=%u\n",
              sectors, pages, scheduled, errors);
  return errors ? 1 : 0;
}
