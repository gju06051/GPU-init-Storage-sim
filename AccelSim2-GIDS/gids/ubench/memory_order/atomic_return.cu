// Functional regression for returning atomics whose warp may continue before
// the reply: tickets must be unique, dependencies must use the returned value,
// and all outstanding atomics must drain before the kernel exits.
#include <cuda_runtime.h>
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <vector>

#define CHECK(call) do { \
  const cudaError_t error = (call); \
  if (error != cudaSuccess) { \
    std::fprintf(stderr, "%s: %s\n", #call, cudaGetErrorString(error)); \
    std::exit(1); \
  } \
} while (0)

constexpr unsigned threads = 256, rounds = 4, count = threads * rounds;
__global__ void tickets(unsigned *counter, unsigned *values, unsigned *inverse) {
  const unsigned tid = blockIdx.x * blockDim.x + threadIdx.x;
  for (unsigned round = 0; round < rounds; round++) {
    const unsigned slot = tid * rounds + round;
    const unsigned ticket = atomicAdd(counter, 1u);
    values[slot] = ticket;
    inverse[ticket] = slot;
  }
}

int main() {
  unsigned *counter, *values, *inverse;
  CHECK(cudaMalloc(&counter, sizeof(unsigned)));
  CHECK(cudaMalloc(&values, count * sizeof(unsigned)));
  CHECK(cudaMalloc(&inverse, count * sizeof(unsigned)));
  CHECK(cudaMemset(counter, 0, sizeof(unsigned)));
  CHECK(cudaMemset(values, 0xff, count * sizeof(unsigned)));
  CHECK(cudaMemset(inverse, 0xff, count * sizeof(unsigned)));
  tickets<<<2, 128>>>(counter, values, inverse);
  CHECK(cudaGetLastError());
  CHECK(cudaDeviceSynchronize());
  unsigned total = 0;
  std::vector<unsigned> got(count), back(count);
  CHECK(cudaMemcpy(&total, counter, sizeof(unsigned), cudaMemcpyDeviceToHost));
  CHECK(cudaMemcpy(got.data(), values, count * sizeof(unsigned), cudaMemcpyDeviceToHost));
  CHECK(cudaMemcpy(back.data(), inverse, count * sizeof(unsigned), cudaMemcpyDeviceToHost));
  bool ok = total == count;
  for (unsigned slot = 0; slot < count; slot++)
    ok &= got[slot] < count && back[got[slot]] == slot;
  std::sort(got.begin(), got.end());
  for (unsigned i = 0; i < count; i++) ok &= got[i] == i;
  CHECK(cudaFree(counter));
  CHECK(cudaFree(values));
  CHECK(cudaFree(inverse));
  std::printf("ATOMIC_RETURN %s tickets=%u\n", ok ? "PASS" : "FAIL", total);
  return ok ? 0 : 1;
}
