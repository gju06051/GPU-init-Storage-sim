#include <cuda_runtime.h>
#include <gids/storage.hpp>
#include <gids/async.hpp>
#include <cstdio>
#include <cstdlib>

using word = unsigned long long;
constexpr unsigned words = 64;

__device__ bool accepted(gids::async_token t) { return t.value && t.value != ~0ULL; }
__global__ void probe(gids::storage_span<word> storage, word *buffer, unsigned *result, unsigned work) {
  unsigned errors = 0;
  auto a = gids::try_submit_raw(0, 2, storage.async_address(), buffer, 512);
  auto b = gids::try_submit_raw(0, 2, storage.async_address(words), buffer + words, 512);
  if (!accepted(a) || !accepted(b)) { result[0] = 100; return; }
  errors += a.value == b.value;
  auto full = gids::try_submit_raw(0, 2, storage.async_address(words * 2), buffer + words * 2, 512);
  errors += full.value != 0;
  // Useful independent GPU work while both requests are pending.
  unsigned sum = 7;
  for (unsigned i = 0; i < work; ++i) asm volatile("add.u32 %0, %0, 3;" : "+r"(sum));
  result[1] = sum;
  auto other = gids::try_submit_raw(1, 2, storage.async_address(words * 2), buffer + words * 2, 512);
  if (!accepted(other)) { result[0] = 101; return; }
  errors += gids::poll_raw(1, a, false) != -1;
  // Consume in reverse order: the wait is request-specific, not a kernel fence.
  gids::wait_raw(0, b);
  gids::wait_raw(0, a);
  gids::wait_raw(1, other);
  for (unsigned i = 0; i < words * 3; ++i) errors += gids::dma_load(buffer + i) != 17 + i;
  errors += gids::poll_raw(0, a) != -1;  // double consume
  for (unsigned i = 0; i < words; ++i) gids::dma_store(buffer + i, 1000 + i);
  auto write = gids::try_submit_raw(0, 2, storage.async_address(words * 3), buffer, 512, true);
  if (!accepted(write)) { result[0] = 102; return; }
  errors += (write.value & 65535) != (a.value & 65535);
  errors += write.value == a.value;
  errors += gids::poll_raw(0, a) != -1;  // stale generation while CID is live again
  gids::wait_raw(0, write);
  auto reload = gids::try_submit_raw(0, 2, storage.async_address(words * 3), buffer + words, 512);
  if (!accepted(reload)) { result[0] = 103; return; }
  gids::wait_raw(0, reload);
  for (unsigned i = 0; i < words; ++i) errors += gids::dma_load(buffer + words + i) != 1000 + i;
  result[0] = errors;
}

__global__ void ownership(gids::storage_span<word> storage, word *buffer, unsigned *result) {
  __shared__ word token;
  if (threadIdx.x == 0) token = gids::try_submit_raw(0, 2, storage.async_address(), buffer, 512).value;
  __syncthreads();
  if (threadIdx.x == 1) result[0] = gids::poll_raw(0, {token}) == -1 ? 0 : 1;
  __syncthreads();
  if (threadIdx.x == 0) gids::wait_raw(0, {token});
}

__global__ void hardening(gids::storage_span<word> storage, word *buffer,
                          unsigned *result, unsigned mode) {
  const unsigned tid = threadIdx.x + blockIdx.x * blockDim.x;
  unsigned errors = 0;
  word *slot = buffer + tid * words;
  if (mode == 6) for (unsigned i=0; i<words; ++i) gids::dma_store(slot+i, 10000+tid*words+i);
  gids::async_token token{0};
  do {
    token = gids::try_submit_raw(0, 2, storage.async_address(tid*words), slot, 512, mode == 6);
    if (!token.value) __nanosleep(32);
  } while (!token.value);
  if (!accepted(token)) { atomicAdd(result, 100u); return; }
  if (mode == 3) return;  // intentional leak: simulator must drain and report it
  if (mode == 4) {
    errors += gids::cancel_raw(0, token) != 0;
    int state;
    while ((state=gids::poll_raw(0, token)) == 0) __nanosleep(32);
    errors += state != 2;
  } else {
    if (mode == 5) {
      auto race = gids::try_submit_raw(0, 2, storage.async_address(words), slot, 512, true);
      errors += race.value != ~0ULL;
    }
    gids::wait_raw(0, token);
    if (mode == 6) {
      do {
        token = gids::try_submit_raw(0, 2, storage.async_address(tid*words), slot, 512);
        if (!token.value) __nanosleep(32);
      } while (!token.value);
      if (!accepted(token)) { atomicAdd(result, 100u); return; }
      gids::wait_raw(0, token);
    }
    for (unsigned i=0; i<words; ++i)
      errors += gids::dma_load(slot+i) != (mode == 6 ? 10000 : 17)+tid*words+i;
  }
  if (errors) atomicAdd(result, errors);
}

void check(cudaError_t status) {
  if (status != cudaSuccess) { std::fprintf(stderr, "CUDA: %s\n", cudaGetErrorString(status)); std::exit(1); }
}
int main(int argc, char **argv) {
  const unsigned mode = argc > 1 ? std::strtoul(argv[1], nullptr, 10) : 0;
  const unsigned work = argc > 2 ? std::strtoul(argv[2], nullptr, 10) : 0;
  if (mode > 6) return 2;
  const unsigned elements = words * (mode >= 2 ? 64 : 4);
  gids::storage_array<word> data;
  check(data.allocate(elements));
  word initial[words * 64];
  for (unsigned i = 0; i < elements; ++i) initial[i] = 17 + i;
  check(data.upload(initial, elements));
  word *buffer = nullptr; unsigned *result = nullptr;
  check(cudaMalloc(&buffer, elements * sizeof(word)));
  check(cudaMalloc(&result, 2 * sizeof(unsigned)));
  check(cudaMemset(result, 0, 2 * sizeof(unsigned)));
  if (mode >= 2) hardening<<<mode == 6 ? 2 : 1, (mode == 2 || mode == 6) ? 32 : 1>>>(data.span(), buffer, result, mode);
  else if (mode) ownership<<<1, 32>>>(data.span(), buffer, result);
  else probe<<<1, 1>>>(data.span(), buffer, result, work);
  check(cudaGetLastError());
  unsigned out[2] = {};
  check(cudaMemcpy(out, result, sizeof(out), cudaMemcpyDeviceToHost));
  check(cudaDeviceSynchronize());
  std::printf("async_probe mode=%u work=%u errors=%u independent=%u\n", mode, work, out[0], out[1]);
  check(cudaFree(buffer)); check(cudaFree(result)); check(data.release());
  return out[0] ? 1 : 0;
}
