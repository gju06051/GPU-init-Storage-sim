// A100 returning-OR calibration regression. Verify operands and destinations
// through the actual global atomic callbacks, including competing warps.
#include <cuda_runtime.h>
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

using Word = uint32_t;
struct Reply { Word prior, bit, address; };
enum Shape { SingleWarp, SparseWarp, FourWarps, TwoWords, PrivateWords };
constexpr int kWords = 128;
constexpr int kCtas = 4;
void check(cudaError_t result) {
  if (result != cudaSuccess) {
    std::fprintf(stderr, "%s\n", cudaGetErrorString(result));
    std::exit(2);
  }
}

__global__ void issue(Shape shape, Word *words, Reply *replies) {
  unsigned t = threadIdx.x, lane = t % 32, warp = t / 32;
  // A bit unique to each active lane makes every prior value independently
  // identifiable even when four warps interleave at the same word.
  bool active = shape == FourWarps ? lane / 8 == warp : warp == 0;
  if (shape == SparseWarp) active = active && (0x55a50f0fu & (1u << lane));
  unsigned word = shape == PrivateWords ? t : shape == TwoWords ? lane % 2 : 0;
  Word prior = 0, bit = active ? 1u << lane : 0;
  if (active) {
    Word *addr = words + blockIdx.x * kWords + word;
    if (shape == FourWarps) {
      // BaM also uses the generic-address spelling with a global address.
      asm volatile("atom.or.acquire.gpu.b32 %0, [%1], %2;"
                   : "=r"(prior) : "l"(addr), "r"(bit) : "memory");
    } else {
      asm volatile("atom.acquire.gpu.global.or.b32 %0, [%1], %2;"
                   : "=r"(prior) : "l"(addr), "r"(bit) : "memory");
    }
  }
  replies[blockIdx.x * blockDim.x + t] = {prior, bit, word};
}

bool verify_cta(Shape shape, int cta, bool require_order, const Reply *replies,
                const Word *final_values) {
  std::vector<std::vector<const Reply *>> words(kWords);
  int last_rank[4] = {-1, -1, -1, -1};
  for (unsigned tid = 0; tid < kWords; ++tid) {
    const unsigned lane = tid % 32, warp = tid / 32;
    bool active = shape == FourWarps ? lane / 8 == warp : warp == 0;
    if (shape == SparseWarp) active = active && (0x55a50f0fu & (1u << lane));
    const Word bit = active ? 1u << lane : 0;
    const unsigned index = shape == PrivateWords ? tid : shape == TwoWords ? lane % 2 : 0;
    const Reply &r = replies[tid];
    if (r.bit != bit || r.address != index || (!active && r.prior != 0)) return false;
    if (!active) continue;

    const int rank = __builtin_popcount(r.prior);
    if (require_order && shape <= FourWarps && rank <= last_rank[warp]) return false;
    last_rank[warp] = rank;
    words[r.address].push_back(&r);
    std::printf("result,%u,%d,%u,%u,%08x,%08x\n", unsigned(shape), cta, tid,
                r.address, r.bit, r.prior);
  }

  for (int index = 0; index < kWords; ++index) {
    auto &order = words[index];
    std::sort(order.begin(), order.end(), [](const Reply *a, const Reply *b) {
      return __builtin_popcount(a->prior) < __builtin_popcount(b->prior);
    });
    Word expected = 0;
    for (const Reply *r : order) {
      if (r->prior != expected || (r->prior & r->bit) != 0) return false;
      expected |= r->bit;
    }
    if (final_values[index] != expected) return false;
  }
  return true;
}

int main(int argc, char **argv) {
  if (argc != 2 || (std::strcmp(argv[1], "0") != 0 && std::strcmp(argv[1], "1") != 0)) {
    std::fprintf(stderr, "usage: %s 0|1 (check calibrated lane order)\n", argv[0]);
    return 2;
  }
  // 1 tests the calibrated order; 0 accepts every legal same-word ordering.
  const bool require_order = std::atoi(argv[1]) == 1;
  Word *words;
  Reply *replies;
  std::vector<Word> final_values(kCtas * kWords);
  std::vector<Reply> returned(kCtas * kWords);
  const size_t word_bytes = final_values.size() * sizeof(Word);
  const size_t reply_bytes = returned.size() * sizeof(Reply);
  check(cudaMalloc(&words, word_bytes));
  check(cudaMalloc(&replies, reply_bytes));
  for (Shape shape : {SingleWarp, SparseWarp, FourWarps, TwoWords, PrivateWords}) {
    check(cudaMemset(words, 0, word_bytes));
    issue<<<kCtas, kWords>>>(shape, words, replies);
    check(cudaGetLastError());
    check(cudaDeviceSynchronize());
    check(cudaMemcpy(final_values.data(), words, word_bytes, cudaMemcpyDeviceToHost));
    check(cudaMemcpy(returned.data(), replies, reply_bytes, cudaMemcpyDeviceToHost));
    for (int cta = 0; cta < kCtas; ++cta) {
      if (!verify_cta(shape, cta, require_order, &returned[cta * kWords],
                      &final_values[cta * kWords])) {
        std::fprintf(stderr, "unexpected operand, return order or final value: shape %u CTA %d\n",
                     unsigned(shape), cta);
        return 3;
      }
    }
  }
  check(cudaFree(words));
  check(cudaFree(replies));
  std::puts("all OR operands, prior values and final words verified");
}
