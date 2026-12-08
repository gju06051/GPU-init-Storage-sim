// Check the A100's measured intra-warp order at each word while allowing
// other warps to interleave their tickets. "check" expects ascending tickets; "observe" records the disabled path.
#include <cuda_runtime.h>
#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <utility>
#include <vector>

static void check(cudaError_t error) {
  if (error != cudaSuccess) {
    std::fprintf(stderr, "%s\n", cudaGetErrorString(error));
    std::exit(2);
  }
}

__device__ unsigned take_ticket(unsigned* word, unsigned increment) {
  unsigned old;
  asm volatile("atom.add.relaxed.gpu.u32 %0,[%1],%2;"
               : "=r"(old) : "l"(word), "r"(increment) : "memory");
  return old;
}

__device__ unsigned long long take_ticket(unsigned long long* word, unsigned long long increment) {
  unsigned long long old;
  asm volatile("atom.add.relaxed.gpu.u64 %0,[%1],%2;"
               : "=l"(old) : "l"(word), "l"(increment) : "memory");
  return old;
}

template <typename T>
__global__ void ticket_groups(T* words, T* output, unsigned mask,
                              unsigned words_per_warp, unsigned stride) {
  const unsigned tid = blockIdx.x * blockDim.x + threadIdx.x;
  const unsigned lane = threadIdx.x % 32;
  if ((mask >> lane) & 1)
    output[tid] = take_ticket(&words[(lane % words_per_warp) * stride], T(lane + 1));
}

template <typename T>
static bool suite(bool require_ascending) {
  constexpr unsigned blocks = 16, threads = 64, size = blocks * threads;
  T *words, *output;
  check(cudaMalloc(&words, 32 * sizeof(T)));
  check(cudaMalloc(&output, size * sizeof(T)));
  const std::array<unsigned, 3> masks{0xffffffffu, 0xaaaaaaaau, 0x80080822u};
  unsigned verified = 0, interleaved = 0, inversions = 0;
  for (auto mask : masks) {
    // Two nearby words can share one sector. A stride of 16 puts them apart.
    for (unsigned stride : {0u, 1u, 16u}) {
      unsigned count = stride ? 2 : 1;
      check(cudaMemset(words, 0, 32 * sizeof(T)));
      ticket_groups<<<blocks, threads>>>(words, output, mask, count, stride);
      check(cudaGetLastError());
      std::vector<T> values(size);
      check(cudaMemcpy(values.data(), output, size * sizeof(T), cudaMemcpyDeviceToHost));
      std::array<std::vector<std::pair<T,T>>, 2> all;
      for (unsigned start = 0; start < size; start += 32) {
        std::array<std::vector<std::pair<T,T>>, 2> warp;
        for (unsigned lane = 0; lane < 32; ++lane) {
          if (!((mask >> lane) & 1)) continue;
          const unsigned word = lane % count;
          const auto interval = std::make_pair(values[start + lane], T(lane + 1));
          warp[word].push_back(interval);
          all[word].push_back(interval);
        }
        for (const auto& tickets : warp) {
          if (tickets.size() < 2) continue;
          bool contains_gap = false;
          for (unsigned i = 1; i < tickets.size(); ++i) {
            const auto& a = tickets[i-1];
            const auto& b = tickets[i];
            inversions += a.first >= b.first;
            if (require_ascending && a.first >= b.first) {
              std::fprintf(stderr, "width=%zu mask=%x stride=%u warp=%u failed\n",
                           sizeof(T)*8, mask, stride, start/32);
              return false;
            }
            contains_gap |= a.first < b.first ? b.first - a.first > a.second
                                             : a.first - b.first > b.second;
          }
          interleaved += contains_gap;
          ++verified;
        }
      }
      std::array<T, 32> final_words{};
      check(cudaMemcpy(final_words.data(), words, sizeof(final_words), cudaMemcpyDeviceToHost));
      for (unsigned word = 0; word < count; ++word) {
        auto& tickets = all[word];
        std::sort(tickets.begin(), tickets.end());
        T next = 0;
        for (const auto& ticket : tickets) {
          if (ticket.first != next) return false;
          next += ticket.second;
        }
        if (next != final_words[word * stride]) return false;
      }
    }
  }
  check(cudaFree(output));
  check(cudaFree(words));
  std::printf("width=%zu verified_warp_words=%u interleaved=%u inversions=%u\n",
              sizeof(T)*8, verified, interleaved, inversions);
  return true;
}

int main(int argc, char** argv) {
  if (argc != 2 || (std::strcmp(argv[1], "check") && std::strcmp(argv[1], "observe")))
    return 2;
  const bool ascending = !std::strcmp(argv[1], "check");
  return suite<unsigned>(ascending) && suite<unsigned long long>(ascending) ? 0 : 1;
}
