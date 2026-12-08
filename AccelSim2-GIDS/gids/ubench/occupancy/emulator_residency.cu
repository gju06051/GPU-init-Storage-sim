// Check actual CTA placement through the simulated NVMe controller lifecycle.
// The A100 reference has 108 SMs, one per cluster, with an even-first CTA order.
#include <cuda_runtime.h>
#include <dlfcn.h>

#include <array>
#include <cstdio>
#include <cstdlib>
#include <cstring>

#include "gids/nvme_sim_abi.h"

constexpr unsigned kSms = 108;

static void check(cudaError_t status) {
  if (status != cudaSuccess) {
    std::fprintf(stderr, "CUDA error: %s\n", cudaGetErrorString(status));
    std::exit(1);
  }
}

__device__ static unsigned smid() {
  unsigned id;
  asm volatile("mov.u32 %0, %%smid;" : "=r"(id));
  return id;
}

__global__ void place(unsigned *ids) {
  if (threadIdx.x == 0) ids[blockIdx.x] = smid();
}

// Hold every CTA until all 108 have launched. A grid cap computed with 108
// physical SMs would admit only one CTA on each of 106 available SMs and hang.
__global__ void wave(unsigned *ids, unsigned *started) {
  if (threadIdx.x == 0) {
    ids[blockIdx.x] = smid();
    atomicAdd(started, 1u);
    while (atomicAdd(started, 0u) < gridDim.x) {}
  }
  __syncthreads();
}

static unsigned expected_smid(unsigned index) {
  return (index % (kSms / 2)) * 2 + index / (kSms / 2);
}

static void check_placement(const char *phase, unsigned *device_ids,
                            unsigned reserved) {
  std::array<unsigned, 64> host{};
  place<<<host.size(), 64>>>(device_ids);
  check(cudaGetLastError());
  check(cudaMemcpy(host.data(), device_ids, sizeof(host), cudaMemcpyDeviceToHost));
  for (unsigned i = 0; i < host.size(); ++i) {
    unsigned expected = expected_smid(i + reserved);
    if (host[i] != expected) {
      std::fprintf(stderr, "%s CTA %u ran on SM %u, expected %u\n", phase, i,
                   host[i], expected);
      std::exit(1);
    }
  }
}

static void check_wave(unsigned *device_ids, unsigned reserved) {
  unsigned *started;
  check(cudaMalloc(&started, sizeof(unsigned)));
  check(cudaMemset(started, 0, sizeof(unsigned)));
  wave<<<kSms, 64>>>(device_ids, started);
  check(cudaGetLastError());
  std::array<unsigned, kSms> host{}, counts{};
  check(cudaMemcpy(host.data(), device_ids, sizeof(host), cudaMemcpyDeviceToHost));
  for (unsigned sm : host) counts.at(sm)++;
  unsigned doubles = 0;
  for (unsigned i = 0; i < kSms; ++i) {
    unsigned count = counts[expected_smid(i)];
    if ((i < reserved) != (count == 0) || count > 2) {
      std::fprintf(stderr, "Unexpected occupancy %u on SM %u\n", count, expected_smid(i));
      std::exit(1);
    }
    if (count == 2) ++doubles;
  }
  if (doubles != reserved) std::exit(1);
  check(cudaFree(started));
}

int main(int argc, char **argv) {
  if (argc != 2 || (std::strcmp(argv[1], "0") && std::strcmp(argv[1], "2"))) {
    std::fprintf(stderr, "usage: emulator_residency_sim 0|2\n");
    return 2;
  }
  unsigned reserved = static_cast<unsigned>(std::atoi(argv[1]));
  auto add = reinterpret_cast<decltype(&gidsSimNvmeRegister)>(
      dlsym(RTLD_DEFAULT, "gidsSimNvmeRegister"));
  auto remove = reinterpret_cast<decltype(&gidsSimNvmeUnregister)>(
      dlsym(RTLD_DEFAULT, "gidsSimNvmeUnregister"));
  if (!add || !remove) return 2;

  unsigned *ids;
  unsigned char *storage;
  check(cudaMalloc(&ids, kSms * sizeof(unsigned)));
  check(cudaMalloc(&storage, 32768));
  check_placement("empty", ids, 0);
  uint64_t handles[2];
  for (int i = 0; i < 2; ++i) {
    uintptr_t base = reinterpret_cast<uintptr_t>(storage + i * 16384);
    gids_nvme_sim_queue queue{};
    queue.sq_addr = base + 8192;
    queue.cq_addr = base + 12288;
    queue.sq_entries = queue.cq_entries = 4;
    queue.qid = 1;
    gids_nvme_sim_controller controller{};
    controller.abi_version = GIDS_NVME_SIM_ABI_VERSION;
    controller.n_queues = 1;
    controller.queues = &queue;
    controller.bar_addr = base;
    controller.bar_bytes = 8192;
    controller.lba_bytes = 512;
    controller.mps = 4096;
    controller.nsid = 1;
    controller.capacity_lbas = 1024;
    controller.name = "placement_probe";
    if (add(&controller, &handles[i]) != GIDS_NVME_SIM_SUCCESS) return 1;
    check_placement(i == 0 ? "first controller" : "second controller", ids, reserved);
  }
  check_wave(ids, reserved);
  if (remove(handles[0]) != GIDS_NVME_SIM_SUCCESS) return 1;
  check_placement("one remaining", ids, reserved);
  if (remove(handles[1]) != GIDS_NVME_SIM_SUCCESS) return 1;
  check_placement("released", ids, 0);
  check(cudaFree(storage));
  check(cudaFree(ids));
  std::printf("EMU_RESIDENCY reserved=%u PASS\n", reserved);
}
