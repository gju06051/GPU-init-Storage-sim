#ifndef __BENCHMARK_CTRL_H__
#define __BENCHMARK_CTRL_H__

// GIDS bam_compat shim of BaM include/ctrl.h.
//
// Controller is a record. BaM opens /dev/libnvmN, resets the NVMe controller
// and creates n_qps queue pairs; the shim only VALIDATES the BaM arguments
// against the simulator's resolved GIDS_* environment (queueDepth against
// GIDS_SQ_DEPTH when set) and records numQueues. Its exposed fields
// (ctrl->page_size, ns.lba_data_size, blk_size, n_qps, d_qps, d_ctrl_ptr, the
// counters) carry the values BaM code expects to read. d_ctrl_ptr points at a
// ControllerDeviceRecord (below), not at a byte copy of Controller: the host
// record owns std::string and BufferPtr members and is not memcpy-safe. The
// shim's own device code never dereferences the mirror; BaM's raw-queue
// kernels (block/iodepth-block/readwrite) that would are not built.

#include <cuda_runtime.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

#include "buffer.h"
#include "gids_bam_compat.h"
#include "nvm_admin.h"
#include "nvm_ctrl.h"
#include "nvm_error.h"
#include "nvm_types.h"
#include "nvm_util.h"
#include "queue.h"
#include "util.h"

#define MAX_QUEUES 1024

// Device-visible prefix of the Controller record: the trivially copyable
// subset a BaM kernel reads through Controller** (the raw-queue benchmarks
// read d_qps, n_qps and queue_counter; page_cache.h reads page_size /
// blk_size). Controller derives from it so a kernel's `ctrls[i]->field`
// (compiled against struct Controller) and the device copy of this prefix
// (d_ctrl_ptr) agree on every offset; the host-only members follow in the
// derived class and are never copied to the device. Field values equal the
// host Controller's at construction.
struct ControllerDeviceRecord {
  // BaM keeps these as simt::atomic device counters: queue_counter is bumped
  // by the iodepth-block kernel's queue choice, access_counter by BaM's
  // acquire_page (GIDS owns that accounting, so the shim never bumps it).
  simt::atomic<uint64_t, simt::thread_scope_device> access_counter;
  simt::atomic<uint64_t, simt::thread_scope_device> queue_counter;
  QueuePair *d_qps;  // cudaMalloc'd array of n_qps QueuePair records
  uint32_t page_size;
  uint32_t blk_size;
  uint32_t blk_size_log;
  uint32_t deviceId;
  uint32_t ns_id;
  uint32_t lba_data_size;
  uint16_t n_sqs;
  uint16_t n_cqs;
  uint16_t n_qps;
  uint16_t pad_;
};
static_assert(std::is_trivially_copyable<ControllerDeviceRecord>::value,
              "ControllerDeviceRecord is cudaMemcpy'd to the device");
static_assert(std::is_standard_layout<ControllerDeviceRecord>::value,
              "ControllerDeviceRecord layout must be stable across host and device compiles");

struct Controller : public ControllerDeviceRecord {
  nvm_ctrl_t *ctrl;  // points at ctrl_record below (host memory)
  nvm_aq_ref aq_ref;
  DmaPtr aq_mem;
  struct nvm_ctrl_info info;
  struct nvm_ns_info ns;
  QueuePair **h_qps;
  void *d_ctrl_ptr;  // device copy of the ControllerDeviceRecord prefix
  BufferPtr d_ctrl_buff;

  // Shim-only bookkeeping.
  nvm_ctrl_t ctrl_record;
  std::string device_path;
  uint64_t queue_depth;
  uint64_t requested_queues;

  Controller(const char *path, uint32_t nvmNamespace, uint32_t cudaDevice, uint64_t queueDepth,
             uint64_t numQueues);
  Controller(const Controller &) = delete;
  Controller &operator=(const Controller &) = delete;
  ~Controller();

  void reserveQueues() {}
  void reserveQueues(uint16_t) {}
  void reserveQueues(uint16_t, uint16_t) {}
  void print_reset_stats(void);
  // The record uploaded to d_ctrl_ptr, built from the current field values.
  ControllerDeviceRecord device_record() const;
};

using error = std::runtime_error;
using std::string;

inline void Controller::print_reset_stats(void) {
  std::cout << "------------------------------------" << std::endl;
  std::cout << "#SSDAccesses:\tsimulator-owned (GIDS bam_compat; see the GIDS summary)"
            << std::endl;
  access_counter = 0;
}

inline ControllerDeviceRecord Controller::device_record() const {
  ControllerDeviceRecord record;
  std::memset(&record, 0, sizeof(record));
  record.access_counter = access_counter.load();
  record.queue_counter = queue_counter.load();
  record.d_qps = d_qps;
  record.page_size = page_size;
  record.blk_size = blk_size;
  record.blk_size_log = blk_size_log;
  record.deviceId = deviceId;
  record.ns_id = ns.ns_id;
  record.lba_data_size = static_cast<uint32_t>(ns.lba_data_size);
  record.n_sqs = n_sqs;
  record.n_cqs = n_cqs;
  record.n_qps = n_qps;
  return record;
}

inline Controller::Controller(const char *path, uint32_t ns_id, uint32_t cudaDevice,
                              uint64_t queueDepth, uint64_t numQueues)
    : ControllerDeviceRecord(), ctrl(nullptr), aq_ref(nullptr), info(), ns(), h_qps(nullptr),
      d_ctrl_ptr(nullptr), ctrl_record(), device_path(path ? path : ""),
      queue_depth(queueDepth), requested_queues(numQueues) {
  access_counter = 0;
  queue_counter = 0;
  d_qps = nullptr;
  page_size = 0;
  blk_size = 512;
  blk_size_log = 9;
  deviceId = cudaDevice;
  n_sqs = n_cqs = n_qps = 0;
  // Controller is the first shim object every benchmark builds: reject a
  // misspelt GIDS_BAM_COMPAT_* boolean here rather than at the first mismatch.
  gids_bam_compat::check_environment_booleans();
  if (numQueues == 0)
    throw error("GIDS bam_compat: Controller numQueues must be at least 1");
  if (queueDepth == 0)
    throw error("GIDS bam_compat: Controller queueDepth must be at least 1");
  bool depth_set = false;
  const uint64_t configured_depth = gids_bam_compat::env_u64("GIDS_SQ_DEPTH", 0, &depth_set);
  if (depth_set && configured_depth != queueDepth)
    gids_bam_compat::fail_validation(
        "Controller queueDepth " + std::to_string(queueDepth) + " does not match GIDS_SQ_DEPTH=" +
        std::to_string(configured_depth) +
        " (the simulator is configured by the environment, not by BaM arguments)");

  page_size = static_cast<uint32_t>(gids_bam_compat::configured_page_size());
  ctrl_record.page_size = page_size;
  ctrl_record.dstrd = 0;
  ctrl_record.timeout = 0;
  ctrl_record.max_qs = 65536;
  ctrl_record.mm_size = 0;
  ctrl_record.mm_ptr = nullptr;
  ctrl = &ctrl_record;

  info.page_size = page_size;
  info.max_entries = 65535;
  info.cq_entry_size = sizeof(nvm_cpl_t);
  info.sq_entry_size = sizeof(nvm_cmd_t);
  info.max_data_size = page_size;
  info.max_data_pages = 1;
  ns.ns_id = ns_id;
  ns.lba_data_size = blk_size;

  const uint64_t limited = std::min<uint64_t>(numQueues, MAX_QUEUES);
  n_sqs = n_cqs = n_qps = static_cast<uint16_t>(limited);
  if (limited != numQueues)
    gids_bam_compat::info("Controller numQueues " + std::to_string(numQueues) +
                          " limited to MAX_QUEUES=" + std::to_string(MAX_QUEUES));

  h_qps = new QueuePair *[n_qps];
  for (size_t i = 0; i < n_qps; i++) h_qps[i] = nullptr;
  cudaError_t err = cudaMalloc(reinterpret_cast<void **>(&d_qps), sizeof(QueuePair) * n_qps);
  if (err != cudaSuccess) {
    delete[] h_qps;
    h_qps = nullptr;
    throw error(string("GIDS bam_compat: Controller queue-pair allocation failed: ") +
                gids_bam_compat::cuda_error_text(err));
  }
  const gids_bam_compat::raw_device_t &raw = gids_bam_compat::raw_device();
  const bool async_proxy = gids_bam_compat::env_bool("GIDS_BAM_ALLOW_ASYNC_PROXY", false);
  static unsigned next_async_queue = 0;
  const unsigned async_queue_base = next_async_queue;
  next_async_queue += n_qps;
  if (async_proxy)
    std::fprintf(stderr, "GIDS bam_compat: ASYNC_TRAFFIC_PROXY_ONLY; no request-level completion, payload, or CID ownership guarantee\n");
  for (size_t i = 0; i < n_qps; i++) {
    QueuePair *qp = new QueuePair();  // value-initialised: all fields zero
    qp->pageSize = page_size;
    qp->block_size = blk_size;
    qp->block_size_log = blk_size_log;
    qp->block_size_minus_1 = blk_size - 1;
    qp->nvmNamespace = ns_id;
    qp->qp_id = static_cast<uint16_t>(i + 1);
    qp->queue_depth = queueDepth;
    qp->gids_raw_span = raw.span;
    qp->gids_raw_bytes = raw.bytes;
    qp->gids_raw_payload = raw.payload;
    qp->gids_async_proxy = async_proxy;
    qp->gids_async_queue = async_queue_base + i;
    h_qps[i] = qp;
    cuda_err_chk(cudaMemcpy(d_qps + i, qp, sizeof(QueuePair), cudaMemcpyHostToDevice));
  }

  const ControllerDeviceRecord mirror = device_record();
  d_ctrl_buff = createBuffer(sizeof(ControllerDeviceRecord), cudaDevice);
  d_ctrl_ptr = d_ctrl_buff.get();
  cuda_err_chk(cudaMemcpy(d_ctrl_ptr, &mirror, sizeof(mirror), cudaMemcpyHostToDevice));
}

inline Controller::~Controller() {
  if (d_qps) cudaFree(d_qps);
  if (h_qps) {
    for (size_t i = 0; i < n_qps; i++) delete h_qps[i];
    delete[] h_qps;
  }
}

#endif  // __BENCHMARK_CTRL_H__
