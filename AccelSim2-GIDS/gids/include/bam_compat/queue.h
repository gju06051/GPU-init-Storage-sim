#ifndef __BENCHMARK_QUEUEPAIR_H__
#define __BENCHMARK_QUEUEPAIR_H__

// GIDS bam_compat shim of BaM include/queue.h.
//
// QueuePair is a plain, trivially copyable record. Controller allocates
// n_qps of them on the device (so `ctrl->d_qps + queue` arithmetic in BaM
// sources stays valid) but no queue memory, doorbell or DMA exists behind
// them: the simulator owns the queue pairs it was configured with.

#include <cstdint>
#include <stdexcept>
#include <string>

#include "gids_bam_compat.h"
#include "nvm_types.h"
#include <gids/storage.hpp>

using error = std::runtime_error;
using std::string;

#define MAX_SQ_ENTRIES_64K (64 * 1024 / 64)
#define MAX_CQ_ENTRIES_64K (64 * 1024 / 16)

struct QueuePair {
  uint32_t pageSize;
  uint32_t block_size;
  uint32_t block_size_log;
  uint32_t block_size_minus_1;
  uint32_t nvmNamespace;
  nvm_queue_t sq;
  nvm_queue_t cq;
  uint16_t qp_id;
  uint64_t queue_depth;  // shim: recorded BaM queueDepth (validated by Controller)
  // Shim (M5, raw-queue benchmarks): the registered storage window that
  // stands for this controller's LBA space, so read_data/write_data can
  // address block `lba` as word (lba * block_size) / 8 of the span. Empty
  // when the process runs without GIDS_BAM_RAW_DEVICE_BYTES.
  gids::storage_span<uint64_t> gids_raw_span;
  uint64_t gids_raw_bytes;
  uint32_t gids_raw_payload;  // GIDS_BAM_RAW_PAYLOAD: 0 none, 1 first_word, 2 copy
  uint32_t gids_async_proxy;  // explicit legacy traffic-only opt-in, NOT request completion
  uint32_t gids_async_queue;  // global backend QP index
};

#endif  // __BENCHMARK_QUEUEPAIR_H__
