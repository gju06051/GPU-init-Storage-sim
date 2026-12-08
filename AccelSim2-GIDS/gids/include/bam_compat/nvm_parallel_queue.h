#ifndef __NVM_PARALLEL_QUEUE_H_
#define __NVM_PARALLEL_QUEUE_H_

// GIDS bam_compat shim of BaM include/nvm_parallel_queue.h.
//
// BaM's lock-free device-side queue protocol (tickets, cid allocation,
// completion polling) has no counterpart in GIDS: request issue and completion
// are simulator-owned. The entry points compile and trap when executed.

#include "host_util.h"
#include "nvm_types.h"
#include "nvm_util.h"

#define LOCKED 1
#define UNLOCKED 0

__forceinline__ __device__ uint64_t get_id(uint64_t x, uint64_t y) { return (x >> y) * 2; }

inline __device__ uint16_t get_cid(nvm_queue_t *sq) {
  (void)sq;
  GIDS_BAM_COMPAT_TRAP("get_cid: BaM raw-queue command ids are not modeled by GIDS");
  return 0;
}

inline __device__ void put_cid(nvm_queue_t *sq, uint16_t id) {
  (void)sq;
  (void)id;
  GIDS_BAM_COMPAT_TRAP("put_cid: BaM raw-queue command ids are not modeled by GIDS");
}

inline __device__ uint16_t sq_enqueue(nvm_queue_t *sq, nvm_cmd_t *cmd,
                                      simt::atomic<uint64_t, simt::thread_scope_device> *pc_tail = nullptr,
                                      uint64_t *cur_pc_tail = nullptr) {
  (void)sq;
  (void)cmd;
  (void)pc_tail;
  (void)cur_pc_tail;
  GIDS_BAM_COMPAT_TRAP("sq_enqueue: BaM raw submission queues are not modeled by GIDS");
  return 0;
}

inline __device__ void sq_dequeue(nvm_queue_t *sq, uint16_t pos) {
  (void)sq;
  (void)pos;
  GIDS_BAM_COMPAT_TRAP("sq_dequeue: BaM raw submission queues are not modeled by GIDS");
}

inline __device__ uint32_t cq_poll(nvm_queue_t *cq, uint16_t search_cid, uint32_t *loc_ = nullptr,
                                   uint32_t *cq_head = nullptr) {
  (void)cq;
  (void)search_cid;
  (void)loc_;
  (void)cq_head;
  GIDS_BAM_COMPAT_TRAP("cq_poll: BaM raw completion queues are not modeled by GIDS");
  return 0;
}

inline __device__ void cq_dequeue(nvm_queue_t *cq, uint16_t pos, nvm_queue_t *sq = nullptr,
                                  uint32_t loc_ = 0, uint32_t cur_head_ = 0) {
  (void)cq;
  (void)pos;
  (void)sq;
  (void)loc_;
  (void)cur_head_;
  GIDS_BAM_COMPAT_TRAP("cq_dequeue: BaM raw completion queues are not modeled by GIDS");
}

#endif /* __NVM_PARALLEL_QUEUE_H_ */
