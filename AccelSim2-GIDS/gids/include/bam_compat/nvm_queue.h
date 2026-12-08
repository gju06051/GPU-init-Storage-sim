#ifndef __NVM_QUEUE_H__
#define __NVM_QUEUE_H__

// GIDS bam_compat shim of BaM include/nvm_queue.h.
//
// The raw NVMe queue primitives have no model in GIDS: the simulator issues
// and completes storage requests on behalf of the typed storage loads. The
// functions below exist so BaM sources compile; executing one traps with a
// message naming the missing raw-queue model.

#include <errno.h>
#include <stdbool.h>
#include <stdint.h>

#include "nvm_types.h"
#include "nvm_util.h"

__host__ __device__ static inline nvm_cmd_t *nvm_sq_enqueue(nvm_queue_t *sq) {
  (void)sq;
  GIDS_BAM_COMPAT_TRAP("nvm_sq_enqueue: raw NVMe submission queues are not modeled by GIDS");
  return nullptr;
}

__host__ __device__ static inline nvm_cpl_t *nvm_cq_poll(const nvm_queue_t *cq) {
  (void)cq;
  GIDS_BAM_COMPAT_TRAP("nvm_cq_poll: raw NVMe completion queues are not modeled by GIDS");
  return nullptr;
}

__host__ __device__ static inline nvm_cpl_t *nvm_cq_dequeue(nvm_queue_t *cq) {
  (void)cq;
  GIDS_BAM_COMPAT_TRAP("nvm_cq_dequeue: raw NVMe completion queues are not modeled by GIDS");
  return nullptr;
}

__host__ __device__ static inline void nvm_sq_submit(nvm_queue_t *sq) {
  (void)sq;
  GIDS_BAM_COMPAT_TRAP("nvm_sq_submit: NVMe doorbells are not modeled by GIDS");
}

__host__ __device__ static inline void nvm_sq_update(nvm_queue_t *sq) {
  (void)sq;
  GIDS_BAM_COMPAT_TRAP("nvm_sq_update: raw NVMe submission queues are not modeled by GIDS");
}

__host__ __device__ static inline void nvm_cq_update(nvm_queue_t *cq) {
  (void)cq;
  GIDS_BAM_COMPAT_TRAP("nvm_cq_update: NVMe doorbells are not modeled by GIDS");
}

#endif /* __NVM_QUEUE_H__ */
