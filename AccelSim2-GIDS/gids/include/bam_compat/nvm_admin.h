#ifndef __NVM_ADMIN_H__
#define __NVM_ADMIN_H__

// GIDS bam_compat shim of BaM include/nvm_admin.h. Declarations only: the
// admin queue is not modeled and the benchmarks never call these directly.

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include "nvm_types.h"

int nvm_admin_ctrl_info(nvm_aq_ref ref, struct nvm_ctrl_info *info, void *buffer, uint64_t ioaddr);
int nvm_admin_ns_info(nvm_aq_ref ref, struct nvm_ns_info *info, uint32_t ns_id, void *buffer,
                      uint64_t ioaddr);
int nvm_admin_set_num_queues(nvm_aq_ref ref, uint16_t n_cqs, uint16_t n_sqs);
int nvm_admin_get_num_queues(nvm_aq_ref ref, uint16_t *n_cqs, uint16_t *n_sqs);
int nvm_admin_request_num_queues(nvm_aq_ref ref, uint16_t *n_cqs, uint16_t *n_sqs);
int nvm_admin_cq_create(nvm_aq_ref ref, nvm_queue_t *cq, uint16_t id, const nvm_dma_t *dma,
                        size_t page_offset, size_t qs, bool need_prp = false);
int nvm_admin_cq_delete(nvm_aq_ref ref, nvm_queue_t *cq);
int nvm_admin_sq_create(nvm_aq_ref ref, nvm_queue_t *sq, const nvm_queue_t *cq, uint16_t id,
                        const nvm_dma_t *dma, size_t page_offset, size_t qs,
                        bool need_prp = false);
int nvm_admin_sq_delete(nvm_aq_ref ref, nvm_queue_t *sq, const nvm_queue_t *cq);
int nvm_admin_get_log_page(nvm_aq_ref ref, uint32_t ns_id, void *ptr, uint64_t ioaddr,
                           uint8_t log_id, uint64_t log_offset);

#endif /* __NVM_ADMIN_H__ */
