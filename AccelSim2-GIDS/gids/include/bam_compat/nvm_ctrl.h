#ifndef __NVM_CTRL_H__
#define __NVM_CTRL_H__

// GIDS bam_compat shim of BaM include/nvm_ctrl.h. The libnvm controller entry
// points are declared for source compatibility only; nothing in the shim or
// the benchmarks defines or calls them (Controller is a record, see ctrl.h).

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include "nvm_types.h"

#define NVM_CTRL_MEM_MINSIZE 0x2000

int nvm_ctrl_init(nvm_ctrl_t **ctrl, int fd);
int nvm_raw_ctrl_init(nvm_ctrl_t **ctrl, volatile void *mm_ptr, size_t mm_size);
void nvm_ctrl_free(nvm_ctrl_t *ctrl);
int nvm_raw_ctrl_reset(const nvm_ctrl_t *ctrl, uint64_t acq_ioaddr, uint64_t asq_ioaddr);

#endif /* __NVM_CTRL_H__ */
