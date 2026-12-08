#ifndef __NVM_ERROR_H__
#define __NVM_ERROR_H__

// GIDS bam_compat shim of BaM include/nvm_error.h.

#include <stdint.h>
#include <string.h>

#include "nvm_types.h"
#include "nvm_util.h"

#define NVM_ERR_SCT(cpl) ((uint8_t)_RB(*NVM_CPL_STATUS(cpl), 11, 9))
#define NVM_ERR_SC(cpl) ((uint8_t)_RB(*NVM_CPL_STATUS(cpl), 8, 1))
#define NVM_ERR_DNR(cpl) (!!_RB(*NVM_CPL_STATUS(cpl), 15, 15))
#define NVM_ERR_MORE(cpl) (!!_RB(*NVM_CPL_STATUS(cpl), 14, 14))
#define NVM_ERR_STATUS(cpl) \
  ((int)((cpl) != NULL ? -((NVM_ERR_SCT(cpl) << 8) | NVM_ERR_SC(cpl)) : 0))
#define NVM_ERR_OK(cpl) (!NVM_ERR_SCT(cpl) && !NVM_ERR_SC(cpl))
#define NVM_ERR_PACK(cpl, err) ((int)((err) != 0 ? (err) : NVM_ERR_STATUS(cpl)))
#define NVM_ERR_UNPACK_ERRNO(status) ((status > 0) ? (status) : 0)
#define NVM_ERR_UNPACK_SCT(status) ((status < 0) ? (((-status) >> 8) & 0xff) : 0)
#define NVM_ERR_UNPACK_SC(status) ((status < 0) ? ((-status) & 0xff) : 0)
#define nvm_ok(status) (!(status))

// Positive packed statuses are errnos; negative ones are NVMe completion
// statuses that the shim never produces.
inline const char *nvm_strerror(int status) {
  if (status > 0) return strerror(status);
  if (status == 0) return "Success";
  return "NVMe completion status (not modeled by GIDS bam_compat)";
}

#endif /* __NVM_ERROR_H__ */
