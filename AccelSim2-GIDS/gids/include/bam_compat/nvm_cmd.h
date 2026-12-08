#ifndef __NVM_COMMAND_H__
#define __NVM_COMMAND_H__

// GIDS bam_compat shim of BaM include/nvm_cmd.h: opcode enums and the pure
// command-building helpers (they only write into an nvm_cmd_t record).

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include "nvm_types.h"
#include "nvm_util.h"

#define NVM_CMD_NS_ALL 0xffffffff
#define NVM_CMD_OPCODE(gen, fun, data) (_WB((gen), 7, 7) | _WB((fun), 6, 2) | _WB((data), 1, 0))

enum nvm_io_command_set {
  NVM_IO_FLUSH = NVM_CMD_OPCODE(0, 0, 0),
  NVM_IO_WRITE = NVM_CMD_OPCODE(0, 0, 1),
  NVM_IO_READ = NVM_CMD_OPCODE(0, 0, 2),
  NVM_IO_WRITE_ZEROES = NVM_CMD_OPCODE(0, 2, 0)
};

enum nvm_admin_command_set {
  NVM_ADMIN_DELETE_SQ = NVM_CMD_OPCODE(0, 0, 0),
  NVM_ADMIN_CREATE_SQ = NVM_CMD_OPCODE(0, 0, 1),
  NVM_ADMIN_GET_LOG_PAGE = NVM_CMD_OPCODE(0, 0, 2),
  NVM_ADMIN_DELETE_CQ = NVM_CMD_OPCODE(0, 1, 0),
  NVM_ADMIN_CREATE_CQ = NVM_CMD_OPCODE(0, 1, 1),
  NVM_ADMIN_IDENTIFY = NVM_CMD_OPCODE(0, 1, 2),
  NVM_ADMIN_ABORT = NVM_CMD_OPCODE(0, 2, 0),
  NVM_ADMIN_SET_FEATURES = NVM_CMD_OPCODE(0, 2, 1),
  NVM_ADMIN_GET_FEATURES = NVM_CMD_OPCODE(0, 2, 2)
};

__device__ __host__ static inline void nvm_cmd_header(nvm_cmd_t *cmd, uint16_t cid,
                                                      uint8_t opcode, uint32_t ns_id) {
  cmd->dword[0] = ((uint32_t)cid << 16) | (0x00 << 14) | (0x00 << 8) | (opcode & 0x7f);
  cmd->dword[1] = ns_id;
}

__device__ __host__ static inline void nvm_cmd_data_ptr(nvm_cmd_t *cmd, uint64_t prp1,
                                                        uint64_t prp2) {
  cmd->dword[0] &= ~((0x03 << 14) | (0x03 << 8));
  cmd->dword[6] = (uint32_t)prp1;
  cmd->dword[7] = (uint32_t)(prp1 >> 32UL);
  cmd->dword[8] = (uint32_t)prp2;
  cmd->dword[9] = (uint32_t)(prp2 >> 32UL);
}

__device__ __host__ static inline void nvm_cmd_rw_blks(nvm_cmd_t *cmd, uint64_t start_lba,
                                                       uint16_t n_blks) {
  cmd->dword[10] = (uint32_t)start_lba;
  cmd->dword[11] = (uint32_t)(start_lba >> 32);
  cmd->dword[12] = (cmd->dword[12] & 0xffff0000) | ((n_blks - 1) & 0xffff);
}

#endif /* __NVM_COMMAND_H__ */
