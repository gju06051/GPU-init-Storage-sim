#ifndef GIDS_STORAGE_ABI_H
#define GIDS_STORAGE_ABI_H

#include <stdint.h>

/* Simulator-owned host ABI. This is neither a BaM nor a cuFile ABI. */
#define GIDS_STORAGE_API_VERSION 1u
#define GIDS_STORAGE_AUTO_OFFSET UINT64_MAX

enum gids_storage_api_status {
  GIDS_STORAGE_SUCCESS = 0,
  GIDS_STORAGE_INVALID_VALUE = 1,
  GIDS_STORAGE_UNSUPPORTED = 2,
  GIDS_STORAGE_BUSY = 3,
  GIDS_STORAGE_INTERNAL_ERROR = 4
};

#ifdef __cplusplus
extern "C" {
#endif
uint32_t gidsSimStorageApiVersion(void);
int gidsSimStorageRegister(uint64_t address, uint64_t bytes,
                           uint64_t requested_offset, uint64_t *actual_offset,
                           uint64_t *registration_id);
int gidsSimStorageUnregister(uint64_t registration_id);
// Write every dirty software-cache page back to storage (BaM
// page_cache_t::flush_cache). Schedules the write-backs while the simulator
// is idle and returns at once with the slot count in *scheduled (may be 0);
// the write-backs run inside the next simulated work (the caller launches a
// kernel or synchronizes) and complete before that work is reported done.
int gidsSimStorageFlush(uint64_t *scheduled);
#ifdef __cplusplus
}
#endif

#endif
