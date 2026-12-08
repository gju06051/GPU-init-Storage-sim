#ifndef GIDS_NVME_SIM_ABI_H
#define GIDS_NVME_SIM_ABI_H

#include <stdint.h>

/* Simulator-owned host ABI for an NVMe controller whose queues live in
 * simulated GPU memory: BaM's own device code (page cache, SQ/CQ protocol,
 * doorbell stores with st.mmio) runs on the simulated SMs, and the simulator
 * plays the SSD. A program registers each controller once its queues exist
 * (gpu_emulator/src/sim_device.cu does it for BaM's Controller); the simulator
 * then sees the doorbell stores into the register region, fetches the
 * commands from the SQs, serves them with the GPU emulator's service model
 * (gpu_emulator/include/emu_service.h) and writes the payload and the
 * completion entries into simulated GPU memory. Addresses are device
 * addresses (cudaMalloc). Resolve the entry points with dlsym so that a
 * program can tell whether the simulator provides them. */
#define GIDS_NVME_SIM_ABI_VERSION 1u

enum gids_nvme_sim_status {
  GIDS_NVME_SIM_SUCCESS = 0,
  GIDS_NVME_SIM_INVALID_VALUE = 1,
  GIDS_NVME_SIM_UNSUPPORTED = 2,
  GIDS_NVME_SIM_BUSY = 3,
  GIDS_NVME_SIM_INTERNAL_ERROR = 4
};

enum gids_nvme_sim_data_mode {
  GIDS_NVME_SIM_DATA_NONE = 0,    /* no payload moves */
  GIDS_NVME_SIM_DATA_PATTERN = 1, /* reads return device word w = w (64 bit) */
  GIDS_NVME_SIM_DATA_COPY = 2     /* reads and writes go to the image regions */
};

/* One I/O queue pair: SQ entries are 64 bytes, CQ entries 16. */
typedef struct gids_nvme_sim_queue {
  uint64_t sq_addr;
  uint64_t cq_addr;
  uint32_t sq_entries; /* power of two */
  uint32_t cq_entries; /* power of two */
  uint32_t qid;        /* NVMe queue id: SQyTDBL / CQyHDBL index y */
  uint32_t reserved;
} gids_nvme_sim_queue;

typedef struct gids_nvme_sim_controller {
  uint32_t abi_version; /* GIDS_NVME_SIM_ABI_VERSION */
  uint32_t n_queues;
  const gids_nvme_sim_queue *queues;
  /* Register region (NVMe BAR0): SQyTDBL at bar_addr + 0x1000 + 2y (4 << dstrd),
   * CQyHDBL 4 << dstrd bytes later. */
  uint64_t bar_addr;
  uint64_t bar_bytes;
  uint32_t dstrd;
  uint32_t lba_bytes;
  uint32_t mps; /* memory page size of the PRPs (CC.MPS), bytes */
  uint32_t nsid;
  uint64_t capacity_lbas;
  /* Service model (emu_service.h): a command costs
   * max(ps_per_cmd, bytes * ps_per_byte) of the device's virtual clock and is
   * due at max(fetch + lat_ns, rate completion), or with lat_sum at rate
   * completion + lat_ns; writes take the write_* values. */
  uint64_t lat_ns;
  uint64_t ps_per_cmd;
  uint64_t ps_per_byte;
  uint64_t write_lat_ns;
  uint64_t write_ps_per_cmd;
  uint64_t write_ps_per_byte;
  uint32_t lat_sum;
  uint32_t data_mode; /* gids_nvme_sim_data_mode */
  /* GIDS_NVME_SIM_DATA_COPY: the device's contents, "<offset>=<file>:<skip>"
   * or "<offset>=zero:<bytes>" regions separated by ';' (the emulator's and
   * GIDS_BAM_SSD_IMAGE's rule); reads elsewhere return zeros, writes
   * elsewhere are dropped. */
  const char *image;
  const char *name; /* for the simulator's report */
} gids_nvme_sim_controller;

#ifdef __cplusplus
extern "C" {
#endif
uint32_t gidsSimNvmeAbiVersion(void);
/* Registers a controller; only while no simulated work runs. */
int gidsSimNvmeRegister(const gids_nvme_sim_controller *controller,
                        uint64_t *controller_id);
int gidsSimNvmeUnregister(uint64_t controller_id);
#ifdef __cplusplus
}
#endif

#endif
