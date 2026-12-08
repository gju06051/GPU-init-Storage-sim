#ifndef __NVM_UTIL_H__
#define __NVM_UTIL_H__

// GIDS bam_compat shim of BaM include/nvm_util.h: the convenience macros plus
// the three special-register readers. No <cuda.h> dependency.

#include <stddef.h>
#include <stdint.h>

#include "nvm_types.h"

#define _NVM_MASK(num_bits) ((1ULL << (num_bits)) - 1)
#define _NVM_MASK_PART(hi, lo) (_NVM_MASK((hi) + 1) - _NVM_MASK(lo))

#define nvm_cache_flush(ptr, size)
#define nvm_cache_invalidate(ptr, size)
#define nvm_wcb_flush()

#define _RB(v, hi, lo) (((v) & _NVM_MASK_PART((hi), (lo))) >> (lo))
#define _WB(v, hi, lo) (((v) << (lo)) & _NVM_MASK_PART((hi), (lo)))
#define _REG(p, offs, bits) \
  ((volatile uint##bits##_t *)(((volatile unsigned char *)((volatile void *)(p))) + (offs)))

#define NVM_PAGE_TO_BLOCK(page_size, block_size, pageno) (((page_size) * (pageno)) / (block_size))
#define NVM_BLOCK_TO_PAGE(page_size, block_size, blockno) (((block_size) * (blockno)) / (page_size))
#define NVM_PAGE_MASK(page_size) ~((page_size) - 1)
#define NVM_ADDR_MASK(addr, page_size) (((uint64_t)(addr)) & NVM_PAGE_MASK((page_size)))
#define NVM_PAGE_ALIGN(size, page_size) (((size) + (page_size) - 1) & NVM_PAGE_MASK((page_size)))
#define NVM_ADDR_OFFSET(addr, page_size, pageno) (((uint64_t)(addr)) + ((page_size) * (pageno)))
#define NVM_PTR_OFFSET(ptr, page_size, pageno) \
  ((void *)(((unsigned char *)(ptr)) + ((page_size) * (pageno))))
#define NVM_CTRL_ALIGN(ctrl_ptr, size) NVM_PAGE_ALIGN((size), (ctrl_ptr)->page_size)
#define NVM_CTRL_PAGES(ctrl_ptr, size) (NVM_CTRL_ALIGN((ctrl_ptr), (size)) / (ctrl_ptr)->page_size)
#define NVM_DMA_ALIGN(dma_ptr, size) NVM_PAGE_ALIGN((size), (dma_ptr)->page_size)
#define NVM_DMA_OFFSET(dma_ptr, pageno) \
  NVM_PTR_OFFSET((dma_ptr)->vaddr, (dma_ptr)->page_size, (pageno))
#define NVM_SQ_PAGES(ctrl_ptr, qs) \
  ((((uint16_t)((qs) - 1)) * sizeof(nvm_cmd_t)) / (ctrl_ptr)->page_size + 1)
#define NVM_CQ_PAGES(ctrl_ptr, qs) \
  ((((uint16_t)((qs) - 1)) * sizeof(nvm_cpl_t)) / (ctrl_ptr)->page_size + 1)
#define NVM_SQ_SIZE(ctrl_ptr, num_pages) ((ctrl_ptr)->page_size / sizeof(nvm_cmd_t))
#define NVM_CQ_SIZE(ctrl_ptr, num_pages) ((ctrl_ptr)->page_size / sizeof(nvm_cpl_t))

#define NVM_CMD_CID(p) _REG(p, 2, 16)
#define NVM_CMD_NSID(p) _REG(p, 1, 32)
#define NVM_CPL_CID(p) _REG(p, 12, 16)
#define NVM_CPL_SQHD(p) _REG(p, 8, 16)
#define NVM_CPL_SQID(p) _REG(p, 10, 16)
#define NVM_CPL_SF(p) _REG(p, 14, 16)
#define NVM_CPL_STATUS(p) NVM_CPL_SF(p)
#define NVM_DEFAULT_CID(sq) ((uint16_t)((sq)->tail + (!(sq)->phase) * (sq)->qs))

// Special registers. %laneid, %smid, %warpid (and %nsmid / %nwarpid) read the
// simulator's lane, shader and warp-slot ids (ptx_sim.cc, M5); BaM's
// nvm-block-bench queue choice (smid % n_qps) executes as written.
__forceinline__ __device__ uint32_t lane_id() {
#if defined(__CUDA_ARCH__)
  uint32_t ret;
  asm volatile("mov.u32 %0, %laneid;" : "=r"(ret));
  return ret;
#else
  return 0;
#endif
}

__forceinline__ __device__ unsigned warp_id() {
#if defined(__CUDA_ARCH__)
  unsigned ret;
  asm volatile("mov.u32 %0, %warpid;" : "=r"(ret));
  return ret;
#else
  return 0;
#endif
}

__forceinline__ __device__ uint32_t get_smid() {
#if defined(__CUDA_ARCH__)
  uint32_t ret;
  asm("mov.u32 %0, %smid;" : "=r"(ret));
  return ret;
#else
  return 0;
#endif
}

#endif /* __NVM_UTIL_H__ */
