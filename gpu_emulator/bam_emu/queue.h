#ifndef __BENCHMARK_QUEUEPAIR_H__
#define __BENCHMARK_QUEUEPAIR_H__

// gpu_emulator replacement for BaM's include/queue.h.
//
// Same members, in BaM's order, and the same SQ/CQ sizing and GPU-side
// bookkeeping (init_gpu_specific_struct is unchanged). Only the admin path
// differs: instead of nvm_admin_cq_create/nvm_admin_sq_create, the queue
// descriptors receive the values libnvm's nvm_queue_clear() assigns, and the
// doorbells point into the emulated controller's register region.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <string>

#include "buffer.h"
#include "cuda.h"
#include "emu_config.h"
#include "nvm_types.h"
#include "nvm_util.h"
#include "util.h"

using error = std::runtime_error;
using std::string;

namespace bam_emu {

// libnvm regs.h: SQyTDBL at 0x1000 + (2y)(4 << DSTRD), CQyHDBL one slot later.
inline volatile uint32_t* sq_doorbell(volatile void* bar, uint16_t y, uint8_t dstrd) {
    return (volatile uint32_t*)(((volatile unsigned char*)bar) + 0x1000 + ((2 * y) * (4 << dstrd)));
}
inline volatile uint32_t* cq_doorbell(volatile void* bar, uint16_t y, uint8_t dstrd) {
    return (volatile uint32_t*)(((volatile unsigned char*)bar) + 0x1000 + ((2 * y + 1) * (4 << dstrd)));
}

// Field values of libnvm's nvm_queue_clear() (src/queue.cpp).
inline void queue_clear(nvm_queue_t* q, const nvm_ctrl_t* ctrl, bool cq, uint16_t no, uint32_t qs,
                        bool local, volatile void* vaddr, uint64_t ioaddr) {
    if (qs < 2 || qs > 0x10000 || qs > ctrl->max_qs) throw error("queue_clear: bad queue size");
    q->no = no;
    q->qs = qs;
    q->es = cq ? sizeof(nvm_cpl_t) : sizeof(nvm_cmd_t);
    q->head = 0;
    q->tail = 0;
    q->last = 0;
    q->phase = 1;
    q->local = !!local;
    q->head_lock = 0;
    q->tail_lock = 0;
    q->in_ticket = 0;
    q->cid_ticket = 0;
    q->db = cq ? cq_doorbell(ctrl->mm_ptr, no, ctrl->dstrd) : sq_doorbell(ctrl->mm_ptr, no, ctrl->dstrd);
    q->vaddr = vaddr;
    q->ioaddr = ioaddr;
}

}  // namespace bam_emu

struct QueuePair
{
    uint32_t            pageSize;
    uint32_t            block_size;
    uint32_t            block_size_log;
    uint32_t            block_size_minus_1;
    uint32_t            nvmNamespace;
    nvm_queue_t         sq;
    nvm_queue_t         cq;
    uint16_t            qp_id;
    DmaPtr              sq_mem;
    DmaPtr              cq_mem;
    DmaPtr              prp_mem;
    BufferPtr           sq_tickets;
    BufferPtr           sq_tail_mark;
    BufferPtr           sq_cid;
    BufferPtr           cq_head_mark;
    BufferPtr           cq_pos_locks;

#define MAX_SQ_ENTRIES_64K  (64*1024/64)
#define MAX_CQ_ENTRIES_64K  (64*1024/16)

    // Unchanged from BaM.
    inline void init_gpu_specific_struct( const uint32_t cudaDevice) {
        this->sq_tickets = createBuffer(this->sq.qs * sizeof(padded_struct), cudaDevice);
        this->sq_tail_mark = createBuffer(this->sq.qs * sizeof(padded_struct), cudaDevice);
        this->sq_cid = createBuffer(65536 * sizeof(padded_struct), cudaDevice);
        this->sq.tickets = (padded_struct*) this->sq_tickets.get();
        this->sq.tail_mark = (padded_struct*) this->sq_tail_mark.get();
        this->sq.cid = (padded_struct*) this->sq_cid.get();
        this->sq.qs_minus_1 = this->sq.qs - 1;
        this->sq.qs_log2 = (uint32_t) std::log2(this->sq.qs);

        this->cq_head_mark = createBuffer(this->cq.qs * sizeof(padded_struct), cudaDevice);
        this->cq.head_mark = (padded_struct*) this->cq_head_mark.get();
        this->cq.qs_minus_1 = this->cq.qs - 1;
        this->cq.qs_log2 = (uint32_t) std::log2(this->cq.qs);
        this->cq_pos_locks = createBuffer(this->cq.qs * sizeof(padded_struct), cudaDevice);
        this->cq.pos_locks = (padded_struct*) this->cq_pos_locks.get();
    }

    inline QueuePair( const nvm_ctrl_t* ctrl, const uint32_t cudaDevice, const struct nvm_ns_info ns, const struct nvm_ctrl_info info, nvm_aq_ref& aq_ref, const uint16_t qp_id, const uint64_t queueDepth)
    {
        (void) aq_ref;
        const bam_emu::SsdConfig& cfg = bam_emu::config();
        // BaM reads CAP.MQES/CAP.CQR from BAR0; the emulated values are in cfg.
        const uint64_t mqes1 = (uint64_t) cfg.mqes + 1;
        const bool cqr = cfg.cqr;

        uint64_t sq_size = cqr ? std::min<uint64_t>(MAX_SQ_ENTRIES_64K, mqes1) : mqes1;
        uint64_t cq_size = cqr ? std::min<uint64_t>(MAX_CQ_ENTRIES_64K, mqes1) : mqes1;
        sq_size = std::min(queueDepth, sq_size);
        cq_size = std::min(queueDepth, cq_size);
        if ((sq_size & (sq_size - 1)) || (cq_size & (cq_size - 1)))
            throw error("QueuePair: BaM's parallel queues need power-of-two sizes");

        size_t sq_mem_size =  sq_size * sizeof(nvm_cmd_t);
        size_t cq_mem_size =  cq_size * sizeof(nvm_cpl_t);

        this->sq_mem = createDma(ctrl, NVM_PAGE_ALIGN(sq_mem_size, 1UL << 16), cudaDevice);
        this->cq_mem = createDma(ctrl, NVM_PAGE_ALIGN(cq_mem_size, 1UL << 16), cudaDevice);

        this->pageSize = info.page_size;
        this->block_size = ns.lba_data_size;
        this->block_size_minus_1 = ns.lba_data_size-1;
        this->block_size_log = std::log2(ns.lba_data_size);
        this->nvmNamespace = ns.ns_id;
        this->qp_id = qp_id;

        bam_emu::queue_clear(&this->cq, ctrl, true, qp_id, cq_size, true,
                             this->cq_mem.get()->vaddr, this->cq_mem.get()->ioaddrs[0]);
        bam_emu::queue_clear(&this->sq, ctrl, false, qp_id, sq_size, true,
                             this->sq_mem.get()->vaddr, this->sq_mem.get()->ioaddrs[0]);

        init_gpu_specific_struct(cudaDevice);
    }

};
#endif
