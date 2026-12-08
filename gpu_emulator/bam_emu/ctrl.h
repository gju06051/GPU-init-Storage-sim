#ifndef __BENCHMARK_CTRL_H__
#define __BENCHMARK_CTRL_H__

// gpu_emulator replacement for BaM's include/ctrl.h.
//
// The Controller keeps BaM's members (device code reads n_qps, d_qps,
// access_counter and queue_counter) and BaM's constructor signature, but
// nothing is opened, reset or identified: the controller is emulated. The
// "path" argument only names the instance; the service model comes from
// bam_emu::config() (GPU_UBENCH_SSD_* environment variables or the
// benchmark's command line). The doorbell register region lives in GPU memory
// (default) or in mapped pinned host memory (DoorbellMem::host).

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>
#include <simt/atomic>

#include "buffer.h"
#include "emu_config.h"
#include "nvm_types.h"
#include "nvm_util.h"
#include "queue.h"

#define MAX_QUEUES 1024

#ifdef GPU_UBENCH_AUTO_EMU
// src/auto_emu.cu: (re)starts the emulator for every registered controller
// and stops it when the last one is destroyed (BaM's own benchmark programs).
namespace bam_emu {
void auto_controller_added(Controller* c);
void auto_controller_removed(Controller* c);
}  // namespace bam_emu
#elif defined(GPU_UBENCH_SIM_DEVICE)
// src/sim_device.cu: on GPGPU-Sim (GPU-init-Storage-sim) the simulator plays the SSD;
// every controller registers its queues and doorbell region with it.
namespace bam_emu {
void sim_controller_added(Controller* c);
void sim_controller_removed(Controller* c);
}  // namespace bam_emu
#endif

struct Controller
{
    simt::atomic<uint64_t, simt::thread_scope_device> access_counter;
    nvm_ctrl_t*             ctrl;
    nvm_aq_ref              aq_ref;
    DmaPtr                  aq_mem;
    struct nvm_ctrl_info    info;
    struct nvm_ns_info      ns;
    uint16_t                n_sqs;
    uint16_t                n_cqs;
    uint16_t                n_qps;
    uint32_t                deviceId;
    QueuePair**             h_qps;
    QueuePair*              d_qps;

    simt::atomic<uint64_t, simt::thread_scope_device> queue_counter;

    uint32_t page_size;
    uint32_t blk_size;
    uint32_t blk_size_log;


    void* d_ctrl_ptr;
    BufferPtr d_ctrl_buff;

    // Emulation only; device code never reads these.
    std::shared_ptr<void>   emu_bar;        // doorbell register region
    uint32_t                emu_index;      // registry index = emulated SSD id
    std::string             emu_name;

    Controller(const char* path, uint32_t nvmNamespace, uint32_t cudaDevice, uint64_t queueDepth, uint64_t numQueues);

    void reserveQueues();

    void reserveQueues(uint16_t numSubmissionQueues);

    void reserveQueues(uint16_t numSubmissionQueues, uint16_t numCompletionQueues);

    void print_reset_stats(void);

    ~Controller();
};



using error = std::runtime_error;
using std::string;


inline void Controller::print_reset_stats(void) {
    cuda_err_chk(cudaMemcpy(&access_counter, d_ctrl_ptr, sizeof(simt::atomic<uint64_t, simt::thread_scope_device>), cudaMemcpyDeviceToHost));
    std::cout << "------------------------------------" << std::endl;
    std::cout << std::dec << "#SSDAccesses:\t" << access_counter << std::endl;

    cuda_err_chk(cudaMemset(d_ctrl_ptr, 0, sizeof(simt::atomic<uint64_t, simt::thread_scope_device>)));
}


inline Controller::Controller(const char* path, uint32_t ns_id, uint32_t cudaDevice, uint64_t queueDepth, uint64_t numQueues)
    : ctrl(nullptr)
    , aq_ref(nullptr)
    , deviceId(cudaDevice)
    , emu_name(path ? path : "")
{
    const bam_emu::SsdConfig& cfg = bam_emu::config();
    bam_emu::validate_config(cfg);
    if (!numQueues || numQueues > 65535 || queueDepth < 2 || queueDepth > 65536)
        throw error("Controller: invalid queue count/depth");
    bam_emu::cuda_check(cudaSetDevice(cudaDevice), "Controller: cudaSetDevice");

    // Register region: 4 KiB of controller registers, then one SQ/CQ doorbell
    // pair per queue id (DSTRD = 0), as in NVMe BAR0.
    const size_t bar_size = 0x1000 + (size_t)(MAX_QUEUES + 1) * 2 * 4;
    void* bar_dev = nullptr;
    if (cfg.doorbells == bam_emu::DoorbellMem::gpu) {
        void* p = nullptr;
        bam_emu::cuda_check(cudaMalloc(&p, bar_size), "Controller: cudaMalloc(bar)");
        bam_emu::cuda_check(cudaMemset(p, 0, bar_size), "Controller: cudaMemset(bar)");
        emu_bar = std::shared_ptr<void>(p, [](void* q) { cudaFree(q); });
        bar_dev = p;
    } else {
        void* h = nullptr;
        bam_emu::cuda_check(cudaHostAlloc(&h, bar_size, cudaHostAllocMapped), "Controller: cudaHostAlloc(bar)");
        std::memset(h, 0, bar_size);
        bam_emu::cuda_check(cudaHostGetDevicePointer(&bar_dev, h, 0), "Controller: cudaHostGetDevicePointer(bar)");
        emu_bar = std::shared_ptr<void>(h, [](void* q) { cudaFreeHost(q); });
    }

    ctrl = new nvm_ctrl_t;
    std::memset((void*)ctrl, 0, sizeof(nvm_ctrl_t));
    ctrl->page_size = cfg.mps;
    ctrl->dstrd = 0;
    ctrl->timeout = 10000;
    ctrl->max_qs = cfg.mqes + 1;
    ctrl->mm_size = bar_size;
    ctrl->mm_ptr = bar_dev;

    std::memset(&info, 0, sizeof(info));
    info.nvme_version = 0x10400;
    info.page_size = cfg.mps;
    info.db_stride = 4;
    info.timeout = ctrl->timeout;
    info.contiguous = cfg.cqr ? 1 : 0;
    info.max_entries = (uint16_t)std::min<uint32_t>(cfg.mqes, 0xffff);
    std::memcpy(info.model_no, "gpu_ubench emulated NVMe", 24);
    info.max_data_size = 2u << 20;
    info.max_data_pages = info.max_data_size / cfg.mps;
    info.cq_entry_size = sizeof(nvm_cpl_t);
    info.sq_entry_size = sizeof(nvm_cmd_t);
    info.max_out_cmds = 65536;
    info.max_n_ns = 1;

    std::memset(&ns, 0, sizeof(ns));
    ns.ns_id = ns_id;
    ns.lba_data_size = cfg.lba_bytes;
    ns.size = cfg.capacity_bytes / cfg.lba_bytes;
    ns.capacity = ns.size;
    ns.utilization = ns.size;
    ns.metadata_size = 0;

    access_counter = 0;
    reserveQueues(MAX_QUEUES, MAX_QUEUES);
    queue_counter = 0;
    page_size = ctrl->page_size;
    blk_size = this->ns.lba_data_size;
    blk_size_log = std::log2(blk_size);
    n_qps = std::min(n_sqs, n_cqs);
    n_qps = std::min(n_qps, (uint16_t)numQueues);
    h_qps = (QueuePair**) malloc(sizeof(QueuePair)*n_qps);
    cuda_err_chk(cudaMalloc((void**)&d_qps, sizeof(QueuePair)*n_qps));
    for (size_t i = 0; i < n_qps; i++) {
        h_qps[i] = new QueuePair(ctrl, cudaDevice, ns, info, aq_ref, i+1, queueDepth);
        cuda_err_chk(cudaMemcpy(d_qps+i, h_qps[i], sizeof(QueuePair), cudaMemcpyHostToDevice));
    }

    d_ctrl_buff = createBuffer(sizeof(Controller), cudaDevice);
    d_ctrl_ptr = d_ctrl_buff.get();
    cuda_err_chk(cudaMemcpy(d_ctrl_ptr, this, sizeof(Controller), cudaMemcpyHostToDevice));

    emu_index = bam_emu::registry().add(this);
#ifdef GPU_UBENCH_AUTO_EMU
    bam_emu::auto_controller_added(this);
#elif defined(GPU_UBENCH_SIM_DEVICE)
    bam_emu::sim_controller_added(this);
#endif
}



inline Controller::~Controller()
{
    bam_emu::registry().remove(this);
#ifdef GPU_UBENCH_AUTO_EMU
    bam_emu::auto_controller_removed(this);
#elif defined(GPU_UBENCH_SIM_DEVICE)
    bam_emu::sim_controller_removed(this);
#endif
    cudaFree(d_qps);
    for (size_t i = 0; i < n_qps; i++) {
        delete h_qps[i];
    }
    free(h_qps);
    delete ctrl;
}



inline void Controller::reserveQueues()
{
    reserveQueues(n_sqs, n_cqs);
}



inline void Controller::reserveQueues(uint16_t numSubmissionQueues)
{
    reserveQueues(numSubmissionQueues, n_cqs);
}



// Set Features (Number of Queues): the emulated controller grants at most
// cfg.max_queues pairs.
inline void Controller::reserveQueues(uint16_t numSubs, uint16_t numCpls)
{
    const uint32_t cap = bam_emu::config().max_queues;
    n_sqs = (uint16_t)std::min<uint32_t>(numSubs, cap);
    n_cqs = (uint16_t)std::min<uint32_t>(numCpls, cap);
}



#endif
