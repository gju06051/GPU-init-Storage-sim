// sim_device: runs BaM's own programs, unmodified, on GPGPU-Sim (GPU-init-Storage-sim) with
// the simulator playing the SSD (AccelSim2-GIDS/gids/include/gids/nvme_sim_abi.h).
// Linked into build/simbam/<bench> in place of auto_emu.cu: BaM's device code
// (page cache, SQ/CQ protocol, st.mmio doorbells) runs as PTX on the
// simulated SMs, and every Controller registers its queues and doorbell region
// with the simulator once constructed, with the service model of
// bam_emu::config() (the GPU_UBENCH_SSD_* variables the emulator reads, so one
// command line drives both), and unregisters when destroyed. The simulator's
// -gpgpu_nvme_fetch_ns / -gpgpu_nvme_post_ns add the device's turnaround.
#include "ctrl.h"

#include <dlfcn.h>

#include <cstdio>
#include <cstdlib>
#include <vector>

#include <gids/nvme_sim_abi.h>

namespace bam_emu {
namespace {

struct Registration {
    Controller* controller;
    uint64_t id;
};

std::vector<Registration>& registrations() {
    static auto* r = new std::vector<Registration>;  // used from destructors at exit
    return *r;
}

[[noreturn]] void fail(const char* what) {
    std::fprintf(stderr, "[sim_device] %s\n", what);
    std::fflush(nullptr);
    std::_Exit(3);
}

template <typename F>
F entry(const char* name) {
    void* p = dlsym(RTLD_DEFAULT, name);
    if (!p) fail("the simulator's NVMe device API is missing: run under GPU-init-Storage-sim (GPGPU-Sim)");
    return reinterpret_cast<F>(p);
}

}  // namespace

void sim_controller_added(Controller* c) {
    const SsdConfig& cfg = config();
    if (cfg.doorbells != DoorbellMem::gpu) fail("doorbells in host memory are not simulated");
    using version_fn = uint32_t (*)(void);
    using register_fn = int (*)(const gids_nvme_sim_controller*, uint64_t*);
    if (entry<version_fn>("gidsSimNvmeAbiVersion")() != GIDS_NVME_SIM_ABI_VERSION)
        fail("NVMe device ABI version mismatch");
    // Registration needs an idle simulator: the queues' setup copies first.
    cuda_err_chk(cudaDeviceSynchronize());
    std::vector<gids_nvme_sim_queue> queues(c->n_qps);
    for (uint16_t i = 0; i < c->n_qps; i++) {
        const QueuePair* qp = c->h_qps[i];
        gids_nvme_sim_queue& q = queues[i];
        q.sq_addr = reinterpret_cast<uint64_t>(qp->sq.vaddr);
        q.cq_addr = reinterpret_cast<uint64_t>(qp->cq.vaddr);
        q.sq_entries = qp->sq.qs;
        q.cq_entries = qp->cq.qs;
        q.qid = qp->sq.no;
        q.reserved = 0;
    }
    gids_nvme_sim_controller g = {};
    g.abi_version = GIDS_NVME_SIM_ABI_VERSION;
    g.n_queues = c->n_qps;
    g.queues = queues.data();
    g.bar_addr = reinterpret_cast<uint64_t>(c->ctrl->mm_ptr);
    g.bar_bytes = c->ctrl->mm_size;
    g.dstrd = c->ctrl->dstrd;
    g.lba_bytes = cfg.lba_bytes;
    g.mps = cfg.mps;
    g.nsid = c->ns.ns_id;
    g.capacity_lbas = cfg.capacity_bytes / cfg.lba_bytes;
    g.lat_ns = latency_in_effect(cfg);
    g.ps_per_cmd = cfg.ps_per_cmd;
    g.ps_per_byte = cfg.ps_per_byte;
    g.write_lat_ns = write_latency(cfg);
    g.write_ps_per_cmd = write_command_cost(cfg);
    g.write_ps_per_byte = write_byte_cost(cfg);
    g.lat_sum = cfg.lat_model == "sum";
    g.data_mode = static_cast<uint32_t>(cfg.data);
    g.image = cfg.image.c_str();
    g.name = c->emu_name.c_str();
    uint64_t id = 0;
    if (entry<register_fn>("gidsSimNvmeRegister")(&g, &id) != GIDS_NVME_SIM_SUCCESS)
        fail("gidsSimNvmeRegister failed");
    registrations().push_back({c, id});
    std::fprintf(stderr, "[sim_device] controller %s: %u queues, %s, data %s, registered as %llu\n",
                 c->emu_name.c_str(), (unsigned)c->n_qps, describe(cfg).c_str(), data_mode_name(cfg.data),
                 (unsigned long long)id);
}

void sim_controller_removed(Controller* c) {
    using unregister_fn = int (*)(uint64_t);
    auto& r = registrations();
    for (size_t i = 0; i < r.size(); i++) {
        if (r[i].controller != c) continue;
        cudaDeviceSynchronize();
        entry<unregister_fn>("gidsSimNvmeUnregister")(r[i].id);
        r.erase(r.begin() + i);
        return;
    }
}

}  // namespace bam_emu
