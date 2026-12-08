#include "sim_transport.h"

#include "../bam_emu/emu_config.h"
#include <gids/nvme_sim_abi.h>

#include <cuda_runtime_api.h>
#include <dlfcn.h>
#include <cstdio>
#include <stdexcept>

namespace gdio_agile {
namespace {

template <typename F>
F entry(const char* name) {
    void* symbol = dlsym(RTLD_DEFAULT, name);
    if (!symbol)
        throw std::runtime_error(std::string("load GPU-init-Storage-sim's libcudart, missing ") + name);
    return reinterpret_cast<F>(symbol);
}

void check_cuda(cudaError_t status, const char* operation) {
    if (status != cudaSuccess)
        throw std::runtime_error(std::string(operation) + ": " + cudaGetErrorString(status));
}

void check_nvme(int status, const char* operation) {
    if (status != GIDS_NVME_SIM_SUCCESS)
        throw std::runtime_error(std::string(operation) + " returned " + std::to_string(status));
}

constexpr std::size_t page_bytes = 4096;

std::size_t page_aligned(std::size_t bytes) {
    return (bytes + page_bytes - 1) & ~(page_bytes - 1);
}

}  // namespace

SimTransport::SimTransport(unsigned queue_count, unsigned depth, const std::string& image_spec) {
    bam_emu::SsdConfig cfg = bam_emu::config();
    if (!image_spec.empty()) {
        cfg.image = image_spec;
        cfg.data = bam_emu::DataMode::copy;
    }
    bam_emu::validate_config(cfg);
    if (cfg.lba_bytes != 512 || cfg.mps != page_bytes || cfg.doorbells != bam_emu::DoorbellMem::gpu)
        throw std::invalid_argument("AGILE requires 512-byte LBAs, 4 KiB PRP pages and GPU doorbells");
    if (!queue_count || queue_count > cfg.max_queues)
        throw std::invalid_argument("AGILE queue count exceeds the SSD's queue limits or is zero");
    // The upstream poller drains windows of 32 and reserves one such window.
    if (depth < 64 || (depth & (depth - 1)) || depth > cfg.mqes + 1)
        throw std::invalid_argument("AGILE queue depth must be a power of two in [64, CAP.MQES+1]");

    const auto version = entry<decltype(&gidsSimNvmeAbiVersion)>("gidsSimNvmeAbiVersion");
    if (version() != GIDS_NVME_SIM_ABI_VERSION)
        throw std::runtime_error("unsupported GPU-init-Storage-sim NVMe ABI version");
    const auto add = entry<decltype(&gidsSimNvmeRegister)>("gidsSimNvmeRegister");
    unregister_ = entry<decltype(&gidsSimNvmeUnregister)>("gidsSimNvmeUnregister");

    const std::size_t bar_bytes = page_bytes + 8 * (queue_count + 1);
    const std::size_t sq_bytes = page_aligned(std::size_t(depth) * 64);
    const std::size_t cq_bytes = page_aligned(std::size_t(depth) * 16);
    const std::size_t total = page_aligned(bar_bytes) + queue_count * (sq_bytes + cq_bytes);
    std::vector<gids_nvme_sim_queue> descriptors(queue_count);
    queues_.reserve(queue_count);
    // cudaMalloc promises 256-byte alignment. NVMe uses page-aligned queues.
    check_cuda(cudaMalloc(&allocation_, total + page_bytes - 1), "allocate AGILE queues");
    try {
        const std::uintptr_t bar = page_aligned(reinterpret_cast<std::uintptr_t>(allocation_));
        check_cuda(cudaMemset(reinterpret_cast<void*>(bar), 0, total), "clear AGILE queues");
        std::uintptr_t next = bar + page_aligned(bar_bytes);
        for (unsigned i = 0; i < queue_count; ++i) {
            const unsigned qid = i + 1;  // queue zero is the NVMe admin queue
            auto* doorbell = reinterpret_cast<volatile unsigned*>(bar + page_bytes + 8 * qid);
            queues_.push_back({reinterpret_cast<void*>(next), reinterpret_cast<void*>(next + sq_bytes),
                               doorbell, doorbell + 1, qid});
            descriptors[i] = {next, next + sq_bytes, depth, depth, qid, 0};
            next += sq_bytes + cq_bytes;
        }
        gids_nvme_sim_controller controller = {};
        controller.abi_version = GIDS_NVME_SIM_ABI_VERSION;
        controller.n_queues = queue_count;
        controller.queues = descriptors.data();
        controller.bar_addr = bar;
        controller.bar_bytes = bar_bytes;
        controller.nsid = 1;
        controller.lba_bytes = cfg.lba_bytes;
        controller.mps = cfg.mps;
        controller.capacity_lbas = cfg.capacity_bytes / cfg.lba_bytes;
        controller.lat_ns = bam_emu::latency_in_effect(cfg);
        controller.ps_per_cmd = cfg.ps_per_cmd;
        controller.ps_per_byte = cfg.ps_per_byte;
        controller.write_lat_ns = bam_emu::write_latency(cfg);
        controller.write_ps_per_cmd = bam_emu::write_command_cost(cfg);
        controller.write_ps_per_byte = bam_emu::write_byte_cost(cfg);
        controller.lat_sum = cfg.lat_model == "sum";
        controller.data_mode = static_cast<unsigned>(cfg.data);
        controller.image = cfg.image.c_str();
        controller.name = "agile";
        check_cuda(cudaDeviceSynchronize(), "initialize AGILE queues");
        check_nvme(add(&controller, &id_), "register AGILE controller");
    } catch (...) {
        cudaFree(allocation_);
        throw;
    }
}

void SimTransport::close() {
    if (id_) {
        check_cuda(cudaDeviceSynchronize(), "drain AGILE queues");
        check_nvme(unregister_(id_), "unregister AGILE controller");
        id_ = 0;
        queues_.clear();
    }
    if (allocation_) {
        check_cuda(cudaFree(allocation_), "free AGILE queues");
        allocation_ = nullptr;
    }
}

SimTransport::~SimTransport() {
    try {
        close();
    } catch (const std::exception& error) {
        std::fprintf(stderr, "AGILE controller shutdown: %s\n", error.what());
    }
}

}  // namespace gdio_agile
