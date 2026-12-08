// auto_emu: runs BaM's own benchmark programs, unmodified, against the
// emulated SSD. Linked into every build/bam/<bench> binary together with
//   -Xlinker --wrap=cudaFree,--wrap=cudaFreeHost,--wrap=cudaDeviceSynchronize,
//   --wrap=cudaDeviceReset
// A persistent emulator kernel never lets the context go idle, so:
//  - modules load eagerly (set before main);
//  - the emulator is (re)started after every Controller construction, so it
//    serves every registered controller, and stopped when the last one is
//    destroyed or at exit;
//  - while it runs, cudaFree/cudaFreeHost are deferred until it stops and
//    cudaDeviceSynchronize waits for all work except the emulator's stream
//    (an event on the legacy default stream, which orders after every
//    blocking stream).
// Configuration: bam_emu::config() (GPU_UBENCH_SSD_* variables) and
// emu::options_from_env() (GPU_UBENCH_EMU_* variables); GPU_UBENCH_REPORT=<file>
// appends a JSON line per emulator lifetime (emulator record, revision,
// device, GPU_UBENCH_*/CUDA_* environment, command line);
// GPU_UBENCH_EMU_SERIES=<prefix> writes the sampled commands-in-flight series
// to <prefix>.<start>.csv. If the emulator cannot start or stop cleanly, the
// process exits with code 3 at once: any further CUDA call could wait for it.
// Profiling: every emulator lifetime is an NVTX range ("bam_emu emulator");
// GPU_UBENCH_PROFILE_RANGE=run also brackets it with cudaProfilerStart/Stop,
// the range Nsight Compute's app-range replay profiles (a range cannot start
// while the emulator runs, so it has to contain the emulator's whole life).
#include "emu_ssd.cuh"
#include "provenance.h"
#include "ubench_common.h"

#include <cuda_profiler_api.h>
#include <nvtx3/nvToolsExt.h>

#include <cstdlib>
#include <cstring>
#include <fstream>
#include <memory>
#include <vector>

extern "C" {
cudaError_t __real_cudaFree(void* p);
cudaError_t __real_cudaFreeHost(void* p);
cudaError_t __real_cudaDeviceSynchronize(void);
cudaError_t __real_cudaDeviceReset(void);
}

namespace {

struct EagerLoading {
    EagerLoading() { emu::require_eager_loading(); }
} eager_loading;

struct AutoEmu {
    std::unique_ptr<emu::Runtime> rt;
    std::vector<void*> deferred_dev, deferred_host;
    cudaEvent_t sync_event = nullptr;
    unsigned starts = 0;
    bool atexit_registered = false;
    nvtxRangeId_t nvtx_range = 0;
    bool profiler_range = false;  // a cudaProfilerStart is open
};

AutoEmu& state() {
    static AutoEmu* a = new AutoEmu;  // never destroyed: used from atexit
    return *a;
}

bool running() { return state().rt && state().rt->running(); }

[[noreturn]] void fail(const char* what, const std::exception& e) {
    std::fprintf(stderr, "[gpu_emulator] emulator %s failed: %s\n", what, e.what());
    std::fflush(nullptr);
    std::_Exit(ub::kExitTimeout);
}

std::string cmdline_json() {
    std::ifstream f("/proc/self/cmdline", std::ios::binary);
    std::string all((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>()), o = "[";
    size_t a = 0;
    for (size_t b; (b = all.find('\0', a)) != std::string::npos; a = b + 1)
        o += (o.size() > 1 ? "," : "") + ub::Json::quote(all.substr(a, b - a));
    return o + "]";
}

void stop_emulator_or_throw() {
    AutoEmu& a = state();
    if (!a.rt) return;
    if (a.rt->running()) {
        cudaStream_t s;
        emu::check(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking), "auto_emu: stream");
        a.rt->stop_after(s);
        a.rt->join();
        cudaStreamDestroy(s);
    }
    if (a.profiler_range) {
        emu::check(cudaProfilerStop(), "auto_emu: cudaProfilerStop");
        a.profiler_range = false;
    }
    if (a.nvtx_range) {
        nvtxRangeEnd(a.nvtx_range);
        a.nvtx_range = 0;
    }
    std::string saved;
    std::string saved_images = "[";
    const bam_emu::SsdConfig& cfg = bam_emu::config();
    if (!cfg.image_save.empty() && cfg.data == bam_emu::DataMode::copy) {
        for (uint32_t device = 0; device < a.rt->n_devices(); ++device) {
            const std::string spec = a.rt->save_image(cfg.image_save, device);
            saved_images += (device ? "," : "") + ub::Json::quote(spec);
            if (a.rt->n_devices() == 1) saved = spec;
        }
    }
    saved_images += "]";
    if (const char* prefix = std::getenv("GPU_UBENCH_EMU_SERIES"))
        a.rt->save_series(std::string(prefix) + "." + std::to_string(a.starts) + ".csv");
    if (const char* path = std::getenv("GPU_UBENCH_REPORT")) {
        int dev = 0;
        emu::check(cudaGetDevice(&dev), "cudaGetDevice");
        ub::Json j;
        j.raw("emu", a.rt->json())
            .kv("start", a.starts)
            .kv("deferred_frees", (uint64_t)(a.deferred_dev.size() + a.deferred_host.size()))
            .kv("saved_image", saved)
            .raw("saved_images", saved_images)
            .kv("git", GPU_UBENCH_GIT_REV)
            .kv("bam_sha256", GPU_UBENCH_BAM_SHA256)
            .raw("device", ub::device_json(dev))
            .raw("env", ub::env_json())
            .raw("cmdline", cmdline_json());
        FILE* f = std::fopen(path, "a");
        if (!f) throw std::runtime_error(std::string("cannot open GPU_UBENCH_REPORT ") + path);
        std::fprintf(f, "%s\n", j.str().c_str());
        std::fclose(f);
    }
    a.rt.reset();  // frees the emulator's buffers (not running any more)
    for (void* p : a.deferred_dev) __real_cudaFree(p);
    for (void* p : a.deferred_host) __real_cudaFreeHost(p);
    a.deferred_dev.clear();
    a.deferred_host.clear();
}

void stop_emulator() {
    try {
        stop_emulator_or_throw();
    } catch (const std::exception& e) {
        fail("stop", e);
    }
}

void at_exit() { stop_emulator(); }

void start_emulator_or_throw() {
    AutoEmu& a = state();
    stop_emulator_or_throw();
    int dev = 0;
    emu::check(cudaGetDevice(&dev), "auto_emu: cudaGetDevice");
    const emu::Options o = emu::options_from_env();
    a.rt.reset(new emu::Runtime(bam_emu::config(), o, dev));
    const char* range = std::getenv("GPU_UBENCH_PROFILE_RANGE");
    if (range && std::strcmp(range, "run") == 0) {
        emu::warm_up(o.stack_bytes);  // keep the local-memory reallocation out of the range
        emu::check(cudaDeviceSynchronize(), "auto_emu: synchronize before the profiler range");
        emu::check(cudaProfilerStart(), "auto_emu: cudaProfilerStart");
        a.profiler_range = true;
    }
    a.nvtx_range = nvtxRangeStartA("bam_emu emulator");
    a.rt->start();
    ++a.starts;
    std::fprintf(stderr, "[gpu_emulator] emulator started: %u queues on %u device(s), %s\n", a.rt->n_queues(),
                 a.rt->n_devices(), bam_emu::describe(bam_emu::config()).c_str());
    if (!a.atexit_registered) {
        std::atexit(at_exit);
        a.atexit_registered = true;
    }
}

void start_emulator() {
    try {
        start_emulator_or_throw();
    } catch (const std::exception& e) {
        fail("start", e);
    }
}

}  // namespace

namespace bam_emu {

void auto_controller_added(Controller*) { start_emulator(); }

void auto_controller_removed(Controller*) {
    for (Controller* c : registry().controllers())
        if (c) return;
    stop_emulator();
}

}  // namespace bam_emu

extern "C" cudaError_t __wrap_cudaFree(void* p) {
    if (p && running()) {
        state().deferred_dev.push_back(p);
        return cudaSuccess;
    }
    return __real_cudaFree(p);
}

extern "C" cudaError_t __wrap_cudaFreeHost(void* p) {
    if (p && running()) {
        state().deferred_host.push_back(p);
        return cudaSuccess;
    }
    return __real_cudaFreeHost(p);
}

extern "C" cudaError_t __wrap_cudaDeviceSynchronize(void) {
    if (!running()) return __real_cudaDeviceSynchronize();
    AutoEmu& a = state();
    if (!a.sync_event) {
        const cudaError_t e = cudaEventCreateWithFlags(&a.sync_event, cudaEventDisableTiming);
        if (e != cudaSuccess) return e;
    }
    const cudaError_t e = cudaEventRecord(a.sync_event, 0);
    if (e != cudaSuccess) return e;
    return cudaEventSynchronize(a.sync_event);
}

extern "C" cudaError_t __wrap_cudaDeviceReset(void) {
    stop_emulator();
    return __real_cudaDeviceReset();
}
