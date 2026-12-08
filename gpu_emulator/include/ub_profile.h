// Profiler hooks shared by the gpu_emulator programs.
//
// - NVTX ranges (NVTX v3, header-only): no-ops unless a tool such as Nsight
//   Systems or Nsight Compute is attached. Nsight Systems shows them on the
//   timeline; profiling/nsight.py averages GPU metrics over them.
// - cudaProfilerStart/Stop around one program-defined window, chosen with
//   --profile-range: the ranges of Nsight Compute's range and app-range
//   replay (profiling/profile.py range) and of nsys --capture-range.
//   A persistent emulator kernel makes kernel replay impossible (Nsight
//   Compute serializes every launch), but range replay runs the kernels of a
//   range concurrently.
#pragma once

#include <cuda_profiler_api.h>
#include <nvtx3/nvToolsExt.h>

#include <stdexcept>
#include <string>
#include <vector>

#include "ubench_common.h"

namespace ub {

class NvtxRange {
public:
    explicit NvtxRange(const std::string& name) { nvtxRangePushA(name.c_str()); }
    ~NvtxRange() { nvtxRangePop(); }
    NvtxRange(const NvtxRange&) = delete;
    NvtxRange& operator=(const NvtxRange&) = delete;
};

// One --profile-range scope out of those a program offers. begin(s)/end(s)
// start and stop the profiler when s is the selected scope.
class ProfileRange {
public:
    ProfileRange(const std::string& scope, const std::vector<std::string>& allowed) : scope_(scope) {
        if (scope_ == "none") return;
        for (const auto& a : allowed)
            if (a == scope_) return;
        std::string list = "none";
        for (const auto& a : allowed) list += "|" + a;
        throw std::runtime_error("--profile-range=" + scope_ + " (want " + list + ")");
    }
    void begin(const char* scope) {
        if (scope_ != scope) return;
        UB_CHECK(cudaProfilerStart());
        ranges_++;
    }
    void end(const char* scope) {
        if (scope_ != scope) return;
        UB_CHECK(cudaProfilerStop());
    }
    const std::string& scope() const { return scope_; }
    int ranges() const { return ranges_; }

private:
    std::string scope_;
    int ranges_ = 0;
};

}  // namespace ub
