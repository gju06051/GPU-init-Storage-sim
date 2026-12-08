// Small host-side helpers shared by the gpu_emulator programs: --key=value
// parsing, JSON records, device identification and the exit rules.
//
// Exit codes: 0 ok, 1 a data check failed, 2 error (bad option, exception,
// CUDA error), 3 timeout (a workload or the emulator had to be abandoned).
// Errors leave through std::_Exit: exit() would run CUDA's teardown, which
// waits for a context that a running emulator kernel never lets go idle.
#pragma once

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

extern char** environ;

#define UB_CHECK(call)                                                                                   \
    do {                                                                                                 \
        cudaError_t ub_err_ = (call);                                                                    \
        if (ub_err_ != cudaSuccess) {                                                                    \
            std::fprintf(stderr, "%s:%d: %s: %s\n", __FILE__, __LINE__, #call, cudaGetErrorString(ub_err_)); \
            std::fflush(nullptr);                                                                        \
            std::_Exit(2);                                                                               \
        }                                                                                                \
    } while (0)

namespace ub {

constexpr int kExitBadData = 1, kExitError = 2, kExitTimeout = 3;

// Runs body() and turns an escaping exception into a message and exit code 2.
template <class F>
int guarded_main(const char* prog, F&& body) {
    try {
        return body();
    } catch (const std::exception& e) {
        std::fprintf(stderr, "%s: error: %s\n", prog, e.what());
        std::fflush(nullptr);
        std::_Exit(kExitError);
    }
}

// Waits for `e` with a timeout, polling (cudaEventSynchronize could block
// forever on a stuck kernel). False on timeout.
inline bool wait_event(cudaEvent_t e, double timeout_s) {
    const auto t0 = std::chrono::steady_clock::now();
    for (;;) {
        const cudaError_t r = cudaEventQuery(e);
        if (r == cudaSuccess) return true;
        if (r != cudaErrorNotReady) UB_CHECK(r);
        if (std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() > timeout_s) return false;
        std::this_thread::sleep_for(std::chrono::microseconds(200));
    }
}

// --key=value / --flag arguments. Every key a program reads must be declared
// with a default, so that unknown keys are rejected and --help lists them.
class Args {
public:
    Args(int argc, char** argv) : argv_(argv, argv + argc) {
        for (int i = 1; i < argc; i++) {
            std::string a(argv[i]);
            if (a == "-h" || a == "--help") {
                help_ = true;
                continue;
            }
            if (a.rfind("--", 0) != 0) throw std::runtime_error("bad argument: " + a);
            a = a.substr(2);
            const size_t eq = a.find('=');
            if (eq == std::string::npos) given_[a] = "1";
            else given_[a.substr(0, eq)] = a.substr(eq + 1);
        }
    }

    std::string str(const std::string& k, const std::string& def, const std::string& doc) {
        declare(k, def, doc);
        auto it = given_.find(k);
        return it == given_.end() ? def : it->second;
    }
    uint64_t u64(const std::string& k, uint64_t def, const std::string& doc) {
        return parse_size(str(k, std::to_string(def), doc));
    }
    double f64(const std::string& k, double def, const std::string& doc) {
        std::ostringstream o;
        o << def;
        const std::string v = str(k, o.str(), doc);
        char* end = nullptr;
        const double x = std::strtod(v.c_str(), &end);
        if (v.empty() || (end && *end)) throw std::runtime_error("bad number for --" + k + ": " + v);
        return x;
    }
    bool flag(const std::string& k, bool def, const std::string& doc) {
        const std::string v = str(k, def ? "1" : "0", doc);
        if (v == "1" || v == "true" || v == "yes") return true;
        if (v == "0" || v == "false" || v == "no") return false;
        throw std::runtime_error("bad value for --" + k + ": " + v + " (1|0|true|false|yes|no)");
    }
    // One of `choices` (the first is the default).
    std::string choice(const std::string& k, const std::vector<std::string>& choices, const std::string& doc) {
        std::string list;
        for (const auto& c : choices) list += (list.empty() ? "" : "|") + c;
        const std::string v = str(k, choices.at(0), doc + ": " + list);
        if (std::find(choices.begin(), choices.end(), v) == choices.end())
            throw std::runtime_error("--" + k + "=" + v + " (want " + list + ")");
        return v;
    }
    bool given(const std::string& k) const { return given_.count(k) != 0; }

    // The command line as a JSON array.
    std::string cmdline_json() const {
        std::string o = "[";
        for (size_t i = 0; i < argv_.size(); i++) o += (i ? "," : "") + quote_json(argv_[i]);
        return o + "]";
    }

    // Call after all declarations: prints help or rejects unknown keys.
    void finish(const char* prog, const char* summary) {
        if (help_) {
            std::printf("%s: %s\n\n", prog, summary);
            for (const auto& d : docs_) std::printf("  --%-22s %s (default %s)\n", d[0].c_str(), d[2].c_str(), d[1].c_str());
            std::exit(0);
        }
        for (const auto& kv : given_)
            if (!declared_.count(kv.first)) throw std::runtime_error("unknown option --" + kv.first);
    }

    // Accepts 4096, 4k, 4K, 4KiB, 1m, 2g, 1.5m. Plain integers parse exactly.
    static uint64_t parse_size(const std::string& s) {
        if (s.empty() || s[0] == '-') throw std::runtime_error("bad size: " + s);
        char* end = nullptr;
        const uint64_t iv = std::strtoull(s.c_str(), &end, 0);
        std::string suf(end ? end : "");
        double v = (double)iv;
        if (!suf.empty() && (suf[0] == '.' || suf[0] == 'e' || suf[0] == 'E')) {
            v = std::strtod(s.c_str(), &end);
            suf = end ? end : "";
        } else if (suf.empty()) {
            return iv;
        }
        uint64_t mul = 1;
        if (!suf.empty()) {
            const char c = suf[0];
            if (c == 'k' || c == 'K') mul = 1ull << 10;
            else if (c == 'm' || c == 'M') mul = 1ull << 20;
            else if (c == 'g' || c == 'G') mul = 1ull << 30;
            else if (c == 't' || c == 'T') mul = 1ull << 40;
            else throw std::runtime_error("bad size: " + s);
            const std::string rest = suf.substr(1);
            if (!rest.empty() && rest != "B" && rest != "iB" && rest != "ib") throw std::runtime_error("bad size: " + s);
        }
        return (uint64_t)(v * (double)mul);
    }

    static std::string quote_json(const std::string& s);

private:
    void declare(const std::string& k, const std::string& def, const std::string& doc) {
        if (declared_.insert({k, 1}).second) docs_.push_back({k, def, doc});
    }
    std::vector<std::string> argv_;
    bool help_ = false;
    std::map<std::string, std::string> given_;
    std::map<std::string, int> declared_;
    std::vector<std::vector<std::string>> docs_;
};

// Flat JSON object builder; nested objects are passed as raw JSON text.
class Json {
public:
    Json& kv(const std::string& k, const std::string& v) { return raw(k, quote(v)); }
    Json& kv(const std::string& k, const char* v) { return raw(k, quote(v)); }
    Json& kv(const std::string& k, double v) {
        std::ostringstream o;
        o.precision(10);
        o << v;
        return raw(k, o.str());
    }
    Json& kv(const std::string& k, uint64_t v) { return raw(k, std::to_string(v)); }
    Json& kv(const std::string& k, int64_t v) { return raw(k, std::to_string(v)); }
    Json& kv(const std::string& k, int v) { return raw(k, std::to_string(v)); }
    Json& kv(const std::string& k, uint32_t v) { return raw(k, std::to_string(v)); }
    Json& kv(const std::string& k, bool v) { return raw(k, v ? "true" : "false"); }
    Json& raw(const std::string& k, const std::string& json) {
        body_ << (first_ ? "" : ",") << quote(k) << ":" << json;
        first_ = false;
        return *this;
    }
    std::string str() const { return "{" + body_.str() + "}"; }

    static std::string quote(const std::string& s) {
        std::string o = "\"";
        for (char c : s) {
            if (c == '"' || c == '\\') {
                o += '\\';
                o += c;
            } else if ((unsigned char)c < 0x20) {
                char b[8];
                std::snprintf(b, sizeof(b), "\\u%04x", (unsigned)c);
                o += b;
            } else {
                o += c;
            }
        }
        return o + "\"";
    }

private:
    std::ostringstream body_;
    bool first_ = true;
};

inline std::string Args::quote_json(const std::string& s) { return Json::quote(s); }

// GPU_UBENCH_* and CUDA_* variables of this process, as a JSON object: the
// part of a run's configuration that is not on its command line.
inline std::string env_json() {
    std::vector<std::pair<std::string, std::string>> kv;
    for (char** e = environ; e && *e; ++e) {
        const std::string s(*e);
        const size_t eq = s.find('=');
        if (eq == std::string::npos) continue;
        const std::string k = s.substr(0, eq);
        if (k.rfind("GPU_UBENCH_", 0) == 0 || k.rfind("CUDA_", 0) == 0) kv.push_back({k, s.substr(eq + 1)});
    }
    std::sort(kv.begin(), kv.end());
    Json j;
    for (const auto& p : kv) j.kv(p.first, p.second);
    return j.str();
}

inline std::string device_json(int dev) {
    cudaDeviceProp p;
    UB_CHECK(cudaGetDeviceProperties(&p, dev));
    int drv = 0, rt = 0;
    cudaDriverGetVersion(&drv);
    cudaRuntimeGetVersion(&rt);
    char bus[32] = {0};
    cudaDeviceGetPCIBusId(bus, sizeof(bus), dev);
    int clock_khz = 0, mem_clock_khz = 0;
    cudaDeviceGetAttribute(&clock_khz, cudaDevAttrClockRate, dev);
    cudaDeviceGetAttribute(&mem_clock_khz, cudaDevAttrMemoryClockRate, dev);
    Json j;
    j.kv("name", p.name)
        .kv("cc", std::to_string(p.major) + "." + std::to_string(p.minor))
        .kv("sms", p.multiProcessorCount)
        .kv("sm_clock_khz", clock_khz)
        .kv("mem_clock_khz", mem_clock_khz)
        .kv("mem_bus_bits", p.memoryBusWidth)
        .kv("l2_bytes", p.l2CacheSize)
        .kv("smem_per_sm", (uint64_t)p.sharedMemPerMultiprocessor)
        .kv("smem_per_block_optin", (uint64_t)p.sharedMemPerBlockOptin)
        .kv("reserved_smem_per_block", (uint64_t)p.reservedSharedMemPerBlock)
        .kv("max_threads_per_sm", p.maxThreadsPerMultiProcessor)
        .kv("global_mem_bytes", (uint64_t)p.totalGlobalMem)
        .kv("pci_bus_id", bus)
        .kv("driver_version", drv)
        .kv("runtime_version", rt);
    return j.str();
}

inline void emit(const std::string& json, const std::string& path) {
    std::printf("%s\n", json.c_str());
    if (!path.empty()) {
        FILE* f = std::fopen(path.c_str(), "a");
        if (!f) throw std::runtime_error("cannot open " + path);
        std::fprintf(f, "%s\n", json.c_str());
        std::fclose(f);
    }
}

}  // namespace ub
