// Emulated-SSD configuration and the registry of emulated controllers.
//
// The emulated controllers replace BaM's libnvm/kernel-module path (see
// ctrl.h, queue.h and buffer.h in this directory). Their service model is
// configured here, either programmatically or through GPU_UBENCH_SSD_*
// environment variables, so that programs which only construct BaM
// `Controller`s can be pointed at an emulated device without source changes.
#pragma once

#include <cmath>
#include <cerrno>
#include <cctype>
#include <limits>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

struct Controller;

namespace bam_emu {

enum class DataMode : uint32_t {
    none = 0,     // no payload movement (SwarmIO's skip_io)
    pattern = 1,  // write a deterministic pattern: word w of the device holds w
    copy = 2,     // copy from/to a backing store (GPU or mapped host memory)
};

enum class DoorbellMem : uint32_t {
    gpu = 0,   // doorbell "BAR" in GPU memory (default)
    host = 1,  // doorbell "BAR" in mapped pinned host memory: BaM's MMIO
               // doorbell stores cross PCIe, and the emulator polls over PCIe
};

struct SsdConfig {
    std::string profile = "optane";
    // Service model, per emulated SSD. rate_done advances a per-device
    // virtual clock by max(ps_per_cmd, bytes * ps_per_byte) per command.
    //   lat_model "max": due = max(fetch_time + lat_ns, rate_done), the
    //     simulator's "max(rate completion, sampled latency)" rule with a fixed
    //     latency; lat_ns is BaM's loaded mean latency.
    //   lat_model "sum": due = rate_done + lat0_ns, queueing at the rate plus
    //     an unloaded latency, so the latency grows with the device's queue
    //     depth (docs/artifact_audit_rtx3090_20260926.md, sections 5 and 7).
    // GPU_UBENCH_SSD_LAT_MODEL picks the model; GPU_UBENCH_SSD_LAT_NS (and the
    // programs' --lat-ns) set the latency of the model picked.
    uint64_t lat_ns = 11000;
    uint64_t lat0_ns = 11000;
    std::string lat_model = "max";
    uint64_t ps_per_cmd = 196078;  // 5.1 MIOPS at 512 B
    uint64_t ps_per_byte = 163;    // 1.5 MIOPS at 4 KiB
    // Unset fields inherit the corresponding read envelope, including after
    // profile/model changes. Zero is a real override (no latency/rate limit).
    uint64_t write_lat_ns = ~0ull;
    uint64_t write_ps_per_cmd = ~0ull;
    uint64_t write_ps_per_byte = ~0ull;
    uint32_t lba_bytes = 512;      // namespace LBA data size
    uint32_t mps = 4096;           // controller memory page size (CC.MPS)
    uint32_t max_queues = 128;     // I/O queue pairs granted by the controller
    uint32_t mqes = 65535;         // CAP.MQES (zero-based)
    bool cqr = true;               // CAP.CQR: BaM then caps SQ at 1024, CQ at 4096
    uint64_t capacity_bytes = 1ull << 40;
    DataMode data = DataMode::pattern;
    DoorbellMem doorbells = DoorbellMem::gpu;
    // DataMode::copy: the device's contents are regions of the address space,
    //   "<offset>=<file>:<skip>"  file bytes after <skip> at <offset>, or
    //   "<offset>=zero:<bytes>"   a zero-filled writable region,
    // separated by ';'. Reads outside every region return zeros, writes
    // outside are dropped. This is the simulator's GIDS_BAM_SSD_IMAGE rule
    // (EMOGI payloads land after their 16-byte header at the -l/-w offset).
    std::string image;
    bool backing_on_host = false;  // regions in mapped pinned host memory
    std::string image_save;        // if set, regions are written to <this>.r<k> at stop
};

inline const char* data_mode_name(DataMode m) {
    switch (m) {
        case DataMode::none: return "none";
        case DataMode::pattern: return "pattern";
        case DataMode::copy: return "copy";
    }
    return "?";
}

inline uint64_t ps_per_cmd_for_miops(double miops) {
    if (!std::isfinite(miops) || miops < 0 ||
        (miops > 0 && (1e6 / miops >= static_cast<double>(std::numeric_limits<long long>::max()) ||
                      1e6 / miops < 0.5))) throw std::runtime_error("bad MIOPS rate");
    return miops > 0 ? (uint64_t)std::llround(1e6 / miops) : 0;
}

inline uint64_t latency_in_effect(const SsdConfig& c) { return c.lat_model == "sum" ? c.lat0_ns : c.lat_ns; }

inline uint64_t write_latency(const SsdConfig& c) {
    return c.write_lat_ns == ~0ull ? latency_in_effect(c) : c.write_lat_ns;
}
inline uint64_t write_command_cost(const SsdConfig& c) {
    return c.write_ps_per_cmd == ~0ull ? c.ps_per_cmd : c.write_ps_per_cmd;
}
inline uint64_t write_byte_cost(const SsdConfig& c) {
    return c.write_ps_per_byte == ~0ull ? c.ps_per_byte : c.write_ps_per_byte;
}

// The latency of the selected model (lat_ns for "max", lat0_ns for "sum").
inline void set_latency(SsdConfig& c, uint64_t ns) { (c.lat_model == "sum" ? c.lat0_ns : c.lat_ns) = ns; }

// A profile with some of its values overridden is reported as "<name>+".
inline void mark_custom(SsdConfig& c) {
    if (c.profile.empty() || c.profile.back() != '+') c.profile += "+";
}

inline uint64_t service_u64(const char* value, const char* name) {
    char* end = nullptr;
    errno = 0;
    const auto n = std::strtoull(value, &end, 0);
    if (!std::isdigit(static_cast<unsigned char>(*value)) || end == value || *end || errno || n == ~0ull)
        throw std::runtime_error(std::string("bad ") + name + ": " + value);
    return n;
}

inline uint32_t service_u32(const char* value, const char* name) {
    const uint64_t n = service_u64(value, name);
    if (n > 0xffffffffull) throw std::runtime_error(std::string("overflow in ") + name);
    return static_cast<uint32_t>(n);
}

inline uint64_t parse_rate(const char* value) {
    char* end = nullptr;
    errno = 0;
    const double rate = std::strtod(value, &end);
    if (!*value || end == value || *end || errno) throw std::runtime_error("bad MIOPS rate");
    return ps_per_cmd_for_miops(rate);
}

// Check before allocating controller memory or doing LBA/rate arithmetic.
inline void validate_config(const SsdConfig& c) {
    if (c.lba_bytes < 512 || c.lba_bytes > 65536 || (c.lba_bytes & (c.lba_bytes - 1)))
        throw std::runtime_error("LBA size must be a power of two in 512..65536");
    if (c.mps < 4096 || c.mps > 65536 || (c.mps & (c.mps - 1)))
        throw std::runtime_error("MPS must be a power of two in 4096..65536");
    if (!c.capacity_bytes || c.capacity_bytes % c.lba_bytes)
        throw std::runtime_error("capacity must be a positive multiple of LBA size");
    if (!c.max_queues || c.max_queues > 65535 || c.mqes < 1 || c.mqes > 65535)
        throw std::runtime_error("invalid queue limits");
    if (c.lat_model != "max" && c.lat_model != "sum") throw std::runtime_error("invalid latency model");
    // Reserve room for a warp's 32 maximum-size commands and a running clock.
    const uint64_t budget = std::numeric_limits<uint64_t>::max() / 64;
    if (c.ps_per_cmd > budget || write_command_cost(c) > budget ||
        c.ps_per_byte > budget / (2u << 20) || write_byte_cost(c) > budget / (2u << 20) ||
        latency_in_effect(c) > budget || write_latency(c) > budget)
        throw std::runtime_error("service envelope exceeds arithmetic limits");
}

// Shared by environment and CLI overrides, so invalid values cannot silently
// turn a requested write limit into an unlimited/overflowed device.
inline void set_write_service(SsdConfig& c, const char* latency, const char* miops, const char* byte_cost) {
    if (latency) c.write_lat_ns = service_u64(latency, "write latency ns");
    if (byte_cost) c.write_ps_per_byte = service_u64(byte_cost, "write ps/byte");
    if (miops) {
        c.write_ps_per_cmd = parse_rate(miops);
    }
    if (latency || miops || byte_cost) mark_custom(c);
}

inline void set_lat_model(SsdConfig& c, const std::string& m) {
    if (m != "max" && m != "sum") throw std::runtime_error("bad latency model: " + m + " (max|sum)");
    c.lat_model = m;
}

// Named profiles. `optane` and `samsung980` carry the envelopes of the
// simulator's reviewed configs (AccelSim2-GIDS/gids/configs/storage/
// intel_optane_p5800x.json and samsung_980pro.json; docs/
// storage_device_profiles.md): 5.1/1.5 MIOPS at 512 B/4 KiB with 11 us, and
// 0.8 MIOPS with 324 us. As in the simulator, those latencies (lat_ns) are
// BaM's loaded mean latencies used as effective inputs, not unloaded media
// latencies. lat0_ns, the "sum" model's unloaded latency: 70 us for
// samsung980, fitted to the artifact's array rows (525/385 ms; the fit gives
// 544/383 ms, audit section 7); optane keeps 11 us (not fitted: no loaded
// artifact row separates the two).
inline void apply_profile(SsdConfig& c, const std::string& name) {
    if (name == "optane") {
        c.lat_ns = 11000;
        c.lat0_ns = 11000;
        c.ps_per_cmd = ps_per_cmd_for_miops(5.1);
        c.ps_per_byte = (uint64_t)std::ceil(1e6 / 1.5 / 4096.0);
    } else if (name == "samsung980") {
        c.lat_ns = 324000;
        c.lat0_ns = 70000;
        c.ps_per_cmd = ps_per_cmd_for_miops(0.8);
        c.ps_per_byte = (uint64_t)std::floor(1e6 / 0.8 / 4096.0);
    } else if (name == "ideal") {
        c.lat_ns = 0;
        c.lat0_ns = 0;
        c.ps_per_cmd = 0;
        c.ps_per_byte = 0;
    } else if (name == "custom") {
        // keep current values
    } else {
        throw std::runtime_error("unknown SSD profile: " + name +
                                 " (optane|samsung980|ideal|custom)");
    }
    c.profile = name;
    if (c.write_lat_ns != ~0ull || c.write_ps_per_cmd != ~0ull || c.write_ps_per_byte != ~0ull) mark_custom(c);
}

inline bool parse_data_mode(const std::string& s, DataMode& m) {
    if (s == "none") m = DataMode::none;
    else if (s == "pattern") m = DataMode::pattern;
    else if (s == "copy") m = DataMode::copy;
    else return false;
    return true;
}

inline void load_env(SsdConfig& c) {
    auto get = [](const char* k) -> const char* {
        const char* v = std::getenv(k);
        return (v && *v) ? v : nullptr;
    };
    if (const char* v = get("GPU_UBENCH_SSD_PROFILE")) apply_profile(c, v);
    if (const char* v = get("GPU_UBENCH_SSD_LAT_MODEL")) set_lat_model(c, v);
    if (const char* v = get("GPU_UBENCH_SSD_LAT_NS")) set_latency(c, service_u64(v, "latency")), mark_custom(c);
    if (const char* v = get("GPU_UBENCH_SSD_MIOPS")) c.ps_per_cmd = parse_rate(v), mark_custom(c);
    if (const char* v = get("GPU_UBENCH_SSD_PS_PER_BYTE")) c.ps_per_byte = service_u64(v, "ps/byte"), mark_custom(c);
    set_write_service(c, get("GPU_UBENCH_SSD_WRITE_LAT_NS"), get("GPU_UBENCH_SSD_WRITE_MIOPS"),
                      get("GPU_UBENCH_SSD_WRITE_PS_PER_BYTE"));
    if (const char* v = get("GPU_UBENCH_SSD_LBA")) c.lba_bytes = service_u32(v, "LBA size");
    if (const char* v = get("GPU_UBENCH_SSD_QUEUES")) c.max_queues = service_u32(v, "queues");
    if (const char* v = get("GPU_UBENCH_SSD_DATA")) {
        if (!parse_data_mode(v, c.data)) throw std::runtime_error(std::string("bad GPU_UBENCH_SSD_DATA: ") + v);
    }
    if (const char* v = get("GPU_UBENCH_SSD_IMAGE")) {
        c.image = v;
        c.data = DataMode::copy;
    }
    if (const char* v = get("GPU_UBENCH_SSD_BACKING")) {
        std::string s(v);
        if (s == "gpu") c.backing_on_host = false;
        else if (s == "host") c.backing_on_host = true;
        else throw std::runtime_error("bad GPU_UBENCH_SSD_BACKING: " + s);
    }
    if (const char* v = get("GPU_UBENCH_SSD_IMAGE_SAVE")) c.image_save = v;
    if (const char* v = get("GPU_UBENCH_SSD_CAPACITY")) c.capacity_bytes = service_u64(v, "capacity");
    if (const char* v = get("GPU_UBENCH_SSD_DOORBELL")) {
        std::string s(v);
        if (s == "gpu") c.doorbells = DoorbellMem::gpu;
        else if (s == "host") c.doorbells = DoorbellMem::host;
        else throw std::runtime_error("bad GPU_UBENCH_SSD_DOORBELL: " + s);
    }
}

inline SsdConfig& config() {
    static SsdConfig c = [] {
        SsdConfig x;
        load_env(x);
        return x;
    }();
    return c;
}

struct ImageSegment {
    uint64_t offset = 0;
    std::string file;  // empty: zero-filled region
    uint64_t skip = 0;
    uint64_t bytes = 0;  // zero region size, or file size - skip once resolved
};

inline uint64_t parse_u64(const std::string& s) {
    unsigned shift = 0;
    if (!s.empty()) {
        const char last = s.back();
        shift = last == 'k' || last == 'K' ? 10 : last == 'm' || last == 'M' ? 20 :
                last == 'g' || last == 'G' ? 30 : 0;
    }
    const std::string digits = shift ? s.substr(0, s.size() - 1) : s;
    const uint64_t v = service_u64(digits.c_str(), "SSD image number");
    if (v > (std::numeric_limits<uint64_t>::max() >> shift)) throw std::runtime_error("SSD image number overflow");
    return v << shift;
}

inline std::vector<ImageSegment> parse_image(const std::string& spec) {
    std::vector<ImageSegment> out;
    size_t a = 0;
    while (a < spec.size()) {
        size_t b = spec.find(';', a);
        if (b == std::string::npos) b = spec.size();
        const std::string item = spec.substr(a, b - a);
        a = b + 1;
        if (item.empty()) continue;
        const size_t eq = item.find('='), colon = item.rfind(':');
        if (eq == std::string::npos || colon == std::string::npos || colon < eq)
            throw std::runtime_error("bad SSD image segment '" + item + "' (want <off>=<file>:<skip> or <off>=zero:<bytes>)");
        ImageSegment g;
        g.offset = parse_u64(item.substr(0, eq));
        const std::string what = item.substr(eq + 1, colon - eq - 1);
        if (what.empty()) throw std::runtime_error("empty SSD image filename");
        const uint64_t n = parse_u64(item.substr(colon + 1));
        if (what == "zero") g.bytes = n;
        else g.file = what, g.skip = n;
        out.push_back(g);
    }
    return out;
}

inline std::string describe(const SsdConfig& c) {
    std::ostringstream o;
    o << "profile=" << c.profile << " lat_model=" << c.lat_model << " latency_ns=" << latency_in_effect(c)
      << " ps_per_cmd=" << c.ps_per_cmd
      << " ps_per_byte=" << c.ps_per_byte << " lba=" << c.lba_bytes << " mps=" << c.mps
      << " write_latency_ns=" << write_latency(c) << " write_ps_per_cmd=" << write_command_cost(c)
      << " write_ps_per_byte=" << write_byte_cost(c)
      << " queues=" << c.max_queues << " data=" << data_mode_name(c.data)
      << " doorbells=" << (c.doorbells == DoorbellMem::gpu ? "gpu" : "host");
    return o.str();
}

// Every emulated Controller registers itself; the emulator runtime serves the
// queues of all registered controllers.
class Registry {
public:
    uint32_t add(Controller* c) {
        ctrls_.push_back(c);
        return (uint32_t)(ctrls_.size() - 1);
    }
    void remove(Controller* c) {
        for (auto& p : ctrls_)
            if (p == c) p = nullptr;
    }
    const std::vector<Controller*>& controllers() const { return ctrls_; }

private:
    std::vector<Controller*> ctrls_;
};

inline Registry& registry() {
    static Registry r;
    return r;
}

}  // namespace bam_emu
