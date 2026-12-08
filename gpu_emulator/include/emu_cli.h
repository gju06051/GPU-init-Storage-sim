// Emulated-SSD and emulator options shared by queue_bench and cache_bench.
//
// Defaults come from the environment: bam_emu::config() reads the
// GPU_UBENCH_SSD_* variables and emu::options_from_env() the GPU_UBENCH_EMU_*
// ones, so the environment and the command line set the same fields. The
// effective values end up in each record's "emu" object, the variables in its
// "env" object.
#pragma once

#include "emu_ssd.cuh"
#include "ubench_common.h"

namespace ub {

// Declares the options and applies them to bam_emu::config(), which the
// emulated Controllers read, so call it before constructing any. `payload`:
// also offer --data and --doorbells (without them, the payload is the
// pattern, which the caller may override).
inline emu::Options emu_args(Args& a, bool payload) {
    bam_emu::SsdConfig& c = bam_emu::config();
    constexpr uint64_t kUnset = ~0ull;
    const std::string profile = a.str("ssd", c.profile, "emulated SSD profile: optane|samsung980|ideal|custom");
    if (a.given("ssd")) bam_emu::apply_profile(c, profile);
    bam_emu::set_lat_model(c, a.str("lat-model", c.lat_model,
                                    "max: due = max(fetch + lat, rate done); sum: rate done + unloaded lat"));
    const uint64_t lat = a.u64("lat-ns", kUnset, "latency of the selected model, ns (default: the profile's)");
    const std::string miops = a.str("miops", "", "per-command rate, MIOPS (0: unlimited; default: the profile's)");
    const uint64_t ps_per_byte = a.u64("ps-per-byte", kUnset, "byte cost, ps/B (0: unlimited; default: the profile's)");
    if (lat != kUnset) bam_emu::set_latency(c, lat);
    if (a.given("miops")) c.ps_per_cmd = bam_emu::parse_rate(miops.c_str());
    if (ps_per_byte != kUnset) c.ps_per_byte = ps_per_byte;
    if ((a.given("lat-ns") && lat == kUnset) || (a.given("ps-per-byte") && ps_per_byte == kUnset))
        throw std::runtime_error("service value exceeds supported range");
    if (lat != kUnset || a.given("miops") || ps_per_byte != kUnset) bam_emu::mark_custom(c);
    const std::string wlat = a.str("write-lat-ns", "", "write latency, ns (default: inherit selected read latency)");
    const std::string wmiops = a.str("write-miops", "", "write command rate, MIOPS (0: unlimited; default: inherit)");
    const std::string wbyte = a.str("write-ps-per-byte", "", "write byte cost, ps/B (0: unlimited; default: inherit)");
    bam_emu::set_write_service(c, a.given("write-lat-ns") ? wlat.c_str() : nullptr,
                              a.given("write-miops") ? wmiops.c_str() : nullptr,
                              a.given("write-ps-per-byte") ? wbyte.c_str() : nullptr);
    const uint64_t lba = a.u64("lba", c.lba_bytes, "LBA size");
    if (lba > 0xffffffffull) throw std::runtime_error("--lba overflows uint32");
    c.lba_bytes = static_cast<uint32_t>(lba);
    bam_emu::validate_config(c);
    if (payload) {
        const std::string data = a.str("data", bam_emu::data_mode_name(c.data), "payload: pattern|none|copy");
        if (!bam_emu::parse_data_mode(data, c.data)) throw std::runtime_error("--data=" + data + " (want pattern|none|copy)");
        const std::string db = a.str("doorbells", c.doorbells == bam_emu::DoorbellMem::gpu ? "gpu" : "host",
                                     "doorbell region: gpu|host");
        if (db != "gpu" && db != "host") throw std::runtime_error("--doorbells=" + db + " (want gpu|host)");
        c.doorbells = db == "gpu" ? bam_emu::DoorbellMem::gpu : bam_emu::DoorbellMem::host;
    } else {
        c.data = bam_emu::DataMode::pattern;
    }

    emu::Options o = emu::options_from_env();
    o.n_ctas = (int)a.u64("emu-sms", (uint64_t)o.n_ctas, "emulator SMs");
    o.warps_per_cta = (int)a.u64("emu-warps", (uint64_t)o.warps_per_cta, "warps per emulator SM (<= 8)");
    o.idle_sleep_ns = (uint32_t)a.u64("emu-idle-ns", o.idle_sleep_ns, "emulator idle __nanosleep (ns)");
    o.post_batch = (uint32_t)a.u64("emu-post-batch", o.post_batch, "completions per emulator post round (1..32)");
    o.fetch_cap = (uint32_t)a.u64("emu-fetch-cap", o.fetch_cap, "commands fetched per queue visit (0: all)");
    o.fifo_cap = (uint32_t)a.u64("emu-fifo-cap", o.fifo_cap, "commands in flight per queue, power of two (0: SQ size)");
    o.sample_ns = (uint32_t)(a.f64("emu-sample-us", o.sample_ns / 1e3, "in-flight series period (us)") * 1e3);
    o.series_cap = (uint32_t)a.u64("emu-series-cap", o.series_cap, "in-flight series samples kept");
    o.debug_q = std::stoi(a.str("emu-debug-q", std::to_string(o.debug_q),
                                "record the posts of this global queue index (-1: off)"));
    o.pair_copy = (uint32_t)a.u64("emu-pair-copy", o.pair_copy,
                                  "copy mode: two 4 KiB reads copied together (0: one at a time)");
    o.post_first = (uint32_t)a.u64("emu-post-first", o.post_first,
                                   "post due commands before fetching, due against the post time (0: old order)");
    return o;
}

}  // namespace ub
