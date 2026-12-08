#include "emu_config.h"
#include "emu_service.h"
#include "emu_image.h"
#include "emu_request.h"

#include <algorithm>
#include <cassert>
#include <string>

using emu::service::cost_ps;
using emu::service::due_ns;

// A serial reference for virtual-clock reservation. GPU fetch() reserves a
// warp's prefix sum atomically; neither variant may bank credit while idle.
uint64_t schedule(uint64_t& clock, uint64_t fetch, uint64_t base, uint64_t cost, uint64_t lat, bool sum) {
    clock = std::max(clock, (fetch - base) * 1000) + cost;
    return due_ns(fetch, base, clock, lat, sum);
}

void schedules() {
    assert(cost_ps(512, 200000, 100) == 200000);
    assert(cost_ps(4096, 200000, 100) == 409600);
    assert(cost_ps(4096, 0, 0) == 0);
    assert(due_ns(100, 100, 1, 0, false) == 101);  // fractional ns rounds up
    assert(due_ns(100, 100, 1000, 0, false) == 101);
    assert(due_ns(100, 100, 1001, 0, false) == 102);
    for (bool sum : {false, true}) {
        uint64_t clock = 0;
        // The same device serves a read then a slower write then another read.
        assert(schedule(clock, 100, 100, 1000000, 100, sum) == (sum ? 1200 : 1100));
        assert(schedule(clock, 100, 100, 4000000, 300, sum) == (sum ? 5400 : 5100));
        assert(schedule(clock, 100, 100, 1000000, 100, sum) == (sum ? 6200 : 6100));
        assert(clock == 6000000);
        assert(schedule(clock, 100000, 100, 1000000, 100, sum) == (sum ? 101100 : 101000));
        uint64_t other_device = 0;
        assert(schedule(other_device, 100, 100, 1000000, 100, sum) == (sum ? 1200 : 1100));
    }
    // Defaults must give the exact old kernel formula, not merely similar throughput.
    for (uint64_t i = 0; i < 10000; ++i) {
        const uint64_t base = 1000000, fetch = base + i * 17, end = i * 87321, lat = i % 23 * 11000;
        const uint64_t old_rate = base + (end + 999) / 1000;
        assert(due_ns(fetch, base, end, lat, false) == std::max(old_rate, fetch + lat));
        assert(due_ns(fetch, base, end, lat, true) == old_rate + lat);
    }
}

void configuration() {
    using namespace bam_emu;
    SsdConfig c;
    for (const char* profile : {"optane", "samsung980", "ideal"}) {
        apply_profile(c, profile);
        for (const char* model : {"max", "sum"}) {
            set_lat_model(c, model);
            assert(write_latency(c) == latency_in_effect(c));
            assert(write_command_cost(c) == c.ps_per_cmd);
            assert(write_byte_cost(c) == c.ps_per_byte);
        }
    }
    set_write_service(c, "90000", "0.25", nullptr);
    apply_profile(c, "samsung980");
    assert(c.profile == "samsung980+");
    assert(write_latency(c) == 90000 && write_command_cost(c) == 4000000);
    assert(write_byte_cost(c) == c.ps_per_byte);
    set_write_service(c, "0", "0", "0");
    assert(write_latency(c) == 0 && write_command_cost(c) == 0 && write_byte_cost(c) == 0);
    for (const char* invalid : {"", "-1", " 1", "\t-1", "junk", "3x", "18446744073709551616",
                                "18446744073709551615"}) {
        bool threw = false;
        try { set_write_service(c, invalid, nullptr, nullptr); } catch (const std::runtime_error&) { threw = true; }
        assert(threw);
    }
    for (const char* invalid : {"", "-1", "NaN", "inf", "1junk", "1e-300", "1e300"}) {
        bool threw = false;
        try { set_write_service(c, nullptr, invalid, nullptr); } catch (const std::runtime_error&) { threw = true; }
        assert(threw);
    }
}

template<class F> void rejects(F fn) {
    bool threw = false;
    try { fn(); } catch (const std::runtime_error&) { threw = true; }
    assert(threw);
}

void images(const std::string& file) {
    { std::ofstream f(file, std::ios::binary); f << "abc"; }
    const auto regions = emu::resolve_image("0=" + file + ":0;65536=zero:64k", 131072);
    assert(regions.size() == 2 && regions[0].source_bytes == 3 && regions[0].segment.bytes == 65536);
    for (const char* spec : {"", "0=zero:0", "1=zero:64k", "0=zero:64k;512=zero:64k",
                             "131072=zero:64k", "0=zero:18446744073709551614", "0=:0",
                             "0=zero:-1", "0=zero:99999999999999999999g"})
        rejects([&] { emu::resolve_image(spec, 131072); });
    rejects([&] { emu::resolve_image("0=" + file + ":4", 131072); });
    rejects([&] { emu::resolve_image("0=" + file + ".missing:0", 131072); });
    std::ifstream f(file, std::ios::binary);
    char buf[4];
    rejects([&] { emu::read_image_chunk(f, buf, sizeof(buf), file); });
}

void requests() {
    using emu::RequestError;
    auto check = [](uint32_t op, uint32_t ns, uint64_t lba, uint32_t blocks, uint64_t prp1, uint64_t prp2) {
        return emu::request_error(op, ns, 1, lba, blocks, 8192, 512, 4096, prp1, prp2, true);
    };
    assert(check(2, 1, 8191, 1, 4096, 0) == RequestError::ok);
    assert(check(0, 1, 0, 1, 4096, 0) == RequestError::opcode);
    assert(check(2, 2, 0, 1, 4096, 0) == RequestError::nsid);
    assert(check(2, 1, ~0ull, 1, 4096, 0) == RequestError::lba);
    assert(check(2, 1, 8191, 2, 4096, 0) == RequestError::lba);
    assert(check(2, 1, 0, 4097, 4096, 8192) == RequestError::transfer);
    assert(check(2, 1, 0, 1, 0, 0) == RequestError::prp1);
    assert(check(2, 1, 0, 1, 4097, 0) == RequestError::prp1);
    assert(check(2, 1, 0, 9, 4096, 0) == RequestError::prp2);
    assert(check(2, 1, 0, 9, 4096, 8193) == RequestError::prp2);
    assert(check(2, 1, 0, 9, 4096, 8192) == RequestError::ok);
    assert(emu::request_error(2, 1, 1, 0, 1, 128, 512, 4096, 0, 0, false) == RequestError::ok);
}

int main(int argc, char** argv) {
    assert(argc >= 2);
    const std::string mode = argv[1];
    if (mode == "schedule") schedules();
    else if (mode == "config") configuration();
    else if (mode == "requests") requests();
    else if (mode == "images") { assert(argc == 3); images(argv[2]); }
    else if (mode == "reject_env") {
        rejects([] { bam_emu::SsdConfig c; bam_emu::load_env(c); bam_emu::validate_config(c); });
    }
    else if (mode == "env") {
        bam_emu::SsdConfig c;
        bam_emu::load_env(c);
        assert(bam_emu::write_latency(c) == 90000);
        assert(bam_emu::write_command_cost(c) == 4000000);
        assert(bam_emu::write_byte_cost(c) == 0);
    } else return 2;
}
