// Resolve and validate image layouts before allocating any backing memory.
#pragma once
#include "emu_config.h"
#include <algorithm>
#include <fstream>

namespace emu {
struct ImageRegionSpec {
    bam_emu::ImageSegment segment;
    uint64_t source_bytes;  // actual file bytes, before zero padding
};

inline std::vector<ImageRegionSpec> resolve_image(const std::string& spec, uint64_t capacity) {
    std::vector<ImageRegionSpec> out;
    for (auto s : bam_emu::parse_image(spec)) {
        uint64_t source = 0;
        if (!s.file.empty()) {
            std::ifstream f(s.file, std::ios::binary | std::ios::ate);
            if (!f || f.tellg() < 0) throw std::runtime_error("cannot size SSD image: " + s.file);
            const uint64_t size = static_cast<uint64_t>(f.tellg());
            if (s.skip > size) throw std::runtime_error("skip beyond SSD image: " + s.file);
            source = s.bytes = size - s.skip;
        }
        if (!s.bytes || s.bytes > ~0ull - 0xffffull) throw std::runtime_error("empty/overflowed SSD image region");
        s.bytes = (s.bytes + 0xffffull) & ~0xffffull;
        if (s.offset % 16 || s.offset > capacity || s.bytes > capacity - s.offset)
            throw std::runtime_error("SSD image region is unaligned or exceeds capacity");
        for (const auto& prev : out) {
            const auto& p = prev.segment;
            if (s.offset < p.offset + p.bytes && p.offset < s.offset + s.bytes)
                throw std::runtime_error("overlapping SSD image regions (including 64 KiB padding)");
        }
        out.push_back({s, source});
    }
    if (out.empty()) throw std::runtime_error("data=copy needs a nonempty SSD image");
    return out;
}

inline void read_image_chunk(std::ifstream& f, char* dst, size_t bytes, const std::string& path) {
    f.read(dst, static_cast<std::streamsize>(bytes));
    if (f.gcount() != static_cast<std::streamsize>(bytes) || f.bad())
        throw std::runtime_error("short/failed SSD image read: " + path);
}
}  // namespace emu
