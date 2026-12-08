#pragma once

#include <charconv>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <stdexcept>
#include <string>

namespace gd_io {

constexpr unsigned page_bytes = 4096;
constexpr unsigned words_per_page = page_bytes / sizeof(uint64_t);
constexpr unsigned warp_words = 32;

struct PageReadOptions {
    unsigned pages = 2;
    unsigned passes = 2;
    unsigned cache_pages = 4;
    unsigned prefetch_pages = 0;
};

inline PageReadOptions page_read_options(int argc, char** argv) {
    PageReadOptions opts;
    for (int i = 1; i < argc; i += 2) {
        const std::string key = argv[i];
        if (i + 1 == argc) throw std::invalid_argument("missing value for " + key);
        const std::string text = argv[i + 1];
        unsigned value = 0;
        const auto parsed = std::from_chars(text.data(), text.data() + text.size(), value);
        if (parsed.ec != std::errc{} || parsed.ptr != text.data() + text.size() ||
            (!value && key != "--prefetch-pages"))
            throw std::invalid_argument("invalid integer for " + key);
        if (key == "--pages") opts.pages = value;
        else if (key == "--passes") opts.passes = value;
        else if (key == "--cache-pages") opts.cache_pages = value;
        else if (key == "--prefetch-pages") opts.prefetch_pages = value;
        else throw std::invalid_argument("unknown option: " + key);
    }
    if (opts.prefetch_pages >= opts.pages)
        throw std::invalid_argument("--prefetch-pages must be smaller than the working set");
    if (uint64_t(opts.pages) * opts.passes > std::numeric_limits<size_t>::max() / (warp_words * sizeof(uint64_t)))
        throw std::invalid_argument("page read result is too large");
    return opts;
}

// The simulator's PATTERN SSD stores the absolute 64-bit word index at each word.
inline int verify_page_reads(const char* mode, PageReadOptions opts, const uint64_t* output) {
    const size_t count = size_t(opts.passes) * opts.pages * warp_words;
    size_t bad = 0;
    for (size_t i = 0; i < count; ++i) {
        const size_t page = (i / warp_words) % opts.pages;
        if (output[i] != page * words_per_page + i % warp_words) ++bad;
    }
    std::printf("GDIO_SOFTWARE_RESULT {\"mode\":\"%s\",\"pages\":%u,\"passes\":%u,"
                "\"cache_pages\":%u,\"prefetch_pages\":%u,\"checked_words\":%zu,\"mismatches\":%zu}\n",
                mode, opts.pages, opts.passes, opts.cache_pages, opts.prefetch_pages, count, bad);
    return bad == 0 ? 0 : 1;
}

}  // namespace gd_io
