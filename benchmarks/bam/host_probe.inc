// Host side of the diagnostic hit probe (k_probe.cuh, bam/hit_probe.py). The grid is
// fixed by n_warps (not by the device's SM count) so both backends run the same
// concurrency; sw = 1 (direct mode) runs BaM's software path on device memory
// (sw = 2 adds its L1-invalidation and descriptor-load costs);
// prewarm = 1 loads every page with one warp before the first pass's probe.

struct HitProbe : Workload {
    uint64_t n_pages, page_elems, n_warps;
    uint32_t spread, iters, chase, sw, prewarm;
    bool warmed = false;
    int64_t *sink, *warm_sink;
    unsigned long long *page_state, *counters;
    uint64_t *page_slot, *desc;
    void declare(Storage& s, const KeyValues& p, const std::string& b, int dev) override {
        s.add<int64_t>(p, b, "data", dev);
    }
    void setup(const KeyValues& p, const std::string& b) override {
        n_pages = p.u64("n_pages"), page_elems = p.u64("page_elems"), n_warps = p.u64("n_warps");
        spread = (uint32_t)p.u64("spread"), iters = (uint32_t)p.u64("iters"), chase = (uint32_t)p.u64("chase");
        sw = (uint32_t)p.u64("sw"), prewarm = (uint32_t)p.u64("prewarm");
        sink = dalloc<int64_t>(n_warps * 32), warm_sink = dalloc<int64_t>(32);
        page_state = dalloc<unsigned long long>(n_pages), counters = dalloc<unsigned long long>(2);
        page_slot = upload_input<uint64_t>(b, "page_slot", n_pages);
        const uint64_t chain[3] = {1, 2, 0};
        desc = dalloc<uint64_t>(3);
        BW_CHECK(cudaMemcpy(desc, chain, sizeof(chain), cudaMemcpyHostToDevice));
    }
    template <bool kBam>
    void pass(Storage& s, const Launch& L) {
        const uint32_t threads = (uint32_t)std::min<uint64_t>(n_warps * 32, L.block);
        const uint32_t blocks = (uint32_t)((n_warps * 32 + threads - 1) / threads);
        if (prewarm && !warmed)  // one warp touches every page once: the misses come without a polling crowd
            bw::hit_probe<<<1, 32, 0, L.stream>>>(accessor<kBam, int64_t>(s, "data"), n_pages, (uint32_t)page_elems, 0,
                                                  (uint32_t)n_pages, 0, 1, warm_sink);
        warmed = true;
        if (sw && !kBam)
            bw::hit_probe_sw<<<blocks, threads, 0, L.stream>>>(s.get<int64_t>("data").direct, n_pages,
                                                               (uint32_t)page_elems, spread, iters, chase, n_warps,
                                                               page_state, page_slot, counters, desc, sw == 2 ? 1u : 0u,
                                                               sink);
        else
            bw::hit_probe<<<blocks, threads, 0, L.stream>>>(accessor<kBam, int64_t>(s, "data"), n_pages,
                                                            (uint32_t)page_elems, spread, iters, chase, n_warps, sink);
        check_launch();
    }
    void run(Storage& s, const Launch& L, bool bam) override { BW_DISPATCH(s, L, bam); }
    void save(Outputs& o) override { o.save_dev("sink", sink, n_warps * 32); }
};

std::unique_ptr<Workload> make_probe(const std::string& name) {
    if (name == "hit_probe") return std::make_unique<HitProbe>();
    return nullptr;
}
