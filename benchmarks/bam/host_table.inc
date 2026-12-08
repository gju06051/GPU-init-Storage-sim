// Host side of the table workloads: sort (12), strings (13), CSV decode (14),
// dataframe query (22), column transform and rolling window (27). Included by
// workloads.cu after the shared helpers.

struct SortGather : Workload {
    uint64_t n_rows, n_cols, passes, tiles;
    int64_t *keys_a, *keys_b, *perm_a, *perm_b, *out;
    uint32_t* hist;
    void declare(Storage& s, const KeyValues& p, const std::string& b, int dev) override {
        s.add<int64_t>(p, b, "keys", dev);
        s.add<int64_t>(p, b, "payload", dev);
    }
    void setup(const KeyValues& p, const std::string&) override {
        n_rows = p.u64("n_rows"), n_cols = p.u64("n_cols");
        passes = (p.u64("key_bits") + 7) / 8;
        tiles = (n_rows + bw::kSortTile - 1) / bw::kSortTile;
        keys_a = dalloc<int64_t>(n_rows), keys_b = dalloc<int64_t>(n_rows);
        perm_a = dalloc<int64_t>(n_rows), perm_b = dalloc<int64_t>(n_rows);
        hist = dalloc<uint32_t>(tiles * 256), out = dalloc<int64_t>(n_rows * (n_cols + 2));
    }
    template <bool kBam>
    void pass(Storage& s, const Launch& L) {
        bw::sort_load_keys<<<L.grid_threads(n_rows), L.block, 0, L.stream>>>(accessor<kBam, int64_t>(s, "keys"), n_rows,
                                                                              keys_a, perm_a);
        int64_t *k_in = keys_a, *k_out = keys_b, *p_in = perm_a, *p_out = perm_b;
        for (uint64_t d = 0; d < passes; d++) {
            BW_CHECK(cudaMemsetAsync(hist, 0, tiles * 256 * sizeof(uint32_t), L.stream));
            bw::sort_histogram<<<L.grid_threads(n_rows), L.block, 0, L.stream>>>(k_in, n_rows, 8 * d, hist);
            bw::sort_scan<<<1, 1, 0, L.stream>>>(hist, tiles);
            bw::sort_scatter<<<L.grid_threads(tiles), L.block, 0, L.stream>>>(k_in, p_in, n_rows, 8 * d, hist, k_out,
                                                                                p_out);
            std::swap(k_in, k_out), std::swap(p_in, p_out);
        }
        bw::sort_gather<<<L.grid_threads(n_rows * (n_cols + 2)), L.block, 0, L.stream>>>(
            accessor<kBam, int64_t>(s, "payload"), n_rows, n_cols, k_in, p_in, out);
        check_launch();
    }
    void run(Storage& s, const Launch& L, bool bam) override { BW_DISPATCH(s, L, bam); }
    void save(Outputs& o) override { o.save_dev("columns", out, n_rows * (n_cols + 2)); }
};

struct StringsMatch : Workload {
    uint64_t n_rows, contains_len, find_len;
    int64_t* offsets;
    uint8_t *contains_pat, *find_pat, *contains;
    int32_t *find, *lengths;
    void declare(Storage& s, const KeyValues& p, const std::string& b, int dev) override {
        s.add<uint64_t>(p, b, "chars", dev);
    }
    void setup(const KeyValues& p, const std::string& b) override {
        n_rows = p.u64("n_rows"), contains_len = p.u64("contains_len"), find_len = p.u64("find_len");
        offsets = upload_input<int64_t>(b, "offsets", n_rows + 1);
        contains_pat = upload_input<uint8_t>(b, "contains_pattern", contains_len);
        find_pat = upload_input<uint8_t>(b, "find_pattern", find_len);
        contains = dalloc<uint8_t>(n_rows), find = dalloc<int32_t>(n_rows), lengths = dalloc<int32_t>(n_rows);
    }
    template <bool kBam>
    void pass(Storage& s, const Launch& L) {
        bw::strings_match<<<L.grid_threads(n_rows), L.block, 0, L.stream>>>(
            accessor<kBam, uint64_t>(s, "chars"), offsets, n_rows, contains_pat, (uint32_t)contains_len, find_pat,
            (uint32_t)find_len, contains, find, lengths);
        check_launch();
    }
    void run(Storage& s, const Launch& L, bool bam) override { BW_DISPATCH(s, L, bam); }
    void save(Outputs& o) override {
        o.save_dev("contains", contains, n_rows);
        o.save_dev("find", find, n_rows);
        o.save_dev("lengths", lengths, n_rows);
    }
};

struct CsvDecode : Workload {
    uint64_t n_bytes, header, n_cols, max_rows, tiles;
    int64_t *newlines, *out;
    int32_t* bad;
    uint32_t* tile_counts;
    uint64_t *tile_offsets, *d_tiles, *n_rows;
    void declare(Storage& s, const KeyValues& p, const std::string& b, int dev) override {
        s.add<uint64_t>(p, b, "csv", dev);
    }
    void setup(const KeyValues& p, const std::string&) override {
        n_bytes = p.u64("n_bytes"), header = p.u64("header_bytes"), n_cols = p.u64("n_cols");
        max_rows = p.u64("max_rows");
        tiles = tile_bound(n_bytes);
        tile_counts = dalloc<uint32_t>(tiles), tile_offsets = dalloc<uint64_t>(tiles);
        d_tiles = dalloc<uint64_t>(1), n_rows = dalloc<uint64_t>(1), bad = dalloc<int32_t>(1);
        newlines = dalloc<int64_t>(max_rows), out = dalloc<int64_t>(max_rows * n_cols);
    }
    template <bool kBam>
    void pass(Storage& s, const Launch& L) {
        using Acc = decltype(accessor<kBam, uint64_t>(s, "csv"));
        const Acc words = accessor<kBam, uint64_t>(s, "csv");
        BW_CHECK(cudaMemsetAsync(bad, 0, sizeof(int32_t), L.stream));
        compact(L, bw::NewlineFlag<Acc>{words, header, n_bytes}, n_bytes, tile_counts, tile_offsets, d_tiles, n_rows,
                bw::EmitIndex{newlines});
        bw::csv_parse<<<L.grid_threads(max_rows), L.block, 0, L.stream>>>(words, newlines, n_rows, header,
                                                                            (uint32_t)n_cols, max_rows, out, bad);
        check_launch();
    }
    void run(Storage& s, const Launch& L, bool bam) override { BW_DISPATCH(s, L, bam); }
    void save(Outputs& o) override {
        o.save_dev_cols("columns", out, n_cols, max_rows, download_count(n_rows));
        o.save_dev("parse_errors", bad, 1);
    }
};

struct Q1Query : Workload {
    uint64_t n_rows, parts;
    int64_t cutoff;
    unsigned long long* partials;
    int64_t* out;
    uint64_t* n_out;
    void declare(Storage& s, const KeyValues& p, const std::string& b, int dev) override {
        s.add<int64_t>(p, b, "lineitem", dev);
    }
    void setup(const KeyValues& p, const std::string&) override {
        n_rows = p.u64("n_rows"), parts = p.u64("partitions"), cutoff = (int64_t)p.u64("shipdate_cutoff");
        partials = dalloc<unsigned long long>(parts * bw::kQ1Groups * bw::kQ1Aggs);
        out = dalloc<int64_t>(bw::kQ1Groups * (2 + bw::kQ1Aggs)), n_out = dalloc<uint64_t>(1);
    }
    // One launch per partition, as a partitioned (Dask/Spark) plan aggregates each
    // partition before the final merge; partitions = 1 is the single-GPU plan.
    template <bool kBam>
    void pass(Storage& s, const Launch& L) {
        BW_CHECK(cudaMemsetAsync(partials, 0, parts * bw::kQ1Groups * bw::kQ1Aggs * 8, L.stream));
        for (uint64_t p = 0; p < parts; p++) {
            const uint64_t begin = n_rows * p / parts, end = n_rows * (p + 1) / parts;
            bw::q1_aggregate<<<L.grid_threads(end - begin), L.block, 0, L.stream>>>(
                accessor<kBam, int64_t>(s, "lineitem"), n_rows, begin, end, cutoff,
                partials + p * bw::kQ1Groups * bw::kQ1Aggs);
        }
        bw::q1_finish<<<1, 1, 0, L.stream>>>(partials, (uint32_t)parts, out, n_out);
        check_launch();
    }
    void run(Storage& s, const Launch& L, bool bam) override { BW_DISPATCH(s, L, bam); }
    void save(Outputs& o) override { o.save_dev("groups", out, download_count(n_out) * (2 + bw::kQ1Aggs)); }
};

// Column transform (27): revenue, null fill, float32 cast, calendar fields.
struct ColumnTransform : Workload {
    uint64_t n;
    double* revenue;
    int64_t* qty;
    float* price_f32;
    int16_t *year, *month, *day;
    void declare(Storage& s, const KeyValues& p, const std::string& b, int dev) override {
        s.add<double>(p, b, "price", dev);
        s.add<double>(p, b, "discount", dev);
        s.add<int64_t>(p, b, "quantity", dev);
        s.add<uint8_t>(p, b, "quantity_valid", dev);
        s.add<int64_t>(p, b, "ship_ts", dev);
    }
    void setup(const KeyValues& p, const std::string&) override {
        n = p.u64("n_rows");
        revenue = dalloc<double>(n), qty = dalloc<int64_t>(n), price_f32 = dalloc<float>(n);
        year = dalloc<int16_t>(n), month = dalloc<int16_t>(n), day = dalloc<int16_t>(n);
    }
    template <bool kBam>
    void pass(Storage& s, const Launch& L) {
        bw::column_transform<<<L.grid_threads(n), L.block, 0, L.stream>>>(
            accessor<kBam, double>(s, "price"), accessor<kBam, double>(s, "discount"),
            accessor<kBam, int64_t>(s, "quantity"), accessor<kBam, uint8_t>(s, "quantity_valid"),
            accessor<kBam, int64_t>(s, "ship_ts"), n, revenue, qty, price_f32, year, month, day);
        check_launch();
    }
    void run(Storage& s, const Launch& L, bool bam) override { BW_DISPATCH(s, L, bam); }
    void save(Outputs& o) override {
        o.save_dev("revenue", revenue, n);
        o.save_dev("qty_filled", qty, n);
        o.save_dev("price_f32", price_f32, n);
        o.save_dev("year", year, n);
        o.save_dev("month", month, n);
        o.save_dev("day", day, n);
    }
};

// Rolling window (27): sum, min, max and mean over the trailing window.
struct Rolling : Workload {
    uint64_t n;
    uint32_t window;
    int64_t *sum, *mn, *mx;
    double* mean;
    void declare(Storage& s, const KeyValues& p, const std::string& b, int dev) override {
        s.add<int64_t>(p, b, "amount", dev);
    }
    void setup(const KeyValues& p, const std::string&) override {
        n = p.u64("n_rows"), window = (uint32_t)p.u64("window");
        sum = dalloc<int64_t>(n), mn = dalloc<int64_t>(n), mx = dalloc<int64_t>(n), mean = dalloc<double>(n);
    }
    template <bool kBam>
    void pass(Storage& s, const Launch& L) {
        bw::rolling_window<<<L.grid_threads(n), L.block, 0, L.stream>>>(accessor<kBam, int64_t>(s, "amount"), n, window,
                                                                          sum, mn, mx, mean);
        check_launch();
    }
    void run(Storage& s, const Launch& L, bool bam) override { BW_DISPATCH(s, L, bam); }
    void save(Outputs& o) override {
        o.save_dev("sum", sum, n);
        o.save_dev("min", mn, n);
        o.save_dev("max", mx, n);
        o.save_dev("mean", mean, n);
    }
};

std::unique_ptr<Workload> make_table(const std::string& name) {
    if (name == "sort_gather") return std::make_unique<SortGather>();
    if (name == "strings_match") return std::make_unique<StringsMatch>();
    if (name == "csv_decode") return std::make_unique<CsvDecode>();
    if (name == "q1_query") return std::make_unique<Q1Query>();
    if (name == "column_transform") return std::make_unique<ColumnTransform>();
    if (name == "rolling") return std::make_unique<Rolling>();
    return nullptr;
}
