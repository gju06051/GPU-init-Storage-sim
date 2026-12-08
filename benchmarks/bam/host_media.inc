// Host side of the spatial and media workloads: point-in-polygon join (21),
// Snappy decode / LZ4 encode (23), resize-crop-normalize (24), nearest linestring
// and trajectories (30), CRC32 (31).

struct PipJoin : Workload {
    uint64_t n_points, n_polygons, max_pairs;
    int64_t *poly_offsets, *pairs;
    double *bboxes, *px, *py;
    uint32_t* counts;
    uint64_t *pair_offsets, *total, *d_n;
    void declare(Storage& s, const KeyValues& p, const std::string& b, int dev) override {
        s.add<double>(p, b, "ring_x", dev);
        s.add<double>(p, b, "ring_y", dev);
    }
    void setup(const KeyValues& p, const std::string& b) override {
        n_points = p.u64("n_points"), n_polygons = p.u64("n_polygons"), max_pairs = p.u64("max_pairs");
        poly_offsets = upload_input<int64_t>(b, "poly_offsets", n_polygons + 1);
        bboxes = upload_input<double>(b, "bboxes", 4 * n_polygons);
        px = upload_input<double>(b, "points_x", n_points), py = upload_input<double>(b, "points_y", n_points);
        counts = dalloc<uint32_t>(n_points), pair_offsets = dalloc<uint64_t>(n_points + 1);
        total = pair_offsets + n_points, d_n = dalloc<uint64_t>(1), pairs = dalloc<int64_t>(2 * max_pairs);
    }
    template <bool kBam>
    void pass(Storage& s, const Launch& L) {
        const auto rx = accessor<kBam, double>(s, "ring_x"), ry = accessor<kBam, double>(s, "ring_y");
        bw::pip_join<<<L.grid_threads(n_points), L.block, 0, L.stream>>>(rx, ry, poly_offsets, bboxes,
                                                                          (uint32_t)n_polygons, px, py, n_points, counts,
                                                                          nullptr, nullptr);
        bw::set_u64<<<1, 1, 0, L.stream>>>(d_n, n_points);
        bw::exclusive_scan_serial<<<1, 1, 0, L.stream>>>(counts, d_n, pair_offsets, total);
        check_launch();
        sync_stream(L);
        if (download_count(total) > max_pairs) throw std::runtime_error("pairs exceed max_pairs");
        bw::pip_join<<<L.grid_threads(n_points), L.block, 0, L.stream>>>(rx, ry, poly_offsets, bboxes,
                                                                          (uint32_t)n_polygons, px, py, n_points, counts,
                                                                          pair_offsets, pairs);
        check_launch();
    }
    void run(Storage& s, const Launch& L, bool bam) override { BW_DISPATCH(s, L, bam); }
    void save(Outputs& o) override { o.save_dev("pairs", pairs, 2 * download_count(total)); }
};

struct GridJoin : Workload {
    uint64_t n_points, n_polygons, n_items, max_pairs, ring_len;
    int64_t *sorted_index, *cell_offsets, *items, *poly_offsets, *pairs;
    double *ring_x, *ring_y, *bboxes;
    uint32_t* counts;
    uint64_t *pair_offsets, *total, *d_n;
    void declare(Storage& s, const KeyValues& p, const std::string& b, int dev) override {
        s.add<double>(p, b, "sorted_x", dev);
        s.add<double>(p, b, "sorted_y", dev);
    }
    void setup(const KeyValues& p, const std::string& b) override {
        n_points = p.u64("n_points"), n_polygons = p.u64("n_polygons"), n_items = p.u64("n_items");
        max_pairs = p.u64("max_pairs"), ring_len = p.u64("ring_len");
        sorted_index = upload_input<int64_t>(b, "sorted_index", n_points);
        cell_offsets = upload_input<int64_t>(b, "cell_offsets", p.u64("n_cells") + 1);
        items = upload_input<int64_t>(b, "items", 2 * n_items);
        ring_x = upload_input<double>(b, "ring_x", ring_len), ring_y = upload_input<double>(b, "ring_y", ring_len);
        poly_offsets = upload_input<int64_t>(b, "poly_offsets", n_polygons + 1);
        bboxes = upload_input<double>(b, "bboxes", 4 * n_polygons);
        counts = dalloc<uint32_t>(n_items), pair_offsets = dalloc<uint64_t>(n_items + 1);
        total = pair_offsets + n_items, d_n = dalloc<uint64_t>(1), pairs = dalloc<int64_t>(2 * max_pairs);
    }
    template <bool kBam>
    void pass(Storage& s, const Launch& L) {
        const auto sx = accessor<kBam, double>(s, "sorted_x"), sy = accessor<kBam, double>(s, "sorted_y");
        bw::grid_join<<<L.grid_threads(n_items), L.block, 0, L.stream>>>(sx, sy, sorted_index, cell_offsets, items,
                                                                          n_items, ring_x, ring_y, poly_offsets, bboxes,
                                                                          counts, nullptr, nullptr);
        bw::set_u64<<<1, 1, 0, L.stream>>>(d_n, n_items);
        bw::exclusive_scan_serial<<<1, 1, 0, L.stream>>>(counts, d_n, pair_offsets, total);
        check_launch();
        sync_stream(L);
        if (download_count(total) > max_pairs) throw std::runtime_error("pairs exceed max_pairs");
        bw::grid_join<<<L.grid_threads(n_items), L.block, 0, L.stream>>>(sx, sy, sorted_index, cell_offsets, items,
                                                                          n_items, ring_x, ring_y, poly_offsets, bboxes,
                                                                          counts, pair_offsets, pairs);
        check_launch();
    }
    void run(Storage& s, const Launch& L, bool bam) override { BW_DISPATCH(s, L, bam); }
    void save(Outputs& o) override { o.save_dev("pairs", pairs, 2 * download_count(total)); }
};

// Variant grid_build: the point index is built on the GPU every pass from the
// storage-backed points (keys, radix sort, offsets, gather into GPU memory), then
// the same (polygon, cell) join runs on the sorted copies.
struct GridBuildJoin : Workload {
    uint64_t n_points, n_polygons, n_items, max_pairs, ring_len, grid, n_cells, sort_passes, tiles;
    double x0, y0, x1, y1;
    int64_t *keys_a, *keys_b, *perm_a, *perm_b, *index = nullptr, *cell_offsets, *items, *poly_offsets, *pairs;
    double *ring_x, *ring_y, *bboxes, *sorted_x, *sorted_y;
    uint32_t *counts, *hist;
    uint64_t *pair_offsets, *total, *d_n;
    void declare(Storage& s, const KeyValues& p, const std::string& b, int dev) override {
        s.add<double>(p, b, "points_x", dev);
        s.add<double>(p, b, "points_y", dev);
    }
    void setup(const KeyValues& p, const std::string& b) override {
        n_points = p.u64("n_points"), n_polygons = p.u64("n_polygons"), n_items = p.u64("n_items");
        max_pairs = p.u64("max_pairs"), ring_len = p.u64("ring_len"), grid = p.u64("grid"), n_cells = grid * grid;
        x0 = std::stod(p.at("x0")), y0 = std::stod(p.at("y0")), x1 = std::stod(p.at("x1")), y1 = std::stod(p.at("y1"));
        uint64_t key_bits = 1;
        while ((1ull << key_bits) < n_cells) key_bits++;
        sort_passes = (key_bits + 7) / 8, tiles = (n_points + bw::kSortTile - 1) / bw::kSortTile;
        keys_a = dalloc<int64_t>(n_points), keys_b = dalloc<int64_t>(n_points);
        perm_a = dalloc<int64_t>(n_points), perm_b = dalloc<int64_t>(n_points), hist = dalloc<uint32_t>(tiles * 256);
        cell_offsets = dalloc<int64_t>(n_cells + 1);
        sorted_x = dalloc<double>(n_points), sorted_y = dalloc<double>(n_points);
        items = upload_input<int64_t>(b, "items", 2 * n_items);
        ring_x = upload_input<double>(b, "ring_x", ring_len), ring_y = upload_input<double>(b, "ring_y", ring_len);
        poly_offsets = upload_input<int64_t>(b, "poly_offsets", n_polygons + 1);
        bboxes = upload_input<double>(b, "bboxes", 4 * n_polygons);
        counts = dalloc<uint32_t>(n_items), pair_offsets = dalloc<uint64_t>(n_items + 1);
        total = pair_offsets + n_items, d_n = dalloc<uint64_t>(1), pairs = dalloc<int64_t>(2 * max_pairs);
    }
    template <bool kBam>
    void pass(Storage& s, const Launch& L) {
        const auto px = accessor<kBam, double>(s, "points_x"), py = accessor<kBam, double>(s, "points_y");
        bw::grid_keys<<<L.grid_threads(n_points), L.block, 0, L.stream>>>(px, py, n_points, x0, y0, x1, y1,
                                                                           (uint32_t)grid, keys_a, perm_a);
        int64_t *k_in = keys_a, *k_out = keys_b, *p_in = perm_a, *p_out = perm_b;
        for (uint64_t d = 0; d < sort_passes; d++) {
            BW_CHECK(cudaMemsetAsync(hist, 0, tiles * 256 * sizeof(uint32_t), L.stream));
            bw::sort_histogram<<<L.grid_threads(n_points), L.block, 0, L.stream>>>(k_in, n_points, 8 * d, hist);
            bw::sort_scan<<<1, 1, 0, L.stream>>>(hist, tiles);
            bw::sort_scatter<<<L.grid_threads(tiles), L.block, 0, L.stream>>>(k_in, p_in, n_points, 8 * d, hist, k_out,
                                                                                p_out);
            std::swap(k_in, k_out), std::swap(p_in, p_out);
        }
        index = p_in;
        bw::grid_offsets<<<L.grid_threads(n_cells + 1), L.block, 0, L.stream>>>(k_in, n_points, n_cells, cell_offsets);
        bw::gather_xy<<<L.grid_threads(n_points), L.block, 0, L.stream>>>(px, py, index, n_points, sorted_x, sorted_y);
        const bw::Direct<double> sx{sorted_x}, sy{sorted_y};
        bw::grid_join<<<L.grid_threads(n_items), L.block, 0, L.stream>>>(sx, sy, index, cell_offsets, items, n_items,
                                                                          ring_x, ring_y, poly_offsets, bboxes, counts,
                                                                          nullptr, nullptr);
        bw::set_u64<<<1, 1, 0, L.stream>>>(d_n, n_items);
        bw::exclusive_scan_serial<<<1, 1, 0, L.stream>>>(counts, d_n, pair_offsets, total);
        check_launch();
        sync_stream(L);
        if (download_count(total) > max_pairs) throw std::runtime_error("pairs exceed max_pairs");
        bw::grid_join<<<L.grid_threads(n_items), L.block, 0, L.stream>>>(sx, sy, index, cell_offsets, items, n_items,
                                                                          ring_x, ring_y, poly_offsets, bboxes, counts,
                                                                          pair_offsets, pairs);
        check_launch();
    }
    void run(Storage& s, const Launch& L, bool bam) override { BW_DISPATCH(s, L, bam); }
    void save(Outputs& o) override {
        o.save_dev("pairs", pairs, 2 * download_count(total));
        o.save_dev("index", index, n_points);
        o.save_dev("cell_offsets", cell_offsets, n_cells + 1);
    }
};

struct SnappyDecode : Workload {
    uint64_t n_chunks, blob_words, raw_total = 0;
    int64_t *comp_offsets, *comp_sizes, *raw_sizes, *raw_offsets;
    uint64_t* staging;
    uint8_t* out;
    int32_t* status;
    void declare(Storage& s, const KeyValues& p, const std::string& b, int dev) override {
        s.add<uint64_t>(p, b, "blob", dev);
    }
    void setup(const KeyValues& p, const std::string& b) override {
        n_chunks = p.u64("n_chunks"), blob_words = p.u64("storage.blob.count");
        comp_offsets = upload_input<int64_t>(b, "comp_offsets", n_chunks);
        comp_sizes = upload_input<int64_t>(b, "comp_sizes", n_chunks);
        raw_sizes = upload_input<int64_t>(b, "raw_sizes", n_chunks);
        const std::vector<int64_t> sizes = download(raw_sizes, n_chunks);
        std::vector<int64_t> offs(n_chunks);
        for (uint64_t c = 0; c < n_chunks; c++) offs[c] = (int64_t)raw_total, raw_total += (uint64_t)sizes[c];
        raw_offsets = dalloc<int64_t>(n_chunks);
        BW_CHECK(cudaMemcpy(raw_offsets, offs.data(), n_chunks * sizeof(int64_t), cudaMemcpyHostToDevice));
        staging = dalloc<uint64_t>(blob_words), out = dalloc<uint8_t>(raw_total), status = dalloc<int32_t>(n_chunks);
    }
    template <bool kBam>
    void pass(Storage& s, const Launch& L) {
        bw::stage_chunks<<<L.grid_warps(n_chunks), L.block, 0, L.stream>>>(accessor<kBam, uint64_t>(s, "blob"),
                                                                             comp_offsets, comp_sizes, n_chunks,
                                                                             staging, comp_offsets);
        bw::snappy_decode<<<L.grid_warps(n_chunks), L.block, 0, L.stream>>>(
            reinterpret_cast<const uint8_t*>(staging), comp_offsets, comp_sizes, raw_offsets, raw_sizes, n_chunks,
            out, status);
        check_launch();
    }
    void run(Storage& s, const Launch& L, bool bam) override { BW_DISPATCH(s, L, bam); }
    void save(Outputs& o) override {
        o.save_dev("decoded", out, raw_total);
        o.save_dev("status", status, n_chunks);
    }
};

struct Lz4Encode : Workload {
    uint64_t n_chunks, raw_total = 0, out_stride;
    int64_t *raw_offsets, *raw_sizes, *out_sizes;
    uint8_t *staging, *out;
    int32_t* table;
    void declare(Storage& s, const KeyValues& p, const std::string& b, int dev) override {
        s.add<uint64_t>(p, b, "raw", dev);
    }
    void setup(const KeyValues& p, const std::string& b) override {
        n_chunks = p.u64("n_chunks");
        raw_sizes = upload_input<int64_t>(b, "raw_sizes", n_chunks);
        const std::vector<int64_t> sizes = download(raw_sizes, n_chunks);
        std::vector<int64_t> offs(n_chunks);
        uint64_t largest = 0;
        for (uint64_t c = 0; c < n_chunks; c++) {
            offs[c] = (int64_t)raw_total, raw_total += (uint64_t)sizes[c];
            largest = std::max<uint64_t>(largest, (uint64_t)sizes[c]);
            if (offs[c] % 8) throw std::runtime_error("raw chunks must start 8 B aligned");
        }
        out_stride = largest + largest / 255 + 16;  // LZ4's worst case for incompressible input
        raw_offsets = dalloc<int64_t>(n_chunks);
        BW_CHECK(cudaMemcpy(raw_offsets, offs.data(), n_chunks * sizeof(int64_t), cudaMemcpyHostToDevice));
        staging = dalloc<uint8_t>(raw_total + 8), table = dalloc<int32_t>(n_chunks << bw::kLz4HashBits);
        out = dalloc<uint8_t>(n_chunks * out_stride), out_sizes = dalloc<int64_t>(n_chunks);
    }
    template <bool kBam>
    void pass(Storage& s, const Launch& L) {
        bw::lz4_encode<<<L.grid_warps(n_chunks), L.block, 0, L.stream>>>(accessor<kBam, uint64_t>(s, "raw"),
                                                                           raw_offsets, raw_sizes, n_chunks, staging,
                                                                           table, out, out_stride, out_sizes);
        check_launch();
    }
    void run(Storage& s, const Launch& L, bool bam) override { BW_DISPATCH(s, L, bam); }
    void save(Outputs& o) override {  // the chunks' compressed bytes back to back, copied out in pieces
        const std::vector<int64_t> sizes = download(out_sizes, n_chunks);
        std::ofstream f(o.path("compressed"), std::ios::binary | std::ios::trunc);
        const uint64_t per = std::max<uint64_t>(1, (64ull << 20) / out_stride);
        std::vector<uint8_t> buf(std::min(per, n_chunks) * out_stride);
        for (uint64_t c0 = 0; c0 < n_chunks; c0 += per) {
            const uint64_t m = std::min(per, n_chunks - c0);
            BW_CHECK(cudaMemcpy(buf.data(), out + c0 * out_stride, m * out_stride, cudaMemcpyDeviceToHost));
            for (uint64_t c = 0; c < m; c++)
                f.write(reinterpret_cast<const char*>(buf.data()) + c * out_stride, (std::streamsize)sizes[c0 + c]);
        }
        if (!f) throw std::runtime_error("cannot write output compressed");
        o.save("compressed_sizes", sizes);
    }
};

struct ResizeNormalize : Workload {
    uint64_t n_images, h, w, oh, ow, crop_h, crop_w, y0, x0;
    float *inv_std, *shift, *out;
    uint8_t* resized;
    void declare(Storage& s, const KeyValues& p, const std::string& b, int dev) override {
        s.add<uint8_t>(p, b, "images", dev);
    }
    void setup(const KeyValues& p, const std::string& b) override {
        n_images = p.u64("n_images"), h = p.u64("height"), w = p.u64("width"), oh = p.u64("resize_h");
        ow = p.u64("resize_w"), crop_h = p.u64("crop_h"), crop_w = p.u64("crop_w"), y0 = p.u64("crop_y0");
        x0 = p.u64("crop_x0");
        inv_std = upload_input<float>(b, "inv_std", 3), shift = upload_input<float>(b, "shift", 3);
        resized = dalloc<uint8_t>(n_images * oh * ow * 3), out = dalloc<float>(n_images * 3 * crop_h * crop_w);
    }
    template <bool kBam>
    void pass(Storage& s, const Launch& L) {
        bw::resize_bilinear<<<L.grid_threads(n_images * oh * ow), L.block, 0, L.stream>>>(
            accessor<kBam, uint8_t>(s, "images"), (uint32_t)n_images, (uint32_t)h, (uint32_t)w, (uint32_t)oh,
            (uint32_t)ow, resized);
        bw::crop_normalize<<<L.grid_threads(n_images * crop_h * crop_w), L.block, 0, L.stream>>>(
            resized, (uint32_t)n_images, (uint32_t)oh, (uint32_t)ow, (uint32_t)crop_h, (uint32_t)crop_w, (uint32_t)y0,
            (uint32_t)x0, inv_std, shift, out);
        check_launch();
    }
    void run(Storage& s, const Launch& L, bool bam) override { BW_DISPATCH(s, L, bam); }
    void save(Outputs& o) override {
        o.save_dev("resized", resized, n_images * oh * ow * 3);
        o.save_dev("normalized", out, n_images * 3 * crop_h * crop_w);
    }
};

// Nearest linestring of every point (30): points in storage, linestrings in GPU memory.
struct NearestLinestring : Workload {
    uint64_t n_points, n_ls, n_ls_vertices;
    double *lx, *ly, *dist;
    int64_t *ls_offsets, *nearest;
    void declare(Storage& s, const KeyValues& p, const std::string& b, int dev) override {
        s.add<double>(p, b, "points_x", dev);
        s.add<double>(p, b, "points_y", dev);
    }
    void setup(const KeyValues& p, const std::string& b) override {
        n_points = p.u64("n_points"), n_ls = p.u64("n_linestrings"), n_ls_vertices = p.u64("n_ls_vertices");
        lx = upload_input<double>(b, "ls_x", n_ls_vertices), ly = upload_input<double>(b, "ls_y", n_ls_vertices);
        ls_offsets = upload_input<int64_t>(b, "ls_offsets", n_ls + 1);
        nearest = dalloc<int64_t>(n_points), dist = dalloc<double>(n_points);
    }
    template <bool kBam>
    void pass(Storage& s, const Launch& L) {
        bw::nearest_linestring<<<L.grid_threads(n_points), L.block, 0, L.stream>>>(
            accessor<kBam, double>(s, "points_x"), accessor<kBam, double>(s, "points_y"), n_points, lx, ly, ls_offsets,
            (uint32_t)n_ls, nearest, dist);
        check_launch();
    }
    void run(Storage& s, const Launch& L, bool bam) override { BW_DISPATCH(s, L, bam); }
    void save(Outputs& o) override {
        o.save_dev("nearest", nearest, n_points);
        o.save_dev("distance", dist, n_points);
    }
};

// Trajectories (30): derive (sort by object id and timestamp, offsets), then
// distance and speed per object.
struct Trajectory : Workload {
    uint64_t n, n_objects, key_bits;
    int64_t t_min;
    int64_t *keys_a, *keys_b, *perm_a, *perm_b, *offsets, *order = nullptr;
    uint32_t* hist;
    double *dist, *speed;
    void declare(Storage& s, const KeyValues& p, const std::string& b, int dev) override {
        s.add<int64_t>(p, b, "object_ids", dev);
        s.add<int64_t>(p, b, "timestamps", dev);
        s.add<double>(p, b, "xs", dev);
        s.add<double>(p, b, "ys", dev);
    }
    void setup(const KeyValues& p, const std::string&) override {
        n = p.u64("n_points"), n_objects = p.u64("n_objects"), key_bits = p.u64("key_bits");
        t_min = std::stoll(p.at("t_min"));
        keys_a = dalloc<int64_t>(n), keys_b = dalloc<int64_t>(n), perm_a = dalloc<int64_t>(n), perm_b = dalloc<int64_t>(n);
        hist = radix_hist(n), offsets = dalloc<int64_t>(n_objects + 1);
        dist = dalloc<double>(n_objects), speed = dalloc<double>(n_objects);
    }
    template <bool kBam>
    void pass(Storage& s, const Launch& L) {
        const auto ts = accessor<kBam, int64_t>(s, "timestamps");
        bw::trajectory_keys<<<L.grid_threads(n), L.block, 0, L.stream>>>(accessor<kBam, int64_t>(s, "object_ids"), ts, n,
                                                                           t_min, keys_a, perm_a);
        const auto [keys, perm] = radix_sort(L, keys_a, keys_b, perm_a, perm_b, hist, n, key_bits);
        order = perm;
        bw::segment_offsets<<<L.grid_threads(n_objects + 1), L.block, 0, L.stream>>>(keys, n, 32, n_objects, offsets);
        bw::trajectory_stats<<<L.grid_threads(n_objects), L.block, 0, L.stream>>>(
            accessor<kBam, double>(s, "xs"), accessor<kBam, double>(s, "ys"), ts, perm, offsets, (uint32_t)n_objects,
            dist, speed);
        check_launch();
    }
    void run(Storage& s, const Launch& L, bool bam) override { BW_DISPATCH(s, L, bam); }
    void save(Outputs& o) override {
        o.save_dev("sorted_order", order, n);
        o.save_dev("offsets", offsets, n_objects + 1);
        o.save_dev("distance", dist, n_objects);
        o.save_dev("speed", speed, n_objects);
    }
};

// CRC32 of every chunk of a byte blob (31), for the given reflected polynomial.
struct Crc32 : Workload {
    uint64_t n_chunks;
    uint32_t poly, *table, *x2n, *crc;
    int64_t *offsets, *sizes;
    void declare(Storage& s, const KeyValues& p, const std::string& b, int dev) override {
        s.add<uint64_t>(p, b, "blob", dev);
    }
    void setup(const KeyValues& p, const std::string& b) override {
        n_chunks = p.u64("n_chunks"), poly = (uint32_t)p.u64("poly");
        offsets = upload_input<int64_t>(b, "offsets", n_chunks), sizes = upload_input<int64_t>(b, "sizes", n_chunks);
        table = upload_input<uint32_t>(b, "table", 256), x2n = upload_input<uint32_t>(b, "x2n", 32);
        crc = dalloc<uint32_t>(n_chunks);
    }
    template <bool kBam>
    void pass(Storage& s, const Launch& L) {
        bw::crc32_chunks<<<L.grid_warps(n_chunks), L.block, 0, L.stream>>>(accessor<kBam, uint64_t>(s, "blob"), offsets,
                                                                             sizes, (uint32_t)n_chunks, table, x2n, poly,
                                                                             crc);
        check_launch();
    }
    void run(Storage& s, const Launch& L, bool bam) override { BW_DISPATCH(s, L, bam); }
    void save(Outputs& o) override { o.save_dev("crc", crc, n_chunks); }
};

std::unique_ptr<Workload> make_media(const std::string& name) {
    if (name == "pip_join") return std::make_unique<PipJoin>();
    if (name == "grid_join") return std::make_unique<GridJoin>();
    if (name == "grid_build") return std::make_unique<GridBuildJoin>();
    if (name == "snappy") return std::make_unique<SnappyDecode>();
    if (name == "lz4_encode") return std::make_unique<Lz4Encode>();
    if (name == "resize_normalize") return std::make_unique<ResizeNormalize>();
    if (name == "nearest_linestring") return std::make_unique<NearestLinestring>();
    if (name == "trajectory") return std::make_unique<Trajectory>();
    if (name == "crc32") return std::make_unique<Crc32>();
    return nullptr;
}
