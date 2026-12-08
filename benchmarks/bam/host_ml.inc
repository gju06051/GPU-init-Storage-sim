// Host side of the ML workloads: DBSCAN (18), StandardScaler / PCA covariance
// (19), Faiss IVF-PQ search (11), IVF-Flat build (25), quantization (26), one-hot
// and TF-IDF (29). The UMAP kNN graph (20) reuses Knn.

struct Dbscan : Workload {
    uint64_t n;
    float eps2;
    uint32_t min_samples, *counts, *changed;
    uint8_t* core;
    uint64_t *adj_offsets, *total, *d_n;
    int64_t *adj, *label;
    uint64_t max_adj, sweeps = 0;
    void declare(Storage& s, const KeyValues& p, const std::string& b, int dev) override {
        s.add<float>(p, b, "points", dev);
    }
    void setup(const KeyValues& p, const std::string&) override {
        n = p.u64("n_points"), min_samples = (uint32_t)p.u64("min_samples"), eps2 = std::stof(p.at("eps2"));
        max_adj = p.u64("max_adjacency");
        counts = dalloc<uint32_t>(n), changed = dalloc<uint32_t>(1), core = dalloc<uint8_t>(n);
        adj_offsets = dalloc<uint64_t>(n + 1), total = adj_offsets + n, d_n = dalloc<uint64_t>(1);
        adj = dalloc<int64_t>(max_adj), label = dalloc<int64_t>(n);
    }
    template <bool kBam>
    void pass(Storage& s, const Launch& L) {
        const auto pts = accessor<kBam, float>(s, "points");
        bw::dbscan_neighbors<<<L.grid_threads(n), L.block, 0, L.stream>>>(pts, n, eps2, counts, nullptr, nullptr);
        bw::set_u64<<<1, 1, 0, L.stream>>>(d_n, n);
        bw::exclusive_scan_serial<<<1, 1, 0, L.stream>>>(counts, d_n, adj_offsets, total);
        check_launch();
        sync_stream(L);
        if (download_count(total) > max_adj) throw std::runtime_error("adjacency exceeds max_adjacency");
        bw::dbscan_neighbors<<<L.grid_threads(n), L.block, 0, L.stream>>>(pts, n, eps2, counts, adj_offsets, adj);
        bw::dbscan_init<<<L.grid_threads(n), L.block, 0, L.stream>>>(counts, n, min_samples, core, label);
        for (sweeps = 1;; sweeps++) {
            BW_CHECK(cudaMemsetAsync(changed, 0, sizeof(uint32_t), L.stream));
            bw::dbscan_propagate<<<L.grid_threads(n), L.block, 0, L.stream>>>(core, adj_offsets, adj, n, label, changed);
            check_launch();
            sync_stream(L);
            if (!download(changed, 1)[0]) break;
        }
        bw::dbscan_border<<<L.grid_threads(n), L.block, 0, L.stream>>>(core, adj_offsets, adj, n, label);
        check_launch();
    }
    void run(Storage& s, const Launch& L, bool bam) override { BW_DISPATCH(s, L, bam); }
    void save(Outputs& o) override {
        o.save_dev("labels", label, n);
        o.save_dev("core", core, n);
    }
};

// Variant "scaler": column mean and standard deviation (ddof 0) and the scaled
// matrix. Variant "pca": column mean and the covariance (n - 1), whose
// eigendecomposition the checker does on the host.
struct ScalerPca : Workload {
    uint64_t rows, dim, chunk, chunks;
    bool pca;
    double *partial, *mean, *var, *scale, *cov;
    float* scaled;
    void declare(Storage& s, const KeyValues& p, const std::string& b, int dev) override {
        s.add<float>(p, b, "x", dev);
    }
    void setup(const KeyValues& p, const std::string&) override {
        rows = p.u64("rows"), dim = checked_dim(p), chunk = p.u64("chunk"), pca = p.str("stat", "scaler") == "pca";
        chunks = (rows + chunk - 1) / chunk;
        partial = dalloc<double>(chunks * (pca ? dim * dim : dim));
        mean = dalloc<double>(dim), var = dalloc<double>(dim), scale = dalloc<double>(dim);
        // pca never writes the scaled matrix: the scaled input tiers leave it out (the fixture keeps its buffers)
        cov = dalloc<double>(dim * dim), scaled = dalloc<float>(pca && p.kv.count("tier") ? 1 : rows * dim);
    }
    template <bool kBam>
    void pass(Storage& s, const Launch& L) {
        const auto x = accessor<kBam, float>(s, "x");
        bw::column_chunk_sums<<<L.grid_threads(chunks * dim), L.block, 0, L.stream>>>(x, rows, (uint32_t)dim,
                                                                                       (uint32_t)chunk, nullptr, partial);
        bw::reduce_partials<<<L.grid_threads(dim), L.block, 0, L.stream>>>(partial, chunks, dim, (double)rows, mean);
        if (pca) {
            const size_t smem = chunk * dim * sizeof(double);
            bw::covariance_chunks<<<(uint32_t)std::min<uint64_t>(chunks, L.max_blocks), L.block, smem, L.stream>>>(
                x, rows, (uint32_t)dim, (uint32_t)chunk, mean, partial);
            bw::reduce_partials<<<L.grid_threads(dim * dim), L.block, 0, L.stream>>>(partial, chunks, dim * dim,
                                                                                     (double)(rows - 1), cov);
        } else {
            bw::column_chunk_sums<<<L.grid_threads(chunks * dim), L.block, 0, L.stream>>>(
                x, rows, (uint32_t)dim, (uint32_t)chunk, mean, partial);
            bw::reduce_partials<<<L.grid_threads(dim), L.block, 0, L.stream>>>(partial, chunks, dim, (double)rows, var);
            bw::std_from_var<<<1, L.block, 0, L.stream>>>(var, (uint32_t)dim, scale);
            bw::standardize<<<L.grid_threads(rows * dim), L.block, 0, L.stream>>>(x, rows, (uint32_t)dim, mean, scale,
                                                                                  scaled);
        }
        check_launch();
    }
    void run(Storage& s, const Launch& L, bool bam) override { BW_DISPATCH(s, L, bam); }
    void save(Outputs& o) override {
        o.save_dev("mean", mean, dim);
        if (pca) {
            o.save_dev("covariance", cov, dim * dim);
        } else {
            o.save_dev("scale", scale, dim);
            o.save_dev("scaled", scaled, rows * dim);
        }
    }
};

struct IvfPq : Workload {
    uint64_t n_lists, n_probes, dim, nq, k, stride;
    float *queries, *centroids, *pq, *center_dist, *lut, *cand_dist, *out_d;
    int64_t *list_offsets, *out_ids;
    uint32_t* probes;
    uint64_t *probe_base, *query_rows, *item_start, *cand_pos, *out_pos;
    void declare(Storage& s, const KeyValues& p, const std::string& b, int dev) override {
        s.add<uint64_t>(p, b, "codes", dev);
        s.add<int64_t>(p, b, "ids", dev);
    }
    void setup(const KeyValues& p, const std::string& b) override {
        n_lists = p.u64("n_lists"), n_probes = p.u64("n_probes"), dim = checked_dim(p), nq = p.u64("n_queries");
        k = p.u64("k"), stride = p.u64("buffer_stride");
        if (p.u64("m") != bw::kPqM || dim % bw::kPqM) throw std::runtime_error("ivf_pq needs M = 8 and dim % 8 == 0");
        queries = upload_input<float>(b, "queries", nq * dim);
        centroids = upload_input<float>(b, "centroids", n_lists * dim);
        pq = upload_input<float>(b, "pq_centroids", bw::kPqM * bw::kPqK * (dim / bw::kPqM));
        list_offsets = upload_input<int64_t>(b, "list_offsets", n_lists + 1);
        center_dist = dalloc<float>(nq * n_lists), probes = dalloc<uint32_t>(nq * n_probes);
        probe_base = dalloc<uint64_t>(nq * n_probes), query_rows = dalloc<uint64_t>(nq);
        item_start = dalloc<uint64_t>(nq * n_probes + 1);
        lut = dalloc<float>(nq * n_probes * bw::kPqM * bw::kPqK);
        cand_dist = dalloc<float>(nq * stride), cand_pos = dalloc<uint64_t>(nq * stride);
        out_d = dalloc<float>(nq * k), out_pos = dalloc<uint64_t>(nq * k), out_ids = dalloc<int64_t>(nq * k);
    }
    template <bool kBam>
    void pass(Storage& s, const Launch& L) {
        const uint32_t pairs = (uint32_t)(nq * n_probes);
        bw::ivf_coarse<<<L.grid_warps(nq), L.block, 0, L.stream>>>(queries, centroids, list_offsets, nq, n_lists,
                                                                     n_probes, dim, center_dist, probes, probe_base,
                                                                     query_rows);
        bw::pq_items<<<1, 1, 0, L.stream>>>(probes, list_offsets, pairs, item_start);
        bw::pq_tables<<<L.grid_threads((uint64_t)pairs * bw::kPqM * bw::kPqK), L.block, 0, L.stream>>>(
            queries, centroids, pq, probes, pairs, n_probes, dim, lut);
        bw::pq_scan<<<L.grid_threads(nq * stride), L.block, 0, L.stream>>>(accessor<kBam, uint64_t>(s, "codes"),
                                                                             list_offsets, probes, probe_base,
                                                                             item_start, pairs, n_probes, lut, stride,
                                                                             cand_dist, cand_pos);
        bw::pq_select<<<L.grid_warps(nq), L.block, 0, L.stream>>>(accessor<kBam, int64_t>(s, "ids"), cand_dist,
                                                                    cand_pos, query_rows, nq, stride, k, out_d, out_pos,
                                                                    out_ids);
        check_launch();
    }
    void run(Storage& s, const Launch& L, bool bam) override { BW_DISPATCH(s, L, bam); }
    void save(Outputs& o) override {
        o.save_dev("ids", out_ids, nq * k);
        o.save_dev("distances", out_d, nq * k);
        o.save_dev("probes", probes, nq * n_probes);
    }
};

// IVF-Flat index build (25): kmeans_assign with the trained centers, a stable
// radix sort of the labels, the padded list layout, then the interleaved fill.
struct IvfBuild : Workload {
    uint64_t n_rows, dim, n_lists, veclen, group, key_bits, max_rows, padded_rows = 0;
    float *centers, *min_d, *list_data;
    int32_t* labels;
    int64_t *keys_a, *keys_b, *perm_a, *perm_b, *sizes, *first, *padded, *list_indices;
    uint32_t* hist;
    void declare(Storage& s, const KeyValues& p, const std::string& b, int dev) override {
        s.add<float>(p, b, "vectors", dev);
    }
    void setup(const KeyValues& p, const std::string& b) override {
        n_rows = p.u64("n_rows"), dim = checked_dim(p), n_lists = p.u64("n_lists"), veclen = p.u64("veclen");
        group = p.u64("group"), key_bits = 1;
        while ((1ull << key_bits) < n_lists) key_bits++;
        max_rows = n_rows + n_lists * (group - 1);
        centers = upload_input<float>(b, "centers", n_lists * dim);
        labels = dalloc<int32_t>(n_rows), min_d = dalloc<float>(n_rows), hist = radix_hist(n_rows);
        keys_a = dalloc<int64_t>(n_rows), keys_b = dalloc<int64_t>(n_rows);
        perm_a = dalloc<int64_t>(n_rows), perm_b = dalloc<int64_t>(n_rows);
        sizes = dalloc<int64_t>(n_lists), first = dalloc<int64_t>(n_lists), padded = dalloc<int64_t>(n_lists + 1);
        list_indices = dalloc<int64_t>(max_rows), list_data = dalloc<float>(max_rows * dim);
    }
    template <bool kBam>
    void pass(Storage& s, const Launch& L) {
        const auto vectors = accessor<kBam, float>(s, "vectors");
        bw::kmeans_assign<<<L.grid_warps(n_rows), L.block, 0, L.stream>>>(vectors, centers, n_rows, n_lists, dim, labels,
                                                                           min_d);
        bw::labels_to_keys<<<L.grid_threads(n_rows), L.block, 0, L.stream>>>(labels, n_rows, keys_a, perm_a);
        const auto [keys, perm] = radix_sort(L, keys_a, keys_b, perm_a, perm_b, hist, n_rows, key_bits);
        bw::ivf_layout<<<1, 1, 0, L.stream>>>(keys, n_rows, (uint32_t)n_lists, (uint32_t)group, sizes, first, padded);
        bw::fill_i64<<<L.grid_threads(max_rows), L.block, 0, L.stream>>>(list_indices, max_rows, -1);
        BW_CHECK(cudaMemsetAsync(list_data, 0, max_rows * dim * sizeof(float), L.stream));
        bw::ivf_fill<<<L.grid_warps(n_rows), L.block, 0, L.stream>>>(vectors, keys, perm, n_rows, (uint32_t)dim,
                                                                      (uint32_t)veclen, (uint32_t)group, first, padded,
                                                                      list_indices, list_data);
        check_launch();
        sync_stream(L);
        padded_rows = (uint64_t)download(padded + n_lists, 1)[0];
    }
    void run(Storage& s, const Launch& L, bool bam) override { BW_DISPATCH(s, L, bam); }
    void save(Outputs& o) override {
        o.save_dev("labels", labels, n_rows);
        o.save_dev("list_sizes", sizes, n_lists);
        o.save_dev("list_offsets", padded, n_lists + 1);
        o.save_dev("list_indices", list_indices, padded_rows);
        o.save_dev("list_data", list_data, padded_rows * dim);
    }
};

// Scalar (int8) or binary quantization (26), cuVS's transform.
struct Quantize : Workload {
    uint64_t n_rows, dim;
    bool binary, per_byte = false;  // per_byte: the thread-per-byte diagnostic kernel (access=per_byte)
    float qmin = 0, qmax = 0, *threshold = nullptr;
    double scale = 0, offset = 0;
    uint32_t fused = 0;
    int8_t* scodes = nullptr;
    uint8_t* bcodes = nullptr;
    void declare(Storage& s, const KeyValues& p, const std::string& b, int dev) override {
        s.add<float>(p, b, "vectors", dev);
    }
    void setup(const KeyValues& p, const std::string& b) override {
        n_rows = p.u64("n_rows"), dim = checked_dim(p), binary = p.str("mode", "scalar") == "binary";
        if (binary) {
            per_byte = p.str("access", "warp") == "per_byte";
            threshold = upload_input<float>(b, "threshold", dim);
            bcodes = dalloc<uint8_t>(n_rows * ((dim + 7) / 8));
        } else {
            qmin = (float)std::stod(p.at("qmin")), qmax = (float)std::stod(p.at("qmax"));
            scale = std::stod(p.at("scale")), offset = std::stod(p.at("offset")), fused = (uint32_t)p.u64("fused");
            scodes = dalloc<int8_t>(n_rows * dim);
        }
    }
    template <bool kBam>
    void pass(Storage& s, const Launch& L) {
        const auto x = accessor<kBam, float>(s, "vectors");
        if (binary && per_byte)
            bw::binary_quantize_per_byte<<<L.grid_threads(n_rows * ((dim + 7) / 8)), L.block, 0, L.stream>>>(
                x, n_rows, (uint32_t)dim, threshold, bcodes);
        else if (binary)
            bw::binary_quantize<<<L.grid_warps(n_rows), L.block, 0, L.stream>>>(x, n_rows, (uint32_t)dim, threshold,
                                                                                  bcodes);
        else
            bw::scalar_quantize<<<L.grid_threads(n_rows * dim), L.block, 0, L.stream>>>(x, n_rows * dim, qmin, qmax,
                                                                                         scale, offset, fused, scodes);
        check_launch();
    }
    void run(Storage& s, const Launch& L, bool bam) override { BW_DISPATCH(s, L, bam); }
    void save(Outputs& o) override {
        if (binary) o.save_dev("codes", bcodes, n_rows * ((dim + 7) / 8));
        else o.save_dev("codes", scodes, n_rows * dim);
    }
};

// One-hot encoding (29): the output column of every (row, column) value.
struct OneHot : Workload {
    uint64_t n_rows, n_cols, n_cats;
    int64_t *categories, *cat_offsets, *out;
    void declare(Storage& s, const KeyValues& p, const std::string& b, int dev) override {
        s.add<int64_t>(p, b, "values", dev);
    }
    void setup(const KeyValues& p, const std::string& b) override {
        n_rows = p.u64("n_rows"), n_cols = p.u64("n_cols"), n_cats = p.u64("n_categories");
        categories = upload_input<int64_t>(b, "categories", n_cats);
        cat_offsets = upload_input<int64_t>(b, "cat_offsets", n_cols + 1);
        out = dalloc<int64_t>(n_rows * n_cols);
    }
    template <bool kBam>
    void pass(Storage& s, const Launch& L) {
        bw::onehot_encode<<<L.grid_threads(n_rows * n_cols), L.block, 0, L.stream>>>(
            accessor<kBam, int64_t>(s, "values"), n_rows, (uint32_t)n_cols, categories, cat_offsets, out);
        check_launch();
    }
    void run(Storage& s, const Launch& L, bool bam) override { BW_DISPATCH(s, L, bam); }
    void save(Outputs& o) override { o.save_dev("columns", out, n_rows * n_cols); }
};

// TF-IDF transform (29) with the fitted vocabulary and idf: tokenize and look up,
// scan the per-document term counts into CSR row starts, then fill and normalize.
struct Tfidf : Workload {
    uint64_t n_docs, n_terms, n_bytes, n_vchars, nnz = 0;
    int64_t *doc_offsets, *voffsets, *indices, *counts;
    uint8_t *byte_class, *fold, *vchars, *tok_scratch;
    int32_t* id_scratch;
    uint32_t *n_ids, *n_unique;
    uint64_t *row_start, *total, *d_n;
    float *idf, *data;
    void declare(Storage& s, const KeyValues& p, const std::string& b, int dev) override {
        s.add<uint64_t>(p, b, "chars", dev);
    }
    void setup(const KeyValues& p, const std::string& b) override {
        n_docs = p.u64("n_docs"), n_terms = p.u64("n_terms"), n_bytes = p.u64("n_bytes"), n_vchars = p.u64("n_vchars");
        doc_offsets = upload_input<int64_t>(b, "doc_offsets", n_docs + 1);
        byte_class = upload_input<uint8_t>(b, "byte_class", 256), fold = upload_input<uint8_t>(b, "fold", 256);
        vchars = upload_input<uint8_t>(b, "vocab_chars", n_vchars);
        voffsets = upload_input<int64_t>(b, "vocab_offsets", n_terms + 1);
        idf = upload_input<float>(b, "idf", n_terms);
        tok_scratch = dalloc<uint8_t>(n_bytes + 1), id_scratch = dalloc<int32_t>(n_bytes + 1);
        n_ids = dalloc<uint32_t>(n_docs), n_unique = dalloc<uint32_t>(n_docs);
        row_start = dalloc<uint64_t>(n_docs + 1), total = row_start + n_docs, d_n = dalloc<uint64_t>(1);
        const uint64_t max_nnz = p.u64("max_nnz", n_bytes + 1);  // (document, term) pairs, when the bundle knows them
        indices = dalloc<int64_t>(max_nnz), counts = dalloc<int64_t>(max_nnz), data = dalloc<float>(max_nnz);
    }
    template <bool kBam>
    void pass(Storage& s, const Launch& L) {
        bw::tfidf_terms<<<L.grid_threads(n_docs), L.block, 0, L.stream>>>(
            accessor<kBam, uint64_t>(s, "chars"), doc_offsets, n_docs, byte_class, fold, vchars, voffsets, n_terms,
            tok_scratch, id_scratch, n_ids, n_unique);
        bw::set_u64<<<1, 1, 0, L.stream>>>(d_n, n_docs);
        bw::exclusive_scan_serial<<<1, 1, 0, L.stream>>>(n_unique, d_n, row_start, total);
        bw::tfidf_fill<<<L.grid_threads(n_docs), L.block, 0, L.stream>>>(doc_offsets, n_docs, id_scratch, n_ids,
                                                                          row_start, idf, indices, counts, data);
        check_launch();
        sync_stream(L);
        nnz = download_count(total);
    }
    void run(Storage& s, const Launch& L, bool bam) override { BW_DISPATCH(s, L, bam); }
    void save(Outputs& o) override {
        o.save_dev("indptr", reinterpret_cast<int64_t*>(row_start), n_docs + 1);
        o.save_dev("indices", indices, nnz);
        o.save_dev("counts", counts, nnz);
        o.save_dev("data", data, nnz);
    }
};

std::unique_ptr<Workload> make_ml(const std::string& name) {
    if (name == "dbscan") return std::make_unique<Dbscan>();
    if (name == "scaler_pca") return std::make_unique<ScalerPca>();
    if (name == "ivf_pq") return std::make_unique<IvfPq>();
    if (name == "ivf_build") return std::make_unique<IvfBuild>();
    if (name == "quantize") return std::make_unique<Quantize>();
    if (name == "onehot") return std::make_unique<OneHot>();
    if (name == "tfidf") return std::make_unique<Tfidf>();
    return nullptr;
}
