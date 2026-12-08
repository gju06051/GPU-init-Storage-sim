// Host side of the graph workloads: BFS (15), PageRank / connected components
// (16), modularity and Louvain level 0 (17), triangles and Jaccard (28). The CSR
// neighbor array is storage-backed.

struct GraphBase : Workload {
    uint64_t n_vertices, n_edges;
    int64_t* offsets;
    void declare(Storage& s, const KeyValues& p, const std::string& b, int dev) override {
        s.add<int64_t>(p, b, "indices", dev);
    }
    void setup_graph(const KeyValues& p, const std::string& b) {
        n_vertices = p.u64("n_vertices"), n_edges = p.u64("n_edges");
        offsets = upload_input<int64_t>(b, "offsets", n_vertices + 1);
    }
};

struct Bfs : GraphBase {
    uint64_t source;
    int32_t *dist, levels = 0;
    uint32_t* changed;
    void setup(const KeyValues& p, const std::string& b) override {
        setup_graph(p, b);
        source = p.u64("source");
        dist = dalloc<int32_t>(n_vertices), changed = dalloc<uint32_t>(1);
    }
    template <bool kBam>
    void pass(Storage& s, const Launch& L) {
        bw::fill_i32<<<L.grid_threads(n_vertices), L.block, 0, L.stream>>>(dist, n_vertices, -1);
        BW_CHECK(cudaMemsetAsync(dist + source, 0, sizeof(int32_t), L.stream));
        for (levels = 0;; levels++) {
            BW_CHECK(cudaMemsetAsync(changed, 0, sizeof(uint32_t), L.stream));
            bw::bfs_level<<<L.grid_warps(n_vertices), L.block, 0, L.stream>>>(accessor<kBam, int64_t>(s, "indices"),
                                                                                offsets, n_vertices, levels, dist,
                                                                                changed);
            check_launch();
            sync_stream(L);
            if (!download(changed, 1)[0]) break;
        }
    }
    void run(Storage& s, const Launch& L, bool bam) override { BW_DISPATCH(s, L, bam); }
    void save(Outputs& o) override { o.save_dev("distances", dist, n_vertices); }
};

struct PageRank : GraphBase {
    uint64_t iterations;
    double alpha;
    double *rank, *contrib;
    void setup(const KeyValues& p, const std::string& b) override {
        setup_graph(p, b);
        iterations = p.u64("iterations"), alpha = std::stod(p.at("alpha"));
        rank = dalloc<double>(n_vertices), contrib = dalloc<double>(n_vertices);
    }
    template <bool kBam>
    void pass(Storage& s, const Launch& L) {
        std::vector<double> init(n_vertices, 1.0 / (double)n_vertices);
        BW_CHECK(cudaMemcpyAsync(rank, init.data(), n_vertices * sizeof(double), cudaMemcpyHostToDevice, L.stream));
        for (uint64_t it = 0; it < iterations; it++) {
            bw::pagerank_contrib<<<L.grid_threads(n_vertices), L.block, 0, L.stream>>>(rank, offsets, n_vertices,
                                                                                         contrib);
            bw::pagerank_pull<<<L.grid_warps(n_vertices), L.block, 0, L.stream>>>(
                accessor<kBam, int64_t>(s, "indices"), offsets, contrib, n_vertices, alpha, rank);
        }
        check_launch();
        sync_stream(L);  // init lives on the host stack until the copy has run
    }
    void run(Storage& s, const Launch& L, bool bam) override { BW_DISPATCH(s, L, bam); }
    void save(Outputs& o) override { o.save_dev("rank", rank, n_vertices); }
};

struct Components : GraphBase {
    int64_t* label;
    uint32_t* changed;
    uint64_t sweeps = 0;
    void setup(const KeyValues& p, const std::string& b) override {
        setup_graph(p, b);
        label = dalloc<int64_t>(n_vertices), changed = dalloc<uint32_t>(1);
    }
    template <bool kBam>
    void pass(Storage& s, const Launch& L) {
        bw::iota_i64<<<L.grid_threads(n_vertices), L.block, 0, L.stream>>>(label, n_vertices);
        for (sweeps = 1;; sweeps++) {
            BW_CHECK(cudaMemsetAsync(changed, 0, sizeof(uint32_t), L.stream));
            bw::cc_propagate<<<L.grid_warps(n_vertices), L.block, 0, L.stream>>>(accessor<kBam, int64_t>(s, "indices"),
                                                                                   offsets, n_vertices, label, changed);
            check_launch();
            sync_stream(L);
            if (!download(changed, 1)[0]) break;
        }
    }
    void run(Storage& s, const Launch& L, bool bam) override { BW_DISPATCH(s, L, bam); }
    void save(Outputs& o) override { o.save_dev("labels", label, n_vertices); }
};

struct Modularity : GraphBase {
    uint64_t n_parts;
    int32_t* part;
    unsigned long long *intra2, *degree;
    double* q;
    void setup(const KeyValues& p, const std::string& b) override {
        setup_graph(p, b);
        n_parts = p.u64("n_parts");
        part = upload_input<int32_t>(b, "parts", n_vertices);
        intra2 = dalloc<unsigned long long>(n_parts), degree = dalloc<unsigned long long>(n_parts);
        q = dalloc<double>(1);
    }
    template <bool kBam>
    void pass(Storage& s, const Launch& L) {
        BW_CHECK(cudaMemsetAsync(intra2, 0, n_parts * 8, L.stream));
        BW_CHECK(cudaMemsetAsync(degree, 0, n_parts * 8, L.stream));
        bw::modularity_count<<<L.grid_warps(n_vertices), L.block, 0, L.stream>>>(
            accessor<kBam, int64_t>(s, "indices"), offsets, part, n_vertices, intra2, degree);
        bw::modularity_finish<<<1, 1, 0, L.stream>>>(intra2, degree, (uint32_t)n_parts, (double)n_edges, q);
        check_launch();
    }
    void run(Storage& s, const Launch& L, bool bam) override { BW_DISPATCH(s, L, bam); }
    void save(Outputs& o) override {
        o.save_dev("intra2", reinterpret_cast<int64_t*>(intra2), n_parts);
        o.save_dev("degree", reinterpret_cast<int64_t*>(degree), n_parts);
        o.save_dev("modularity", q, 1);
    }
};

// Variant louvain_level0: cuGraph Louvain's first level (no coarsening) from
// singletons: sweeps of louvain_move with alternating direction while Q improves
// by more than the threshold, Q from the modularity kernels after every sweep.
struct LouvainLevel0 : GraphBase {
    double threshold, min_gain;
    uint64_t max_sweeps, sweeps = 0;
    int32_t *cluster, *next, *scratch;
    unsigned long long *sigma, *moves, *intra2, *degree;
    double* q;
    std::vector<double> q_trace;
    void setup(const KeyValues& p, const std::string& b) override {
        setup_graph(p, b);
        threshold = std::stod(p.at("threshold")), min_gain = std::stod(p.at("min_gain"));
        max_sweeps = p.u64("max_sweeps");
        cluster = dalloc<int32_t>(n_vertices), next = dalloc<int32_t>(n_vertices), scratch = dalloc<int32_t>(n_edges);
        sigma = dalloc<unsigned long long>(n_vertices), moves = dalloc<unsigned long long>(1);
        intra2 = dalloc<unsigned long long>(n_vertices), degree = dalloc<unsigned long long>(n_vertices);
        q = dalloc<double>(1);
    }
    template <bool kBam>
    double modularity(Storage& s, const Launch& L, const int32_t* part) {
        BW_CHECK(cudaMemsetAsync(intra2, 0, n_vertices * 8, L.stream));
        BW_CHECK(cudaMemsetAsync(degree, 0, n_vertices * 8, L.stream));
        bw::modularity_count<<<L.grid_warps(n_vertices), L.block, 0, L.stream>>>(
            accessor<kBam, int64_t>(s, "indices"), offsets, part, n_vertices, intra2, degree);
        bw::modularity_finish<<<1, 1, 0, L.stream>>>(intra2, degree, (uint32_t)n_vertices, (double)n_edges, q);
        check_launch();
        sync_stream(L);
        return download(q, 1)[0];
    }
    template <bool kBam>
    void pass(Storage& s, const Launch& L) {
        bw::iota_i32<<<L.grid_threads(n_vertices), L.block, 0, L.stream>>>(cluster, n_vertices);
        q_trace = {modularity<kBam>(s, L, cluster)};
        double cur = q_trace[0] - 1;
        bool up_down = true;
        for (sweeps = 0; q_trace.back() > cur + threshold && sweeps < max_sweeps; sweeps++, up_down = !up_down) {
            cur = q_trace.back();
            BW_CHECK(cudaMemsetAsync(sigma, 0, n_vertices * 8, L.stream));
            BW_CHECK(cudaMemsetAsync(moves, 0, 8, L.stream));
            bw::louvain_sigma<<<L.grid_threads(n_vertices), L.block, 0, L.stream>>>(offsets, cluster, n_vertices,
                                                                                     sigma);
            bw::louvain_move<<<L.grid_warps(n_vertices), L.block, 0, L.stream>>>(
                accessor<kBam, int64_t>(s, "indices"), offsets, n_vertices, cluster, sigma, (int64_t)n_edges, min_gain,
                (uint32_t)up_down, scratch, next, moves);
            std::swap(cluster, next);
            q_trace.push_back(modularity<kBam>(s, L, cluster));
        }
    }
    void run(Storage& s, const Launch& L, bool bam) override { BW_DISPATCH(s, L, bam); }
    void save(Outputs& o) override {
        o.save_dev("clusters", cluster, n_vertices);
        o.save("modularity_trace", q_trace);
    }
};

// Per-vertex triangle counts (28).
struct Triangles : GraphBase {
    unsigned long long* tri;
    void setup(const KeyValues& p, const std::string& b) override {
        setup_graph(p, b);
        tri = dalloc<unsigned long long>(n_vertices);
    }
    template <bool kBam>
    void pass(Storage& s, const Launch& L) {
        BW_CHECK(cudaMemsetAsync(tri, 0, n_vertices * 8, L.stream));
        bw::triangle_count<<<L.grid_warps(n_vertices), L.block, 0, L.stream>>>(accessor<kBam, int64_t>(s, "indices"),
                                                                                offsets, n_vertices, tri);
        check_launch();
    }
    void run(Storage& s, const Launch& L, bool bam) override { BW_DISPATCH(s, L, bam); }
    void save(Outputs& o) override { o.save_dev("triangles", reinterpret_cast<int64_t*>(tri), n_vertices); }
};

// Jaccard coefficients of the given vertex pairs (28).
struct Jaccard : GraphBase {
    uint64_t n_pairs;
    int64_t *pairs, *inter;
    float* coef;
    void setup(const KeyValues& p, const std::string& b) override {
        setup_graph(p, b);
        n_pairs = p.u64("n_pairs");
        pairs = upload_input<int64_t>(b, "pairs", 2 * n_pairs);
        inter = dalloc<int64_t>(n_pairs), coef = dalloc<float>(n_pairs);
    }
    template <bool kBam>
    void pass(Storage& s, const Launch& L) {
        bw::jaccard_pairs<<<L.grid_threads(n_pairs), L.block, 0, L.stream>>>(accessor<kBam, int64_t>(s, "indices"),
                                                                              offsets, pairs, n_pairs, inter, coef);
        check_launch();
    }
    void run(Storage& s, const Launch& L, bool bam) override { BW_DISPATCH(s, L, bam); }
    void save(Outputs& o) override {
        o.save_dev("intersections", inter, n_pairs);
        o.save_dev("jaccard", coef, n_pairs);
    }
};

std::unique_ptr<Workload> make_graph(const std::string& name) {
    if (name == "bfs") return std::make_unique<Bfs>();
    if (name == "pagerank") return std::make_unique<PageRank>();
    if (name == "components") return std::make_unique<Components>();
    if (name == "modularity") return std::make_unique<Modularity>();
    if (name == "louvain_level0") return std::make_unique<LouvainLevel0>();
    if (name == "triangles") return std::make_unique<Triangles>();
    if (name == "jaccard") return std::make_unique<Jaccard>();
    return nullptr;
}
