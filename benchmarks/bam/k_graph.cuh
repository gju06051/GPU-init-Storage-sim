// Graph operators of the added workloads: BFS (15), PageRank and connected
// components (16), modularity and Louvain level 0 (17), triangle count and
// Jaccard (28). The CSR neighbor
// array is storage-backed; offsets and per-vertex state stay in GPU memory.
// A warp takes one vertex so its neighbor reads are contiguous.
#pragma once

namespace bw {

// ------------------------------------------------------------------- 15 BFS
// Level-synchronous top-down step: vertices at `level` label unvisited
// neighbors level + 1 (every writer stores the same value).
template <class A>
__global__ void bfs_level(A indices, const int64_t* offsets, uint64_t n_vertices, int32_t level, int32_t* dist,
                          uint32_t* changed) {
    for (uint64_t v = global_warp(); v < n_vertices; v += warp_stride()) {
        if (dist[v] != level) continue;
        for (int64_t e = offsets[v] + lane_id_(); e < offsets[v + 1]; e += 32) {
            const int64_t u = indices[(uint64_t)e];
            if (dist[u] < 0) dist[u] = level + 1, *changed = 1;
        }
    }
}

__global__ void fill_i32(int32_t* dst, uint64_t n, int32_t value) {
    for (uint64_t i = global_thread(); i < n; i += thread_stride()) dst[i] = value;
}

// --------------------------------------------------------------- 16 PageRank
// Pull iteration on the symmetric graph in float64:
// rank'(v) = (1 - alpha) / V + alpha * sum_{u in N(v)} rank(u) / deg(u).
// Lane-strided partial sums and an xor butterfly fix the summation order
// (ref_graph.pagerank emulates it).
__global__ void pagerank_contrib(const double* rank, const int64_t* offsets, uint64_t n_vertices, double* contrib) {
    for (uint64_t v = global_thread(); v < n_vertices; v += thread_stride())
        contrib[v] = __ddiv_rn(rank[v], s64_to_f64(offsets[v + 1] - offsets[v]));
}

template <class A>
__global__ void pagerank_pull(A indices, const int64_t* offsets, const double* contrib, uint64_t n_vertices,
                              double alpha, double* rank) {
    const double teleport = __ddiv_rn(1.0 - alpha, u64_to_f64(n_vertices));
    for (uint64_t v = global_warp(); v < n_vertices; v += warp_stride()) {
        double acc = 0.0;
        for (int64_t e = offsets[v] + lane_id_(); e < offsets[v + 1]; e += 32)
            acc = __dadd_rn(acc, contrib[indices[(uint64_t)e]]);
        for (int m = 16; m; m >>= 1) acc = __dadd_rn(acc, __shfl_xor_sync(kFull, acc, m));
        if (lane_id_() == 0) rank[v] = __dadd_rn(teleport, __dmul_rn(alpha, acc));
    }
}

// Connected components by min-label propagation, updated in place: the fixed
// point labels every vertex with the smallest vertex ID of its component.
template <class A>
__global__ void cc_propagate(A indices, const int64_t* offsets, uint64_t n_vertices, int64_t* label,
                             uint32_t* changed) {
    for (uint64_t v = global_warp(); v < n_vertices; v += warp_stride()) {
        int64_t m = label[v];
        for (int64_t e = offsets[v] + lane_id_(); e < offsets[v + 1]; e += 32) {
            const int64_t l = label[indices[(uint64_t)e]];
            m = l < m ? l : m;
        }
        for (int s = 16; s; s >>= 1) {
            const int64_t o = __shfl_xor_sync(kFull, m, s);
            m = o < m ? o : m;
        }
        if (lane_id_() == 0 && m < label[v]) label[v] = m, *changed = 1;
    }
}

__global__ void iota_i64(int64_t* dst, uint64_t n) {
    for (uint64_t i = global_thread(); i < n; i += thread_stride()) dst[i] = (int64_t)i;
}

// ------------------------------------------------------------- 17 modularity
// Per vertex: intra-community neighbor count; per community: twice the intra
// edges and the degree sum (integer atomics); Q in float64 by one thread in
// community order.
template <class A>
__global__ void modularity_count(A indices, const int64_t* offsets, const int32_t* part, uint64_t n_vertices,
                                 unsigned long long* intra2, unsigned long long* degree) {
    for (uint64_t v = global_warp(); v < n_vertices; v += warp_stride()) {
        uint32_t same = 0;
        for (int64_t e = offsets[v] + lane_id_(); e < offsets[v + 1]; e += 32)
            same += part[indices[(uint64_t)e]] == part[v];
        for (int s = 16; s; s >>= 1) same += __shfl_xor_sync(kFull, same, s);
        if (lane_id_() == 0) {
            atomicAdd(intra2 + part[v], (unsigned long long)same);
            atomicAdd(degree + part[v], (unsigned long long)(offsets[v + 1] - offsets[v]));
        }
    }
}

__global__ void modularity_finish(const unsigned long long* intra2, const unsigned long long* degree,
                                  uint32_t n_parts, double two_m, double* q) {
    if (global_thread() != 0) return;
    double sum = 0.0;
    for (uint32_t c = 0; c < n_parts; c++) {
        const double share = __ddiv_rn(u64_to_f64(degree[c]), two_m);
        sum = __dadd_rn(sum, __dsub_rn(__ddiv_rn(u64_to_f64(intra2[c]), two_m), __dmul_rn(share, share)));
    }
    *q = sum;
}

// ------------------------------------------------- 17 Louvain local moving
// cuGraph's level-0 vertex moves (update_clustering_by_delta_modularity): a warp
// per vertex gathers its neighbours' clusters and scores each distinct cluster C by
// delta Q in exact integer units of 2 / W^2 (W = total edge weight):
//   W (k_vC - k_vA) - k_v (Sigma_C - Sigma_A + k_v)   (own cluster: -k_v^2),
// takes the best (ties to the smaller id), and moves when the gain exceeds min_gain
// and the move goes up (up_down) or down, the direction cuGraph alternates.
__global__ void iota_i32(int32_t* dst, uint64_t n) {
    for (uint64_t i = global_thread(); i < n; i += thread_stride()) dst[i] = (int32_t)i;
}

template <class A>
__global__ void louvain_move(A indices, const int64_t* offsets, uint64_t n_vertices, const int32_t* cluster,
                             const unsigned long long* sigma, int64_t total_weight, double min_gain, uint32_t up_down,
                             int32_t* scratch, int32_t* next, unsigned long long* moves) {
    const uint32_t lane = lane_id_();
    for (uint64_t v = global_warp(); v < n_vertices; v += warp_stride()) {
        const int64_t first = offsets[v], last = offsets[v + 1], k = last - first;
        const int32_t a = cluster[v];
        for (int64_t e = first + lane; e < last; e += 32) scratch[e] = cluster[indices[(uint64_t)e]];
        __syncwarp();
        long long k_a = 0;
        for (int64_t e = first + lane; e < last; e += 32) k_a += scratch[e] == a;
        for (int s = 16; s; s >>= 1) k_a += __shfl_xor_sync(kFull, k_a, s);
        long long best_gain = LLONG_MIN;
        int32_t best = a;
        for (int64_t e = first + lane; e < last; e += 32) {
            const int32_t c = scratch[e];
            bool seen = false;
            for (int64_t f = first; f < e && !seen; f++) seen = scratch[f] == c;
            if (seen) continue;  // the lane holding the first occurrence scores c
            long long k_c = 0;
            for (int64_t f = first; f < last; f++) k_c += scratch[f] == c;
            const long long gain = total_weight * (k_c - k_a) -
                                   k * ((long long)sigma[c] - (long long)sigma[a] + k);
            if (gain > best_gain || (gain == best_gain && c < best)) best_gain = gain, best = c;
        }
        for (int s = 16; s; s >>= 1) {
            const long long g = __shfl_xor_sync(kFull, best_gain, s);
            const int32_t c = __shfl_xor_sync(kFull, best, s);
            if (g > best_gain || (g == best_gain && c < best)) best_gain = g, best = c;
        }
        if (lane == 0) {
            const bool move = k > 0 && s64_to_f64(best_gain) > min_gain && (best > a) == (up_down != 0);
            next[v] = move ? best : a;
            if (move) atomicAdd(moves, 1ull);
        }
        __syncwarp();
    }
}

__global__ void louvain_sigma(const int64_t* offsets, const int32_t* cluster, uint64_t n_vertices,
                              unsigned long long* sigma) {
    for (uint64_t v = global_thread(); v < n_vertices; v += thread_stride())
        atomicAdd(sigma + cluster[v], (unsigned long long)(offsets[v + 1] - offsets[v]));
}

// ------------------------------------------- 28 triangle count / Jaccard
// Sorted CSR neighbor lists (storage) intersected by merges. Triangles: a warp per
// vertex v, a lane per neighbor u > v counting w > u in N(v) ∩ N(u), so each
// triangle v < u < w is found once and credited to its three vertices.
template <class A>
__global__ void triangle_count(A indices, const int64_t* offsets, uint64_t n_vertices, unsigned long long* tri) {
    for (uint64_t v = global_warp(); v < n_vertices; v += warp_stride()) {
        const int64_t v_end = offsets[v + 1];
        for (int64_t e = offsets[v] + lane_id_(); e < v_end; e += 32) {
            const int64_t u = indices[(uint64_t)e];
            if (u <= (int64_t)v) continue;
            int64_t b = offsets[u], hi = offsets[u + 1];
            const int64_t b_end = hi;
            while (b < hi) {  // first neighbor of u above u
                const int64_t mid = b + ((hi - b) >> 1);
                if (indices[(uint64_t)mid] <= u) b = mid + 1;
                else hi = mid;
            }
            int64_t a = e + 1;
            unsigned long long found = 0;
            if (a < v_end && b < b_end) {
                int64_t x = indices[(uint64_t)a], y = indices[(uint64_t)b];
                for (;;) {
                    if (x < y) {
                        if (++a == v_end) break;
                        x = indices[(uint64_t)a];
                    } else if (y < x) {
                        if (++b == b_end) break;
                        y = indices[(uint64_t)b];
                    } else {
                        atomicAdd(tri + x, 1ull), found++;
                        if (++a == v_end || ++b == b_end) break;
                        x = indices[(uint64_t)a], y = indices[(uint64_t)b];
                    }
                }
            }
            if (found) atomicAdd(tri + v, found), atomicAdd(tri + u, found);
        }
    }
}

// Jaccard of a vertex pair, thread per pair: c = |N(u) ∩ N(v)|, then
// c / (deg u + deg v - c) in float32 (32-bit integer conversions).
template <class A>
__global__ void jaccard_pairs(A indices, const int64_t* offsets, const int64_t* pairs, uint64_t n_pairs,
                              int64_t* inter, float* coef) {
    for (uint64_t p = global_thread(); p < n_pairs; p += thread_stride()) {
        const int64_t u = pairs[2 * p], v = pairs[2 * p + 1];
        int64_t a = offsets[u], b = offsets[v];
        const int64_t a_end = offsets[u + 1], b_end = offsets[v + 1];
        const uint32_t deg = (uint32_t)(a_end - a) + (uint32_t)(b_end - b);
        uint32_t c = 0;
        if (a < a_end && b < b_end) {
            int64_t x = indices[(uint64_t)a], y = indices[(uint64_t)b];
            for (;;) {
                if (x < y) {
                    if (++a == a_end) break;
                    x = indices[(uint64_t)a];
                } else if (y < x) {
                    if (++b == b_end) break;
                    y = indices[(uint64_t)b];
                } else {
                    c++;
                    if (++a == a_end || ++b == b_end) break;
                    x = indices[(uint64_t)a], y = indices[(uint64_t)b];
                }
            }
        }
        inter[p] = c;
        coef[p] = __fdiv_rn((float)c, (float)(deg - c));
    }
}

}  // namespace bw
