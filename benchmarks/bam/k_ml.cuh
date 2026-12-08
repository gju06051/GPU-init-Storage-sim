// ML operators of the added workloads: DBSCAN (18), StandardScaler and the PCA
// covariance (19), Faiss IVF-PQ search (11), IVF-Flat index build (25), scalar and
// binary quantization (26), one-hot and TF-IDF (29). Included by bam_workloads.cuh.
#pragma once

namespace bw {

// ------------------------------------------------------------------ 18 DBSCAN
// 2-D points (x, y interleaved) are storage-backed. Neighbors: squared distance
// with separately rounded float32 ops <= eps^2, the point itself included.
__device__ __forceinline__ bool within(float xi, float yi, float xj, float yj, float eps2) {
    const float dx = __fsub_rn(xi, xj), dy = __fsub_rn(yi, yj);
    return __fadd_rn(__fmul_rn(dx, dx), __fmul_rn(dy, dy)) <= eps2;
}

// Pass 1 (adj == nullptr): neighbor counts. Pass 2: neighbor IDs in ascending order.
template <class A>
__global__ void dbscan_neighbors(A points, uint64_t n, float eps2, uint32_t* counts, const uint64_t* adj_offsets,
                                 int64_t* adj) {
    for (uint64_t i = global_thread(); i < n; i += thread_stride()) {
        const float xi = points[2 * i], yi = points[2 * i + 1];
        uint64_t c = 0;
        for (uint64_t j = 0; j < n; j++) {
            if (!within(xi, yi, points[2 * j], points[2 * j + 1], eps2)) continue;
            if (adj) adj[adj_offsets[i] + c] = (int64_t)j;
            c++;
        }
        if (!adj) counts[i] = (uint32_t)c;
    }
}

__global__ void dbscan_init(const uint32_t* counts, uint64_t n, uint32_t min_samples, uint8_t* core, int64_t* label) {
    for (uint64_t i = global_thread(); i < n; i += thread_stride()) {
        core[i] = counts[i] >= min_samples;
        label[i] = core[i] ? (int64_t)i : -1;
    }
}

// Core points take the smallest label among core neighbors until nothing changes.
__global__ void dbscan_propagate(const uint8_t* core, const uint64_t* adj_offsets, const int64_t* adj, uint64_t n,
                                 int64_t* label, uint32_t* changed) {
    for (uint64_t i = global_thread(); i < n; i += thread_stride()) {
        if (!core[i]) continue;
        int64_t m = label[i];
        for (uint64_t e = adj_offsets[i]; e < adj_offsets[i + 1]; e++)
            if (core[adj[e]] && label[adj[e]] < m) m = label[adj[e]];
        if (m < label[i]) label[i] = m, *changed = 1;
    }
}

// Border points join the smallest-labelled core neighbor; the rest stay noise (-1).
__global__ void dbscan_border(const uint8_t* core, const uint64_t* adj_offsets, const int64_t* adj, uint64_t n,
                              int64_t* label) {
    for (uint64_t i = global_thread(); i < n; i += thread_stride()) {
        if (core[i]) continue;
        int64_t m = -1;
        for (uint64_t e = adj_offsets[i]; e < adj_offsets[i + 1]; e++)
            if (core[adj[e]] && (m < 0 || label[adj[e]] < m)) m = label[adj[e]];
        label[i] = m;
    }
}

// --------------------------------------------------- 19 StandardScaler / PCA
// X (rows x dim, float32) is storage-backed. Column statistics in float64 with a
// fixed order: row chunks summed sequentially, then chunks summed in order.
template <class A>
__global__ void column_chunk_sums(A x, uint64_t rows, uint32_t dim, uint32_t chunk, const double* mean,
                                  double* partial) {
    const uint64_t chunks = (rows + chunk - 1) / chunk;
    for (uint64_t t = global_thread(); t < chunks * dim; t += thread_stride()) {
        const uint64_t c = t % dim, k = t / dim, end = (k + 1) * chunk < rows ? (k + 1) * chunk : rows;
        double s = 0.0;
        for (uint64_t r = k * chunk; r < end; r++) {
            const double v = (double)x[r * dim + c];
            if (mean) {
                const double d = __dsub_rn(v, mean[c]);
                s = __dadd_rn(s, __dmul_rn(d, d));
            } else {
                s = __dadd_rn(s, v);
            }
        }
        partial[k * dim + c] = s;
    }
}

// Sums the chunk partials in chunk order and divides: out[i] = sum_k partial[k][i] / denom.
__global__ void reduce_partials(const double* partial, uint64_t chunks, uint64_t width, double denom, double* out) {
    for (uint64_t i = global_thread(); i < width; i += thread_stride()) {
        double s = 0.0;
        for (uint64_t k = 0; k < chunks; k++) s = __dadd_rn(s, partial[k * width + i]);
        out[i] = __ddiv_rn(s, denom);
    }
}

__global__ void std_from_var(const double* var, uint32_t dim, double* scale) {
    for (uint64_t c = global_thread(); c < dim; c += thread_stride()) scale[c] = var[c] > 0.0 ? __dsqrt_rn(var[c]) : 1.0;
}

template <class A>
__global__ void standardize(A x, uint64_t rows, uint32_t dim, const double* mean, const double* scale, float* out) {
    for (uint64_t t = global_thread(); t < rows * dim; t += thread_stride())
        out[t] = (float)__ddiv_rn(__dsub_rn((double)x[t], mean[t % dim]), scale[t % dim]);
}

// Covariance partials: a block stages `chunk` rows (centered, float64) in shared
// memory, then thread (i, j) accumulates its product over the rows in order.
template <class A>
__global__ void covariance_chunks(A x, uint64_t rows, uint32_t dim, uint32_t chunk, const double* mean,
                                  double* partial) {
    extern __shared__ double s_rows[];  // chunk x dim, indexed upward only
    const uint64_t chunks = (rows + chunk - 1) / chunk;
    for (uint64_t k = blockIdx.x; k < chunks; k += gridDim.x) {
        const uint64_t first = k * chunk, n = first + chunk < rows ? chunk : rows - first;
        for (uint64_t t = threadIdx.x; t < n * dim; t += blockDim.x)
            s_rows[t] = __dsub_rn((double)x[first * dim + t], mean[t % dim]);
        __syncthreads();
        for (uint64_t p = threadIdx.x; p < (uint64_t)dim * dim; p += blockDim.x) {
            const uint64_t i = p / dim, j = p % dim;
            double s = 0.0;
            for (uint64_t r = 0; r < n; r++) s = __dadd_rn(s, __dmul_rn(s_rows[r * dim + i], s_rows[r * dim + j]));
            partial[k * dim * dim + p] = s;
        }
        __syncthreads();
    }
}

// --------------------------------------------------------------- 11 IVF-PQ
// Faiss IVF-PQ with residual encoding and 8-bit sub-codes: one 8-byte code word
// per vector (M = 8). Per (query, probe) a lookup table of squared distances
// between residual sub-vectors and every sub-centroid; a vector's distance is
// the table sum over its sub-codes in sub-quantizer order.
constexpr uint32_t kPqM = 8, kPqK = 256;

__global__ void pq_tables(const float* queries, const float* centroids, const float* pq, const uint32_t* probes,
                          uint32_t n_pairs, uint32_t n_probes, uint32_t dim, float* lut) {
    const uint32_t dsub = dim / kPqM;
    for (uint64_t t = global_thread(); t < (uint64_t)n_pairs * kPqM * kPqK; t += thread_stride()) {
        const uint64_t pair = t / (kPqM * kPqK), m = (t / kPqK) % kPqM, j = t % kPqK;
        const float* q = queries + (pair / n_probes) * dim + m * dsub;
        const float* c = centroids + (uint64_t)probes[pair] * dim + m * dsub;
        const float* sub = pq + (m * kPqK + j) * dsub;
        float acc = 0.f;
        for (uint32_t d = 0; d < dsub; d++) {
            const float diff = __fsub_rn(__fsub_rn(q[d], c[d]), sub[d]);
            acc = __fadd_rn(acc, __fmul_rn(diff, diff));
        }
        lut[t] = acc;
    }
}

template <class A>
__global__ void pq_scan(A codes, const int64_t* list_offsets, const uint32_t* probes, const uint64_t* probe_base,
                        const uint64_t* item_start, uint32_t n_pairs, uint32_t n_probes, const float* lut,
                        uint64_t buffer_stride, float* cand_dist, uint64_t* cand_pos) {
    const uint64_t n_items = item_start[n_pairs];
    for (uint64_t w = global_thread(); w < n_items; w += thread_stride()) {
        uint32_t lo = 0, hi = n_pairs;  // last pair whose first item is <= w
        while (hi - lo > 1) {
            const uint32_t mid = (lo + hi) / 2;
            if (item_start[mid] <= w) lo = mid;
            else hi = mid;
        }
        const uint32_t pair = lo, qi = pair / n_probes;
        const uint64_t pos = (uint64_t)list_offsets[probes[pair]] + (w - item_start[pair]);
        const uint64_t code = codes[pos];
        const float* t = lut + (uint64_t)pair * kPqM * kPqK;
        float d = 0.f;
        for (uint32_t m = 0; m < kPqM; m++) d = __fadd_rn(d, t[m * kPqK + ((code >> (8 * m)) & 0xffu)]);
        const uint64_t slot = (uint64_t)qi * buffer_stride + probe_base[pair] + (w - item_start[pair]);
        cand_dist[slot] = d;
        cand_pos[slot] = pos;
    }
}

// Items of a (query, probe) pair are the vectors of its list.
__global__ void pq_items(const uint32_t* probes, const int64_t* list_offsets, uint32_t n_pairs, uint64_t* item_start) {
    if (global_thread() != 0) return;
    uint64_t s = 0;
    for (uint32_t i = 0; i < n_pairs; i++) {
        item_start[i] = s;
        s += (uint64_t)(list_offsets[probes[i] + 1] - list_offsets[probes[i]]);
    }
    item_start[n_pairs] = s;
}

template <class A>
__global__ void pq_select(A ids, const float* cand_dist, const uint64_t* cand_pos, const uint64_t* query_rows,
                          uint32_t n_queries, uint64_t buffer_stride, uint32_t k, float* out_d, uint64_t* out_pos,
                          int64_t* out_ids) {
    for (uint64_t qi = global_warp(); qi < n_queries; qi += warp_stride()) {
        warp_select(cand_dist + qi * buffer_stride, cand_pos + qi * buffer_stride, (uint32_t)query_rows[qi], k,
                    out_d + qi * k, out_pos + qi * k);
        __syncwarp();
        if (lane_id_() < k) out_ids[qi * k + lane_id_()] = ids[out_pos[qi * k + lane_id_()]];
        __syncwarp();
    }
}

// ------------------------------------------------ 25 IVF-Flat index build
// cuVS ivf_flat build after training: kmeans_assign labels every vector (storage)
// with the trained centers, the stable radix sort of k_table groups vector ids by
// list (ascending id within a list), ivf_layout pads each list to whole groups of
// rows, and a warp per vector writes its id and its row in cuVS's interleaved
// layout: [group][dim / veclen][group rows][veclen].
__global__ void labels_to_keys(const int32_t* labels, uint64_t n, int64_t* keys, int64_t* perm) {
    for (uint64_t i = global_thread(); i < n; i += thread_stride()) keys[i] = labels[i], perm[i] = (int64_t)i;
}

__global__ void ivf_layout(const int64_t* keys, uint64_t n, uint32_t n_lists, uint32_t group, int64_t* sizes,
                           int64_t* first, int64_t* padded) {
    if (global_thread() != 0) return;
    uint64_t at = 0, row = 0;  // sorted position and padded row where list l starts
    for (uint32_t l = 0; l < n_lists; l++) {
        uint64_t end = at;
        while (end < n && keys[end] == (int64_t)l) end++;
        sizes[l] = (int64_t)(end - at), first[l] = (int64_t)at, padded[l] = (int64_t)row;
        row += (end - at + group - 1) / group * group;
        at = end;
    }
    padded[n_lists] = (int64_t)row;
}

template <class A>
__global__ void ivf_fill(A vectors, const int64_t* keys, const int64_t* perm, uint64_t n, uint32_t dim,
                         uint32_t veclen, uint32_t group, const int64_t* first, const int64_t* padded,
                         int64_t* list_indices, float* list_data) {
    const uint32_t chunks = dim / veclen;
    for (uint64_t j = global_warp(); j < n; j += warp_stride()) {
        const int64_t l = keys[j], id = perm[j];
        const uint64_t i = j - (uint64_t)first[l], g = i / group, r = i - g * group;
        if (lane_id_() == 0) list_indices[(uint64_t)padded[l] + i] = id;
        float* block = list_data + (uint64_t)padded[l] * dim;
        for (uint32_t d = lane_id_(); d < dim; d += 32) {
            const uint32_t c = d / veclen;
            block[((g * chunks + c) * group + r) * veclen + (d - c * veclen)] = vectors[(uint64_t)id * dim + d];
        }
    }
}

// ------------------------------------------- 26 scalar / binary quantization
// cuVS quantize_op (preprocessing/quantize/detail/scalar.cuh): x <= min -> -128,
// x >= max -> 127, else lroundf(float(scale * x + offset)), scale and offset in
// double from the host. nvcc contracts scale * x + offset into a double fma when
// `fused` (the native run found which one reproduces cuVS); fma_f64 gives the fused
// result without fma.rn (fma_note.md): Dekker's exact product, then a correctly
// rounded three-term sum with a round-to-odd step (Boldo and Melquiond, 2008).
__device__ __forceinline__ void two_sum(double a, double b, double& s, double& t) {
    s = __dadd_rn(a, b);
    const double bv = __dsub_rn(s, a), av = __dsub_rn(s, bv);
    t = __dadd_rn(__dsub_rn(a, av), __dsub_rn(b, bv));
}

__device__ __forceinline__ double fma_f64(double a, double b, double c) {
    const double split = 134217729.0;  // 2^27 + 1: Veltkamp halves
    const double ca = __dmul_rn(split, a), a1 = __dsub_rn(ca, __dsub_rn(ca, a)), a2 = __dsub_rn(a, a1);
    const double cb = __dmul_rn(split, b), b1 = __dsub_rn(cb, __dsub_rn(cb, b)), b2 = __dsub_rn(b, b1);
    const double p = __dmul_rn(a, b);
    const double e = __dadd_rn(__dadd_rn(__dadd_rn(__dsub_rn(__dmul_rn(a1, b1), p), __dmul_rn(a1, b2)),
                                         __dmul_rn(a2, b1)),
                               __dmul_rn(a2, b2));  // a * b == p + e exactly
    double th, tl, v, w;
    two_sum(c, p, th, tl);
    two_sum(tl, e, v, w);
    long long bits = __double_as_longlong(v);
    if (w != 0.0 && !(bits & 1)) bits += (w > 0.0) == (v > 0.0) ? 1 : -1;  // tl + e rounded to odd
    return __dadd_rn(th, __longlong_as_double(bits));
}

__device__ __forceinline__ int32_t round_half_away(float f) {  // lroundf
    const float t = truncf(f), d = __fsub_rn(f, t);
    return (int32_t)t + (d >= 0.5f ? 1 : d <= -0.5f ? -1 : 0);
}

template <class A>
__global__ void scalar_quantize(A x, uint64_t n, float qmin, float qmax, double scale, double offset, uint32_t fused,
                                int8_t* codes) {
    for (uint64_t i = global_thread(); i < n; i += thread_stride()) {
        const float v = x[i];
        int32_t q;
        if (!(qmin < v)) q = -128;
        else if (!(v < qmax)) q = 127;
        else q = round_half_away(__double2float_rn(fused ? fma_f64(scale, (double)v, offset)
                                                         : __dadd_rn(__dmul_rn(scale, (double)v), offset)));
        codes[i] = (int8_t)q;
    }
}

// cuVS binary quantizer: bit b of byte k of a row is element 8k + b, set when
// x - threshold (float32) is positive. A warp per row reads 32 consecutive
// elements per step (coalesced, as cuVS's kernel) and a ballot packs them into
// 4 bytes. (A thread-per-byte version that read 8 elements per thread stalled the
// simulator at cold start: gids_hotspot_stall_note.md.)
template <class A>
__global__ void binary_quantize(A x, uint64_t n_rows, uint32_t dim, const float* threshold, uint8_t* codes) {
    const uint32_t lane = lane_id_(), bytes = (dim + 7) >> 3;
    for (uint64_t r = global_warp(); r < n_rows; r += warp_stride()) {
        for (uint32_t j0 = 0; j0 < dim; j0 += 32) {
            const uint32_t j = j0 + lane;
            const bool bit = j < dim && __fsub_rn(x[r * dim + j], threshold[j]) > 0.f;
            const uint32_t word = __ballot_sync(kFull, bit);
            if (lane < 4 && (j0 >> 3) + lane < bytes) codes[r * bytes + (j0 >> 3) + lane] = (uint8_t)(word >> (8 * lane));
        }
    }
}

// The thread-per-byte form the port first used, kept as a cold-start diagnostic
// (params access=per_byte; bam/cold_start_check.py): a thread reads the 8 elements
// (32 B) of one output byte, so a warp asks for 1 KiB of lane-strided addresses at once.
template <class A>
__global__ void binary_quantize_per_byte(A x, uint64_t n_rows, uint32_t dim, const float* threshold,
                                         uint8_t* codes) {
    const uint32_t bytes = (dim + 7) >> 3;
    for (uint64_t i = global_thread(); i < n_rows * bytes; i += thread_stride()) {
        const uint64_t r = i / bytes;
        const uint32_t k = (uint32_t)(i - r * bytes);
        uint32_t v = 0;
        for (uint32_t b = 0; b < 8; ++b) {
            const uint32_t j = 8 * k + b;
            if (j < dim && __fsub_rn(x[r * dim + j], threshold[j]) > 0.f) v |= 1u << b;
        }
        codes[i] = (uint8_t)v;
    }
}

// ------------------------------------------------------------- 29 one-hot
// Thread per (row, column) of the row-major value table (storage): binary search
// of the value among its column's sorted categories (concatenated over columns),
// whose global position is the output column (-1 for an unknown value).
template <class A>
__global__ void onehot_encode(A values, uint64_t n_rows, uint32_t n_cols, const int64_t* categories,
                              const int64_t* cat_offsets, int64_t* out) {
    for (uint64_t t = global_thread(); t < n_rows * n_cols; t += thread_stride()) {
        const uint64_t c = t % n_cols;
        const int64_t v = values[t], end = cat_offsets[c + 1];
        int64_t lo = cat_offsets[c], hi = end;
        while (lo < hi) {
            const int64_t mid = lo + ((hi - lo) >> 1);
            if (categories[mid] < v) lo = mid + 1;
            else hi = mid;
        }
        out[t] = lo < end && categories[lo] == v ? lo : -1;
    }
}

// -------------------------------------------------------------- 29 TF-IDF
// Thread per document (bytes in storage, 8-byte words). Byte classes from cuML's
// tokenization (the native run's token_rule): 0 delimiter, 1 token byte (mapped
// through `fold`, e.g. lowercase), 2 dropped (removed without splitting). Each
// token is folded into byte scratch at the document's offset, looked up in the
// sorted vocabulary (GPU memory) by binary search, and its term id kept in id
// scratch at the same offset; the ids are insertion-sorted there (global memory)
// and counted. tfidf_fill writes the CSR row: count * idf, then l2 normalization
// in column order, in float32.
__device__ int vocab_compare(const uint8_t* tok, uint32_t len, const uint8_t* vchars, int64_t v0, int64_t v1) {
    const uint64_t vlen = (uint64_t)(v1 - v0), n = len < vlen ? len : vlen;
    for (uint64_t i = 0; i < n; i++)
        if (tok[i] != vchars[v0 + i]) return tok[i] < vchars[v0 + i] ? -1 : 1;
    return len < vlen ? -1 : len > vlen ? 1 : 0;
}

template <class A>
__global__ void tfidf_terms(A words, const int64_t* doc_offsets, uint64_t n_docs, const uint8_t* byte_class,
                            const uint8_t* fold, const uint8_t* vchars, const int64_t* voffsets, uint64_t n_terms,
                            uint8_t* tok_scratch, int32_t* id_scratch, uint32_t* n_ids, uint32_t* n_unique) {
    for (uint64_t d = global_thread(); d < n_docs; d += thread_stride()) {
        ByteReader<A> byte{words};
        const uint64_t b0 = (uint64_t)doc_offsets[d], b1 = (uint64_t)doc_offsets[d + 1];
        uint8_t* tok = tok_scratch + b0;
        int32_t* ids = id_scratch + b0;
        uint32_t k = 0, len = 0;
        for (uint64_t i = b0; i <= b1; i++) {
            const uint32_t c = i < b1 ? byte_class[byte(i)] : 0u;  // the end closes the last token
            if (c == 1u) tok[len++] = fold[byte(i)];
            if (c != 0u || len == 0) continue;
            int64_t lo = 0, hi = (int64_t)n_terms;
            while (lo < hi) {
                const int64_t mid = lo + ((hi - lo) >> 1);
                if (vocab_compare(tok, len, vchars, voffsets[mid], voffsets[mid + 1]) > 0) lo = mid + 1;
                else hi = mid;
            }
            if (lo < (int64_t)n_terms && vocab_compare(tok, len, vchars, voffsets[lo], voffsets[lo + 1]) == 0) {
                uint32_t j = k++;  // insertion into the sorted ids
                while (j > 0 && ids[j - 1] > (int32_t)lo) ids[j] = ids[j - 1], j--;
                ids[j] = (int32_t)lo;
            }
            len = 0;
        }
        uint32_t unique = 0;
        for (uint32_t j = 0; j < k; j++) unique += j == 0 || ids[j] != ids[j - 1];
        n_ids[d] = k, n_unique[d] = unique;
    }
}

__global__ void tfidf_fill(const int64_t* doc_offsets, uint64_t n_docs, const int32_t* id_scratch,
                           const uint32_t* n_ids, const uint64_t* row_start, const float* idf, int64_t* indices,
                           int64_t* counts, float* data) {
    for (uint64_t d = global_thread(); d < n_docs; d += thread_stride()) {
        const int32_t* ids = id_scratch + doc_offsets[d];
        const uint64_t first = row_start[d];
        uint64_t pos = first;
        float sumsq = 0.f;
        for (uint32_t j = 0; j < n_ids[d];) {
            uint32_t e = j;
            while (e < n_ids[d] && ids[e] == ids[j]) e++;
            const float w = __fmul_rn((float)(e - j), idf[ids[j]]);
            indices[pos] = ids[j], counts[pos] = e - j, data[pos] = w;
            sumsq = __fadd_rn(sumsq, __fmul_rn(w, w));
            pos++, j = e;
        }
        const float norm = __fsqrt_rn(sumsq);
        for (uint64_t q = first; q < pos; q++) data[q] = __fdiv_rn(data[q], norm);
    }
}

}  // namespace bw
