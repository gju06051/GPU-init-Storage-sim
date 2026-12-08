// Spatial join (21), Snappy decode and LZ4 encode (23), image resize/crop/
// normalize (24), nearest linestring and trajectories (30), CRC32 (31).
// Included by bam_workloads.cuh.
#pragma once

namespace bw {

// ------------------------------------------------------- 21 point-in-polygon
// Polygon rings (closed, float64) are storage-backed; points and per-polygon
// bounding boxes stay in GPU memory. Crossing-number test with an explicit
// double-precision operation order (ref_media.pip emulates it).
template <class A>
__device__ bool point_in_ring(const A& rx, const A& ry, uint64_t first, uint64_t last, double px, double py) {
    bool inside = false;
    for (uint64_t k = first; k + 1 < last; k++) {
        const double x1 = rx[k], y1 = ry[k], x2 = rx[k + 1], y2 = ry[k + 1];
        if ((y1 > py) != (y2 > py)) {
            const double xc = __dadd_rn(__ddiv_rn(__dmul_rn(__dsub_rn(x2, x1), __dsub_rn(py, y1)), __dsub_rn(y2, y1)), x1);
            if (px < xc) inside = !inside;
        }
    }
    return inside;
}

// Pass 1 (pairs == nullptr): containing polygons per point. Pass 2: the pairs,
// polygons in ascending order, at the point's scanned offset.
template <class A>
__global__ void pip_join(A ring_x, A ring_y, const int64_t* poly_offsets, const double* bboxes, uint32_t n_polygons,
                         const double* px, const double* py, uint64_t n_points, uint32_t* counts,
                         const uint64_t* pair_offsets, int64_t* pairs) {
    for (uint64_t i = global_thread(); i < n_points; i += thread_stride()) {
        const double x = px[i], y = py[i];
        uint64_t c = 0;
        for (uint32_t p = 0; p < n_polygons; p++) {
            const double* b = bboxes + 4 * (uint64_t)p;
            if (x < b[0] || y < b[1] || x > b[2] || y > b[3]) continue;
            if (!point_in_ring(ring_x, ring_y, (uint64_t)poly_offsets[p], (uint64_t)poly_offsets[p + 1], x, y)) continue;
            if (pairs) pairs[2 * (pair_offsets[i] + c)] = (int64_t)i, pairs[2 * (pair_offsets[i] + c) + 1] = p;
            c++;
        }
        if (!pairs) counts[i] = (uint32_t)c;
    }
}

// Grid-index join (variant grid_join): points sorted by grid cell (Morton order,
// index built on the host) are storage-backed (x, y arrays); a work item is one
// (polygon, cell) pair whose
// cell overlaps the polygon's bounding box, so each item reads one contiguous
// run of points, as an index probe does. Rings are small and stay in GPU memory.
__device__ bool point_in_ring_native(const double* rx, const double* ry, uint64_t first, uint64_t last, double px,
                                     double py) {
    const Direct<double> x{rx}, y{ry};
    return point_in_ring(x, y, first, last, px, py);
}

template <class A>
__global__ void grid_join(A sorted_x, A sorted_y, const int64_t* sorted_index, const int64_t* cell_offsets,
                          const int64_t* items, uint64_t n_items, const double* ring_x, const double* ring_y,
                          const int64_t* poly_offsets, const double* bboxes, uint32_t* counts,
                          const uint64_t* pair_offsets, int64_t* pairs) {
    for (uint64_t t = global_thread(); t < n_items; t += thread_stride()) {
        const int64_t p = items[2 * t], cell = items[2 * t + 1];
        const double* b = bboxes + 4 * p;
        uint64_t c = 0;
        for (int64_t j = cell_offsets[cell]; j < cell_offsets[cell + 1]; j++) {
            const double x = sorted_x[(uint64_t)j], y = sorted_y[(uint64_t)j];
            if (x < b[0] || y < b[1] || x > b[2] || y > b[3]) continue;
            if (!point_in_ring_native(ring_x, ring_y, (uint64_t)poly_offsets[p], (uint64_t)poly_offsets[p + 1], x, y))
                continue;
            if (pairs) pairs[2 * (pair_offsets[t] + c)] = sorted_index[j], pairs[2 * (pair_offsets[t] + c) + 1] = p;
            c++;
        }
        if (!pairs) counts[t] = (uint32_t)c;
    }
}

// Index build (variant grid_build), as cuSpatial's quadtree_on_points starts: each
// point's cell on a grid x grid lattice over the given bounds, keyed in Morton (z)
// order like the quadtree's leaf level, then the stable radix sort of k_table
// orders the points; cell offsets by lower bound; sorted coordinates gathered once.
__device__ __forceinline__ int64_t grid_axis(double v, double lo, double hi, uint32_t grid) {
    const int64_t c = (int64_t)__dmul_rn(__ddiv_rn(__dsub_rn(v, lo), __dsub_rn(hi, lo)), (double)grid);
    return c < 0 ? 0 : c >= (int64_t)grid ? (int64_t)grid - 1 : c;
}

__device__ __forceinline__ int64_t morton2(int64_t cx, int64_t cy) {
    int64_t key = 0;
    for (uint32_t b = 0; b < 31; b++) key |= ((cx >> b) & 1) << (2 * b) | ((cy >> b) & 1) << (2 * b + 1);
    return key;
}

template <class A>
__global__ void grid_keys(A xs, A ys, uint64_t n, double x0, double y0, double x1, double y1, uint32_t grid,
                          int64_t* keys, int64_t* perm) {
    for (uint64_t i = global_thread(); i < n; i += thread_stride()) {
        keys[i] = morton2(grid_axis(xs[i], x0, x1, grid), grid_axis(ys[i], y0, y1, grid));
        perm[i] = (int64_t)i;
    }
}

// offsets[c] = first sorted position whose key >= c, for c in [0, n_cells]
__global__ void grid_offsets(const int64_t* keys, uint64_t n, uint64_t n_cells, int64_t* offsets) {
    for (uint64_t c = global_thread(); c <= n_cells; c += thread_stride()) {
        uint64_t lo = 0, hi = n;
        while (lo < hi) {
            const uint64_t mid = (lo + hi) >> 1;
            if ((uint64_t)keys[mid] < c) lo = mid + 1;
            else hi = mid;
        }
        offsets[c] = (int64_t)lo;
    }
}

template <class A>
__global__ void gather_xy(A xs, A ys, const int64_t* perm, uint64_t n, double* sx, double* sy) {
    for (uint64_t j = global_thread(); j < n; j += thread_stride()) {
        sx[j] = xs[(uint64_t)perm[j]];
        sy[j] = ys[(uint64_t)perm[j]];
    }
}

// --------------------------------------------------------- 23 Snappy decode
// Raw Snappy block (varint length, then literal / copy elements), a warp per
// chunk like lz4_decode: lane 0 parses, all lanes copy; a copy proceeds in
// rounds of at most `offset` bytes so overlapping copies read finished bytes.
__global__ void snappy_decode(const uint8_t* staging, const int64_t* staging_offsets, const int64_t* comp_sizes,
                              const int64_t* raw_offsets, const int64_t* raw_sizes, uint32_t n_chunks, uint8_t* out,
                              int32_t* status) {
    const uint32_t lane = lane_id_();
    for (uint64_t c = global_warp(); c < n_chunks; c += warp_stride()) {
        const uint8_t* src = staging + staging_offsets[c];
        const uint64_t n_src = (uint64_t)comp_sizes[c], limit = (uint64_t)raw_sizes[c];
        uint8_t* dst = out + raw_offsets[c];
        uint64_t ip = 0, op = 0, length = 0;
        if (lane == 0)
            for (uint32_t shift = 0;; shift += 7) {
                // a mask test: `b < 0x80` compiles to ld.s8 + a sign test, and the
                // simulator's ld.s8 does not sign-extend (sim_int_note.md)
                const uint32_t b = src[ip++];
                length |= (uint64_t)(b & 0x7f) << shift;
                if ((b & 0x80u) == 0) break;
            }
        ip = __shfl_sync(kFull, ip, 0);
        length = __shfl_sync(kFull, length, 0);
        int32_t err = length != limit;
        while (ip < n_src && !err) {
            uint64_t lit = 0, lit_at = 0, mlen = 0, offset = 0, next_ip = 0;
            if (lane == 0) {
                uint64_t i = ip;
                const uint8_t tag = src[i++];
                const uint32_t kind = tag & 3;
                if (kind == 0) {
                    lit = tag >> 2;
                    if (lit >= 60) {
                        const uint32_t extra = (uint32_t)lit - 59;
                        lit = 0;
                        for (uint32_t b = 0; b < extra; b++) lit |= (uint64_t)src[i++] << (8 * b);
                    }
                    lit += 1;
                    lit_at = i;
                    i += lit;
                } else if (kind == 1) {
                    mlen = 4 + ((tag >> 2) & 7);
                    offset = (uint64_t)(tag >> 5) << 8 | src[i++];
                } else {
                    mlen = 1 + (tag >> 2);
                    const uint32_t bytes = kind == 2 ? 2 : 4;
                    for (uint32_t b = 0; b < bytes; b++) offset |= (uint64_t)src[i++] << (8 * b);
                }
                next_ip = i;
            }
            lit = __shfl_sync(kFull, lit, 0);
            lit_at = __shfl_sync(kFull, lit_at, 0);
            mlen = __shfl_sync(kFull, mlen, 0);
            offset = __shfl_sync(kFull, offset, 0);
            next_ip = __shfl_sync(kFull, next_ip, 0);
            if (op + lit + mlen > limit || (mlen && (offset == 0 || offset > op))) {
                err = 1;
                break;
            }
            for (uint64_t j = lane; j < lit; j += 32) dst[op + j] = src[lit_at + j];
            op += lit;
            __syncwarp();
            for (uint64_t done = 0; done < mlen;) {
                const uint64_t round = offset < mlen - done ? offset : mlen - done;
                for (uint64_t j = lane; j < round; j += 32) dst[op + done + j] = dst[op + done + j - offset];
                __syncwarp();
                done += round;
            }
            op += mlen;
            ip = next_ip;
        }
        if (lane == 0) status[c] = err ? -1 : (int32_t)(op == limit ? 0 : 2);
    }
}

// ------------------------------------------------------------ 23 LZ4 encode
// Greedy LZ4 block compressor, one chunk per warp: the warp stages the raw chunk
// from storage (8 B words), lane 0 compresses with a 4096-entry hash table of
// last positions (ref_media.lz4_compress is the same algorithm byte for byte).
// LZ4 block rules: the last 5 bytes are literals and no match starts in the
// last 12 bytes.
constexpr uint32_t kLz4HashBits = 12, kLz4MinMatch = 4, kLz4LastLiterals = 5, kLz4MfLimit = 12;

__device__ __forceinline__ uint32_t read32(const uint8_t* p) {
    return (uint32_t)p[0] | (uint32_t)p[1] << 8 | (uint32_t)p[2] << 16 | (uint32_t)p[3] << 24;
}

__device__ __forceinline__ uint64_t lz4_length(uint8_t* dst, uint64_t o, uint64_t extra) {
    for (; extra >= 255; extra -= 255) dst[o++] = 255;
    dst[o++] = (uint8_t)extra;
    return o;
}

template <class A>
__global__ void lz4_encode(A raw_words, const int64_t* raw_offsets, const int64_t* raw_sizes, uint32_t n_chunks,
                           uint8_t* staging, int32_t* table, uint8_t* out, uint64_t out_stride, int64_t* out_sizes) {
    const uint32_t lane = lane_id_();
    for (uint64_t c = global_warp(); c < n_chunks; c += warp_stride()) {
        const uint64_t first = (uint64_t)raw_offsets[c] / 8, n = (uint64_t)raw_sizes[c];
        uint64_t* stage_words = reinterpret_cast<uint64_t*>(staging + raw_offsets[c]);
        for (uint64_t w = lane; w < (n + 7) / 8; w += 32) stage_words[w] = raw_words[first + w];
        __syncwarp();
        if (lane == 0) {
            const uint8_t* src = staging + raw_offsets[c];
            int32_t* hash = table + c * (1u << kLz4HashBits);
            for (uint32_t h = 0; h < (1u << kLz4HashBits); h++) hash[h] = -1;
            uint8_t* dst = out + c * out_stride;
            uint64_t o = 0, anchor = 0, i = 0;
            while (n >= kLz4MfLimit && i + kLz4MfLimit < n) {
                const uint32_t seq = read32(src + i);
                const uint32_t h = (seq * 2654435761u) >> (32 - kLz4HashBits);
                const int64_t cand = hash[h];
                hash[h] = (int32_t)i;
                if (cand < 0 || i - (uint64_t)cand > 65535 || read32(src + cand) != seq) {
                    i++;
                    continue;
                }
                uint64_t len = kLz4MinMatch;
                while (i + len < n - kLz4LastLiterals && src[cand + len] == src[i + len]) len++;
                const uint64_t lit = i - anchor, ml = len - kLz4MinMatch;
                dst[o++] = (uint8_t)((lit >= 15 ? 15 : lit) << 4 | (ml >= 15 ? 15 : ml));
                if (lit >= 15) o = lz4_length(dst, o, lit - 15);
                for (uint64_t j = 0; j < lit; j++) dst[o++] = src[anchor + j];
                const uint64_t offset = i - (uint64_t)cand;
                dst[o++] = (uint8_t)(offset & 0xff), dst[o++] = (uint8_t)(offset >> 8);
                if (ml >= 15) o = lz4_length(dst, o, ml - 15);
                i += len;
                anchor = i;
            }
            const uint64_t lit = n - anchor;
            dst[o++] = (uint8_t)((lit >= 15 ? 15 : lit) << 4);
            if (lit >= 15) o = lz4_length(dst, o, lit - 15);
            for (uint64_t j = 0; j < lit; j++) dst[o++] = src[anchor + j];
            out_sizes[c] = (int64_t)o;
        }
        __syncwarp();
    }
}

// ------------------------------------------------- 24 resize / crop / normalize
// Images (n, h, w, 3) uint8 are storage-backed. DALI's linear resize: an x (width)
// pass, then a y pass over its float32 result, each sample fmaf(p1 - p0, q, p0) at
// s = fmaf(dst, scale, fmaf(scale, 0.5, -0.5)), q = s - floor(s), neighbours clamped
// to the edge; rounded half to even and saturated to uint8. Then a crop and
// fmaf(v, inv_std, shift) per channel into CHW float32 (crop_mirror_normalize).

// fmaf with one rounding from double arithmetic alone: the product of two floats is
// exact in double, the sum is rounded to odd using its TwoSum error, and rounding that
// to float is correctly rounded (Boldo and Melquiond, 2008). The simulator's fma.rn
// rounds the product first (fma_note.md), so the ports never emit fma.
__device__ __forceinline__ float fma_exact(float a, float b, float c) {
#if !BW_SIM_WORKAROUNDS
    return __fmaf_rn(a, b, c);  // main's simulator fuses fma.rn (fix/gids-sim-correctness)
#else
    const double p = __dmul_rn((double)a, (double)b), cd = (double)c;
    const double sum = __dadd_rn(p, cd);
    const double bv = __dsub_rn(sum, p);
    const double err = __dadd_rn(__dsub_rn(p, __dsub_rn(sum, bv)), __dsub_rn(cd, bv));
    long long bits = __double_as_longlong(sum);
    if (err != 0.0 && !(bits & 1)) bits += (err > 0.0) == (sum > 0.0) ? 1 : -1;
    return __double2float_rn(__longlong_as_double(bits));
#endif
}

// __float2int_rn's rounding (half to even) from floor alone
__device__ __forceinline__ float round_half_even(float v) {
    const float f = floorf(v), d = __fsub_rn(v, f);
    return d > 0.5f || (d == 0.5f && ((int)f & 1)) ? __fadd_rn(f, 1.f) : f;
}

__device__ __forceinline__ void linear_coord(uint32_t dst, float scale, float origin, uint32_t in, uint32_t& i0,
                                             uint32_t& i1, float& q) {
    const float s = fma_exact((float)dst, scale, origin), f = floorf(s);
    const int i = (int)f, last = (int)in - 1;
    q = __fsub_rn(s, f);
    i0 = (uint32_t)min(max(i, 0), last);
    i1 = (uint32_t)min(max(i + 1, 0), last);
}

// One thread per output pixel and its 3 channels: the index math divides by runtime
// sizes only, since nvcc lowers a 64-bit division by the constant 3 to mul.hi.u64,
// which the simulator does not implement (assertion in mul_impl).
template <class A>
__global__ void resize_bilinear(A images, uint32_t n_images, uint32_t h, uint32_t w, uint32_t oh, uint32_t ow,
                                uint8_t* resized) {
    const float sy = __fdiv_rn((float)h, (float)oh), sx = __fdiv_rn((float)w, (float)ow);
    const float oy = fma_exact(sy, 0.5f, -0.5f), ox = fma_exact(sx, 0.5f, -0.5f);
    const uint64_t plane = (uint64_t)oh * ow, total = n_images * plane;
    for (uint64_t t = global_thread(); t < total; t += thread_stride()) {
        const uint64_t img = t / plane, rest = t - img * plane;
        uint32_t x0, x1, y0, y1;
        float qx, qy;
        linear_coord((uint32_t)(rest % ow), sx, ox, w, x0, x1, qx);
        linear_coord((uint32_t)(rest / ow), sy, oy, h, y0, y1, qy);
        const uint64_t row0 = (img * h + y0) * w, row1 = (img * h + y1) * w;
        for (uint32_t ch = 0; ch < 3; ch++) {
            const float a0 = images[(row0 + x0) * 3 + ch], b0 = images[(row0 + x1) * 3 + ch];
            const float a1 = images[(row1 + x0) * 3 + ch], b1 = images[(row1 + x1) * 3 + ch];
            // the x pass's float32 values on source rows y0 and y1, then the y pass between them
            const float r0 = fma_exact(__fsub_rn(b0, a0), qx, a0), r1 = fma_exact(__fsub_rn(b1, a1), qx, a1);
            const float v = fma_exact(__fsub_rn(r1, r0), qy, r0);
            resized[t * 3 + ch] = (uint8_t)fminf(fmaxf(round_half_even(v), 0.f), 255.f);
        }
    }
}

__global__ void crop_normalize(const uint8_t* resized, uint32_t n_images, uint32_t oh, uint32_t ow, uint32_t crop_h,
                               uint32_t crop_w, uint32_t y0, uint32_t x0, const float* inv_std, const float* shift,
                               float* out) {
    const uint64_t plane = (uint64_t)crop_h * crop_w, total = n_images * plane;
    for (uint64_t t = global_thread(); t < total; t += thread_stride()) {
        const uint64_t img = t / plane, rest = t - img * plane;
        const uint64_t src = ((img * oh + y0 + rest / crop_w) * ow + x0 + rest % crop_w) * 3;
        for (uint32_t c = 0; c < 3; c++)
            out[(img * 3 + c) * plane + rest] = fma_exact((float)resized[src + c], inv_std[c], shift[c]);
    }
}

// ------------------------------------------------- 30 nearest linestring
// cuSpatial's point_to_segment_distance_squared (detail/utility/linestring.cuh)
// operation for operation, without fma. A thread per point (storage) scans every
// linestring (GPU memory), keeps the smallest squared distance (ties to the lower
// linestring index) and returns its square root, as pairwise_point_linestring_distance.
__device__ __forceinline__ double dot2(double ax, double ay, double bx, double by) {
    return __dadd_rn(__dmul_rn(ax, bx), __dmul_rn(ay, by));
}

__device__ __forceinline__ double segment_dist2(double cx, double cy, double ax, double ay, double bx, double by) {
    const double abx = __dsub_rn(bx, ax), aby = __dsub_rn(by, ay), acx = __dsub_rn(cx, ax), acy = __dsub_rn(cy, ay);
    const double l2 = dot2(abx, aby, abx, aby);
    if (l2 == 0.0) return dot2(acx, acy, acx, acy);
    const double r = dot2(acx, acy, abx, aby);
    if (r <= 0.0 || r >= l2) {
        const double bcx = __dsub_rn(cx, bx), bcy = __dsub_rn(cy, by);
        const double dac = dot2(acx, acy, acx, acy), dbc = dot2(bcx, bcy, bcx, bcy);
        return dac < dbc ? dac : dbc;
    }
    const double t = __ddiv_rn(r, l2);
    const double pcx = __dsub_rn(cx, __dadd_rn(ax, __dmul_rn(t, abx)));
    const double pcy = __dsub_rn(cy, __dadd_rn(ay, __dmul_rn(t, aby)));
    return dot2(pcx, pcy, pcx, pcy);
}

template <class A>
__global__ void nearest_linestring(A px, A py, uint64_t n_points, const double* lx, const double* ly,
                                   const int64_t* ls_offsets, uint32_t n_linestrings, int64_t* nearest,
                                   double* distance) {
    for (uint64_t i = global_thread(); i < n_points; i += thread_stride()) {
        const double x = px[i], y = py[i];
        double best = __longlong_as_double(0x7ff0000000000000ll);  // +inf
        int64_t best_l = -1;
        for (uint32_t l = 0; l < n_linestrings; l++) {
            double d = __longlong_as_double(0x7ff0000000000000ll);
            for (int64_t k = ls_offsets[l]; k + 1 < ls_offsets[l + 1]; k++) {
                const double s = segment_dist2(x, y, lx[k], ly[k], lx[k + 1], ly[k + 1]);
                d = s < d ? s : d;
            }
            if (d < best) best = d, best_l = l;
        }
        nearest[i] = best_l, distance[i] = __dsqrt_rn(best);
    }
}

// ----------------------------------------------------------- 30 trajectories
// derive_trajectories: points ordered by (object id, timestamp) with the stable
// radix sort of k_table on key = id << 32 | (t - t_min), then per-object offsets.
// trajectory_distances_and_speeds: segment lengths sqrt(dx^2 + dy^2) (km) summed in
// point order (cuSpatial reduces by key in its own order), meters = km * 1000,
// seconds = ms * 1 / 1000, speed = meters / seconds.
template <class A>
__global__ void trajectory_keys(A object_ids, A timestamps, uint64_t n, int64_t t_min, int64_t* keys, int64_t* perm) {
    for (uint64_t i = global_thread(); i < n; i += thread_stride())
        keys[i] = object_ids[i] << 32 | (timestamps[i] - t_min), perm[i] = (int64_t)i;
}

// offsets[s] = first sorted position whose key >> shift >= s, for s in [0, n_segments]
__global__ void segment_offsets(const int64_t* keys, uint64_t n, uint32_t shift, uint64_t n_segments,
                                int64_t* offsets) {
    for (uint64_t c = global_thread(); c <= n_segments; c += thread_stride()) {
        uint64_t lo = 0, hi = n;
        while (lo < hi) {
            const uint64_t mid = (lo + hi) >> 1;
            if (((uint64_t)keys[mid] >> shift) < c) lo = mid + 1;
            else hi = mid;
        }
        offsets[c] = (int64_t)lo;
    }
}

template <class AF, class AT>
__global__ void trajectory_stats(AF xs, AF ys, AT timestamps, const int64_t* perm, const int64_t* offsets,
                                 uint32_t n_objects, double* dist_m, double* speed) {
    for (uint64_t o = global_thread(); o < n_objects; o += thread_stride()) {
        const int64_t first = offsets[o], last = offsets[o + 1];
        double km = 0.0;
        for (int64_t j = first + 1; j < last; j++) {
            const uint64_t a = (uint64_t)perm[j - 1], b = (uint64_t)perm[j];
            const double dx = __dsub_rn(xs[b], xs[a]), dy = __dsub_rn(ys[b], ys[a]);
            km = __dadd_rn(km, __dsqrt_rn(dot2(dx, dy, dx, dy)));
        }
        const int64_t ms = last > first ? timestamps[(uint64_t)perm[last - 1]] - timestamps[(uint64_t)perm[first]] : 0;
        const double meters = __dmul_rn(km, 1000.0), seconds = __ddiv_rn(__dmul_rn(s64_to_f64(ms), 1.0), 1000.0);
        dist_m[o] = meters, speed[o] = __ddiv_rn(meters, seconds);
    }
}

// ---------------------------------------------------------------- 31 CRC32
// Reflected table CRC (zlib crc32 with poly 0xEDB88320, CRC-32C with 0x82F63B78).
// A warp per chunk: each lane the CRC of a contiguous slice, then a warp tree joins
// neighbouring slices with zlib's crc32_combine: crc(A B) = x^(8 |B|) * crc(A) ^ crc(B)
// mod P (multmodp, x2nmodp with x2n[k] = x^(2^k) mod P).
__device__ __forceinline__ uint32_t multmodp(uint32_t a, uint32_t b, uint32_t poly) {
    uint32_t m = 1u << 31, p = 0;
    for (;;) {
        if (a & m) {
            p ^= b;
            if ((a & (m - 1)) == 0) break;
        }
        m >>= 1;
        b = b & 1 ? (b >> 1) ^ poly : b >> 1;
    }
    return p;
}

__device__ __forceinline__ uint32_t x8nmodp(uint64_t n, const uint32_t* x2n, uint32_t poly) {  // x^(8 n) mod P
    uint32_t p = 1u << 31;
    for (uint32_t k = 3; n; n >>= 1, k++)
        if (n & 1) p = multmodp(x2n[k & 31], p, poly);
    return p;
}

template <class A>
__global__ void crc32_chunks(A words, const int64_t* offsets, const int64_t* sizes, uint32_t n_chunks,
                             const uint32_t* table, const uint32_t* x2n, uint32_t poly, uint32_t* crc_out) {
    const uint32_t lane = lane_id_();
    for (uint64_t c = global_warp(); c < n_chunks; c += warp_stride()) {
        const uint64_t base = (uint64_t)offsets[c], size = (uint64_t)sizes[c], slice = (size + 31) >> 5;
        const uint64_t begin = lane * slice < size ? lane * slice : size;
        const uint64_t end = begin + slice < size ? begin + slice : size;
        ByteReader<A> byte{words};
        uint32_t crc = 0xffffffffu;
        for (uint64_t i = begin; i < end; i++) crc = table[(crc ^ byte(base + i)) & 0xffu] ^ (crc >> 8);
        crc ^= 0xffffffffu;  // an empty slice has crc 0
        uint64_t len = end - begin;
        for (uint32_t s = 1; s < 32; s <<= 1) {
            const uint32_t right = __shfl_down_sync(kFull, crc, s);
            const uint64_t right_len = __shfl_down_sync(kFull, len, s);
            if ((lane & (2 * s - 1)) == 0) crc = multmodp(x8nmodp(right_len, x2n, poly), crc, poly) ^ right, len += right_len;
        }
        if (lane == 0) crc_out[c] = crc;
    }
}

}  // namespace bw
