// Table operators of the added workloads: sort (12), strings (13), CSV decode (14),
// the TPC-H Q1-shaped dataframe query (22), column transform and rolling window
// (27). Included by bam_workloads.cuh.
#pragma once

namespace bw {

// Byte stream over storage-backed 8-byte words, caching the last word: sequential
// readers touch storage once per 8 bytes (GIDS storage elements are scalars).
template <class A>
struct ByteReader {
    A words;
    uint64_t cached = ~0ull, word = 0;
    __device__ __forceinline__ uint32_t operator()(uint64_t i) {
        if ((i >> 3) != cached) cached = i >> 3, word = words[cached];
        return (uint32_t)(word >> ((i & 7) * 8)) & 0xffu;
    }
};

// ------------------------------------------------------------------ 12 sort
// Stable LSD radix sort, 8-bit digits: per-tile digit counts, a serial scan in
// (digit, tile) order, then one thread per tile scatters its items in order.
constexpr uint32_t kSortTile = 1024;

template <class A>
__global__ void sort_load_keys(A keys, uint64_t n, int64_t* key_out, int64_t* perm) {
    for (uint64_t i = global_thread(); i < n; i += thread_stride()) key_out[i] = keys[i], perm[i] = (int64_t)i;
}

__global__ void sort_histogram(const int64_t* keys, uint64_t n, uint32_t shift, uint32_t* hist) {
    for (uint64_t i = global_thread(); i < n; i += thread_stride())
        atomicAdd(hist + (i / kSortTile) * 256 + (((uint64_t)keys[i] >> shift) & 255u), 1u);
}

__global__ void sort_scan(uint32_t* hist, uint64_t tiles) {
    if (global_thread() != 0) return;
    uint32_t s = 0;
    for (uint32_t d = 0; d < 256; d++)
        for (uint64_t t = 0; t < tiles; t++) {
            const uint32_t c = hist[t * 256 + d];
            hist[t * 256 + d] = s;
            s += c;
        }
}

__global__ void sort_scatter(const int64_t* keys, const int64_t* perm, uint64_t n, uint32_t shift, uint32_t* hist,
                             int64_t* keys_out, int64_t* perm_out) {
    for (uint64_t t = global_thread(); t * kSortTile < n; t += thread_stride()) {
        uint32_t* next = hist + t * 256;  // this tile's running output positions
        const uint64_t end = (t + 1) * kSortTile < n ? (t + 1) * kSortTile : n;
        for (uint64_t i = t * kSortTile; i < end; i++) {
            const uint32_t pos = next[((uint64_t)keys[i] >> shift) & 255u]++;
            keys_out[pos] = keys[i];
            perm_out[pos] = perm[i];
        }
    }
}

// Output columns row_id, key, payload... in sorted order (column-major).
template <class A>
__global__ void sort_gather(A payload, uint64_t n, uint32_t n_cols, const int64_t* keys, const int64_t* perm,
                            int64_t* out) {
    const uint64_t width = n_cols + 2;
    for (uint64_t t = global_thread(); t < n * width; t += thread_stride()) {
        const uint64_t c = t / n, r = t % n;
        out[t] = c == 0 ? perm[r] : c == 1 ? keys[r] : payload[(c - 2) * n + (uint64_t)perm[r]];
    }
}

// --------------------------------------------------------------- 13 strings
// Thread per row: substring contains / first find over the row's bytes.
template <class A>
__global__ void strings_match(A chars, const int64_t* offsets, uint64_t n, const uint8_t* contains_pat,
                              uint32_t contains_len, const uint8_t* find_pat, uint32_t find_len, uint8_t* contains,
                              int32_t* find, int32_t* lengths) {
    for (uint64_t r = global_thread(); r < n; r += thread_stride()) {
        ByteReader<A> byte{chars};
        const uint64_t begin = (uint64_t)offsets[r], len = (uint64_t)offsets[r + 1] - begin;
        bool hit = false;
        int32_t first = -1;
        for (uint64_t s = 0; s + contains_len <= len && !hit; s++) {
            uint32_t j = 0;
            while (j < contains_len && byte(begin + s + j) == contains_pat[j]) j++;
            hit = j == contains_len;
        }
        for (uint64_t s = 0; s + find_len <= len && first < 0; s++) {
            uint32_t j = 0;
            while (j < find_len && byte(begin + s + j) == find_pat[j]) j++;
            if (j == find_len) first = (int32_t)s;
        }
        contains[r] = hit, find[r] = first, lengths[r] = (int32_t)len;
    }
}

// ------------------------------------------------------------- 14 CSV decode
// Rows end at '\n' after the header; ordered compaction finds them, then a
// thread per row parses its comma-separated signed integers.
template <class A>
struct NewlineFlag {
    A words;
    uint64_t header, n_bytes;
    __device__ bool operator()(uint64_t i) const {
        if (i < header || i >= n_bytes) return false;
        return ((uint64_t)words[i >> 3] >> ((i & 7) * 8) & 0xffu) == '\n';
    }
};

template <class A>
__global__ void csv_parse(A words, const int64_t* newlines, const uint64_t* n_rows, uint64_t header, uint32_t n_cols,
                          uint64_t max_rows, int64_t* out, int32_t* bad) {
    for (uint64_t r = global_thread(); r < *n_rows; r += thread_stride()) {
        ByteReader<A> byte{words};
        uint64_t i = r == 0 ? header : (uint64_t)newlines[r - 1] + 1;
        const uint64_t end = (uint64_t)newlines[r];
        for (uint32_t c = 0; c < n_cols; c++) {
            bool neg = false, digits = false;
            int64_t v = 0;
            if (i < end && byte(i) == '-') neg = true, i++;
            for (uint32_t b; i < end && (b = byte(i)) >= '0' && b <= '9'; i++) v = v * 10 + (b - '0'), digits = true;
            const uint32_t sep = i < end ? byte(i) : '\n';
            if (!digits || sep != (c + 1 < n_cols ? (uint32_t)',' : (uint32_t)'\n')) atomicAdd(bad, 1);
            out[(uint64_t)c * max_rows + r] = neg ? -v : v;
            i++;
        }
    }
}

// ---------------------------------------------------- 22 dataframe query (Q1)
// WHERE shipdate <= cutoff GROUP BY (returnflag, linestatus): sum quantity, sum
// price, sum price*(100-discount), sum price*(100-discount)*(100+tax), count.
// Integer atomics, so every engine and partitioning gives the same bits.
// Columns (column-major): quantity, price, discount, tax, returnflag, linestatus, shipdate.
constexpr uint32_t kQ1Groups = 6, kQ1Aggs = 5;

template <class A>
__global__ void q1_aggregate(A lineitem, uint64_t n_rows, uint64_t begin, uint64_t end, int64_t cutoff,
                             unsigned long long* acc) {
    for (uint64_t i = begin + global_thread(); i < end; i += thread_stride()) {
        if (lineitem[6 * n_rows + i] > cutoff) continue;
        const int64_t qty = lineitem[i], price = lineitem[n_rows + i], disc = lineitem[2 * n_rows + i];
        const int64_t tax = lineitem[3 * n_rows + i];
        const uint64_t g = (uint64_t)(lineitem[4 * n_rows + i] * 2 + lineitem[5 * n_rows + i]);
        unsigned long long* a = acc + g * kQ1Aggs;
        const int64_t disc_price = price * (100 - disc);
        atomicAdd(a + 0, (unsigned long long)qty);
        atomicAdd(a + 1, (unsigned long long)price);
        atomicAdd(a + 2, (unsigned long long)disc_price);
        atomicAdd(a + 3, (unsigned long long)(disc_price * (100 + tax)));
        atomicAdd(a + 4, 1ull);
    }
}

// Merge per-partition partials in partition order, then emit the non-empty
// groups in (returnflag, linestatus) order: row = rf, ls, 5 aggregates.
__global__ void q1_finish(const unsigned long long* partials, uint32_t n_parts, int64_t* out, uint64_t* n_out) {
    if (global_thread() != 0) return;
    uint64_t rows = 0;
    for (uint32_t g = 0; g < kQ1Groups; g++) {
        unsigned long long total[kQ1Aggs] = {0, 0, 0, 0, 0};
        for (uint32_t p = 0; p < n_parts; p++)
            for (uint32_t a = 0; a < kQ1Aggs; a++) total[a] += partials[((uint64_t)p * kQ1Groups + g) * kQ1Aggs + a];
        if (!total[4]) continue;
        int64_t* row = out + rows * (2 + kQ1Aggs);
        row[0] = g / 2, row[1] = g % 2;
        for (uint32_t a = 0; a < kQ1Aggs; a++) row[2 + a] = (int64_t)total[a];
        rows++;
    }
    *n_out = rows;
}

// ------------------------------------------- 27 column transform / rolling
// Thread per row. revenue = price * (1 - discount) in float64, the scalar
// subtraction first as cuDF evaluates it; null quantities become 0; price cast
// to float32; calendar fields of epoch seconds by Hinnant's civil_from_days in
// 32-bit unsigned arithmetic (2020-2025 fits, and the simulator lacks mul.hi.u64).
__device__ __forceinline__ void civil_from_days(uint32_t days, int16_t& year, int16_t& month, int16_t& day) {
    const uint32_t z = days + 719468u, era = z / 146097u, doe = z - era * 146097u;
    const uint32_t yoe = (doe - doe / 1460u + doe / 36524u - doe / 146096u) / 365u;
    const uint32_t doy = doe - (365u * yoe + yoe / 4u - yoe / 100u), mp = (5u * doy + 2u) / 153u;
    const uint32_t d = doy - (153u * mp + 2u) / 5u + 1u, m = mp < 10u ? mp + 3u : mp - 9u;
    year = (int16_t)(yoe + era * 400u + (m <= 2u ? 1u : 0u)), month = (int16_t)m, day = (int16_t)d;
}

template <class AF, class AI, class AB>
__global__ void column_transform(AF price, AF discount, AI quantity, AB quantity_valid, AI ship_ts, uint64_t n,
                                 double* revenue, int64_t* qty_filled, float* price_f32, int16_t* year,
                                 int16_t* month, int16_t* day) {
    for (uint64_t i = global_thread(); i < n; i += thread_stride()) {
        const double p = price[i];
        revenue[i] = __dmul_rn(p, __dsub_rn(1.0, discount[i]));
        qty_filled[i] = quantity_valid[i] != 0 ? quantity[i] : 0;
        price_f32[i] = __double2float_rn(p);
        civil_from_days((uint32_t)ship_ts[i] / 86400u, year[i], month[i], day[i]);
    }
}

// Rolling window, center = False and min_periods 1: sum, min and max of rows
// [i - window + 1, i] clipped at row 0, and mean = float64(sum) / count.
template <class A>
__global__ void rolling_window(A values, uint64_t n, uint32_t window, int64_t* sum, int64_t* mn, int64_t* mx,
                               double* mean) {
    for (uint64_t i = global_thread(); i < n; i += thread_stride()) {
        const uint64_t first = i + 1 >= window ? i + 1 - window : 0;
        int64_t s = 0, lo = LLONG_MAX, hi = LLONG_MIN;
        for (uint64_t j = first; j <= i; j++) {
            const int64_t v = values[j];
            s += v, lo = v < lo ? v : lo, hi = v > hi ? v : hi;
        }
        sum[i] = s, mn[i] = lo, mx[i] = hi;
        mean[i] = __ddiv_rn(s64_to_f64(s), (double)(uint32_t)(i - first + 1));
    }
}

}  // namespace bw
