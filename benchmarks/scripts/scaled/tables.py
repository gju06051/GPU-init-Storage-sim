"""Table cases at the scaled tiers: the fact table of scripts/prepare_inputs.py (same distributions) with more
rows, the dataframe, transform and rolling inputs of the native runners (their documented generators), CSV text
of the same values and the fixture's string rows repeated; outputs computed as the BaM kernels compute them."""
import json

import numpy as np
from numba import njit

from . import TARGET_BYTES, Out, case, chunk_rng, chunks, fit, test
from .common import BENCH, DERIVED, STEP, words_memmap

KEY_RANGE = 8192   # fact keys 0..8191, as the fixture
DIM_KEYS = 1024    # join: dimension keys 0..1023 (12.5 % of the fact rows match; the fixture's 4096 keep half)
THRESHOLD = 10     # 04 config.json: predicate < 10 keeps 10 %


def fact_columns(name, tier, salt, a, b, payload_cols, index):
    """Rows [a, b) of a fact table: keys 0..8191, predicate 0..99, payload 0..99999 (prepare_inputs.py)."""
    rng = chunk_rng(name, tier, salt, index)
    keys = rng.integers(0, KEY_RANGE, size=b - a, dtype=np.int64)
    pred = rng.integers(0, 100, size=b - a, dtype=np.int32)
    payload = rng.integers(0, 100000, size=(b - a, payload_cols), dtype=np.int64)
    return keys, pred, payload


# ------------------------------------------------------------------ 04 filter -> gather
def size_04(tier):
    # storage: 4 payload columns; GPU: predicate 4, selected (10 %) 8 + gathered 32, compaction tiles ~0
    return fit(tier, 32, gpu_per_unit=8, multiple=1024)


@case("04_cudf_filter_gather", plan=lambda tier: {"rows": size_04(tier)[0], "storage_bytes": size_04(tier)[0] * 32,
                                                     "note": size_04(tier)[1]})
def filter_gather(out: Out, tier):
    name = "04_cudf_filter_gather"
    rows, note = size_04(tier)
    with out.gen_memmap("fact_payload.npy", (rows, 4), np.int64, fortran_order=True) as payload, \
            out.gen_memmap("fact_predicate.npy", (rows,), np.int32) as pred:
        for i, (a, b) in enumerate(chunks(rows, STEP)):
            _, pred[a:b], payload[a:b] = fact_columns(name, tier, 0, a, b, 4, i)
    pred = np.load(out.gen_path("fact_predicate.npy"), mmap_mode="r")
    payload = np.load(out.gen_path("fact_payload.npy"), mmap_mode="r")
    n_sel = sum(int(np.count_nonzero(pred[a:b] < THRESHOLD)) for a, b in chunks(rows, STEP))
    pos = 0
    with out.der_memmap("expected_selected", (n_sel,), np.int64) as sel, \
            out.der_memmap("expected_columns", (n_sel, 4), np.int64) as cols:
        for a, b in chunks(rows, STEP):
            local = np.flatnonzero(pred[a:b] < THRESHOLD)
            sel[pos:pos + local.size] = local + a
            cols[pos:pos + local.size] = payload[a:b][local]
            pos += local.size
    out.lock({"oracle": "numpy nonzero(predicate < 10) in row order, payload[selected]",
              "payload_layout": "column-major (fortran_order) so the builder's payload.T is contiguous"})
    return {"rows": rows, "selected_rows": n_sel, "storage_bytes": rows * 32, "note": note}


# ------------------------------------------------------------------ 05 join -> gather
def size_05(tier):
    # storage: keys + 4 payload columns; GPU: keys 8 + match 8 per row, joined rows (1/8) x (8 + 56)
    return fit(tier, 40, gpu_per_unit=24, multiple=1024)


@case("05_cudf_join_gather", plan=lambda tier: {"rows": size_05(tier)[0], "storage_bytes": size_05(tier)[0] * 40,
                                                   "note": size_05(tier)[1]})
def join_gather(out: Out, tier):
    name = "05_cudf_join_gather"
    rows, note = size_05(tier)
    with out.gen_memmap("fact_keys.npy", (rows,), np.int64) as keys, \
            out.gen_memmap("fact_payload.npy", (rows, 4), np.int64, fortran_order=True) as payload:
        for i, (a, b) in enumerate(chunks(rows, STEP)):
            keys[a:b], _, payload[a:b] = fact_columns(name, tier, 1, a, b, 4, i)
    dim = np.arange(DIM_KEYS, dtype=np.int64)
    out.gen("dimension_keys.npy", dim)
    out.gen("dimension_values.npy", dim * 3)
    keys = np.load(out.gen_path("fact_keys.npy"), mmap_mode="r")
    payload = np.load(out.gen_path("fact_payload.npy"), mmap_mode="r")
    n_out = sum(int(np.count_nonzero(keys[a:b] < DIM_KEYS)) for a, b in chunks(rows, STEP))
    pos = 0
    with out.der_memmap("expected_columns", (n_out, 7), np.int64) as cols:
        for a, b in chunks(rows, STEP):
            local = np.flatnonzero(keys[a:b] < DIM_KEYS)
            k = keys[a:b][local]
            cols[pos:pos + local.size] = np.column_stack([local + a, k, payload[a:b][local], k * 3])
            pos += local.size
    out.lock({"oracle": "numpy inner join on the dimension keys 0..1023, ascending fact row_id",
              "columns": ["row_id", "key", "c0", "c1", "c2", "c3", "value"]})
    return {"rows": rows, "dim_rows": DIM_KEYS, "output_rows": n_out, "storage_bytes": rows * 40, "note": note}


# ------------------------------------------------------------------ 09 group-by
@njit
def _group_update(keys, values, s, c, mn, mx):
    for i in range(keys.size):
        k, v = keys[i], values[i]
        s[k] += v
        c[k] += 1
        if v < mn[k]:
            mn[k] = v
        if v > mx[k]:
            mx[k] = v


def size_09(tier):
    return fit(tier, 16, gpu_per_unit=0, multiple=1024)  # keys + one value column; 8192 group slots


@case("09_cudf_groupby_agg", plan=lambda tier: {"rows": size_09(tier)[0], "storage_bytes": size_09(tier)[0] * 16,
                                                   "note": size_09(tier)[1]})
def groupby(out: Out, tier):
    name = "09_cudf_groupby_agg"
    rows, note = size_09(tier)
    s, c = np.zeros(KEY_RANGE, np.int64), np.zeros(KEY_RANGE, np.int64)
    mn, mx = np.full(KEY_RANGE, np.iinfo(np.int64).max), np.full(KEY_RANGE, np.iinfo(np.int64).min)
    # the builder stores fact_payload[:, 0]: one column, (rows, 1), so that the column is contiguous
    with out.gen_memmap("fact_keys.npy", (rows,), np.int64) as keys, \
            out.gen_memmap("fact_payload.npy", (rows, 1), np.int64) as payload:
        for i, (a, b) in enumerate(chunks(rows, STEP)):
            k, _, p = fact_columns(name, tier, 2, a, b, 1, i)
            keys[a:b], payload[a:b] = k, p
            _group_update(k, p[:, 0], s, c, mn, mx)
    present = np.flatnonzero(c)
    out.der("expected_groups", np.column_stack([present, s[present], c[present], mn[present], mx[present]]))
    out.lock({"oracle": "per-key sum, count, min, max (int64)", "columns": ["key", "sum", "count", "min", "max"],
              "order": "ascending key"})
    return {"rows": rows, "groups": int(present.size), "storage_bytes": rows * 16, "note": note}


# ------------------------------------------------------------------ 12 sort -> gather
@njit
def _counting_scatter(keys, payload, base, cursor, out):
    """Stable counting sort by key: row base + i goes to the next slot of its key, as (row, key, payload)."""
    for i in range(keys.size):
        k = keys[i]
        p = cursor[k]
        cursor[k] = p + 1
        out[p, 0] = base + i
        out[p, 1] = k
        for c in range(payload.shape[1]):
            out[p, 2 + c] = payload[i, c]


def size_12(tier):
    # storage: keys + 4 payload columns; GPU: two key and two permutation buffers (32), the gathered rows (48),
    # the radix histogram (~1)
    return fit(tier, 40, gpu_per_unit=81, multiple=1024)


@case("12_cudf_sort", plan=lambda tier: {"rows": size_12(tier)[0], "storage_bytes": size_12(tier)[0] * 40,
                                            "note": size_12(tier)[1]})
def sort_gather(out: Out, tier):
    name = "12_cudf_sort"
    rows, note = size_12(tier)
    counts = np.zeros(KEY_RANGE, np.int64)
    with out.gen_memmap("fact_keys.npy", (rows,), np.int64) as keys, \
            out.gen_memmap("fact_payload.npy", (rows, 4), np.int64, fortran_order=True) as payload:
        for i, (a, b) in enumerate(chunks(rows, STEP)):
            k, _, p = fact_columns(name, tier, 3, a, b, 4, i)
            keys[a:b], payload[a:b] = k, p
            counts += np.bincount(k, minlength=KEY_RANGE)
    keys = np.load(out.gen_path("fact_keys.npy"), mmap_mode="r")
    payload = np.load(out.gen_path("fact_payload.npy"), mmap_mode="r")
    cursor = np.concatenate([[0], np.cumsum(counts)[:-1]]).astype(np.int64)
    with out.der_memmap("expected_columns", (rows, 6), np.int64) as cols:
        target = np.asarray(cols)
        for a, b in chunks(rows, STEP):
            _counting_scatter(np.ascontiguousarray(keys[a:b]), np.ascontiguousarray(payload[a:b]), a, cursor,
                              target)
    out.lock({"oracle": "stable sort by key (counting sort; equal to numpy lexsort((row_id, key)))",
              "columns": ["row_id", "key", "c0", "c1", "c2", "c3"]})
    return {"rows": rows, "key_bits": int(KEY_RANGE - 1).bit_length(), "storage_bytes": rows * 40, "note": note}


# ------------------------------------------------------------------ 13 strings
def strings_fixture():
    chars = np.load(DERIVED / "13_cudf_strings/chars.npy")
    offsets = np.load(DERIVED / "13_cudf_strings/offsets.npy").astype(np.int64)
    return chars, offsets


def size_13(tier):
    chars, offsets = strings_fixture()
    per_row = len(chars) / (len(offsets) - 1)
    # storage: the rows' bytes; GPU: offsets 8, contains 1, find 4, lengths 4 per row
    copies, note = fit(tier, len(chars), gpu_per_unit=int(17 * (len(offsets) - 1)) + 1)
    return copies, note, per_row


@case("13_cudf_strings", plan=lambda tier: {"copies": size_13(tier)[0],
                                               "rows": size_13(tier)[0] * 4096,
                                               "storage_bytes": size_13(tier)[0] * len(strings_fixture()[0]),
                                               "note": size_13(tier)[1]})
def strings(out: Out, tier):
    """The fixture's 4096 rows (lines of cuDF headers) repeated: the same per-row work and match rates at any
    size, and outputs that repeat with them."""
    chars, offsets = strings_fixture()
    cfg = json.loads((BENCH / "13_cudf_strings/config.json").read_text())
    copies, note, _ = size_13(tier)
    n = len(offsets) - 1
    cpat, fpat = cfg["contains_pattern"].encode(), cfg["find_pattern"].encode()
    rows = [chars[offsets[i]:offsets[i + 1]].tobytes() for i in range(n)]
    contains = np.array([cpat in r for r in rows], np.uint8)
    find = np.array([r.find(fpat) for r in rows], np.int32)
    lengths = np.array([len(r) for r in rows], np.int32)
    total = copies * len(chars)
    with words_memmap(out, "chars_words", total) as view:
        for c in range(copies):
            view[c * len(chars):(c + 1) * len(chars)] = chars
    with out.der_memmap("offsets", (copies * n + 1,), np.int64) as off:
        for c in range(copies):
            off[c * n:(c + 1) * n] = offsets[:-1] + c * len(chars)
        off[copies * n] = total
    for nm, arr in (("contains", contains), ("find", find), ("lengths", lengths)):
        with out.der_memmap(f"expected_{nm}", (copies * n,), arr.dtype) as dst:
            for c in range(copies):
                dst[c * n:(c + 1) * n] = arr
    out.lock({"oracle": "Python bytes `in`, find, len per row of the fixture, repeated",
              "rows": copies * n, "n_bytes": total, "copies_of_fixture": copies,
              "chars_words": "the rows' bytes as little-endian uint64 words, zero padded (bundle text_blob)"})
    return {"rows": copies * n, "copies": copies, "storage_bytes": total, "note": note}


# ------------------------------------------------------------------ 14 CSV decode
@njit
def _digits(v):
    n = 1 if v >= 0 else 2
    v = abs(v)
    while v >= 10:
        v //= 10
        n += 1
    return n


@njit
def _csv_lengths(cols):
    total = 0
    for r in range(cols.shape[0]):
        for c in range(cols.shape[1]):
            total += _digits(cols[r, c]) + 1  # field and its ',' or '\n'
    return total


@njit
def _csv_write(cols, buf, pos):
    for r in range(cols.shape[0]):
        for c in range(cols.shape[1]):
            v = cols[r, c]
            n = _digits(v)
            end = pos + n
            if v < 0:
                buf[pos] = 45  # '-'
                v = -v
            p = end - 1
            while True:
                buf[p] = 48 + v % 10
                v //= 10
                p -= 1
                if v == 0:
                    break
            buf[end] = 44 if c + 1 < cols.shape[1] else 10
            pos = end + 1
    return pos


HEADER = b"id,key,c0,c1\n"


def csv_rows(name, tier, a, b, index):
    """id = row, key 0..8191, c0 = payload 0..99999, c1 = payload - 50000: the fixture's columns."""
    k, _, p = fact_columns(name, tier, 4, a, b, 2, index)
    return np.column_stack([np.arange(a, b, dtype=np.int64), k, p[:, 0], p[:, 1] - 50000])


def bytes_per_row_14(tier):
    """A row is the id (about log10(rows) digits), key (~3.9), c0 (~4.9), c1 (~5.5 with its sign) and 4
    separators."""
    per_row = 24
    for _ in range(3):
        rows = TARGET_BYTES[tier] // per_row
        per_row = int(np.ceil(18.3 + np.log10(max(rows, 10))))
    return per_row


def size_14(tier):
    # GPU: newline positions 8 and 4 parsed columns 32 per row (compaction tiles ~0)
    return fit(tier, bytes_per_row_14(tier), gpu_per_unit=40, multiple=1024)


@case("14_cudf_csv_decode", plan=lambda tier: {"rows": size_14(tier)[0],
                                                  "storage_bytes": size_14(tier)[0] * bytes_per_row_14(tier),
                                                  "note": size_14(tier)[1]})
def csv_decode(out: Out, tier):
    name = "14_cudf_csv_decode"
    rows, note = size_14(tier)
    parts = chunks(rows, STEP)
    total = len(HEADER) + sum(int(_csv_lengths(csv_rows(name, tier, a, b, i))) for i, (a, b) in enumerate(parts))
    with words_memmap(out, "csv_words", total) as view, \
            out.der_memmap("expected_columns", (rows, 4), np.int64) as expected:
        view[:len(HEADER)] = np.frombuffer(HEADER, np.uint8)
        pos = len(HEADER)
        for i, (a, b) in enumerate(parts):
            cols = csv_rows(name, tier, a, b, i)
            expected[a:b] = cols
            pos = _csv_write(cols, np.asarray(view), pos)
        assert pos == total
    out.lock({"header_bytes": len(HEADER), "n_bytes": total, "n_rows": rows, "n_cols": 4,
              "columns": ["id", "key", "c0", "c1"],
              "values": "id = row, key 0..8191, c0 0..99999, c1 = -50000..49999 (the fixture's ranges)",
              "csv_words": "the CSV bytes as little-endian uint64 words, zero padded (bundle text_blob)"})
    return {"rows": rows, "storage_bytes": total, "note": note}


# ------------------------------------------------------------------ 22 dataframe query (TPC-H Q1 shape)
Q1_RANGES = ((1, 51), (90000, 10500000), (0, 11), (0, 9), (0, 3), (0, 2), (0, 2556))  # the native runner's
Q1_CUTOFF = 2400


@njit
def _q1_update(qty, price, disc, tax, rf, ls, ship, cutoff, acc):
    """k_table q1_aggregate's sums per (returnflag, linestatus); int64 arithmetic wraps as the kernel's."""
    for i in range(qty.size):
        if ship[i] <= cutoff:
            g = rf[i] * 2 + ls[i]
            dp = price[i] * (100 - disc[i])
            acc[g, 0] += qty[i]
            acc[g, 1] += price[i]
            acc[g, 2] += dp
            acc[g, 3] += dp * (100 + tax[i])
            acc[g, 4] += 1


def size_22(tier):
    return fit(tier, 56, gpu_per_unit=0, multiple=1024)  # 7 int64 columns; 6 groups of partials


@case("22_dataframe_query", plan=lambda tier: {"rows": size_22(tier)[0], "storage_bytes": size_22(tier)[0] * 56,
                                                  "note": size_22(tier)[1]})
def dataframe_query(out: Out, tier):
    name = "22_dataframe_query"
    rows, note = size_22(tier)
    acc = np.zeros((6, 5), np.int64)  # sum_qty, sum_base_price, sum_disc_price, sum_charge, count_order
    with out.der_memmap("lineitem", (rows, 7), np.int64, fortran_order=True) as li:
        for i, (a, b) in enumerate(chunks(rows, STEP)):
            rng = chunk_rng(name, tier, 0, i)
            cols = [rng.integers(lo, hi, size=b - a, dtype=np.int64) for lo, hi in Q1_RANGES]
            li[a:b] = np.column_stack(cols)
            _q1_update(*cols, Q1_CUTOFF, acc)
    out.der("expected_groups", np.array([[g // 2, g % 2, *acc[g]] for g in range(6) if acc[g, 4]], np.int64))
    names = ["l_quantity", "l_extendedprice", "l_discount", "l_tax", "l_returnflag", "l_linestatus", "l_shipdate"]
    out.lock({"lineitem_columns": names,
              "generator": {"ranges_low_high_exclusive": dict(zip(names, Q1_RANGES))},
              "layout": "lineitem.npy is [rows, 7] int64 column-major (fortran_order): the builder's .T is contiguous",
              "query": "the native runner's Q1 shape: shipdate <= 2400, groups (returnflag, linestatus)"})
    return {"rows": rows, "storage_bytes": rows * 56, "note": note}


# ------------------------------------------------------------------ 27 transform, rolling window
TS_LO, TS_HI = 1577836800, 1767225599  # 2020-01-01 .. 2025-12-31 (seconds), the native runner's range


@njit
def _rolling(vals, first, base, window, s, mn, mx, mean):
    """k_table rolling_window over rows base.. (vals holds rows first..): trailing window [max(0, i - w + 1), i]."""
    for j in range(s.size):
        i = base + j
        lo_row = max(0, i - window + 1)
        total = 0
        lo = vals[i - first]
        hi = lo
        for r in range(lo_row, i + 1):
            v = vals[r - first]
            total += v
            lo = min(lo, v)
            hi = max(hi, v)
        s[j], mn[j], mx[j] = total, lo, hi
        mean[j] = np.float64(total) / np.float64(i + 1 - lo_row)


def size_27(tier, variant):
    if variant == "transform":  # 5 columns (33 B); GPU: revenue 8, qty 8, price_f32 4, y/m/d 6
        return fit(tier, 33, gpu_per_unit=26, multiple=1024)
    return fit(tier, 8, gpu_per_unit=32, multiple=1024)  # amount; GPU: sum, min, max, mean


@case("27_cudf_transform_rolling", plan=lambda tier: {
    "transform_rows": size_27(tier, "transform")[0], "rolling_rows": size_27(tier, "rolling")[0],
    "storage_bytes": {"transform": size_27(tier, "transform")[0] * 33, "rolling": size_27(tier, "rolling")[0] * 8},
    "note": "; ".join(f"{v}: {n}" for v in ("transform", "rolling") if (n := size_27(tier, v)[1]))})
def transform_rolling(out: Out, tier):
    import ref_wave3 as r3
    name = "27_cudf_transform_rolling"
    rows_t, note_t = size_27(tier, "transform")
    rows_r, note_r = size_27(tier, "rolling")
    specs = (("price", np.float64), ("discount", np.float64), ("quantity", np.int64), ("quantity_valid", np.uint8),
             ("ship_ts", np.int64))
    refs = (("revenue", np.float64), ("qty_filled", np.int64), ("price_f32", np.float32), ("year", np.int16),
            ("month", np.int16), ("day", np.int16))
    files = [out.der_memmap(n, (rows_t,), t) for n, t in specs] + \
        [out.der_memmap(f"expected_{n}", (rows_t,), t) for n, t in refs]
    arrs = [f.__enter__() for f in files]
    try:
        for i, (a, b) in enumerate(chunks(rows_t, STEP)):
            rng = chunk_rng(name, tier, 0, i)
            price = rng.uniform(1.0, 1000.0, b - a)
            discount = rng.uniform(0.0, 0.1, b - a)
            qty = rng.integers(1, 51, b - a, dtype=np.int64)
            valid = (rng.uniform(0.0, 1.0, b - a) >= 0.05).astype(np.uint8)
            qty = np.where(valid != 0, qty, 0)  # the native export holds 0 at null rows
            ts = rng.integers(TS_LO, TS_HI, b - a, dtype=np.int64, endpoint=True)
            ref = r3.column_transform(price, discount, qty, valid, ts)
            for arr, v in zip(arrs, (price, discount, qty, valid, ts, *(ref[n] for n, _ in refs))):
                arr[a:b] = v
    finally:
        for f in files:
            f.__exit__(None, None, None)
    window = int(json.loads((BENCH / "27_cudf_transform_rolling/config.json").read_text())["window"])
    with out.der_memmap("amount", (rows_r,), np.int64) as amount:
        for i, (a, b) in enumerate(chunks(rows_r, STEP)):
            amount[a:b] = chunk_rng(name, tier, 1, i).integers(0, 1000001, b - a, dtype=np.int64)
    amount = np.load(out.der_path("amount.npy"), mmap_mode="r")
    outs = [out.der_memmap(f"expected_{n}", (rows_r,), t) for n, t in
            (("sum", np.int64), ("min", np.int64), ("max", np.int64), ("mean", np.float64))]
    s, mn, mx, mean = (f.__enter__() for f in outs)
    try:
        for a, b in chunks(rows_r, STEP):
            first = max(0, a - window + 1)
            _rolling(np.ascontiguousarray(amount[first:b]), first, a, window, np.asarray(s[a:b]),
                     np.asarray(mn[a:b]), np.asarray(mx[a:b]), np.asarray(mean[a:b]))
    finally:
        for f in outs:
            f.__exit__(None, None, None)
    out.lock({"generator": {"price": "uniform(1, 1000) float64", "discount": "uniform(0, 0.1) float64",
                            "quantity": "integers(1, 51); 0 where null (uniform < 0.05)",
                            "ship_ts": "integers(2020-01-01, 2025-12-31 23:59:59) seconds",
                            "amount": "integers(0, 1000001)"},
              "rows_transform": rows_t, "rows_rolling": rows_r, "window": window,
              "oracle": "ref_wave3.column_transform per chunk; rolling sums, min, max, mean over the trailing window"})
    note = "; ".join(f"{v}: {n}" for v, n in (("transform", note_t), ("rolling", note_r)) if n) or None
    return {"rows_transform": rows_t, "rows_rolling": rows_r,
            "storage_bytes": {"transform": rows_t * 33, "rolling": rows_r * 8}, "note": note}


# ------------------------------------------------------------------ checks against the small tier's code (tiny tier)
def _ld(root, tier, case_name, kind, name):
    return np.load(root / tier / kind / case_name / name, mmap_mode="r")


@test("04_cudf_filter_gather")
def check_04(root, tier):
    g = lambda n: _ld(root, tier, "04_cudf_filter_gather", "generated", n)  # noqa: E731
    d = lambda n: _ld(root, tier, "04_cudf_filter_gather", "derived", n + ".npy")  # noqa: E731
    pred, payload = g("fact_predicate.npy"), g("fact_payload.npy")
    sel = np.nonzero(pred < THRESHOLD)[0]
    return {"selected": np.array_equal(d("expected_selected"), sel),
            "columns": np.array_equal(d("expected_columns"), payload[sel]),
            "payload column-major": payload.flags.f_contiguous}


@test("05_cudf_join_gather")
def check_05(root, tier):
    g = lambda n: _ld(root, tier, "05_cudf_join_gather", "generated", n)  # noqa: E731
    keys, payload, dk, dv = g("fact_keys.npy"), g("fact_payload.npy"), g("dimension_keys.npy"), g("dimension_values.npy")
    lookup = dict(zip(dk.tolist(), dv.tolist()))
    rows = [[r, k, *payload[r], lookup[k]] for r, k in enumerate(keys.tolist()) if k in lookup]
    got = _ld(root, tier, "05_cudf_join_gather", "derived", "expected_columns.npy")
    return {"columns": np.array_equal(got, np.array(rows, np.int64).reshape(-1, 7))}


@test("09_cudf_groupby_agg")
def check_09(root, tier):
    g = lambda n: _ld(root, tier, "09_cudf_groupby_agg", "generated", n)  # noqa: E731
    keys, values = g("fact_keys.npy"), g("fact_payload.npy")[:, 0]
    order = np.argsort(keys, kind="stable")
    ks, vs = keys[order], values[order]
    groups = np.unique(ks)
    starts, ends = np.searchsorted(ks, groups, "left"), np.searchsorted(ks, groups, "right")
    want = np.column_stack([groups, np.add.reduceat(vs, starts), ends - starts, np.minimum.reduceat(vs, starts),
                            np.maximum.reduceat(vs, starts)]).astype(np.int64)
    return {"groups": np.array_equal(_ld(root, tier, "09_cudf_groupby_agg", "derived", "expected_groups.npy"), want)}


@test("12_cudf_sort")
def check_12(root, tier):
    g = lambda n: _ld(root, tier, "12_cudf_sort", "generated", n)  # noqa: E731
    keys, payload = g("fact_keys.npy"), g("fact_payload.npy")
    order = np.lexsort((np.arange(len(keys)), keys))
    want = np.column_stack([order, keys[order], payload[order]]).astype(np.int64)
    return {"columns": np.array_equal(_ld(root, tier, "12_cudf_sort", "derived", "expected_columns.npy"), want)}


@test("13_cudf_strings")
def check_13(root, tier):
    d = lambda n: _ld(root, tier, "13_cudf_strings", "derived", n + ".npy")  # noqa: E731
    cfg = json.loads((BENCH / "13_cudf_strings/config.json").read_text())
    cpat, fpat = cfg["contains_pattern"].encode(), cfg["find_pattern"].encode()
    offsets = d("offsets")
    text = d("chars_words").view(np.uint8)[:offsets[-1]].tobytes()
    rows = [text[offsets[i]:offsets[i + 1]] for i in range(len(offsets) - 1)]
    words = d("chars_words")
    return {"contains": np.array_equal(d("expected_contains"), np.array([cpat in r for r in rows], np.uint8)),
            "find": np.array_equal(d("expected_find"), np.array([r.find(fpat) for r in rows], np.int32)),
            "lengths": np.array_equal(d("expected_lengths"), np.array([len(r) for r in rows], np.int32)),
            "words padded": len(words) == (offsets[-1] + 7) // 8 and not words.view(np.uint8)[offsets[-1]:].any()}


@test("14_cudf_csv_decode")
def check_14(root, tier):
    meta = json.loads((root / tier / "derived/14_cudf_csv_decode/export.lock.json").read_text())
    words = _ld(root, tier, "14_cudf_csv_decode", "derived", "csv_words.npy")
    text = words.view(np.uint8)[:meta["n_bytes"]].tobytes()
    lines = text[meta["header_bytes"]:].split(b"\n")
    want = np.array([[int(f) for f in line.split(b",")] for line in lines[:-1]], np.int64)
    return {"header": text[:meta["header_bytes"]] == HEADER, "trailing newline": lines[-1] == b"",
            "columns": np.array_equal(_ld(root, tier, "14_cudf_csv_decode", "derived", "expected_columns.npy"), want)}


@test("22_dataframe_query")
def check_22(root, tier):
    d = lambda n: _ld(root, tier, "22_dataframe_query", "derived", n + ".npy")  # noqa: E731
    qty, price, disc, tax, rf, ls, ship = np.asarray(d("lineitem")).T
    keep = ship <= Q1_CUTOFF
    rows = []
    for g in range(6):
        sel = keep & (rf * 2 + ls == g)
        if sel.any():
            dp = price[sel] * (100 - disc[sel])
            rows.append([g // 2, g % 2, qty[sel].sum(), price[sel].sum(), dp.sum(), (dp * (100 + tax[sel])).sum(),
                         sel.sum()])
    return {"groups": np.array_equal(d("expected_groups"), np.array(rows, np.int64)),
            "lineitem column-major": d("lineitem").flags.f_contiguous}


@test("27_cudf_transform_rolling")
def check_27(root, tier):
    import ref_wave3 as r3
    d = lambda n: np.asarray(_ld(root, tier, "27_cudf_transform_rolling", "derived", n + ".npy"))  # noqa: E731
    ref = r3.column_transform(d("price"), d("discount"), d("quantity"), d("quantity_valid"), d("ship_ts"))
    res = {n: np.array_equal(d(f"expected_{n}"), v) for n, v in ref.items()}
    window = int(json.loads((BENCH / "27_cudf_transform_rolling/config.json").read_text())["window"])
    roll = r3.rolling(d("amount"), window)
    res.update({f"rolling {n}": np.array_equal(d(f"expected_{n}"), v) for n, v in roll.items()})
    return res
