#!/usr/bin/env python3
"""27 native: cuDF column transform (arithmetic, fillna, casts, datetime fields) and a trailing fixed-window
rolling sum/min/max/mean on seeded columns; NumPy reproduces every output exactly. Exports inputs and outputs."""
import argparse
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

CASE_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CASE_DIR.parent / "scripts"))
import native_common as nc  # noqa: E402

CASE = CASE_DIR.name
AGGS = ("sum", "min", "max", "mean")
YMD = ("year", "month", "day")
INPUTS = ("price", "discount", "quantity", "quantity_valid", "ship_ts", "amount")  # exported generated columns
PLC_TYPES = {"rolling_sum": "INT64", "rolling_min": "INT64", "rolling_max": "INT64", "rolling_mean": "FLOAT64",
             "year": "INT16", "month": "INT16", "day": "INT16"}  # libcudf output types the exports rely on
PLC_NUMPY = {"INT64": np.int64, "FLOAT64": np.float64, "INT16": np.int16}


def epoch_s(day):
    return int(datetime.fromisoformat(day).replace(tzinfo=timezone.utc).timestamp())


def generate(cfg):
    """One default_rng(seed) stream, drawn in exactly the order of generator_meta()."""
    rng, n = np.random.default_rng(cfg["seed"]), cfg["rows"]
    price = rng.uniform(1.0, 1000.0, n)
    discount = rng.uniform(0.0, 0.1, n)
    quantity = rng.integers(1, 51, n, dtype=np.int64)
    valid = ~(rng.uniform(0.0, 1.0, n) < cfg["null_fraction"])
    ship_ts = rng.integers(epoch_s(cfg["ts_start"]), epoch_s(cfg["ts_end"]) + 86399, n, dtype=np.int64,
                           endpoint=True)
    amount = rng.integers(0, 1_000_001, n, dtype=np.int64)
    return price, discount, quantity, valid, ship_ts, amount


def generator_meta(cfg):
    lo, hi = epoch_s(cfg["ts_start"]), epoch_s(cfg["ts_end"]) + 86399
    return {"rng": f"numpy.random.default_rng({cfg['seed']})", "rows": cfg["rows"], "order": [
        "price = rng.uniform(1.0, 1000.0, rows)  # float64",
        "discount = rng.uniform(0.0, 0.1, rows)  # float64",
        "quantity = rng.integers(1, 51, rows, dtype=int64)",
        f"quantity is null where rng.uniform(0.0, 1.0, rows) < {cfg['null_fraction']}",
        f"ship_ts = rng.integers({lo}, {hi}, rows, dtype=int64, endpoint=True)  # {cfg['ts_start']}T00:00:00Z .. "
        f"{cfg['ts_end']}T23:59:59Z",
        "amount = rng.integers(0, 1000001, rows, dtype=int64)  # no nulls"]}


def numpy_transform(price, discount, quantity, valid, ship_ts):
    ts = ship_ts.astype("datetime64[s]")
    year, month, day = (ts.astype(f"datetime64[{u}]") for u in "YMD")
    return {"revenue": price * (1.0 - discount), "qty_filled": np.where(valid, quantity, 0),
            "price_f32": price.astype(np.float32), "year": year.astype(np.int64) + 1970,
            "month": (month - year).astype(np.int64) + 1, "day": (day - month).astype(np.int64) + 1}


def numpy_rolling(amount, window):
    """Trailing windows rows [i - window + 1, i] clipped at row 0: prefixes for the first window - 1 rows."""
    head, full = amount[:window - 1], np.lib.stride_tricks.sliding_window_view(amount, window)
    count = np.minimum(np.arange(1, amount.size + 1), window)
    out = {"sum": np.concatenate([np.cumsum(head), full.sum(axis=1)]),
           "min": np.concatenate([np.minimum.accumulate(head), full.min(axis=1)]),
           "max": np.concatenate([np.maximum.accumulate(head), full.max(axis=1)])}
    out["mean"] = out["sum"].astype(np.float64) / count
    return out, count


def same_bits(a, b):
    """Same dtype, shape and bytes: floats compared bit for bit."""
    return a.dtype == b.dtype and a.shape == b.shape and a.tobytes() == b.tobytes()


def exact_int64(values):
    """float64 -> int64 only when every value is an integer below 2^53 (the conversion is then lossless)."""
    ints = values.astype(np.int64)
    return ints, bool(np.all(np.abs(values) < 2.0 ** 53) and same_bits(ints.astype(np.float64), values))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--gpu", default="0", help="nvidia-smi index or UUID")
    p.add_argument("--warmup", type=int, default=3)
    p.add_argument("--repeats", type=int, default=20)
    args = p.parse_args()
    gpu = nc.select_gpu(args.gpu)
    import cudf
    import cupy as cp
    import pyarrow as pa
    import pylibcudf as plc

    cfg = nc.load_config(CASE_DIR)
    w, mp = cfg["window"], cfg["min_periods"]
    price, discount, quantity, valid, ship_ts, amount = generate(cfg)
    ph = nc.Phases()
    with ph.phase("h2d"):  # quantity keeps its discarded draws under the null mask, so fillna must replace them
        g = {"price": cudf.Series(price), "discount": cudf.Series(discount),
             "quantity": cudf.Series(pa.array(quantity, mask=~valid, type=pa.int64())),
             "ship_ts": cudf.Series(ship_ts), "amount": cudf.Series(amount)}
        d_amount = cp.asarray(amount)

    def transform():
        ts = g["ship_ts"].astype("datetime64[s]")
        return {"revenue": g["price"] * (1 - g["discount"]), "qty_filled": g["quantity"].fillna(0),
                "price_f32": g["price"].astype("float32"), "year": ts.dt.year, "month": ts.dt.month,
                "day": ts.dt.day}

    def rolling(agg):
        return getattr(g["amount"].rolling(window=w, min_periods=mp, center=False), agg)()

    timing = {"transform": ph.repeat("transform", transform, args.warmup, args.repeats)}
    for a in AGGS:
        timing[f"rolling_{a}"] = ph.repeat(f"rolling_{a}", lambda a=a: rolling(a), args.warmup, args.repeats)

    def host(col, dtype):  # data buffer of a pylibcudf column as stored (null slots included)
        return cp.asarray(col.data()).view(dtype)[col.offset():col.offset() + col.size()].get()

    # libcudf level (what the Series API calls), before cuDF's pandas-style casts: rolling_window INT64
    # sum/min/max (Series.rolling -> float64) and extract_datetime_component INT16 (.dt -> int32)
    amount_col = plc.Column.from_array(d_amount)
    ts_series = g["ship_ts"].astype("datetime64[s]")  # kept alive while its column view is in use
    ts_col = ts_series.to_pylibcudf()[0]
    plc_out = {**{f"rolling_{a}": plc.rolling.rolling_window(amount_col, w, 0, mp, getattr(plc.aggregation, a)())
                  for a in AGGS},
               **{k: plc.datetime.extract_datetime_component(ts_col, getattr(plc.datetime.DatetimeComponent,
                                                                             k.upper())) for k in YMD}}
    plc_dtypes = {k: c.type().id().name for k, c in plc_out.items()}
    outputs = {**transform(), **{f"rolling_{a}": rolling(a) for a in AGGS}}
    with ph.phase("d2h"):
        got = {k: s.to_numpy(na_value=0) for k, s in outputs.items()}  # nulls (none expected) are counted below
        plc_got = {k: host(c, PLC_NUMPY[plc_dtypes[k]]) for k, c in plc_out.items() if plc_dtypes[k] in PLC_NUMPY}
        qty_isna = g["quantity"].isna().to_numpy()
        qty_stored = host(g["quantity"].to_pylibcudf()[0], np.int64)
    dtypes = {k: str(s.dtype) for k, s in outputs.items()}
    nulls = {k: int(s.null_count) for k, s in outputs.items()}

    ref = numpy_transform(price, discount, quantity, valid, ship_ts)
    roll, count = numpy_rolling(amount, w)
    ymd16 = {k: got[k].astype(np.int16) for k in YMD}
    rolling_i64 = {a: exact_int64(got[f"rolling_{a}"]) for a in ("sum", "min", "max")}
    checks = {
        "input_null_mask_equals_generated": bool(np.array_equal(qty_isna, ~valid))
        and int(g["quantity"].null_count) == int((~valid).sum()),
        "input_null_slots_hold_draws": bool(np.array_equal(qty_stored, quantity))
        and bool(np.all(quantity[~valid] > 0)),
        "outputs_have_no_nulls": not any(nulls.values()) and not any(c.null_count() for c in plc_out.values()),
        "min_periods_met_everywhere": bool(np.all(count >= mp)),
        "revenue_bitwise_equal": same_bits(got["revenue"], ref["revenue"]),
        "qty_filled_equal": dtypes["qty_filled"] == "int64" and bool(np.array_equal(got["qty_filled"],
                                                                                   ref["qty_filled"])),
        "price_f32_bitwise_equal": same_bits(got["price_f32"], ref["price_f32"]),
        **{f"{k}_equal": bool(np.array_equal(got[k].astype(np.int64), ref[k])) for k in YMD},
        "ymd_int16_lossless": all(np.array_equal(ymd16[k].astype(np.int64), got[k].astype(np.int64)) for k in YMD),
        **{f"rolling_{a}_float64_exact_int": ok for a, (_, ok) in rolling_i64.items()},
        **{f"rolling_{a}_equal": bool(np.array_equal(v, roll[a])) for a, (v, _) in rolling_i64.items()},
        "rolling_mean_bitwise_equal_sum_over_count": same_bits(got["rolling_mean"], roll["mean"]),
        "libcudf_output_types": plc_dtypes == PLC_TYPES,
        "libcudf_rolling_window_equal": plc_dtypes == PLC_TYPES
        and all(same_bits(plc_got[f"rolling_{a}"], roll[a]) for a in AGGS),
        "libcudf_datetime_extract_equal_int16_export": plc_dtypes == PLC_TYPES
        and all(same_bits(plc_got[k], ymd16[k]) for k in YMD),
    }
    passed = all(checks.values())
    status = "PASS" if passed else "FAIL"
    arrays = {"price": price, "discount": discount, "quantity": np.where(valid, quantity, 0),
              "quantity_valid": valid.astype(np.uint8), "ship_ts": ship_ts, "revenue": got["revenue"],
              "qty_filled": got["qty_filled"], "price_f32": got["price_f32"], **ymd16, "amount": amount,
              **{f"rolling_{a}": v for a, (v, _) in rolling_i64.items()}, "rolling_mean": got["rolling_mean"]}
    medians = {k: v["median"] for k, v in timing.items()}
    nc.export_derived(CASE, arrays, meta={
        "source": f"{CASE} native run.py", "status": status, "generator": generator_meta(cfg),
        "null_count": int((~valid).sum()), "window": w, "min_periods": mp, "center": False,
        "cudf_output_dtypes": {"series_api": dtypes, "libcudf": plc_dtypes},
        "export_conversions": {
            "year/month/day": f"cuDF .dt fields are {dtypes['year']} (cuDF widens the INT16 output of libcudf "
                              "extract_datetime_component for pandas); exported as int16: lossless and equal to "
                              "the libcudf INT16 output (checked)",
            "rolling_sum/min/max": f"cuDF Series.rolling casts every named aggregation to {dtypes['rolling_sum']} "
                                   "(pandas semantics); exported as int64 because every value is an integer below "
                                   "2^53 (checked); equal to the INT64 outputs of libcudf rolling_window"},
        "semantics": {
            "quantity": "0 at null rows (quantity_valid == 0); the cuDF input column held the discarded draws "
                        "(1..50) under its null mask",
            "revenue": "float64 price * (1 - discount): IEEE double subtract then multiply (two binary ops, no FMA)",
            "qty_filled": "quantity_valid ? quantity : 0",
            "price_f32": "float64 -> float32, round to nearest even",
            "year/month/day": "proleptic Gregorian UTC civil date of ship_ts (seconds since 1970-01-01T00:00:00Z) "
                              "as datetime64[s]",
            "rolling": f"trailing window rows [max(0, i - {w - 1}), i] (center=False); count = min(i + 1, {w}) >= "
                       f"min_periods {mp}, so no nulls; sum/min/max in int64; mean = float64(sum) / count "
                       "(libcudf accumulates in double: exact here since every partial sum < 2^53)"},
        "layout": "every .npy is a 1-D array of `rows` elements in row order",
        "timing_median_ms": medians, "timing_clock": "host wall time between CuPy device synchronizations"})
    record = {
        "status": status, "evidence_class": "native_framework_correctness_fixture",
        "api": "cudf.Series: price * (1 - discount), fillna(0), astype('float32'), astype('datetime64[s]') + "
               ".dt.year/.month/.day; Series.rolling(window, min_periods, center=False).sum/min/max/mean; "
               "pylibcudf rolling_window / extract_datetime_component cross-check",
        "config": cfg, "environment": nc.environment(gpu, {"pyarrow": pa.__version__}),
        "inputs": {"columns": "generated in-script (seed)", "generator": generator_meta(cfg),
                   "sha256": {k: nc.sha256_array(arrays[k]) for k in INPUTS}},
        "oracle": checks,
        "data": {"rows": cfg["rows"], "quantity_nulls": int((~valid).sum()),
                 "ship_ts_range": [int(ship_ts.min()), int(ship_ts.max())],
                 "years": sorted(set(ref["year"].tolist())), "rolling_sum_max": int(roll["sum"].max()),
                 "transform_input_bytes": int(price.nbytes + discount.nbytes + quantity.nbytes + ship_ts.nbytes),
                 "rolling_input_bytes": int(amount.nbytes)},
        "dtypes": {"series_api": dtypes, "libcudf": plc_dtypes}, "null_counts": nulls,
        "phases_ms": ph.phases, "timing": timing,
        "outputs": {k: nc.sha256_array(v) for k, v in arrays.items() if k not in INPUTS},
    }
    run_dir = nc.write_record(CASE, "native", record)
    print(f"{status} {CASE} medians {medians} dtypes {dtypes} libcudf {plc_dtypes} nulls {int((~valid).sum())} "
          f"failed {[k for k, v in checks.items() if not v]}")
    print(run_dir)
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
