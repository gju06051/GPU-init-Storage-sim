#!/usr/bin/env python3
"""05 native: libcudf inner_join index maps -> gather of fact payload (pylibcudf + cudf merge)."""
import argparse
import sys
from pathlib import Path

import numpy as np

CASE_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CASE_DIR.parent / "scripts"))
import native_common as nc  # noqa: E402

CASE = CASE_DIR.name
INPUTS = ["fact_row_ids.npy", "fact_keys.npy", "fact_payload.npy", "dimension_keys.npy", "dimension_values.npy"]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--gpu", default="0", help="nvidia-smi index or UUID")
    p.add_argument("--warmup", type=int, default=3)
    p.add_argument("--repeats", type=int, default=20)
    args = p.parse_args()
    gpu = nc.select_gpu(args.gpu)
    import cudf
    import cupy as cp
    import pandas as pd
    import pylibcudf as plc

    def host(col, dtype):
        return cp.asarray(col.data()).view(dtype)[col.offset():col.offset() + col.size()].get()

    cfg = nc.load_config(CASE_DIR)
    ph = nc.Phases()
    with ph.phase("load_inputs_host"):
        row_ids, fact_keys, payload, dim_keys, dim_values = (nc.load_input(n) for n in INPUTS)
    width = cfg["payload_columns"]
    payload_cols = [np.ascontiguousarray(payload[:, c]) for c in range(width)]
    with ph.phase("h2d"):
        fact_key_table = plc.Table([plc.Column.from_array(cp.asarray(fact_keys))])
        dim_key_table = plc.Table([plc.Column.from_array(cp.asarray(dim_keys))])
        fact_table = plc.Table([plc.Column.from_array(cp.asarray(row_ids)), plc.Column.from_array(cp.asarray(fact_keys))]
                               + [plc.Column.from_array(cp.asarray(c)) for c in payload_cols])
        dim_value_table = plc.Table([plc.Column.from_array(cp.asarray(dim_values))])
    policy = plc.copying.OutOfBoundsPolicy.DONT_CHECK

    def join():
        return plc.join.inner_join(fact_key_table, dim_key_table, plc.types.NullEquality.EQUAL)

    left_map, right_map = join()

    def gather():
        return plc.copying.gather(fact_table, left_map, policy), plc.copying.gather(dim_value_table, right_map, policy)

    fact_frame = cudf.DataFrame({"row_id": cp.asarray(row_ids), "key": cp.asarray(fact_keys),
                                 **{f"c{i}": cp.asarray(c) for i, c in enumerate(payload_cols)}})
    dim_frame = cudf.DataFrame({"key": cp.asarray(dim_keys), "value": cp.asarray(dim_values)})

    def merge():
        return fact_frame.merge(dim_frame, on="key", how="inner")

    with ph.phase("first_pipeline"):
        gather()
    timings = {"inner_join_maps": ph.repeat("inner_join_maps", join, args.warmup, args.repeats),
               "gather": ph.repeat("gather", gather, args.warmup, args.repeats),
               "cudf_merge": ph.repeat("cudf_merge", merge, args.warmup, args.repeats)}
    with ph.phase("d2h"):
        facts, values = gather()
        joined = np.stack([host(c, np.int64) for c in facts.columns()] + [host(values.columns()[0], np.int64)], axis=1)
        merged = merge().to_pandas()
        merged = merged[["row_id", "key"] + [f"c{i}" for i in range(width)] + ["value"]].to_numpy()

    canonical = lambda a: a[np.argsort(a[:, 0], kind="stable")]  # noqa: E731
    joined, merged = canonical(joined), canonical(merged)
    expected = pd.DataFrame({"row_id": row_ids, "key": fact_keys, **{f"c{i}": c for i, c in enumerate(payload_cols)}}) \
        .merge(pd.DataFrame({"key": dim_keys, "value": dim_values}), on="key", how="inner")
    expected = canonical(expected[["row_id", "key"] + [f"c{i}" for i in range(width)] + ["value"]].to_numpy())
    checks = {"join_gather_equal_pandas": bool(np.array_equal(joined, expected)),
              "cudf_merge_equal_pandas": bool(np.array_equal(merged, expected)),
              "many_to_one": bool(np.unique(dim_keys).size == dim_keys.size)}
    passed = all(checks.values())
    nc.export_derived(CASE, {"expected_output": expected},
                      meta={"source": f"{CASE} native run.py", "inputs": nc.input_hashes(INPUTS),
                            "columns": ["row_id", "key"] + [f"c{i}" for i in range(width)] + ["value"],
                            "order": "canonical: ascending fact row_id",
                            "layout": "storage holds fact keys then payload columns, column-major int64"})
    record = {
        "status": "PASS" if passed else "FAIL",
        "evidence_class": "native_framework_correctness_fixture",
        "api": "pylibcudf.join.inner_join + pylibcudf.copying.gather; cudf.DataFrame.merge",
        "config": cfg, "environment": nc.environment(gpu), "inputs": nc.input_hashes(INPUTS), "oracle": checks,
        "access": {"fact_rows": int(len(row_ids)), "dimension_rows": int(len(dim_keys)),
                   "output_rows": int(len(expected)), "match_rate": round(len(expected) / len(row_ids), 5),
                   "probe_key_bytes": int(fact_keys.nbytes),
                   "gathered_payload_bytes": int(len(expected) * width * payload.itemsize)},
        "phases_ms": ph.phases, "timing": timings,
        "outputs": {"output_sha256": nc.sha256_array(expected)},
    }
    run_dir = nc.write_record(CASE, "native", record)
    print(f"{record['status']} {CASE} join {timings['inner_join_maps']['median']} ms gather "
          f"{timings['gather']['median']} ms rows {len(expected)}; {run_dir}")
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
