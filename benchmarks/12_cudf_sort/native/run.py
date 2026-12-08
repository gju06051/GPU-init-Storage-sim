#!/usr/bin/env python3
"""12 native: libcudf stable_sorted_order on the key column -> gather of the fact table; cudf sort_values."""
import argparse
import sys
from pathlib import Path

import numpy as np

CASE_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CASE_DIR.parent / "scripts"))
import native_common as nc  # noqa: E402

CASE = CASE_DIR.name
INPUTS = ["fact_row_ids.npy", "fact_keys.npy", "fact_payload.npy"]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--gpu", default="0", help="nvidia-smi index or UUID")
    p.add_argument("--warmup", type=int, default=3)
    p.add_argument("--repeats", type=int, default=20)
    args = p.parse_args()
    gpu = nc.select_gpu(args.gpu)
    import cudf
    import cupy as cp
    import pylibcudf as plc

    def host(col, dtype):
        return cp.asarray(col.data()).view(dtype)[col.offset():col.offset() + col.size()].get()

    cfg = nc.load_config(CASE_DIR)
    ph = nc.Phases()
    with ph.phase("load_inputs_host"):
        row_ids, keys, payload = (nc.load_input(n) for n in INPUTS)
    width = cfg["payload_columns"]
    names = ["row_id", "key"] + [f"c{i}" for i in range(width)]
    columns = [row_ids, keys] + [np.ascontiguousarray(payload[:, c]) for c in range(width)]
    with ph.phase("h2d"):
        d_cols = [cp.asarray(c) for c in columns]
        table = plc.Table([plc.Column.from_array(c) for c in d_cols])
        key_table = plc.Table([table.columns()[1]])
    order, nulls = [plc.types.Order.ASCENDING], [plc.types.NullOrder.AFTER]
    policy = plc.copying.OutOfBoundsPolicy.DONT_CHECK

    def sorted_order():  # stable: equal keys keep their input (= row_id) order
        return plc.sorting.stable_sorted_order(key_table, order, nulls)

    perm = sorted_order()

    def gather():
        return plc.copying.gather(table, perm, policy)

    frame = cudf.DataFrame(dict(zip(names, d_cols)))

    def sort_values():
        return frame.sort_values(cfg["sort_keys"])

    with ph.phase("first_pipeline"):
        gather()
    timings = {"stable_sorted_order": ph.repeat("stable_sorted_order", sorted_order, args.warmup, args.repeats),
               "gather": ph.repeat("gather", gather, args.warmup, args.repeats),
               "cudf_sort_values": ph.repeat("cudf_sort_values", sort_values, args.warmup, args.repeats)}
    with ph.phase("d2h"):
        perm_host = host(perm, np.int32).astype(np.int64)  # size_type (int32) row indices
        gathered = np.stack([host(c, np.int64) for c in gather().columns()], axis=1)
        frame_out = sort_values().to_pandas()
    frame_rows = frame_out[names].to_numpy()

    oracle_perm = np.lexsort((row_ids, keys))  # last key is primary: (key, row_id)
    expected = np.stack(columns, axis=1)[oracle_perm]
    checks = {"row_id_increasing": bool(np.all(np.diff(row_ids) > 0)),  # makes key-only stable == (key, row_id)
              "numpy_stable_argsort_equals_lexsort": bool(np.array_equal(np.argsort(keys, kind="stable"),
                                                                         oracle_perm)),
              "stable_sorted_order_equals_lexsort": bool(np.array_equal(perm_host, oracle_perm)),
              "gather_equal_lexsort": bool(np.array_equal(gathered, expected)),
              "sort_values_equal_lexsort": bool(np.array_equal(frame_rows, expected)),
              "sort_values_index_equals_permutation": bool(np.array_equal(frame_out.index.to_numpy(), oracle_perm))}
    passed = all(checks.values())
    _, counts = np.unique(keys, return_counts=True)
    nc.export_derived(CASE, {"expected_output": expected},
                      meta={"source": f"{CASE} native run.py", "inputs": nc.input_hashes(INPUTS), "columns": names,
                            "order": "ascending key, ties by ascending row_id (= stable sort by key alone)",
                            "layout": "storage holds the six int64 columns column-major (row_id, key, c0..c3), the "
                                      "libcudf columnar layout; the sort reads the key column and permutes all six"})
    record = {
        "status": "PASS" if passed else "FAIL", "evidence_class": "native_framework_correctness_fixture",
        "api": "pylibcudf.sorting.stable_sorted_order(ASCENDING, nulls AFTER) + pylibcudf.copying.gather; "
               "cudf.DataFrame.sort_values([key, row_id])",
        "config": cfg, "environment": nc.environment(gpu), "inputs": nc.input_hashes(INPUTS), "oracle": checks,
        "access": {"rows": int(len(keys)), "distinct_keys": int(counts.size),
                   "rows_with_duplicate_key": int(counts[counts > 1].sum()), "max_rows_per_key": int(counts.max()),
                   "key_bytes_scanned": int(keys.nbytes), "permuted_bytes": int(expected.nbytes),
                   "permutation_dtype": "int32 (cudf size_type)"},
        "phases_ms": ph.phases, "timing": timings,
        "outputs": {"permutation_sha256": nc.sha256_array(perm_host), "output_sha256": nc.sha256_array(expected)},
    }
    run_dir = nc.write_record(CASE, "native", record)
    print(f"{record['status']} {CASE} sorted_order {timings['stable_sorted_order']['median']} ms gather "
          f"{timings['gather']['median']} ms sort_values {timings['cudf_sort_values']['median']} ms; {run_dir}")
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
