#!/usr/bin/env python3
"""04 native: libcudf apply_boolean_mask -> gather on a numeric fact table (pylibcudf + cudf)."""
import argparse
import sys
from pathlib import Path

import numpy as np

CASE_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CASE_DIR.parent / "scripts"))
import native_common as nc  # noqa: E402

CASE = CASE_DIR.name
INPUTS = ["fact_row_ids.npy", "fact_predicate.npy", "fact_payload.npy"]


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
        row_ids, predicate, payload = (nc.load_input(n) for n in INPUTS)
    payload_cols = [np.ascontiguousarray(payload[:, c]) for c in range(cfg["payload_columns"])]
    with ph.phase("h2d"):
        d_pred = cp.asarray(predicate)
        d_rows = plc.Column.from_array(cp.asarray(row_ids))
        payload_table = plc.Table([plc.Column.from_array(cp.asarray(c)) for c in payload_cols])
    threshold = cfg["threshold"]
    mask = plc.Column.from_array(d_pred < threshold)
    policy = plc.copying.OutOfBoundsPolicy.DONT_CHECK

    def filter_ids():
        return plc.stream_compaction.apply_boolean_mask(plc.Table([d_rows]), mask).columns()[0]

    def predicate_and_filter():
        return plc.stream_compaction.apply_boolean_mask(
            plc.Table([d_rows]), plc.Column.from_array(d_pred < threshold)).columns()[0]

    selected = filter_ids()

    def gather():
        return plc.copying.gather(payload_table, selected, policy)

    def fused():
        return plc.stream_compaction.apply_boolean_mask(payload_table, mask)

    frame = cudf.DataFrame({"pred": d_pred, **{f"c{i}": cp.asarray(c) for i, c in enumerate(payload_cols)}})

    def dataframe():
        return frame[frame["pred"] < threshold][[f"c{i}" for i in range(len(payload_cols))]]

    with ph.phase("first_pipeline"):
        gather()
    timings = {
        "predicate_and_filter": ph.repeat("predicate_and_filter", predicate_and_filter, args.warmup, args.repeats),
        "gather": ph.repeat("gather", gather, args.warmup, args.repeats),
        "fused_apply_boolean_mask": ph.repeat("fused_apply_boolean_mask", fused, args.warmup, args.repeats),
        "cudf_dataframe": ph.repeat("cudf_dataframe", dataframe, args.warmup, args.repeats),
    }
    with ph.phase("d2h"):
        sel_host = host(selected, np.int64)
        gathered = np.stack([host(c, np.int64) for c in gather().columns()], axis=1)
        fused_host = np.stack([host(c, np.int64) for c in fused().columns()], axis=1)
        frame_host = dataframe().to_pandas().to_numpy()

    oracle_ids = np.nonzero(predicate < threshold)[0].astype(np.int64)
    oracle = payload[oracle_ids]
    checks = {"selected_ids_equal": bool(np.array_equal(sel_host, oracle_ids)),
              "gather_equal": bool(np.array_equal(gathered, oracle)),
              "fused_equal": bool(np.array_equal(fused_host, oracle)),
              "dataframe_equal": bool(np.array_equal(frame_host, oracle))}
    passed = all(checks.values())
    row_bytes = payload.itemsize * len(payload_cols)
    nc.export_derived(CASE, {"selected_ids": sel_host, "expected_output": gathered},
                      meta={"source": f"{CASE} native run.py", "inputs": nc.input_hashes(INPUTS),
                            "layout": "storage holds the payload columns column-major (one contiguous int64 "
                                      "column after another), the libcudf columnar layout"})
    record = {
        "status": "PASS" if passed else "FAIL",
        "evidence_class": "native_framework_correctness_fixture",
        "api": "pylibcudf.stream_compaction.apply_boolean_mask + pylibcudf.copying.gather; cudf.DataFrame mask",
        "config": cfg, "environment": nc.environment(gpu), "inputs": nc.input_hashes(INPUTS),
        "oracle": checks,
        "access": {"rows": int(len(row_ids)), "selected_rows": int(sel_host.size),
                   "selectivity": round(sel_host.size / len(row_ids), 5),
                   "useful_payload_bytes": int(sel_host.size * row_bytes),
                   "payload_bytes_total": int(len(row_ids) * row_bytes)},
        "phases_ms": ph.phases, "timing": timings,
        "outputs": {"selected_ids_sha256": nc.sha256_array(sel_host), "output_sha256": nc.sha256_array(gathered)},
    }
    run_dir = nc.write_record(CASE, "native", record)
    print(f"{record['status']} {CASE} gather median {timings['gather']['median']} ms "
          f"selected {sel_host.size}; {run_dir}")
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
