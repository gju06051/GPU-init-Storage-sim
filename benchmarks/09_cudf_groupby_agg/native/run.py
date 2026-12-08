#!/usr/bin/env python3
"""09 native: cuDF groupby sum/count/min/max over the fact table, checked against pandas."""
import argparse
import sys
from pathlib import Path

import numpy as np

CASE_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CASE_DIR.parent / "scripts"))
import native_common as nc  # noqa: E402

CASE = CASE_DIR.name
INPUTS = ["fact_keys.npy", "fact_payload.npy"]
AGGS = ["sum", "count", "min", "max"]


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

    cfg = nc.load_config(CASE_DIR)
    ph = nc.Phases()
    with ph.phase("load_inputs_host"):
        keys, payload = (nc.load_input(n) for n in INPUTS)
    values = np.ascontiguousarray(payload[:, 0])
    with ph.phase("h2d"):
        frame = cudf.DataFrame({"key": cp.asarray(keys), "v": cp.asarray(values)})

    def run():
        return frame.groupby("key", sort=True).agg({"v": AGGS})

    with ph.phase("first_groupby"):
        run()
    timing = ph.repeat("groupby", run, args.warmup, args.repeats)
    with ph.phase("d2h"):
        out = run().to_pandas()
    got = np.column_stack([out.index.to_numpy()] + [out[("v", a)].to_numpy() for a in AGGS]).astype(np.int64)
    ref = pd.DataFrame({"key": keys, "v": values}).groupby("key", sort=True).agg({"v": AGGS})
    expected = np.column_stack([ref.index.to_numpy()] + [ref[("v", a)].to_numpy() for a in AGGS]).astype(np.int64)
    passed = bool(np.array_equal(got, expected))
    nc.export_derived(CASE, {"expected_output": expected},
                      meta={"source": f"{CASE} native run.py", "inputs": nc.input_hashes(INPUTS),
                            "columns": ["key"] + AGGS, "order": "ascending key",
                            "layout": "storage holds the key column then the value column (int64)"})
    record = {
        "status": "PASS" if passed else "FAIL", "evidence_class": "native_framework_correctness_fixture",
        "api": "cudf.DataFrame.groupby(sort=True).agg(sum, count, min, max)", "config": cfg,
        "environment": nc.environment(gpu), "inputs": nc.input_hashes(INPUTS),
        "oracle": {"equal_to_pandas": passed},
        "access": {"rows": int(len(keys)), "groups": int(len(expected)), "scanned_bytes": int(keys.nbytes + values.nbytes)},
        "phases_ms": ph.phases, "timing": timing, "outputs": {"output_sha256": nc.sha256_array(got)},
    }
    run_dir = nc.write_record(CASE, "native", record)
    print(f"{record['status']} {CASE} groupby median {timing['median']} ms groups {len(expected)}; {run_dir}")
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
