#!/usr/bin/env python3
"""Dask cuDF native smoke: partitioned groupby-agg, broadcast and shuffle merges on the fact fixture vs pandas."""
import argparse
import importlib.metadata
import sys
import traceback
from pathlib import Path

import numpy as np

FW_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(FW_DIR.parents[1] / "scripts"))
import native_common as nc  # noqa: E402

CASE = f"frameworks/{FW_DIR.name}"
INPUTS = ["fact_row_ids.npy", "fact_keys.npy", "fact_predicate.npy", "fact_payload.npy", "dimension_keys.npy",
          "dimension_values.npy"]
PACKAGES = ("dask", "distributed", "dask-cudf-cu12", "dask-cuda", "rapids-dask-dependency")
AGG = {"c0": "sum", "c1": "max", "pred": "count", "c2": "mean"}


def versions(names):
    out = {}
    for n in names:
        try:
            out[n] = importlib.metadata.version(n)
        except importlib.metadata.PackageNotFoundError:
            pass
    return out


def frame_checks(got, ref):
    """Same columns, same rows; integer columns exact, float columns rel <= 1e-12."""
    checks = {"columns_equal": list(got.columns) == list(ref.columns), "rows_equal": len(got) == len(ref),
              "index_equal": bool(np.array_equal(got.index.to_numpy(), ref.index.to_numpy()))}
    worst = 0.0
    if checks["columns_equal"] and checks["rows_equal"]:
        for c in ref.columns:
            a, b = got[c].to_numpy(), ref[c].to_numpy()
            if np.issubdtype(b.dtype, np.floating):
                err = float(np.max(np.abs(a - b) / np.maximum(np.abs(b), 1e-300)))
                worst = max(worst, err)
                checks[f"{c}_close"] = err <= 1e-12
            else:
                checks[f"{c}_equal"] = bool(np.array_equal(a, b))
    return checks, {"rows": len(ref), "float_max_rel_err": worst}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--gpu", default="0", help="nvidia-smi index or UUID")
    p.add_argument("--warmup", type=int, default=2)
    p.add_argument("--repeats", type=int, default=10)
    p.add_argument("--partitions", type=int, default=4)
    args = p.parse_args()
    gpu = nc.select_gpu(args.gpu)
    import cudf
    import dask
    import dask_cudf
    import pandas as pd

    dask.config.set(scheduler="synchronous")  # single process, single GPU; no LocalCUDACluster
    ph = nc.Phases()
    with ph.phase("load_inputs_host"):
        row_ids, keys, pred, payload, dim_keys, dim_values = (nc.load_input(n) for n in INPUTS)
    fact_pd = pd.DataFrame({"row_id": row_ids, "key": keys, "pred": pred,
                            **{f"c{i}": payload[:, i] for i in range(payload.shape[1])}})
    dim_pd = pd.DataFrame({"key": dim_keys, "value": dim_values})
    with ph.phase("h2d_partition"):
        fact = dask_cudf.from_cudf(cudf.from_pandas(fact_pd), npartitions=args.partitions)
        dim1 = dask_cudf.from_cudf(cudf.from_pandas(dim_pd), npartitions=1)
        dim2 = dask_cudf.from_cudf(cudf.from_pandas(dim_pd), npartitions=2)
    by_row = lambda df: df.sort_values("row_id").reset_index(drop=True)  # noqa: E731  merge order is undefined
    cases = {
        "groupby_agg": (lambda: fact.groupby("key").agg(AGG), lambda: fact_pd.groupby("key").agg(AGG),
                        lambda df: df.sort_index()),
        "merge_broadcast": (lambda: fact.merge(dim1, on="key", how="inner"),
                            lambda: fact_pd.merge(dim_pd, on="key", how="inner"), by_row),
        "merge_shuffle": (lambda: fact.merge(dim2, on="key", how="inner", broadcast=False, shuffle_method="tasks"),
                          lambda: fact_pd.merge(dim_pd, on="key", how="inner"), by_row),
        "merge_groupby": (lambda: fact.merge(dim1, on="key").groupby("key").agg({"value": "sum", "row_id": "count"}),
                          lambda: fact_pd.merge(dim_pd, on="key").groupby("key").agg({"value": "sum", "row_id": "count"}),
                          lambda df: df.sort_index()),
    }
    runs = {}
    for name, (build, oracle, canon) in cases.items():
        try:
            graph = build()
            timing = ph.repeat(name, graph.compute, args.warmup, args.repeats)
            out = graph.compute()
            checks, metrics = frame_checks(canon(out.to_pandas()), canon(oracle()))
            checks["partitions_are_cudf"] = isinstance(graph._meta, cudf.DataFrame)
            checks["result_is_cudf"] = isinstance(out, cudf.DataFrame)
            metrics["npartitions"] = int(graph.npartitions)
            runs[name] = {"status": "PASS" if all(checks.values()) else "FAIL", "checks": checks, "metrics": metrics,
                          "timing": timing}
        except Exception as exc:
            runs[name] = {"status": "ERROR", "error": f"{type(exc).__name__}: {exc}", "traceback": traceback.format_exc()}
    status = "PASS" if all(r["status"] == "PASS" for r in runs.values()) else "FAIL"
    operators = {"Partition dataframe / distributed aggregation / join": {
        "catalog_id": "dask_cudf_01", "status": status,
        "api": "dask_cudf.from_cudf -> groupby().agg / merge(broadcast | tasks shuffle) -> compute()",
        "input": f"fact fixture 65536 rows in {args.partitions} cuDF partitions; dimension 4096 rows in 1 or 2 partitions",
        "oracle": "pandas on the same host arrays",
        "tolerance": "integer columns exact; float mean rel <= 1e-12; merge rows compared after sort by row_id",
        "scheduler": "dask synchronous scheduler, single process, single GPU (no LocalCUDACluster)", "runs": runs}}
    env = nc.environment(gpu)
    env["packages"].update(versions(PACKAGES))
    record = {"status": status, "evidence_class": "native_framework_correctness_smoke", "framework": FW_DIR.name,
              "environment": env, "inputs": nc.input_hashes(INPUTS), "operators": operators, "phases_ms": ph.phases,
              "timing_note": "host wall of compute() between device syncs; includes Dask graph optimisation and "
                             "scheduling overhead, partitions already device-resident"}
    run_dir = nc.write_record(CASE, "native", record)
    for name, r in runs.items():
        print(f"{r['status']:5} {name:16} median {r.get('timing', {}).get('median')} ms {r.get('error', '')}")
    print(f"{status} {CASE}; {run_dir}")
    return 0 if status == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())
