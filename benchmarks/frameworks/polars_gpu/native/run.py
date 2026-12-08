#!/usr/bin/env python3
"""Polars GPU native smoke: LazyFrame filter->select and join->group_by on the fact fixture, GPU engine vs CPU engine."""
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
PACKAGES = ("polars", "polars-runtime-32", "cudf-polars-cu12", "rapidsmpf-cu12")
EXECUTORS = ("streaming", "in-memory")  # cudf-polars 26.08 default is "streaming"


def versions(names):
    out = {}
    for n in names:
        try:
            out[n] = importlib.metadata.version(n)
        except importlib.metadata.PackageNotFoundError:
            pass
    return out


def queries(pl, fact, dim):
    return {
        "filter_select": (fact.lazy().filter(pl.col("pred") < 10)
                          .select("row_id", "key", "c0", (pl.col("c2") + pl.col("c3")).alias("c23")), ["row_id"]),
        "join_group_by": (fact.lazy().join(dim.lazy(), on="key", how="inner").group_by("key")
                          .agg(pl.len().alias("n"), pl.col("c0").sum().alias("s0"), pl.col("c1").max().alias("m1"),
                               pl.col("c2").mean().alias("mean2"), pl.col("value").sum().alias("sv"))
                          .sort("key"), None),  # explicit sort: row order must match as-is
    }


def compare(got, ref, sort_by):
    """Integers exact, floats rel 1e-12; frames re-sorted only when the query has no defined order."""
    same_order = got.equals(ref)
    if sort_by:
        got, ref = got.sort(sort_by), ref.sort(sort_by)
    checks = {"schema_equal": got.schema == ref.schema, "rows_equal": got.height == ref.height}
    worst = 0.0
    if checks["rows_equal"]:
        for name in ref.columns:
            a, b = got[name].to_numpy(), ref[name].to_numpy()
            if np.issubdtype(b.dtype, np.floating):
                err = float(np.max(np.abs(a - b) / np.maximum(np.abs(b), 1e-300))) if b.size else 0.0
                worst = max(worst, err)
                checks[f"{name}_close"] = err <= 1e-12
            else:
                checks[f"{name}_equal"] = bool(np.array_equal(a, b))
    return checks, {"rows": ref.height, "same_row_order_as_cpu": same_order, "float_max_rel_err": worst}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--gpu", default="0", help="nvidia-smi index or UUID")
    p.add_argument("--warmup", type=int, default=3)
    p.add_argument("--repeats", type=int, default=20)
    args = p.parse_args()
    gpu = nc.select_gpu(args.gpu)
    import polars as pl

    ph = nc.Phases()
    with ph.phase("load_inputs_host"):
        row_ids, keys, pred, payload, dim_keys, dim_values = (nc.load_input(n) for n in INPUTS)
    fact = pl.DataFrame({"row_id": row_ids, "key": keys, "pred": pred,
                         **{f"c{i}": np.ascontiguousarray(payload[:, i]) for i in range(payload.shape[1])}})
    dim = pl.DataFrame({"key": dim_keys, "value": dim_values})
    runs = {}
    for qname, (lf, sort_by) in queries(pl, fact, dim).items():
        ref = lf.collect()  # CPU engine oracle
        for executor in EXECUTORS:
            name = f"{qname}/{executor}"
            try:
                engine = pl.GPUEngine(raise_on_fail=True, executor=executor)  # CPU fallback -> exception
                timing = ph.repeat(name, lambda: lf.collect(engine=engine), args.warmup, args.repeats)
                checks, metrics = compare(lf.collect(engine=engine), ref, sort_by)
                runs[name] = {"status": "PASS" if all(checks.values()) else "FAIL", "checks": checks,
                              "metrics": metrics, "timing": timing}
            except Exception as exc:
                runs[name] = {"status": "ERROR", "error": f"{type(exc).__name__}: {exc}",
                              "traceback": traceback.format_exc()}
    status = "PASS" if all(r["status"] == "PASS" for r in runs.values()) else "FAIL"
    operators = {"LazyFrame filter / projection / aggregation": {
        "catalog_id": "polars_gpu_01", "status": status,
        "api": "LazyFrame.collect(engine=pl.GPUEngine(raise_on_fail=True, executor=...))",
        "input": "fact fixture 65536 rows (row_id, key, pred, c0..c3 int64/int32) + dimension 4096 rows",
        "oracle": "same LazyFrame collected by the Polars CPU engine",
        "tolerance": "schema equal; integer columns exact; float mean rel <= 1e-12; filter rows compared after "
                     "sort by row_id, group_by result compared in its explicit key order",
        "queries": {q: str(lf.explain()).splitlines()[:6] for q, (lf, _) in queries(pl, fact, dim).items()},
        "runs": runs}}
    env = nc.environment(gpu)
    env["packages"].update(versions(PACKAGES))
    record = {"status": status, "evidence_class": "native_framework_correctness_smoke", "framework": FW_DIR.name,
              "environment": env, "inputs": nc.input_hashes(INPUTS), "operators": operators, "phases_ms": ph.phases,
              "timing_note": "host wall of collect() between device syncs: includes host->GPU table transfer, "
                             "IR translation, GPU execution and result transfer back to a Polars frame"}
    run_dir = nc.write_record(CASE, "native", record)
    for name, r in runs.items():
        print(f"{r['status']:5} {name:28} median {r.get('timing', {}).get('median')} ms {r.get('error', '')}")
    print(f"{status} {CASE}; {run_dir}")
    return 0 if status == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())
