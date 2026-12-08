#!/usr/bin/env python3
"""22 native: TPC-H Q1-shaped integer query on pandas (CPU reference), Polars GPU, Dask-cuDF (two GPUs) and
Spark + cuDF plugin. The engines run as subprocesses in their own profiles and must equal pandas exactly."""
import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

CASE_DIR = Path(__file__).resolve().parents[1]
BENCH = CASE_DIR.parent
sys.path.insert(0, str(BENCH / "scripts"))
import native_common as nc  # noqa: E402

CASE = CASE_DIR.name
# lineitem column order of the export; [low, high) of numpy Generator.integers, drawn in this order
RANGES = {"l_quantity": (1, 51), "l_extendedprice": (90000, 10500000), "l_discount": (0, 11), "l_tax": (0, 9),
          "l_returnflag": (0, 3), "l_linestatus": (0, 2), "l_shipdate": (0, 2556)}
LINEITEM = list(RANGES)
KEYS = ["l_returnflag", "l_linestatus"]
OUTPUT = KEYS + ["sum_qty", "sum_base_price", "sum_disc_price", "sum_charge", "count_order"]
SQL = ("SELECT l_returnflag, l_linestatus, SUM(l_quantity) AS sum_qty, SUM(l_extendedprice) AS sum_base_price, "
       "SUM(l_extendedprice * (100 - l_discount)) AS sum_disc_price, "
       "SUM(l_extendedprice * (100 - l_discount) * (100 + l_tax)) AS sum_charge, COUNT(*) AS count_order "
       "FROM lineitem WHERE l_shipdate <= {cutoff} GROUP BY l_returnflag, l_linestatus "
       "ORDER BY l_returnflag, l_linestatus")
RAPIDS, SPARK = BENCH / ".venvs/rapids/bin/python", BENCH / ".venvs/spark/bin/python"
ENGINES = {"polars_gpu": (RAPIDS, "engine_polars.py"), "dask_cudf": (RAPIDS, "engine_dask.py"),
           "spark_rapids": (SPARK, "engine_spark.py")}


def generate(seed, rows):
    rng = np.random.default_rng(seed)
    return np.stack([rng.integers(lo, hi, rows, dtype=np.int64) for lo, hi in RANGES.values()], axis=1)


def pandas_query(df, cutoff):
    f = df[df["l_shipdate"] <= cutoff]
    disc_price = f["l_extendedprice"] * (100 - f["l_discount"])
    f = f.assign(disc_price=disc_price, charge=disc_price * (100 + f["l_tax"]))
    g = f.groupby(KEYS, sort=True).agg(
        sum_qty=("l_quantity", "sum"), sum_base_price=("l_extendedprice", "sum"),
        sum_disc_price=("disc_price", "sum"), sum_charge=("charge", "sum"), count_order=("l_quantity", "size"))
    return g.reset_index().sort_values(KEYS)[OUTPUT]


def numpy_query(lineitem, cutoff):
    """Independent integer reference: exact int64 np.add.at per (returnflag, linestatus) group."""
    q, price, disc, tax, flag, status, ship = lineitem[lineitem[:, 6] <= cutoff].T
    groups, inverse = np.unique(np.stack([flag, status], axis=1), axis=0, return_inverse=True)
    disc_price = price * (100 - disc)
    sums = np.zeros((len(groups), 5), np.int64)
    for j, v in enumerate([q, price, disc_price, disc_price * (100 + tax), np.ones_like(q)]):
        np.add.at(sums[:, j], inverse.reshape(-1), v)
    return np.concatenate([groups, sums], axis=1)


def wait_idle(uuids, timeout_s=60):
    """Engines run one after another; let the previous one's contexts disappear first."""
    deadline = time.monotonic() + timeout_s
    while True:
        busy = {u: nc._run(["nvidia-smi", "-i", u, "--query-compute-apps=pid", "--format=csv,noheader"]) for u in uuids}
        if not any(busy.values()) or time.monotonic() > deadline:
            return {u: b for u, b in busy.items() if b}
        time.sleep(0.5)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--gpu", default="0", help="nvidia-smi index or UUID (Polars, Spark; Dask uses config dask_gpus)")
    p.add_argument("--warmup", type=int, default=3)
    p.add_argument("--repeats", type=int, default=20)
    p.add_argument("--engines", default=",".join(ENGINES), help="comma-separated subset of " + ",".join(ENGINES))
    p.add_argument("--dask-gpus", default=None,
                   help="comma-separated GPUs for Dask instead of config dask_gpus (e.g. one GPU on a shared host)")
    args = p.parse_args()
    gpu = nc.select_gpu(args.gpu)  # checks idle and pins the engines; this process itself stays off the GPU
    import pandas as pd

    cfg = nc.load_config(CASE_DIR)
    cutoff = cfg["shipdate_cutoff"]
    dask_gpus = args.dask_gpus.split(",") if args.dask_gpus else cfg["dask_gpus"]
    uuids = {gpu["uuid"]} | {nc._run(["nvidia-smi", "-i", str(i), "--query-gpu=uuid", "--format=csv,noheader"])
                             for i in dask_gpus}
    lineitem = generate(cfg["seed"], cfg["rows"])
    frame = pd.DataFrame({c: lineitem[:, j] for j, c in enumerate(LINEITEM)})
    ph = nc.Phases(sync=lambda: None)  # CPU only
    timings = {"pandas_cpu": ph.repeat("pandas_cpu", lambda: pandas_query(frame, cutoff), args.warmup, args.repeats)}
    ref = pandas_query(frame, cutoff)
    expected = ref.to_numpy().astype(np.int64)
    oracle = {"pandas_dtypes_int64": all(str(t) == "int64" for t in ref.dtypes),
              "pandas_equals_numpy_add_at": bool(np.array_equal(expected, numpy_query(lineitem, cutoff)))}
    meta = {"source": f"{CASE} native run.py", "lineitem_columns": LINEITEM, "expected_columns": OUTPUT,
            "order": "expected rows ascending (returnflag, linestatus)",
            "generator": {"rng": f"numpy.random.default_rng({cfg['seed']}).integers(low, high, {cfg['rows']}, int64), "
                                 "one column after another in lineitem order", "ranges_low_high_exclusive": RANGES},
            "query": SQL.format(cutoff=cutoff),
            "units": "extendedprice in cents, discount and tax in percent: sum_disc_price = 100 x and sum_charge = "
                     "10000 x the TPC-H values in cents",
            "layout": "lineitem.npy is row-major [rows, 7] int64 (C order); the engines read it column by column"}
    lock = nc.export_derived(CASE, {"lineitem": lineitem, "expected": expected}, meta=meta)
    job = {"case": CASE, "lineitem": str(nc.DERIVED / CASE / "lineitem.npy"),
           "lineitem_sha256": next(f["sha256"] for f in lock["files"] if f["file"] == "lineitem.npy"),
           "lineitem_columns": LINEITEM, "output_columns": OUTPUT, "cutoff": cutoff, "warmup": args.warmup,
           "repeats": args.repeats, "gpu": args.gpu, "dask_gpus": dask_gpus,
           "dask_partitions": cfg["dask_partitions"], "spark_partitions": cfg["spark_partitions"]}

    engines, logs = {}, {}
    tmp = Path(tempfile.mkdtemp(prefix="dataframe_query_"))
    env = {**os.environ, "POLARS_MAX_THREADS": "4", "PYTHONUNBUFFERED": "1"}  # keep host threads modest
    try:
        (tmp / "job.json").write_text(json.dumps(job, indent=2))
        for name in args.engines.split(","):
            python, script = ENGINES[name]
            still_busy = wait_idle(sorted(uuids))
            out = tmp / f"{name}.json"
            start = time.perf_counter()
            try:
                proc = subprocess.run([str(python), str(Path(__file__).with_name(script)), str(tmp / "job.json"),
                                       str(out)], env=env, capture_output=True, text=True, timeout=1800)
                returncode, logs[name] = proc.returncode, proc.stdout + proc.stderr
            except subprocess.TimeoutExpired as exc:
                returncode, logs[name] = None, f"TimeoutExpired: {exc}"
            res = json.loads(out.read_text()) if out.exists() else {
                "engine": name, "status": "ERROR", "error": f"no result file, exit {returncode}"}
            res.update(returncode=returncode, wall_s=round(time.perf_counter() - start, 2),
                       gpus_busy_before_start=still_busy)
            if res["status"] != "OK":
                res["log_tail"] = logs[name][-3000:]
            # exact: JSON integers only (a float result would be cast silently by NumPy), same order as pandas
            rows = res.get("rows", [])
            ints = bool(rows) and all(type(v) is int for row in rows for v in row)
            got = np.array(rows, dtype=np.int64) if ints and len({len(r) for r in rows}) == 1 else None
            res["checks"] = {**res.get("checks", {}), "columns_equal": res.get("columns") == OUTPUT,
                             "values_are_integers": ints,
                             "dtypes_int64": bool(res.get("dtypes")) and all(
                                 str(t).lower() in ("int64", "bigint") for t in res["dtypes"]),
                             "equals_pandas": got is not None and got.shape == expected.shape
                             and bool(np.array_equal(got, expected))}
            res["status"] = "PASS" if res["status"] == "OK" and all(res["checks"].values()) else (
                "FAIL" if res["status"] == "OK" else res["status"])
            engines[name] = res
            if "timing" in res:
                timings[name] = res["timing"]
            print(f"{res['status']:5} {name:13} median {res.get('timing', {}).get('median')} ms "
                  f"{res.get('error', '')[:300]}", flush=True)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)

    passed = all(oracle.values()) and len(engines) == len(ENGINES) and all(
        r["status"] == "PASS" for r in engines.values())
    dask, spark = engines.get("dask_cudf", {}), engines.get("spark_rapids", {})
    meta.update(engine_status={n: r["status"] for n, r in engines.items()},
                engine_timings_ms={n: {"median": t["median"], "min": t["min"], "max": t["max"], "unit": "ms",
                                       "warmup": t["warmup"], "repeats": t["repeats"]} for n, t in timings.items()},
                dask={k: dask.get("details", {}).get(k) for k in ("workers", "npartitions", "partition_types",
                                                                     "partitions_per_worker", "worker_gpus")},
                spark_plan_check={**{k: spark.get("checks", {}).get(k) for k in (
                    "required_gpu_execs_in_final_plan", "no_cpu_compute_execs_in_gpu_plan",
                    "jvm_holds_context_on_pinned_gpu")}, **{k: spark.get("details", {}).get(k) for k in (
                        "gpu_execs", "non_gpu_nodes", "scan_partitions")}})
    nc.export_derived(CASE, {"lineitem": lineitem, "expected": expected}, meta=meta)
    record = {
        "status": "PASS" if passed else "FAIL", "evidence_class": "native_framework_correctness_fixture",
        "api": "pandas groupby (CPU reference); polars LazyFrame.collect(engine=GPUEngine(raise_on_fail=True)); "
               "dask_cudf on LocalCUDACluster (2 GPUs); Spark SQL + com.nvidia.spark.SQLPlugin local[2]",
        "config": cfg, "environment": nc.environment(gpu), "query": SQL.format(cutoff=cutoff),
        "data": {"rows": int(len(lineitem)), "selected_rows": int((lineitem[:, 6] <= cutoff).sum()),
                 "groups": int(len(expected)), "lineitem_bytes": int(lineitem.nbytes),
                 "lineitem_sha256": job["lineitem_sha256"]},
        "oracle": {**oracle, **{f"{n}_pass": r["status"] == "PASS" for n, r in engines.items()}},
        "engines": engines, "timing": timings, "phases_ms": ph.phases,
        "outputs": {"expected_sha256": nc.sha256_array(expected), "lineitem_array_sha256": nc.sha256_array(lineitem)},
    }
    run_dir = nc.write_record(CASE, "native", record)
    for name, text in logs.items():
        (run_dir / f"{name}.log").write_text(text)
    print(f"{record['status']} {CASE} pandas {timings['pandas_cpu']['median']} ms groups {len(expected)}; {run_dir}")
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
