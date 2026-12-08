#!/usr/bin/env python3
"""22 engine (rapids profile): the Q1-shaped query as a Polars LazyFrame collected by pl.GPUEngine(raise_on_fail=True).

Usage: engine_polars.py <job.json from run.py> <result.json>
"""
import importlib.metadata
import json
import os
import sys
import traceback
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
import native_common as nc  # noqa: E402

ENGINE = "polars_gpu"
PACKAGES = ("polars", "polars-runtime-32", "cudf-polars-cu12", "rapidsmpf-cu12")


def query(pl, lf, cutoff):
    disc_price = pl.col("l_extendedprice") * (100 - pl.col("l_discount"))
    return (lf.filter(pl.col("l_shipdate") <= cutoff)
            .group_by("l_returnflag", "l_linestatus")
            .agg(pl.col("l_quantity").sum().alias("sum_qty"), pl.col("l_extendedprice").sum().alias("sum_base_price"),
                 disc_price.sum().alias("sum_disc_price"),
                 (disc_price * (100 + pl.col("l_tax"))).sum().alias("sum_charge"),
                 pl.len().cast(pl.Int64).alias("count_order"))  # pl.len() is UInt32
            .sort("l_returnflag", "l_linestatus"))


def load_lineitem(job):
    path = Path(job["lineitem"])
    if nc.sha256_bytes(path.read_bytes()) != job["lineitem_sha256"]:
        raise RuntimeError(f"lineitem hash mismatch: {path}")
    return np.load(path, allow_pickle=False)


def versions(names):
    out = {}
    for n in names:
        try:
            out[n] = importlib.metadata.version(n)
        except importlib.metadata.PackageNotFoundError:
            pass
    return out


def main():
    job, out_path = json.loads(Path(sys.argv[1]).read_text()), Path(sys.argv[2])
    result = {"engine": ENGINE, "status": "ERROR", "input_sha256": job["lineitem_sha256"]}
    try:
        gpu = nc.select_gpu(job["gpu"])
        import polars as pl
        from cudf_polars.utils.config import ConfigOptions

        lineitem = load_lineitem(job)
        frame = pl.DataFrame({c: np.ascontiguousarray(lineitem[:, j]) for j, c in enumerate(job["lineitem_columns"])})
        lf = query(pl, frame.lazy(), job["cutoff"])
        engine = pl.GPUEngine(raise_on_fail=True)  # an unsupported node raises instead of running on the CPU
        timing = nc.Phases().repeat(ENGINE, lambda: lf.collect(engine=engine), job["warmup"], job["repeats"])
        out = lf.collect(engine=engine)
        apps = nc._run(["nvidia-smi", "-i", gpu["uuid"], "--query-compute-apps=pid,used_memory",
                        "--format=csv,noheader"]).splitlines()
        env = nc.environment(gpu, versions(PACKAGES))
        env["POLARS_MAX_THREADS"] = os.environ.get("POLARS_MAX_THREADS")
        result.update(
            status="OK", columns=out.columns, rows=[list(r) for r in out.rows()], dtypes=[str(t) for t in out.dtypes],
            timing=timing,
            timing_scope="host wall of LazyFrame.collect(engine=GPUEngine) between device syncs: host->GPU copy of "
                         "the 7 columns, IR translation, GPU execution, result back as a host Polars frame",
            checks={"process_on_pinned_gpu": any(a.split(",")[0].strip() == str(os.getpid()) for a in apps),
                    "output_dtypes_int64": all(str(t) == "Int64" for t in out.dtypes)},
            details={"executor": ConfigOptions.from_polars_engine(engine).executor.name, "raise_on_fail": True,
                     "compute_apps_on_gpu": apps, "plan": lf.explain().splitlines()},
            environment=env)
    except Exception as exc:
        result.update(error=f"{type(exc).__name__}: {exc}"[:2000], traceback=traceback.format_exc()[-4000:])
    out_path.write_text(json.dumps(result, indent=2, default=str) + "\n")
    print(f"{result['status']} {ENGINE} median {result.get('timing', {}).get('median')} ms {result.get('error', '')}")
    return 0 if result["status"] == "OK" else 1


if __name__ == "__main__":
    sys.exit(main())
