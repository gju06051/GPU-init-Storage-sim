#!/usr/bin/env python3
"""22 engine (rapids profile): the Q1-shaped query on Dask-cuDF partitions across a two-GPU LocalCUDACluster.

Usage: engine_dask.py <job.json from run.py> <result.json>
"""
import contextlib
import importlib.metadata
import io
import json
import os
import shutil
import sys
import tempfile
import traceback
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
import native_common as nc  # noqa: E402

ENGINE = "dask_cudf"
PACKAGES = ("dask", "distributed", "dask-cudf-cu12", "dask-cuda", "rapids-dask-dependency")
KEYS = ["l_returnflag", "l_linestatus"]
# count of the non-null l_quantity == COUNT(*) (no nulls); "count" stays on dask_cudf's cuDF groupby path
# (DecomposableCudfGroupbyAgg), "size" falls back to the generic one (~2x slower here, same result)
AGG = {"l_quantity": ["sum", "count"], "l_extendedprice": ["sum"], "disc_price": ["sum"], "charge": ["sum"]}
NAMES = {("l_quantity", "sum"): "sum_qty", ("l_quantity", "count"): "count_order",
         ("l_extendedprice", "sum"): "sum_base_price", ("disc_price", "sum"): "sum_disc_price",
         ("charge", "sum"): "sum_charge"}  # dask-cudf has no named aggregation


def query(df, cutoff, output):
    f = df[df["l_shipdate"] <= cutoff]
    disc_price = f["l_extendedprice"] * (100 - f["l_discount"])
    f = f.assign(disc_price=disc_price, charge=disc_price * (100 + f["l_tax"]))
    g = f.groupby(KEYS).agg(AGG)  # partial aggregation per partition, then a tree reduction
    g.columns = [NAMES[c] for c in g.columns]
    return g.reset_index().sort_values(KEYS)[output]


def load_lineitem(job):
    path = Path(job["lineitem"])
    if nc.sha256_bytes(path.read_bytes()) != job["lineitem_sha256"]:
        raise RuntimeError(f"lineitem hash mismatch: {path}")
    return np.load(path, allow_pickle=False)


def compute_apps(uuid):
    return nc._run(["nvidia-smi", "-i", uuid, "--query-compute-apps=pid,used_memory",
                    "--format=csv,noheader"]).splitlines()


def type_name(part):
    return f"{type(part).__module__}.{type(part).__qualname__}"


def first_visible_gpu():
    return os.environ["CUDA_VISIBLE_DEVICES"].split(",")[0]


def main():
    job, out_path = json.loads(Path(sys.argv[1]).read_text()), Path(sys.argv[2])
    result = {"engine": ENGINE, "status": "ERROR", "input_sha256": job["lineitem_sha256"]}
    tmp = Path(tempfile.mkdtemp(prefix="dask_cudf_q1_"))
    try:
        uuids = [nc._run(["nvidia-smi", "-i", str(i), "--query-gpu=uuid", "--format=csv,noheader"])
                 for i in job["dask_gpus"]]
        busy = {u: compute_apps(u) for u in uuids if compute_apps(u)}
        if busy:
            raise RuntimeError(f"Dask GPUs not idle: {busy}")
        gpu = nc.select_gpu(job["dask_gpus"][0])  # the client (driver) process lives on the first GPU
        import cudf
        import dask
        import dask_cudf
        import pandas as pd
        from dask_cuda import LocalCUDACluster
        from distributed import Client, wait

        lineitem = load_lineitem(job)
        pdf = pd.DataFrame({c: lineitem[:, j] for j, c in enumerate(job["lineitem_columns"])})
        with LocalCUDACluster(CUDA_VISIBLE_DEVICES=",".join(uuids), n_workers=len(uuids), threads_per_worker=1,
                              protocol="tcp", scheduler_port=0, dashboard_address=None,
                              local_directory=str(tmp)) as cluster, Client(cluster) as client:
            workers = sorted(client.scheduler_info()["workers"])
            ddf = dask_cudf.from_cudf(cudf.from_pandas(pdf), npartitions=job["dask_partitions"]).persist()
            wait(ddf)
            part_types = dask.compute(*[dask.delayed(type_name)(d) for d in ddf.to_delayed()])
            per_worker = Counter(addr for holders in client.who_has(ddf).values() for addr in holders)
            worker_gpu, worker_pid = client.run(first_visible_gpu), client.run(os.getpid)
            graph = query(ddf, job["cutoff"], job["output_columns"])
            # compute() returns only after every task finished and the result reached the client: no device sync
            timing = nc.Phases(sync=lambda: None).repeat(ENGINE, graph.compute, job["warmup"], job["repeats"])
            out = graph.compute()
            apps = {u: compute_apps(u) for u in uuids}
            plan = io.StringIO()
            with contextlib.redirect_stdout(plan):
                graph.optimize().pprint()
            rows = out.to_pandas()
            on_gpu = {w: any(a.split(",")[0].strip() == str(worker_pid[w]) for a in apps[worker_gpu[w]])
                      for w in workers}
            nulls = int(ddf.isna().sum().sum().compute())
            result.update(
                status="OK", columns=list(rows.columns), rows=rows.to_numpy().tolist(),
                dtypes=[str(t) for t in rows.dtypes], timing=timing,
                timing_scope="host wall of compute() on the distributed client: graph optimisation, scheduling, "
                             "filter + partial groupby on every partition (both GPUs), tree reduction, sort, result "
                             "to the client; partitions persisted on the workers beforehand",
                checks={"workers_equal_gpus": len(workers) == len(uuids),
                        "workers_on_requested_gpus": sorted(worker_gpu.values()) == sorted(uuids),
                        "worker_processes_on_their_gpus": all(on_gpu.values()),
                        "npartitions_equal_config": ddf.npartitions == job["dask_partitions"],
                        "partitions_are_cudf": isinstance(ddf._meta, cudf.DataFrame) and all(
                            t == "cudf.core.dataframe.DataFrame" for t in part_types),
                        "partitions_on_every_worker": all(per_worker[w] > 0 for w in workers),
                        "result_is_cudf": isinstance(out, cudf.DataFrame),
                        "no_nulls_so_count_is_count_star": nulls == 0},
                details={"workers": len(workers), "npartitions": ddf.npartitions,
                         "partition_types": sorted(set(part_types)),
                         "partitions_per_worker": {w: per_worker[w] for w in workers},
                         "worker_gpus": worker_gpu, "worker_pids": worker_pid, "compute_apps": apps,
                         "client_gpu": gpu["uuid"], "plan": [line[:160] for line in plan.getvalue().splitlines()]},
                environment=nc.environment(gpu, {n: importlib.metadata.version(n) for n in PACKAGES}))
    except Exception as exc:
        result.update(error=f"{type(exc).__name__}: {exc}"[:2000], traceback=traceback.format_exc()[-4000:])
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    out_path.write_text(json.dumps(result, indent=2, default=str) + "\n")
    print(f"{result['status']} {ENGINE} median {result.get('timing', {}).get('median')} ms {result.get('error', '')}")
    return 0 if result["status"] == "OK" else 1


if __name__ == "__main__":
    sys.exit(main())
