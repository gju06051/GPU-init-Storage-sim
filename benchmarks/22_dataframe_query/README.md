# DataFrame query (TPC-H Q1-style): pandas · Polars GPU · Dask-cuDF · Spark

Status: native and emulator fixture checks PASS. Simulator timing evidence is reported separately in the [device-code calibration](../../docs/readme_calibration.md).

- Upstream source: `../upstream/cudf/` (cudf_polars·dask_cudf), `../upstream/polars/`, `../upstream/dask_cuda/`, `../upstream/spark_rapids/` (commit recorded in ../sources.lock.json)
- API: `pl.LazyFrame.collect(engine=pl.GPUEngine(raise_on_fail=True))`; `dask_cudf` + `LocalCUDACluster`; Spark SQL + `com.nvidia.spark.SQLPlugin`
- Official documentation: https://docs.pola.rs/user-guide/gpu-support/, https://docs.rapids.ai/api/dask-cuda/stable/, https://nvidia.github.io/cudf-spark/docs/supported_ops.html
- Input configuration: [config.json](config.json). 65,536 seeded integer lineitem rows (no shared fixture)

## Upstream source files

- [python/cudf_polars/cudf_polars/streaming/benchmarks/pdsh.py](../upstream/cudf/python/cudf_polars/cudf_polars/streaming/benchmarks/pdsh.py) (Polars/SQL prototypes for PDS-H q1)
- [python/cudf_polars/cudf_polars/callback.py](../upstream/cudf/python/cudf_polars/cudf_polars/callback.py) (GPUEngine entry point, raise_on_fail)
- [python/dask_cudf/dask_cudf/_expr/groupby.py](../upstream/cudf/python/dask_cudf/dask_cudf/_expr/groupby.py) (`DecomposableCudfGroupbyAgg`)
- [dask_cuda/local_cuda_cluster.py](../upstream/dask_cuda/dask_cuda/local_cuda_cluster.py)
- [sql-plugin/.../GpuAggregateExec.scala](../upstream/spark_rapids/sql-plugin/src/main/scala/com/nvidia/spark/rapids/GpuAggregateExec.scala)
- [integration_tests/src/main/python/hash_aggregate_test.py](../upstream/spark_rapids/integration_tests/src/main/python/hash_aggregate_test.py)

## Stages

1. [Native GPU](native/README.md)
2. [BaM API / ubench](ubench/README.md)
3. [Device-code simulator](../bam/README.md)

## Correctness and measurement

`l_shipdate <= 2400` → 4 sums and a count per (returnflag, linestatus) group → sort. Integer-only computation requires all three GPU engines to match pandas exactly, including sort order, for PASS. Cross-check pandas against NumPy `add.at`.

Metrics: selected rows, group count, scan bytes, query latency per engine, Dask worker/partition placement, Spark GPU plan.

## Porting scope

The port covers lineitem column scans → filter → integer sums per group (6 groups) → sort. Engine planners, schedulers, shuffles, and the JVM are excluded. TPC-H decimals, dates, and character flags are replaced with integer codes, and the 3 averages are omitted.
