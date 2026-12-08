# Native GPU baseline

**2026-10-09, A100 80GB PCIe: 2 of 3 runs PASS** — A100 records [r1](../../../gpu_emulator/docs/data/a100_20261009/native/r1/22_dataframe_query.json) · [r2](../../../gpu_emulator/docs/data/a100_20261009/native/r2/22_dataframe_query.json) · [r3](../../../gpu_emulator/docs/data/a100_20261009/native/r3/22_dataframe_query.json), runner [run.py](run.py)

API: pandas (CPU reference) / Polars 1.42.1 `GPUEngine(raise_on_fail=True)` / `dask_cudf` + `LocalCUDACluster` / Spark 3.5.9 + cuDF plugin 26.08.1. The orchestrator runs in `benchmarks/.venv`; engine subprocesses run in `.venvs/rapids` ([Polars](engine_polars.py), [Dask](engine_dask.py)) and `.venvs/spark` ([Spark](engine_spark.py), Java 17).

- r1 FAIL: all three engines matched pandas, but the container did not use the host PID namespace, so only the check that the process held a context on the pinned GPU failed (matching PIDs against nvidia-smi). r2/r3 PASS with `--pid=host`.
- Input: seed 20261001, integer lineitem 65,536 rows × 7 columns (3.5 MiB); 61,585 rows satisfy `l_shipdate <= 2400`, 6 groups
- Oracle: all three GPU engines match pandas exactly, including sort order and int64 types; pandas matches NumPy `add.at`. Spark also matches its CPU path with the plugin disabled
- Polars: `streaming` executor (default), no CPU fallback, process holds a context on the pinned GPU
- Dask: `--dask-gpus 0` gives 1 worker (1 GPU); all 8 cuDF partitions reside on that worker; per-partition groupby → tree reduce. count_order is `count` on the non-null `l_quantity` column
- Spark: `local[2]`, 4 parquet files → 4 scan partitions, 4 shuffle partitions. `spark.rapids.sql.test.enabled` prohibits CPU execs; the final plan contains only Gpu* operators such as `GpuFileGpuScan`, `GpuFilter`, `GpuHashAggregate`, and `GpuSort`; the JVM uses the pinned GPU
- Times: pandas 12.0 ms, Polars GPU 47.0 ms, Dask-cuDF 502 ms, Spark 375 ms
- BaM-stage inputs: lineitem int64 [65536, 7], expected int64 output [6, 7] (`data/derived/22_dataframe_query/`). Column order is recorded in export.lock.json.

Times are medians across 3 A100 runs. Each run reports the median of 20 measurements after 3 warmups. Scope varies by engine: Polars includes host→GPU copies and result return; Dask includes graph optimization and scheduling (partitions are persisted beforehand); Spark includes SQL planning, parquet scans, and JVM overhead. These are not kernel times. Engine logs are under `results/22_dataframe_query/native/<run>/`.

On the A100, [native.sh](../../../gpu_emulator/a100/native.sh) executed this command for each runner inside the container. Omitting `--dask-gpus` uses `dask_gpus` from `config.json`.

```bash
benchmarks/.venv/bin/python benchmarks/22_dataframe_query/native/run.py --gpu 0 --dask-gpus 0
```
