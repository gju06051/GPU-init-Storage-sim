# 6b. Apache Spark cuDF plugin / native

Status: **PASS** (2026-10-09, A100 80GB PCIe, 2 of 3 runs PASS, A100 records [r1](../../../../gpu_emulator/docs/data/a100_20261009/native/r1/fw_spark_gpu.json) · [r2](../../../../gpu_emulator/docs/data/a100_20261009/native/r2/fw_spark_gpu.json) · [r3](../../../../gpu_emulator/docs/data/a100_20261009/native/r3/fw_spark_gpu.json)). The first run's container did not use the host PID namespace, so only the check that the JVM held a context on the pinned GPU failed (matching PIDs against nvidia-smi); outputs matched the oracle. Runs 2/3 used `--pid=host`.

- Execution: Spark 3.5.9 local[1] + plugin 26.08.1 (Java 17.0.18), driver GPU-discovery script (address 0 = pinned UUID). Write fixtures to parquet, then execute scan→filter→project and join→aggregate→sort SQL.
- GPU verification: `spark.rapids.sql.test.enabled=true` (raises an exception on CPU execs). The final plan contains only Gpu* operators such as `GpuFileGpuScan`, `GpuFilter`, `GpuBroadcastHashJoin`, `GpuHashAggregate`, and `GpuSort`; the JVM holds an 8.2 GiB context on the pinned GPU (runs 2/3).
- Oracle: pure-Python filter/join/group-by and Spark with `spark.rapids.sql.enabled=false`. Both match exactly.
- Times: collect host-wall medians 125/310 ms (including planning/JVM overhead, not kernel times).
- A100 80GB PCIe, container ([native.sh](../../../../gpu_emulator/a100/native.sh)), 3 runs. Times are the median of the 3 run medians: [A100 results](../../../../gpu_emulator/docs/a100_results_20261009.md#framework-workloads)
- Rerun: `benchmarks/.venvs/spark/bin/python benchmarks/frameworks/spark_gpu/native/run.py --gpu 0`

Run small inputs through the official API and compare against a CPU/reference oracle. Record unsupported CPU fallback as a separate status.
