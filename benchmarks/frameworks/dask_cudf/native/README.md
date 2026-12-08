# 6c. Dask cuDF — Distributed dataframes / native

Status: **PASS** (2026-10-09, A100 80GB PCIe, all 3 runs PASS, A100 records [r1](../../../../gpu_emulator/docs/data/a100_20261009/native/r1/fw_dask_cudf.json) · [r2](../../../../gpu_emulator/docs/data/a100_20261009/native/r2/fw_dask_cudf.json) · [r3](../../../../gpu_emulator/docs/data/a100_20261009/native/r3/fw_dask_cudf.json)).

- Execution: split the fact fixture into 4 cuDF partitions and compute groupby-agg, broadcast merge, tasks-shuffle merge, and merge→groupby. Synchronous scheduler, single GPU; this smoke does not run LocalCUDACluster or multiple GPUs (case 22 native uses LocalCUDACluster, with 1 worker on the A100).
- Oracle: pandas on the same host arrays. Require exact integer-column matches, mean rel ≤ 1e-12, and cuDF partitions/results.
- Results: all 4 have error 0. Median 21.6–78.0 ms (including Dask graph and scheduling overhead).
- A100 80GB PCIe, container ([native.sh](../../../../gpu_emulator/a100/native.sh)), 3 runs. Times are the median of the 3 run medians: [A100 results](../../../../gpu_emulator/docs/a100_results_20261009.md#framework-workloads)
- Rerun: `benchmarks/.venvs/rapids/bin/python benchmarks/frameworks/dask_cudf/native/run.py --gpu 0`

Run small inputs through the official API and compare against a CPU/reference oracle. Record unsupported CPU fallback as a separate status.
