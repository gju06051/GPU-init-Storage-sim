# 6a. Polars GPU — LazyFrame pipeline / native

Status: **PASS** (2026-10-09, A100 80GB PCIe, all 3 runs PASS, A100 records [r1](../../../../gpu_emulator/docs/data/a100_20261009/native/r1/fw_polars_gpu.json) · [r2](../../../../gpu_emulator/docs/data/a100_20261009/native/r2/fw_polars_gpu.json) · [r3](../../../../gpu_emulator/docs/data/a100_20261009/native/r3/fw_polars_gpu.json)).

- Execution: use fact (65536 rows) and dimension (4096 rows) fixtures to collect `filter→select` and `join→group_by→sort` LazyFrames with `pl.GPUEngine(raise_on_fail=True)`. Both cudf-polars executors: `streaming` (default) and `in-memory`.
- Oracle: Polars CPU engine on the same LazyFrame. Require identical schemas/integer columns and mean rel ≤ 1e-12.
- Results: error 0 in all 4 runs, no CPU fallback. Medians 22.5/5.5 ms (filter), 44.0/7.4 ms (join), including host↔GPU transfers.
- A100 80GB PCIe, container ([native.sh](../../../../gpu_emulator/a100/native.sh)), 3 runs. Times are the median of the 3 run medians: [A100 results](../../../../gpu_emulator/docs/a100_results_20261009.md#framework-workloads)
- Rerun: `benchmarks/.venvs/rapids/bin/python benchmarks/frameworks/polars_gpu/native/run.py --gpu 0`

Run small inputs through the official API and compare against a CPU/reference oracle. Record unsupported CPU fallback as a separate status.
