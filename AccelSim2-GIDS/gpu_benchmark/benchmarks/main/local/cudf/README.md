# cuDF Main Benchmark Wrappers

`run_cudf_bench.sh` runs the prepared RAPIDS cuDF workloads
(`micro --op <op>`, `tpch --query <q>`) without requiring the default system
Python to carry cuDF. It auto-detects a RAPIDS Python or uses `RAPIDS_PYTHON`
when it is set.

The main manifest replays their NVBit traces
(`gpu_benchmark/scripts/run_accelsim_trace_replay.py --benchmark <name>`, trace
paths in `../../trace_manifest.tsv`):

| Group | Benchmarks |
| --- | --- |
| cuDF microbenchmarks (64 MiB input) | `cudf_filter`, `cudf_project`, `cudf_groupby`, `cudf_sort`; `cudf_join` is in `../../manifest.optional.tsv` |
| TPC-H-style queries (128 MiB input) | `cudf_tpch_q1`, `cudf_tpch_q3`, `cudf_tpch_q6`, `cudf_tpch_q10` |

All rows use synthetic input and keep the query/operator region profiler
scoped in the underlying Python benchmark. For NVBit trace generation, use
`gpu_benchmark/scripts/run_cudf_accelsim_trace.py`.
