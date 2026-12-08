## 6c. Dask cuDF — Distributed dataframes

Status: query operators in case 22 PASS in native/ubench/GIDS (operator ports, not the engine). The native smoke also has PASS status. Stages: [native](native/README.md) · [ubench](ubench/README.md) · [gids](gids/README.md)

| Workload | Steps | Use case | Potential GIDS access pattern |
| --- | --- | --- | --- |
| Partition dataframe / distributed aggregation / join | Process partitions on GPUs, then exchange required data | Multi-GPU data analysis | Establish a single-partition native baseline first; measure shuffle separately |

dask-cudf source: cudf/python/dask_cudf. Multi-GPU expansion is follow-up work; do not confuse GPU scheduler/communication performance with GIDS storage performance.

[Official documentation](https://docs.nvidia.com/cudf/latest/dask-cudf/). Pinned source: `upstream/dask_cuda/`; Source locations: `dask_cuda`, `examples`. Environment profile: `rapids`.

