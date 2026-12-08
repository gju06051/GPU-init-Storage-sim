## 6b. Apache Spark cuDF plugin

Status: query operators in case 22 PASS in native/ubench/GIDS (operator ports, not the engine). The native smoke also has PASS status. Stages: [native](native/README.md) · [ubench](ubench/README.md) · [gids](gids/README.md)

| Workload | Steps | Use case | Potential GIDS access pattern |
| --- | --- | --- | --- |
| Filter / projection / join / aggregation / sort / scan | Replace supported Spark plan nodes with GPU operations | Distributed SQL / ETL | Extract representative operator groups into separate CUDA/BaM workloads |

Current name: NVIDIA cuDF plugin for Apache Spark (formerly RAPIDS Accelerator). Spark 3.5.9 + Scala 2.12 + plugin 26.08.1 CUDA12 + Java17. Verify GPU plans with explain. Separate CPU fallback, host I/O, and shuffle from GPU kernel time. Do not directly port the whole JVM execution to GIDS.

[Official documentation](https://nvidia.github.io/cudf-spark/docs/supported_ops.html). Pinned source: `upstream/spark_rapids/`; Source locations: `sql-plugin`, `integration_tests`, `docs`. Environment profile: `spark`.

