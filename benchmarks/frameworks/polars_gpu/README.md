## 6a. Polars GPU — LazyFrame pipeline

Status: query operators in case 22 PASS in native/ubench/GIDS (operator ports, not the engine). The native smoke also has PASS status. Stages: [native](native/README.md) · [ubench](ubench/README.md) · [gids](gids/README.md)

| Workload | Steps | Use case | Potential GIDS access pattern |
| --- | --- | --- | --- |
| LazyFrame filter / projection / aggregation | Execute supported plan operations through the cuDF GPU engine | Table-analysis pipelines | Extract internal filter → gather or join → aggregation operations |

Pin Polars 1.42.1, supported by cudf-polars 26.8.1. Use GPUEngine(raise_on_fail=True) to fail on CPU fallback. Adapter source: cudf/python/cudf_polars.

[Official documentation](https://docs.pola.rs/user-guide/gpu-support/). Pinned source: `upstream/polars/`; Source locations: `py-polars`, `docs`. Environment profile: `rapids`.

