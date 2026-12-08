## 2. cuDF / libcudf — Table processing

Status: all 9 operations in cases 04·05·09·12·13·14·27 PASS in native/ubench/GIDS. Stages: [native](native/README.md) · [ubench](ubench/README.md) · [gids](gids/README.md)

| Workload | Steps | Use case | Potential GIDS access pattern |
| --- | --- | --- | --- |
| Filter / selection | Inspect predicate columns → select matching rows | Extract data by date/price | Predicate scans and selected-row gathers |
| Column transform | Arithmetic, casts, dates, and missing-value handling | Feature creation / cleaning | Contiguous column reads/writes |
| Gather | Collect values from multiple columns by row ID | Materialize join/search result records | Irregular column-payload reads |
| Join | Compare/probe keys → connect matching rows | Combine transaction/customer tables | Hash/key probes and payload gathers |
| GroupBy aggregation | Aggregate sum/count/mean by key | Revenue per customer | Key scans and intermediate aggregate-state updates |
| Sort / rank | Sort keys or compute ranks | Price ordering / ranking analysis | Key rearrangement and payload permutation |
| Rolling window | Compute statistics over moving windows | Time-series moving averages | Reuse of overlapping ranges |
| Strings / text | Search, replace, split, regex, tokenization | Log/text cleaning | Offset and variable-length byte reads |
| File I/O | Parse, convert, and write Parquet/ORC/CSV/JSON | Analysis input / result storage | Distinguish host/storage I/O from GPU decoding/parsing |

Reuse existing BOY2-105/106 and workloads 04/05. Specify null, duplicate-key, and sort-tie semantics in the oracle. Do not treat an entire file-reading API as a GPU operation.

[Official documentation](https://docs.nvidia.com/cudf/latest/cudf/). Pinned source: `upstream/cudf/`; Source locations: `cpp/benchmarks`, `cpp/include/cudf`, `python/cudf`. Environment profile: `rapids`.

