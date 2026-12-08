# Benchmark candidates for GIDS: research intake, not implementation

Reviewed: **2026-09-14**, against simulator commit `e9b1ab2`.
Status: **research only — no benchmark imported, dataset acquired, or run launched**.
This status describes the survey pass. The later
paired experiment preparation adds two local
numeric operator fixtures and bounded native-GPU/simulator checks; it does not
import or validate all candidate systems.
The attached datacenter-storage survey is a set of leads, not an instruction to
install software, operate devices, or adopt its ranking. This document is a
supplement to the [canonical plan](../AccelSim2-GIDS/GIDS_PROJECT_PLAN.md), not a
Stage-1 exit, a new calibration manifest, or a promotion to Stage 2/3.

## Recommendation

Prioritize **GNN feature gathering, graph traversal, and static SSD ANN search**.
Use **RocksDB maintenance as an independently attributed SSD contender**.
Keep a streaming/column-scan control to test when GPU-initiated fine-grained I/O
does *not* help. Storage traffic volume alone is not a sufficient selection rule.
These priorities are our project-specific judgment, not upstream benchmark claims.

The follow-up [data analytics/cuDF survey](data_analytics_cudf_survey.md) expands
analytics beyond scan controls: selective materialization, join-result payload
gather, groupby, PDS-H/PDS-DS and encoded-file comparisons. It identifies existing
local cuDF trace preparation and six proposed full experiments. Bounded
DA01/DA02-derived operator checks now live in the separate paired-preparation
follow-up; they do not validate those full experiments.

The useful research question is whether GPU computation determines subsequent
storage reads, how many requests it can overlap, and when control/HBM/PCIe
replaces the SSD as the limiting resource. A CPU database issuing large amounts
of I/O does not automatically exercise that path.

| Priority | Candidate/material | Best use in GIDS | Important boundary |
| --- | --- | --- | --- |
| P0 | Original GIDS + IGB/IGBH | Sampled feature rows, batch reuse and heterogeneous offsets | A feature-gather slice is not full GNN training |
| P0 | Graphalytics | Real/synthetic graphs, algorithm definitions and reference outputs | New CUDA algorithms and dataset conversion are needed |
| P0 | Graph500 generator/validators | Controlled traversal scaling at fixed memory capacity | MPI reference and official scoring are not GPU execution |
| P0 research; implementation gated | GustANN **BaM-ANN** + DiskANN | Dependent ANN reads, recall/latency, useful-byte/page amplification | Default GustANN and CPU DiskANN are not GIDS; code-reuse terms need review |
| P1 | RocksDB MixGraph/tracers | Foreground GIDS versus flush/compaction interference | Logical KV operations and file calls are not NVMe commands |
| P1 | SNB read operators; TAOBench/LinkBench distributions | Multi-hop reads, fanout, range length and hot/cold skew | Extracted read-only operators are not full transactional benchmarks |
| P0 analytics slices; P1/P2 integration | libcudf gather/mask/join/groupby; NDS-H/PDS-H/PDS-DS | Selective columns and resident-dimension/storage-fact queries | Existing resident GPU benchmarks and host-issued I/O need explicit GIDS adaptation |
| P1 control; P2 integration | ClickBench/TPC-DS selected operators | Scan/filter/gather/aggregation contrast | SQL execution, decoding and spill must not disappear from claims |
| P1 methodology; P2 integration | MLPerf Storage training/VectorDB | Dataset-sizing discipline, arrivals, quality and latency metrics | Storage-system results do not directly calibrate GPU request generation |
| P2/P3 | KV-cache spill, checkpointing, Iceberg/Kafka/Ceph/Warp | Later write, lifetime, QoS and background-traffic studies | Require write/durability and/or host/network/OS modeling |

P0 means highest-value material to inspect next, **not ready-to-run code**.
The [machine-readable candidate catalog](data/gids_benchmark_candidates_20260914.json)
records roles, source links, blockers and intake requirements. It is not consumed
by an experiment runner.

## 1. Start with material already close to this simulator

The [original GIDS implementation](https://github.com/jeongminpark417/GIDS)
provides GNN dataloader examples for IGB, OGB and MAG, page-striped SSD features,
heterogeneous type offsets and reuse-oriented CPU buffering. That is a closer
semantic match than a generic database workload. Its evaluation includes actual
sampling/training integration; borrowing only a fetch kernel must be labeled
accordingly. The [IGB repository](https://github.com/IllinoisGraphBenchmark/IGB-Datasets)
offers multiple sizes, real/synthetic feature choices and graph loaders. Preserve
the chosen data kind, dimensions, sampling seed/fanout and ID mapping; do not
substitute generated features without disclosing it.

Proposed first slice: GPU feature gather driven by a reproducible sampled-node
sequence, followed by a native aggregation/compute consumer. Storage holds
immutable feature rows; HBM holds sampled IDs, graph offsets as budgeted, batch
outputs, model state and the software cache. Row width, page packing, batch
deduplication, prefetch lead and cross-batch reuse become independent hypotheses.
A recorded ID stream supports a gather study; it does not reproduce feedback
from a different online sampler or the entire training critical path.

Local starting points are already present:

| Local source | Reuse opportunity | Current status |
| --- | --- | --- |
| [`gids_bam_api_workloads.cu`](../AccelSim2-GIDS/gpu_benchmark/benchmarks/prepare/src/gids_bam_api_workloads.cu) | Explicit per-array allocation, CPU oracles and byte ledger | BFS/CC share a full-pull kernel; graphs are generated and cache-fitting |
| [`gids_graph_embedding_proxy.cu`](../AccelSim2-GIDS/gpu_benchmark/benchmarks/prepare/src/gids_graph_embedding_proxy.cu) | Embedding gather and several dynamic/compact frontier mechanisms | Uses the legacy TSV allocation helper; not yet a typed-API benchmark |
| [Vendored BaM benchmarks](../third_party/bam/benchmarks/) | BFS/CC/SSSP/PageRank access and algorithm structure | Hardware/raw-device programs, not integrated executable simulator tests |
| [graphBIG sources](../AccelSim2-GIDS/gpu_benchmark/suites/graphBIG/gpu_bench/) | More distinct CUDA graph algorithms | Source availability does not establish current runtime compatibility |

Prefer reviewing/migrating these narrow kernels over importing another complete
framework. The existing 70-row audit is not a
performance validation of these future algorithms.

## 2. Graphalytics and Graph500: data, correctness and actual scaling

Graphalytics defines BFS, PageRank, weakly connected components, CDLP, LCC and
SSSP. It publishes datasets and reference outputs, making it valuable for
replacing same-kernel BFS/CC proxies with genuinely different algorithms.
The dataset page warns that some data/reference outputs were corrected in 2023;
Parquet variants were added in 2026. Select individual datasets and matching
reference versions, not the entire roughly 350 GB compressed collection.
[Algorithms](https://ldbcouncil.org/benchmarks/graphalytics/algorithms/),
[datasets](https://ldbcouncil.org/benchmarks/graphalytics/datasets/).

A proposed ladder is small official validation graphs, one real graph such as
cit-Patents, then a size chosen from measured converted footprints. Friendster
is useful but its name or compressed size alone does not prove HBM overflow.
Freeze directedness, duplicate/self-loop policy, weights, isolated vertices,
ID compaction and CSR/CSC layout. Use the specified equivalence/tolerance rules
and precision for each algorithm rather than one generic checksum. Load,
processing and makespan are distinct; demand SSD reads remain inside the GPU
algorithm's measured interval. [Graphalytics specification](https://ldbcouncil.org/ldbc_graphalytics_docs/graphalytics_spec.pdf).

Graph500 contributes a scalable seeded generator, BFS/SSSP validation and
per-root traversal measurement. Its reference is MPI-based. Official rules
include 64 searches and restrictions on carrying information between searches;
a smaller simulated root set is a **Graph500-derived subset**, not an official
Graph500 result. [Specification](https://graph500.org/?page_id=12),
[reference implementation](https://github.com/graph500/graph500).

Proposed placement: immutable neighbors/weights in storage; frontier,
visited/parent/distance/rank buffers and outputs in HBM. Row offsets default
to HBM, then become a separate placement ablation if useful. Do not keep a
second complete native copy of storage arrays merely to satisfy the oracle.
Host-side functional reference data must be distinguished from simulated HBM.

## 3. ANN: the strongest new adjacent workload

DiskANN's SSD workflow provides vector/query/ground-truth formats, exact truth
generation, search effort/beamwidth controls, recall, latency and I/Os per query.
Its current `main` and legacy C++ `cpp_main` are different code lines; select
and pin one deliberately. The CPU SSD executable is a comparison reference,
not a GPU-initiated workload. [Repository](https://github.com/microsoft/DiskANN),
[SSD workflow](https://github.com/microsoft/DiskANN/blob/cpp_main/workflows/SSD_index.md).

**GustANN is especially relevant because it exposes an actual BaM variant.**
The author guide documents `GUSTANN_USE_BAM`, SSD count and GPU cache controls.
Its default CPU-assisted path must remain distinct from the BaM-ANN variant.
The guide also includes raw-device data copying and privileged setup: none of
those operations is authorized by this survey. No top-level license declaration
was established in the inspected repository; resolve code-reuse terms before
copying implementation code. [BaM backend](https://github.com/thustorage/GustANN/blob/main/bam.md),
[author repository](https://github.com/thustorage/GustANN).

The GustANN paper's comparison with BaM-ANN is useful precisely because it does
not assume GPU-initiated I/O always wins: selective CPU-side transfers and
whole-page GPU transfers have different PCIe costs. Its SSD/PCIe and transfer
amplification analysis can motivate hypotheses, but its reported speedups must
not become fitted SSD constants. [Author paper](https://minhui-xie.github.io/papers/sigmod26-GustANN.pdf).

Proposed read-only search mapping: graph adjacency/full vectors in storage;
queries, PQ/codebooks as explicitly budgeted, visited/candidate queues, top-k
outputs and cache in HBM. Freeze index build parameters and index hash as well
as vectors, queries, distance metric, `k`, search effort and recall policy.
Measure nodes expanded, dependent rounds, unique pages, SSD I/Os/query,
useful/physical bytes and query latency. Compare identical quality settings,
then separately plot the recall/performance frontier. Updates, deletes and
index construction are different, write-requiring workloads.

## 4. Social serving: borrow distributions, not aggregate IOPS

TAOBench supplies transaction/application/read-heavy request configurations and
host-side database adapters. It is distinct from DCPerf's similarly named
`tao_bench`. Borrow fanout, payload, operation and tenancy distributions for a
GPU batched-read hypothesis; do not present its transaction throughput as SSD
IOPS. Removing updates creates a derived workload, not an equivalent run.
[TAOBench](https://github.com/audreyccheng/taobench),
[architecture](https://taobench.org/docs/overview/taobench_architecture),
[DCPerf variant](https://github.com/facebookresearch/DCPerf/tree/main/packages/tao_bench).

LinkBench is archived but remains useful for degree/access-popularity and
hot/cold/range-length relationships. Its source workload reflects database
traffic downstream of application caching: applying it as an uncached complete
foreground stream would change the interpretation.
[Repository](https://github.com/facebookarchive/linkbench),
[original characterization](https://engineering.fb.com/2013/04/01/core-infra/linkbench-a-database-benchmark-for-the-social-graph/).

LDBC SNB provides correlated graph/query data and references for multi-hop
traversal, filtering, joins and aggregation. Interactive includes updates; BI
also includes insert/delete maintenance. A GPU read-only snapshot/operator
extraction omits transactions and maintenance and is not a full SNB score.
Pin Interactive/BI and version independently.
[Interactive](https://ldbcouncil.org/benchmarks/snb/interactive/),
[BI](https://ldbcouncil.org/benchmarks/snb/bi/).

Proposed storage arrays are immutable adjacency and large property/object
payloads; query descriptors, indexes, temporary frontiers/hash tables and
outputs remain native. Batched serving also needs arrivals, per-query
dependencies, failures and tail latency—not just one average kernel duration.

## 5. RocksDB: background competition and trace discipline

MixGraph offers locality, value sizes, operation mixtures, range lengths and
time-varying load. The frequently quoted 50M keys, 420M operations and 85/14/1
Get/Put/Seek mixture are one example, not its universal definition.
[Workload/trace documentation](https://github.com/facebook/rocksdb/wiki/RocksDB-Trace%2C-Replay%2C-Analyzer%2C-and-Workload-Generation).
Likewise, the 33× write amplification is a level-layout tuning example, not a
constant to insert into an SSD scheduler.
[Versioned tuning example](https://github.com/facebook/rocksdb/wiki/RocksDB-Tuning-Guide/08c21350932d015b4a93df9ca2fcefa80552b7a0).

| Material | Useful observation | Not equivalent to |
| --- | --- | --- |
| MixGraph/YCSB/query trace | Logical operations, keys and arrivals | Physical SSD commands |
| Block-cache trace | Locality, block classes, cache outcomes | Cache-miss-only block I/O |
| RocksDB I/O trace | File-system wrapper calls, offsets/sizes/latencies where present | LBA mapping, controller service or automatic compaction-origin tagging |
| Block/NVMe trace | Requests at that instrumented boundary | GPU instruction dependencies |

The official I/O tracer wraps RocksDB filesystem APIs; even direct I/O settings
do not turn logical operations into a one-to-one NVMe stream. Missing size or
origin metadata must stay unknown, not become fabricated 4 KiB commands.
[I/O tracer](https://github.com/facebook/rocksdb/wiki/IO-Tracer-and-Parser),
[cache tools](https://github.com/facebook/rocksdb/wiki/Block-cache-analysis-and-simulation-tools).

Proposed first study: one fixed GIDS workload plus measured or explicitly
synthetic external flush/compaction traffic. RocksDB documents I/O throttling
to protect online queries, giving a concrete throttled/unthrottled comparison.
Keep background progress as well as foreground slowdown/tail latency.
[RocksDB I/O controls](https://github.com/facebook/rocksdb/wiki/IO).

External CPU-origin requests must not manufacture GPU warps, metadata atomics
or GIDS CQ polling. Add producer/tenant identity separately from existing
`gpu_control`, `gpu_replay`, `ssd_dma`, `device_control` traffic roles;
`device_control` is not a generic bucket for unrelated maintenance. Share only
the declared SSD/controller queues and physical links. Calibrate mixed R/W
service before making interference-accuracy claims. The backend already has
R/W parameters and legacy writeback paths, but the **typed API remains read-only**;
its `upload()` is not a persistent write or WAL/durability implementation.

## 6. Analytics and AI-storage controls

For the expanded cuDF operator/query source inventory, local reuse audit,
allocation contracts and six experiment specifications, see
[Data analytics and cuDF candidates](data_analytics_cudf_survey.md).
Analytics is not restricted to the scan/streaming controls below.

ClickBench provides production-derived anonymized data and 43 constructed SQL
queries, not a captured production query trace. It distinguishes genuinely
cold from partially cached runs. Borrow data distributions, selected
scan/filter/aggregation semantics and correctness references; a CUDA operator
slice is not its complete client/server score.
[ClickBench methodology](https://github.com/ClickHouse/ClickBench#overview).

TPC-DS supplies decision-support queries, generated data and maintenance rules.
Begin, if justified, with a labeled read-only scan/join/aggregation subset;
sorting/spill, updates, decoding and compression require additional execution
and write support. Full Spark/TPC-DS is a poor first simulator import.
[TPC-DS specification](https://www.tpc.org/tpc_documents_current_versions/pdf/tpc-ds_v2.9.0.pdf).

A streaming scan is an important **negative/control case**: amortized large
transfers may benefit more from host-issued batching than fine-grained demand
access. cuDF/KvikIO supplies a relevant real GPU I/O comparison, but its documented
cuFile/POSIX paths are not proof of GPU-thread-generated requests. Record the
actual path and fallbacks before comparison.
[cuDF I/O](https://docs.nvidia.com/cudf/latest/cudf/io/io/),
[KvikIO](https://github.com/rapidsai/kvikio).

MLPerf Storage deserves separate treatment:

- **Version status:** Storage v3.0 results were announced on September 1, 2026,
  adding VectorDB and KV Cache. These are not merely roadmap categories now.
  The inspected GitHub release listing still showed v2.0, so result round,
  source commit and rule snapshot must be recorded separately.
  [Announcement](https://mlcommons.org/2026/09/mlperf-storage-v3-0-results/),
  [code releases](https://github.com/mlcommons/storage/releases).
- **Training:** storage loading is real, accelerator compute is emulated.
  Borrow consumption-rate and dataset-versus-client-memory discipline; do not
  transplant its CPU-DRAM sizing rule as a GPU HBM calibration constant.
  [Benchmark description](https://mlcommons.org/benchmarks/storage/).
- **VectorDB:** borrow data/query generation, exact-reference and latency-load
  methodology. Query distribution and recall definition must remain fixed;
  changing to planted queries or relaxed recall changes the experiment.
  [VectorDB documentation](https://github.com/mlcommons/storage/blob/main/vdb_benchmark/README.md).
- **KV Cache:** the documented closed setup uses zero GPU memory and no actual
  generation mode. Its storage-derived token metric is not real transformer
  inference throughput. The inspected implementation uses host-issued POSIX
  `.npy` file writes/reads, including `fsync` and page-cache-drop preparation;
  this is not GPU-initiated I/O or a block-device latency measurement.
  Request arrival/context/reuse/lifetime metadata is useful, but a GIDS spill
  implementation needs writes, ownership, completion/visibility semantics and
  an explicit persistence policy. Crash durability is required only if claimed.
  [KV Cache documentation](https://github.com/mlcommons/storage/blob/main/kv_cache_benchmark/README.md),
  [I/O boundary rules](https://github.com/mlcommons/storage/blob/main/Rules.md#64-kvcache-access-via-posix-api-options).
- **Checkpointing:** burst writes and restore can supply future contenders.
  Read-only restore alone does not reproduce checkpoint persistence.
  [Checkpointing](https://github.com/mlcommons/storage/blob/main/checkpointing/README.md).

## 7. Keep the remaining systems as a later research backlog

| Source | Material worth retaining | Why not import now |
| --- | --- | --- |
| [YCSB](https://github.com/brianfrankcooper/YCSB/wiki/Core-Workloads) | Controlled read/update/scan distributions; C-like read-only control | A distribution-inspired array proxy is not a database binding |
| [Iceberg maintenance](https://iceberg.apache.org/docs/latest/maintenance/) | Small-file read/rewrite, sorted compaction | Operational procedure; needs format, engine, writes and snapshot commits |
| [Kafka cleaner](https://kafka.apache.org/41/design/design/) | Throttled segment read/rewrite competing with foreground append | Host/network/OS-cache/durability pipeline |
| [Ceph mClock](https://docs.ceph.com/en/latest/rados/configuration/mclock-config-ref/) | Reservations, weights, limits and background QoS | Distributed recovery is not a GPU benchmark or unconditional whole-device scan |
| [MinIO Warp](https://github.com/minio/warp) | S3 object-size, concurrency and range-read distributions | S3 includes server/network layers; documented bucket cleanup is destructive |
| [OpenSearch workloads](https://docs.opensearch.org/latest/benchmark/workload-types/) | Search/aggregation/indexing mixes | Extracting posting-list reads requires an engine/layout/merge model |
| [TPC-C](https://www.tpc.org/tpc_documents_current_versions/pdf/tpc-c_v5.9.0.pdf) | Transactional contention and persistence requirements | Current typed read-only replay cannot represent the required mutable database |

ETL, shuffle, checkpoint, compaction and recovery are valuable motivations but
not interchangeable ready-made traces. First establish the relevant GPU
compute/data dependency or a measured shared-resource contender. This project
does not model NAND/FTL/GC, FDP or ZNS merely by replaying their application I/O.

## 8. Prepared intake contract and staged work

Every candidate remains `RESEARCH_ONLY_NOT_IMPORTED` in the catalog. Before
implementation, create a **new**, separately reviewed intake record with:

1. Source revision, license/third-party notices, dataset/trace terms, immutable
   download identity and checksums. Public code availability is not permission
   to copy it; code and dataset terms are separate. Leave unresolved fields null.
2. Dataset generation/conversion, ID mapping, graph direction/weights, element
   type, compression, record layout, index build settings and query/seed identity.
   Record compressed, unpacked, converted and temporary-build space separately.
3. Per-array native/storage placement and sourced HBM budget. Include native
   state, cache, metadata/queues and reserve. **Hold a realistic cache/HBM budget
   fixed and grow actual data**. The current frontend guard is only a lower bound;
   a large unused virtual extent or tiny cache does not establish out-of-core work.
4. Correctness/quality oracle, algorithm/ROI boundaries, cache preparation,
   warmup, arrivals, query feedback and dependencies. Preserve causal future
   reads; a fixed timestamp trace cannot predict a latency-dependent traversal.
5. Host-time/pilot cost estimate, byte/request/output caps and a fresh output
   root. Establish feasibility before a large cycle simulation; truncation is
   partial evidence, not a passing full workload.
6. Metric availability: current aggregate counters versus new per-query,
   per-iteration, phase histogram and producer-origin instrumentation. Do not
   assume the proposed metrics already exist.

For a contender trace, additionally require: capture layer, clock/unit, request
ID, producer/tenant, R/W direction, device mapping, offset/length, barriers,
sampling and open-/closed-loop semantics. A recorded completion latency is a
validation observation, **not an extra delay added to modeled device service**.

Suggested preparation order, without launching anything now:

1. Review existing embedding/frontier kernels for explicit-API migration;
   select Graphalytics validators and a pinned GIDS/IGB sampling slice.
2. Specify one static ANN query kernel and truth/recall contract using DiskANN
   formats; inspect GustANN's BaM adapter after license resolution.
3. Specify a RocksDB-derived contender at a declared I/O boundary, including
   independent completion ownership and R/W calibration requirements.
4. Add a scan/streaming control only after choosing a justified GPU operator.
5. Run bounded correctness pilots under separate authorization, then select
   datasets actually beyond a realistic fixed memory budget. Reuse Stage-1
   queue/storage controls and separate A100/Gen4 from H100/Gen5.

Proposed metrics are GPU/query/batch latency; tail and failure/censoring counts;
quality/recall; active frontier/search depth; unique/reused pages; useful bytes,
SSD bytes and GPU replay bytes; hit/miss/coalesced outcomes; per-origin/device
admission and occupancy; PCIe/HBM traffic; and background progress/fairness.
Native-only is a valid comparator only when it fits the real memory budget;
UVM, zero-copy, host-issued GDS and multi-GPU paths must be independently modeled.

Published CPU/DB QPS, TEPS, MLPerf scores and whole-system speedups are
**representativeness or comparison references, not interchangeable calibration
targets**. Hardware MSE requires matched GPU code, data, settings, ROI and real
measurements with separate tuning/holdout sets. None of the sources surveyed
here closes that requirement or changes the frozen calibration results.
