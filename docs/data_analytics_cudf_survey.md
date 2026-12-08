# Data analytics and cuDF candidates for GIDS

Reviewed: **2026-09-14**, against local simulator commit `e9b1ab2`.
Status: **research and experiment specification only**. No RAPIDS installation,
benchmark import, dataset generation, trace capture, or simulation was performed.
This supplements the [candidate survey](benchmark_candidate_survey.md) and its
[catalog](data/gids_benchmark_candidates_20260914.json), not the frozen calibration
results or Stage-1 acceptance evidence.

Follow-up: paired hardware/simulator preparation
now implements two small DA01/DA02-derived numeric CUDA operators and acquisition
contracts. The upstream benchmark systems below remain unimported; the six
complete experiment specifications are not all implemented or hardware-calibrated.

## Recommendation

Data analytics deserves more than a scan-only control. The most useful first
GIDS workload is **predicate evaluation → selected row IDs → storage payload
gather → native aggregation**. Follow it with **resident-dimension join → fact
payload materialization**. These expose data-dependent requests, page locality,
and the transition from SSD throughput to GPU control/HBM bottlenecks.

Borrow cuDF's operator definitions, generators and correctness cases first.
Do not begin by running an entire Python dataframe or SQL engine in the
simulator. The ranking below is a project-specific recommendation, not an
upstream claim that GPU-initiated I/O outperforms host-orchestrated execution.

| Priority within analytics | Material | Proposed role |
| --- | --- | --- |
| P0 | libcudf gather + mask compaction | Selective wide-column materialization; locality and useful-byte amplification |
| P0 small baseline | PDS-H/NDS-H Q6 semantics | Predicate/reduction correctness and eager-versus-late reads |
| P1 | libcudf join; Crystal SSB | HBM build-side state plus storage fact/payload, with explicit join-result materialization |
| P1 | libcudf groupby; db-benchmark | Cardinality, skew and sortedness; distinguish SSD input service from HBM aggregation |
| P1 specification; P2 engine | PDS-DS Q3/Q42 | More realistic fact/dimension analytics with paired CPU query definitions |
| P1 measurement; P2 integration | Parquet/ORC + KvikIO, cuDF-Polars streaming | Encoded-data and host-issued I/O comparison, not an already integrated GIDS path |
| P2 | RAPIDS GQE | Query plans, external tables, partitioning and pipelined I/O design references |

## 1. Existing local cuDF preparation is useful, but not storage validation

This repository already contains:

| Local file | Reusable material | Scope established by source inspection |
| --- | --- | --- |
| [`cudf_microbench.py`](../AccelSim2-GIDS/gpu_benchmark/benchmarks/prepare/cudf/cudf_microbench.py) | Deterministic filter/project/groupby/join/sort inputs and profiler regions | Constructs resident cuDF tables before the measured operation |
| [`cudf_tpch_bench.py`](../AccelSim2-GIDS/gpu_benchmark/benchmarks/prepare/cudf/cudf_tpch_bench.py) | Synthetic Q1/Q3/Q6/Q10-shaped workloads | Simplified dates, categories and floating-point values; not official TPC-H data or queries |
| [`run_cudf_accelsim_trace.py`](../AccelSim2-GIDS/gpu_benchmark/scripts/run_cudf_accelsim_trace.py) | NVBit/SASS capture orchestration | Native GPU operation trace preparation, not explicit GIDS allocation or host-file I/O capture |
| [Trace notes](../AccelSim2-GIDS/gpu_benchmark/benchmarks/prepare/cudf/ACCELSIM_TRACE_NOTES.md) | Historical kernel-count and trace-size observations | Historical notes, not revalidated evidence for the present typed API |

Both Python workloads report output row count and elapsed time, but do not
compare all values against an independent CPU oracle. Their `input_bytes`
counts input table allocations, not measured bytes fetched from HBM or SSD.
The microbenchmark's filter uses a fixed approximately half-range threshold;
its join uses a resident unique-key dimension with matching fact keys. Neither
is already a broad selectivity/multiplicity sweep. First add explicit contracts
for values, nulls, duplicates, ordering and allocation roles before reusing them
as validation inputs. No such code changes were made in this research pass.

Recorded native SASS can help study the captured instruction/memory stream.
It does not invent demand-storage registration, omitted CPU I/O, or new request
ordering after changing the algorithm to late materialization. Such changes
need a new executable or appropriately recaptured and annotated trace.

## 2. Concrete libcudf material to inspect first

The following links pin the inspected cuDF source snapshot
`4868806bb4b4490f8a7ffa70b39410805fd28b45`. It is an inspection reference, not
a dependency selected for this simulator. The stable documentation identified
26.08 while nightly identified 26.10; do not assume `main` and stable APIs match.

| Source | What it offers | Important measurement boundary |
| --- | --- | --- |
| [copying/gather.cpp](https://github.com/NVIDIA/cudf/blob/4868806bb4b4490f8a7ffa70b39410805fd28b45/cpp/benchmarks/copying/gather.cpp) | Coalesced reverse versus random row maps; row count and column count | Inputs and gather map already reside on GPU |
| [stream_compaction/apply_mask.cpp](https://github.com/NVIDIA/cudf/blob/4868806bb4b4490f8a7ffa70b39410805fd28b45/cpp/benchmarks/stream_compaction/apply_mask.cpp) | Mask selectivity and table width | A pre-generated mask omits predicate evaluation |
| [join.cpp](https://github.com/NVIDIA/cudf/blob/4868806bb4b4490f8a7ffa70b39410805fd28b45/cpp/benchmarks/join/join.cpp) and [input generator](https://github.com/NVIDIA/cudf/blob/4868806bb4b4490f8a7ffa70b39410805fd28b45/cpp/benchmarks/join/generate_input_tables.hpp) | Build/probe sizes, matches, duplicate multiplicity and null behavior | Join indices and materialized payload are different outputs/stages |
| [groupby/group_sum.cpp](https://github.com/NVIDIA/cudf/blob/4868806bb4b4490f8a7ffa70b39410805fd28b45/cpp/benchmarks/groupby/group_sum.cpp) | Unsorted and pre-sorted group sums | Add a labeled cardinality/skew sweep; do not assume the fixture already covers it |
| [common/generate_input.hpp](https://github.com/NVIDIA/cudf/blob/4868806bb4b4490f8a7ffa70b39410805fd28b45/cpp/benchmarks/common/generate_input.hpp) | Seeded distributions, cardinality, run length, null probability and type/size controls | Generator execution belongs outside the measured operator |

The timed hash-join path selects key columns and returns matching row indices;
the presence of generated payload columns does not mean their materialization
was timed. Add payload gathering explicitly when testing GIDS.
[Join harness](https://github.com/NVIDIA/cudf/blob/4868806bb4b4490f8a7ffa70b39410805fd28b45/cpp/benchmarks/join/join_common.hpp).

Useful correctness material includes
[column wrappers](https://github.com/NVIDIA/cudf/blob/4868806bb4b4490f8a7ffa70b39410805fd28b45/cpp/include/cudf_test/column_wrapper.hpp),
[column comparisons](https://github.com/NVIDIA/cudf/blob/4868806bb4b4490f8a7ffa70b39410805fd28b45/cpp/include/cudf_test/column_utilities.hpp),
[table comparisons](https://github.com/NVIDIA/cudf/blob/4868806bb4b4490f8a7ffa70b39410805fd28b45/cpp/include/cudf_test/table_utilities.hpp)
and the [testing guide](https://docs.rapids.ai/api/libcudf/stable/md_doxygen_developer_guide_testing).
Adapt their cases to independent CPU checks; the helpers themselves are not
dependency-free simulator components. Cover empty/all/none-selected data,
duplicates, invalid/null rows, slices and mask-word boundaries, partial warps,
and multiple blocks. Specify FP tolerances and output multiset/order rules.

NVBench's declared global-memory byte counts are logical estimates, not measured
HBM/PCIe/SSD counters. In the inspected gather/group-sum fixtures the statistics
adaptor starts after input creation; its peak therefore excludes earlier live
inputs. Account for those inputs separately. The upstream benchmarking guide
also distinguishes synchronization and optional GPU L2 clearing; neither is
the same as resetting the GIDS software cache or host page cache.
[Memory adaptor](https://github.com/NVIDIA/cudf/blob/4868806bb4b4490f8a7ffa70b39410805fd28b45/cpp/benchmarks/common/memory_stats.hpp),
[benchmarking guide](https://docs.rapids.ai/api/libcudf/stable/md_doxygen_developer_guide_benchmarking).

## 3. Query suites, datasets and independent answers

- **NDS-H:** the current C++ benchmark directory is `cpp/benchmarks/ndsh`,
  not an assumed `cpp/examples/tpch`. Its inspected README lists Q1/Q5/Q6/Q9/Q10
  and explicitly separates its results from official TPC-H scores.
  [NDS-H](https://github.com/NVIDIA/cudf/blob/4868806bb4b4490f8a7ffa70b39410805fd28b45/cpp/benchmarks/ndsh/README.md).
- **PDS-H:** cuDF provides pandas and Polars-streaming harnesses with query
  definitions and DuckDB reference handling. Q6 is a useful numeric filter and
  revenue reduction; Q1 adds grouped aggregates, and Q3 adds joins and top-k.
  Preserve decimal/float/date conversions and tie/order rules. The harnesses
  are experimental/unofficial, not compliant TPC-H score generators.
  [pandas harness](https://github.com/NVIDIA/cudf/blob/4868806bb4b4490f8a7ffa70b39410805fd28b45/python/cudf/cudf/pandas/_benchmarks/pdsh.py),
  [streaming harness](https://github.com/NVIDIA/cudf/blob/4868806bb4b4490f8a7ffa70b39410805fd28b45/python/cudf_polars/cudf_polars/streaming/benchmarks/pdsh.py).
- **PDS-DS:** Q3 and Q42 join `store_sales` with `date_dim` and `item`, then
  filter and aggregate. Their paired DuckDB/Polars definitions are promising
  correctness references for resident-dimension/storage-fact experiments.
  Pin scale-specific versus qualification substitutions; the parameter notes
  describe dsqgen 4.0.0-derived parameters, which must not silently inherit the
  older TPC-DS specification version cited by the general survey.
  [Q3](https://github.com/NVIDIA/cudf/blob/4868806bb4b4490f8a7ffa70b39410805fd28b45/python/cudf_polars/cudf_polars/streaming/benchmarks/pdsds_queries/q3.py),
  [Q42](https://github.com/NVIDIA/cudf/blob/4868806bb4b4490f8a7ffa70b39410805fd28b45/python/cudf_polars/cudf_polars/streaming/benchmarks/pdsds_queries/q42.py),
  [parameter provenance](https://github.com/NVIDIA/cudf/blob/4868806bb4b4490f8a7ffa70b39410805fd28b45/python/cudf_polars/cudf_polars/streaming/benchmarks/pdsds_parameters/README.md).
- **DuckDBLabs db-benchmark:** the cuDF documentation points to this updated
  H2O-derived suite for database-like groupby/join evaluation. Its generators
  vary rows, cardinality, nullness and sortedness. Reuse those distributions
  and answers, not scoreboard speedups as storage calibration targets.
  [cuDF benchmark guide](https://docs.rapids.ai/api/cudf/latest/cudf_pandas/benchmarks/),
  [suite](https://github.com/duckdblabs/db-benchmark),
  [groupby generator](https://github.com/duckdblabs/db-benchmark/blob/main/_data/groupby-datagen.R),
  [join generator](https://github.com/duckdblabs/db-benchmark/blob/main/_data/join-datagen.R).
- **Crystal SSB:** compact CUDA kernels and block-wide primitives provide a
  smaller starting point than a complete query engine. Inspected Q11/Q21 load
  native input columns eagerly; selection flags do not already make payload
  loads demand-driven. A GIDS late-read variant is a physical-plan ablation.
  The old Makefile targets sm_52/C++11/CUB 1.6.4, so compatibility needs work.
  [Author repository](https://github.com/anilshanbhag/crystal),
  [Q11](https://github.com/anilshanbhag/crystal/blob/master/src/ssb/q11.cu),
  [Q21](https://github.com/anilshanbhag/crystal/blob/master/src/ssb/q21.cu),
  [build settings](https://github.com/anilshanbhag/crystal/blob/master/Makefile).
- **RAPIDS GQE:** a useful later query-engine design reference, including
  resident versus external Parquet tables and reference-result validation.
  Its optional customized reader is explicitly a limited prototype using
  host I/O, pinned bounce buffers and disk-read/H2D pipelining. It is not
  evidence of GPU-generated NVMe requests.
  [GQE](https://github.com/rapidsai/gqe),
  [customized reader](https://github.com/rapidsai/gqe/blob/main/docs/customized_parquet_reader/README.md).

Use small generated tables for correctness, then scale actual converted columns
and active row/page sets beyond a realistic fixed memory budget. A nominal scale
factor is not the on-disk compressed size or the decoded live HBM requirement.
Keep ClickBench data/operator subsets as another analytics distribution source;
not every candidate requires a new large dataset download.

## 4. Why a cuDF allocator change is insufficient

libcudf column views contain ordinary device pointers, validity masks, offsets
and child columns. RMM manages memory allocation/pools; it does not implement
the storage object's address, lifetime and request protocol.
[Column representation](https://docs.rapids.ai/api/libcudf/stable/classcudf_1_1detail_1_1column__device__view__base),
[RMM guide](https://docs.nvidia.com/rmm/latest/user_guide/guide/).

The local [typed API](programming_api.md) exposes read-only arithmetic scalars
up to eight bytes, without a public raw-pointer conversion, stores or async
transfer handles. The first adaptation should be a narrow CUDA operator with
explicit native/storage column views. Keep selection IDs, mutable hash/group
state, temporary arrays and outputs native; handle null masks explicitly.
Strings, nested arrays and decimal objects require additional layout/access
contracts. Representing a fixed-point field as an integer is a declared
conversion with overflow/scale checks, not automatic full decimal support.

The current [runtime](../AccelSim2-GIDS/gpu-simulator/gpgpu-sim/libcuda/cuda_runtime_api.cc)
also has placeholder capacity queries and unimplemented driver entry points.
Full libcudf/RMM/JIT/runtime compatibility has not been established. A simulator
trace or synthetic backing allocation does not prove physical out-of-core
execution on a GPU. Keep framework compatibility separate from workload semantics.

## 5. Separate raw-column demand reads from encoded-file I/O

| Path | Request generator and data | Suitable claim |
| --- | --- | --- |
| Proposed typed GIDS operator | CUDA computation chooses elements in registered immutable raw columns | Modeled GPU demand access for the explicitly adapted operator |
| cuDF datasource/KvikIO | Host reader requests file ranges into host/device buffers | Host-orchestrated I/O, decode and compute comparison |
| cuDF-Polars streaming | Partitioned execution with memory management and possible host spilling | Existing over-device-memory execution methodology, not a GIDS implementation |

The custom `datasource` interface is a good instrumentation/staging seam:
record file identity, offset, requested/returned size, destination, submit and
completion. It still needs host reads for metadata. Its `device_read_async`
future must complete before using the destination; a stream argument does not
guarantee stream-ordered readiness. Stable and current source signatures differ,
so an adapter must target a pinned contract.
[Datasource API](https://docs.rapids.ai/api/libcudf/stable/classcudf_1_1io_1_1datasource),
[current implementation](https://github.com/NVIDIA/cudf/blob/main/cpp/src/io/utilities/datasource.cpp).

Parquet/ORC readers must handle footer metadata, encoded pages, decoding and
temporary buffers, plus dictionaries and compression where present. An element
offset in a decoded column is not
its byte offset in a compressed file. Parquet distinguishes output chunk size
from pass workspace, and the pass limit is a hint; ORC documents soft limits.
Neither is a guarantee of a hard total-HBM bound.
[Parquet chunked reader](https://docs.rapids.ai/api/libcudf/stable/classcudf_1_1io_1_1chunked__parquet__reader),
[ORC chunked reader](https://docs.rapids.ai/api/libcudf/stable/classcudf_1_1io_1_1chunked__orc__reader).

Record actual KvikIO/cuFile behavior. Compatibility `ON` uses POSIX; `OFF`
selects cuFile but is not proof that cuFile itself avoided fallback. Small
parallel reads may use a POSIX shortcut below the GDS threshold. The inspected
PDS-H harness even defaults compatibility mode to `on` when unset. Record task
size, thread count, threshold, alignment, buffer registration and cache states.
Do not label ordinary GPU dataframe execution as verified direct storage.
[KvikIO settings](https://docs.nvidia.com/kvikio/latest/runtime_settings/index.html),
[cuDF I/O](https://docs.nvidia.com/cudf/latest/cudf/io/io/).

Current cuDF-Polars supports streaming beyond device memory; it must not be
dismissed as an in-memory-only baseline. cuDF spilling moves eligible data to
host memory, not a GIDS SSD cache, and its tracked-buffer limit is soft.
Record executor, CPU fallback, partitions and host/device spill bytes.
[Streaming memory](https://docs.nvidia.com/cudf/latest/cudf_polars/memory_errors/),
[spilling](https://docs.nvidia.com/cudf/latest/cudf/spilling/).

## 6. Six proposed experiments, not runnable rows

All six are **unimplemented specifications**, with no new performance or MSE
claim. Start with fixed-width, read-only inputs and bounded correctness pilots.

| ID | Workload and proposed placement | Question and acceptance oracle |
| --- | --- | --- |
| DA01 | Q6-like filter/reduce: predicate/measure columns storage; masks/partial sums/output HBM; separate mixed-placement variant | Compare eager reads with predicate-dependent payload reads. Match CPU selected IDs and aggregate, including exact boundaries |
| DA02 | Wide-table late materialization: payload columns storage; row IDs/output HBM; predicate input placement declared and budgeted | Sweep selected-row fraction, clustering and projected-column count. Match ordered gathered values, preserving duplicate IDs |
| DA03 | Join then gather: small build table/hash state HBM; large fact keys/payload storage; join indices/output HBM | Vary hit rate, duplicate multiplicity, build/probe ratio and payload locality. Match row-pair multiset and materialized values |
| DA04 | Groupby sum/count: immutable key/value columns storage; mutable aggregate state/output HBM | Vary group cardinality, skew and sortedness; match CPU groups and null-aware aggregates. Separate preprocessing/sort cost |
| DA05 | PDS-DS Q3 or Q42-derived star query: store_sales storage; budgeted dimensions/hash/group/output HBM | Fix query substitutions and schema. Match the paired DuckDB query, not merely output count |
| DA06 | Encoded Parquet scan/filter/aggregate control through host-issued I/O | Separate file reads, decode and operator timing; match raw-column answer. Not available until its I/O/compute path is instrumented |

DA02 first needs an access-only test with a fixed gather map, followed by an
end-to-end predicate-generated map. DA03 similarly separates join-index creation
from payload gathering. Include both stages in the pipeline result and preserve
their dependency; do not hand the consumer future row IDs at cycle zero.

Fair comparisons need (a) all-native when the *whole* live workload fits,
(b) typed GIDS with explicitly recorded cold/reused cache state, and eventually
(c) a real or independently modeled host-issued batched/prefetched path.
Host batching, column projection and applicable row-group pruning must not be
disabled merely to favor GIDS. The host path is currently a comparison target,
not an implemented simulator baseline. Do not equate cache-only GIDS with native
HBM or relabel these as the historical Stage-1 three-way calibration matrix.

### Row selectivity is not page selectivity

For an aligned, uncompressed 8-byte column in 4 KiB pages, each full page holds
512 elements. If each row is selected independently with probability `s`,
the expected fraction of pages touched at least once is
`1 - (1 - s)^512`. This is our analytical example, **not a simulation result**.

| Selected rows | Expected distinct payload pages touched |
| ---: | ---: |
| 0.01% | 4.99% |
| 0.1% | 40.09% |
| 1% | 99.42% |

This ignores predicate-column traffic, metadata, repeated fetches, cache state
and compression. It predicts distinct pages, not SSD read count or latency.
Clustered selections can behave very differently. Sweep locality independently
of selectivity, count actual pages, and include predicate reads; low row
selectivity alone is not evidence that GIDS saves bandwidth.

## 7. Measurement and intake gates

Record these separately rather than using a single reported GB/s:

- Correctness: selected IDs, join-pair multiplicity, null treatment, complete
  output values, group keys, FP/decimal policy and sort/top-k ties.
- Logical work: input/selected/output rows, projected columns, logical reads,
  unique pages, actual working set, group cardinality and join expansion.
- Traffic: useful payload, encoded/decoded bytes, actual SSD requests/bytes,
  native replay, PCIe and HBM bytes; distinguish cache hits and coalesced misses.
- Timing: per-stage and end-to-end query latency, overlapped critical path,
  queue waits, API/control work, decode time and host-side orchestration.
  Do not sum overlapping stage durations as end-to-end time.
- Capacity: total live inputs, cache, metadata/queues, hash tables, selection
  vectors, decode scratch, output and reserve; host spill tracked separately.
- Integrity: completed work, errors/censoring, pending queues and clean drain.

The newer KvikIO statistics interface is a useful measurement lead: distinguish
logical calls from physical tasks/transfers and correlate parent identities.
Its **physical** events are not NVMe commands. Summary scope is process-wide;
some async/batch paths have incomplete observation coverage. Never add logical
and physical summaries as if they were disjoint traffic, or fit SSD service
latency to their queued file-call durations.
[Statistics](https://docs.nvidia.com/kvikio/latest/statistics/index.html),
[monitor API](https://docs.nvidia.com/kvikio/latest/cpp/index.html).

Before implementation, pin source, CUDA/RMM/cuDF versions, generator seed,
query parameters, layouts and hashes; review licenses separately. cuDF sources
are Apache-2.0, db-benchmark is MPL-2.0, and Crystal's MIT root does not settle
its bundled TPC-H-derived generator terms. GQE lists additional dependency
licenses. Upstream setup scripts that format disks, clear shared caches or
change swap are not part of this preparation and must not be run automatically.
[cuDF license](https://github.com/NVIDIA/cudf/blob/4868806bb4b4490f8a7ffa70b39410805fd28b45/LICENSE),
[db-benchmark license](https://github.com/duckdblabs/db-benchmark/blob/main/LICENSE),
[Crystal generator provenance](https://github.com/anilshanbhag/crystal/blob/master/test/ssb/dbgen/README),
[GQE license](https://github.com/rapidsai/gqe/blob/main/LICENSE).

Recommended next implementation scope: **DA01/DA02 correctness and explicit
placement first; DA03/DA04 second; query and encoded-file integration later**.
Keep realistic HBM/cache fixed while growing the actual data, preserve separate
A100/Gen4 and H100/Gen5 profiles, and obtain matched hardware observations before
claiming integrated accuracy. Published analytics throughput is not an SSD
device input or a substitute for hardware MSE.
