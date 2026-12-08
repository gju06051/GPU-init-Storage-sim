# GPU data-processing framework catalog

Survey and preparation: 2026-10-01. Covers 8 areas and 11 framework entries. The existing 7 priority workloads are retained; the list below preserves the full set of candidates for follow-up experiments.

**Workflow:** native GPU correctness → validate the BaM API adapter on gpu_ubench → validate the same adapter in GIDS Simulator. A successful environment smoke test does not mean the full workload passes.

## Status

| Scope | Status |
| --- | --- |
| 48 catalog operations | 42 covered by native/emulator checks through cases 01–31: [../PROGRESS.md](../PROGRESS.md) |
| Native smoke only (6) | cuSpatial window filter, Faiss Flat/IVF-Flat/index add/conversion, DALI decode/MFCC (`<fw>/native/`) |
| A100 (2026-10-09) | All 7 native smokes and native/BaM ports of 31 cases PASS: [A100 results](../../gpu_emulator/docs/a100_results_20261009.md#framework-workloads) |

- Per-operation status is recorded in `native`, `ubench`, and `cases` in [catalog.json](catalog.json). `bam/report.py` updates it from results.
- Simulator timings are reported separately in [device-code calibration](../../docs/readme_calibration.md).
- Environment exceptions: cuSpatial requires a numba shim; Faiss uses 1.14.1 (py3.12). See each `native/README.md`.

Common records: source/package/input hashes, GPU/driver/runtime, seed/shape/dtype, CPU/reference oracle, warmup/repeats/GPU synchronization, latency/throughput, bytes read, cache hits/misses, SSD requests/drain, ANN recall.

## 1. cuVS — Vector search and processing

| Workload | Steps | Use case | Potential GIDS access pattern |
| --- | --- | --- | --- |
| Brute-force kNN | Compute distances between all vectors and queries, then select top-k | Exact search / ANN ground truth | Sequential scan of the vector table |
| CAGRA search | Explore graph neighbors → compute distances → update candidates | Large-scale ANN | Adjacency/vector reads dependent on prior search results |
| IVF-Flat search | Select nearby clusters → search original vectors in inverted lists | Search a subset of the data | Contiguous payloads in selected lists |
| IVF-PQ search | Select clusters → approximate distances using compressed codes and distance lookup tables | Memory-efficient ANN | Compressed-code and list reads |
| Refinement / reranking | Gather original vectors by candidate ID and recompute exact distances | Improve ANN accuracy | Irregular row reads from a large vector table |
| Index construction | Cluster/partition data or build a neighbor graph | Initial search-index construction / updates | Repeated scans and index writes; measure separately from search |
| Vector preprocessing | Reduce dimensions/compress with PCA or scalar/product quantization | Reduce embedding storage | Dense matrix scans; verify supported APIs in the pinned version |

Reuse existing BOY2-102/103/104 and workloads 01/02/03. Fix the same distance metric, k, recall, and training seed.

[Official documentation](https://docs.nvidia.com/cuvs/home). Pinned source: `upstream/cuvs/`; Source locations: `cpp/bench`, `cpp/include/cuvs`, `python/cuvs`. Environment profile: `rapids`.

## 2. cuDF / libcudf — Table processing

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

## 3. cuGraph — Graph analytics

| Workload | Steps | Use case | Potential GIDS access pattern |
| --- | --- | --- | --- |
| BFS / SSSP | Expand frontier neighbors or compute shortest distances using edge weights | Relationship traversal / routing | Irregular CSR adjacency reads |
| PageRank | Repeatedly aggregate and update neighbor scores | Importance analysis | Edge scans and vertex-score gathers |
| Connected components | Identify connected vertex sets | Connected groups | Adjacency reads and component-label updates |
| Triangle counting | Intersect vertex-neighbor sets to count triangles | Relationship density | Variable-length neighbor-list intersections |
| Louvain / Leiden | Iterative merging to improve modularity/community quality | Social/transaction clustering | Neighbor reads and community-state updates |
| Jaccard / similarity | Compare two vertices' neighbor sets | Link prediction | Irregular reads of two neighbor lists |
| Random walk / sampling | Traverse/sample a subset of neighbors | Generate GNN inputs | Partial adjacency and feature-row gathers |

Refer to existing BOY2-107, workload 06, and BaM BFS/CC. Verify single-GPU support and exact APIs in the pinned version; fix sampling seeds, fanout, and duplicate policies.

[Official documentation](https://docs.nvidia.com/cugraph/latest/graph_support/algorithms/). Pinned source: `upstream/cugraph/`; Source locations: `cpp/tests`, `cpp/include/cugraph`, `python/cugraph`. Environment profile: `rapids`.

## 4. cuML — Clustering and feature transforms

| Workload | Steps | Use case | Potential GIDS access pattern |
| --- | --- | --- | --- |
| K-Means | Repeat nearest-center assignment → center updates | Data clustering | Repeated scans of a large feature matrix |
| DBSCAN / HDBSCAN | Form clusters from neighbor density/connectivity | Density-based clustering | Neighbor searches and irregular connectivity processing |
| PCA / Truncated SVD | Compute low-dimensional representations of large feature matrices | Dimensionality reduction | Repeated dense/sparse matrix accesses |
| UMAP / t-SNE | Build a low-dimensional layout preserving neighbor relationships | Visualization / representation learning | Neighbor-graph accesses |
| StandardScaler / normalization | Transform using means/variances or norms | Feature-scale normalization | Column reductions and rereads |
| One-hot encoding | Convert categorical values to numerical features | Categorical-input preprocessing | Category-map lookups and sparse outputs |
| Count / TF-IDF vectorization | Build sparse matrices from term/inverse-document frequencies | Text features | Variable-length text and vocabulary lookups |

First check K-Means/PCA native correctness on small inputs. Raw-pointer accesses inside closed libraries such as cuBLAS/cuSOLVER cannot be converted to BaM with a simple API substitution.

[Official documentation](https://docs.nvidia.com/cuml/latest/). Pinned source: `upstream/cuml/`; Source locations: `cpp`, `python/cuml`. Environment profile: `rapids`.

## 5. cuSpatial — Spatial data

| Workload | Steps | Use case | Potential GIDS access pattern |
| --- | --- | --- | --- |
| Point-in-polygon | Determine whether points lie inside polygon boundaries | Classify GPS points by administrative region | Polygon-offset and coordinate reads |
| Spatial join | Join points/polygons by spatial relationships | Link location-based records | Candidate-pair searches followed by geometry gathers |
| Quadtree build / query | Build a spatial-partition index and select candidates | Accelerate spatial searches | Tree/index traversal |
| Nearest linestring | Find nearby segments/paths for points | Road matching | Variable-length coordinates of candidate linestrings |
| Spatial window filter | Select points inside a rectangle | Map-region filtering | Coordinate scans and selected-row gathers |
| Distance / trajectory | Compute location distances and path statistics | Movement analysis | Trajectory-offset and coordinate-range reads |

Final release: 25.04; upstream is archived. Do not share its environment with RAPIDS 26.08. Prioritize quadtree candidate search → polygon-coordinate gather. Specify boundary-point inclusion in the oracle.

[Official documentation](https://docs.rapids.ai/api/cuspatial/stable/). Pinned source: `upstream/cuspatial/`; Source locations: `cpp`, `python/cuspatial`. Environment profile: `cuspatial`.

## 6a. Polars GPU — LazyFrame pipeline

| Workload | Steps | Use case | Potential GIDS access pattern |
| --- | --- | --- | --- |
| LazyFrame filter / projection / aggregation | Execute supported plan operations through the cuDF GPU engine | Table-analysis pipelines | Extract internal filter → gather or join → aggregation operations |

Pin Polars 1.42.1, supported by cudf-polars 26.8.1. Use GPUEngine(raise_on_fail=True) to fail on CPU fallback. Adapter source: cudf/python/cudf_polars.

[Official documentation](https://docs.pola.rs/user-guide/gpu-support/). Pinned source: `upstream/polars/`; Source locations: `py-polars`, `docs`. Environment profile: `rapids`.

## 6b. Apache Spark cuDF plugin

| Workload | Steps | Use case | Potential GIDS access pattern |
| --- | --- | --- | --- |
| Filter / projection / join / aggregation / sort / scan | Replace supported Spark plan nodes with GPU operations | Distributed SQL / ETL | Extract representative operator groups into separate CUDA/BaM workloads |

Current name: NVIDIA cuDF plugin for Apache Spark (formerly RAPIDS Accelerator). Spark 3.5.9 + Scala 2.12 + plugin 26.08.1 CUDA12 + Java17. Verify GPU plans with explain. Separate CPU fallback, host I/O, and shuffle from GPU kernel time. Do not directly port the whole JVM execution to GIDS.

[Official documentation](https://nvidia.github.io/cudf-spark/docs/supported_ops.html). Pinned source: `upstream/spark_rapids/`; Source locations: `sql-plugin`, `integration_tests`, `docs`. Environment profile: `spark`.

## 6c. Dask cuDF — Distributed dataframes

| Workload | Steps | Use case | Potential GIDS access pattern |
| --- | --- | --- | --- |
| Partition dataframe / distributed aggregation / join | Process partitions on GPUs, then exchange required data | Multi-GPU data analysis | Establish a single-partition native baseline first; measure shuffle separately |

dask-cudf source: cudf/python/dask_cudf. Multi-GPU expansion is follow-up work; do not confuse GPU scheduler/communication performance with GIDS storage performance.

[Official documentation](https://docs.nvidia.com/cudf/latest/dask-cudf/). Pinned source: `upstream/dask_cuda/`; Source locations: `dask_cuda`, `examples`. Environment profile: `rapids`.

## 7. Faiss — Vector-search comparison

| Workload | Steps | Use case | Potential GIDS access pattern |
| --- | --- | --- | --- |
| GPU Flat search | Compute distances to all vectors and select top-k | Exact-search comparison | Dense vector scans |
| GPU IVF-Flat | Search original vectors in selected inverted lists | Compare ANN implementations | List-payload reads |
| GPU IVF-PQ | Approximate search using compressed vector codes | Compare compressed ANN | Code reads and lookups |
| Index add / conversion / multi-GPU | Add vectors, convert CPU/GPU indexes, shard/replicate | Search-index operation | Separate construction, transfer, and search stages |

Use faiss-gpu 1.14.1 from the official pytorch channel (CUDA 12.6, Python 3.12, mkl 2024.2.2). Version 1.14.0 cannot be resolved by conda because of its libsvs-runtime dependency; official 1.15.1 binaries provide only Python3.12/CUDA13.2. Pinned source: v1.14.0 (1 patch below the binary), plus a 1.15.1 reference. Compare against cuVS using the same vectors, distance metric, k, and recall; separate index build/transfer from search time.

[Official documentation](https://github.com/facebookresearch/faiss/wiki/Faiss-on-the-GPU). Pinned source: `upstream/faiss/`; Source locations: `benchs`, `demos`, `faiss/gpu`. Environment profile: `faiss`.

## 8a. nvCOMP — Compressed data

| Workload | Steps | Use case | Potential GIDS access pattern |
| --- | --- | --- | --- |
| Compression / decompression | Compress/decompress chunks with codecs such as LZ4, Snappy, Zstd, Deflate | GPU decompression of stored data | Compressed-byte reads → GPU decode; verify codec support per version |
| CRC32 | Compute data checksums | Integrity checking | Byte scans; compare against CPU checksums |

Reuse existing BOY2-108 and workload 07. Public samples and the binary SDK are available; public samples do not include complete codec implementation sources. Loads inside external kernels cannot be directly replaced with BaM, so first measure the compressed-chunk staging boundary.

[Official documentation](https://docs.nvidia.com/cuda/nvcomp/). Pinned source: `upstream/nvcomp_samples/`; Source locations: `nvCOMP`. Environment profile: `baseline`.

## 8b. DALI — Training-input preprocessing

| Workload | Steps | Use case | Potential GIDS access pattern |
| --- | --- | --- | --- |
| Image decode | Decode encoded images (CPU or mixed) | Training inputs such as JPEG | Separate encoded-byte reads from host/GPU decoding stages |
| Resize / crop / normalize / color | Transform image size, regions, values, and colors | Vision-training inputs | Image-tensor region reads and output writes |
| Spectrogram / MFCC | Generate frequency/cepstral features from audio | Audio-input preprocessing | Windowed-signal reads and FFT; verify each operation's backend |

Isolated CUDA12 DALI 2.3.0 environment. Mixed decoding combines CPU and GPU work; do not label it as entirely GPU processing. Evaluate BaM at encoded-input staging or load boundaries in public GPU kernels.

[Official documentation](https://docs.nvidia.com/deeplearning/dali/user-guide/docs/supported_ops.html). Pinned source: `upstream/dali/`; Source locations: `dali`, `docs/examples`. Environment profile: `dali`.

