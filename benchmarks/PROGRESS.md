# Workload coverage

Native and emulator PASS marks describe recorded fixture correctness checks.
Simulator kernel-time accuracy is evaluated separately over 47 direct and 47 BaM
device-code variants in [calibration](../docs/readme_calibration.md).

## cuVS / Faiss

| Operation | Case | Native | Emulator | Port scope |
| --- | --- | --- | --- | --- |
| Brute-force kNN (distance + top-k) | [08](08_cuvs_bruteforce_knn/) | PASS | PASS | 1 sequential table scan, evaluating all queries per row → warp-wide top-k |
| IVF-Flat search | [02](02_cuvs_ivf_flat/) | PASS | PASS | coarse selection → interleaved scan → top-k port using the same cuVS index |
| IVF-PQ search | [11](11_faiss_ivfpq/) | PASS | PASS | coarse selection → residual LUT → code scan → top-k port using a Faiss index |
| CAGRA search | [03](03_cuvs_cagra/) | PASS | PASS | best-first search proxy on the CAGRA graph (not the original CAGRA kernel) |
| Refinement / reranking | [01](01_cuvs_refine/) | PASS | PASS | refinement port (1 candidate per warp, warp-wide top-k) |
| IVF-Flat index build | [25](25_cuvs_ivf_build/) | PASS | PASS | assignment using trained centers → label radix sort → cuVS interleaved-list construction port |
| Scalar int8 quantization | [26](26_cuvs_quantize/) | PASS | PASS | cuVS scalar int8 (double-FMA emulation) / binary quantization port |
| Binary quantization | [26](26_cuvs_quantize/) | PASS | PASS | cuVS scalar int8 (double-FMA emulation) / binary quantization port |

## cuDF / libcudf

| Operation | Case | Native | Emulator | Port scope |
| --- | --- | --- | --- | --- |
| Filter → gather | [04](04_cudf_filter_gather/) | PASS | PASS | ordered compaction → column gather port |
| Join → gather | [05](05_cudf_join_gather/) | PASS | PASS | hash build/probe (scan keys from storage) → compaction → gather port |
| GroupBy aggregation | [09](09_cudf_groupby_agg/) | PASS | PASS | key/value scan → hash aggregation (integer atomics) → compaction |
| Sort → gather | [12](12_cudf_sort/) | PASS | PASS | stable LSD radix sort (8-bit digits) → payload gather port |
| Strings contains / find / length | [13](13_cudf_strings/) | PASS | PASS | per-row contains/find/length port |
| CSV decoding | [14](14_cudf_csv_decode/) | PASS | PASS | newline compaction → per-row integer parsing port |
| Column transform | [27](27_cudf_transform_rolling/) | PASS | PASS | per-row arithmetic/fillna/cast/date extraction / trailing-window sum/min/max/mean port |
| Rolling window | [27](27_cudf_transform_rolling/) | PASS | PASS | per-row arithmetic/fillna/cast/date extraction / trailing-window sum/min/max/mean port |

## cuGraph

| Operation | Case | Native | Emulator | Port scope |
| --- | --- | --- | --- | --- |
| BFS | [15](15_cugraph_bfs/) | PASS | PASS | level-synchronous top-down BFS port (one warp per vertex) |
| PageRank | [16](16_cugraph_pagerank_cc/) | PASS | PASS | pull PageRank (float64, 100 iterations) / min-label connected-components port |
| Connected components | [16](16_cugraph_pagerank_cc/) | PASS | PASS | pull PageRank (float64, 100 iterations) / min-label connected-components port |
| Louvain level 0 (vertex moves) | [17](17_cugraph_louvain_modularity/) | PASS | PASS | modularity computation for cuGraph partitions / Louvain stage 1 (vertex-move sweeps) port |
| Louvain partition → modularity | [17](17_cugraph_louvain_modularity/) | PASS | PASS | modularity computation for cuGraph partitions / Louvain stage 1 (vertex-move sweeps) port |
| Leiden partition → modularity | [17](17_cugraph_louvain_modularity/) | PASS | PASS | modularity computation for cuGraph partitions / Louvain stage 1 (vertex-move sweeps) port |
| Neighbor sampling → feature gather | [06](06_cugraph_sample_gather/) | PASS | PASS | online: Floyd sampling proxy + gather / replay: cuGraph node-ID gather |
| Triangle count | [28](28_cugraph_triangle_jaccard/) | PASS | PASS | per-vertex triangle counts / per-pair Jaccard via sorted-neighbor-list intersections |
| Jaccard similarity | [28](28_cugraph_triangle_jaccard/) | PASS | PASS | per-vertex triangle counts / per-pair Jaccard via sorted-neighbor-list intersections |

## cuML

| Operation | Case | Native | Emulator | Port scope |
| --- | --- | --- | --- | --- |
| K-Means assignment | [10](10_cuml_kmeans_assign/) | PASS | PASS | nearest-centroid assignment (predict) port using cuML centroids |
| DBSCAN | [18](18_cuml_dbscan/) | PASS | PASS | brute-force eps neighbors → CSR → core-label propagation → border assignment port |
| PCA | [19](19_cuml_pca_scaler/) | PASS | PASS | StandardScaler (mean/std/transform) / PCA covariance port; eigendecomposition on the host |
| UMAP kNN graph | [20](20_cuml_umap_knn_graph/) | PASS | PASS | compute UMAP's first stage, the kNN graph, using the 08 kNN kernel |
| StandardScaler | [19](19_cuml_pca_scaler/) | PASS | PASS | StandardScaler (mean/std/transform) / PCA covariance port; eigendecomposition on the host |
| One-hot encoding | [29](29_cuml_onehot_tfidf/) | PASS | PASS | one-hot via binary search of sorted categories / tokenize → vocabulary lookup → TF-IDF port |
| TF-IDF | [29](29_cuml_onehot_tfidf/) | PASS | PASS | one-hot via binary search of sorted categories / tokenize → vocabulary lookup → TF-IDF port |

## cuSpatial

| Operation | Case | Native | Emulator | Port scope |
| --- | --- | --- | --- | --- |
| Point-in-polygon join | [21](21_cuspatial_pip_join/) | PASS | PASS | bbox filter → crossing-number PIP join; grid-index queries (Morton order) and GPU index construction |
| Spatial index query → join | [21](21_cuspatial_pip_join/) | PASS | PASS | bbox filter → crossing-number PIP join; grid-index queries (Morton order) and GPU index construction |
| Spatial index build → join | [21](21_cuspatial_pip_join/) | PASS | PASS | bbox filter → crossing-number PIP join; grid-index queries (Morton order) and GPU index construction |
| Nearest linestring | [30](30_cuspatial_linestring_trajectory/) | PASS | PASS | nearest linestring across all segments / (id, time) radix sort → distance/speed port |
| Trajectory derive → distance/speed | [30](30_cuspatial_linestring_trajectory/) | PASS | PASS | nearest linestring across all segments / (id, time) radix sort → distance/speed port |

## Polars GPU / Spark GPU / Dask cuDF

| Operation | Case | Native | Emulator | Port scope |
| --- | --- | --- | --- | --- |
| Q1-style query, single plan | [22](22_dataframe_query/) | PASS | PASS | TPC-H Q1-style filter → group aggregation; per-partition aggregation followed by merging (distributed plan) port |
| Q1-style query, 8 partitions + merge | [22](22_dataframe_query/) | PASS | PASS | TPC-H Q1-style filter → group aggregation; per-partition aggregation followed by merging (distributed plan) port |

## nvCOMP / DALI

| Operation | Case | Native | Emulator | Port scope |
| --- | --- | --- | --- | --- |
| LZ4 decompression | [07](07_nvcomp_decompress/) | PASS | PASS | stage through BaM, then decode with a public LZ4 block decoder (not an nvCOMP kernel) |
| Snappy decompression | [23](23_nvcomp_codecs/) | PASS | PASS | Snappy block decoder and greedy LZ4 block encoder (not nvCOMP kernels) |
| LZ4 compression | [23](23_nvcomp_codecs/) | PASS | PASS | Snappy block decoder and greedy LZ4 block encoder (not nvCOMP kernels) |
| Resize / crop / normalize | [24](24_dali_resize_normalize/) | PASS | PASS | DALI linear resize (x→y pass) → crop → normalize (CHW) port, bitwise identical to DALI outputs |
| CRC-32 | [31](31_nvcomp_crc32/) | PASS | PASS | per-lane slice CRC → crc32_combine warp-tree port (CRC-32, CRC-32C) |
| CRC-32C | [31](31_nvcomp_crc32/) | PASS | PASS | per-lane slice CRC → crc32_combine warp-tree port (CRC-32, CRC-32C) |
