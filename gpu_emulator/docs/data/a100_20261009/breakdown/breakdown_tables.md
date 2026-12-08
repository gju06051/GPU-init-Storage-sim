# Framework workloads on the A100 emulator: where the time goes (generated)

47 variants, 8 runs each; bottleneck (largest group): compute 10, cache API 13, NVMe 22, host 2; 14 negative medians drawn as 0.

## Time

Shares of the components' sum; the bam cold pass is the median over the runs.

| variant | bam cold (us) | host | compute | API lookup | cold start | NVMe | SSD | bottleneck |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 01_cuvs_refine/refine | 300 | 3% | 2% | 5% | 12% | 24% | 53% | NVMe |
| 02_cuvs_ivf_flat/ivf_flat | 638 | 3% | 14% | 34% | 5% | 24% | 20% | NVMe |
| 03_cuvs_cagra/graph_search | 12,215 | 1% | 19% | 73% | 1% | 4% | 2% | cache API |
| 04_cudf_filter_gather/filter_gather | 456 | 3% | 4% | 1% | 6% | 22% | 63% | NVMe |
| 05_cudf_join_gather/join_gather | 683 | 3% | 5% | 3% | 5% | 35% | 49% | NVMe |
| 06_cugraph_sample_gather/online | 226 | 15% | 13% | 15% | 21% | 20% | 16% | NVMe |
| 06_cugraph_sample_gather/replay | 94 | 15% | 2% | 6% | 40% | 21% | 16% | NVMe |
| 07_nvcomp_decompress/fixture | 278 | 9% | 44% | 5% | 10% | 19% | 13% | compute |
| 07_nvcomp_decompress/text | 4,356 | 1% | 84% | 7% | 2% | 4% | 3% | compute |
| 08_cuvs_bruteforce_knn/knn | 483 | 5% | 34% | 7% | 8% | 21% | 24% | NVMe |
| 09_cudf_groupby_agg/groupby | 399 | 7% | 10% | 6% | 10% | 32% | 35% | NVMe |
| 10_cuml_kmeans_assign/kmeans_assign | 342 | 4% | 9% | 12% | 12% | 30% | 34% | NVMe |
| 11_faiss_ivfpq/ivf_pq | 289 | 10% | 32% | 1% | 16% | 30% | 11% | NVMe |
| 12_cudf_sort/sort_gather | 10,032 | 1% | 26% | 3% | 1% | 58% | 11% | NVMe |
| 13_cudf_strings/strings_match | 714 | 2% | 3% | 83% | 4% | 0% | 8% | cache API |
| 14_cudf_csv_decode/csv_decode | 217 | 9% | 10% | 52% | 17% | 3% | 9% | cache API |
| 15_cugraph_bfs/bfs | 1,386 | 94% | 2% | 0% | 3% | 0% | 1% | host |
| 16_cugraph_pagerank_cc/components | 1,118 | 95% | 2% | 0% | 3% | 0% | 0% | host |
| 16_cugraph_pagerank_cc/pagerank | 4,179 | 7% | 16% | 73% | 1% | 3% | 0% | cache API |
| 17_cugraph_louvain_modularity/leiden | 136 | 10% | 4% | 24% | 25% | 13% | 24% | NVMe |
| 17_cugraph_louvain_modularity/louvain | 136 | 9% | 3% | 24% | 27% | 8% | 28% | NVMe |
| 17_cugraph_louvain_modularity/louvain_level0 | 15,932 | 13% | 72% | 12% | 0% | 2% | 0% | compute |
| 18_cuml_dbscan/dbscan | 14,316 | 11% | 3% | 85% | 0% | 2% | 0% | cache API |
| 19_cuml_pca_scaler/pca | 616 | 4% | 9% | 45% | 6% | 24% | 13% | cache API |
| 19_cuml_pca_scaler/scaler | 725 | 2% | 3% | 57% | 4% | 22% | 12% | cache API |
| 20_cuml_umap_knn_graph/knn_graph | 572 | 3% | 53% | 3% | 10% | 28% | 3% | compute |
| 21_cuspatial_pip_join/grid_build | 1,147 | 24% | 68% | 1% | 5% | 0% | 1% | compute |
| 21_cuspatial_pip_join/grid_join | 711 | 28% | 17% | 17% | 8% | 30% | 0% | NVMe |
| 21_cuspatial_pip_join/pip_join | 2,863 | 7% | 22% | 70% | 2% | 0% | 0% | cache API |
| 22_dataframe_query/partitioned | 3,362 | 1% | 6% | 5% | 1% | 55% | 32% | NVMe |
| 22_dataframe_query/single | 1,149 | 4% | 23% | 2% | 3% | 34% | 35% | NVMe |
| 23_nvcomp_codecs/lz4_encode | 8,633 | 1% | 82% | 6% | 1% | 6% | 3% | compute |
| 23_nvcomp_codecs/snappy_decode | 4,531 | 1% | 84% | 6% | 3% | 4% | 2% | compute |
| 24_dali_resize_normalize/resize_normalize | 144 | 6% | 2% | 31% | 21% | 19% | 21% | NVMe |
| 25_cuvs_ivf_build/ivf_build | 1,332 | 18% | 61% | 0% | 4% | 17% | 0% | compute |
| 26_cuvs_quantize/binary | 291 | 2% | 0% | 8% | 10% | 41% | 39% | NVMe |
| 26_cuvs_quantize/scalar | 385 | 2% | 1% | 5% | 8% | 50% | 34% | NVMe |
| 27_cudf_transform_rolling/rolling | 297 | 3% | 1% | 36% | 10% | 21% | 30% | NVMe |
| 27_cudf_transform_rolling/transform | 696 | 1% | 0% | 9% | 4% | 42% | 44% | NVMe |
| 28_cugraph_triangle_jaccard/jaccard | 14,617 | 0% | 1% | 99% | 0% | 0% | 1% | cache API |
| 28_cugraph_triangle_jaccard/triangles | 32,629 | 0% | 1% | 98% | 0% | 1% | 0% | cache API |
| 29_cuml_onehot_tfidf/onehot | 392 | 2% | 1% | 4% | 8% | 42% | 42% | NVMe |
| 29_cuml_onehot_tfidf/tfidf | 1,569 | 11% | 53% | 31% | 3% | 0% | 1% | compute |
| 30_cuspatial_linestring_trajectory/nearest_linestring | 277 | 6% | 47% | 6% | 10% | 19% | 13% | compute |
| 30_cuspatial_linestring_trajectory/trajectory | 8,028 | 1% | 34% | 57% | 1% | 6% | 1% | cache API |
| 31_nvcomp_crc32/crc32 | 1,734 | 1% | 9% | 69% | 2% | 15% | 4% | cache API |
| 31_nvcomp_crc32/crc32c | 1,753 | 1% | 9% | 69% | 2% | 15% | 4% | cache API |

## Metrics

Hit rate: BaM's cold pass. IO in flight: achieved MIOPS x 11 us (the Optane profile saturates at 16.5). Utilization: the device's busy time over its window (first fetch to last completion). Lag: the emulator's mean completion lateness (* over 5 us and a quarter of the latency). ns/access: wall time of the cache API over BaM's accesses. Slowdown: bam / direct, cold and warm pass. Instructions and stalls: the ncu range minus the emulator's idle rate, where it is reliable.

| variant | hit rate | IO cmds | IO in flight | utilization | lag (us) | lookup ns/access | counters ns/access | slowdown cold | slowdown warm | inst. bam/direct | top stall, direct | top stall, bam |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |
| 01_cuvs_refine/refine | 0.938 | 259 | 11.4 | 0.68 | 2.1 | 0.1 | off | 5.58 | 1.94 | 14.63 | long scoreboard 42% | long scoreboard 39% |
| 02_cuvs_ivf_flat/ivf_flat | 0.996 | 304 | 6.3 | 0.37 | 2.0 | 0.1 | off | 4.50 | 2.99 | 9.14 | long scoreboard 58% | long scoreboard 45% |
| 03_cuvs_cagra/graph_search | 0.996 | 486 | 0.8 | 0.04 | 1.6 | 2.9 | off | 4.84 | 4.71 | 2.65 | long scoreboard 43% | long scoreboard 44% |
| 04_cudf_filter_gather/filter_gather | 0.490 | 514 | 15.0 | 0.91 | 4.3 | 0.2 | off | 7.67 | 1.20 | 18.03 | long scoreboard 37% | long scoreboard 42% |
| 05_cudf_join_gather/join_gather | 0.904 | 652 | 11.4 | 0.68 | 2.1 | 0.1 | off | 7.80 | 1.38 | 12.53 | long scoreboard 56% | long scoreboard 40% |
| 06_cugraph_sample_gather/online | 0.921 | 6 | 0.4 | 0.02 | 1.5 | 26.7 | off | 2.00 | 1.54 | – | long scoreboard 34% | – |
| 06_cugraph_sample_gather/replay | 0.932 | 4 | 1.1 | 0.05 | 1.5 | 3.6 | off | 1.83 | 1.33 | – | long scoreboard 52% | – |
| 07_nvcomp_decompress/fixture | 0.911 | 5 | 0.5 | 0.02 | 1.5 | 11.6 | off | 1.62 | 1.09 | – | wait 54% | – |
| 07_nvcomp_decompress/text | 0.958 | 106 | 2.2 | 0.11 | 1.5 | 6.2 | off | 1.16 | 1.08 | – | wait 48% | – |
| 08_cuvs_bruteforce_knn/knn | 0.969 | 262 | 10.1 | 0.60 | 1.9 | 0.1 | off | 2.10 | 1.18 | 1.64 | long scoreboard 47% | long scoreboard 42% |
| 09_cudf_groupby_agg/groupby | 0.938 | 264 | 9.6 | 0.57 | 1.9 | 0.2 | off | 3.56 | 1.34 | – | long scoreboard 42% | long scoreboard 35% |
| 10_cuml_kmeans_assign/kmeans_assign | 0.969 | 262 | 10.2 | 0.61 | 1.9 | 0.2 | off | 4.02 | 1.96 | 1.67 | long scoreboard 48% | long scoreboard 42% |
| 11_faiss_ivfpq/ivf_pq | 0.987 | 19 | 1.4 | 0.07 | 1.5 | 0.1 | off | 1.72 | 1.02 | – | long scoreboard 57% | – |
| 12_cudf_sort/sort_gather | 0.986 | 658 | 0.7 | 0.04 | 17.0* | 1.1 | off | 3.68 | 1.13 | 31.42 | long scoreboard 60% | long scoreboard 80% |
| 13_cudf_strings/strings_match | 0.977 | 42 | 6.6 | 0.39 | 1.7 | 15.1 | off | 10.49 | 16.49 | – | wait 51% | long scoreboard 47% |
| 14_cudf_csv_decode/csv_decode | 0.996 | 23 | 6.4 | 0.37 | 1.7 | 0.6 | off | 2.81 | 3.81 | – | wait 28% | long scoreboard 32% |
| 15_cugraph_bfs/bfs | 0.947 | 68 | 1.2 | 0.07 | 1.7 | 0.2 | off | 0.98 | 1.00 | – | long scoreboard 44% | – |
| 16_cugraph_pagerank_cc/components | 0.987 | 65 | 10.9 | 0.64 | 1.9 | 0.0 | off | 0.79 | 1.00 | – | long scoreboard 45% | – |
| 16_cugraph_pagerank_cc/pagerank | 1.000 | 65 | 10.9 | 0.64 | 1.8 | 0.9 | off | 4.25 | 4.15 | 4.27 | long scoreboard 42% | long scoreboard 42% |
| 17_cugraph_louvain_modularity/leiden | 0.949 | 65 | 11.1 | 0.65 | 1.8 | 1.0 | off | 2.68 | 2.77 | – | long scoreboard 48% | – |
| 17_cugraph_louvain_modularity/louvain | 0.950 | 65 | 10.9 | 0.64 | 1.8 | 1.0 | off | 2.60 | 2.94 | – | long scoreboard 45% | long scoreboard 40% |
| 17_cugraph_louvain_modularity/louvain_level0 | 0.998 | 65 | 10.8 | 0.64 | 1.9 | 2.0 | off | 1.16 | 1.15 | – | long scoreboard 37% | – |
| 18_cuml_dbscan/dbscan | 1.000 | 4 | 1.1 | 0.05 | 1.3 | 2.8 | off | 7.26 | 7.46 | – | long scoreboard 60% | long scoreboard 50% |
| 19_cuml_pca_scaler/pca | 0.984 | 264 | 7.7 | 0.45 | 2.0 | 0.5 | off | 5.45 | 4.55 | 1.37 | wait 34% | long scoreboard 43% |
| 19_cuml_pca_scaler/scaler | 0.990 | 266 | 7.4 | 0.43 | 2.0 | 0.5 | off | 10.81 | 12.57 | 11.16 | wait 31% | long scoreboard 46% |
| 20_cuml_umap_knn_graph/knn_graph | 0.969 | 33 | 8.9 | 0.52 | 1.6 | 0.5 | off | 1.51 | 1.05 | 0.98 | long scoreboard 66% | long scoreboard 65% |
| 21_cuspatial_pip_join/grid_build | 0.969 | 34 | 3.9 | 0.22 | 1.5 | 0.5 | off | 0.99 | 1.01 | – | long scoreboard 42% | – |
| 21_cuspatial_pip_join/grid_join | 0.989 | 31 | 2.5 | 0.14 | 1.5 | 5.7 | off | 1.92 | 1.37 | – | wait 38% | – |
| 21_cuspatial_pip_join/pip_join | 1.000 | 4 | 0.4 | 0.01 | 1.4 | 9.3 | off | 3.32 | 3.48 | 9.25 | long scoreboard 41% | long scoreboard 54% |
| 22_dataframe_query/partitioned | 0.937 | 952 | 3.2 | 0.18 | 1.5 | 0.4 | off | 11.34 | 1.61 | 66.08 | long scoreboard 5% | long scoreboard 37% |
| 22_dataframe_query/single | 0.946 | 934 | 9.3 | 0.55 | 2.0 | 0.0 | off | 3.42 | 1.06 | 75.03 | lg throttle 44% | long scoreboard 47% |
| 23_nvcomp_codecs/lz4_encode | 0.938 | 272 | 2.0 | 0.11 | 1.4 | 4.3 | off | 1.18 | 1.08 | – | wait 45% | – |
| 23_nvcomp_codecs/snappy_decode | 0.960 | 97 | 2.0 | 0.10 | 1.4 | 6.2 | off | 1.14 | 1.07 | – | wait 45% | – |
| 24_dali_resize_normalize/resize_normalize | 0.996 | 62 | 10.7 | 0.63 | 1.8 | 0.1 | off | 3.44 | 4.54 | – | wait 24% | long scoreboard 38% |
| 25_cuvs_ivf_build/ivf_build | 0.984 | 262 | 8.9 | 0.53 | 1.9 | 0.0 | off | 1.20 | 1.00 | 1.35 | long scoreboard 47% | long scoreboard 44% |
| 26_cuvs_quantize/binary | 0.969 | 262 | 11.5 | 0.68 | 1.9 | 0.1 | off | 7.39 | 3.75 | 14.04 | long scoreboard 53% | long scoreboard 36% |
| 26_cuvs_quantize/scalar | 0.969 | 269 | 8.7 | 0.51 | 1.7 | 0.1 | off | 9.89 | 2.95 | 10.19 | long scoreboard 37% | long scoreboard 39% |
| 27_cudf_transform_rolling/rolling | 0.997 | 133 | 6.9 | 0.41 | 1.9 | 0.1 | off | 7.55 | 11.25 | – | long scoreboard 23% | long scoreboard 33% |
| 27_cudf_transform_rolling/transform | 0.961 | 546 | 9.2 | 0.54 | 2.1 | 0.2 | off | 18.12 | 6.85 | – | long scoreboard 63% | long scoreboard 48% |
| 28_cugraph_triangle_jaccard/jaccard | 0.999 | 65 | 11.0 | 0.65 | 1.8 | 6.2 | off | 109.38 | 144.86 | 29.32 | wait 35% | long scoreboard 57% |
| 28_cugraph_triangle_jaccard/triangles | 0.999 | 65 | 10.5 | 0.62 | 1.8 | 32.7 | off | 102.62 | 114.23 | – | wait 35% | long scoreboard 53% |
| 29_cuml_onehot_tfidf/onehot | 0.938 | 393 | 12.3 | 0.73 | 1.9 | 0.1 | off | 8.06 | 2.29 | – | long scoreboard 49% | long scoreboard 39% |
| 29_cuml_onehot_tfidf/tfidf | 0.952 | 42 | 7.3 | 0.42 | 1.8 | 21.1 | off | 1.44 | 1.48 | – | wait 48% | – |
| 30_cuspatial_linestring_trajectory/nearest_linestring | 0.938 | 34 | 3.9 | 0.23 | 1.6 | 1.0 | off | 1.59 | 1.11 | 0.84 | wait 56% | wait 47% |
| 30_cuspatial_linestring_trajectory/trajectory | 0.978 | 135 | 0.4 | 0.02 | 5.5* | 46.3 | off | 2.78 | 2.63 | – | long scoreboard 53% | – |
| 31_nvcomp_crc32/crc32 | 0.996 | 258 | 12.4 | 0.75 | 7.9* | 9.2 | off | 8.57 | 8.04 | – | wait 42% | – |
| 31_nvcomp_crc32/crc32c | 0.996 | 258 | 11.9 | 0.72 | 7.8* | 9.2 | off | 8.58 | 8.06 | – | wait 42% | – |
