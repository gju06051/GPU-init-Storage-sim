### bam

Reference `off`; against it: all kernels (both passes) and the warm pass.

| Runs | Variants | Kernels sim/A100: median / geomean | Rel. MSE | MAPE % | Kernels vs ref: median (min–max) | Moved > 1 % | Warm pass vs ref: median (min–max) | Moved > 1 % | Same cycles |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `off` | 47 | 0.93 / 0.88 | 0.039 | 14.1 | – | – | – | – | – |
| `l1` | 47 | 0.94 / 0.89 | 0.040 | 14.7 | 1.001 (0.863–1.102) | 20 | 1.000 (0.991–1.058) | 2 | 0 / 47 |
| `on` | 47 | 0.94 / 0.89 | 0.040 | 14.2 | 1.004 (0.964–1.102) | 19 | 1.000 (0.981–1.058) | 6 | 0 / 47 |
| `snapshot` | 47 | 0.93 / 0.88 | 0.039 | 14.1 | 1.000 (1.000–1.000) | 0 | 1.000 (1.000–1.000) | 0 | 47 / 47 |

| Case / variant | A100 kernels µs | `off` sim/A100 | `l1` sim/A100 | `on` sim/A100 | `snapshot` sim/A100 | `l1` kernels / warm vs ref | `on` kernels / warm vs ref | `snapshot` kernels / warm vs ref |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 17_cugraph_louvain_modularity/leiden | 158 | 1.07 | 1.18 | 1.18 | 1.07 | 1.102 / 1.002 | 1.102 / 1.002 | 1.000 / 1.000 = |
| 17_cugraph_louvain_modularity/louvain | 158 | 1.06 | 1.17 | 1.17 | 1.06 | 1.102 / 1.001 | 1.102 / 1.001 | 1.000 / 1.000 = |
| 10_cuml_kmeans_assign/kmeans_assign | 436 | 0.98 | 0.97 | 1.02 | 0.98 | 0.995 / 0.993 | 1.041 / 0.995 | 1.000 / 1.000 = |
| 26_cuvs_quantize/scalar | 409 | 0.92 | 0.80 | 0.96 | 0.92 | 0.863 / 0.991 | 1.040 / 1.010 | 1.000 / 1.000 = |
| 26_cuvs_quantize/binary | 312 | 1.01 | 0.96 | 0.98 | 1.01 | 0.949 / 1.000 | 0.964 / 0.995 | 1.000 / 1.000 = |
| 27_cudf_transform_rolling/rolling | 386 | 0.94 | 0.97 | 0.97 | 0.94 | 1.024 / 0.995 | 1.034 / 1.009 | 1.000 / 1.000 = |
| 22_dataframe_query/single | 1,504 | 0.90 | 0.93 | 0.93 | 0.90 | 1.030 / 1.000 | 1.030 / 1.000 | 1.000 / 1.000 = |
| 06_cugraph_sample_gather/replay | 85 | 1.06 | 1.04 | 1.04 | 1.06 | 0.975 / 0.999 | 0.975 / 0.999 | 1.000 / 1.000 = |
| 02_cuvs_ivf_flat/ivf_flat | 991 | 0.95 | 0.96 | 0.97 | 0.95 | 1.018 / 0.994 | 1.024 / 0.994 | 1.000 / 1.000 = |
| 05_cudf_join_gather/join_gather | 749 | 1.01 | 1.07 | 1.04 | 1.01 | 1.055 / 1.002 | 1.021 / 0.996 | 1.000 / 1.000 = |
| 09_cudf_groupby_agg/groupby | 492 | 1.02 | 1.03 | 1.03 | 1.02 | 1.015 / 1.058 | 1.018 / 1.058 | 1.000 / 1.000 = |
| 29_cuml_onehot_tfidf/tfidf | 2,884 | 0.78 | 0.80 | 0.80 | 0.78 | 1.018 / 1.003 | 1.018 / 1.003 | 1.000 / 1.000 = |
| 19_cuml_pca_scaler/pca | 1,004 | 0.94 | 0.96 | 0.96 | 0.94 | 1.016 / 1.000 | 1.016 / 1.000 | 1.000 / 1.000 = |
| 03_cuvs_cagra/graph_search | 23,710 | 0.82 | 0.83 | 0.83 | 0.82 | 1.015 / 1.015 | 1.015 / 1.015 | 1.000 / 1.000 = |
| 24_dali_resize_normalize/resize_normalize | 189 | 0.89 | 0.90 | 0.90 | 0.89 | 1.015 / 1.001 | 1.015 / 1.000 | 1.000 / 1.000 = |
| 19_cuml_pca_scaler/scaler | 1,144 | 0.94 | 0.95 | 0.95 | 0.94 | 1.014 / 1.001 | 1.014 / 1.000 | 1.000 / 1.000 = |
| 15_cugraph_bfs/bfs | 431 | 0.95 | 0.95 | 0.96 | 0.95 | 1.000 / 1.003 | 1.013 / 0.999 | 1.000 / 1.000 = |
| 28_cugraph_triangle_jaccard/jaccard | 32,798 | 0.35 | 0.35 | 0.35 | 0.35 | 1.000 / 1.000 | 0.988 / 0.990 | 1.000 / 1.000 = |
| 04_cudf_filter_gather/filter_gather | 485 | 1.03 | 1.04 | 1.04 | 1.03 | 1.010 / 1.002 | 1.010 / 1.002 | 1.000 / 1.000 = |
| 12_cudf_sort/sort_gather | 12,001 | 0.44 | 0.44 | 0.44 | 0.44 | 1.016 / 1.000 | 1.010 / 1.023 | 1.000 / 1.000 = |
| 22_dataframe_query/partitioned | 4,049 | 0.97 | 0.96 | 0.98 | 0.97 | 0.994 / 1.000 | 1.009 / 1.000 | 1.000 / 1.000 = |
| 21_cuspatial_pip_join/grid_build | 2,031 | 0.88 | 0.88 | 0.89 | 0.88 | 1.000 / 1.000 | 1.008 / 1.008 | 1.000 / 1.000 = |
| 23_nvcomp_codecs/lz4_encode | 16,636 | 0.82 | 0.83 | 0.83 | 0.82 | 1.008 / 1.000 | 1.008 / 1.000 | 1.000 / 1.000 = |
| 27_cudf_transform_rolling/transform | 776 | 1.00 | 0.94 | 1.00 | 1.00 | 0.939 / 0.999 | 0.994 / 0.993 | 1.000 / 1.000 = |
| 25_cuvs_ivf_build/ivf_build | 2,085 | 0.89 | 0.89 | 0.89 | 0.89 | 0.998 / 1.000 | 0.995 / 1.000 | 1.000 / 1.000 = |
| 07_nvcomp_decompress/text | 8,322 | 0.83 | 0.83 | 0.83 | 0.83 | 1.004 / 1.000 | 1.004 / 1.000 | 1.000 / 1.000 = |
| 30_cuspatial_linestring_trajectory/trajectory | 15,439 | 0.68 | 0.68 | 0.68 | 0.68 | 0.996 / 1.000 | 0.996 / 1.000 | 1.000 / 1.000 = |
| 21_cuspatial_pip_join/grid_join | 966 | 0.85 | 0.85 | 0.85 | 0.85 | 0.996 / 1.000 | 0.996 / 1.000 | 1.000 / 1.000 = |
| 16_cugraph_pagerank_cc/components | 476 | 0.80 | 0.80 | 0.80 | 0.80 | 1.003 / 1.004 | 1.004 / 1.007 | 1.000 / 1.000 = |
| 06_cugraph_sample_gather/online | 270 | 1.36 | 1.37 | 1.37 | 1.36 | 1.004 / 1.000 | 1.004 / 1.000 | 1.000 / 1.000 = |
| 31_nvcomp_crc32/crc32c | 3,122 | 0.70 | 0.70 | 0.70 | 0.70 | 1.004 / 1.000 | 1.004 / 1.000 | 1.000 / 1.000 = |
| 08_cuvs_bruteforce_knn/knn | 728 | 1.05 | 1.04 | 1.05 | 1.05 | 0.987 / 1.007 | 1.004 / 1.005 | 1.000 / 1.000 = |
| 29_cuml_onehot_tfidf/onehot | 417 | 0.93 | 0.95 | 0.93 | 0.93 | 1.023 / 1.006 | 1.004 / 0.981 | 1.000 / 1.000 = |
| 01_cuvs_refine/refine | 326 | 1.00 | 1.00 | 1.00 | 1.00 | 0.998 / 0.997 | 0.997 / 0.997 | 1.000 / 1.000 = |
| 20_cuml_umap_knn_graph/knn_graph | 898 | 0.94 | 0.94 | 0.94 | 0.94 | 1.003 / 1.007 | 1.003 / 1.007 | 1.000 / 1.000 = |
| 21_cuspatial_pip_join/pip_join | 5,413 | 0.83 | 0.83 | 0.83 | 0.83 | 1.001 / 1.003 | 1.002 / 1.002 | 1.000 / 1.000 = |
| 17_cugraph_louvain_modularity/louvain_level0 | 25,099 | 0.76 | 0.76 | 0.76 | 0.76 | 1.001 / 1.000 | 1.001 / 1.000 | 1.000 / 1.000 = |
| 18_cuml_dbscan/dbscan | 25,406 | 0.88 | 0.88 | 0.88 | 0.88 | 1.001 / 1.001 | 1.001 / 1.000 | 1.000 / 1.000 = |
| 11_faiss_ivfpq/ivf_pq | 417 | 1.07 | 1.07 | 1.07 | 1.07 | 1.000 / 1.002 | 0.999 / 1.000 | 1.000 / 1.000 = |
| 28_cugraph_triangle_jaccard/triangles | 61,891 | 0.59 | 0.59 | 0.59 | 0.59 | 1.000 / 1.000 | 0.999 / 1.000 | 1.000 / 1.000 = |
| 30_cuspatial_linestring_trajectory/nearest_linestring | 432 | 1.26 | 1.26 | 1.26 | 1.26 | 1.001 / 1.000 | 1.001 / 1.000 | 1.000 / 1.000 = |
| 31_nvcomp_crc32/crc32 | 3,154 | 0.70 | 0.70 | 0.70 | 0.70 | 1.001 / 1.000 | 1.001 / 1.000 | 1.000 / 1.000 = |
| 16_cugraph_pagerank_cc/pagerank | 8,119 | 0.95 | 0.95 | 0.95 | 0.95 | 1.001 / 1.000 | 1.000 / 1.000 | 1.000 / 1.000 = |
| 14_cudf_csv_decode/csv_decode | 344 | 0.85 | 0.85 | 0.85 | 0.85 | 0.998 / 0.997 | 1.000 / 0.999 | 1.000 / 1.000 = |
| 13_cudf_strings/strings_match | 1,369 | 0.92 | 0.92 | 0.92 | 0.92 | 1.000 / 1.001 | 1.000 / 1.001 | 1.000 / 1.000 = |
| 07_nvcomp_decompress/fixture | 414 | 0.95 | 0.95 | 0.95 | 0.95 | 1.000 / 1.000 | 1.000 / 1.000 | 1.000 / 1.000 = |
| 23_nvcomp_codecs/snappy_decode | 8,627 | 0.88 | 0.88 | 0.88 | 0.88 | 1.000 / 1.000 | 1.000 / 1.000 | 1.000 / 1.000 = |

`=`: every kernel's cycles the same as the reference's.

Model counters: copy turns taken / shared, replies held behind turns (their cycles, thousands), misses orphaned by an acquire's L1 invalidation.

| Case / variant | `l1` turns / shared | `l1` held (kcycles) | `l1` orphaned | `on` turns / shared | `on` held (kcycles) | `on` orphaned |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 01_cuvs_refine/refine | 0 / 0 | 0 (0) | 15,374 | 6,582 / 2,537 | 62 (6) | 15,484 |
| 02_cuvs_ivf_flat/ivf_flat | 0 / 0 | 0 (0) | 104,258 | 100,696 / 11,602 | 949 (71) | 87,457 |
| 03_cuvs_cagra/graph_search | 0 / 0 | 0 (0) | 148,884 | 180,945 / 8,935 | 0 (0) | 148,884 |
| 04_cudf_filter_gather/filter_gather | 0 / 0 | 0 (0) | 31,092 | 9,592 / 3,892 | 0 (0) | 31,092 |
| 05_cudf_join_gather/join_gather | 0 / 0 | 0 (0) | 51,151 | 36,371 / 19,169 | 5 (0) | 52,127 |
| 06_cugraph_sample_gather/online | 0 / 0 | 0 (0) | 33 | 78 / 30 | 0 (0) | 33 |
| 06_cugraph_sample_gather/replay | 0 / 0 | 0 (0) | 29 | 48 / 20 | 0 (0) | 29 |
| 07_nvcomp_decompress/fixture | 0 / 0 | 0 (0) | 51 | 146 / 27 | 0 (0) | 51 |
| 07_nvcomp_decompress/text | 0 / 0 | 0 (0) | 1,685 | 8,008 / 1,173 | 0 (0) | 1,685 |
| 08_cuvs_bruteforce_knn/knn | 0 / 0 | 0 (0) | 13,857 | 14,738 / 9,904 | 60 (9) | 14,352 |
| 09_cudf_groupby_agg/groupby | 0 / 0 | 0 (0) | 6,671 | 43,185 / 16,816 | 9 (0) | 5,672 |
| 10_cuml_kmeans_assign/kmeans_assign | 0 / 0 | 0 (0) | 20,953 | 8,482 / 5,872 | 63 (7) | 21,121 |
| 11_faiss_ivfpq/ivf_pq | 0 / 0 | 0 (0) | 20,475 | 27,795 / 11,508 | 94 (19) | 20,938 |
| 12_cudf_sort/sort_gather | 0 / 0 | 0 (0) | 668,345 | 311,731 / 23,350 | 178,870 (2,152,205) | 580,261 |
| 13_cudf_strings/strings_match | 0 / 0 | 0 (0) | 1,386 | 12,616 / 723 | 25 (2) | 1,386 |
| 14_cudf_csv_decode/csv_decode | 0 / 0 | 0 (0) | 1,472 | 2,547 / 316 | 49 (10) | 1,523 |
| 15_cugraph_bfs/bfs | 0 / 0 | 0 (0) | 2,647 | 3,852 / 858 | 259 (49) | 2,826 |
| 16_cugraph_pagerank_cc/components | 0 / 0 | 0 (0) | 8,792 | 5,410 / 809 | 80 (10) | 8,727 |
| 16_cugraph_pagerank_cc/pagerank | 0 / 0 | 0 (0) | 60,606 | 61,948 / 5,371 | 157 (12) | 60,787 |
| 17_cugraph_louvain_modularity/leiden | 0 / 0 | 0 (0) | 5,356 | 2,248 / 661 | 0 (0) | 5,356 |
| 17_cugraph_louvain_modularity/louvain | 0 / 0 | 0 (0) | 5,302 | 2,248 / 661 | 0 (0) | 5,302 |
| 17_cugraph_louvain_modularity/louvain_level0 | 0 / 0 | 0 (0) | 32,207 | 33,395 / 1,552 | 97 (9) | 32,503 |
| 18_cuml_dbscan/dbscan | 0 / 0 | 0 (0) | 298 | 25,128 / 128 | 23 (1) | 294 |
| 19_cuml_pca_scaler/pca | 0 / 0 | 0 (0) | 3,734 | 35,270 / 18,680 | 0 (0) | 3,734 |
| 19_cuml_pca_scaler/scaler | 0 / 0 | 0 (0) | 6,072 | 23,483 / 6,358 | 225 (40) | 6,070 |
| 20_cuml_umap_knn_graph/knn_graph | 0 / 0 | 0 (0) | 789 | 14,521 / 10,208 | 1 (0) | 789 |
| 21_cuspatial_pip_join/grid_build | 0 / 0 | 0 (0) | 7,067 | 10,159 / 2,251 | 5,054 (18,486) | 7,978 |
| 21_cuspatial_pip_join/grid_join | 0 / 0 | 0 (0) | 3,566 | 3,287 / 451 | 3 (0) | 3,512 |
| 21_cuspatial_pip_join/pip_join | 0 / 0 | 0 (0) | 7,282 | 41,399 / 582 | 2,109 (353) | 6,644 |
| 22_dataframe_query/partitioned | 0 / 0 | 0 (0) | 10,782 | 18,991 / 14,176 | 37 (2) | 11,294 |
| 22_dataframe_query/single | 0 / 0 | 0 (0) | 22,128 | 23,163 / 15,568 | 11 (1) | 22,009 |
| 23_nvcomp_codecs/lz4_encode | 0 / 0 | 0 (0) | 1,725 | 24,463 / 4,032 | 0 (0) | 1,725 |
| 23_nvcomp_codecs/snappy_decode | 0 / 0 | 0 (0) | 1,383 | 8,323 / 970 | 0 (0) | 1,383 |
| 24_dali_resize_normalize/resize_normalize | 0 / 0 | 0 (0) | 4,696 | 6,167 / 1,020 | 196 (25) | 4,811 |
| 25_cuvs_ivf_build/ivf_build | 0 / 0 | 0 (0) | 19,762 | 15,753 / 8,178 | 132 (18) | 19,714 |
| 26_cuvs_quantize/binary | 0 / 0 | 0 (0) | 8,226 | 6,657 / 4,090 | 70 (11) | 8,007 |
| 26_cuvs_quantize/scalar | 0 / 0 | 0 (0) | 8,916 | 6,637 / 4,144 | 268 (67) | 9,079 |
| 27_cudf_transform_rolling/rolling | 0 / 0 | 0 (0) | 11,163 | 11,077 / 1,602 | 298 (38) | 11,543 |
| 27_cudf_transform_rolling/transform | 0 / 0 | 0 (0) | 17,445 | 12,549 / 8,192 | 222 (317) | 17,924 |
| 28_cugraph_triangle_jaccard/jaccard | 0 / 0 | 0 (0) | 202,508 | 1,182,199 / 64,121 | 286,021 (318,376) | 349,335 |
| 28_cugraph_triangle_jaccard/triangles | 0 / 0 | 0 (0) | 57,439 | 517,167 / 25,706 | 60,920 (183,361) | 87,777 |
| 29_cuml_onehot_tfidf/onehot | 0 / 0 | 0 (0) | 22,280 | 8,043 / 6,024 | 9 (1) | 21,423 |
| 29_cuml_onehot_tfidf/tfidf | 0 / 0 | 0 (0) | 24,150 | 16,443 / 1,161 | 5 (0) | 24,150 |
| 30_cuspatial_linestring_trajectory/nearest_linestring | 0 / 0 | 0 (0) | 408 | 821 / 528 | 0 (0) | 408 |
| 30_cuspatial_linestring_trajectory/trajectory | 0 / 0 | 0 (0) | 1,051 | 47,660 / 16,372 | 2 (0) | 1,051 |
| 31_nvcomp_crc32/crc32 | 0 / 0 | 0 (0) | 1,235 | 56,494 / 23,011 | 0 (0) | 1,235 |
| 31_nvcomp_crc32/crc32c | 0 / 0 | 0 (0) | 1,272 | 56,492 / 23,013 | 0 (0) | 1,272 |

### direct

Reference `off`; against it: all kernels (both passes) and the warm pass.

| Runs | Variants | Kernels sim/A100: median / geomean | Rel. MSE | MAPE % | Kernels vs ref: median (min–max) | Moved > 1 % | Warm pass vs ref: median (min–max) | Moved > 1 % | Same cycles |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `off` | 47 | 0.92 / 0.94 | 0.031 | 15.1 | – | – | – | – | – |
| `on` | 47 | 0.92 / 0.94 | 0.031 | 15.1 | 1.000 (0.996–1.035) | 1 | 1.000 (0.988–1.069) | 2 | 45 / 47 |
| `snapshot` | 47 | 0.92 / 0.94 | 0.031 | 15.1 | 1.000 (0.995–1.000) | 0 | 1.000 (0.997–1.000) | 0 | 46 / 47 |

| Case / variant | A100 kernels µs | `off` sim/A100 | `on` sim/A100 | `snapshot` sim/A100 | `on` kernels / warm vs ref | `snapshot` kernels / warm vs ref |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 15_cugraph_bfs/bfs | 50 | 0.81 | 0.84 | 0.81 | 1.035 / 1.069 | 1.000 / 1.000 = |
| 16_cugraph_pagerank_cc/components | 56 | 0.94 | 0.94 | 0.94 | 0.996 / 0.988 | 1.000 / 1.000 = |
| 01_cuvs_refine/refine | 23 | 1.07 | 1.07 | 1.07 | 1.000 / 1.000 = | 1.000 / 1.000 = |
| 02_cuvs_ivf_flat/ivf_flat | 213 | 1.14 | 1.14 | 1.14 | 1.000 / 1.000 = | 1.000 / 1.000 = |
| 03_cuvs_cagra/graph_search | 4,801 | 0.92 | 0.92 | 0.92 | 1.000 / 1.000 = | 1.000 / 1.000 = |
| 04_cudf_filter_gather/filter_gather | 48 | 0.77 | 0.77 | 0.77 | 1.000 / 1.000 = | 1.000 / 1.000 = |
| 05_cudf_join_gather/join_gather | 94 | 0.86 | 0.86 | 0.86 | 1.000 / 1.000 = | 1.000 / 1.000 = |
| 06_cugraph_sample_gather/online | 82 | 1.00 | 1.00 | 1.00 | 1.000 / 1.000 = | 1.000 / 1.000 = |
| 06_cugraph_sample_gather/replay | 9 | 0.92 | 0.92 | 0.92 | 1.000 / 1.000 = | 1.000 / 1.000 = |
| 07_nvcomp_decompress/fixture | 277 | 0.91 | 0.91 | 0.91 | 1.000 / 1.000 = | 1.000 / 1.000 = |
| 07_nvcomp_decompress/text | 7,401 | 0.82 | 0.82 | 0.82 | 1.000 / 1.000 = | 1.000 / 1.000 = |
| 08_cuvs_bruteforce_knn/knn | 372 | 1.07 | 1.07 | 1.07 | 1.000 / 1.000 = | 1.000 / 1.000 = |
| 09_cudf_groupby_agg/groupby | 104 | 0.84 | 0.84 | 0.84 | 1.000 / 1.000 = | 1.000 / 1.000 = |
| 10_cuml_kmeans_assign/kmeans_assign | 83 | 1.26 | 1.26 | 1.26 | 1.000 / 1.000 = | 1.000 / 1.000 = |
| 11_faiss_ivfpq/ivf_pq | 232 | 1.11 | 1.11 | 1.11 | 1.000 / 1.000 = | 1.000 / 1.000 = |
| 12_cudf_sort/sort_gather | 5,300 | 0.70 | 0.70 | 0.70 | 1.000 / 1.000 = | 1.000 / 1.000 = |
| 13_cudf_strings/strings_match | 69 | 0.82 | 0.82 | 0.82 | 1.000 / 1.000 = | 1.000 / 1.000 = |
| 14_cudf_csv_decode/csv_decode | 62 | 0.77 | 0.77 | 0.77 | 1.000 / 1.000 = | 1.000 / 1.000 = |
| 16_cugraph_pagerank_cc/pagerank | 1,323 | 1.06 | 1.06 | 1.05 | 1.000 / 1.000 = | 0.995 / 0.997 |
| 17_cugraph_louvain_modularity/leiden | 20 | 1.02 | 1.02 | 1.02 | 1.000 / 1.000 = | 1.000 / 1.000 = |
| 17_cugraph_louvain_modularity/louvain | 17 | 1.10 | 1.10 | 1.10 | 1.000 / 1.000 = | 1.000 / 1.000 = |
| 17_cugraph_louvain_modularity/louvain_level0 | 23,466 | 0.74 | 0.74 | 0.74 | 1.000 / 1.000 = | 1.000 / 1.000 = |
| 18_cuml_dbscan/dbscan | 776 | 1.07 | 1.07 | 1.07 | 1.000 / 1.000 = | 1.000 / 1.000 = |
| 19_cuml_pca_scaler/pca | 145 | 1.09 | 1.09 | 1.09 | 1.000 / 1.000 = | 1.000 / 1.000 = |
| 19_cuml_pca_scaler/scaler | 56 | 1.08 | 1.08 | 1.08 | 1.000 / 1.000 = | 1.000 / 1.000 = |
| 20_cuml_umap_knn_graph/knn_graph | 657 | 1.26 | 1.26 | 1.26 | 1.000 / 1.000 = | 1.000 / 1.000 = |
| 21_cuspatial_pip_join/grid_build | 1,780 | 0.85 | 0.85 | 0.85 | 1.000 / 1.000 = | 1.000 / 1.000 = |
| 21_cuspatial_pip_join/grid_join | 258 | 1.11 | 1.11 | 1.11 | 1.000 / 1.000 = | 1.000 / 1.000 = |
| 21_cuspatial_pip_join/pip_join | 1,276 | 0.78 | 0.78 | 0.78 | 1.000 / 1.000 = | 1.000 / 1.000 = |
| 22_dataframe_query/partitioned | 481 | 1.13 | 1.13 | 1.13 | 1.000 / 1.000 = | 1.000 / 1.000 = |
| 22_dataframe_query/single | 568 | 0.98 | 0.98 | 0.98 | 1.000 / 1.000 = | 1.000 / 1.000 = |
| 23_nvcomp_codecs/lz4_encode | 14,441 | 0.87 | 0.87 | 0.87 | 1.000 / 1.000 = | 1.000 / 1.000 = |
| 23_nvcomp_codecs/snappy_decode | 7,757 | 0.88 | 0.88 | 0.88 | 1.000 / 1.000 = | 1.000 / 1.000 = |
| 24_dali_resize_normalize/resize_normalize | 13 | 0.78 | 0.78 | 0.78 | 1.000 / 1.000 = | 1.000 / 1.000 = |
| 25_cuvs_ivf_build/ivf_build | 1,654 | 0.85 | 0.85 | 0.85 | 1.000 / 1.000 = | 1.000 / 1.000 = |
| 26_cuvs_quantize/binary | 9 | 0.97 | 0.97 | 0.97 | 1.000 / 1.000 = | 1.000 / 1.000 = |
| 26_cuvs_quantize/scalar | 11 | 0.83 | 0.83 | 0.83 | 1.000 / 1.000 = | 1.000 / 1.000 = |
| 27_cudf_transform_rolling/rolling | 11 | 0.93 | 0.93 | 0.93 | 1.000 / 1.000 = | 1.000 / 1.000 = |
| 27_cudf_transform_rolling/transform | 10 | 0.92 | 0.92 | 0.92 | 1.000 / 1.000 = | 1.000 / 1.000 = |
| 28_cugraph_triangle_jaccard/jaccard | 193 | 0.88 | 0.88 | 0.88 | 1.000 / 1.000 = | 1.000 / 1.000 = |
| 28_cugraph_triangle_jaccard/triangles | 550 | 0.74 | 0.74 | 0.74 | 1.000 / 1.000 = | 1.000 / 1.000 = |
| 29_cuml_onehot_tfidf/onehot | 20 | 0.82 | 0.82 | 0.82 | 1.000 / 1.000 = | 1.000 / 1.000 = |
| 29_cuml_onehot_tfidf/tfidf | 1,759 | 0.77 | 0.77 | 0.77 | 1.000 / 1.000 = | 1.000 / 1.000 = |
| 30_cuspatial_linestring_trajectory/nearest_linestring | 283 | 1.47 | 1.47 | 1.47 | 1.000 / 1.000 = | 1.000 / 1.000 = |
| 30_cuspatial_linestring_trajectory/trajectory | 5,548 | 0.76 | 0.76 | 0.76 | 1.000 / 1.000 = | 1.000 / 1.000 = |
| 31_nvcomp_crc32/crc32 | 337 | 1.26 | 1.26 | 1.26 | 1.000 / 1.000 = | 1.000 / 1.000 = |
| 31_nvcomp_crc32/crc32c | 338 | 1.26 | 1.26 | 1.26 | 1.000 / 1.000 = | 1.000 / 1.000 = |

`=`: every kernel's cycles the same as the reference's.

Model counters: copy turns taken / shared, replies held behind turns (their cycles, thousands), misses orphaned by an acquire's L1 invalidation.

| Case / variant | `on` turns / shared | `on` held (kcycles) | `on` orphaned |
| --- | ---: | ---: | ---: |
| 01_cuvs_refine/refine | 1,920 / 1,662 | 0 (0) | 0 |
| 02_cuvs_ivf_flat/ivf_flat | 12,783 / 11,648 | 0 (0) | 0 |
| 03_cuvs_cagra/graph_search | 9,044 / 8,864 | 0 (0) | 0 |
| 04_cudf_filter_gather/filter_gather | 8,834 / 4,116 | 0 (0) | 0 |
| 05_cudf_join_gather/join_gather | 32,925 / 19,155 | 0 (0) | 0 |
| 06_cugraph_sample_gather/online | 54 / 28 | 0 (0) | 0 |
| 06_cugraph_sample_gather/replay | 33 / 26 | 0 (0) | 0 |
| 07_nvcomp_decompress/fixture | 97 / 27 | 0 (0) | 0 |
| 07_nvcomp_decompress/text | 5,164 / 960 | 0 (0) | 0 |
| 08_cuvs_bruteforce_knn/knn | 10,280 / 8,232 | 0 (0) | 0 |
| 09_cudf_groupby_agg/groupby | 41,246 / 16,867 | 0 (0) | 0 |
| 10_cuml_kmeans_assign/kmeans_assign | 4,136 / 4,136 | 0 (0) | 0 |
| 11_faiss_ivfpq/ivf_pq | 27,897 / 11,465 | 0 (0) | 0 |
| 12_cudf_sort/sort_gather | 69,643 / 13,111 | 0 (0) | 0 |
| 13_cudf_strings/strings_match | 985 / 549 | 0 (0) | 0 |
| 14_cudf_csv_decode/csv_decode | 1,195 / 340 | 0 (0) | 0 |
| 15_cugraph_bfs/bfs | 3,777 / 821 | 2,024 (844) | 0 |
| 16_cugraph_pagerank_cc/components | 5,161 / 832 | 2,319 (460) | 0 |
| 16_cugraph_pagerank_cc/pagerank | 27,581 / 7,041 | 0 (0) | 0 |
| 17_cugraph_louvain_modularity/leiden | 1,542 / 693 | 0 (0) | 0 |
| 17_cugraph_louvain_modularity/louvain | 1,542 / 693 | 0 (0) | 0 |
| 17_cugraph_louvain_modularity/louvain_level0 | 17,196 / 782 | 3 (0) | 0 |
| 18_cuml_dbscan/dbscan | 6,124 / 136 | 0 (0) | 0 |
| 19_cuml_pca_scaler/pca | 22,964 / 18,872 | 0 (0) | 0 |
| 19_cuml_pca_scaler/scaler | 6,588 / 6,412 | 0 (0) | 0 |
| 20_cuml_umap_knn_graph/knn_graph | 14,192 / 9,968 | 0 (0) | 0 |
| 21_cuspatial_pip_join/grid_build | 6,985 / 1,738 | 0 (0) | 0 |
| 21_cuspatial_pip_join/grid_join | 906 / 221 | 0 (0) | 0 |
| 21_cuspatial_pip_join/pip_join | 1,795 / 580 | 0 (0) | 0 |
| 22_dataframe_query/partitioned | 14,336 / 14,336 | 0 (0) | 0 |
| 22_dataframe_query/single | 14,336 / 14,336 | 0 (0) | 0 |
| 23_nvcomp_codecs/lz4_encode | 12,676 / 4,096 | 0 (0) | 0 |
| 23_nvcomp_codecs/snappy_decode | 5,231 / 895 | 0 (0) | 0 |
| 24_dali_resize_normalize/resize_normalize | 2,798 / 984 | 0 (0) | 0 |
| 25_cuvs_ivf_build/ivf_build | 8,691 / 6,428 | 0 (0) | 0 |
| 26_cuvs_quantize/binary | 4,074 / 4,074 | 0 (0) | 0 |
| 26_cuvs_quantize/scalar | 4,088 / 4,088 | 0 (0) | 0 |
| 27_cudf_transform_rolling/rolling | 2,852 / 1,528 | 0 (0) | 0 |
| 27_cudf_transform_rolling/transform | 8,716 / 8,192 | 0 (0) | 0 |
| 28_cugraph_triangle_jaccard/jaccard | 5,026 / 959 | 0 (0) | 0 |
| 28_cugraph_triangle_jaccard/triangles | 3,113 / 553 | 0 (0) | 0 |
| 29_cuml_onehot_tfidf/onehot | 6,302 / 6,168 | 0 (0) | 0 |
| 29_cuml_onehot_tfidf/tfidf | 5,123 / 975 | 0 (0) | 0 |
| 30_cuspatial_linestring_trajectory/nearest_linestring | 665 / 512 | 0 (0) | 0 |
| 30_cuspatial_linestring_trajectory/trajectory | 12,743 / 3,448 | 0 (0) | 0 |
| 31_nvcomp_crc32/crc32 | 8,209 / 5 | 0 (0) | 0 |
| 31_nvcomp_crc32/crc32c | 8,208 / 6 | 0 (0) | 0 |
