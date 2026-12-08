| Row | A100 | Post-dominator stack | ITS |
| --- | ---: | ---: | ---: |
| `blk512_ideal_t1_r16 (per read_data)` | 32.9 µs | 30.3 (0.921) | 32.1 (0.977) |
| `blk512_ideal_t32_r16` | 3,882.0 µs | 1,180.2 (0.304) | 3,857.0 (0.994) |
| `blk512_optane_t32_r16` | 3,836.9 µs | 1,480.6 (0.386) | 4,229.5 (1.102) |
| `blk512_ideal_t1024_r16` | 4,792.3 µs | 1,092.9 (0.228) | 4,973.1 (1.038) |
| `blk512_optane_t1024_r16` | 6,094.9 µs | 3,367.9 (0.553) | 6,099.4 (1.001) |

| queue_bench, µs a command | A100 | Post-dominator stack | ITS |
| --- | ---: | ---: | ---: |
| lane1, submit | 6.0 | 6.5 | 6.1 |
| lane1, poll_detect | 1.1 | 1.9 | 0.8 |
| lane1, dequeue | 6.2 | 6.0 | 5.8 |
| lane1, total | 16.4 | 14.1 | 15.0 |
| warp1q32, submit | 24.5 | 23.3 | 35.7 |
| warp1q32, poll_detect | 55.4 | 8.9 | 53.9 |
| warp1q32, dequeue | 71.7 | 21.3 | 77.0 |
| warp1q32, total | 174.2 | 53.3 | 193.7 |

Hit probe (one warp, one page), cycles a step: A100 4,080, post-dominator stack 3,500, ITS 3,156.

| Framework variant, bam mode | A100 kernels µs (nsys, both passes) | Simulator µs | Ratio | Warm pass ratio |
| --- | ---: | ---: | ---: | ---: |
| 01_cuvs_refine/refine | 326.3 | 326.2 | 1.00 | 0.93 |
| 02_cuvs_ivf_flat/ivf_flat | 990.7 | 938.0 | 0.95 | 0.92 |
| 03_cuvs_cagra/graph_search | 23,710.4 | 19,412.2 | 0.82 | 0.82 |
| 04_cudf_filter_gather/filter_gather | 485.4 | 500.6 | 1.03 | 1.04 |
| 05_cudf_join_gather/join_gather | 749.3 | 759.8 | 1.01 | 1.06 |
| 06_cugraph_sample_gather/online | 270.0 | 367.8 | 1.36 | 1.25 |
| 06_cugraph_sample_gather/replay | 85.2 | 90.4 | 1.06 | 0.77 |
| 07_nvcomp_decompress/fixture | 414.2 | 394.1 | 0.95 | 0.89 |
| 07_nvcomp_decompress/text | 8,321.6 | 6,880.5 | 0.83 | 0.82 |
| 08_cuvs_bruteforce_knn/knn | 728.1 | 764.3 | 1.05 | 1.07 |
| 09_cudf_groupby_agg/groupby | 491.7 | 499.3 | 1.02 | 0.93 |
| 10_cuml_kmeans_assign/kmeans_assign | 435.6 | 426.6 | 0.98 | 1.03 |
| 11_faiss_ivfpq/ivf_pq | 417.3 | 446.3 | 1.07 | 1.17 |
| 12_cudf_sort/sort_gather | 12,000.9 | 5,234.1 | 0.44 | 0.64 |
| 13_cudf_strings/strings_match | 1,369.2 | 1,259.4 | 0.92 | 0.92 |
| 14_cudf_csv_decode/csv_decode | 344.0 | 293.0 | 0.85 | 0.77 |
| 15_cugraph_bfs/bfs | 430.9 | 407.7 | 0.95 | 0.07 |
| 16_cugraph_pagerank_cc/components | 476.4 | 381.5 | 0.80 | 0.12 |
| 16_cugraph_pagerank_cc/pagerank | 8,119.4 | 7,674.1 | 0.95 | 0.96 |
| 17_cugraph_louvain_modularity/leiden | 157.6 | 168.8 | 1.07 | 0.82 |
| 17_cugraph_louvain_modularity/louvain | 158.2 | 167.4 | 1.06 | 0.81 |
| 17_cugraph_louvain_modularity/louvain_level0 | 25,098.6 | 19,089.3 | 0.76 | 0.61 |
| 18_cuml_dbscan/dbscan | 25,406.2 | 22,301.2 | 0.88 | 0.78 |
| 19_cuml_pca_scaler/pca | 1,003.6 | 944.2 | 0.94 | 0.93 |
| 19_cuml_pca_scaler/scaler | 1,144.3 | 1,071.6 | 0.94 | 0.88 |
| 20_cuml_umap_knn_graph/knn_graph | 897.8 | 842.8 | 0.94 | 1.10 |
| 21_cuspatial_pip_join/grid_build | 2,030.8 | 1,791.5 | 0.88 | 0.75 |
| 21_cuspatial_pip_join/grid_join | 965.9 | 824.6 | 0.85 | 0.77 |
| 21_cuspatial_pip_join/pip_join | 5,413.4 | 4,473.9 | 0.83 | 0.77 |
| 22_dataframe_query/partitioned | 4,048.8 | 3,914.4 | 0.97 | 1.04 |
| 22_dataframe_query/single | 1,504.1 | 1,356.7 | 0.90 | 0.95 |
| 23_nvcomp_codecs/lz4_encode | 16,636.3 | 13,709.7 | 0.82 | 0.82 |
| 23_nvcomp_codecs/snappy_decode | 8,627.2 | 7,586.4 | 0.88 | 0.88 |
| 24_dali_resize_normalize/resize_normalize | 189.4 | 168.2 | 0.89 | 0.77 |
| 25_cuvs_ivf_build/ivf_build | 2,084.5 | 1,861.6 | 0.89 | 0.74 |
| 26_cuvs_quantize/binary | 311.7 | 315.7 | 1.01 | 0.73 |
| 26_cuvs_quantize/scalar | 408.7 | 377.3 | 0.92 | 0.72 |
| 27_cudf_transform_rolling/rolling | 386.3 | 363.9 | 0.94 | 0.79 |
| 27_cudf_transform_rolling/transform | 776.2 | 778.5 | 1.00 | 0.48 |
| 28_cugraph_triangle_jaccard/jaccard | 32,797.8 | 11,615.8 | 0.35 | 0.40 |
| 28_cugraph_triangle_jaccard/triangles | 61,891.1 | 36,435.0 | 0.59 | 0.56 |
| 29_cuml_onehot_tfidf/onehot | 416.9 | 386.7 | 0.93 | 0.79 |
| 29_cuml_onehot_tfidf/tfidf | 2,883.6 | 2,256.8 | 0.78 | 0.71 |
| 30_cuspatial_linestring_trajectory/nearest_linestring | 432.1 | 544.8 | 1.26 | 1.37 |
| 30_cuspatial_linestring_trajectory/trajectory | 15,439.2 | 10,480.2 | 0.68 | 0.67 |
| 31_nvcomp_crc32/crc32 | 3,154.5 | 2,195.7 | 0.70 | 0.69 |
| 31_nvcomp_crc32/crc32c | 3,121.9 | 2,189.9 | 0.70 | 0.68 |
| 47 variants, median / geomean | | | 0.93 / 0.88 | 0.81 / 0.75 |
