| Row | A100 | Post-dominator stack | ITS |
| --- | ---: | ---: | ---: |
| `blk512_ideal_t1_r16 (per read_data)` | 32.9 µs | 30.3 (0.921) | 33.3 (1.011) |
| `blk512_ideal_t32_r16` | 3,882.0 µs | 1,180.2 (0.304) | 3,887.6 (1.001) |
| `blk512_optane_t32_r16` | 3,836.9 µs | 1,480.6 (0.386) | 4,257.1 (1.11) |
| `blk512_ideal_t1024_r16` | 4,792.3 µs | 1,092.9 (0.228) | 5,152.2 (1.075) |
| `blk512_optane_t1024_r16` | 6,094.9 µs | 3,367.9 (0.553) | 5,878.9 (0.965) |

| queue_bench, µs a command | A100 | Post-dominator stack | ITS |
| --- | ---: | ---: | ---: |
| lane1, submit | 6.0 | 6.5 | 6.5 |
| lane1, poll_detect | 1.1 | 1.9 | 0.8 |
| lane1, dequeue | 6.2 | 6.0 | 6.0 |
| lane1, total | 16.4 | 14.1 | 15.7 |
| warp1q32, submit | 24.5 | 23.3 | 36.4 |
| warp1q32, poll_detect | 55.4 | 8.9 | 54.0 |
| warp1q32, dequeue | 71.7 | 21.3 | 77.4 |
| warp1q32, total | 174.2 | 53.3 | 195.3 |

Hit probe (one warp, one page), cycles a step: A100 4,080, post-dominator stack 3,500, ITS 3,496.

| Framework variant, bam mode | A100 kernels µs (nsys, both passes) | Simulator µs | Ratio | Warm pass ratio |
| --- | ---: | ---: | ---: | ---: |
| 01_cuvs_refine/refine | 326.3 | 328.2 | 1.01 | 0.96 |
| 02_cuvs_ivf_flat/ivf_flat | 990.7 | 960.7 | 0.97 | 0.97 |
| 03_cuvs_cagra/graph_search | 23,710.4 | 21,844.6 | 0.92 | 0.93 |
| 04_cudf_filter_gather/filter_gather | 485.4 | 503.7 | 1.04 | 1.10 |
| 05_cudf_join_gather/join_gather | 749.3 | 783.1 | 1.05 | 1.10 |
| 06_cugraph_sample_gather/online | 270.0 | 376.7 | 1.40 | 1.29 |
| 06_cugraph_sample_gather/replay | 85.2 | 91.0 | 1.07 | 0.81 |
| 07_nvcomp_decompress/fixture | 414.2 | 396.6 | 0.96 | 0.90 |
| 07_nvcomp_decompress/text | 8,321.6 | 6,964.9 | 0.84 | 0.83 |
| 08_cuvs_bruteforce_knn/knn | 728.1 | 773.7 | 1.06 | 1.08 |
| 09_cudf_groupby_agg/groupby | 491.7 | 493.1 | 1.00 | 0.93 |
| 10_cuml_kmeans_assign/kmeans_assign | 435.6 | 448.8 | 1.03 | 1.05 |
| 11_faiss_ivfpq/ivf_pq | 417.3 | 465.3 | 1.11 | 1.23 |
| 12_cudf_sort/sort_gather | 12,000.9 | 6,134.8 | 0.51 | 0.81 |
| 13_cudf_strings/strings_match | 1,369.2 | 1,380.1 | 1.01 | 1.01 |
| 14_cudf_csv_decode/csv_decode | 344.0 | 313.7 | 0.91 | 0.84 |
| 15_cugraph_bfs/bfs | 430.9 | 422.6 | 0.98 | 0.08 |
| 16_cugraph_pagerank_cc/components | 476.4 | 413.8 | 0.87 | 0.14 |
| 16_cugraph_pagerank_cc/pagerank | 8,119.4 | 8,578.7 | 1.06 | 1.08 |
| 17_cugraph_louvain_modularity/leiden | 157.6 | 193.3 | 1.23 | 0.92 |
| 17_cugraph_louvain_modularity/louvain | 158.2 | 191.5 | 1.21 | 0.90 |
| 17_cugraph_louvain_modularity/louvain_level0 | 25,098.6 | 21,719.6 | 0.87 | 0.69 |
| 18_cuml_dbscan/dbscan | 25,406.2 | 24,440.3 | 0.96 | 0.86 |
| 19_cuml_pca_scaler/pca | 1,003.6 | 1,110.4 | 1.11 | 1.18 |
| 19_cuml_pca_scaler/scaler | 1,144.3 | 1,159.4 | 1.01 | 1.00 |
| 20_cuml_umap_knn_graph/knn_graph | 897.8 | 853.8 | 0.95 | 1.12 |
| 21_cuspatial_pip_join/grid_build | 2,030.8 | 1,951.3 | 0.96 | 0.82 |
| 21_cuspatial_pip_join/grid_join | 965.9 | 897.8 | 0.93 | 0.86 |
| 21_cuspatial_pip_join/pip_join | 5,413.4 | 5,128.7 | 0.95 | 0.88 |
| 22_dataframe_query/partitioned | 4,048.8 | 3,924.2 | 0.97 | 0.80 |
| 22_dataframe_query/single | 1,504.1 | 1,211.5 | 0.81 | 0.48 |
| 23_nvcomp_codecs/lz4_encode | 16,636.3 | 14,457.3 | 0.87 | 0.87 |
| 23_nvcomp_codecs/snappy_decode | 8,627.2 | 7,854.4 | 0.91 | 0.91 |
| 24_dali_resize_normalize/resize_normalize | 189.4 | 175.5 | 0.93 | 0.82 |
| 25_cuvs_ivf_build/ivf_build | 2,084.5 | 1,913.7 | 0.92 | 0.76 |
| 26_cuvs_quantize/binary | 311.7 | 332.1 | 1.07 | 0.79 |
| 26_cuvs_quantize/scalar | 408.7 | 394.9 | 0.97 | 0.75 |
| 27_cudf_transform_rolling/rolling | 386.3 | 390.2 | 1.01 | 0.85 |
| 27_cudf_transform_rolling/transform | 776.2 | 758.3 | 0.98 | 0.53 |
| 29_cuml_onehot_tfidf/onehot | 416.9 | 423.8 | 1.02 | 0.81 |
| 29_cuml_onehot_tfidf/tfidf | 2,883.6 | 2,429.7 | 0.84 | 0.75 |
| 30_cuspatial_linestring_trajectory/nearest_linestring | 432.1 | 586.5 | 1.36 | 1.47 |
| 30_cuspatial_linestring_trajectory/trajectory | 15,439.2 | 11,692.6 | 0.76 | 0.76 |
| 31_nvcomp_crc32/crc32 | 3,154.5 | 2,306.1 | 0.73 | 0.73 |
| 31_nvcomp_crc32/crc32c | 3,121.9 | 2,306.8 | 0.74 | 0.73 |
| 45 variants, median / geomean | | | 0.97 / 0.96 | 0.86 / 0.81 |
