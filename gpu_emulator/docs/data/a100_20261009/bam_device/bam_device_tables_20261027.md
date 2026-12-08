| Row | A100 | Post-dominator stack | ITS |
| --- | ---: | ---: | ---: |
| `blk512_ideal_t1_r16 (per read_data)` | 32.9 µs | 30.3 (0.921) | 31.9 (0.97) |
| `blk512_ideal_t32_r16` | 3,882.0 µs | 1,180.2 (0.304) | 3,853.5 (0.993) |
| `blk512_optane_t32_r16` | 3,836.9 µs | 1,480.6 (0.386) | 4,225.9 (1.101) |
| `blk512_ideal_t1024_r16` | 4,792.3 µs | 1,092.9 (0.228) | 5,110.4 (1.066) |
| `blk512_optane_t1024_r16` | 6,094.9 µs | 3,367.9 (0.553) | 5,825.7 (0.956) |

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

Hit probe (one warp, one page), cycles a step: A100 4,080, post-dominator stack 3,500, ITS 3,136.

| Framework variant, bam mode | A100 kernels µs (nsys, both passes) | Simulator µs | Ratio | Warm pass ratio |
| --- | ---: | ---: | ---: | ---: |
| 01_cuvs_refine/refine | 326.3 | 314.4 | 0.96 | 0.71 |
| 02_cuvs_ivf_flat/ivf_flat | 990.7 | 907.5 | 0.92 | 0.88 |
| 03_cuvs_cagra/graph_search | 23,710.4 | 19,495.9 | 0.82 | 0.82 |
| 04_cudf_filter_gather/filter_gather | 485.4 | 463.4 | 0.95 | 0.56 |
| 05_cudf_join_gather/join_gather | 749.3 | 713.7 | 0.95 | 0.69 |
| 06_cugraph_sample_gather/online | 270.0 | 233.1 | 0.86 | 0.56 |
| 06_cugraph_sample_gather/replay | 85.2 | 73.3 | 0.86 | 0.42 |
| 07_nvcomp_decompress/fixture | 414.2 | 379.9 | 0.92 | 0.85 |
| 07_nvcomp_decompress/text | 8,321.6 | 6,865.5 | 0.83 | 0.82 |
| 08_cuvs_bruteforce_knn/knn | 728.1 | 716.0 | 0.98 | 1.04 |
| 09_cudf_groupby_agg/groupby | 491.7 | 423.7 | 0.86 | 0.67 |
| 10_cuml_kmeans_assign/kmeans_assign | 435.6 | 416.7 | 0.96 | 0.98 |
| 11_faiss_ivfpq/ivf_pq | 417.3 | 411.2 | 0.99 | 1.03 |
| 12_cudf_sort/sort_gather | 12,000.9 | 5,091.1 | 0.42 | 0.63 |
| 13_cudf_strings/strings_match | 1,369.2 | 1,252.5 | 0.91 | 0.91 |
| 14_cudf_csv_decode/csv_decode | 344.0 | 258.6 | 0.75 | 0.66 |
| 15_cugraph_bfs/bfs | 430.9 | 367.9 | 0.85 | 0.05 |
| 16_cugraph_pagerank_cc/components | 476.4 | 359.5 | 0.75 | 0.11 |
| 16_cugraph_pagerank_cc/pagerank | 8,119.4 | 6,262.5 | 0.77 | 0.78 |
| 17_cugraph_louvain_modularity/leiden | 157.6 | 144.6 | 0.92 | 0.68 |
| 17_cugraph_louvain_modularity/louvain | 158.2 | 143.0 | 0.90 | 0.67 |
| 17_cugraph_louvain_modularity/louvain_level0 | 25,098.6 | 18,648.9 | 0.74 | 0.59 |
| 18_cuml_dbscan/dbscan | 25,406.2 | 22,223.2 | 0.87 | 0.78 |
| 19_cuml_pca_scaler/pca | 1,003.6 | 891.5 | 0.89 | 0.89 |
| 19_cuml_pca_scaler/scaler | 1,144.3 | 1,004.8 | 0.88 | 0.84 |
| 20_cuml_umap_knn_graph/knn_graph | 897.8 | 829.8 | 0.92 | 1.08 |
| 21_cuspatial_pip_join/grid_build | 2,030.8 | 1,698.9 | 0.84 | 0.71 |
| 21_cuspatial_pip_join/grid_join | 965.9 | 797.3 | 0.83 | 0.74 |
| 21_cuspatial_pip_join/pip_join | 5,413.4 | 4,448.4 | 0.82 | 0.76 |
| 22_dataframe_query/partitioned | 4,048.8 | 3,971.6 | 0.98 | 0.96 |
| 22_dataframe_query/single | 1,504.1 | 1,389.7 | 0.92 | 0.93 |
| 23_nvcomp_codecs/lz4_encode | 16,636.3 | 13,698.6 | 0.82 | 0.82 |
| 23_nvcomp_codecs/snappy_decode | 8,627.2 | 7,575.1 | 0.88 | 0.88 |
| 24_dali_resize_normalize/resize_normalize | 189.4 | 175.7 | 0.93 | 0.64 |
| 25_cuvs_ivf_build/ivf_build | 2,084.5 | 1,789.0 | 0.86 | 0.71 |
| 26_cuvs_quantize/binary | 311.7 | 296.7 | 0.95 | 0.61 |
| 26_cuvs_quantize/scalar | 408.7 | 363.7 | 0.89 | 0.59 |
| 27_cudf_transform_rolling/rolling | 386.3 | 356.7 | 0.92 | 0.75 |
| 27_cudf_transform_rolling/transform | 776.2 | 751.1 | 0.97 | 0.43 |
| 28_cugraph_triangle_jaccard/jaccard | 32,797.8 | 11,622.9 | 0.35 | 0.40 |
| 28_cugraph_triangle_jaccard/triangles | 61,891.1 | 36,399.0 | 0.59 | 0.56 |
| 29_cuml_onehot_tfidf/onehot | 416.9 | 378.6 | 0.91 | 0.67 |
| 29_cuml_onehot_tfidf/tfidf | 2,883.6 | 2,237.5 | 0.78 | 0.70 |
| 30_cuspatial_linestring_trajectory/nearest_linestring | 432.1 | 537.5 | 1.24 | 1.34 |
| 30_cuspatial_linestring_trajectory/trajectory | 15,439.2 | 10,355.1 | 0.67 | 0.66 |
| 31_nvcomp_crc32/crc32 | 3,154.5 | 2,193.0 | 0.70 | 0.68 |
| 31_nvcomp_crc32/crc32c | 3,121.9 | 2,189.6 | 0.70 | 0.68 |
| 47 variants, median / geomean | | | 0.88 / 0.84 | 0.71 / 0.66 |
