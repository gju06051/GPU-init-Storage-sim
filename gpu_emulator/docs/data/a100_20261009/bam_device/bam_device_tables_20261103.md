| Row | A100 | Post-dominator stack | ITS |
| --- | ---: | ---: | ---: |
| `blk512_ideal_t1_r16 (per read_data)` | 32.9 µs | 30.3 (0.921) | 31.9 (0.97) |
| `blk512_ideal_t32_r16` | 3,882.0 µs | 1,180.2 (0.304) | 3,853.5 (0.993) |
| `blk512_optane_t32_r16` | 3,836.9 µs | 1,480.6 (0.386) | 4,226.0 (1.101) |
| `blk512_ideal_t1024_r16` | 4,792.3 µs | 1,092.9 (0.228) | 4,994.9 (1.042) |
| `blk512_optane_t1024_r16` | 6,094.9 µs | 3,367.9 (0.553) | 5,733.1 (0.941) |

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
| 01_cuvs_refine/refine | 326.3 | 292.5 | 0.90 | 0.71 |
| 02_cuvs_ivf_flat/ivf_flat | 990.7 | 913.9 | 0.92 | 0.88 |
| 03_cuvs_cagra/graph_search | 23,710.4 | 19,450.6 | 0.82 | 0.82 |
| 04_cudf_filter_gather/filter_gather | 485.4 | 484.7 | 1.00 | 0.56 |
| 05_cudf_join_gather/join_gather | 749.3 | 712.2 | 0.95 | 0.69 |
| 06_cugraph_sample_gather/online | 270.0 | 233.0 | 0.86 | 0.56 |
| 06_cugraph_sample_gather/replay | 85.2 | 73.3 | 0.86 | 0.42 |
| 07_nvcomp_decompress/fixture | 414.2 | 379.9 | 0.92 | 0.85 |
| 07_nvcomp_decompress/text | 8,321.6 | 6,865.5 | 0.83 | 0.82 |
| 08_cuvs_bruteforce_knn/knn | 728.1 | 712.9 | 0.98 | 1.04 |
| 09_cudf_groupby_agg/groupby | 491.7 | 440.9 | 0.90 | 0.62 |
| 10_cuml_kmeans_assign/kmeans_assign | 435.6 | 419.5 | 0.96 | 0.99 |
| 11_faiss_ivfpq/ivf_pq | 417.3 | 411.4 | 0.99 | 1.03 |
| 12_cudf_sort/sort_gather | 12,000.9 | 5,093.6 | 0.42 | 0.63 |
| 13_cudf_strings/strings_match | 1,369.2 | 1,252.6 | 0.91 | 0.91 |
| 14_cudf_csv_decode/csv_decode | 344.0 | 258.7 | 0.75 | 0.66 |
| 15_cugraph_bfs/bfs | 430.9 | 366.9 | 0.85 | 0.05 |
| 16_cugraph_pagerank_cc/components | 476.4 | 342.6 | 0.72 | 0.11 |
| 16_cugraph_pagerank_cc/pagerank | 8,119.4 | 6,265.9 | 0.77 | 0.78 |
| 17_cugraph_louvain_modularity/leiden | 157.6 | 143.5 | 0.91 | 0.68 |
| 17_cugraph_louvain_modularity/louvain | 158.2 | 142.1 | 0.90 | 0.67 |
| 17_cugraph_louvain_modularity/louvain_level0 | 25,098.6 | 18,671.1 | 0.74 | 0.59 |
| 18_cuml_dbscan/dbscan | 25,406.2 | 22,223.1 | 0.87 | 0.78 |
| 19_cuml_pca_scaler/pca | 1,003.6 | 914.3 | 0.91 | 0.89 |
| 19_cuml_pca_scaler/scaler | 1,144.3 | 1,027.6 | 0.90 | 0.84 |
| 20_cuml_umap_knn_graph/knn_graph | 897.8 | 846.5 | 0.94 | 1.13 |
| 21_cuspatial_pip_join/grid_build | 2,030.8 | 1,699.5 | 0.84 | 0.71 |
| 21_cuspatial_pip_join/grid_join | 965.9 | 796.6 | 0.82 | 0.74 |
| 21_cuspatial_pip_join/pip_join | 5,413.4 | 4,443.6 | 0.82 | 0.76 |
| 22_dataframe_query/partitioned | 4,048.8 | 3,796.7 | 0.94 | 0.99 |
| 22_dataframe_query/single | 1,504.1 | 1,388.5 | 0.92 | 0.96 |
| 23_nvcomp_codecs/lz4_encode | 16,636.3 | 13,698.5 | 0.82 | 0.82 |
| 23_nvcomp_codecs/snappy_decode | 8,627.2 | 7,574.4 | 0.88 | 0.88 |
| 24_dali_resize_normalize/resize_normalize | 189.4 | 153.1 | 0.81 | 0.64 |
| 25_cuvs_ivf_build/ivf_build | 2,084.5 | 1,790.4 | 0.86 | 0.71 |
| 26_cuvs_quantize/binary | 311.7 | 300.3 | 0.96 | 0.62 |
| 26_cuvs_quantize/scalar | 408.7 | 371.0 | 0.91 | 0.59 |
| 27_cudf_transform_rolling/rolling | 386.3 | 367.1 | 0.95 | 0.75 |
| 27_cudf_transform_rolling/transform | 776.2 | 706.5 | 0.91 | 0.43 |
| 28_cugraph_triangle_jaccard/jaccard | 32,797.8 | 11,599.1 | 0.35 | 0.40 |
| 28_cugraph_triangle_jaccard/triangles | 61,891.1 | 36,432.3 | 0.59 | 0.56 |
| 29_cuml_onehot_tfidf/onehot | 416.9 | 383.5 | 0.92 | 0.67 |
| 29_cuml_onehot_tfidf/tfidf | 2,883.6 | 2,241.8 | 0.78 | 0.70 |
| 30_cuspatial_linestring_trajectory/nearest_linestring | 432.1 | 537.5 | 1.24 | 1.34 |
| 30_cuspatial_linestring_trajectory/trajectory | 15,439.2 | 10,364.2 | 0.67 | 0.66 |
| 31_nvcomp_crc32/crc32 | 3,154.5 | 2,170.9 | 0.69 | 0.68 |
| 31_nvcomp_crc32/crc32c | 3,121.9 | 2,183.5 | 0.70 | 0.68 |
| 47 variants, median / geomean | | | 0.88 / 0.83 | 0.71 / 0.66 |
