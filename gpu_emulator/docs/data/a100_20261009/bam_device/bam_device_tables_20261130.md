| Row | A100 | Post-dominator stack | ITS |
| --- | ---: | ---: | ---: |
| `blk512_ideal_t1_r16 (per read_data)` | 32.9 µs | 30.3 (0.921) | 31.9 (0.97) |
| `blk512_ideal_t32_r16` | 3,882.0 µs | 1,180.2 (0.304) | 3,855.6 (0.993) |
| `blk512_optane_t32_r16` | 3,836.9 µs | 1,480.6 (0.386) | 4,228.0 (1.102) |
| `blk512_ideal_t1024_r16` | 4,792.3 µs | 1,092.9 (0.228) | 4,960.0 (1.035) |
| `blk512_optane_t1024_r16` | 6,094.9 µs | 3,367.9 (0.553) | 5,799.0 (0.951) |

| queue_bench, µs a command | A100 | Post-dominator stack | ITS |
| --- | ---: | ---: | ---: |
| lane1, submit | 6.0 | 6.5 | 6.1 |
| lane1, poll_detect | 1.1 | 1.9 | 0.8 |
| lane1, dequeue | 6.2 | 6.0 | 5.8 |
| lane1, total | 16.4 | 14.1 | 15.0 |
| warp1q32, submit | 24.5 | 23.3 | 35.8 |
| warp1q32, poll_detect | 55.4 | 8.9 | 53.9 |
| warp1q32, dequeue | 71.7 | 21.3 | 77.0 |
| warp1q32, total | 174.2 | 53.3 | 193.8 |

Hit probe (one warp, one page), cycles a step: A100 4,080, post-dominator stack 3,500, ITS 3,136.

| Framework variant, bam mode | A100 kernels µs (nsys, both passes) | Simulator µs | Ratio | Warm pass ratio |
| --- | ---: | ---: | ---: | ---: |
| 01_cuvs_refine/refine | 326.3 | 293.9 | 0.90 | 0.72 |
| 02_cuvs_ivf_flat/ivf_flat | 990.7 | 891.1 | 0.90 | 0.88 |
| 03_cuvs_cagra/graph_search | 23,710.4 | 19,402.8 | 0.82 | 0.82 |
| 04_cudf_filter_gather/filter_gather | 485.4 | 467.5 | 0.96 | 0.56 |
| 05_cudf_join_gather/join_gather | 749.3 | 710.3 | 0.95 | 0.70 |
| 06_cugraph_sample_gather/online | 270.0 | 232.7 | 0.86 | 0.56 |
| 06_cugraph_sample_gather/replay | 85.2 | 73.3 | 0.86 | 0.42 |
| 07_nvcomp_decompress/fixture | 414.2 | 380.0 | 0.92 | 0.85 |
| 07_nvcomp_decompress/text | 8,321.6 | 6,872.3 | 0.83 | 0.82 |
| 08_cuvs_bruteforce_knn/knn | 728.1 | 711.4 | 0.98 | 1.04 |
| 09_cudf_groupby_agg/groupby | 491.7 | 435.6 | 0.89 | 0.63 |
| 10_cuml_kmeans_assign/kmeans_assign | 435.6 | 433.3 | 0.99 | 0.98 |
| 11_faiss_ivfpq/ivf_pq | 417.3 | 452.0 | 1.08 | 1.03 |
| 12_cudf_sort/sort_gather | 12,000.9 | 5,383.0 | 0.45 | 0.67 |
| 13_cudf_strings/strings_match | 1,369.2 | 1,252.3 | 0.91 | 0.91 |
| 14_cudf_csv_decode/csv_decode | 344.0 | 262.6 | 0.76 | 0.66 |
| 15_cugraph_bfs/bfs | 430.9 | 368.0 | 0.85 | 0.05 |
| 16_cugraph_pagerank_cc/components | 476.4 | 340.4 | 0.71 | 0.11 |
| 16_cugraph_pagerank_cc/pagerank | 8,119.4 | 6,266.0 | 0.77 | 0.78 |
| 17_cugraph_louvain_modularity/leiden | 157.6 | 143.7 | 0.91 | 0.68 |
| 17_cugraph_louvain_modularity/louvain | 158.2 | 142.0 | 0.90 | 0.67 |
| 17_cugraph_louvain_modularity/louvain_level0 | 25,098.6 | 18,640.2 | 0.74 | 0.59 |
| 18_cuml_dbscan/dbscan | 25,406.2 | 22,224.1 | 0.87 | 0.78 |
| 19_cuml_pca_scaler/pca | 1,003.6 | 917.8 | 0.91 | 0.89 |
| 19_cuml_pca_scaler/scaler | 1,144.3 | 1,031.3 | 0.90 | 0.84 |
| 20_cuml_umap_knn_graph/knn_graph | 897.8 | 836.9 | 0.93 | 1.09 |
| 21_cuspatial_pip_join/grid_build | 2,030.8 | 1,744.8 | 0.86 | 0.71 |
| 21_cuspatial_pip_join/grid_join | 965.9 | 783.7 | 0.81 | 0.73 |
| 21_cuspatial_pip_join/pip_join | 5,413.4 | 4,445.4 | 0.82 | 0.76 |
| 22_dataframe_query/partitioned | 4,048.8 | 3,938.1 | 0.97 | 0.99 |
| 22_dataframe_query/single | 1,504.1 | 1,352.8 | 0.90 | 0.96 |
| 23_nvcomp_codecs/lz4_encode | 16,636.3 | 13,816.2 | 0.83 | 0.83 |
| 23_nvcomp_codecs/snappy_decode | 8,627.2 | 7,576.3 | 0.88 | 0.88 |
| 24_dali_resize_normalize/resize_normalize | 189.4 | 153.2 | 0.81 | 0.65 |
| 25_cuvs_ivf_build/ivf_build | 2,084.5 | 1,782.7 | 0.86 | 0.71 |
| 26_cuvs_quantize/binary | 311.7 | 313.3 | 1.00 | 0.61 |
| 26_cuvs_quantize/scalar | 408.7 | 360.8 | 0.88 | 0.59 |
| 27_cudf_transform_rolling/rolling | 386.3 | 337.3 | 0.87 | 0.76 |
| 27_cudf_transform_rolling/transform | 776.2 | 679.9 | 0.88 | 0.43 |
| 28_cugraph_triangle_jaccard/jaccard | 32,797.8 | 11,617.2 | 0.35 | 0.40 |
| 28_cugraph_triangle_jaccard/triangles | 61,891.1 | 36,401.3 | 0.59 | 0.56 |
| 29_cuml_onehot_tfidf/onehot | 416.9 | 400.5 | 0.96 | 0.67 |
| 29_cuml_onehot_tfidf/tfidf | 2,883.6 | 2,238.8 | 0.78 | 0.70 |
| 30_cuspatial_linestring_trajectory/nearest_linestring | 432.1 | 582.1 | 1.35 | 1.34 |
| 30_cuspatial_linestring_trajectory/trajectory | 15,439.2 | 10,385.3 | 0.67 | 0.66 |
| 31_nvcomp_crc32/crc32 | 3,154.5 | 2,187.9 | 0.69 | 0.68 |
| 31_nvcomp_crc32/crc32c | 3,121.9 | 2,174.3 | 0.70 | 0.68 |
| 47 variants, median / geomean | | | 0.87 / 0.84 | 0.71 / 0.66 |
