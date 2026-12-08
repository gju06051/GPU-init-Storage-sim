# A100 scaled input tiers: 수치

`run_scaled_tiers.py`의 `scaled_tiers_20261026, scaled_small_20261026, scaled_bfs_20261028`. BaM cache 4 GiB, Optane envelope ×1·2·4·8, 설정마다 독립 실행 3회, 실행마다 3 passes. Cold는 pass 0, warm은 pass 1 이후의 median이고, 표의 값은 반복 실행의 median이다. 시간은 ms, speedup은 ×1 시간 / 해당 설정 시간.


다른 run의 값으로 바꾼 case: `xlarge/15_cugraph_bfs` (`scaled_bfs_20261028`).

첫 반복(direct와 BaM ×1·2·4·8 한 번씩)이 기준 시간을 넘어 1회만 잰 variant: `xlarge/15_cugraph_bfs/bfs` (122분 > 30분), `xlarge/17_cugraph_louvain_modularity/louvain_level0` (61분 > 30분), `xlarge/28_cugraph_triangle_jaccard/triangles` (133분 > 30분).

## small

### 크기

| case / variant | storage GiB | cache 대비 | GPU peak GiB (direct / BaM) | SSD 읽기 GiB/실행 (×1) | note |
| --- | --- | --- | --- | --- | --- |
| 01_cuvs_refine / refine | 0.00 | 0.00× | 0.0 / 0.0 | 0.00 |  |
| 02_cuvs_ivf_flat / ivf_flat | 0.00 | 0.00× | 0.0 / 0.0 | 0.00 |  |
| 03_cuvs_cagra / graph_search | 0.00 | 0.00× | 0.0 / 0.0 | 0.00 |  |
| 04_cudf_filter_gather / filter_gather | 0.00 | 0.00× | 0.0 / 0.0 | 0.00 |  |
| 05_cudf_join_gather / join_gather | 0.00 | 0.00× | 0.0 / 0.0 | 0.00 |  |
| 06_cugraph_sample_gather / online | 0.00 | 0.00× | 0.0 / 0.0 | 0.00 |  |
| 06_cugraph_sample_gather / replay | 0.00 | 0.00× | 0.0 / 0.0 | 0.00 |  |
| 07_nvcomp_decompress / fixture | 0.00 | 0.00× | 0.0 / 0.0 | 0.00 |  |
| 07_nvcomp_decompress / text | 0.00 | 0.00× | 0.0 / 0.0 | 0.00 |  |
| 08_cuvs_bruteforce_knn / knn | 0.00 | 0.00× | 0.0 / 0.0 | 0.00 |  |
| 09_cudf_groupby_agg / groupby | 0.00 | 0.00× | 0.0 / 0.0 | 0.00 |  |
| 10_cuml_kmeans_assign / kmeans_assign | 0.00 | 0.00× | 0.0 / 0.0 | 0.00 |  |
| 11_faiss_ivfpq / ivf_pq | 0.00 | 0.00× | 0.0 / 0.0 | 0.00 |  |
| 12_cudf_sort / sort_gather | 0.00 | 0.00× | 0.0 / 0.0 | 0.00 |  |
| 13_cudf_strings / strings_match | 0.00 | 0.00× | 0.0 / 0.0 | 0.00 |  |
| 14_cudf_csv_decode / csv_decode | 0.00 | 0.00× | 0.0 / 0.0 | 0.00 |  |
| 15_cugraph_bfs / bfs | 0.00 | 0.00× | 0.0 / 0.0 | 0.00 |  |
| 16_cugraph_pagerank_cc / components | 0.00 | 0.00× | 0.0 / 0.0 | 0.00 |  |
| 16_cugraph_pagerank_cc / pagerank | 0.00 | 0.00× | 0.0 / 0.0 | 0.00 |  |
| 17_cugraph_louvain_modularity / leiden | 0.00 | 0.00× | 0.0 / 0.0 | 0.00 |  |
| 17_cugraph_louvain_modularity / louvain | 0.00 | 0.00× | 0.0 / 0.0 | 0.00 |  |
| 17_cugraph_louvain_modularity / louvain_level0 | 0.00 | 0.00× | 0.0 / 0.0 | 0.00 |  |
| 18_cuml_dbscan / dbscan | 0.00 | 0.00× | 0.0 / 0.0 | 0.00 |  |
| 19_cuml_pca_scaler / pca | 0.00 | 0.00× | 0.0 / 0.0 | 0.00 |  |
| 19_cuml_pca_scaler / scaler | 0.00 | 0.00× | 0.0 / 0.0 | 0.00 |  |
| 20_cuml_umap_knn_graph / knn_graph | 0.00 | 0.00× | 0.0 / 0.0 | 0.00 |  |
| 21_cuspatial_pip_join / grid_build | 0.00 | 0.00× | 0.0 / 0.0 | 0.00 |  |
| 21_cuspatial_pip_join / grid_join | 0.00 | 0.00× | 0.0 / 0.0 | 0.00 |  |
| 21_cuspatial_pip_join / pip_join | 0.00 | 0.00× | 0.0 / 0.0 | 0.00 |  |
| 22_dataframe_query / partitioned | 0.00 | 0.00× | 0.0 / 0.0 | 0.00 |  |
| 22_dataframe_query / single | 0.00 | 0.00× | 0.0 / 0.0 | 0.00 |  |
| 23_nvcomp_codecs / lz4_encode | 0.00 | 0.00× | 0.0 / 0.0 | 0.00 |  |
| 23_nvcomp_codecs / snappy_decode | 0.00 | 0.00× | 0.0 / 0.0 | 0.00 |  |
| 24_dali_resize_normalize / resize_normalize | 0.00 | 0.00× | 0.0 / 0.0 | 0.00 |  |
| 25_cuvs_ivf_build / ivf_build | 0.00 | 0.00× | 0.0 / 0.0 | 0.00 |  |
| 26_cuvs_quantize / binary | 0.00 | 0.00× | 0.0 / 0.0 | 0.00 |  |
| 26_cuvs_quantize / scalar | 0.00 | 0.00× | 0.0 / 0.0 | 0.00 |  |
| 27_cudf_transform_rolling / rolling | 0.00 | 0.00× | 0.0 / 0.0 | 0.00 |  |
| 27_cudf_transform_rolling / transform | 0.00 | 0.00× | 0.0 / 0.0 | 0.00 |  |
| 28_cugraph_triangle_jaccard / jaccard | 0.00 | 0.00× | 0.0 / 0.0 | 0.00 |  |
| 28_cugraph_triangle_jaccard / triangles | 0.00 | 0.00× | 0.0 / 0.0 | 0.00 |  |
| 29_cuml_onehot_tfidf / onehot | 0.00 | 0.00× | 0.0 / 0.0 | 0.00 |  |
| 29_cuml_onehot_tfidf / tfidf | 0.00 | 0.00× | 0.0 / 0.0 | 0.00 |  |
| 30_cuspatial_linestring_trajectory / nearest_linestring | 0.00 | 0.00× | 0.0 / 0.0 | 0.00 |  |
| 30_cuspatial_linestring_trajectory / trajectory | 0.00 | 0.00× | 0.0 / 0.0 | 0.00 |  |
| 31_nvcomp_crc32 / crc32 | 0.00 | 0.00× | 0.0 / 0.0 | 0.00 |  |
| 31_nvcomp_crc32 / crc32c | 0.00 | 0.00× | 0.0 / 0.0 | 0.00 |  |

### cold

| case / variant | direct | BaM ×1 | BaM ×2 | BaM ×4 | BaM ×8 | ×8 speedup | BaM ×8 / direct |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 01_cuvs_refine / refine | 0.060 | 0.305 | 0.202 | 0.183 | 0.178 | 1.71× | 2.95× |
| 02_cuvs_ivf_flat / ivf_flat | 0.161 | 0.635 | 0.580 | 0.555 | 0.563 | 1.13× | 3.50× |
| 03_cuvs_cagra / graph_search | 2.54 | 12.16 | 12.15 | 12.17 | 12.14 | 1.00× | 4.79× |
| 04_cudf_filter_gather / filter_gather | 0.082 | 0.462 | 0.296 | 0.209 | 0.196 | 2.36× | 2.39× |
| 05_cudf_join_gather / join_gather | 0.109 | 0.669 | 0.485 | 0.414 | 0.424 | 1.58× | 3.91× |
| 06_cugraph_sample_gather / online | 0.131 | 0.241 | 0.239 | 0.232 | 0.230 | 1.04× | 1.76× |
| 06_cugraph_sample_gather / replay | 0.076 | 0.094 | 0.097 | 0.099 | 0.117 | 0.81× | 1.54× |
| 07_nvcomp_decompress / fixture | 0.194 | 0.275 | 0.273 | 0.278 | 0.276 | 1.00× | 1.43× |
| 07_nvcomp_decompress / text | 3.79 | 4.36 | 4.37 | 4.36 | 4.35 | 1.00× | 1.15× |
| 08_cuvs_bruteforce_knn / knn | 0.243 | 0.492 | 0.429 | 0.428 | 0.433 | 1.13× | 1.78× |
| 09_cudf_groupby_agg / groupby | 0.117 | 0.400 | 0.345 | 0.323 | 0.322 | 1.25× | 2.75× |
| 10_cuml_kmeans_assign / kmeans_assign | 0.090 | 0.343 | 0.285 | 0.262 | 0.263 | 1.30× | 2.92× |
| 11_faiss_ivfpq / ivf_pq | 0.182 | 0.265 | 0.290 | 0.278 | 0.292 | 0.91× | 1.60× |
| 12_cudf_sort / sort_gather | 2.74 | 8.90 | 9.10 | 7.88 | 8.35 | 1.07× | 3.05× |
| 13_cudf_strings / strings_match | 0.085 | 0.721 | 0.729 | 0.730 | 0.740 | 0.97× | 8.71× |
| 14_cudf_csv_decode / csv_decode | 0.087 | 0.221 | 0.220 | 0.218 | 0.219 | 1.01× | 2.52× |
| 15_cugraph_bfs / bfs | 1.44 | 1.38 | 1.39 | 1.38 | 1.38 | 1.00× | 0.96× |
| 16_cugraph_pagerank_cc / components | 1.43 | 1.21 | 1.38 | 1.38 | 1.38 | 0.88× | 0.97× |
| 16_cugraph_pagerank_cc / pagerank | 0.881 | 4.45 | 4.31 | 4.41 | 4.36 | 1.02× | 4.95× |
| 17_cugraph_louvain_modularity / leiden | 0.073 | 0.143 | 0.126 | 0.132 | 0.119 | 1.21× | 1.63× |
| 17_cugraph_louvain_modularity / louvain | 0.071 | 0.139 | 0.118 | 0.116 | 0.117 | 1.19× | 1.65× |
| 17_cugraph_louvain_modularity / louvain_level0 | 13.85 | 15.94 | 15.88 | 15.52 | 15.93 | 1.00× | 1.15× |
| 18_cuml_dbscan / dbscan | 2.00 | 14.57 | 14.39 | 14.41 | 14.35 | 1.02× | 7.19× |
| 19_cuml_pca_scaler / pca | 0.128 | 0.639 | 0.625 | 0.626 | 0.621 | 1.03× | 4.85× |
| 19_cuml_pca_scaler / scaler | 0.093 | 0.737 | 0.714 | 0.714 | 0.720 | 1.02× | 7.73× |
| 20_cuml_umap_knn_graph / knn_graph | 0.396 | 0.578 | 0.578 | 0.579 | 0.579 | 1.00× | 1.46× |
| 21_cuspatial_pip_join / grid_build | 1.18 | 1.14 | 1.13 | 1.14 | 1.13 | 1.00× | 0.97× |
| 21_cuspatial_pip_join / grid_join | 0.375 | 0.719 | 0.714 | 0.719 | 0.716 | 1.00× | 1.91× |
| 21_cuspatial_pip_join / pip_join | 0.878 | 2.87 | 2.86 | 2.86 | 2.87 | 1.00× | 3.27× |
| 22_dataframe_query / partitioned | 0.309 | 3.40 | 3.43 | 3.42 | 3.40 | 1.00× | 11.01× |
| 22_dataframe_query / single | 0.350 | 1.14 | 1.05 | 1.08 | 1.04 | 1.10× | 2.96× |
| 23_nvcomp_codecs / lz4_encode | 7.37 | 8.55 | 8.75 | 8.62 | 8.70 | 0.98× | 1.18× |
| 23_nvcomp_codecs / snappy_decode | 3.98 | 4.54 | 4.52 | 4.54 | 4.53 | 1.00× | 1.14× |
| 24_dali_resize_normalize / resize_normalize | 0.047 | 0.147 | 0.129 | 0.125 | 0.123 | 1.20× | 2.61× |
| 25_cuvs_ivf_build / ivf_build | 1.13 | 1.33 | 1.34 | 1.34 | 1.34 | 0.99× | 1.18× |
| 26_cuvs_quantize / binary | 0.051 | 0.292 | 0.245 | 0.216 | 0.236 | 1.24× | 4.60× |
| 26_cuvs_quantize / scalar | 0.056 | 0.388 | 0.340 | 0.385 | 0.373 | 1.04× | 6.62× |
| 27_cudf_transform_rolling / rolling | 0.057 | 0.299 | 0.251 | 0.249 | 0.247 | 1.21× | 4.30× |
| 27_cudf_transform_rolling / transform | 0.056 | 0.710 | 0.595 | 0.586 | 0.564 | 1.26× | 10.02× |
| 28_cugraph_triangle_jaccard / jaccard | 0.139 | 14.67 | 14.50 | 14.53 | 14.53 | 1.01× | 104.35× |
| 28_cugraph_triangle_jaccard / triangles | 0.338 | 31.49 | 31.50 | 31.52 | 31.53 | 1.00× | 93.32× |
| 29_cuml_onehot_tfidf / onehot | 0.063 | 0.390 | 0.328 | 0.299 | 0.299 | 1.30× | 4.71× |
| 29_cuml_onehot_tfidf / tfidf | 1.09 | 1.58 | 1.57 | 1.57 | 1.57 | 1.00× | 1.44× |
| 30_cuspatial_linestring_trajectory / nearest_linestring | 0.189 | 0.278 | 0.280 | 0.283 | 0.281 | 0.99× | 1.48× |
| 30_cuspatial_linestring_trajectory / trajectory | 2.91 | 8.01 | 7.98 | 7.97 | 7.97 | 1.00× | 2.74× |
| 31_nvcomp_crc32 / crc32 | 0.218 | 1.73 | 1.69 | 1.69 | 1.69 | 1.02× | 7.74× |
| 31_nvcomp_crc32 / crc32c | 0.225 | 1.74 | 1.68 | 1.69 | 1.69 | 1.03× | 7.51× |

### warm

| case / variant | direct | BaM ×1 | BaM ×2 | BaM ×4 | BaM ×8 | ×8 speedup | BaM ×8 / direct |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 01_cuvs_refine / refine | 0.016 | 0.030 | 0.030 | 0.030 | 0.030 | 1.00× | 1.90× |
| 02_cuvs_ivf_flat / ivf_flat | 0.111 | 0.315 | 0.316 | 0.315 | 0.317 | 1.00× | 2.85× |
| 03_cuvs_cagra / graph_search | 2.42 | 11.33 | 11.35 | 11.34 | 11.34 | 1.00× | 4.69× |
| 04_cudf_filter_gather / filter_gather | 0.030 | 0.037 | 0.036 | 0.034 | 0.034 | 1.09× | 1.16× |
| 05_cudf_join_gather / join_gather | 0.055 | 0.078 | 0.076 | 0.076 | 0.073 | 1.07× | 1.32× |
| 06_cugraph_sample_gather / online | 0.065 | 0.098 | 0.094 | 0.094 | 0.095 | 1.03× | 1.47× |
| 06_cugraph_sample_gather / replay | 0.014 | 0.020 | 0.021 | 0.020 | 0.023 | 0.89× | 1.67× |
| 07_nvcomp_decompress / fixture | 0.145 | 0.154 | 0.154 | 0.155 | 0.154 | 1.00× | 1.06× |
| 07_nvcomp_decompress / text | 3.69 | 3.99 | 3.99 | 3.99 | 3.96 | 1.01× | 1.07× |
| 08_cuvs_bruteforce_knn / knn | 0.190 | 0.224 | 0.225 | 0.223 | 0.224 | 1.00× | 1.18× |
| 09_cudf_groupby_agg / groupby | 0.065 | 0.089 | 0.090 | 0.088 | 0.088 | 1.01× | 1.36× |
| 10_cuml_kmeans_assign / kmeans_assign | 0.042 | 0.081 | 0.081 | 0.081 | 0.081 | 1.01× | 1.90× |
| 11_faiss_ivfpq / ivf_pq | 0.120 | 0.121 | 0.122 | 0.121 | 0.121 | 1.00× | 1.01× |
| 12_cudf_sort / sort_gather | 2.66 | 3.01 | 3.02 | 3.01 | 3.01 | 1.00× | 1.13× |
| 13_cudf_strings / strings_match | 0.039 | 0.671 | 0.674 | 0.668 | 0.672 | 1.00× | 17.05× |
| 14_cudf_csv_decode / csv_decode | 0.039 | 0.153 | 0.154 | 0.151 | 0.153 | 1.00× | 3.93× |
| 15_cugraph_bfs / bfs | 1.35 | 1.35 | 1.39 | 1.36 | 1.35 | 1.00× | 1.00× |
| 16_cugraph_pagerank_cc / components | 1.35 | 1.37 | 1.36 | 1.35 | 1.36 | 1.01× | 1.01× |
| 16_cugraph_pagerank_cc / pagerank | 0.951 | 4.39 | 4.36 | 4.41 | 4.40 | 1.00× | 4.62× |
| 17_cugraph_louvain_modularity / leiden | 0.017 | 0.051 | 0.052 | 0.052 | 0.052 | 0.99× | 2.97× |
| 17_cugraph_louvain_modularity / louvain | 0.017 | 0.051 | 0.051 | 0.051 | 0.051 | 0.99× | 2.94× |
| 17_cugraph_louvain_modularity / louvain_level0 | 13.77 | 15.38 | 15.36 | 15.38 | 15.42 | 1.00× | 1.12× |
| 18_cuml_dbscan / dbscan | 1.93 | 14.09 | 14.12 | 14.17 | 13.99 | 1.01× | 7.24× |
| 19_cuml_pca_scaler / pca | 0.078 | 0.360 | 0.359 | 0.358 | 0.358 | 1.01× | 4.57× |
| 19_cuml_pca_scaler / scaler | 0.036 | 0.449 | 0.449 | 0.449 | 0.450 | 1.00× | 12.54× |
| 20_cuml_umap_knn_graph / knn_graph | 0.322 | 0.336 | 0.336 | 0.339 | 0.336 | 1.00× | 1.05× |
| 21_cuspatial_pip_join / grid_build | 1.11 | 1.09 | 1.10 | 1.10 | 1.10 | 0.99× | 1.00× |
| 21_cuspatial_pip_join / grid_join | 0.320 | 0.433 | 0.432 | 0.436 | 0.431 | 1.00× | 1.35× |
| 21_cuspatial_pip_join / pip_join | 0.815 | 2.83 | 2.84 | 2.83 | 2.84 | 1.00× | 3.49× |
| 22_dataframe_query / partitioned | 0.255 | 0.412 | 0.412 | 0.412 | 0.412 | 1.00× | 1.61× |
| 22_dataframe_query / single | 0.298 | 0.323 | 0.326 | 0.325 | 0.325 | 0.99× | 1.09× |
| 23_nvcomp_codecs / lz4_encode | 7.21 | 7.74 | 7.86 | 7.76 | 7.74 | 1.00× | 1.07× |
| 23_nvcomp_codecs / snappy_decode | 3.85 | 4.12 | 4.12 | 4.12 | 4.12 | 1.00× | 1.07× |
| 24_dali_resize_normalize / resize_normalize | 0.011 | 0.052 | 0.053 | 0.052 | 0.053 | 0.98× | 4.73× |
| 25_cuvs_ivf_build / ivf_build | 1.06 | 1.06 | 1.05 | 1.05 | 1.06 | 1.00× | 1.00× |
| 26_cuvs_quantize / binary | 0.008 | 0.029 | 0.029 | 0.029 | 0.029 | 1.00× | 3.56× |
| 26_cuvs_quantize / scalar | 0.010 | 0.027 | 0.027 | 0.027 | 0.027 | 1.00× | 2.79× |
| 27_cudf_transform_rolling / rolling | 0.010 | 0.114 | 0.112 | 0.112 | 0.113 | 1.01× | 11.58× |
| 27_cudf_transform_rolling / transform | 0.009 | 0.074 | 0.067 | 0.071 | 0.073 | 1.01× | 7.89× |
| 28_cugraph_triangle_jaccard / jaccard | 0.102 | 14.58 | 14.50 | 14.52 | 14.50 | 1.01× | 141.63× |
| 28_cugraph_triangle_jaccard / triangles | 0.283 | 31.45 | 31.46 | 31.48 | 31.46 | 1.00× | 111.11× |
| 29_cuml_onehot_tfidf / onehot | 0.014 | 0.032 | 0.032 | 0.032 | 0.032 | 1.00× | 2.21× |
| 29_cuml_onehot_tfidf / tfidf | 1.04 | 1.55 | 1.54 | 1.53 | 1.55 | 1.00× | 1.50× |
| 30_cuspatial_linestring_trajectory / nearest_linestring | 0.146 | 0.161 | 0.161 | 0.162 | 0.161 | 1.00× | 1.10× |
| 30_cuspatial_linestring_trajectory / trajectory | 2.79 | 7.29 | 7.30 | 7.29 | 7.30 | 1.00× | 2.61× |
| 31_nvcomp_crc32 / crc32 | 0.172 | 1.38 | 1.38 | 1.38 | 1.38 | 1.00× | 8.01× |
| 31_nvcomp_crc32 / crc32c | 0.172 | 1.38 | 1.38 | 1.38 | 1.38 | 1.00× | 8.04× |

### emulated SSD 처리량

실행 하나의 SSD 읽기 bytes / emulator가 명령을 처리한 구간(첫 fetch–마지막 completion). 설정 bandwidth: ×1 6.1 GB/s, ×2 12.2 GB/s, ×4 24.4 GB/s, ×8 50.0 GB/s.

| case / variant | ×1 GB/s | ×2 GB/s | ×4 GB/s | ×8 GB/s | ×1 명령 수 | in-flight 평균 ×1 / ×8 | emulator warp busy ×8 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 01_cuvs_refine / refine | 4.21 | 7.00 | 8.05 | 8.30 | 259 | 64 / 11 | 0.02 |
| 02_cuvs_ivf_flat / ivf_flat | 2.32 | 2.63 | 2.75 | 2.71 | 303 | 13 / 3 | 0.02 |
| 03_cuvs_cagra / graph_search | 0.24 | 0.24 | 0.24 | 0.24 | 485 | 1 / 1 | 0.00 |
| 04_cudf_filter_gather / filter_gather | 5.42 | 9.62 | 15.89 | 17.67 | 515 | 187 / 6 | 0.04 |
| 05_cudf_join_gather / join_gather | 4.29 | 6.11 | 7.33 | 7.18 | 651 | 40 / 6 | 0.02 |
| 06_cugraph_sample_gather / online | 0.11 | 0.11 | 0.11 | 0.11 | 6 | 0 / 0 | 0.00 |
| 06_cugraph_sample_gather / replay | 0.32 | 0.32 | 0.32 | 0.31 | 4 | 1 / 1 | 0.00 |
| 07_nvcomp_decompress / fixture | 0.14 | 0.14 | 0.13 | 0.14 | 5 | 0 / 0 | 0.00 |
| 07_nvcomp_decompress / text | 0.70 | 0.70 | 0.70 | 0.70 | 106 | 2 / 2 | 0.00 |
| 08_cuvs_bruteforce_knn / knn | 3.66 | 4.71 | 4.71 | 4.62 | 263 | 18 / 6 | 0.03 |
| 09_cudf_groupby_agg / groupby | 3.47 | 4.25 | 4.67 | 4.73 | 264 | 17 / 6 | 0.02 |
| 10_cuml_kmeans_assign / kmeans_assign | 3.69 | 4.69 | 5.18 | 5.15 | 262 | 18 / 6 | 0.03 |
| 11_faiss_ivfpq / ivf_pq | 0.51 | 0.43 | 0.48 | 0.43 | 18 | 1 / 1 | 0.00 |
| 12_cudf_sort / sort_gather | 0.30 | 0.29 | 0.34 | 0.32 | 660 | 1 / 0 | 0.00 |
| 13_cudf_strings / strings_match | 2.56 | 3.73 | 3.73 | 3.82 | 42 | 5 / 2 | 0.00 |
| 14_cudf_csv_decode / csv_decode | 2.33 | 2.27 | 2.27 | 2.27 | 23 | 5 / 6 | 0.00 |
| 15_cugraph_bfs / bfs | 0.42 | 0.43 | 0.44 | 0.44 | 68 | 1 / 1 | 0.00 |
| 16_cugraph_pagerank_cc / components | 3.95 | 4.15 | 6.16 | 6.16 | 65 | 15 / 8 | 0.00 |
| 16_cugraph_pagerank_cc / pagerank | 3.95 | 4.15 | 6.31 | 6.31 | 65 | 15 / 6 | 0.00 |
| 17_cugraph_louvain_modularity / leiden | 3.89 | 4.15 | 4.15 | 6.16 | 65 | 16 / 8 | 0.01 |
| 17_cugraph_louvain_modularity / louvain | 3.95 | 4.22 | 4.15 | 4.08 | 65 | 14 / 6 | 0.01 |
| 17_cugraph_louvain_modularity / louvain_level0 | 3.89 | 4.22 | 4.29 | 6.01 | 65 | 14 / 7 | 0.00 |
| 18_cuml_dbscan / dbscan | 0.30 | 0.31 | 0.31 | 0.31 | 4 | 1 / 1 | 0.00 |
| 19_cuml_pca_scaler / pca | 2.68 | 2.75 | 2.76 | 2.78 | 267 | 6 / 4 | 0.02 |
| 19_cuml_pca_scaler / scaler | 2.64 | 2.82 | 2.76 | 2.73 | 265 | 7 / 4 | 0.01 |
| 20_cuml_umap_knn_graph / knn_graph | 3.29 | 3.29 | 3.29 | 3.29 | 33 | 9 / 7 | 0.00 |
| 21_cuspatial_pip_join / grid_build | 1.39 | 1.37 | 1.37 | 1.37 | 34 | 3 / 3 | 0.00 |
| 21_cuspatial_pip_join / grid_join | 0.89 | 1.07 | 0.85 | 1.01 | 30 | 2 / 2 | 0.00 |
| 21_cuspatial_pip_join / pip_join | 0.08 | 0.08 | 0.08 | 0.08 | 4 | 0 / 0 | 0.00 |
| 22_dataframe_query / partitioned | 1.11 | 1.10 | 1.10 | 1.11 | 952 | 3 / 3 | 0.05 |
| 22_dataframe_query / single | 3.39 | 3.71 | 3.60 | 3.74 | 937 | 11 / 7 | 0.07 |
| 23_nvcomp_codecs / lz4_encode | 0.71 | 0.70 | 0.70 | 0.70 | 272 | 2 / 2 | 0.00 |
| 23_nvcomp_codecs / snappy_decode | 0.62 | 0.63 | 0.62 | 0.63 | 97 | 2 / 2 | 0.00 |
| 24_dali_resize_normalize / resize_normalize | 3.89 | 5.87 | 5.87 | 6.01 | 62 | 14 / 6 | 0.01 |
| 25_cuvs_ivf_build / ivf_build | 3.26 | 4.06 | 4.38 | 4.35 | 262 | 18 / 6 | 0.01 |
| 26_cuvs_quantize / binary | 4.24 | 5.24 | 6.25 | 5.58 | 262 | 21 / 8 | 0.03 |
| 26_cuvs_quantize / scalar | 3.05 | 3.53 | 3.09 | 3.16 | 270 | 8 / 6 | 0.03 |
| 27_cudf_transform_rolling / rolling | 2.48 | 3.19 | 3.23 | 3.23 | 134 | 14 / 4 | 0.01 |
| 27_cudf_transform_rolling / transform | 3.29 | 3.96 | 4.07 | 4.25 | 543 | 26 / 5 | 0.02 |
| 28_cugraph_triangle_jaccard / jaccard | 3.95 | 3.17 | 6.31 | 6.16 | 65 | 17 / 10 | 0.00 |
| 28_cugraph_triangle_jaccard / triangles | 3.89 | 4.22 | 6.31 | 6.31 | 65 | 16 / 12 | 0.00 |
| 29_cuml_onehot_tfidf / onehot | 4.53 | 5.59 | 6.18 | 6.16 | 393 | 20 / 7 | 0.02 |
| 29_cuml_onehot_tfidf / tfidf | 2.64 | 3.91 | 3.91 | 3.91 | 42 | 6 / 9 | 0.00 |
| 30_cuspatial_linestring_trajectory / nearest_linestring | 1.39 | 1.39 | 1.36 | 1.39 | 34 | 3 / 3 | 0.01 |
| 30_cuspatial_linestring_trajectory / trajectory | 0.15 | 0.15 | 0.15 | 0.15 | 135 | 0 / 0 | 0.00 |
| 31_nvcomp_crc32 / crc32 | 4.75 | 6.06 | 5.89 | 5.99 | 258 | 44 / 4 | 0.00 |
| 31_nvcomp_crc32 / crc32c | 4.79 | 6.06 | 5.96 | 5.96 | 258 | 41 / 4 | 0.00 |

## middle

### 크기

| case / variant | storage GiB | cache 대비 | GPU peak GiB (direct / BaM) | SSD 읽기 GiB/실행 (×1) | note |
| --- | --- | --- | --- | --- | --- |
| 01_cuvs_refine / refine | 2.00 | 0.50× | 2.5 / 6.9 | 1.26 |  |
| 02_cuvs_ivf_flat / ivf_flat | 2.01 | 0.50× | 2.4 / 7.1 | 1.69 |  |
| 03_cuvs_cagra / graph_search | 2.00 | 0.50× | 1.8 / 6.9 | 0.91 |  |
| 04_cudf_filter_gather / filter_gather | 2.00 | 0.50× | 3.0 / 7.4 | 2.00 |  |
| 05_cudf_join_gather / join_gather | 2.00 | 0.50× | 3.7 / 8.1 | 2.00 |  |
| 06_cugraph_sample_gather / online | 1.99 | 0.50× | 2.5 / 6.9 | 0.65 |  |
| 06_cugraph_sample_gather / replay | 1.99 | 0.50× | 2.6 / 6.9 | 0.47 |  |
| 07_nvcomp_decompress / text | 2.00 | 0.50× | 10.2 / 14.6 | 2.00 |  |
| 08_cuvs_bruteforce_knn / knn | 2.00 | 0.50× | 3.5 / 7.8 | 2.01 |  |
| 09_cudf_groupby_agg / groupby | 2.00 | 0.50× | 2.5 / 4.8 | 2.01 |  |
| 10_cuml_kmeans_assign / kmeans_assign | 2.00 | 0.50× | 2.5 / 6.9 | 2.01 |  |
| 11_faiss_ivfpq / ivf_pq | 2.00 | 0.50× | 4.4 / 8.7 | 0.65 |  |
| 12_cudf_sort / sort_gather | 2.00 | 0.50× | 6.5 / 10.9 | 2.00 |  |
| 13_cudf_strings / strings_match | 2.00 | 0.50× | 3.3 / 7.7 | 2.00 |  |
| 14_cudf_csv_decode / csv_decode | 1.92 | 0.48× | 5.4 / 9.8 | 1.93 |  |
| 15_cugraph_bfs / bfs | 1.99 | 0.50× | 2.6 / 6.9 | 1.99 |  |
| 16_cugraph_pagerank_cc / components | 1.99 | 0.50× | 2.6 / 7.0 | 2.00 |  |
| 16_cugraph_pagerank_cc / pagerank | 1.99 | 0.50× | 2.6 / 7.0 | 2.00 |  |
| 17_cugraph_louvain_modularity / leiden | 1.99 | 0.50× | 2.6 / 0.0 | 2.00 |  |
| 17_cugraph_louvain_modularity / louvain | 1.99 | 0.50× | 2.6 / 6.7 | 2.00 |  |
| 17_cugraph_louvain_modularity / louvain_level0 | 1.99 | 0.50× | 3.8 / 8.1 | 2.00 |  |
| 19_cuml_pca_scaler / pca | 2.00 | 0.50× | 0.5 / 10.6 | 2.00 |  |
| 19_cuml_pca_scaler / scaler | 2.00 | 0.50× | 4.5 / 8.9 | 2.00 |  |
| 21_cuspatial_pip_join / grid_build | 2.00 | 0.50× | 9.1 / 13.5 | 2.01 |  |
| 21_cuspatial_pip_join / grid_join | 2.00 | 0.50× | 4.0 / 8.3 | 0.59 |  |
| 22_dataframe_query / partitioned | 2.00 | 0.50× | 0.0 / 6.6 | 2.01 |  |
| 22_dataframe_query / single | 2.00 | 0.50× | 2.5 / 4.8 | 2.01 |  |
| 23_nvcomp_codecs / lz4_encode | 2.00 | 0.50× | 7.0 / 11.4 | 2.01 |  |
| 23_nvcomp_codecs / snappy_decode | 2.00 | 0.50× | 10.8 / 15.2 | 2.00 |  |
| 24_dali_resize_normalize / resize_normalize | 2.00 | 0.50× | 5.9 / 10.2 | 2.01 |  |
| 25_cuvs_ivf_build / ivf_build | 2.00 | 0.50× | 4.9 / 9.2 | 2.01 |  |
| 26_cuvs_quantize / binary | 2.00 | 0.50× | 2.5 / 4.9 | 2.01 |  |
| 26_cuvs_quantize / scalar | 2.00 | 0.50× | 3.0 / 7.3 | 2.01 |  |
| 27_cudf_transform_rolling / rolling | 2.00 | 0.50× | 10.5 / 14.8 | 2.01 |  |
| 27_cudf_transform_rolling / transform | 2.00 | 0.50× | 4.1 / 8.4 | 2.01 |  |
| 28_cugraph_triangle_jaccard / jaccard | 1.99 | 0.50× | 2.6 / 7.0 | 1.99 |  |
| 28_cugraph_triangle_jaccard / triangles | 1.99 | 0.50× | 2.6 / 7.0 | 2.00 |  |
| 29_cuml_onehot_tfidf / onehot | 2.00 | 0.50× | 4.5 / 8.8 | 2.01 |  |
| 29_cuml_onehot_tfidf / tfidf | 2.00 | 0.50× | 18.0 / 22.4 | 2.00 |  |
| 30_cuspatial_linestring_trajectory / nearest_linestring | 2.00 | 0.50× | 4.5 / 8.9 | 2.02 |  |
| 30_cuspatial_linestring_trajectory / trajectory | 2.00 | 0.50× | 4.5 / 8.9 | 2.00 |  |
| 31_nvcomp_crc32 / crc32 | 2.00 | 0.50× | 2.5 / 6.8 | 2.00 |  |
| 31_nvcomp_crc32 / crc32c | 2.00 | 0.50× | 2.5 / 6.8 | 2.00 |  |

### cold

| case / variant | direct | BaM ×1 | BaM ×2 | BaM ×4 | BaM ×8 | ×8 speedup | BaM ×8 / direct |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 01_cuvs_refine / refine | 0.698 | 223.7 | 112.6 | 65.21 | 50.42 | 4.44× | 72.20× |
| 02_cuvs_ivf_flat / ivf_flat | 28.67 | 316.2 | 172.5 | 122.2 | 111.0 | 2.85× | 3.87× |
| 03_cuvs_cagra / graph_search | 8.81 | 210.6 | 189.9 | 189.1 | 188.8 | 1.12× | 21.42× |
| 04_cudf_filter_gather / filter_gather | 14.09 | 364.2 | 197.0 | 129.5 | 107.5 | 3.39× | 7.63× |
| 05_cudf_join_gather / join_gather | 14.30 | 386.4 | 226.6 | 172.9 | 158.3 | 2.44× | 11.07× |
| 06_cugraph_sample_gather / online | 4.38 | 119.6 | 63.44 | 40.82 | 34.32 | 3.48× | 7.83× |
| 06_cugraph_sample_gather / replay | 0.330 | 83.57 | 42.17 | 26.75 | 21.72 | 3.85× | 65.88× |
| 07_nvcomp_decompress / text | 279.1 | 662.5 | 489.3 | 416.4 | 398.0 | 1.66× | 1.43× |
| 08_cuvs_bruteforce_knn / knn | 1,430.1 | 1,944.3 | 1,819.6 | 1,815.4 | 1,817.3 | 1.07× | 1.27× |
| 09_cudf_groupby_agg / groupby | 18.05 | 456.8 | 352.1 | 351.0 | 351.0 | 1.30× | 19.44× |
| 10_cuml_kmeans_assign / kmeans_assign | 46.92 | 561.7 | 434.4 | 428.8 | 428.9 | 1.31× | 9.14× |
| 11_faiss_ivfpq / ivf_pq | 357.6 | 254.9 | 226.1 | 224.4 | 224.5 | 1.14× | 0.63× |
| 12_cudf_sort / sort_gather | 1,350.0 | 1,762.5 | 1,604.7 | 1,540.9 | 1,529.6 | 1.15× | 1.13× |
| 13_cudf_strings / strings_match | 40.19 | 1,693.7 | 1,487.2 | 1,440.3 | 1,469.7 | 1.15× | 36.57× |
| 14_cudf_csv_decode / csv_decode | 415.1 | 1,846.3 | 1,832.7 | 1,830.6 | 1,830.7 | 1.01× | 4.41× |
| 15_cugraph_bfs / bfs | 30.56 | 708.9 | 580.5 | 533.5 | 501.4 | 1.41× | 16.41× |
| 16_cugraph_pagerank_cc / components | 53.71 | 559.3 | 464.4 | 448.0 | 447.9 | 1.25× | 8.34× |
| 16_cugraph_pagerank_cc / pagerank | 111.2 | 632.6 | 527.8 | 510.6 | 511.4 | 1.24× | 4.60× |
| 17_cugraph_louvain_modularity / leiden | 11.25 | 452.4 | 355.7 | 339.4 | 339.2 | 1.33× | 30.14× |
| 17_cugraph_louvain_modularity / louvain | 11.51 | 453.9 | 357.1 | 340.0 | 339.6 | 1.34× | 29.52× |
| 17_cugraph_louvain_modularity / louvain_level0 | 13,626.9 | 14,182.3 | 14,088.6 | 14,076.9 | 14,071.1 | 1.01× | 1.03× |
| 19_cuml_pca_scaler / pca | 62.55 | 477.2 | 305.1 | 223.9 | 203.2 | 2.35× | 3.25× |
| 19_cuml_pca_scaler / scaler | 41.67 | 492.1 | 322.6 | 240.4 | 220.3 | 2.23× | 5.29× |
| 21_cuspatial_pip_join / grid_build | 4,793.4 | 4,953.6 | 4,900.6 | 4,900.6 | 4,811.6 | 1.03× | 1.00× |
| 21_cuspatial_pip_join / grid_join | 16.22 | 141.7 | 92.32 | 77.44 | 75.63 | 1.87× | 4.66× |
| 22_dataframe_query / partitioned | 129.9 | 532.8 | 451.5 | 452.9 | 453.5 | 1.17× | 3.49× |
| 22_dataframe_query / single | 167.8 | 771.3 | 692.7 | 698.5 | 700.0 | 1.10× | 4.17× |
| 23_nvcomp_codecs / lz4_encode | 749.3 | 877.1 | 872.0 | 867.6 | 866.8 | 1.01× | 1.16× |
| 23_nvcomp_codecs / snappy_decode | 328.5 | 705.2 | 531.6 | 458.8 | 439.5 | 1.60× | 1.34× |
| 24_dali_resize_normalize / resize_normalize | 14.78 | 636.5 | 556.8 | 554.1 | 554.7 | 1.15× | 37.54× |
| 25_cuvs_ivf_build / ivf_build | 1,298.4 | 1,876.8 | 1,729.5 | 1,724.3 | 1,725.4 | 1.09× | 1.33× |
| 26_cuvs_quantize / binary | 6.40 | 487.0 | 350.1 | 334.3 | 334.2 | 1.46× | 52.25× |
| 26_cuvs_quantize / scalar | 8.53 | 647.1 | 649.2 | 650.4 | 646.0 | 1.00× | 75.72× |
| 27_cudf_transform_rolling / rolling | 15.28 | 601.7 | 549.0 | 548.6 | 548.3 | 1.10× | 35.88× |
| 27_cudf_transform_rolling / transform | 3.66 | 430.9 | 327.5 | 321.1 | 321.0 | 1.34× | 87.72× |
| 28_cugraph_triangle_jaccard / jaccard | 24.37 | 1,100.8 | 1,028.8 | 1,055.3 | 1,032.8 | 1.07× | 42.38× |
| 28_cugraph_triangle_jaccard / triangles | 150.7 | 11,269.0 | 11,178.4 | 11,327.6 | 11,203.3 | 1.01× | 74.32× |
| 29_cuml_onehot_tfidf / onehot | 8.83 | 482.3 | 342.4 | 335.0 | 334.1 | 1.44× | 37.84× |
| 29_cuml_onehot_tfidf / tfidf | 5,159.8 | 6,919.8 | 6,748.4 | 6,768.2 | 6,718.9 | 1.03× | 1.30× |
| 30_cuspatial_linestring_trajectory / nearest_linestring | 666.9 | 885.9 | 884.5 | 885.3 | 884.0 | 1.00× | 1.33× |
| 30_cuspatial_linestring_trajectory / trajectory | 5,858.6 | 6,506.4 | 6,225.8 | 6,193.9 | 6,196.8 | 1.05× | 1.06× |
| 31_nvcomp_crc32 / crc32 | 5.27 | 397.9 | 227.8 | 161.4 | 152.5 | 2.61× | 28.96× |
| 31_nvcomp_crc32 / crc32c | 5.28 | 379.6 | 228.0 | 160.3 | 152.2 | 2.49× | 28.81× |

### warm

| case / variant | direct | BaM ×1 | BaM ×2 | BaM ×4 | BaM ×8 | ×8 speedup | BaM ×8 / direct |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 01_cuvs_refine / refine | 0.600 | 2.51 | 2.50 | 2.50 | 2.50 | 1.00× | 4.17× |
| 02_cuvs_ivf_flat / ivf_flat | 29.19 | 70.69 | 70.76 | 70.64 | 70.67 | 1.00× | 2.42× |
| 03_cuvs_cagra / graph_search | 8.76 | 33.50 | 33.75 | 33.52 | 33.53 | 1.00× | 3.83× |
| 04_cudf_filter_gather / filter_gather | 14.04 | 15.37 | 15.36 | 15.36 | 15.38 | 1.00× | 1.10× |
| 05_cudf_join_gather / join_gather | 14.25 | 19.96 | 19.98 | 19.92 | 19.99 | 1.00× | 1.40× |
| 06_cugraph_sample_gather / online | 4.26 | 5.03 | 5.04 | 5.03 | 5.04 | 1.00× | 1.18× |
| 06_cugraph_sample_gather / replay | 0.264 | 0.961 | 0.962 | 0.967 | 0.959 | 1.00× | 3.64× |
| 07_nvcomp_decompress / text | 279.1 | 331.7 | 332.2 | 331.8 | 331.8 | 1.00× | 1.19× |
| 08_cuvs_bruteforce_knn / knn | 1,430.9 | 1,511.2 | 1,513.1 | 1,513.7 | 1,511.6 | 1.00× | 1.06× |
| 09_cudf_groupby_agg / groupby | 18.00 | 341.2 | 340.1 | 343.9 | 342.6 | 1.00× | 19.03× |
| 10_cuml_kmeans_assign / kmeans_assign | 46.86 | 124.4 | 124.3 | 124.3 | 124.4 | 1.00× | 2.65× |
| 11_faiss_ivfpq / ivf_pq | 358.1 | 132.4 | 132.3 | 132.3 | 132.4 | 1.00× | 0.37× |
| 12_cudf_sort / sort_gather | 1,349.5 | 1,400.3 | 1,400.3 | 1,400.6 | 1,401.6 | 1.00× | 1.04× |
| 13_cudf_strings / strings_match | 40.08 | 1,378.9 | 1,392.0 | 1,378.5 | 1,378.3 | 1.00× | 34.39× |
| 14_cudf_csv_decode / csv_decode | 415.1 | 1,303.5 | 1,303.7 | 1,303.3 | 1,303.4 | 1.00× | 3.14× |
| 15_cugraph_bfs / bfs | 30.41 | 350.7 | 350.5 | 350.6 | 350.9 | 1.00× | 11.54× |
| 16_cugraph_pagerank_cc / components | 53.83 | 146.3 | 146.3 | 146.3 | 146.3 | 1.00× | 2.72× |
| 16_cugraph_pagerank_cc / pagerank | 88.66 | 208.4 | 206.7 | 208.9 | 212.1 | 0.98× | 2.39× |
| 17_cugraph_louvain_modularity / leiden | 11.10 | 36.93 | 36.75 | 36.80 | 36.78 | 1.00× | 3.31× |
| 17_cugraph_louvain_modularity / louvain | 11.43 | 37.16 | 37.26 | 37.35 | 37.24 | 1.00× | 3.26× |
| 17_cugraph_louvain_modularity / louvain_level0 | 13,625.0 | 13,766.0 | 13,773.4 | 13,770.4 | 13,767.5 | 1.00× | 1.01× |
| 19_cuml_pca_scaler / pca | 62.53 | 115.7 | 115.6 | 115.7 | 115.6 | 1.00× | 1.85× |
| 19_cuml_pca_scaler / scaler | 41.64 | 132.7 | 132.7 | 132.7 | 132.4 | 1.00× | 3.18× |
| 21_cuspatial_pip_join / grid_build | 4,793.9 | 4,527.2 | 4,583.3 | 4,583.4 | 4,499.5 | 1.01× | 0.94× |
| 21_cuspatial_pip_join / grid_join | 16.22 | 54.95 | 54.95 | 55.05 | 54.89 | 1.00× | 3.38× |
| 22_dataframe_query / partitioned | 129.9 | 263.2 | 263.5 | 263.4 | 264.2 | 1.00× | 2.03× |
| 22_dataframe_query / single | 167.8 | 432.0 | 435.9 | 435.8 | 431.5 | 1.00× | 2.57× |
| 23_nvcomp_codecs / lz4_encode | 749.1 | 824.3 | 824.3 | 824.2 | 823.4 | 1.00× | 1.10× |
| 23_nvcomp_codecs / snappy_decode | 328.2 | 375.9 | 375.4 | 375.6 | 375.5 | 1.00× | 1.14× |
| 24_dali_resize_normalize / resize_normalize | 14.76 | 230.0 | 229.8 | 229.7 | 229.8 | 1.00× | 15.57× |
| 25_cuvs_ivf_build / ivf_build | 1,298.5 | 1,450.1 | 1,450.6 | 1,450.5 | 1,450.7 | 1.00× | 1.12× |
| 26_cuvs_quantize / binary | 6.28 | 35.91 | 35.98 | 35.96 | 35.95 | 1.00× | 5.72× |
| 26_cuvs_quantize / scalar | 8.44 | 33.99 | 34.40 | 34.39 | 33.85 | 1.00× | 4.01× |
| 27_cudf_transform_rolling / rolling | 15.22 | 244.5 | 244.5 | 244.4 | 244.6 | 1.00× | 16.07× |
| 27_cudf_transform_rolling / transform | 3.59 | 319.9 | 320.0 | 319.4 | 320.2 | 1.00× | 89.18× |
| 28_cugraph_triangle_jaccard / jaccard | 24.33 | 828.1 | 831.0 | 828.1 | 828.4 | 1.00× | 34.05× |
| 28_cugraph_triangle_jaccard / triangles | 150.8 | 11,415.0 | 11,414.9 | 11,413.5 | 11,416.7 | 1.00× | 75.70× |
| 29_cuml_onehot_tfidf / onehot | 8.78 | 29.43 | 29.40 | 29.50 | 29.38 | 1.00× | 3.35× |
| 29_cuml_onehot_tfidf / tfidf | 5,160.5 | 6,561.3 | 6,557.8 | 6,557.7 | 6,556.6 | 1.00× | 1.27× |
| 30_cuspatial_linestring_trajectory / nearest_linestring | 666.8 | 701.7 | 700.3 | 700.7 | 701.0 | 1.00× | 1.05× |
| 30_cuspatial_linestring_trajectory / trajectory | 5,857.2 | 6,120.2 | 5,971.8 | 5,972.3 | 5,971.7 | 1.02× | 1.02× |
| 31_nvcomp_crc32 / crc32 | 5.20 | 36.64 | 36.75 | 36.65 | 36.70 | 1.00× | 7.06× |
| 31_nvcomp_crc32 / crc32c | 5.19 | 36.65 | 36.63 | 36.61 | 36.70 | 1.00× | 7.07× |

### emulated SSD 처리량

실행 하나의 SSD 읽기 bytes / emulator가 명령을 처리한 구간(첫 fetch–마지막 completion). 설정 bandwidth: ×1 6.1 GB/s, ×2 12.2 GB/s, ×4 24.4 GB/s, ×8 50.0 GB/s.

| case / variant | ×1 GB/s | ×2 GB/s | ×4 GB/s | ×8 GB/s | ×1 명령 수 | in-flight 평균 ×1 / ×8 | emulator warp busy ×8 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 01_cuvs_refine / refine | 6.08 | 12.07 | 20.86 | 26.99 | 332,142 | 670 / 14 | 0.52 |
| 02_cuvs_ivf_flat / ivf_flat | 5.77 | 10.66 | 15.15 | 16.72 | 443,199 | 498 / 18 | 0.21 |
| 03_cuvs_cagra / graph_search | 4.62 | 5.12 | 5.15 | 5.15 | 243,724 | 17 / 11 | 0.18 |
| 04_cudf_filter_gather / filter_gather | 6.12 | 11.68 | 18.46 | 22.76 | 525,747 | 412 / 11 | 0.08 |
| 05_cudf_join_gather / join_gather | 5.57 | 9.57 | 12.45 | 13.68 | 528,202 | 240 / 10 | 0.08 |
| 06_cugraph_sample_gather / online | 5.87 | 11.13 | 17.40 | 20.75 | 170,660 | 2,817 / 10 | 0.10 |
| 06_cugraph_sample_gather / replay | 6.09 | 12.08 | 19.08 | 23.61 | 124,409 | 378 / 12 | 0.09 |
| 07_nvcomp_decompress / text | 6.10 | 12.02 | 20.26 | 24.46 | 525,376 | 632 / 19 | 0.01 |
| 08_cuvs_bruteforce_knn / knn | 3.85 | 4.96 | 5.02 | 5.00 | 535,674 | 17 / 8 | 0.02 |
| 09_cudf_groupby_agg / groupby | 4.72 | 6.12 | 6.14 | 6.14 | 538,255 | 22 / 15 | 0.12 |
| 10_cuml_kmeans_assign / kmeans_assign | 3.83 | 4.97 | 5.03 | 5.03 | 535,604 | 17 / 8 | 0.10 |
| 11_faiss_ivfpq / ivf_pq | 2.76 | 3.12 | 3.14 | 3.14 | 173,829 | 12 / 6 | 0.07 |
| 12_cudf_sort / sort_gather | 1.23 | 1.35 | 1.40 | 1.41 | 526,819 | 1,280 / 1 | 0.01 |
| 13_cudf_strings / strings_match | 6.07 | 9.07 | 8.47 | 9.40 | 526,570 | 242 / 10 | 0.01 |
| 14_cudf_csv_decode / csv_decode | 3.07 | 3.14 | 3.14 | 3.14 | 531,032 | 8 / 7 | 0.02 |
| 15_cugraph_bfs / bfs | 4.03 | 5.36 | 6.35 | 6.50 | 525,725 | 298 / 6 | 0.05 |
| 16_cugraph_pagerank_cc / components | 4.75 | 6.02 | 6.30 | 6.31 | 534,579 | 33 / 11 | 0.10 |
| 16_cugraph_pagerank_cc / pagerank | 4.77 | 6.05 | 6.34 | 6.35 | 534,550 | 33 / 11 | 0.08 |
| 17_cugraph_louvain_modularity / leiden | 4.74 | 6.03 | 6.32 | 6.33 | 534,596 | 33 / 11 | 0.22 |
| 17_cugraph_louvain_modularity / louvain | 4.73 | 6.02 | 6.32 | 6.33 | 534,597 | 33 / 11 | 0.22 |
| 17_cugraph_louvain_modularity / louvain_level0 | 4.75 | 6.02 | 6.32 | 6.32 | 534,598 | 33 / 11 | 0.00 |
| 19_cuml_pca_scaler / pca | 5.47 | 9.72 | 15.39 | 18.12 | 526,543 | 297 / 7 | 0.11 |
| 19_cuml_pca_scaler / scaler | 5.49 | 9.70 | 15.38 | 18.05 | 526,529 | 297 / 7 | 0.02 |
| 21_cuspatial_pip_join / grid_build | 4.82 | 6.41 | 6.42 | 6.48 | 536,324 | 21 / 12 | 0.00 |
| 21_cuspatial_pip_join / grid_join | 5.75 | 10.39 | 13.69 | 14.20 | 155,253 | 1,912 / 23 | 0.03 |
| 22_dataframe_query / partitioned | 4.13 | 4.86 | 4.87 | 4.89 | 536,460 | 29 / 10 | 0.11 |
| 22_dataframe_query / single | 3.66 | 4.21 | 4.23 | 4.22 | 539,452 | 23 / 9 | 0.07 |
| 23_nvcomp_codecs / lz4_encode | 2.48 | 2.50 | 2.51 | 2.51 | 539,790 | 23 / 6 | 0.06 |
| 23_nvcomp_codecs / snappy_decode | 6.11 | 12.05 | 20.45 | 24.87 | 525,313 | 624 / 18 | 0.01 |
| 24_dali_resize_normalize / resize_normalize | 3.42 | 3.91 | 3.93 | 3.93 | 543,466 | 12 / 9 | 0.02 |
| 25_cuvs_ivf_build / ivf_build | 3.36 | 4.38 | 4.43 | 4.42 | 535,258 | 15 / 9 | 0.01 |
| 26_cuvs_quantize / binary | 4.42 | 6.16 | 6.45 | 6.45 | 536,121 | 21 / 11 | 0.15 |
| 26_cuvs_quantize / scalar | 3.34 | 3.33 | 3.33 | 3.35 | 553,889 | 8 / 8 | 0.08 |
| 27_cudf_transform_rolling / rolling | 3.59 | 3.94 | 3.94 | 3.94 | 543,592 | 13 / 10 | 0.01 |
| 27_cudf_transform_rolling / transform | 5.00 | 6.58 | 6.71 | 6.71 | 536,529 | 28 / 14 | 0.04 |
| 28_cugraph_triangle_jaccard / jaccard | 2.53 | 2.62 | 2.69 | 2.64 | 528,420 | 258 / 3 | 0.02 |
| 28_cugraph_triangle_jaccard / triangles | 0.35 | 0.35 | 0.35 | 0.35 | 534,382 | 12 / 1 | 0.00 |
| 29_cuml_onehot_tfidf / onehot | 4.47 | 6.30 | 6.43 | 6.45 | 536,194 | 21 / 11 | 0.03 |
| 29_cuml_onehot_tfidf / tfidf | 6.01 | 9.65 | 7.12 | 9.49 | 527,164 | 176 / 11 | 0.00 |
| 30_cuspatial_linestring_trajectory / nearest_linestring | 2.45 | 2.45 | 2.45 | 2.45 | 564,386 | 7 / 7 | 0.04 |
| 30_cuspatial_linestring_trajectory / trajectory | 0.33 | 0.35 | 0.35 | 0.35 | 530,699 | 114 / 0 | 0.00 |
| 31_nvcomp_crc32 / crc32 | 5.45 | 9.57 | 13.60 | 14.40 | 524,390 | 8,026 / 12 | 0.18 |
| 31_nvcomp_crc32 / crc32c | 5.71 | 9.57 | 13.69 | 14.43 | 524,383 | 8,079 / 13 | 0.18 |

## large

### 크기

| case / variant | storage GiB | cache 대비 | GPU peak GiB (direct / BaM) | SSD 읽기 GiB/실행 (×1) | note |
| --- | --- | --- | --- | --- | --- |
| 01_cuvs_refine / refine | 8.00 | 2.00× | 8.5 / 12.9 | 15.36 |  |
| 02_cuvs_ivf_flat / ivf_flat | 8.02 | 2.00× | 9.4 / 13.8 | 22.71 |  |
| 03_cuvs_cagra / graph_search | 8.00 | 2.00× | 9.8 / 14.2 | 3.63 |  |
| 04_cudf_filter_gather / filter_gather | 8.00 | 2.00× | 10.5 / 14.9 | 24.01 |  |
| 05_cudf_join_gather / join_gather | 8.00 | 2.00× | 13.3 / 17.7 | 24.02 |  |
| 06_cugraph_sample_gather / online | 7.99 | 2.00× | 8.9 / 13.3 | 2.59 |  |
| 06_cugraph_sample_gather / replay | 7.99 | 2.00× | 8.5 / 13.3 | 1.89 |  |
| 07_nvcomp_decompress / text | 8.00 | 2.00× | 39.3 / 43.8 | 24.01 |  |
| 08_cuvs_bruteforce_knn / knn | 8.00 | 2.00× | 12.5 / 16.9 | 24.07 |  |
| 09_cudf_groupby_agg / groupby | 8.00 | 2.00× | 8.5 / 12.9 | 24.08 |  |
| 10_cuml_kmeans_assign / kmeans_assign | 8.00 | 2.00× | 8.7 / 13.1 | 24.06 |  |
| 11_faiss_ivfpq / ivf_pq | 8.00 | 2.00× | 16.0 / 20.4 | 2.53 |  |
| 12_cudf_sort / sort_gather | 8.00 | 2.00× | 24.7 / 29.1 | 24.01 |  |
| 13_cudf_strings / strings_match | 8.00 | 2.00× | 11.9 / 16.3 | 414.93 |  |
| 14_cudf_csv_decode / csv_decode | 7.91 | 1.98× | 20.4 / 24.8 | 466.55 |  |
| 15_cugraph_bfs / bfs | 7.96 | 1.99× | 8.7 / 13.2 | 1142.06 |  |
| 16_cugraph_pagerank_cc / components | 7.96 | 1.99× | 8.4 / 13.4 | 95.81 |  |
| 16_cugraph_pagerank_cc / pagerank | 7.96 | 1.99× | 8.7 / 13.6 | 119.76 |  |
| 17_cugraph_louvain_modularity / leiden | 7.96 | 1.99× | 8.8 / 13.2 | 23.95 |  |
| 17_cugraph_louvain_modularity / louvain | 7.96 | 1.99× | 8.8 / 13.2 | 23.95 |  |
| 17_cugraph_louvain_modularity / louvain_level0 | 7.96 | 1.99× | 13.7 / 18.1 | 119.79 |  |
| 19_cuml_pca_scaler / pca | 8.00 | 2.00× | 24.5 / 28.9 | 48.04 |  |
| 19_cuml_pca_scaler / scaler | 8.00 | 2.00× | 16.7 / 21.1 | 72.19 |  |
| 21_cuspatial_pip_join / grid_build | 8.00 | 2.00× | 34.9 / 39.4 | 48.14 |  |
| 21_cuspatial_pip_join / grid_join | 8.00 | 2.00× | 14.4 / 18.9 | 2.34 |  |
| 22_dataframe_query / partitioned | 8.00 | 2.00× | 8.5 / 12.9 | 24.09 |  |
| 22_dataframe_query / single | 8.00 | 2.00× | 8.5 / 12.9 | 343.13 |  |
| 23_nvcomp_codecs / lz4_encode | 8.00 | 2.00× | 26.5 / 30.9 | 24.09 |  |
| 23_nvcomp_codecs / snappy_decode | 8.00 | 2.00× | 41.9 / 46.3 | 24.01 |  |
| 24_dali_resize_normalize / resize_normalize | 8.00 | 2.00× | 22.1 / 26.5 | 24.11 |  |
| 25_cuvs_ivf_build / ivf_build | 8.00 | 2.00× | 18.0 / 22.4 | 225.02 |  |
| 26_cuvs_quantize / binary | 8.00 | 2.00× | 8.7 / 13.1 | 24.07 |  |
| 26_cuvs_quantize / scalar | 8.00 | 2.00× | 10.5 / 14.9 | 24.17 |  |
| 27_cudf_transform_rolling / rolling | 8.00 | 2.00× | 40.5 / 44.9 | 24.11 |  |
| 27_cudf_transform_rolling / transform | 8.00 | 2.00× | 14.8 / 19.2 | 24.07 |  |
| 28_cugraph_triangle_jaccard / jaccard | 7.96 | 1.99× | 8.4 / 13.5 | 136.06 |  |
| 28_cugraph_triangle_jaccard / triangles | 7.96 | 1.99× | 8.9 / 13.4 | 2153.92 |  |
| 29_cuml_onehot_tfidf / onehot | 8.00 | 2.00× | 16.5 / 20.9 | 24.07 | tfidf: capped at 7.5 GiB of storage by GPU memory (target 8 GiB) |
| 29_cuml_onehot_tfidf / tfidf | 7.52 | 1.88× | 66.5 / 70.9 | 389.65 | tfidf: capped at 7.5 GiB of storage by GPU memory (target 8 GiB) |
| 30_cuspatial_linestring_trajectory / nearest_linestring | 8.00 | 2.00× | 16.5 / 20.9 | 24.23 |  |
| 30_cuspatial_linestring_trajectory / trajectory | 8.00 | 2.00× | 16.7 / 21.2 | 25.94 |  |
| 31_nvcomp_crc32 / crc32 | 8.00 | 2.00× | 8.5 / 12.9 | 24.00 |  |
| 31_nvcomp_crc32 / crc32c | 8.00 | 2.00× | 8.5 / 12.9 | 24.00 |  |

### cold

| case / variant | direct | BaM ×1 | BaM ×2 | BaM ×4 | BaM ×8 | ×8 speedup | BaM ×8 / direct |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 01_cuvs_refine / refine | 2.44 | 923.1 | 466.3 | 267.1 | 206.6 | 4.47× | 84.83× |
| 02_cuvs_ivf_flat / ivf_flat | 67.57 | 1,582.2 | 833.8 | 513.9 | 469.8 | 3.37× | 6.95× |
| 03_cuvs_cagra / graph_search | 11.12 | 678.7 | 376.7 | 256.8 | 248.1 | 2.74× | 22.31× |
| 04_cudf_filter_gather / filter_gather | 56.76 | 1,456.5 | 772.2 | 518.7 | 426.6 | 3.41× | 7.52× |
| 05_cudf_join_gather / join_gather | 57.08 | 1,543.5 | 894.4 | 693.7 | 631.7 | 2.44× | 11.07× |
| 06_cugraph_sample_gather / online | 16.79 | 471.5 | 248.6 | 160.2 | 132.4 | 3.56× | 7.89× |
| 06_cugraph_sample_gather / replay | 1.06 | 331.1 | 169.6 | 105.4 | 86.78 | 3.82× | 81.81× |
| 07_nvcomp_decompress / text | 1,116.3 | 2,653.6 | 1,961.0 | 1,678.8 | 1,605.6 | 1.65× | 1.44× |
| 08_cuvs_bruteforce_knn / knn | 5,721.7 | 7,827.9 | 7,290.7 | 7,270.3 | 7,278.4 | 1.08× | 1.27× |
| 09_cudf_groupby_agg / groupby | 82.85 | 1,860.1 | 1,413.3 | 1,408.6 | 1,409.0 | 1.32× | 17.01× |
| 10_cuml_kmeans_assign / kmeans_assign | 187.4 | 2,278.4 | 1,747.7 | 1,734.0 | 1,734.0 | 1.31× | 9.25× |
| 11_faiss_ivfpq / ivf_pq | 745.4 | 782.5 | 673.1 | 666.7 | 670.5 | 1.17× | 0.90× |
| 12_cudf_sort / sort_gather | 10,903.6 | 12,657.9 | 12,026.2 | 11,771.4 | 11,732.8 | 1.08× | 1.08× |
| 13_cudf_strings / strings_match | 160.3 | 24,651.0 | 14,773.5 | 13,803.8 | 13,761.9 | 1.79× | 85.86× |
| 14_cudf_csv_decode / csv_decode | 1,711.2 | 32,146.1 | 20,113.3 | 15,496.3 | 15,369.3 | 2.09× | 8.98× |
| 15_cugraph_bfs / bfs | 134.6 | 68,084.5 | 35,194.6 | 22,235.5 | 20,025.4 | 3.40× | 148.80× |
| 16_cugraph_pagerank_cc / components | 230.4 | 7,452.6 | 5,820.4 | 5,508.9 | 5,494.3 | 1.36× | 23.85× |
| 16_cugraph_pagerank_cc / pagerank | 384.5 | 9,447.8 | 7,399.2 | 7,004.9 | 7,008.9 | 1.35× | 18.23× |
| 17_cugraph_louvain_modularity / leiden | 47.60 | 1,841.3 | 1,441.9 | 1,370.0 | 1,366.8 | 1.35× | 28.72× |
| 17_cugraph_louvain_modularity / louvain | 48.49 | 1,843.3 | 1,444.1 | 1,371.7 | 1,367.2 | 1.35× | 28.19× |
| 17_cugraph_louvain_modularity / louvain_level0 | 54,344.4 | 62,609.3 | 60,700.4 | 60,435.1 | 60,425.7 | 1.04× | 1.11× |
| 19_cuml_pca_scaler / pca | 253.5 | 3,191.0 | 1,865.7 | 1,284.0 | 1,204.7 | 2.65× | 4.75× |
| 19_cuml_pca_scaler / scaler | 166.6 | 5,831.9 | 4,512.6 | 3,896.6 | 3,717.9 | 1.57× | 22.32× |
| 21_cuspatial_pip_join / grid_build | 29,448.4 | 33,343.8 | 32,295.1 | 32,280.1 | 32,241.2 | 1.03× | 1.09× |
| 21_cuspatial_pip_join / grid_join | 58.07 | 535.4 | 342.6 | 293.8 | 292.1 | 1.83× | 5.03× |
| 22_dataframe_query / partitioned | 519.7 | 2,758.3 | 2,469.4 | 2,471.0 | 2,459.5 | 1.12× | 4.73× |
| 22_dataframe_query / single | 671.2 | 21,958.0 | 14,472.3 | 13,572.5 | 13,540.1 | 1.62× | 20.17× |
| 23_nvcomp_codecs / lz4_encode | 3,004.8 | 3,490.0 | 3,486.1 | 3,482.3 | 3,478.5 | 1.00× | 1.16× |
| 23_nvcomp_codecs / snappy_decode | 1,316.8 | 2,826.9 | 2,132.9 | 1,846.0 | 1,773.1 | 1.59× | 1.35× |
| 24_dali_resize_normalize / resize_normalize | 59.99 | 2,531.4 | 2,239.0 | 2,238.1 | 2,235.5 | 1.13× | 37.26× |
| 25_cuvs_ivf_build / ivf_build | 5,203.2 | 19,250.2 | 12,801.4 | 10,017.9 | 9,375.2 | 2.05× | 1.80× |
| 26_cuvs_quantize / binary | 25.54 | 2,028.1 | 1,448.6 | 1,337.9 | 1,347.1 | 1.51× | 52.74× |
| 26_cuvs_quantize / scalar | 33.90 | 2,623.3 | 2,592.0 | 2,619.2 | 2,621.2 | 1.00× | 77.32× |
| 27_cudf_transform_rolling / rolling | 61.28 | 2,425.0 | 2,211.3 | 2,212.1 | 2,211.0 | 1.10× | 36.08× |
| 27_cudf_transform_rolling / transform | 14.49 | 1,759.6 | 1,327.5 | 1,299.2 | 1,297.2 | 1.36× | 89.50× |
| 28_cugraph_triangle_jaccard / jaccard | 95.59 | 9,787.8 | 7,625.1 | 7,712.6 | 7,579.1 | 1.29× | 79.29× |
| 28_cugraph_triangle_jaccard / triangles | 654.3 | 128,447.0 | 119,517.0 | 122,649.0 | 121,604.0 | 1.06× | 185.87× |
| 29_cuml_onehot_tfidf / onehot | 35.13 | 1,966.3 | 1,410.2 | 1,328.5 | 1,340.5 | 1.47× | 38.16× |
| 29_cuml_onehot_tfidf / tfidf | 19,398.4 | 41,191.7 | 33,993.0 | 33,913.3 | 33,831.7 | 1.22× | 1.74× |
| 30_cuspatial_linestring_trajectory / nearest_linestring | 2,666.5 | 3,551.7 | 3,553.3 | 3,552.7 | 3,552.4 | 1.00× | 1.33× |
| 30_cuspatial_linestring_trajectory / trajectory | 50,815.4 | 53,010.3 | 52,352.3 | 52,204.3 | 52,175.1 | 1.02× | 1.03× |
| 31_nvcomp_crc32 / crc32 | 20.84 | 1,440.9 | 904.6 | 633.5 | 612.6 | 2.35× | 29.40× |
| 31_nvcomp_crc32 / crc32c | 20.83 | 1,457.5 | 896.9 | 631.6 | 611.3 | 2.38× | 29.35× |

### warm

| case / variant | direct | BaM ×1 | BaM ×2 | BaM ×4 | BaM ×8 | ×8 speedup | BaM ×8 / direct |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 01_cuvs_refine / refine | 2.37 | 889.0 | 448.3 | 255.8 | 199.1 | 4.47× | 84.09× |
| 02_cuvs_ivf_flat / ivf_flat | 68.82 | 1,251.7 | 652.7 | 410.3 | 403.6 | 3.10× | 5.86× |
| 03_cuvs_cagra / graph_search | 11.05 | 38.96 | 39.40 | 38.91 | 38.90 | 1.00× | 3.52× |
| 04_cudf_filter_gather / filter_gather | 56.61 | 1,456.5 | 776.6 | 521.2 | 429.5 | 3.39× | 7.59× |
| 05_cudf_join_gather / join_gather | 56.99 | 1,570.4 | 906.3 | 694.3 | 630.3 | 2.49× | 11.06× |
| 06_cugraph_sample_gather / online | 16.65 | 19.73 | 19.73 | 19.71 | 19.71 | 1.00× | 1.18× |
| 06_cugraph_sample_gather / replay | 0.956 | 3.78 | 3.78 | 3.77 | 3.77 | 1.00× | 3.94× |
| 07_nvcomp_decompress / text | 1,116.1 | 2,653.9 | 1,962.9 | 1,683.2 | 1,608.9 | 1.65× | 1.44× |
| 08_cuvs_bruteforce_knn / knn | 5,726.2 | 7,831.5 | 7,310.6 | 7,289.6 | 7,290.5 | 1.07× | 1.27× |
| 09_cudf_groupby_agg / groupby | 82.74 | 1,902.3 | 1,422.2 | 1,414.0 | 1,413.0 | 1.35× | 17.08× |
| 10_cuml_kmeans_assign / kmeans_assign | 187.3 | 2,291.9 | 1,751.9 | 1,748.4 | 1,749.3 | 1.31× | 9.34× |
| 11_faiss_ivfpq / ivf_pq | 746.4 | 302.5 | 302.7 | 302.5 | 302.8 | 1.00× | 0.41× |
| 12_cudf_sort / sort_gather | 10,904.5 | 12,659.2 | 12,009.5 | 11,753.5 | 11,715.8 | 1.08× | 1.07× |
| 13_cudf_strings / strings_match | 160.1 | 24,701.9 | 15,003.8 | 14,049.5 | 13,848.8 | 1.78× | 86.49× |
| 14_cudf_csv_decode / csv_decode | 1,711.8 | 32,015.5 | 20,081.3 | 15,370.0 | 15,290.3 | 2.09× | 8.93× |
| 15_cugraph_bfs / bfs | 133.9 | 68,016.2 | 35,928.8 | 22,335.4 | 20,365.1 | 3.34× | 152.13× |
| 16_cugraph_pagerank_cc / components | 230.0 | 7,480.8 | 5,832.0 | 5,514.7 | 5,502.6 | 1.36× | 23.93× |
| 16_cugraph_pagerank_cc / pagerank | 393.8 | 9,503.7 | 7,450.1 | 7,041.2 | 7,017.4 | 1.35× | 17.82× |
| 17_cugraph_louvain_modularity / leiden | 47.81 | 1,872.3 | 1,458.6 | 1,379.2 | 1,375.5 | 1.36× | 28.77× |
| 17_cugraph_louvain_modularity / louvain | 48.51 | 1,872.1 | 1,460.8 | 1,381.0 | 1,377.0 | 1.36× | 28.38× |
| 17_cugraph_louvain_modularity / louvain_level0 | 54,351.8 | 62,628.8 | 60,710.8 | 60,419.6 | 60,424.2 | 1.04× | 1.11× |
| 19_cuml_pca_scaler / pca | 253.5 | 3,185.7 | 1,868.5 | 1,288.9 | 1,204.6 | 2.64× | 4.75× |
| 19_cuml_pca_scaler / scaler | 166.5 | 5,874.6 | 4,511.5 | 3,901.0 | 3,720.9 | 1.58× | 22.35× |
| 21_cuspatial_pip_join / grid_build | 29,449.3 | 33,397.6 | 32,307.1 | 32,276.4 | 32,238.9 | 1.04× | 1.09× |
| 21_cuspatial_pip_join / grid_join | 57.99 | 212.1 | 212.0 | 211.8 | 212.0 | 1.00× | 3.66× |
| 22_dataframe_query / partitioned | 519.5 | 2,786.1 | 2,477.3 | 2,499.2 | 2,478.5 | 1.12× | 4.77× |
| 22_dataframe_query / single | 671.0 | 21,955.2 | 14,495.8 | 13,568.3 | 13,586.0 | 1.62× | 20.25× |
| 23_nvcomp_codecs / lz4_encode | 3,004.7 | 3,491.6 | 3,487.2 | 3,483.7 | 3,481.6 | 1.00× | 1.16× |
| 23_nvcomp_codecs / snappy_decode | 1,316.6 | 2,827.0 | 2,133.0 | 1,847.3 | 1,777.7 | 1.59× | 1.35× |
| 24_dali_resize_normalize / resize_normalize | 59.92 | 2,508.4 | 2,256.8 | 2,251.4 | 2,250.1 | 1.11× | 37.55× |
| 25_cuvs_ivf_build / ivf_build | 5,202.0 | 18,709.4 | 12,651.3 | 9,860.2 | 9,224.1 | 2.03× | 1.77× |
| 26_cuvs_quantize / binary | 25.44 | 2,059.4 | 1,484.0 | 1,348.4 | 1,358.9 | 1.52× | 53.43× |
| 26_cuvs_quantize / scalar | 33.78 | 2,646.0 | 2,615.2 | 2,644.7 | 2,643.6 | 1.00× | 78.26× |
| 27_cudf_transform_rolling / rolling | 61.10 | 2,431.0 | 2,217.5 | 2,216.7 | 2,216.8 | 1.10× | 36.28× |
| 27_cudf_transform_rolling / transform | 14.42 | 1,786.2 | 1,347.1 | 1,311.6 | 1,310.6 | 1.36× | 90.86× |
| 28_cugraph_triangle_jaccard / jaccard | 95.45 | 9,294.8 | 7,472.9 | 7,539.1 | 7,554.7 | 1.23× | 79.15× |
| 28_cugraph_triangle_jaccard / triangles | 655.0 | 130,004.5 | 122,365.0 | 123,260.5 | 123,027.5 | 1.06× | 187.84× |
| 29_cuml_onehot_tfidf / onehot | 35.10 | 2,012.3 | 1,445.8 | 1,332.8 | 1,346.6 | 1.49× | 38.36× |
| 29_cuml_onehot_tfidf / tfidf | 19,390.5 | 41,047.8 | 34,433.8 | 34,174.9 | 34,293.1 | 1.20× | 1.77× |
| 30_cuspatial_linestring_trajectory / nearest_linestring | 2,665.9 | 3,563.6 | 3,560.5 | 3,561.6 | 3,562.2 | 1.00× | 1.34× |
| 30_cuspatial_linestring_trajectory / trajectory | 50,810.3 | 52,742.6 | 52,148.2 | 52,049.1 | 52,047.4 | 1.01× | 1.02× |
| 31_nvcomp_crc32 / crc32 | 20.77 | 1,448.8 | 894.7 | 633.5 | 600.8 | 2.41× | 28.92× |
| 31_nvcomp_crc32 / crc32c | 20.78 | 1,479.8 | 902.4 | 639.6 | 604.1 | 2.45× | 29.08× |

### emulated SSD 처리량

실행 하나의 SSD 읽기 bytes / emulator가 명령을 처리한 구간(첫 fetch–마지막 completion). 설정 bandwidth: ×1 6.1 GB/s, ×2 12.2 GB/s, ×4 24.4 GB/s, ×8 50.0 GB/s.

| case / variant | ×1 GB/s | ×2 GB/s | ×4 GB/s | ×8 GB/s | ×1 명령 수 | in-flight 평균 ×1 / ×8 | emulator warp busy ×8 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 01_cuvs_refine / refine | 6.11 | 12.11 | 21.18 | 27.27 | 4,033,212 | 659 / 14 | 0.61 |
| 02_cuvs_ivf_flat / ivf_flat | 5.98 | 11.44 | 18.34 | 19.16 | 5,965,108 | 520 / 21 | 0.58 |
| 03_cuvs_cagra / graph_search | 5.75 | 10.37 | 15.23 | 15.77 | 958,517 | 165 / 19 | 0.39 |
| 04_cudf_filter_gather / filter_gather | 5.97 | 11.33 | 17.08 | 20.89 | 6,308,778 | 401 / 10 | 0.29 |
| 05_cudf_join_gather / join_gather | 5.51 | 9.55 | 12.39 | 13.63 | 6,336,853 | 241 / 10 | 0.25 |
| 06_cugraph_sample_gather / online | 5.92 | 11.26 | 17.53 | 21.28 | 680,606 | 2,382 / 10 | 0.15 |
| 06_cugraph_sample_gather / replay | 6.12 | 11.95 | 19.24 | 23.37 | 495,692 | 387 / 12 | 0.17 |
| 07_nvcomp_decompress / text | 3.84 | 5.56 | 6.79 | 7.21 | 6,303,783 | 378 / 4 | 0.03 |
| 08_cuvs_bruteforce_knn / knn | 1.44 | 1.58 | 1.59 | 1.59 | 6,429,371 | 7 / 3 | 0.05 |
| 09_cudf_groupby_agg / groupby | 4.56 | 6.07 | 6.10 | 6.11 | 6,460,328 | 22 / 15 | 0.34 |
| 10_cuml_kmeans_assign / kmeans_assign | 3.76 | 4.93 | 4.95 | 4.95 | 6,427,630 | 17 / 9 | 0.18 |
| 11_faiss_ivfpq / ivf_pq | 3.49 | 4.07 | 4.11 | 4.08 | 678,492 | 15 / 8 | 0.10 |
| 12_cudf_sort / sort_gather | 0.68 | 0.72 | 0.73 | 0.73 | 6,321,139 | 1 / 0 | 0.01 |
| 13_cudf_strings / strings_match | 6.02 | 11.32 | 16.22 | 16.35 | 109,103,822 | 335 / 21 | 0.48 |
| 14_cudf_csv_decode / csv_decode | 5.21 | 8.32 | 10.76 | 10.77 | 123,434,690 | 76 / 14 | 0.36 |
| 15_cugraph_bfs / bfs | 6.00 | 11.38 | 19.16 | 21.81 | 300,078,386 | 475 / 15 | 0.52 |
| 16_cugraph_pagerank_cc / components | 4.59 | 5.88 | 6.22 | 6.24 | 25,654,856 | 33 / 10 | 0.25 |
| 16_cugraph_pagerank_cc / pagerank | 4.54 | 5.80 | 6.14 | 6.15 | 32,067,447 | 32 / 10 | 0.25 |
| 17_cugraph_louvain_modularity / leiden | 4.61 | 5.90 | 6.23 | 6.25 | 6,413,804 | 33 / 10 | 0.26 |
| 17_cugraph_louvain_modularity / louvain | 4.61 | 5.89 | 6.23 | 6.24 | 6,413,861 | 33 / 10 | 0.26 |
| 17_cugraph_louvain_modularity / louvain_level0 | 0.76 | 0.79 | 0.80 | 0.80 | 32,112,722 | 5 / 1 | 0.03 |
| 19_cuml_pca_scaler / pca | 5.43 | 9.32 | 13.60 | 14.56 | 12,667,338 | 197 / 14 | 0.42 |
| 19_cuml_pca_scaler / scaler | 4.41 | 5.73 | 6.63 | 6.95 | 19,282,744 | 152 / 8 | 0.17 |
| 21_cuspatial_pip_join / grid_build | 0.52 | 0.53 | 0.53 | 0.54 | 12,865,456 | 4 / 1 | 0.02 |
| 21_cuspatial_pip_join / grid_join | 5.98 | 11.05 | 14.05 | 14.17 | 615,734 | 658 / 27 | 0.06 |
| 22_dataframe_query / partitioned | 3.13 | 3.52 | 3.49 | 3.52 | 6,479,429 | 20 / 8 | 0.18 |
| 22_dataframe_query / single | 5.60 | 8.53 | 9.15 | 9.13 | 91,155,012 | 78 / 16 | 0.36 |
| 23_nvcomp_codecs / lz4_encode | 2.47 | 2.48 | 2.48 | 2.48 | 6,486,253 | 10 / 6 | 0.23 |
| 23_nvcomp_codecs / snappy_decode | 3.65 | 5.18 | 6.26 | 6.60 | 6,304,261 | 357 / 3 | 0.03 |
| 24_dali_resize_normalize / resize_normalize | 3.44 | 3.85 | 3.85 | 3.86 | 6,530,598 | 12 / 9 | 0.10 |
| 25_cuvs_ivf_build / ivf_build | 4.26 | 6.35 | 7.81 | 8.28 | 59,231,117 | 208 / 5 | 0.18 |
| 26_cuvs_quantize / binary | 4.23 | 5.85 | 6.41 | 6.36 | 6,429,637 | 22 / 11 | 0.23 |
| 26_cuvs_quantize / scalar | 3.28 | 3.32 | 3.28 | 3.28 | 6,647,134 | 8 / 8 | 0.17 |
| 27_cudf_transform_rolling / rolling | 3.56 | 3.90 | 3.90 | 3.90 | 6,526,472 | 13 / 9 | 0.06 |
| 27_cudf_transform_rolling / transform | 4.85 | 6.43 | 6.59 | 6.60 | 6,440,926 | 27 / 14 | 0.14 |
| 28_cugraph_triangle_jaccard / jaccard | 5.15 | 6.42 | 6.38 | 6.40 | 35,812,141 | 670 / 8 | 0.19 |
| 28_cugraph_triangle_jaccard / triangles | 5.92 | 10.43 | 13.89 | 13.98 | 567,626,567 | 405 / 19 | 0.43 |
| 29_cuml_onehot_tfidf / onehot | 4.32 | 6.01 | 6.47 | 6.41 | 6,430,990 | 22 / 11 | 0.10 |
| 29_cuml_onehot_tfidf / tfidf | 3.96 | 5.58 | 5.74 | 5.71 | 102,547,936 | 222 / 15 | 0.14 |
| 30_cuspatial_linestring_trajectory / nearest_linestring | 2.44 | 2.44 | 2.44 | 2.44 | 6,771,882 | 7 / 7 | 0.14 |
| 30_cuspatial_linestring_trajectory / trajectory | 0.18 | 0.18 | 0.18 | 0.18 | 6,864,279 | 2 / 1 | 0.00 |
| 31_nvcomp_crc32 / crc32 | 5.81 | 9.58 | 13.60 | 14.31 | 6,292,385 | 8,033 / 13 | 0.27 |
| 31_nvcomp_crc32 / crc32c | 5.79 | 9.57 | 13.53 | 14.20 | 6,292,431 | 7,951 / 12 | 0.27 |

## xlarge

### 크기

| case / variant | storage GiB | cache 대비 | GPU peak GiB (direct / BaM) | SSD 읽기 GiB/실행 (×1) | note |
| --- | --- | --- | --- | --- | --- |
| 01_cuvs_refine / refine | 32.00 | 8.00× | 32.5 / 37.2 | 84.28 |  |
| 02_cuvs_ivf_flat / ivf_flat | 32.03 | 8.01× | 31.5 / 40.8 | 161.94 |  |
| 03_cuvs_cagra / graph_search | 32.00 | 8.00× | 32.5 / 58.4 | 57.38 |  |
| 04_cudf_filter_gather / filter_gather | 32.00 | 8.00× | 40.5 / 45.1 | 96.03 |  |
| 05_cudf_join_gather / join_gather | 32.00 | 8.00× | 51.7 / 56.3 | 96.09 |  |
| 06_cugraph_sample_gather / online | 31.94 | 7.98× | 34.0 / 38.6 | 31.08 |  |
| 06_cugraph_sample_gather / replay | 31.94 | 7.98× | 32.9 / 38.6 | 22.62 |  |
| 07_nvcomp_decompress / text | 13.59 | 3.40× | 66.5 / 70.9 | 40.77 | capped at 13.6 GiB of storage by GPU memory (target 32 GiB) |
| 08_cuvs_bruteforce_knn / knn | 32.00 | 8.00× | 48.5 / 53.1 | 96.26 |  |
| 09_cudf_groupby_agg / groupby | 32.00 | 8.00× | 32.5 / 37.1 | 96.33 |  |
| 10_cuml_kmeans_assign / kmeans_assign | 32.00 | 8.00× | 33.5 / 38.1 | 96.25 |  |
| 11_faiss_ivfpq / ivf_pq | 32.00 | 8.00× | 62.5 / 67.1 | 37.39 |  |
| 12_cudf_sort / sort_gather | 21.82 | 5.45× | 66.5 / 71.0 | 2455.06 | capped at 21.8 GiB of storage by GPU memory (target 32 GiB) |
| 13_cudf_strings / strings_match | 32.00 | 8.00× | 46.1 / 50.7 | 1679.00 |  |
| 14_cudf_csv_decode / csv_decode | 26.17 | 6.54× | 66.1 / 70.7 | 1559.53 | capped at 27.2 GiB of storage by GPU memory (target 32 GiB) |
| 15_cugraph_bfs / bfs | 31.86 | 7.97× | 33.8 / 38.4 | 20191.91 |  |
| 16_cugraph_pagerank_cc / components | 31.86 | 7.97× | 34.3 / 38.9 | 383.53 |  |
| 16_cugraph_pagerank_cc / pagerank | 31.86 | 7.97× | 35.3 / 39.9 | 479.41 |  |
| 17_cugraph_louvain_modularity / leiden | 31.86 | 7.97× | 33.8 / 38.4 | 95.88 |  |
| 17_cugraph_louvain_modularity / louvain | 31.86 | 7.97× | 32.3 / 38.4 | 95.88 |  |
| 17_cugraph_louvain_modularity / louvain_level0 | 31.86 | 7.97× | 53.3 / 57.9 | 479.49 |  |
| 19_cuml_pca_scaler / pca | 22.00 | 5.50× | 66.5 / 71.0 | 132.11 | pca: capped at 22.0 GiB of storage by GPU memory (target 32 GiB) |
| 19_cuml_pca_scaler / scaler | 32.00 | 8.00× | 65.5 / 70.1 | 288.78 | pca: capped at 22.0 GiB of storage by GPU memory (target 32 GiB) |
| 21_cuspatial_pip_join / grid_build | 15.09 | 3.77× | 65.5 / 69.9 | 90.77 | capped at 15.1 GiB of storage by GPU memory (target 32 GiB) |
| 21_cuspatial_pip_join / grid_join | 15.09 | 3.77× | 26.8 / 31.3 | 26.49 | capped at 15.1 GiB of storage by GPU memory (target 32 GiB) |
| 22_dataframe_query / partitioned | 32.00 | 8.00× | 32.5 / 37.1 | 96.36 |  |
| 22_dataframe_query / single | 32.00 | 8.00× | 32.5 / 37.1 | 2029.69 |  |
| 23_nvcomp_codecs / lz4_encode | 20.28 | 5.07× | 66.5 / 71.0 | 61.08 | snappy_decode: capped at 12.7 GiB of storage by GPU memory (target 32 GiB); lz4_encode: capped at 20.3 GiB of storage by GPU memory (target 32 GiB) |
| 23_nvcomp_codecs / snappy_decode | 12.74 | 3.18× | 66.5 / 70.9 | 38.22 | snappy_decode: capped at 12.7 GiB of storage by GPU memory (target 32 GiB); lz4_encode: capped at 20.3 GiB of storage by GPU memory (target 32 GiB) |
| 24_dali_resize_normalize / resize_normalize | 24.44 | 6.11× | 66.5 / 71.0 | 73.68 | capped at 24.4 GiB of storage by GPU memory (target 32 GiB) |
| 25_cuvs_ivf_build / ivf_build | 30.12 | 7.53× | 66.5 / 71.1 | 1378.09 | capped at 30.1 GiB of storage by GPU memory (target 32 GiB) |
| 26_cuvs_quantize / binary | 32.00 | 8.00× | 33.5 / 38.1 | 96.26 |  |
| 26_cuvs_quantize / scalar | 32.00 | 8.00× | 40.5 / 45.1 | 96.68 |  |
| 27_cudf_transform_rolling / rolling | 13.20 | 3.30× | 66.5 / 70.9 | 39.79 | rolling: capped at 13.2 GiB of storage by GPU memory (target 32 GiB) |
| 27_cudf_transform_rolling / transform | 32.00 | 8.00× | 57.7 / 62.3 | 96.29 | rolling: capped at 13.2 GiB of storage by GPU memory (target 32 GiB) |
| 28_cugraph_triangle_jaccard / jaccard | 31.86 | 7.97× | 35.1 / 39.7 | 1181.41 |  |
| 28_cugraph_triangle_jaccard / triangles | 31.86 | 7.97× | 34.3 / 38.9 | 11871.42 |  |
| 29_cuml_onehot_tfidf / onehot | 32.00 | 8.00× | 64.5 / 69.1 | 96.26 | tfidf: capped at 7.5 GiB of storage by GPU memory (target 32 GiB) |
| 29_cuml_onehot_tfidf / tfidf | 7.52 | 1.88× | 66.5 / 70.9 | 390.04 | tfidf: capped at 7.5 GiB of storage by GPU memory (target 32 GiB) |
| 30_cuspatial_linestring_trajectory / nearest_linestring | 32.00 | 8.00× | 64.5 / 69.1 | 96.92 | trajectory: capped at 8.0 GiB of storage by kernel / reference cost (target 32 GiB): the GPU sort's 7 radix passes each scan n / 4 histogram entries in one thread |
| 30_cuspatial_linestring_trajectory / trajectory | 8.00 | 2.00× | 16.7 / 21.2 | 25.94 | trajectory: capped at 8.0 GiB of storage by kernel / reference cost (target 32 GiB): the GPU sort's 7 radix passes each scan n / 4 histogram entries in one thread |
| 31_nvcomp_crc32 / crc32 | 32.00 | 8.00× | 32.5 / 37.1 | 96.00 |  |
| 31_nvcomp_crc32 / crc32c | 32.00 | 8.00× | 32.5 / 37.1 | 96.00 |  |

### cold

| case / variant | direct | BaM ×1 | BaM ×2 | BaM ×4 | BaM ×8 | ×8 speedup | BaM ×8 / direct |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 01_cuvs_refine / refine | 9.59 | 4,952.3 | 2,498.9 | 1,475.1 | 1,170.7 | 4.23× | 122.09× |
| 02_cuvs_ivf_flat / ivf_flat | 183.4 | 9,566.9 | 5,207.0 | 3,319.9 | 2,759.6 | 3.47× | 15.05× |
| 03_cuvs_cagra / graph_search | 30.98 | 3,499.6 | 1,841.2 | 1,145.6 | 976.9 | 3.58× | 31.53× |
| 04_cudf_filter_gather / filter_gather | 227.8 | 5,823.0 | 3,111.9 | 2,086.0 | 1,713.9 | 3.40× | 7.52× |
| 05_cudf_join_gather / join_gather | 228.5 | 6,209.7 | 3,593.3 | 2,768.4 | 2,518.0 | 2.47× | 11.02× |
| 06_cugraph_sample_gather / online | 72.69 | 1,886.3 | 991.8 | 629.5 | 519.0 | 3.63× | 7.14× |
| 06_cugraph_sample_gather / replay | 3.88 | 1,323.8 | 676.5 | 423.1 | 343.7 | 3.85× | 88.65× |
| 07_nvcomp_decompress / text | 1,900.7 | 4,499.0 | 3,325.6 | 2,853.7 | 2,723.9 | 1.65× | 1.43× |
| 08_cuvs_bruteforce_knn / knn | 22,841.5 | 31,292.6 | 29,157.5 | 29,065.3 | 29,077.8 | 1.08× | 1.27× |
| 09_cudf_groupby_agg / groupby | 356.5 | 7,554.2 | 5,668.7 | 5,646.2 | 5,659.1 | 1.33× | 15.88× |
| 10_cuml_kmeans_assign / kmeans_assign | 749.4 | 9,252.0 | 7,064.0 | 6,982.1 | 6,941.9 | 1.33× | 9.26× |
| 11_faiss_ivfpq / ivf_pq | 1,553.6 | 3,437.5 | 2,729.4 | 2,671.4 | 2,669.8 | 1.29× | 1.72× |
| 12_cudf_sort / sort_gather | 32,481.3 | 175,955.0 | 104,992.0 | 74,335.5 | 73,646.6 | 2.39× | 2.27× |
| 13_cudf_strings / strings_match | 640.7 | 100,847.0 | 78,212.8 | 67,149.2 | 66,351.9 | 1.52× | 103.57× |
| 14_cudf_csv_decode / csv_decode | 5,667.6 | 107,548.0 | 70,216.8 | 53,373.1 | 53,482.0 | 2.01× | 9.44× |
| 15_cugraph_bfs / bfs | 576.0 | 1,182,610.0 | 599,006.0 | 345,014.0 | 280,055.0 | 4.22× | 486.25× |
| 16_cugraph_pagerank_cc / components | 1,013.5 | 29,890.6 | 23,326.3 | 22,032.6 | 21,996.5 | 1.36× | 21.70× |
| 16_cugraph_pagerank_cc / pagerank | 1,512.0 | 37,656.1 | 29,521.1 | 27,905.7 | 27,904.6 | 1.35× | 18.45× |
| 17_cugraph_louvain_modularity / leiden | 202.9 | 7,444.7 | 5,816.8 | 5,512.9 | 5,491.9 | 1.36× | 27.07× |
| 17_cugraph_louvain_modularity / louvain | 207.7 | 7,425.1 | 5,821.2 | 5,512.8 | 5,489.6 | 1.35× | 26.43× |
| 17_cugraph_louvain_modularity / louvain_level0 | 217,283.0 | 250,343.0 | 242,405.0 | 241,370.0 | 241,797.0 | 1.04× | 1.11× |
| 19_cuml_pca_scaler / pca | 701.0 | 8,680.7 | 5,133.2 | 3,526.0 | 3,323.2 | 2.61× | 4.74× |
| 19_cuml_pca_scaler / scaler | 691.4 | 23,225.9 | 18,031.7 | 15,577.2 | 14,907.9 | 1.56× | 21.56× |
| 21_cuspatial_pip_join / grid_build | 55,787.8 | 63,124.9 | 61,015.8 | 61,046.2 | 61,050.6 | 1.03× | 1.09× |
| 21_cuspatial_pip_join / grid_join | 107.2 | 1,590.9 | 865.2 | 706.8 | 704.9 | 2.26× | 6.58× |
| 22_dataframe_query / partitioned | 2,077.1 | 13,892.5 | 12,416.0 | 12,353.0 | 12,347.4 | 1.13× | 5.94× |
| 22_dataframe_query / single | 2,684.0 | 148,892.0 | 113,473.0 | 107,668.0 | 106,737.0 | 1.39× | 39.77× |
| 23_nvcomp_codecs / lz4_encode | 7,627.4 | 8,822.7 | 8,813.8 | 8,813.6 | 8,810.6 | 1.00× | 1.16× |
| 23_nvcomp_codecs / snappy_decode | 2,100.8 | 4,497.1 | 3,395.2 | 2,939.3 | 2,824.2 | 1.59× | 1.34× |
| 24_dali_resize_normalize / resize_normalize | 184.2 | 7,681.2 | 6,883.2 | 6,857.6 | 6,857.4 | 1.12× | 37.22× |
| 25_cuvs_ivf_build / ivf_build | 20,142.2 | 103,483.0 | 64,303.0 | 48,917.0 | 43,929.9 | 2.36× | 2.18× |
| 26_cuvs_quantize / binary | 104.2 | 8,231.1 | 5,884.9 | 5,384.7 | 5,413.5 | 1.52× | 51.96× |
| 26_cuvs_quantize / scalar | 136.0 | 10,548.1 | 10,544.9 | 10,424.0 | 10,539.0 | 1.00× | 77.49× |
| 27_cudf_transform_rolling / rolling | 101.1 | 3,992.0 | 3,649.1 | 3,644.9 | 3,651.9 | 1.09× | 36.13× |
| 27_cudf_transform_rolling / transform | 57.95 | 7,124.9 | 5,360.6 | 5,236.0 | 5,234.9 | 1.36× | 90.34× |
| 28_cugraph_triangle_jaccard / jaccard | 380.0 | 71,408.3 | 48,317.9 | 49,613.7 | 48,992.0 | 1.46× | 128.93× |
| 28_cugraph_triangle_jaccard / triangles | 3,063.7 | 711,855.0 | 668,600.0 | 605,240.0 | 606,516.0 | 1.17× | 197.97× |
| 29_cuml_onehot_tfidf / onehot | 140.4 | 8,006.7 | 5,707.3 | 5,333.4 | 5,376.8 | 1.49× | 38.28× |
| 29_cuml_onehot_tfidf / tfidf | 19,365.1 | 41,310.2 | 34,144.6 | 34,020.7 | 33,938.0 | 1.22× | 1.75× |
| 30_cuspatial_linestring_trajectory / nearest_linestring | 10,664.8 | 14,229.0 | 14,227.9 | 14,231.6 | 14,227.0 | 1.00× | 1.33× |
| 30_cuspatial_linestring_trajectory / trajectory | 50,772.4 | 53,057.3 | 52,330.4 | 52,193.1 | 52,159.1 | 1.02× | 1.03× |
| 31_nvcomp_crc32 / crc32 | 83.19 | 5,726.1 | 3,578.4 | 2,522.8 | 2,398.9 | 2.39× | 28.84× |
| 31_nvcomp_crc32 / crc32c | 83.17 | 5,758.3 | 3,598.7 | 2,510.8 | 2,406.9 | 2.39× | 28.94× |

### warm

| case / variant | direct | BaM ×1 | BaM ×2 | BaM ×4 | BaM ×8 | ×8 speedup | BaM ×8 / direct |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 01_cuvs_refine / refine | 9.43 | 4,910.6 | 2,476.2 | 1,456.4 | 1,158.1 | 4.24× | 122.75× |
| 02_cuvs_ivf_flat / ivf_flat | 185.2 | 9,493.0 | 5,210.4 | 3,297.8 | 2,750.8 | 3.45× | 14.85× |
| 03_cuvs_cagra / graph_search | 30.83 | 3,435.0 | 1,809.5 | 1,129.5 | 956.4 | 3.59× | 31.02× |
| 04_cudf_filter_gather / filter_gather | 227.7 | 5,821.9 | 3,098.6 | 2,083.9 | 1,711.8 | 3.40× | 7.52× |
| 05_cudf_join_gather / join_gather | 228.4 | 6,287.8 | 3,619.7 | 2,764.9 | 2,516.4 | 2.50× | 11.02× |
| 06_cugraph_sample_gather / online | 72.32 | 1,887.2 | 991.1 | 629.0 | 519.0 | 3.64× | 7.18× |
| 06_cugraph_sample_gather / replay | 3.79 | 1,322.4 | 671.2 | 423.8 | 344.0 | 3.84× | 90.88× |
| 07_nvcomp_decompress / text | 1,900.7 | 4,500.5 | 3,327.7 | 2,855.2 | 2,727.4 | 1.65× | 1.43× |
| 08_cuvs_bruteforce_knn / knn | 22,850.5 | 31,313.8 | 29,160.8 | 29,070.9 | 29,096.8 | 1.08× | 1.27× |
| 09_cudf_groupby_agg / groupby | 356.2 | 7,591.6 | 5,673.8 | 5,649.5 | 5,667.8 | 1.34× | 15.91× |
| 10_cuml_kmeans_assign / kmeans_assign | 749.3 | 9,276.7 | 7,073.8 | 7,000.5 | 6,951.1 | 1.33× | 9.28× |
| 11_faiss_ivfpq / ivf_pq | 1,554.7 | 3,347.4 | 2,652.1 | 2,604.9 | 2,602.2 | 1.29× | 1.67× |
| 12_cudf_sort / sort_gather | 32,483.0 | 176,008.0 | 104,969.5 | 74,452.8 | 73,390.4 | 2.40× | 2.26× |
| 13_cudf_strings / strings_match | 640.5 | 100,564.0 | 78,732.8 | 67,830.1 | 67,329.8 | 1.49× | 105.11× |
| 14_cudf_csv_decode / csv_decode | 5,665.8 | 107,565.0 | 70,143.6 | 53,504.4 | 53,118.6 | 2.02× | 9.38× |
| 15_cugraph_bfs / bfs | 574.5 | 1,186,220.0 | 601,617.5 | 345,831.0 | 280,190.5 | 4.23× | 487.75× |
| 16_cugraph_pagerank_cc / components | 1,011.6 | 29,908.2 | 23,331.2 | 22,027.5 | 22,008.4 | 1.36× | 21.76× |
| 16_cugraph_pagerank_cc / pagerank | 1,655.3 | 37,752.7 | 29,565.5 | 27,942.5 | 27,895.3 | 1.35× | 16.85× |
| 17_cugraph_louvain_modularity / leiden | 202.5 | 7,471.7 | 5,839.1 | 5,520.6 | 5,501.7 | 1.36× | 27.17× |
| 17_cugraph_louvain_modularity / louvain | 207.2 | 7,451.7 | 5,836.9 | 5,524.0 | 5,501.7 | 1.35× | 26.56× |
| 17_cugraph_louvain_modularity / louvain_level0 | 217,241.5 | 250,353.0 | 242,334.0 | 241,716.5 | 241,868.5 | 1.04× | 1.11× |
| 19_cuml_pca_scaler / pca | 701.5 | 8,736.9 | 5,133.8 | 3,528.7 | 3,326.4 | 2.63× | 4.74× |
| 19_cuml_pca_scaler / scaler | 691.5 | 23,193.4 | 18,028.4 | 15,577.6 | 14,915.0 | 1.56× | 21.57× |
| 21_cuspatial_pip_join / grid_build | 55,789.2 | 63,160.8 | 60,997.1 | 61,058.9 | 61,050.7 | 1.03× | 1.09× |
| 21_cuspatial_pip_join / grid_join | 107.0 | 1,574.8 | 854.1 | 704.8 | 703.7 | 2.24× | 6.58× |
| 22_dataframe_query / partitioned | 2,077.1 | 13,858.6 | 12,439.5 | 12,321.6 | 12,341.5 | 1.12× | 5.94× |
| 22_dataframe_query / single | 2,683.8 | 151,080.5 | 112,815.5 | 107,650.0 | 107,399.5 | 1.41× | 40.02× |
| 23_nvcomp_codecs / lz4_encode | 7,627.7 | 8,823.8 | 8,821.4 | 8,814.6 | 8,812.3 | 1.00× | 1.16× |
| 23_nvcomp_codecs / snappy_decode | 2,100.8 | 4,497.5 | 3,395.0 | 2,943.1 | 2,826.6 | 1.59× | 1.35× |
| 24_dali_resize_normalize / resize_normalize | 184.1 | 7,679.8 | 6,894.0 | 6,872.5 | 6,870.2 | 1.12× | 37.31× |
| 25_cuvs_ivf_build / ivf_build | 20,143.2 | 103,506.5 | 64,344.1 | 48,980.2 | 43,830.2 | 2.36× | 2.18× |
| 26_cuvs_quantize / binary | 104.0 | 8,191.5 | 5,910.4 | 5,390.0 | 5,428.5 | 1.51× | 52.18× |
| 26_cuvs_quantize / scalar | 136.1 | 10,569.8 | 10,572.2 | 10,442.8 | 10,562.1 | 1.00× | 77.62× |
| 27_cudf_transform_rolling / rolling | 100.9 | 4,005.2 | 3,655.2 | 3,652.3 | 3,658.2 | 1.09× | 36.26× |
| 27_cudf_transform_rolling / transform | 57.87 | 7,148.0 | 5,376.5 | 5,250.6 | 5,251.5 | 1.36× | 90.74× |
| 28_cugraph_triangle_jaccard / jaccard | 379.7 | 70,921.1 | 47,230.7 | 49,458.9 | 48,928.1 | 1.45× | 128.86× |
| 28_cugraph_triangle_jaccard / triangles | 3,063.4 | 723,748.5 | 662,795.0 | 625,348.0 | 618,570.0 | 1.17× | 201.93× |
| 29_cuml_onehot_tfidf / onehot | 140.4 | 8,040.9 | 5,744.1 | 5,343.4 | 5,382.7 | 1.49× | 38.35× |
| 29_cuml_onehot_tfidf / tfidf | 19,371.4 | 41,113.2 | 34,239.9 | 34,114.9 | 34,241.2 | 1.20× | 1.77× |
| 30_cuspatial_linestring_trajectory / nearest_linestring | 10,662.8 | 14,230.7 | 14,232.3 | 14,238.5 | 14,235.4 | 1.00× | 1.34× |
| 30_cuspatial_linestring_trajectory / trajectory | 50,781.9 | 52,796.3 | 52,168.1 | 52,039.7 | 51,986.4 | 1.02× | 1.02× |
| 31_nvcomp_crc32 / crc32 | 83.14 | 5,801.0 | 3,595.5 | 2,511.9 | 2,405.6 | 2.41× | 28.94× |
| 31_nvcomp_crc32 / crc32c | 83.11 | 5,885.4 | 3,602.0 | 2,528.2 | 2,414.8 | 2.44× | 29.05× |

### emulated SSD 처리량

실행 하나의 SSD 읽기 bytes / emulator가 명령을 처리한 구간(첫 fetch–마지막 completion). 설정 bandwidth: ×1 6.1 GB/s, ×2 12.2 GB/s, ×4 24.4 GB/s, ×8 50.0 GB/s.

| case / variant | ×1 GB/s | ×2 GB/s | ×4 GB/s | ×8 GB/s | ×1 명령 수 | in-flight 평균 ×1 / ×8 | emulator warp busy ×8 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 01_cuvs_refine / refine | 6.12 | 12.14 | 20.63 | 25.95 | 22,127,946 | 659 / 12 | 0.61 |
| 02_cuvs_ivf_flat / ivf_flat | 6.09 | 11.14 | 17.56 | 21.08 | 42,520,044 | 590 / 13 | 0.54 |
| 03_cuvs_cagra / graph_search | 5.95 | 11.31 | 18.16 | 21.42 | 15,097,221 | 387 / 13 | 0.52 |
| 04_cudf_filter_gather / filter_gather | 5.97 | 11.33 | 17.06 | 20.92 | 25,234,430 | 405 / 10 | 0.31 |
| 05_cudf_join_gather / join_gather | 5.49 | 9.51 | 12.44 | 13.67 | 25,345,803 | 236 / 10 | 0.22 |
| 06_cugraph_sample_gather / online | 5.90 | 11.25 | 17.73 | 21.49 | 8,164,030 | 2,237 / 10 | 0.33 |
| 06_cugraph_sample_gather / replay | 6.12 | 12.02 | 19.12 | 23.52 | 5,945,324 | 388 / 12 | 0.33 |
| 07_nvcomp_decompress / text | 3.85 | 5.57 | 6.79 | 7.22 | 10,704,931 | 378 / 4 | 0.03 |
| 08_cuvs_bruteforce_knn / knn | 1.44 | 1.58 | 1.59 | 1.59 | 25,716,544 | 14 / 6 | 0.05 |
| 09_cudf_groupby_agg / groupby | 4.55 | 6.08 | 6.10 | 6.09 | 25,847,607 | 22 / 14 | 0.34 |
| 10_cuml_kmeans_assign / kmeans_assign | 3.72 | 4.88 | 4.93 | 4.97 | 25,694,387 | 18 / 9 | 0.19 |
| 11_faiss_ivfpq / ivf_pq | 3.97 | 5.01 | 5.10 | 5.11 | 10,017,233 | 18 / 10 | 0.23 |
| 12_cudf_sort / sort_gather | 4.99 | 8.37 | 11.89 | 14.31 | 643,967,403 | 2 / 1 | 0.27 |
| 13_cudf_strings / strings_match | 5.96 | 11.42 | 20.50 | 21.14 | 441,935,211 | 269 / 20 | 0.57 |
| 14_cudf_csv_decode / csv_decode | 5.19 | 7.96 | 11.01 | 11.02 | 413,020,967 | 7 / 6 | 0.36 |
| 15_cugraph_bfs / bfs | 6.10 | 11.99 | 20.81 | 25.88 | 5,301,058,907 | 330 / 10 | 0.57 |
| 16_cugraph_pagerank_cc / components | 4.59 | 5.88 | 6.23 | 6.24 | 102,696,184 | 33 / 10 | 0.26 |
| 16_cugraph_pagerank_cc / pagerank | 4.56 | 5.83 | 6.17 | 6.18 | 128,363,949 | 33 / 10 | 0.25 |
| 17_cugraph_louvain_modularity / leiden | 4.60 | 5.89 | 6.22 | 6.24 | 25,674,328 | 32 / 10 | 0.26 |
| 17_cugraph_louvain_modularity / louvain | 4.61 | 5.89 | 6.22 | 6.25 | 25,679,833 | 32 / 10 | 0.26 |
| 17_cugraph_louvain_modularity / louvain_level0 | 0.77 | 0.79 | 0.80 | 0.80 | 128,546,639 | 21 / 5 | 0.03 |
| 19_cuml_pca_scaler / pca | 5.46 | 9.33 | 13.65 | 14.50 | 34,833,564 | 215 / 14 | 0.43 |
| 19_cuml_pca_scaler / scaler | 4.45 | 5.73 | 6.63 | 6.93 | 77,126,139 | 275 / 7 | 0.15 |
| 21_cuspatial_pip_join / grid_build | 0.51 | 0.53 | 0.53 | 0.53 | 24,266,330 | 7 / 3 | 0.02 |
| 21_cuspatial_pip_join / grid_join | 6.00 | 11.07 | 13.46 | 13.49 | 6,982,919 | 271 / 27 | 0.31 |
| 22_dataframe_query / partitioned | 2.52 | 2.81 | 2.83 | 2.83 | 25,930,012 | 16 / 6 | 0.15 |
| 22_dataframe_query / single | 4.83 | 6.33 | 6.82 | 6.92 | 543,372,431 | 78 / 16 | 0.32 |
| 23_nvcomp_codecs / lz4_encode | 2.48 | 2.48 | 2.48 | 2.48 | 16,445,810 | 8 / 6 | 0.24 |
| 23_nvcomp_codecs / snappy_decode | 3.65 | 5.18 | 6.25 | 6.60 | 10,038,017 | 363 / 3 | 0.02 |
| 24_dali_resize_normalize / resize_normalize | 3.44 | 3.84 | 3.85 | 3.85 | 19,958,415 | 12 / 9 | 0.09 |
| 25_cuvs_ivf_build / ivf_build | 4.77 | 7.67 | 10.08 | 11.17 | 362,266,534 | 13 / 6 | 0.23 |
| 26_cuvs_quantize / binary | 4.20 | 5.84 | 6.40 | 6.36 | 25,714,987 | 22 / 11 | 0.24 |
| 26_cuvs_quantize / scalar | 3.28 | 3.28 | 3.32 | 3.28 | 26,589,377 | 8 / 8 | 0.17 |
| 27_cudf_transform_rolling / rolling | 3.56 | 3.90 | 3.91 | 3.90 | 10,771,023 | 13 / 9 | 0.06 |
| 27_cudf_transform_rolling / transform | 4.83 | 6.42 | 6.57 | 6.57 | 25,765,759 | 27 / 14 | 0.15 |
| 28_cugraph_triangle_jaccard / jaccard | 5.95 | 9.23 | 8.93 | 9.06 | 310,594,044 | 842 / 13 | 0.27 |
| 28_cugraph_triangle_jaccard / triangles | 5.90 | 11.73 | 15.67 | 15.87 | 3,127,513,651 | 444 / 21 | 0.48 |
| 29_cuml_onehot_tfidf / onehot | 4.30 | 6.01 | 6.46 | 6.41 | 25,720,654 | 22 / 11 | 0.08 |
| 29_cuml_onehot_tfidf / tfidf | 3.95 | 5.58 | 5.75 | 5.73 | 102,654,368 | 224 / 15 | 0.15 |
| 30_cuspatial_linestring_trajectory / nearest_linestring | 2.44 | 2.44 | 2.44 | 2.44 | 27,090,158 | 7 / 7 | 0.13 |
| 30_cuspatial_linestring_trajectory / trajectory | 0.18 | 0.18 | 0.18 | 0.18 | 6,862,845 | 2 / 1 | 0.00 |
| 31_nvcomp_crc32 / crc32 | 5.95 | 9.57 | 13.66 | 14.30 | 25,169,211 | 7,960 / 12 | 0.27 |
| 31_nvcomp_crc32 / crc32c | 5.87 | 9.54 | 13.61 | 14.25 | 25,169,434 | 8,019 / 12 | 0.28 |
