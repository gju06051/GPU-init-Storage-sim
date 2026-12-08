# A100 메모리 상주 측정 수치

생성: `gpu_emulator/a100/analyze_memory_resident.py`. 단위와 범위는 [측정 보고서](../../a100_memory_resident_20261014.md) 참고.

## 같은 port: direct vs BaM+emulator

각 프로세스의 pass 1–5 median을 구한 뒤 3개 프로세스 median. 범위는 프로세스별 warm median의 min–max. cold는 각 프로세스의 BaM pass 0 median. 배율은 BaM 시간 / direct warm 시간.

| case / variant | storage KiB | direct warm µs | direct 범위 µs | BaM warm µs | BaM cold µs | warm 배율 |
| --- | --- | --- | --- | --- | --- | --- |
| 01_cuvs_refine / refine | 1024.0 | 17.408 | 15.360–17.408 | 34.816 | 306.176 | 2.00× |
| 02_cuvs_ivf_flat / ivf_flat | 1188.0 | 112.640 | 111.616–119.808 | 309.248 | 665.600 | 2.75× |
| 03_cuvs_cagra / graph_search | 1536.0 | 2401.280 | 2399.230–2403.330 | 11372.500 | 12300.300 | 4.74× |
| 04_cudf_filter_gather / filter_gather | 2048.0 | 31.744 | 30.720–34.816 | 39.936 | 442.368 | 1.26× |
| 05_cudf_join_gather / join_gather | 2560.0 | 58.368 | 58.368–63.488 | 80.896 | 679.936 | 1.39× |
| 06_cugraph_sample_gather / online | 9.7 | 64.512 | 63.488–92.160 | 95.232 | 235.520 | 1.48× |
| 06_cugraph_sample_gather / replay | 9.7 | 12.288 | 12.288–14.336 | 21.504 | 97.280 | 1.75× |
| 07_nvcomp_decompress / fixture | 8.2 | 144.384 | 143.360–144.384 | 160.768 | 293.888 | 1.11× |
| 07_nvcomp_decompress / text | 358.5 | 3679.230 | 3677.180–3680.260 | 3986.430 | 4376.580 | 1.08× |
| 08_cuvs_bruteforce_knn / knn | 1024.0 | 193.536 | 192.512–193.536 | 226.304 | 481.280 | 1.17× |
| 09_cudf_groupby_agg / groupby | 1024.0 | 67.584 | 67.584–79.872 | 89.088 | 402.432 | 1.32× |
| 10_cuml_kmeans_assign / kmeans_assign | 1024.0 | 44.032 | 43.008–46.080 | 82.944 | 366.592 | 1.88× |
| 11_faiss_ivfpq / ivf_pq | 64.0 | 120.832 | 119.808–122.880 | 124.928 | 297.984 | 1.03× |
| 12_cudf_sort / sort_gather | 2560.0 | 2658.300 | 2656.260–2674.690 | 3042.300 | 8352.770 | 1.14× |
| 13_cudf_strings / strings_match | 159.5 | 38.912 | 38.912–38.912 | 670.720 | 757.760 | 17.24× |
| 14_cudf_csv_decode / csv_decode | 87.1 | 39.936 | 38.912–43.008 | 154.624 | 219.136 | 3.87× |
| 15_cugraph_bfs / bfs | 251.0 | 1372.160 | 1363.970–1453.060 | 1358.850 | 1382.400 | 0.99× |
| 16_cugraph_pagerank_cc / pagerank | 251.0 | 866.304 | 848.896–955.392 | 4406.270 | 4360.190 | 5.09× |
| 16_cugraph_pagerank_cc / components | 251.0 | 1356.800 | 1354.750–1362.940 | 1367.040 | 1136.640 | 1.01× |
| 17_cugraph_louvain_modularity / louvain | 251.0 | 24.576 | 16.384–25.600 | 51.200 | 138.240 | 2.08× |
| 17_cugraph_louvain_modularity / leiden | 251.0 | 17.408 | 17.408–17.408 | 57.344 | 138.240 | 3.29× |
| 17_cugraph_louvain_modularity / louvain_level0 | 251.0 | 13657.100 | 13436.900–13708.300 | 15883.300 | 15692.800 | 1.16× |
| 18_cuml_dbscan / dbscan | 8.2 | 1931.260 | 1918.980–1968.130 | 14361.600 | 14783.500 | 7.44× |
| 19_cuml_pca_scaler / scaler | 1024.0 | 36.864 | 36.864–48.128 | 458.752 | 721.920 | 12.44× |
| 19_cuml_pca_scaler / pca | 1024.0 | 80.896 | 77.824–80.896 | 363.520 | 645.120 | 4.49× |
| 20_cuml_umap_knn_graph / knn_graph | 128.0 | 326.656 | 324.608–327.680 | 340.992 | 573.440 | 1.04× |
| 21_cuspatial_pip_join / pip_join | 3.4 | 819.200 | 816.128–821.248 | 2830.340 | 2853.890 | 3.46× |
| 21_cuspatial_pip_join / grid_join | 128.0 | 337.920 | 319.488–353.280 | 437.248 | 713.728 | 1.29× |
| 21_cuspatial_pip_join / grid_build | 128.0 | 1105.920 | 1103.870–1139.710 | 1137.660 | 1170.430 | 1.03× |
| 22_dataframe_query / single | 3584.0 | 290.816 | 289.792–295.936 | 322.560 | 1188.860 | 1.11× |
| 22_dataframe_query / partitioned | 3584.0 | 258.048 | 252.928–259.072 | 413.696 | 3406.850 | 1.60× |
| 23_nvcomp_codecs / snappy_decode | 322.0 | 3841.020 | 3838.980–3845.120 | 4111.360 | 4560.900 | 1.07× |
| 23_nvcomp_codecs / lz4_encode | 1024.0 | 7200.770 | 7199.740–7205.890 | 7834.620 | 8718.340 | 1.09× |
| 24_dali_resize_normalize / resize_normalize | 240.0 | 12.288 | 12.288–18.432 | 53.248 | 140.288 | 4.33× |
| 25_cuvs_ivf_build / ivf_build | 1024.0 | 1058.820 | 1047.550–1084.420 | 1057.790 | 1342.460 | 1.00× |
| 26_cuvs_quantize / scalar | 1024.0 | 10.240 | 9.216–10.240 | 27.648 | 392.192 | 2.70× |
| 26_cuvs_quantize / binary | 1024.0 | 10.240 | 9.216–14.336 | 31.744 | 304.128 | 3.10× |
| 27_cudf_transform_rolling / transform | 2112.0 | 17.408 | 9.216–17.408 | 79.872 | 720.896 | 4.59× |
| 27_cudf_transform_rolling / rolling | 512.0 | 18.432 | 10.240–19.456 | 112.640 | 279.552 | 6.11× |
| 28_cugraph_triangle_jaccard / triangles | 251.0 | 281.600 | 281.600–295.936 | 30994.400 | 31088.600 | 110.07× |
| 28_cugraph_triangle_jaccard / jaccard | 251.0 | 100.352 | 100.352–100.352 | 14614.500 | 14677.000 | 145.63× |
| 29_cuml_onehot_tfidf / onehot | 1536.0 | 14.336 | 14.336–14.336 | 31.744 | 394.240 | 2.21× |
| 29_cuml_onehot_tfidf / tfidf | 159.5 | 1043.460 | 1042.430–1043.460 | 1554.430 | 1585.150 | 1.49× |
| 30_cuspatial_linestring_trajectory / nearest_linestring | 128.0 | 145.408 | 145.408–150.528 | 162.816 | 279.552 | 1.12× |
| 30_cuspatial_linestring_trajectory / trajectory | 512.0 | 2797.570 | 2795.520–2799.620 | 7278.590 | 8002.560 | 2.60× |
| 31_nvcomp_crc32 / crc32 | 1024.0 | 171.008 | 171.008–172.032 | 1381.380 | 1762.300 | 8.08× |
| 31_nvcomp_crc32 / crc32c | 1024.0 | 173.056 | 171.008–175.104 | 1379.330 | 1758.210 | 7.97× |

## 원래 framework API

단위 ms. 각 API의 warmup/반복 횟수는 native_timings.csv에 기록. 프로세스별 median을 구한 뒤 3개 프로세스 median. 원래 framework와 port는 알고리즘·범위가 달라 일괄 속도 배율을 만들지 않습니다. `cpu_reference`는 CPU 기준값입니다.

| case | API timing | median ms | run 범위 ms | 입력/실행 범위 |
| --- | --- | --- | --- | --- |
| 01_cuvs_refine | timing | 0.68858 | 0.66427–1.28350 | GPU 입력/구조 준비 후 framework API; Python/launch/allocation/sync 포함 |
| 02_cuvs_ivf_flat | timing | 0.29295 | 0.27943–0.50131 | GPU 입력/구조 준비 후 framework API; Python/launch/allocation/sync 포함 |
| 03_cuvs_cagra | timing | 1.94112 | 1.93846–2.26583 | GPU 입력/구조 준비 후 framework API; Python/launch/allocation/sync 포함 |
| 04_cudf_filter_gather | timing.predicate_and_filter | 0.15562 | 0.13049–0.21220 | GPU 입력/구조 준비 후 framework API; Python/launch/allocation/sync 포함 |
| 04_cudf_filter_gather | timing.gather | 0.06995 | 0.06082–0.09966 | GPU 입력/구조 준비 후 framework API; Python/launch/allocation/sync 포함 |
| 04_cudf_filter_gather | timing.fused_apply_boolean_mask | 0.11198 | 0.09201–0.14844 | GPU 입력/구조 준비 후 framework API; Python/launch/allocation/sync 포함 |
| 04_cudf_filter_gather | timing.cudf_dataframe | 1.09536 | 0.95263–1.65533 | GPU 입력/구조 준비 후 framework API; Python/launch/allocation/sync 포함 |
| 05_cudf_join_gather | timing.inner_join_maps | 0.27831 | 0.25801–0.32340 | GPU 입력/구조 준비 후 framework API; Python/launch/allocation/sync 포함 |
| 05_cudf_join_gather | timing.gather | 0.51666 | 0.37585–0.55339 | GPU 입력/구조 준비 후 framework API; Python/launch/allocation/sync 포함 |
| 05_cudf_join_gather | timing.cudf_merge | 3.04629 | 2.25000–3.58163 | GPU 입력/구조 준비 후 framework API; Python/launch/allocation/sync 포함 |
| 06_cugraph_sample_gather | timing.sample | 15.16625 | 13.73173–18.48040 | GPU 입력/구조 준비 후 framework API; Python/launch/allocation/sync 포함 |
| 06_cugraph_sample_gather | timing.feature_gather | 0.04549 | 0.04544–0.05384 | GPU 입력/구조 준비 후 framework API; Python/launch/allocation/sync 포함 |
| 07_nvcomp_decompress | rows[compression_input.bin].timing.encode | 0.78277 | 0.77904–0.88882 | GPU 입력/구조 준비 후 framework API; Python/launch/allocation/sync 포함 |
| 07_nvcomp_decompress | rows[compression_input.bin].timing.decode | 0.55811 | 0.55345–0.70873 | GPU 입력/구조 준비 후 framework API; Python/launch/allocation/sync 포함 |
| 07_nvcomp_decompress | rows[compression_text.bin].timing.encode | 8.58674 | 8.56994–8.73261 | GPU 입력/구조 준비 후 framework API; Python/launch/allocation/sync 포함 |
| 07_nvcomp_decompress | rows[compression_text.bin].timing.decode | 4.20392 | 4.13957–4.25025 | GPU 입력/구조 준비 후 framework API; Python/launch/allocation/sync 포함 |
| 08_cuvs_bruteforce_knn | timing | 0.36847 | 0.25250–0.42449 | GPU 입력/구조 준비 후 framework API; Python/launch/allocation/sync 포함 |
| 09_cudf_groupby_agg | timing | 2.59532 | 2.56800–5.36585 | GPU 입력/구조 준비 후 framework API; Python/launch/allocation/sync 포함 |
| 10_cuml_kmeans_assign | timing | 0.39629 | 0.38852–0.40908 | GPU 입력/구조 준비 후 framework API; Python/launch/allocation/sync 포함 |
| 11_faiss_ivfpq | timing | 0.15625 | 0.14215–0.16256 | GPU index 상주; query H2D + search + 결과 D2H 포함 |
| 12_cudf_sort | timing.stable_sorted_order | 0.36988 | 0.33791–0.45157 | GPU 입력/구조 준비 후 framework API; Python/launch/allocation/sync 포함 |
| 12_cudf_sort | timing.gather | 0.50240 | 0.45117–0.65975 | GPU 입력/구조 준비 후 framework API; Python/launch/allocation/sync 포함 |
| 12_cudf_sort | timing.cudf_sort_values | 2.10629 | 2.08715–2.38055 | GPU 입력/구조 준비 후 framework API; Python/launch/allocation/sync 포함 |
| 13_cudf_strings | timing.str_contains | 0.22200 | 0.19913–0.31706 | GPU 입력/구조 준비 후 framework API; Python/launch/allocation/sync 포함 |
| 13_cudf_strings | timing.str_find | 0.23619 | 0.21008–0.33523 | GPU 입력/구조 준비 후 framework API; Python/launch/allocation/sync 포함 |
| 13_cudf_strings | timing.str_len | 0.15392 | 0.13536–0.22311 | GPU 입력/구조 준비 후 framework API; Python/launch/allocation/sync 포함 |
| 14_cudf_csv_decode | timing.read_csv_file | 1.21696 | 1.17120–1.34264 | 방금 쓴 CSV의 OS page-cache read + H2D + parse |
| 14_cudf_csv_decode | timing.read_csv_buffer | 0.86698 | 0.86370–0.89956 | host BytesIO CSV + H2D + GPU parse |
| 15_cugraph_bfs | timing | 4.82507 | 4.70602–4.83591 | GPU 입력/구조 준비 후 framework API; Python/launch/allocation/sync 포함 |
| 16_cugraph_pagerank_cc | timing.pagerank | 4.95037 | 4.61593–4.95790 | GPU 입력/구조 준비 후 framework API; Python/launch/allocation/sync 포함 |
| 16_cugraph_pagerank_cc | timing.connected_components | 11.91567 | 10.90657–12.05740 | GPU 입력/구조 준비 후 framework API; Python/launch/allocation/sync 포함 |
| 17_cugraph_louvain_modularity | timing.louvain | 29.44099 | 28.45076–29.79662 | GPU 입력/구조 준비 후 framework API; Python/launch/allocation/sync 포함 |
| 17_cugraph_louvain_modularity | timing.leiden | 45.73185 | 45.67102–46.22691 | GPU 입력/구조 준비 후 framework API; Python/launch/allocation/sync 포함 |
| 18_cuml_dbscan | timing | 0.95616 | 0.93041–1.42799 | GPU 입력/구조 준비 후 framework API; Python/launch/allocation/sync 포함 |
| 19_cuml_pca_scaler | timing.scaler_fit | 3.40016 | 2.15932–4.21867 | GPU 입력/구조 준비 후 framework API; Python/launch/allocation/sync 포함 |
| 19_cuml_pca_scaler | timing.scaler_transform | 1.14443 | 0.74137–1.46869 | GPU 입력/구조 준비 후 framework API; Python/launch/allocation/sync 포함 |
| 19_cuml_pca_scaler | timing.pca_fit | 2.78801 | 1.73990–4.01484 | GPU 입력/구조 준비 후 framework API; Python/launch/allocation/sync 포함 |
| 20_cuml_umap_knn_graph | timing.knn_fit_kneighbors | 0.52238 | 0.50687–0.63984 | GPU 입력/구조 준비 후 framework API; Python/launch/allocation/sync 포함 |
| 20_cuml_umap_knn_graph | timing.umap_fit_transform | 93.28871 | 92.06699–93.50251 | GPU 입력/구조 준비 후 framework API; Python/launch/allocation/sync 포함 |
| 21_cuspatial_pip_join | timing.point_in_polygon | 31.82669 | 31.62736–32.76700 | GPU 입력/구조 준비 후 framework API; Python/launch/allocation/sync 포함 |
| 21_cuspatial_pip_join | timing.quadtree_build | 7.48649 | 7.35877–7.89088 | GPU 입력/구조 준비 후 framework API; Python/launch/allocation/sync 포함 |
| 21_cuspatial_pip_join | timing.quadtree_join_query | 10.49847 | 10.25882–10.50176 | GPU 입력/구조 준비 후 framework API; Python/launch/allocation/sync 포함 |
| 22_dataframe_query | timing.pandas_cpu | 13.18531 | 12.69877–13.24434 | CPU pandas 기준값; GPU 성능에 포함하지 않음 |
| 22_dataframe_query | timing.polars_gpu | 61.48923 | 58.55416–62.35835 | host LazyFrame → GPU copy/IR/실행 → host 결과 |
| 22_dataframe_query | timing.dask_cudf | 831.80194 | 821.78428–889.66441 | 1 GPU worker에 persist; graph/scheduler/compute/결과 회수 포함 |
| 22_dataframe_query | timing.spark_rapids | 1870.55212 | 442.80157–2164.23503 | Spark SQL planning + page-cache Parquet scan + GPU + collect |
| 23_nvcomp_codecs | rows[compression_text.bin].timing.snappy_encode | 7.13213 | 7.04733–7.16936 | GPU 입력/구조 준비 후 framework API; Python/launch/allocation/sync 포함 |
| 23_nvcomp_codecs | rows[compression_text.bin].timing.snappy_decode | 0.77614 | 0.76555–0.79919 | GPU 입력/구조 준비 후 framework API; Python/launch/allocation/sync 포함 |
| 23_nvcomp_codecs | rows[compression_text.bin].timing.lz4_encode | 8.59974 | 8.57913–8.61183 | GPU 입력/구조 준비 후 framework API; Python/launch/allocation/sync 포함 |
| 24_dali_resize_normalize | timing | 0.69469 | 0.55713–0.88563 | DALI host external_source H2D + resize + normalize + pipeline 비용 |
| 25_cuvs_ivf_build | timing.build | 28.88034 | 27.20737–30.40916 | GPU 입력/구조 준비 후 framework API; Python/launch/allocation/sync 포함 |
| 25_cuvs_ivf_build | timing.train | 28.20343 | 27.08159–29.15159 | GPU 입력/구조 준비 후 framework API; Python/launch/allocation/sync 포함 |
| 25_cuvs_ivf_build | timing.extend | 2.56820 | 2.42163–2.74477 | GPU 입력/구조 준비 후 framework API; Python/launch/allocation/sync 포함 |
| 26_cuvs_quantize | timing.scalar_train | 0.58210 | 0.54951–0.63406 | GPU 입력/구조 준비 후 framework API; Python/launch/allocation/sync 포함 |
| 26_cuvs_quantize | timing.scalar_transform | 0.06947 | 0.06769–0.07886 | GPU 입력/구조 준비 후 framework API; Python/launch/allocation/sync 포함 |
| 26_cuvs_quantize | timing.binary_transform | 0.07113 | 0.07100–0.08264 | GPU 입력/구조 준비 후 framework API; Python/launch/allocation/sync 포함 |
| 27_cudf_transform_rolling | timing.transform | 1.74304 | 1.73250–3.06436 | GPU 입력/구조 준비 후 framework API; Python/launch/allocation/sync 포함 |
| 27_cudf_transform_rolling | timing.rolling_sum | 0.59456 | 0.58428–0.69159 | GPU 입력/구조 준비 후 framework API; Python/launch/allocation/sync 포함 |
| 27_cudf_transform_rolling | timing.rolling_min | 1.40287 | 1.39375–1.71166 | GPU 입력/구조 준비 후 framework API; Python/launch/allocation/sync 포함 |
| 27_cudf_transform_rolling | timing.rolling_max | 1.40345 | 1.38603–1.73773 | GPU 입력/구조 준비 후 framework API; Python/launch/allocation/sync 포함 |
| 27_cudf_transform_rolling | timing.rolling_mean | 1.31436 | 1.29686–1.59550 | GPU 입력/구조 준비 후 framework API; Python/launch/allocation/sync 포함 |
| 28_cugraph_triangle_jaccard | timing.triangle_count | 6.53316 | 4.82535–8.39277 | GPU 입력/구조 준비 후 framework API; Python/launch/allocation/sync 포함 |
| 28_cugraph_triangle_jaccard | timing.jaccard | 5.03658 | 4.84987–9.00761 | GPU 입력/구조 준비 후 framework API; Python/launch/allocation/sync 포함 |
| 29_cuml_onehot_tfidf | timing.onehot_fit_transform | 26.41885 | 26.27545–29.95704 | GPU 입력/구조 준비 후 framework API; Python/launch/allocation/sync 포함 |
| 29_cuml_onehot_tfidf | timing.tfidf_fit_transform | 38.68221 | 38.53660–39.28293 | GPU 입력/구조 준비 후 framework API; Python/launch/allocation/sync 포함 |
| 30_cuspatial_linestring_trajectory | timing.quadtree_pipeline | 37.74584 | 37.07659–38.20368 | GPU 입력/구조 준비 후 framework API; Python/launch/allocation/sync 포함 |
| 30_cuspatial_linestring_trajectory | timing.pairwise_brute_force | 19.69537 | 19.65515–19.98187 | GPU 입력/구조 준비 후 framework API; Python/launch/allocation/sync 포함 |
| 30_cuspatial_linestring_trajectory | timing.derive_trajectories | 6.53364 | 6.53268–6.53374 | GPU 입력/구조 준비 후 framework API; Python/launch/allocation/sync 포함 |
| 30_cuspatial_linestring_trajectory | timing.trajectory_distances_and_speeds | 6.33266 | 6.31757–6.39042 | GPU 입력/구조 준비 후 framework API; Python/launch/allocation/sync 포함 |
| 31_nvcomp_crc32 | timing.crc32 | 0.02967 | 0.02927–0.03346 | GPU 입력/구조 준비 후 framework API; Python/launch/allocation/sync 포함 |
| 31_nvcomp_crc32 | timing.crc32c | 0.02947 | 0.02940–0.03306 | GPU 입력/구조 준비 후 framework API; Python/launch/allocation/sync 포함 |
