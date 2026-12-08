# Emulator-vs-simulator validation tables (generated: python3 a100/analyze_validation.py --from-snapshot)

### Time: simulator against emulator

| group | n | relative MSE | MAPE % | median sim/emu | r (log) |
| --- | ---: | ---: | ---: | ---: | ---: |
| BaM suite, one kernel | 21 | 0.266 | 40.0 | 0.68 | 0.851 |
| BaM suite, several kernels | 11 | 0.662 | 80.3 | 0.16 | 0.779 |
| block, 16 k requests | 14 | 0.284 | 47.3 | 0.57 | 0.978 |
| block, low load | 4 | 0.712 | 81.6 | 0.08 | 0.875 |
| frameworks, bam, cold pass | 47 | 0.396 | 58.6 | 0.37 | 0.911 |
| frameworks, bam, kernels only (nsys, both passes) | 47 | 0.391 | 57.6 | 0.37 | 0.927 |
| frameworks, bam, warm pass | 47 | 0.482 | 63.2 | 0.30 | 0.906 |
| frameworks, direct, cold pass | 47 | 0.814 | 60.6 | 0.68 | 0.846 |
| frameworks, direct, kernels only (nsys, both passes) | 47 | 0.964 | 45.0 | 0.97 | 0.977 |
| frameworks, direct, warm pass | 47 | 1.014 | 57.0 | 0.76 | 0.887 |
| hit probe, bam | 8 | 0.600 | 76.1 | 0.21 | 0.808 |
| hit probe, direct | 24 | 0.742 | 58.3 | 0.88 | 0.944 |

Simulator cells from another pass: hit probe, bam chase_p32_w352 (pass 0: pass 1 cut by the 2-hour time box); hit probe, bam indep_p32_w352 (pass 0: pass 1 cut by the 2-hour time box)

The emulator against itself (runs 2 and 3 against run 1):

| group | n | relative MSE | MAPE % | median ratio |
| --- | ---: | ---: | ---: | ---: |
| frameworks, bam, cold pass | 94 | 0.0231 | 9.45 | 0.999 |
| frameworks, bam, warm pass | 94 | 0.0289 | 9.87 | 0.999 |
| frameworks, direct, cold pass | 94 | 0.0351 | 10.91 | 1.006 |
| frameworks, direct, warm pass | 94 | 0.0102 | 4.56 | 1.000 |

### Internal metrics, direct mode, warm-pass kernels (478 kernels; 0 variants unpaired)

| statistic | kernels | Pearson r | MAE % | NRMSE | sim / hw (sum) |
| --- | ---: | ---: | ---: | ---: | ---: |
| cycles | 478 | 0.975 | 45.8 | 1.05 | 1.04 |
| warp instructions | 478 | 0.845 | 25.0 | 2.58 | 1.03 |
| thread instructions | 478 | 0.974 | 25.9 | 0.96 | 0.87 |
| L1 global-load sectors | 478 | 0.970 | 4.0 | 0.90 | 0.97 |
| L1 global-load hits | 478 | 0.995 | 3.4 | 0.52 | 1.06 |
| L2 read + atomic sectors | 478 | 0.991 | 3.7 | 3.28 | 1.30 |
| L2 read + atomic hits | 478 | 0.977 | 16.1 | 4.24 | 1.40 |
| DRAM read sectors | 478 | 0.049 | 97.1 | 7.12 | 0.02 |
| DRAM write sectors | 478 | – | 100.0 | 4.40 | 0.00 |
| occupancy % | 478 | 0.977 | 7.4 | 0.16 | 0.91 |

### Kernel time by function, bam mode, both passes (nsys against simulator cycles)

142 kernel functions: relative MSE 0.396, MAPE 55.1 %, median sim/emu 0.37, r (log) 0.948

### Kernel time by function, direct mode, both passes (nsys against simulator cycles)

142 kernel functions: relative MSE 0.544, MAPE 47.5 %, median sim/emu 0.77, r (log) 0.973

### Kernel time by function, BaM's suite rows (nsys against simulator cycles)

13 kernel functions over 13 rows: relative MSE 0.126, MAPE 27.7 %, median sim/emu 0.82, r (log) 0.949
| row | kernel | emulator us | simulator us | sim/emu |
| --- | ---: | ---: | ---: | ---: |
| block_optane_ssd1_t16384 | random_access_kernel | 3514.1 | 3236.1 | 0.92 |
| block_samsung_ssd1_t16384 | random_access_kernel | 21271.7 | 20815.0 | 0.98 |
| block_samsung_ssd2_t16384 | random_access_kernel | 10931.4 | 10572.5 | 0.97 |
| iodepth_optane_t4096_n1 | random_access_kernel | 994.8 | 820.5 | 0.82 |
| iodepth_optane_t4096_n2 | random_access_kernel | 1886.3 | 1625.2 | 0.86 |
| iodepth_optane_t4096_n3 | random_access_kernel | 2870.5 | 2430.0 | 0.85 |
| iodepth_optane_t4096_n4 | random_access_kernel | 3776.7 | 3234.8 | 0.86 |
| cache_wave1_sm22_calibrated | sequential_access_warp | 2058.0 | 1010.5 | 0.49 |
| cache_wave1_sm108_calibrated | sequential_access_warp | 26834.1 | 4812.7 | 0.18 |
| cache_full_sm108_calibrated | sequential_access_warp | 42694.3 | 22689.5 | 0.53 |
| array_optane_wave1_sm22_calibrated | sequential_access_kernel | 245.5 | 153.9 | 0.63 |
| array_optane_wave1_sm108_calibrated | sequential_access_kernel | 1202.8 | 694.9 | 0.58 |
| array_optane_full_sm108_calibrated | sequential_access_kernel | 4401.9 | 3235.0 | 0.73 |

### bam mode, whole run: emulator range minus the emulator alone, against the simulator (47 variants)

| statistic | variants | Pearson r | MAE % | sim / emu (sum) | median sim / emu |
| --- | ---: | ---: | ---: | ---: | ---: |
| warp instructions | 47 | 0.939 | 56.9 | 0.47 | 0.40 |
| L1 global-load sectors | 47 | 0.518 | 45.6 | 0.53 | 0.54 |
| L2 read + atomic sectors | 47 | 0.476 | 88.4 | 0.75 | 1.10 |

### Storage reads, bam mode (47 variants)

BaM's read_io counters on the emulator against the simulator's storage read requests: 47 of 47 equal; MAPE 0.00 %, median sim/emu 1.000
| variant | emulator read_io | emulator device commands | simulator storage reads |
| --- | ---: | ---: | ---: |
| 01_cuvs_refine/refine | 255 | 259 | 255 |
| 02_cuvs_ivf_flat/ivf_flat | 297 | 306 | 297 |
| 03_cuvs_cagra/graph_search | 384 | 493 | 384 |
| 04_cudf_filter_gather/filter_gather | 512 | 515 | 512 |
| 05_cudf_join_gather/join_gather | 640 | 654 | 640 |
| 06_cugraph_sample_gather/online | 4 | 6 | 4 |
| 06_cugraph_sample_gather/replay | 3 | 4 | 3 |
| 07_nvcomp_decompress/fixture | 3 | 5 | 3 |
| 07_nvcomp_decompress/text | 90 | 112 | 90 |
| 08_cuvs_bruteforce_knn/knn | 256 | 266 | 256 |
| 09_cudf_groupby_agg/groupby | 256 | 267 | 256 |
| 10_cuml_kmeans_assign/kmeans_assign | 256 | 267 | 256 |
| 11_faiss_ivfpq/ivf_pq | 16 | 18 | 16 |
| 12_cudf_sort/sort_gather | 640 | 658 | 640 |
| 13_cudf_strings/strings_match | 40 | 42 | 40 |
| 14_cudf_csv_decode/csv_decode | 22 | 23 | 22 |
| 15_cugraph_bfs/bfs | 63 | 68 | 63 |
| 16_cugraph_pagerank_cc/components | 63 | 65 | 63 |
| 16_cugraph_pagerank_cc/pagerank | 63 | 65 | 63 |
| 17_cugraph_louvain_modularity/leiden | 63 | 65 | 63 |
| 17_cugraph_louvain_modularity/louvain | 63 | 65 | 63 |
| 17_cugraph_louvain_modularity/louvain_level0 | 63 | 65 | 63 |
| 18_cuml_dbscan/dbscan | 3 | 4 | 3 |
| 19_cuml_pca_scaler/pca | 256 | 269 | 256 |
| 19_cuml_pca_scaler/scaler | 256 | 270 | 256 |
| 20_cuml_umap_knn_graph/knn_graph | 32 | 33 | 32 |
| 21_cuspatial_pip_join/grid_build | 32 | 34 | 32 |
| 21_cuspatial_pip_join/grid_join | 28 | 32 | 28 |
| 21_cuspatial_pip_join/pip_join | 2 | 4 | 2 |
| 22_dataframe_query/partitioned | 896 | 952 | 896 |
| 22_dataframe_query/single | 896 | 938 | 896 |
| 23_nvcomp_codecs/lz4_encode | 256 | 272 | 256 |
| 23_nvcomp_codecs/snappy_decode | 81 | 102 | 81 |
| 24_dali_resize_normalize/resize_normalize | 60 | 62 | 60 |
| 25_cuvs_ivf_build/ivf_build | 256 | 268 | 256 |
| 26_cuvs_quantize/binary | 256 | 268 | 256 |
| 26_cuvs_quantize/scalar | 256 | 271 | 256 |
| 27_cudf_transform_rolling/rolling | 128 | 133 | 128 |
| 27_cudf_transform_rolling/transform | 528 | 550 | 528 |
| 28_cugraph_triangle_jaccard/jaccard | 63 | 66 | 63 |
| 28_cugraph_triangle_jaccard/triangles | 63 | 66 | 63 |
| 29_cuml_onehot_tfidf/onehot | 384 | 397 | 384 |
| 29_cuml_onehot_tfidf/tfidf | 40 | 42 | 40 |
| 30_cuspatial_linestring_trajectory/nearest_linestring | 32 | 34 | 32 |
| 30_cuspatial_linestring_trajectory/trajectory | 128 | 134 | 128 |
| 31_nvcomp_crc32/crc32 | 256 | 257 | 256 |
| 31_nvcomp_crc32/crc32c | 256 | 257 | 256 |
