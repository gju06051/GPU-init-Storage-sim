#!/usr/bin/env bash
checkout="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../../../.." && pwd)"
# 2026-11-03 rerun of the 47 BaM device-code framework variants with the refitted atomic units (hit 1.30, a
# reduction on another line 2.1; returning 2.9 and compare-and-swap 5.8 unchanged), main af4e57b; otherwise as
# simdev_launch0_20261027 and simdev_groupfence_20261102: m12ns bundles, nvme fetch/post 900/1700 ns, the
# build_simdev binary (PTX identical to m13's). Longest first (m13 wall times).
cd "$checkout"
export CUDA_VISIBLE_DEVICES=
exec nice -n 10 python3 gpu_emulator/a100/run_simdev_frameworks.py --label simdev_atomfit_20261103 \
  --build "$checkout"/AccelSim2-GIDS/gpu-simulator/build/atomfit/gpgpu-sim \
  --config "$checkout"/AccelSim2-GIDS/gids/configs/accelsim/canonical/a100_hbm2e_full_40ch.gpgpusim.config \
  --opts "-gpgpu_nvme_fetch_ns 900;-gpgpu_nvme_post_ns 1700" \
  --jobs 12 --timeout 345600 \
  --variants 28_cugraph_triangle_jaccard/jaccard,28_cugraph_triangle_jaccard/triangles,16_cugraph_pagerank_cc/pagerank,17_cugraph_louvain_modularity/louvain_level0,12_cudf_sort/sort_gather,03_cuvs_cagra/graph_search,18_cuml_dbscan/dbscan,20_cuml_umap_knn_graph/knn_graph,21_cuspatial_pip_join/pip_join,25_cuvs_ivf_build/ivf_build,22_dataframe_query/partitioned,23_nvcomp_codecs/lz4_encode,10_cuml_kmeans_assign/kmeans_assign,05_cudf_join_gather/join_gather,23_nvcomp_codecs/snappy_decode,22_dataframe_query/single,30_cuspatial_linestring_trajectory/trajectory,08_cuvs_bruteforce_knn/knn,27_cudf_transform_rolling/transform,07_nvcomp_decompress/text,02_cuvs_ivf_flat/ivf_flat,29_cuml_onehot_tfidf/tfidf,27_cudf_transform_rolling/rolling,09_cudf_groupby_agg/groupby,29_cuml_onehot_tfidf/onehot,04_cudf_filter_gather/filter_gather,26_cuvs_quantize/scalar,26_cuvs_quantize/binary,30_cuspatial_linestring_trajectory/nearest_linestring,19_cuml_pca_scaler/pca,01_cuvs_refine/refine,19_cuml_pca_scaler/scaler,24_dali_resize_normalize/resize_normalize,11_faiss_ivfpq/ivf_pq,13_cudf_strings/strings_match,31_nvcomp_crc32/crc32c,16_cugraph_pagerank_cc/components,31_nvcomp_crc32/crc32,21_cuspatial_pip_join/grid_build,17_cugraph_louvain_modularity/leiden,17_cugraph_louvain_modularity/louvain,15_cugraph_bfs/bfs,14_cudf_csv_decode/csv_decode,21_cuspatial_pip_join/grid_join,07_nvcomp_decompress/fixture,06_cugraph_sample_gather/online,06_cugraph_sample_gather/replay
