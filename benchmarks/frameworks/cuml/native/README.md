# 4. cuML — Clustering and feature transforms / native

Status: **PASS** — K-Means·DBSCAN·PCA·StandardScaler (2026-10-09, A100 80GB PCIe, all 3 runs PASS, A100 records [r1](../../../../gpu_emulator/docs/data/a100_20261009/native/r1/fw_cuml.json) · [r2](../../../../gpu_emulator/docs/data/a100_20261009/native/r2/fw_cuml.json) · [r3](../../../../gpu_emulator/docs/data/a100_20261009/native/r3/fw_cuml.json)).

- Execution: fit seeded blobs, low-rank Gaussian data, and variants of `vectors.npy` as CuPy device arrays (median 0.93–2.2 ms).
- Oracle: scikit-learn 1.9.1 and NumPy float64 (KMeans uses the expected partition with identical initialization; DBSCAN compares partition/noise/core sets).
- Results: KMeans labels = ground truth = sklearn (center error 1.5e-5–1.8e-5), PCA variance rel 2.7e-7, StandardScaler scale rel 8e-8 (ddof=0). This smoke does not validate HDBSCAN, Truncated SVD, UMAP/t-SNE, one-hot, or TF-IDF (UMAP kNN graph PASS in case 20 native; one-hot/TF-IDF PASS in case 29 native).
- A100 80GB PCIe, container ([native.sh](../../../../gpu_emulator/a100/native.sh)), 3 runs. Times are the median of the 3 run medians: [A100 results](../../../../gpu_emulator/docs/a100_results_20261009.md#framework-workloads)
- Rerun: `benchmarks/.venvs/rapids/bin/python benchmarks/frameworks/cuml/native/run.py --gpu 0`

Run small inputs through the official API and compare against a CPU/reference oracle. Record unsupported CPU fallback as a separate status.
