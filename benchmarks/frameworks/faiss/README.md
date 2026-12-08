## 7. Faiss — Vector-search comparison

Status: GPU IVF-PQ in case 11 PASS in native/ubench/GIDS. Flat/IVF-Flat/index add/conversion PASS in native smoke only. Stages: [native](native/README.md) · [ubench](ubench/README.md) · [gids](gids/README.md)

| Workload | Steps | Use case | Potential GIDS access pattern |
| --- | --- | --- | --- |
| GPU Flat search | Compute distances to all vectors and select top-k | Exact-search comparison | Dense vector scans |
| GPU IVF-Flat | Search original vectors in selected inverted lists | Compare ANN implementations | List-payload reads |
| GPU IVF-PQ | Approximate search using compressed vector codes | Compare compressed ANN | Code reads and lookups |
| Index add / conversion / multi-GPU | Add vectors, convert CPU/GPU indexes, shard/replicate | Search-index operation | Separate construction, transfer, and search stages |

Use faiss-gpu 1.14.1 from the official pytorch channel (CUDA 12.6, Python 3.12, mkl 2024.2.2). Version 1.14.0 cannot be resolved by conda because of its libsvs-runtime dependency; official 1.15.1 binaries provide only Python3.12/CUDA13.2. Pinned source: v1.14.0 (1 patch below the binary), plus a 1.15.1 reference. Compare against cuVS using the same vectors, distance metric, k, and recall; separate index build/transfer from search time.

[Official documentation](https://github.com/facebookresearch/faiss/wiki/Faiss-on-the-GPU). Pinned source: `upstream/faiss/`; Source locations: `benchs`, `demos`, `faiss/gpu`. Environment profile: `faiss`.

