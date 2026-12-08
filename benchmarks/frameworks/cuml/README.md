## 4. cuML — Clustering and feature transforms

Status: all 7 operations in cases 10·18·19·20·29 PASS in native/ubench/GIDS. The native smoke (K-Means/DBSCAN/PCA/StandardScaler) also has PASS status. Stages: [native](native/README.md) · [ubench](ubench/README.md) · [gids](gids/README.md)

| Workload | Steps | Use case | Potential GIDS access pattern |
| --- | --- | --- | --- |
| K-Means | Repeat nearest-center assignment → center updates | Data clustering | Repeated scans of a large feature matrix |
| DBSCAN / HDBSCAN | Form clusters from neighbor density/connectivity | Density-based clustering | Neighbor searches and irregular connectivity processing |
| PCA / Truncated SVD | Compute low-dimensional representations of large feature matrices | Dimensionality reduction | Repeated dense/sparse matrix accesses |
| UMAP / t-SNE | Build a low-dimensional layout preserving neighbor relationships | Visualization / representation learning | Neighbor-graph accesses |
| StandardScaler / normalization | Transform using means/variances or norms | Feature-scale normalization | Column reductions and rereads |
| One-hot encoding | Convert categorical values to numerical features | Categorical-input preprocessing | Category-map lookups and sparse outputs |
| Count / TF-IDF vectorization | Build sparse matrices from term/inverse-document frequencies | Text features | Variable-length text and vocabulary lookups |

First check K-Means/PCA native correctness on small inputs. Raw-pointer accesses inside closed libraries such as cuBLAS/cuSOLVER cannot be converted to BaM with a simple API substitution.

[Official documentation](https://docs.nvidia.com/cuml/latest/). Pinned source: `upstream/cuml/`; Source locations: `cpp`, `python/cuml`. Environment profile: `rapids`.

