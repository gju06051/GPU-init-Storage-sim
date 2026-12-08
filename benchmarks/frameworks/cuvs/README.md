## 1. cuVS — Vector search and processing

Status: all 7 operations in cases 01·02·03·08·11·25·26 PASS in native/ubench/GIDS. Stages: [native](native/README.md) · [ubench](ubench/README.md) · [gids](gids/README.md)

| Workload | Steps | Use case | Potential GIDS access pattern |
| --- | --- | --- | --- |
| Brute-force kNN | Compute distances between all vectors and queries, then select top-k | Exact search / ANN ground truth | Sequential scan of the vector table |
| CAGRA search | Explore graph neighbors → compute distances → update candidates | Large-scale ANN | Adjacency/vector reads dependent on prior search results |
| IVF-Flat search | Select nearby clusters → search original vectors in inverted lists | Search a subset of the data | Contiguous payloads in selected lists |
| IVF-PQ search | Select clusters → approximate distances using compressed codes and distance lookup tables | Memory-efficient ANN | Compressed-code and list reads |
| Refinement / reranking | Gather original vectors by candidate ID and recompute exact distances | Improve ANN accuracy | Irregular row reads from a large vector table |
| Index construction | Cluster/partition data or build a neighbor graph | Initial search-index construction / updates | Repeated scans and index writes; measure separately from search |
| Vector preprocessing | Reduce dimensions/compress with PCA or scalar/product quantization | Reduce embedding storage | Dense matrix scans; verify supported APIs in the pinned version |

Reuse existing BOY2-102/103/104 and workloads 01/02/03. Fix the same distance metric, k, recall, and training seed.

[Official documentation](https://docs.nvidia.com/cuvs/home). Pinned source: `upstream/cuvs/`; Source locations: `cpp/bench`, `cpp/include/cuvs`, `python/cuvs`. Environment profile: `rapids`.

