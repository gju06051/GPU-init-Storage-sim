## 3. cuGraph — Graph analytics

Status: all 7 operations in cases 06·15·16·17·28 PASS in native/ubench/GIDS. Stages: [native](native/README.md) · [ubench](ubench/README.md) · [gids](gids/README.md)

| Workload | Steps | Use case | Potential GIDS access pattern |
| --- | --- | --- | --- |
| BFS / SSSP | Expand frontier neighbors or compute shortest distances using edge weights | Relationship traversal / routing | Irregular CSR adjacency reads |
| PageRank | Repeatedly aggregate and update neighbor scores | Importance analysis | Edge scans and vertex-score gathers |
| Connected components | Identify connected vertex sets | Connected groups | Adjacency reads and component-label updates |
| Triangle counting | Intersect vertex-neighbor sets to count triangles | Relationship density | Variable-length neighbor-list intersections |
| Louvain / Leiden | Iterative merging to improve modularity/community quality | Social/transaction clustering | Neighbor reads and community-state updates |
| Jaccard / similarity | Compare two vertices' neighbor sets | Link prediction | Irregular reads of two neighbor lists |
| Random walk / sampling | Traverse/sample a subset of neighbors | Generate GNN inputs | Partial adjacency and feature-row gathers |

Refer to existing BOY2-107, workload 06, and BaM BFS/CC. Verify single-GPU support and exact APIs in the pinned version; fix sampling seeds, fanout, and duplicate policies.

[Official documentation](https://docs.nvidia.com/cugraph/latest/graph_support/algorithms/). Pinned source: `upstream/cugraph/`; Source locations: `cpp/tests`, `cpp/include/cugraph`, `python/cugraph`. Environment profile: `rapids`.

