# Graph Inputs

Graph workloads are useful GIDS candidates when the edge array or feature table
is storage-backed and frontier/output buffers remain normal memory.

Local large graph inputs are ignored by git. Keep generation commands and root
selection notes close to the benchmark row that uses them.

Current design target:

- one GIDS allocation for edge array or feature table
- normal allocations for frontier, labels, distances, and output
- sequential and random page-access modes for cache hit/miss validation
