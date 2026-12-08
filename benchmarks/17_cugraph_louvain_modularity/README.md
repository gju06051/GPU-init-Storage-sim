# cuGraph Louvain · Leiden modularity

Status: native and emulator fixture checks PASS. Simulator timing evidence is reported separately in the [device-code calibration](../../docs/readme_calibration.md).

- Upstream source: `../upstream/cugraph/` (commit recorded in ../sources.lock.json)
- API: `cugraph.louvain`, `cugraph.leiden`
- Official documentation: https://docs.nvidia.com/cugraph/latest/api_docs/api/cugraph/cugraph.louvain/, https://docs.nvidia.com/cugraph/latest/api_docs/api/cugraph/cugraph.leiden/
- Input configuration: [config.json](config.json), shared graph: upstream `datasets/email-Eu-core.csv` → [../scripts/graph_inputs.py](../scripts/graph_inputs.py)

## Upstream source files

- [python/cugraph/cugraph/community/louvain.py](../upstream/cugraph/python/cugraph/cugraph/community/louvain.py)
- [python/cugraph/cugraph/community/leiden.py](../upstream/cugraph/python/cugraph/cugraph/community/leiden.py)
- [cpp/src/community/louvain_impl.cuh](../upstream/cugraph/cpp/src/community/louvain_impl.cuh)
- [cpp/src/community/leiden_impl.cuh](../upstream/cugraph/cpp/src/community/leiden_impl.cuh)
- [cpp/src/community/detail/common_methods.cuh](../upstream/cugraph/cpp/src/community/detail/common_methods.cuh) (`compute_modularity`)
- [python/cugraph/cugraph/tests/community/test_modularity.py](../upstream/cugraph/python/cugraph/cugraph/tests/community/test_modularity.py)

## Stages

1. [Native GPU](native/README.md)
2. [BaM API / ubench](ubench/README.md)
3. [Device-code simulator](../bam/README.md)

## Correctness and measurement

Recompute Q = Σ_c (L_c/m − (D_c/2m)²) in CPU float64 for each partition returned by cuGraph; require |Q_cpu − Q_cuGraph| ≤ 1e-4.

Metrics: community counts/sizes, modularity, reproducibility across repeated calls, latency.

## Porting scope

3 ports read CSR neighbors from storage:

- `louvain_level0`: Louvain stage 1 (vertex moves). Starting from singleton communities, compute integer ΔQ for each vertex's neighboring communities, alternate move direction (up/down) each sweep as cuGraph does, and repeat until the Q improvement is at most the threshold (1e-7). Coarsening (the next level) and Leiden refinement are excluded.
- `louvain`/`leiden`: replay the partition returned by cuGraph. Aggregate L_c and D_c per community to compute Q; the expected value is CPU Q (`*_modularity_cpu`).
