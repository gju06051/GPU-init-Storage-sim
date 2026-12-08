# Native GPU baseline

**2026-10-09, A100 80GB PCIe: all 3 runs PASS** — A100 records [r1](../../../gpu_emulator/docs/data/a100_20261009/native/r1/17_cugraph_louvain_modularity.json) · [r2](../../../gpu_emulator/docs/data/a100_20261009/native/r2/17_cugraph_louvain_modularity.json) · [r3](../../../gpu_emulator/docs/data/a100_20261009/native/r3/17_cugraph_louvain_modularity.json), runner [run.py](run.py)

API: `cugraph.louvain + cugraph.leiden` (RAPIDS 26.08 wheel, `benchmarks/.venv`).

- Input: shared email-Eu-core CSR (V 986, m 16,064), passed to cuGraph with float32 unit weights.
- Louvain: 7 communities, Q 0.4135152 (cuGraph) / 0.4135153 (CPU), |ΔQ| 2.8e-8
- Leiden (random_state 20261001): 9 communities, Q 0.4104770 / 0.4105570, |ΔQ| 8.0e-5. PASS because the difference is within 1e-4. The likely cause is that `leiden_impl.cuh` computes `final_Q` from the Louvain assignment before refinement, while the returned partition comes from the refined dendrogram.
- All 24 calls (first call + 3 warmups + 20 measurements) produced the same partition.
- louvain 27.1 ms, leiden 44.8 ms
- BaM-stage inputs (`data/derived/17_cugraph_louvain_modularity/`): `csr_offsets`/`csr_indices` int64, `louvain_parts`/`leiden_parts` int32 [986] (labels 0..k-1)

Times are medians across 3 A100 runs. Each run reports the median of 20 measurements after 3 warmups (host wall time, including device synchronization). Launch overhead is substantial at fixture scale.

On the A100, [native.sh](../../../gpu_emulator/a100/native.sh) executed this command for each runner inside the container.

```bash
benchmarks/.venv/bin/python benchmarks/17_cugraph_louvain_modularity/native/run.py --gpu 0
```
