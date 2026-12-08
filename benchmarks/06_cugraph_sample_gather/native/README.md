# Native GPU baseline

**2026-10-09, A100 80GB PCIe: all 3 runs PASS** — A100 records [r1](../../../gpu_emulator/docs/data/a100_20261009/native/r1/06_cugraph_sample_gather.json) · [r2](../../../gpu_emulator/docs/data/a100_20261009/native/r2/06_cugraph_sample_gather.json) · [r3](../../../gpu_emulator/docs/data/a100_20261009/native/r3/06_cugraph_sample_gather.json), runner [run.py](run.py)

API: `cugraph.homogeneous_neighbor_sample + cupy.take` (RAPIDS 26.08 wheel, `benchmarks/.venv`).

- karate graph, seeds 0–3, fanout [4, 2], sampling without replacement → 48 edges, 19 unique nodes
- Oracle: edge existence, the per-hop `repetition count × min(fanout, degree)` contract, and exact feature-gather output
- sampling 11.8 ms, feature gather 0.044 ms
- The CPU result of the BaM sampler (Floyd) also passes the same contract (48 edges, 19 nodes)

Times are medians across 3 A100 runs. Each run reports the median of 20 measurements after 3 warmups (host wall time, including device synchronization). Launch overhead is substantial at fixture scale.

On the A100, [native.sh](../../../gpu_emulator/a100/native.sh) executed this command for each runner inside the container.

```bash
benchmarks/.venv/bin/python benchmarks/06_cugraph_sample_gather/native/run.py --gpu 0
```
