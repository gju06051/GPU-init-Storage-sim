# cuGraph neighbor sampling → feature gather

Status: native and emulator fixture checks PASS. Simulator timing evidence is reported separately in the [device-code calibration](../../docs/readme_calibration.md).

- Upstream source: `../upstream/cugraph/` (commit recorded in ../sources.lock.json)
- API: `cugraph.homogeneous_neighbor_sample / pylibcugraph.homogeneous_uniform_neighbor_sample + feature gather`
- Official documentation: https://docs.nvidia.com/cugraph/latest/
- Input configuration: [config.json](config.json), shared fixture: `../data/generated/`

## Upstream source files

- [python/cugraph/cugraph/sampling/homogeneous_neighbor_sample.py](../upstream/cugraph/python/cugraph/cugraph/sampling/homogeneous_neighbor_sample.py)
- [python/pylibcugraph/pylibcugraph/tests/test_neighbor_sample.py](../upstream/cugraph/python/pylibcugraph/pylibcugraph/tests/test_neighbor_sample.py)
- [datasets/karate.csv](../upstream/cugraph/datasets/karate.csv)

## Stages

1. [Native GPU](native/README.md)
2. [BaM API / ubench](ubench/README.md)
3. [Device-code simulator](../bam/README.md)

## Correctness and measurement

Verify that sampled edges exist in the original graph, that the fanout contract holds, and that all features match for the selected node IDs. Do not assume the GPU and CPU use identical RNGs.

Metrics: sampled nodes/edges, fanout, feature bytes, reuse, sampling/gather latency.

## Porting scope

Distinguish fixed sampled-ID replay from online sampling. This is a local pipeline combining cuGraph sampling and feature gathering, not full GNN training.

