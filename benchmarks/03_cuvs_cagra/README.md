# cuVS CAGRA search

Status: native and emulator fixture checks PASS. Simulator timing evidence is reported separately in the [device-code calibration](../../docs/readme_calibration.md).

- Upstream source: `../upstream/cuvs/` (commit recorded in ../sources.lock.json)
- API: `cuvs.neighbors.cagra.build / search`
- Official documentation: https://docs.nvidia.com/cuvs/user-guide/api-guides/indexing-guide/cagra
- Input configuration: [config.json](config.json), shared fixture: `../data/generated/`

## Upstream source files

- [python/cuvs/cuvs/tests/test_cagra.py](../upstream/cuvs/python/cuvs/cuvs/tests/test_cagra.py)
- [examples/cpp/src/cagra_example.cu](../upstream/cuvs/examples/cpp/src/cagra_example.cu)

## Stages

1. [Native GPU](native/README.md)
2. [BaM API / ubench](ubench/README.md)
3. [Device-code simulator](../bam/README.md)

## Correctness and measurement

Measure recall@k against CPU brute-force ground truth; verify returned ID ranges, duplicates, and distances.

Metrics: recall@k, visited nodes, dependent reads, cache hit rate, query latency.

## Porting scope

GPU search feedback determines the next address, so a fixed trace/gather proxy must not be presented as the original CAGRA implementation. Graph construction is a separate stage.

