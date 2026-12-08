# cuVS refinement / reranking

Status: native and emulator fixture checks PASS. Simulator timing evidence is reported separately in the [device-code calibration](../../docs/readme_calibration.md).

- Upstream source: `../upstream/cuvs/` (commit recorded in ../sources.lock.json)
- API: `cuvs.neighbors.refine`
- Official documentation: https://docs.nvidia.com/cuvs/api-reference/cpp-api-neighbors-refine
- Input configuration: [config.json](config.json), shared fixture: `../data/generated/`

## Upstream source files

- [python/cuvs/cuvs/tests/test_refine.py](../upstream/cuvs/python/cuvs/cuvs/tests/test_refine.py)
- [cpp/src/neighbors/refine/refine_device.cuh](../upstream/cuvs/cpp/src/neighbors/refine/refine_device.cuh)
- [cpp/include/cuvs/neighbors/refine.hpp](../upstream/cuvs/cpp/include/cuvs/neighbors/refine.hpp)

## Stages

1. [Native GPU](native/README.md)
2. [BaM API / ubench](ubench/README.md)
3. [Device-code simulator](../bam/README.md)

## Correctness and measurement

Compute CPU squared-L2 and top-k over the same candidate set; allow ties and check distance error.

Metrics: recall@k, candidate rows read, useful bytes / fetched bytes, latency, IOPS.

## Porting scope

The BaM port reimplements the refinement operation (1 candidate distance per warp → warp-wide top-k) and reads candidate rows through BaM. It is not the cuVS refine kernel itself, nor a simple replacement with a CuPy gather.

