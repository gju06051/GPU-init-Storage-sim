# nvCOMP decompression

Status: native and emulator fixture checks PASS. Simulator timing evidence is reported separately in the [device-code calibration](../../docs/readme_calibration.md).

- Upstream source: `../upstream/nvcomp_samples/` (commit recorded in ../sources.lock.json)
- API: `nvidia.nvcomp.Codec / nvCOMP batched decompression`
- Official documentation: https://docs.nvidia.com/cuda/nvcomp/
- Input configuration: [config.json](config.json), shared fixture: `../data/generated/`

## Upstream source files

- [nvCOMP/examples/low_level_quickstart_example.cpp](../upstream/nvcomp_samples/nvCOMP/examples/low_level_quickstart_example.cpp)
- [nvCOMP/examples/high_level_quickstart_example.cpp](../upstream/nvcomp_samples/nvCOMP/examples/high_level_quickstart_example.cpp)
- [nvCOMP/benchmarks/benchmark_template_chunked.cuh](../upstream/nvcomp_samples/nvCOMP/benchmarks/benchmark_template_chunked.cuh)

## Stages

1. [Native GPU](native/README.md)
2. [BaM API / ubench](ubench/README.md)
3. [Device-code simulator](../bam/README.md)

## Correctness and measurement

Compare every decompressed byte against the original uncompressed input / SHA-256.

Metrics: compression ratio, compressed bytes, decompressed bytes, read/decode latency, end-to-end throughput.

## Porting scope

Arbitrary loads inside the nvCOMP binary cannot be replaced with BaM accesses. The BaM port stages compressed chunks through BaM and restores them with a public LZ4 block decoder (not an nvCOMP kernel). Framework library kernels do not run in the simulator. The downloaded source does not contain the full nvCOMP implementation.

