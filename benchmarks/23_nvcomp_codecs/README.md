# nvCOMP Snappy·LZ4 codec

Status: native and emulator fixture checks PASS. Simulator timing evidence is reported separately in the [device-code calibration](../../docs/readme_calibration.md).

- Upstream source: `../upstream/nvcomp_samples/` (commit recorded in ../sources.lock.json)
- API: `nvidia.nvcomp.Codec(Snappy / LZ4, BitstreamKind.RAW)` batched encode·decode
- Official documentation: https://docs.nvidia.com/cuda/nvcomp/, Snappy format: https://github.com/google/snappy/blob/main/format_description.txt
- Input configuration: [config.json](config.json), shared fixture: `../data/generated/compression_text.bin` (1 MiB of cuDF header text → 16 chunks of 64 KiB)

## Upstream source files

- [nvCOMP/examples/snappy_cpu_decompression.cu](../upstream/nvcomp_samples/nvCOMP/examples/snappy_cpu_decompression.cu): nvCOMP GPU compression → `snappy::RawUncompress`
- [nvCOMP/examples/snappy_cpu_compression.cu](../upstream/nvcomp_samples/nvCOMP/examples/snappy_cpu_compression.cu): `snappy::RawCompress` → nvCOMP GPU decompression
- [nvCOMP/examples/lz4_cpu_compression.cu](../upstream/nvcomp_samples/nvCOMP/examples/lz4_cpu_compression.cu): external LZ4 encoder (`LZ4_compress_HC`) → nvCOMP decompression
- [nvCOMP/benchmarks/benchmark_snappy_chunked.cu](../upstream/nvcomp_samples/nvCOMP/benchmarks/benchmark_snappy_chunked.cu)

## Stages

1. [Native GPU](native/README.md)
2. [BaM API / ubench](ubench/README.md)
3. [Device-code simulator](../bam/README.md)

## Correctness and measurement

GPU Snappy decompression and the CPU decoder for the public raw Snappy format (`scripts/bam_reference.py`) must both reproduce every input byte. LZ4 provides a compressed-size reference; only its round trip is checked with the CPU LZ4 block decoder.

Metrics: Snappy·LZ4 compression ratio, compressed bytes, encode/decode latency.

## Porting scope

Loads inside the nvCOMP binary cannot be replaced with BaM accesses. The BaM port reads Snappy chunk blobs through BaM and decompresses them with a public raw Snappy decoder; it also compares the compression ratio of a custom LZ4 encoder with nvCOMP LZ4 sizes (`lz4_comp_sizes`). Encoder bytes need not match nvCOMP because match searches differ, so validation uses a round trip.
