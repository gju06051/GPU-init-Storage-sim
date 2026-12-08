# nvCOMP CRC32 (CRC-32 · CRC-32C)

Status: native and emulator fixture checks PASS. Simulator timing evidence is reported separately in the [device-code calibration](../../docs/readme_calibration.md).

- Upstream source: C API from the nvCOMP 5.3 wheel (`nvidia-libnvcomp-cu12`, closed source). Usage examples: `../upstream/nvcomp_samples/` (commit recorded in ../sources.lock.json)
- API: `nvcompBatchedCRC32GetHeuristicConf` → `nvcompBatchedCRC32Async` (presets: `nvcompCRC32` = CRC-32/PKZIP, `nvcompCRC32_C` = CRC-32C). Python `nvidia.nvcomp` exposes no CRC32 function, so `libnvcomp.so.5` is called via ctypes
- Official documentation: https://docs.nvidia.com/cuda/nvcomp/c_api.html (CRC32 section)
- Input configuration: [config.json](config.json), shared fixture: `../data/generated/compression_text.bin` (1 MiB of cuDF header text → 16 chunks of 64 KiB, same partitioning as 23)

## Upstream source files

- [nvcomp/crc32.h](../.venv/lib/python3.11/site-packages/nvidia/libnvcomp/include/nvcomp/crc32.h) (installed header): `nvcompCRC32Spec_t`, `nvcompCRC32KernelConf_t`, `nvcompBatchedCRC32Opts_t` (passed by value, 128 B), presets, segment kinds, warp/block kernels
- [nvCOMP/examples/nvcomp_crc32.cu](../upstream/nvcomp_samples/nvCOMP/examples/nvcomp_crc32.cu): heuristic conf → `nvcompBatchedCRC32Async(OnlySegment)`, CPU bitwise reference
- [nvCOMP/benchmarks/benchmark_crc32.cpp](../upstream/nvcomp_samples/nvCOMP/benchmarks/benchmark_crc32.cpp): kernel-configuration search using `nvcompBatchedCRC32SearchConf`

## Stages

1. [Native GPU](native/README.md)
2. [BaM API / ubench](ubench/README.md)
3. [Device-code simulator](../bam/README.md)

## Correctness and measurement

PASS requires each chunk's CRC-32 to match `zlib.crc32` and CRC-32C to match the CPU table implementation (reflected poly 0x82F63B78, init/xorout 0xFFFFFFFF). Verify the table implementation with check value 0xE3069283 (`b"123456789"`), and verify that CRC-32 computed by the same code (poly 0xEDB88320) matches zlib for every chunk. All per-chunk device statuses must be nvcompSuccess.

Metrics: chunk count/size, heuristic kernel configuration, CRC latency/throughput.

## Porting scope

Loads inside nvCOMP kernels cannot be replaced with BaM accesses. The BaM port reads input chunks through BaM, computes reflected CRC (CRC-32, CRC-32C) directly, and compares bitwise against nvCOMP values (`crc32`, `crc32c`). Only complete segments (OnlySegment) are covered; streaming segments (First/Mid/Last) and other presets are excluded.
