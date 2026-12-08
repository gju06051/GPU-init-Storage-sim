# Native GPU baseline

**2026-10-09, A100 80GB PCIe: all 3 runs PASS** — A100 records [r1](../../../gpu_emulator/docs/data/a100_20261009/native/r1/31_nvcomp_crc32.json) · [r2](../../../gpu_emulator/docs/data/a100_20261009/native/r2/31_nvcomp_crc32.json) · [r3](../../../gpu_emulator/docs/data/a100_20261009/native/r3/31_nvcomp_crc32.json), runner [run.py](run.py)

API: `nvcompBatchedCRC32GetHeuristicConf` + `nvcompBatchedCRC32Async` (nvCOMP 5.3.0.16 C API, calling `libnvcomp.so.5` via ctypes, `benchmarks/.venv`).

- Input: 1 MiB of cuDF header text in one device buffer, with device pointer and size (size_t) arrays for 16 chunks of 64 KiB
- Calls: define ctypes structs with the same layout as crc32.h (`nvcompCRC32Spec_t` 32 B, `nvcompCRC32KernelConf_t` 32 B, `nvcompBatchedCRC32Opts_t` 128 B passed by value, reserved fields 0). Read preset values from the installed header and cross-check the specification. Use `nvcompCRC32OnlySegment` and a per-chunk device-status array. The CRC32 API has no temporary buffer
- Kernel: the heuristic (`max_input_chunk_bytes` explicitly set to 65536, no device synchronization) selects `nvcompCRC32BlockKernel`, 8 blocks per chunk, 128 B/step per thread
- Oracle: all 16 CRC-32 values match `zlib.crc32`, all 16 CRC-32C values match the CPU table implementation. All 32 device statuses are nvcompSuccess
- Times: CRC-32 0.02975 ms (35.2 GB/s), CRC-32C 0.02888 ms (36.3 GB/s). At 1 MiB, call and synchronization overhead dominate
- BaM-stage inputs (`data/derived/31_nvcomp_crc32/`): `raw_sizes` int64 [16], `crc32` uint32 [16], `crc32c` uint32 [16]. Chunk i contains bytes [i × 65536, i × 65536 + raw_sizes[i]) of `compression_text.bin`

Times are medians across 3 A100 runs. Each run reports the median of 20 measurements after 3 warmups (host wall time, including ctypes calls and synchronization of the CuPy stream passed to nvCOMP). Launch overhead is substantial at fixture scale.

On the A100, [native.sh](../../../gpu_emulator/a100/native.sh) executed this command for each runner inside the container.

```bash
benchmarks/.venv/bin/python benchmarks/31_nvcomp_crc32/native/run.py --gpu 0
```
