# cuVS scalar · binary quantization

Status: native and emulator fixture checks PASS. Simulator timing evidence is reported separately in the [device-code calibration](../../docs/readme_calibration.md).

- Upstream source: `../upstream/cuvs/` (v26.08.01, commit recorded in ../sources.lock.json)
- API: `cuvs.preprocessing.quantize.scalar.train / transform` (float32 → int8), `cuvs.preprocessing.quantize.binary.transform` (float32 → uint8 bit pack)
- Official documentation: https://docs.nvidia.com/cuvs/user-guide/api-guides/preprocessing-guide/scalar-quantizer, https://docs.nvidia.com/cuvs/user-guide/api-guides/preprocessing-guide/binary-quantizer
- Input configuration: [config.json](config.json), shared fixture: `../data/generated/vectors.npy` (4096 × 64 float32)

## Upstream source files

- [cpp/src/preprocessing/quantize/detail/scalar.cuh](../upstream/cuvs/cpp/src/preprocessing/quantize/detail/scalar.cuh) (`quantile_min_max`, `quantize_op`)
- [cpp/src/preprocessing/quantize/detail/binary.cuh](../upstream/cuvs/cpp/src/preprocessing/quantize/detail/binary.cuh) (`binary_quantization_kernel`, threshold training)
- [c/src/preprocessing/quantize/binary.cpp](../upstream/cuvs/c/src/preprocessing/quantize/binary.cpp) (ZERO-threshold path used by Python `transform`)
- [c/src/preprocessing/quantize/scalar.cpp](../upstream/cuvs/c/src/preprocessing/quantize/scalar.cpp)
- [python/cuvs/cuvs/preprocessing/quantize/scalar/scalar.pyx](../upstream/cuvs/python/cuvs/cuvs/preprocessing/quantize/scalar/scalar.pyx), [binary/binary.pyx](../upstream/cuvs/python/cuvs/cuvs/preprocessing/quantize/binary/binary.pyx)
- [python/cuvs/cuvs/tests/test_scalar_quantizer.py](../upstream/cuvs/python/cuvs/cuvs/tests/test_scalar_quantizer.py), [test_binary_quantizer.py](../upstream/cuvs/python/cuvs/cuvs/tests/test_binary_quantizer.py)

## Stages

1. [Native GPU](native/README.md)
2. [BaM API / ubench](ubench/README.md)
3. [Device-code simulator](../bam/README.md)

## Correctness and measurement

PASS requires NumPy emulation to reproduce cuVS codes bitwise.

- scalar: the host computes scale = 255 / (max − min), offset = −128 − min · scale in double (rounding the product and difference separately). The device computes x ≤ min → −128, x ≥ max → 127, otherwise `lroundf((float)(scale · x + offset))`
- Compare both single-rounding (DFMA) and double-rounding versions of `scale · x + offset`.
- binary: bit b of byte k = `(x[8k+b] − threshold[8k+b]) > 0` (float32)

Metrics: mismatched codes per emulation method, clamped elements, train / transform times.

## Porting scope

Port only elementwise transformations (scalar codes, bit packing) given `scalar_minmax` and `binary_threshold`. Quantile training (sorting) and threshold training are excluded.

- The binary threshold is zero, not the mean specified in the config. The Python API (26.08.01) exposes only zero-threshold `transform`.
- This fixture produces identical codes with and without FMA. The port computes the same fused double-FMA result as the cuVS kernel using `fma_f64` (Dekker product + round-to-odd sum). This form was introduced because bench-sim did not fuse `fma.rn`. Although fixed on `main` ([fma_note](../bam/fma_note.md)), `fma_f64` is retained.
