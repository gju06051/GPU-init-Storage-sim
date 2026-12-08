# DALI resize → crop_mirror_normalize

Status: native and emulator fixture checks PASS. Simulator timing evidence is reported separately in the [device-code calibration](../../docs/readme_calibration.md).

- Upstream source: `../upstream/dali/` (commit recorded in ../sources.lock.json)
- API: `nvidia.dali.fn.resize` → `fn.crop_mirror_normalize` (device="gpu", external_source input)
- Official documentation: https://docs.nvidia.com/deeplearning/dali/user-guide/docs/operations/nvidia.dali.fn.resize.html, https://docs.nvidia.com/deeplearning/dali/user-guide/docs/operations/nvidia.dali.fn.crop_mirror_normalize.html
- Input configuration: [config.json](config.json). The runner generates seeded images (gradient + uniform noise, uint8 [4,128,160,3] HWC) and exports them to `../data/derived/24_dali_resize_normalize/images.npy`

## Upstream source files

- [dali/kernels/imgproc/resample/bilinear_impl.cuh](../upstream/dali/dali/kernels/imgproc/resample/bilinear_impl.cuh): linear resize kernel (half-pixel, edge clamp, `fmaf`)
- [dali/kernels/imgproc/resample/resampling_setup.cc](../upstream/dali/dali/kernels/imgproc/resample/resampling_setup.cc): scale/origin, pass order (cost model)
- [include/dali/core/convert.h](../upstream/dali/include/dali/core/convert.h): float → uint8 `ConvertSat` (GPU `__float2int_rn`)
- [dali/operators/image/crop/crop_attr.cc](../upstream/dali/dali/operators/image/crop/crop_attr.cc): crop-anchor rounding
- [dali/operators/image/crop/new_crop_mirror_normalize.cu](../upstream/dali/dali/operators/image/crop/new_crop_mirror_normalize.cu), [dali/kernels/slice/slice_hwc2chw_normalize_gpu.cu](../upstream/dali/dali/kernels/slice/slice_hwc2chw_normalize_gpu.cu): GPU CMN (uint8 HWC 3-channel path)

## Stages

1. [Native GPU](native/README.md)
2. [BaM API / ubench](ubench/README.md)
3. [Device-code simulator](../bam/README.md)

## Correctness and measurement

resize: difference ≤ 1 against NumPy float64 bilinear interpolation (half-pixel, edge clamp, round half even). crop/normalize: within 1e-5 of NumPy cropping and normalization of the DALI resize output; crop positions follow DALI's rounding rule.

Metrics: resize mismatch count, crop anchor, normalization error, pipeline latency.

## Porting scope

Loads inside DALI operators cannot be replaced with BaM accesses. The BaM port reads images through BaM and implements resize/crop/normalize directly. Following DALI's float32 operation order (x pass → y pass, `fmaf`, round half even; normalization uses `fmaf(v, inv, add)`) gives bitwise-identical outputs. `fmaf` uses `__fmaf_rn` (since 2026-10-05, when the `main` simulator fused `fma.rn`). The double-operation form for bench-sim (TwoSum, round-to-odd) remains only under `BW_SIM_WORKAROUNDS=1` ([fma_note.md](../bam/fma_note.md)).
