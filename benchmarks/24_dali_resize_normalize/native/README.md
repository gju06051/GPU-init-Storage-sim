# Native GPU baseline

**2026-10-09, A100 80GB PCIe: all 3 runs PASS** — A100 records [r1](../../../gpu_emulator/docs/data/a100_20261009/native/r1/24_dali_resize_normalize.json) · [r2](../../../gpu_emulator/docs/data/a100_20261009/native/r2/24_dali_resize_normalize.json) · [r3](../../../gpu_emulator/docs/data/a100_20261009/native/r3/24_dali_resize_normalize.json), runner [run.py](run.py)

API: `fn.resize(device="gpu", INTERP_LINEAR, antialias=False)` → `fn.crop_mirror_normalize(device="gpu", crop 80×80, crop_pos 0.5, FLOAT, CHW)` (DALI 2.3.0, `benchmarks/.venvs/dali`).

- Input: seed 20261001, 4 uint8 images [128,160,3] (per-channel 2-D gradient + uniform noise ±20) → 96×96 resize → 80×80 center crop and normalization
- resize: 8,612 of 110,592 values differ from the NumPy float64 reference by 1 (maximum 1). Every difference occurs at an exact .5 tie, due to different rounding directions in float32 and float64
- crop anchor x0 = y0 = 8: DALI's rule round(0.5 × (96 − 80)) matches exhaustive search. Normalization error 2.0e-7
- float32 emulation (x pass → y pass, `fmaf`, round half even; normalization `fmaf(v, inv, add)`) matches DALI bitwise for both resize and normalization
- `pipe.run()` 0.63 ms (medians across 3 runs: 0.58–0.71 ms; sensitive to system load because of host overhead. Outputs are bitwise identical in all 3 runs)
- BaM-stage inputs (`data/derived/24_dali_resize_normalize/`): `images` uint8 [4,128,160,3], `dali_resized` uint8 [4,96,96,3], `dali_out` float32 [4,3,80,80]. Crop positions, mean, std, errors, and emulation rules are in `export.lock.json`

Times are medians across 3 A100 runs. Each run reports the median of 20 `pipe.run()` measurements after 3 warmups (host wall time). The DALI environment has no CuPy, so measurements omit separate device synchronization (`Phases(sync=lambda: None)`). Called without `cuda_stream`, `pipe.run()` returns outputs after GPU work completes (host-synchronous). Includes external_source H2D; excludes copying outputs to the host. Launch overhead is substantial at fixture scale.

On the A100, [native.sh](../../../gpu_emulator/a100/native.sh) executed this command for each runner inside the container.

```bash
benchmarks/.venvs/dali/bin/python benchmarks/24_dali_resize_normalize/native/run.py --gpu 0
```
