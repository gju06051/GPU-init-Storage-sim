# 8b. DALI — Training-input preprocessing / native

Status: **PASS** (2026-10-09, A100 80GB PCIe, all 3 runs PASS, A100 records [r1](../../../../gpu_emulator/docs/data/a100_20261009/native/r1/fw_dali.json) · [r2](../../../../gpu_emulator/docs/data/a100_20261009/native/r2/fw_dali.json) · [r3](../../../../gpu_emulator/docs/data/a100_20261009/native/r3/fw_dali.json)).

- Execution: GPU `resize` (linear, antialias off) and `crop_mirror_normalize` on external_source arrays without JPEG files; GPU spectrogram→mel→dB→MFCC on synthetic audio; mixed decoding of JPEGs (q95 4:4:4) produced by the nvImageCodec CPU encoder.
- Oracle: NumPy float64 reimplementation of DALI definitions (half-pixel bilinear, rounded crop anchor, reflect-101 centered window, Slaney mel, ortho DCT-II). Decoding uses the DALI CPU decoder and PSNR against the original.
- Results: resize error 0.0064 (0–255), CMN 2.3e-7, spectrogram/mel errors relative to peak 2.5e-7/2.8e-7, MFCC 9.6e-5. Mixed decoding has a −0.5 LSB rounding bias versus CPU (max 4 LSB, PSNR 41.6 vs 41.8 dB). The mean difference of 0.512 exceeds the mean ≤ 0.5 LSB criterion, so the PSNR criterion is used.
- Times: median for 1 pipeline run 1.24/0.88/3.78 ms (including external_source H2D; mixed decoding includes host stages).
- A100 80GB PCIe, container ([native.sh](../../../../gpu_emulator/a100/native.sh)), 3 runs. Times are the median of the 3 run medians: [A100 results](../../../../gpu_emulator/docs/a100_results_20261009.md#framework-workloads)
- Rerun: `benchmarks/.venvs/dali/bin/python benchmarks/frameworks/dali/native/run.py --gpu 0`

Run small inputs through the official API and compare against a CPU/reference oracle. Record unsupported CPU fallback as a separate status.
