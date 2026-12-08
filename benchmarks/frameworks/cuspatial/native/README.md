# 5. cuSpatial — Spatial data / native

Status: **PASS** (numba shim applied) — point-in-polygon·quadtree join·window (2026-10-09, A100 80GB PCIe, all 3 runs PASS, A100 records [r1](../../../../gpu_emulator/docs/data/a100_20261009/native/r1/fw_cuspatial.json) · [r2](../../../../gpu_emulator/docs/data/a100_20261009/native/r2/fw_cuspatial.json) · [r3](../../../../gpu_emulator/docs/data/a100_20261009/native/r3/fw_cuspatial.json)).

- Environment: cuspatial 25.04 imports normally. Pinned numba-cuda 0.4.0 calls driver 580 (CUDA 13) `cuCtxGetDevice_v2`/`cuCtxSynchronize_v2` with v1 signatures, causing SIGSEGV in cuDF→numba conversion. run.py applies an in-process shim binding only those two symbols to v1 and also records an unshimmed probe (reproduce with `--no-shim`). On the A100's driver 550, the unshimmed probe also exited normally (rc 0).
- Execution: 65536 uniform points, 24/256 star polygons (seed 20261001), quadtree depth 7, max_size 128.
- Oracle: shapely 2.1.2 `contains_xy`/STRtree `contains`, NumPy strict window mask. With 0 points within 1e-9 of boundaries, boundary conventions are not exercised.
- Results: 0 PIP mismatches, identical 24459 join pairs, identical 10353 window points including order (median 32.0 / 7.5+10.0 / 8.9 ms).
- A100 80GB PCIe, container ([native.sh](../../../../gpu_emulator/a100/native.sh)), 3 runs. Times are the median of the 3 run medians: [A100 results](../../../../gpu_emulator/docs/a100_results_20261009.md#framework-workloads)
- Rerun: `benchmarks/.venvs/cuspatial/bin/python benchmarks/frameworks/cuspatial/native/run.py --gpu 0`

Run small inputs through the official API and compare against a CPU/reference oracle. Record unsupported CPU fallback as a separate status.
