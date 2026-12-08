# Loads issued ahead: ptxas's window and the simulator's (2026-10-12)

What `-gpgpu_ptx_hoist_mem` and `-gpgpu_ptx_hoist_regs` rest on
([residuals](../../../../../docs/calibration_residuals_20261012.md#3-loads-issued-as-ptxas-issues-them)).

| File | What |
| --- | --- |
| `sass_load_window_sm80.txt` | `a100/sass_load_window.py` on the framework kernels compiled for sm_80 (CUDA 12.3, `benchmarks/bam/workloads.cu` with the simulator's backend, `-O3`): per function the most loads issued and not yet read, and the 32-bit registers their results take |
| `budget_check.json` | direct mode, simulator / A100 kernel time of the 15 variants the budget can change, with no budget, 8 and 4 registers, and the 2026-10-11 model; per kernel and summarised |

```bash
nvcc -O3 -std=c++17 -gencode arch=compute_80,code=sm_80 -cubin -DBW_BACKEND_GIDS \
    -IAccelSim2-GIDS/gids/include/bam_compat -IAccelSim2-GIDS/gids/include -Ibenchmarks/bam \
    -o workloads_sm80.cubin benchmarks/bam/workloads.cu
cuobjdump -sass workloads_sm80.cubin > workloads_sm80.sass
python3 gpu_emulator/a100/sass_load_window.py workloads_sm80.sass --match _ZN2bw
```
