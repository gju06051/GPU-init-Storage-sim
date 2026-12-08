# Upstream source bases

This directory is vendored into the top-level `GPU-init-Storage-sim` repository so the
GIDS changes and their exact Accel-Sim/GPGPU-Sim source are versioned as one
reproducible tree. Generated traces, datasets, build products, and raw result
directories are intentionally excluded.

| Component | Upstream | Inspected base |
| --- | --- | --- |
| Accel-Sim framework 2.0 | `https://github.com/accel-sim/accel-sim-framework.git` | `64653015f85fb5664c84a10f48527e8897d289d0` (`v2.0.0`) |
| GPGPU-Sim distribution | `https://github.com/accel-sim/gpgpu-sim_distribution.git` | `91880c53383d5a6a6742bfb1be2c5f34e39c7871` (`dev`) |
| pybind11 | `https://github.com/pybind/pybind11.git` | `5e9611aacc0bdd2054aa36800055014ebcd8e805` |

The active GIDS modifications to GPGPU-Sim are under
`gpu-simulator/gpgpu-sim/src/gpgpu-sim`. Normal memory remains on Accel-Sim's
native HBM path; storage-backed transactions alone enter the GIDS subsystem.
