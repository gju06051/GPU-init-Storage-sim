#!/usr/bin/env bash
checkout="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../../../.." && pwd)"
# 2026-11-03 rerun of the 47 framework variants' direct runs (no storage) with the refitted atomic units, as the
# m13d_20261012 runs: the retired runner's direct mode, build_validation/gids/bam_workloads (sha fe0c7b2b...), the
# 108-SM canonical A100 config, the grid over 106 SMs. Main af4e57b.
cd "$checkout"
export CUDA_VISIBLE_DEVICES=
exec nice -n 10 python3 benchmarks/bam/run_gids.py --execution legacy --modes direct \
  --binary benchmarks/build_validation/gids/bam_workloads \
  --gpgpusim-config AccelSim2-GIDS/gids/configs/accelsim/canonical/a100_hbm2e_full_40ch.gpgpusim.config \
  --grid-sms 106 --gpgpu-build AccelSim2-GIDS/gpu-simulator/build/atomfit/gpgpu-sim \
  --timeout 172800 --jobs 12 --no-current --label atomfit_20261103
