#!/usr/bin/env bash
# BaM's programs at the upstream commit the BaM artifact logs came from
# (ZaidQureshi/bam 72e11cb7, AccelSim2-GIDS/gids/calibration/artifact_logs/
# bam_asplosaoe/UPSTREAM_COMMIT.txt) into build/exp_upstream_bam, for sm_80.
# Our BaM is SwarmIO's copy (docs/references/swarmio/bam_rev.patch): CCCL atomics instead of
# freestanding simt::atomic, and block picks its queue with a global
# queue_counter fetch_add instead of smid. The staged upstream headers get the
# emulator's replacements (ctrl.h, queue.h, buffer.h, simt/atomic) and none of
# bam_emu/patches. Run inside host.sh (or with its toolchain variables set).
set -euo pipefail
work=${A100_WORK:-$HOME/gids-a100}
commit=72e11cb71908ff093a8636385104a9c97c0fb949
up=$work/upstream/bam
if [ ! -d "$up/.git" ]; then
  mkdir -p "$work/upstream"
  git clone -q https://github.com/ZaidQureshi/bam.git "$up"
fi
git -C "$up" checkout -q "$commit"
cd "$(dirname "$0")/.."
b=build/exp_upstream_bam
make BUILD=$b ARCHS=80 BAM_INC="$up/include" BAM_BENCH_ROOT="$up/benchmarks" BAM_PATCHES= -j"${JOBS:-8}" \
  $b/bam/cache $b/bam/pattern $b/bam/array $b/bam/block
echo "upstream BaM ($commit) programs in $b/bam"
