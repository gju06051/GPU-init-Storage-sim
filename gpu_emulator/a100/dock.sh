#!/usr/bin/env bash
# Run a command in the A100 toolchain container on the shared gpu1 server.
#
#   gpu_emulator/a100/dock.sh make -C gpu_emulator ARCHS=80 -j16 all bam
#   A100_GPU=<index|GPU-uuid|MIG-uuid> gpu_emulator/a100/dock.sh python3 gpu_emulator/scripts/run_suite.py env --gpu 0
#
# The server is shared, so the container only touches what is ours: our own
# image and container names (gju06051-*), our UID, only $A100_WORK mounted,
# no published ports or host network, CPU and memory capped. A GPU is
# attached only when A100_GPU names one, and only if no other process uses it.
set -euo pipefail
image=${A100_IMAGE:-gju06051/gids-a100:cuda12.3.2}
work=${A100_WORK:-$HOME/gids-a100}
uid=$(id -u) gid=$(id -g)

# The image has no entry for our UID; tools that look the user up get one.
mkdir -p "$work/home" "$work/etc"
printf 'root:x:0:0::/root:/bin/bash\n%s:x:%s:%s::%s:/bin/bash\n' "$USER" "$uid" "$gid" "$work/home" > "$work/etc/passwd"
printf 'root:x:0:\n%s:x:%s:\n' "$USER" "$gid" > "$work/etc/group"

args=(--rm --init --entrypoint "" --user "$uid:$gid" --label owner="$USER"
      --name "$USER-gids-$(date +%Y%m%d-%H%M%S)-$$"
      -v "$work:$work" -v "$work/etc/passwd:/etc/passwd:ro" -v "$work/etc/group:/etc/group:ro"
      -w "${A100_CWD:-$work/GPU-init-Storage-sim}"
      -e HOME="$work/home" -e USER="$USER" -e A100_WORK="$work"
      -e PATH="$work/opt/envs/gids/bin:/usr/local/nvidia/bin:/usr/local/cuda/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin"
      --cpus "${A100_CPUS:-16}" --memory "${A100_MEM:-96g}" --shm-size 8g --ulimit memlock=-1:-1)

if [ -n "${A100_GPU:-}" ]; then
  # A MIG UUID is checked through its parent GPU.
  parent=$A100_GPU
  if [[ $A100_GPU == MIG-* ]]; then
    parent=$(nvidia-smi -L | awk -v m="$A100_GPU" '/^GPU /{g=$NF; gsub(/[()]/, "", g)} index($0, m){print g; exit}')
  fi
  uuid=$(nvidia-smi -i "$parent" --query-gpu=uuid --format=csv,noheader)
  busy=$(nvidia-smi --query-compute-apps=gpu_uuid,pid,process_name --format=csv,noheader | grep -F "$uuid" || true)
  if [ -n "$busy" ] && [ "${A100_ALLOW_BUSY:-0}" != 1 ]; then
    echo "dock.sh: GPU $uuid is in use by other processes; not attaching it:" >&2
    echo "$busy" >&2
    exit 3
  fi
  mig=$(nvidia-smi -i "$uuid" --query-gpu=mig.mode.current --format=csv,noheader)
  [ "$mig" = Enabled ] && echo "dock.sh: note: MIG is enabled on $uuid (7g.80gb = 98 SMs, not 108)" >&2
  args+=(--gpus "\"device=$A100_GPU\"")
fi
# Extra options, e.g. --pid=host: runners that check their process against nvidia-smi's compute apps
# compare PIDs, which only agree in the host's PID namespace (no other privilege comes with it).
read -r -a extra <<< "${A100_DOCKER_ARGS:-}"
args+=("${extra[@]}")
[ -t 0 ] && [ -t 1 ] && args+=(-it)
exec docker run "${args[@]}" "$image" "$@"
