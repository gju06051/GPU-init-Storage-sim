# Toolchain for the A100 runs on the shared gpu1 server (CentOS 7, no sudo):
# the lab machine's CUDA 12.3.2 (nvcc V12.3.107), g++-11, Nsight Compute
# 2023.3.1 and Nsight Systems 2023.3.3, without installing anything on the
# host. The host's own /usr/local/cuda-12.3 is 12.3.0 (V12.3.52), whose SASS
# may differ from the lab's. Python, the benchmark venvs and all data stay in
# ~/gids-a100, bind-mounted by dock.sh; nothing but the toolchain is baked in.
FROM nvidia/cuda:12.3.2-devel-ubuntu22.04
ARG DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential g++-11 git rsync curl ca-certificates bzip2 xz-utils procps file less \
        cuda-nsight-compute-12-3 cuda-nsight-systems-12-3 \
    && rm -rf /var/lib/apt/lists/*
LABEL owner=gju06051 purpose="GPU-init-Storage-sim A100 emulator and framework measurements"
