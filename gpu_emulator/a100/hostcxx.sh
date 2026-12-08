#!/bin/sh
# nvcc's host compiler on gpu1: conda-forge g++ 11.4 (the lab's g++-11)
# against a glibc 2.17 sysroot. libstdc++ and libgcc are linked statically,
# so the programs need only the host's glibc and libcuda, not a newer
# libstdc++ than CentOS 7's (gcc 4.8.5).
exec "${A100_WORK:-$HOME/gids-a100}/opt/envs/cuda1232/bin/x86_64-conda-linux-gnu-g++" "$@" -static-libstdc++ -static-libgcc
