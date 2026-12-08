# SwarmIO reference material

These files preserve the upstream notices, BaM compatibility patch and
configuration and launch evidence used in GPU-init-Storage-sim. They are reference artifacts,
not executable installation instructions for this repository.

The [upstream SwarmIO repository](https://github.com/VIA-Research/SwarmIO)
provides the kernel source and installation instructions.

The SwarmIO kernel module, DSA and NVMeVirt source are not required by the
current simulator or GPU-resident emulator. BaM was moved without source
changes to [third_party/bam](../../../third_party/bam/README.md). The recorded
patch is already reflected in that source; do not apply it a second time.
