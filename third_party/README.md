# Third-party sources

`bam/` is the exact BaM copy previously under `SwarmIO/bam`, including its
SwarmIO compatibility changes. All source and license bytes are unchanged;
`bam.SHA256` records every vendored file. Emulator patches are applied to build
staging copies, never to these originals. Simulator shim builds use the same
benchmark sources. [Notices](../THIRD_PARTY_NOTICES.md)

`dependencies.json` records the preserved BaM source and the upstream revisions
for pybind11 and AGILE. Native libraries have separate lock files under
`benchmarks/env`.

The optional simulator workload builder requires an explicit software mode.
`python3 scripts/bootstrap.py io-software --software-mode agile --cuda /usr/local/cuda-12.3`
fetches the pinned AGILE commit. To build offline, add
`--agile-source /path/to/checkout` pointing to that revision. Both paths
extract the committed headers, verify the simulator patch digest and compile
from a temporary directory. The binary, upstream license, and build hashes are
in `gpu_emulator/build/io_software/agile/`. Use `--software-mode bam` for the
vendored BaM implementation. [AGILE code license](https://github.com/arc-research-lab/AGILE/blob/c644255b45f345fcd3c178159ab277ece2cb1d3d/LICENSE)

[SwarmIO reference material](../docs/references/swarmio/PROVENANCE.md) explains
the configuration and patch evidence retained after removing the kernel module.
