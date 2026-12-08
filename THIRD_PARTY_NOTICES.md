# Third-party sources and notices

| Component | Distributed location and notice | Provenance |
| --- | --- | --- |
| Accel-Sim / GPGPU-Sim | [Accel-Sim notice](AccelSim2-GIDS/LICENSE); source-file notices in the simulator | Modified integration; retain the upstream source layout and per-file notices |
| BaM | [BaM notice](third_party/bam/LICENSE) | SwarmIO's vendored BaM copy, preserved byte for byte during relocation |
| AGILE (optional build) | [PolyForm Noncommercial 1.0.0](gpu_emulator/agile/AGILE.LICENSE) for the [pinned upstream source](https://github.com/arc-research-lab/AGILE/tree/c644255b45f345fcd3c178159ab277ece2cb1d3d) and excerpts in the simulator patch. The build also places the upstream license alongside the workload | Brown University ARC Lab source and GPU-init-Storage-sim patch digest in [dependencies.json](third_party/dependencies.json) |
| SwarmIO reference material | [Notice](docs/references/swarmio/LICENSE) and [provenance](docs/references/swarmio/PROVENANCE.md) | Configuration and patch evidence; kernel module is not bundled |
| Address-translation baseline | [Notice and implementation](AccelSim2-GIDS/gpu-simulator/gpgpu-sim/src/gpgpu-sim/gpu_vm.h) | [Source manifest](docs/address_translation/source_manifest.md) |
| pybind11 | Downloaded into `AccelSim2-GIDS/gpu-simulator/extern/pybind11` with its upstream license | Commit pinned in [dependencies.json](third_party/dependencies.json) |
| Native benchmark libraries | Installed separately with their own notices | [Pinned sources](benchmarks/sources.lock.json) and environment lock files in `benchmarks/env/` |

This index describes source locations; the actual bundled notices govern each
component. [Project license scope](LICENSE.md) covers the status of original
integration contributions. [Citation guidance](README.md#attribution-and-licenses)
