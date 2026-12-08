# Changelog

## Public source distribution

- Publish the simulator, GPU-resident SSD emulator, benchmarks and validation
  material as GPU-init-Storage-sim with its own Git history.
- Package the A100 measurement fixtures and optional archive with public
  run metadata and SHA-256 checks for offline verification.

## Unreleased — device-code documentation, 2026-10-22

- Publish 98 direct/device-code workload comparisons and 19 core-operation checks.
- Remove superseded software-model reports, graphs and per-case result tables.
- Document BaM device-code build/run, API and timing boundaries consistently.
- Retain independent I/O service, transfer and native-memory mechanisms for
  the controller/PCIe/DMA research design.

The GPU emulator, measured values and timing-model parameters are unchanged.
No new full validation or hardware measurements were run.

## Unreleased — distribution cleanup, 2026-10-22

- Resolve builds and runners from the current checkout; expose component bootstrap commands.
- Move the existing BaM source to `third_party/bam` and retain SwarmIO provenance separately.
- Separate current installation/architecture/validation guides from dated development records.
- Keep figure inputs and test fixtures bundled; restore optional A100 evidence by pinned commit and SHA-256.
- Support source archives without Git metadata using a content-derived emulator source identity.
- Add offline release checks, source packaging and optional build CI.

Timing models, measured values and benchmark algorithms are unchanged. This
entry does not claim new full simulator validation or hardware measurements.
