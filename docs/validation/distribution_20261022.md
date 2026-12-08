# Distribution checks — 2026-10-22

This report records checks on the October 2026 development distribution.
The retained hardware baseline and timing-model parameters are unchanged.

- Source-only export: public links, vendored BaM hashes and bundled evidence pass.
- Figure checks: 10 generated architecture/calibration artifacts plus the
  current comparison snapshot and figure match their committed inputs.
- Offline documentation/emulator/release tests: 203 pass, including archive
  provenance and verified evidence restoration.
- Storage-profile, BaM-header and benchmark-launcher tests: 104 pass.
- Fresh source-only export, CUDA 12.3: simulator runtime and component tools build; emulator probes and all 14
  BaM programs build.
- Full optional-evidence restoration: all 4,946 original files match the
  manifest, both from a local archive and after an authenticated remote Git fetch.

The source-only checks use an export without `.git`, generated inputs, cached
binaries, private notes or environments from the development checkout. Build
prerequisites were supplied by the installed toolchain. No GPU workload or
full simulator validation was launched.

The October package retained 302 evidence files (10.28 MiB). Its optional
4,644 files (78.15 MiB) were pinned to the original development revision
`ee085c8a3f5e239fb67033df120efa6394783c1b`. The current release has a separate
Git history and lists its distributed files in the [evidence manifest](../../artifacts/README.md).

Reproduce with the [installation guide](../getting-started/README.md),
`python3 scripts/check_release.py` and [evidence verification](../../artifacts/README.md).
The root CI repeats offline checks on both a checkout and a source archive;
CUDA build checks are available through manual workflow dispatch.
