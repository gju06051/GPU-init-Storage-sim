# Reproducible emulator builds: review and refactoring (2026-09-27)

Based on `origin/feat/gpu-ubench` at `aa769cd`, on
`codex/gpu-ubench-refactor`. Scope: Make dependencies and the shared runners'
build provenance. CUDA queue/cache algorithms and SSD envelopes are unchanged.

## Findings addressed

| Trigger | Previous behavior | Result |
| --- | --- | --- |
| Change `ARCHS`, `NVCCFLAGS` or compiler command in an existing build directory | Existing targets could be considered up to date | Effective settings are a timestamp-preserving prerequisite; changed settings rebuild requested targets |
| Remove/reorder `BAM_PATCHES`, or change BaM source roots | The staging stamp could remain valid with the old headers | Settings invalidate staging, including switching to an empty patch list |
| Edit BaM `settings.h`, or the original source/header of patched `vectoradd` | Missing dependencies; the patched copy could retain old content | Original `.cu`, `.h` and `.cuh` files participate in dependencies and restaging |
| Edit BaM cache headers used by `make exp` | Copied experiment headers could remain old | Cache source staging depends on the original headers and configuration |
| Link fails after writing an output | A partial output could be newer than its prerequisites on retry | `.DELETE_ON_ERROR` removes the failed target |
| Rebuild only one binary with different settings | Binary hashes did not explain which flags/architecture produced each file | Each successful target saves `<binary>.build.json`; environment records include `binary_builds` |

`ubench/build.py` owns configuration serialization. It writes atomically and
only changes the file when the effective settings change, preserving no-op
builds. The Makefile supplies the actual expanded settings, including patch
order and shell literals, rather than maintaining another set of defaults in
Python. The existing shared provenance capture reads per-binary snapshots for
all runners, including external `--binary` overrides. Missing/invalid snapshots
are represented as null for compatibility with older build directories.

Snapshots describe the common Make settings; target-specific recipe operations
(e.g. `cache_reg32`'s register cap) remain defined by the target's Makefile.
The environment record still contains binary SHA-256 hashes and source revision.

## Validation

## Follow-up work

Operational limits: use separate `BUILD` directories for concurrent variants.
Compiler replacement at the same path is not detected from command settings;
clean/rebuild after a toolkit upgrade. Copy a binary's `.build.json` along with
the binary when moving it to another location.


Current hardware evidence: [A100 results](a100_results_20261009.md).
