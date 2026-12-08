# BaM hit-path cost on the A100

The current evidence is the [A100 focused probe report](../../docs/a100_gaps_20261013.md)
and the [2026-10-14 results](../../gpu_emulator/docs/data/a100_20261009/gap3_20261014/STATUS.ko.md).
The real-GPU runs distinguish a standalone BaM kernel from BaM running beside
the SSD emulator. Warp-average time and whole-kernel tail time are separate.

The simulator still misses the slow/fast warp groups observed with contended
cache hits across the A100's L2 sides. Atomic-line loads serialize with the
line's atomic work; fitted load costs depend on the target layout. Experimental
options remain disabled and have not passed another full validation.

The last fully validated model's single-warp device-code hit time is 0.769×
the A100 reference. Full framework kernel time with BaM device code has a
median ratio of 0.878× (both at launch latency 0, with the atomic units
refitted per operation, 2026-11-03). See
[final calibration](../../docs/readme_calibration.md).

Probe tools remain `hit_probe.py`, `hit_probe_report.py`, `k_probe.cuh` and
`host_probe.inc`. They measure warm page-cache/API work separately from direct
memory access; this is not an SSD service-rate measurement.
