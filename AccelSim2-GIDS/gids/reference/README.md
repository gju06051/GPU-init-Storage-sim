# Retired comparison artifacts

The final Accel-Sim 1.0 comparison rows used while validating the 2.0 port
covered:

- `gids_qp64_hotspot_fixed_20260828`: QP64 intermediate hotspot/clean-drain
  guard with 65,536 logical producers.
- `gids_bam_qp128_exact_cross_carrier_ready_20260828`: QP128 BaM exact-shape
  result with 262,144 logical producers.

Their final throughput deltas and clean-drain invariants are recorded in
`../../GIDS_PORT.md`.  The raw Accel-Sim 1.0 reference directory was moved to
the desktop trash on 2026-08-29, together with the old simulator tree.  New
runs use only this Accel-Sim 2.0 tree, its scripts and its canonical A100,
H100 and RTX 5090 configs (`../configs/accelsim/canonical/`).
