# PTX memory-order timing

Fences and strong/acquire/release accesses are timed independently from functional PTX parsing. The A100 configuration distinguishes idle, load, store and atomic predecessors; acquire includes L1 invalidation. Uncalibrated devices retain legacy defaults.

Current measurements are the [A100 core-operation calibration](readme_calibration.md),
[residual analysis](calibration_residuals_20261012.md) and
[focused atomic/load probes](a100_gaps_20261013.md).

The implementation options and their provenance remain in
[model changes](simulator_model_changes.md) and the
[configuration matrix](../AccelSim2-GIDS/gids/configs/CONFIG_MATRIX.md).
Probe sources are under
[`gids/ubench/memory_order/`](../AccelSim2-GIDS/gids/ubench/memory_order/).
Functional semantics are separate from timing calibration.
