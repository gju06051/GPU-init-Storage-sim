# Non-blocking PTX reductions

A PTX red has no destination register, so its issuing warp can continue while memory work drains. Dependencies and fences still wait for outstanding work. Returning atomics are a separate path; the experimental returning-atomic option remains disabled.

Current measurements are the [A100 core-operation calibration](readme_calibration.md),
[residual analysis](calibration_residuals_20261012.md) and
[focused atomic/load probes](a100_gaps_20261013.md).

The implementation options and their provenance remain in
[model changes](simulator_model_changes.md) and the
[configuration matrix](../AccelSim2-GIDS/gids/configs/CONFIG_MATRIX.md).
Probe sources are under
[`gids/ubench/memory_order/`](../AccelSim2-GIDS/gids/ubench/memory_order/).
Functional semantics are separate from timing calibration.
