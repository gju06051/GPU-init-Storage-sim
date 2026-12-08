# Canonical AccelSim Configs

Generated canonical configs collapse the stock `SM80_A100` AccelSim config plus
one geometry fragment from `..` into one readable file, then append the lines
below. They are used by native GIDS experiments with
`--gpgpusim-config <file> --config-variant canonical`, and by
`run_bam_benchmark.py --device-profile` (`bam_a100_pcie4`: the full A100,
`h100_pcie5`: the full H100). Regenerate them with
[`generate_canonical_accelsim_configs.py`](../../../scripts/generate_canonical_accelsim_configs.py).

| Configs | Lines added after the geometry |
| --- | --- |
| all six | DRAM queue sizes; SHFL latency, memory-order costs and non-blocking reductions, measured (sources in the [configuration matrix](../../CONFIG_MATRIX.md#options-added-for-measured-gpus)) |
| `a100_hbm2e_1stack_8ch`, `a100_hbm2e_full_40ch` (22 / 108 SMs) | Measured on an A100: L1 path, L2 halves and copies, 64-byte DRAM fills, block placement, kernel launch, fences by kind, independent thread scheduling and `nanosleep`, atomic units, PTX load hoisting, store sectors to the L2 and the stack's lines in the L1. Documented for sm_80: the 1 KB shared-memory reserve per CTA, 128-byte allocation, the 100 and 132 KB carve-outs |
| `h100_sxm_hbm3sid_*`, `rtx5090_gddr7_*` | Nothing else: none of it was measured on them |

See [`../../CONFIG_MATRIX.md`](../../CONFIG_MATRIX.md#canonical-accelsim-configs)
for each file's geometry and every option's default and A100 value.
