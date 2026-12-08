# DRAM statistics: three counters the constructor never set

Fixed on October 4, 2026, on `fix/gids-dram-stats-init` (from `main`
`861f072`), merged into `main` on October 5. It is a statistics fix: cycles
and `summary.csv` do not move.

## Symptom

Two runs of the same build printed different DRAM lines. Earlier bit-identity
checks masked them (`compare_stdout.py`: `n_ref`, `Bank_Level_Parallism_Col`,
`write_to_read_ratio_blp_rw_average`, `GrpLevelPara`).

## Cause

`dram_t::dram_t` (`gpgpu-sim/dram.cc`) sets every other counter but not:

- `n_ref`: never incremented either (refresh is not modeled), so it printed
  heap contents, e.g. `n_ref_event=96170277443880`.
- `banks_time_rw` and `banks_access_rw_total`: they accumulate from that
  value. `Bank_Level_Parallism_Col`, `write_to_read_ratio_blp_rw_average` and
  `GrpLevelPara` divide by `banks_access_rw_total`, so they printed about 0.

`pending_writes` was also unset; nothing reads it. All four now start at 0.

## Verification

The eight baseline preflight rows of the October 3 checks (cache anchor and
line512, array, raw Optane, matched cache and block, graph cc, Samsung AE
array) ran twice on each build. Stdout was compared with
`compare_stdout_strict.py`, which no longer masks or drops the DRAM lines.

| Comparison | Result |
| --- | --- |
| `main`, run 1 vs run 2 | 8/8 differ (2–14 lines each) |
| Fix, run 1 vs run 2 | 8/8 identical |
| `main` vs fix, stdout | Only the five DRAM lines above |
| `main` vs fix, `summary.csv` (843 columns) | 8/8 identical |

For example, the array anchor row now prints `Bank_Level_Parallism_Col =
1.528302` where `main` printed 0.

Evidence: `AccelSim2-GIDS/gids/results/dram_stats_init_20261004/`
(git-ignored; `scripts/` has the runner and both comparisons).
