# BaM artifact campaigns with translation on

Branch `feat/address-translation`. The BaM artifact campaigns on this server
run on the main checkout's simulator, which has no translation. This page
records a campaign that re-runs every row of those campaigns on this branch,
with translation on. It covers:
- the setup;
- the checks that the campaign runs the same experiments;
- the state of the campaign when this page was written;
- how to follow and compare its results.

The campaign was launched on 2026-09-24 at 09:02 UTC and finished on
2026-09-30. Sections 5–12 were written while it ran; §13 has the final
state.

**Evidence class: simulator against simulator.** Both sides are the same
commands on two builds; neither is compared with hardware.

## 1. The campaigns it mirrors

| Baseline campaign (main checkout `gids/results/`) | Driver | Rows: preflight + full | Launched (UTC) |
| --- | --- | --- | --- |
| `bam_matched_baseline_20260921` | `AccelSim2-GIDS/gids/scripts/run_bam_matched_baseline.py` | 5 + 5: cache, array_1_intel, block_1_intel, block_1_sam, block_2_sam | 2026-09-21 12:36 |
| `bam_analysis24_v2_20260921` | `tools/run_bam_analysis24.py` | 24 + 24 one-factor sensitivity rows: cache ×8, array ×4, raw_optane ×6, raw_samsung ×6 | 2026-09-21 13:01 |
| `bam_ae_remaining_20260923` (preflight), `bam_ae_samsung_only_20260923` (full) | `tools/run_bam_ae_remaining.py`, `tools/run_bam_samsung_successor.py` | 2 + 2: array_1_sam, array_2_sam. The mixed-SSD row was cancelled there and is not mirrored | 2026-09-23 03:56, 04:01 |
| `bam_public_graph_followup_v2_20260921` (preflight, bfs_1_intel, bfs_1_sam), `bam_public_graph_parallel_20260922` (the other five full rows) | `tools/run_bam_graph_followup.py`, `tools/run_bam_graph_parallel.py` | 7 + 7: bfs ×3 on MOLIERE_2016, cc ×3 on GAP-kron, pattern on GAP-kron | 2026-09-21 13:22, 2026-09-22 04:57 |

- **Simulator.** All of them load the main checkout's
  `gpu-simulator/build/release` `libcudart.so` (commit `708d815`, sha256
  `4bfa943109e7e914…`).
- **Drivers.** They are untracked files of the main checkout.

## 2. What differs, and what does not

| | Baseline campaigns | This campaign |
| --- | --- | --- |
| Simulator | main checkout, `708d815` | worktree `worktrees/at-bam-mirror` at `c3f533c`, own `build/release` (sha256 `9981c7c151c096a3…`) |
| Translation | none | every row: `-vm_mode full` plus the lines of `gids/configs/vm/ampere_a100.vm.config` |
| Backend children | `cluster_icnt` | `GIDS_NATIVE_CHILD_PATH=sm_ldst` on the 23 rows whose profile is `bam_artifact_calibrated` (cache, array, graph, pattern); `cluster_icnt` on the 15 `native_l2_v2` rows (block, raw_*), because the SM paths need both native_l2_icnt hierarchies ([gids_children.md](gids_children.md)) |
| CPUs | analysis24, AE and graph rows pinned to CPUs among 0–31; matched rows unpinned | 32–63, one pinned CPU per lane (§3) |

- **Why the A100 profile.** The rows use the device profile
  `bam_a100_pcie4`. It selects the GPU config `a100_hbm2e_full_40ch`, which
  has 108 SMs. The A100 profile's 7 GPCs of (8, 8, 8, 8, 8, 7, 7) TPCs of 2
  SMs match that count.
- **What the profile sets.** 2 MiB pages and NVIDIA's V2 page table. 16-entry
  L1 TLBs shared per TPC, a GPC TLB, and a sliced shared TLB. Walks fill
  whole ranges, and kernel launches flush nothing
  ([hw_profile.md](hw_profile.md)).
- **Everything else is the same:**
  - the benchmark binaries. The same files run on both sides: the
    campaign's `prepare/bin/bam_*` are symlinks to the main checkout's
    binaries, and the frozen-input records hash them through those links;
  - the BaM arguments;
  - the GIDS profile, device profile and GIDS environment;
  - the artifact reference logs;
  - the acceptance checks, which are the drivers' own code.

## 3. Scheduling and resources

- **Non-graph lanes.** There is one lane per non-graph row, 31 in all, on
  CPUs 32–62. A lane runs the row's preflight and then, if the preflight
  passed, its full run.
- **Graph lane.** One lane on CPU 63 runs, strictly one at a time:
  1. the seven graph preflights;
  2. the graph driver's dataset hash check (`validate_ready`);
  3. the seven full graph runs, in the drivers' order: bfs_1_intel, bfs_1_sam,
     bfs_2_sam, cc_1_intel, cc_1_sam, cc_2_sam, pattern.

  Pattern reads GAP-kron and used 31 GB in the baseline, so it runs in this
  lane as well.
- **Memory admission.**
  - **Rule.** A job starts only if MemAvailable stays above a 32 GiB floor
    plus the job's reserve, after subtracting the unused part of every
    running job's reserve.
  - **Reserves.** 3 GiB per job, 5 GiB for block rows. Full graph runs
    reserve 64 GiB (bfs), 48 GiB (cc) or 40 GiB (pattern).
  - **How long a reserve counts.** For 20 minutes after a job starts, or 2
    hours for full graph runs.
  - **Room for graph runs.** While no full graph run is active, non-graph
    jobs also leave the next graph run's reserve free.
- **Out-of-memory order.** The campaign runs with `oom_score_adj` 600, while
  the baseline campaigns run with 200. Under memory pressure the kernel
  therefore kills this campaign's processes first.
- **Priority.** nice 5, as the baseline campaigns.
- **Failures.** A failed preflight skips only its own full run.
- **Shared cores.** CPUs 32–63 are the SMT siblings of the cores the baseline
  campaigns use. Both campaigns therefore run slower in wall time; simulated
  cycles are unaffected.

## 4. Checks

1. **The campaign build is the tested build.** The four GIDS fixtures ran
   under `bam_artifact_calibrated`, `sm_ldst` and the H100 profile. They
   reproduce the cycles and translation counters of the build that §9 of
   [validation.md](validation.md) tested:

   | Fixture | Cycles | Translations (backend children) |
   | --- | ---: | ---: |
   | same_page_native_hit | 30,315 | 73 (73) |
   | one_slot_reuse | 109,473 | 305 (305) |
   | cold_post_fill | 51,238 | 669 (669) |
   | mixed_native_storage | 33,037 | 159 (149) |

   The two `libcudart.so` files differ in size only because assert strings
   embed the worktree path.
2. **Same commands.** All 76 commands were compared with the baseline
   campaigns' `plan.json`. After normalizing, they are equal. The
   normalization:
   - replace the checkout and result paths;
   - replace the CPU numbers;
   - drop the added knobs;
   - for matched rows, drop the `taskset`/`time` wrapper this campaign adds.

   The expected geometry, accessor, storage reads and reference fields are
   equal too. Graph preflights differ only in the smoke fixture's path.
3. **Same driver code.** The driver copies are sha256-identical to the
   records in the baseline campaigns' `inputs.json` and `plan.json`:

   | Driver | sha256 |
   | --- | --- |
   | run_bam_matched_baseline.py | `2bc2621bc6da…` |
   | run_bam_analysis24.py | `abdc7d19594e…` |
   | run_bam_graph_followup.py | `b713dc659f38…` |
   | run_bam_ae_remaining.py | `031ef177585a…` |

4. **Same functional references.** `bfs.json` and `cc.json` were regenerated
   from the artifact logs. They equal the baseline campaign's.
5. **Scheduler.** A dry run replaced the simulations with stubs.
   - All 77 tasks resolved.
   - Injected preflight failures skipped only their own full runs.
   - The graph lane never ran two jobs at once.
6. **Every finished run.** The orchestrator checks the stdout and records the
   evidence in `<row>.at.json`:
   - `GPU VM config: mode=full page_size=2097152`;
   - for `sm_ldst` rows: the child-path echo, the GIDS region line and
     `gpu_vm_gids_xlat > 0`.

## 5. State on 2026-09-24 at 09:36 UTC

- **Preflights.** 28 of 38 preflights had passed and none had failed.
- **Full runs.** 24 full runs were running.
- **Waiting for memory admission.** The six raw_samsung preflights and the
  array_2_sam full run.
- **Graph lane.** It was on cc_1_intel's preflight. Next come cc_1_sam,
  cc_2_sam and pattern, then the dataset check and the full graph runs.

The preflights are small, so their TLBs start cold and the ratios below say
little about the full runs:
- cache, array and block: 64 threads;
- AE array: 4,096 threads;
- graph: a 2,048-vertex graph.

| Preflights | Child path | AT / non-AT `gpu_tot_sim_cycle` | L1 TLB hit rate | Walks | Backend children translated |
| --- | --- | --- | --- | ---: | ---: |
| cache: matched + analysis24 ×8 | sm_ldst | 1.66–1.82; line512 1.17 | 0.963–0.979 | 14–16 | 1,259–11,997 |
| array: matched + analysis24 ×4 | sm_ldst | 1.18–1.27 | 0.925–0.931 | 12–17 | 661–721 |
| AE array_1_sam, array_2_sam | sm_ldst | 0.94, 0.93 | 0.997 | 19, 34 | 481,105, 478,133 |
| block: matched ×3, raw_optane ×6 | cluster_icnt | 0.99–1.07 | 0.932–0.941 | 3 | – |
| graph: bfs_1_intel, bfs_1_sam, bfs_2_sam | sm_ldst | 1.29, 1.03, 1.03 | 0.978–0.990 | 14–19 | 17,805–105,744 |

- **Array rows repeat exactly.** Matched array_1_intel and analysis24
  array__anchor have the same configuration. They give the same cycles on
  each side: 22,470 without translation, 27,982 with it.
- **Block rows do not repeat.**
  - Baseline: the block_1_intel configuration gave 90,407 and 91,209 cycles.
  - This campaign: it gave 91,402 and 96,013 cycles.

  The block ratios are within this run-to-run spread. They need repeated
  runs before a difference means anything.
- **Faster AE array preflights.** Both run faster with translation and
  `sm_ldst`. Their L1D serves no replay (`l1d_served` 0), so the cause is not
  an L1D hit. It is not investigated here.
- **Graph rows.** The ratios use `gpu_tot_sim_cycle` (§6).

## 6. Per-kernel cycles of the graph rows

The drivers take each row's `cycles` list from `per_kernel_cycles` in
`compare_bam_artifact_run.py`. Its pattern matches only statistics blocks
that name a single kernel.

When consecutive kernels overlap, GPGPU-Sim prints one block for all of
them, for example `kernel_launch_uid = 6 7 8`, and the parser drops that
block. BaM's graph programs do this in both campaigns, and which blocks
merge depends on timing.

Example, the bfs_1_sam preflight: both runs launch 12 kernels (2 runs × 6
iterations). The parser keeps 3 of them in this campaign and 8 in the
baseline.

For graph rows:
- compare `gpu_tot_sim_cycle`;
- do not compare `cycles` or `simulated_kernel_us`;
- the same caveat applies to the baseline campaigns' own graph records.

`compare_at_bam_mirror.py` counts launches from every `kernel_launch_uid`
line. It reports a per-kernel ratio only when both lists are complete.

## 7. Reading the results

- **Two effects on the `sm_ldst` rows.** The difference to the baseline
  mixes translation with the SM route: the L1D, and the L1D invalidation at
  each replay's acquire. Separating them needs the same rows with `sm_ldst`
  and `-vm_mode off`.
- **Block and raw rows.** Translation reaches only the kernels' own
  accesses, 118 translations per preflight. These rows are not repeatable
  run to run (§5), so compare their differences with that spread.
- **raw_optane anchor, ssd2 and ssd4.** All three failed in the baseline
  campaign on the driver's storage-read count (`wrong_work`). Each issued
  262,143 reads against the expected 262,144, one short; the simulations
  themselves ran to the end. The same check applies here.
- **Duplicate rows.** The analysis24 anchors of array, raw_optane and
  raw_samsung repeat the matched rows' configurations. Both are kept:
  - array pairs must give identical cycles;
  - block pairs show the run-to-run spread.
- **Duration.**
  - The baseline array rows took about 8.5 hours.
  - Its cache and block rows were still running after 2.8 days.
  - Each full graph run takes days, and the graph lane runs seven of them
    in sequence.

## 8. Following, comparing, stopping

```bash
M=~/worktrees/at-bam-mirror
R=$M/AccelSim2-GIDS/gids/results/at_bam_mirror_20260924
python3 $M/tools/run_at_bam_mirror.py status --out-dir $R        # lanes, memory, per-row state
python3 $M/tools/compare_at_bam_mirror.py                       # AT / non-AT per row, translation counters
python3 $M/AccelSim2-GIDS/gids/scripts/launch_stage1_campaign.py stop --out-dir ${R}_supervisor
```

- **Location.** The worktree `worktrees/at-bam-mirror` is detached
  at `c3f533c`. Do not edit or rebuild it while the campaign runs. The
  drivers hash `gids/scripts`, the simulator sources and `libcudart.so`
  before and after every run, and stop admitting jobs when those hashes
  change.
- **Server-local tools.**
  - The files:
    - `tools/run_at_bam_mirror.py`, the orchestrator (sha256
      `9b1b0fca983f5159…`);
    - `tools/compare_at_bam_mirror.py`;
    - `tools/skip_at_graph_rows.py` and `tools/run_at_bam_reduced.py` (§10);
    - the driver copies.
  - Why they are not in this repository: they import the baseline
    campaigns' drivers, which are untracked files of the main checkout.
- **Results.** `AccelSim2-GIDS/gids/results/at_bam_mirror_20260924/` holds:
  - `report.json` and `status.json`;
  - `plan.json` and `inputs.json`;
  - one directory per row, with `<row>.acceptance.json` (the driver's
    verdict) and `<row>.at.json` (translation evidence);
  - `comparison_detail.json`.

  The systemd user unit's supervisor records are in `..._supervisor`.

## 9. Full runs finished so far (2026-09-26)

| Row | Non-AT cycles | AT cycles | AT / non-AT | Walks |
| --- | ---: | ---: | ---: | ---: |
| matched array_1_intel | 4,560,990 | 4,564,843 | 1.0008 | 23 |
| analysis24 array__anchor | 4,560,990 | 4,564,843 | 1.0008 | 23 |
| analysis24 array__qp64 | 4,561,289 | 4,564,991 | 1.0008 | 18 |
| analysis24 array__qp256 | 4,560,905 | 4,566,662 | 1.0013 | 35 |
| analysis24 array__qd128 | 4,561,157 | 4,565,700 | 1.0010 | 26 |

- **Configuration.** These are the 1,048,576-thread Optane array rows under
  `sm_ldst`.
- **Translations.** Each run translates about 234 million requests, almost
  all of them backend children. The L1 TLB hits 99.9 % of them, and the GPC
  TLB 99.1–99.3 % of its lookups.
- **Repeatability.** The two identical configurations give identical cycles
  in both campaigns.
- **Preflights.** Their +18 to +27 % came from cold TLBs in 64-thread runs.

## 10. Changes on 2026-09-26

The user stopped the rows that could not finish in a reasonable time. The
projections come from each run's storage-read rate over its last six hours.

| Rows | Projected time left when stopped | Decision |
| --- | --- | --- |
| AE array_1_sam and array_2_sam, both campaigns | baseline 218 and 740 days; this campaign 394 and 1,877 days | Stopped and compared at reduced scale (§10.1). The baseline campaign `bam_ae_samsung_only_20260923` was stopped through its supervisor |
| This campaign's Samsung block rows: block_1_sam, block_2_sam, raw_samsung ×6 | 15–63 days | Stopped. Translation reaches only the kernels' own accesses in block rows, and those rows vary 1–5 % run to run |
| This campaign's full-scale cache__line512 | 87 days | Stopped; the line sweep runs at reduced scale (§10.1). The baseline's full-scale line512 keeps running |
| This campaign's Samsung graph rows: bfs_1_sam, bfs_2_sam, cc_1_sam, cc_2_sam | not started | Skipped: `tools/skip_at_graph_rows.py` cancels each one as soon as the serial graph lane starts it. The lane keeps bfs_1_intel, cc_1_intel and pattern |

These rows show as FAIL in the campaign's `report.json`.
`user_decisions_20260926.json` records them as cancellations, and
`skip_graph_rows.json` logs each skipped graph row.

### 10.1 Reduced-scale comparison

The driver is `tools/run_at_bam_reduced.py`; results go to
`at_bam_reduced_20260926/`.

| Condition | Threads | SSD reads | Full scale |
| --- | ---: | ---: | --- |
| AE array_1_sam, array_2_sam | 1,048,576 | 2,048 | 134,217,728 threads, 262,144 reads |
| cache line512 / anchor / line8192 | 65,536 | 32,768 / 4,096 / 2,048 | 1,048,576 threads |

- **AE rows.**
  - The resident wave is unchanged: 6,912 warps, with 432 pages in flight.
    Only the number of waves drops, from 607 to 4.7.
  - The comparison is throughput, both over the whole run and in the steady
    state (25–75 % of the reads). It is set against the artifact's 1.90 and
    2.60 GiB/s.
- **Cache rows.** The anchor and line8192 run at line512's scale, so the
  sweep stays comparable.
- **Two variants.** Every condition runs twice on the campaign build:
  - off: no translation knobs;
  - on: this campaign's knobs.
- **Equivalence.** All ten preflights, at the drivers' pilot scale,
  reproduced their references exactly:
  - off matched the baseline campaigns' preflight cycles, so the build without
    knobs behaves as `708d815`;
  - on matched this campaign's preflight cycles.

  | Preflight | Off = baseline | On = this campaign |
  | --- | ---: | ---: |
  | AE array_1_sam | 512,222 | 481,198 |
  | AE array_2_sam | 511,716 | 476,673 |
  | cache line512 | 351,963 + 24,975 | 386,959 + 52,580 |
  | cache anchor | 69,886 + 21,648 | 103,462 + 49,182 |
  | cache line8192 | 51,076 + 21,415 | 82,696 + 48,940 |

The reduced runs started on 2026-09-26 at 05:37 UTC, on CPUs 5, 13, 14, 16,
17, 18, 33, 45, 46 and 48. Together with this campaign's 16 remaining runs,
the two campaigns use 26 CPUs.

```bash
python3 $M/tools/run_at_bam_reduced.py status --out-dir $M/AccelSim2-GIDS/gids/results/at_bam_reduced_20260926
python3 $M/tools/run_at_bam_reduced.py compare --out-dir $M/AccelSim2-GIDS/gids/results/at_bam_reduced_20260926
```

## 11. Livelock fix (2026-09-27)

`14281c8` (`fix/gids-native-livelock`) fixed the livelock of the
`bam_artifact_calibrated` cache and graph rows. The 64 GiB storage window
covers the GIDS control region, so L2 write-backs of dirty control lines were
taken for storage writes and leaked DRAM-issue credits. Under pre-L2
interception, L2-to-DRAM traffic now never goes to the storage backend.

- **Stopped.** The two baseline cache rows that were still crawling:

  | Row | Reads after 141 h | Last 6 h | Oldest control op (cycles) |
  | --- | ---: | ---: | ---: |
  | cache__line512 | 43,070 of 524,288 | 244 | 8,440,775 |
  | cache__atomic_unit_off | 22,100 of 65,536 | 176 | 17,593,246 |

  `user_decisions_20260927b.json` records the stop. The main checkout's
  `gids/results/pre_fix_stop_snapshot_20260927/` holds every campaign's
  state just before it.
- **Rerun.** Worktree `bam-fix-rerun` at `14281c8`, own `build/release`,
  driver `tools/run_bam_fix_rerun.py`, results `bam_fix_rerun_20260927`:
  - the eight analysis24 cache rows and matched nvm_cache_bench, at full
    scale;
  - every cache preflight reproduced the unfixed campaign's cycles exactly
    before the full runs started.
- **Kept running.** Every other row finishes on its unfixed build and is
  then checked for misroutes: `gids_storage_window_matched_accesses −
  gids_total_pre_l2_pseudo_ops` and `gids_total_transactions_legacy_l2_bridge`.
  - Zero: the run never took the changed branch, so its result stands.
  - Otherwise the row reruns on a fixed build with the same command.
  - Baseline block rows: `run_bam_fix_rerun.py` watches them.
  - This campaign's six mirror block rows and six reduced rows:
    `tools/run_at_fix_rerun.py` in worktree `at-fix-rerun` watches them.
    That worktree's branch, `fix/at-gids-native-livelock`, is this branch
    plus the two fix commits. The six reduced preflights of those rows must
    first reproduce their references exactly.
- **Finished rows.** 124 rows of the five campaigns have final statistics.
  Only the stopped matched nvm_cache_bench shows misroutes (78,905), and it
  is rerun. The others stand.

```bash
python3 ~/worktrees/bam-fix-rerun/tools/run_bam_fix_rerun.py status --out-dir ~/worktrees/bam-fix-rerun/AccelSim2-GIDS/gids/results/bam_fix_rerun_20260927
python3 ~/worktrees/at-fix-rerun/tools/run_at_fix_rerun.py status --out-dir ~/worktrees/at-fix-rerun/AccelSim2-GIDS/gids/results/at_fix_rerun_20260927
```

## 12. Reduced AE rows: translation effect not identifiable (2026-09-29)

**The AT − off difference of the AE rows is not a translation measurement.**
The user decided to report it as *translation effect not identifiable*;
`at_bam_reduced_20260926/ae_identifiability_20260929.json` records the
label. Take the translation cost from the cache rows; read the AE rows as
control-path results.

| AE row | Variant | Cycles | Reads | GiB/s, whole run | GiB/s, 25–75 % of reads | Acceptance |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| array_1_sam | off | 10,062,322 | 2,048 | 1.095 | 1.235 | FAIL: one SQ entry left (§12.1) |
| array_1_sam | on | 8,757,428 | 2,048 | 1.258 | 1.463 | FAIL: same |
| array_2_sam | off | 9,092,948 | 2,048 | 1.211 | 1.417 | FAIL: same |
| array_2_sam | on | stopped at 4,125,937 | 559 | – | – | stopped (§12.3) |

The artifact measured 1.90 (array_1_sam) and 2.60 GiB/s (array_2_sam).

### 12.1 The FAIL

- **What is left.** Only `gids_global_sq_occupancy_current = 1`. Every read
  completed, CQ and CID occupancy are 0, and no work is pending.
- **Cause.**
  - The backend gives each CQE the SQHD of its own command: SQ slot + 1.
  - BaM's `move_head_cq` moves the SQ head to the SQHD of the last CQE of
    each consume sweep. A real controller's SQHD never moves back in CQ
    order.
  - When completions and consumption are both reordered, a queue's final
    sweep can end on a lower slot, and its highest entry is never released.
- **Scope.** Only these three of the 1,293 finished runs with SQ commits
  hit it.
- **Timing.** No effect: `sq_full` is 0, and per-queue SQ occupancy peaked
  at 4 of 1,024.
- **Fix.** It is not on this branch. It lives in
  `fix/gids-sqhd-monotonic` (`1d536c7`, on the livelock fix) and
  `fix/at-gids-sqhd-monotonic` (`95b1fe4`, on
  `fix/at-gids-native-livelock`).
  - On that build, the reduced off array_1_sam rerun passes with the same
    10,062,322 cycles. Only SQ bookkeeping changes.

### 12.2 Why AT − off does not isolate translation

1. **Two changes at once.**
   - on = translation plus `GIDS_NATIVE_CHILD_PATH=sm_ldst`.
   - off = no translation, `cluster_icnt`.
   - §12.4 separates the two with runs that have translation off and
     `sm_ldst`.
2. **Translation is nearly free here.** array_1_sam on made 149.3M L1 TLB
   lookups with 99.95 % hits and 22 walks, at 0.30 cycles per lookup on
   average.
3. **The rows are bound by the control path, not by the SSD.**
   - Waiting warps poll page states 147–166M times, following BaM's
     nanosleep ladder of 8 to 256 ns.
   - These polls keep the hot partitions' native tables full: 768 entries,
     that is 192 L2 MSHRs × 4 sub-partitions, and a rejected child retries
     every cycle. That gives 39–46 B native rejections, about 4,500 per
     cycle.
   - Each NVMe protocol step waits about 10⁴ cycles. For example, a queue
     ticket saw 19,415 rejections per request in off ×1.
   - The SSD holds at most 149–180 commands. Reaching 0.8 MIOPS at 324 µs
     needs about 259.
   - Two SSDs shorten the run by only 10 %.
4. **The sign is not stable.**
   - on is 13 % faster for array_1_sam.
   - For array_2_sam, on falls behind: 538 against 653 reads at 3.79M
     cycles. Its unfixed run reached 683 reads at 6.74M cycles, where off
     had about 1,480, and ran at 0.04 MIOPS near its end.
5. **Reduced is the start of the full run.**
   - The reduced off rows complete the same reads at the same cycles as the
     stopped full-scale baseline runs: through 8M cycles for ×1 (1,566
     reads), and through 4.5M for ×2 (892 reads), shortly before the full
     ×2 run was stopped.
   - The full-scale off ×1 settled near 0.38 MIOPS (1.45 GiB/s) after about
     6M cycles. The reduced run ends before that plateau.

### 12.3 Decisions and follow-ups (user, 2026-09-29)

- **array_2_sam on stopped.** Its rerun on the livelock-fixed build followed
  the unfixed run exactly, so that run's slowdown was not the credit leak.
  It needed two weeks or more.
  - Records: `at_ae2_fixed_20260928/user_decisions_20260929.json` and
    `at_bam_reduced_20260926/user_decisions_20260929.json`.
- **Control runs.** Translation off with `sm_ldst`, on the
  `fix/at-gids-native-livelock` build (`e58d11e`). That build has no SQHD
  change, so its results compare with both variants.
  - Rows: cache anchor, line8192, line512 and AE array_1_sam.
  - Each lane first reproduced the campaign's off preflight exactly.
  - Results are in `worktrees/at-fixed-ae2/AccelSim2-GIDS/gids/results/at_path_control_20260929/`.

### 12.4 Path and translation, separated (2026-09-29)

In the table, the path is off with `sm_ldst` over off, and translation is on
over off with `sm_ldst`.

| Run | off → off+`sm_ldst` → on (cycles) | Path | Translation |
| --- | --- | ---: | ---: |
| Preflight cache anchor | 91,534 → 145,543 → 152,644 | 1.590 | 1.049 |
| Preflight cache line8192 | 72,491 → 127,138 → 131,636 | 1.754 | 1.035 |
| Preflight cache line512 | 376,938 → 431,557 → 439,539 | 1.145 | 1.018 |
| Preflight array anchor | 22,470 → 22,545 → 27,982 | 1.003 | 1.241 |
| Preflight AE array_1_sam | 512,222 → 512,303 → 481,198 | 1.000 | 0.939 |
| Reduced cache anchor | 3,913,715 → 3,953,945 → 3,958,255 | 1.0103 | 1.0011 |
| Reduced cache anchor, `main` (2026-10-08) | 3,914,172 → 3,953,150 → 3,958,840 | 1.0100 | 1.0014 |
| Reduced cache line8192 | 3,924,970 → 3,979,400 → 3,984,536 | 1.0139 | 1.0013 |
| Reduced cache line512 | 30,914,046 → 30,938,079 → 30,939,766 | 1.0008 | 1.0001 |
| Reduced AE array_1_sam | 10,062,322 → 10,283,624 → 8,757,428 | 1.0220 | 0.8516 |

- **Cache rows.** The SM path makes 90 % or more of the on/off difference.
  Translation adds at most 0.13 % at reduced scale.
  - On `main` (2026-10-08, `gids/results/at_readme_rows_20261008/`) the anchor
    keeps both ratios within 0.03 %, with the same 33 walks and 99.92 % L1 TLB
    hits, although the native starvation guard engages in all three runs.
  - For line512, off and on are `at_fix_rerun_20260927`'s reruns on the same
    `e58d11e` build. The campaign's own line512 pair was misrouted (§11).
  - The path means the L1D, and the L1D invalidation at each replay's
    acquire ([gids_children.md](gids_children.md)).
- **Array anchor preflight.** Translation makes almost all of it: cold TLBs
  in a 64-thread run, as §9 says.
- **AE rows.**
  - Preflight: the path does not matter, and on is 6 % faster.
  - Reduced ×1: the path alone makes the run 2.2 % slower. Translation on
    top of it makes the run 15 % faster.
  - Translation costs 0.30 cycles per lookup in that run, so this speed-up
    is not a translation cost or saving. It is the congested control path
    reacting to small timing changes (§12.2).
  - The label stays *translation effect not identifiable*.
  - The control run on `e58d11e` also ended with SQ entries left: 2, and the
    same FAIL (§12.1).

## 13. Final state (2026-10-02)

- **This campaign** finished on 2026-09-30 at 04:45 UTC: 44 PASS, 33 FAIL.
  - 26 FAILs have no result. The user stopped, cancelled or skipped them
    (§10, §11): AE Samsung, Samsung block, graph and full-scale cache rows.
  - 7 FAILs ran to the end. raw_optane ×6 and matched block_1_intel failed
    only on `wrong_work`: 262,143 of 262,144 reads. The shim coalesced two
    lanes of one warp that drew the same block into one raw command. The
    fix is on `fix/at-gids-sim-correctness` (§13.4).
- **`at_fix_rerun_20260927`** finished the same day.
  - The mirror's block rows and the reduced AE rows never took the changed
    branch, so their results stand.
  - The two reduced line512 rows were misrouted and reran on the fixed
    build (§12.4).

### 13.1 Full-scale block rows

Baseline and AT cycles, and the cycle of each run's first storage request:

| Row | Baseline | AT | AT / baseline | First request, baseline / AT | AT / baseline without the start-up |
| --- | ---: | ---: | ---: | ---: | ---: |
| raw_optane anchor | 73,495,993 | 73,454,403 | 0.9994 | 860,715 / 818,456 | 1.0000 |
| raw_optane qd128 | 73,576,153 | 73,429,990 | 0.9980 | 941,387 / 794,808 | 1.0000 |
| raw_optane qp256 | 73,505,274 | 73,440,785 | 0.9991 | 824,766 / 805,161 | 0.9994 |
| raw_optane qp64 | 73,682,381 | 73,511,357 | 0.9977 | 951,710 / 876,006 | 0.9987 |
| raw_optane ssd2 | 37,240,305 | 37,189,326 | 0.9986 | 912,339 / 861,426 | 1.0000 |
| raw_optane ssd4 | 18,911,614 | 18,935,370 | 1.0013 | 738,730 / 761,501 | 1.0001 |
| matched block_1_intel | 73,516,377 | 73,466,573 | 0.9993 | 816,908 / 827,201 | 0.9992 |

- **On `main` (2026-10-08).** The ssd4 pair re-ran with the same commands
  (`gids/results/at_readme_rows_20261008/`): 18,246,388 / 18,248,510 cycles,
  AT / baseline 1.0001, both PASS with all 262,144 reads. The first storage
  request leaves within 6,895 / 9,407 cycles instead of 738,730 / 761,501.
- **The start-up delay.**
  - Each block thread runs two `__shfl_sync` before its I/O. The A100
    configs list five of the six integer opcode fields, so the SHFL latency
    was uninitialized memory: about 23K cycles per shuffle, different in
    every run.
  - The first request therefore came 0.74–0.95M cycles into the kernel. On
    a fixed build it comes at cycle 6,519, and all resident threads then
    submit at once, which congests the control path at the start.
  - The same uninitialized latency caused the block rows' 1–5 % run-to-run
    spread (§5, §10).
  - The last column removes each run's delay (first request − 6,519). It
    compares these runs with each other; it is not a prediction for a fixed
    build.
  - The fixed baseline build ran raw_optane ssd4 at full scale in
    18,236,028 cycles with all 262,144 reads: 3.57 % below the original,
    with the completion-window rate within 0.02 % (20.366 against 20.363
    MIOPS).
- **Translation does not change these rows.** Without the delay, AT and
  baseline agree within 0.01 % on four rows. The other three keep 0.06–0.13 %,
  which is spread among the baseline's one-SSD rows, not translation. The AT
  one-SSD rows agree within 0.006 % of each other.
- **Completion-window rates** start at the first completion. They were
  already at 99.8 % of the envelope: anchor 5.090 and ssd4 20.363 MIOPS.
  Whole-run cycles and their ratios are what the delay inflates, by
  1.1–4.0 %.

### 13.2 Reduced cache set

`at_bam_reduced_cache_20260926` ran the remaining cache variants at the
reduced cache scale (65,536 threads), off and on, on the campaign build. All
24 runs pass, and none of the 12 reduced runs is misrouted.

| Row | off | on | on / off |
| --- | ---: | ---: | ---: |
| cache anchor (§12.4) | 3,913,715 | 3,958,255 | 1.0114 |
| capacity4g | 3,914,189 | 3,958,575 | 1.0113 |
| capacity16g | 3,914,585 | 3,957,885 | 1.0111 |
| atomic_unit2 | 3,914,169 | 3,959,441 | 1.0116 |
| poll_zero | 3,913,560 | 3,958,136 | 1.0114 |
| atomic_unit_off | 5,575,602 | 5,609,777 | 1.0061 |
| matched nvm_cache_bench (2,048 reads) | 1,977,343 | 2,008,893 | 1.0160 |

- **The variants do not change the on/off ratio.** Every row reads at the
  Optane envelope, 1.500 MIOPS in the completion window.
- **atomic_unit_off.** Its hit iteration is 57× longer (1.69M cycles
  against about 29K in the other rows), which dilutes the ratio.
- **Translation share.** These rows have no translation-off `sm_ldst`
  control. On the anchor, translation is 1.0011 of the 1.0114 (§12.4).

### 13.3 Baseline full-scale cache rows

`bam_fix_rerun_20260927` reran the baseline cache rows at full scale
(1,048,576 threads) on the livelock-fixed build (`14281c8`):

| Row | Cycles: Itr0 + Itr1 | Completion-window MIOPS |
| --- | --- | ---: |
| cache anchor | 61,639,353 + 535,256 | 1.5000 |
| line8192 (8 KiB) | 61,653,019 + 501,076 | 0.7500 |
| capacity4g | 61,639,645 + 537,372 | 1.5000 |
| capacity16g | 61,639,533 + 539,365 | 1.5000 |
| atomic_unit2 | 61,639,621 + 533,312 | 1.5000 |
| poll_zero | 61,639,353 + 531,050 | 1.5000 |
| matched nvm_cache_bench | 30,838,286 + 265,146 | 1.5000 |
| atomic_unit_off | 61,639,919 + running | – |
| line512 | stopped (user, 2026-09-29) | – |

- **Every row is bound by the SSD.** The cold iteration reads at the Optane
  4 KiB envelope, and the variants move the whole run by at most 0.04 %.
- **No AT counterpart.** This campaign's full-scale cache rows were stopped
  on 2026-09-26. The cache comparison is the reduced one (§10.1, §12.4,
  §13.2).

### 13.4 Simulator fixes found since

`fix/at-gids-sim-correctness` (on `fix/at-gids-sqhd-monotonic`, with the
same commits on `fix/gids-sim-correctness`) fixes the uninitialized SHFL
latency and nine other problems. Its
`docs/simulator_correctness_fixes_20261002.md` has the evidence.
- **Block preflights repeat** on that build: raw_optane anchor and block_1_intel
  run in 45,005 cycles, against 89,441–96,767 here.
- **Unchanged.** The cache, array, AE and graph cc preflights keep this
  campaign's cycles exactly.
