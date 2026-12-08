# The group-fence fix — 2026-11-02

`-gpgpu_its_group_fence` (66d8a40, set in the canonical A100 configs) lets a
fence hold only the thread group that issued it when the warp has nothing in
flight. Until now such a group never slept, so the fence took no time
([core-operation probes](core_probes_20261027.md)). This page fixes that and
runs again everything that issues fences. No GPU ran.

## The fix

- `its_simt_stack::update` takes a pending wake that is not a `nanosleep`'s
  as the fence's: the threads' group sleeps until the fence is done
  (`hold`), after it has met its convergence barriers. A group waiting at a
  barrier passes the wake on to the group that the barrier's release makes.
- The `its_simt_stack:` statistics line counts these sleeps (`fence_holds`).
- With `-gpgpu_its_group_fence 0` nothing changes: only that option and
  `nanosleep` set a pending wake.

## Runs

- Main at bc65fed with the fix, rebuilt; the canonical A100 config and the
  `ampere_a100` translation profile; the binaries of the 2026-10-27 runs.
- `sim_config_ubench.py`: the L2 map, the TLB chases and the walk,
  `mo_ubench`, `mo_fence` and `mo_extra`.
- `its_probe` on the fixed build and on b58bcdd (before the fix, with that
  commit's config); `scan` again on the fixed build with the option off.
- BaM's device code: the 47 framework variants (m13's setup), BaM's block at
  low load (five rows), the hit probe's one-warp cell and `queue_bench` with
  one lane and one warp.
- Not rerun: the 47 direct framework runs, the L2 sweeps and `atomic_probe`
  issue no fence (`gpgpu_mo_fences_*` = 0).

## Results

`mo_ubench`'s loop of lone fences, cycles a fence:

| Fence | A100 | Before the fix | Fixed |
| --- | ---: | ---: | ---: |
| `fence.sc.cta` | 13.8 | 7.8 | 13.6 |
| `fence.sc.gpu` | 168.3 | 8.4 | 166.6 |
| `fence.sc.sys` | 2,501.6 | 17.5 | 2,501.6 |

- With the option off the fixed build gives the same. The other config
  probes repeat 2026-10-27's values, including `mo_fence`'s and `mo_extra`'s
  single fences.

`its_probe scan` with a fence before each of four atomics, cycles a lane
between detections:

| Model | Cycles a lane | / A100 | Gaps between lanes |
| --- | ---: | ---: | --- |
| A100 | 1,144 | 1.00 | 1,093–1,225 |
| Option off: the fence holds the warp | 1,453 | 1.27 | 978–980, every fourth 3,015 |
| Group fence, before the fix | 1,160 | 1.01 | 978–980, every fourth 1,758 |
| Group fence, fixed | 985 | 0.86 | 979–993 |

- The fixed build puts 108 groups to sleep in `its_probe`. Without fences
  the scan takes 741 cycles a lane (A100 726). That test and every other
  `its_probe` test repeat b58bcdd's lines.
- Before the fix the scan matched the A100 only on average. The fixed model
  spaces the lanes evenly, as the A100 does, but ~160 cycles closer on
  average: about one lone `.gpu` fence (161 cycles).

Workloads:

- The 47 BaM device-code variants and the eight device rows run the same
  kernels with the same cycles as on 2026-10-27. No run puts a group to
  sleep (`fence_holds` = 0): each fence finds an access of its warp still in
  flight and holds the warp, as before.

## Consequence

- The README's panel (a) and its snapshot `validation_launch0_20261027`
  stand.
- Panel (b) moves the `.sys` fence from 0.007× to 1.000×, the scan from
  1.014× to 0.860×. 15 of its 19 checks lie within ±10 %, as before; the scan
  replaces the `.sys` fence among those outside.
- The scan's match of 2026-10-12
  ([residuals §4](../calibration_residuals_20261012.md#4-independent-thread-scheduling))
  came with the bug. No value was refitted here.

## Data and reproduction

- Under `gpu_emulator/docs/data/a100_20261009`:
  [`sim_config_ubench_20261102.md`](../../gpu_emulator/docs/data/a100_20261009/sim_config/sim_config_ubench_20261102.md)
  and its runs in `sim_config/group_fence_full_40ch`; `its/its_sim_20261102.txt`
  (fixed), `its_sim_b58bcdd_20261102.txt` (before the fix) and
  `its_sim_fenceoff_20261102.txt` (the option off, `scan` only); the README's
  ratios
  [`component_ratios_20261102.json`](../../gpu_emulator/docs/data/a100_20261009/component_ratios_20261102.json)
  and `design_gaps_tables_20261102.md`.
- [`check.json`](../data/group_fence_20261102/check.json) holds each run's
  kernels before and after, its `fence_holds`, the lone fences and the scan.

From `gpu_emulator`, with `SIM` the rebuilt `gpgpu-sim` directory, `CFG` the
canonical `a100_hbm2e_full_40ch` config and `RUN` a run directory:

```bash
python3 a100/sim_config_ubench.py --build SIM --config CFG \
  --vm-profile ../AccelSim2-GIDS/gids/configs/vm/ampere_a100.vm.config --out RUN/sim_cfg
python3 a100/sim_config_ubench.py --report --build SIM --config CFG --out RUN/sim_cfg \
  --archive docs/data/a100_20261009/sim_config/group_fence_full_40ch
bash ../AccelSim2-GIDS/gids/ubench/run_sim_probe.sh SIM CFG RUN/its -- \
  ../AccelSim2-GIDS/gids/ubench/its/its_sim
python3 a100/run_simdev_frameworks.py --label simdev_groupfence_20261102 --build SIM --config CFG \
  --opts "-gpgpu_nvme_fetch_ns 900;-gpgpu_nvme_post_ns 1700" --jobs 12
python3 a100/analyze_group_fence.py --json ../docs/data/group_fence_20261102/check.json
python3 a100/analyze_design_gaps.py --json docs/data/a100_20261009/component_ratios_20261102.json \
  --md docs/data/a100_20261009/design_gaps_tables_20261102.md
python3 ../docs/scripts/render_readme_comparison.py
```

- The `ITS` lines of `RUN/its/stdout.log` are `its_sim_20261102.txt`. The
  option-off scan passes `-o "-gpgpu_its_group_fence 0"` and the test name
  `scan`.
- The device rows run as on 2026-10-27
  ([launch-latency check](launch_latency_20261026.md)) into
  `results/groupfence_20261102/dev`.
- Every simulator run sets `CUDA_VISIBLE_DEVICES=`.
