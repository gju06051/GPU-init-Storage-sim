# Core-operation probes on the current model — 2026-10-27

The README's right panel took 12 of its 19 ratios from the config probes of
2026-10-11 and that day's L2 sweep: L2 hits, TLB levels and the walk, fences
and acquire. Those runs predate independent thread scheduling and the
2026-10-12 model (atomic units, loads issued ahead, a fence per thread group).
Its two atomics checks time whole launches, so they carried the stock
launch latency ([launch-latency check](launch_latency_20261026.md)). This
page runs both again on the current model. No GPU ran.

## Runs

- Main at b58bcdd, rebuilt; the canonical A100 config and the `ampere_a100`
  translation profile. The probe binaries' PTX equals that of the earlier runs.
- `sim_config_ubench.py`: the L2 map from SM 0 and side-B SM 2, the 2 MiB TLB
  chases and the walk, `mo_ubench`, `mo_fence` and `mo_extra`.
- `l2_sweep`: one SM's weak-load chase over 4 and 32 MB.
- `atomic_probe` at 1,024 warps on one word, one line, 8 and 32 adjacent
  lines: reductions and returning adds, one lane and 32 lanes a warp. The
  binary is built from 66d8a40's source; its PTX equals m13's runs. A control
  repeats the cells with m13's config (launch latency 5,000).
- Data under `gpu_emulator/docs/data/a100_20261009`:
  [`sim_config_ubench_20261027.md`](../../gpu_emulator/docs/data/a100_20261009/sim_config/sim_config_ubench_20261027.md)
  and its runs in `sim_config/main_b58bcdd_full_40ch`, the sweeps'
  `numa_probe/sim_sweep_main_b58bcdd_*mb.txt`, and
  `atomic_sim/launch0_20261027.json` with its control
  `control5000_20261027.json`. The README's ratios are
  [`component_ratios_20261027.json`](../../gpu_emulator/docs/data/a100_20261009/component_ratios_20261027.json).

## Results

Cycles, except the chase's ratio of cycles:

| Probe | 2026-10-11 | Now | A100 | Now / A100 |
| --- | ---: | ---: | ---: | ---: |
| L2 hit, the SM's half | 215.8 | 215.8 | 216.0 | 0.999 |
| L2 hit, the other half (.cg) | 389.0 | 389.0 | 370.0 | 1.051 |
| One SM's chase, 32 MB over 4 MB | 1.423 | 1.423 | 1.428 | 0.997 |
| GPC TLB hit, over L1 | 10.5 | 10.5 | 10.2 | 1.029 |
| Shared TLB hit, side-B SM | 172.0 | 172.0 | 174.0 | 0.989 |
| Page walk | 459.3 | 459.4 | 461.0 | 0.996 |
| .gpu fence after an access | 401.0 | 401.0 | 401.5 | 0.999 |
| .gpu fence after an atomic | 421.0 | 421.0 | 421.3 | 0.999 |
| .gpu fence after stores | 339.0 | 339.0 | 338.5 | 1.001 |
| .gpu fence, other warp loading | 400.9 | 400.9 | 428.4 | 0.936 |
| .sys fence | 2,501.6 | 17.5 | 2,501.6 | 0.007 |
| Acquire over relaxed load | 17.0 | 17.0 | 17.3 | 0.984 |

- L2, TLB and acquire repeat the 2026-10-11 values to within 0.1 cycle.
- The fences after an access, an atomic and stores, and with another warp
  loading, repeat theirs. The `.sys` fence check times `mo_ubench`'s loop of
  lone fences. It falls from 2,501.6 to 17.5 cycles (see below).

`atomic_probe`, simulator / A100 time, median of eight cells:

| Cells | m13 | Control (launch 5,000) | Now |
| --- | ---: | ---: | ---: |
| One word or line | 0.981 | 0.981 | 0.959 |
| 8–32 adjacent lines | 0.994 | 0.994 | 0.926 |

- The 5,000 launch cycles were 1–29 % of a cell's time. The one-lane cells
  are the shortest. 32 adjacent lines with one-lane reductions move from
  1.15 to 0.83.
- The control repeats m13 within 0.16 % a cell. It runs only these cells,
  so other launches precede each measured one.
- The atomic units of 66d8a40 were fitted to cells that carried the launch.

## The fence per thread group

`-gpgpu_its_group_fence` (66d8a40, set in the canonical configs) lets a fence
hold only the thread group that issued it when the warp has nothing in
flight. The fence asks the group to sleep until it is done
(`sleep_current`), but `its_simt_stack::update` applies a pending wake only
to `nanosleep`. The group never sleeps, so such a fence takes no time.

| `mo_ubench` loop of lone fences | A100 | Group fence on (canonical) | Off |
| --- | ---: | ---: | ---: |
| `fence.sc.cta` | 13.8 | 7.8 | 13.6 |
| `fence.sc.gpu` | 168.3 | 8.4 | 166.6 |
| `fence.sc.sys` | 2,501.6 | 17.5 | 2,501.6 |

- `mo_fence` and `mo_extra` time one fence between two clock reads. The
  first read's register write is still pending when the fence issues, so the
  fence holds the warp and keeps its calibrated cost.
- In any kernel, a fence issued while its warp has no access or register
  write in flight takes no time. How much this moves the workload points has
  not been measured. The 2026-10-12 `its_probe scan` calibration (1,160
  cycles a lane against the A100's 1,144) includes it.
- The canonical model is unchanged here. A fix would change the points of
  kernels with such fences.

## Consequence

- The README's right panel uses these values. 15 of its 19 checks lie
  within ±10 %, against 16 before; the `.sys` fence falls out.
- The experimental atomic conditions of the
  [instruction and atomic probes](../a100_gaps_20261013.md) time launches
  as `atomic_probe` does and have not been rerun.

## Reproduce

From `gpu_emulator`, with `SIM` the rebuilt `gpgpu-sim` directory, `CFG` the
canonical `a100_hbm2e_full_40ch` config and `RUN` a run directory:

```bash
python3 a100/sim_config_ubench.py --build SIM --config CFG \
  --vm-profile ../AccelSim2-GIDS/gids/configs/vm/ampere_a100.vm.config --out RUN/sim_cfg
python3 a100/sim_config_ubench.py --report --build SIM --config CFG --out RUN/sim_cfg \
  --archive docs/data/a100_20261009/sim_config/main_b58bcdd_full_40ch
bash ../AccelSim2-GIDS/gids/ubench/run_sim_probe.sh SIM CFG RUN/sweeps/sweep_main_b58bcdd_32mb -- \
  ../AccelSim2-GIDS/gids/ubench/memory_order/l2sweep_sim --sm 0 --mb 32 --steps 65536 --ld weak --warm-lanes 32
bash ../AccelSim2-GIDS/gids/ubench/run_sim_probe.sh SIM CFG RUN/atomic/lines8_l1 -- \
  ATOMIC_PROBE --targets=lines8 --ops=red,add --lanes=1 --warps=1024 --iters=64 --out=RUN/atomic/lines8_l1/atomic.jsonl
python3 a100/analyze_atomic.py RUN/atomic=launch0_20261027 RUN/control=control5000_20261027 \
  --export docs/data/a100_20261009/atomic_sim
python3 a100/analyze_design_gaps.py --json docs/data/a100_20261009/component_ratios_20261027.json \
  --md docs/data/a100_20261009/design_gaps_tables_20261027.md
python3 ../docs/scripts/render_readme_comparison.py
```

- The `--report` table under a heading is `sim_config_ubench_20261027.md`.
- The 4 MB sweep passes `--mb 4`. `analyze_numa_probe.py --sweep-sim
  RUN/sweeps --archive DIR` writes `sim_sweep_main_b58bcdd_*mb.txt`.
- `ATOMIC_PROBE` is `make BUILD=build/sim build/sim/simprobe/atomic_probe`
  at 66d8a40. The other cells pass their target, and 32 lanes run
  `--lanes=32 --iters=16`. The control runs them with m13's config into
  `RUN/control`.
- Every simulator run sets `CUDA_VISIBLE_DEVICES=`. The lone-fence check
  runs `mo_sim 256 64 fence_sc_` with `MO_TP_WARPS=1 MO_SM=2` and
  `-o "-gpgpu_its_group_fence 0"` or `1`.
